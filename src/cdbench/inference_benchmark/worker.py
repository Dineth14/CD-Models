"""Isolated inference measurement worker: one process per (model, precision, batch size, trial).

Run as ``python -m cdbench.inference_benchmark.worker JOB.json RESULT.json`` (the orchestrator does this inside the model's own
conda environment and pins the process to one GPU through ``CUDA_VISIBLE_DEVICES=<uuid>``).  A fresh process per measurement
means the CUDA allocator, cuDNN autotune state and Python heap of earlier models cannot influence a later model's peak memory
or timing.

Timed region
------------
``adapter.forward(model, t1, t2)`` followed by ``adapter.get_prediction_logits(outputs)`` - the same two calls the evaluator uses
to turn a model output into the binary change prediction - on preallocated device tensors, under ``torch.inference_mode()``.
No data loading, host-to-device copy, sigmoid, thresholding or device-to-host copy is inside it (see ``e2e`` mode for those).
Inside the timed loop there is no synchronisation, no I/O and no allocation by the harness: CUDA events are pre-created and
recorded around each forward, and everything is read back after one final synchronise.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

from .stats import latency_stats, pairs_per_second, reciprocal_mean_fps

# result statuses (VALID is the only one that may enter a leaderboard)
VALID, SKIPPED, OOM, ERROR, CANCELLED = "VALID", "SKIPPED", "OOM", "ERROR", "CANCELLED"
UNSUPPORTED = {"fp16": "FP16_UNSUPPORTED", "bf16": "BF16_UNSUPPORTED"}   # status for a reduced-precision mode that fails

_CANCEL = [False]


def _on_cancel(signum, frame):  # noqa: ARG001
    _CANCEL[0] = True


def set_phase(job: dict, phase: str) -> None:
    """Tell the orchestrator's monitor which phase we are in, through a tiny local file (never inside a timed loop)."""
    f = job.get("phase_file")
    if f:
        try:
            Path(f).write_text(phase)
        except OSError:
            pass


class SkipModel(RuntimeError):
    """The model cannot be built / loaded in this environment; reported as SKIPPED with the reason."""


# ------------------------------------------------------------------ backend / inputs
def configure_backend(precision: str, cudnn_benchmark: bool = False) -> dict:
    """One documented baseline for every model: strict FP32 (TF32 off), cuDNN autotune off, eager mode (no torch.compile)."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    return {"precision": precision, "tf32_matmul": False, "tf32_cudnn": False, "float32_matmul_precision": "highest",
            "cudnn_benchmark": bool(cudnn_benchmark), "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "torch_compile": False, "cuda_graphs": False, "tensorrt_onnx_quantization": False,
            "autocast": precision in ("fp16", "bf16")}


def synthetic_inputs(batch_size: int, size, seed: int, device):
    """Deterministic valid pair: uniform [0, 1] RGB pixels, ImageNet-normalised exactly like the dataset pipeline."""
    import torch
    from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD
    h, w = size
    g = torch.Generator().manual_seed(seed)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    t1 = (torch.rand(batch_size, 3, h, w, generator=g) - mean) / std
    t2 = (torch.rand(batch_size, 3, h, w, generator=g) - mean) / std
    return t1.to(device).contiguous(), t2.to(device).contiguous()


def real_inputs(cfg: dict, batch_size: int, device):
    """First ``batch_size`` preprocessed validation samples of the run's manifest (no augmentation, no labels used)."""
    import torch
    from cdbench.data.dataset import ChangeDetectionDataset
    from cdbench.data.manifest import ManifestSet
    from cdbench.engine.pipeline import manifest_dir_for
    try:
        ms = ManifestSet.load(manifest_dir_for(cfg))
        ds = ChangeDetectionDataset(ms, "val", input_size=cfg["training"]["input_size"],
                                    mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=False)
        items = [ds[i] for i in range(batch_size)]
    except Exception as e:
        raise SkipModel(f"real validation inputs requested but unavailable: {type(e).__name__}: {e}") from e
    return (torch.stack([it["image_t1"] for it in items]).to(device).contiguous(),
            torch.stack([it["image_t2"] for it in items]).to(device).contiguous())


# ------------------------------------------------------------------ timers
class CudaTimer:
    """Per-iteration CUDA events, created up front so recording them allocates nothing in the timed loop."""

    def __init__(self, torch, n: int):
        self.torch = torch
        self.s = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        self.e = [torch.cuda.Event(enable_timing=True) for _ in range(n)]

    def begin(self, i): self.s[i].record()

    def end(self, i): self.e[i].record()

    def sync(self): self.torch.cuda.synchronize()

    def latencies_ms(self, n_done: int) -> list[float]:
        self.sync()
        return [self.s[i].elapsed_time(self.e[i]) for i in range(n_done)]


class WallTimer:
    """CPU fallback (tests only): perf_counter per iteration.  Never used for GPU results."""

    def __init__(self, n: int):
        self.s, self.e = [0.0] * n, [0.0] * n

    def begin(self, i): self.s[i] = time.perf_counter()

    def end(self, i): self.e[i] = time.perf_counter()

    def sync(self): pass

    def latencies_ms(self, n_done: int) -> list[float]:
        return [(self.e[i] - self.s[i]) * 1000.0 for i in range(n_done)]


def classify_failure(exc: BaseException, precision: str) -> tuple[str, str]:
    """Map an exception raised during measurement to a result status + reason."""
    import torch
    msg = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
        return OOM, msg
    if precision in UNSUPPORTED:
        return UNSUPPORTED[precision], msg
    return ERROR, msg


# ------------------------------------------------------------------ the measurement
def measure(forward, *, device, precision: str, batch_size: int, warmup: int, iterations: int,
            cancel_check=lambda: False, expected_shape=None) -> dict:
    """Measure ``forward()`` (returns the [B,1,H,W] logits).  Pure function of its callables, so it is unit-testable on CPU.

    Memory, all in MiB: ``baseline`` = model + inputs allocated before the first forward; ``first_forward_peak`` includes lazy
    workspaces allocated on the first call; ``steady_peak`` is the peak during the timed loop after warm-up; the headline
    ``peak_allocated_mib`` is the larger of the two.  ``peak_reserved_mib`` is the caching allocator's reserved peak, which is
    >= allocated and is NOT the tensor footprint.
    """
    import torch
    on_cuda = torch.device(device).type == "cuda"
    mib = 1.0 / 2 ** 20
    amp = nullcontext()
    if precision in UNSUPPORTED:
        amp = torch.autocast(torch.device(device).type, dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
    mem: dict = {}
    with torch.inference_mode(), amp:
        if on_cuda:
            torch.cuda.synchronize()
            base_alloc, base_res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
        out = forward()                                   # cold forward: lazy init, cuDNN/cuBLAS handles, workspaces
        if on_cuda:
            torch.cuda.synchronize()
            first_peak = torch.cuda.max_memory_allocated()
        if expected_shape is not None and tuple(out.shape) != tuple(expected_shape):
            raise RuntimeError(f"prediction shape {tuple(out.shape)} != expected {tuple(expected_shape)}")
        if not bool(torch.isfinite(out.float()).all()):
            raise FloatingPointError("non-finite values in the model output")
        for _ in range(max(0, warmup - 1)):
            out = forward()
        if on_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        timer = CudaTimer(torch, iterations) if on_cuda else WallTimer(iterations)
        n_done, cancelled = 0, False
        timer.sync()
        t0 = time.perf_counter()
        for i in range(iterations):
            if (i & 7) == 0 and cancel_check():            # a plain list read: no I/O, no GPU sync
                cancelled = True
                break
            timer.begin(i)
            out = forward()
            timer.end(i)
            n_done += 1
        timer.sync()
        elapsed = time.perf_counter() - t0
        lat = timer.latencies_ms(n_done)
        if on_cuda:
            steady_peak = torch.cuda.max_memory_allocated()
            peak_res = torch.cuda.max_memory_reserved()
            mem = {"baseline_allocated_mib": base_alloc * mib, "baseline_reserved_mib": base_res * mib,
                   "first_forward_peak_allocated_mib": first_peak * mib, "steady_peak_allocated_mib": steady_peak * mib,
                   "peak_allocated_mib": max(first_peak, steady_peak) * mib, "peak_reserved_mib": peak_res * mib,
                   "peak_minus_baseline_mib": (max(first_peak, steady_peak) - base_alloc) * mib}
    res = {"cancelled": cancelled, "n_timed": n_done, "warmup_forwards": max(1, warmup), "batch_size": batch_size,
           "memory": mem or None, "timing_method": "cuda_events" if on_cuda else "perf_counter_cpu_TEST_ONLY"}
    if n_done:
        st = latency_stats(lat)
        res.update(latency=st, latencies_ms=lat, elapsed_s=elapsed,
                   pairs_per_second=pairs_per_second(batch_size * n_done, elapsed),
                   pairs_per_second_method="batch_size * n_timed_forwards / synchronised wall-clock seconds of the timed loop",
                   reciprocal_mean_fps=reciprocal_mean_fps(st["mean_ms"], batch_size),
                   reciprocal_mean_fps_method="1000 * batch_size / mean_latency_ms")
    return res


def measure_e2e(forward_logits, *, device, raw_pairs, norm, batch_size: int, warmup: int, iterations: int, threshold: float = 0.5) -> dict:
    """End-to-end latency: CPU sample preparation + host-to-device copy + forward + sigmoid/threshold + device-to-host copy.

    ``raw_pairs`` are preloaded uint8 CHW (t1, t2) arrays, so no filesystem I/O is timed.  The result is application-pipeline
    latency, reported separately from model-only GPU latency.  Components are timed with synchronisation between them (the
    final device-to-host copy synchronises anyway), so they add up to the total."""
    import numpy as np
    import torch
    on_cuda = torch.device(device).type == "cuda"
    mean, std = norm

    def sync():
        if on_cuda:
            torch.cuda.synchronize()

    def one(k):
        a = time.perf_counter()
        idx = [(k * batch_size + j) % len(raw_pairs) for j in range(batch_size)]
        t1 = np.stack([raw_pairs[i][0] for i in idx]).astype(np.float32) / 255.0
        t2 = np.stack([raw_pairs[i][1] for i in idx]).astype(np.float32) / 255.0
        x1 = torch.from_numpy((t1 - mean) / std)
        x2 = torch.from_numpy((t2 - mean) / std)
        b = time.perf_counter()
        x1, x2 = x1.to(device), x2.to(device)
        sync()
        c = time.perf_counter()
        logits = forward_logits(x1, x2)
        sync()
        d = time.perf_counter()
        pred = (torch.sigmoid(logits.float()) >= threshold).to(torch.uint8).cpu().numpy()
        e = time.perf_counter()
        assert pred.shape[0] == batch_size
        return {"prep_ms": (b - a) * 1e3, "h2d_ms": (c - b) * 1e3, "forward_ms": (d - c) * 1e3, "d2h_post_ms": (e - d) * 1e3,
                "total_ms": (e - a) * 1e3}

    with torch.inference_mode():
        for k in range(max(1, warmup)):
            one(k)
        rows, t0 = [], time.perf_counter()
        for k in range(iterations):
            rows.append(one(k))
        elapsed = time.perf_counter() - t0
    tot = [r["total_ms"] for r in rows]
    st = latency_stats(tot)
    comp = {k: sum(r[k] for r in rows) / len(rows) for k in ("prep_ms", "h2d_ms", "forward_ms", "d2h_post_ms")}
    return {"n_timed": len(rows), "batch_size": batch_size, "latency": st, "elapsed_s": elapsed,
            "pairs_per_second": pairs_per_second(batch_size * len(rows), elapsed), "component_mean_ms": comp,
            "timing_method": "perf_counter_synchronised_end_to_end", "includes_filesystem_io": False}


# ------------------------------------------------------------------ job execution
def _environment(torch, device) -> dict:
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name,
           "pid": os.getpid()}
    if torch.device(device).type == "cuda":
        p = torch.cuda.get_device_properties(0)
        env.update(gpu_name=p.name, gpu_total_memory_mib=p.total_memory / 2 ** 20, gpu_compute_capability=f"{p.major}.{p.minor}",
                   gpu_sm_count=p.multi_processor_count, gpu_uuid_torch=str(getattr(p, "uuid", "")) or None,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    from .flops import CUSTOM_KERNEL_MODULE_HINTS
    env["custom_kernel_modules"] = {
        name: {"version": getattr(mod, "__version__", None), "file": getattr(mod, "__file__", None)}
        for name, mod in list(sys.modules.items()) if "." not in name and any(h in name for h in CUSTOM_KERNEL_MODULE_HINTS)}
    from importlib.metadata import PackageNotFoundError, version
    env["package_versions"] = {}
    for mod_name, dist in (("mamba_ssm", "mamba-ssm"), ("causal_conv1d", "causal-conv1d"), ("triton", "triton"), ("timm", "timm")):
        try:
            env["package_versions"][mod_name] = version(dist)
        except PackageNotFoundError:
            pass
    return env


def _build(job: dict):
    """cfg, adapter, model (on CPU) for the job.  Everything that can fail because of the environment raises SkipModel."""
    import torch
    from cdbench.configuration.loader import resolve_run_config
    from cdbench.registry import build_adapter, get_spec
    spec = get_spec(job["model"])
    if spec.status != "READY" and not job.get("allow_test_model"):
        raise SkipModel(f"registry status is {spec.status}, not READY")
    try:
        cfg = resolve_run_config(job["model"], job["dataset"], protocol="orbit_v1")
    except Exception as e:
        raise SkipModel(f"config resolution failed: {type(e).__name__}: {e}") from e
    cfg["training"]["input_size"] = list(job.get("input_size", [256, 256]))
    torch.manual_seed(job.get("seed", 0))
    try:
        adapter = build_adapter(cfg)
        model = adapter.build_model(cfg)
    except Exception as e:
        raise SkipModel(f"model build failed: {type(e).__name__}: {e}") from e
    ck = job.get("checkpoint")
    status = "untrained"
    if ck:
        if not Path(ck).exists():
            raise SkipModel(f"checkpoint not found: {ck}")
        try:
            # restricted (weights_only) load + STRICT state-dict load; never unpickles arbitrary objects, never uses strict=False
            from cdbench.artifacts.common import _numpy_data_globals, find_state_dict, load_state_strict
            with torch.serialization.safe_globals(_numpy_data_globals()):
                obj = torch.load(Path(ck), map_location="cpu", weights_only=True)
            _, sd = find_state_dict(obj)
            if not sd:
                raise ValueError("no state dict found in the checkpoint")
            load_state_strict(model, sd)
        except Exception as e:
            raise SkipModel(f"checkpoint could not be loaded: {type(e).__name__}: {str(e)[:300]}") from e
        status = "trained"
    return cfg, adapter, model, status


def run_job(job: dict) -> dict:
    import torch
    t_start = time.time()
    device = job.get("device", "cuda:0")
    res = {"job": {k: v for k, v in job.items() if k != "env"}, "status": ERROR, "reason": None,
           "started": t_start, "model": job["model"], "precision": job["precision"], "batch_size": job["batch_size"],
           "mode": job.get("mode", "latency"), "trial": job.get("trial"), "gpu_uuid": job.get("expected_uuid")}
    try:
        if torch.device(device).type == "cpu" and not job.get("allow_cpu_test"):
            raise SkipModel("CPU execution is only for tests; GPU benchmarks need a CUDA device")
        if torch.device(device).type == "cuda":
            if not torch.cuda.is_available():
                raise SkipModel("CUDA is not available in this environment")
            torch.cuda.set_device(0)
        if job["precision"] == "bf16" and torch.device(device).type == "cuda" and not torch.cuda.is_bf16_supported():
            res.update(status=UNSUPPORTED["bf16"], reason="GPU does not support bfloat16")
            return res
        res["backend"] = configure_backend(job["precision"], job.get("cudnn_benchmark", False))
        cfg, adapter, model, ck_status = _build(job)
        model = model.to(device).eval()
        res["modules_in_training_mode"] = sum(1 for m in model.modules() if m.training)
        res["checkpoint"] = {"status": ck_status, "path": job.get("checkpoint"), "sha256": job.get("checkpoint_sha256")}
        from .flops import parameter_stats
        res["parameters"] = parameter_stats(model)
        size = tuple(cfg["training"]["input_size"])
        B = job["batch_size"]
        src = job.get("inputs", "synthetic")
        t1, t2 = (real_inputs(cfg, B, device) if src == "real" else synthetic_inputs(B, size, job.get("seed", 0), device))
        res["inputs"] = {"source": src, "shape_t1": list(t1.shape), "shape_t2": list(t2.shape), "dtype": str(t1.dtype),
                         "normalisation": "ImageNet mean/std on [0,1] pixels", "augmentation": False, "labels_used": False}

        def forward():
            return adapter.get_prediction_logits(adapter.forward(model, t1, t2))

        mode = job.get("mode", "latency")
        set_phase(job, "measuring")
        if mode == "flops":
            from .flops import count_flops
            t1b, t2b = t1[:1], t2[:1]
            res["flops"] = count_flops(lambda: adapter.get_prediction_logits(adapter.forward(model, t1b, t2b)))
            res["status"] = VALID
        elif mode == "e2e":
            import numpy as np
            from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD
            rng = np.random.default_rng(job.get("seed", 0))
            raw = [(rng.integers(0, 256, (3, *size), dtype=np.uint8), rng.integers(0, 256, (3, *size), dtype=np.uint8)) for _ in range(16)]
            norm = (np.asarray(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1), np.asarray(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1))
            res.update(measure_e2e(lambda a, b: adapter.get_prediction_logits(adapter.forward(model, a, b)), device=device, raw_pairs=raw,
                                   norm=norm, batch_size=B, warmup=min(job["warmup"], 20), iterations=min(job["iterations"], 200)))
            res["inputs"]["source"] = "synthetic uint8 pairs held in RAM (no filesystem I/O timed)"
            res["status"] = VALID
        else:
            m = measure(forward, device=device, precision=job["precision"], batch_size=B, warmup=job["warmup"],
                        iterations=job["iterations"], cancel_check=lambda: _CANCEL[0], expected_shape=(B, 1, *size))
            res.update(m)
            res["status"] = CANCELLED if m["cancelled"] else VALID
            if m["cancelled"]:
                res["reason"] = "cancelled by the orchestrator (GPU contamination / interruption)"
            if torch.device(device).type == "cuda" and job.get("profile_memory", True):
                from .gpu import get_provider, process_gpu_memory_mib
                try:
                    uuid = job.get("expected_uuid")
                    prov = get_provider()
                    snap = prov.snapshot(uuid) if uuid else None
                    res["nvml_memory"] = {
                        "process_used_mib": process_gpu_memory_mib(prov, uuid, os.getpid()) if uuid else None,
                        "device_used_mib": None if snap is None else snap.mem_used_mib,
                        "note": "process_used_mib is this process's driver-reported usage incl. CUDA context and allocator cache "
                                "(None when the driver does not expose it); device_used_mib is device-wide, not process-specific"}
                except Exception as e:                      # telemetry must never invalidate a measurement
                    res["nvml_memory"] = {"error": f"{type(e).__name__}: {e}"}
        set_phase(job, "done")
        res["environment"] = _environment(torch, device)
    except SkipModel as e:
        res.update(status=SKIPPED, reason=str(e))
    except BaseException as e:                               # noqa: BLE001 - classify everything, including FloatingPointError / OOM
        if isinstance(e, KeyboardInterrupt):
            res.update(status=CANCELLED, reason="interrupted")
        else:
            st, why = classify_failure(e, job["precision"])
            res.update(status=st, reason=why, traceback=traceback.format_exc()[-3000:])
    set_phase(job, "done")
    res["finished"] = time.time()
    res["worker_seconds"] = res["finished"] - t_start
    return res


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m cdbench.inference_benchmark.worker JOB.json RESULT.json", file=sys.stderr)
        return 2
    signal.signal(signal.SIGUSR1, _on_cancel)
    job = json.loads(Path(argv[0]).read_text())
    res = run_job(job)
    out = Path(argv[1])
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str))
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
