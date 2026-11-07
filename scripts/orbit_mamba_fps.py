#!/usr/bin/env python
"""Inference speed of a trained ORBIT-Mamba checkpoint (own code in third_party/ORBIT-Mamba).

Builds the model from the checkpoint's embedded config with ORBIT's own factory, loads
`model_state` STRICTLY, then measures per-iteration CUDA-event latency. FPS = total image
pairs / total synchronised time. Waits for the chosen GPU to be idle (no foreign compute
process, low utilisation) when --wait-for-idle is set; otherwise the result is labelled
PRELIMINARY because it was measured on a shared GPU. Run inside the cdbench-mamba env.
"""
from __future__ import annotations

import argparse, copy, csv, json, subprocess, sys, time
from pathlib import Path

ORBIT = Path(__file__).resolve().parents[1] / "third_party" / "ORBIT-Mamba"


def smi(query: str, per_proc: bool = False) -> list[list[str]]:
    cmd = ["nvidia-smi", f"--query-{'compute-apps' if per_proc else 'gpu'}={query}", "--format=csv,noheader,nounits"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu_state(idx: int) -> dict:
    uuid = {int(r[0]): r[1] for r in smi("index,uuid")}[idx]
    g = {int(r[0]): r for r in smi("index,utilization.gpu,memory.used")}[idx]
    procs = [r for r in smi("gpu_uuid,pid,used_memory", per_proc=True) if r[0] == uuid]
    return {"util": float(g[1]), "mem_mib": float(g[2]),
            "procs": [{"pid": int(r[1]), "mib": float(r[2])} for r in procs]}


def is_idle(idx: int, own: set[int], samples: int = 3) -> tuple[bool, dict]:
    last = {}
    for _ in range(samples):
        last = gpu_state(idx)
        foreign = [p for p in last["procs"] if p["pid"] not in own]
        if foreign or last["util"] > 5:
            return False, last
        time.sleep(1)
    return True, last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpu", type=int, required=True, help="physical GPU index")
    ap.add_argument("--out-dir", default="results/inference_benchmarks/orbit_mamba")
    ap.add_argument("--label", default="orbit_mamba")
    ap.add_argument("--batch-sizes", default="1,8")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--wait-for-idle", action="store_true")
    ap.add_argument("--wait-timeout-s", type=int, default=6 * 3600)
    a = ap.parse_args()

    import os
    start = time.time()
    while True:
        ok, st = is_idle(a.gpu, {os.getpid()})
        if ok or not a.wait_for_idle:
            break
        if time.time() - start > a.wait_timeout_s:
            print("GPU_BUSY: timed out waiting for an idle GPU", st, file=sys.stderr)
            return 3
        time.sleep(30)
    idle_at_start = ok
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)  # must precede the first CUDA call
    import torch  # noqa: E402

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ORBIT))
    from orbit_mamba.models import build_model  # noqa: E402

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = copy.deepcopy(ck["cfg"])
    cfg["model"]["pretrained"] = False
    model = build_model(cfg)
    model.load_state_dict(ck["model_state"], strict=True)
    model = model.cuda().eval()
    params = sum(p.numel() for p in model.parameters())
    dev = torch.device("cuda:0")
    rows, contaminated = [], False
    for bs in [int(b) for b in a.batch_sizes.split(",")]:
        for prec in ("fp32", "fp16"):
            x1 = torch.randn(bs, 3, a.image_size, a.image_size, device=dev)
            x2 = torch.randn_like(x1)
            ctx = torch.autocast("cuda", dtype=torch.float16, enabled=(prec == "fp16"))
            torch.cuda.reset_peak_memory_stats()
            times = []
            before = gpu_state(a.gpu)
            with torch.inference_mode(), ctx:
                for _ in range(a.warmup):
                    model(x1, x2)
                torch.cuda.synchronize()
                for _ in range(a.iters):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); model(x1, x2); e.record(); e.synchronize()
                    times.append(s.elapsed_time(e) / 1000.0)
            after = gpu_state(a.gpu)
            foreign = {p["pid"] for p in before["procs"] + after["procs"]} - {os.getpid()}
            contaminated |= bool(foreign)
            ts = sorted(times)
            rows.append({"batch": bs, "precision": prec, "n_timed": len(times), "warmup": a.warmup,
                         "fps": bs * len(times) / sum(times),
                         "latency_ms_mean": 1000 * sum(times) / len(times),
                         "latency_ms_p50": 1000 * ts[len(ts) // 2],
                         "latency_ms_p95": 1000 * ts[int(0.95 * (len(ts) - 1))],
                         "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                         "foreign_procs_seen": sorted(foreign), "gpu_util_before": before["util"]})
            print(json.dumps(rows[-1]))
    status = "FINAL_VALID" if (idle_at_start and not contaminated) else "PRELIMINARY_SHARED_GPU"
    result = {"label": a.label, "status": status, "checkpoint": a.checkpoint, "parameters": params,
              "gpu_name": torch.cuda.get_device_name(0), "physical_gpu": a.gpu, "image_size": a.image_size,
              "torch": torch.__version__, "orbit_commit": subprocess.run(
                  ["git", "-C", str(ORBIT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
              "idle_at_start": idle_at_start, "contaminated_by_other_processes": contaminated,
              "note": "synthetic random inputs; model trained for ONE epoch, speed only, not accuracy",
              "rows": rows}
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"{a.label}_{stamp}.json").write_text(json.dumps(result, indent=2))
    with open(out / f"{a.label}_{stamp}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("STATUS", status, "->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
