"""cdbench command line interface."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from cdbench import __version__


def _die(msg: str, code: int = 2):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def _overrides(args) -> dict:
    from cdbench.configuration.loader import parse_overrides
    ov = parse_overrides(getattr(args, "set", None))
    t = ov.setdefault("training", {})
    for flag, key in (("epochs", "epochs"), ("batch_size", "batch_size"), ("seed", "seed"),
                      ("accumulation_steps", "accumulation_steps"), ("workers", "workers")):
        if getattr(args, flag, None) is not None:
            t[key] = getattr(args, flag)
    if getattr(args, "amp", None):
        t["mixed_precision"] = args.amp
    return ov


def _maybe_dispatch(spec, argv: list[str]) -> None:
    """Re-run this command inside the model's verified conda env when it differs from the current one.
    The current env is taken from the interpreter's prefix (works without `conda activate`)."""
    from pathlib import Path
    prefix = Path(sys.prefix)
    cur = os.environ.get("CONDA_DEFAULT_ENV") or (prefix.name if prefix.parent.name == "envs" else None)
    if not (spec.environment and cur and spec.environment != cur) or os.environ.get("CDBENCH_NO_DISPATCH"):
        return
    print(f"[dispatch] model '{spec.name}' requires env '{spec.environment}' (current: '{cur}')", file=sys.stderr)
    env = dict(os.environ, CDBENCH_NO_DISPATCH="1")
    target = prefix.parent / spec.environment / "bin" / "python" if prefix.parent.name == "envs" else None
    if target is not None and target.exists():     # direct interpreter: no conda activation needed
        sys.exit(subprocess.call([str(target), "-m", "cdbench.cli", *argv], env=env))
    conda = os.environ.get("CONDA_EXE", "conda")
    sys.exit(subprocess.call([conda, "run", "--no-capture-output", "-n", spec.environment, "python", "-m", "cdbench.cli", *argv], env=env))


# ---------------------------------------------------------------- commands
def cmd_doctor(a):
    from cdbench.utils.env import environment_info, git_info
    from cdbench.utils.paths import legacy_root, repo_root
    info = environment_info()
    print(f"cdbench {__version__}\nrepo        {repo_root()}\nlegacy root {legacy_root()}\ngit         {git_info(repo_root())}")
    for k in ("python", "torch", "cuda_runtime", "cuda_available", "gpu_count", "conda_env"):
        print(f"{k:<12}{info.get(k)}")
    for i, g in enumerate(info.get("gpus", [])):
        print(f"  gpu{i}: {g}")
    if info.get("cuda_available"):
        import torch
        try:
            x = torch.randn(8, 8, device="cuda", requires_grad=True)
            (x @ x).sum().backward()
            print("gpu forward/backward: OK")
        except Exception as e:
            print(f"gpu forward/backward: FAILED ({e})")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        print("nvidia-smi (shared GPUs: check utilisation before launching):\n" + "\n".join("  " + l for l in out.splitlines()))
    except Exception:
        print("nvidia-smi unavailable")


def cmd_models(a):
    from cdbench.registry import get_spec, load_specs
    if a.models_cmd == "list":
        specs = load_specs()
        print(f"{'model':<28}{'family':<12}{'status':<18}{'env':<18}source")
        for s in sorted(specs.values(), key=lambda s: (s.family, s.name)):
            if a.family and s.family != a.family:
                continue
            if a.category and a.category not in s.categories:
                continue
            print(f"{s.name:<28}{s.family:<12}{s.status:<18}{s.environment:<18}{s.source.get('url', '-')}")
    else:
        s = get_spec(a.model)
        print(json.dumps(s.raw, indent=2, default=str))


def cmd_datasets(a):
    from cdbench.configuration.loader import dataset_block_reason, load_dataset_config, protocol_set_members
    from cdbench.data.audit import audit_manifest
    from cdbench.data.manifest import ManifestSet
    from cdbench.data.prepare import prepare_dataset
    from cdbench.engine.pipeline import manifest_dir_for
    from cdbench.utils.paths import repo_root
    pset = getattr(a, "protocol", None)
    names = (protocol_set_members(pset) if pset
             else sorted(p.stem for p in (repo_root() / "configs" / "datasets").glob("*.yaml")))
    if a.datasets_cmd == "list":
        for n in names:
            d = load_dataset_config(n, protocol_set=pset)
            md = manifest_dir_for({"dataset": d})
            state = "manifest ready" if (md / "split_manifest.json").exists() else "not prepared"
            audit = md / "audit.json"
            st = json.loads(audit.read_text())["status"] if audit.exists() else "not audited"
            print(f"{n:<16}{d['protocol_id']:<40}{state:<16}audit: {st}" + ("   [BLOCKED]" if dataset_block_reason(d) else ""))
        return
    targets = names if getattr(a, "all", False) else [a.dataset]
    for n in targets:
        if n is None:
            _die("give --dataset NAME or --all")
        d = load_dataset_config(n, protocol_set=pset)
        cfg = {"dataset": d}
        why = dataset_block_reason(d)
        if why:
            print(f"{n}: BLOCKED under {pset or 'this config'} - {why}")
            continue
        if a.datasets_cmd == "prepare":
            try:
                ms = prepare_dataset(cfg, force=a.force)
                print(f"{n}: wrote {ms.directory} counts={ms.meta['counts']} hash={ms.manifest_hash()[:12]}")
            except (PermissionError, FileExistsError, FileNotFoundError) as e:
                print(f"{n}: NOT prepared - {type(e).__name__}: {e}")
        else:
            md = manifest_dir_for(cfg)
            if not (md / "split_manifest.json").exists():
                print(f"{n}: no manifest ({md}); run 'cdbench datasets prepare --dataset {n}'")
                continue
            ms = ManifestSet.load(md)
            rep = audit_manifest(ms, d.get("mask_encoding", "0_255"), max_samples=a.sample, out_path=md / "audit.json")
            print(f"{n}: {rep['status']}  counts={ms.meta['counts']}  problems={rep['problems'][:3]} leakage={rep['leakage']}")


def _build(a, protocol_default="standardized"):
    from cdbench.configuration.loader import resolve_run_config
    from cdbench.registry import build_adapter, get_spec
    spec = get_spec(a.model)
    if spec.status in ("SOURCE_UNVERIFIED", "ENV_BLOCKED"):
        _die(f"model '{a.model}' is {spec.status}: {spec.notes}", 3)
    if spec.datasets and a.dataset not in spec.datasets:
        _die(f"model '{a.model}' does not support dataset '{a.dataset}' (supported: {spec.datasets})")
    from cdbench.configuration.loader import DatasetBlockedError
    try:
        cfg = resolve_run_config(a.model, a.dataset, protocol=getattr(a, "protocol", protocol_default), overrides=_overrides(a))
    except DatasetBlockedError as e:
        _die(str(e), 3)
    return spec, cfg, build_adapter(cfg)


def cmd_train(a):
    from cdbench.engine.pipeline import execute_run
    from cdbench.registry import get_spec
    _maybe_dispatch(get_spec(a.model), sys.argv[1:])      # before any model-specific import
    spec, cfg, adapter = _build(a)
    if a.smoke_batches:
        cfg["smoke"] = True
    if spec.status != "READY" and not a.allow_unready:
        print(f"warning: model status is {spec.status}; result will be labelled accordingly", file=sys.stderr)
    if a.devices and len(a.devices.split(",")) > 1:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.devices)
        rest = [x for x in sys.argv[1:]]
        i = rest.index("--devices")
        del rest[i:i + 2]
        sys.exit(subprocess.call(["torchrun", f"--nproc_per_node={len(a.devices.split(','))}", "-m", "cdbench.cli", *rest, "--device", "cuda"], env=env))
    summary = execute_run(cfg, adapter, family=spec.family, device=a.device, allow_known_leakage=a.allow_known_leakage,
                          max_train_batches=a.smoke_batches, max_val_batches=a.smoke_batches,
                          max_test_batches=a.smoke_batches, save_predictions=a.save_predictions)
    print(json.dumps(summary, indent=2))


def cmd_resume(a):
    from cdbench.engine.pipeline import manifest_dir_for, finish_run, train_guarded
    from cdbench.engine.run import find_run
    from cdbench.data.manifest import ManifestSet
    from cdbench.registry import build_adapter
    run = find_run(a.run)
    cfg = run.read_config()
    from cdbench.registry import get_spec
    _maybe_dispatch(get_spec(cfg["model"]["name"]), sys.argv[1:])
    adapter = build_adapter(cfg)
    ms = ManifestSet.load(manifest_dir_for(cfg))
    train_guarded(cfg, adapter, run, ms, resume=True, device=a.device)
    print(json.dumps(finish_run(cfg, adapter, run, ms, device=a.device), indent=2))


def cmd_test(a):
    from cdbench.engine.pipeline import retest_run
    from cdbench.registry import build_adapter
    if a.run:
        from cdbench.engine.run import find_run
        from cdbench.registry import get_spec
        _maybe_dispatch(get_spec(find_run(a.run).read_config()["model"]["name"]), sys.argv[1:])
        res = retest_run(a.run, build_adapter, device=a.device, checkpoint=a.checkpoint, save_predictions=a.save_predictions)
    else:
        if not (a.model and a.dataset and a.checkpoint):
            _die("use --run RUN_ID, or --model, --dataset and --checkpoint")
        from cdbench.configuration.loader import resolve_run_config
        from cdbench.data.manifest import ManifestSet
        from cdbench.engine.checkpoint import load_checkpoint
        from cdbench.engine.pipeline import manifest_dir_for
        from cdbench.engine.run import RunDir
        from cdbench.engine.tester import run_test
        ck = load_checkpoint(Path(a.checkpoint))
        cfg = ck.get("config") or resolve_run_config(a.model, a.dataset)  # config comes from checkpoint metadata when present
        ms = ManifestSet.load(manifest_dir_for(cfg))
        out = Path(a.output) if a.output else Path(a.checkpoint).parent.parent / "retest"
        rd = RunDir(out); [d.mkdir(parents=True, exist_ok=True) for d in (rd.metrics, rd.path / "predictions")]
        res = run_test(cfg, build_adapter(cfg), rd, ms, device=a.device, checkpoint=Path(a.checkpoint))
    print(json.dumps({k: res[k] for k in ("precision", "recall", "f1", "iou", "oa", "bf1", "threshold", "n_samples")}, indent=2))


def cmd_runs(a):
    from cdbench.engine.run import find_run
    from cdbench.utils.io import read_json
    from cdbench.utils.paths import experiments_root
    if a.runs_cmd == "list":
        print(f"{'run_id':<64}{'status':<14}{'ep':<5}{'F1':<10}{'reported split'}")
        for d in sorted(experiments_root().glob("*/*/*/run_*")):
            if not (d / ".cdbench_run").exists():
                continue
            m = read_json(d / "run_manifest.json") if (d / "run_manifest.json").exists() else {}
            s = read_json(d / "summary.json") if (d / "summary.json").exists() else {}
            res = s.get("test") or s.get("validation") or {}
            f1 = res.get("f1")
            split = "" if f1 is None else ("test" if s.get("test") else "VALIDATION (no independent test)")
            print(f"{d.parents[1].name + '__' + d.parents[0].name + '__' + d.name:<64}{m.get('status', '?'):<14}{m.get('epochs_completed', ''):<5}{'' if f1 is None else format(f1, '.4f'):<10}{split}")
    else:
        r = find_run(a.run)
        print(json.dumps(r.read_manifest(), indent=2, default=str))


def cmd_leaderboard(a):
    from cdbench.reporting.leaderboard import build_leaderboard, collect_runs, render_text
    rows = collect_runs()
    print(render_text(build_leaderboard(rows, dataset=None if a.all else a.dataset, sort=a.sort, category=a.category)))
    if a.category:   # also (re)write the per-category artifacts: only completed, non-smoke runs
        from cdbench.reporting.leaderboard import export_category
        n = export_category(rows, a.category, Path(f"results/leaderboards/{a.category}.csv"), Path(f"results/leaderboards/{a.category}.tex"),
                            Path(f"results/reports/{a.category}_comparison.md"))
        print(f"wrote results/leaderboards/{a.category}.csv|.tex and results/reports/{a.category}_comparison.md ({n} rows)")


def cmd_figures(a):
    from cdbench.reporting.figures import make_figures
    doc = make_figures(a.runs, Path(a.out), per_category=a.per_category, seed=a.seed, device=a.device)
    print(f"wrote {len(doc['figures'])} figures + selection.json to {a.out}")
    for cat, ids in doc["selection"].items():
        print(f"  {cat:<24}{ids if ids else '(no qualifying sample)'}")


def cmd_results(a):
    from cdbench.reporting.leaderboard import build_leaderboard, collect_runs, export_csv, export_latex
    rows = collect_runs() if a.results_cmd == "export" else []
    if a.results_cmd == "index-historical":
        from cdbench.reporting.historical import build_index
        rows = build_index()
        from collections import Counter
        print(f"indexed {len(rows)} legacy (model, dataset) result directories: {dict(Counter(r['status'] for r in rows))}")
        print("wrote results/historical/index.csv (legacy protocols; NOT comparable with standardized runs)")
        return
    out = Path(a.output) if a.output else Path("results/leaderboards") / f"leaderboard.{a.format}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.format == "csv":
        export_csv(rows, out)
    else:
        out.write_text(export_latex(build_leaderboard(rows)))
    print(f"wrote {out}")


def cmd_setup(a):
    sys.exit(subprocess.call([sys.executable, str(Path(__file__).resolve().parents[2] / "scripts" / "validate_install.py")]))


def cmd_benchmark(a):
    if a.config:       # model x dataset x seed TRAINING matrix (unchanged)
        from cdbench.engine.benchmark import run_benchmark
        run_benchmark(Path(a.config), dry_run=a.dry_run, device=a.device)
        return
    _cmd_inference_benchmark(a)


def _csv_ints(text) -> list[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


def _cmd_inference_benchmark(a):
    """Fair, GPU-isolated inference speed / memory benchmark (never starts on a busy GPU)."""
    from cdbench.inference_benchmark.runner import BenchConfig, run_inference_benchmark
    models = [m for x in (a.model or []) for m in x.split(",") if m]
    cfg = BenchConfig(
        models=models or None, all_ready=a.all_ready, gpu=str(a.gpu),
        batch_sizes=_csv_ints(a.batch_sizes) if a.batch_sizes else [a.batch_size],
        precisions=[p for x in a.precision for p in x.split(",") if p], warmup=a.warmup, iterations=a.iterations, trials=a.trials,
        seed=a.seed, wait_for_idle=a.wait_for_idle, idle_stability=a.idle_stability, poll_interval=a.poll_interval,
        max_wait_minutes=a.max_wait_minutes, profile_memory=a.profile_memory, profile_flops=a.profile_flops, end_to_end=a.end_to_end,
        output_dir=a.output_dir, dry_run=a.dry_run, resume=a.resume, dataset=a.dataset, inputs=a.inputs, checkpoint=a.checkpoint,
        cooldown_s=a.cooldown, smoke=a.smoke, artifacts_file=a.artifacts_file)
    res = run_inference_benchmark(cfg)
    if res.get("session_dir"):
        print(f"session: {res['session_dir']}  status: {res['status']}")
    sys.exit(res["exit_code"])


def cmd_reproduce(a):
    from cdbench.engine.benchmark import reproduce
    reproduce(a.run, execute=a.execute, device=a.device)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cdbench", description="Unified binary change detection benchmark.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="print environment, GPU and repository diagnostics").set_defaults(f=cmd_doctor)

    m = sub.add_parser("models", help="list / inspect registered models")
    ms = m.add_subparsers(dest="models_cmd", required=True)
    ml = ms.add_parser("list"); ml.add_argument("--family"); ml.add_argument("--category", help="e.g. edge_aware, foundation, mamba")
    mi = ms.add_parser("inspect"); mi.add_argument("--model", required=True)
    m.set_defaults(f=cmd_models)

    d = sub.add_parser("datasets", help="list / prepare manifests / audit integrity")
    ds = d.add_subparsers(dest="datasets_cmd", required=True)
    dl = ds.add_parser("list"); dl.add_argument("--protocol", choices=["orbit_v1"], help="list the dataset configs of this protocol set")
    dp = ds.add_parser("prepare"); dp.add_argument("--dataset"); dp.add_argument("--all", action="store_true"); dp.add_argument("--force", action="store_true")
    dp.add_argument("--protocol", choices=["orbit_v1"], help="use the dataset configs of this protocol set")
    da = ds.add_parser("audit"); da.add_argument("--dataset"); da.add_argument("--all", action="store_true")
    da.add_argument("--protocol", choices=["orbit_v1"], help="use the dataset configs of this protocol set")
    da.add_argument("--sample", type=int, default=None, help="audit only the first N samples per split (result is PASS_PARTIAL, not accepted for training)")
    d.set_defaults(f=cmd_datasets)

    def common(sp):
        sp.add_argument("--device", default="cuda:0")
        sp.add_argument("--devices", help="comma list of GPU ids; >1 launches torchrun DDP")
        sp.add_argument("--epochs", type=int); sp.add_argument("--batch-size", dest="batch_size", type=int)
        sp.add_argument("--accumulation-steps", dest="accumulation_steps", type=int)
        sp.add_argument("--workers", type=int); sp.add_argument("--seed", type=int)
        sp.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"])
        sp.add_argument("--set", action="append", metavar="KEY=VAL", help="override any resolved config value, e.g. training.optimizer.lr=3e-4")

    t = sub.add_parser("train", help="train, validate every epoch, then run the final test once")
    t.add_argument("--model", required=True); t.add_argument("--dataset", required=True)
    t.add_argument("--protocol", choices=["standardized", "native", "orbit_v1"], default="standardized",
                   help="standardized | native (the model's own recipe) | orbit_v1 (versioned dataset protocol: fixed splits/preprocessing + the standardized 200-epoch recipe)")
    t.add_argument("--allow-known-leakage", action="store_true", help="permit datasets whose audit found documented leakage (run is flagged)")
    t.add_argument("--allow-unready", action="store_true"); t.add_argument("--save-predictions", action="store_true")
    t.add_argument("--smoke-batches", type=int, help="limit every loop to N batches; marks the run as smoke (never ranked)")
    common(t); t.set_defaults(f=cmd_train)

    r = sub.add_parser("resume", help="resume an interrupted run from latest.pth"); r.add_argument("--run", required=True)
    r.add_argument("--device", default="cuda:0"); r.set_defaults(f=cmd_resume)

    te = sub.add_parser("test", help="re-evaluate the test split with best.pth and its stored threshold")
    te.add_argument("--run"); te.add_argument("--model"); te.add_argument("--dataset"); te.add_argument("--checkpoint"); te.add_argument("--output")
    te.add_argument("--device", default="cuda:0"); te.add_argument("--save-predictions", action="store_true"); te.set_defaults(f=cmd_test)

    ru = sub.add_parser("runs", help="list / inspect runs")
    rs = ru.add_subparsers(dest="runs_cmd", required=True); rs.add_parser("list")
    ri = rs.add_parser("inspect"); ri.add_argument("--run", required=True); ru.set_defaults(f=cmd_runs)

    fg = sub.add_parser("figures", help="standardised qualitative comparison figures for completed runs (test split)")
    fg.add_argument("--runs", nargs="+", required=True, help="run ids/paths; the first is the reference model for sample selection")
    fg.add_argument("--out", default="results/figures/edge_aware"); fg.add_argument("--per-category", type=int, default=1)
    fg.add_argument("--seed", type=int, default=0); fg.add_argument("--device", default="cuda:0"); fg.set_defaults(f=cmd_figures)

    lb = sub.add_parser("leaderboard", help="ranked tables of completed, comparable runs")
    lb.add_argument("--dataset"); lb.add_argument("--all", action="store_true")
    lb.add_argument("--sort", default="f1", choices=["f1", "iou", "bf1", "precision", "recall", "oa", "params", "fps", "memory"]); lb.add_argument("--category", help="e.g. edge_aware / mamba / cnn / transformer / foundation"); lb.set_defaults(f=cmd_leaderboard)

    re_ = sub.add_parser("results", help="export results")
    res = re_.add_subparsers(dest="results_cmd", required=True)
    res.add_parser("index-historical", help="index legacy CD-Models results (read-only) into results/historical/index.csv")
    ex = res.add_parser("export"); ex.add_argument("--format", choices=["csv", "latex"], required=True); ex.add_argument("--output")
    re_.set_defaults(f=cmd_results)

    bm = sub.add_parser("benchmark", help="with --config: model x dataset x seed training matrix (use --dry-run first); "
                                          "without it: fair GPU-isolated INFERENCE speed/memory benchmark (--model/--all-ready)")
    bm.add_argument("--config", help="training-matrix config (legacy mode); omit for the inference benchmark")
    bm.add_argument("--dry-run", action="store_true", help="print the plan and the GPU eligibility verdict; start nothing")
    bm.add_argument("--device", default="cuda:0", help="training-matrix mode only; the inference benchmark selects its GPU with --gpu")
    g = bm.add_argument_group("inference benchmark")
    g.add_argument("--model", nargs="+", help="one or more model names (or comma lists)"); g.add_argument("--all-ready", action="store_true")
    g.add_argument("--gpu", default="auto", help="'auto' or a CUDA device index (as seen under CUDA_VISIBLE_DEVICES)")
    g.add_argument("--batch-size", dest="batch_size", type=int, default=1); g.add_argument("--batch-sizes", help="comma list, e.g. 1,2,4,8")
    g.add_argument("--precision", nargs="+", default=["fp32"], help="fp32 (primary), fp16, bf16; may be a comma list")
    g.add_argument("--warmup", type=int, default=50); g.add_argument("--iterations", type=int, default=200)
    g.add_argument("--trials", type=int, default=3); g.add_argument("--seed", type=int, default=0)
    g.add_argument("--wait-for-idle", action="store_true", help="poll until the GPU is idle instead of exiting with GPU_BUSY")
    g.add_argument("--idle-stability", type=float, default=60.0, help="seconds the GPU must stay idle before measuring")
    g.add_argument("--poll-interval", type=float, default=30.0); g.add_argument("--max-wait-minutes", type=float, default=120.0)
    g.add_argument("--profile-memory", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--profile-flops", action="store_true"); g.add_argument("--end-to-end", action="store_true")
    g.add_argument("--output-dir", help="default: results/inference_benchmarks"); g.add_argument("--resume", metavar="SESSION_ID")
    g.add_argument("--dataset", default="levir_plus", help="only selects the model config / checkpoint lookup (input is always 256x256)")
    g.add_argument("--inputs", choices=["synthetic", "real"], default="synthetic")
    g.add_argument("--checkpoint", default="auto", help="auto (newest completed run), none (untrained), or a path (single model)")
    g.add_argument("--cooldown", type=float, default=5.0, help="seconds between workers")
    g.add_argument("--artifacts-file", help="JSON list of per-artifact candidates (label, model_name, dataset, checkpoint, checkpoint_sha256): benchmark exactly these trained checkpoints")
    g.add_argument("--smoke", action="store_true", help="allow fewer warm-ups/iterations/trials; the session is labelled and never ranked")
    bm.set_defaults(f=cmd_benchmark)

    rp = sub.add_parser("reproduce", help="rebuild the command / config of a finished run")
    rp.add_argument("--run", required=True); rp.add_argument("--execute", action="store_true"); rp.add_argument("--device", default="cuda:0")
    rp.set_defaults(f=cmd_reproduce)

    se = sub.add_parser("setup", help="installation checks"); ses = se.add_subparsers(dest="setup_cmd", required=True)
    ses.add_parser("verify"); se.set_defaults(f=cmd_setup)

    a = p.parse_args(argv)
    try:
        a.f(a)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        _die(f"{type(e).__name__}: {e}", 1)


if __name__ == "__main__":
    main()
