#!/usr/bin/env python3
"""Phase 3/5: verify that each trained checkpoint really loads into a registered model implementation.

  python scripts/artifacts/verify_checkpoints.py [--inventory results/reports/all_checkpoint_inventory.json] [--roles best] [--device cpu]

For every selected checkpoint: build the adapter (current runs: from the config embedded in the checkpoint; historical files: from the registry's
default config for the inferred model), compare key sets and shapes EXACTLY (no strict=False), load with strict=True, switch to eval, run a 256x256
bi-temporal forward pair, check finiteness and output shape, record parameter counts.  A bare key-prefix difference (``module.`` ...) is classified
CONVERSION_REQUIRED, not silently fixed.  Runs each environment's models in that environment's interpreter.  GPU use needs an explicit --device and
must respect the shared-GPU policy (default: CPU; a model whose CPU forward needs CUDA is reported as such, its weight load is still verified).
Source checkpoints are only read.
"""
import argparse, csv, json, os, subprocess, sys, tempfile, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
CONDA_ENVS = Path(os.environ.get("CDBENCH_CONDA_ENVS", "/marc-home/dinethp/miniforge3/envs"))
PREFIXES = ("module.", "model.", "net.", "_orig_mod.")
FIELDS = ["path", "model_id", "origin", "environment", "checkpoint_status", "adapter_id", "n_ckpt_tensors", "n_model_tensors", "missing", "unexpected", "shape_mismatch",
          "missing_examples", "unexpected_examples", "strict_load", "forward_status", "output_shape", "finite", "params_total", "params_trainable", "needs_cuda_extension",
          "preprocessing_status", "materialised_expanded", "error", "seconds"]


def verify_one(rec: dict, device: str) -> dict:
    import torch
    from cdbench.configuration.loader import resolve_run_config
    from cdbench.registry import build_adapter, get_spec
    t0 = time.time()
    out = {k: None for k in FIELDS}
    out.update(path=rec["path"], model_id=rec["model_id"], origin=rec["origin"], checkpoint_status="UNVERIFIED")
    if not rec.get("model_id"):
        out.update(checkpoint_status="METADATA_INCOMPLETE", error="model identity not established (no registry match)"); return out
    spec = get_spec(rec["model_id"]); out["environment"] = spec.environment
    out["preprocessing_status"] = "VERIFIED" if rec["origin"] == "current" else "UNVERIFIED"
    try:
        ck = torch.load(rec["path"], map_location="cpu", weights_only=True)
    except Exception as e:
        out.update(checkpoint_status="UNVERIFIED", error=f"restricted load failed: {type(e).__name__}: {str(e)[:150]}"); return out
    sd = ck.get("model") if isinstance(ck, dict) else None
    if sd is None and isinstance(ck, dict):
        from cdbench.artifacts.common import find_state_dict
        _, sd = find_state_dict(ck)
    if not sd:
        out.update(checkpoint_status="METADATA_INCOMPLETE", error="no state dict found in checkpoint"); return out
    try:
        cfg = ck["config"] if isinstance(ck.get("config"), dict) else resolve_run_config(rec["model_id"], "dsifn", protocol="orbit_v1",
                                                                                          overrides={"training": {"workers": 0, "tensorboard": False}})
        ad = build_adapter(cfg); out["adapter_id"] = f"{type(ad).__module__}.{type(ad).__name__}"
        model = ad.build_model(cfg)
    except (ImportError, ModuleNotFoundError) as e:
        out.update(checkpoint_status="MISSING_DEPENDENCY", error=f"{type(e).__name__}: {str(e)[:200]}"); return out
    except Exception as e:
        needs = any(t in str(e).lower() for t in ("needs cuda", "active drivers", "no cuda", "cuda is not available", "triton"))
        out.update(checkpoint_status="UNVERIFIED", needs_cuda_extension=needs or None,
                   error=("adapter build requires CUDA (pending verification on a policy-approved GPU): " if needs else "adapter build failed: ") + f"{type(e).__name__}: {str(e)[:160]}"); return out
    ms = model.state_dict()
    miss = sorted(set(ms) - set(sd)); unexp = sorted(set(sd) - set(ms))
    shape_bad = [k for k in set(ms) & set(sd) if tuple(ms[k].shape) != tuple(sd[k].shape)]
    out.update(n_ckpt_tensors=len(sd), n_model_tensors=len(ms), missing=len(miss), unexpected=len(unexp), shape_mismatch=len(shape_bad),
               missing_examples=";".join(miss[:3]), unexpected_examples=";".join(unexp[:3]))
    if miss or unexp or shape_bad:
        for pre in PREFIXES:                                   # transparent, reported prefix difference only
            if unexp and all(k.startswith(pre) for k in unexp) and {k[len(pre):] for k in sd} == set(ms):
                out.update(checkpoint_status="CONVERSION_REQUIRED", error=f"checkpoint keys carry the prefix {pre!r}; no other difference"); return out
        out.update(checkpoint_status="ARCHITECTURE_MISMATCH" if (shape_bad or (len(miss) + len(unexp)) > 0) else "UNVERIFIED",
                   error=f"{len(miss)} missing, {len(unexp)} unexpected, {len(shape_bad)} shape-mismatched tensors; strict load refused"); return out
    from cdbench.artifacts.common import load_state_strict
    info = load_state_strict(model, sd); out["strict_load"] = True; out["materialised_expanded"] = info["materialised_expanded_tensors"]
    out["checkpoint_status"] = "VERIFIED_CURRENT_ADAPTER" if rec["origin"] == "current" else "VERIFIED_LEGACY_ADAPTER"
    out["params_total"] = sum(p.numel() for p in model.parameters()); out["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.eval().to(device)
    try:
        g = torch.Generator().manual_seed(0)
        x1 = torch.randn(1, 3, 256, 256, generator=g).to(device); x2 = torch.randn(1, 3, 256, 256, generator=g).to(device)
        with torch.no_grad():
            lg = ad.get_prediction_logits(ad.forward(model, x1, x2))
        out.update(forward_status="OK", output_shape=str(list(lg.shape)), finite=bool(torch.isfinite(lg).all()))
        if tuple(lg.shape) != (1, 1, 256, 256) or not out["finite"]:
            out["forward_status"] = "BAD_OUTPUT"
        out["needs_cuda_extension"] = False
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        cuda_only = any(t in (str(e) + traceback.format_exc()).lower() for t in ("selective_scan", "cuda", "mamba_ssm", "triton"))
        out.update(forward_status="NEEDS_CUDA" if cuda_only and device == "cpu" else "FAILED", needs_cuda_extension=bool(cuda_only), error=msg)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def worker(a):
    recs = json.loads(Path(a.records).read_text())
    res = []
    for r in recs:
        try:
            res.append(verify_one(r, a.device))
        except BaseException as e:
            res.append({**{k: None for k in FIELDS}, "path": r["path"], "model_id": r.get("model_id"), "origin": r.get("origin"), "checkpoint_status": "UNVERIFIED",
                        "error": f"{type(e).__name__}: {str(e)[:200]}"})
        print(f"  {res[-1]['checkpoint_status']:26s} {Path(r['path']).parent.parent.name}/{Path(r['path']).parent.name}/{Path(r['path']).name}", flush=True)
    Path(a.out).write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventory", default=str(ROOT / "results/reports/all_checkpoint_inventory.json"))
    ap.add_argument("--roles", default="best"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default=str(ROOT / "results/reports")); ap.add_argument("--only", help="substring filter on path")
    ap.add_argument("--fresh", action="store_true", help="ignore the journal"); ap.add_argument("--worker", action="store_true"); ap.add_argument("--records"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    inv = json.loads(Path(a.inventory).read_text())["records"]
    roles = set(a.roles.split(","))
    sel = [r for r in inv if r["role"] in roles and r["origin"] in ("current", "historical") and not r.get("duplicate_of") and not r.get("actively_written")
           and (not a.only or a.only in r["path"])]
    from cdbench.registry import get_spec
    by_env: dict[str, list] = {}
    for r in sel:
        env = get_spec(r["model_id"]).environment if r.get("model_id") else "cdbench"
        by_env.setdefault(env, []).append(r)
    allres = []
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    journal = out / "checkpoint_load_verification.journal.jsonl"          # one JSON line per finished checkpoint; a rerun continues where it stopped
    done = {}
    if journal.exists() and not a.fresh:
        for line in journal.read_text().splitlines():
            try:
                j = json.loads(line); done[(j["path"], j.get("_sha"))] = j
            except Exception:
                pass
    sha_of = {r["path"]: r.get("sha256") for r in sel}
    for env, recs in by_env.items():
        py = CONDA_ENVS / env / "bin" / "python"
        if not py.exists():
            allres += [{**{k: None for k in FIELDS}, "path": r["path"], "model_id": r.get("model_id"), "origin": r["origin"], "environment": env,
                        "checkpoint_status": "MISSING_DEPENDENCY", "error": f"environment {env} not found at {py}"} for r in recs]; continue
        print(f"[{env}] {len(recs)} checkpoints (one fresh process each: upstream repositories share generic top-level package names)", flush=True)
        env_vars = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CDBENCH_NO_DISPATCH="1")
        if a.device == "cpu":
            env_vars["CUDA_VISIBLE_DEVICES"] = ""
        for r in recs:
            key = (r["path"], sha_of.get(r["path"]))
            if key in done:
                allres.append({k: v for k, v in done[key].items() if k != "_sha"}); continue
            tmp = Path(tempfile.mkdtemp(prefix="verify_ck_"))
            (tmp / "in.json").write_text(json.dumps([r]))
            subprocess.run([str(py), __file__, "--worker", "--records", str(tmp / "in.json"), "--out", str(tmp / "out.json"), "--device", a.device], env=env_vars, check=False)
            allres += json.loads((tmp / "out.json").read_text()) if (tmp / "out.json").exists() else [
                {**{k: None for k in FIELDS}, "path": r["path"], "model_id": r.get("model_id"), "origin": r["origin"], "environment": env, "checkpoint_status": "UNVERIFIED",
                 "error": "verification process crashed before writing a result"}]
            with open(journal, "a") as jf:
                jf.write(json.dumps({**allres[-1], "_sha": sha_of.get(r["path"])}) + "\n")
            print(f"  {allres[-1]['checkpoint_status']:26s} {r['path'].split('/hsi/')[-1][:95]}", flush=True)
    with open(out / "checkpoint_load_verification.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); [w.writerow({k: r.get(k) for k in FIELDS}) for r in allres]
    (out / "checkpoint_load_verification.json").write_text(json.dumps(allres, indent=1))
    from collections import Counter
    print(Counter(r["checkpoint_status"] for r in allres))


if __name__ == "__main__":
    main()
