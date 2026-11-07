#!/usr/bin/env python3
"""Phase 4: build the publication staging tree (``model_artifacts/``) from the inventory + load verification.  Never moves or alters a source file.

  python scripts/artifacts/prepare_hf_release.py --dry-run      # plan only: what would be staged / excluded, and why
  python scripts/artifacts/prepare_hf_release.py --execute      # copy + checksum-verify into the staging directory

Eligibility (all required): role ``best``; origin current or historical; strict checkpoint load verified (VERIFIED_CURRENT_ADAPTER / VERIFIED_LEGACY_ADAPTER);
not a byte-duplicate of another selected file (recorded as an alias instead); not actively written; the run finished (current runs) unless --include-unfinished.
Pretrained backbones are never registered as trained models.  Historical checkpoints that bundle optimizer/scheduler state are exported weights-only (tensors verified
bit-identical to the original; both hashes recorded).  Every absolute source path is removed from the portable configs.
"""
import argparse, csv, datetime as dt, hashlib, json, os, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.artifacts import common as C  # noqa: E402

OK = ("VERIFIED_CURRENT_ADAPTER", "VERIFIED_LEGACY_ADAPTER")
IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def scrub(obj, key=""):
    """Remove source-server absolute paths from a config (replaced by a resolver token or dropped)."""
    if isinstance(obj, dict):
        return {k: scrub(v, k) for k, v in obj.items() if k not in ("root", "clone_dir", "prefix", "run_dir")}
    if isinstance(obj, list):
        return [scrub(v, key) for v in obj]
    if isinstance(obj, str) and (obj.startswith("/") or re.match(r"^[A-Za-z]:\\", obj)):
        return f"${{CDBENCH_ARTIFACTS_DIR}}/external/{Path(obj).name}"
    return obj


def artifact_id(r, run_tag):
    seed = f"seed{r['seed']}" if r.get("seed") is not None else "seedunknown"
    proto = (r.get("dataset_protocol") or "legacy").replace("orbit_v1_", "orbit_v1__", 1).split("__")[0] if r["origin"] == "current" else f"legacy-{r.get('dataset_tag') or 'unknown'}"
    ds = r.get("dataset") or r.get("dataset_tag") or "unknown"
    return f"{r['model_id']}__{ds}__{proto}__{seed}__best" + (f"__{run_tag}" if run_tag else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--execute", action="store_true")
    ap.add_argument("--inventory", default=str(ROOT / "results/reports/all_checkpoint_inventory.json"))
    ap.add_argument("--verification", action="append", help="load-verification JSON (repeatable)")
    ap.add_argument("--staging", default=str(C.STAGING_DIR)); ap.add_argument("--include-unfinished", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=50.0)
    a = ap.parse_args()
    inv = json.loads(Path(a.inventory).read_text())["records"]
    ver = {}
    for vf in a.verification or [str(ROOT / "results/reports/checkpoint_load_verification.json")]:
        for v in json.loads(Path(vf).read_text()):
            ver[v["path"]] = v
    from cdbench.registry import get_spec
    selected, excluded = [], []
    for r in inv:
        why = None
        if r["role"] != "best" or r["origin"] not in ("current", "historical"):
            continue                                                   # not a candidate trained-best record at all
        v = ver.get(r["path"])
        if r.get("actively_written"): why = "actively written (run still training)"
        elif r.get("duplicate_of"): why = f"byte-duplicate of {r['duplicate_of']}"
        elif v is None: why = "no load verification record"
        elif v["checkpoint_status"] not in OK: why = f"{v['checkpoint_status']}: {v.get('error')}"
        elif r["origin"] == "current" and not r.get("run_completed") and not a.include_unfinished: why = f"run status {r.get('run_status')} (not finished)"
        elif not r.get("sha256"): why = "sha256 missing"
        (excluded if why else selected).append((r, v, why))
    # ids
    base = Counter()
    ids = {}
    for r, v, _ in selected:
        tag = Path(r["run_id"] or "").name.split("run_")[-1] if r["origin"] == "current" else None
        ids[r["path"]] = artifact_id(r, None)
        base[ids[r["path"]]] += 1
    for r, v, _ in selected:
        if base[ids[r["path"]]] > 1:                                   # disambiguate by run timestamp (current) or content hash prefix (historical)
            ids[r["path"]] += "__" + (re.sub(r"\D", "", Path(r["run_id"] or "").name.split("run_")[-1]) if r["origin"] == "current" and r.get("run_id") else r["sha256"][:8])
    aliases = defaultdict(list)
    for r in inv:
        if r.get("duplicate_of") and r["role"] == "best":
            aliases[r["duplicate_of"]].append(r["path"])

    total = sum(r["size_bytes"] for r, _, _ in selected)
    print(f"selected {len(selected)} artifacts ({total/1e9:.2f} GB), excluded {len(excluded)}")
    for k, n in Counter((w or "").split(":")[0][:48] for _, _, w in excluded).most_common(12):
        print(f"   excluded x{n}: {k}")
    st = Path(a.staging); st.mkdir(parents=True, exist_ok=True) if a.execute else None
    free = shutil.disk_usage(st if st.exists() else st.parent).free / 1e9
    print(f"staging {st}: free {free:.0f} GB")
    if a.execute and free < a.min_free_gb + total / 1e9:
        sys.exit(f"refusing: need {total/1e9:.1f} GB + {a.min_free_gb} GB headroom, free {free:.0f} GB")

    manifest = []
    import torch, yaml
    for r, v, _ in selected:
        aid = ids[r["path"]]
        spec = get_spec(r["model_id"])
        cur = r["origin"] == "current"
        run_id = (Path(r["run_id"]).name if r.get("run_id") else "unknown").replace("/", "_")
        sub = Path("current" if cur else "historical") / r["model_id"] / (r.get("dataset") or r.get("dataset_tag") or "unknown") / (run_id if cur else Path(r["path"]).parent.parent.name + "__" + Path(r["path"]).stem)
        d = st / sub
        lic = (spec.source or {}).get("license")
        meta = {
            "artifact_id": aid, "model_id": r["model_id"], "architecture_family": spec.family, "model_variant": r.get("model_variant"),
            "origin": r["origin"], "dataset": r.get("dataset") or r.get("dataset_tag"), "dataset_protocol": r.get("dataset_protocol") if cur else f"legacy:{r.get('dataset_tag')}",
            "evaluation_split": r.get("eval_split"), "run_id": r.get("run_id"), "checkpoint_format": r.get("checkpoint_format"),
            "checkpoint_sha256": r["sha256"], "checkpoint_relative_path": str(sub / "weights.pth"), "inference_config_relative_path": str(sub / "inference_config.yaml"),
            "training_config_relative_path": str(sub / "training_config.yaml") if cur else None, "source_git_commit": r.get("git_commit"), "source_git_commit_note": None if cur else "unknown (historical, pre-framework)",
            "adapter_id": v.get("adapter_id"), "environment_id": spec.environment, "input_resolution": [256, 256], "input_channels_per_image": 3,
            "checkpoint_status": v["checkpoint_status"], "preprocessing_status": v.get("preprocessing_status"), "trained_checkpoint": True,
            "benchmark_ready": v.get("forward_status") == "OK" and bool(v.get("finite")), "forward_status_cpu_fp32": v.get("forward_status"),
            "seed": r.get("seed"), "best_epoch": r.get("best_epoch"), "best_val_f1": r.get("best_val_f1"), "saved_threshold": r.get("saved_threshold"),
            "training_precision": r.get("precision_training"), "params_total": v.get("params_total"), "params_trainable": v.get("params_trainable"),
            "run_completed": r.get("run_completed"), "early_stopped": r.get("early_stopped"), "accuracy_leaderboard_eligible": bool(cur and r.get("dataset_protocol")),
            "model_source_license": lic, "redistribution_status": "UNVERIFIED (publish to a private repository only)" if (not lic or str(lic).upper().startswith("UNVERIFIED")) else "per source licence",
            "aliases_identical_files": len(aliases.get(r["path"], [])), "source_path_recorded_in": "all_checkpoint_inventory.csv (server-local path, not part of the package)",
            "original_sha256": r["sha256"], "export": "unmodified copy",
        }
        manifest.append((meta, r, d))
        if a.dry_run:
            print(f"  {aid:90s} {r['size_bytes']/1e6:7.0f} MB  {v['checkpoint_status']}")
            continue
        d.mkdir(parents=True, exist_ok=True)
        src, dst = Path(r["path"]), d / "weights.pth"
        sd_keys = None
        ck = torch.load(src, map_location="cpu", weights_only=True, mmap=True) if not cur else None
        if cur or not isinstance(ck, dict) or not any(k.startswith(("optimizer", "exp_lr", "scheduler")) for k in ck):
            tmp = dst.with_suffix(".part"); shutil.copyfile(src, tmp); os.replace(tmp, dst)
        else:                                                           # historical: weights-only export, tensors verified identical
            _, sd = C.find_state_dict(ck)
            small = {k: ck[k] for k in ck if not k.startswith(("optimizer", "exp_lr", "scheduler", "model_G_state_dict")) and isinstance(ck[k], (int, float, str, bool))}
            tmp = dst.with_suffix(".part"); torch.save({"model": {k: t.clone() for k, t in sd.items()}, "meta": small}, tmp); os.replace(tmp, dst)
            chk = torch.load(dst, map_location="cpu", weights_only=True)["model"]
            assert chk.keys() == sd.keys() and all(torch.equal(chk[k], sd[k]) for k in sd), "weights-only export differs from the original tensors"
            meta["export"] = "weights_only_export: tensors verified bit-identical to the original; optimizer/scheduler state omitted"
        meta["checkpoint_sha256"] = C.sha256_file(dst)
        meta["size_bytes"] = dst.stat().st_size
        if meta["export"] == "unmodified copy":
            assert meta["checkpoint_sha256"] == r["sha256"], f"copy checksum mismatch for {aid}"
        run = Path(r["run_dir"]) if r.get("run_dir") else (C.run_dir_of(src) if cur else None)
        cfg_embedded = torch.load(src, map_location="cpu", weights_only=True, mmap=True).get("config") if cur else None
        icfg = {"schema_version": C.SCHEMA_VERSION, "artifact_id": aid, "model_id": r["model_id"], "adapter": v.get("adapter_id"), "environment_id": spec.environment,
                "input": {"resolution": [256, 256], "channels_per_image": 3, "pair": ["image_t1", "image_t2"], "normalization": {"type": "ImageNet mean/std on [0,1] pixels", **IMAGENET}},
                "output": {"kind": spec.raw.get("output_kind"), "decision": "validation-selected threshold on the change probability", "threshold": r.get("saved_threshold")},
                "weights": {"file": "weights.pth", "sha256": meta["checkpoint_sha256"], "state_dict_key": "model"},
                "model_config": scrub((cfg_embedded or {}).get("model")) if cfg_embedded else None,
                "preprocessing_status": meta["preprocessing_status"], "path_resolver": "relative paths resolve against ${CDBENCH_ARTIFACTS_DIR} (see docs/COVID_SERVER_HANDOFF.md)"}
        (d / "inference_config.yaml").write_text(yaml.safe_dump(icfg, sort_keys=False))
        if cfg_embedded:
            (d / "training_config.yaml").write_text(yaml.safe_dump(scrub(cfg_embedded), sort_keys=False))
        if run:
            m = {}
            for nme in ("best_validation.json", "final_test.json"):
                p = run / "metrics" / nme
                if p.exists():
                    m[nme.split(".")[0]] = json.loads(p.read_text())
            (d / "metrics.json").write_text(json.dumps(m, indent=1))
        (d / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))

    if a.dry_run:
        return
    rows = [m for m, _, _ in manifest]
    (st / "manifest.json").write_text(json.dumps({"schema_version": C.SCHEMA_VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"), "n_artifacts": len(rows), "artifacts": rows}, indent=1, default=str))
    flat = ["artifact_id", "model_id", "origin", "dataset", "dataset_protocol", "checkpoint_status", "benchmark_ready", "best_epoch", "best_val_f1", "size_bytes", "checkpoint_sha256", "checkpoint_relative_path", "redistribution_status"]
    with open(st / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, flat); w.writeheader(); [w.writerow({k: r.get(k) for k in flat}) for r in rows]
    (st / "reports").mkdir(exist_ok=True)
    with open(st / "reports" / "excluded_artifacts.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["path", "model_id", "origin", "reason"]); [w.writerow([r["path"], r["model_id"], r["origin"], why]) for r, _, why in excluded]
    write_readme(st, rows, excluded)
    print(f"staged {len(rows)} artifacts into {st}")


def write_readme(st, rows, excluded):
    cur = [r for r in rows if r["origin"] == "current"]; his = [r for r in rows if r["origin"] == "historical"]
    L = ["---", "license: other", "library_name: pytorch", "tags: [change-detection, remote-sensing, binary-change-detection]", "---", "", "# cd-models checkpoints", "",
         "Binary change-detection weights for the `cd-models` / `cdbench` benchmark (CNN, Transformer, Mamba, edge-aware and foundation-model architectures).",
         "Code: see the GitHub repository named in `releases/covid_benchmark_lock.json`; this repository holds weights, configs and manifests only (no datasets).", "",
         "## Contents", "", f"* **current** ({len(cur)}): trained with the unified `cdbench` benchmark (`orbit_v1` dataset protocols, standardized training), `best.pth` selected by validation F1, threshold stored.",
         f"* **historical** ({len(his)}): trained before the unified benchmark with the original per-model scripts and legacy dataset protocols (e.g. `levir_cd_test_as_val`). **Not** trained under `orbit_v1`; "
         "seed/precision/commit are mostly unknown and recorded as such. Do not merge their accuracy with the `orbit_v1` leaderboard.", "",
         "Each artifact folder: `weights.pth`, `inference_config.yaml`, `metadata.json` (+ `training_config.yaml`, `metrics.json` for current runs). `manifest.json` / `manifest.csv` index everything with SHA256.", "",
         "## Loading", "", "```bash", "python scripts/artifacts/fetch_artifacts.py --lock releases/covid_benchmark_lock.json --dest $CDBENCH_ARTIFACTS_DIR", "```",
         "then build the adapter named in `inference_config.yaml` (environment id given there), load `weights.pth[\"model\"]` with `strict=True`, input 256x256 RGB pairs, ImageNet mean/std.", "",
         "## Status and limitations", "", "* Weights are published privately; **source-code licences of several upstream models are UNVERIFIED** (see `redistribution_status` per artifact). Confirm before making the repository public.",
         f"* {len(excluded)} candidate checkpoints were excluded (unverified load, architecture mismatch, missing dependency, duplicates, runs still training); see `reports/excluded_artifacts.csv`.",
         "* Pretrained backbones (SAM2, VMamba, ViT, ResNet) are not part of this repository; models that need them at training time already contain the fine-tuned weights in the checkpoint, but external initialisation files are not redistributed.",
         "* Citation: cite the original paper of each architecture (see `source`/`paper` in the cd-models registry) and the cd-models repository.", ""]
    (st / "README.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
