#!/usr/bin/env python3
"""Phase 2: inventory every model-weight file under the authorised research storage (read-only).

  python scripts/artifacts/inventory_checkpoints.py [--no-hash] [--hash-workers 4] [--root DIR ...]

Writes results/reports/all_checkpoint_inventory.{csv,json} and docs/CHECKPOINT_INVENTORY.md.  SHA256 values are cached (resumable);
checkpoint contents are inspected with weights_only=True only.  Values inferred from paths are flagged ``*_inferred``.
"""
import argparse, csv, datetime as dt, json, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.artifacts import common as C  # noqa: E402
from cdbench.registry import load_specs  # noqa: E402

FIELDS = ["path", "size_bytes", "sha256", "mtime", "origin", "role", "model_id", "model_id_inferred", "architecture_family", "model_variant",
          "checkpoint_format", "dataset", "dataset_tag", "dataset_protocol", "train_split", "val_split", "eval_split", "seed", "epoch", "best_epoch",
          "best_val_f1", "saved_threshold", "precision_training", "config_path", "git_commit", "python", "torch", "environment_id", "params_total",
          "state_dict_elements", "trainable_params", "load_status", "load_error", "run_id", "run_status", "run_completed", "early_stopped",
          "actively_written", "duplicate_of", "group", "n_in_group", "keyset_fingerprint", "embedded_config", "notes"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", action="append", help="override discovery roots (repeatable)")
    ap.add_argument("--no-hash", action="store_true"); ap.add_argument("--hash-roles", default="best", help="comma list of roles to hash (default: best = the only publishable role); others are inventoried but not hashed")
    ap.add_argument("--hash-workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "reports"))
    a = ap.parse_args()
    specs = load_specs(); names = sorted(specs)
    files = C.discover([Path(r) for r in a.root] if a.root else None)
    print(f"{len(files)} candidate weight files, {sum(f.stat().st_size for f in files)/1e9:.1f} GB", flush=True)

    with ThreadPoolExecutor(8) as ex:
        insp = dict(zip(map(str, files), ex.map(C.inspect_checkpoint, files)))
    print("inspected", flush=True)
    if a.no_hash:
        digests = {str(f): None for f in files}
    else:
        t0 = time.time()
        hroles = set(a.hash_roles.split(","))
        todo = [f for f in files if C.classify_role(f) in hroles]
        todo.sort(key=lambda f: ("cd-models/experiments/" not in f.as_posix(), f.stat().st_size))          # current runs first, small files first
        print(f"hashing {len(todo)} files with role in {sorted(hroles)} ({sum(f.stat().st_size for f in todo)/1e9:.1f} GB); the other {len(files)-len(todo)} files are not hashed", flush=True)
        digests = {str(f): None for f in files}
        digests.update(C.hash_many(todo, a.hash_workers, lambda d, n, p: print(f"  sha256 {d}/{n} {time.time()-t0:.0f}s", flush=True) if d % 5 == 0 or d == n else None))

    now = time.time()
    rows = []
    for f in files:
        st, ins = f.stat(), insp[str(f)]
        role = C.classify_role(f)
        run = C.run_dir_of(f)
        sc = ins.get("scalars", {}) or {}
        meta = sc.get("meta", {}) if isinstance(sc.get("meta"), dict) else {}
        r = {k: None for k in FIELDS}
        r.update(path=str(f), size_bytes=st.st_size, sha256=digests.get(str(f)), mtime=dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                 role=role, checkpoint_format=("pytorch_" + (ins.get("state_key") and "state_dict_in_" + ins["state_key"] or ins.get("container", "unknown")))
                 if ins["load_status"] == "RESTRICTED_OK" else f.suffix.lstrip("."), load_status=ins["load_status"], load_error=ins.get("load_error"),
                 state_dict_elements=ins.get("n_params"), keyset_fingerprint=ins.get("keyset_fingerprint"), embedded_config=bool(ins.get("embedded_config")))
        notes = []
        in_cur = "cd-models/experiments/" in f.as_posix() and run is not None
        if in_cur:
            pv = C.run_provenance(run)
            cs = ins.get("config_subset") or {}
            r.update(origin="current", model_id=pv["model_id"], dataset=pv["dataset"], dataset_protocol=pv["dataset_protocol"], seed=pv["seed"],
                     epoch=meta.get("epoch"), best_epoch=pv["best_epoch"], best_val_f1=meta.get("val_f1") if role == "best" else pv["best_val_f1"],
                     saved_threshold=meta.get("threshold") if meta.get("threshold") is not None else pv["saved_threshold"], precision_training=cs.get("mixed_precision"),
                     config_path=str(run / "config.yaml"), git_commit=pv["git_commit"], python=pv["python"], torch=pv["torch"], environment_id=pv["environment_id"],
                     params_total=pv["params_total"], run_id=pv["run_id"], run_status=pv["run_status"], early_stopped=pv["early_stopped"],
                     run_completed=pv["run_status"] in ("completed", "early_stopped"), train_split="train", val_split="val",
                     eval_split=pv["reported_split"], group=str(run))
            if pv["git_dirty"]:
                notes.append("run recorded git dirty=true")
            if pv["smoke"]:
                notes.append("smoke run")
            if pv["run_status"] in ("training",) or (now - st.st_mtime) < 900:
                r["actively_written"] = True
        elif "cd-models/pretrained" in f.as_posix() or role == "pretrained_init":
            r.update(origin="pretrained_initialisation", role="pretrained_init", group=str(f.parent))
            notes.append("pretrained backbone/initialisation, NOT a trained change-detection model")
        else:
            ident = C.infer_legacy_identity(f, names)
            r.update(origin="historical", model_id=ident["model_id"], model_id_inferred=True, model_variant=ident["model_variant"], dataset_tag=ident["dataset_tag"],
                     dataset=C.LEGACY_DATASETS.get(ident["dataset_tag"] or "", None), group=str(f.parent),
                     epoch=sc.get("epoch") if sc.get("epoch") is not None else sc.get("epoch_id"), best_epoch=sc.get("best_epoch") if sc.get("best_epoch") is not None else sc.get("best_epoch_id"), best_val_f1=sc.get("best_val_f1") or sc.get("best_f1") or meta.get("val_f1"),
                     saved_threshold=sc.get("selected_threshold"), seed=sc.get("seed"))
            if sc.get("best_val_acc") is not None:
                notes.append(f"checkpoint records best_val_acc={sc['best_val_acc']:.4f} (an accuracy, not F1)")
            if ins["load_status"] != "RESTRICTED_OK" and ins.get("blocked_global"):
                notes.append(f"whole-object pickle ({ins['blocked_global']}): weights not readable without the original code")
            if sc.get("dataset"):
                r["dataset_tag"] = r["dataset_tag"] or str(sc["dataset"])
                notes.append(f"checkpoint states dataset={sc['dataset']}")
            if ident["model_id"] is None:
                notes.append("model id not matched to the registry (no inference made)")
            resdir = f.parent.parent
            if (resdir / "metrics_test.json").exists():
                r["run_completed"] = True; notes.append("metrics_test.json present beside the run (legacy results layout)")
            r["run_id"] = f"{resdir.name}" if resdir.name else None
        sp = specs.get(r["model_id"] or "")
        if sp:
            r["architecture_family"] = sp.family
        if r["sha256"] is None and not a.no_hash:
            notes.append("sha256 not computed (role not publishable; NFS throughput)")
        r["notes"] = "; ".join(notes) or None
        rows.append(r)

    # duplicates and groups
    by_sha = defaultdict(list)
    for r in rows:
        if r["sha256"]:
            by_sha[r["sha256"]].append(r)
    for lst in by_sha.values():
        if len(lst) > 1:
            lst.sort(key=lambda r: (r["origin"] != "current", r["path"]))
            for r in lst[1:]:
                r["duplicate_of"] = lst[0]["path"]
    gc = Counter(r["group"] for r in rows)
    for r in rows:
        r["n_in_group"] = gc[r["group"]]
    for r, n in zip(rows, [None] * len(rows)):
        pass

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "all_checkpoint_inventory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); [w.writerow({k: r[k] for k in FIELDS}) for r in rows]
    (out / "all_checkpoint_inventory.json").write_text(json.dumps({"schema_version": C.SCHEMA_VERSION, "generated": dt.datetime.now().isoformat(timespec="seconds"),
                                                                  "n": len(rows), "records": rows}, indent=1, default=str))
    write_md(rows, ROOT / "docs" / "CHECKPOINT_INVENTORY.md")
    print(f"wrote {len(rows)} records")


def write_md(rows, path: Path):
    c = lambda key: Counter(r[key] for r in rows)
    gb = lambda rs: sum(r["size_bytes"] for r in rs) / 1e9
    L = ["# Checkpoint inventory", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `scripts/artifacts/inventory_checkpoints.py` (read-only; checkpoint contents inspected with `weights_only=True`).",
         f"Data: `results/reports/all_checkpoint_inventory.csv` / `.json` ({len(rows)} files, {gb(rows):.1f} GB). Datasets are never included. Values inferred from paths are marked `model_id_inferred`.", "",
         "## Counts", "", "| Origin | Files | GB |", "|---|---:|---:|"]
    for o in sorted(c("origin")):
        rs = [r for r in rows if r["origin"] == o]; L.append(f"| {o} | {len(rs)} | {gb(rs):.1f} |")
    L += ["", "| Role | Files |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(c("role").items())]
    L += ["", "| Restricted load | Files |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(c("load_status").items())]
    dup = [r for r in rows if r["duplicate_of"]]
    L += ["", f"Exact duplicates (same SHA256 as another file): **{len(dup)}**; actively written or very recent (<15 min): **{sum(1 for r in rows if r['actively_written'])}**; "
          f"hash missing: {sum(1 for r in rows if not r['sha256'])}.", "", "## Current benchmark checkpoints (`cd-models/experiments`)", "",
          "| Model | Dataset | Run | Role | Run status | Best epoch | Val F1 | Thr | Precision | MB |", "|---|---|---|---|---|---:|---:|---:|---|---:|"]
    for r in sorted([r for r in rows if r["origin"] == "current"], key=lambda r: (r["model_id"] or "", r["dataset"] or "", r["path"])):
        L.append(f"| {r['model_id']} | {r['dataset']} | {Path(r['run_id'] or '').name.split('__')[-1]} | {r['role']} | {r['run_status']} | {r['best_epoch']} | "
                 f"{'' if r['best_val_f1'] is None else round(float(r['best_val_f1']),4)} | {r['saved_threshold']} | {r['precision_training']} | {r['size_bytes']/1e6:.0f} |")
    L += ["", "## Historical checkpoints by inferred model", "", "| Model (inferred) | Files | GB | Dataset tags |", "|---|---:|---:|---|"]
    hist = defaultdict(list)
    for r in rows:
        if r["origin"] == "historical":
            hist[r["model_id"] or "(unmatched)"].append(r)
    for m, rs in sorted(hist.items()):
        L.append(f"| {m} | {len(rs)} | {gb(rs):.1f} | {', '.join(sorted({str(x['dataset_tag']) for x in rs}))} |")
    L += ["", "## Pretrained initialisation files (not trained CD models)", ""] + [f"* `{r['path']}` ({r['size_bytes']/1e6:.0f} MB)" for r in rows if r["origin"] == "pretrained_initialisation"]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
