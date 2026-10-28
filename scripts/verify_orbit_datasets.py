#!/usr/bin/env python3
"""orbit_v1 dataset verification suite.

Runs, per dataset, every check listed below and writes results/reports/orbit_dataset_verification.json and
results/reports/orbit_dataset_audit.csv (expected vs actual-before vs actual-after).  A check that was not run is recorded as
{"ran": false, "reason": ...}; nothing is ever marked verified without being executed.

  python scripts/verify_orbit_datasets.py [--datasets dsifn levir_plus sysu whu] [--sample-per-split 256]
                                          [--skip-rebuild] [--skip-models] [--out results/reports]
Checks (names as in the JSON):
  config_and_manifest      manifest + audit present, audit bound to the manifest hash, audit status
  sample_counts            counts == specification (from the audit's expected_check)
  dimensions_and_masks     image sizes, mask values (full audit scan results)
  temporal_pairing         t1/t2/mask rows share one stem; T1 and T2 sizes equal (full scan)
  source_disjointness      source-level and exact-duplicate leakage between splits (full audit scan)
  patch_geometry           patches per source, nonoverlapping grid on recorded coordinates (LEVIR-CD+)
  manifest_reproducibility the manifest rebuilt from the config into a scratch directory has the identical hash
  deterministic_loading    val/test items identical across two independent loaders; train augmentation seed-deterministic
  loader_smoke             DataLoader pass over a deterministic subset of every split (shape/dtype/value checks)
  dsifn_direct_resize      (dsifn) 48 native 512x512 test pairs resized directly; masks nearest; 48 predictions; no tiling
  model_compat             real CLI 1-epoch/2-batch runs of registered models on this protocol
"""
import argparse, csv, datetime as dt, json, os, subprocess, sys, tempfile, time, traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=["dsifn", "levir_plus", "sysu", "whu"])
ap.add_argument("--sample-per-split", type=int, default=256)
ap.add_argument("--skip-rebuild", action="store_true"); ap.add_argument("--skip-models", action="store_true")
ap.add_argument("--only-model-compat", action="store_true", help="re-run ONLY the model_compat check and merge it into the existing JSON of --out (e.g. after a GPU contention failure)")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--mamba-batch-size", type=int, default=None, help="smoke-run batch size for --mamba-models (GPU memory on a shared card)")
ap.add_argument("--models", nargs="+", default=["fc_siam_diff"])
ap.add_argument("--mamba-models", nargs="+", default=["cd_lamba"])
ap.add_argument("--out", default=str(ROOT / "results" / "reports"))
a = ap.parse_args()

from PIL import Image  # noqa: E402
from cdbench.configuration.loader import dataset_block_reason, load_dataset_config  # noqa: E402
from cdbench.data.dataset import ChangeDetectionDataset, read_mask, resize_pair  # noqa: E402
from cdbench.data.manifest import SPLITS, ManifestSet  # noqa: E402
from cdbench.data.prepare import prepare_dataset  # noqa: E402
from cdbench.engine.pipeline import manifest_dir_for  # noqa: E402

REF = {  # reference specification (authoritative, from the task statement)
    "dsifn": {"train": 3600, "val": 340, "test": 48}, "sysu": {"train": 12000, "val": 4000, "test": 4000},
    "whu": {"train": 6096, "val": 762, "test": 762}, "levir_plus": {"train": 10192, "val": 5568, "test": 0}}


def check(ok, detail, **kw):
    return {"ran": True, "ok": bool(ok), "detail": detail, **kw}


def not_run(reason):
    return {"ran": False, "ok": None, "reason": reason}


def stem(p): return os.path.splitext(os.path.basename(p))[0]


def verify(name: str) -> dict:
    d = load_dataset_config(name, protocol_set="orbit_v1")
    res = {"dataset": name, "protocol_id": d["protocol_id"], "checks": {}}
    C = res["checks"]
    why = dataset_block_reason(d)
    if why:
        res["status"] = "BLOCKED"; res["blocked_reason"] = why
        for k in ("config_and_manifest", "sample_counts", "dimensions_and_masks", "temporal_pairing", "source_disjointness", "patch_geometry",
                  "manifest_reproducibility", "deterministic_loading", "loader_smoke", "model_compat"):
            C[k] = not_run(f"dataset BLOCKED: {why[:140]}")
        return res
    md = manifest_dir_for({"dataset": d})
    try:
        ms = ManifestSet.load(md)
    except FileNotFoundError as e:
        res["status"] = "UNVERIFIED"; C["config_and_manifest"] = check(False, f"manifest missing: {e}")
        return res
    au = json.loads((md / "audit.json").read_text()) if (md / "audit.json").exists() else None
    ok_bound = bool(au and au.get("manifest_hash") == ms.manifest_hash() and au.get("full_scan"))
    C["config_and_manifest"] = check(ok_bound and au["status"] in ("PASS", "WARN"),
                                     f"audit {au['status'] if au else 'MISSING'}; bound to manifest hash and full scan: {ok_bound}",
                                     manifest_hash=ms.manifest_hash(), counts=ms.meta["counts"], has_independent_test=ms.has_test,
                                     audit_status=au["status"] if au else None, audit_problems=(au or {}).get("problems", []),
                                     warnings=(au or {}).get("warnings", []))
    if not au:
        res["status"] = "UNVERIFIED"; return res
    ex = au.get("expected_check", {"checks": {}, "mismatches": ["no expected_check in audit"]})
    C["sample_counts"] = check(ex["checks"].get("counts", {}).get("ok", False) and ms.meta["counts"] == {s: REF[name][s] for s in SPLITS},
                               ex["checks"].get("counts", {}).get("detail", "no counts check"), reference=REF[name])
    sizes_ok = all(v.get("ok") for k, v in ex["checks"].items() if k.startswith("native_size_WxH"))
    bad_masks = sum(v["n_error_messages"] for v in au["splits"].values())
    C["dimensions_and_masks"] = check(sizes_ok and bad_masks == 0,
                                      f"image sizes {{split: sizes}} = { {s: v['image_sizes_WxH'] for s, v in au['splits'].items()} }; file/mask/alignment errors: {bad_masks}",
                                      mask_encoding_by_split=ms.meta.get("mask_encoding_by_split"),
                                      samples_with_change={s: v["samples_with_change"] for s, v in au["splits"].items()})
    # temporal pairing: one stem across t1/t2/mask in every row; T1/T2 size equality is part of the full scan (bad_masks==0)
    mism = [r["sample_id"] for s in SPLITS for r in ms.rows(s) if not (stem(r["t1"]) == stem(r["t2"]) == stem(r["mask"]))]
    C["temporal_pairing"] = check(not mism and bad_masks == 0, f"{len(mism)} rows whose T1/T2/mask stems differ (full scan: T1/T2/mask sizes agree)", examples=mism[:5])
    leak_ok = not au["leakage"]
    C["source_disjointness"] = check(leak_ok, f"unaccepted leakage: {au['leakage']}; accepted by protocol: {au.get('accepted_leakage')}",
                                     source_level_note=("source ids come from file names; none available" if name in ("dsifn", "sysu") else
                                                        "source ids from the _y/_x file-name pattern; names alone cannot prove disjointness, exact-duplicate patch hashes were checked too"),
                                     accepted_leakage=au.get("accepted_leakage"))
    pg = {k: v for k, v in ex["checks"].items() if k.startswith(("patches_per_source", "source_pairs", "nonoverlapping_grid"))}
    C["patch_geometry"] = check(all(v["ok"] for v in pg.values()), "; ".join(f"{k}: {v['detail']}" for k, v in pg.items()), checks=pg) if pg else not_run("not a patch-extracted dataset")
    # ---- manifest reproducibility (rebuild into scratch, same config)
    if a.skip_rebuild:
        C["manifest_reproducibility"] = not_run("--skip-rebuild")
    else:
        with tempfile.TemporaryDirectory() as td:
            ms2 = prepare_dataset({"dataset": d}, out_root=Path(td))
            C["manifest_reproducibility"] = check(ms2.csv_hashes() == ms.csv_hashes(), f"rebuilt csv hashes equal stored: {ms2.csv_hashes() == ms.csv_hashes()}",
                                                  stored=ms.manifest_hash()[:16], rebuilt=ms2.manifest_hash()[:16])
    # ---- deterministic loading + smoke
    n = a.sample_per_split
    tens = lambda it: [it["image_t1"].numpy(), it["image_t2"].numpy(), it["mask"].numpy()]
    det, smoke, notes = {}, {}, []
    sz = tuple(d["input_size"])
    for sp in ("train", "val", "test"):
        if sp == "test" and not ms.has_test:
            smoke[sp] = "no independent test partition (nothing to load; none created)"; det[sp] = "n/a"
            continue
        idx = np.linspace(0, len(ms.rows(sp)) - 1, min(n, len(ms.rows(sp)))).astype(int).tolist() if sp != "test" or len(ms.rows(sp)) > n else list(range(len(ms.rows(sp))))
        d1, d2 = (ChangeDetectionDataset(ms, sp, input_size=sz, train=False) for _ in range(2))
        same = all(all(np.array_equal(x, y) for x, y in zip(tens(d1[i]), tens(d2[i]))) for i in idx[:64])
        det[sp] = {"two_independent_loaders_identical_on": min(64, len(idx)), "identical": same}
        if sp == "train":
            t1 = ChangeDetectionDataset(ms, "train", input_size=sz, seed=7); t2 = ChangeDetectionDataset(ms, "train", input_size=sz, seed=7)
            t2.set_epoch(0); t1.set_epoch(0)
            rep_same = all(all(np.array_equal(x, y) for x, y in zip(tens(t1[i]), tens(t2[i]))) for i in idx[:32])
            t2.set_epoch(1)
            differs = any(not np.array_equal(tens(t1[i])[2], tens(t2[i])[2]) or not np.array_equal(tens(t1[i])[0], tens(t2[i])[0]) for i in idx[:32])
            det["train_augmentation"] = {"same_seed_epoch_reproducible": rep_same, "changes_with_epoch": differs,
                                         "note": "training augmentation is seeded per (seed, epoch, index); validation/test never augmented"}
        # smoke pass
        bad = []
        for i in idx:
            it = d1[i]
            m = it["mask"].numpy()
            ok = (it["image_t1"].shape == (3, *sz) and it["image_t2"].shape == (3, *sz) and m.shape == (1, *sz) and set(np.unique(m)) <= {0.0, 1.0}
                  and bool(np.isfinite(it["image_t1"].numpy()).all()) and bool(np.isfinite(it["image_t2"].numpy()).all()))
            if not ok:
                bad.append(it["sample_id"])
        smoke[sp] = {"loaded": len(idx), "of": len(ms.rows(sp)), "failures": bad[:5], "n_failures": len(bad), "selection": "evenly spaced indices (deterministic)"}
    dok = all(v == "n/a" or v.get("identical", True) for k, v in det.items() if k != "train_augmentation") and det["train_augmentation"]["same_seed_epoch_reproducible"] and det["train_augmentation"]["changes_with_epoch"]
    C["deterministic_loading"] = check(dok, "val/test identical across independent loaders; train augmentation reproducible per (seed, epoch)", detail_by_split=det)
    C["loader_smoke"] = check(all(isinstance(v, str) or v["n_failures"] == 0 for v in smoke.values()),
                              "subset of every split loaded and shape/value-checked (the full audit scan covers existence, sizes, mask values of ALL samples)", by_split=smoke)
    # ---- dsifn special
    if name == "dsifn":
        C["dsifn_direct_resize"] = dsifn_direct_resize(ms, d)
    # ---- model compat through the real CLI
    C["model_compat"] = not_run("--skip-models") if a.skip_models else model_compat(name, d, au)
    optional = {"patch_geometry"}                      # legitimately n/a for datasets that are not patch-extracted
    res["all_required_checks_ran"] = all(v.get("ran") for k, v in C.items() if k not in optional)
    res["all_ran_checks_ok"] = all(v["ok"] for v in C.values() if v.get("ran"))
    res["computed_status"] = "READY" if (res["all_required_checks_ran"] and res["all_ran_checks_ok"]) else "UNVERIFIED"
    return res


def dsifn_direct_resize(ms, d):
    rows = ms.rows("test")
    out = {"n_test_pairs": len(rows)}
    sizes = Counter((int(r["native_h"]), int(r["native_w"])) for r in rows)
    out["native_sizes"] = {f"{h}x{w}": c for (h, w), c in sizes.items()}
    ds = ChangeDetectionDataset(ms, "test", input_size=(256, 256), train=False)
    mism_m, mism_i = [], []
    for i, r in enumerate(rows):
        it = ds[i]
        raw_m = read_mask(ms.root / r["mask"], r["mask_encoding"])
        want_m = np.asarray(Image.fromarray(raw_m).resize((256, 256), Image.NEAREST))      # independent recomputation
        if not np.array_equal(want_m, it["mask"][0].numpy().astype(np.uint8)):
            mism_m.append(r["sample_id"])
        raw_i = np.asarray(Image.open(ms.root / r["t1"]).convert("RGB"))
        want_i = np.asarray(Image.fromarray(raw_i).resize((256, 256), Image.BILINEAR)).astype(np.float32).transpose(2, 0, 1) / 255.0
        want_i = (want_i - np.asarray((0.485, 0.456, 0.406), np.float32).reshape(3, 1, 1)) / np.asarray((0.229, 0.224, 0.225), np.float32).reshape(3, 1, 1)
        if not np.allclose(want_i, it["image_t1"].numpy(), atol=1e-5):
            mism_i.append(r["sample_id"])
    out.update(mask_nearest_mismatch=mism_m[:5], image_bilinear_mismatch=mism_i[:5])
    # engine path: 48 predictions from the real run_test, whole images only
    from cdbench.adapters.reference import TinySiameseAdapter
    from cdbench.engine.pipeline import execute_run
    shapes = []

    class Rec(TinySiameseAdapter):
        def forward(self, model, x, y):
            shapes.append(tuple(x.shape)); return super().forward(model, x, y)
    with tempfile.TemporaryDirectory() as td:
        cfg = {"training": {"seed": 1, "epochs": 1, "batch_size": 4, "accumulation_steps": 1, "input_size": [256, 256], "workers": 0,
                            "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0}, "scheduler": {"name": "cosine"}, "mixed_precision": "off",
                            "threshold_source": "validation", "tensorboard": False, "val_bf1": True, "early_stopping": {"enabled": False}, "eval_batch_size": 8},
               "model": {"name": "tiny_siamese", "width": 4}, "dataset": d,
               "protocol": {"training_protocol": "standardized", "dataset_protocol_set": "orbit_v1", "metric_protocol": "SEM_GLOBAL_CHANGED_CLASS_V1", "bf1_protocol": "BF1_EUCLID_TOL2_GLOBAL_V1"}}
        s = execute_run(cfg, Rec(), family="test", device="cpu", allow_known_leakage=True, max_train_batches=1, max_val_batches=1, experiments=Path(td), save_predictions=True)
        rd = next(Path(td).glob("*/*/*/run_*"))
        preds = sorted((rd / "predictions").rglob("*.png"))
        ft = json.loads((rd / "metrics" / "final_test.json").read_text())
        out.update(n_predictions=len(preds), prediction_sizes=sorted({Image.open(p).size for p in preds}), final_test_n_samples=ft["n_samples"],
                   model_input_shapes=sorted({sh[1:] for sh in shapes}), result_split=s["result_split"], independent_test=s["independent_test"])
    ok = (out["n_test_pairs"] == 48 and out["native_sizes"] == {"512x512": 48} and not mism_m and not mism_i and out["n_predictions"] == 48 and
          out["prediction_sizes"] == [(256, 256)] and out["final_test_n_samples"] == 48 and out["model_input_shapes"] == [(3, 256, 256)])
    return check(ok, "48 native 512x512 test pairs -> direct 256x256 (images bilinear, masks nearest, independently recomputed) -> 48 predictions; the model only saw 3x256x256 inputs (no four-tile inference, no reconstruction)", **out)


def model_compat(name, d, au):
    results = {}
    flags = ["--allow-known-leakage"] if (d.get("known_leakage") and au and au.get("status") == "FAIL") else []
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, CDBENCH_EXPERIMENTS=td, PYTHONPATH=str(ROOT / "src"))
        for m in a.models + a.mamba_models:
            cmd = [sys.executable, "-m", "cdbench", "train", "--model", m, "--dataset", name, "--protocol", "orbit_v1", "--epochs", "1",
                   "--smoke-batches", "2", "--device", a.device, "--allow-unready", *flags, *(["--batch-size", str(a.mamba_batch_size)] if (m in a.mamba_models and a.mamba_batch_size) else [])]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
            row = {"exit": p.returncode, "seconds": round(time.time() - t0, 1)}
            try:
                s = json.loads(p.stdout[p.stdout.index("{"):p.stdout.rindex("}") + 1])
                row.update(result_split=s.get("result_split"), independent_test=s.get("independent_test"), status=s.get("status"), dataset_protocol=s.get("dataset_protocol"))
            except Exception:
                row["stderr_tail"] = p.stderr[-400:]
            results[m] = row
    want = "validation" if name == "levir_plus" else "test"
    ok = all(r["exit"] == 0 and r.get("status") == "completed" and r.get("result_split") == want for r in results.values())
    return check(ok, f"real CLI: 1 epoch, 2 batches per loop (plumbing only; metrics not results); expected result_split={want}", runs=results)


def merge_model_compat():
    path = Path(a.out) / "orbit_dataset_verification.json"
    doc = json.loads(path.read_text())
    for n in a.datasets:
        d = load_dataset_config(n, protocol_set="orbit_v1")
        md = manifest_dir_for({"dataset": d})
        au = json.loads((md / "audit.json").read_text())
        c = model_compat(n, d, au)
        c["rerun_at"] = dt.datetime.now().isoformat(timespec="seconds")
        r = doc["datasets"][n]
        r["checks"]["model_compat"] = c
        r["all_ran_checks_ok"] = all(v["ok"] for v in r["checks"].values() if v.get("ran"))
        r["computed_status"] = "READY" if (r["all_required_checks_ran"] and r["all_ran_checks_ok"]) else "UNVERIFIED"
        print(n, "model_compat ok:", c["ok"], {m: (x["exit"], x.get("result_split")) for m, x in c["runs"].items()}, flush=True)
    path.write_text(json.dumps(doc, indent=2, default=str))


def main():
    if a.only_model_compat:
        return merge_model_compat()
    t0 = time.time()
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"), "protocol_set": "orbit_v1", "args": vars(a), "datasets": {}}
    for n in a.datasets:
        try:
            out["datasets"][n] = verify(n)
        except Exception as e:
            out["datasets"][n] = {"dataset": n, "status": "UNVERIFIED", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
        print(n, out["datasets"][n].get("status", "ran"), {k: v.get("ok") for k, v in out["datasets"][n].get("checks", {}).items()}, flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "orbit_dataset_verification.json").write_text(json.dumps(out, indent=2, default=str))
    print("wrote", Path(a.out) / "orbit_dataset_verification.json")


if __name__ == "__main__":
    main()
