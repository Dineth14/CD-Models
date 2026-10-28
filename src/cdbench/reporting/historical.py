"""Index the legacy CD-Models results WITHOUT modifying them.

Every row is labelled with the legacy metric / BF1 protocols; nothing here is "standardized".  Values
are copied from the legacy JSON verbatim (no recomputation); unparseable artifacts stay registered in
migration_manifest.csv and are listed in the index with parse_status.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from cdbench.utils.paths import legacy_root, repo_root

DATASET_PROTOCOL = {
    "dsifn_cd": "dsifn_3600_340_48_resize256",
    "sysu_cd": "sysu_12000_4000_4000",
    "whu_cd": "whu_6096_762_762",
    "levir_cd_test_as_val": "levir_plus_legacy_test_as_val",
    "levir_val_as_test": "levir_plus_legacy_val_as_test",
    "levir_cd": "levir_cd_legacy_unlabelled",
    "wildfire_s2": "wildfire_s2",
    "kate_cd": "kate_cd",
}
COLS = ["model", "legacy_dataset_dir", "dataset_protocol_inferred", "status", "parse_status", "best_epoch", "precision", "recall", "f1",
        "iou", "oa", "bf1", "legacy_miou", "params", "gflops", "fps_model_only", "peak_mem_reserved_gb", "selection_metric",
        "selected_threshold", "checkpoint_best", "checkpoint_best_sha256", "checkpoint_best_size", "checkpoint_latest_exists",
        "source_metrics_file", "metric_protocol", "bf1_protocol", "training_protocol", "comparable_with_standardized", "notes"]


def _load(p: Path):
    try:
        return json.loads(p.read_text()), "ok"
    except Exception as e:
        return None, f"unparseable: {type(e).__name__}"


def build_index(out: Path | None = None, hash_cache: Path | None = None) -> list[dict]:
    root = legacy_root()
    if root is None:
        raise FileNotFoundError("legacy checkout not found (set CDBENCH_LEGACY_ROOT)")
    cache = {}
    hc = hash_cache or repo_root() / "audit" / "logs" / "legacy_hash_cache.json"
    if hc.exists():
        for k, v in json.loads(hc.read_text()).items():
            cache[k.split("|")[0]] = v
    rows = []
    for mdir in sorted(p for p in (root / "results").iterdir() if p.is_dir()):
        for ddir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            if not any((ddir / f).exists() for f in ("metrics_test.json", "metrics_val.json", "checkpoints", "logs")):
                continue
            test, tstat = _load(ddir / "metrics_test.json") if (ddir / "metrics_test.json").exists() else (None, "absent")
            val, vstat = _load(ddir / "metrics_val.json") if (ddir / "metrics_val.json").exists() else (None, "absent")
            ck = ddir / "checkpoints"
            best = ck / "best_model.pth"
            status = "TEST" if test else "VAL" if val else "CKPT" if best.exists() else "LOG/OTHER"
            m = test or {}
            rel = f"results/{mdir.name}/{ddir.name}/checkpoints/best_model.pth"
            rows.append({
                "model": mdir.name, "legacy_dataset_dir": ddir.name,
                "dataset_protocol_inferred": DATASET_PROTOCOL.get(ddir.name, "unknown"),
                "status": status, "parse_status": f"test:{tstat};val:{vstat}",
                "best_epoch": m.get("best_epoch", ""), **{k: m.get(k, "") for k in ("precision", "recall", "f1", "iou", "oa", "bf1")},
                "legacy_miou": m.get("miou", ""), "params": m.get("params", ""), "gflops": m.get("flops_g", ""),
                "fps_model_only": m.get("fps_model_only", ""), "peak_mem_reserved_gb": m.get("gpu_mem_reserved_peak_gb", ""),
                "selection_metric": m.get("official_selection_metric", ""), "selected_threshold": m.get("selected_threshold", ""),
                "checkpoint_best": str(best) if best.exists() else "", "checkpoint_best_sha256": cache.get(rel, ""),
                "checkpoint_best_size": best.stat().st_size if best.exists() else "", "checkpoint_latest_exists": (ck / "latest.pth").exists(),
                "source_metrics_file": str(ddir / "metrics_test.json") if test else str(ddir / "metrics_val.json") if val else "",
                "metric_protocol": "LEGACY_CDMODELS_V1 (mIoU = mean of both classes; eps=1e-8 smoothing)",
                "bf1_protocol": "BF1_LEGACY_MAXPOOL_TOL2_GLOBAL", "training_protocol": "legacy_unverified (native recipe not transcribed)",
                "comparable_with_standardized": "no",
                "notes": ("val == test split (known leakage)" if ddir.name == "levir_cd_test_as_val" else
                          "val/test roles swapped vs levir_cd_test_as_val" if ddir.name == "levir_val_as_test" else "")})
    out = out or repo_root() / "results" / "historical" / "index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    return rows
