#!/usr/bin/env python
"""Verify the WHU-CD preparation and decide the orbit_v1 readiness verdict (never invents a split).

    python scripts/datasets/verify_whu_cd.py --pool /var/tmp/hsi/whu_pool [--legacy-names /var/tmp/hsi/whu_names]
        [--legacy-hashes whu_legacy_hashes.csv]   # produced by hash_legacy_whu.py (run by the folder owner)

Verdicts: READY_ORBIT_V1 only when every one of the 7620 legacy patches is matched to exactly one pool patch by pixel
hash (identity + provenance proven) and the counts are 6096/762/762. Otherwise DATA_PREPARED_SPLIT_UNVERIFIED (pool built,
assignment unknown), PARTITION_MISMATCH (hashes supplied but do not match), DATASET_INCOMPLETE or BLOCKED.
"""
from __future__ import annotations

import argparse, collections, csv, json, os, re, sys, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGACY_ROOT = Path("/marc-projects/hsi/Datasets/WHU-CD")
DL = Path("/marc-projects/hsi/Datasets/_downloads")
EXPECT = {"train": 6096, "val": 762, "test": 762}


def zip_index(p: Path):
    return {i.filename: (i.file_size, i.CRC) for i in zipfile.ZipFile(p).infolist() if not i.is_dir()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--legacy-names", default=None)
    ap.add_argument("--legacy-hashes", default=None)
    ap.add_argument("--out", default=str(REPO / "results/reports"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    inv, checks = [], {}

    # 1. archives
    off, kag = DL / "whu_official/whu_cd_add.zip", DL / "whu_kaggle/whu-cd-datasetunmodified-from-website.zip"
    for tag, p in (("official_archive", off), ("kaggle_archive", kag)):
        inv.append({"item": tag, "path": str(p), "value": p.stat().st_size if p.exists() else "missing", "status": "OK" if p.exists() else "MISSING"})
    sha_file = Path("/var/tmp/hsi/whu_archives.sha256")
    shas = {}
    if sha_file.exists():
        for line in sha_file.read_text().split("\n"):
            if line.strip():
                h, _, n = line.partition("  "); shas[Path(n).name] = h
    checks["archive_sha256"] = shas or "not recorded yet"
    if off.exists() and kag.exists():
        o, k = zip_index(off), zip_index(kag)
        checks["archives_same_files_sizes_crcs"] = (o == k)
        checks["archive_file_count"] = len(o)
    # 2. pool
    rows = list(csv.DictReader(open(Path(a.pool) / "manifest.csv")))
    xs = {(int(r["x"]), int(r["y"])) for r in rows}
    checks["pool"] = {
        "n_patches": len(rows), "unique_ids": len({r["patch_id"] for r in rows}), "unique_positions": len(xs),
        "grid": [max(int(r["col"]) for r in rows) + 1, max(int(r["row"]) for r in rows) + 1],
        "non_overlapping_grid_aligned": all(x % 256 == 0 and y % 256 == 0 for x, y in xs) and len(xs) == len(rows),
        "source_regions": dict(collections.Counter(r["source_region"] for r in rows)),
        "padded_patches": sum(int(r["padded"]) for r in rows),
        "empty_label_patches": sum(float(r["change_fraction"]) == 0 for r in rows),
        "duplicate_t1": len(rows) - len({r["sha256_t1"] for r in rows}),
        "duplicate_t2": len(rows) - len({r["sha256_t2"] for r in rows}),
        "duplicate_t1t2_pairs": len(rows) - len({(r["sha256_t1"], r["sha256_t2"]) for r in rows}),
        "duplicate_label_hashes (legit: empty masks recur)": len(rows) - len({r["sha256_label"] for r in rows}),
        "count_matches_7620": len(rows) == 7620,
        "split_assigned": any(r["split"] != "unassigned" for r in rows)}
    inv.append({"item": "patch_pool_manifest", "path": str(Path(a.pool) / "manifest.csv"), "value": len(rows), "status": "OK"})
    # 3. legacy names (evidence only)
    names_ok = None
    if a.legacy_names:
        nd = Path(a.legacy_names); sets, per = {}, collections.defaultdict(list)
        for k in ("A", "B", "label"):
            f = nd / f"all_{k}.txt"
            if f.exists():
                sets[k] = f.read_text().split()
        if len(sets) == 3:
            for n in sets["A"]:
                m = re.fullmatch(r"(train|val|test)__(\d+)\.png", n)
                if m: per[m.group(1)].append(int(m.group(2)))
            counts = {s: len(v) for s, v in per.items()}
            contiguous = {s: sorted(v) == list(range(len(v))) for s, v in per.items()}
            names_ok = counts == EXPECT and set(sets["A"]) == set(sets["B"]) == set(sets["label"])
            checks["legacy_names"] = {"counts": counts, "A_B_label_same_names": set(sets["A"]) == set(sets["B"]) == set(sets["label"]),
                                      "indices_contiguous_per_split": contiguous,
                                      "encode_coordinates": False,
                                      "note": "names are {split}__{index}.png; per-split sequential index only"}
    checks["legacy_folder_readable"] = os.access(LEGACY_ROOT / "train" / "A", os.R_OK | os.X_OK)
    # 4. legacy hashes -> assignment recovery
    verdict, reason = "DATA_PREPARED_SPLIT_UNVERIFIED", "pool of 7620 candidate patches prepared; the 6096/762/762 assignment cannot be established (legacy pixels unreadable, legacy names carry no coordinates)"
    if a.legacy_hashes:
        idx = collections.defaultdict(list)
        for r in rows:
            idx[(r["sha256_t1"], r["sha256_t2"], r["sha256_label"])].append(r)
        matched, unmatched, ambiguous, assign = 0, [], 0, {}
        leg = list(csv.DictReader(open(a.legacy_hashes)))
        for l in leg:
            c = idx.get((l["sha256_t1"], l["sha256_t2"], l["sha256_label"]), [])
            if len(c) == 1: matched += 1; assign[(l["split"], l["name"])] = c[0]
            elif not c: unmatched.append(l["name"])
            else: ambiguous += 1
        counts = collections.Counter(s for s, _ in assign)
        full = matched == 7620 and not ambiguous and dict(counts) == EXPECT and len({id(v) for v in assign.values()}) == 7620
        checks["legacy_hash_matching"] = {"legacy_rows": len(leg), "matched_unique": matched, "unmatched": len(unmatched), "ambiguous": ambiguous, "per_split": dict(counts)}
        if full:
            verdict, reason = "READY_ORBIT_V1", "all 7620 legacy patches matched uniquely to pool patches by pixel hash"
            md = out / "whu_orbit_v1_manifests"; md.mkdir(exist_ok=True)
            for s in EXPECT:
                with open(md / f"{s}.csv", "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["legacy_name", "patch_id", "row", "col", "x", "y", "source_region"])
                    for (sp, nm), r in sorted(assign.items()):
                        if sp == s: w.writerow([nm, r["patch_id"], r["row"], r["col"], r["x"], r["y"], r["source_region"]])
            checks["orbit_v1_manifests"] = str(md)
        else:
            verdict, reason = "PARTITION_MISMATCH", f"hashes supplied but only {matched}/7620 matched uniquely (crop/padding/order rule differs)"
    checks["verdict"], checks["verdict_reason"] = verdict, reason
    (out / "whu_dataset_verification.json").write_text(json.dumps(checks, indent=2, default=str))
    with open(out / "whu_dataset_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "path", "value", "status"]); w.writeheader(); w.writerows(inv)
    # 5. readiness per model (from the completion matrix)
    mat = [r for r in csv.DictReader(open(REPO / "results/reports/experiment_completion_matrix.csv")) if r["dataset"] == "whu"]
    with open(out / "whu_training_readiness.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "family", "registry_status", "whu_checkpoint_exists", "can_train_on_whu_orbit_v1_now", "blocker"])
        for r in mat:
            ok = verdict == "READY_ORBIT_V1" and r["registry_status"] == "READY"
            blk = "" if ok else (f"dataset: {verdict}" if r["registry_status"] == "READY" else f"model: {r['registry_status']}")
            w.writerow([r["model"], r["family"], r["registry_status"], "no" if not r["run"] else "yes", "yes" if ok else "no", blk])
    print(json.dumps(checks, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
