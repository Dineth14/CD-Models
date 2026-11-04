#!/usr/bin/env python
"""DSIFN-CD validation-vs-test diagnostic, part 1: dataset facts (no model).

Checks, with the repository's own readers (``cdbench.data.dataset``): exact split sizes, native sizes/modes/mask encodings per split, resize
path, change-pixel prevalence of every split (native and after the protocol's resize), empty masks, byte-identical val/train content
(the documented known leakage), val/test overlap, and the normalised-input statistics per split.  Writes one JSON; no model is loaded.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.configuration.loader import resolve_run_config  # noqa: E402
from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD, read_mask, read_rgb, resize_pair  # noqa: E402
from cdbench.engine.pipeline import manifest_dir_for  # noqa: E402
from cdbench.data.manifest import ManifestSet  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out: Path):
    cfg = resolve_run_config("egafnet", "dsifn", protocol="orbit_v1")
    ms = ManifestSet.load(manifest_dir_for(cfg)); root = ms.root
    res = {"manifest_dir": str(ms.directory), "manifest_hash": ms.manifest_hash(), "protocol_id": ms.protocol_id, "root": str(root),
           "protocol_expected_counts": cfg["dataset"]["expected"]["counts"], "input_size": cfg["dataset"]["input_size"], "splits": {}}
    shas = {}
    for sp in ("train", "val", "test"):
        rows = ms.rows(sp); n = len(rows)
        st = {"n": n, "encodings": dict(Counter(r["mask_encoding"] for r in rows)), "native_sizes": dict(Counter(f'{r["native_w"]}x{r["native_h"]}' for r in rows)),
              "processed_sizes": dict(Counter(f'{r["processed_w"]}x{r["processed_h"]}' for r in rows))}
        pos_n = tot_n = pos_r = tot_r = empty = 0; modes = Counter(); mask_modes = Counter(); mask_vals = Counter()
        ratios = []
        t2sha, msha = {}, {}
        for r in rows:
            t1p, t2p, mp = root / r["t1"], root / r["t2"], root / r["mask"]
            with Image.open(t1p) as im:
                modes[f"{im.mode}/{t1p.suffix}"] += 1
            with Image.open(mp) as im:
                mask_modes[f"{im.mode}/{mp.suffix}"] += 1
            m = read_mask(mp, r["mask_encoding"])
            mr = resize_pair(m, tuple(cfg["dataset"]["input_size"]), True)
            pos_n += int(m.sum()); tot_n += m.size; pos_r += int(mr.sum()); tot_r += mr.size; empty += int(m.sum() == 0)
            ratios.append(float(mr.mean()))
            t2sha[r["sample_id"]] = sha(t2p); msha[r["sample_id"]] = sha(mp)
        shas[sp] = (t2sha, msha)
        st.update(image_modes=dict(modes), mask_modes=dict(mask_modes), change_ratio_native=pos_n / tot_n, change_ratio_resized256=pos_r / tot_r,
                  empty_mask_images=empty, per_image_change_ratio_resized={"mean": float(np.mean(ratios)), "median": float(np.median(ratios)),
                  "p10": float(np.percentile(ratios, 10)), "p90": float(np.percentile(ratios, 90)), "max": float(np.max(ratios))})
        # normalised-input statistics on (up to) 200 samples per split, exactly the dataset transform (resize bilinear, [0,1], ImageNet mean/std)
        rng = np.random.default_rng(0); pick = rng.choice(n, size=min(n, 200), replace=False); acc = []
        for i in pick:
            r = rows[int(i)]
            for k in ("t1", "t2"):
                a = resize_pair(read_rgb(root / r[k]), tuple(cfg["dataset"]["input_size"]), False).astype(np.float32) / 255.0
                acc.append(((a - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)).reshape(-1, 3))
        a = np.concatenate(acc)
        st["normalised_input_per_channel"] = {"mean": a.mean(0).round(4).tolist(), "std": a.std(0).round(4).tolist(), "n_images": len(acc)}
        res["splits"][sp] = st
    # val/train byte-identical content (the documented known leakage) and any overlap involving the test split
    def overlap(a, b, which):
        sa = {v: k for k, v in shas[a][which].items()}
        return sorted(k for k, v in shas[b][which].items() if v in sa)
    res["overlap"] = {"val_vs_train_identical_T2": len(overlap("train", "val", 0)), "val_vs_train_identical_mask": len(overlap("train", "val", 1)),
                      "test_vs_train_identical_T2": len(overlap("train", "test", 0)), "test_vs_val_identical_T2": len(overlap("val", "test", 0)),
                      "test_vs_train_identical_mask": len(overlap("train", "test", 1))}
    both = set(overlap("train", "val", 0)) & set(overlap("train", "val", 1))
    res["val_duplicate_sample_ids"] = sorted(both)
    res["val_duplicates_with_identical_T2_and_mask"] = len(both)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("overlap", "val_duplicates_with_identical_T2_and_mask")}, indent=1))
    for sp, st in res["splits"].items():
        print(sp, st["n"], st["native_sizes"], st["encodings"], "mask modes", st["mask_modes"], "| change native %.4f resized %.4f | empty %d" % (st["change_ratio_native"], st["change_ratio_resized256"], st["empty_mask_images"]))
        print("   image modes", st["image_modes"], "| normalised mean", st["normalised_input_per_channel"]["mean"], "std", st["normalised_input_per_channel"]["std"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "reports" / "dsifn_gap_data_checks.json")
