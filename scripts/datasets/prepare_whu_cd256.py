#!/usr/bin/env python
"""Arrange the Harvard Dataverse WHU-CD-256 archive (datafile 14008294, 7434 patches) into train/val/test/{A,B,label}
using the archive's OWN lists (train.txt/val.txt/test.txt), via hard links; then verify counts, sizes, label values, overlap.
This is NOT the orbit_v1 6096/762/762 split (it is 5947/743/744 of 7434 patches)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--report", required=True); a = ap.parse_args()
raw, out = Path(a.raw), Path(a.out)
lists = {s: [x.strip() for x in (raw / "list" / f"{s}.txt").read_text().split() if x.strip()] for s in ("train", "val", "test")}
allf = sorted(p.name for p in (raw / "A").iterdir())
rep = {"counts": {s: len(v) for s, v in lists.items()}, "total_archive": len(allf)}
sets = {s: set(v) for s, v in lists.items()}
rep["duplicates_within_list"] = {s: len(v) - len(sets[s]) for s, v in lists.items()}
rep["overlap"] = {"train&val": len(sets["train"] & sets["val"]), "train&test": len(sets["train"] & sets["test"]), "val&test": len(sets["val"] & sets["test"])}
rep["union_equals_archive"] = (sets["train"] | sets["val"] | sets["test"]) == set(allf)
rep["abc_same_names"] = all(sorted(p.name for p in (raw / k).iterdir()) == allf for k in ("B", "label"))
for s, names in lists.items():
    for k in ("A", "B", "label"):
        d = out / s / k; d.mkdir(parents=True, exist_ok=True)
        for n in names:
            t = d / n
            if not t.exists(): os.link(raw / k / n, t)
bad_size, vals, pos, empty = 0, set(), {s: 0 for s in lists}, {s: 0 for s in lists}
for s, names in lists.items():
    for n in names[::10]:  # every 10th patch
        for k in ("A", "B", "label"):
            im = Image.open(out / s / k / n)
            if im.size != (256, 256): bad_size += 1
        m = np.asarray(Image.open(out / s / "label" / n)); vals |= set(np.unique(m).tolist())
        pos[s] += int((m > 0).any()); empty[s] += int(not (m > 0).any())
rep.update({"sampled_every_10th": True, "non_256_images": bad_size, "label_values": sorted(vals), "sample_changed_vs_empty": {s: [pos[s], empty[s]] for s in lists}})
ok = rep["counts"] == {"train": 5947, "val": 743, "test": 744} and not any(rep["duplicates_within_list"].values()) and not any(rep["overlap"].values()) and rep["union_equals_archive"] and rep["abc_same_names"] and bad_size == 0
rep["verdict"] = "READY_WHU_CD256_ARCHIVE_SPLIT" if ok else "CHECK_FAILED"
Path(a.report).write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=1))
