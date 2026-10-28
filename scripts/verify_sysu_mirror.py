#!/usr/bin/env python3
"""Is the extracted SYSU-CD Hugging Face mirror the same data as the original SYSU-CD folder?  (read-only, per-file tolerant)

File names differ (original list: train_000000.png, mirror: 00000.png), so samples are matched by CONTENT: key = (sha256(decoded T1),
sha256(decoded T2)); labels are compared afterwards for the matched pairs.  Files the original does not let this account read
(permission denied) are counted as unreadable and never guessed.  Per split the report states how many original list entries
are readable, how many of those have an identical (T1,T2) pair in the SAME mirror split, in a DIFFERENT mirror split, or nowhere,
and for matched pairs whether the label bytes are identical.

  python scripts/verify_sysu_mirror.py --original <dir> --mirror <dir> --out results/reports/sysu_mirror_equivalence.json
"""
import argparse, hashlib, json
import numpy as np
from PIL import Image
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--original", required=True); ap.add_argument("--mirror", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=32)
a = ap.parse_args()
O, M = Path(a.original), Path(a.mirror)


def names(root, split):
    return [ln.split()[0] for ln in open(root / "list" / f"{split}.txt") if ln.strip()]


def sha(p, mode="RGB"):
    """sha256 of the DECODED pixels (the mirror's PNGs were re-encoded, so file bytes legitimately differ)."""
    try:
        with Image.open(p) as im:
            arr = np.asarray(im.convert(mode))
        return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()
    except (PermissionError, FileNotFoundError):
        return None


def pair(root, split, n):
    return (sha(root / split / "A" / n), sha(root / split / "B" / n))


res = {"original": str(O), "mirror": str(M), "splits": {}}
mir = {}
ex = ThreadPoolExecutor(a.workers)
for s in ("train", "val", "test"):
    ns = names(M, s)
    ps = list(ex.map(lambda n: pair(M, s, n), ns))
    mir[s] = {p: n for p, n in zip(ps, ns)}
    res["splits"][s] = {"mirror_count": len(ns), "mirror_unique_pairs": len(mir[s]), "mirror_unreadable": sum(None in p for p in ps)}
    print("mirror", s, len(ns), flush=True)
where = {p: s for s in mir for p in mir[s]}
for s in ("train", "val", "test"):
    r = res["splits"][s]
    ns = names(O, s)
    ps = list(ex.map(lambda n: pair(O, s, n), ns))
    readable = [(n, p) for n, p in zip(ns, ps) if None not in p]
    c, label_cmp = Counter(), Counter()
    for n, p in readable:
        w = where.get(p)
        c["same_split" if w == s else ("other_split:" + w if w else "not_in_mirror")] += 1
        if w == s:
            lo, lm = sha(O / s / "label" / n, "L"), sha(M / s / "label" / mir[s][p], "L")
            label_cmp["identical" if (lo and lo == lm) else ("original_unreadable" if lo is None else "DIFFERENT")] += 1
    r.update(original_list_entries=len(ns), original_pairs_readable=len(readable), original_pairs_unreadable=len(ns) - len(readable),
             match_of_readable=dict(c), label_compare_for_same_split_matches=dict(label_cmp))
    r["verified_all"] = bool(len(readable) == len(ns) and c["same_split"] == len(ns) and label_cmp["identical"] == len(ns))
    r["verified_readable_subset_consistent"] = bool(readable and c["same_split"] == len(readable) and not label_cmp["DIFFERENT"])
    print("original", s, {k: r[k] for k in ("original_pairs_readable", "original_pairs_unreadable", "match_of_readable", "label_compare_for_same_split_matches")}, flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=2))
print("DONE", flush=True)
