"""Locate nonoverlapping patches inside whole-area source rasters by EXACT pixel equality.

Used to verify protocols whose patches were cut elsewhere (WHU-CD): for every candidate grid cell of each whole image the
SHA-256 of its (zero-padded) RGB crop is indexed; a patch is located iff its bytes equal a grid crop.  Nothing is guessed:
patches without an exact grid match are reported as unmatched.  The result also quantifies spatial separation of splits
(how many val/test patches touch a train patch, 8-neighbourhood on the patch grid).
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np


def _h(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest()


def grid_index(whole: dict[str, np.ndarray], size: int) -> dict[str, list[tuple[str, int, int]]]:
    """hash of every size x size grid crop (zero-padded at the right/bottom edge) -> [(area, y0, x0)]."""
    idx: dict[str, list] = defaultdict(list)
    for area, img in whole.items():
        H, W = img.shape[:2]
        for y0 in range(0, H, size):
            for x0 in range(0, W, size):
                crop = np.zeros((size, size, 3), np.uint8)
                c = img[y0:y0 + size, x0:x0 + size]
                crop[:c.shape[0], :c.shape[1]] = c
                idx[_h(crop)].append((area, y0, x0))
    return idx


def locate_patches(whole: dict[str, np.ndarray], patches: list[tuple[str, str, np.ndarray]], size: int) -> dict:
    """patches: [(split, name, RGB array)].  Returns rows + summary (unique matches, ambiguous, unmatched, overlap, adjacency)."""
    idx = grid_index(whole, size)
    rows, unmatched, ambiguous = [], [], []
    seen: dict[tuple, str] = {}
    duplicate_cells = []
    for split, name, arr in patches:
        hits = idx.get(_h(arr), [])
        if not hits:
            unmatched.append((split, name))
            continue
        if len(hits) > 1:       # identical crops at several cells (e.g. blank areas): cannot be placed uniquely
            ambiguous.append((split, name, len(hits)))
            continue
        area, y0, x0 = hits[0]
        if (area, y0, x0) in seen:
            duplicate_cells.append((split, name, seen[(area, y0, x0)]))
        seen[(area, y0, x0)] = f"{split}/{name}"
        rows.append({"split": split, "name": name, "area": area, "origin_y": y0, "origin_x": x0})
    cell = {(r["area"], r["origin_y"] // size, r["origin_x"] // size): r["split"] for r in rows}
    adj = {"val": [0, 0], "test": [0, 0]}
    for (area, gy, gx), sp in cell.items():
        if sp in adj:
            adj[sp][1] += 1
            if any(cell.get((area, gy + dy, gx + dx)) == "train" for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx)):
                adj[sp][0] += 1
    return {"rows": rows, "n_patches": len(patches), "n_located": len(rows), "unmatched": unmatched, "ambiguous": ambiguous,
            "patches_sharing_a_cell": duplicate_cells,
            "nonoverlapping": not duplicate_cells,
            "adjacent_to_train": {k: {"touching_train": v[0], "total": v[1]} for k, v in adj.items()}}
