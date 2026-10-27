"""Build manifest sets from the existing on-disk datasets (never copies or modifies images)."""
from __future__ import annotations

import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from cdbench.utils.paths import datasets_root

from .manifest import SPLITS, ManifestSet, write_manifest_set


def _read_list(path: Path) -> list[str]:
    with open(path) as fh:
        return [ln.split()[0] for ln in fh if ln.strip()]


def _index_dir(d: Path) -> dict[str, str]:
    """stem -> file name for one directory (single listdir; NFS friendly)."""
    try:
        return {os.path.splitext(n)[0]: n for n in os.listdir(d)}
    except (PermissionError, FileNotFoundError):
        return {}


def _header_size(p: Path):
    try:
        with Image.open(p) as im:
            return im.size[1], im.size[0]
    except Exception:
        return None


def _detect_mask_encoding(root: Path, rows: list[dict], n: int = 8) -> str | None:
    seen = set()
    for r in rows[:n]:
        try:
            with Image.open(root / r["mask"]) as im:
                a = np.asarray(im)
        except Exception:
            continue
        seen |= {float(v) for v in np.unique(a)}
    if not seen:
        return None
    if seen <= {0.0, 1.0}:
        return "0_1"
    if seen <= {0.0, 255.0}:
        return "0_255"
    return f"UNKNOWN:{sorted(seen)[:6]}"


def _rows_for_split(root: Path, b: dict, split: str, names: list[str], input_size, src_re) -> list[dict]:
    sdir = b["split_dirs"][split]
    idx_t1 = _index_dir(root / sdir / b["t1_dir"])
    idx_m = _index_dir(root / sdir / b["mask_dir"])
    rows = []
    for name in names:
        stem = os.path.splitext(name)[0]
        t1n = idx_t1.get(stem, name)
        mn = idx_m.get(stem)
        if mn is None:  # directory unreadable or mask missing: keep a conventional path so the audit reports it
            mn = f"{stem}.{b['mask_exts'][0]}"
        src, oy, ox = f"{split}/{stem}", "", ""  # no provenance: unique per sample (source-level leakage then unverifiable)
        if src_re:
            m = src_re.match(name)
            if m:
                src, oy, ox = m.group("source"), int(m.group("y")), int(m.group("x"))
        rows.append({"sample_id": f"{split}/{stem}",
                     "t1": f"{sdir}/{b['t1_dir']}/{t1n}", "t2": f"{sdir}/{b['t2_dir']}/{t1n}",
                     "mask": f"{sdir}/{b['mask_dir']}/{mn}", "source_id": src, "origin_y": oy, "origin_x": ox,
                     "processed_h": input_size[0], "processed_w": input_size[1]})
    return rows


def prepare_dataset(cfg: dict, *, force: bool = False, out_root: Path | None = None) -> ManifestSet:
    d = cfg["dataset"] if "dataset" in cfg else cfg
    b = d["builder"]
    root = Path(d["root"])
    out = Path(out_root or datasets_root() / "manifests") / d["name"] / d["protocol_id"]
    if (out / "split_manifest.json").exists() and not force:
        raise FileExistsError(f"{out} already exists; manifests are immutable (use --force to rebuild into the same protocol id)")
    src_re = re.compile(b["source_regex"]) if b.get("source_regex") else None
    size = d.get("input_size", [256, 256])
    seed = None
    if b["kind"] == "levir_source_split":
        base_b = dict(b)
        lists = {s: _read_list(root / "list" / f"{'train' if s != 'test' else 'test'}.txt") for s in ("train", "test")}
        sources = sorted({src_re.match(n).group("source") for n in lists["train"]})
        seed = b["seed"]
        perm = np.random.default_rng(seed).permutation(len(sources))
        n_val = max(1, int(round(len(sources) * b["val_fraction"])))
        val_src = {sources[i] for i in perm[:n_val]}
        names = {"train": [n for n in lists["train"] if src_re.match(n).group("source") not in val_src],
                 "val": [n for n in lists["train"] if src_re.match(n).group("source") in val_src],
                 "test": lists["test"]}
        split_source = f"derived: official train partitioned by source id (seed {seed}, val_fraction {b['val_fraction']}); official test held out"
    else:
        names = {s: _read_list(root / "list" / f"{s}.txt") for s in SPLITS}
        split_source = f"existing list files {root / 'list'}/{{train,val,test}}.txt"
    split_rows = {s: _rows_for_split(root, b, s, names[s], size, src_re) for s in SPLITS}
    enc_by_split = {}
    for s in SPLITS:
        enc = _detect_mask_encoding(root, split_rows[s])
        enc_by_split[s] = enc
        for r in split_rows[s]:
            r["mask_encoding"] = enc or d.get("mask_encoding", "0_255")
    with ThreadPoolExecutor(16) as ex:
        for s in SPLITS:
            sizes = list(ex.map(lambda r: _header_size(root / r["t1"]), split_rows[s]))
            for r, sz in zip(split_rows[s], sizes):
                if sz:
                    r["native_h"], r["native_w"] = sz
    issues = list(b.get("known_issues", []))
    undetected = [s for s, e in enc_by_split.items() if e is None]
    if undetected:
        issues.append(f"mask encoding could not be detected for split(s) {undetected} (files unreadable at prepare time); defaulted to 0_255")
    return write_manifest_set(out, root, d["protocol_id"], split_rows, split_source=split_source, seed=seed,
                              notes=b.get("protocol_notes", "").strip(), known_issues=issues,
                              extra={"dataset": d["name"], "input_size": size, "mask_encoding_by_split": enc_by_split})
