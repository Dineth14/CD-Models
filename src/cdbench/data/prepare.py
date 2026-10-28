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


def _mask_encoding_of(path: Path) -> str | None:
    """Encoding of ONE mask file: '0_1' ({0,1}, incl. all-zero), '0_255' ({0,255}) or 'UNKNOWN:[...]'.
    None if unreadable (e.g. permissions).  Per file because some datasets (DSIFN-CD) mix both encodings."""
    try:
        with Image.open(path) as im:
            a = np.asarray(im)
    except Exception:
        return None
    seen = {int(v) for v in np.unique(a)}
    if seen <= {0}:
        return "EMPTY"          # all-background mask is valid under every encoding; must not count as a distinct encoding
    if seen <= {0, 1}:
        return "0_1"
    if seen <= {0, 255}:
        return "0_255"
    return f"UNKNOWN:{sorted(seen)[:6]}"


def _file_sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dedup_val(root: Path, split_rows: dict, mode: str):
    """Resolve exact content duplicates between train and val (val sample whose T1 *or* T2 bytes equal a train sample's):
    'move_to_train' moves the val sample into train, 'drop' removes it.  Test is never touched.  Deterministic (row order)."""
    with ThreadPoolExecutor(16) as ex:
        h = {s: [(ex.submit(_file_sha, root / r["t1"]), ex.submit(_file_sha, root / r["t2"])) for r in split_rows[s]] for s in ("train", "val")}
        sha = {s: [(a.result(), b.result()) for a, b in h[s]] for s in h}
    tr1 = {a for a, _ in sha["train"]}
    tr2 = {b for _, b in sha["train"]}
    flagged = [r for r, (a, b) in zip(split_rows["val"], sha["val"]) if (a in tr1 or b in tr2)]
    if mode == "move_to_train":
        # keep the source-level split clean: a source image that contributed a duplicate moves to train as a whole
        srcs = {r.get("source_id") for r in flagged if r.get("source_id") and not str(r["source_id"]).startswith(("train/", "val/", "test/"))}
        dup = [r for r in split_rows["val"] if r in flagged or (r.get("source_id") in srcs)]
    else:
        dup = flagged
    dup_ids = {id(r) for r in dup}
    keep = [r for r in split_rows["val"] if id(r) not in dup_ids]
    out = dict(split_rows)
    out["val"] = keep
    if mode == "move_to_train":
        out["train"] = split_rows["train"] + dup
    note = (f"train/val exact-duplicate resolution ({mode}): {len(flagged)} validation sample(s) shared T1 or T2 bytes with a train sample; {len(dup)} moved/removed in total (whole source images when move_to_train) "
            f"({', '.join(r['sample_id'] for r in dup[:10])}{' ...' if len(dup) > 10 else ''}); "
            + ("moved to train" if mode == "move_to_train" else "dropped") + "; test untouched")
    return out, note


def _scan_names(d: Path) -> list[str]:
    """File names of one directory in natural order (0.png, 1.png, 2.png, 10.png ...); empty if unreadable."""
    try:
        files = os.listdir(d)
    except (PermissionError, FileNotFoundError):
        return []
    key = lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)]
    return sorted(files, key=key)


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
    has_test = bool(b.get("has_test", True))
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
    elif b["kind"] == "dir_scan":      # every file of <split_dir>/<t1_dir>, natural order (datasets shipped without list files)
        names = {s: _scan_names(root / b["split_dirs"][s] / b["t1_dir"]) if (s != "test" or has_test) else [] for s in SPLITS}
        split_source = f"directory scan of {root}/{{train,val,test}}/{b['t1_dir']} (natural file order)"
    else:
        names = {s: _read_list(root / "list" / f"{s}.txt") if (s != "test" or has_test) else [] for s in SPLITS}
        split_source = (f"existing list files {root / 'list'}/{{train,val}}.txt; NO independent test partition"
                        if not has_test else f"existing list files {root / 'list'}/{{train,val,test}}.txt")
    split_rows = {s: _rows_for_split(root, b, s, names[s], size, src_re) for s in SPLITS}
    dedup_note = None
    if b.get("dedup_val") in ("move_to_train", "drop"):
        split_rows, dedup_note = _dedup_val(root, split_rows, b["dedup_val"])
    enc_by_split = {}
    with ThreadPoolExecutor(16) as ex:
        for s in SPLITS:
            encs = list(ex.map(lambda r: _mask_encoding_of(root / r["mask"]), split_rows[s]))
            hist: dict = {}
            for r, e in zip(split_rows[s], encs):
                hist[e or "UNREADABLE"] = hist.get(e or "UNREADABLE", 0) + 1
                r["mask_encoding"] = e if e not in (None, "EMPTY") else d.get("mask_encoding", "0_255")
            enc_by_split[s] = hist
    with ThreadPoolExecutor(16) as ex:
        for s in SPLITS:
            sizes = list(ex.map(lambda r: _header_size(root / r["t1"]), split_rows[s]))
            for r, sz in zip(split_rows[s], sizes):
                if sz:
                    r["native_h"], r["native_w"] = sz
    issues = list(b.get("known_issues", []))
    if dedup_note:
        issues.append(dedup_note)
    unreadable = {s: h["UNREADABLE"] for s, h in enc_by_split.items() if "UNREADABLE" in h}
    if unreadable:
        issues.append(f"mask files unreadable at prepare time (counts per split {unreadable}); encoding defaulted to {d.get('mask_encoding', '0_255')} for those rows")
    mixed = sorted({e for h in enc_by_split.values() for e in h if e in ("0_1", "0_255")})
    if len(mixed) > 1:
        issues.append("dataset mixes mask encodings 0_1 and 0_255 across files; encoding is recorded per row in the manifest")
    extra = {"dataset": d["name"], "input_size": size, "mask_encoding_by_split": enc_by_split}
    for k in ("protocol_set", "patch_extraction", "expected", "preprocessing_note", "accepted_leakage"):   # orbit_v1 metadata, recorded verbatim
        if d.get(k) is not None:
            extra[k] = d[k]
    return write_manifest_set(out, root, d["protocol_id"], split_rows, split_source=split_source, seed=seed,
                              notes=b.get("protocol_notes", "").strip(), known_issues=issues, extra=extra,
                              has_independent_test=has_test)
