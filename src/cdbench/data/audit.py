"""Dataset split integrity audit.

Checks (per manifest set): missing files, repeated sample ids, T1/T2/mask size
alignment, mask value validity, exact duplicate image content across splits,
source-level leakage across splits.  Status:

  PASS     no problems
  WARN     problems that do not invalidate results (documented in report)
  FAIL     leakage / corruption: training refused unless explicitly overridden
  BLOCKED  files could not be read (e.g. permission denied)
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from cdbench.utils.io import write_json

from .dataset import _MASK_ENCODINGS
from .manifest import SPLITS, ManifestSet


def _inspect(root: Path, row: dict, encoding: str, hash_content: bool) -> dict:
    encoding = row.get("mask_encoding") or encoding
    out = {"sample_id": row["sample_id"], "errors": []}
    sizes = {}
    for key in ("t1", "t2", "mask"):
        p = root / row[key]
        try:
            if hash_content and key in ("t1", "t2"):
                data = p.read_bytes()
                out[f"{key}_sha"] = hashlib.sha256(data).hexdigest()
            with Image.open(p) as im:
                sizes[key] = im.size
                if key == "mask":
                    a = np.asarray(im)
                    if a.ndim == 3:
                        a = a[..., 0]
                    vals = {int(v) for v in np.unique(a)}
                    bad = vals - set(_MASK_ENCODINGS[encoding])
                    if bad:
                        out["errors"].append(f"mask values {sorted(bad)} outside {encoding}")
                    out["mask_positive"] = bool((a == _MASK_ENCODINGS[encoding][1]).any())
        except PermissionError:
            out["errors"].append(f"BLOCKED:permission denied: {p}")
        except FileNotFoundError:
            out["errors"].append(f"missing file: {p}")
        except Exception as e:  # corrupt image etc.
            out["errors"].append(f"unreadable {p}: {type(e).__name__}: {e}")
    if len(set(sizes.values())) > 1:
        out["errors"].append(f"size mismatch {sizes}")
    if sizes:
        out["size"] = next(iter(sizes.values()))
    return out


def check_expected(ms: ManifestSet, report: dict) -> dict:
    """Compare the manifest with the ``expected:`` block of its dataset config (protocol specification).  Every deviation is a
    problem (status FAIL): matching counts alone never declares a dataset correct, so sizes, source structure and patch
    geometry are checked as well.  Checks that need a full scan are marked 'skipped' on partial audits."""
    exp = ms.meta.get("expected") or {}
    out: dict = {"checks": {}, "mismatches": []}

    def put(name, ok, detail):
        out["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            out["mismatches"].append(f"{name}: {detail}")

    if "counts" in exp:
        got = {s: ms.meta["counts"][s] for s in SPLITS}
        want = {s: int(exp["counts"].get(s, 0)) for s in SPLITS}
        put("counts", got == want, f"expected {want}, found {got}")
    put("independent_test_declared", ms.has_test == (int(exp.get("counts", {}).get("test", 1)) > 0) if "counts" in exp else True,
        f"manifest has_independent_test={ms.has_test}")
    if "native_size_WxH" in exp:
        if not report["full_scan"]:
            out["checks"]["native_size_WxH"] = {"ok": None, "detail": "skipped (partial audit)"}
        else:
            for s, wh in exp["native_size_WxH"].items():
                seen = report["splits"][s]["image_sizes_WxH"]
                put(f"native_size_WxH[{s}]", set(seen) == {f"{wh[0]}x{wh[1]}"}, f"expected only {wh[0]}x{wh[1]}, found {seen}")
    pe = ms.meta.get("patch_extraction") or {}
    if "source_pairs" in exp or "patches_per_source" in exp:
        for s in ("train", "val"):
            rows = ms.rows(s)
            per: dict = defaultdict(list)
            for r in rows:
                per[r["source_id"]].append((r["origin_y"], r["origin_x"]))
            if "source_pairs" in exp:
                put(f"source_pairs[{s}]", len(per) == exp["source_pairs"][s], f"expected {exp['source_pairs'][s]}, found {len(per)}")
            if "patches_per_source" in exp:
                bad = {k: len(v) for k, v in per.items() if len(v) != exp["patches_per_source"]}
                put(f"patches_per_source[{s}]", not bad, f"expected {exp['patches_per_source']} everywhere; deviating sources: {dict(list(bad.items())[:5])} ({len(bad)})")
            if pe.get("stride") and pe.get("size") and pe.get("source_size"):
                st, sz, big = int(pe["stride"]), int(pe["size"]), int(pe["source_size"])
                badc = []
                for k, v in per.items():
                    try:
                        ys = [(int(y), int(x)) for y, x in v]
                    except ValueError:
                        badc.append(k); continue
                    if len(set(ys)) != len(ys) or any(y % st or x % st or y + sz > big or x + sz > big for y, x in ys):
                        badc.append(k)
                put(f"nonoverlapping_grid[{s}]", not badc, f"patch origins must be distinct multiples of stride {st} inside a {big}px source; violating sources: {badc[:5]} ({len(badc)})")
    return out


def audit_manifest(ms: ManifestSet, mask_encoding: str, *, hash_content: bool = True,
                   max_samples: int | None = None, workers: int = 16, out_path: Path | None = None) -> dict:
    t0 = time.time()
    root = ms.root
    report: dict = {"protocol_id": ms.protocol_id, "manifest_hash": ms.manifest_hash(),
                    "root": str(root), "splits": {}, "problems": [], "warnings": [],
                    "full_scan": max_samples is None}
    blocked = False
    shas: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    sources: dict[str, set] = {}
    for split in SPLITS:
        rows = ms.rows(split)
        ids = [r["sample_id"] for r in rows]
        dup_ids = len(ids) - len(set(ids))
        if dup_ids:
            report["problems"].append(f"{split}: {dup_ids} repeated sample ids")
        scan = rows if max_samples is None else rows[:max_samples]
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(lambda r: _inspect(root, r, mask_encoding, hash_content), scan))
        errs = [e for r in results for e in r["errors"]]
        n_block = sum(e.startswith("BLOCKED") for e in errs)
        blocked |= n_block > 0
        sizes = defaultdict(int)
        for r in results:
            if "size" in r:
                sizes[f"{r['size'][1]}x{r['size'][0]}"] += 1
            for key in ("t1_sha", "t2_sha"):
                if key in r:
                    shas[split][key].add(r[key])
        sources[split] = {r.get("source_id", r["sample_id"]) for r in rows}
        pos = sum(r.get("mask_positive", False) for r in results)
        report["splits"][split] = {
            "count": len(rows), "scanned": len(scan), "image_sizes_WxH": dict(sizes),
            "n_error_messages": len(errs), "n_blocked": n_block,
            "samples_with_change": pos,
            "error_examples": errs[:5],
        }
        if errs and not n_block:
            report["problems"].append(f"{split}: {len(errs)} file/mask/alignment errors")
    # cross-split overlap
    leaks = []
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        src = sources[a] & sources[b]
        if src:
            leaks.append({"pair": f"{a}/{b}", "kind": "source_id", "count": len(src), "examples": sorted(src)[:3]})
        for key in ("t1_sha", "t2_sha"):
            both = shas[a][key] & shas[b][key]
            if both:
                leaks.append({"pair": f"{a}/{b}", "kind": f"exact_duplicate_{key}", "count": len(both)})
    report["has_independent_test"] = ms.has_test
    # Leakage that the protocol explicitly accepts (exact pair/kind/count in the dataset config, e.g. the 65 DSIFN-CD train/val
    # duplicates of the established partition) is reported as a documented warning; any other or larger leakage stays a problem.
    accepted = ms.meta.get("accepted_leakage") or []
    still, taken = [], []
    for ln in leaks:
        hit = next((a for a in accepted if a["pair"] == ln["pair"] and a["kind"] == ln["kind"] and int(a["count"]) == ln["count"]), None)
        (taken if hit else still).append(ln)
    for ln in taken:
        report["warnings"].append(f"ACCEPTED known leakage by protocol: {ln['pair']} {ln['count']} x {ln['kind']} (established partition preserved)")
    report["accepted_leakage"] = taken
    leaks = still
    report["leakage"] = leaks
    if ms.meta.get("expected"):
        report["expected_check"] = check_expected(ms, report)
        for m in report["expected_check"]["mismatches"]:
            report["problems"].append(f"protocol specification mismatch: {m}")
    for ln in leaks:
        report["problems"].append(f"leakage {ln['pair']}: {ln['count']} x {ln['kind']}")
    for issue in ms.meta.get("known_issues", []):
        report["warnings"].append(f"documented: {issue}")
    if blocked:
        report["status"] = "BLOCKED"
    elif report["problems"]:
        report["status"] = "FAIL"
    elif report["warnings"] or max_samples is not None:
        report["status"] = "WARN" if report["warnings"] else "PASS_PARTIAL"
    else:
        report["status"] = "PASS"
    report["seconds"] = round(time.time() - t0, 1)
    if out_path:
        write_json(out_path, report)
    return report


def training_allowed(report: dict | None, manifest_hash: str, *, allow_known_leakage: bool = False) -> tuple[bool, str]:
    """Gate used by ``cdbench train``."""
    if report is None:
        return False, "no audit on record for this manifest; run 'cdbench datasets audit'"
    if report.get("manifest_hash") != manifest_hash:
        return False, "audit is stale (manifest changed since it was audited)"
    st = report["status"]
    if st in ("PASS", "WARN"):
        return True, st
    if st == "FAIL" and allow_known_leakage:
        return True, "FAIL (overridden: --allow-known-leakage; run will be flagged)"
    return False, f"audit status {st}: " + "; ".join(report.get("problems", [])[:3])
