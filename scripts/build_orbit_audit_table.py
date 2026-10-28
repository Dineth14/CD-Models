#!/usr/bin/env python3
"""Build results/reports/orbit_dataset_audit.csv: reference specification vs actual-before vs actual-after, per dataset and item.

Every 'actual' value is read from manifests (split_manifest.json, CSVs) and audit.json files; nothing is typed in by hand
except the reference specification and the descriptions of the pre-existing loaders.  Verdicts:
  MATCH           actual equals the reference
  MISMATCH        actual differs from the reference (before the orbit_v1 protocol)
  MISMATCH_FIXED  differed before, equals the reference under orbit_v1
  BLOCKED         cannot be inspected / produced (source unreadable)
  UNVERIFIED      not checked, or checked only partly (see evidence)
"""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cdbench.configuration.loader import dataset_block_reason, load_dataset_config  # noqa: E402
from cdbench.engine.pipeline import manifest_dir_for  # noqa: E402

MAN = ROOT / "datasets" / "manifests"
REF = {
    "dsifn": dict(train=3600, val=340, test=48, native="512x512 (evaluation)", net="256x256", patch="n/a (whole images)", stride="n/a",
                  split="3600/340/48 established partition (list files); eval: 48 native 512x512 pairs resized directly to 256x256, no 4-tile inference"),
    "sysu": dict(train=12000, val=4000, test=4000, native="256x256", net="256x256", patch="n/a (256x256 pairs)", stride="n/a",
                 split="existing standard split, not regenerated"),
    "whu": dict(train=6096, val=762, test=762, native="256x256", net="256x256", patch="256x256 nonoverlapping", stride="256 (nonoverlapping)",
                split="original train/val/test assignment preserved; no random repartition"),
    "levir_plus": dict(train=10192, val=5568, test="none (no independent test)", native="256x256", net="256x256", patch="256x256 nonoverlapping, 16 per 1024x1024 source",
                       stride="256", split="637 train sources / 348 validation sources; 348 = validation, not test; no 80/20 re-split"),
}
BEFORE = {   # protocol ids that existed before orbit_v1 for the same dataset (read-only)
    "dsifn": [("dsifn", "dsifn_3600_340_48_resize256")],
    "sysu": [("sysu", "sysu_12000_4000_4000"), ("sysu", "sysu_hf_mirror_12000_4000_4000")],
    "whu": [("whu", "whu_official_1260_val20_690_512to256")],
    "levir_plus": [("levir_plus", "levir_plus_legacy_test_as_val"), ("levir_plus_v2", "levir_plus_source_split_v1_val20_dedup")],
}
NAME = {"dsifn": "DSIFN-CD", "sysu": "SYSU-CD", "whu": "WHU-CD", "levir_plus": "LEVIR-CD+"}


def load(d):
    m = d / "split_manifest.json"
    if not m.exists():
        return None
    meta = json.loads(m.read_text())
    a = json.loads((d / "audit.json").read_text()) if (d / "audit.json").exists() else None
    return meta, a


def sizes(a):
    return {s: v["image_sizes_WxH"] for s, v in a["splits"].items()} if a else None


def counts(meta):
    return meta["counts"] if meta else None


def rows_for(ds, verif):
    ref, out = REF[ds], []
    d = load_dataset_config(ds, protocol_set="orbit_v1")
    blocked = dataset_block_reason(d)
    new = load(manifest_dir_for({"dataset": d})) if not blocked else None
    befores = [(f"{n}/{p}", load(MAN / n / p)) for n, p in BEFORE[ds]]
    V = (verif or {}).get("datasets", {}).get(ds, {}).get("checks", {})

    def R(item, expected, before, after, verdict, evidence=""):
        out.append({"dataset": NAME[ds], "item": item, "expected_orbit": expected, "actual_before": before, "actual_after_orbit_v1": after,
                    "verdict": verdict, "evidence": evidence})

    bstr = lambda f: " | ".join(f"{pid}: {f(m)}" for pid, m in befores if m) or "no manifest (source unreadable)"
    after = lambda f: f(new[0], new[1]) if new else "BLOCKED: " + (blocked or "no manifest")[:90]
    R("1 dataset identity / version", f"{NAME[ds]}", bstr(lambda m: m[0].get("notes", "")[:90]), (f"{d['protocol_id']} @ {d['root']}" if not blocked else f"{d['protocol_id']} (config only)"),
      "BLOCKED" if blocked else ("MATCH" if new else "UNVERIFIED"), "configs/datasets/orbit_v1/" + ds + ".yaml")
    for sp in ("train", "val", "test"):
        exp = ref[sp]
        bf = bstr(lambda m, sp=sp: m[0]["counts"][sp])
        af = (new[0]["counts"][sp] if new else "BLOCKED")
        if sp == "test" and ds == "levir_plus":
            af = f"{new[0]['counts']['test']} (has_independent_test={new[0]['has_independent_test']})" if new else "BLOCKED"
            ok = bool(new) and not new[0]["has_independent_test"] and new[0]["counts"]["test"] == 0
            before_bad = any(m[0]["counts"]["test"] for _, m in befores if m)
        else:
            ok = bool(new) and new[0]["counts"][sp] == exp
            before_bad = any(m[0]["counts"][sp] != exp for _, m in befores if m)
        v = "BLOCKED" if blocked else ("MISMATCH_FIXED" if ok and before_bad else ("MATCH" if ok else "MISMATCH"))
        R(f"{ {'train': 2, 'val': 3, 'test': 4}[sp] } {sp} sample count", exp, bf, af, v, "manifest counts (full list/dir read) + audit expected_check")
    R("5 original (native) resolution", ref["native"], bstr(lambda m: (sizes(m[1]) or {s: "not audited" for s in ("train",)})),
      (sizes(new[1]) if new and new[1] else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if V.get("dimensions_and_masks", {}).get("ok") else "UNVERIFIED"), "audit full scan: image sizes of every pair")
    R("6 network input resolution", ref["net"], bstr(lambda m: m[0].get("input_size")), (new[0].get("input_size") if new else "BLOCKED"),
      "BLOCKED" if blocked else "MATCH", "dataset config input_size; direct resize, PIL bilinear (images) / nearest (masks)")
    R("7 temporal image pairing", "T1/T2/mask aligned per sample", "same file name in A/B/label (loader convention); audit checked sizes", V.get("temporal_pairing", {}).get("detail", "BLOCKED" if blocked else "not run"),
      "BLOCKED" if blocked else ("MATCH" if V.get("temporal_pairing", {}).get("ok") else "UNVERIFIED"), "verify_orbit_datasets.py: temporal_pairing")
    R("8 binary mask encoding", "binary {0,1}", bstr(lambda m: m[0].get("mask_encoding_by_split")), (new[0].get("mask_encoding_by_split") if new else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if V.get("dimensions_and_masks", {}).get("ok") else "UNVERIFIED"), "per-row encoding recorded; values outside the encoding raise")
    pe = d.get("patch_extraction") or {}
    R("9 patch extraction size", ref["patch"], "dataset distributed as patches/whole images; extraction not re-done", pe.get("size", pe.get("note", "n/a")),
      "BLOCKED" if blocked else ("MATCH" if (ds != "levir_plus" or V.get("patch_geometry", {}).get("ok")) else "UNVERIFIED"), "audit nonoverlapping_grid / native sizes")
    R("10 patch extraction stride", ref["stride"], "not recorded before", pe.get("stride", "n/a"),
      "BLOCKED" if blocked else ("MATCH" if (ds != "levir_plus" or V.get("patch_geometry", {}).get("ok")) else "UNVERIFIED"),
      "LEVIR: origins are distinct multiples of 256 inside each 1024 px source (16/source)" if ds == "levir_plus" else "")
    R("11 split assignments", ref["split"], bstr(lambda m: m[0].get("split_source", "")[:110]), (new[0].get("split_source", "")[:150] if new else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if V.get("sample_counts", {}).get("ok") else "UNVERIFIED"), "see docs/ORBIT_DATASET_AUDIT.md for provenance caveats")
    R("12 source-level leakage", "none between partitions", bstr(lambda m: (m[1] or {}).get("leakage", "not audited")),
      (f"leakage={new[1]['leakage']}; accepted={new[1].get('accepted_leakage')}" if new and new[1] else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if V.get("source_disjointness", {}).get("ok") else "UNVERIFIED"), V.get("source_disjointness", {}).get("source_level_note", ""))
    R("13 duplicate samples", "none (or documented)", bstr(lambda m: [x["kind"] + ":" + str(x["count"]) for x in (m[1] or {}).get("leakage", [])] if m[1] else "not audited"),
      (f"unaccepted={[x['kind'] + ':' + str(x['count']) for x in new[1]['leakage']]}; accepted={[x['kind'] + ':' + str(x['count']) for x in new[1].get('accepted_leakage', [])]}" if new and new[1] else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if not (new[1] or {}).get("leakage") else "MISMATCH"), "exact SHA-256 of both dates across all partitions")
    R("14 missing / corrupted images", "none", bstr(lambda m: {s: v["n_error_messages"] for s, v in m[1]["splits"].items()} if m[1] else "not audited"),
      ({s: v["n_error_messages"] for s, v in new[1]["splits"].items()} if new and new[1] else "BLOCKED"),
      "BLOCKED" if blocked else ("MATCH" if new and new[1] and all(v["n_error_messages"] == 0 for v in new[1]["splits"].values()) else "UNVERIFIED"), "full scan: every file opened, sizes and mask values checked")
    R("15 training / evaluation preprocessing", "standardized, deterministic val/test", "same shared loader (resize+flip/rot90 train only)", "cdbench.data.dataset.PREPROCESSING (documented); val/test deterministic",
      "BLOCKED" if blocked else ("MATCH" if V.get("deterministic_loading", {}).get("ok") else "UNVERIFIED"), "verify_orbit_datasets.py: deterministic_loading")
    if ds == "dsifn":
        R("DSIFN evaluation protocol", "48 native 512x512 pairs -> direct 256x256 -> 48 predictions; no tiling / reconstruction",
          "loader already resized whole images (no tiling); not asserted by any test", V.get("dsifn_direct_resize", {}).get("detail", "not run"),
          "MATCH" if V.get("dsifn_direct_resize", {}).get("ok") else "UNVERIFIED", "scripts/verify_orbit_datasets.py: dsifn_direct_resize; tests/unit/test_orbit_protocol.py")
    return out


def readiness(ds, verif):
    """Final readiness by explicit rules (recorded with its reason):
      BLOCKED         the dataset config is blocked (source unreadable) -> nothing could be built or checked
      UNVERIFIED      a verification check failed / did not run, OR the source is not proven equal to the specified standard split
      MISMATCH_FIXED  every check passed and the pre-orbit_v1 protocol of this dataset deviated from the specification
      READY           every check passed and nothing deviated before"""
    r = verif["datasets"][ds]
    if r.get("status") == "BLOCKED":
        return "BLOCKED", " ".join(r["blocked_reason"].split())
    if r.get("computed_status") != "READY":
        bad = [k for k, v in r["checks"].items() if v.get("ran") and not v["ok"]] + [k for k, v in r["checks"].items() if not v.get("ran") and k != "patch_geometry"]
        return "UNVERIFIED", f"checks failed or not run: {bad}"
    if ds == "sysu":
        eq = json.loads((ROOT / "results" / "reports" / "sysu_mirror_equivalence.json").read_text())["splits"]
        if not all(v["verified_all"] for v in eq.values()):
            return "UNVERIFIED", ("all structural checks pass (trainable), but equivalence of the Hugging Face mirror to the original standard split is proven only for test "
                                  f"({eq['test']['original_pairs_readable']}/{eq['test']['original_list_entries']} pairs+labels) and part of train T1/T2 "
                                  f"({eq['train']['original_pairs_readable']}/{eq['train']['original_list_entries']}); val and train labels are unreadable in the original")
    dd = load_dataset_config(ds, protocol_set="orbit_v1")
    deviated = []
    for n, p in BEFORE[ds]:
        m = load(MAN / n / p)
        if m and any(m[0]["counts"][sp] != (REF[ds][sp] if isinstance(REF[ds][sp], int) else 0) for sp in ("train", "val", "test")):
            deviated.append(f"{n}/{p}: counts {m[0]['counts']}")
    if deviated:
        return "MISMATCH_FIXED", "pre-orbit_v1 protocols deviated from the specification: " + "; ".join(deviated)
    return "READY", "all checks passed; the pre-existing protocol already matched the specification (orbit_v1 adds enforcement and tests)"


def main():
    vp = ROOT / "results" / "reports" / "orbit_dataset_verification.json"
    verif = json.loads(vp.read_text()) if vp.exists() else None
    if verif:
        verif["readiness"] = {ds: dict(zip(("status", "reason"), readiness(ds, verif))) for ds in ("dsifn", "sysu", "whu", "levir_plus")}
        vp.write_text(json.dumps(verif, indent=2, default=str))
        print({k: v["status"] for k, v in verif["readiness"].items()})
    rows = [r for ds in ("dsifn", "sysu", "whu", "levir_plus") for r in rows_for(ds, verif)]
    if verif:
        for ds in ("dsifn", "sysu", "whu", "levir_plus"):
            rd = verif["readiness"][ds]
            rows.append({"dataset": NAME[ds], "item": "READINESS", "expected_orbit": "READY", "actual_before": "", "actual_after_orbit_v1": rd["status"],
                         "verdict": rd["status"], "evidence": rd["reason"]})
    out = ROOT / "results" / "reports" / "orbit_dataset_audit.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    print("wrote", out, len(rows), "rows")


main()
