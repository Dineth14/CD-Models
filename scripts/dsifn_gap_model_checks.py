#!/usr/bin/env python
"""DSIFN-CD validation-vs-test diagnostic, part 2: one trained checkpoint, evaluated with the repository's own dataset/adapter code.

Question: is the large drop from validation F1 to test F1 an evaluation inconsistency, a threshold effect, the documented val/train leakage,
or genuine generalisation?  Outputs probabilities-derived numbers only (probabilities are kept in a scratch file, not in the repo).

    python scripts/dsifn_gap_model_checks.py --run experiments/edge_aware/egafnet/dsifn/run_... --device cpu --out result.json

Test-split quantities labelled ``oracle`` use the test labels and are DIAGNOSTIC ONLY: they are never used to choose a checkpoint or threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.data.dataset import ChangeDetectionDataset, IMAGENET_MEAN, IMAGENET_STD, read_mask, read_rgb, resize_pair  # noqa: E402
from cdbench.data.manifest import ManifestSet  # noqa: E402
from cdbench.engine.checkpoint import load_checkpoint, verify_best_checkpoint  # noqa: E402
from cdbench.engine.pipeline import manifest_dir_for  # noqa: E402
from cdbench.engine.run import RunDir  # noqa: E402
from cdbench.registry import build_adapter  # noqa: E402


def counts(prob, tgt, thr):
    p = prob >= thr
    t = tgt.astype(bool)
    return int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum()), int((~p & ~t).sum())


def prf(tp, fp, fn, tn):
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"f1": f1, "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0, "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0, "oa": (tp + tn) / max(1, tp + fp + fn + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_threshold(prob, tgt, grid=np.round(np.arange(0.005, 1.0, 0.005), 3)):
    pos = np.sort(prob[tgt.astype(bool)]); neg = np.sort(prob[~tgt.astype(bool)])
    best = (-1.0, 0.5)
    for th in grid:
        tp = len(pos) - np.searchsorted(pos, th, "left"); fp = len(neg) - np.searchsorted(neg, th, "left"); fn = len(pos) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best[0]:
            best = (f1, float(th))
    return {"f1": best[0], "threshold": best[1]}


def infer(model, adapter, ms, split, cfg, device):
    t = cfg["training"]
    ds = ChangeDetectionDataset(ms, split, input_size=t["input_size"], mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=False)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    probs, tgts, ids = [], [], []
    with torch.no_grad():
        for b in dl:
            a, c, y = (b[k].to(device) for k in ("image_t1", "image_t2", "mask"))
            out = adapter.forward(model, a, c)
            probs.append(torch.sigmoid(adapter.get_prediction_logits(out).float()).cpu().numpy()[:, 0]); tgts.append(y.cpu().numpy()[:, 0]); ids += list(b["sample_id"])
    return np.concatenate(probs), np.concatenate(tgts).astype(np.uint8), ids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", required=True)
    ap.add_argument("--duplicate-ids", help="JSON from dsifn_gap_data_checks.py (val_duplicate_sample_ids)")
    ap.add_argument("--scratch", default="/var/tmp/hsi/diag"); a = ap.parse_args()
    run = RunDir(Path(a.run)); cfg = run.read_config(); dev = torch.device(a.device)
    meta = verify_best_checkpoint(run.best); thr = float(meta["threshold"]); ck = load_checkpoint(run.best)
    ms = ManifestSet.load(manifest_dir_for(cfg))
    adapter = build_adapter(cfg); model = adapter.build_model(cfg).to(dev); model.load_state_dict(ck["model"]); model.eval()
    res = {"run": str(run.path), "model": cfg["model"]["name"], "checkpoint_epoch": int(meta["epoch"]), "stored_threshold": thr, "device": a.device,
           "mixed_precision": cfg["training"].get("mixed_precision"), "manifest_hash": ms.manifest_hash()}
    data = {}
    for sp in ("val", "test"):
        data[sp] = infer(model, adapter, ms, sp, cfg, dev)
    np.savez_compressed(Path(a.scratch) / f"{cfg['model']['name']}_dsifn_probs.npz", **{f"{sp}_prob": data[sp][0].astype(np.float16) for sp in data},
                        **{f"{sp}_tgt": data[sp][1] for sp in data})
    dup = set(json.load(open(a.duplicate_ids))["val_duplicate_sample_ids"]) if a.duplicate_ids else set()
    vp, vt, vid = data["val"]; tp_, tt, tid = data["test"]
    isdup = np.array([i in dup for i in vid])
    # (a) independent recomputation of the reported numbers
    ft = json.load(open(run.metrics / "final_test.json"))
    c = prf(*counts(tp_, tt, thr))
    res["test_recomputed_vs_reported"] = {"recomputed_f1": c["f1"], "reported_f1": ft["f1"], "abs_diff_f1": abs(c["f1"] - ft["f1"]), "recomputed_counts": [c["tp"], c["fp"], c["fn"], c["tn"]],
                                         "reported_counts": [ft["tp"], ft["fp"], ft["fn"], ft["tn"]], "n_samples": len(tid), "reported_n": ft["n_samples"]}
    hist = list(__import__("csv").DictReader(open(run.history_csv))); hb = max(hist, key=lambda h: float(h["val_f1"]))
    vb = best_threshold(vp, vt)
    res["val_recomputed_vs_history"] = {"history_best_epoch": int(hb["epoch"]), "history_val_f1": float(hb["val_f1"]), "history_threshold": float(hb["val_threshold"]),
                                        "recomputed_val_oracle_f1": vb["f1"], "recomputed_val_oracle_threshold": vb["threshold"], "val_f1_at_stored_threshold": prf(*counts(vp, vt, thr))["f1"]}
    # (b) subsets of validation
    sub = {}
    for name, mask in (("val_all", np.ones(len(vid), bool)), ("val_clean_not_duplicate_of_train", ~isdup), ("val_duplicate_of_train", isdup)):
        if mask.sum() == 0:
            continue
        p, t = vp[mask], vt[mask]
        sub[name] = {"n": int(mask.sum()), "f1_at_stored_threshold": prf(*counts(p, t, thr))["f1"], "oracle": best_threshold(p, t), "change_ratio": float(t.mean())}
    sub["test"] = {"n": len(tid), "f1_at_stored_threshold": c["f1"], "oracle_DIAGNOSTIC_ONLY": best_threshold(tp_, tt), "change_ratio": float(tt.mean())}
    res["subsets"] = sub
    # (c) F1 against threshold
    ths = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    res["f1_vs_threshold"] = {"thresholds": ths, "val_clean": [prf(*counts(vp[~isdup], vt[~isdup], x))["f1"] for x in ths], "test": [prf(*counts(tp_, tt, x))["f1"] for x in ths]}
    # (d) calibration / probability processing
    def stats(p, t):
        return {"mean_prob_on_changed": float(p[t.astype(bool)].mean()), "mean_prob_on_unchanged": float(p[~t.astype(bool)].mean()), "mean_prob": float(p.mean()),
                "pred_positive_ratio_at_stored_thr": float((p >= thr).mean()), "gt_positive_ratio": float(t.mean())}
    res["probability_stats"] = {"val_clean": stats(vp[~isdup], vt[~isdup]), "test": stats(tp_, tt)}
    # (e) metric aggregation: pooled pixels vs mean of per-image F1
    def per_image(p, t):
        f = []
        for pi, ti in zip(p, t):
            x = prf(*counts(pi, ti, thr)); f.append(x["f1"] if ti.any() else float("nan"))
        return np.array(f)
    pv, pt = per_image(vp[~isdup], vt[~isdup]), per_image(tp_, tt)
    res["aggregation"] = {"val_clean_pooled_f1": sub["val_clean_not_duplicate_of_train"]["f1_at_stored_threshold"], "val_clean_mean_per_image_f1": float(np.nanmean(pv)),
                          "test_pooled_f1": c["f1"], "test_mean_per_image_f1": float(np.nanmean(pt)), "test_per_image_f1_quartiles": [float(x) for x in np.nanpercentile(pt, [0, 25, 50, 75, 100])],
                          "test_images_with_f1_below_0.3": int(np.sum(pt < 0.3)), "val_clean_images_with_f1_below_0.3": int(np.sum(pv < 0.3)),
                          "test_gt_empty_images": int(np.sum(~tt.reshape(len(tt), -1).any(1)))}
    # (f) the dataset path is the same for both splits: rebuild three test and three val tensors by hand and compare with what the loader produced
    t_cfg = cfg["training"]; ok = {}
    for sp in ("val", "test"):
        ds = ChangeDetectionDataset(ms, sp, input_size=t_cfg["input_size"], mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=False)
        mism = 0
        for i in range(3):
            r = ms.rows(sp)[i]; item = ds[i]
            m = resize_pair(read_mask(ms.root / r["mask"], r["mask_encoding"]), tuple(t_cfg["input_size"]), True)
            x = resize_pair(read_rgb(ms.root / r["t1"]), tuple(t_cfg["input_size"]), False).astype(np.float32) / 255.0
            x = ((x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)).transpose(2, 0, 1)
            mism += int(not np.allclose(item["image_t1"].numpy(), x, atol=1e-5)) + int(not np.array_equal(item["mask"].numpy().reshape(m.shape), m))
        ok[sp] = {"hand_rebuilt_equals_loader_for_3_samples": mism == 0}
    res["input_path_identity"] = ok
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("test_recomputed_vs_reported", "val_recomputed_vs_history", "subsets", "probability_stats", "aggregation", "input_path_identity")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
