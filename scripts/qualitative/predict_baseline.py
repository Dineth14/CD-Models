#!/usr/bin/env python
"""Generate saved binary predictions of ONE baseline (current cdbench run or legacy CD-Models checkpoint) on a protocol's reported split.

    python predict_baseline.py --dataset whu --model bit_cd --source legacy --checkpoint .../best_model.pth --threshold 0.5 --out DIR

Uses exactly the cdbench evaluation path (ManifestSet + ChangeDetectionDataset + adapter forward, AMP as run_test) at the checkpoint's
stored / recorded threshold.  Weights are loaded STRICTLY; any mismatch aborts (exit 3) - a failed model is never replaced by another's output.
Writes DIR/<model>.npz (stems, packed boolean predictions, shape), DIR/gt.npz (once), DIR/<model>.verify.json (recomputed pooled metrics).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--source", choices=["current", "legacy"], required=True)
ap.add_argument("--checkpoint", required=True); ap.add_argument("--threshold", type=float, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--max-batches", type=int, default=0); ap.add_argument("--split", default=None, help="override the reported split (validation check of recorded val F1)")
a = ap.parse_args()

from cdbench.configuration.loader import resolve_run_config
from cdbench.data.dataset import ChangeDetectionDataset
from cdbench.data.manifest import ManifestSet
from cdbench.engine.checkpoint import load_checkpoint
from cdbench.engine.pipeline import manifest_dir_for
from cdbench.metrics import MetricAccumulator
from cdbench.registry import build_adapter
from cdbench.engine.trainer import resolve_amp

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cfg = resolve_run_config(a.model, a.dataset, protocol="orbit_v1")
adapter = build_adapter(cfg)
dev = torch.device(a.device)
model = adapter.build_model(cfg).to(dev)        # device first, as engine.tester.run_test does (some models hold expanded zero-stride params)
ck = load_checkpoint(Path(a.checkpoint))
sd = ck.get("model") if a.source == "current" else (ck.get("model_state_dict") or ck.get("model") or ck.get("state_dict") or ck)
try:
    model.load_state_dict(sd, strict=True)
except Exception as e:                      # strict failure => model unusable, never silently substituted
    print("STRICT_LOAD_FAILED", str(e)[:300]); sys.exit(3)
model = model.eval()
ms = ManifestSet.load(manifest_dir_for(cfg))
split = a.split or ms.reported_split
t = cfg["training"]
ds = ChangeDetectionDataset(ms, split, input_size=t["input_size"], mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=False)
loader = DataLoader(ds, batch_size=t.get("eval_batch_size", t["batch_size"]), shuffle=False, num_workers=t.get("workers", 4), pin_memory=True)
enabled, dtype, _ = resolve_amp(t.get("mixed_precision", "auto"), dev)
acc = MetricAccumulator(threshold=a.threshold)
stems, preds, gts = [], [], []
t0 = time.time()
with torch.no_grad():
    for bi, batch in enumerate(loader):
        if a.max_batches and bi >= a.max_batches:
            break
        x1, x2, y = (batch[k].to(dev) for k in ("image_t1", "image_t2", "mask"))
        with torch.autocast(dev.type, dtype=dtype, enabled=enabled):
            o = adapter.forward(model, x1, x2)
        prob = torch.sigmoid(adapter.get_prediction_logits(o).float()).cpu().numpy()
        tgt = y.cpu().numpy()
        acc.update(prob, tgt)
        preds.append(prob[:, 0] >= a.threshold); gts.append(tgt[:, 0] > 0.5)
        stems += [s.split("/")[-1] for s in batch["sample_id"]]
P = np.concatenate(preds); G = np.concatenate(gts)
np.savez_compressed(out / f"{a.model}.npz", stems=np.array(stems), packed=np.packbits(P.reshape(len(P), -1), axis=1), shape=np.array(P.shape),
                    threshold=a.threshold, source=a.source, checkpoint=a.checkpoint)
if not (out / "gt.npz").exists():
    np.savez_compressed(out / "gt.npz", stems=np.array(stems), packed=np.packbits(G.reshape(len(G), -1), axis=1), shape=np.array(G.shape), split=split)
r = acc.compute()
ver = {k: r[k] for k in ("f1", "iou", "precision", "recall", "oa", "bf1")}
ver.update(n=len(stems), split=split, threshold=a.threshold, source=a.source, checkpoint=a.checkpoint, seconds=round(time.time() - t0, 1))
json.dump(ver, open(out / f"{a.model}.verify.json", "w"), indent=1)
print("OK", a.dataset, a.model, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ver.items() if k in ("f1", "bf1", "n")}))
