#!/usr/bin/env python
"""Evaluate a LEGACY (CD-Models) checkpoint on a cdbench protocol's test split without touching the legacy file.

    python scripts/test_legacy_checkpoint.py --model changeformer --dataset whu --protocol orbit_v1 \
        --checkpoint /marc-projects/hsi/CD-Models/results/changeformer/whu_cd/checkpoints/best_model.pth \
        --epoch 5 --val-f1 0.7843330040423305 --threshold 0.5 --out experiments/legacy_eval/changeformer/whu --device cuda:0

The legacy state dict is wrapped into a cdbench-format checkpoint (model + meta) written under --out (never overwrites), loaded
STRICTLY into the cdbench model, and evaluated with the same code path as `cdbench test` (engine.tester.run_test).  Threshold,
epoch and val F1 are taken from the legacy record and stored as such (threshold_source = legacy_record).
"""
import argparse, json, sys
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--protocol", default="orbit_v1")
ap.add_argument("--checkpoint", required=True); ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--val-f1", type=float, required=True); ap.add_argument("--threshold", type=float, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--split", default=None)
a = ap.parse_args()

from cdbench.configuration.loader import resolve_run_config
from cdbench.data.manifest import ManifestSet
from cdbench.engine.checkpoint import load_checkpoint
from cdbench.engine.pipeline import manifest_dir_for
from cdbench.engine.run import RunDir
from cdbench.engine.tester import run_test
from cdbench.registry import build_adapter

ck = load_checkpoint(Path(a.checkpoint))
print("legacy checkpoint keys:", [k for k in ck if not k.startswith("optim") and not k.startswith("sched")], flush=True)
sd = ck.get("model_state_dict") or ck.get("model") or ck.get("state_dict")
if sd is None:
    sys.exit("no model state dict found in the checkpoint")
cfg = resolve_run_config(a.model, a.dataset, protocol=a.protocol)
adapter = build_adapter(cfg)
model = adapter.build_model(cfg)
res = model.load_state_dict(sd, strict=True)          # raises on any mismatch: no silent partial load
print("strict load OK:", res, flush=True)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=False)
rd = RunDir(out)
for d in (rd.metrics, rd.path / "predictions"):
    d.mkdir(parents=True, exist_ok=True)
conv = out / "converted_best.pth"
torch.save({"model": model.state_dict(), "meta": {"epoch": a.epoch, "val_f1": a.val_f1, "threshold": a.threshold,
            "threshold_source": "legacy_record", "legacy_checkpoint": str(a.checkpoint)}}, conv)
ms = ManifestSet.load(manifest_dir_for(cfg))
r = run_test(cfg, adapter, rd, ms, device=a.device, checkpoint=conv, split=a.split)
keys = ("split", "n_samples", "precision", "recall", "f1", "iou", "oa", "bf1", "threshold")
print(json.dumps({k: r[k] for k in keys}, indent=2))
