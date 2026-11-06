#!/usr/bin/env python
"""Per-dataset translation of PeftCD's step-based recipe into cdbench epochs, as ready-to-run `cdbench train ... --set` commands.

Upstream (run.sh / ModelFactory.SEED_PEFT): batch 16, max_steps 15,000, 3,000 warm-up steps, AdamW lr 3e-4 / weight decay 1e-4, factor = max((1-progress)^3, 0.1).
cdbench trains a fixed number of EPOCHS with drop_last batches, so   steps_per_epoch = floor(train_size / batch)
                                                                      epochs         = ceil(max_steps / steps_per_epoch)      (never fewer steps than upstream)
                                                                      warmup_epochs  = warmup_steps / steps_per_epoch         (fractional epochs are allowed)
The realised step count is epochs * steps_per_epoch (>= max_steps; the overshoot is printed).  Train sizes come from the orbit_v1 dataset configs' ``expected.counts``,
so WHU-CD is listed even though its files are not readable by this account.

    python scripts/peftcd_native_overrides.py [--model peftcd_sam2_lora] [--batch 16] [--max-steps 15000] [--warmup 3000] [--device cuda:0]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.configuration.loader import load_dataset_config  # noqa: E402

DATASETS = ["dsifn", "sysu", "whu", "levir_plus"]


def translate(train_size: int, batch: int = 16, max_steps: int = 15000, warmup: int = 3000) -> dict:
    spe = train_size // batch
    epochs = math.ceil(max_steps / spe)
    return {"steps_per_epoch": spe, "epochs": epochs, "realised_steps": epochs * spe, "warmup_epochs": warmup / spe, "warmup_steps_realised": int(warmup / spe * spe)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="peftcd_sam2_lora"); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=15000); ap.add_argument("--warmup", type=int, default=3000); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    for ds in DATASETS:
        n = int(load_dataset_config(ds, REPO, "orbit_v1")["expected"]["counts"]["train"])
        t = translate(n, a.batch, a.max_steps, a.warmup)
        sets = [f"training.batch_size={a.batch}", f"training.epochs={t['epochs']}", "training.optimizer.lr=3e-4", "training.optimizer.weight_decay=1e-4", "training.scheduler.name=poly",
                "training.scheduler.power=3.0", "training.scheduler.floor=true", "training.scheduler.min_lr_ratio=0.1", f"training.scheduler.warmup_epochs={t['warmup_epochs']}"]
        print(f"# {ds}: train {n}, {t['steps_per_epoch']} steps/epoch -> {t['epochs']} epochs = {t['realised_steps']} steps (upstream {a.max_steps}), warm-up {t['warmup_epochs']:.3f} epochs")
        print(f"cdbench train --model {a.model} --dataset {ds} --protocol orbit_v1 --device {a.device} " + " ".join(f"--set {s}" for s in sets) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
