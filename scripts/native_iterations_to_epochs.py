#!/usr/bin/env python3
"""Translate an iteration-based native schedule into the epoch-based cdbench engine, per orbit_v1 dataset, and print the `cdbench train` commands.

  python scripts/native_iterations_to_epochs.py [--model mambarefine_cd] [--iterations 50000] [--warmup 1000] [--batch 8] [--lr 1e-4] [--wd 0.01]

epochs = ceil(iterations / steps_per_epoch); warm-up epochs = warmup / steps_per_epoch (steps_per_epoch = train samples // batch).  Rounding up adds at most one epoch of steps.
"""
import argparse, math, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.configuration.loader import load_dataset_config  # noqa: E402

DATASETS = ["dsifn", "sysu", "whu", "levir_plus"]


def translate(train_size, batch, iterations, warmup):
    spe = train_size // batch
    ep = math.ceil(iterations / spe)
    return {"steps_per_epoch": spe, "epochs": ep, "realised_steps": ep * spe, "warmup_epochs": warmup / spe}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="mambarefine_cd"); ap.add_argument("--iterations", type=int, default=50000); ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--lr", default="1e-4"); ap.add_argument("--wd", default="0.01")
    ap.add_argument("--min-lr-ratio", default="1e-4"); ap.add_argument("--scheduler", default="cosine")
    a = ap.parse_args(argv)
    for ds in DATASETS:
        n = int(load_dataset_config(ds, REPO, "orbit_v1")["expected"]["counts"]["train"])
        t = translate(n, a.batch, a.iterations, a.warmup)
        sets = [f"training.batch_size={a.batch}", f"training.epochs={t['epochs']}", f"training.optimizer.lr={a.lr}", f"training.optimizer.weight_decay={a.wd}",
                f"training.scheduler.name={a.scheduler}", "training.scheduler.floor=true", f"training.scheduler.min_lr_ratio={a.min_lr_ratio}",
                f"training.scheduler.warmup_epochs={t['warmup_epochs']:.4f}"]
        print(f"# {ds}: train {n}, {t['steps_per_epoch']} steps/epoch -> {t['epochs']} epochs = {t['realised_steps']} steps (native {a.iterations}), warm-up {t['warmup_epochs']:.3f} epochs"
              + ("   [BLOCKED under orbit_v1: original folder not readable]" if ds == "whu" else ""))
        print(f"cdbench train --model {a.model} --dataset {ds} --protocol orbit_v1 " + " ".join(f"--set {s}" for s in sets) + "\n")


if __name__ == "__main__":
    main()
