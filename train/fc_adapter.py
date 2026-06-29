from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "model_repos" / "fully_convolutional_change_detection"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from datasets.cd_dataset import CDDataset
from siamunet_conc import SiamUnet_conc
from siamunet_diff import SiamUnet_diff
from unet import Unet
from utils.config_loader import load_dataset_config, load_model_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FC-EF / FC-Siam variants on a CD-Models dataset.")
    parser.add_argument("--model", required=True, choices=["fc_ef", "fc_siam_conc", "fc_siam_diff"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gpu", default="0")
    return parser.parse_args()


def _build_model(model_name: str) -> nn.Module:
    if model_name == "fc_ef":
        return Unet(input_nbr=6, label_nbr=2)
    if model_name == "fc_siam_conc":
        return SiamUnet_conc(input_nbr=3, label_nbr=2)
    return SiamUnet_diff(input_nbr=3, label_nbr=2)


def _metrics(log_probs: torch.Tensor, target: torch.Tensor) -> tuple[int, int, int, int]:
    pred = log_probs.argmax(dim=1)
    tp = ((pred == 1) & (target == 1)).sum().item()
    fp = ((pred == 1) & (target == 0)).sum().item()
    fn = ((pred == 0) & (target == 1)).sum().item()
    tn = ((pred == 0) & (target == 0)).sum().item()
    return tp, fp, fn, tn


def _score(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    acc = (tp + tn) / (tp + fp + fn + tn + eps)
    return {"f1": f1, "iou": iou, "precision": precision, "recall": recall, "accuracy": acc}


def main() -> int:
    args = _parse_args()
    torch.cuda.set_device(int(args.gpu)) if torch.cuda.is_available() else None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset_cfg = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model)
    train_ds = CDDataset(dataset_cfg["data_root"], "train", cfg=dataset_cfg, return_format="tuple")
    val_ds = CDDataset(dataset_cfg["data_root"], "val", cfg=dataset_cfg, return_format="tuple")
    batch_size = int(dataset_cfg.get("batch_size", 8))
    num_workers = int(dataset_cfg.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    model = _build_model(args.model).to(device)
    criterion = nn.NLLLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(model_cfg.get("lr", 1e-4)),
        weight_decay=float(model_cfg.get("weight_decay", 0.0) or 0.0),
    )

    out_dir = ROOT / "results" / args.model / dataset_cfg["name"]
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"
    metrics_path = out_dir / "metrics_val.json"
    best_f1 = -1.0

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# {args.model} {dataset_cfg['name']} training\n")
        for epoch in range(1, int(model_cfg.get("num_epochs", 200)) + 1):
            model.train()
            total_loss = 0.0
            n_batches = 0
            for a, b, mask, _ in train_loader:
                a = a.to(device)
                b = b.to(device)
                target = mask.squeeze(1).long().to(device)
                optimizer.zero_grad()
                loss = criterion(model(a, b), target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            model.eval()
            tp = fp = fn = tn = 0
            with torch.no_grad():
                for a, b, mask, _ in val_loader:
                    scores = model(a.to(device), b.to(device))
                    target = mask.squeeze(1).long().to(device)
                    bt, bf, bn, btn = _metrics(scores, target)
                    tp += bt
                    fp += bf
                    fn += bn
                    tn += btn
            scores = _score(tp, fp, fn, tn)
            train_loss = total_loss / max(n_batches, 1)
            is_best = scores["f1"] > best_f1
            if is_best:
                best_f1 = scores["f1"]
                torch.save(model.state_dict(), ckpt_dir / "best_ckpt.pth")
            line = (
                f"[Epoch {epoch:03d}/{int(model_cfg.get('num_epochs', 200)):03d}] "
                f"train_loss={train_loss:.4f} | val_F1={scores['f1']:.4f} "
                f"val_IoU={scores['iou']:.4f} val_Prec={scores['precision']:.4f} "
                f"val_Rec={scores['recall']:.4f} val_Acc={scores['accuracy']:.4f}"
                f"{' | BEST' if is_best else ''}"
            )
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

    metrics_path.write_text(json.dumps({"best_val_f1": best_f1}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
