"""
evaluate.py - Run test sweep on a trained cd-model checkpoint.

Usage:
    python evaluate.py --model changemamba --dataset levir_cd
    python evaluate.py --model all --dataset all
    python evaluate.py --checkpoint results/bifa/levir_cd/checkpoints/best_model.pth --model bifa --dataset levir_cd
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from utils.config_loader import load_dataset_config
from utils.results_writer import append_to_comparison_table, save_metrics


ROOT = Path(__file__).resolve().parent


def _load_datasets() -> list[str]:
    return sorted(path.stem for path in (ROOT / "configs" / "datasets").glob("*.yaml"))


def _load_registry() -> dict:
    with (ROOT / "configs" / "models" / "registry.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["models"]


def _best_checkpoint(model: str, dataset: str) -> Path:
    ckpt_dir = ROOT / "results" / model / dataset / "checkpoints"
    direct = ckpt_dir / "best_model.pth"
    if direct.exists():
        return direct
    candidates = sorted(ckpt_dir.glob("*F1*.pth")) + sorted(ckpt_dir.glob("*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found under {ckpt_dir}")
    return candidates[-1]


def _parse_args() -> argparse.Namespace:
    registry = _load_registry()
    datasets = _load_datasets()
    parser = argparse.ArgumentParser(description="Run a test sweep on a trained cd-model checkpoint.")
    parser.add_argument("--model", required=True, choices=sorted(registry) + ["all"])
    parser.add_argument("--dataset", required=True, choices=datasets + ["all"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _evaluate_one(model: str, dataset: str, checkpoint: str | None, dry_run: bool) -> int:
    cfg = load_dataset_config(dataset)
    if dry_run:
        print(f"[EVAL-DRY-RUN] model={model} dataset={dataset} data_root={cfg['data_root']}")
        return 0
    ckpt = Path(checkpoint) if checkpoint else _best_checkpoint(model, dataset)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    print(f"[EVAL] model={model} dataset={dataset} checkpoint={ckpt}")
    if dry_run:
        return 0
    raise NotImplementedError(
        f"Model architecture loader for {model} is not wired yet. Dataset config resolved to {cfg['data_root']}."
    )


def main() -> int:
    args = _parse_args()
    models = sorted(_load_registry()) if args.model == "all" else [args.model]
    datasets = _load_datasets() if args.dataset == "all" else [args.dataset]
    rows = []
    for model in models:
        for dataset in datasets:
            try:
                code = _evaluate_one(model, dataset, args.checkpoint, args.dry_run)
                rows.append((model, dataset, "complete" if code == 0 else "failed"))
            except FileNotFoundError as exc:
                print(f"[MISSING] {model}/{dataset}: {exc}")
                rows.append((model, dataset, "missing"))
            except NotImplementedError as exc:
                print(f"[TODO] {model}/{dataset}: {exc}")
                rows.append((model, dataset, "todo"))
    append_to_comparison_table()
    print("\nModel | Dataset | Status")
    print("--- | --- | ---")
    for model, dataset, status in rows:
        print(f"{model} | {dataset} | {status}")
    return 0 if all(status == "complete" for _, _, status in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
