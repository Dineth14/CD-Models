"""Final held-out test evaluation from best.pth with the validation-selected threshold."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cdbench.adapters.base import BCDModelAdapter
from cdbench.data.dataset import ChangeDetectionDataset
from cdbench.data.manifest import ManifestSet
from cdbench.metrics import MetricAccumulator
from cdbench.utils.io import write_json

from .checkpoint import load_checkpoint, verify_best_checkpoint
from .run import RunDir
from .trainer import resolve_amp


@torch.no_grad()
def run_test(cfg: dict, adapter: BCDModelAdapter, run: RunDir, manifest: ManifestSet, *,
             device="cuda:0", checkpoint: Path | None = None, save_predictions: bool = False,
             max_batches: int | None = None, threshold_override: float | None = None, split: str | None = None) -> dict:
    """Reload best.pth, apply its stored threshold, evaluate the reported split once, write result files.

    The reported split is the independent ``test`` split when the protocol has one.  For protocols WITHOUT an independent
    test partition (orbit_v1 LEVIR-CD+) it is ``val``: the result is written to ``final_validation.json``, labelled
    ``result_split: validation`` / ``independent_test: false`` and is never stored under a test name."""
    split = split or manifest.reported_split
    if split == "test" and not manifest.has_test:
        raise RuntimeError(f"protocol '{manifest.protocol_id}' has no independent test partition")
    t = cfg["training"]
    device = torch.device(device)
    ck_path = Path(checkpoint) if checkpoint else run.best
    meta = verify_best_checkpoint(ck_path)  # raises if unusable
    ck = load_checkpoint(ck_path)
    threshold = meta["threshold"] if threshold_override is None else threshold_override
    model = adapter.build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ds = ChangeDetectionDataset(manifest, split, input_size=t["input_size"], mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"),
                                train=False)
    loader = DataLoader(ds, batch_size=t.get("eval_batch_size", t["batch_size"]), shuffle=False,
                        num_workers=t.get("workers", 4), pin_memory=True)
    acc = MetricAccumulator(threshold=threshold, keep_per_image=True,
                            legacy_bf1=cfg.get("metrics", {}).get("legacy_bf1", False))
    enabled, dtype, _ = resolve_amp(t.get("mixed_precision", "auto"), device)
    pred_dir = run.path / "predictions"
    t0 = time.time()
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        a, b, y = (batch[k].to(device) for k in ("image_t1", "image_t2", "mask"))
        with torch.autocast(device.type, dtype=dtype, enabled=enabled):
            out = adapter.forward(model, a, b)
        prob = torch.sigmoid(adapter.get_prediction_logits(out).float()).cpu().numpy()
        tgt = y.cpu().numpy()
        acc.update(prob, tgt, sample_ids=list(batch["sample_id"]))
        if save_predictions:
            from PIL import Image
            for i, sid in enumerate(batch["sample_id"]):
                out_png = pred_dir / f"{sid}.png"          # sample ids may contain '/' (e.g. test/0123)
                out_png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(((prob[i, 0] >= threshold) * 255).astype(np.uint8)).save(out_png)
    res = acc.compute()
    is_test = split == "test"
    res.update({"split": split, "result_split": "test" if is_test else "validation", "independent_test": is_test,
                "selection_split": "validation",
                "note": None if is_test else "validation split: also used for checkpoint and threshold selection; NOT an independent held-out test",
                "n_samples": len(acc.per_image), "checkpoint": str(ck_path),
                "checkpoint_epoch": meta["epoch"], "threshold_source": meta.get("threshold_source", "validation"),
                "protocol": cfg.get("protocol", {}), "manifest_hash": manifest.manifest_hash(),
                "eval_seconds": time.time() - t0, "truncated": bool(max_batches)})
    write_json(run.metrics / ("final_test.json" if is_test else "final_validation.json"), res)
    write_json(run.metrics / "confusion_matrix.json",
               {"labels": ["unchanged", "changed"], "matrix_rows_true_cols_pred": [[res["tn"], res["fp"]], [res["fn"], res["tp"]]]})
    acc.write_per_image_csv(run.metrics / ("per_image_test.csv" if is_test else "per_image_val.csv"))
    return res
