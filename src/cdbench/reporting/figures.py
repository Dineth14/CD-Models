"""Standardised qualitative comparison figures (several models on the SAME test samples).

Panels per sample: T1, T2, ground truth (top row); per model: predicted mask, semantic error map, boundary comparison.

Error map:      TP green, FP red, FN blue, TN dark background.
Boundary map:   GT contour green, predicted contour red, exact pixel overlap yellow.  Exact overlap in this picture is NOT
                the tolerance-based BF1 matching (BF1 matches boundary pixels within 2 px Euclidean distance).

Sample selection is deterministic (criteria below + seeded hash tie-break) and written to ``selection.json``; the reference model
is the first run given.  Categories (each includes cases that look bad as well as good):
  best / worst          highest / lowest per-image F1 among samples whose reference mask is non-empty (reference model)
  small_buildings       smallest mean reference-component area (non-empty reference)
  dense_buildings       most reference components
  irregular_contours    highest isoperimetric ratio  boundary_px / (2*sqrt(pi*area))  (1 = disc-like)
  weak_boundaries       largest (F1 - BF1) gap: region right, contour wrong (reference model)
  fragmented_predictions  highest (#pred components / #ref components) over all given models
  large_changes         largest reference area
  empty_predictions     reference non-empty but the reference model predicts nothing (seeded choice among them)
Categories with no qualifying sample are recorded as empty, not substituted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader

from cdbench.metrics.boundary import boundary_f1_single, extract_boundary

CATEGORIES = ("best", "worst", "small_buildings", "dense_buildings", "irregular_contours", "weak_boundaries",
              "fragmented_predictions", "large_changes", "empty_predictions")
EIGHT = ndi.generate_binary_structure(2, 2)
GREEN, RED, BLUE, YELLOW, DARK = (0, 200, 0), (220, 0, 0), (0, 90, 255), (255, 220, 0), (25, 25, 25)


def error_map(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    p, g = pred.astype(bool), ref.astype(bool)
    img = np.empty(p.shape + (3,), np.uint8)
    img[:] = DARK
    img[p & g] = GREEN
    img[p & ~g] = RED
    img[~p & g] = BLUE
    return img


def boundary_map(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    bp, bg = extract_boundary(pred).astype(bool), extract_boundary(ref).astype(bool)
    img = np.empty(pred.shape + (3,), np.uint8)
    img[:] = DARK
    img[bg] = GREEN
    img[bp] = RED
    img[bp & bg] = YELLOW
    return img


def _tiebreak(seed: int, sid: str) -> str:
    return hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest()


def _gt_features(ref: np.ndarray) -> dict:
    lab, n = ndi.label(ref.astype(bool), structure=EIGHT)
    area = int(ref.sum())
    bl = int(extract_boundary(ref).sum())
    return {"area": area, "n_components": n, "mean_component_area": (area / n) if n else 0.0,
            "irregularity": (bl / (2 * np.sqrt(np.pi * area))) if area else 0.0}


def select_samples(stats: dict[str, dict[str, dict]], models: list[str], per_category: int = 1, seed: int = 0) -> dict[str, list[str]]:
    """stats[model][sample_id] -> {f1, bf1, pred_empty, frag, area, n_components, mean_component_area, irregularity}."""
    ref = stats[models[0]]
    nonempty = [s for s, v in ref.items() if v["area"] > 0]

    def top(ids, key, reverse=True):
        return [s for s in sorted(ids, key=lambda s: ((-key(s) if reverse else key(s)), _tiebreak(seed, s)))][:per_category]

    sel = {
        "best": top(nonempty, lambda s: ref[s]["f1"]),
        "worst": top(nonempty, lambda s: ref[s]["f1"], reverse=False),
        "small_buildings": top(nonempty, lambda s: ref[s]["mean_component_area"], reverse=False),
        "dense_buildings": top(nonempty, lambda s: ref[s]["n_components"]),
        "irregular_contours": top(nonempty, lambda s: ref[s]["irregularity"]),
        "weak_boundaries": top(nonempty, lambda s: ref[s]["f1"] - (ref[s]["bf1"] if ref[s]["bf1"] == ref[s]["bf1"] else 0.0)),
        "fragmented_predictions": top(nonempty, lambda s: max(stats[m][s]["frag"] for m in models if s in stats[m])),
        "large_changes": top(nonempty, lambda s: ref[s]["area"]),
        "empty_predictions": sorted([s for s in nonempty if ref[s]["pred_empty"]], key=lambda s: _tiebreak(seed, s))[:per_category],
    }
    return sel


@torch.no_grad()
def predict_run(run_ref: str, device: str = "cuda:0", max_batches: int | None = None) -> dict:
    """Reload best.pth with its stored validation threshold; return {sample_id: dict(pred, ref, t1, t2)} for the test split."""
    from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD, ChangeDetectionDataset
    from cdbench.data.manifest import ManifestSet
    from cdbench.engine.checkpoint import load_checkpoint, verify_best_checkpoint
    from cdbench.engine.pipeline import manifest_dir_for
    from cdbench.engine.run import find_run
    from cdbench.engine.trainer import resolve_amp
    from cdbench.registry import build_adapter

    run = find_run(run_ref)
    cfg = run.read_config()
    meta = verify_best_checkpoint(run.best)
    ms = ManifestSet.load(manifest_dir_for(cfg))
    adapter = build_adapter(cfg)
    dev = torch.device(device)
    model = adapter.build_model(cfg).to(dev)
    model.load_state_dict(load_checkpoint(run.best)["model"])
    model.eval()
    t = cfg["training"]
    ds = ChangeDetectionDataset(ms, ms.reported_split, input_size=t["input_size"], mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=False)
    loader = DataLoader(ds, batch_size=t.get("eval_batch_size", t["batch_size"]), shuffle=False, num_workers=t.get("workers", 0))
    enabled, dtype, _ = resolve_amp(t.get("mixed_precision", "auto"), dev)
    mean, std = np.asarray(IMAGENET_MEAN, np.float32).reshape(3, 1, 1), np.asarray(IMAGENET_STD, np.float32).reshape(3, 1, 1)
    out = {}
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        a, b = batch["image_t1"].to(dev), batch["image_t2"].to(dev)
        with torch.autocast(dev.type, dtype=dtype, enabled=enabled):
            o = adapter.forward(model, a, b)
        prob = torch.sigmoid(adapter.get_prediction_logits(o).float()).cpu().numpy()
        for i, sid in enumerate(batch["sample_id"]):
            img = lambda x: (np.clip((x.numpy() * std + mean), 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
            out[sid] = {"pred": prob[i, 0] >= meta["threshold"], "ref": batch["mask"][i, 0].numpy() > 0.5,
                        "t1": img(batch["image_t1"][i]), "t2": img(batch["image_t2"][i])}
    return {"model": cfg["model"]["name"], "run": run.run_id, "threshold": meta["threshold"], "samples": out, "split": ms.reported_split}


def _stats(samples: dict) -> dict:
    res = {}
    for sid, v in samples.items():
        p, g = v["pred"], v["ref"]
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
        bf = boundary_f1_single(p, g, 2.0)
        n_ref = ndi.label(g, structure=EIGHT)[1]
        n_pred = ndi.label(p, structure=EIGHT)[1]
        res[sid] = {"f1": f1, "bf1": bf["bf1"] if "bf1" in bf else float("nan"), "pred_empty": not p.any(),
                    "frag": (n_pred / n_ref) if n_ref else 0.0, **_gt_features(g)}
    return res


def make_figures(run_refs: list[str], out_dir: Path, *, per_category: int = 1, seed: int = 0, device: str = "cuda:0",
                 max_batches: int | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preds = [predict_run(r, device, max_batches) for r in run_refs]
    names = [f"{p['model']} ({p['run'].split('__')[-1]})" for p in preds]
    stats = {n: _stats(p["samples"]) for n, p in zip(names, preds)}
    sel = select_samples(stats, names, per_category, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cat, ids in sel.items():
        for sid in ids:
            base = preds[0]["samples"][sid]
            fig, axes = plt.subplots(1 + len(preds), 3, figsize=(9, 3 * (1 + len(preds))), squeeze=False)
            for ax, (img, title) in zip(axes[0], ((base["t1"], "T1"), (base["t2"], "T2"), (error_map(base["ref"], base["ref"]), "ground truth"))):
                ax.imshow(img); ax.set_title(title, fontsize=9)
            for r, (n, p) in enumerate(zip(names, preds), 1):
                s = p["samples"][sid]
                axes[r][0].imshow(error_map(s["pred"], s["pred"])); axes[r][0].set_title(f"{n}: prediction", fontsize=8)
                axes[r][1].imshow(error_map(s["pred"], s["ref"])); axes[r][1].set_title("error: TP green FP red FN blue", fontsize=8)
                axes[r][2].imshow(boundary_map(s["pred"], s["ref"])); axes[r][2].set_title("contours: GT green pred red overlap yellow", fontsize=8)
            for ax in axes.ravel():
                ax.axis("off")
            fig.suptitle(f"{cat}: {sid}   (exact contour overlap != tolerance-based BF1 matching)", fontsize=9)
            fig.tight_layout()
            path = out_dir / f"{cat}__{sid.replace('/', '_')}.png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(str(path))
    sel_doc = {"seed": seed, "reference_model": names[0], "models": names, "per_category": per_category,
               "selection": sel, "figures": written, "criteria": __doc__.split("Categories")[0].strip()}
    (out_dir / "selection.json").write_text(json.dumps(sel_doc, indent=2))
    return sel_doc
