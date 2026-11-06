#!/usr/bin/env python3
"""Dataset-compatibility check for the PeftCD-SAM2 adapters on the four ORBIT datasets (read-only: existing manifests, no new splits).

For each dataset: resolve the run config (a blocked dataset is reported, never bypassed), load the verified manifest, read one train and one
validation sample through the shared loader, and push the validation sample through the adapter on CPU (shape, finiteness, loss, prediction).
Writes results/reports/peftcd_sam2/dataset_compat.json.
"""
import json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def main():
    import torch
    from cdbench.configuration.loader import DatasetBlockedError, resolve_run_config
    from cdbench.data.dataset import ChangeDetectionDataset
    from cdbench.data.manifest import ManifestSet
    from cdbench.engine.pipeline import manifest_dir_for
    from cdbench.registry import build_adapter
    out = {}
    ad = None
    for dataset in ("dsifn", "sysu", "whu", "levir_plus"):
        rec = out[dataset] = {}
        try:
            cfg = resolve_run_config("peftcd_sam2_adapter", dataset, protocol="orbit_v1",
                                     overrides={"training": {"workers": 0, "mixed_precision": "off", "tensorboard": False}})
        except DatasetBlockedError as e:
            rec.update(status="BLOCKED", detail=str(e)[:400]); continue
        except Exception as e:
            rec.update(status="CONFIG_ERROR", detail=f"{type(e).__name__}: {e}"[:400]); continue
        try:
            md = manifest_dir_for(cfg)
            ms = ManifestSet.load(md)
            size = tuple(cfg["training"].get("input_size") or (256, 256))
            rec.update(status="OK", manifest=str(md), counts=ms.meta.get("counts"), input_size=list(size),
                       mask_encoding=cfg["dataset"].get("mask_encoding"), batch_size=cfg["training"].get("batch_size"))
            for split in ("train", "val"):
                ds = ChangeDetectionDataset(ms, split, input_size=size, mask_encoding=cfg["dataset"].get("mask_encoding", "0_255"), train=(split == "train"))
                s = ds[0]
                assert tuple(s["image_t1"].shape) == (3, *size) and tuple(s["mask"].shape) == (1, *size)
                assert torch.isfinite(s["image_t1"]).all() and torch.isfinite(s["image_t2"]).all()
                assert set(s["mask"].unique().tolist()) <= {0.0, 1.0}
                rec[f"{split}_sample"] = {"len": len(ds), "id": s["sample_id"], "mask_positive_fraction": float(s["mask"].mean())}
            if ad is None:
                ad = build_adapter(cfg); model = ad.build_model(cfg).eval()
            t = time.time()
            with torch.no_grad():
                o = ad.forward(model, s["image_t1"][None], s["image_t2"][None])
                lg = ad.get_prediction_logits(o)
                loss = ad.compute_loss(o, s["mask"][None], cfg)["total"]
            assert tuple(lg.shape) == (1, 1, *size) and torch.isfinite(lg).all() and torch.isfinite(loss)
            rec["cpu_forward"] = {"logits_shape": list(lg.shape), "loss": float(loss), "seconds": round(time.time() - t, 1)}
        except BaseException as e:
            rec.update(status="FAILED", detail=f"{type(e).__name__}: {e}"[:400], tb=traceback.format_exc()[-500:])
    p = ROOT / "results" / "reports" / "peftcd_sam2" / "dataset_compat.json"
    p.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v["status"], v.get("counts", ""), v.get("detail", "")[:120])


if __name__ == "__main__":
    main()
