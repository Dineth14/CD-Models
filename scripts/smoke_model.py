#!/usr/bin/env python3
"""Verification suite for ONE model (run in its own process; see scripts/smoke_all.py).

Steps recorded individually (pass/fail + error): instantiate, forward_256, output_shape, logits_finite,
backward, nonzero_grads, train_step, checkpoint_roundtrip, params, engine_run (1 epoch train+val+test on a
synthetic 256x256 dataset via the real engine), metrics_sane.  Synthetic data only: this verifies the
adapter plumbing, NOT benchmark performance.
"""
import argparse, json, os, sys, tempfile, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    import numpy as np, torch
    from cdbench.registry import build_adapter, get_spec
    from cdbench.configuration.loader import resolve_run_config
    res = {"model": a.model, "device": a.device, "steps": {}, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

    def step(name, fn):
        t = time.time()
        try:
            v = fn(); res["steps"][name] = {"ok": True, "s": round(time.time() - t, 1), **({"value": v} if v is not None else {})}; return True
        except BaseException as e:
            res["steps"][name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "tb": traceback.format_exc()[-600:]}; return False

    spec = get_spec(a.model)
    cfg = resolve_run_config(a.model, "sysu", overrides={"training": {"batch_size": 2, "workers": 0, "epochs": a.epochs, "input_size": [256, 256], "mixed_precision": "off", "tensorboard": False}})
    st = {}
    def inst():
        st["ad"] = build_adapter(cfg); st["m"] = st["ad"].build_model(cfg).to(a.device); st["ad"].native_threshold
    if not step("instantiate", inst):
        return finish(res, a)
    ad, m = st["ad"], st["m"]
    x1 = torch.randn(2, 3, 256, 256, device=a.device); x2 = torch.randn(2, 3, 256, 256, device=a.device)
    y = (torch.rand(2, 1, 256, 256, device=a.device) > 0.8).float()
    m.train()
    def fwd():
        st["out"] = ad.forward(m, x1, x2); st["lg"] = ad.get_prediction_logits(st["out"])
    ok = step("forward_256", fwd)
    if ok:
        step("output_shape", lambda: (_ for _ in ()).throw(AssertionError(f"logits {tuple(st['lg'].shape)}")) if tuple(st["lg"].shape) != (2, 1, 256, 256) else list(st["lg"].shape))
        step("logits_finite", lambda: (_ for _ in ()).throw(AssertionError("non-finite logits")) if not torch.isfinite(st["lg"]).all() else None)
        def bwd():
            m.zero_grad(); loss = ad.compute_loss(st["out"], y, cfg)["total"]; loss.backward(); st["loss"] = float(loss); return {"loss": st["loss"]}
        if step("backward", bwd):
            def grads():
                nz = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0); tot = sum(1 for p in m.parameters() if p.requires_grad)
                if nz == 0: raise AssertionError("all gradients zero/None")
                return {"params_with_nonzero_grad": nz, "trainable_tensors": tot}
            step("nonzero_grads", grads)
            def tstep():
                opt = torch.optim.AdamW(m.parameters(), lr=1e-4); opt.step(); opt.zero_grad()
                out = ad.forward(m, x1, x2); l = ad.compute_loss(out, y, cfg)["total"]; l.backward(); opt.step(); return {"loss_after": float(l)}
            step("train_step", tstep)
        def ckpt():
            p = Path(tempfile.mkdtemp()) / "c.pth"; torch.save({"model": m.state_dict()}, p)
            m2 = ad.build_model(cfg).to(a.device); m2.load_state_dict(torch.load(p, map_location=a.device)["model"]); m.eval(); m2.eval()
            with torch.no_grad(): d = (ad.get_prediction_logits(ad.forward(m, x1, x2)) - ad.get_prediction_logits(ad.forward(m2, x1, x2))).abs().max().item()
            if d > 1e-4: raise AssertionError(f"reload mismatch {d}")
            return {"max_abs_diff": d}
        step("checkpoint_roundtrip", ckpt)
    step("params", lambda: sum(p.numel() for p in m.parameters()))
    # real engine run on synthetic data
    def engine():
        from PIL import Image
        from cdbench.data.audit import audit_manifest
        from cdbench.data.prepare import prepare_dataset
        from cdbench.engine.pipeline import execute_run
        tmp = Path(tempfile.mkdtemp()); rng = np.random.default_rng(0); root = tmp / "ds"
        for split, n in {"train": 8, "val": 4, "test": 4}.items():
            for d in ("A", "B", "label"): (root / split / d).mkdir(parents=True)
            (root / "list").mkdir(exist_ok=True)
            with open(root / "list" / f"{split}.txt", "w") as fh:
                for i in range(n):
                    base = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8); mk = np.zeros((256, 256), np.uint8); yy, xx = rng.integers(10, 200, 2); mk[yy:yy + 40, xx:xx + 40] = 1
                    post = base.copy(); post[mk == 1] = 255 - post[mk == 1]
                    for d, arr in (("A", base), ("B", post)): Image.fromarray(arr).save(root / split / d / f"{i}.png")
                    Image.fromarray(mk * 255).save(root / split / "label" / f"{i}.png"); fh.write(f"{i}.png\n")
        dcfg = {"name": "synth", "protocol_id": "smoke", "root": str(root), "input_size": [256, 256], "mask_encoding": "0_255", "known_leakage": False,
                "builder": {"kind": "list_files", "split_dirs": {"train": "train", "val": "val", "test": "test"}, "t1_dir": "A", "t2_dir": "B", "mask_dir": "label", "mask_exts": ["png"]}}
        os.environ["CDBENCH_DATASETS"] = str(tmp / "datasets"); os.environ["CDBENCH_EXPERIMENTS"] = str(tmp / "exp")
        ms = prepare_dataset({"dataset": dcfg}, out_root=tmp / "datasets" / "manifests"); audit_manifest(ms, "0_255", out_path=ms.directory / "audit.json")
        c = dict(cfg); c["dataset"] = dcfg; c["smoke"] = True
        s = execute_run(c, build_adapter(c), family=spec.family, device=a.device)
        rd = next((tmp / "exp").glob("*/*/*/run_*")); ft = json.loads((rd / "metrics" / "final_test.json").read_text())
        res["engine_summary"] = {"status": s["status"], "test": s["test"], "latest_removed": not (rd / "checkpoints" / "latest.pth").exists(), "best_exists": (rd / "checkpoints" / "best.pth").exists()}
        for k in ("precision", "recall", "f1", "iou", "oa", "bf1"):
            if not (0.0 <= ft[k] <= 1.0): raise AssertionError(f"metric {k}={ft[k]} out of range")
        # --- acceptance checks on the finished run (validation saved every epoch, best selected by val F1, BF1 == shared evaluator)
        import csv
        hist = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
        if len(hist) != a.epochs: raise AssertionError(f"expected {a.epochs} history rows, got {len(hist)}")
        from cdbench.engine.checkpoint import verify_best_checkpoint
        meta = verify_best_checkpoint(rd / "checkpoints" / "best.pth")
        if abs(float(meta["val_f1"]) - max(float(r["val_f1"]) for r in hist)) > 1e-12: raise AssertionError("best.pth is not the max-val-F1 epoch")
        from cdbench.data.manifest import ManifestSet
        from cdbench.data.dataset import ChangeDetectionDataset
        from cdbench.metrics import BoundaryAccumulator
        from cdbench.engine.pipeline import retest_run
        (rd / "predictions").mkdir(exist_ok=True)
        retest_run(str(rd), lambda _c: build_adapter(c), device=a.device, save_predictions=True)
        ft2 = json.loads((rd / "metrics" / "final_test.json").read_text())
        tds = ChangeDetectionDataset(ms, "test", input_size=cfg["training"]["input_size"], mask_encoding="0_255", train=False)
        ba = BoundaryAccumulator(tolerance=2.0)
        for i in range(len(tds)):
            it = tds[i]; pr = np.asarray(Image.open(rd / "predictions" / f"{it['sample_id']}.png")) > 127
            ba.update(pr[None, None], (it["mask"].numpy() > 0.5)[None])
        bf_ref = ba.compute()["bf1"]
        if abs(bf_ref - ft2["bf1"]) > 1e-9: raise AssertionError(f"BF1 from saved predictions {bf_ref} != engine {ft2['bf1']}")
        res["engine_checks"] = {"epochs": a.epochs, "best_is_max_val_f1": True, "bf1_recomputed_from_saved_predictions": bf_ref}
        return {"final_test_f1": ft["f1"]}
    step("engine_run", engine)
    return finish(res, a)


def finish(res, a):
    res["all_ok"] = all(v["ok"] for v in res["steps"].values())
    Path(a.out).write_text(json.dumps(res, indent=1)); print(a.model, "ALL OK" if res["all_ok"] else "FAILED: " + ",".join(k for k, v in res["steps"].items() if not v["ok"]))


if __name__ == "__main__":
    main()
