#!/usr/bin/env python3
"""Standardised resource profile of one model at a fixed paired input (default 2 x 3x256x256).

Measures (all on THIS machine/GPU; the GPU name, torch version and settings are written with the numbers so figures are
only compared with figures produced by the same protocol — never with published FPS):
  params_total / params_trainable / params_inference  (inference params = parameters used in the eval forward; counted as
                                                       params with requires_grad or buffers touched is not tracked: reported = total)
  gflops          fvcore FlopCountAnalysis on one paired forward (batch 1); 'N/A' if the model has ops fvcore cannot trace
  train_peak_mem_mb / infer_peak_mem_mb   torch.cuda.max_memory_allocated during a train step / an eval forward at --batch
  train_throughput_img_s / infer_fps      median of --repeats timed iterations after --warmup, with cuda synchronisation
  checkpoint_mb   size of best.pth when --run is given, else state_dict bytes
Writes <run>/metrics/efficiency.json when --run is given (read by the leaderboard), else prints JSON.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--run"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--size", type=int, default=256); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--repeats", type=int, default=30)
ap.add_argument("--out")
a = ap.parse_args()

import torch
from cdbench.configuration.loader import resolve_run_config
from cdbench.registry import build_adapter

cfg = resolve_run_config(a.model, "sysu", overrides={"training": {"batch_size": a.batch, "workers": 0, "input_size": [a.size, a.size], "mixed_precision": "off"}})
ad = build_adapter(cfg)
dev = torch.device(a.device)
model = ad.build_model(cfg).to(dev)
res = {"model": a.model, "profile_resolution": [a.size, a.size], "batch": a.batch, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__, "precision": "fp32 (no autocast)",
       "protocol": "paired random inputs, warmup+median timing, cuda synchronised; synthetic data (no loader cost)"}
res["params_total"] = sum(p.numel() for p in model.parameters())
res["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
res["params_inference"] = res["params_total"]

def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

x1 = torch.randn(a.batch, 3, a.size, a.size, device=dev); x2 = torch.randn_like(x1)
y = (torch.rand(a.batch, 1, a.size, a.size, device=dev) > 0.8).float()
edge = (torch.rand_like(y) > 0.9).float()
kw = {"edge": edge} if getattr(ad, "needs_edge_target", False) else {}

# FLOPs (batch 1, eval)
try:
    from fvcore.nn import FlopCountAnalysis
    class W(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, p, q): return ad.get_prediction_logits(ad.forward(s.m, p, q))
    model.eval()
    fa = FlopCountAnalysis(W(model), (x1[:1], x2[:1])); fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
    res["gflops"] = fa.total() / 1e9
    res["gflops_note"] = "fvcore counts one multiply-add as one flop; ops fvcore cannot trace (custom CUDA kernels, e.g. selective scan) are NOT counted"
except Exception as e:
    res["gflops"] = "N/A"; res["gflops_note"] = f"{type(e).__name__}: {str(e)[:160]}"

def timed(fn):
    for _ in range(a.warmup): fn()
    sync(); ts = []
    for _ in range(a.repeats):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

# inference
model.eval()
if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(dev)
def inf():
    with torch.no_grad(): ad.get_prediction_logits(ad.forward(model, x1, x2))
t_inf = timed(inf)
res["infer_fps"] = a.batch / t_inf; res["infer_latency_ms_per_batch"] = t_inf * 1e3
res["infer_peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else "N/A"
# train
model.train(); opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(dev)
def step():
    opt.zero_grad(set_to_none=True); out = ad.forward(model, x1, x2); ad.compute_loss(out, y, cfg, **kw)["total"].backward(); opt.step()
t_tr = timed(step)
res["train_throughput_img_s"] = a.batch / t_tr
res["train_peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else "N/A"
# checkpoint size
if a.run:
    from cdbench.engine.run import find_run
    run = find_run(a.run); best = run.best
    res["checkpoint_mb"] = best.stat().st_size / 2**20 if best.exists() else "N/A"
else:
    import io
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); res["checkpoint_mb"] = buf.tell() / 2**20
res["fps"] = res["infer_fps"]
txt = json.dumps(res, indent=2, default=str)
if a.run:
    (run.metrics / "efficiency.json").write_text(txt)
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(txt)
print(txt)
