"""Universal training engine: one epoch = one full traversal of the train loader."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cdbench.adapters.base import BCDModelAdapter
from cdbench.data.dataset import ChangeDetectionDataset
from cdbench.data.manifest import ManifestSet
from cdbench.metrics import ValidationAccumulator
from cdbench.utils.io import write_json

from .checkpoint import load_checkpoint, save_checkpoint
from .early_stopping import (REASON_MAX_EPOCHS, REASON_PATIENCE, REASON_STOP_REQUEST, EarlyStopping, honour_stop_request,
                             read_history, stop_requested)
from .run import HISTORY_BASE, RunDir


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def set_seed(seed: int, deterministic: bool) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = False
    return {"seed": seed, "deterministic_requested": deterministic,
            "note": ("deterministic algorithms requested (warn_only); some CUDA ops may still be nondeterministic"
                     if deterministic else "nondeterministic CUDA kernels (atomicAdd in backward of e.g. interpolate/index ops) are not excluded")}


def edge_spec_for(cfg: dict):
    """EdgeSpec from the model's ``edge_targets:`` block (None for non-edge models)."""
    from cdbench.data.edge import EdgeSpec
    from cdbench.registry import get_spec
    block = (cfg.get("model") or {}).get("edge_targets")
    if block is None:
        try:
            block = get_spec(cfg["model"]["name"]).raw.get("edge_targets")
        except Exception:
            block = None
    return EdgeSpec.from_cfg(block)


def _loss_kwargs(adapter, batch, device) -> dict:
    return {"edge": batch["edge"].to(device, non_blocking=True)} if getattr(adapter, "needs_edge_target", False) else {}


def build_loaders(cfg: dict, manifest: ManifestSet, *, distributed: bool = False):
    t, d = cfg["training"], cfg["dataset"]
    kw = dict(input_size=t["input_size"], mask_encoding=d.get("mask_encoding", "0_255"), seed=t["seed"],
              edge_spec=edge_spec_for(cfg))
    train_ds = ChangeDetectionDataset(manifest, "train", **kw)
    val_ds = ChangeDetectionDataset(manifest, "val", **kw)
    sampler = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(train_ds, shuffle=True, seed=t["seed"], drop_last=True)
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=sampler is None, sampler=sampler,
                              num_workers=t.get("workers", 4), drop_last=True, pin_memory=True,
                              persistent_workers=t.get("workers", 4) > 0,
                              generator=torch.Generator().manual_seed(t["seed"]))
    val_loader = DataLoader(val_ds, batch_size=t.get("eval_batch_size", t["batch_size"]), shuffle=False,
                            num_workers=t.get("workers", 4), pin_memory=True)
    return train_loader, val_loader


def build_optimizer(model, adapter: BCDModelAdapter, cfg: dict):
    o = cfg["training"]["optimizer"]
    groups = adapter.get_optimizer_groups(model, cfg) or [{"params": [p for p in model.parameters() if p.requires_grad]}]
    name = o["name"].lower()
    lr, wd = o["lr"], o.get("weight_decay", 0.0)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd, betas=tuple(o.get("betas", (0.9, 0.999))))
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, weight_decay=wd, betas=tuple(o.get("betas", (0.9, 0.999))))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, weight_decay=wd, momentum=o.get("momentum", 0.9))
    raise ValueError(f"unknown optimizer '{o['name']}' (adamw|adam|sgd)")


def lr_lambda(sched: dict, total_steps: int, steps_per_epoch: int):
    kind = sched.get("name", "cosine").lower()
    warm = int(sched.get("warmup_epochs", 0) * steps_per_epoch)
    min_ratio = sched.get("min_lr_ratio", 0.0)
    power = sched.get("power", 0.9)
    floor = bool(sched.get("floor", False))     # PeftCD form: factor = max(raw, min_lr_ratio) with raw = step/warm, then (1-progress)**power; off for every shared schedule

    def f(step: int) -> float:
        if warm and step < warm:
            return max(step / warm, min_ratio) if floor else (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        prog = min(max(prog, 0.0), 1.0)
        if kind == "cosine":
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
        if kind == "poly":
            if floor:
                return max((1 - prog) ** power, min_ratio)
            return min_ratio + (1 - min_ratio) * (1 - prog) ** power
        if kind == "step":
            every = sched.get("step_epochs", 50) * steps_per_epoch
            return sched.get("gamma", 0.1) ** (step // every)
        if kind == "constant":
            return 1.0
        raise ValueError(f"unknown scheduler '{kind}' (cosine|poly|step|constant)")
    return f


def resolve_amp(mode: str, device: torch.device) -> tuple[bool, torch.dtype | None, bool]:
    """-> (enabled, dtype, use_grad_scaler)"""
    if mode is False:               # YAML 1.1 reads an unquoted ``off`` as boolean False
        mode = "off"
    if device.type != "cuda" or mode == "off":
        return False, None, False
    if mode == "auto":
        mode = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if mode == "bf16":
        return True, torch.bfloat16, False
    if mode == "fp16":
        return True, torch.float16, True
    raise ValueError(f"mixed_precision must be auto|bf16|fp16|off, got {mode}")


def is_better(new: dict, best: dict | None) -> bool:
    """Deterministic checkpoint selection: higher val F1; tie -> higher val BF1; tie -> earlier epoch (keep old)."""
    if best is None:
        return True
    eps = 1e-12
    if new["val_f1"] > best["val_f1"] + eps:
        return True
    if new["val_f1"] < best["val_f1"] - eps:
        return False
    nb, bb = new.get("val_bf1"), best.get("val_bf1")
    nb = -1.0 if nb is None else nb
    bb = -1.0 if bb is None else bb
    return nb > bb + eps


@torch.no_grad()
def evaluate_split(model, adapter, loader, cfg, device, amp_cfg, *, with_loss=True, max_batches=None, log=None):
    """Validation pass over (up to max_batches of) a loader; returns (metrics, mean_loss, extra_loss_means)."""
    t = cfg["training"]
    fixed = adapter.native_threshold if t.get("threshold_source") == "native" else None
    if t.get("threshold_source") == "fixed":
        fixed = t["threshold"]
    acc = ValidationAccumulator(fixed_threshold=fixed, compute_boundary=t.get("val_bf1", True),
                                boundary_tolerance=cfg["metrics"]["boundary_tolerance"] if "metrics" in cfg else 2.0)
    enabled, dtype, _ = amp_cfg
    model.eval()
    tot, n, warned, edge_acc = 0.0, 0, False, None
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        a, b, y = (batch[k].to(device, non_blocking=True) for k in ("image_t1", "image_t2", "mask"))
        with torch.autocast(device.type, dtype=dtype, enabled=enabled):
            out = adapter.forward(model, a, b)
        logits = adapter.get_prediction_logits(out)
        if logits.shape[-2:] != y.shape[-2:]:
            raise RuntimeError(f"adapter produced logits {tuple(logits.shape)} for mask {tuple(y.shape)}")
        acc.update(torch.sigmoid(logits.float()).cpu().numpy(), y.cpu().numpy())
        if "edge" in batch:   # auxiliary edge-head diagnostics (validation edge targets are allowed); NOT the official output
            el = adapter.get_edge_logits(out)
            if el is not None:
                if edge_acc is None:
                    from cdbench.metrics import ConfusionAccumulator
                    edge_acc = ConfusionAccumulator()
                if el.shape[-2:] != y.shape[-2:]:
                    el = torch.nn.functional.interpolate(el.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
                edge_acc.update((torch.sigmoid(el.float()) > 0.5).cpu().numpy(), batch["edge"].numpy())
        if with_loss:
            try:
                with torch.autocast(device.type, dtype=dtype, enabled=enabled):
                    l = adapter.compute_loss(out, y, cfg, **_loss_kwargs(adapter, batch, device))["total"]
                tot += float(l) * y.shape[0]
                n += y.shape[0]
            except Exception as e:  # some upstream losses need train-mode outputs
                if not warned and log:
                    log.warning("validation loss unavailable in eval mode (%s: %s); recorded as NaN", type(e).__name__, e)
                warned = True
    metrics = acc.compute()
    if edge_acc is not None:
        metrics["edge_head_f1"] = edge_acc.compute()["f1"]
    return metrics, (tot / n if n else float("nan"))


def train_run(cfg: dict, adapter: BCDModelAdapter, run: RunDir, manifest: ManifestSet, *,
              resume: bool = False, device: str | torch.device = "cuda:0",
              max_train_batches: int | None = None, max_val_batches: int | None = None) -> dict:
    """Train for ``training.epochs`` epochs with per-epoch validation.  Does NOT run the test set."""
    t = cfg["training"]
    log = run.logger()
    device = torch.device(device)
    dist = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if dist:
        import torch.distributed as D
        D.init_process_group("nccl" if device.type == "cuda" else "gloo")
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            torch.cuda.set_device(device)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    main = rank == 0
    det = set_seed(t["seed"] + rank, t.get("deterministic", False))
    train_loader, val_loader = build_loaders(cfg, manifest, distributed=dist)
    model = adapter.build_model(cfg).to(device)
    if t.get("pretrained_path"):
        adapter.load_pretrained(model, t["pretrained_path"])
    if t.get("init_checkpoint") and not resume:   # opt-in WARM START from a full model state dict (strict); optimizer/scheduler start fresh
        _ick = load_checkpoint(Path(t["init_checkpoint"]), map_location="cpu")
        _sd = _ick.get("model_state_dict") or _ick["model"]
        model.load_state_dict(_sd, strict=True)
        log.info("warm start: loaded model weights from %s (source epoch %s); optimizer, scheduler and epoch counter start fresh",
                 t["init_checkpoint"], _ick.get("epoch", _ick.get("meta", {}).get("epoch", "?")))
    n_params = sum(p.numel() for p in model.parameters())
    base_model = model
    if dist:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = build_optimizer(base_model, adapter, cfg)
    accum = int(t.get("accumulation_steps", 1))
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    epochs = int(t["epochs"])
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(t.get("scheduler", {}), total_steps, steps_per_epoch))
    amp_cfg = resolve_amp(t.get("mixed_precision", "auto"), device)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_cfg[2])
    chash = cfg_hash(cfg)
    es = EarlyStopping.from_config(t.get("early_stopping"))      # patience counter; persisted in every checkpoint (see early_stopping.py)

    start_epoch, global_step, best = 0, 0, None
    if resume:
        ck = load_checkpoint(run.latest, map_location="cpu")
        if ck["meta"].get("config_hash") != chash:
            raise RuntimeError("cannot resume: resolved config differs from the one the checkpoint was trained with")
        base_model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, global_step, best = ck["meta"]["epoch"], ck["meta"]["global_step"], ck["meta"].get("best")
        if ck["meta"].get("early_stopping"):                      # resume WITHOUT resetting the patience counter
            es.load_state_dict(ck["meta"]["early_stopping"])
        else:                                                      # checkpoint written before early stopping existed: rebuild from history
            es.replay(read_history(run.history_csv, start_epoch))
        torch.set_rng_state(ck["rng"]["torch"])
        run.truncate_history(start_epoch)
        log.info("resumed from epoch %d (global step %d)", start_epoch, global_step)
    run.set_status("training", effective_batch_size=t["batch_size"] * accum * world,
                   global_batch_size=t["batch_size"] * accum * world, per_device_batch_size=t["batch_size"],
                   accumulation_steps=accum, world_size=world, steps_per_epoch=steps_per_epoch,
                   total_optimizer_steps_planned=total_steps, params=n_params, determinism=det,
                   train_samples=len(train_loader.dataset), val_samples=len(val_loader.dataset),
                   config_hash=chash)
    tb = None
    if main and t.get("tensorboard", True):
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(str(run.logs))
        except Exception as e:
            log.warning("tensorboard unavailable (%s); CSV/JSON logging only", e)
    t_train0 = time.time()
    extra_cols: list[str] = []
    clip = t.get("grad_clip_norm")
    log_every = int(t.get("log_interval", 50))      # batches between progress lines (0 = only the per-epoch line); not part of the config hash
    for epoch in range(start_epoch + 1, epochs + 1):
        t_ep = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_loader.dataset.set_epoch(epoch)
        if dist:
            train_loader.sampler.set_epoch(epoch)
        model.train()
        loss_sum, n_seen, comp_sum = 0.0, 0, {}
        optimizer.zero_grad(set_to_none=True)
        for bi, batch in enumerate(train_loader):
            if max_train_batches and bi >= max_train_batches:
                break
            a, b, y = (batch[k].to(device, non_blocking=True) for k in ("image_t1", "image_t2", "mask"))
            with torch.autocast(device.type, dtype=amp_cfg[1], enabled=amp_cfg[0]):
                out = adapter.forward(model, a, b)
                losses = adapter.compute_loss(out, y, cfg, **_loss_kwargs(adapter, batch, device))
            loss = losses["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch} batch {bi}: {float(loss)}")
            scaler.scale(loss / accum).backward()
            loss_sum += float(loss) * y.shape[0]
            n_seen += y.shape[0]
            for k, v in losses.items():
                if k != "total":
                    comp_sum[k] = comp_sum.get(k, 0.0) + float(v) * y.shape[0]
            last_batch = (bi + 1 == len(train_loader)) or (max_train_batches and bi + 1 == max_train_batches)
            if (bi + 1) % accum == 0 or last_batch:
                if clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            if main and log_every and ((bi + 1) % log_every == 0):
                el = time.time() - t_ep
                total_b = min(max_train_batches, len(train_loader)) if max_train_batches else len(train_loader)
                rate = (bi + 1) / max(el, 1e-9)
                log.info("epoch %03d/%d batch %d/%d loss %.4f %.2f it/s elapsed %s eta_epoch_train %s", epoch, epochs, bi + 1, total_b,
                         loss_sum / max(n_seen, 1), rate, time.strftime("%H:%M:%S", time.gmtime(el)),
                         time.strftime("%H:%M:%S", time.gmtime(max(total_b - bi - 1, 0) / max(rate, 1e-9))))
        lr_now = optimizer.param_groups[0]["lr"]
        # ---- validation (rank 0 evaluates the full split) ----
        if main:
            vm, vloss = evaluate_split(base_model, adapter, val_loader, cfg, device, amp_cfg,
                                       max_batches=max_val_batches, log=log)
            row = {"epoch": epoch, "global_step": global_step, "train_loss": loss_sum / max(n_seen, 1),
                   "val_loss": vloss, "lr": lr_now, "val_precision": vm["precision"], "val_recall": vm["recall"],
                   "val_f1": vm["f1"], "val_iou": vm["iou"], "val_oa": vm["oa"], "val_bf1": vm["bf1"],
                   "val_threshold": vm["threshold"], "epoch_seconds": time.time() - t_ep,
                   "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0.0}
            if "edge_head_f1" in vm:
                row["val_edge_head_f1"] = vm["edge_head_f1"]
                if "val_edge_head_f1" not in extra_cols:
                    extra_cols.append("val_edge_head_f1")
            for k, v in comp_sum.items():
                row[f"train_{k}"] = v / max(n_seen, 1)
                if f"train_{k}" not in extra_cols:
                    extra_cols.append(f"train_{k}")
            improved = is_better(row, best)
            es.update(epoch, row[es.monitor])
            if improved:
                best = {k: row[k] for k in ("epoch", "val_f1", "val_bf1", "val_iou", "val_threshold")}
                best.update(vm_full={k: vm[k] for k in ("precision", "recall", "f1", "iou", "oa", "tp", "fp", "fn", "tn")})
            meta = {"epoch": epoch, "global_step": global_step, "val_f1": row["val_f1"], "val_bf1": row["val_bf1"],
                    "threshold": row["val_threshold"], "threshold_source": vm.get("threshold_source"),
                    "config_hash": chash, "best": best, "manifest_hash": manifest.manifest_hash(),
                    "protocol": cfg.get("protocol", {}), "early_stopping": es.state_dict()}
            base = {"model": base_model.state_dict(), "config": cfg}
            if improved:
                save_checkpoint(run.best, {**base, "meta": {**meta, "epoch": epoch, "val_f1": row["val_f1"],
                                                            "threshold": row["val_threshold"]}})
            save_checkpoint(run.latest, {**base, "meta": meta, "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict() if amp_cfg[2] else None,
                                         "rng": {"torch": torch.get_rng_state()}})
            cols = HISTORY_BASE + extra_cols
            run.append_history(row, cols)
            if tb:
                for k in ("train_loss", "val_loss", "val_f1", "val_iou", "val_bf1", "lr", "val_threshold"):
                    if row[k] is not None and not (isinstance(row[k], float) and math.isnan(row[k])):
                        tb.add_scalar(k, row[k], epoch)
            log.info("epoch %03d/%d loss %.4f val_f1 %.4f val_iou %.4f val_bf1 %s thr %.3f lr %.2e %s",
                     epoch, epochs, row["train_loss"], row["val_f1"], row["val_iou"],
                     "n/a" if row["val_bf1"] is None else f"{row['val_bf1']:.4f}", row["val_threshold"], lr_now,
                     "*best*" if improved else "")
        if dist:
            import torch.distributed as D
            D.barrier()
        stop = 0                                                   # 0 = continue, 1 = patience exhausted, 2 = cooperative stop request
        if main:                                                   # decided on rank 0 (the only rank that validates), after the checkpoint is saved
            if es.should_stop():
                stop = 1
            elif stop_requested(run.path):
                stop = 2
        if dist:
            flag = torch.tensor([stop], device=device)
            D.broadcast(flag, src=0)
            stop = int(flag.item())
        if stop == 1:
            es.stopping_reason = REASON_PATIENCE
            log.info("early stopping: no validation %s improvement for %d epochs (best %s at epoch %d); best.pth kept",
                     es.monitor, es.epochs_without_improvement, es.best_value, es.best_epoch)
            break
        if stop == 2:
            es.stopping_reason = REASON_STOP_REQUEST
            if main:
                honour_stop_request(run.path, epoch)
            log.info("stop requested via %s after completed epoch %d; best.pth and latest.pth kept", "STOP_REQUEST", epoch)
            break
    if es.stopping_reason is None:
        es.stopping_reason = REASON_MAX_EPOCHS
    seconds = time.time() - t_train0
    if tb:
        tb.close()
    result = {"epochs_completed": epoch if start_epoch < epochs else start_epoch, "global_step": global_step,
              "best": best, "train_seconds_this_session": seconds,
              "optimizer_steps": global_step, "train_samples_per_epoch": len(train_loader.dataset)}
    if main:
        write_json(run.metrics / "best_validation.json", best)
        run.set_status("trained", **{k: result[k] for k in ("epochs_completed", "optimizer_steps")},
                       best_epoch=best["epoch"] if best else None, stopping_reason=es.stopping_reason,
                       early_stopping=es.state_dict())
    result["stopping_reason"] = es.stopping_reason
    return result
