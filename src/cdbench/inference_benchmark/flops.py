"""Parameter / buffer accounting and FLOP counting with an explicit "is this number trustworthy" verdict.

Convention
----------
FLOPs are counted by ``torch.utils.flop_counter.FlopCounterMode``: matrix multiplications, convolutions and attention, counted
as 2 FLOPs per multiply-accumulate (so ``MACs = FLOPs / 2``).  Element-wise operations, normalisations and activations are not
counted (the same convention as the common thop / ptflops / fvcore counters used in the change-detection literature).

Operators that run in custom CUDA extensions (e.g. the Mamba selective scan) are invisible to PyTorch's dispatcher, so any
model that loads one is reported as ``FLOPS_UNVERIFIED``: a partially counted total would understate its cost, and a zero is
never reported.  The partial number is kept under a clearly non-comparable key.
"""
from __future__ import annotations

import sys
from collections import Counter

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

FLOPS_UNVERIFIED = "FLOPS_UNVERIFIED"
FLOPS_VERIFIED = "VERIFIED"
CONVENTION = "FLOPs = 2 x MACs; FlopCounterMode (matmul/conv/attention only); element-wise, norm and activation ops not counted"

#: substrings of module names that indicate operators implemented outside PyTorch's dispatcher
CUSTOM_KERNEL_MODULE_HINTS = ("selective_scan", "mamba_ssm", "causal_conv1d")
_ATEN_NAMESPACES = {"aten", "prim", "prims", "quantized", "profiler", "_c10d_functional", "c10d", "_quantized"}


def parameter_stats(model: nn.Module) -> dict:
    """Parameter and buffer counts / storage bytes without double-counting shared storage."""
    seen: set[tuple] = set()
    total = trainable = 0
    p_bytes = 0
    dtypes: Counter = Counter()
    for p in model.parameters():
        key = (p.data_ptr(), p.numel(), p.dtype, p.device.type)
        if key in seen:
            continue
        seen.add(key)
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
        p_bytes += p.numel() * p.element_size()
        dtypes[str(p.dtype).replace("torch.", "")] += p.numel()
    b_bytes = b_count = 0
    for b in model.buffers():
        key = (b.data_ptr(), b.numel(), b.dtype, b.device.type)
        if key in seen:
            continue
        seen.add(key)
        b_count += b.numel()
        b_bytes += b.numel() * b.element_size()
        dtypes["buffer:" + str(b.dtype).replace("torch.", "")] += b.numel()
    return {"params_total": total, "params_trainable": trainable, "param_storage_bytes": p_bytes,
            "buffer_elements": b_count, "buffer_storage_bytes": b_bytes, "dtype_elements": dict(dtypes)}


class _OpRecorder(TorchDispatchMode):
    """Records dispatched operator namespaces so non-aten (custom registered) ops are noticed."""

    def __init__(self):
        super().__init__()
        self.foreign: Counter = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        ns = getattr(func, "namespace", None)
        if ns is None:
            ns = str(func).split("::")[0]
        if ns not in _ATEN_NAMESPACES:
            self.foreign[str(func)] += 1
        return func(*args, **(kwargs or {}))


def loaded_custom_kernel_modules() -> list[str]:
    return sorted(m for m in sys.modules if any(h in m for h in CUSTOM_KERNEL_MODULE_HINTS))


def count_flops(forward, *, extra_unsupported: list[str] | None = None) -> dict:
    """Run ``forward()`` once under the counters.  ``forward`` must perform one complete inference at batch size 1.

    Returns {status, flops, macs, partial_*, unsupported, convention}.  When the status is FLOPS_UNVERIFIED, ``flops`` and
    ``macs`` are None (never zero)."""
    from torch.utils.flop_counter import FlopCounterMode
    rec = _OpRecorder()
    counter = FlopCounterMode(display=False)
    try:
        with torch.inference_mode(), rec, counter:
            forward()
    except Exception as e:  # the counter itself can fail on exotic ops: report, do not guess
        return {"status": FLOPS_UNVERIFIED, "flops": None, "macs": None, "unsupported": [f"counter error: {type(e).__name__}: {e}"],
                "convention": CONVENTION}
    counted = int(counter.get_total_flops())
    unsupported = list(extra_unsupported or [])
    unsupported += [f"custom CUDA/extension module loaded: {m}" for m in loaded_custom_kernel_modules()]
    unsupported += [f"non-aten operator: {op} (x{n})" for op, n in sorted(rec.foreign.items())]
    if counted <= 0:
        unsupported.append("counter found no matmul/conv/attention operations")
    if unsupported:
        return {"status": FLOPS_UNVERIFIED, "flops": None, "macs": None, "partial_counted_flops_not_comparable": counted,
                "unsupported": unsupported, "convention": CONVENTION}
    return {"status": FLOPS_VERIFIED, "flops": counted, "macs": counted // 2, "unsupported": [], "convention": CONVENTION}
