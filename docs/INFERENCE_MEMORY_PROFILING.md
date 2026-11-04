# Inference memory profiling

All figures are in **MiB** (1 MiB = 2^20 bytes), for one forward at the recorded batch size with no backward pass.

## Definitions

| field | meaning |
|---|---|
| `params_total`, `params_trainable` | parameter counts; shared storage (tied weights) is counted once |
| `param_storage_bytes`, `buffer_storage_bytes`, `dtype_elements` | model storage by dtype (buffers separate) |
| `baseline_allocated_mib` | `torch.cuda.memory_allocated()` after the model and the input tensors are on the GPU, before any forward (model + inputs) |
| `first_forward_peak_allocated_mib` | `max_memory_allocated()` during the **first** forward (includes lazily created workspaces) |
| `steady_peak_allocated_mib` | `max_memory_allocated()` during the timed loop after warm-up (peak statistics reset after warm-up) |
| **`peak_allocated_mib`** | headline: the larger of the two peaks - the tensor memory the inference needs |
| `peak_reserved_mib` | `max_memory_reserved()`: what the caching allocator reserved from the driver. >= allocated; **not** a tensor footprint |
| `peak_minus_baseline_mib` | `peak_allocated - baseline`: incremental activation + workspace memory, separate from model-plus-inputs memory |
| `nvml_memory.process_used_mib` | this process's usage as the driver reports it (includes the CUDA context and the allocator cache); `None` if the driver does not expose it |
| `nvml_memory.device_used_mib` | device-wide memory in use - **not** process-specific, labelled as such |

The CUDA context itself (a few hundred MiB, independent of the model) is in the NVML process figure but in none of the
`torch.cuda.*` figures. The output tensor of the last forward and the input tensors are part of the allocated memory.

## Procedure

1. Fresh worker process per (model, precision, batch size, trial): an earlier model cannot leave a polluted allocator or cuDNN state.
2. Model built, checkpoint loaded, moved to the GPU, `eval()`; inputs placed on the GPU; synchronise.
3. Record baseline allocated/reserved; `reset_peak_memory_stats()`.
4. First (cold) forward under `inference_mode`; synchronise; read the first-forward peak; validate output shape and finiteness.
5. Warm-up (50 forwards in total including the cold one); synchronise; `reset_peak_memory_stats()` again.
6. Timed loop; one synchronise; read steady peak and reserved peak.
7. One NVML/`nvidia-smi` query for the process and device memory, taken while the model is still resident.

`torch.cuda.empty_cache()` is never called, so reserved numbers reflect the allocator's natural behaviour; compare allocated peaks
between models, and treat reserved as an upper bound on what must be free on the GPU. Memory is profiled in the same worker as the
timing; the extra queries sit outside the timed loop.

Out-of-memory is recorded per configuration as `OOM` (with the batch size that failed) and is not retried with a smaller batch.
