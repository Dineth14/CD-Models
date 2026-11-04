# Inference benchmark protocol (`cdbench benchmark`)

Measures inference speed, latency, peak GPU memory, parameters and (where reliable) FLOPs of every READY model under one
identical procedure. Implementation: `src/cdbench/inference_benchmark/`. Companion documents:
[GPU_IDLE_DETECTION.md](GPU_IDLE_DETECTION.md), [INFERENCE_MEMORY_PROFILING.md](INFERENCE_MEMORY_PROFILING.md),
[INFERENCE_BENCHMARK_FAIRNESS.md](INFERENCE_BENCHMARK_FAIRNESS.md).

> `cdbench benchmark --config FILE` is still the training-matrix planner. Without `--config` the same command runs this
> inference benchmark.

## 1. Commands

```bash
# what would run, and is a GPU eligible right now? (starts nothing, initialises no CUDA)
cdbench benchmark --all-ready --gpu auto --batch-size 1 --precision fp32 --dry-run

# primary benchmark: every READY model, FP32, batch 1, 3 trials (exits GPU_BUSY if no GPU is idle)
cdbench benchmark --all-ready --gpu auto --batch-size 1 --precision fp32

# wait for an idle GPU (polls; never an endless wait)
cdbench benchmark --all-ready --gpu auto --wait-for-idle --idle-stability 60 --max-wait-minutes 120

# secondary: FP16, larger batches, FLOPs, end-to-end
cdbench benchmark --all-ready --gpu auto --batch-size 1 --precision fp16
cdbench benchmark --all-ready --gpu auto --batch-sizes 1,2,4,8
cdbench benchmark --all-ready --gpu auto --profile-flops --end-to-end

# one or a few models; resume an interrupted session
cdbench benchmark --model changemamba_tiny egrcnn --gpu 0
cdbench benchmark --resume ib_20261102_101500_ab12 --wait-for-idle
```

`--smoke` allows fewer warm-ups/iterations/trials for a quick check. A smoke session is labelled `SMOKE_NOT_RANKED` everywhere and
never enters a ranking or a figure. Without `--smoke` the protocol minimums (50 warm-up, 200 timed forwards, 3 trials) are enforced.

Flags: `--model --all-ready --gpu --batch-size --batch-sizes --precision --warmup --iterations --trials --seed --wait-for-idle
--idle-stability --poll-interval --max-wait-minutes --profile-memory/--no-profile-memory --profile-flops --end-to-end
--output-dir --resume --dry-run --dataset --inputs --checkpoint --cooldown --smoke`. A manually chosen `--gpu` never bypasses the
eligibility checks.

Exit codes: 0 complete · 4 `GPU_BUSY` (nothing started) · 5 incomplete (GPU became busy / trial contaminated; resumable) ·
130 interrupted (resumable) · 1 error.

## 2. What is measured

One sample is one bi-temporal pair. Primary comparison: **batch size 1, FP32, input T1 `[1,3,256,256]` and T2 `[1,3,256,256]`**
(the ORBIT-aligned resolution; no 512x512 DSIFN input, no four-tile reconstruction, no labels).

* **Timed region**: `adapter.forward(model, t1, t2)` followed by `adapter.get_prediction_logits(outputs)` - the same two calls the
  evaluator uses to turn a model output into the binary change prediction. Inputs are preallocated on the GPU; no disk I/O,
  DataLoader, host-to-device copy, sigmoid, threshold or device-to-host copy is inside it. Auxiliary heads are part of the model's
  forward and are therefore included; training-only processing (losses, backward) is never executed.
* **Inputs**: by default deterministic synthetic tensors (seeded uniform [0,1] RGB, then the dataset's ImageNet normalisation), recorded
  as `inputs.source = synthetic`. `--inputs real` uses the first preprocessed validation samples of the manifest (no augmentation,
  no labels). No model in this repository has an input-dependent computational graph that would make the two differ in cost, but
  the source is recorded per result so this is checkable.
* **Models needing six-channel input** receive T1/T2 through their own adapter, which builds the concatenation; the architecture is not
  touched. Model-specific preprocessing is whatever its adapter does in `forward`.
* **Inference mode**: `model.eval()`, `torch.inference_mode()`, no augmentation; the number of modules still in training mode is
  recorded (must be 0).
* **Weights**: with `--checkpoint auto` (default) the newest *completed* cdbench run's `best.pth` for the model is loaded and its
  SHA-256 and path recorded (`checkpoint.status = trained`). Otherwise the seeded randomly initialised model is measured and labelled
  `untrained` - valid for speed/memory/parameters, never mixed up with trained results (the column is in every table).

## 3. Timing

Per (model, precision, batch size, trial) one fresh worker process: build -> load -> 50 untimed warm-up forwards -> synchronise ->
>= 200 timed forwards, each bracketed by `torch.cuda.Event(enable_timing=True)` events that are created beforehand. There is no
synchronisation, I/O or allocation by the harness inside the timed loop; one synchronise follows it, then the events are read.
Cancellation is a flag set by a signal handler (a plain list read inside the loop).

* **Latency** (ms): mean, median, std (n-1), P5, P95, min, max of the per-iteration CUDA-event times.
* **Throughput** `pairs_per_second = (batch_size x n_timed) / synchronised wall-clock seconds of the timed loop` (`perf_counter`).
  This is the aggregate throughput. `reciprocal_mean_fps = 1000 x batch_size / mean_latency_ms` is reported separately and labelled;
  per-iteration FPS values are never averaged.
* CUDA-event latency is GPU-side forward time (including any gaps where the GPU waits for Python/launch overhead inside the forward);
  it is not application response latency - see `--end-to-end`.

## 4. Trials and summaries

At least **3 independent trials** per (model, precision, batch size). Each trial is a new process with its own warm-up and its own
GPU idleness re-check. Model order is shuffled per (trial, precision, batch size) with a recorded seed (`--seed`), so no model is
always measured first; `--cooldown` seconds separate workers. Summaries use the **trial** values as replicates: median of trial
throughput, median of trial median latency, median trial P95 (and the worst-trial P95), between-trial coefficient of variation and
min/max, and the largest peak memory. Repeated timed forwards inside a trial are not independent experiments and are not used for
significance claims. Per-trial SM-clock range, maximum temperature and any hard throttling are recorded; variation is reported, not hidden.

## 5. Precision

* **FP32 (primary)**: strict FP32. TF32 is explicitly *disabled* (`allow_tf32=False` for matmul and cuDNN,
  `float32_matmul_precision=highest`), cuDNN autotune off, eager mode.
* **FP16 / BF16 (secondary)**: `torch.autocast` with a consistent policy. Failures are recorded as `FP16_UNSUPPORTED` /
  `BF16_UNSUPPORTED` with the exact error - including non-finite outputs. There is never a silent FP32 fallback, and FP16 results are
  never mixed with FP32 in a ranking.
* No `torch.compile`, CUDA graphs, TensorRT, ONNX Runtime or quantisation is applied to any model. The backend settings of every
  result are stored in its record (`backend`).

## 6. Batch sizes

Primary: batch 1. `--batch-sizes 1,2,4,8` adds throughput points; every batch size is a separate configuration. An out-of-memory
batch is recorded as `OOM` for that configuration only; the batch size is never reduced silently, and batch-8 throughput is never
substituted for batch-1 FPS.

## 7. Optional measurements

* `--profile-memory` (default on): see [INFERENCE_MEMORY_PROFILING.md](INFERENCE_MEMORY_PROFILING.md).
* `--profile-flops`: one batch-1 FP32 pair under `torch.utils.flop_counter.FlopCounterMode` (FLOPs = 2 x MACs; matmul/conv/attention only).
  Models that load custom CUDA kernels (Mamba selective scan, ...) are reported `FLOPS_UNVERIFIED` with the reason, never as zero and
  never with a partial total in a comparable column.
* `--end-to-end`: separate mode. Preloaded uint8 pairs -> CPU normalisation -> host-to-device -> forward -> sigmoid/threshold ->
  device-to-host, timed with synchronisation, with the component means recorded. No filesystem I/O is timed; the result is
  application-pipeline latency, never merged with model-only GPU latency.

## 8. Output layout (`results/inference_benchmarks/<session>/`, never overwritten)

`session.json`, `hardware_environment.json`, `gpu_monitoring.csv`, `benchmark_results.csv|json`, `benchmark_report.md`, `figures/`
(PNG + PDF), `trials/` (one validated record per attempt, including contaminated/failed ones as diagnostics), `raw/` (the workers'
own result files), `jobs/`, `logs/`, `checkpoint_hashes.json`, and `gpu_busy.json` when applicable. Re-running a session with
`--resume` skips trials that are already VALID, retries contaminated ones as a new attempt (`__a1`, ...), and never rewrites an
existing record. Failed / skipped / unsupported / OOM / contaminated configurations appear with a status and no numbers.

## 9. Which models are benchmarked

Every model whose registry status is `READY` and whose conda environment exists. Anything else is reported `SKIPPED` with the
registry status and note (`SOURCE_UNVERIFIED`, `ENV_BLOCKED`, `NOT_IMPLEMENTED`, ...), or with the build/load error if a READY model
cannot be built in its environment. Nothing is invented and no synthetic result is ever reported. Model-specific behaviour is
whatever its adapter implements; e.g. SAM-Mamba's frozen SAM2 Hiera-B+ encoder, adapters and VSS decoder are all executed, Transformer
attention is included, and edge-aware models execute their full inference path.
