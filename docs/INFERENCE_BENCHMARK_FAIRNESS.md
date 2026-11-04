# Fairness of the inference benchmark

No model may gain or lose speed or memory because of its input size, batch size, precision, backend optimisations, timing method or
GPU contamination. This page lists what is held equal, what is recorded, and what remains outside the benchmark's control.

## Held equal for every model

| factor | how it is fixed |
|---|---|
| input | two RGB images `[B,3,256,256]`, ImageNet-normalised, same seeded tensors; no augmentation, no labels |
| batch size | explicit per configuration; never changed silently |
| precision | FP32 with TF32 off (primary); FP16/BF16 via autocast as a separate, labelled mode; no silent fallback |
| backend | eager PyTorch; no `torch.compile`, CUDA graphs, TensorRT, ONNX Runtime, quantisation; cuDNN autotune off |
| timed region | `adapter.forward` + `adapter.get_prediction_logits` on device-resident inputs; CUDA events; no harness synchronisation inside the loop |
| warm-up / iterations / trials | 50 / >= 200 / >= 3 (enforced unless the session is labelled smoke) |
| process | fresh worker per measurement; order shuffled per trial with a recorded seed; cooldown between workers |
| GPU | one GPU model per ranking; UUID recorded; idle-checked before, during and between trials |
| model mode | `eval()`, `inference_mode`, dropout/BatchNorm in evaluation behaviour (modules still in training mode are counted and recorded) |
| weights | trained checkpoint if a completed run exists (path + SHA-256), otherwise seeded random init - the status is a column |

## Recorded with every result

Python/PyTorch/CUDA runtime/cuDNN versions and conda environment of the worker; driver, GPU name/UUID/compute capability/VRAM/SM
count; relevant custom-kernel modules and versions (selective scan, `mamba_ssm`, `causal_conv1d`, Triton, timm); precision, TF32,
cuDNN, compile and autocast settings; input source and shape; per-trial clock/temperature/throttle summary; contamination status.

## Known sources of unfairness that remain

* **Different conda environments.** The Mamba family runs in `cdbench-mamba`, the others in `cdbench`; both currently ship PyTorch 2.6.0
  (CUDA 12.4), recorded per result, but the environments are not identical. Compare across them with that in mind.
* **Custom kernels are part of the model.** Selective-scan kernels are executed as shipped; they are not replaced by approximations,
  and they make FLOPs `FLOPS_UNVERIFIED`.
* **Launch-bound small models.** At batch 1, light models can be limited by Python/kernel-launch overhead rather than GPU math. That
  is what a user of the eager implementation would experience, and it is why batch-size curves are reported separately.
* **Input-dependent graphs.** Synthetic and real inputs are expected to cost the same for these architectures; the input source is
  recorded so `--inputs real` can be used to check any suspect model.
* **Untrained vs trained weights** can differ in speed only through data-dependent behaviour (none is known here); the status is shown.
* **Shared-server effects** the monitor cannot see (host CPU/NFS contention, interconnect, power/thermal limits) - see
  [GPU_IDLE_DETECTION.md](GPU_IDLE_DETECTION.md) section 7.
* **Single GPU model per result set.** Numbers are only comparable within one GPU model, driver and software stack.

## Interpreting results

Report the GPU, the driver and the precision with every number; quote median trial throughput with the between-trial variation; do not
compare batch-1 results with larger batch results; and treat `PARTIAL`, `SMOKE_NOT_RANKED`, `CONTAMINATED`, `OOM`, `*_UNSUPPORTED`,
`SKIPPED` and `FLOPS_UNVERIFIED` as the absence of a number, not as a small one.

## Adding a model

Register it with an adapter and `status: READY` (after it passes the adapter verification suite); it is then picked up by
`--all-ready`. If it needs a specialised inference implementation (e.g. a different export path), that must be documented in its
model card and its results must be labelled accordingly - never silently benchmarked against eager implementations.
