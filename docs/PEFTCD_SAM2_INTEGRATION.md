# PeftCD-SAM2 integration (2026-11-04)

Models: `peftcd_sam2_adapter`, `peftcd_sam2_lora` (registered separately). Source: https://github.com/dyzy41/PeftCD, pinned commit
`2c889c6e96d73b64dec8203c88922566c0efe396` (clone `third_party/src_foundation/PeftCD`, untouched). Paper: "PeftCD: Leveraging Vision Foundation Models With
Parameter-Efficient Fine-Tuning for Remote Sensing Change Detection", Dong et al., IEEE JSTARS 2026, DOI 10.1109/JSTARS.2026.3679260. The repository has no
LICENSE file (README shows an MIT badge). **Status: READY** (promoted by `scripts/apply_smoke_status.py` from the GPU smoke JSONs in `audit/reports/smoke/`, 2026-11-05).

PeftCD-SAM2 is **not** SAM-Mamba: different encoder size (Hiera-Large vs Base+), different PEFT, different decoder. Nothing from SAM-Mamba is reused.

## Architecture as implemented (read from `SAM2CD.py`, unchanged)

* SAM2 `sam2_hiera_l` trunk (embed_dim 144, stages [2,6,36,4] = 48 blocks, global attention blocks [23,33,43]); the SAM mask decoder, prompt encoder, memory modules
  and neck are discarded, `image_encoder.trunk` is kept.
* `adapter`: trunk frozen, each of the 48 blocks wrapped with a bottleneck `Adapter` (Linear(dim,32), GELU, Linear(32,dim), GELU, added to the input).
* `lora`: `LoraConfig(r=8, lora_alpha=32, target_modules=["qkv"], lora_dropout=0.1)`.
* mmseg `FPN` ([144,288,576,1152] -> 256, 4 outputs), `decode_layersA` (Identity + 4 `ResDecodeBlock(256)`), `FeatureExchanger` (LAYER mode, swaps levels 0 and 2),
  `decode_conv`, `conv_seg` (2 classes). `forward` returns `[outA, outB]`.
* Loss `(w1*CE(outA) + w2*CE(outB))/2`; evaluation prediction = argmax of the mean of the two branch logits (`output_kind: logits2`; the shared evaluator converts the
  two-class logits to a change probability, so the threshold policy is the common one). Output resolution equals the input (256x256 verified).

PEFT rank, adaptation sites and decoder are not changed.

## Environment `cdbench-peftcd`

Built by `scripts/build_peftcd_env.sh` (`environments/requirements-peftcd.txt`; resolved set in `environments/locks/cdbench-peftcd.freeze.txt`);
prefix `/var/tmp/hsi/envs/cdbench-peftcd` (linked into the conda envs directory). `cdbench` and `cdbench-mamba` were not touched.

Python 3.10 (upstream says 3.9; the vendored SAM2 uses PEP 604 annotations), torch 2.4.0+cu118 / torchvision 0.19.0 (host driver 580.178, compute capability 8.9),
peft 0.13.2, transformers 4.46.3, lightning 2.4.0, torchmetrics 1.9.0, mmengine 0.10.7, mmcv 2.1.0, mmsegmentation 1.2.2, hydra-core 1.3.8, timm 1.0.31,
einops 0.8.2, albumentations 2.0.8, numpy 1.26.4. `pip check`: no broken requirements.

**mmseg/mmcv assertion conflict: resolved without any code patch.** mmsegmentation 1.2.2 requires `mmcv < 2.2.0`; upstream installs mmcv 2.2.0 and edits the
assertion. Attempts, in order:

1. `mmcv-lite 2.1.0` (no compiled ops): satisfies the assertion but fails, because mmseg imports `mmcv.ops` -> `mmcv._ext` at package import.
2. OpenMMLab publishes no mmcv 2.1.0 wheel for torch 2.4 (only 2.2.0).
3. **mmcv 2.1.0 compiled from source with CPU-only ops** (`FORCE_CUDA=0 MMCV_WITH_OPS=1`, ninja, ~4 min, wheel sha256 `16b824f7...6bb`): imports cleanly and mmseg's
   `FPN` builds and runs. SAM2CD needs only the FPN neck, so CUDA ops are unnecessary. No installed file was edited.

Two further pins were needed and are in the requirements file: `transformers 5.x` refuses torch < 2.6 (`peft` import then fails with a `NameError`), so the
torch-2.4-era set `peft 0.13.2 / transformers 4.46.3 / accelerate 0.34.2` is used; `ftfy` is imported by `mmseg.utils.tokenizer`.

## Pretrained weights

`pretrained/cache/peftcd/sam2/sam2_hiera_large.pt`, gitignored; metadata in `sam2_hiera_large.pt.metadata.json`.

* Source: `https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt` (Meta, public SAM2 release 2024-07-28).
* Size 897,952,466 bytes (equals the advertised Content-Length; the Base+ file is 323 MB), SHA256 `7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b`.
* Full SAM2 model strict=False load: 900 checkpoint tensors, **0 missing, 0 unexpected**. Trunk: 586/586 tensors present and bit-identical in the built encoder
  (both variants).
* Upstream hard-codes `$PRETRAIN/sam2/sam2_hiera_large.pt`; the adapter exposes the file through a temporary directory, so no environment is polluted.

## Parameters (measured, `results/reports/peftcd_sam2/verification.json`)

| | adapter | lora |
|---|---:|---:|
| total | 223,148,578 | 222,301,618 |
| trainable | 10,999,282 | 10,152,322 |
| frozen (Hiera-L trunk) | 212,149,296 | 212,149,296 |
| trainable in encoder (PEFT) | 1,714,416 | 867,456 |
| FPN / decode_layersA / decode_conv / conv_seg | 2,914,304 / 5,779,456 / 590,592 / 514 | same |

Every base trunk weight has `requires_grad=False`. After the first backward, all 286 adapter-variant trainable tensors have non-zero gradients; in the LoRA variant
142 of 190 do: the 48 `lora_A` matrices get exactly zero gradient on the first step because `lora_B` is zero-initialised (expected LoRA behaviour, not a defect).

## Training protocols

Upstream objective and optimiser are preserved: AdamW over trainable parameters, lr 3e-4, weight decay 1e-4, per-step LambdaLR with linear warm-up (3000 steps) then
`(1-progress)^3` with floor `min_lr/lr = 0.1`, fp16, gradient clip 1.0, batch 16, 15,000 steps (`run.sh`). `Lightning` itself is not used: the shared `cdbench` engine trains.
The only engine change is an opt-in `floor` option in `lr_lambda` (`src/cdbench/engine/trainer.py`); shared schedules are unchanged and still tested.

Differences from upstream, deliberate and documented: upstream monitors `val_iou`, `cdbench` checkpoints on validation F1; upstream stops at 15,000 steps, `cdbench` at whole
epochs; upstream's Comet logger (with a hard-coded third-party API key in `main.py`) is not used and the key was not copied.

### A. Standardized benchmark (the main comparison)

Shared recipe: up to 200 epochs, early stopping off, validation every epoch, best checkpoint by validation F1, threshold from validation. The model YAML sets only
`mixed_precision: fp16` and `grad_clip_norm: 1.0`; batch size is the shared default (8).

```bash
cdbench train --model peftcd_sam2_lora    --dataset dsifn      --protocol orbit_v1 --device cuda:N
cdbench train --model peftcd_sam2_adapter --dataset dsifn      --protocol orbit_v1 --device cuda:N
# likewise: sysu, levir_plus (validation metrics only); whu is BLOCKED under orbit_v1 (no read access to the original folder)
# optional patience: --set training.early_stopping.enabled=true
```

### B. PeftCD-native translation (steps to epochs)

`python scripts/peftcd_native_overrides.py [--model peftcd_sam2_adapter]` prints the commands. 15,000 steps at batch 16, warm-up 3000 steps:

| Dataset | train | steps/epoch | epochs | realised steps | warm-up epochs |
|---|---:|---:|---:|---:|---:|
| DSIFN-CD | 3,600 | 225 | 67 | 15,075 | 13.33 |
| SYSU-CD | 12,000 | 750 | 20 | 15,000 | 4.00 |
| LEVIR-CD+ | 10,192 | 637 | 24 | 15,288 | 4.71 |
| WHU-CD (blocked) | 6,096 | 381 | 40 | 15,240 | 7.87 |

Config files: `configs/training/original_protocols/peftcd_sam2_{adapter,lora}.yaml` (`--protocol native` for the 20-epoch base recipe). Rounding up to whole epochs adds at most 288 steps.

## Dataset compatibility (`scripts/peftcd_dataset_compat.py`, `results/reports/peftcd_sam2/dataset_compat.json`)

Existing `orbit_v1` manifests only; no new splits. Each loads a train and a validation sample (256x256, finite, masks in {0,1}) and runs the adapter forward on CPU (logits `[1,1,256,256]`, finite loss).

| Dataset | Result |
|---|---|
| DSIFN-CD | OK: 3600/340/48 |
| SYSU-CD | OK: 12000/4000/4000 |
| LEVIR-CD+ | OK: 10192 train / 5568 validation, no test (validation metrics only) |
| WHU-CD | **BLOCKED** under `orbit_v1`: original folder owned by buddhiw is not readable (see `ACCESS_REQUIREMENTS.md`); not bypassed |

## Verification results

| Check | Result |
|---|---|
| Dependency imports + mmseg FPN build/run | pass |
| Unit tests (`tests/unit/test_peftcd_sam2.py`, 12) | pass |
| Real-weight CPU tests (`tests/integration/test_peftcd_sam2_real.py`): trunk bit-identical, trainable/frozen, batch-1 forward `[1,2,256,256]` x2 and logits `[1,1,256,256]`, backward, checkpoint save/reload | pass (10, plus the 2 resume tests below) |
| CPU smoke through the real engine, 2 epochs, synthetic 256x256 (`cpu_smoke_{adapter,lora}.json`): checkpoint round trip diff 0.0, validation every epoch, best = max val F1, BF1 equals the value recomputed from saved predictions, metrics in [0,1] | pass (both) |
| Crash in epoch 3, resume from `latest.pth`, finish, finalise (real model, both variants, CPU, synthetic 128x128): history epochs 1-3, lr within warm-up/poly floor bounds, run `completed`, base trunk still bit-identical to the official checkpoint, FPN/decoder weights moved | pass (2) |
| GPU two-epoch smoke, ampere GPU 0 (RTX A6000), fp32, synthetic 256x256 (`gpu_smoke_{adapter,lora}.json`) | pass (both) |
| fp16 + GradScaler, batch 16, real DSIFN data, 2 epochs x 6 batches (peak memory) | pass: adapter 14.8 GB, LoRA 14.4 GB |
| Crash/resume on GPU with fp16 (`CDBENCH_TEST_DEVICE=cuda:0`) | pass (2) |

The CPU smokes use fp32 and synthetic data; they verify the plumbing and are **not** benchmark results and **not** a basis for READY.

## Remaining

* Environment is host-local (`/var/tmp`): it was built on ada and again on ampere with the same script; rebuild per host. The repo is installed editable into it
  (`pip install --no-deps -e .`) and `pandas<2.3` was added for `cdbench`'s declared dependency.
* GPU 0 on ampere was used on the user's explicit instruction (the one-job-per-GPU rule still applied: no other job of ours on it).
* First standardized run launched: `peftcd_sam2_lora` on DSIFN, ampere GPU 0, log `/var/tmp/hsi/launch_logs/peftcd_sam2_lora_dsifn_train_20261105_094946.log`.
* SYSU and LEVIR+ are not staged on ampere; WHU is blocked. Remaining runs: adapter/DSIFN, and both variants on SYSU and LEVIR+.
