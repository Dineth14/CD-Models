# Dependency audit

## Server (ada)

Ubuntu 24.04, 64 cores, 503 GB RAM, 3x RTX 6000 Ada (48 GB), driver 580.178.04 (CUDA 13.0 capable), gcc 13.3, CUDA 13 toolkit under /usr/local (nvcc not on PATH), no sudo. GPUs are shared and were busy with other users' jobs (GPU0/1 ~100% utilised); GPU 2 was used for tests. Probe: `environments/compatibility/`.

## Stacks the legacy sources ask for

| source | stated pins | consequence |
|---|---|---|
| BiFA | torch 1.12, mmengine 0.8.4, mmseg 0.28, timm 0.9.5 | runs on torch 2.6 via legacy adapter only if its imports avoid mmseg paths (see smoke results) |
| CDMamba | torch+mmcv 2.1.0, mmengine 0.10.3, mmseg 1.2.2, mamba_ssm | needs mamba_ssm / causal-conv1d compiled against torch+CUDA; **ENV_BLOCKED** until built |
| ChangeMamba | triton, timm 0.4.12, selective_scan kernel (`kernels/selective_scan`) | needs nvcc matching torch's CUDA to build the extension; **ENV_BLOCKED** |
| RSM-CD | timm 0.4.12, torchmetrics 0.9.3, numpy 1.22 | VMamba selective-scan again; **ENV_BLOCKED** |
| Changer (open-cd) | OpenMMLab stack | **ENV_BLOCKED** (cdbench-openmmlab not built) |
| ChangeFormer / ELGC-Net | torch 1.10, timm 0.4.12 (conda pins, py38/cu102) | modern torch is fine for the adapters that exist; verified by smoke test |
| Change3D | numpy 1.26, einops 0.8.1, X3D-L weights | weights file required (`Change3D/model/X3D_L.pyth`) |

## Chosen primary environment

`cdbench`: Python 3.10, torch 2.6.0+cu124, torchvision 0.21.0 (the stack the legacy results were produced with; prebuilt wheels for the Mamba ecosystem exist for torch 2.6 / cu12 / cp310). Pinned in `environments/cdbench.yaml`; the exact resolved set is in `environments/locks/cdbench.freeze.txt`. Custom CUDA extensions are compiled only in the dedicated Mamba environment, never in the primary one.

## Not yet built (documented blockers, not failures hidden)

* `cdbench-mamba` (mamba_ssm, causal-conv1d, selective_scan): requires a CUDA 12.x toolkit with nvcc (conda `cuda-nvcc=12.4`), plus ~1 h compile; not attempted in this pass.
* `cdbench-openmmlab`, `cdbench-foundation` (SAM2 / DINOv3 weights, large VRAM): not built.

The CLI dispatches a model to `environment:` from its config (`conda run -n <env>`), so these environments can be added without changing the unified command.
