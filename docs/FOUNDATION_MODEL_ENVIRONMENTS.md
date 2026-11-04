# Foundation-model environments and readiness (2026-11-04)

## Installed environments (audited, not modified)

| package | `cdbench` | `cdbench-mamba` |
|---|---|---|
| Python | 3.10.22 | 3.10.22 |
| torch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 | 2.6.0+cu124 / 0.21.0+cu124 |
| CUDA runtime / cuDNN | 12.4 / 9.1.0 | 12.4 / 9.1.0 |
| triton | 3.2.0 | 3.2.0 |
| timm | 1.0.30 | 1.0.30 |
| transformers | missing | 4.44.2 |
| mamba_ssm / causal_conv1d | missing | 2.2.4 / 1.5.0.post8 |
| selective_scan_cuda, _core | missing | present |
| mmcv / mmengine / mmseg | missing / missing / missing | 2.2.0 / 0.10.7 / missing |
| sam2 package | missing | missing (SAM2 code is vendored: `third_party/src_mamba/sam2_upstream`) |
| kornia / iopath / einops | 0.7.3 / 0.1.10 / 0.8.2 | missing / 0.1.10 / 0.8.2 |

The registry's `cdbench-foundation` environment (named by `peftcd_sam2` and `peftcd_dinov3`) **does not exist**. No environment was created
or changed in this task.

## Readiness

| model | status | environment | checkpoint | verification done | ready? |
|---|---|---|---|---|---|
| SAM-Mamba (`sam_mamba_hiera_base`) | READY | `cdbench-mamba` | `pretrained/cache/sam2_hiera_base_plus.pt` (SHA256 `d0bb7f23...a8071`, registry `downloaded_verified`) | earlier in this project: strict smoke test, frozen SAM2 Hiera-B+ encoder and trainable adapters/decoder, two-batch real-data runs on all four datasets; since then: runs on DSIFN, SYSU and LEVIR+ with validation-selected best checkpoints and final evaluations (all three now exist) | **yes** (WHU still blocked by dataset access) |
| PeftCD (SAM2) `peftcd_sam2` | SOURCE_UNVERIFIED | `cdbench-foundation` (not created) | needs `sam2_hiera_large.pt` (not downloaded) | source verified (below); no adapter | **no** |
| PeftCD (DINOv3) `peftcd_dinov3` | SOURCE_UNVERIFIED | `cdbench-foundation` (not created) | needs DINOv3 ViT-L/16 weights (gated) | source verified (below); no adapter | **no** |

SAM-Mamba facts from the earlier investigation still hold: SAM2 Hiera-B+ encoder (pretrained, frozen), VSS-block decoder (random init),
adapters trainable, about 89.0 M parameters of which about 20.3 M are trainable, CE + Lovasz loss. The VSSM/ChangeMamba weights are not
substituted for SAM2.

## PeftCD source verification

* Repository `https://github.com/dyzy41/PeftCD`; remote `HEAD` and `master` are `2c889c6e96d73b64dec8203c88922566c0efe396`, identical to the
  registry's `candidate_head`. Cloned (read-only use) at that exact commit into `third_party/src_foundation/PeftCD`.
* License: the README shows an MIT badge; **there is no LICENSE file** in the checkout, so the license remains unverified at file level.
* Entry points: `SAM2CD.py`, `DINO3CD.py`, `ModelFactory.py` (Lightning training), `main.py`.
* Stated requirements (`install_env.sh`, README): torch 2.4.0 + cu118, torchvision 0.19.0, mmcv 2.2.0 (cu118/torch2.4 wheel), mmengine, openmim,
  Lightning. SAM2 weights `sam2_hiera_large.pt` and DINOv3 `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` located through the `PRETRAIN`
  environment variable; DINOv3 is loaded with `torch.hub` from the repo folder.

Why it is not integrated: (1) the large SAM2 checkpoint is not the Hiera-B+ file already downloaded, and the two are not interchangeable;
(2) the DINOv3 weights are distributed under access terms that must be accepted by a person: they were not requested or bypassed;
(3) a compatible environment (torch 2.4/cu118) would be a new, separate environment installed over a slow NFS home; (4) no cdbench adapter
exists. The required steps are the ones in the task's checklist: environment install check, model init, pretrained load, forward,
backward, 2-epoch smoke, checkpoint save/reload and validation evaluation; none was run, so neither model may be marked READY.
The registry entries are unchanged.

## Mamba-family kernel dependencies

All Mamba models run in `cdbench-mamba` (selective-scan kernels compiled against torch 2.6/cu124). `cdbench` has none of these packages,
so Mamba models must never be launched from it; the CLI dispatches automatically by registry environment, and `launch_training.py` calls the
right environment's `cdbench` binary directly.
