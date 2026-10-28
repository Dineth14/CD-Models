# Repository inventory (legacy `CD-Models`)

Scanned read-only on 20261027 from `/marc-projects/hsi/CD-Models` (a separate checkout owned by another account; branch `changet3-unification`, working tree dirty: 74 tracked files modified). Symlinks were recorded, never followed.

**Totals:** 709,445 entries, 70.2 GiB (318,344 symlinks).

| artifact type | count | size |
|---|---:|---:|
| checkpoint | 439 | 64.5 GiB |
| doc | 134 | 0.0 GiB |
| image | 377,654 | 5.1 GiB |
| log | 234 | 0.1 GiB |
| other | 357 | 0.4 GiB |
| result_metric | 9,650 | 0.1 GiB |
| source_or_config | 2,614 | 0.0 GiB |
| symlink | 318,344 | 0.0 GiB |
| tensorboard | 19 | 0.0 GiB |

## Registered models in the legacy harness (21 in its README / registry.yaml, plus in-house variants)

Training entry points are one-line wrappers in `train/train_<model>.py` delegating to `train/wrapper_common.py` + `utils/unified_trainer.py`; the per-model adapters live in `utils/model_adapters.py` (1320 lines) and preserve upstream losses. Evaluation: `evaluate.py`, `utils/unified_evaluator.py`; metrics: `utils/metrics.py` (legacy BF1 = square max-pool window; `miou` = 2-class mean).

## Upstream sources found (27 git repositories incl. the legacy repo itself)

| path | remote | commit | uncommitted modified files | license file |
|---|---|---|---:|---|
| `.` | git@github-dineth14:Dineth14/CD-Models.git | `7084697734` | 74 | - |
| `third_party/EdgeRefNet` | https://github.com/Wafaa-Hima/EdgeRefNet | `ba6f872fd0` | 6 | none found |
| `third_party/EGPNet` | https://github.com/Lvkyky/EGPNet | `5f5392e9d5` | 0 | none found |
| `model_repos/open-cd` | https://github.com/likyoo/open-cd.git | `790a1972b5` | 0 | Apache-2.0 |
| `model_repos/fully_convolutional_change_detection` | https://github.com/rcdaudt/fully_convolutional_change_detection.git | `4dd83231f2` | 0 | none found |
| `model_repos/elgcnet` | https://github.com/techmn/elgcnet.git | `9cf7522adf` | 1 | Apache-2.0 |
| `model_repos/Tiny_model_4_CD` | https://github.com/AndreaCodegoni/Tiny_model_4_CD.git | `1696827ffb` | 2 | none found |
| `model_repos/TinyCD` | https://github.com/AndreaCodegoni/Tiny_model_4_CD.git | `1696827ffb` | 1 | - |
| `model_repos/HANet-CD` | https://github.com/ChengxiHAN/HANet-CD.git | `a0b2cfbf67` | 11 | none found |
| `model_repos/DSAMNet` | https://github.com/liumency/DSAMNet.git | `165a0613b2` | 1 | none found |
| `model_repos/ChangeMamba` | https://github.com/ChenHongruixuan/ChangeMamba.git | `9ce9cec13f` | 3 | Apache-2.0 |
| `model_repos/CGNet-CD` | https://github.com/ChengxiHAN/CGNet-CD.git | `7db98be52a` | 22 | none found |
| `Siam-NestedUNet` | https://github.com/likyoo/Siam-NestedUNet | `aed3f1833f` | 4 | MIT |
| `STANet` | https://github.com/justchenhao/STANet | `6152d72f55` | 6 | BSD-2-Clause |
| `SChanger` | https://github.com/zhouziyu-cn/SChanger | `bc016f5d39` | 1 | none found |
| `RSM-CD` | https://github.com/NJU-LHRS/Official_Remote_Sensing_Mamba | `997866cbff` | 19 | none found |
| `IFNet` | https://github.com/GeoZcx/A-deeply-supervised-image-fusion-network-for-change-detection-in-remote-sensing-images | `0ddad93349` | 1 | none found |
| `EGRCNN` | https://github.com/luting-hnu/EGRCNN.git | `b5eac99167` | 5 | none found |
| `DMSHNet` | https://github.com/ahlpc/DMSHNet.git | `1cb28bcd36` | 0 | none found |
| `ChangeFormer` | https://github.com/wgcban/ChangeFormer | `afd1b7ed64` | 17 | MIT |
| `Change3D` | https://github.com/zhuduowang/Change3D | `2f51deae1b` | 27 | none found |
| `CDMamba` | https://github.com/zmoka-zht/CDMamba | `bc07c72cee` | 59 | none found |
| `BiFA` | https://github.com/zmoka-zht/BiFA | `4b439a449f` | 60 | none found |
| `BSCNet` | https://github.com/IVIPLab/BSCNet.git | `9f3b25e572` | 748 | Apache-2.0 |
| `BIT_CD` | https://github.com/justchenhao/BIT_CD | `adcd7aea6f` | 9 | none found |
| `AERNet` | https://github.com/zjd1836/AERNet.git | `31615d3a03` | 0 | Apache-2.0 |
| `AEGFNet` | https://github.com/HyperSystemAndImageProc/AEGFNet | `3fbdbe173b` | 1 | none found |

**Important:** most upstream clones carry local uncommitted edits (BiFA 60, CDMamba 59, Change3D 27, RSM-CD 19, ChangeFormer 17, CGNet-CD 22, BSCNet 748, ...). The pinned upstream commit alone therefore does **not** reproduce what the legacy runs executed. `migrate_legacy.py --execute` saves each clone's `git diff` to `legacy_archive/upstream_local_changes/`; those diffs are the starting point for `third_party/patches/`. Untracked new files in clones are *not* captured by `git diff` but remain in place in the untouched legacy checkout.

## Things outside the repository the code depends on

* 48 source/config files hard-code `/new-home/buddhiw/...`, `/storage/scratch2/buddhiw/...` or `/home/buddhiw/...` paths from the previous host layout (top: `configs/qualitative/wildfire_s2_six_model.yaml`(24), `render_all_zooms.py`(17), `generate_all_grids.sh`(13), `batch_dump_masks.sh`(10), `configs/local_dataset_cache.yaml`(10)). Those paths do not exist on the current mount.
* `generated_dataset_views/` holds ~318k symlinks into `/new-home/buddhiw/Datasets/...` (stale; recreated by cdbench from manifests instead, no symlink farms needed).
* ChangeT3 variants import from `../VIT3-CD Oshadha` (outside the repo, not pinned).
* Legacy conda envs `Mamba`, `cd-mamba-ssm`, `cd-openmmlab` under `/home/buddhiw/miniconda3` (not reproducible from the repo; see DEPENDENCY_AUDIT.md).
* Unreadable directories during scan: 0. Duplicate content: 139 groups / 322 files, 4.8 GiB redundant (`audit/reports/legacy_duplicates_*.json`).
