# CD-Models: A Unified Change Detection Benchmark Suite

> **A multi-dataset, multi-model benchmark for binary remote sensing change detection.**  
> Covers 21 registered models spanning CNN, Transformer, and Mamba architectures, evaluated across the dataset configs in this repository with a shared training pipeline.

![Python](https://img.shields.io/badge/python-3.10%20recommended-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-ee4c2c)
![Models](https://img.shields.io/badge/models-21-0f766e)
![Datasets](https://img.shields.io/badge/datasets-8-7c3aed)
![License](https://img.shields.io/badge/license-see%20upstream-lightgrey)

## Overview

CD-Models is a benchmark harness for binary remote sensing change detection. It brings original research repositories and newly added model wrappers under one launcher, one dataset-config convention, one weight-management layer, and one result aggregation layout. The repository exists to make model comparisons reproducible across the same prepared dataset folders instead of relying on isolated, model-specific scripts. It also keeps the limits visible: result tables are populated only from `results/*/*/metrics_test.json`, and framework-specific models remain marked until their required stacks are installed.

## Supported Models

The model list below is taken from `configs/models/registry.yaml`, which is what `run_training.py` uses for `--model` choices.

| Model | Paper | Venue | Backbone | Params | Training Script | Status |
|-------|-------|-------|----------|--------|-----------------|--------|
| `bifa` | BiFA: Remote Sensing Image Change Detection with Bitemporal Feature Alignment | IEEE TGRS 2024 | MixTransformer | — | `train/train_bifa.py` | 🔄 In Progress |
| `bit_cd` | Remote Sensing Image Change Detection with Transformers | IEEE TGRS 2021 | ResNet-18 + base transformer | ~11M† | `train/train_bit_cd.py` | ✅ Working |
| `cdmamba` | CDMamba: Incorporating Local Clues into Mamba for Binary Change Detection | IEEE TGRS 2025 | Mamba | — | `train/train_cdmamba.py` | 🔄 In Progress |
| `cgnet` | Change Guiding Network | IEEE JSTARS 2023 | CGNet custom backbone | — | `train/train_cgnet.py` | ✅ Working |
| `change3d` | Change3D: Revisiting Change Detection and Captioning from a Video Modeling Perspective | CVPR 2025 Highlight | X3D-L | — | `train/train_change3d.py` | ✅ Working |
| `changeformer` | A Transformer-Based Siamese Network for Change Detection | IGARSS 2022 | MiT-b4 | ~41M† | `train/train_changeformer.py` | ✅ Working |
| `changemamba` | ChangeMamba: Remote Sensing Change Detection with Spatio-Temporal State Space Model | IEEE TGRS 2024 | VMamba | — | `train/train_changemamba.py` | ⚠️ Framework Required |
| `changer` | Changer: Feature Interaction is What You Need for Change Detection | IEEE TGRS / Open-CD | ResNet-18 | — | `train/train_changer.py` | ⚠️ Framework Required |
| `dsamnet` | Deeply-supervised Attention Metric-based Network | IEEE TGRS 2021 | ResNet | — | `train/train_dsamnet.py` | ✅ Working |
| `dsifn` | Deeply Supervised Image Fusion Network | ISPRS JPRS 2020 | VGG-16 | — | `train/train_dsifn.py` | 🔄 In Progress |
| `elgcnet` | ELGC-Net: Efficient Local-Global Context Aggregation | IEEE TGRS 2024 | ResNet-18 / ELGCA | — | `train/train_elgcnet.py` | ✅ Working |
| `fc_ef` | Fully Convolutional Early Fusion | ICIP 2018 | FCN | — | `train/train_fc_variants.py` | ✅ Working |
| `fc_siam_conc` | Fully Convolutional Siamese Concatenation | ICIP 2018 | Siamese FCN | — | `train/train_fc_variants.py` | ✅ Working |
| `fc_siam_diff` | Fully Convolutional Siamese Difference | ICIP 2018 | Siamese FCN | — | `train/train_fc_variants.py` | ✅ Working |
| `hanet` | HANet: Hierarchical Attention Network | IEEE JSTARS 2023 | HANet custom backbone | — | `train/train_hanet.py` | ✅ Working |
| `ifnet` | Deeply Supervised Image Fusion Network | ISPRS JPRS 2020 | VGG-16 | — | `train/train_ifnet.py` | 🔄 In Progress |
| `rsm_cd` | RS-Mamba for Large Remote Sensing Image Dense Prediction | arXiv 2024 | VMamba/RSM-CD tiny | — | `train/train_rsm_cd.py` | ❌ Failed |
| `schanger` | SChanger: Semantic Change and Spatial Consistency Perspective | IEEE JSTARS 2025 | SChanger-base | — | `train/train_schanger.py` | 🔄 In Progress |
| `siam_nestedunet` | SNUNet-CD / Siamese NestedUNet | IEEE GRSL 2021 | UNet++ | — | `train/train_siam_nestedunet.py` | 🔄 In Progress |
| `stanet` | Spatial-Temporal Attention Network | Remote Sensing 2020 | ResNet-18 + PAM | ~17M† | `train/train_stanet.py` | ✅ Working |
| `tinycd` | TinyCD: A Not So Deep Learning Model for Change Detection | Neural Computing and Applications 2023 | EfficientNet-B4 | — | `train/train_tinycd.py` | ✅ Working |

† Parameter counts are inherited from the previous project README or upstream publications, not measured by the current harness.

## Supported Datasets

Every dataset below is a real YAML file under `configs/datasets/`. The harness expands `${DATA_ROOT}` through `utils/config_loader.py`; if `${DATA_ROOT}` is unset, it first checks `/new-home/buddhiw/Datasets` and then the sibling `mamba-cd/datasets` fallback.

### LEVIR-CD+

| Property | Value |
|---|---|
| Task | Binary building change detection |
| Source | [LEVIR-CD project page](https://justchenhao.github.io/LEVIR/) |
| Train / Val / Test | Determined by files under `$DATA_ROOT/LEVIR-CD-plus-256/{train,val,test}` |
| Image size | 256 x 256 |
| Resolution | Original LEVIR-CD is 0.5 m/pixel; this config uses prepared 256 patches |
| Channels | RGB |
| Label convention | Thresholded binary mask; `Mask/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/levir_cd.yaml` |
| Root pattern | `${DATA_ROOT}/LEVIR-CD-plus-256` |

### LEVIR-CD+ Test-as-Val

| Property | Value |
|---|---|
| Task | Binary building change detection with literature-style test-as-validation protocol |
| Source | [LEVIR-CD project page](https://justchenhao.github.io/LEVIR/) |
| Train / Val / Test | Determined by files under `$DATA_ROOT/LEVIR-CD-plus-256-test-as-val/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `Mask/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/levir_cd_test_as_val.yaml` |
| Root pattern | `${DATA_ROOT}/LEVIR-CD-plus-256-test-as-val` |

### WHU-CD

| Property | Value |
|---|---|
| Task | Binary building change detection |
| Source | [WHU building dataset page](https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html) |
| Train / Val / Test | Determined by files under `$DATA_ROOT/WHU-CD/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `OUT/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/whu_cd.yaml` |
| Root pattern | `${DATA_ROOT}/WHU-CD` |

### DSIFN-CD

| Property | Value |
|---|---|
| Task | Binary high-resolution change detection |
| Source | [DSIFN dataset reference](https://github.com/GeoZcx/A-deeply-supervised-image-fusion-network-for-change-detection-in-remote-sensing-images/tree/master/dataset) |
| Train / Val / Test | Determined by files under `$DATA_ROOT/DSIFN-CD/DSIFN/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | `mask/` folder; raw masks may be `0/1`; generated model views convert to `0/255` where required |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/dsifn_cd.yaml` |
| Root pattern | `${DATA_ROOT}/DSIFN-CD/DSIFN` |

### WildFire-S2

| Property | Value |
|---|---|
| Task | Binary burned-area change detection from bi-temporal Sentinel-2 style imagery |
| Source | Local project dataset card in sibling `WildFire-S2/` |
| Train / Val / Test | Determined by files under `$DATA_ROOT/WildFireS2/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `label/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/wildfire_s2.yaml` |
| Root pattern | `${DATA_ROOT}/WildFireS2` |

### SYSU-CD

| Property | Value |
|---|---|
| Task | Binary change detection |
| Source | [SYSU-CD project page](https://github.com/liumency/SYSU-CD) |
| Train / Val / Test | Determined by files under `$DATA_ROOT/SYSU-CD-folders/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `Mask/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/sysu_cd.yaml` |
| Root pattern | `${DATA_ROOT}/SYSU-CD-folders` |

### KATE-CD-256

| Property | Value |
|---|---|
| Task | Binary change detection |
| Source | Local prepared dataset config |
| Train / Val / Test | Determined by files under `$DATA_ROOT/KATE-CD-256/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `label/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/kate_cd.yaml` |
| Root pattern | `${DATA_ROOT}/KATE-CD-256` |

### Custom-CD

| Property | Value |
|---|---|
| Task | User-supplied binary change detection |
| Source | Local template config |
| Train / Val / Test | Determined by files under `$DATA_ROOT/Custom-CD/{train,val,test}` |
| Image size | 256 x 256 |
| Channels | RGB |
| Label convention | Thresholded binary mask; `Mask/` folder, changed pixels above `127` |
| Mean / Std (A) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Mean / Std (B) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Config | `configs/datasets/custom_cd.yaml` |
| Root pattern | `${DATA_ROOT}/Custom-CD` |

## Results

The current `results/` audit found no `results/*/*/metrics_test.json` files. `results/comparison_table.csv` exists but contains only the header:

```csv
Model,Dataset,F1,IoU,mIoU,Precision,Recall,BF1,OA,Kappa,ParamsM,FLOPsG,FPS,GPUUtilMean,GPUMemPeakGB,BestEpoch
```

That means the benchmark tables below are intentionally empty for current harness results. Historical values from the previous README are retained only in the final subsection with a dagger footnote.

### LEVIR-CD+

Results will be populated as training completes. Run:

```bash
python run_training.py --model all --dataset levir_cd
```

| Model | Backbone | F1 | IoU | OA | Precision | Recall | Kappa | Epochs |
|-------|----------|----|-----|----|-----------|--------|-------|--------|
| `bifa` | MixTransformer | — | — | — | — | — | — | — |
| `bit_cd` | ResNet-18 + base transformer | — | — | — | — | — | — | — |
| `cdmamba` | Mamba | — | — | — | — | — | — | — |
| `cgnet` | CGNet | — | — | — | — | — | — | — |
| `change3d` | X3D-L | — | — | — | — | — | — | — |
| `changeformer` | MiT-b4 | — | — | — | — | — | — | — |
| `changemamba` | VMamba | — | — | — | — | — | — | — |
| `changer` | ResNet-18 | — | — | — | — | — | — | — |
| `dsamnet` | ResNet | — | — | — | — | — | — | — |
| `dsifn` | VGG-16 | — | — | — | — | — | — | — |
| `elgcnet` | ELGC-Net | — | — | — | — | — | — | — |
| `fc_ef` | FCN | — | — | — | — | — | — | — |
| `fc_siam_conc` | Siamese FCN | — | — | — | — | — | — | — |
| `fc_siam_diff` | Siamese FCN | — | — | — | — | — | — | — |
| `hanet` | HANet | — | — | — | — | — | — | — |
| `ifnet` | VGG-16 | — | — | — | — | — | — | — |
| `rsm_cd` | VMamba/RSM-CD | — | — | — | — | — | — | — |
| `schanger` | SChanger-base | — | — | — | — | — | — | — |
| `siam_nestedunet` | UNet++ | — | — | — | — | — | — | — |
| `stanet` | ResNet-18 + PAM | — | — | — | — | — | — | — |
| `tinycd` | EfficientNet-B4 | — | — | — | — | — | — | — |

### WHU-CD

Results will be populated as training completes. Run:

```bash
python run_training.py --model all --dataset whu_cd
```

| Model | Backbone | F1 | IoU | OA | Precision | Recall | Kappa | Epochs |
|-------|----------|----|-----|----|-----------|--------|-------|--------|
| all registered models | see Supported Models | — | — | — | — | — | — | — |

### DSIFN-CD

Results will be populated as training completes. Run:

```bash
python run_training.py --model all --dataset dsifn_cd
```

| Model | Backbone | F1 | IoU | OA | Precision | Recall | Kappa | Epochs |
|-------|----------|----|-----|----|-----------|--------|-------|--------|
| all registered models | see Supported Models | — | — | — | — | — | — | — |

### WildFire-S2 Historical Checkpoint Results

The following numbers are retained from the previous README and are not present in current `metrics_test.json` files. Treat them as checkpoint-era historical values until the new sweep writes fresh JSON metrics.

| Model | Backbone | F1 | IoU | OA | Precision | Recall | Kappa | Epochs |
|-------|----------|----|-----|----|-----------|--------|-------|--------|
| `change3d` | X3D-L | 0.8804† | 0.7864† | — | 0.9084† | 0.8541† | 0.6611† | ~198 |
| `bit_cd` | ResNet-18 + Transformer | 0.8365† | 0.7189† | 0.7788† | 0.8260† | 0.8472† | — | 197 |
| `changeformer` | MiT-b4 | 0.8177† | 0.6917† | 0.7053† | 0.6966† | 0.9900† | — | 196 |
| `stanet` | ResNet-18 + PAM | 0.7332† | 0.5790† | 0.6970† | 0.8730† | 0.6320† | — | 180 |

† From original project checkpoint notes in the previous README, not retrained by the current unified harness.

## Installation

### 1. Clone this repository

```bash
git clone https://github.com/<your-username>/CD-Models.git
cd CD-Models
```

### 2. Create and activate environment

```bash
conda create -n cd-models python=3.10 -y
conda activate cd-models
```

### 3. Install PyTorch (CUDA 12.4)

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

Adjust the CUDA version for your system. See [PyTorch Get Started](https://pytorch.org/get-started/locally/).

### 4. Run automatic setup

```bash
python setup.py
```

This single command:

- Checks all required Python packages.
- Auto-installs safe pure-Python/common packages when missing.
- Clones confirmed model repositories into `model_repos/`.
- Downloads or warms pretrained backbone weights.
- Generates dataset list files for datasets already present on disk.
- Prints a full status report.

### 5. ChangeMamba / Changer MMSeg stack

These two models require OpenMMLab packages that should be installed after PyTorch:

```bash
pip install mmengine==0.10.1
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html
pip install mmsegmentation==1.2.2 mmdet==3.3.0 mmpretrain==1.2.0
```

### 6. Set your dataset root

```bash
export DATA_ROOT=/path/to/your/datasets
```

Add the export to `~/.bashrc` or your scheduler job script if you want it to persist.

## Dataset Preparation

All datasets follow the same high-level split structure: `train/`, `val/`, and `test/`, each with a pre-change image folder, a post-change image folder, and a mask folder. Folder names differ by dataset and are encoded in YAML.

### LEVIR-CD+

**Download:** [Official LEVIR page](https://justchenhao.github.io/LEVIR/)

Expected structure:

```text
$DATA_ROOT/LEVIR-CD-plus-256/
├── train/
│   ├── A/
│   ├── B/
│   └── Mask/
├── val/
│   ├── A/
│   ├── B/
│   └── Mask/
└── test/
    ├── A/
    ├── B/
    └── Mask/
```

Prepare list files:

```bash
python setup.py --dataset levir_cd
```

Config: `configs/datasets/levir_cd.yaml`

### LEVIR-CD+ Test-as-Val

**Download:** Use the same source data as LEVIR-CD+ and prepare the test-as-validation split protocol locally.

Expected structure:

```text
$DATA_ROOT/LEVIR-CD-plus-256-test-as-val/
├── train/
│   ├── A/
│   ├── B/
│   └── Mask/
├── val/
│   ├── A/
│   ├── B/
│   └── Mask/
└── test/
    ├── A/
    ├── B/
    └── Mask/
```

Prepare list files:

```bash
python setup.py --dataset levir_cd_test_as_val
```

Config: `configs/datasets/levir_cd_test_as_val.yaml`

### WHU-CD

**Download:** [WHU building dataset page](https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html)

Expected structure:

```text
$DATA_ROOT/WHU-CD/
├── train/
│   ├── A/
│   ├── B/
│   └── OUT/
├── val/
│   ├── A/
│   ├── B/
│   └── OUT/
└── test/
    ├── A/
    ├── B/
    └── OUT/
```

Prepare list files:

```bash
python setup.py --dataset whu_cd
```

Config: `configs/datasets/whu_cd.yaml`

### DSIFN-CD

**Download:** [DSIFN dataset reference](https://github.com/GeoZcx/A-deeply-supervised-image-fusion-network-for-change-detection-in-remote-sensing-images/tree/master/dataset)

Expected structure:

```text
$DATA_ROOT/DSIFN-CD/DSIFN/
├── train/
│   ├── t1/
│   ├── t2/
│   └── mask/
├── val/
│   ├── t1/
│   ├── t2/
│   └── mask/
└── test/
    ├── t1/
    ├── t2/
    └── mask/
```

Prepare list files:

```bash
python setup.py --dataset dsifn_cd
```

Config: `configs/datasets/dsifn_cd.yaml`

Important DSIFN note: some masks are encoded as `0/1`. The generated compatibility views convert those masks to exact `0/255` PNG data for loaders that use `ToTensor()` and then cast labels to integer classes.

### WildFire-S2

**Download:** Local sibling dataset project, documented in `../WildFire-S2/DATASET_CARD.md`.

Expected structure:

```text
$DATA_ROOT/WildFireS2/
├── train/
│   ├── A/
│   ├── B/
│   └── label/
├── val/
│   ├── A/
│   ├── B/
│   └── label/
└── test/
    ├── A/
    ├── B/
    └── label/
```

Prepare list files:

```bash
python setup.py --dataset wildfire_s2
```

Config: `configs/datasets/wildfire_s2.yaml`

### SYSU-CD

**Download:** [SYSU-CD repository](https://github.com/liumency/SYSU-CD)

Expected structure:

```text
$DATA_ROOT/SYSU-CD-folders/
├── train/
│   ├── A/
│   ├── B/
│   └── Mask/
├── val/
│   ├── A/
│   ├── B/
│   └── Mask/
└── test/
    ├── A/
    ├── B/
    └── Mask/
```

Prepare list files:

```bash
python setup.py --dataset sysu_cd
```

Config: `configs/datasets/sysu_cd.yaml`

### KATE-CD-256

**Download:** Local prepared dataset; no official source URL was found in the audited repo files.

Expected structure:

```text
$DATA_ROOT/KATE-CD-256/
├── train/
│   ├── A/
│   ├── B/
│   └── label/
├── val/
│   ├── A/
│   ├── B/
│   └── label/
└── test/
    ├── A/
    ├── B/
    └── label/
```

Prepare list files:

```bash
python setup.py --dataset kate_cd
```

Config: `configs/datasets/kate_cd.yaml`

### Custom-CD

**Download:** User supplied.

Expected structure:

```text
$DATA_ROOT/Custom-CD/
├── train/
│   ├── A/
│   ├── B/
│   └── Mask/
├── val/
│   ├── A/
│   ├── B/
│   └── Mask/
└── test/
    ├── A/
    ├── B/
    └── Mask/
```

Prepare list files:

```bash
python setup.py --dataset custom_cd
```

Config: `configs/datasets/custom_cd.yaml`

## Training

All registered models share the same outer interface through `run_training.py`.

### Train a single model on a single dataset

```bash
python run_training.py --model bifa --dataset levir_cd
```

### Train a single model on all datasets

```bash
python run_training.py --model changemamba --dataset all
```

### Train all models on a single dataset

```bash
python run_training.py --model all --dataset levir_cd
```

### Full benchmark sweep

```bash
python run_training.py --model all --dataset all
```

Already-completed runs are skipped when `results/{model}/{dataset}/metrics_test.json` exists. To retry anyway:

```bash
python run_training.py --model bifa --dataset levir_cd --force
```

Resume interrupted training:

```bash
python run_training.py --model bifa --dataset levir_cd --resume
```

Run command-construction checks without training:

```bash
python run_training.py --model all --dataset dsifn_cd --dry-run
```

Run a single wrapper smoke test:

```bash
python train/train_bifa.py --dataset levir_cd --smoke-test
```

### Available models

Original and legacy integrated models:

```text
bifa
bit_cd
cdmamba
change3d
changeformer
dsifn
ifnet
rsm_cd
schanger
siam_nestedunet
stanet
```

Newly added external or direct adapters:

```text
fc_ef
fc_siam_conc
fc_siam_diff
changemamba
elgcnet
changer
hanet
cgnet
dsamnet
tinycd
```

Available datasets:

```text
custom_cd
dsifn_cd
kate_cd
levir_cd
levir_cd_test_as_val
sysu_cd
whu_cd
wildfire_s2
```

### Training outputs

Each completed run is expected to save under:

```text
results/
└── bifa/
    └── levir_cd/
        ├── checkpoints/
        │   ├── best_model.pth
        │   └── latest.pth
        ├── logs/
        │   ├── train_stdout.log
        │   ├── train_stderr.log
        │   ├── eval_stdout.log
        │   └── eval_stderr.log
        ├── predictions/
        │   ├── test/
        │   └── test_prob/
        ├── visuals/
        │   └── selected_20/
        ├── metrics_val.json
        └── metrics_test.json
```

The master launcher appends run status to `results/training_log.jsonl`. After every run attempt, `utils.results_writer.append_to_comparison_table()` regenerates `results/comparison_table.csv`.

For qualitative comparison, the evaluator writes one deterministic sample manifest per dataset:

```text
results/qualitative_samples/<dataset>/sample_manifest.json
```

The same selected test samples are then reused for every model on that dataset. Binary predictions use exact `0` and `255` PNG values.

### Dataset-specific notes

| Model | Dataset | Note |
|---|---|---|
| `tinycd` | `wildfire_s2` | Skipped automatically by `run_training.py`; current exclusion is explicit in `DATASET_EXCLUSIONS`. |
| `changemamba` | all | Requires VMamba weights and the MMSeg/OpenMMLab stack. |
| `changer` | all | Runs through Open-CD and requires the MMSeg/OpenMMLab stack. |
| `dsifn` / `ifnet` | `dsifn_cd` | Uses VGG-16 family loaders; DSIFN masks need careful binary scaling. |
| `rsm_cd` | all | Marked unresolved because the upstream training path has prior initialization/runtime issues. |

## Evaluation

### Evaluate a trained checkpoint

```bash
python evaluate.py --model bifa --dataset levir_cd
```

The central evaluator uses `utils/model_adapters.py` for verified in-process PyTorch model construction, checkpoint loading, forward calls, and output normalization. Current smoke-tested adapters are:

```text
bit_cd
cgnet
changeformer
dsamnet
elgcnet
fc_ef
fc_siam_conc
fc_siam_diff
hanet
siam_nestedunet
stanet
tinycd
```

For these adapters, evaluation loads `checkpoints/best_model.pth`, computes split-level metrics, saves all test predictions, writes selected qualitative panels, records timing/profiling fields, writes `metrics_test.json`, and regenerates the aggregate comparison table.

For remaining subprocess/upstream wrappers, central evaluation fails explicitly until a real architecture construction and checkpoint-loading adapter is added. It does not evaluate dummy models, random initialized models, or guessed output formats.

### Explicit checkpoint path

```bash
python evaluate.py --model bifa --dataset levir_cd --checkpoint results/bifa/levir_cd/checkpoints/best_model.pth
```

### Regenerate comparison table

```bash
python evaluate.py --model all --dataset all --dry-run
```

### Metrics computed

For binary change detection, metrics are intended for the positive changed class.

| Metric | Description |
|--------|-------------|
| F1 | Harmonic mean of precision and recall |
| IoU | Intersection over Union / Jaccard index |
| mIoU | Mean IoU over unchanged/background and changed classes |
| OA | Overall accuracy across both classes |
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| Kappa | Cohen's kappa coefficient |
| BF1 | Boundary F1 with configurable tolerance, default 2 pixels |
| TP / FP / TN / FN | Accumulated confusion counts over the full split |

The implementation lives in `utils/metrics.py`. The evaluator also records measured parameter counts, FLOPs when `thop` or `fvcore` is installed, FPS, PyTorch peak GPU memory, and NVML GPU utilization when `pynvml` is installed. Missing profiler dependencies are recorded with explicit error fields; values are not guessed.

`metrics_test.json` includes the model, dataset, split, checkpoint path, threshold, confusion counts, F1, IoU, mIoU, precision, recall, OA, kappa, BF1, parameter counts, FLOPs fields, FPS fields, GPU profiling fields, test sample count, prediction and visual directories, timestamp, and status.

## Pre-trained Weights

Backbone weights are downloaded or cache-warmed by `python setup.py` and by `utils/weight_downloader.py`.

### Backbone weights

| Model(s) | Backbone | Source | Auto-Downloaded | Size |
|----------|----------|--------|-----------------|------|
| ChangeMamba-T | VMamba-Tiny | [Zenodo 14037770](https://zenodo.org/records/14037770) | yes | ~86 MB |
| ChangeMamba-S | VMamba-Small | [Zenodo 14037770](https://zenodo.org/records/14037770) | yes | ~178 MB |
| ChangeMamba-B | VMamba-Base | [Zenodo 14037770](https://zenodo.org/records/14037770) | yes | ~391 MB |
| TinyCD | EfficientNet-B4 | timm | yes | ~75 MB |
| ChangeFormer, ELGC-Net | MiT variants | timm | yes | 15-82 MB |
| BIT_CD, STANet, Changer | ResNet-18 | torchvision | yes | ~45 MB |
| DSAMNet, HANet, CGNet | ResNet-50 / ResNet family | torchvision | yes | ~98 MB |
| DSIFN / IFNet | VGG-16 | torchvision | yes | ~528 MB |

Pre-download all managed weights:

```bash
python utils/weight_downloader.py --prefetch-all
```

List managed VMamba weights:

```bash
python utils/weight_downloader.py --list
```

### Trained checkpoints

Trained benchmark checkpoints are not released in the root README. The sweep writes local checkpoints under `results/{model}/{dataset}/checkpoints/`.

## Repository Structure

```text
CD-Models/
├── configs/
│   ├── datasets/                  # one YAML per dataset
│   │   ├── custom_cd.yaml
│   │   ├── dsifn_cd.yaml
│   │   ├── kate_cd.yaml
│   │   ├── levir_cd.yaml
│   │   ├── levir_cd_test_as_val.yaml
│   │   ├── sysu_cd.yaml
│   │   ├── whu_cd.yaml
│   │   └── wildfire_s2.yaml
│   └── models/                    # model hyperparameters and registry
│       ├── bifa.yaml
│       ├── bit_cd.yaml
│       ├── cdmamba.yaml
│       ├── cgnet.yaml
│       ├── change3d.yaml
│       ├── changeformer.yaml
│       ├── changemamba.yaml
│       ├── changer.yaml
│       ├── dsamnet.yaml
│       ├── dsifn.yaml
│       ├── elgcnet.yaml
│       ├── fc_ef.yaml
│       ├── fc_siam_conc.yaml
│       ├── fc_siam_diff.yaml
│       ├── hanet.yaml
│       ├── ifnet.yaml
│       ├── registry.yaml
│       ├── rsm_cd.yaml
│       ├── schanger.yaml
│       ├── siam_nestedunet.yaml
│       ├── stanet.yaml
│       └── tinycd.yaml
├── datasets/
│   ├── __init__.py
│   └── cd_dataset.py              # shared dataset validation/loader
├── train/
│   ├── fc_adapter.py              # direct FC-EF / FC-Siam trainer
│   ├── train_bifa.py
│   ├── train_bit_cd.py
│   ├── train_cdmamba.py
│   ├── train_cgnet.py
│   ├── train_change3d.py
│   ├── train_changeformer.py
│   ├── train_changemamba.py
│   ├── train_changer.py
│   ├── train_dsamnet.py
│   ├── train_dsifn.py
│   ├── train_elgcnet.py
│   ├── train_fc_variants.py
│   ├── train_hanet.py
│   ├── train_ifnet.py
│   ├── train_rsm_cd.py
│   ├── train_schanger.py
│   ├── train_siam_nestedunet.py
│   ├── train_stanet.py
│   ├── train_tinycd.py
│   └── wrapper_common.py           # shared wrapper logic and generated views
├── utils/
│   ├── config.py                   # generic YAML/JSON loading and merge helpers
│   ├── config_loader.py            # dataset/model config expansion and validation
│   ├── dataset_list_generator.py   # create list/train.txt, list/val.txt, list/test.txt
│   ├── env_checker.py              # import checks for required packages
│   ├── legacy_config_writer.py     # generated JSON/list views for legacy trainers
│   ├── metrics.py                  # binary CD metrics
│   ├── results.py                  # JSON/CSV helpers
│   ├── results_writer.py           # metrics_test.json and comparison CSV writer
│   └── weight_downloader.py        # Zenodo, timm, torchvision weight management
├── model_repos/                    # cloned external repositories
│   ├── CGNet-CD/
│   ├── ChangeMamba/
│   ├── DSAMNet/
│   ├── HANet-CD/
│   ├── TinyCD/
│   ├── Tiny_model_4_CD/
│   ├── elgcnet/
│   ├── fully_convolutional_change_detection/
│   └── open-cd/
├── results/
│   ├── comparison_table.csv
│   ├── download_log.jsonl
│   └── training_log.jsonl
├── generated_configs/              # generated model-specific config files
├── generated_dataset_views/        # generated compatibility views for upstream repos
├── BIT_CD/                         # original model repository copy
├── BiFA/
├── CDMamba/
├── Change3D/
├── ChangeFormer/
├── IFNet/
├── RSM-CD/
├── SChanger/
├── Siam-NestedUNet/
├── STANet/
├── evaluate.py
├── run_training.py
├── setup.py
└── TRAINING_GUIDE.md
```

## Known Issues

| Model | Issue | Status | Workaround |
|-------|-------|--------|------------|
| `rsm_cd` | Upstream RS-Mamba training path has prior initialization/runtime issues. | ❌ Unresolved | Run explicitly only after auditing the upstream environment; skip in broad sweeps if needed. |
| `changemamba` | Requires VMamba kernels and OpenMMLab stack. | ⚠️ Separate install needed | Install MMSeg stack in Installation section and run `setup.py` for VMamba weights. |
| `changer` | Requires Open-CD / mmengine / mmcv / mmsegmentation. | ⚠️ Separate install needed | Install MMSeg stack in Installation section. |
| `tinycd` | RGB-only model path; explicitly excluded for `wildfire_s2`. | ⚠️ By design | Use RGB datasets or edit dataset config only when the data is actually RGB. |
| `evaluate.py` | Central checkpoint loading is adapter-based and currently smoke-tested for `bit_cd`, `cgnet`, `changeformer`, `dsamnet`, `elgcnet`, FC variants, `hanet`, `siam_nestedunet`, `stanet`, and `tinycd`. Remaining custom/OpenMMLab models still need verified adapters. | 🔄 In Progress | Add a real in-process model construction/checkpoint adapter or call a verified upstream evaluator and convert its outputs. |
| `dsifn_cd` masks | Raw DSIFN masks may be `0/1`, which some upstream loaders can scale to all zeros. | ✅ Fixed in generated views | Regenerate views by launching training or running dataset preparation. |
| `SChanger` repo URL | Official clone URL was not confirmed from audited files. | 🔄 In Progress | `setup.py` skips automatic clone for this entry and prints a warning. |
| root license | No root `LICENSE` file was found during audit. | 🔄 Documentation gap | Check upstream model licenses before redistribution. |

## Adding a New Model

1. Clone the upstream repository into `model_repos/<name>`.
2. Create `configs/models/<name>.yaml` with `name`, epochs, optimizer, LR, scheduler, loss, backbone, pretrained weights, and image size.
3. Write `train/train_<name>.py`.
4. Reuse `train/wrapper_common.py` if the model is a subprocess adapter.
5. Use `datasets/cd_dataset.py` directly if the model can train in the unified process.
6. Register the model in `configs/models/registry.yaml`.
7. Add pretrained weight handling to `utils/weight_downloader.py` or `setup.py` when needed.
8. Run `python run_training.py --model <name> --dataset levir_cd --dry-run`.
9. Run the wrapper smoke-test using the real script path, for example `python train/train_bifa.py --dataset levir_cd --smoke-test`.
10. Run a short real training pass on one dataset before adding the model to a full sweep.
11. Ensure final metrics are saved as `results/<model>/<dataset>/metrics_test.json`.
12. Regenerate `results/comparison_table.csv`.

## Citation

If you use this benchmark suite in your research, please cite the individual model papers. Key references:

<details>
<summary>BibTeX references</summary>

```bibtex
@article{chen2021bit,
  title={Remote Sensing Image Change Detection with Transformers},
  author={Chen, Hao and Qi, Zipeng and Shi, Zhenwei},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2021}
}

@article{zhang2020dsifn,
  title={A deeply supervised image fusion network for change detection in high resolution bi-temporal remote sensing images},
  author={Zhang, Chenxiao and Yue, Peng and Tapete, Deodato and Jiang, Linlin and Shangguan, Bo and Huang, Liangpei and Liu, Guoxiang},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  year={2020}
}

@article{bandara2022changeformer,
  title={A Transformer-Based Siamese Network for Change Detection},
  author={Bandara, Wele Gedara Chaminda and Patel, Vishal M.},
  journal={IGARSS},
  year={2022}
}

@article{zhou2025schanger,
  title={SChanger: Change Detection from a Semantic Change and Spatial Consistency Perspective},
  author={Zhou, Ziyu and Hu, Keyan and Fang, Yutian and Rui, Xiaoping},
  journal={IEEE JSTARS},
  year={2025}
}
```

</details>

## Acknowledgements

We thank the authors of all included models for their open-source implementations. This benchmark builds on:

- [Open-CD](https://github.com/likyoo/open-cd) for Changer and the Open-CD toolbox.
- [VMamba](https://github.com/MzeroMiko/VMamba) for the VMamba backbone family.
- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained backbone weights.
- University of Peradeniya for computational resources.

## Audit Appendix: Dataset Config Facts

### Dataset Fact 1
Config `custom_cd` is defined in `configs/datasets/custom_cd.yaml`.
Root pattern is `${DATA_ROOT}/Custom-CD`.
Image size is `256`.
Channels are `3`.
Mask folder is `Mask`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 2
Config `dsifn_cd` is defined in `configs/datasets/dsifn_cd.yaml`.
Root pattern is `${DATA_ROOT}/DSIFN-CD/DSIFN`.
Image size is `256`.
Channels are `3`.
Mask folder is `mask`.
Pre-change folder is `t1`.
Post-change folder is `t2`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 3
Config `kate_cd` is defined in `configs/datasets/kate_cd.yaml`.
Root pattern is `${DATA_ROOT}/KATE-CD-256`.
Image size is `256`.
Channels are `3`.
Mask folder is `label`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 4
Config `levir_cd` is defined in `configs/datasets/levir_cd.yaml`.
Root pattern is `${DATA_ROOT}/LEVIR-CD-plus-256`.
Image size is `256`.
Channels are `3`.
Mask folder is `Mask`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 5
Config `levir_cd_test_as_val` is defined in `configs/datasets/levir_cd_test_as_val.yaml`.
Root pattern is `${DATA_ROOT}/LEVIR-CD-plus-256-test-as-val`.
Image size is `256`.
Channels are `3`.
Mask folder is `Mask`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Protocol is `test_as_val_literature`.
Batch size is `8`.
Workers are `4`.

### Dataset Fact 6
Config `sysu_cd` is defined in `configs/datasets/sysu_cd.yaml`.
Root pattern is `${DATA_ROOT}/SYSU-CD-folders`.
Image size is `256`.
Channels are `3`.
Mask folder is `Mask`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 7
Config `whu_cd` is defined in `configs/datasets/whu_cd.yaml`.
Root pattern is `${DATA_ROOT}/WHU-CD`.
Image size is `256`.
Channels are `3`.
Mask folder is `OUT`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

### Dataset Fact 8
Config `wildfire_s2` is defined in `configs/datasets/wildfire_s2.yaml`.
Root pattern is `${DATA_ROOT}/WildFireS2`.
Image size is `256`.
Channels are `3`.
Mask folder is `label`.
Pre-change folder is `A`.
Post-change folder is `B`.
Splits are `train`, `val`, and `test`.
Batch size is `8`.
Workers are `4`.
Evaluation threshold is `0.5`.

## Audit Appendix: Model Config Facts

### Model Fact 1
Model `bifa` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/bifa.yaml`.
Training script is `train/train_bifa.py`.
Source path is `BiFA`.
Framework is `pytorch`.
Backbone is `MixTransformer`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `ce_dice`.

### Model Fact 2
Model `bit_cd` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/bit_cd.yaml`.
Training script is `train/train_bit_cd.py`.
Source path is `BIT_CD`.
Framework is `pytorch`.
Backbone is `ResNet-18 + base_transformer_pos_s4_dd8`.
Optimizer is `sgd`.
Learning rate is `0.01`.
Epochs are `200`.
Loss is `cross_entropy`.

### Model Fact 3
Model `cdmamba` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/cdmamba.yaml`.
Training script is `train/train_cdmamba.py`.
Source path is `CDMamba`.
Framework is `pytorch`.
Backbone is `Mamba`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `ce_dice`.

### Model Fact 4
Model `cgnet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/cgnet.yaml`.
Training script is `train/train_cgnet.py`.
Source path is `model_repos/CGNet-CD`.
Framework is `pytorch`.
Backbone is `null` in YAML and implemented by upstream CGNet.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `original_cgnet_loss`.

### Model Fact 5
Model `change3d` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/change3d.yaml`.
Training script is `train/train_change3d.py`.
Source path is `Change3D`.
Framework is `pytorch`.
Backbone is `X3D-L`.
Optimizer is `adam`.
Learning rate is `0.0002`.
Epochs are `200`.
Loss is `bce_dice`.

### Model Fact 6
Model `changeformer` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/changeformer.yaml`.
Training script is `train/train_changeformer.py`.
Source path is `ChangeFormer`.
Framework is `pytorch`.
Backbone is `MiT-b4`.
Optimizer is `adamw`.
Learning rate is `0.00006`.
Epochs are `200`.
Loss is `cross_entropy`.

### Model Fact 7
Model `changemamba` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/changemamba.yaml`.
Training script is `train/train_changemamba.py`.
Source path is `model_repos/ChangeMamba`.
Framework is `mmsegmentation`.
Backbone is `VMamba`.
Optimizer is `adamw`.
Learning rate is `0.00006`.
Epochs are `200`.
Loss is `mmseg_decode_head_loss`.

### Model Fact 8
Model `changer` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/changer.yaml`.
Training script is `train/train_changer.py`.
Source path is `model_repos/open-cd`.
Framework is `mmsegmentation`.
Backbone is `ResNet-18`.
Optimizer is `adamw`.
Learning rate is `0.00006`.
Epochs are `200`.
Loss is `mmseg_decode_head_loss`.

### Model Fact 9
Model `dsamnet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/dsamnet.yaml`.
Training script is `train/train_dsamnet.py`.
Source path is `model_repos/DSAMNet`.
Framework is `pytorch`.
Backbone is `ResNet`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `contrastive_triplet_bce_original`.

### Model Fact 10
Model `dsifn` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/dsifn.yaml`.
Training script is `train/train_dsifn.py`.
Source path is `IFNet`.
Framework is `pytorch`.
Backbone is `VGG-16`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `dsifn_original`.

### Model Fact 11
Model `elgcnet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/elgcnet.yaml`.
Training script is `train/train_elgcnet.py`.
Source path is `model_repos/elgcnet`.
Framework is `pytorch`.
Backbone is `ResNet-18`.
Optimizer is `sgd`.
Learning rate is `0.01`.
Epochs are `200`.
Loss is `cross_entropy`.

### Model Fact 12
Model `fc_ef` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/fc_ef.yaml`.
Training script is `train/train_fc_variants.py`.
Source path is `model_repos/fully_convolutional_change_detection`.
Framework is `pytorch`.
Backbone is `null`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `bce_dice`.

### Model Fact 13
Model `fc_siam_conc` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/fc_siam_conc.yaml`.
Training script is `train/train_fc_variants.py`.
Source path is `model_repos/fully_convolutional_change_detection`.
Framework is `pytorch`.
Backbone is `null`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `bce_dice`.

### Model Fact 14
Model `fc_siam_diff` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/fc_siam_diff.yaml`.
Training script is `train/train_fc_variants.py`.
Source path is `model_repos/fully_convolutional_change_detection`.
Framework is `pytorch`.
Backbone is `null`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `bce_dice`.

### Model Fact 15
Model `hanet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/hanet.yaml`.
Training script is `train/train_hanet.py`.
Source path is `model_repos/HANet-CD`.
Framework is `pytorch`.
Backbone is `null` in YAML and implemented by upstream HANet.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `original_hanet_loss`.

### Model Fact 16
Model `ifnet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/ifnet.yaml`.
Training script is `train/train_ifnet.py`.
Source path is `IFNet`.
Framework is `pytorch`.
Backbone is `VGG-16`.
Optimizer is `adam`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `dsifn_cd_loss`.

### Model Fact 17
Model `rsm_cd` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/rsm_cd.yaml`.
Training script is `train/train_rsm_cd.py`.
Source path is `RSM-CD/change_detection_mamba`.
Framework is `pytorch`.
Backbone is `VMamba/RSM-CD tiny`.
Optimizer is `adamw`.
Learning rate is `0.001`.
Epochs are `200`.
Loss is `fccdn_loss_without_seg`.

### Model Fact 18
Model `schanger` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/schanger.yaml`.
Training script is `train/train_schanger.py`.
Source path is `SChanger`.
Framework is `pytorch`.
Backbone is `SChanger-base`.
Optimizer is `adamw`.
Learning rate is `0.00006`.
Epochs are `200`.
Loss is `bce_deep_supervision`.

### Model Fact 19
Model `siam_nestedunet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/siam_nestedunet.yaml`.
Training script is `train/train_siam_nestedunet.py`.
Source path is `Siam-NestedUNet`.
Framework is `pytorch`.
Backbone is `UNet++`.
Optimizer is `adam`.
Learning rate is `0.00015`.
Epochs are `200`.
Loss is `cross_entropy`.

### Model Fact 20
Model `stanet` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/stanet.yaml`.
Training script is `train/train_stanet.py`.
Source path is `STANet`.
Framework is `pytorch`.
Backbone is `ResNet-18 + PAM`.
Optimizer is `adam`.
Learning rate is `0.001`.
Epochs are `200`.
Loss is `bcl_contrastive`.

### Model Fact 21
Model `tinycd` is registered in `configs/models/registry.yaml`.
Config path is `configs/models/tinycd.yaml`.
Training script is `train/train_tinycd.py`.
Source path is `model_repos/Tiny_model_4_CD`.
Framework is `pytorch`.
Backbone is `EfficientNet-B4`.
Optimizer is `adamw`.
Learning rate is `0.0001`.
Epochs are `200`.
Loss is `bce_dice`.

## Audit Appendix: Utility Roles

### Utility Fact 1
`utils/config.py` provides generic YAML and JSON loading.
It also provides `deep_merge`.
It exposes a simple model registry loader.
It does not expand `${DATA_ROOT}`.

### Utility Fact 2
`utils/config_loader.py` provides the current dataset and model config API.
It expands `${DATA_ROOT}`.
It checks `/new-home/buddhiw/Datasets` by default.
It checks the sibling `mamba-cd/datasets` fallback.
It attaches `_config_path` and `_dataset_name`.

### Utility Fact 3
`utils/dataset_list_generator.py` writes `list/train.txt`, `list/val.txt`, and `list/test.txt`.
It scans image folders such as `A`, `T1`, `t1`, `img`, `images`, or `image`.
It is idempotent unless `overwrite=True`.

### Utility Fact 4
`utils/env_checker.py` checks imports for torch, torchvision, numpy, Pillow, OpenCV, PyYAML, tqdm, timm, einops, mmengine, mmcv, mmseg, and gdown.
It prints install hints.
It does not auto-install packages.

### Utility Fact 5
`utils/legacy_config_writer.py` prepares list-based generated views for legacy trainers.
It writes generated JSON configs for BiFA and CDMamba.
It converts `0/1` masks to lossless `0/255` PNG data where needed.

### Utility Fact 6
`utils/metrics.py` implements binary metrics.
It supports class-logit tensors.
It supports thresholded probability maps.
It returns F1, IoU, OA, precision, recall, kappa, and confusion counts.

### Utility Fact 7
`utils/results.py` writes JSON and append-only CSV-like result files.
It adds a UTC timestamp when appending a result row.

### Utility Fact 8
`utils/results_writer.py` writes `metrics_<split>.json`.
It scans `results/*/*/metrics_test.json`.
It regenerates `results/comparison_table.csv`.

### Utility Fact 9
`utils/weight_downloader.py` manages VMamba Zenodo/GDrive downloads.
It warms timm models.
It warms torchvision models.
It logs downloads to `results/download_log.jsonl`.

## Audit Appendix: Wrapper Modes

### Wrapper Fact 1
`bifa` uses the shared wrapper and launches `BiFA/train_cd.py` for non-default datasets.
It writes generated JSON through `utils/legacy_config_writer.py`.
It is subprocess mode.

### Wrapper Fact 2
`bit_cd` uses the shared wrapper and launches `BIT_CD/main_cd.py`.
It uses generated legacy list views for non-default datasets.
It is subprocess mode.

### Wrapper Fact 3
`cdmamba` uses the shared wrapper and launches `CDMamba/train_cd.py`.
It writes generated JSON through `utils/legacy_config_writer.py`.
It is subprocess mode.

### Wrapper Fact 4
`changeformer` uses the shared wrapper and launches `ChangeFormer/main_cd.py`.
It uses generated legacy list views.
It is subprocess mode.

### Wrapper Fact 5
`dsamnet` launches `model_repos/DSAMNet/train.py`.
It passes direct train and validation folder paths.
It warms torchvision ResNet weights before training.
It is subprocess mode.

### Wrapper Fact 6
`cgnet` launches `model_repos/CGNet-CD/train_CGNet.py`.
It builds matched split views under `generated_dataset_views/`.
It warms torchvision ResNet-50 weights before training.
It is subprocess mode.

### Wrapper Fact 7
`hanet` launches `model_repos/HANet-CD/trainHCX.py`.
It writes a generated metadata JSON.
It builds matched split views under `generated_dataset_views/`.
It is subprocess mode.

### Wrapper Fact 8
`tinycd` launches `model_repos/Tiny_model_4_CD/training.py`.
It builds TinyCD list views.
It warms timm EfficientNet-B4.
It is subprocess mode.

### Wrapper Fact 9
`changer` launches `model_repos/open-cd/tools/train.py`.
It writes an Open-CD config under `generated_configs/`.
It requires mmengine, mmcv, and mmsegmentation.
It is subprocess mode.

### Wrapper Fact 10
`changemamba` launches `model_repos/ChangeMamba/changedetection/script/train_MambaBCD.py`.
It builds ChangeMamba `T1`, `T2`, and `GT` views.
It uses VMamba-Tiny weights from Zenodo record `14037770`.
It is subprocess mode.

### Wrapper Fact 11
`fc_ef`, `fc_siam_conc`, and `fc_siam_diff` use `train/fc_adapter.py`.
They train directly in this repository process.
They use `datasets/cd_dataset.py`.
They save validation metrics to `results/<model>/<dataset>/metrics_val.json`.

### Wrapper Fact 12
`run_training.py` skips missing dataset roots before launching wrappers.
It skips completed model-dataset pairs when `metrics_test.json` exists.
It supports `--dry-run`, `--resume`, `--eval-only`, `--gpu`, and `--force`.

### Wrapper Fact 13
`evaluate.py` can resolve datasets and checkpoints.
It regenerates the comparison CSV.
It still needs architecture-specific model loaders.

## Audit Appendix: Clone Status

### Cloned External Repositories
`model_repos/CGNet-CD` exists.
`model_repos/ChangeMamba` exists.
`model_repos/DSAMNet` exists.
`model_repos/HANet-CD` exists.
`model_repos/TinyCD` exists.
`model_repos/Tiny_model_4_CD` exists.
`model_repos/elgcnet` exists.
`model_repos/fully_convolutional_change_detection` exists.
`model_repos/open-cd` exists.

### Root-Level Model Repositories
`BIT_CD` exists.
`BiFA` exists.
`CDMamba` exists.
`Change3D` exists.
`ChangeFormer` exists.
`IFNet` exists.
`RSM-CD` exists.
`SChanger` exists.
`Siam-NestedUNet` exists.
`STANet` exists.

### Missing or Unconfirmed Clone Targets
`model_repos/DSIFN` is not present.
The official DSIFN URL for that exact clone target was not confirmed from audited files.
`setup.py` therefore does not guess it.
`SChanger` has a root-level copy, but the setup script marks its clone URL as unconfirmed.

## Audit Appendix: Command Reference

### Setup Commands
`python setup.py`
Runs environment checks, clones repos, fetches weights, and prepares dataset lists.
`python setup.py --status`
Prints status without changes.
`python setup.py --skip-weights`
Skips weight downloads.
`python setup.py --env-check-only`
Checks packages only.
`python setup.py --dataset levir_cd`
Prepares list files for one dataset config.

### Training Commands
`python run_training.py --model bifa --dataset levir_cd`
Trains one model on one dataset.
`python run_training.py --model all --dataset levir_cd`
Runs every registered model on one dataset.
`python run_training.py --model bifa --dataset all`
Runs one model across all configured datasets with available roots.
`python run_training.py --model all --dataset all`
Runs the full configured sweep.
`python run_training.py --model all --dataset dsifn_cd --dry-run`
Checks launch commands without training.

### Evaluation Commands
`python evaluate.py --model bifa --dataset levir_cd`
Attempts central evaluation for a trained checkpoint.
`python evaluate.py --model all --dataset all --dry-run`
Checks evaluation config resolution.
`python utils/weight_downloader.py --prefetch-all`
Fetches managed pretrained weights.
`python utils/weight_downloader.py --list`
Lists managed VMamba weight files.

## Audit Appendix: Result Provenance

### Current Result State
No `metrics_test.json` files were found during the audit.
`results/comparison_table.csv` contains only a header row.
Fresh benchmark numbers must therefore be produced by new training and evaluation runs.

### Historical Result State
The old README contained WildFire-S2 checkpoint numbers for `change3d`, `bit_cd`, `changeformer`, and `stanet`.
Those numbers remain in this README only with a dagger marker.
They are not presented as current unified-harness results.

### Reporting Rule
A number in the Results section must come from either `metrics_test.json` or a daggered historical note.
Unknown values are shown as `—`.
Empty cells are avoided.

## Audit Appendix: Environment Snapshot

The local `Mamba` environment used during audit reported:

```text
torch 2.6.0+cu124
torchvision 0.21.0+cu124
numpy 2.1.2
PIL 12.2.0
cv2 4.13.0
yaml 6.0.2
tqdm 4.68.1
timm 0.4.12
einops 0.8.1
sklearn 1.6.1
```

`timm 0.4.12` does not expose every modern MiT alias. The weight downloader treats missing `mit_b0` and `mit_b1` aliases as optional warmup warnings unless the model explicitly requires them.
