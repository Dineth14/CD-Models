# Change Detection Models — WildFire-S2

A collection of remote sensing change detection models trained and evaluated on the **WildFire-S2** dataset (wildfire burned-area detection from bi-temporal Sentinel-2 imagery).

---

## Dataset

| Property | Value |
|---|---|
| Name | WildFire-S2 (Wildfire subset) |
| Root | `../WildFire-S2/Wildfire/` |
| Split | Train 164 / Val 42 / Test 42 image pairs |
| Image size | 256 × 256 (resized) |
| Label convention | White = change (burned), Black = no-change |
| Spectral bands | RGB (A/ and B/ folders) |
| Mask encoding | 0 = unburned, 255 = burned |
| Mean burned-area ratio | 34.7 % |

For full dataset documentation see [`../WildFire-S2/README.md`](../WildFire-S2/README.md).

---

## Models Overview

| Model | Architecture | Venue | Backbone | Parameters |
|---|---|---|---|---|
| [BIT_CD](#bit_cd) | Transformer + CNN | IEEE TGRS 2021 | ResNet-18 + Base Transformer | ~11 M |
| [ChangeFormer](#changeformer) | Siamese Transformer | IGARSS 2022 | MixTransformer MiT-b4 | ~41 M |
| [STANet](#stanet) | Spatial-Temporal Attention | IEEE TGRS 2020 | ResNet-18 + PAM | ~17 M |
| [Change3D](#change3d) | Video-based 3D CNN | CVPR 2025 ★ Highlight | X3D-L | ~6–13% of SOTA |
| [BiFA](#bifa) | Bitemporal Feature Alignment | IEEE TGRS 2024 | MixTransformer | — |
| [CDMamba](#cdmamba) | Mamba + Local Clues | IEEE TGRS 2025 | Mamba (SSM) | — |
| [RSM-CD / RS-Mamba](#rsm-cd) | State Space Model | arXiv 2024 | VMamba | — |
| [SChanger](#schanger) | Semantic Change + Spatial Consistency | JSTARS 2025 | Swin-like | — |
| [IFNet / DSIFN](#ifnet--dsifn) | Deeply Supervised Fusion | ISPRS 2020 | VGG16 | — |
| [SNUNet-CD](#snunet-cd) | Siamese NestedUNet | IEEE GRSL 2021 | UNet++ | — |

---

## WildFire-S2 Results

### Quantitative Comparison

| Model | Backbone | Best Epoch | Accuracy | mIoU | F1 (change) | Precision | Recall | IoU (change) | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| **Change3D** | X3D-L | 198 / 952 steps | — | — | **0.8804** | **0.9084** | 0.8541 | **0.7864** | **0.6611** |
| **BIT_CD** | ResNet-18 + Transformer | 197 / 200 | **0.7788** | **0.6047** | 0.8365 | 0.8260 | **0.8472** | 0.7189 | — |
| **ChangeFormer V6** | MiT-b4 | 196 / 200 | 0.7053 | 0.4110 | 0.8177 | 0.6966 | 0.9900 | 0.6917 | — |
| **STANet** | ResNet-18 + PAM | 180 / 200 | 0.6970 | 0.5290 | 0.7332 | 0.8730 | 0.6320 | 0.5790 | — |
| **BiFA** | MixTransformer | in progress | — | — | — | — | — | — | — |
| **CDMamba** | Mamba | in progress | — | — | — | — | — | — | — |
| **RSM-CD** | VMamba | failed | — | — | — | — | — | — | — |

> Best result per column highlighted in **bold**.  
> ChangeFormer V6 shows near-perfect recall (0.990) with low precision (0.697) — strong tendency to over-predict change.  
> Change3D achieves the best F1, precision, IoU and Kappa scores overall.

### Qualitative Comparison

![Qualitative Comparison](qualitative_comparison.png)

5 representative test samples (rows). Columns: Pre-fire (A) · Post-fire (B) · Ground Truth (green) · BIT_CD · ChangeFormer V6 · STANet · Change3D (model predictions in red).

---

## Model Details

### BIT_CD

**Paper:** [Remote Sensing Image Change Detection with Transformers](https://ieeexplore.ieee.org/document/9491802) — *IEEE TGRS 2021*  
**Folder:** `BIT_CD/`

A Siamese network combining a CNN feature extractor (ResNet-18) with a Base Transformer that models spatial context via self-attention. Positional embeddings are learned at 4 semantic tokens (`s4`), with 8 encoder heads (`dd8`).

| Config | Value |
|---|---|
| Architecture | `base_transformer_pos_s4_dd8` |
| Backbone | ResNet-18 |
| Classes | 2 (change / no-change) |
| Image size | 256 × 256 |
| Batch size | 8 |
| Learning rate | 0.01 (SGD + linear schedule) |
| Epochs | 200 |
| Best epoch | 197 |

**Checkpoint:** `BIT_CD/checkpoints/CD_base_transformer_pos_s4_dd8_WildFireS2_b8_lr0.01_train_val_200_linear/best_ckpt.pt`

```bash
# Train
cd BIT_CD && bash scripts/run_wildfire.sh

# Evaluate
python eval_cd.py --checkpoint checkpoints/.../best_ckpt.pt
```

---

### ChangeFormer

**Paper:** [A Transformer-Based Siamese Network for Change Detection](https://ieeexplore.ieee.org/document/9883686) — *IGARSS 2022*  
**Folder:** `ChangeFormer/`

Siamese encoder–decoder using a hierarchical MixTransformer (MiT) backbone. ChangeFormerV6 uses MiT-b4 with an embed dimension of 64. Multi-scale features are fused via a lightweight MLP decoder head.

| Config | Value |
|---|---|
| Architecture | `ChangeFormerV6` |
| Backbone | MixTransformer MiT-b4 |
| Embed dimension | 64 |
| Image size | 256 × 256 |
| Batch size | 8 |
| Learning rate | 6e-5 (AdamW + linear schedule) |
| Epochs | 200 |
| Best epoch | 196 |

**Checkpoint:** `ChangeFormer/checkpoints/CD_ChangeFormerV6_WildFireS2_b8_lr6e-5_train_val_200_linear/best_ckpt.pt`

> **Note:** Exhibits high recall (0.990) but low precision (0.697) on WildFire-S2 — the model tends to over-predict burned area.

```bash
cd ChangeFormer && bash scripts/run_cd.sh
```

---

### STANet

**Paper:** [A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection](https://www.mdpi.com/2072-4292/12/10/1662) — *Remote Sensing 2020*  
**Folder:** `STANet/`

Siamese ResNet-18 feature extractor coupled with a Self-Temporal Attention module. The CDFA variant (`model=CDFA`) uses a Pyramid Attention Module (PAM) to capture multi-scale spatial dependencies between bi-temporal feature maps.

| Config | Value |
|---|---|
| Model | `CDFA` |
| Backbone | `mynet3` (ResNet-18) |
| Attention | PAM (Pyramid Attention Module) |
| Feature channels | 64 |
| Downsample ratio | 1 |
| Image size | 256 × 256 |
| Batch size | 8 |
| Epochs | 200 |
| Best epoch | 180 |

**Checkpoints:** `STANet/checkpoints/STANet_WildFireS2/180_F1_1_0.73324_net_{F,A}.pth`

```bash
cd STANet && python train.py --model CDFA --arch mynet3 --SA_mode PAM
```

---

### Change3D

**Paper:** [Change3D: Revisiting Change Detection and Captioning from A Video Modeling Perspective](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Change3D_Revisiting_Change_Detection_and_Captioning_from_A_Video_Modeling_CVPR_2025_paper.pdf) — *CVPR 2025 ★ Highlight*  
**Folder:** `Change3D/`

Treats bi-temporal image pairs as a 2-frame video and applies a 3D CNN video encoder (X3D-L) with learnable perception frames. Eliminates the need for separate change-extraction heads — change is inferred directly from temporal feature differences. Achieves SOTA with only ~6–13% of the parameters of competing methods.

| Config | Value |
|---|---|
| Backbone | X3D-L (3D CNN) |
| Perception frames | 1 |
| Image size | 256 × 256 |
| Batch size | 8 |
| Learning rate | 0.0002 (poly schedule) |
| Max steps | 20 000 |
| Best step | ~198 epoch-equivalent |

**Pretrained backbone:** `Change3D/model/X3D_L.pyth`  
**Best checkpoint:** `Change3D/exp/WildFireS2-CD_iter_20000_lr_0.0002/best_model.pth`

```bash
cd Change3D && bash scripts/train_wildfire.sh
```

---

### BiFA

**Paper:** [BiFA: Remote Sensing Image Change Detection with Bitemporal Feature Alignment](https://ieeexplore.ieee.org/document/10471555) — *IEEE TGRS 2024*  
**Folder:** `BiFA/`

Aligns features from the two temporal branches before computing difference maps, reducing false positives caused by non-semantic radiometric changes (illumination, season). Uses a MixTransformer backbone with lightweight alignment modules inserted at each encoder stage.

| Status | Training in progress (~7 / 200 epochs at last check) |
|---|---|
| Backbone | MixTransformer |
| Folder | `BiFA/experiments/` |

```bash
cd BiFA && python train_cd.py --config config/WildFireS2.yaml
```

---

### CDMamba

**Paper:** [CDMamba: Incorporating Local Clues into Mamba for Remote Sensing Image Binary Change Detection](https://ieeexplore.ieee.org/document/10902569) — *IEEE TGRS 2025*  
**Folder:** `CDMamba/`

Combines a Mamba (State Space Model) backbone for efficient long-range sequence modelling with convolutional local-clue modules that capture fine-grained spatial detail. Addresses the known weakness of pure SSM models in preserving local texture.

| Status | Training in progress |
|---|---|
| Backbone | Mamba (SSM) |
| Config | `CDMamba/e_cd_mamba.yaml` |

```bash
cd CDMamba && python train_cd.py --config e_cd_mamba.yaml
```

---

### RSM-CD

**Paper:** [RS-Mamba for Large Remote Sensing Image Dense Prediction](http://arxiv.org/abs/2404.02668) — *arXiv 2024*  
**Folder:** `RSM-CD/`

Applies the VMamba state-space model architecture to large-scale remote sensing dense prediction tasks including change detection and semantic segmentation. Designed to handle very large image crops efficiently via omnidirectional scanning.

| Status | **Failed** — crashed at initialisation (wandb config issue); no metrics available |
|---|---|
| Backbone | VMamba |

---

### SChanger

**Paper:** [SChanger: Change Detection from a Semantic Change and Spatial Consistency Perspective](https://arxiv.org/abs/2503.20734) — *JSTARS 2025*  
**Folder:** `SChanger/`

Models change detection as a joint semantic change + spatial consistency problem. Uses a Swin-like encoder to extract semantic features and a consistency head to suppress false alarms from spatially inconsistent predictions.

| Variant | LEVIR-CD F1 | LEVIR-CD+ F1 | WHU-CD F1 |
|---|---|---|---|
| SChanger-small | 92.45 | 86.20 | 93.15 |
| SChanger-base | **92.90** | **86.43** | **93.20** |

> Not yet trained on WildFire-S2.

---

### IFNet / DSIFN

**Paper:** [A Deeply Supervised Image Fusion Network for Change Detection in High Resolution Bi-Temporal Remote Sensing Images](https://www.sciencedirect.com/science/article/abs/pii/S0924271620301532) — *ISPRS J. Photogramm. 2020*  
**Folder:** `IFNet/`

A deeply supervised dual-stream network. DFEN (Deep Feature Extraction Network) uses a pretrained VGG16 backbone to extract multi-scale features from each temporal image. DDN (Difference Discrimination Network) fuses the features through deep feature fusion modules and reconstructs a change map via multiple supervision branches.

| Config | Value |
|---|---|
| Backbone | VGG16 (pretrained) |
| Framework | PyTorch + Keras versions included |

> Not yet trained on WildFire-S2.

```bash
cd IFNet && python ifnet_train.py
```

---

### SNUNet-CD

**Paper:** [SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images](https://ieeexplore.ieee.org/document/9355573) — *IEEE GRSL 2021*  
**Folder:** `Siam-NestedUNet/`

Siamese UNet++ (nested skip connections) with dense feature aggregation across encoder and decoder stages. Designed for very-high-resolution (VHR) imagery where fine spatial detail matters.

| Config | Value |
|---|---|
| Backbone | UNet++ (NestedUNet) |
| Skip connections | Dense (UNet++) |

> Not yet trained on WildFire-S2.

```bash
cd Siam-NestedUNet && python train.py
```

---

## Directory Structure

```
CD-Models/
├── BIT_CD/                  # BIT_CD (TGRS 2021)
├── ChangeFormer/            # ChangeFormer V6 (IGARSS 2022)
├── STANet/                  # STANet CDFA+PAM (Remote Sensing 2020)
├── Change3D/                # Change3D (CVPR 2025 Highlight)
├── BiFA/                    # BiFA (TGRS 2024)
├── CDMamba/                 # CDMamba (TGRS 2025)
├── RSM-CD/                  # RS-Mamba (arXiv 2024)
├── SChanger/                # SChanger (JSTARS 2025)
├── IFNet/                   # DSIFN / IFNet (ISPRS 2020)
├── Siam-NestedUNet/         # SNUNet-CD (GRSL 2021)
├── RESULTS_WildFireS2.md    # Full quantitative results table
├── qualitative_comparison.png  # Qualitative visual comparison figure
└── README.md                # This file
```

---

## Inference Script

A self-contained inference and visualisation script is provided:

```bash
# Generate qualitative comparison figure (5 test samples × 4 trained models)
cd /home/buddhiw/SemanticSegmentation
python tools/qualitative_comparison.py
# Output: CD-Models/qualitative_comparison.png
```

The script runs BIT_CD, ChangeFormer V6, STANet, and Change3D sequentially (GPU 1), produces binary predictions, and saves a 5 × 7 matplotlib figure.

---

## Environment

All models were trained and evaluated in the **Mamba** conda environment:

```
/home/buddhiw/miniconda3/envs/Mamba/
Python     3.13
PyTorch    2.6.0+cu124
CUDA       12.4
cuDNN      9.2.2
GPU        2 × NVIDIA RTX A6000 (49 GB each)
```

---

## References

| Model | Citation |
|---|---|
| BIT_CD | Chen H. et al., "Remote Sensing Image Change Detection with Transformers", *IEEE TGRS*, 2021. |
| ChangeFormer | Bandara W.G.C. & Patel V.M., "A Transformer-Based Siamese Network for Change Detection", *IGARSS*, 2022. |
| STANet | Chen H. et al., "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection", *Remote Sensing*, 2020. |
| Change3D | Zhu D. et al., "Change3D: Revisiting Change Detection and Captioning from A Video Modeling Perspective", *CVPR*, 2025. |
| BiFA | Zhang et al., "BiFA: Remote Sensing Image Change Detection with Bitemporal Feature Alignment", *IEEE TGRS*, 2024. |
| CDMamba | Zhang et al., "CDMamba: Incorporating Local Clues into Mamba for Remote Sensing Image Binary Change Detection", *IEEE TGRS*, 2025. |
| RSM-CD | Chen K. et al., "RS-Mamba for Large Remote Sensing Image Dense Prediction", *arXiv*, 2024. |
| SChanger | Zhou Z. et al., "SChanger: Change Detection from a Semantic Change and Spatial Consistency Perspective", *JSTARS*, 2025. |
| IFNet/DSIFN | Zhang C. et al., "A Deeply Supervised Image Fusion Network for Change Detection in High Resolution Bi-Temporal Remote Sensing Images", *ISPRS J. Photogramm.*, 2020. |
| SNUNet-CD | Fang S. et al., "SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images", *IEEE GRSL*, 2021. |
