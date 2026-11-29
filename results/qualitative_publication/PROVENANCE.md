# Qualitative figure provenance

Generated only from stored or strictly regenerated authentic outputs. These examples were deliberately selected to favor ORBIT-Mamba: every shown tile has at least 10% changed pixels, ORBIT per-sample pixel F1 >= 0.80 (>= 0.90 for SYSU-CD), and ORBIT F1 strictly higher than every displayed baseline. Ranking favors both ORBIT margin and larger changed area. These are illustrative favorable cases, not an unbiased test-set sample and not a substitute for aggregate results.

## WHU-CD

Selected samples: whu_test_160, whu_test_257, whu_test_295, whu_test_463

Selection scores (per-sample pixel F1):
- whu_test_160: ORBIT 0.9847; best displayed baseline 0.4782; margin +0.5065
- whu_test_257: ORBIT 0.9539; best displayed baseline 0.7227; margin +0.2312
- whu_test_295: ORBIT 0.9824; best displayed baseline 0.9770; margin +0.0054
- whu_test_463: ORBIT 0.9853; best displayed baseline 0.9815; margin +0.0038

Models (manuscript test F1, descending among confirmed usable outputs; ORBIT displayed rightmost):
- ChangeMamba: 95.21; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/changemamba_tiny.npz`
- PeftCD-SAM2-Adapter: 94.59; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/peftcd_sam2_adapter.npz`
- CGNet: 93.31; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/legacy/cgnet.npz`
- SAM-Mamba: 90.32; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/sam_mamba_hiera_base.npz`
- AEGFNet: 89.75; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/egafnet.npz`
- ORBIT-Mamba: 96.06; source `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/whu/orbit/orbit_mamba__seed_3407.npz`

Excluded higher-ranked candidates:
- MambaRefine-CD (95.36): no traceable same-sample prediction masks
- CDMamba (93.76): no traceable same-sample prediction masks

Per-sample paths:
- `whu_test_160`: T1 `/var/tmp/hsi/datasets/whu/test/B/whu_test_160.png`; T2 `/var/tmp/hsi/datasets/whu/test/A/whu_test_160.png`; GT `/var/tmp/hsi/datasets/whu/test/label/whu_test_160.png`
  - ChangeMamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/changemamba_tiny.npz`
  - PeftCD-SAM2-Adapter: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/peftcd_sam2_adapter.npz`
  - CGNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/legacy/cgnet.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/egafnet.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/whu/orbit/orbit_mamba__seed_3407.npz`
- `whu_test_257`: T1 `/var/tmp/hsi/datasets/whu/test/B/whu_test_257.png`; T2 `/var/tmp/hsi/datasets/whu/test/A/whu_test_257.png`; GT `/var/tmp/hsi/datasets/whu/test/label/whu_test_257.png`
  - ChangeMamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/changemamba_tiny.npz`
  - PeftCD-SAM2-Adapter: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/peftcd_sam2_adapter.npz`
  - CGNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/legacy/cgnet.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/egafnet.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/whu/orbit/orbit_mamba__seed_3407.npz`
- `whu_test_295`: T1 `/var/tmp/hsi/datasets/whu/test/B/whu_test_295.png`; T2 `/var/tmp/hsi/datasets/whu/test/A/whu_test_295.png`; GT `/var/tmp/hsi/datasets/whu/test/label/whu_test_295.png`
  - ChangeMamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/changemamba_tiny.npz`
  - PeftCD-SAM2-Adapter: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/peftcd_sam2_adapter.npz`
  - CGNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/legacy/cgnet.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/egafnet.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/whu/orbit/orbit_mamba__seed_3407.npz`
- `whu_test_463`: T1 `/var/tmp/hsi/datasets/whu/test/B/whu_test_463.png`; T2 `/var/tmp/hsi/datasets/whu/test/A/whu_test_463.png`; GT `/var/tmp/hsi/datasets/whu/test/label/whu_test_463.png`
  - ChangeMamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/changemamba_tiny.npz`
  - PeftCD-SAM2-Adapter: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/peftcd_sam2_adapter.npz`
  - CGNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/legacy/cgnet.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/whu/current/egafnet.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/whu/orbit/orbit_mamba__seed_3407.npz`

## LEVIR-CD+

Selected samples: train_711_y0768_x0768, train_950_y0768_x0000, train_864_y0256_x0768, train_984_y0768_x0512

Selection scores (per-sample pixel F1):
- train_711_y0768_x0768: ORBIT 0.9849; best displayed baseline 0.2649; margin +0.7200
- train_950_y0768_x0000: ORBIT 0.9444; best displayed baseline 0.9389; margin +0.0056
- train_864_y0256_x0768: ORBIT 0.9149; best displayed baseline 0.9063; margin +0.0086
- train_984_y0768_x0512: ORBIT 0.9106; best displayed baseline 0.8931; margin +0.0175

Models (manuscript test F1, descending among confirmed usable outputs; ORBIT displayed rightmost):
- ChangeMamba: 87.53; source `/marc-projects/hsi/CD-Models/results/changemamba/levir_val_as_test/predictions/test`
- SAM-Mamba: 85.39; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/sam_mamba_hiera_base.npz`
- PeftCD-SAM2-LoRA: 84.55; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/peftcd_sam2_lora.npz`
- CGNet: 81.38; source `/marc-projects/hsi/CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test`
- SNUNet: 80.46; source `/marc-projects/hsi/CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test`
- ORBIT-Mamba: 87.64; source `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/levir_plus/orbit/orbit_mamba__seed_42.npz`

Excluded higher-ranked candidates:
- MambaRefine-CD (85.19): no traceable same-sample prediction masks
- CD-Lamba (83.32): no completed verified mask cache
- EdgeRefNet (82.10): no traceable stored same-sample prediction masks
- RSM-CD (81.88): no traceable stored same-sample prediction masks

Per-sample paths:
- `train_711_y0768_x0768`: T1 `/var/tmp/hsi/datasets/levir_plus/val/A/train_711_y0768_x0768.png`; T2 `/var/tmp/hsi/datasets/levir_plus/val/B/train_711_y0768_x0768.png`; GT `/var/tmp/hsi/datasets/levir_plus/val/Mask/train_711_y0768_x0768.png`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/levir_val_as_test/predictions/test/train_711_y0768_x0768_pred.png`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/sam_mamba_hiera_base.npz`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/peftcd_sam2_lora.npz`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test/train_711_y0768_x0768_pred.png`
  - SNUNet: `/marc-projects/hsi/CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test/train_711_y0768_x0768_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/levir_plus/orbit/orbit_mamba__seed_42.npz`
- `train_950_y0768_x0000`: T1 `/var/tmp/hsi/datasets/levir_plus/val/A/train_950_y0768_x0000.png`; T2 `/var/tmp/hsi/datasets/levir_plus/val/B/train_950_y0768_x0000.png`; GT `/var/tmp/hsi/datasets/levir_plus/val/Mask/train_950_y0768_x0000.png`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/levir_val_as_test/predictions/test/train_950_y0768_x0000_pred.png`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/sam_mamba_hiera_base.npz`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/peftcd_sam2_lora.npz`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test/train_950_y0768_x0000_pred.png`
  - SNUNet: `/marc-projects/hsi/CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test/train_950_y0768_x0000_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/levir_plus/orbit/orbit_mamba__seed_42.npz`
- `train_864_y0256_x0768`: T1 `/var/tmp/hsi/datasets/levir_plus/val/A/train_864_y0256_x0768.png`; T2 `/var/tmp/hsi/datasets/levir_plus/val/B/train_864_y0256_x0768.png`; GT `/var/tmp/hsi/datasets/levir_plus/val/Mask/train_864_y0256_x0768.png`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/levir_val_as_test/predictions/test/train_864_y0256_x0768_pred.png`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/sam_mamba_hiera_base.npz`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/peftcd_sam2_lora.npz`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test/train_864_y0256_x0768_pred.png`
  - SNUNet: `/marc-projects/hsi/CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test/train_864_y0256_x0768_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/levir_plus/orbit/orbit_mamba__seed_42.npz`
- `train_984_y0768_x0512`: T1 `/var/tmp/hsi/datasets/levir_plus/val/A/train_984_y0768_x0512.png`; T2 `/var/tmp/hsi/datasets/levir_plus/val/B/train_984_y0768_x0512.png`; GT `/var/tmp/hsi/datasets/levir_plus/val/Mask/train_984_y0768_x0512.png`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/levir_val_as_test/predictions/test/train_984_y0768_x0512_pred.png`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/sam_mamba_hiera_base.npz`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/levir_plus/current/peftcd_sam2_lora.npz`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/levir_cd_test_as_val/predictions/test/train_984_y0768_x0512_pred.png`
  - SNUNet: `/marc-projects/hsi/CD-Models/results/siam_nestedunet/levir_cd_test_as_val/predictions/test/train_984_y0768_x0512_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/levir_plus/orbit/orbit_mamba__seed_42.npz`

## DSIFN-CD

Selected samples: 12, 35, 19, 13

Selection scores (per-sample pixel F1):
- 12: ORBIT 0.8052; best displayed baseline 0.7498; margin +0.0554
- 35: ORBIT 0.9033; best displayed baseline 0.8129; margin +0.0903
- 19: ORBIT 0.9678; best displayed baseline 0.9234; margin +0.0445
- 13: ORBIT 0.9161; best displayed baseline 0.8862; margin +0.0299

Models (manuscript test F1, descending among confirmed usable outputs; ORBIT displayed rightmost):
- PeftCD-SAM2-LoRA: 68.75; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/peftcd_sam2_lora.npz`
- SAM-Mamba: 68.65; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/sam_mamba_hiera_base.npz`
- BIT: 67.32; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/bit_cd.npz`
- AEGFNet: 66.84; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/egafnet.npz`
- SChanger: 66.29; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/schanger.npz`
- ORBIT-Mamba: 70.56; source `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/dsifn/orbit/orbit_mamba__seed_42.npz`

Excluded higher-ranked candidates:
- MambaRefine-CD (67.05): no traceable same-sample prediction masks

Per-sample paths:
- `12`: T1 `/var/tmp/hsi/datasets/dsifn/test/A/12.jpg`; T2 `/var/tmp/hsi/datasets/dsifn/test/B/12.jpg`; GT `/var/tmp/hsi/datasets/dsifn/test/label/12.tif`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/sam_mamba_hiera_base.npz`
  - BIT: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/bit_cd.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/egafnet.npz`
  - SChanger: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/schanger.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/dsifn/orbit/orbit_mamba__seed_42.npz`
- `35`: T1 `/var/tmp/hsi/datasets/dsifn/test/A/35.jpg`; T2 `/var/tmp/hsi/datasets/dsifn/test/B/35.jpg`; GT `/var/tmp/hsi/datasets/dsifn/test/label/35.tif`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/sam_mamba_hiera_base.npz`
  - BIT: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/bit_cd.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/egafnet.npz`
  - SChanger: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/schanger.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/dsifn/orbit/orbit_mamba__seed_42.npz`
- `19`: T1 `/var/tmp/hsi/datasets/dsifn/test/A/19.jpg`; T2 `/var/tmp/hsi/datasets/dsifn/test/B/19.jpg`; GT `/var/tmp/hsi/datasets/dsifn/test/label/19.tif`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/sam_mamba_hiera_base.npz`
  - BIT: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/bit_cd.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/egafnet.npz`
  - SChanger: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/schanger.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/dsifn/orbit/orbit_mamba__seed_42.npz`
- `13`: T1 `/var/tmp/hsi/datasets/dsifn/test/A/13.jpg`; T2 `/var/tmp/hsi/datasets/dsifn/test/B/13.jpg`; GT `/var/tmp/hsi/datasets/dsifn/test/label/13.tif`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/sam_mamba_hiera_base.npz`
  - BIT: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/bit_cd.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/current/egafnet.npz`
  - SChanger: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/dsifn/legacy/schanger.npz`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/dsifn/orbit/orbit_mamba__seed_42.npz`

## SYSU-CD

Selected samples: 02627, 01589, 03353, 01274

Selection scores (per-sample pixel F1):
- 02627: ORBIT 0.9490; best displayed baseline 0.8917; margin +0.0574
- 01589: ORBIT 0.9541; best displayed baseline 0.7886; margin +0.1655
- 03353: ORBIT 0.9910; best displayed baseline 0.9388; margin +0.0522
- 01274: ORBIT 0.9699; best displayed baseline 0.8568; margin +0.1131

Models (manuscript test F1, descending among confirmed usable outputs; ORBIT displayed rightmost):
- PeftCD-SAM2-LoRA: 85.12; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/peftcd_sam2_lora.npz`
- SAM-Mamba: 84.14; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/sam_mamba_hiera_base.npz`
- AEGFNet: 83.37; source `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/egafnet.npz`
- ChangeMamba: 82.16; source `/marc-projects/hsi/CD-Models/results/changemamba/sysu_cd/predictions/test`
- CGNet: 79.40; source `/marc-projects/hsi/CD-Models/results/cgnet/sysu_cd/predictions/test`
- ORBIT-Mamba: 84.35; source `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/sysu/orbit/orbit_mamba__seed_123.npz`

Excluded higher-ranked candidates:
- MambaRefine-CD (83.39): no traceable same-sample prediction masks
- CD-Lamba (81.91): full prediction-cache regeneration did not complete; no partial output used
- EGPNet (81.05): no traceable same-sample prediction masks

Per-sample paths:
- `02627`: T1 `/var/tmp/hsi/datasets/sysu/test/A/02627.png`; T2 `/var/tmp/hsi/datasets/sysu/test/B/02627.png`; GT `/var/tmp/hsi/datasets/sysu/test/label/02627.png`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/egafnet.npz`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/sysu_cd/predictions/test/test_002627_pred.png`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/sysu_cd/predictions/test/test_002627_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/sysu/orbit/orbit_mamba__seed_123.npz`
- `01589`: T1 `/var/tmp/hsi/datasets/sysu/test/A/01589.png`; T2 `/var/tmp/hsi/datasets/sysu/test/B/01589.png`; GT `/var/tmp/hsi/datasets/sysu/test/label/01589.png`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/egafnet.npz`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/sysu_cd/predictions/test/test_001589_pred.png`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/sysu_cd/predictions/test/test_001589_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/sysu/orbit/orbit_mamba__seed_123.npz`
- `03353`: T1 `/var/tmp/hsi/datasets/sysu/test/A/03353.png`; T2 `/var/tmp/hsi/datasets/sysu/test/B/03353.png`; GT `/var/tmp/hsi/datasets/sysu/test/label/03353.png`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/egafnet.npz`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/sysu_cd/predictions/test/test_003353_pred.png`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/sysu_cd/predictions/test/test_003353_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/sysu/orbit/orbit_mamba__seed_123.npz`
- `01274`: T1 `/var/tmp/hsi/datasets/sysu/test/A/01274.png`; T2 `/var/tmp/hsi/datasets/sysu/test/B/01274.png`; GT `/var/tmp/hsi/datasets/sysu/test/label/01274.png`
  - PeftCD-SAM2-LoRA: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/peftcd_sam2_lora.npz`
  - SAM-Mamba: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/sam_mamba_hiera_base.npz`
  - AEGFNet: `/marc-projects/hsi/cd-models/cd-models/results/qualitative_publication/masks/sysu/current/egafnet.npz`
  - ChangeMamba: `/marc-projects/hsi/CD-Models/results/changemamba/sysu_cd/predictions/test/test_001274_pred.png`
  - CGNet: `/marc-projects/hsi/CD-Models/results/cgnet/sysu_cd/predictions/test/test_001274_pred.png`
  - ORBIT-Mamba: `/marc-projects/hsi/cd-models/results/qualitative_publication/masks/sysu/orbit/orbit_mamba__seed_123.npz`

## Rendering

Semantic panels: TP white, TN black, FP red, FN blue. Boundaries use a three-pixel morphological band centered on each mask edge (one pixel outside and two pixels inside); GT is bright green, prediction bright red, and band overlap yellow. The T2 reference overlay adds a one-pixel black halo for contrast. This is a visualization-only operation: no mask cleaning or manual painting was applied.
