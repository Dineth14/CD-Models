# Checkpoint inventory

Generated 2026-11-07 06:55 by `scripts/artifacts/inventory_checkpoints.py` (read-only; checkpoint contents inspected with `weights_only=True`).
Data: `results/reports/all_checkpoint_inventory.csv` / `.json` (490 files, 86.8 GB). Datasets are never included. Values inferred from paths are marked `model_id_inferred`.

## Counts

| Origin | Files | GB |
|---|---:|---:|
| current | 32 | 8.7 |
| historical | 437 | 70.9 |
| pretrained_initialisation | 21 | 7.2 |

| Role | Files |
|---|---:|
| best | 114 |
| best_so_far_snapshot | 92 |
| intermediate_epoch | 164 |
| latest_resume | 86 |
| pretrained_init | 21 |
| unclassified | 13 |

| Restricted load | Files |
|---|---:|
| RESTRICTED_LOAD_FAILED | 250 |
| RESTRICTED_OK | 240 |

Exact duplicates (same SHA256 as another file): **4**; actively written or very recent (<15 min): **6**; hash missing: 376.

## Current benchmark checkpoints (`cd-models/experiments`)

| Model | Dataset | Run | Role | Run status | Best epoch | Val F1 | Thr | Precision | MB |
|---|---|---|---|---|---:|---:|---:|---|---:|
| None | None | run_20261106_001046 | best | failed | None | 0.792 | 0.318 | fp16 | 890 |
| None | None | run_20261106_001046 | latest_resume | failed | None |  | 0.318 | fp16 | 971 |
| cd_lamba | dsifn | run_20261103_112111 | best | interrupted | None | 0.9258 | 0.76 | off | 116 |
| cd_lamba | dsifn | run_20261103_112111 | latest_resume | interrupted | None |  | 0.76 | off | 279 |
| cd_lamba | levir_plus | run_20261104_154406 | best | interrupted | None | 0.0784 | 0.051 | off | 116 |
| cd_lamba | levir_plus | run_20261104_154406 | latest_resume | interrupted | None |  | 0.062 | off | 279 |
| cd_lamba | sysu | run_20261105_033245 | best | training | None | 0.8065 | 0.173 | off | 116 |
| cd_lamba | sysu | run_20261105_033245 | latest_resume | training | None |  | 0.133 | off | 279 |
| cdmamba | dsifn | run_20261104_083153 | best | completed | 74 | 0.9059 | 0.34 | auto | 48 |
| cdmamba | dsifn | run_20261105_014253 | best | completed | 105 | 0.9071 | 0.393 | auto | 48 |
| cdmamba | levir_plus | run_20261104_085619 | best | training | None | 0.7374 | 0.332 | auto | 48 |
| cdmamba | levir_plus | run_20261104_085619 | latest_resume | training | None |  | 0.151 | auto | 60 |
| cdmamba | sysu | run_20261104_083347 | best | completed | 13 | 0.7318 | 0.195 | auto | 48 |
| edgerefnet | dsifn | run_20261103_161749 | best | completed | 158 | 0.8207 | 0.064 | auto | 186 |
| edgerefnet | levir_plus | run_20261029_183429 | best | early_stopped | 109 | 0.821 | 0.417 | auto | 186 |
| edgerefnet | levir_plus | run_20261029_183429 | latest_resume | early_stopped | 109 |  | 0.273 | auto | 221 |
| edgerefnet | sysu | run_20261104_160445 | best | completed | 55 | 0.7369 | 0.39 | auto | 186 |
| egafnet | dsifn | run_20261103_072523 | best | completed | 146 | 0.9351 | 0.89 | off | 38 |
| egafnet | levir_plus | run_20261104_080357 | best | completed | 13 | 0.8038 | 0.507 | off | 38 |
| egafnet | sysu | run_20261103_151355 | best | completed | 87 | 0.8132 | 0.072 | off | 38 |
| egenet | dsifn | run_20261103_184658 | best | completed | 72 | 0.8139 | 0.002 | auto | 83 |
| egenet | levir_plus | run_20261103_071303 | best | early_stopped | 63 | 0.7972 | 0.354 | auto | 83 |
| egenet | levir_plus | run_20261103_071303 | latest_resume | early_stopped | 63 |  | 0.305 | auto | 118 |
| egenet | sysu | run_20261104_080729 | best | completed | 40 | 0.7301 | 0.514 | auto | 83 |
| egpnet | levir_plus | run_20261102_185606 | best | completed | 92 | 0.7992 | 0.427 | auto | 179 |
| peftcd_sam2_lora | dsifn | run_20261105_094951 | best | training | None | 0.9515 | 0.029 | fp16 | 890 |
| peftcd_sam2_lora | dsifn | run_20261105_094951 | latest_resume | training | None |  | 0.007 | fp16 | 971 |
| sam_mamba_hiera_base | dsifn | run_20261029_033138 | best | completed | 134 | 0.9556 | 0.431 | off | 357 |
| sam_mamba_hiera_base | levir_plus | run_20261029_145352 | best | early_stopped | 30 | 0.8539 | 0.406 | off | 357 |
| sam_mamba_hiera_base | levir_plus | run_20261029_145352 | latest_resume | early_stopped | 30 |  | 0.329 | off | 513 |
| sam_mamba_hiera_base | sysu | run_20261103_063018 | best | early_stopped | 24 | 0.8127 | 0.19 | off | 357 |
| sam_mamba_hiera_base | sysu | run_20261103_063018 | latest_resume | early_stopped | 24 |  | 0.334 | off | 513 |

## Historical checkpoints by inferred model

| Model (inferred) | Files | GB | Dataset tags |
|---|---:|---:|---|
| (unmatched) | 29 | 20.9 | None, dsifn, levir, levirplus, sysu, whu |
| bifa | 18 | 1.1 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfires2 |
| bit_cd | 15 | 1.0 | dsifn_cd, levir, levir_cd_test_as_val, levir_val_as_test, sysu_cd, whu_cd, wildfire, wildfire_s2 |
| cdmamba | 2 | 0.1 | dsifn_cd |
| cgnet | 8 | 3.4 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd |
| change3d | 4 | 0.1 | dsifn_cd, wildfires2 |
| changeformer | 12 | 4.0 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfire, wildfire_s2 |
| changemamba | 8 | 5.2 | dsifn_cd, levir_val_as_test, sysu_cd, whu_cd |
| changemamba_small | 14 | 9.1 | dsifn_cd, levir_val_as_test, sysu_cd, whu_cd |
| dsamnet | 8 | 1.6 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd |
| dsifn | 2 | 1.2 | dsifn |
| egpnet | 2 | 1.0 | sysu_cd |
| egrcnn | 92 | 5.8 | None |
| fc_ef | 10 | 0.2 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfire_s2 |
| fc_siam_conc | 10 | 0.2 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfire_s2 |
| fc_siam_diff | 10 | 0.2 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfire_s2 |
| hanet | 4 | 0.1 | dsifn_cd, levir_cd_test_as_val |
| ifnet | 10 | 6.1 | dsifn_cd, levir_cd_test_as_val, sysu_cd, whu_cd, wildfire_s2 |
| rsm_cd | 1 | 0.2 | dsifn_cd |
| schanger | 4 | 0.1 | dsifn_cd, levir_cd_test_as_val |
| siam_nestedunet | 148 | 7.5 | None, dsifn_cd, levir_cd_test_as_val |
| stanet | 24 | 1.8 | dsifn_cd, levir_cd_test_as_val, sysu_cd, wildfires2 |
| tinycd | 2 | 0.0 | dsifn_cd |

## Pretrained initialisation files (not trained CD models)

* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/CLCD.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/DSIFN.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/LEVIR+.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/LEVIR.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/SYSU.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/BiFA/experiments/pretrain/WHU.pth` (63 MB)
* `/marc-projects/hsi/CD-Models/model_repos/ChangeMamba/pretrained_weight/vssmbase_dp06_ckpt_epoch_241.pth` (354 MB)
* `/marc-projects/hsi/CD-Models/model_repos/ChangeMamba/pretrained_weight/vssmsmall_dp03_ckpt_epoch_238.pth` (201 MB)
* `/marc-projects/hsi/CD-Models/model_repos/ChangeMamba/pretrained_weight/vssmtiny_dp01_ckpt_epoch_292.pth` (123 MB)
* `/marc-projects/hsi/VIT3-CD-old-20261101/experiments/convex_hvit3_changeformer_benchmark_20261002/pretrained/h_vittt_t_mesa_ema_state_dict.pth` (120 MB)
* `/marc-projects/hsi/cd-models/pretrained/cache/cd_lamba/SeaFormer_L_cls_79.9.pth.tar` (226 MB)
* `/marc-projects/hsi/cd-models/pretrained/cache/m_cd/vssmsmall_dp03_ckpt_epoch_238.pth` (178 MB)
* `/marc-projects/hsi/cd-models/pretrained/cache/peftcd/sam2/sam2_hiera_large.pt` (898 MB)
* `/marc-projects/hsi/cd-models/pretrained/cache/resnet18-5c106cde.pth` (47 MB)
* `/marc-projects/hsi/cd-models/pretrained/cache/sam2_hiera_base_plus.pt` (323 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/H-ViTTT-B-mesa.pth` (1538 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/H-ViTTT-S-mesa.pth` (890 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/H-ViTTT-T-mesa.pth` (469 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/ViTTT-B.pth` (1081 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/ViTTT-S.pth` (286 MB)
* `/marc-projects/hsi/changet3_weights/pretrained/vit3/ViTTT-T.pth` (74 MB)
