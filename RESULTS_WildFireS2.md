# Change Detection Results on WildFire-S2

All models trained on the WildFire-S2 Wildfire subset (144 train / 31 val / 30 test).
Input images resized to 256×256, ImageNet normalization.

## Test Set Metrics

| Rank | Model | F1 ↑ | IoU ↑ | Precision | Recall | Accuracy |
|------|-------|-------|-------|-----------|--------|----------|
| 1 | **mamba-cd** | **0.8645** | **0.7613** | 0.8250 | 0.9080 | 0.8126 |
| 2 | IFNet | 0.8070 | 0.6765 | 0.6837 | 0.9847 | 0.6899 |
| 3 | RSM-CD | 0.8032 | 0.6711 | 0.7840 | 0.8233 | 0.7342 |
| 4 | Change3D | 0.7953 | 0.6601 | 0.6939 | 0.9314 | 0.6842 |
| 5 | SNUNet | 0.7937 | 0.6580 | 0.6587 | 0.9983 | 0.6583 |
| 6 | ChangeFormer | 0.7892 | 0.6518 | 0.7516 | 0.8307 | 0.7077 |
| 7 | SChanger | 0.7823 | 0.6424 | 0.7597 | 0.8063 | 0.7044 |
| 8 | BIT_CD | 0.7810 | 0.6406 | 0.7506 | 0.8139 | 0.6993 |
| 9 | BiFA | 0.7538 | 0.6049 | 0.8059 | 0.7081 | 0.6954 |
| 10 | CDMamba | 0.6254 | 0.4549 | 0.7689 | 0.5270 | 0.5842 |
| 11 | STANet | 0.5972 | 0.4257 | 0.9236 | 0.4413 | 0.6080 |

## Best Validation F1 (from training)

| Model | Best Val F1 | Epoch/Iter |
|-------|------------|------------|
| mamba-cd | 0.9492 | iter 3600 |
| Change3D | 0.9457 | 119/200 |
| ChangeFormer | 0.9167 | 30/200 |
| BIT_CD | 0.9120 | 199/200 |
| BiFA | 0.9069 | 61/200 |
| CDMamba | 0.8841 | 45/200 |
| RSM-CD | 0.8696 | 38/200 |
| SChanger | 0.8538 | 146/200 |
| IFNet | 0.8524 | 17/200 |
| SNUNet | 0.7607 | 43/200 |
| STANet | 0.7087 | 153/200 |

## Notes

- **mamba-cd** uses a VMamba-Tiny backbone with adaptive receptive field (256), trained for 3600 iterations with batch size 8. Test threshold optimised at 0.40.
- **STANet** uses a BCL contrastive loss with PAM self-attention. The high precision / low recall pattern suggests the threshold could be tuned.
- **SNUNet** and **IFNet** show very high recall (>0.98) indicating they tend to over-predict change.
- **CDMamba** val F1 was high (0.8841) but test F1 dropped to 0.6254, suggesting potential overfitting.
- Checkpoints stored in `checkpoints/{ModelName}_WildFireS2/best_ckpt.pth`.
- mamba-cd best checkpoint: `mamba-cd/outputs/wildfire_vmamba_tiny_arf256/run_20260601_111638/checkpoints/best_iter_003600_F1_0.9492.pth`
