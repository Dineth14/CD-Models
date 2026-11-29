# Per-example F1 / BF1 of the illustrated examples (figure-selection table; NOT dataset-level results)

## DSIFN-CD (split: test; ORBIT seed 42; baselines at their stored thresholds)

| Example | image | GT change % | CD-Lamba F1/BF1 | RSM-CD F1/BF1 | SAM-Mamba F1/BF1 | PEFT-CD (LoRA) F1/BF1 | Change3D F1/BF1 | ORBIT-Mamba F1/BF1 |
|---|---|---|---|---|---|---|---|---|
| A | 19 | 44.3 | 0.937 / 0.377 | 0.903 / 0.395 | 0.845 / 0.470 | 0.845 / 0.180 | 0.867 / 0.378 | 0.968 / 0.661 |
| B | 34 | 17.3 | 0.720 / 0.326 | 0.687 / 0.209 | 0.861 / 0.361 | 0.739 / 0.194 | 0.866 / 0.321 | 0.903 / 0.446 |

## SYSU-CD (split: test; ORBIT seed 123; baselines at their stored thresholds)

| Example | image | GT change % | PEFT-CD (LoRA) F1/BF1 | EGAFNet F1/BF1 | SAM-Mamba F1/BF1 | CD-Lamba F1/BF1 | EGPNet F1/BF1 | ORBIT-Mamba F1/BF1 |
|---|---|---|---|---|---|---|---|---|
| A | 02302 | 2.7 | 0.405 / 0.043 | 0.624 / 0.090 | 0.704 / 0.184 | 0.517 / 0.122 | 0.392 / 0.038 | 0.957 / 0.801 |
| B | 02523 | 6.4 | 0.959 / 0.477 | 0.948 / 0.363 | 0.936 / 0.305 | 0.924 / 0.456 | 0.908 / 0.214 | 0.987 / 0.928 |

## WHU-CD (split: test; ORBIT seed 123; baselines at their stored thresholds)

| Example | image | GT change % | ChangeMamba (Tiny) F1/BF1 | PEFT-CD (Adapter) F1/BF1 | CGNet F1/BF1 | EGAFNet F1/BF1 | BIT F1/BF1 | ORBIT-Mamba F1/BF1 |
|---|---|---|---|---|---|---|---|---|
| A | whu_test_34 | 3.5 | 0.794 / 0.409 | 0.397 / 0.196 | 0.424 / 0.553 | 0.888 / 0.393 | 0.670 / 0.412 | 0.967 / 0.997 |
| B | whu_test_332 | 10.7 | 0.670 / 0.405 | 0.757 / 0.352 | 0.667 / 0.275 | 0.377 / 0.331 | 0.518 / 0.201 | 0.967 / 0.746 |

## LEVIR-CD+ (split: val; ORBIT seed 42; baselines at their stored thresholds)

| Example | image | GT change % | SAM-Mamba F1/BF1 | PEFT-CD (LoRA) F1/BF1 | CD-Lamba F1/BF1 | EdgeRefNet F1/BF1 | RSM-CD F1/BF1 | ORBIT-Mamba F1/BF1 |
|---|---|---|---|---|---|---|---|---|
| A | train_947_y0256_x0256 | 5.4 | 0.085 / 0.000 | 0.629 / 0.442 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.927 / 0.738 |
| B | train_651_y0256_x0768 | 4.3 | 0.000 / 0.000 | 0.945 / 0.861 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.951 / 0.948 |
