# WHU-CD test results (762 test images, pooled; each model at its stored/recorded threshold)

| Rank | Model | Source | Val F1 | Thr | F1 | IoU | Precision | Recall | OA | BF1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ORBIT-Mamba (seed 123) | orbit_final | - | 0.45 | 0.9587 | 0.9206 | 0.9600 | 0.9573 | 0.9960 | 0.8424 |
| 2 | ORBIT-Mamba (seed 3407) | orbit_final | - | 0.6 | 0.9577 | 0.9188 | 0.9621 | 0.9533 | 0.9959 | 0.8363 |
| 3 | ORBIT-Mamba (seed 42) | orbit_final | - | 0.4 | 0.9576 | 0.9187 | 0.9595 | 0.9557 | 0.9959 | 0.8435 |
| 4 | changemamba_tiny | current | 0.9362 | 0.475 | 0.9359 | 0.8795 | 0.9462 | 0.9258 | 0.9939 | 0.7376 |
| 5 | peftcd_sam2_adapter | current | 0.9223 | 0.366 | 0.9338 | 0.8758 | 0.9460 | 0.9218 | 0.9937 | 0.7628 |
| 6 | cgnet | legacy | 0.9197 | 0.55 | 0.9329 | 0.8742 | 0.9359 | 0.9299 | 0.9935 | 0.7696 |
| 7 | sam_mamba_hiera_base | current | 0.8893 | 0.411 | 0.9032 | 0.8235 | 0.9154 | 0.8913 | 0.9908 | 0.6249 |
| 8 | egafnet | current | 0.9078 | 0.933 | 0.8975 | 0.8140 | 0.8820 | 0.9135 | 0.9899 | 0.6733 |
| 9 | bit_cd | legacy | 0.8958 | 0.5 | 0.8939 | 0.8082 | 0.9036 | 0.8845 | 0.9899 | 0.6190 |
| 10 | rsm_cd | current | 0.8746 | 0.072 | 0.8779 | 0.7824 | 0.8944 | 0.8621 | 0.9884 | 0.5867 |
| 11 | bifa | legacy | 0.8597 | 0.5 | 0.8757 | 0.7789 | 0.9163 | 0.8386 | 0.9885 | 0.5932 |
| 12 | egpnet | current | 0.8656 | 0.642 | 0.8603 | 0.7549 | 0.8595 | 0.8611 | 0.9865 | 0.6152 |
| 13 | cdmamba | current | 0.8594 | 0.632 | 0.8412 | 0.7259 | 0.8661 | 0.8177 | 0.9851 | 0.4739 |
| 14 | fc_ef | legacy | 0.8316 | 0.5 | 0.8383 | 0.7217 | 0.8729 | 0.8064 | 0.9850 | 0.5069 |
| 15 | siam_nestedunet | current | 0.8557 | 0.818 | 0.8354 | 0.7173 | 0.8334 | 0.8374 | 0.9841 | 0.5079 |
| 16 | changeformer | current | 0.8013 | 0.499 | 0.8169 | 0.6905 | 0.8405 | 0.7946 | 0.9828 | 0.3626 |
| 17 | dsamnet | current | 0.8171 | 0.5 | 0.8133 | 0.6853 | 0.7130 | 0.9464 | 0.9791 | 0.2631 |
| 18 | fc_siam_conc | current | 0.8043 | 0.774 | 0.8124 | 0.6841 | 0.8260 | 0.7993 | 0.9822 | 0.4000 |
| 19 | fc_siam_diff | current | 0.7446 | 0.975 | 0.7714 | 0.6279 | 0.7926 | 0.7513 | 0.9785 | 0.3152 |
| 20 | egenet | current | 0.7423 | 0.87 | 0.7566 | 0.6085 | 0.8055 | 0.7133 | 0.9779 | 0.2337 |
| 21 | ifnet | legacy | 0.7738 | 0.3 | 0.1214 | 0.0646 | 0.0647 | 0.9763 | 0.3186 | 0.0020 |

Notes
- ORBIT-Mamba rows are recomputed here from the saved final masks with the same metric code as the baselines. ORBIT's own run files report BF1 ~0.93 under its own BF1 definition; the BF1 column above is the benchmark's (cdbench pooled Euclidean 2-px) and is the one comparable across models.
- `ifnet` (legacy checkpoint) does NOT reproduce here (F1 0.1214 against a recorded validation F1 of 0.7738): treat that row as an unverified wrapper/threshold mismatch, not as the model's accuracy.
- Source `current` = cdbench run (threshold selected on validation); `legacy` = old CD-Models checkpoint at its recorded threshold (0.5 unless shown). `changeformer` is the cdbench run, not the legacy warm start.
- cd_lamba, peftcd_sam2_lora (still training) and edgerefnet have no completed WHU test result yet and are not listed.
