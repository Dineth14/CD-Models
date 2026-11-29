# WHU-CD-256 (Dataverse archive split)

- Source: https://dataverse.harvard.edu/api/access/datafile/14008294 (zip, 1,909,873,648 bytes)
- SHA256: 318636d1b3c41db06dd8338cee4aa137dcce0bdee26684d0f6e44b8b4d30e72e
- Content: 7434 patches 256x256 (A, B, label) + list files. Split from the archive's own lists: 5947 train / 743 val / 744 test.
- NOT the orbit_v1 6096/762/762 split (7620 patches); results are not comparable with orbit_v1 WHU numbers.
- Staged host-locally (hard links) at /var/tmp/hsi/datasets/whu256 by scripts/datasets/prepare_whu_cd256.py; env var CDBENCH_DATA_WHU_CD256.
- Verification: results/reports/whu_cd256_verification.json (counts, no overlap, union = archive, all 256x256, labels {0,255});
  `cdbench datasets audit --dataset whu_cd256` -> PASS.
- Not done: patch coordinates / source provenance (not in the archive), so spatial leakage between splits is unchecked.
