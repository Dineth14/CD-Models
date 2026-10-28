# Historical results inventory

`results/historical/index.csv` indexes 79 legacy `results/<model>/<dataset>` directories. Status: TEST=45, VAL=13, LOG/OTHER=20, CKPT=1.

Values are copied verbatim from the legacy `metrics_test.json` and labelled **legacy metric protocol** (`mIoU` = mean of both classes) and **legacy BF1** (square window). They are *not* standardized results and are never merged into cdbench leaderboards (`comparable_with_standardized = no`).

Status meaning: TEST = `metrics_test.json` exists; VAL = only `metrics_val.json`; CKPT = a best checkpoint but no metrics; LOG/OTHER = logs or smoke artifacts only.

## Test results by dataset directory (legacy F1, changed class)

| model | dsifn_cd | levir_cd_test_as_val | levir_val_as_test | sysu_cd | whu_cd |
|---|---|---|---|---|---|
| bifa | 0.5876 | 0.7772 | - | - | - |
| bit_cd | 0.6732 | 0.7996 | - | 0.7618 | 0.8940 |
| cgnet | 0.6204 | 0.8138 | - | 0.7940 | 0.9331 |
| changeformer | 0.5964 | 0.7488 | - | 0.7635 | - |
| changemamba | 0.6435 | - | 0.8753 | 0.8216 | 0.9521 |
| dsamnet | 0.5467 | 0.7444 | - | - | 0.8905 |
| fc_ef | 0.6078 | 0.7319 | - | 0.7710 | 0.8385 |
| fc_siam_conc | 0.5479 | 0.7650 | - | 0.7778 | 0.7789 |
| fc_siam_diff | 0.5829 | 0.7196 | - | 0.7630 | 0.7135 |
| hanet | 0.5347 | 0.7841 | - | - | - |
| ifnet | 0.4579 | 0.7410 | - | 0.7145 | 0.8389 |
| schanger | 0.6629 | 0.8007 | - | - | - |
| siam_nestedunet | 0.5839 | 0.8046 | - | - | - |
| stanet | 0.5483 | 0.7544 | - | 0.7728 | - |

## Protocol caveats

* `levir_cd_test_as_val`: validation split == test split (documented in the dataset's own `split_protocol_report.json`). Checkpoint selection saw test data; numbers are literature-comparable only.
* `levir_val_as_test`: roles swapped (5568-sample evaluation); separate protocol.
* WHU/SYSU/DSIFN rows follow the dataset protocols in `docs/DATASETS.md`; WHU could not be re-inspected (permissions).
* Legacy `latest.pth` files exist beside `best_model.pth` in 100+ run dirs; they are historical and are never subject to the new retention rule.

## Non-model result trees (registered, not parsed)

`AEGFNet/`, `EGRCNN/`, `EGRCNN_native256/`, `bf1_diagnosis/`, `reports/`, `archive/pre_integration_results_*`, `results/qualitative_*`, `results/training_log.jsonl`, inventory markdowns. They remain in place and are listed per file in `migration_manifest.csv`.
