# Evaluation

* Validation runs after **every** epoch over the **entire** validation split; test runs **once**, automatically, after
  training completes (`best.pth` reloaded from disk, its stored threshold applied).
* Re-evaluate any time (never alters checkpoints): `cdbench test --run RUN_ID`, or
  `cdbench test --model M --dataset D --checkpoint PATH` (configuration is read from the checkpoint's embedded config).
* Outputs: `metrics/final_test.json` (P/R/F1/IoU/OA/BF1 + BF1 diagnostics + empty-mask counts + threshold + manifest hash),
  `confusion_matrix.json`, `per_image_test.csv`; optional `--save-predictions`.
* Metric definitions: `docs/METRICS.md`. Efficiency (params, GFLOPs, FPS, peak memory) shows `N/A` unless measured
  under the fixed profiling protocol (`cdbench benchmark`, `docs/INFERENCE_BENCHMARK_PROTOCOL.md`); nothing is estimated.
* Leaderboard: `cdbench leaderboard [--dataset D|--all] [--sort f1|iou|bf1|params|fps|memory]`. Tables are grouped by
  (dataset, dataset protocol, training protocol, BF1 protocol); repeated seeds -> mean +- std; single-seed rows are
  flagged as not statistically established; known-leakage protocols are labelled. Exports:
  `cdbench results export --format csv|latex`.
