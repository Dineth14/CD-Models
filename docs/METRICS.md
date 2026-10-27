# Metrics

One evaluator (`src/cdbench/metrics/`) is used for validation and test of **every** model. Third-party
metric code is never trusted for reported numbers.

Positive class = **changed** pixels.

| symbol | meaning |
|---|---|
| TP | predicted change, actual change |
| FP | predicted change, actual unchanged |
| FN | predicted unchanged, actual change |
| TN | predicted unchanged, actual unchanged |

```
Precision = TP / (TP + FP)          Recall = TP / (TP + FN)
F1        = 2TP / (2TP + FP + FN)   IoU    = TP / (TP + FP + FN)
OA        = (TP + TN) / (TP + TN + FP + FN)
```

* **Dataset-level accumulation.** TP/FP/FN/TN are summed over the whole split, then the ratios are taken. Batch or
  per-image values are never averaged into the headline numbers (tested: `test_f1_iou_identity_and_accumulation_not_batch_average`).
* **Changed-class F1, not macro-F1.** `F1 = 2·IoU/(1+IoU)` holds exactly for these global counts (tested).
* **Zero denominators** return `0.0` and the metric name is listed in the result's `undefined` field, so a
  degenerate case (e.g. a dataset with no changed pixel) is flagged instead of silently scored.
* Protocol id: `SEM_GLOBAL_CHANGED_CLASS_V1`.

## Decision threshold

Models output logits `[B,1,H,W]`; probability = sigmoid(logit). Two-channel softmax models are mapped with
`z_changed - z_unchanged` (equal to the softmax probability). Distance-map models (STANet, DSAMNet) use
`d - 1` (their original rule is `d > 1`).

* **Standardized protocol:** after every validation epoch the threshold maximising validation F1 on a 1000-bin
  histogram sweep is selected (ties: closest to 0.5, then smaller). It is stored in `best.pth` metadata.
* **Test:** `best.pth` is reloaded and its stored threshold is applied. The test set is never used to choose a
  threshold or an epoch.
* **Native protocol:** `threshold_source: native|fixed` keeps a model's own fixed threshold.

## Boundary F1 (`BF1_EUCLID_TOL2_GLOBAL_V1`)

Computed from the **final binary semantic mask** (never from an auxiliary boundary head).

1. *Boundary of a mask* = mask pixels removed by a 3x3 cross (4-connected) binary erosion (one-pixel inner
   contour). Pixels outside the image are treated as foreground during erosion, so an object touching the image
   edge gets no artificial contour along the edge.
2. A predicted boundary pixel is **matched** if a reference boundary pixel lies within Euclidean distance
   `<= 2` px (exact EDT, `scipy.ndimage.distance_transform_edt`); likewise for reference pixels. Euclidean, **not**
   a square dilation window.
3. `boundary_precision = matched_pred / n_pred_boundary`, `boundary_recall = matched_ref / n_ref_boundary`,
   `BF1 = 2PR/(P+R)`.
4. **Primary aggregation: global pooling.** Matched / total boundary-pixel counts are summed over the split before the
   ratios are taken (consistent with the confusion-matrix convention). An empty prediction on an image with a reference
   contour adds to the recall denominator, so empty predictions cannot inflate BF1.
5. **Diagnostics reported with every BF1:** global boundary precision and recall; per-image mean BF1 over images whose
   reference mask is non-empty (empty prediction scores 0 there); counts `n_gt_empty`, `n_pred_empty`,
   `n_both_empty`, `n_gt_nonempty`. Images with both masks empty carry no boundary evidence: they are counted but
   never scored as 1.0.
6. If a split has no boundary pixels at all, BF1 is `0.0` and the counts show why.

Verified against an independent brute-force reference (pairwise distances, explicit-loop boundary) for perfect
contours, 1/2/3/5-pixel displacement, missing object, extra object, thin objects, single-pixel objects, multiple
objects and image-edge objects (`tests/unit/test_metrics_boundary.py`).

### Legacy BF1 is a different metric

The legacy CD-Models evaluator used a 3x3-eroded boundary with a **square max-pool tolerance window**
(Chebyshev, not Euclidean) and `eps=1e-8` smoothing. It is preserved as
`LegacyBoundaryAccumulator` (protocol `BF1_LEGACY_MAXPOOL_TOL2_GLOBAL`), reproduces the legacy numbers exactly
(`tests/regression/test_legacy_bf1_equivalence.py`), and is shown to differ from the new BF1. Historical results
carry the legacy protocol label; leaderboards never mix the two. The legacy `mIoU` is the mean of changed- and
unchanged-class IoU and is likewise **not** the new `iou`.
