# Boundary metric validation

Authoritative implementation: `src/cdbench/metrics/boundary.py` (protocol `BF1_EUCLID_TOL2_GLOBAL_V1`). Definition:
`docs/METRICS.md`. Every model — including edge-aware ones — is scored by this one implementation.

## Audit checklist (what was verified and where)

| audited item | decision | verified by |
|---|---|---|
| Source of the boundary | boundary of the **final binary semantic change mask** after the validation-selected threshold; an auxiliary edge head's output is never used | `MetricAccumulator`/`ValidationAccumulator` take only `get_prediction_logits`; edge-head F1 is logged as `val_edge_head_f1` only (`test_engine_logs_named_edge_components_and_aux_edge_f1_without_touching_official_prediction`: final_test.json has no edge-head field) |
| Contour extraction | one-pixel inner contour = mask minus 3x3 **cross** erosion | `test_extract_boundary_matches_reference_random`, `test_thin_one_pixel_line_is_all_boundary` |
| Image border | outside treated as foreground → no artificial contour along the tile edge | `test_image_edge_touching_object_has_no_artificial_edge_contour`, `test_edge_touching_matches_reference` |
| Matching | **Euclidean** distance ≤ 2 px (exact EDT), not a square window | `test_euclidean_not_square_window`, `test_displacement_matches_reference`, `test_displacement_monotone_tolerance_behaviour` |
| Aggregation | **global pooling** of matched/total boundary pixels (primary); per-image mean over non-empty references is a diagnostic | `test_global_pooling_differs_from_image_mean` |
| Boundary pixel counting | per-image counts summed; predicted and reference counted separately | `test_multiple_small_objects_match_reference` |
| Empty prediction, non-empty reference | adds to the recall denominator; cannot inflate BF1 | `test_missing_object`, `test_empty_mask_statistics_and_no_inflation` |
| Both masks empty | counted (`n_both_empty`), never scored 1.0 | `test_empty_mask_statistics_and_no_inflation`, `test_all_empty_dataset_bf1_is_zero_with_counts_reported` |
| Empty reference, non-empty prediction | predicted boundary pixels are unmatched → precision falls | `test_extra_object` |
| Legacy BF1 | kept under `BF1_LEGACY_MAXPOOL_TOL2_GLOBAL`, not comparable | `tests/regression/test_legacy_bf1_equivalence.py` |

Not independently verifiable here: any model paper's own BF1/“edge F1”. Published edge-head or contour numbers are never
imported; literature values belong in a separate, clearly labelled reference table (not generated automatically).

## Edge-related diagnostics

Always reported with BF1: boundary precision, boundary recall, predicted-positive fraction `(TP+FP)/N`, empty predicted
mask count (`n_pred_empty`), empty reference count (`n_gt_empty`).

Optional (`src/cdbench/metrics/diagnostics.py`, tests `tests/unit/test_diagnostics.py`); **not** part of the primary
protocol and not yet wired into the training/test summaries (computed on demand from predictions):

| diagnostic | definition |
|---|---|
| Boundary IoU | `|Bp ∩ Bg| / |Bp ∪ Bg|` of the d-pixel inner bands (d = 2; cross erosion applied d times; border = foreground). Both bands empty → NaN |
| Hausdorff-95 | 95th percentile of the symmetric boundary-to-boundary Euclidean distances (px) over BF1 boundary pixels; an empty boundary → NaN |
| Contour fragmentation | (# 8-connected predicted components) / (# 8-connected reference components); reference with none → NaN |
| Boundary error by object size | per reference component, assigned to small (< 64 px), medium (64–1024) or large (> 1024) by area (at 256×256): fraction of that bin's reference boundary pixels with a predicted boundary pixel within 2 px (a per-bin boundary **recall**; precision is undefined because predicted pixels have no object identity) |

## Qualitative figures

`cdbench figures --runs RUN [RUN ...]` (implementation `src/cdbench/reporting/figures.py`). Error map: TP green, FP red,
FN blue, TN dark. Contours: GT green, prediction red, exact pixel overlap yellow. Exact overlap in a picture is **not**
tolerance-based BF1 matching (stated on every figure). Selection is deterministic and recorded in `selection.json`:
best, worst, small, dense, irregular, weak-boundary (largest F1−BF1 gap), fragmented, large, empty-prediction cases.
