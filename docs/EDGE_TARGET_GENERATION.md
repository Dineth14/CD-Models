# Edge target generation

Implemented in `src/cdbench/data/edge.py`; wired through the dataset (`src/cdbench/data/dataset.py`) and the engine
(`src/cdbench/engine/trainer.py`). Tests: `tests/unit/test_edge.py`.

## Rules (enforced in code, not by convention)

1. **Source of truth.** An edge target is derived only from the sample's own binary mask, **after** the sample's
   geometric augmentation, so T1 / T2 / mask / edge are pixel-aligned by construction (tested over several epochs
   with flips/rotations: `test_dataset_edges_are_aligned_with_augmented_mask_and_never_for_test`).
2. **No test boundaries as inputs.** The dataset refuses to build edge targets for the `test` split
   (`ValueError: edge targets are never generated for the test split`). Test ground-truth boundaries are used only
   after prediction, by the evaluator. The engine never passes `edge=` outside train/val.
3. **Validation edge targets** are allowed for validation loss and for the auxiliary-edge-head diagnostic
   (`val_edge_head_f1`, logged separately; it never replaces semantic-mask BF1).
4. **Annotation files are never modified.** Targets are computed on the fly (one small morphology operation per
   sample, deterministic) so there is no cache to invalidate and nothing is written next to the data.
5. **Nearest-neighbour only.** Masks are resized/rotated with nearest-neighbour; targets are built from the final
   binary mask, so no interpolation touches a label.

## Methods and recorded parameters

`EdgeSpec` (`describe()` is stored with the run so each run records its edge recipe):

| method | definition |
|---|---|
| `morph_gradient` | `dilate(m) - erode(m)` (band straddling the contour, width ≈ 2·radius) |
| `erosion` | `m - erode(m)` (inner boundary) |
| `dilation` | `dilate(m) - m` (outer boundary) |
| `canny` | `cv2.Canny(m*255, low, high)` |
| `sobel` | gradient magnitude of the mask > `sobel_threshold` |
| `model_specific` | **not** built by the dataset: must live inside the model adapter (some upstream recipes cannot be expressed above) |

| recorded parameter | field |
|---|---|
| structuring element | `kernel` (`ellipse`/`rect`/`cross`) |
| radius | `iterations * (kernel_size // 2)` px → `radius_px` |
| kernel size | `kernel_size` (odd) |
| edge thickness | extra `dilate_edge` iterations applied to the final edge |
| Canny / Sobel settings | `canny_low`, `canny_high`, `sobel_ksize`, `sobel_threshold` |
| normalisation | `binary01` (targets ∈ {0,1}, float32 `[B,1,H,W]`) |
| interpolation | `nearest` (none applied to targets) |

Border behaviour: erosion treats the outside of the image as foreground (OpenCV default), consistent with the BF1
boundary extraction — a fully changed tile has no contour inside it (tested).

## Native reproduction vs a shared formulation

There is **no single shared target**. Each edge-aware model declares its own recipe in its model YAML
(`edge_targets:` block built by the dataset, or `edge_target_native:` when the legacy adapter builds it internally):

| model | recipe | where built |
|---|---|---|
| EdgeRefNet | Canny(100, 200) of the resized 0/255 mask | legacy adapter (from the sample's own mask), `edge_target_native` |
| EGPNet | Canny(20, 200) of the resized 0/255 mask | legacy adapter, `edge_target_native` |
| EGAFNet / EGENet / EGRCNN | see `audit/reports/edge_integration/<model>.md` and each model YAML | adapter agents' reports |

An adapter opts in with `needs_edge_target = True`; the engine then passes `edge=` to `compute_loss`. Models without
that flag are never handed an edge tensor.

## Named loss components

`compute_loss` returns `{"total": ..., <named terms>}`. Every non-`total` key is logged as `train_<name>` in
`metrics/history.csv`. Terms a model does not have are simply absent (never filled with zeros).
