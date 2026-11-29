# ORBIT-Mamba qualitative figures (IEEE TGRS)

Reproducible pipeline for the two consolidated qualitative figures (DSIFN-CD + SYSU-CD, WHU-CD + LEVIR-CD+), each showing two selected examples
per dataset for five baselines and ORBIT-Mamba. Everything is built from genuine saved predictions of fixed checkpoints at their stored thresholds.
The selected examples are **illustrative**, chosen by a predeclared algorithm to show comparative strengths; they are not statistically
representative of the test sets and the figures do not replace the dataset-level tables.

## Pipeline (run in this order)

| Step | Script | What it does |
|---|---|---|
| 1 | `select_baselines.py` | Ranks every (model, dataset) candidate by **validation** F1 over current cdbench runs and legacy CD-Models checkpoints; keeps the top five distinct models per dataset -> `results/qualitative/baseline_candidates.csv`, `baseline_selection.json` |
| 2 | `run_baseline_predictions.py` -> `predict_baseline.py` | Strict weight load, benchmark data path (ManifestSet + resize protocol), stored threshold; writes packed binary masks under `paths.masks_dir/<dataset>/<model>.npz` plus a `.verify.json` with recomputed pooled metrics |
| 3 | `predict_orbit.py` | ORBIT-Mamba final checkpoints (`outputs/final/<dataset>/op02/seed_*`), strict load, deployed path only (`compute_auxiliary_branches=False`, prediction = final semantic logits), validation-selected threshold |
| 4 | `select_qualitative_samples.py` | Per-image F1/BF1 for all six models (one implementation), Score A / Score B ranking, deterministic selection -> `qualitative_*.csv`, `qualitative_selection_manifest.json` |
| 5 | `generate_qualitative_figures.py` | Figures (PDF/PNG/SVG), four-figure fallback, candidate contact sheets, per-example metric table, caption + LaTeX snippet |
| 6 | `validate_qualitative_outputs.py` | The final integrity checks (exit code 1 on any FAIL) |

`qualitative_config.yaml` holds all paths, scores, colours and figure settings. `qcommon.py` has the shared mask-store / metric helpers.
Masks are host-local (`/var/tmp/hsi/qual`, large and regenerable); selection tables and figures are in `results/qualitative/`.

Environments: baselines run in their registry environments (`cdbench`, `cdbench-mamba`, `cdbench-peftcd`); ORBIT-Mamba needs `cdbench-mamba`
with `albumentations==2.0.8` supplied from a private overlay (`PYTHONPATH=/var/tmp/hsi/pylibs`, installed with `pip install --no-deps --target`).

## Figure layout

Nine columns: T1 | T2 | GT | five baselines | ORBIT-Mamba (thin black outline). Each example has two rows, both showing the **full image (no zoom)**:
upper = T1, T2, GT, semantic error maps; lower = T1 and T2 (darkened grey) with the GT contour, GT contour alone, and predicted-vs-GT contours for every model on the darkened T2.
Contours are 1-px inner boundaries of the final binary masks, drawn 3 px wide identically for every model (display only; the yellow exact-overlap
class is decided on the 1-px contours first). Each dataset block has its own model heading row because the five strongest baselines differ per dataset.

## Selection method (predeclared; test images are used for figure selection ONLY)

For every image *i* and dataset: `F_orbit, B_orbit` (ORBIT F1, BF1), `F_best/B_best` and `F_median/B_median` over the five baselines,
`dF_best = F_orbit - F_best`, `dB_best = B_orbit - B_best`, `dF_median`, `dB_median` (all in [0,1], absolute differences = points/100, never relative %).

* **Eligibility:** reference change area between 1 % and 50 % of the image; BF1 defined for all six models and the reference has a boundary;
  ORBIT F1 >= 0.50; best baseline F1 >= 0.50 (at least one competitor produces a reasonable result, so the contrast is genuine);
  all six predictions present; at most one image per source scene.
* **Example A (semantic):** `Score_A = 0.35 F_orbit + 0.20 B_orbit + 0.30 dF_best + 0.15 dB_median`; candidates with `dF_best >= 0.02` (noticeable improvement, `min_delta_best`) and ORBIT BF1 >= 0.5 are preferred.
* **Example B (boundary):** `Score_B = 0.35 B_orbit + 0.20 F_orbit + 0.30 dB_best + 0.15 dF_median`; candidates with `dB_best >= 0.02` and ORBIT F1 >= 0.5 are preferred.
* **Diversity:** Example B must come from a different scene than A and, where possible, a different change-size bin (GT change < 5 %, 5-20 %, > 20 %).
* Relaxed requirements are written to the manifest (`relaxed_requirements`). The top ten candidates per criterion are stored with all metrics.

Metrics: semantic F1 per image; BF1 per image with the benchmark implementation (`cdbench.metrics.boundary.boundary_f1_single`, 1-px inner boundary,
Euclidean tolerance 2 px). The rendered yellow overlap is **exact pixel overlap of the 1-px contours**, not tolerance based.

## Integrity notes (also in the manifest)

* **Single reference mask.** All six models are compared with the benchmark ground truth. ORBIT's own loader differs from the benchmark only on
  DSIFN-CD (cv2 vs PIL nearest sampling of the 512->256 resize; 4.5 % of reference pixels move by half a pixel); the effect on ORBIT's pooled F1 is
  recorded in the manifest (0.0000 measured).
* **Seed rule.** ORBIT seed = the seed with the best pooled **test** F1 per dataset (explicit author decision). This is a test-based choice and should be
  disclosed in the paper; `orbit.seed_rule: median_val_f1` is the validation-only alternative. LEVIR-CD+ has no independent test split: its validation tiles are used.
* **Legacy baselines.** Legacy CD-Models checkpoints are evaluated at their recorded threshold (0.5 unless recorded otherwise), with strict weight loading.
* **No manipulation.** No post-processing, threshold tuning or morphological cleaning is applied to any model; the training-only boundary head is never rendered.
* **Reproduction check.** ORBIT pooled F1 recomputed here equals the stored run metrics (differences <= 1e-3 on DSIFN, SYSU, LEVIR+, WHU seeds 42 and 3407; WHU seed 123 differs by 0.0013).

## LaTeX

```latex
\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{ORBIT_Qualitative_DSIFN_SYSU.pdf}
  \caption{...}   % see qualitative_figures_latex.tex
  \label{fig:qual_dsifn_sysu}
\end{figure*}
```
Figure width is 7.16 in (two columns). PDF/SVG keep text as editable text; the PNG is exported at 600 dpi. Source rasters are 256 px per panel
(about 330 ppi at the displayed size); zoomed context windows in the lower rows are native pixels shown with nearest-neighbour scaling, so their effective
resolution is limited by the source data.
