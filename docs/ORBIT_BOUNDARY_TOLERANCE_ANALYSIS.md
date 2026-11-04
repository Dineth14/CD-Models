# ORBIT-Mamba boundary-tolerance sensitivity (2026-11-04)

**Status: BLOCKED - no measurements exist.** Nothing in `results/reports/orbit_boundary_tolerance.*` is a result; the JSON has
`status = BLOCKED_SOURCE_CODE_UNAVAILABLE` and an empty `results` list, and the CSV has only its header.

## What was done

### Release verified and checkpoints downloaded (Phase 7.1 / 7.3)

* `https://huggingface.co/dineth18/ORBIT-Mamba`: public, not gated, MIT-tagged, revision `36c37e5d6ddb7d2d674a4307a5d28ad6343faa0f`.
  Contents: dataset-specific checkpoints (DSIFN-CD, LEVIR-CD+, SYSU-CD, WHU-CD, plus WildFireS2 and KATE-CD-256), configs, test metrics, train
  logs, and a 142-run output/ablation archive. The card describes them as validation-selected **MambaCD** checkpoints (VMamba-small/base).
* Downloaded the four needed to `/var/tmp/hsi/orbit_mamba/models/<dataset>/model.pth` (not in git). SHA256 of every file equals the hash the Hub
  reports (`results/reports/orbit_release/download_manifest.json`). Small text files (card, index, configs, metrics) are in
  `third_party/ORBIT-Mamba_release_meta/`.
* Each checkpoint loads with `torch.load(weights_only=True)` (plain tensors, no pickled code) and holds `model_state` (708 tensors; 57.2 M
  parameters for DSIFN-CD, 95.98 M for the other three), `optimizer_state`, `scheduler_state`, `iteration`, `best_f1`, `best_thr`, `val_metrics`, `cfg`.
  Saved validation thresholds: DSIFN 0.55, LEVIR+ 0.40, SYSU 0.10, WHU 0.55.

### Why the code could not be cloned (Phase 7.2)

Your instruction was to find a linked official repository and never guess a URL. None can be verified:

* The model card links no GitHub repository. Its text says to "use the matching MambaCD source code".
* The author's other Hugging Face repos link `github.com/dineth18/Mamba-Segmentation` and `github.com/Dineth14/MambaRefine-CD`: different projects, not
  ORBIT-Mamba, and neither is referenced from the ORBIT card.
* The saved configs name the training project `mamba-cd` stored under `/new-home/buddhiw/mamba-cd`. The folders `/marc-projects/hsi/mamba-cd` and
  `/marc-projects/hsi/ORBIT-Mamba` are owned by `buddhiw` and are not readable by this account (group `marc`); `/marc-projects/hsi/orbit-mamba` is empty.
  Access was not circumvented. (The configs also reference `https://github.com/hkxiao/Fractal-Mamba`, an upstream dependency, not ORBIT-Mamba.)
* An earlier standing instruction in this project said not to inspect the ORBIT-Mamba repository; this task asked for the opposite, so the
  newer instruction was followed, and the readable sources were inspected as described above.

### The weights do not fit any model already in this repo (Phase 7.3 compatibility)

Strict key-by-key comparison, tensors only, no partial loading:

| checkpoint | compared with | checkpoint tensors | matching keys | missing in checkpoint | unexpected in checkpoint |
|---|---|---:|---:|---:|---:|
| DSIFN-CD | `changemamba_small` | 708 | 0 | 712 | 708 |
| LEVIR-CD+ / SYSU-CD / WHU-CD | `changemamba_base` | 708 | 0 | 712 | 708 |

The ORBIT network uses `encoder.backbone.*`, `decoder.feat_transform/proj/smooth.*` and four `drbi.*` blocks (DRBI feature operations); ChangeMamba uses
`encoder.layers.*`, `decoder.stage_blocks.*`, `decoder.fuse_layers.*`. Parameter counts also differ (57.2 M vs 54.0 M; 95.98 M vs 92.4 M). The saved
config additionally shows a boundary-refinement head (hybrid Sobel/learned gates) and signed-abs temporal inputs. Inference therefore needs the
original model code; reimplementing it from the config would be inventing an implementation.

## What can not be answered yet

BF1 at tau = 2, 3, 4, 5 for ORBIT-Mamba on DSIFN-CD / SYSU-CD / WHU-CD (test) and LEVIR-CD+ (validation); boundary precision/recall changes; the
qualitative figure C; the ORBIT-vs-baseline comparison. No prediction mask for ORBIT-Mamba exists, and none of the runs in `experiments/` stored predictions (checked: every `predictions/` folder is empty;
evaluations ran without `--save-predictions`), so the optional baseline comparison also needs new evaluation runs.

Published numbers (from the release's `metrics.json`, produced by its own evaluator whose `config.yaml` sets `boundary_tolerance: 2`; **not**
reproduced or re-measured here): BF1 DSIFN-CD 0.3705, LEVIR-CD+ 0.8321, SYSU-CD 0.4600, WHU-CD 0.9321. The card says these come from a "corrected symmetric
boundary evaluator"; its exact definition (Euclidean vs window, matching rule, averaging) could not be checked without the code, so these values must
not be mixed with `BF1_EUCLID_TOL2_GLOBAL_V1` numbers from this repo.

## What is ready for when the code is available

* `src/cdbench/metrics/boundary_sweep.py` - `ToleranceSweep`: for frozen binary masks, boundary precision/recall/BF1 at every tau from one pass of distance
  transforms, plus semantic counts accumulated once (so they cannot vary with tau), a monotonicity check (a decrease is reported, never smoothed), and the
  delta to tau = 2 in points. It reuses the repository's `BF1_EUCLID_TOL2_GLOBAL_V1` boundary extraction and matching and equals
  `BoundaryAccumulator(tolerance=tau)` run once per tau (tested). Tests (`tests/unit/test_boundary_sweep.py`) include a boundary displaced by exactly 3 px: unmatched at
  tau = 2, fully matched at tau = 3, and unmatched at 2.99 (the radius is a Euclidean distance).
* `scripts/boundary_tolerance_report.py` - from a result JSON, writes CSV tables, LaTeX tables (BF1, boundary precision, boundary recall, no bold emphasis), and
  figures A (BF1 vs tau) and B (change vs tau = 2) as PDF/PNG, LEVIR-CD+ drawn dashed and labelled validation. It refuses to render without measured results.
* Not built: figure C (qualitative boundary matching) and the glue that runs the ORBIT model; both depend on its code.

## To unblock

Exact paths, owners, modes and the commands an owner/administrator would run are in `ACCESS_REQUIREMENTS.md`.

Either (a) provide read access to the ORBIT-Mamba / `mamba-cd` source, or the URL and commit of the official GitHub repository (then it goes under
`third_party/ORBIT-Mamba/` unmodified, with a thin evaluation adapter), and read access to the WHU-CD data for the WHU row (WHU-CD is currently unreadable by this
account). Then: load each checkpoint strictly, threshold with the saved validation threshold, store the masks once, and feed them to `ToleranceSweep`.

## Interpretation rules (for when numbers exist)

Report tau = 2 as the primary value and tau = 3-5 as supplementary sensitivity. A larger tau can only add matches, so BF1 must be non-decreasing in tau;
a decrease is a bug to investigate. A higher BF1 at a larger tau means the metric tolerates more spatial error, not that the model's boundaries improved,
and values at different tau must never be compared across models.
