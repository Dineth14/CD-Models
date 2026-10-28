# `orbit_v1` dataset audit: reference vs what `cd-models` actually had

Scope: the dataset registry, loaders, manifests, preparation scripts and configs of `cd-models`, and the dataset storage under
`/marc-projects/hsi/Datasets` as readable by the account that ran the audit (`dinethp`, group `marc`). The ORBIT-Mamba repository
was **not** inspected or accessed; the reference values are the specification supplied with the task
([ORBIT_DATASET_PROTOCOL.md](ORBIT_DATASET_PROTOCOL.md) section 1). The full item-by-item comparison (15 items x 4 datasets, every
actual value read from manifests/audit files) is `results/reports/orbit_dataset_audit.csv`.

Matching counts were never accepted as proof: every dataset received a full scan (all files opened; sizes, mask values, pair
alignment, exact SHA-256 duplicate search across partitions), and the structural claims of the specification (resolution, patch
geometry, source structure) were checked against the manifest rows.

## 1. Headline results

| dataset | readiness | one-line reason |
|---|---|---|
| DSIFN-CD | **READY** | partition and direct-resize evaluation already matched the specification; now enforced and tested; 65 known train/val duplicates are documented and accepted by exact count |
| LEVIR-CD+ | **MISMATCH_FIXED** | the existing protocols violated the specification (a fake "test" stage identical to validation; later an 80/20 re-split); replaced by a validation-only `orbit_v1` protocol |
| SYSU-CD | **UNVERIFIED** (trainable) | all structural checks pass; equivalence to the original standard split could only be verified for the test partition and part of train (see section 4) |
| WHU-CD | **BLOCKED** | the only holder of the 6096/762/762 assignment is an unreadable folder; nothing was reconstructed |

## 2. What existed before (actual values, read from manifests and audits)

### DSIFN-CD (`dsifn_3600_340_48_resize256`)
* Counts 3600 / 340 / 48 (list files). All 3988 images are natively 512x512 RGB (train and val too, not only test).
* Masks: train and val are uint8 PNG with values {0,1} (one train mask uses {0,255}); test masks are **float32 TIFF** {0.0, 1.0}. The older documentation said "0/255 PNG" for train/val: that was wrong and has been corrected.
* Loader: whole-image resize to 256x256 (PIL bilinear images, nearest masks) for every split, i.e. **no tiling** already; but no test asserted it.
* Audit: FAIL on 65 validation samples whose T2 image and mask are byte-identical to a training sample (T1 differs). Test partition clean.

### LEVIR-CD+ (`levir_plus_legacy_test_as_val`, and the later `levir_plus_source_split_v1_val20_dedup`)
* Legacy folder `LEVIR-CD-plus-256-test-as-val`: 637 train sources = 10192 patches; **val = test = the same 348 sources / 5568 patches** (its own report: `val_test_overlap 5568`). Patches are 256x256, nonoverlapping, named `<source>_yYYYY_xXXXX`; every source has exactly 16 patches.
* Discrepancy: the framework ran an automatic "final test" on that identical split and reported it as **test**, i.e. a selection-split number under a test label.
* The `levir_plus_v2` protocols (80/20 split of the 637 training sources, duplicates moved to train) were created earlier from a different instruction. They contradict the specification (no re-split, nothing moved) and are not `orbit_v1` members.
* The legacy manifest was never audited.

### SYSU-CD (`sysu_12000_4000_4000`, `sysu_hf_mirror_12000_4000_4000`)
* Counts 12000 / 4000 / 4000, all 256x256, masks {0,255}.
* The original folder `SYSU-CD` is only partly readable: `val/` is group-restricted (0 of 4000 pairs readable), the `train` label files (owner group `postgraduate`, mode 660) and `train/label_edge/` are unreadable and only 7646 of the 12000 train list entries have readable T1/T2; `train/A` also contains 7332 extra files with a different naming scheme that are not in the list. Only `test/` is fully readable. Its manifest was therefore never auditable.
* The complete data live in the Hugging Face mirror `ericyu/SYSU_CD`, extracted to `Datasets/SYSU-CD-hf` (audit WARN, no problems), used so far as a separate protocol.

### WHU-CD (`whu_official_1260_val20_690_512to256`, and the unreadable original)
* The original folder `WHU-CD` (group `postgraduate`, mode 770) is **not readable** by this account. Evidence of the original split exists only at name level: the legacy view `generated_dataset_views/whu_cd/legacy_list` lists 6096 train, 762 val and 762 test patch names per A/B/label (symlinks into the unreadable folder).
* The framework's own WHU protocol was instead derived from the official 2012/2016 archive: 1260 train + 690 test tiles of **512x512**, with a random 20 % of the train tiles as validation (1008 / 252 / 690). That is a different count, resolution, assignment and a random re-partition: it contradicts the specification and is not `orbit_v1`.

## 3. Discrepancies found

| # | dataset | discrepancy | severity | resolution |
|---|---|---|---|---|
| D1 | LEVIR-CD+ | legacy protocol reports the validation split as an independent test result | critical (mislabelled results) | `orbit_v1`: no test stage; reporting split = validation; labelled everywhere; leaderboard separates `result_split` |
| D2 | LEVIR-CD+ | 80/20 re-split of the 637 training sources and moving duplicates (earlier decision) violates the specification | critical | `levir_plus_v2` excluded from `orbit_v1`; the specification's 637/348 partition is used unchanged |
| D3 | LEVIR-CD+ | the universal pipeline could not run a dataset without a test partition (always executed a test stage) | high | manifests support `has_independent_test: false`; the engine reports the best-checkpoint validation result; the test split raises if requested |
| D4 | WHU-CD | framework WHU protocol (1008/252/690, 512 px, random val) does not match 6096/762/762 at 256 px | critical | `orbit_v1` WHU is BLOCKED rather than approximated |
| D5 | WHU-CD | original assignment, pixels, masks and coordinates unreadable | blocker | access required (section 5 of [ORBIT_DATASET_VERIFICATION.md](ORBIT_DATASET_VERIFICATION.md)); self-unblocking config + coordinate tool prepared |
| D6 | SYSU-CD | original folder partly unreadable; equivalence of the mirror to the original standard split not established | high | measured (section 4); status UNVERIFIED |
| D7 | DSIFN-CD | 65 validation pairs duplicate train T2+mask | medium | established partition preserved by instruction; accepted by exact count in the orbit config; runs flagged `known_leakage` |
| D8 | DSIFN-CD | documentation stated train/val masks are 0/255; they are {0,1} (test float32 TIFF) | low (doc only) | corrected; per-row encoding was already recorded |
| D9 | DSIFN-CD | direct-resize (no tiling) evaluation was true but untested | medium | automated tests + verification check (48 pairs -> 48 predictions) |
| D10 | all | matching counts were the only structural check in the audit | medium | the audit now enforces an `expected:` block (sizes, source pairs, patches per source, nonoverlapping grid) |
| D11 | all | leaderboard grouped by split protocol but not by reported split | medium | `result_split` added to rows, grouping, headers and exports |

## 4. Evidence on the SYSU-CD mirror (`results/reports/sysu_mirror_equivalence.json`)

Method (`scripts/verify_sysu_mirror.py`, read-only): samples are matched by the SHA-256 of the **decoded pixels** of (T1, T2)
(file bytes differ because the mirror's PNGs were re-encoded), then labels are compared for matched pairs.

| partition | original list entries | readable in the original | (T1,T2) pixel-identical in the SAME mirror partition | labels compared |
|---|---|---|---|---|
| train | 12000 | 7646 (4354 unreadable) | 7646 / 7646 | **0** (all original train labels are unreadable) |
| val | 4000 | 0 | n/a | 0 |
| test | 4000 | 4000 | 4000 / 4000 | 4000 / 4000 pixel-identical |

Conclusion: the mirror's **test** partition equals the original (images and labels). For train, 64 % of the pairs are
confirmed identical and none contradicts; **val and the train labels are not verifiable** on this server. The earlier
byte-level comparison reported zero matches only because of PNG re-encoding; it is superseded by the pixel comparison.

## 5. WHU-CD: what was and was not possible

Not possible without read access: counts of real files, resolution, masks, patch extraction, coordinates, split disjointness,
duplicates. Possible and done: the name-level count check (6096/762/762), a read-only permission diagnosis, and preparation of
the pieces that make unblocking a mechanical step: the self-unblocking `orbit_v1` config with an enforced `expected:` block, a
directory-scan manifest builder, and `scripts/locate_whu_patches.py` (exact-pixel recovery of each patch's position in the
official whole-area rasters, nonoverlap check, train/val/test adjacency statistics). The locator is verified on synthetic data
only; it has not been run on WHU-CD.

The 6096+762+762 = 7620 patches equal the 127 x 60 grid of 256 px cells over a 32.5k x 15.3k mosaic, which suggests a random
80/10/10 partition of adjacent patches; if so, train/val/test are spatially interleaved. This is an inference, not a verified
fact, and is exactly what the locator's adjacency statistics will measure once the pixels are readable.
