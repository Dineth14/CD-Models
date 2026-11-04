# cdbench — binary change-detection benchmark

One framework, one training engine, one metric implementation, for comparing binary remote-sensing
change-detection models (CNN, Transformer, Mamba, foundation) on WHU-CD, DSIFN-CD, SYSU-CD and LEVIR-CD+.

**Status: framework complete and tested; benchmark not yet run.** No benchmark numbers are produced by
this repository setup. Numbers under `results/historical/` are legacy runs, kept verbatim and labelled with
the (non-comparable) protocol they were produced under.

## What is guaranteed

| | |
|---|---|
| Training | 200 epochs by default; an epoch is a full pass over the train loader; validation on the *full* val split every epoch |
| Selection | best checkpoint by validation F1 (ties: validation BF1, then the earlier epoch); threshold chosen on validation only and stored in the checkpoint |
| Test | run exactly once, automatically, after training, with the stored threshold; never used for selection |
| `orbit_v1` | versioned dataset protocol (`--protocol orbit_v1`): fixed 3600/340/48 DSIFN-CD (direct 512->256, no tiling), 12000/4000/4000 SYSU-CD, 6096/762/762 WHU-CD (**BLOCKED**, source unreadable), 637/348 LEVIR-CD+ **without a test partition** (reports VALIDATION results, labelled as such); see [ORBIT_DATASET_PROTOCOL](docs/ORBIT_DATASET_PROTOCOL.md) |
| Metrics | dataset-level confusion counts (never batch averages); P/R/F1/IoU/OA for the changed class; BF1 on the final binary mask, Euclidean tolerance 2 px |
| Checkpoints | `best.pth` + `latest.pth`, written atomically. `latest.pth` of a **new** run is deleted only after best/final-test/manifest are verified; kept on any failure |
| Historical data | never deleted, overwritten or re-ranked; see `docs/MIGRATION_REPORT.md` |

Details: [METRICS](docs/METRICS.md), [TRAINING](docs/TRAINING.md), [EVALUATION](docs/EVALUATION.md),
[DATASETS](docs/DATASETS.md) ([orbit_v1 protocol](docs/ORBIT_DATASET_PROTOCOL.md), [audit](docs/ORBIT_DATASET_AUDIT.md), [verification](docs/ORBIT_DATASET_VERIFICATION.md)), [MODELS](docs/MODELS.md), [REPRODUCIBILITY](docs/REPRODUCIBILITY.md),
[ENVIRONMENTS](docs/ENVIRONMENTS.md), [MIGRATION_REPORT](docs/MIGRATION_REPORT.md).

## Quick start

```bash
bash scripts/setup.sh --core && conda activate cdbench
cdbench doctor
cdbench datasets prepare --all && cdbench datasets audit --all
cdbench models list
cdbench train --model bit_cd --dataset sysu --device cuda:2     # 200 epochs + automatic final test
cdbench leaderboard --dataset sysu
```
See [QUICKSTART](docs/QUICKSTART.md). The GPUs on `ada` are shared: check `nvidia-smi` first.

Inference speed and GPU memory are measured by a separate, GPU-isolated benchmark that refuses to run on a busy GPU
(`cdbench benchmark --all-ready --gpu auto --dry-run`; see [INFERENCE_BENCHMARK_PROTOCOL](docs/INFERENCE_BENCHMARK_PROTOCOL.md),
[GPU_IDLE_DETECTION](docs/GPU_IDLE_DETECTION.md), [INFERENCE_MEMORY_PROFILING](docs/INFERENCE_MEMORY_PROFILING.md),
[INFERENCE_BENCHMARK_FAIRNESS](docs/INFERENCE_BENCHMARK_FAIRNESS.md)).

## Model status vocabulary

`READY` only after the full smoke suite passed (synthetic data; says nothing about accuracy) ·
`UNVERIFIED` adapter exists, suite not passed · `ENV_BLOCKED` dependencies cannot be satisfied here ·
`SOURCE_UNVERIFIED` no verified official source, nothing integrated (Mamba-CD, CD-STMamba, CD-Lamba,
SAM-Mamba, PeftCD are in this class) · `TEST_ONLY` test fixture. A model is never marked READY by cloning
its repository.

## Layout

```
src/cdbench/      metrics, engine, data, adapters, registry, CLI
configs/          training/, datasets/, models/<family>/, experiments/
datasets/manifests/<dataset>/<protocol>/   split CSVs + hash + audit
experiments/<family>/<model>/<dataset>/run_*   new-framework runs only
results/historical/   legacy results, verbatim (aliases/indexes only)
legacy_archive/   moved legacy tracked files + git bundles of upstream clones
third_party/      pinned upstream sources (third_party/sources.lock.yaml)
audit/            inventories, logs, smoke reports
tests/            unit / integration / regression (legacy BF1 equivalence)
```

## Tests

```bash
python -m pytest -q tests      # CPU only, synthetic data, no datasets needed
python scripts/smoke_all.py --device cuda:0 --only <model>   # per-model GPU verification
```
