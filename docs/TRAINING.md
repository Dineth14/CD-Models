# Training

```
cdbench train --model bit_cd --dataset sysu --epochs 200
```

## What a run does

1. Resolve config: training protocol (`configs/training/default_200epochs.yaml`) <- model `training:` overrides <-
   dataset overrides <- CLI (`--epochs`, `--batch-size`, `--set training.optimizer.lr=3e-4`). The fully resolved
   config is written to `config.yaml`.
2. **Dataset gate:** the manifest must have a current, passing audit (`cdbench datasets audit`). A stale, missing
   or failing audit refuses to train. Datasets with *documented* leakage (legacy LEVIR-CD+ test-as-val) need
   `--allow-known-leakage`, and the run is flagged `known_leakage` everywhere it appears.
3. For each epoch (1 epoch = one full traversal of the train loader; early stopping off unless enabled):
   train -> eval mode, no grad, **entire validation split** -> metrics + validation-selected threshold ->
   update `best.pth` if better -> overwrite `latest.pth` (atomic) -> append `metrics/history.csv`.
4. Checkpoint selection: maximum validation changed-class F1; ties -> higher validation BF1; further ties keep the
   earlier epoch. Test metrics are never consulted.
5. After the last epoch: reload `best.pth` from disk, verify its metadata, apply its stored threshold, evaluate the
   held-out test split **once**, write `metrics/final_test.json`, `confusion_matrix.json`, `per_image_test.csv`.
6. Finalise: verify best checkpoint, final test, metrics, manifest; then remove **this run's** `latest.pth`.

## Retention rules

| situation | `best.pth` | `latest.pth` |
|---|---|---|
| during training | kept | kept (replaced atomically each epoch) |
| success + final test OK | kept | **removed** (only this run's file) |
| training crashed / interrupted | kept | kept -> `cdbench resume --run ID` |
| final test failed | kept | kept -> `cdbench test --run ID` |

Cleanup only ever deletes `<run>/checkpoints/latest.pth`, and only inside a directory carrying the `.cdbench_run`
marker. Legacy runs have no marker and are structurally untouchable (tested).

## Native vs standardized protocol

* **standardized** (default): shared optimizer/scheduler/epochs/threshold policy; each adapter still uses its
  model's own loss unless the standardized-loss experiment is requested explicitly. Results are labelled
  `standardized`.
* **native**: only available for models whose original recipe has been transcribed into
  `configs/training/original_protocols/<model>.yaml`. None are transcribed yet; asking for one fails loudly.
  Native and standardized rows are never merged in a leaderboard table.

## Recorded per run

Optimizer steps, samples, accumulation, per-device/effective/global batch size, LR per epoch, wall time,
peak GPU memory, git commit + dirty flag, dataset manifest hash, environment, determinism flags. Deterministic
reproducibility is only claimed when `training.deterministic: true`; even then the request is `warn_only`
and the run manifest records the caveat.

## GPUs (shared server)

`--device cuda:N` (default `cuda:0`), `--devices 0,1` -> `torchrun` DDP, `--amp`, `--workers`, `--batch-size`,
`--accumulation-steps`. cdbench never claims all GPUs and never touches other users' processes; check
`cdbench doctor` (shows nvidia-smi) first. Batch size is never changed silently: any override is in `config.yaml`.
