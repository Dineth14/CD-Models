# Reproducibility

Every run records: git commit + dirty flag, model source commit (`sources.lock.yaml`), resolved config, dataset
manifest hash, python/torch/CUDA/GPU, seed, optimizer/loss/scheduler/epochs, batch sizes, input size, best epoch,
selected threshold, final metrics, protocol ids (`run_manifest.json`, `config.yaml`, `environment.json`).

`cdbench reproduce --run RUN_ID` prints the command and diagnoses drift (dataset manifest hash, torch/CUDA/python
versions, code commit, dirty tree); `--execute` re-runs only if the dataset manifest is unchanged.

Determinism is **not** claimed by default. `training.deterministic: true` requests deterministic algorithms
(`warn_only`), and the manifest records that some CUDA kernels (e.g. atomic-add backward of interpolation/indexing)
can still be nondeterministic. Data augmentation is deterministic per (seed, epoch, sample index) independent of
worker count.
