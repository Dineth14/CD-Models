# Quick start

```bash
bash scripts/setup.sh --core            # conda env 'cdbench' (restartable; no sudo)
conda activate cdbench
cdbench doctor                          # versions, GPUs (shared!), repo state
cdbench datasets prepare --all          # build manifests from datasets already on disk (no downloads)
cdbench datasets audit --all            # integrity gate; training refuses without a passing audit
cdbench models list                     # statuses: READY / UNVERIFIED / ENV_BLOCKED / SOURCE_UNVERIFIED
cdbench train --model bit_cd --dataset sysu --epochs 200 --device cuda:2
cdbench leaderboard --dataset sysu
```
Always look at `nvidia-smi` first: the GPUs on ada are shared. Try the plumbing cheaply with
`cdbench train ... --smoke-batches 2 --epochs 1` (marked `smoke`, never ranked).

## `orbit_v1` datasets (fixed splits and evaluation)

```bash
cdbench datasets prepare --protocol orbit_v1 --all && cdbench datasets audit --protocol orbit_v1 --all
cdbench train --model bit_cd --dataset dsifn --protocol orbit_v1 --epochs 200
cdbench train --model bit_cd --dataset levir_plus --protocol orbit_v1 --epochs 200   # no test partition: reports VALIDATION results
cdbench benchmark --config configs/experiments/orbit_v1.yaml --dry-run
```
`--dataset whu` is BLOCKED under `orbit_v1` until the original WHU-CD folder is readable (exit code 3 with the reason).
