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
