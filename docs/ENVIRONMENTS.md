# Environments

| env | purpose | state |
|---|---|---|
| `cdbench` | primary: Python 3.10, torch 2.6.0+cu124 (`environments/cdbench.yaml`, freeze in `environments/locks/`) | built and verified (CUDA fwd/bwd, tests) |
| `cdbench-mamba` | mamba_ssm / selective_scan builds (ChangeMamba, CDMamba, RSM-CD) | **not built** (needs CUDA 12.x nvcc) |
| `cdbench-openmmlab` | Changer (open-cd) | **not built** |
| `cdbench-foundation` | SAM2 / DINOv3 based models | **not built** |

`model config -> environment:` selects the env; `cdbench train` re-executes itself via `conda run -n <env>` when it
differs from the current one (`CDBENCH_NO_DISPATCH=1` disables). `bash scripts/setup.sh [--core|--models|--datasets|--verify|--all|--offline|--dry-run]`
is idempotent; progress is kept in `environments/.setup_state.json` so an interrupted setup resumes at the failed step.
Server facts: `environments/compatibility/ada_probe.md`.
