# Access required for WHU-CD and the ORBIT-Mamba source (2026-11-04)

Two inputs are blocked by file permissions on the shared server. Permissions were **not** circumvented (no sudo, no ACL changes, no copies
made on anyone's behalf). This page states what is needed, from whom, and how to verify it afterwards.

Account used for all work: `dinethp` (uid 3886), primary and only group `marc` (gid 1068). Storage: `/marc-projects` and `/new-home`
are NFSv4.0 mounts of `10.40.18.11` (`/volume1/marc-projects`, `/volume1/student-home`).

## Observed permissions

| path | owner : group | mode | readable by `dinethp`? | needed for |
|---|---|---|---|---|
| `/marc-projects/hsi` | buddhiw : marc | `drwxrwx---` | yes (group `marc`) | project root |
| `/marc-projects/hsi/Datasets` | buddhiw : marc | `drwxrwx---` | yes | datasets |
| `/marc-projects/hsi/Datasets/WHU-CD` | buddhiw : **postgraduate** | `drwxrwx---`, no ACL | **no** | WHU-CD under `orbit_v1` |
| `/marc-projects/hsi/Datasets/WHU-CD-official` | dinethp : marc | `drwxr-xr-x` | yes | **not usable**: the official 1,260/690-tile archive is a different partition from the required 6,096/762/762 patch assignment (`PREPARE_REPORT.json` and the dataset config say so) |
| `/marc-projects/hsi/ORBIT-Mamba` | buddhiw : **postgraduate** | `drwxrwx---` | **no** | ORBIT-Mamba source (boundary-tolerance study) |
| `/marc-projects/hsi/mamba-cd` | buddhiw : postgraduate | `drwx------` (owner only) | **no** | the `mamba-cd` training project the released checkpoints came from |
| `/new-home/buddhiw` | buddhiw : postgraduate | `drwx------` (owner only) | **no** | path recorded inside the released checkpoints' configs (`/new-home/buddhiw/mamba-cd`) |
| `/marc-projects/hsi/orbit-mamba` | root : marc | `drwxrwx---` | yes (empty directory) | possible destination for a copy |

`dinethp` is not in group `postgraduate`, which is why group-readable (`rwxrwx---`) folders owned by `postgraduate` are closed to this account.

## What is needed

### WHU-CD (`orbit_v1`: 6,096 / 762 / 762 patches)

The folder `/marc-projects/hsi/Datasets/WHU-CD` (it must contain `train/A`, `train/B`, `train/label`, and the val/test equivalents) must become
readable by `dinethp`, **or** an identical copy must be placed somewhere `dinethp` can read it. Either of these, done by the owner (`buddhiw`) or an
administrator:

```bash
# option 1: give group marc read/traverse access (NFSv4 ACL; needs ACL support on the NAS, otherwise ask the NAS admin)
setfacl -R -m g:marc:rX /marc-projects/hsi/Datasets/WHU-CD
# option 2: change the group so that marc members can read it
chgrp -R marc /marc-projects/hsi/Datasets/WHU-CD && chmod -R g+rX /marc-projects/hsi/Datasets/WHU-CD
# option 3: add dinethp to group postgraduate (administrator)
# option 4: copy the folder to a readable place and tell us the path; then:  export CDBENCH_DATA_WHU=/that/path
```

Afterwards, no repository change is needed: the config unblocks itself when `${CDBENCH_DATA_WHU:-/marc-projects/hsi/Datasets/WHU-CD}/train/A`
is readable, and the dataset audit then enforces the 6,096/762/762 counts. Verify with:

```bash
ls /marc-projects/hsi/Datasets/WHU-CD/train/A | head -3
cdbench datasets audit --dataset whu
```

Until then every WHU command stops with the BLOCKED message, `launch_training.py` refuses WHU jobs, and the WHU cells in
`results/reports/experiment_completion_matrix.csv` stay `DATASET_BLOCKED` (30 READY models).

### ORBIT-Mamba source code

Needed: the model code that matches the released checkpoints (`encoder.backbone.*`, `decoder.*`, `drbi.*` modules; see
`ORBIT_BOUNDARY_TOLERANCE_ANALYSIS.md`). The two ways to provide it:

1. Read access to `/marc-projects/hsi/ORBIT-Mamba` (needs the same group/ACL change as above), and, if the checkpoints' training code lives in the
   `mamba-cd` project instead, to `/marc-projects/hsi/mamba-cd` (owner-only today, so group changes alone are insufficient: `chmod g+rX` by the owner is needed).
2. Or the URL and the exact commit of the official GitHub repository (the Hugging Face model card does not link one). It will be cloned unmodified
   into `third_party/ORBIT-Mamba/` with the commit recorded.

Not needed: write access to `buddhiw`'s folders, or access to `/new-home/buddhiw` (the path inside the saved configs documents the original run only).

Retained meanwhile: the four verified released weights (`/var/tmp/hsi/orbit_mamba/models/*/model.pth`; SHA256 in
`results/reports/orbit_release/download_manifest.json`; re-download with `scripts/download_orbit_release.py`) and the boundary-tolerance utilities
(`src/cdbench/metrics/boundary_sweep.py`, `scripts/boundary_tolerance_report.py`).

## After access is granted

1. WHU-CD: `cdbench datasets audit --dataset whu`, then train/evaluate via `training_command_plan.sh` (WHU rows will appear in `missing_training_runs.csv` after
   `python scripts/experiment_matrix.py`).
2. ORBIT-Mamba: place the source under `third_party/ORBIT-Mamba/`, record its commit and license, load each checkpoint **strictly**, threshold with the saved
   validation threshold, freeze the masks once, run `ToleranceSweep` for tau = 2, 3, 4, 5, then `scripts/boundary_tolerance_report.py`.
