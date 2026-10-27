#!/usr/bin/env bash
# Register datasets that already exist on disk: build manifests + run the integrity audit.
# Never downloads anything.  Point CDBENCH_DATA_<NAME> at a dataset root to override the default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cdbench datasets prepare --all || true
cdbench datasets audit --all
