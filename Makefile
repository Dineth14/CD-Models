PY ?= python
.PHONY: setup test doctor datasets models smoke leaderboard migrate-dry
setup:        ; bash scripts/setup.sh --core --verify
test:         ; $(PY) -m pytest -q tests
doctor:       ; cdbench doctor
datasets:     ; cdbench datasets prepare --all && cdbench datasets audit --all
models:       ; cdbench models list
smoke:        ; $(PY) scripts/smoke_all.py --device cuda:0
leaderboard:  ; cdbench leaderboard --all
migrate-dry:  ; $(PY) scripts/migrate_legacy.py --dry-run
