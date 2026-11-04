"""Manifest-based split definitions.

A manifest set lives in ``datasets/manifests/<dataset>/<protocol_id>/`` and holds
``train.csv``, ``val.csv``, ``test.csv`` and ``split_manifest.json``.  Image
paths in the CSVs are relative to ``root`` recorded in split_manifest.json, so
the same manifest works wherever the dataset is mounted (override with the
``CDBENCH_DATA_<DATASET>`` environment variable, see configs/datasets).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from cdbench.utils.io import read_json, sha256_file, write_json

SPLITS = ("train", "val", "test")
COLUMNS = ["sample_id", "t1", "t2", "mask", "source_id", "origin_y", "origin_x",
           "native_h", "native_w", "processed_h", "processed_w", "mask_encoding"]


def write_split_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def read_split_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


@dataclass
class ManifestSet:
    directory: Path
    meta: dict

    @classmethod
    def load(cls, directory: Path) -> "ManifestSet":
        directory = Path(directory)
        meta_path = directory / "split_manifest.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing; run 'cdbench datasets prepare' first")
        return cls(directory, read_json(meta_path))

    @property
    def protocol_id(self) -> str:
        return self.meta["protocol_id"]

    @property
    def root(self) -> Path:
        override = os.environ.get(f"CDBENCH_DATA_{self.directory.parent.name.upper()}")
        return Path(override) if override else Path(self.meta["root"])

    @property
    def has_test(self) -> bool:
        """False for protocols without an independent test partition (e.g. orbit_v1 LEVIR-CD+): ``test.csv`` is then
        header-only, no test stage runs, and the selected *validation* result is what gets reported."""
        return bool(self.meta.get("has_independent_test", True))

    @property
    def reported_split(self) -> str:
        """Split the final reported metrics come from: 'test' when an independent test exists, else 'val'."""
        return "test" if self.has_test else "val"

    def rows(self, split: str) -> list[dict]:
        return read_split_csv(self.directory / f"{split}.csv")

    def csv_hashes(self) -> dict:
        return {s: sha256_file(self.directory / f"{s}.csv") for s in SPLITS}

    def manifest_hash(self) -> str:
        """Hash binding the three split CSVs together (recorded in every run)."""
        import hashlib
        h = hashlib.sha256()
        for s in SPLITS:
            h.update(s.encode())
            h.update(sha256_file(self.directory / f"{s}.csv").encode())
        return h.hexdigest()


def write_manifest_set(directory: Path, root: Path, protocol_id: str, split_rows: dict[str, list[dict]],
                       *, split_source: str, seed: int | None, notes: str = "",
                       known_issues: list[str] | None = None, extra: dict | None = None,
                       has_independent_test: bool = True) -> ManifestSet:
    directory = Path(directory)
    if not has_independent_test and split_rows["test"]:
        raise ValueError("a protocol declared without an independent test partition must not carry test rows")
    for s in SPLITS:
        write_split_csv(directory / f"{s}.csv", split_rows[s])
    meta = {
        "protocol_id": protocol_id,
        "root": str(root),
        "split_source": split_source,
        "split_seed": seed,
        "counts": {s: len(split_rows[s]) for s in SPLITS},
        "has_independent_test": has_independent_test,
        "reported_split": "test" if has_independent_test else "val",
        "notes": notes,
        "known_issues": known_issues or [],
        **(extra or {}),
    }
    ms = ManifestSet(directory, meta)
    meta["sha256"] = ms.csv_hashes()
    meta["manifest_hash"] = ms.manifest_hash()
    write_json(directory / "split_manifest.json", meta)
    return ms
