"""Model registry: configs/models/**.yaml describe models; adapter factories build them.

Status vocabulary (never upgraded by cloning a repo alone):
  READY              adapter passes the full verification suite (see docs/MODELS.md)
  UNVERIFIED         adapter exists, has not passed the verification suite
  ENV_BLOCKED        source exists but its dependencies cannot be satisfied here
  SOURCE_UNVERIFIED  no verified official source; nothing integrated
  NOT_IMPLEMENTED    public source located and pinned, but no adapter has been written yet (not runnable, not READY)
  TEST_ONLY          built-in reference model used by the test-suite; not a benchmark model
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

from cdbench.configuration.loader import load_yaml
from cdbench.utils.paths import repo_root

STATUSES = ("READY", "UNVERIFIED", "ENV_BLOCKED", "SOURCE_UNVERIFIED", "NOT_IMPLEMENTED", "TEST_ONLY")


@dataclass
class ModelSpec:
    name: str
    family: str
    status: str
    adapter: str | None = None            # "package.module:Factory"
    display_name: str = ""
    environment: str = "cdbench"
    source: dict = field(default_factory=dict)
    paper: dict = field(default_factory=dict)
    datasets: list = field(default_factory=list)
    notes: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def categories(self) -> list[str]:
        """Benchmark categories (a model may belong to several, e.g. edge_aware + foundation); defaults to the family."""
        c = self.raw.get("category", self.family)
        return [c] if isinstance(c, str) else list(c)

    @property
    def supports_all_datasets(self) -> bool:
        return not self.datasets


def load_specs(root: Path | None = None) -> dict[str, ModelSpec]:
    root = root or repo_root()
    specs: dict[str, ModelSpec] = {}
    for p in sorted((root / "configs" / "models").rglob("*.yaml")):
        d = load_yaml(p)
        if "name" not in d:
            continue
        if d.get("status") not in STATUSES:
            raise ValueError(f"{p}: status must be one of {STATUSES}, got {d.get('status')!r}")
        if d["name"] in specs:
            raise ValueError(f"{p}: duplicate model name {d['name']}")
        specs[d["name"]] = ModelSpec(
            name=d["name"], family=d.get("family", p.parent.name), status=d["status"], adapter=d.get("adapter"),
            display_name=d.get("display_name", d["name"]), environment=d.get("environment", "cdbench"),
            source=d.get("source", {}), paper=d.get("paper", {}), datasets=d.get("datasets", []),
            notes=d.get("notes", ""), raw=d)
    return specs


def get_spec(name: str, root: Path | None = None) -> ModelSpec:
    specs = load_specs(root)
    if name not in specs:
        raise KeyError(f"unknown model '{name}'. Known: {', '.join(sorted(specs))}")
    return specs[name]


def build_adapter(cfg_or_name, root: Path | None = None):
    """Instantiate the adapter for a resolved run config (or a model name)."""
    name = cfg_or_name["model"]["name"] if isinstance(cfg_or_name, dict) else cfg_or_name
    spec = get_spec(name, root)
    if not spec.adapter:
        raise RuntimeError(f"model '{name}' has no adapter (status {spec.status}): {spec.notes}")
    mod, _, attr = spec.adapter.partition(":")
    factory = getattr(importlib.import_module(mod), attr)
    return factory(spec.raw)
