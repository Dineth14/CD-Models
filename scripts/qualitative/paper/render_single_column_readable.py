#!/usr/bin/env python3
"""Create large-type single-column variants without replacing prior figures."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("qual_renderer", HERE / "render_publication_variants.py")
q = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(q)


def main():
    q.OUT.mkdir(parents=True, exist_ok=True)
    q.PAPER_OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ds in ("whu", "levir_plus", "dsifn", "sysu"):
        name = f"qual_single_readable_{ds}"
        # Four prediction columns: the three highest-ranked available
        # comparison methods plus ORBIT-Mamba at the far right.
        q.render([ds], 4, 4, 3.48, name, readable=True)
        outputs.extend([str(q.OUT / f"{name}.pdf"), str(q.OUT / f"{name}.png")])
    print(json.dumps({"outputs": outputs, "paper_copies": str(q.PAPER_OUT)}, indent=2))


if __name__ == "__main__":
    main()
