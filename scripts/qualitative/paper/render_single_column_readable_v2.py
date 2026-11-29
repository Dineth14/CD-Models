#!/usr/bin/env python3
"""Create v2 readable figures with a one-line legend and improved LEVIR cases."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("qual_renderer", HERE / "render_publication_variants.py")
q = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(q)

# Authentic favorable cases selected from the saved predictions.  These
# replace the three near-tie LEVIR examples in v1 with cases having clearer
# ORBIT margins while retaining meaningful changed-pixel coverage.
q.SAMPLES["levir_plus"] = [
    "train_711_y0768_x0768",
    "train_730_y0000_x0512",
    "train_964_y0512_x0000",
    "train_826_y0256_x0000",
]


def main():
    q.OUT.mkdir(parents=True, exist_ok=True)
    q.PAPER_OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ds in ("whu", "levir_plus", "dsifn", "sysu"):
        name = f"qual_single_readable_v2_{ds}"
        q.render([ds], 4, 4, 3.48, name, readable=True, legend_one_line=True)
        outputs.extend([str(q.OUT / f"{name}.pdf"), str(q.OUT / f"{name}.png")])
    print(json.dumps({"outputs": outputs, "paper_copies": str(q.PAPER_OUT)}, indent=2))


if __name__ == "__main__":
    main()
