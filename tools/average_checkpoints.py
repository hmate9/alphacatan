#!/usr/bin/env python3
"""Averages the weights of several checkpoints of one network shape.

  python tools/average_checkpoints.py --out avg.pt runs/x/checkpoints/snapshots/step_0010*.pt

Snapshots from late in a run differ mostly by noise, and their average usually
plays better than any one of them (docs/training.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    metas = [json.loads(Path(p + ".json").read_text()) for p in args.checkpoints]
    if any(m["network"] != metas[0]["network"] for m in metas):
        parser.error("the checkpoints are not of one network shape")
    total: dict[str, np.ndarray] = {}
    for path in args.checkpoints:
        for name, value in checkpoint.read_tensors(path).items():
            if np.issubdtype(value.dtype, np.floating):
                total[name] = total.get(name, 0) + value.astype(np.float64)
    checkpoint.write_tensors(args.checkpoints[0], args.out, {name: value / len(metas) for name, value in total.items()})
    last = max(metas, key=lambda m: m.get("step", 0))
    Path(args.out + ".json").write_text(json.dumps({**last, "averaged": len(metas)}))
    print(f"wrote {args.out}: the average of {len(metas)} checkpoints")


if __name__ == "__main__":
    main()
