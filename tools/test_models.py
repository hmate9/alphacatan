#!/usr/bin/env python3
"""Checks that every network in models/ gives the same answers from its
checkpoint in C++, its checkpoint in Python (az_model.py) and its ONNX file.

  .venv/bin/python tools/test_models.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import az_model

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build-az/catan_agent"


def main() -> int:
    failed = False
    for folder in sorted(p.parent for p in (ROOT / "models").glob("*/checkpoint.pt")):
        with tempfile.TemporaryDirectory() as temp:
            prefix = str(Path(temp) / "dump")
            subprocess.run([str(BINARY), "az-dump", "--checkpoint", str(folder / "checkpoint.pt"), "--out", prefix],
                           check=True, stdout=subprocess.DEVNULL)
            positions = np.fromfile(prefix + ".obs.f32", np.float32).reshape(-1, az_model.OBS)
            cpp = np.fromfile(prefix + ".ref.f32", np.float32).reshape(len(positions), -1)
        onnx = np.concatenate(ort.InferenceSession(str(folder / "model.onnx")).run(None, {"obs": positions}), 1)
        with torch.no_grad():
            python = torch.cat(az_model.load_checkpoint(folder / "checkpoint.pt")(torch.from_numpy(positions))[:3], 1).numpy()
        cpp = cpp[:, :onnx.shape[1]]  # az-dump also writes the training-only roll head
        used = cpp > -1e8  # seats nobody sits in are -1e9
        errors = {name: float(np.abs(out - cpp)[used].max()) for name, out in (("ONNX", onnx), ("Python", python))}
        ok = max(errors.values()) < 1e-3
        failed |= not ok
        print(f"{folder.name}: {len(positions)} positions, largest difference to C++: "
              + ", ".join(f"{name} {error:.1e}" for name, error in errors.items()) + ("" if ok else "  FAILED"))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
