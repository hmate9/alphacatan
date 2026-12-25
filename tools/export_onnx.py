#!/usr/bin/env python3
"""Exports an AzNet checkpoint to ONNX (to run it without LibTorch).

  .venv/bin/python tools/export_onnx.py --checkpoint runs/alphazero/checkpoints/latest.pt \\
      --out runs/alphazero/onnx/model.onnx [--dump /tmp/d]

Input `obs` [B, 2977] float32; outputs `logits` [B, 326], `value_logits` [B, 4]
and `vp` [B, 4], exactly as AzNet's forward. With --dump (a prefix written by
`catan_agent az-dump`), the exported model is run with ONNX Runtime on those
real positions and compared with the C++ network's outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import az_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump", help="az-dump prefix to verify against")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    net = az_model.load_checkpoint(args.checkpoint).float().eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(2, az_model.OBS)
    with torch.no_grad():
        torch.onnx.export(net, (example,), str(out), input_names=["obs"], output_names=["logits", "value_logits", "vp"],
                          dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}, "value_logits": {0: "batch"}, "vp": {0: "batch"}},
                          opset_version=args.opset, dynamo=False)
    meta = json.loads(Path(args.checkpoint + ".json").read_text())
    info = {"checkpoint": args.checkpoint, "step": meta.get("state", {}).get("step", meta.get("step")),
            "network": meta.get("network"), "bytes": out.stat().st_size}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), step {info['step']}")

    if args.dump:
        import onnxruntime as ort

        obs = np.fromfile(args.dump + ".obs.f32", np.float32).reshape(-1, az_model.OBS)
        ref = np.fromfile(args.dump + ".ref.f32", np.float32).reshape(obs.shape[0], -1)
        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        logits, value_logits, vp = session.run(None, {"obs": obs})
        n = az_model.NUM_ACTIONS
        got = np.concatenate([logits, value_logits, vp], 1)
        ref = ref[:, :got.shape[1]]  # az-dump also writes the training-only roll head
        mask = ref > -1e8  # absent seats are -1e9 in both
        err = np.abs(got - ref)[mask]
        agree = (logits.argmax(1) == ref[:, :n].argmax(1)).mean()
        print(f"verify on {obs.shape[0]} positions: max abs error {err.max():.2e}, mean {err.mean():.2e}, "
              f"argmax agreement {100 * agree:.1f}%")
        if err.max() > 1e-2:
            print("ONNX model disagrees with the C++ network", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
