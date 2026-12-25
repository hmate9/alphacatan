#!/usr/bin/env python3
"""Rebuilds a C++ checkpoint from an exported network (tools/export_onnx.py), for
machines that have the ONNX file but not the run directory.

  build-az/catan_agent az-init --preset small --out init.pt
  python tools/onnx_to_checkpoint.py --onnx models/4p/model.onnx --template init.pt --out net.pt

The template (az-init, the same shape) supplies the archive layout. Heads the
export leaves out (hidden cards, final board, dice) keep the template's random
weights: good for playing, search and measurements of policy and value, not for
`--value-luck-head` or for resuming those losses.
"""
import argparse
import shutil

import onnx
import torch
from onnx import numpy_helper

import checkpoint

UNEXPORTED = ("hidden.", "roll_", "future_")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    graph = onnx.load(args.onnx).graph
    values = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in graph.initializer}
    params = {name: torch.from_numpy(value) for name, value in checkpoint.read_tensors(args.template).items()}
    relation = params.pop("relation")
    params.pop("edge_ends")

    found = {name: value for name, value in values.items() if name in params}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    # Linear layers on 3-D inputs export as MatMul (weight transposed, renamed) + Add (bias).
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in values:
            continue
        for add in consumers[node.output[0]]:
            for name in add.input:
                if add.op_type == "Add" and name.endswith(".bias") and name in params:
                    found[name[:-len("bias")] + "weight"] = values[node.input[1]].T
    # Folded constants: the relation bias spread over token pairs, and the path embedding.
    for name, value in values.items():
        if name in params:
            continue
        if value.dim() == 4:
            table = torch.zeros_like(params["relation_bias"])
            for kind in relation.unique().tolist():
                table[kind] = value[0][:, relation == kind].mean(1)
            spread = table[relation].permute(2, 0, 1)[None]
            assert torch.allclose(spread, value, atol=1e-6), "relation bias does not fit the board relations"
            found["relation_bias"] = table
        elif tuple(value.shape) == tuple(params["edge_embed"].shape):
            found["edge_embed"] = value

    missing = [name for name in params if name not in found and not name.startswith(UNEXPORTED)]
    # Networks from before the pooled value branch have none of it; a new branch adds nothing (its output is zero).
    pooled = [name for name in params if name.startswith("pool_")]
    if not any(name in found for name in pooled):
        assert not params["pool_value.weight"].any() and not params["pool_vp.weight"].any(), "use a fresh az-init template"
        missing = [name for name in missing if name not in pooled]
    if missing:
        raise SystemExit(f"not in the export: {missing}")
    checkpoint.write_tensors(args.template, args.out, {name: value.numpy() for name, value in found.items()})
    shutil.copy(args.template + ".json", args.out + ".json")
    print(f"wrote {args.out}: {len(found)} tensors from the export")


if __name__ == "__main__":
    main()
