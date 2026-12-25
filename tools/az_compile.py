#!/usr/bin/env python3
"""Profile, compile and export the network for faster inference.

  python tools/az_compile.py profile --checkpoint A.pt            # kernel time breakdown (torch.profiler)
  python tools/az_compile.py bench --checkpoint A.pt              # eager vs torch.compile throughput
  python tools/az_compile.py export --checkpoint A.pt --out A.pt2 # AOTInductor package for the C++ evaluator
  python tools/az_compile.py check --checkpoint A.pt --dump D     # Python mirror vs `catan_agent az-dump`

Use the PyTorch the C++ build links against (.venv).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import az_model  # noqa: E402

DEVICE = "cuda"


def random_obs(batch, dump=None):
    if dump:
        obs = np.fromfile(dump + ".obs.f32", np.float32).reshape(-1, az_model.OBS)
        reps = (batch + len(obs) - 1) // len(obs)
        return torch.from_numpy(np.tile(obs, (reps, 1))[:batch]).to(DEVICE)
    obs = torch.rand(batch, az_model.OBS, device=DEVICE)
    obs[:, az_model.GLOBAL_OFF + 12:az_model.GLOBAL_OFF + 15] = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
    return obs


def timed(fn, obs, reps=50):
    for _ in range(5):
        fn(obs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn(obs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps


def variants(net, which):
    bf16 = az_model.AzNet(net.width, net.layers, net.heads, 4, net.other[0].out_features).to(DEVICE)
    bf16.load_state_dict(net.state_dict())
    bf16 = bf16.to(torch.bfloat16).eval()

    def eager_autocast(obs):  # what the C++ evaluator does today
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return net(obs)

    def eager_bf16(obs):  # weights kept in bf16: no per-call casts
        with torch.no_grad():
            return bf16(obs.to(torch.bfloat16))

    out = {"eager, autocast (current)": eager_autocast, "eager, bf16 weights": eager_bf16}
    if which in ("all", "compile"):
        # max-autotune's GEMM search needs more SMs than consumer cards have.
        compiled = torch.compile(bf16, dynamic=False)

        def compiled_fn(obs):
            with torch.no_grad():
                return compiled(obs.to(torch.bfloat16))

        out["torch.compile (inductor), bf16"] = compiled_fn
    return out


def cmd_bench(args):
    net = az_model.load_checkpoint(args.checkpoint, DEVICE)
    fns = variants(net, "all")
    print(f"{'variant':38s}" + "".join(f"{f'b={b}':>14s}" for b in args.batches))
    for name, fn in fns.items():
        row = f"{name:38s}"
        for b in args.batches:
            obs = random_obs(b, args.dump)
            seconds = timed(fn, obs)
            row += f"{b / seconds / 1000:9.1f}k/s{1000 * seconds:5.1f}"[:14].rjust(14)
        print(row, flush=True)
    print("(evaluations per second; numbers after k/s are ms per batch)")


def cmd_profile(args):
    from torch.profiler import ProfilerActivity, profile

    net = az_model.load_checkpoint(args.checkpoint, DEVICE)
    for name, fn in variants(net, "eager").items():
        obs = random_obs(args.batch, args.dump)
        timed(fn, obs, reps=10)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(20):
                fn(obs)
            torch.cuda.synchronize()
        events = prof.key_averages()
        total = sum(e.self_device_time_total for e in events)
        kernels = sum(e.count for e in events if e.self_device_time_total > 0 and e.device_type.name == "CUDA")
        print(f"\n== {name}, batch {args.batch}: {total / 20 / 1000:.2f} ms GPU per forward, "
              f"{kernels / 20:.0f} kernels per forward")
        rows = sorted((e for e in events if e.self_device_time_total > 0), key=lambda e: -e.self_device_time_total)
        for e in rows[:args.top]:
            print(f"  {100 * e.self_device_time_total / total:5.1f}%  {e.self_device_time_total / 20:8.1f} us  "
                  f"x{e.count // 20:<4d} {e.key[:90]}")


def cmd_check(args):
    net = az_model.load_checkpoint(args.checkpoint, "cpu")
    obs = torch.from_numpy(np.fromfile(args.dump + ".obs.f32", np.float32).reshape(-1, az_model.OBS))
    ref = torch.from_numpy(np.fromfile(args.dump + ".ref.f32", np.float32).reshape(obs.shape[0], -1))
    with torch.no_grad():
        mine = torch.cat(net(obs, roll=True), 1)
    finite = ref.abs() < 1e8
    print(f"max |python - c++| = {(mine - ref)[finite].abs().max().item():.2e} over {obs.shape[0]} positions")


class WeightsAsInputs(torch.nn.Module):
    """forward(obs, *weights): the network with its float weights as inputs, so a
    compiled model can never bake them in; the C++ evaluator passes the current
    weights (bf16, in WEIGHT_NAMES order) on every call."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.names = [n for n, _ in net.named_parameters()]

    def forward(self, obs, *weights):
        # Four outputs: logits, win logits, VP, and the roll head.
        return torch.func.functional_call(self.net, dict(zip(self.names, weights)), (obs,), {"roll": True})


def cmd_export(args):
    net = az_model.load_checkpoint(args.checkpoint, DEVICE).to(torch.bfloat16)
    wrapper = WeightsAsInputs(net).eval()
    weights = tuple(p.detach() for _, p in net.named_parameters())
    example = random_obs(args.batches[0]).to(torch.bfloat16)
    batch = torch.export.Dim("batch", min=1, max=4096)
    # forward(obs, *weights): export sees two arguments, obs and the weights tuple.
    dynamic = ({0: batch}, tuple(None for _ in weights))
    with torch.no_grad():
        program = torch.export.export(wrapper, (example,) + weights, dynamic_shapes=dynamic)
        options = {
            "max_autotune": args.autotune,
            # Read by the C++ evaluator: which weight goes in which input slot.
            "aot_inductor.metadata": {"weight_names": ",".join(wrapper.names)},
        }
        path = torch._inductor.aoti_compile_and_package(program, package_path=args.out, inductor_configs=options)
    print(f"wrote {path} ({len(wrapper.names)} weight inputs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["bench", "profile", "export", "check"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dump", help="prefix written by `catan_agent az-dump` (real positions)")
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--top", type=int, default=18)
    parser.add_argument("--out", default="model.pt2")
    parser.add_argument("--autotune", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"bench": cmd_bench, "profile": cmd_profile, "export": cmd_export, "check": cmd_check}[args.command](args)


if __name__ == "__main__":
    main()
