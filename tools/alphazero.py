#!/usr/bin/env python3
"""Build and launch the Catan AlphaZero trainer.

  ./alphazero.sh                                  # train forever in runs/alphazero
  ./alphazero.sh --run-dir runs/az_small --preset small --max-hours 24
  ./alphazero.sh --quick                          # tiny network on short games (pipeline check)
  ./alphazero.sh --build-only                     # only build build-az/catan_agent

Every option this script does not know is passed to `catan_agent az-train`
(for example --full-sims 64, --lr 3e-4); see docs/training.md. Running the same
command again resumes the run from its latest checkpoint.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_python(root: Path) -> str:
    if os.environ.get("CATAN_PYTHON"):
        return os.environ["CATAN_PYTHON"]
    for candidate in (root / ".venv/bin/python", root / ".deps/venv/bin/python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def torch_info(python: str) -> tuple[str, str, bool]:
    script = ("import os, torch;print(os.path.dirname(torch.__file__));"
              "print(torch.utils.cmake_prefix_path);print(int(torch.version.cuda is not None))")
    try:
        out = subprocess.run([python, "-c", script], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        sys.exit(f"PyTorch is required ({python}). Install it with `{python} -m pip install torch`, "
                 "or point CATAN_PYTHON at an interpreter that has it.")
    torch_dir, prefix, cuda = out.stdout.strip().splitlines()
    return torch_dir, prefix, cuda == "1"


def build(root: Path, build_dir: Path, python: str, jobs: int) -> Path:
    torch_dir, prefix, cuda = torch_info(python)
    args = ["cmake", "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -march=native", "-DCATAN_ENABLE_LTO=OFF"]
    compiler = os.environ.get("CXX") or (str(root / ".deps/compiler/c++")
                                         if (root / ".deps/compiler/c++").exists() else None)
    if compiler:
        args.append(f"-DCMAKE_CXX_COMPILER={compiler}")
    # A CUDA wheel links directly; find_package(Torch) would need the CUDA toolkit.
    if cuda and not shutil.which("nvcc"):
        args.append(f"-DCATAN_TORCH_ROOT={torch_dir}")
    else:
        args.append(f"-DCMAKE_PREFIX_PATH={prefix}")
    print(f"configuring {build_dir} ({'CUDA' if cuda else 'CPU'} PyTorch from {python})", flush=True)
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "catan_agent", "--parallel", str(jobs)],
                   check=True)
    return build_dir / "catan_agent"


def export_compiled(root: Path, binary: Path, run_dir: Path, passthrough: list[str]) -> Path:
    """Exports the run's network shape as an AOTInductor package (weights are
    passed at run time, so any checkpoint of the same shape works)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    package = run_dir / "compiled" / "model.pt2"
    package.parent.mkdir(parents=True, exist_ok=True)
    source = run_dir / "checkpoints/latest.pt"
    if not source.exists():
        source = run_dir / "compiled" / "initial.pt"
        source.parent.mkdir(parents=True, exist_ok=True)
        shape = [a for i, a in enumerate(passthrough)
                 if a in ("--preset", "--width", "--layers", "--heads", "--head-hidden")
                 or (i > 0 and passthrough[i - 1] in ("--preset", "--width", "--layers", "--heads", "--head-hidden"))]
        subprocess.run([str(binary), "az-init", "--out", str(source)] + shape, check=True)
    env = dict(os.environ)
    # No CUDA toolkit is needed: .deps/cuda-home assembles headers and libraries
    # from the PyTorch wheel (see docs/training.md, "Compiled inference").
    if (root / ".deps/cuda-home").exists():
        env.setdefault("CUDA_HOME", str(root / ".deps/cuda-home"))
    if (root / ".deps/inductor-cxx").exists():
        env.setdefault("CXX", str(root / ".deps/inductor-cxx"))
    print(f"exporting a compiled network from {source} to {package}", flush=True)
    subprocess.run([find_python(root), str(root / "tools/az_compile.py"), "export", "--checkpoint", str(source),
                    "--out", str(package)], check=True, env=env)
    return package


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=root / "runs/alphazero")
    parser.add_argument("--build-dir", type=Path, default=root / "build-az")
    parser.add_argument("--build-only", action="store_true", help="build catan_agent and stop")
    parser.add_argument("--no-build", action="store_true", help="reuse the existing build")
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("CATAN_BUILD_JOBS", "6")))
    parser.add_argument("--quick", action="store_true", help="tiny network on 6-bonus-VP games")
    parser.add_argument("--compile", action="store_true",
                        help="self-play through an AOTInductor-compiled network (about 2x evaluations/s)")
    args, passthrough = parser.parse_known_args()

    binary = args.build_dir / "catan_agent"
    if not args.no_build or not binary.exists():
        binary = build(root, args.build_dir, find_python(root), args.jobs)
    if args.build_only:
        print(f"built {binary}")
        return 0
    command = [str(binary), "az-train", "--run-dir", str(args.run_dir)]
    resuming = (args.run_dir / "config.json").exists()
    if args.quick and not resuming:
        command += ["--preset", "tiny", "--bonus-vp", "6", "--games-per-worker", "16", "--full-sims", "8", "--small-sims", "8",
                    "--eval-interval", "500", "--eval-seeds", "16", "--min-replay", "4000", "--log-interval", "15"]
    command += passthrough
    if args.compile:
        command += ["--compiled-model", str(export_compiled(root, binary, args.run_dir, passthrough))]
    print("$ " + " ".join(command), flush=True)
    trainer = subprocess.Popen(command)
    while True:
        try:
            return trainer.wait()
        except KeyboardInterrupt:
            print("\nwaiting for the trainer to checkpoint (Ctrl-C twice more to force)...", flush=True)


if __name__ == "__main__":
    sys.exit(main())
