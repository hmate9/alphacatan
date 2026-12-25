#!/usr/bin/env python3
"""Benchmarks a training snapshot against the outside bots and appends the
result to <run>/external_eval.jsonl, which the dashboard plots.

  python3 tools/external_eval.py --run-dir runs/alphazero --step 215000 \\
      --checkpoint runs/alphazero/checkpoints/snapshots/step_00215000.pt
  python3 tools/external_eval.py --run-dir runs/alphazero --backfill 25000   # every 25k-step snapshot not yet done

The trainer starts this after each evaluation (--external-eval). Matches:
  catanatron_ab  one seat vs three Catanatron AlphaBeta bots (AB, depth 2), in
                 Catanatron's own engine (parity 25%)
  psro_hard      1v1 vs catanatron-agents' best published agent (psro-hard,
                 greedy), in that fork's engine (parity 50%)
Our agent plays its raw policy (no search) through the bridge, on Catanatron's
redacted per-seat view; trades between players are off in both engines. Runs
hold a lock on the run directory, so a run that finds another in progress skips
(the trainer's next evaluation picks up the newer snapshot).
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MATCHES = {
    "catanatron_ab": {
        "python": ".deps/catanatron-venv/bin/python",
        "args": lambda a, ckpt, out: ["tools/catanatron_eval.py", "--checkpoint", ckpt, "--sims", str(a.sims),
                                      "--device", "cpu", "--opponent", "AB", "--games", str(a.games),
                                      "--workers", str(a.workers), "--seed", "1000", "--binary", a.binary,
                                      "--output", out],
        "players": 4,
    },
    "psro_hard": {
        "python": ".deps/agents-venv/bin/python",
        "args": lambda a, ckpt, out: ["tools/agents_eval.py", "--candidate", f"az:{ckpt}:{a.sims}",
                                      "--opponent", "jax:agents/psro-hard", "--players", "2",
                                      "--games", str(a.games), "--workers", str(a.workers), "--seed", "0",
                                      "--binary", a.binary, "--output", out, "--quiet"],
        "players": 2,
    },
}


def wilson(wins: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def run_match(name: str, args, checkpoint: str) -> dict:
    match = MATCHES[name]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as handle:
        out = handle.name
    command = [str(ROOT / match["python"]), "-I", *match["args"](args, checkpoint, out)]
    start = time.time()
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    lines = Path(out).read_text().splitlines()
    Path(out).unlink(missing_ok=True)
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"{name} failed ({proc.returncode}): {proc.stderr[-2000:]}")
    s = json.loads(lines[-1])
    low, high = wilson(s["wins"], s["games"])
    return {"games": s["games"], "wins": s["wins"], "winRate": s["winRate"], "low": low, "high": high,
            "parity": 1 / match["players"], "players": match["players"], "candidateVp": s["candidateVp"],
            "opponentVp": s["opponentVp"], "seconds": time.time() - start}


def evaluate(args, step: int, checkpoint: str, out_path: Path) -> None:
    record = {"step": step, "checkpoint": checkpoint, "sims": args.sims, "results": {}}
    for name in args.matches.split(","):
        try:
            result = run_match(name, args, checkpoint)
        except Exception as error:  # keep the other match
            print(f"external eval @ {step}: {error}", file=sys.stderr, flush=True)
            continue
        record["results"][name] = result
        print(f"external eval @ {step}: {name} {100 * result['winRate']:.1f}% "
              f"[{100 * result['low']:.0f}-{100 * result['high']:.0f}] over {result['games']} games "
              f"(parity {100 * result['parity']:.0f}%), VP {result['candidateVp']:.1f} vs {result['opponentVp']:.1f}, "
              f"{result['seconds']:.0f}s", flush=True)
    if not record["results"]:
        return
    record["time"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(out_path, "a") as out:
        out.write(json.dumps(record) + "\n")


def done_steps(out_path: Path) -> set[int]:
    if not out_path.exists():
        return set()
    steps = set()
    for line in out_path.read_text().splitlines():
        try:
            steps.add(int(json.loads(line)["step"]))
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--backfill", type=int, default=0, help="evaluate every snapshot at this step spacing")
    parser.add_argument("--matches", default="catanatron_ab,psro_hard")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sims", type=int, default=0)
    parser.add_argument("--binary", default=str(ROOT / "build-az/catan_agent"))
    parser.add_argument("--wait", action="store_true", help="wait for a run in progress instead of skipping")
    args = parser.parse_args()

    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    out_path = run / "external_eval.jsonl"
    lock = open(run / "external_eval.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
    except BlockingIOError:
        print(f"external eval @ {args.step}: another run in progress, skipping", flush=True)
        return 0

    if args.backfill:
        done = done_steps(out_path)
        for path in sorted((run / "checkpoints/snapshots").glob("step_*.pt")):
            step = int(re.search(r"step_(\d+)", path.name).group(1))
            if step > 0 and step % args.backfill == 0 and step not in done:
                evaluate(args, step, str(path), out_path)
        return 0
    if args.step is None or not args.checkpoint:
        parser.error("--step and --checkpoint are required without --backfill")
    if args.step in done_steps(out_path):
        return 0
    evaluate(args, args.step, args.checkpoint, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
