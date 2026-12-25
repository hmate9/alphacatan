#!/usr/bin/env python3
"""Matches in the catanatron-agents fork (CarterLagasse/catanatron-agents).

Run with the fork's Python (.deps/agents-venv). Player specs:
  az:<checkpoint.pt>[:<sims>]   this repository's agent (in-process bridge, redacted view)
  heuristic                     this repository's rule-based bot
  jax:<path>                    the fork's JAX agents, greedy (e.g. jax:agents/psro-hard)
  AB:<depth>, F, R, W           Catanatron's bots

  .deps/agents-venv/bin/python tools/agents_eval.py --candidate az:models/4p/checkpoint.pt:0 --opponent AB:2 --players 4 --games 300
  .deps/agents-venv/bin/python tools/agents_eval.py --candidate az:models/4p/checkpoint.pt:0 --opponent jax:agents/psro-hard --players 2

The candidate takes one seat, --opponent fills the others. Parity is 1/players.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS_REPO = ROOT / ".deps/catanatron-agents"
sys.path.insert(0, str(ROOT / "tools"))

_CACHE = {}


def build_player(spec, color, args):
    if spec.startswith("az:") or spec == "heuristic":
        import catanatron_bridge as bridge

        if spec == "heuristic":
            kwargs = {"binary": args.binary, "agent": "heuristic", "device": "cpu"}
        else:
            parts = spec[3:].rsplit(":", 1)
            path, sims = (parts[0], int(parts[1])) if len(parts) == 2 and parts[1].isdigit() else (spec[3:], 0)
            kwargs = {"binary": args.binary, "checkpoint": path, "sims": sims, "device": "cpu"}
        key = ("az", json.dumps(kwargs, sort_keys=True))
        if key not in _CACHE:
            _CACHE[key] = bridge.make_in_process_player(kwargs)
        return _CACHE[key](color)
    if spec.startswith("jax:"):
        from catanatron.jax_rl.jax_player import JaxPlayer

        path = spec[4:]
        if not os.path.isabs(path):
            path = str(AGENTS_REPO / path)
        return JaxPlayer(color, path, greedy=True)
    code, _, param = spec.partition(":")
    if code == "AB":
        from catanatron.players.minimax import AlphaBetaPlayer

        return AlphaBetaPlayer(color, depth=int(param or 2))
    if code == "F":
        from catanatron.players.value import ValueFunctionPlayer

        return ValueFunctionPlayer(color)
    if code == "R":
        from catanatron.models.player import RandomPlayer

        return RandomPlayer(color)
    if code == "W":
        from catanatron.players.weighted_random import WeightedRandomPlayer

        return WeightedRandomPlayer(color)
    raise ValueError(f"unknown player spec {spec}")


def play(job):
    args, index = job
    from catanatron.game import Game
    from catanatron.models.player import Color

    colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE][: args.players]
    if "players" not in _CACHE:
        _CACHE["players"] = [build_player(args.candidate, colors[0], args)] + [
            build_player(args.opponent, c, args) for c in colors[1:]
        ]
    players = _CACHE["players"]
    for p in players:
        if hasattr(p, "reset_state"):
            p.reset_state()
    start = time.time()
    game = Game(players, seed=args.seed + index)
    winner = game.play()
    s = game.state
    vp = {c.value: s.player_state[f"P{s.color_to_index[c]}_ACTUAL_VICTORY_POINTS"] for c in colors}
    return {"index": index, "winner": winner.value if winner else None, "vp": vp, "turns": s.num_turns,
            "seat": s.colors.index(Color.RED), "seconds": time.time() - start}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--binary", default=str(ROOT / "build-az/catan_agent"))
    parser.add_argument("--output", default=str(ROOT / "runs/agents_eval/results.jsonl"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    start = time.time()
    results = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for r in pool.imap_unordered(play, [(args, i) for i in range(args.games)]):
            results.append(r)
            if not args.quiet:
                wins = sum(x["winner"] == "RED" for x in results)
                print(f"  {len(results):4d}/{args.games}: winner {r['winner']}, our VP {r['vp']['RED']}, "
                      f"{r['turns']} turns, {r['seconds']:.0f}s  (running {100 * wins / len(results):.1f}%)",
                      flush=True)
    n = len(results)
    wins = sum(r["winner"] == "RED" for r in results)
    rate = wins / max(1, n)
    # Wilson interval.
    z = 1.96
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    our_vp = sum(r["vp"]["RED"] for r in results) / n
    opp_vp = sum(sum(v for k, v in r["vp"].items() if k != "RED") / (args.players - 1) for r in results) / n
    summary = {"candidate": args.candidate, "opponent": args.opponent, "players": args.players, "games": n,
               "wins": wins, "winRate": rate, "low": center - half, "high": center + half,
               "draws": sum(r["winner"] is None for r in results), "candidateVp": our_vp, "opponentVp": opp_vp,
               "seed": args.seed, "minutes": (time.time() - start) / 60}
    print(f"{args.candidate} vs {args.players - 1}x {args.opponent} ({args.players}p): {wins}/{n} = {100 * rate:.1f}% "
          f"[{100 * summary['low']:.1f}-{100 * summary['high']:.1f}] (parity {100 / args.players:.0f}%), "
          f"VP {our_vp:.2f} vs {opp_vp:.2f}, draws {summary['draws']}, {summary['minutes']:.1f} min")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "a") as out:
        out.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
