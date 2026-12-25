#!/usr/bin/env python3
"""Evaluate this repository's agent against Catanatron's bots.

  .deps/catanatron-venv/bin/python tools/catanatron_eval.py \\
      --checkpoint models/4p/checkpoint.pt --sims 64 --opponent AB --games 40 --workers 6

The agent takes one seat against three copies of --opponent (any Catanatron
player spec: AB, AB:3, F, M:100, G, R, ...), on Catanatron's own rules and
boards, seeing only what a player at the table would (Catanatron's redacted
per-seat view). 25% is parity in four-player games. --agent heuristic plays
this repository's rule-based bot instead of a network, and --baseline SPEC
seats a Catanatron bot in the candidate's chair (e.g. --baseline AB measures
AB against itself, a sanity check that should land near 25%).

--duel plays one against one on the 1v1 network's rules instead: 15 points,
discards above 9 cards, no robber next to a player with fewer than 3 points.
Then 50% is parity.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_PLAYERS = {}
DUEL_RULES = {"victoryTarget": 15, "discardLimit": 9, "friendlyRobberVp": 3}


def _candidate_spec(args):
    if args.baseline:
        return args.baseline
    return f"AZ:timeout_ms={args.timeout_ms}"


def _setup(args):
    import catanatron.players  # noqa: F401  (registers the built-in bots)
    from catanatron.registry import REGISTRY

    if not args.baseline:
        command = [sys.executable, "-I", str(ROOT / "tools/catanatron_bridge.py"), "--binary", args.binary,
                   "--search", args.search, "--device", args.device]
        command += [] if args.sims is None else ["--sims", str(args.sims)]
        if args.duel:
            command += ["--rules", json.dumps(DUEL_RULES, separators=(",", ":"))]
        command += ["--checkpoint", args.checkpoint] if args.checkpoint else ["--agent", args.agent]
        REGISTRY.register_source("exec:" + shlex.join(command), name="AZ")


def _play(job):
    args, index = job
    from catanatron import Color, Game
    from catanatron.registry import REGISTRY

    colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE][: 2 if args.duel else 4]
    # The candidate is always RED; Catanatron shuffles the seating order itself,
    # and reusing the player objects keeps one bridge process per worker.
    if "players" not in _PLAYERS:
        _PLAYERS["players"] = [REGISTRY.build(_candidate_spec(args), colors[0])] + [
            REGISTRY.build(args.opponent, c) for c in colors[1:]
        ]
    players = _PLAYERS["players"]
    for p in players:
        p.reset_state() if hasattr(p, "reset_state") else None
    rules = {"vps_to_win": 15, "discard_limit": 9, "friendly_robber": True} if args.duel else {}
    game = Game(players, seed=args.seed + index, **rules)
    start = time.time()
    winner = game.play()
    state = game.state
    vp = {c.value: state.player_state[f"P{state.color_to_index[c]}_ACTUAL_VICTORY_POINTS"] for c in colors}
    seat = state.colors.index(Color.RED)
    return {"index": index, "winner": winner.value if winner else None, "vp": vp, "turns": state.num_turns,
            "seat": seat, "seconds": time.time() - start}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint")
    parser.add_argument("--agent", default="heuristic")
    parser.add_argument("--baseline", help="seat this Catanatron spec as the candidate instead")
    parser.add_argument("--sims", type=int, help="worlds (rollouts) or simulations (tree) per move, 0 = the network alone; "
                                                 "default 256 or 64")
    parser.add_argument("--search", default="auto", choices=["auto", "rollouts", "tree"], help="rollouts, tree, or auto: rollouts with --duel, tree without")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opponent", default="AB")
    parser.add_argument("--duel", action="store_true", help="one against one, the 1v1 network's rules")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--timeout-ms", type=int, default=60000)
    parser.add_argument("--binary", default=str(ROOT / "build-az/catan_agent"))
    parser.add_argument("--output", help="append a JSON summary line to this file")
    args = parser.parse_args()
    if args.search == "rollouts" and not args.duel:
        parser.error("--search rollouts plays one against one only: add --duel")

    _setup(args)
    start = time.time()
    results = []
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, initializer=_setup, initargs=(args,)) as pool:
        for result in pool.imap_unordered(_play, [(args, i) for i in range(args.games)]):
            results.append(result)
            wins = sum(r["winner"] == "RED" for r in results)
            print(f"  game {len(results):3d}/{args.games}: winner {result['winner']}, our VP {result['vp']['RED']}, "
                  f"seat {result['seat']}, {result['turns']} turns, {result['seconds']:.0f}s "
                  f"(running win rate {100 * wins / len(results):.1f}%)", flush=True)
    n = len(results)
    others = 1 if args.duel else 3
    wins = sum(r["winner"] == "RED" for r in results)
    rate = wins / max(1, n)
    ci = 1.96 * math.sqrt(max(rate * (1 - rate), 1e-9) / max(1, n))
    our_vp = sum(r["vp"]["RED"] for r in results) / max(1, n)
    opp_vp = sum(sum(v for k, v in r["vp"].items() if k != "RED") / others for r in results) / max(1, n)
    unfinished = sum(r["winner"] is None for r in results)
    effort = f"{args.search} search" + ("" if args.sims is None else f", {args.sims} sims")
    label = args.baseline or (f"az:{args.checkpoint} ({effort})" if args.checkpoint else args.agent)
    summary = {"candidate": label, "opponent": args.opponent, "games": n, "wins": wins, "winRate": rate,
               "ci95": ci, "candidateVp": our_vp, "opponentVp": opp_vp, "unfinished": unfinished,
               "minutes": (time.time() - start) / 60}
    print(f"{label} vs {others}x {args.opponent}: won {wins}/{n} = {100 * rate:.1f}% +/- {100 * ci:.1f} "
          f"(parity {50 if args.duel else 25}%), VP {our_vp:.2f} vs {opp_vp:.2f}, unfinished {unfinished}, "
          f"{summary['minutes']:.1f} min")
    if args.output:
        with open(args.output, "a") as out:
            out.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
