#!/usr/bin/env python3
"""Self-play games between the exported (ONNX) networks, without LibTorch.

  .venv/bin/python tools/onnx_library.py --model models/1v1 --games 4000 --out runs/library_1v1
  ... --model models/1v1 --other models/4p    # a match: NET against NET
  ... --model models/1v1 --other heuristic    # or against the rule-based bot

The network plays its first choice, no search. The
rules come from the first model's model.json ("rules"). Games are written like
`catan_agent az-library`'s (seed + every move + the mover's win estimate, in
tenths of a percent), so `tools/library_tables.py` reads them. With --other the
two networks swap seats from game to game on the same boards; "a" (--model)
plays seat id % 2, and the score is printed. Matches are for two players.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["tools/onnx_library.cpp", "src/board.cpp", "src/game.cpp", "src/heuristic.cpp", "src/snapshot.cpp", "src/json.cpp"]


def engine() -> ctypes.CDLL:
    out = Path(tempfile.mkdtemp()) / "libonnxlibrary.so"
    subprocess.run(["c++", "-O3", "-std=c++20", "-fPIC", "-shared", f"-I{ROOT / 'include'}",
                    *[str(ROOT / s) for s in SOURCES], "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.lib_new.restype = ctypes.c_void_p
    for name in ("lib_free", "lib_reset", "lib_observe", "lib_forced", "lib_apply", "lib_winner", "lib_turn", "lib_vp"):
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    lib.lib_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.lib_observe.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    for name in ("lib_forced", "lib_heuristic", "lib_mover", "lib_winner", "lib_truncated", "lib_turn"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int]
    for name in ("lib_apply", "lib_vp", "lib_share"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.lib_share.restype = ctypes.c_float
    return lib


def session(folder: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder with model.onnx and model.json")
    parser.add_argument("--other", type=Path, default=None, help="a second network, or the word heuristic: play a match instead of self-play")
    parser.add_argument("--rules-from", type=Path, default=None, help="take the rules from this folder's model.json instead")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--first", type=int, default=0, help="id of the first game (to extend a library or split the work)")
    parser.add_argument("--out", type=Path, default=None, help="library folder; none: only print the score")
    parser.add_argument("--slots", type=int, default=64, help="games in progress at once")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    lib = engine()
    info = json.loads((args.model / "model.json").read_text())
    rules = json.loads((args.rules_from / "model.json").read_text())["rules"] if args.rules_from else info["rules"]
    players = rules["players"]
    if args.other and players != 2:
        parser.error("a match needs two-player rules: see --rules-from")
    if args.other and (args.first % 2 or args.games % 2 or args.games < 4):
        parser.error("a match plays every board from both seats: --first and --games must be even, --games at least 4")
    against_rules = str(args.other) == "heuristic"
    nets = [session(args.model, args.threads)] + ([session(args.other, args.threads)] if args.other and not against_rules else [])
    inputs = nets[0].get_inputs()[0].name
    names = [o.name for o in nets[0].get_outputs()]
    pool = lib.lib_new(args.slots, players, rules["victoryTarget"], rules["discardLimit"], rules["friendlyRobberVp"],
                       int(rules["domesticTrade"]))
    obs_size, actions = lib.lib_observation_size(), lib.lib_num_actions()
    observations = np.zeros((args.slots, obs_size), np.float32)
    legal = np.zeros((args.slots, actions), np.uint8)

    out = None
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "manifest.json").write_text(json.dumps({
            "rules": lib.lib_rules_version(), "checkpoint": info["checkpoint"], "step": info["step"],
            "models": [str(args.model)] + ([str(args.other)] if args.other else []), "search": {"simulations": 0},
            "game": {**rules, "maxTurns": 400, "bonusVp": 0}}, indent=1) + "\n")
        out = (args.out / f"games_{args.first:05d}.jsonl").open("w")

    pending = iter(range(args.first, args.first + args.games))
    live: dict[int, dict] = {}

    def start(slot: int) -> None:
        game = next(pending, None)
        if game is None:
            live.pop(slot, None)
            return
        # A match plays every board twice, once from each seat.
        board = game // 2 if args.other else game
        seed = (args.seed * 1_000_003 + board * 7919 + 1) % (1 << 52)
        lib.lib_reset(pool, slot, seed)
        live[slot] = {"id": game, "seed": seed, "actions": [], "value": [], "search": []}

    for slot in range(args.slots):
        start(slot)
    done, truncated, turns, began = 0, 0, 0, time.time()
    pair: dict[int, float] = {}
    while live:
        groups: list[list[int]] = [[] for _ in nets]
        for slot in list(live):
            # Forced moves, and the rule-based bot's, need no network.
            while slot in live:
                record = live[slot]
                forced = lib.lib_forced(pool, slot)
                if forced < 0 and against_rules and lib.lib_mover(pool, slot) % 2 != record["id"] % 2:
                    forced = lib.lib_heuristic(pool, slot)
                if forced < 0:
                    break
                record["actions"].append(forced)
                record["value"].append(-1)
                if lib.lib_apply(pool, slot, forced):
                    done, truncated, turns = close(lib, pool, slot, record, out, args, pair, done, truncated, turns)
                    start(slot)
            if slot not in live:
                continue
            mover = lib.lib_observe(pool, slot, observations[slot].ctypes.data, legal[slot].ctypes.data)
            net = 0 if len(nets) == 1 or mover % 2 == live[slot]["id"] % 2 else 1
            groups[net].append(slot)
        for net, slots in enumerate(groups):
            if not slots:
                continue
            result = dict(zip(names, nets[net].run(None, {inputs: observations[slots]})))
            logits = np.where(legal[slots] > 0, result["logits"], -np.inf)
            v = result["value_logits"]
            p = np.exp(v - v.max(1, keepdims=True))
            win = p[:, 0] / p.sum(1)
            for row, slot in enumerate(slots):
                action = int(logits[row].argmax())
                record = live[slot]
                record["actions"].append(action)
                record["value"].append(int(round(float(win[row]) * 1000)))
                if lib.lib_apply(pool, slot, action):
                    done, truncated, turns = close(lib, pool, slot, record, out, args, pair, done, truncated, turns)
                    start(slot)
    if out:
        out.close()
    seconds = time.time() - began
    print(f"{done} games in {seconds:.0f} s ({done / seconds:.1f}/s), {turns / done:.1f} turns, {truncated} at the turn limit")
    if args.other:
        # Both games of a board are one sample.
        scores = [s / 2 for s in pair.values()]
        mean = sum(scores) / len(scores)
        error = 1.96 * math.sqrt(sum((s - mean) ** 2 for s in scores) / (len(scores) - 1) / len(scores))
        print(json.dumps({"a": str(args.model), "b": str(args.other), "games": done, "a_win": round(mean, 4), "ci95": round(error, 4)}))
    lib.lib_free(pool)
    return 0


def close(lib, pool, slot, record, out, args, pair, done, truncated, turns):
    winner = lib.lib_winner(pool, slot)
    record["winner"] = winner
    record["search"] = [0 if v >= 0 else -1 for v in record["value"]]
    if out:
        out.write(json.dumps(record, separators=(",", ":")) + "\n")
    if args.other:
        won = lib.lib_share(pool, slot, record["id"] % 2)
        pair[record["id"] // 2] = pair.get(record["id"] // 2, 0.0) + won
    return done + 1, truncated + lib.lib_truncated(pool, slot), turns + lib.lib_turn(pool, slot)


if __name__ == "__main__":
    raise SystemExit(main())
