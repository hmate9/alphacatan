#!/usr/bin/env python3
"""Checks the Catanatron bridge against Catanatron's full state.

  .deps/catanatron-venv/bin/python tools/test_catanatron_bridge.py --games 20

For random games it checks (1) that the card trackers never claim a card an
opponent lacks (and how much of each hand they know), and (2) the engine's legal actions, built from the snapshot, with Catanatron's
playable actions, at every decision. The one rule difference is left out of (2): Catanatron lets a player play road
building, year of plenty or monopoly before rolling, the engine only the knight.
"""
import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catanatron import Color, Game, RandomPlayer  # noqa: E402
from catanatron.serialization import client_view, map_from_json, state_to_json  # noqa: E402

import catanatron_bridge as bridge  # noqa: E402


def engine_actions_for(board, playable, colors, turn_player):
    """Which engine first-actions each playable Catanatron action corresponds to."""
    out = set()
    for color, kind, value in playable:
        if kind == "BUILD_SETTLEMENT": out.add(bridge.A_SETTLE + board.node_to_vertex[value])
        elif kind == "BUILD_CITY": out.add(bridge.A_CITY + board.node_to_vertex[value])
        elif kind == "BUILD_ROAD": out.add(bridge.A_ROAD + board.edge(value))
        elif kind == "MOVE_ROBBER": out.add(bridge.A_ROBBER + board.hex_of_coord[tuple(value[0])])
        elif kind == "ROLL": out.add(bridge.A_ROLL)
        elif kind == "END_TURN": out.add(bridge.A_END)
        elif kind == "BUY_DEVELOPMENT_CARD": out.add(bridge.A_BUY)
        elif kind == "PLAY_KNIGHT_CARD": out.add(bridge.A_KNIGHT)
        elif kind == "PLAY_ROAD_BUILDING": out.add(bridge.A_RB)
        elif kind == "PLAY_YEAR_OF_PLENTY": out.add(bridge.A_YOP)
        elif kind == "PLAY_MONOPOLY": out.add(bridge.A_MONO)
        elif kind == "DISCARD_RESOURCE": out.add(bridge.A_DISCARD + bridge.RES_INDEX[value])
        elif kind == "MARITIME_TRADE":
            give = bridge.RES_INDEX[next(r for r in value[:-1] if r)]
            get = bridge.RES_INDEX[value[-1]]
            out.add(bridge.A_TRADE + give * 4 + (get if get < give else get - 1))
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--binary", default=str(root / "build-az/catan_agent"))
    args = parser.parse_args()
    topology = json.loads(subprocess.run([args.binary, "topology"], capture_output=True, text=True, check=True).stdout)
    engine = subprocess.Popen([args.binary, "bridge", "--agent", "random", "--device", "cpu"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    stats = Counter()
    errors = Counter()
    for g in range(args.games):
        random.seed(g)
        colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
        game = Game([RandomPlayer(c) for c in colors], seed=g)
        board = None
        while game.winning_color() is None and game.state.num_turns < 1000:
            color = game.state.current_color()
            doc = state_to_json(game)
            if board is None:
                board = bridge.Board(map_from_json(doc["map"]), topology)
            # The in-process view must equal Catanatron's own redacted view.
            mine = bridge.view_from_game(game, color.value)
            ref = client_view(doc, color)
            for key in mine:
                stats["view_fields"] += 1
                if json.loads(json.dumps(mine[key])) != json.loads(json.dumps(ref[key] if key != "board" else
                        {k: ref["board"][k] for k in mine["board"]})):
                    errors[f"view field {key} differs"] += 1
            view = client_view(doc, color)
            playable = [[a.color.value, a.action_type.value, bridge_plain(a.value)] for a in game.playable_actions]
            snap, me = bridge.snapshot(board, view, color.value)
            # (1) hand tracking
            for i, c in enumerate(view["colors"]):
                if i == me:
                    continue
                true = [doc["player_state"][f"P{i}_{r}_IN_HAND"] for r in bridge.RESOURCES]
                entry = snap["playerState"][i]
                bought = snap["devTurns"][i]
                if len(bought) != entry["devCount"] or bought != sorted(bought) or any(t > snap["turn"] for t in bought):
                    errors["development card ages do not fit the hand"] += 1
                stats["hands"] += 1
                stats["cards"] += sum(true)
                stats["cards_known"] += sum(entry["known"])
                stats["hands_known"] += sum(entry["known"]) == sum(true)
                if entry["cards"] != sum(true) or any(k > t for k, t in zip(entry["known"], true)):
                    errors["tracker claims a card the opponent lacks"] += 1
                if any(p > k for p, k in zip(entry["publicKnown"], entry["known"])):
                    errors["public tracker knows more than this seat"] += 1
            # (2) legality
            engine.stdin.write(json.dumps({"snapshot": snap, "observer": me}) + "\n")
            engine.stdin.flush()
            answer = json.loads(engine.stdout.readline())
            if "error" in answer:
                errors[answer["error"][:60]] += 1
            else:
                ours = set(answer["legal"])
                theirs = engine_actions_for(board, playable, view["colors"], snap["turnPlayer"])
                if snap["phase"] == "pre_roll":
                    theirs -= {bridge.A_RB, bridge.A_YOP, bridge.A_MONO}
                stats["decisions"] += 1
                if ours != theirs:
                    stats["legal_mismatch"] += 1
                    key = (view["current_prompt"], tuple(sorted(bridge_name(a) for a in ours - theirs)),
                           tuple(sorted(bridge_name(a) for a in theirs - ours)))
                    errors[str(key)[:160]] += 1
            game.play_tick()
    print(dict(stats))
    print(f"opponent hands fully known {100 * stats['hands_known'] / max(1, stats['hands']):.1f}%, "
          f"cards known {100 * stats['cards_known'] / max(1, stats['cards']):.1f}%, "
          f"legal-set mismatches {stats['legal_mismatch']}/{stats['decisions']}")
    for key, count in errors.most_common(15):
        print(f"  {count:6d}  {key}")


def bridge_plain(v):
    if hasattr(v, "value") and not isinstance(v, (str, int)):
        return v.value
    if isinstance(v, (list, tuple)):
        return [bridge_plain(x) for x in v]
    return v


def bridge_name(a):
    if a < bridge.A_CITY: return "settle"
    if a < bridge.A_ROAD: return "city"
    if a < bridge.A_ROBBER: return "road"
    if a < bridge.A_STEAL: return "robber"
    names = {bridge.A_ROLL: "roll", bridge.A_END: "end", bridge.A_BUY: "buy", bridge.A_KNIGHT: "knight",
             bridge.A_RB: "rb", bridge.A_YOP: "yop", bridge.A_MONO: "mono"}
    if a in names: return names[a]
    if a < bridge.A_TRADE: return "choose"
    if a < bridge.A_DISCARD: return "trade"
    return "discard"


if __name__ == "__main__":
    main()
