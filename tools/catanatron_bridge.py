#!/usr/bin/env python3
"""Plays this repository's agent inside Catanatron, over Catanatron's stdio bot protocol.

    catanatron-play --bot "AZ=exec:python3 tools/catanatron_bridge.py --checkpoint A.pt --sims 64" \\
        --players AZ:timeout_ms=20000,AB,AB,AB --num 20

Run it with the Python that has Catanatron installed (tools/catanatron_eval.py
does all of this). Per decision it:

1. maps Catanatron's tiles, nodes and edges onto this engine's board (tile
   (x, y, z) is hex (q=x, r=z); corners N, NE, SE, S, SW, NW are 0-5);
2. keeps the same card tracker as the engine from the action log (Catanatron
   only reveals opponents' hand sizes): the cards each opponent holds for
   certain, from production, builds, trades, discards, monopolies and the
   steals this seat made. A steal it did not see takes one certain card of each
   type off the victim's tracker, since any of them may be the one taken; the
   rest of the hand counts as unknown. A second tracker that sees no steal at
   all stands for common knowledge;
3. sends a snapshot to `catan_agent bridge`, which searches and answers with
   engine actions, and translates those back into one of the playable actions.

The engine plays only the knight before rolling, so the agent never plays road
building, year of plenty or monopoly then (Catanatron allows them, and its bots
still play them).

Diagnostics go to stderr; stdout carries only protocol replies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

RESOURCES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]
RES_INDEX = {r: i for i, r in enumerate(RESOURCES)}
# This engine's development card order.
DEV_ORDER = ["KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY"]
CORNER = {"NORTH": 0, "NORTHEAST": 1, "SOUTHEAST": 2, "SOUTH": 3, "SOUTHWEST": 4, "NORTHWEST": 5}
COSTS = {"SETTLEMENT": [1, 1, 1, 1, 0], "CITY": [0, 0, 0, 2, 3], "ROAD": [1, 1, 0, 0, 0], "DEV": [0, 0, 1, 1, 1]}

# Engine action ids (include/catan/game.hpp).
A_SETTLE, A_CITY, A_ROAD, A_ROBBER = 0, 54, 108, 180
A_STEAL = A_ROBBER + 19
A_ROLL = A_STEAL + 3
A_END, A_BUY, A_KNIGHT, A_RB, A_YOP, A_MONO = range(A_ROLL + 1, A_ROLL + 7)
A_CHOOSE = A_MONO + 1
A_TRADE = A_CHOOSE + 5
A_DISCARD = A_TRADE + 20


def log(*parts):
    print("[catanatron_bridge]", *parts, file=sys.stderr, flush=True)


class Board:
    """Catanatron map <-> engine topology."""

    def __init__(self, catan_map, topology):
        self.map = catan_map
        hex_of = {(h["q"], h["r"]): i for i, h in enumerate(topology["hexes"])}
        self.node_to_vertex = {}
        self.hex_of_coord = {}
        self.terrain = [5] * 19
        self.number = [0] * 19
        self.tile_nodes = {}  # coordinate -> node ids
        for coord, tile in self.map.land_tiles.items():
            h = hex_of[(coord[0], coord[2])]
            self.hex_of_coord[tuple(coord)] = h
            self.terrain[h] = 5 if tile.resource is None else RES_INDEX[tile.resource]
            self.number[h] = tile.number or 0
            self.tile_nodes[tuple(coord)] = list(tile.nodes.values())
            for ref, node in tile.nodes.items():
                vertex = topology["hexes"][h]["corners"][CORNER[ref.value]]
                if self.node_to_vertex.setdefault(node, vertex) != vertex:
                    raise RuntimeError("inconsistent board mapping")
        self.coord_of_hex = {h: c for c, h in self.hex_of_coord.items()}
        self.edge_of_pair = {tuple(sorted(e)): i for i, e in enumerate(topology["edges"])}
        self.vertex_port = [-1] * 54
        for resource, nodes in self.map.port_nodes.items():
            for node in nodes:
                self.vertex_port[self.node_to_vertex[node]] = 5 if resource is None else RES_INDEX[resource]
        self.tile_resource = {tuple(c): t.resource for c, t in self.map.land_tiles.items()}
        self.tile_number = {tuple(c): t.number for c, t in self.map.land_tiles.items()}

    def edge(self, nodes):
        return self.edge_of_pair[tuple(sorted(self.node_to_vertex[n] for n in nodes))]


class Tracker:
    """Replays the action log into card trackers: lower bounds on every hand.

    `view` is what the observing seat knows; `public` is what an onlooker who
    saw no steal knows. Both only ever claim cards the player really holds.
    """

    def __init__(self, board: Board, colors):
        self.board = board
        self.colors = colors
        self.view = {c: [0] * 5 for c in colors}
        self.public = {c: [0] * 5 for c in colors}
        self.bank = [19] * 5
        self.buildings = {}  # node -> (color, type)
        self.robber = next(c for c, r in board.tile_resource.items() if r is None)
        self.settlements_built = 0
        self.roads_built = 0
        self.free_roads = {}
        self.last_roll = 0
        self.turn = 0
        self.dev_turns = {c: [] for c in colors}  # when each unplayed development card was bought, oldest first

    def _trackers(self, color):
        return self.view[color], self.public[color]

    def gain(self, color, r, k=1):
        for known in self._trackers(color):
            known[r] += k
        self.bank[r] -= k

    def spend(self, color, r, k=1):
        # Certain cards first; the rest were among the unknown ones.
        for known in self._trackers(color):
            known[r] = max(0, known[r] - k)
        self.bank[r] += k

    def pay(self, color, cost):
        for r, k in enumerate(cost):
            if k:
                self.spend(color, r, k)

    @staticmethod
    def blur(known):
        """The player lost one card that could be any of the certain ones."""
        for i in range(5):
            known[i] = max(0, known[i] - 1)

    def steal(self, thief, victim, r):
        self.blur(self.public[victim])
        if r is None:
            self.blur(self.view[victim])
        else:  # this seat's own steal
            self.view[victim][r] = max(0, self.view[victim][r] - 1)
            self.view[thief][r] += 1

    def replay(self, records, me):
        n = len(self.colors)
        for action, result in records:
            color, kind, value = action
            if kind.startswith("PLAY_"):  # which card it was is hidden: take the newest playable one, as the engine does
                held = self.dev_turns[color]
                playable = [i for i, bought in enumerate(held) if bought < self.turn]
                if held:
                    held.pop(playable[-1] if playable else 0)
            if kind == "BUILD_SETTLEMENT":
                initial = self.settlements_built < 2 * n
                self.settlements_built += 1
                self.buildings[value] = (color, "SETTLEMENT")
                if not initial:
                    self.pay(color, COSTS["SETTLEMENT"])
                elif self.settlements_built > n:  # second initial settlement pays out
                    for coord, nodes in self.board.tile_nodes.items():
                        res = self.board.tile_resource[coord]
                        if value in nodes and res is not None:
                            self.gain(color, RES_INDEX[res])
            elif kind == "BUILD_ROAD":
                initial = self.roads_built < 2 * n
                self.roads_built += 1
                if self.free_roads.get(color, 0) > 0:
                    self.free_roads[color] -= 1
                elif not initial:
                    self.pay(color, COSTS["ROAD"])
            elif kind == "BUILD_CITY":
                self.buildings[value] = (color, "CITY")
                self.pay(color, COSTS["CITY"])
            elif kind == "BUY_DEVELOPMENT_CARD":
                self.pay(color, COSTS["DEV"])
                self.dev_turns[color].append(self.turn)
            elif kind == "END_TURN":
                self.turn += 1
            elif kind == "ROLL":
                if result:
                    self.last_roll = sum(result)
                    if self.last_roll != 7:
                        self.produce(self.last_roll)
            elif kind in ("DISCARD_RESOURCE", "DISCARD"):
                for r in (value if isinstance(value, list) else [value] if value else result or []):
                    self.spend(color, RES_INDEX[r])
            elif kind == "MOVE_ROBBER":
                coord, victim = value[0], value[1]
                self.robber = tuple(coord)
                if victim:
                    self.steal(color, victim, RES_INDEX[result] if result is not None else None)
            elif kind == "PLAY_YEAR_OF_PLENTY":
                for r in value:
                    self.gain(color, RES_INDEX[r])
            elif kind == "PLAY_MONOPOLY":
                # Catanatron's log does not say how many cards each victim gave:
                # the monopolist gains at least the certain ones.
                r = RES_INDEX[value]
                for other in self.colors:
                    if other != color:
                        for mine, theirs in zip(self._trackers(color), self._trackers(other)):
                            mine[r] += theirs[r]
                            theirs[r] = 0
            elif kind == "PLAY_ROAD_BUILDING":
                self.free_roads[color] = 2
            elif kind == "MARITIME_TRADE":
                for r in value[:-1]:
                    if r is not None:
                        self.spend(color, RES_INDEX[r])
                self.gain(color, RES_INDEX[value[-1]])
            elif kind == "CONFIRM_TRADE":
                offered, asked, partner = value[:5], value[5:10], value[10]
                for r in range(5):
                    if offered[r]:
                        self.spend(color, r, offered[r]); self.gain(partner, r, offered[r])
                    if asked[r]:
                        self.spend(partner, r, asked[r]); self.gain(color, r, asked[r])
            if kind != "BUILD_ROAD" and kind != "PLAY_ROAD_BUILDING":
                self.free_roads[color] = 0

    def produce(self, number):
        # Catanatron's rule: a resource the bank cannot pay in full pays nobody.
        payout = {c: [0] * 5 for c in self.colors}
        totals = [0] * 5
        for coord, nodes in self.board.tile_nodes.items():
            if self.board.tile_number[coord] != number or coord == self.robber:
                continue
            r = RES_INDEX[self.board.tile_resource[coord]]
            for node in nodes:
                if node in self.buildings:
                    color, kind = self.buildings[node]
                    k = 2 if kind == "CITY" else 1
                    payout[color][r] += k
                    totals[r] += k
        for r in range(5):
            if totals[r] <= self.bank[r]:
                for c in self.colors:
                    if payout[c][r]:
                        self.gain(c, r, payout[c][r])


def snapshot(board: Board, state, my_color):
    colors = state["colors"]
    n = len(colors)
    seat = {c: i for i, c in enumerate(colors)}
    me = seat[my_color]
    ps = state["player_state"]
    tracker = Tracker(board, colors)
    tracker.replay(state["action_records"], my_color)

    owner, city, roads = [-1] * 54, [0] * 54, [-1] * 72
    for node, color, kind in state["board"]["buildings"]:
        v = board.node_to_vertex[node]
        owner[v] = seat[color]
        city[v] = 1 if kind == "CITY" else 0
    for edge, color in state["board"]["roads"]:
        roads[board.edge(edge)] = seat[color]
    deck = state["development_listdeck"]
    players = []
    for i, color in enumerate(colors):
        key = f"P{i}_"
        entry = {"devPlayed": [ps[f"{key}PLAYED_{c}"] for c in DEV_ORDER],
                 "discardOwed": state["discard_counts"][i]}
        entry["publicKnown"] = tracker.public[color]
        if i == me:
            entry["resources"] = [ps[f"{key}{r}_IN_HAND"] for r in RESOURCES]
            entry["dev"] = [ps[f"{key}{c}_IN_HAND"] for c in DEV_ORDER]
            entry["devNew"] = [0 if c == "VICTORY_POINT" or ps.get(f"{key}{c}_OWNED_AT_START", False)
                               else ps[f"{key}{c}_IN_HAND"] for c in DEV_ORDER]
            entry["devCount"] = sum(entry["dev"])
        else:
            entry["known"] = tracker.view[color]
            entry["cards"] = ps[f"{key}NUM_RESOURCES_IN_HAND"]
            entry["devCount"] = ps[f"{key}NUM_DEVELOPMENT_CARDS_IN_HAND"]
        players.append(entry)

    prompt = state["current_prompt"]
    turn_player = state["current_turn_index"]
    current = state["current_player_index"]
    phase = {"BUILD_INITIAL_SETTLEMENT": "setup_settlement", "BUILD_INITIAL_ROAD": "setup_road",
             "DISCARD": "discard", "MOVE_ROBBER": "move_robber"}.get(prompt)
    rolled = bool(ps[f"P{turn_player}_HAS_ROLLED"])
    if prompt == "PLAY_TURN":
        phase = "road_building" if state["is_road_building"] else ("main" if rolled else "pre_roll")
    if phase is None:
        raise RuntimeError(f"unsupported prompt {prompt}")
    buildings = state["board"]["buildings"]
    setup_index = sum(1 for _ in buildings) if phase == "setup_settlement" else len(state["board"]["roads"])
    last_setup = -1
    if phase == "setup_road":
        last_setup = board.node_to_vertex[state["buildings_by_color"][colors[current]]["SETTLEMENT"][-1]]
    holder = lambda flag: next((i for i in range(n) if ps[f"P{i}_{flag}"]), -1)
    return {
        "players": n,
        "terrain": board.terrain,
        "number": board.number,
        "robber": board.hex_of_coord[tuple(state["board"]["robber_coordinate"])],
        "vertexPort": board.vertex_port,
        "vertexOwner": owner,
        "vertexCity": city,
        "edgeOwner": roads,
        "bank": list(state["resource_freqdeck"]),
        "devDeck": [deck.get(c, 0) for c in DEV_ORDER],
        "turnPlayer": turn_player if phase not in ("setup_settlement", "setup_road") else current,
        "current": current,
        "phase": phase,
        "setupIndex": setup_index,
        "lastSetupVertex": last_setup,
        "turn": tracker.turn,  # Catanatron's num_turns also counts the setup
        "rolled": rolled,
        "devPlayed": bool(ps[f"P{turn_player}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]),
        "freeRoads": state["free_roads_available"] if state["is_road_building"] else 0,
        "lastRoll": tracker.last_roll,
        "knightRobber": bool(state["is_moving_knight"]),
        "longestRoad": holder("HAS_ROAD"),
        "largestArmy": holder("HAS_ARMY"),
        "devTurns": [tracker.dev_turns[c] for c in colors],
        "playerState": players,
    }, me


def translate(board: Board, actions, colors, me, turn_player, my_color):
    """Engine action sequence -> Catanatron action [color, type, value] (matched later)."""
    first = actions[0]
    if A_SETTLE <= first < A_CITY:
        return ("BUILD_SETTLEMENT", lambda v: board.node_to_vertex[v] == first - A_SETTLE)
    if A_CITY <= first < A_ROAD:
        return ("BUILD_CITY", lambda v: board.node_to_vertex[v] == first - A_CITY)
    if A_ROAD <= first < A_ROBBER:
        return ("BUILD_ROAD", lambda v: board.edge(v) == first - A_ROAD)
    if A_ROBBER <= first < A_STEAL:
        coord = list(board.coord_of_hex[first - A_ROBBER])
        victim = None
        if len(actions) > 1 and A_STEAL <= actions[1] < A_ROLL:
            victim = colors[(turn_player + actions[1] - A_STEAL + 1) % len(colors)]
        return ("MOVE_ROBBER", lambda v: list(v[0]) == coord and v[1] == victim)
    simple = {A_ROLL: "ROLL", A_END: "END_TURN", A_BUY: "BUY_DEVELOPMENT_CARD", A_KNIGHT: "PLAY_KNIGHT_CARD",
              A_RB: "PLAY_ROAD_BUILDING"}
    if first in simple:
        return (simple[first], lambda v: True)
    if first == A_YOP:
        picks = sorted(RESOURCES[a - A_CHOOSE] for a in actions[1:] if A_CHOOSE <= a < A_TRADE)
        return ("PLAY_YEAR_OF_PLENTY", lambda v: sorted(v) == picks)
    if first == A_MONO:
        pick = RESOURCES[actions[1] - A_CHOOSE] if len(actions) > 1 else None
        return ("PLAY_MONOPOLY", lambda v: v == pick)
    if A_TRADE <= first < A_DISCARD:
        index = first - A_TRADE
        give, j = index // 4, index % 4
        get = j if j < give else j + 1
        return ("MARITIME_TRADE",
                lambda v: v[-1] == RESOURCES[get] and all(x in (None, RESOURCES[give]) for x in v[:-1]))
    if A_DISCARD <= first:
        return ("DISCARD_RESOURCE", lambda v: v == RESOURCES[first - A_DISCARD])
    return (None, lambda v: False)


def _plain(v):
    if hasattr(v, "value") and not isinstance(v, (str, int, float, bool)):
        return v.value
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


SECRET_VALUE = {"BUY_DEVELOPMENT_CARD"}
SECRET_RESULT = {"BUY_DEVELOPMENT_CARD", "MOVE_ROBBER"}


def view_from_game(game, color):
    """What `color` may see of a live game: Catanatron's redacted per-seat view
    (serialization.client_view), built directly from game.state so it also works
    in Catanatron versions without the serialization module."""
    s = game.state
    colors = [c.value for c in s.colors]
    me = colors.index(color)
    ps = dict(s.player_state)
    for i in range(len(colors)):
        if i == me:
            continue
        p = f"P{i}_"
        ps[p + "NUM_RESOURCES_IN_HAND"] = sum(ps.pop(f"{p}{r}_IN_HAND") for r in RESOURCES)
        ps[p + "NUM_DEVELOPMENT_CARDS_IN_HAND"] = sum(ps.pop(f"{p}{c}_IN_HAND") for c in DEV_ORDER)
        for key in [k for k in ps if k.startswith(p) and k.endswith("_OWNED_AT_START")]:
            ps.pop(key)
        ps.pop(p + "ACTUAL_VICTORY_POINTS", None)
    records = []
    for record in s.action_records:
        action = [record.action.color.value, record.action.action_type.value, _plain(record.action.value)]
        if action[0] != color and action[1] in SECRET_RESULT:
            if action[1] in SECRET_VALUE:
                action[2] = None
            records.append([action, None])
        else:
            records.append([action, _plain(record.result)])
    return {
        "colors": colors,
        "player_state": ps,
        "board": {
            "buildings": [[n, c.value, t] for n, (c, t) in s.board.buildings.items()],
            "roads": [[list(e), c.value] for e, c in s.board.roads.items()],
            "robber_coordinate": list(s.board.robber_coordinate),
        },
        "resource_freqdeck": list(s.resource_freqdeck),
        "development_listdeck": dict(Counter(s.development_listdeck)),
        "discard_counts": list(s.discard_counts),
        "current_player_index": s.current_player_index,
        "current_turn_index": s.current_turn_index,
        "current_prompt": s.current_prompt.value,
        "is_road_building": s.is_road_building,
        "free_roads_available": s.free_roads_available,
        "is_moving_knight": s.is_moving_knight,
        "num_turns": s.num_turns,
        "buildings_by_color": {c.value: {k: _plain(v) for k, v in d.items()} for c, d in s.buildings_by_color.items()},
        "action_records": records,
    }


class Engine:
    """A `catan_agent bridge` subprocess and the board mapping for the current game."""

    def __init__(self, binary, checkpoint=None, agent=None, sims=None, device="cpu", rules=None, search="auto"):
        self.rules = rules or {}  # snapshot fields the engine does not default to (victoryTarget, ...)
        self.topology = json.loads(subprocess.run([binary, "topology"], capture_output=True, text=True,
                                                  check=True).stdout)
        command = [binary, "bridge", "--search", search, "--device", device]
        command += [] if sims is None else ["--sims", str(sims)]
        command += ["--checkpoint", checkpoint] if checkpoint else ["--agent", agent or "heuristic"]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.stats = Counter()

    def choose(self, board, state, color, playable):
        """playable: [[color, type, value], ...] -> index into playable."""
        prompt = state["current_prompt"]
        if prompt in ("DECIDE_TRADE", "DECIDE_ACCEPTEES"):
            return next((i for i, a in enumerate(playable) if a[1] in ("REJECT_TRADE", "CANCEL_TRADE")), 0)
        if len(playable) == 1:
            return 0
        try:
            snap, me = snapshot(board, state, color)
            snap.update(self.rules)
            self.process.stdin.write(json.dumps({"snapshot": snap, "observer": me}) + "\n")
            self.process.stdin.flush()
            answer = json.loads(self.process.stdout.readline())
            if "error" in answer:
                raise RuntimeError(answer["error"])
            action_type, accepts = translate(board, answer["actions"], state["colors"], me, snap["turnPlayer"], color)
            for i, a in enumerate(playable):
                if a[1] == action_type and accepts(a[2]):
                    self.stats["matched"] += 1
                    return i
            self.stats["fallback"] += 1
            log(f"no playable action for {answer['actions']} ({action_type}); prompt {prompt}")
            for i, a in enumerate(playable):
                if a[1] == action_type:
                    return i
            return next((i for i, a in enumerate(playable) if a[1] in ("END_TURN", "ROLL")), 0)
        except Exception as error:  # never stall the game: play something legal
            self.stats["fallback"] += 1
            log(f"error: {error!r}")
            return 0


def make_in_process_player(engine_kwargs):
    """A Catanatron Player class that plays through the engine in-process."""
    from catanatron.models.player import Player

    class AzPlayer(Player):
        _engine = None

        def __init__(self, color, is_bot=True):
            super().__init__(color, is_bot)
            self._board_key = None
            self._board = None

        def decide(self, game, playable_actions):
            if AzPlayer._engine is None:
                AzPlayer._engine = Engine(**engine_kwargs)
            engine = AzPlayer._engine
            key = id(game.state.board.map)
            if key != self._board_key:
                self._board = Board(game.state.board.map, engine.topology)
                self._board_key = key
            playable = [[a.color.value, a.action_type.value, _plain(a.value)] for a in playable_actions]
            index = engine.choose(self._board, view_from_game(game, self.color.value), self.color.value, playable)
            return playable_actions[index]

    return AzPlayer


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--agent", help="engine agent spec instead of a checkpoint (heuristic, random, az:path)")
    parser.add_argument("--sims", type=int, help="worlds (rollouts) or simulations (tree) per move, 0 = the network alone; "
                                                 "default 256 or 64")
    parser.add_argument("--search", default="auto", choices=["auto", "rollouts", "tree"], help="rollouts, tree, or auto: rollouts for two players")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--binary", default=str(root / "build-az/catan_agent"))
    parser.add_argument("--rules", default="{}", help='snapshot fields as JSON, e.g. {"victoryTarget": 15}')
    args = parser.parse_args()

    engine = Engine(args.binary, args.checkpoint, args.agent, args.sims, args.device, json.loads(args.rules), args.search)
    board = None
    color = None
    for line in sys.stdin:
        message = json.loads(line)
        kind = message.get("type")
        if kind == "hello":
            print(json.dumps({"protocol_version": 1, "name": "catan-alphazero", "observe": False}), flush=True)
        elif kind == "before":
            from catanatron.serialization import map_from_json

            board = Board(map_from_json(message["state"]["map"]), engine.topology)
            color = message["color"]
        elif kind == "after":
            if engine.stats["fallback"]:
                log(f"game {message.get('game_id')}: {dict(engine.stats)}")
            engine.stats.clear()
        elif kind == "decide":
            playable = message["playable_actions"]
            index = engine.choose(board, message["state"], color, playable)
            print(json.dumps({"action": playable[index]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
