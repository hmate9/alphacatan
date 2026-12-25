# Evaluation

## Commands

```bash
build-az/catan_agent az-eval --checkpoint models/4p/checkpoint.pt --opponent heuristic --seeds 64
build-az/catan_agent az-eval --checkpoint A.pt --opponent az:B.pt              # head to head
build-az/catan_agent az-eval --checkpoint models/1v1/checkpoint.pt --opponent heuristic --duel   # the 1v1 rules
build-az/catan_agent az-compare --a A.pt --b B.pt --duel 1 --only setup       # which decisions make A better
build-az/catan_agent az-eval --checkpoint A.pt --opponent self --sims 64       # search gain
build-az/catan_agent az-eval --candidate rollout:128 --opponent heuristic      # baselines
build-az/catan_agent az-eval --checkpoint A.pt --opponent self --duel --search rollouts --sims 48  # gain of the 1v1 play-time search
build-az/catan_agent watch --agent az:A.pt --agent heuristic --sims 32         # print a game
build-az/catan_agent play --opponent az:A.pt --sims 64 --seat 0                # play in the terminal
build-az/catan_agent az-bench --seconds 30                                     # self-play throughput
build-az/catan_agent az-bench --forward 1                                      # forward pass by batch size
build-az/catan_agent az-bench --replay runs/x/checkpoints/replay.bin           # learner speed
```

`--duel` is short for the rules `models/1v1` is trained on: `--players 2 --trade 0
--vp-target 15 --discard-limit 9 --friendly-robber 3`. `az-eval`, `play`, `watch`
and `az-train` take it, and each of the five on its own.

Two searches can play. `tree` is the one self-play trains with; `rollouts` is the
[1v1 play-time search](how-it-works.md#playing-1v1-paired-rollouts), for games of two
without trades. `play`, `watch` and `bridge` take `--search auto` (the default: rollouts
where they apply, else the tree), `rollouts` or `tree`, and `--seconds` (10), after which a
decision gets no new worlds (a Year of Plenty or a discard is several decisions). `--sims`
counts simulations of the tree and sampled worlds of the rollouts; 0 is the network alone.
The rollouts default to 256 worlds; the tree to 64 simulations, or none in `watch`. `az-eval`
plays the network alone unless told otherwise: `--sims N` for the tree, `--search rollouts`
(or `--opponent-search rollouts`) for the other.

Four-player matches put one seat against three copies of the opponent, every
seat on the same boards: 25% is parity. Use enough games. The 95% interval is
about ±4 points for 512 games and ±1.4 for 4,096.

## Opponents and measurement

- `heuristic`: rule-based builder (`src/heuristic.cpp`): pip/diversity/harbor
  settlement scoring, city > settlement > road toward a spot > development card,
  bank trades toward its next build, robber on the leader's best hex. It beats
  three random players 100% of the time.
- `rollout:<sims>[:<playouts>]`: classic MCTS with the same Gumbel search, where
  each leaf is valued by heuristic playouts of the sampled world. 128
  simulations with one playout is about even with the heuristic (31% as one
  seat against three, 64 games).
- `az:<checkpoint.pt>`: another network. `self`: the same one, for the gain from
  search (`--sims 64 --opponent-sims 0`). `random`. During training also
  `previous`, `initial` and `searchgain`.

Strength against humans is not measured by any of these. The external
reference is Catanatron (below).

## Catanatron benchmark

[Catanatron](https://github.com/bcollazo/catanatron) is the standard
open-source Catan bot framework; its strongest bot is `AB` (AlphaBeta search,
depth 2, hand-tuned value function), followed by `F` (greedy value function).
`tools/catanatron_bridge.py` plays our agent inside Catanatron through its
stdio bot protocol, so games run on Catanatron's rules, boards and dice, and
our agent sees only Catanatron's redacted per-seat view.

```bash
# one-time setup: Catanatron from source (the PyPI wheel lacks AB and F)
git clone https://github.com/bcollazo/catanatron .deps/catanatron-src
python3 -m venv .deps/catanatron-venv && .deps/catanatron-venv/bin/pip install ./.deps/catanatron-src

# the README's results: the network's first choice, without search
P=.deps/catanatron-venv/bin/python
$P tools/catanatron_eval.py --checkpoint models/4p/checkpoint.pt --sims 0 --opponent AB --games 200 --workers 6
$P tools/catanatron_eval.py --checkpoint models/4p/checkpoint.pt --sims 0 --opponent F --games 200 --workers 6
$P tools/catanatron_eval.py --checkpoint models/1v1/checkpoint.pt --sims 0 --opponent AB --games 200 --workers 6 --duel

$P tools/catanatron_eval.py --checkpoint models/4p/checkpoint.pt --opponent AB --games 40          # with search
$P tools/catanatron_eval.py --checkpoint models/1v1/checkpoint.pt --opponent AB --games 40 --duel   # with the 1v1 search
$P tools/catanatron_eval.py --baseline AB --opponent AB --games 40   # sanity: about 25%
$P tools/test_catanatron_bridge.py --games 10                        # the bridge checks itself
```

How the bridge works, per decision:

1. Catanatron's tiles, nodes and edges map onto this board exactly (tile
   `(x, y, z)` is hex `(q=x, r=z)`; corners N, NE, SE, S, SW, NW are 0–5).
2. Catanatron reveals only opponents' hand *sizes*, so the bridge replays the
   redacted action log into the engine's card trackers (this seat's and the
   common-knowledge one) and sends those, not guessed hands. Catanatron's log
   does not say how many cards each monopoly victim gave, so the monopolist
   only gains the certain ones. In random-player games (big hands, many
   steals) the trackers know 81% of opponent cards and never claim a card an
   opponent lacks. The log also says when each development card was bought: the
   1v1 search takes one held for long to be a victory point.
3. The snapshot goes to `catan_agent bridge`, which builds the position
   (`GameState::FromSnapshot`), searches, and answers with engine actions.
   Catanatron folds some steps into one action (Year of Plenty with its picks,
   Monopoly with its resource, a robber move with its victim); the bridge
   decides those steps together.

`tools/test_catanatron_bridge.py` replays random Catanatron games and checks
that the engine's legal actions equal Catanatron's playable actions at every
decision (0 mismatches in 10,556 decisions, measured before the engine limited
play before the roll to the knight; the test now leaves that difference out)
and that the card trackers are sound.

Trades between players are off in Catanatron games: its stdio protocol only
accepts its listed playable actions, and those never include offers (the
snapshot sets `domestic_trade` to false, so the engine's legal actions still
match Catanatron's exactly).

Rule differences that remain: the engine allows only the knight before
rolling (Catanatron allows any development card, so its bots may play road
building, year of plenty or monopoly then and the agent never does),
Catanatron gives nobody a resource the bank
cannot pay in full (the official rule pays a single claimant what is left),
lets a player win at 10 VP on any turn, places numbers on the official spiral
by default, and ends unfinished games after 1,000 turns. Elo uses a
Plackett–Luce winner model: 1-vs-3 win rate `w` gives `400·log10(3w/(1−w))`.

## Outside bots during training

With `--external-eval "python3 tools/external_eval.py"` the trainer starts
`tools/external_eval.py` after each evaluation finishes, on the snapshot that
evaluation measured. It plays the raw network (no search, CPU, 4 workers) 100 games
one seat vs three Catanatron `AB` bots in Catanatron's engine, and 100 games 1v1
vs catanatron-agents' `psro-hard` in that fork's engine, and appends the results
with 95% Wilson intervals to `<run>/external_eval.jsonl`; the dashboard plots
them. One run takes about 5 minutes; it holds a lock on the run directory, so an
evaluation that finishes while one is in progress is skipped. The trainer stops
it on shutdown. `--backfill 25000` benchmarks earlier snapshots at that spacing.

The `psro-hard` match needs the
[catanatron-agents](https://github.com/CarterLagasse/catanatron-agents) fork in
`.deps/catanatron-agents` with a Python environment in `.deps/agents-venv`; skip
it with `--external-eval "python3 tools/external_eval.py --matches catanatron_ab"`.

## Studying how a network plays

Save complete self-play games, turn them into tables, and ask questions in SQL:

```bash
.venv/bin/python -m pip install -r requirements-tools.txt
.venv/bin/python tools/onnx_library.py --model models/1v1 --games 500 --out runs/library_1v1
build-az/catan_agent az-library --checkpoint models/4p/checkpoint.pt --sims 0 --out runs/library --games 500

.venv/bin/python tools/library_tables.py --library runs/library      # replays -> Parquet + DuckDB
.venv/bin/python tools/library_tables.py --library runs/library \
    --sql "select seat, avg(won) from seats group by 1 order by 1"
.venv/bin/python tools/library_report.py --library runs/library      # a set of ready questions, as JSON
```

A game is stored as its board seed and every move, with the network's win
estimate per decision, so it replays exactly. Tables: `games`, `seats` (VP
sources, opening, production, cards, trading, robber, harbors), `turns` and
`events`. Columns are listed in `src/library_export.cpp`.
