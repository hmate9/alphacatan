<h1 align="center">AlphaCatan</h1>

<h3 align="center">The Catan AI that reached #1 on Colonist.io</h3>

<p align="center">
  First place on the 1v1 leaderboard, against real people.<br>
  No human games. No hand-coded strategy. It learned from self-play alone,<br>
  and the networks and the whole training pipeline are right here.
</p>

<p align="center">
  <a href="https://catan.matehegedus.com/play/?1v1"><b>▶ Play it in your browser</b></a> ·
  <a href="https://catan.matehegedus.com"><b>Read the story</b></a>
</p>

<p align="center">
  <a href="#play-against-it">Play locally</a> ·
  <a href="#train-your-own">Train</a> ·
  <a href="#how-strong-is-it">Results</a> ·
  <a href="docs/how-it-works.md">How it works</a> ·
  <a href="docs/experiments.md">Lab notebook</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
    <img alt="Win rates against Catanatron's bots" src="docs/images/results-light.svg" width="760">
  </picture>
</p>

- **#1 on Colonist.io's 1v1 leaderboard**, rated 2873 and 253 points clear of second
  place, with 76.8% of 271 games won ([23 December 2026](#against-people)).
- **Crushes the strongest Catanatron bot**: 99% of games won one against one, and 86.5%
  against three of them at once, where even would be 25%. Without any search.
- **Two trained networks**, for four players and for one against one. They are in
  the repository: no download, no sign-up.
- **A fast rules engine** in C++20 with no dependencies: about 1.5 million moves a
  second on one laptop core.
- **One gaming GPU is enough.** The 4-player network took 27 hours on an
  RTX 4070 SUPER.
- **Hidden cards done properly.** The agent sees only what a careful player at the
  table would, and searches over the hands its opponents might hold.

## Quick start

You need Linux or macOS, CMake 3.24+, a C++20 compiler and Python 3.10+.

```bash
git clone https://github.com/hmate9/alphacatan && cd alphacatan
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
./alphazero.sh --build-only
```

The build takes a few minutes. Then let the 4-player network play 256 games against
three copies of the rule-based bot:

```bash
build-az/catan_agent az-eval --checkpoint models/4p/checkpoint.pt --opponent heuristic
```

## Play against it

```bash
# one against one, first to 15 points
build-az/catan_agent play --opponent az:models/1v1/checkpoint.pt --duel

# you against three of them, first to 10
build-az/catan_agent play --opponent az:models/4p/checkpoint.pt
```

You get the board, what you know of everyone's cards, and a numbered list of moves. Here `S0` is
player 0's settlement, `C0` their city, `000` their road:

```text
                    0           1           2
                 /     \     /     \     /     \
              3           4           5           6
              |   brick   |   wood    |    ore    |
              |     8     |     4     |     5     |
              |    h0     | ROBBER h1 |    h2     |
              7          S0          S0          10
           /     \     /    000   000    \     /     \
       11          12          13          14          15
        |   wheat   |   brick   1    ore    |   sheep   |
        |     3     |    12     1    10     |     2     |
        |    h3     |    h4     1    h5     |    h6     |
       16          17          18          19          20
     /     \     /     \     /    111    /     \     /     \
 21          22          23          S1          25          26
  |   wheat   |  desert   |   sheep   |   wheat   |    ore    |
  |     6     |           |    11     |    11     |     6     |
  |    h7     |    h8     |    h9     |    h10    |    h11    |
 27          28          29          30          S0          32
     \     /     \     /    111    /     \    000    \     /
       33          34          S1          36          37
        |   brick   |   wood    |   wheat   0   sheep   |
        |    10     |     3     |     5     0     9     |
        |    h12    |    h13    |    h14    0    h15    |
       38          39          40          C0          42
           \     /     \     /     \    000    \     /
             43          44          45          46
              |   wood    |   wood    0   sheep   |
              |     9     |     4     0     8     |
              |    h16    |    h17    0    h18    |
             47          48          S0          50
                 \     /     \    000    \     /
                   51          52          53
harbors: 2:1 wheat at 0-3, 3:1 at 1-5, 2:1 sheep at 10-15, 2:1 ore at 11-16, 3:1 at 26-32, 3:1 at 33-38, 3:1 at 42-46, 2:1 brick at 47-51, 2:1 wood at 49-52
P0  8 VP, 10 cards (1 brick, 6 sheep, 1 wheat, 2 ore), 1 development, 0 knights played, road 5 [Longest Road]
P1 (you)  3 VP, 9 cards (5 sheep, 4 wheat), 3 development (1 victory point, 2 year of plenty), 1 knight played, road 2
  [0] end_turn                    [1] play_year_of_plenty         [2] trade_sheep_for_wood@4:1
  [3] trade_sheep_for_brick@4:1   [4] trade_sheep_for_wheat@4:1   [5] trade_sheep_for_ore@4:1
  [6] trade_wheat_for_wood@4:1    [7] trade_wheat_for_brick@4:1   [8] trade_wheat_for_sheep@4:1
  [9] trade_wheat_for_ore@4:1
>
```

It thinks before it moves, usually for a second or two. `--sims` sets how much:
sampled worlds per move in 1v1 (256 is the default), simulations with four players (64),
0 for the network's first thought. `--seat` picks your seat and `--seed` a board. To watch it play instead:
`build-az/catan_agent watch --agent az:models/4p/checkpoint.pt --agent heuristic`.

## Train your own

First check that everything works. This trains a tiny network on short games for six
minutes, on any machine:

```bash
./alphazero.sh --quick --run-dir runs/quick --max-hours 0.1
```

Then the real thing, on an NVIDIA GPU:

```bash
./alphazero.sh                                          # trains in runs/alphazero until you stop it
.venv/bin/python tools/az_dashboard.py runs/alphazero   # watch it on http://127.0.0.1:8780
```

Ctrl-C saves everything, and the same command picks up where it stopped.

These defaults are the first stage only. [docs/training.md](docs/training.md) has the
later stages behind both networks, how to
[go on from a published one](docs/training.md#going-on-from-a-published-network), every
useful option, and how to double self-play speed with a compiled network.

## How strong is it?

### Against people

On 23 December 2026 the bot's account stood first on
[Colonist.io](https://colonist.io)'s 1v1 leaderboard, with a rating of **2873** after
winning **76.8%** of 271 games. The next player was 253 points back.

That is a snapshot, and the rank leaves out any other bot of ours. The network was
updated along the way, so those games may span more than one version of it.

### Against other bots

Measured in [Catanatron](https://github.com/bcollazo/catanatron), an independent
open-source Catan engine: its rules, its boards, its dice. The network plays its first
choice, without search, and sees only what its seat may see.

| 200 games each | Opponents | Won | Even would be |
| --- | --- | ---: | ---: |
| 4 players | three `AB` bots | **86.5%** ± 4.7 | 25% |
| 4 players | three `F` bots | **85.0%** ± 4.9 | 25% |
| 1v1 | one `AB` bot | **99.0%** ± 1.4 | 50% |

`AB` is Catanatron's strongest bot, a two-ply AlphaBeta search; `F` is its value-function
bot. Players do not trade
with each other in these games. [docs/evaluation.md](docs/evaluation.md) has the
commands to repeat them.

## The networks

| | [`models/4p`](models/4p) | [`models/1v1`](models/1v1) |
| --- | --- | --- |
| Game | 4 players, 10 points, trades between players | 2 players, 15 points, no trades between players |
| Size | 1.1M parameters | 3.8M parameters |
| Self-play games | 2.6 million | 5 million, then two rounds of fine-tuning |

Each comes as a checkpoint, to play with or train on, and as an ONNX file, to run
without this code. Inputs, outputs and rules are in [models/README.md](models/README.md).

## How it works

A transformer looks at the board as 79 tokens: every hex, every intersection, every
player. It answers two questions: which move, and who will win? Thousands of self-play
games a minute teach it both.

- **Search** (Gumbel AlphaZero) looks ahead through dice rolls and through the hands the
  opponents might hold, and the network learns to play what the search found.
- **In 1v1 play** another search takes over: it plays the network's best moves on for a few
  turns under the same dice and hidden cards, and compares how they turn out.
- **Results teach the value**, and each is used once. Shown the same game twice, a
  network remembers who won instead of learning why.
- **Luck is taken out** of the 1v1 network's lessons. It learns what each dice roll is
  worth, so a good move that met bad dice still counts as good.

More in [docs/how-it-works.md](docs/how-it-works.md). The
[lab notebook](docs/experiments.md) has the measurements behind every choice, including
the ideas that did not work.

## What is where

| Path | |
| --- | --- |
| `include/catan/`, `src/game.cpp` | The rules engine |
| `src/az_search.cpp` | Search, in training and four-player games |
| `src/rollout_search.cpp` | Search in 1v1 play |
| `src/az_network.cpp` | The network |
| `src/az_selfplay.cpp`, `src/az_trainer.cpp` | Self-play, training, matches |
| `models/` | The trained networks |
| `tools/` | Launcher, dashboard, Catanatron bridge, ONNX export, analysis |
| `docs/` | [How it works](docs/how-it-works.md), [training](docs/training.md), [evaluation](docs/evaluation.md), [lab notebook](docs/experiments.md) |

The engine builds and runs its tests without PyTorch:

```bash
cmake -S . -B build -DCATAN_ENABLE_TORCH=OFF && cmake --build build -j && build/catan_tests
```

Issues and pull requests are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) says what to
run first.

## License

AlphaCatan is source-available, not open source. Everything here, the source code as
well as the trained weights and checkpoints in `models/`, is under the
[PolyForm Noncommercial License 1.0.0](LICENSE): you may use, change and share it for
any noncommercial purpose. That includes networks you fine-tune or convert from these.

**Commercial use needs a separate license.** To ask for one, contact
[@hmate9](https://github.com/hmate9).

Catanatron is a separate project under the GPL; it is not included, only used for
benchmarks if you install it.

This is an unofficial research project. CATAN is a trademark of its owner, who is not
affiliated with this project and does not endorse it.
