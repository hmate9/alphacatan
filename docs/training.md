# Training

```bash
./alphazero.sh                                         # train in runs/alphazero; the same command resumes
./alphazero.sh --run-dir runs/mine --preset medium --max-hours 48
./alphazero.sh --quick --max-hours 0.1                 # tiny network, short games: does everything work?
.venv/bin/python tools/az_dashboard.py runs/alphazero  # live dashboard on http://127.0.0.1:8780
```

Ctrl-C once stops gracefully: the workers finish their batch, then the trainer
writes the network, optimizer, counters and replay buffer. Three presses force
an exit. Options the launcher does not know go to `catan_agent az-train`.

The launcher builds `build-az/catan_agent` against the PyTorch it finds: the
interpreter in `CATAN_PYTHON`, else `.venv`, else `python3`. A CUDA wheel is
linked directly, so the CUDA toolkit is not needed. `CXX` picks the compiler and
`CATAN_BUILD_JOBS` the number of parallel compile jobs.

## Hardware

Everything runs on a CPU, but a real run wants an NVIDIA GPU and many CPU cores.
The 4-player network took 27 hours on one RTX 4070 SUPER (12 GB) with a 16-thread
CPU. Self-play and the learner use CUDA when it is there and the CPU otherwise.

## Recipe: the 4-player network

`models/4p` came out of three stages on that one GPU. The defaults of
`./alphazero.sh` are the first; the second is what made it strong.

**1. Search on every move** (about 12 hours, 700,000 steps): the default options.
It stopped improving early, because its value learned mostly from its own later
opinions.

**2. Learn from results, each used once** (145,800 steps):

```bash
./alphazero.sh --run-dir runs/stage2 --init-from runs/alphazero/checkpoints/latest.pt \
    --fast-sims 0 --record-fast 0 --full-prob 0.03 --full-prob-robber 0.05 --full-prob-trade 0.008 \
    --full-sims 64 --setup-sims 216 --setup-considered 54 --setup-prob 0.25 \
    --value-prob 0.015 --value-prob-setup 0.1 --value-td 1 --paired-rounds 1 \
    --lr 2e-4 --eval-interval 10000 --eval-seeds 512
```

Later in this stage: `--full-sims 256 --full-prob 0.02` from step 33,196,
`--value-prob 0.03` from 52,423, `--lr 7e-5` from 93,636, `--value-bootstrap
network --value-td 0.95 --value-outcome-mix 0.5` from 105,919, and `--lr 7e-5
--lr-final 2e-5 --lr-decay-steps 8000` from 113,722. Options given on resume
override the run's own.

**3. Board symmetries** (to step 190,000): the same options plus `--symmetry 1
--search-symmetry 1`, with the learning rate back at 7e-5 for 10,000 steps and
then decaying to 2e-5.

Starting stage 2 from an untrained network (leave out `--init-from`) should save
most of stage 1, but was not tried.

## Recipe: the 1v1 network

`models/1v1` plays by the `--duel` rules and has the `medium` shape.

**1. Self-play** (5 million games): cheap searches, exploring openings, dice luck
taken out of the targets, a policy gradient, averaged weights. The options changed
along the way; [experiments.md](experiments.md#heads-up-1v1-15-vp-why-training-stalled-2026-11-26)
has them in order. In one command, about:

```bash
./alphazero.sh --run-dir runs/duel --duel 1 --preset medium --batch-size 2048 --lr 2.5e-4 \
    --fast-sims 0 --record-fast 0 --full-sims 64 --full-prob 0.01 --full-prob-robber 0.03 \
    --setup-sims 216 --setup-prob 0.08 --setup-road-sims 32 --explore-setup 0.5 \
    --value-prob 0.15 --value-batch-share 1 --value-bootstrap network --value-outcome-mix 0.25 \
    --value-luck-head 1 --short-games 0.75 --short-turns 12 --future-weight 1 \
    --pg-weight 4 --pg-entropy 0.005 --symmetry 1 --search-symmetry 1 --ema-decay 0.999
```

**2. An attacker**: train only to beat the finished network, without search. Then
average late snapshots of two such runs.

```bash
./alphazero.sh --run-dir runs/attacker --duel 1 --init-from runs/duel/checkpoints/ema.pt \
    --frozen-opponent runs/duel/checkpoints/ema.pt --batch-size 2048 --lr 5e-5 --ema-decay 0.999 \
    --fast-sims 0 --record-fast 0 --full-prob 0 --explore-setup 0.1 \
    --value-prob 0.15 --value-batch-share 1 --value-bootstrap network --value-outcome-mix 0.25 \
    --value-luck-head 1 --future-weight 1 --pg-weight 4 --pg-prob 0.5 --pg-td 0.8 --pg-outcome-mix 0 \
    --pg-entropy 0.0005 --symmetry 1 --search-symmetry 1 --min-replay 0 --eval-opponents frozen \
    --eval-interval 6000 --eval-seeds 2048 --snapshot-interval 2000
.venv/bin/python tools/average_checkpoints.py --out attacker.pt runs/attacker/checkpoints/snapshots/step_0001*.pt
```

**3. Small steps**: self-play from the average, at a very low learning rate, then
average the late snapshots again.

```bash
./alphazero.sh --run-dir runs/small_steps --duel 1 --init-from attacker.pt \
    --batch-size 2048 --lr 1e-5 --ema-decay 0.9998 --fast-sims 0 --record-fast 0 --full-prob 0 \
    --explore-setup 0.1 --value-prob 0.06 --value-prob-setup 0.2 --value-batch-share 1 \
    --value-bootstrap network --value-outcome-mix 0.25 --value-luck-head 1 --future-weight 1 \
    --own-view 1 --card-luck 0.3 --setup-td 0.97 --pg-weight 4 --pg-pick 1.04 --pg-td 0.8 \
    --pg-outcome-mix 0 --pg-entropy 0.0005 --symmetry 1 --search-symmetry 1 --min-replay 0 \
    --snapshot-interval 2000
```

These two stages are the short version. The published network started stage 3 from an
average of five networks (two attackers, one self-play run, two runs on openings), and
averages the late snapshots of two stage 3 runs, the second at `--lr 2e-5`. More detail is
in [experiments.md](experiments.md#small-steps-from-the-attacker-2026-12-23).
They ran on rented GPUs: an RTX 4090 for stage 2, two RTX 5070 Ti for stage 3.

## Going on from a published network

Give the run a directory of its own; `--init-from` starts a new run and cannot change
one that exists. Keep the learning rate low: at the default 5e-4 a finished network
is likely to get worse before it gets better.

- **1v1**: the stage 3 command above with `--init-from models/1v1/checkpoint.pt`. The
  notebook lists what was tried from there without success.
- **4 players**: the options of the last stage.

```bash
./alphazero.sh --run-dir runs/more_4p --init-from models/4p/checkpoint.pt \
    --fast-sims 0 --record-fast 0 --full-prob 0.02 --full-prob-robber 0.05 --full-prob-trade 0.008 \
    --full-sims 256 --setup-sims 216 --setup-considered 54 --setup-prob 0.25 \
    --value-prob 0.03 --value-prob-setup 0.1 --value-bootstrap network --value-td 0.95 \
    --value-outcome-mix 0.5 --paired-rounds 1 --symmetry 1 --search-symmetry 1 \
    --lr 2e-5 --eval-interval 10000 --eval-seeds 512
```

## Useful options

| Option | Default | Meaning |
| --- | --- | --- |
| `--preset` | small | Network size (`--width/--layers/--heads/--head-hidden` override) |
| `--players` | 4 | Seats (2–4) |
| `--trade` / `--vp-target` / `--discard-limit` / `--friendly-robber` | 1 / 10 / 7 / 0 | Trades between players on or off; VP needed to win; most cards held without discarding on a seven; friendly robber threshold (no robber next to any player below this many public VP, the mover included, and no stealing from such opponents; 0 = off). `--duel` sets the 1v1 rules in one go |
| `--bonus-vp` / `--bonus-vp-prob` | 0 / 1 | Short-game curriculum: extra starting VP, share of self-play games using it |
| `--full-sims` / `--full-considered` | 32 / 16 | Search per move |
| `--setup-sims` / `--setup-considered` / `--setup-prob` | 0 / 16 / 1 | Search for the 8 setup placements per game (0 = like any move; otherwise never capped by `--small-sims`) and the share of them searched |
| `--fast-sims` / `--record-fast` / `--full-prob` | 16 / 1 / 1 | Search for moves outside the full-search share (0 = sample the policy), whether those are recorded, and the share of decisions with the full search |
| `--full-prob-robber` / `--full-prob-trade` | -1 / -1 | That share for robber decisions (hex, victim, discards) and for trade negotiation (negative = `--full-prob`) |
| `--value-prob` / `--value-prob-setup` | -1 / -1 | Share of decisions that become once-only value samples (negative = every recorded position carries the result and is replayed) |
| `--paired-rounds` | 0 | One sampled world and dice per sequential-halving round |
| `--c-scale` | 0.5 | How strongly searched values move the policy target |
| `--score-weight` / `--score-temp` | 0.5 / 1 | VP share in the search utility |
| `--value-td` | 0.91 | λ per game turn of the TD(λ) value target |
| `--workers` / `--games-per-worker` | auto (12) / 128 | Self-play threads and games each |
| `--batch-size` / `--lr` | 512 / 5e-4 | Learner |
| `--lr-final` / `--lr-decay-steps` / `--lr-decay-start` | 0 / 0 / 0 | Geometric learning-rate decay from `--lr` to `--lr-final` over that many steps from an absolute step (0 steps = constant) |
| `--replay-capacity` / `--min-replay` / `--replay-ratio` | 750k / 20k / 2 | Replay window (~6 KB per position) and trained samples per generated sample |
| `--eval-interval` / `--eval-seeds` / `--eval-sims` | 5000 / 32 / 0 | Evaluation cadence, seeds (×players games), search for the candidate |
| `--eval-opponents` | heuristic,previous,initial | Comma list; `label=spec` names one |
| `--external-eval` | — | Command run after each evaluation on its snapshot, with `--run-dir/--step/--checkpoint` appended; `"python3 tools/external_eval.py"` benchmarks against outside bots ([evaluation.md](evaluation.md#outside-bots-during-training)) into `external_eval.jsonl` |
| `--max-hours` / `--max-steps` / `--max-games` | 0 | Stop conditions (0 = run forever) |
| `--init-from` | — | Start a fresh run from a checkpoint |
| `--compiled-model` | — | AOTInductor package for self-play inference (`./alphazero.sh --compile` makes one) |
| `--symmetry` / `--search-symmetry` | 0 / 0 | Learn from, and search in, random rotations and reflections of the board |
| `--ema-decay` | 0 | Self-play and evaluation with averaged weights |
| `--value-luck-head` | 0 | Learn to predict what each dice sum is worth, and take that luck out of the value targets |
| `--pg-weight` / `--pg-td` / `--pg-pick` | 0 / -1 / 0 | Policy gradient on unsearched moves, the λ of its return, and recording mostly undecided positions |
| `--frozen-opponent` | — | Train only to beat this checkpoint |

`src/az_trainer.cpp` (`Fields`) lists every option; `include/catan/az_selfplay.hpp`
and `include/catan/az_trainer.hpp` explain them.

## Run directory

| Path | Contents |
| --- | --- |
| `config.json` | Effective configuration. Resuming reads it; flags given on resume override it. |
| `metrics.jsonl` | One record per log interval: throughput, losses, search statistics, value accuracy on new games. |
| `eval.jsonl` | Arena results per evaluation. |
| `status.json` | Latest snapshot (config, state, metrics, game analytics, last evaluation). |
| `game_stats.json` | Last 2,000 self-play games: turns, seat win rates, winner and average player profiles (settlements, cities, roads, knights, cards bought, bank trades, road length), longest road / largest army holder win rates. |
| `checkpoints/latest.pt` (+ `.json`) | Current network; `optimizer.pt`, `state.json`, `replay.bin` resume the run. |
| `checkpoints/snapshots/step_N.pt` | Periodic and per-evaluation snapshots. |

## Compiled inference

`./alphazero.sh --compile` runs self-play through an AOTInductor-compiled copy
of the network instead of eager LibTorch. The launcher exports
`<run>/compiled/model.pt2` from the run's checkpoint (`tools/az_compile.py
export`, about 20 s) and passes `--compiled-model`. The package takes the
weights as inputs, so every published weight version is used as is: nothing is
baked in at export, and one package serves any checkpoint of the same shape.

Profile of one eager forward pass (batch 256, `tools/az_compile.py profile`):
layer norms, GELUs, residual adds and dtype casts took about half the GPU time,
matrix multiplies 28% and attention 15%; autocast alone launched 205 kernels per
forward (117 with bf16 weights). Inductor fuses the element-wise work into the
matrix multiplies.

| Measurement (RTX 4070 SUPER, `small`) | Eager (autocast) | Compiled |
| --- | ---: | ---: |
| Evaluator, batch 128 (`az-bench --forward 1 --compiled-model ...`) | 64k evals/s | 145k evals/s |
| Evaluator, batch 256 | 72k evals/s | 153k evals/s |
| Self-play, 12 workers × 128 games (`az-bench --seconds 40`) | 70k evals/s | 149k evals/s |
| A training run (shares the GPU with the learner) | ~1,900 positions/s | ~4,300 positions/s |

Accuracy against the eager fp32 network on 256 random-play positions, with
weights from four different checkpoints swapped in at run time: the top move
agrees on 99.2–100% of positions and the win probabilities differ by at most
0.012 (bf16 rounding; the current autocast path differs by a similar amount).
`az-bench --forward 1 --compiled-model P --init-from CKPT` repeats this check.

Setup without a CUDA toolkit: AOTInductor needs `CUDA_HOME` and a C++ compiler.
`CUDA_HOME` can be a directory of symlinks into the wheel's `nvidia/cu13`
headers and libraries plus the two pieces the wheel lacks, installed with
`uv pip install --target .deps/cuda-extra "nvidia-cuda-crt==13.0.*"
"nvidia-cuda-cccl==13.0.*"`; put it in `.deps/cuda-home` and the launcher uses it. A
compiler wrapper at `.deps/inductor-cxx`, if there is one, becomes `CXX`.

Portability: the package contains kernels compiled for the GPU it was exported
on. Re-export on another machine (a different GPU generation, or a different
PyTorch version); the eager path keeps working everywhere without it.

Pitfalls met on the way, kept here because they fail silently:
- AOTInductor's in-place weight swap (`update_constant_buffer`) copies on its
  own CUDA stream and read half-converted weights (all-NaN outputs); with
  `user_managed` it ran, but constants Inductor had folded at export kept the
  old weights. Weights as inputs avoid both.
- Loading packages from several threads at once races inside LibTorch; loads
  are serialized.
- `max-autotune` matrix-multiply tuning needs more SMs than consumer GPUs have.
