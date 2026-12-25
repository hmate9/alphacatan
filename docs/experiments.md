# Lab notebook

What was measured on the way to the two published networks: what worked, what
did not, and the numbers behind both. It is a record, in the order things
happened, not a manual; for that see [how-it-works.md](how-it-works.md),
[training.md](training.md) and [evaluation.md](evaluation.md).

How to read it:

- Names such as `az_v2`, `az_hu15_med`, `small_700k` or `hu15fr_62698` are
  training runs and frozen checkpoints of the time. Only the two final networks
  are published, in `models/`.
- Win rates of one seat against three have parity at 25%, one against one at 50%.
- "Points" are percentage points of win probability. ± is a 95% interval unless
  a table says otherwise.
- "Heads-up" is the 1v1 game: 15 VP, discards above 9 cards, the friendly
  robber, no trades between players.

| | Where to look |
| --- | --- |
| Why the value has to learn from results, each used once | [Learning from results](#learning-from-results-2026-11-23) |
| The run that became `models/4p` | [Board symmetries](#board-symmetries-runsaz_sym-2026-11-24) |
| How much search is worth at play time | [Play-time search](#play-time-search-more-simulations-and-whose-view-values-a-leaf-2026-11-25), and the one that helps in 1v1: [Paired rollouts](#paired-rollouts-the-1v1-play-time-search-2026-12-24) |
| Finding out why 1v1 training stalled | [Heads-up](#heads-up-1v1-15-vp-why-training-stalled-2026-11-26) |
| The last steps to `models/1v1`, and what gained nothing | [Small steps from the attacker](#small-steps-from-the-attacker-2026-12-23) |

## Adding trades: what went wrong first (2026-11-20)

Three attempts, each from scratch with the `small` network:

1. **All 80 offers as main-phase actions.** The policy's mass and the search's
   16 considered moves were mostly offers; building got crowded out. After
   10,000 steps it had not beaten the rule-based bot, and at 15,000 it lost to
   its own 10,000-step network (10.5%). Self-play also swung between accepting
   nearly every offer and declining nearly every offer.
2. **One "propose trade" action, then the offer as its own decision.** The
   main phase is balanced again (in replay targets: 70% building, 11% end
   turn, 9% propose where building is legal).
3. **TD(λ) per turn instead of per decision.** Trades triple the recorded
   decisions per game; with λ per decision the value horizon shrank to a few
   turns. λ now applies per game turn (0.91, what 0.97 per decision gave at
   about 3 decisions a turn).

What also misled: the periodic evaluation played the raw network's single most
likely move. Where building is possible the network puts 69% on building, but
spread over many roads and spots, so the single most likely move is "end turn"
in 41% of such positions. Raw-policy play then hoards cards and loses (15.6%
against the untrained network at step 5,000), while the same network with a
32-simulation search wins 82.8%. Trading runs therefore evaluate with search
(`--eval-sims 16 --eval-seeds 16`). `catan_agent az-explain` prints the search's
priors, visits and targets at positions where building is possible.

## Comparison with catanatron-agents (2026-11-20)

[CarterLagasse/catanatron-agents](https://github.com/CarterLagasse/catanatron-agents)
trains PPO and PSRO agents (graph network, JAX) in a Catanatron fork whose rules were
corrected toward the official ones. All games below ran in **that fork's engine**,
with `tools/agents_eval.py` (fork venv `.deps/agents-venv`, CPU JAX). Our agent is the
`runs/az_main` network at step 36,391 (about 1.5 hours of training), raw policy with
no search, seeing Catanatron's redacted per-seat view through the in-process bridge.
Their published 4-player agent is not in the repository, so 4-player numbers are
compared through the same reference bots; their best 1v1 agent ships as
`agents/psro-hard` and played us directly.

| Match | Ours | Theirs |
| --- | --- | --- |
| 4p, one seat vs 3× `AB:2` (parity 25%) | **58.7%** (53.0–64.1), 300 games | 4p PSRO v2: 57.7% (52.0–63.1), 300 games |
| 4p, one seat vs 3× `F` (parity 25%) | **66.0%** (60.5–71.1), 300 games | 4p PSRO v2: 59.5% (56.4–62.5), 1,000 games |
| 1v1 vs `AB:2` (parity 50%) | **69.5%** (62.8–75.5), 200 games | psro-hard: 70.0% (63.3–75.9), 200 games, our rerun; 76.6% published |
| 1v1 head to head, ours vs psro-hard | **45.5%** (38.7–52.4), 200 games | |

Our network has only ever trained on 4-player games; the 1v1 rows are zero-shot.
Their published 76.6% for psro-hard came out at 70.0% when rerun with their own
benchmark (`python -m catanatron.jax_rl.jax_player --agent agents/psro-hard
--opponents AB:2 --greedy`) on the current engine; their README notes the 1v1 agents
were trained before the rule fixes.

## Learning from results (2026-11-23)

The runs up to `runs/az_hidden` stopped improving early. Measured on its last
network (`small_700k`):

| Measurement (parity 25%) | Result |
| --- | --- |
| Network + the training search (32 sims) vs 3 raw copies | 23.9% ± 2.6 |
| 128 sims vs 3 copies at 32 / 512 sims vs 3 copies at 32 | 28.3% ± 3.9 / 28.9% ± 5.6 |
| Raw network with the heuristic doing its 8 setup placements, vs 3 raw copies | 30.7% ± 1.4 |
| Same with the heuristic's robber and steal instead | 24.3% ± 1.3 |
| Names the winner right after setup: value head / pip-count regression | 31% / 36% |
| Names the winner (opening, turns 9–24, turns 49+): value head | 31 / 38 / 53% |
| Same, a linear layer on the frozen trunk trained on who won (12,000 games) | 34 / 47 / 62% |

The search added nothing because the value it searched with was wrong, and the
value was wrong because of its target and its data:

- TD(λ 0.91 per turn) over a 76-turn game puts 0.1% of the real result into a
  setup position's target (15% on average); the rest is the network's own
  later opinion.
- Every recorded position of a game shares its board and its winner, so the
  network learns to recognise the game. One pass over 12,000 games at 32
  positions each: 98.6% on those games, 38.9% on unseen ones.
  In the trainer the same happened within 200 steps
  at 40 recorded positions a game, and still at 2.6 result-carrying positions a
  game replayed twice (77% on training batches, 44% on new games).

What `runs/az_v2` does instead:

1. **Value targets are results, used once.** Each decision becomes a value
   sample with probability `--value-prob` (`--value-prob-setup` for setup
   placements), searched or not. Value samples wait in a queue and are trained
   on exactly once, a game's samples in the same batch (up to half of a batch),
   so no position is ever trained on after the network has seen its game's
   result. Value accuracy on training batches is therefore accuracy on unseen
   games. The replay holds search targets only (`value_weight` 0).
2. **Cheap games.** Unsearched moves are sampled from the policy
   (`--fast-sims 0 --record-fast 0`): about 245k games/hour instead of 21k,
   which is what makes once-only value samples affordable.
3. **Search where it is recorded.** 64 simulations on the searched share,
   216 simulations over every legal spot for searched setup placements
   (`--setup-sims 216 --setup-considered 54 --setup-prob 0.25`), paired rounds.
4. **Trade negotiation no longer fills the data.** It is over half of all
   decisions (93 offers a game for 9 trades); its search share is 0.8% against
   3% for building decisions and 5% for the robber.
5. **Gates** in `metrics.jsonl`, `eval.jsonl` and on the dashboard: search gain
   (`searchgain` opponent), who names the winner after setup (the network's
   favourite vs the seat with the most pips: `freshOpeningAccuracy`,
   `freshOpeningPipAccuracy`), and value accuracy by third of the game against
   the VP leader (`freshValueAcc*`, `freshLeaderAcc*`).

```bash
build-az/catan_agent az-train --run-dir runs/az_v2 --init-from small_700k.pt \
    --compiled-model runs/az_v2/compiled/model.pt2 --fast-sims 0 --record-fast 0 \
    --full-prob 0.03 --full-prob-robber 0.05 --full-prob-trade 0.008 --full-sims 64 \
    --setup-sims 216 --setup-considered 54 --setup-prob 0.25 --value-prob 0.015 --value-prob-setup 0.1 \
    --value-td 1 --paired-rounds 1 --lr 2e-4 --eval-interval 10000 --eval-seeds 128 \
    --eval-opponents "heuristic,small=az:small_700k.pt,searchgain"
```

Since step 33,196 the searched share uses `--full-sims 256 --full-prob 0.02`
(about 180k games/hour), since step 52,423 `--value-prob 0.03`, and
evaluation is `--eval-seeds 512` against
`heuristic,small=...,v2_40k=az:v2_40k.pt,searchgain=searchgain:64`.

### Results and what was tried on the way (`runs/az_v2`, small network, one RTX 4070 SUPER)

Raw network as one seat against three copies of a fixed network (parity 25%):

| Step (hours) | vs old `small_700k` | vs heuristic | vs `v2_40k` (this run's step 40,000) |
| --- | ---: | ---: | ---: |
| 0 | 25.0% | ~45% | |
| 10,000 (0.5) | 39.1% | 54.7% | |
| 20,000 (1.2) | 43.9% | 56.2% | |
| 30,000 (2.2) | 48.2% | 64.1% | 40k wins 29.6% against three copies of 30k |
| 40,000 (3.3) | 59.4% | 64.6% | 25% |
| 50,000 (4.3) | 64.1% | 66.4% | 29.8% |
| 60,000 (5.1) | 63.1% | 69.0% | 31.2% |
| 80,000 (6.6) | 68.5% | 70.5% | 34.5% |
| 100,000 (8.0) | 66.9% | 71.4% | 33.4% |
| 120,000 (9.6) | 68.0% | 71.9% | 37.5% |
| 130,000 (10.3) | 68.7% | 72.0% | 36.3% |

From step 50,000 the rows are 2,048 games each (about ±2 points). Directly, over
4,096 games: step 130,000 wins 28.8% ± 1.4 against three copies of step 80,000
and 27.7% ± 1.4 against three copies of step 100,000.

In Catanatron's engine (no player trades, raw network, 200 games each as one
seat against three `AB` bots): `small_700k` 54.0% ± 6.9, step 40,000 69.5% ± 6.4.
At step 40,000 the network no longer gains from handing its setup (24.4% ± 1.9)
or its robber (22.4% ± 1.8) to the heuristic.

- **Evaluations of 512 games are too noisy to steer by** (±4 points; the step
  50,000 reading against `v2_40k` was 23.2%, 29.8% over 4,096 games). Raw
  opponents now play 2,048 games (`--eval-seeds 512`); `searchgain` caps itself
  at 128 seeds.
- **A larger network trained on the same batches** (`--shadow-preset medium`,
  3.3M parameters, eval opponent `shadow`) tied the small one from its 13,000th
  step on and never passed it, with the same value loss at the same learning
  rate. Size is not the limit at this strength; it costs 2.7x per evaluation.
- **`az-targets`** scores a search setting without training: on a few hundred
  positions it compares the search's target with a reference that gives every
  action at least 64 paired visits (`gain` = what training on the target adds
  to the policy, in points of the search's utility). On the step-60,000 network
  the reference's best move is worth about 0.85 points more than the policy;
  targets capture 0.13 / 0.04 / 0.25 of that (setup settlement / robber hex /
  other) at 64 simulations, 0.26 / 0.14 / 0.33 at 256 and 0.41 / 0.22 / 0.45 at
  768. Differences below about 0.1 are noise at 300 positions.
- **Sharper targets (`--c-scale 1.5`) were worse in training** although their
  mean gain is about 20% higher: their KL from the prior is 3–4x larger, most
  of it noise from thinly visited actions, the policy's entropy rose from 0.65
  to 0.73, and the run gained 1 point against `v2_40k` in 10,000 steps instead
  of 4. Shrinking thin estimates (`q_prior_visits`) recovers some of it in
  `az-targets` but was not trained.
- **Expanding every dice sum on the first visit to a roll**
  (`AzSearchConfig::expand_chance`, eleven evaluations) does not pay: at equal
  evaluations its targets are worse than sampled rolls with paired rounds
  (0.17 / 0.12 / 0.27 at ~230 evaluations against 0.25 / 0.15 / 0.34).
- Score weight 0 or 1 instead of 0.5 made no measurable difference to search gain.

### Where it levels off, and why (steps 60,000–110,000)

After step 60,000 the gain shrank from about 40 Elo per 10,000 steps to about
10 (step 90,000 wins 27.9% ± 1.4 against three copies of step 70,000), while
search gain stayed near 30% and the policy kept changing (its entropy fell from
0.65 to 0.55). `az-targets --other B.pt` shows what it was changing towards. It
gives one set of positions a reference search with two networks and asks how
much of the first network's best-move advantage the second confirms (its own
value for that move above the prior's average, against its own best move):

| Reference by | Setup settlement | Robber hex | Other decisions |
| --- | --- | --- | --- |
| step 100,000 again, new search seeds | 0.95 of 0.95 | 0.42 of 0.63 | 0.53 of 0.63 |
| step 90,000 | 0.56 of 0.82 | 0.29 of 0.65 | 0.39 of 0.56 |
| step 70,000 | 0.27 of 0.79 | 0.09 of 0.60 | 0.19 of 0.55 |
| step 65,000 vs the shadow network trained on the same batches | 0.20 of 1.17 | 0.22 of 0.87 | 0.04 of 0.56 |

Two networks that saw the same data and play equally well confirm a quarter or
less of each other's preferences. Most of what a search calls the better move
is that network's own value error, about a point of utility between sibling
positions, which is as large as the real differences that are left. The policy
follows it, so it moves without improving. Search settings and network size do
not touch this; the value needs more games behind each judgement.

What the run does about it since then:

- **Learning rate** 2e-4 to 7e-5 from step 93,636, then to 2e-5 from step
  113,722 (`--lr 7e-5 --lr-final 2e-5 --lr-decay-steps 8000`), so the value
  averages over several times more games. The decay is geometric from `--lr`,
  so a later stage needs `--lr` set to the rate it starts from.
- **Value target** half the result, half a TD(λ 0.95 per turn) return over the
  network's value at every later decision of the game, from step 105,919
  (`--value-bootstrap network --value-td 0.95 --value-outcome-mix 0.5`). The
  return stops at the network's opinion some turns later and so carries less
  dice luck; with once-only value samples it cannot be memorised. Its effect on
  the value loss against results was neutral over the first 6,000 steps (1.142
  before, 1.144 after).
- Against three copies of step 40,000: 33.4% at step 100,000, 35.0% at 110,000,
  37.5% at 120,000, 36.3% at 130,000; the search's target moved from 0.055 to
  0.030 nats away from the policy. Progress resumed at roughly 10 Elo per
  10,000 steps, a quarter of the early pace.

Not done, in the order I would try them:

1. **Board symmetries** were built and run next; see below.
2. **A replica as a gate.** Train a second small network on the same batches
   (`--shadow-preset small`) and track the agreement table above during
   training: it is the direct measure of value error, where value loss against
   results cannot show it (results are too noisy).
3. **Averaging two networks' values in the search**, if the replica's
   agreement stays low: independent errors halve in variance.
4. More games per hour by searching fewer decisions (`--full-prob 0.01
   --replay-ratio 4`): the learner is not the limit, the value's data is.

`--ema-decay` (self-play with averaged weights) exists and passes its smoke
test but was not used: the drift above is slower than any practical averaging
window.

### Board symmetries (`runs/az_sym`, 2026-11-24)

`include/catan/symmetry.hpp` has the 12 rotations and reflections of the island
as maps of hexes, intersections, paths, path slots and actions.
`catan_tests` checks them on 353 game positions in every orientation: the
topology is kept, an intersection's pips are its hexes' pips, a path looks the
same from both ends, building counts match, legal actions land where the image
allows them, and every image can be turned back. Harbor slots are the one thing
that does not map onto itself; the network sees harbors as intersection features.

- `--symmetry 1`: the learner draws a random orientation per sample.
- `--search-symmetry 1` (`AzSearchConfig::random_symmetry`): the search
  evaluates the root in one random orientation and each paired round's leaves
  in another. `az-eval --symmetry 1` does it for the candidate,
  `az-targets --ref-symmetry 1` and the 7th `--config` field for targets.

Measured:

| | Before (`v2_130k`) | After 14,200 steps of both flags |
| --- | --- | --- |
| Raw network shown random orientations, vs 3 copies shown the board as played | 24.2% ± 3.7 | |
| Setup settlement: the same network's reference in random orientations confirms | 0.57 of 0.92, same best spot 75% | 0.71 of 0.74, same best spot 91% |
| Robber hex / other decisions, same comparison | 0.31 of 0.52 / 0.25 of 0.42 | 0.14 of 0.30 / 0.25 of 0.36 |

So the network already played turned boards about as well, but its judgement of
setup spots depended on the orientation as much as it differs between two
networks; training on orientations removed that. Elsewhere orientation made no
difference (search noise dominates there).

`runs/az_sym` continued `runs/az_v2` from step 145,800 with both flags and the
learning rate back at 7e-5 for 10,000 steps, then decaying to 2e-5. Raw network
as one seat against three copies of the network it started from
(`v2_final.pt`), 2,048 scheduled plus 4,096 extra games:

| Step | 150,000 | 160,000 | 170,000 | 180,000 | 190,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Win rate (parity 25%) | 24.5% | 25.0% | 25.6% | 27.3% | 27.6% |

About +20 Elo after 44,000 steps, where `runs/az_v2` had been flat for its last
20,000. A control with the same learning-rate schedule and no symmetry was not
run, so how much of that is the symmetry and how much the learning-rate cycle is
open. Searching in random orientations at play time alone gives nothing
measurable: 25.7% ± 2.7 against three copies searching the board as played
(PUCT, 64 simulations, 1,024 games). The run was stopped at step 192,869;
**step 190,000 is the published 4-player network, `models/4p`**.

Diagnostics added for this: `az-eval --heuristic-setup 1` / `--heuristic-robber 1`
(the candidate leaves those decisions to the rule-based bot), `az-eval --paired 1`,
and `az-calibration --dump-observations FILE` (turn-start observations with the
winner, for training value heads outside the trainer).

## Play-time search: more simulations, and whose view values a leaf (2026-11-25)

For play the search uses paired rounds and whole halving rounds per network
call with 8 parallel leaves. Measured with `az-eval` (step 190,000), looking for
the best `--c-scale` and simulation count:

| Candidate (1 seat) | Field (3 seats) | Win (parity 25%) | VP | Rank |
| --- | --- | ---: | ---: | ---: |
| 800 sims | 96 sims | 21.1% ± 5.0 | 7.42 | 2.40 |
| 800 sims, root-view values | 96 sims | 25.4% ± 5.3 | 7.56 | 2.30 |
| 800 sims, c_scale 0.5 (both sides) | 96 sims, c_scale 0.5 | 28.5% ± 5.5 | 7.48 | 2.32 |

256 games each, the same seeds, `--c-scale 2 --score-weight 0 --paired 1
--max-batch 64 --parallel-leaves 8` unless noted. With c_scale 2, 800
simulations are not stronger than 96; with training's 0.5 they are ahead
(about +7 points over the c_scale 2 row, roughly two standard errors; the two
fields differ in c_scale too). Not yet measured: whether 3200-6400 simulations
beat 800 at 0.5.

**Whose view values a leaf.** The search evaluates every leaf from the view of
the player to move. In one game (turn 75) the agent ended its
turn instead of building a settlement it could afford: after ending the turn
the network gave us 2.3% from our own view but 12.9% from the next player's
(who cannot see our four development cards); after the settlement 2.8% and
10.8%. The search compared the two through the opponent's view and ended the
turn; from 800 simulations up it did so consistently, and its own estimate rose
to 13% against the network's 2%.
`AzSearchConfig::root_view_values` takes leaf values from the searching
player's view instead (a second row per leaf with an opponent to move). It
builds the settlement in all three such positions of that game at 96-6400
simulations, and scored the second row of the table above (+4.3 points, about
one standard error).

The catch is calibration. Over 1,000 network-only self-play games
(`az-library --sims 0`, then `az-calibration`), the two views the network is
trained on are calibrated at every stage, but a player's view of itself while
another player is to move, which root-view values rely on, is not:

| Prediction | Turns 0-20 | 21-40 | 41-60 | 61+ |
| --- | ---: | ---: | ---: | ---: |
| Own view, own turn | +0.3 | -0.3 | -0.3 | +0.3 |
| Mover's view of the others | -0.1 | +0.1 | +0.1 | -0.1 |
| Own view, another player's turn | 0.0 | +2.3 | +5.9 | +10.0 |
| Non-mover's view of the others | 0.0 | -0.8 | -2.0 | -3.3 |

(mean predicted minus actual win rate, points). Training the value head on
every seat's view, not only the mover's, would make root-view values
calibrated; until then the option stays off by default.

`az-eval --candidate-root-view 1` / `--opponent-root-view 1` set it per side;
`--max-batch` and `--parallel-leaves` set the batching.

## Heads-up (1v1, 15 VP): why training stalled (2026-11-26)

`runs/az_hu15_fr` (2 players, no player trades, 15 VP, discard above 9 cards,
friendly robber) stopped gaining after about 25,000 steps. Measured on its last
network, `hu15fr_62698`:

| Measurement | Result |
| --- | --- |
| 64 / 256 simulations against the raw network (512 games each) | 52.7% ± 4.3 / 56.1% ± 4.3 |
| Steps 40,000–62,698 averaged, against step 62,698 (8,192 games) | 49.1% ± 1.1 |
| Sampling the policy (as self-play does) against playing its best move | 45.2% ± 1.5 |
| How often the 256-simulation search overrules the policy's first choice | 4.2% of main-phase decisions |
| What an overrule is really worth (384 playouts per move) | +0.74 ± 0.37 points, 0.03 per decision |
| Value before a roll against its own expectation over the eleven sums, where ending the turn is forced | 3.6–5.1 points apart (standard deviation) |
| The same position in the twelve board orientations | 0.5 points |
| bf16 compiled inference against fp32 | 0.13 points on average |
| Own view against the next mover's view after ending the turn, with 2–3 hidden VP cards | 1–2.5 points |
| Variance of the result around the value / with the luck of every later roll subtracted | 0.132 / 0.062 |
| Best of the policy's top three moves by half the playouts, scored on the other half: ordinary decisions / robber / setup settlements | −0.01 ± 0.10 / −0.13 ± 0.06 / **+1.59 ± 0.29 points** |
| Policy's probability for its first choice of a setup settlement (median) | 95% |
| Setup positions where the second choice is really better by more than 6 points | 11% (1.6% expected from playout noise) |
| Regression of the value's error on production per resource, cards and VP | no gain on held-out games |
| Real gap between two setup spots explained by the policy / by the setup search's target (R², 1,000 pairs) | 0.22 / 0.30 |
| The same with the spots' pips per resource, harbor and resource types added | no further gain |

What that says:

- **The search had nothing to teach.** It disagrees with the policy in one
  decision in twenty-five and is right by less than a point when it does. The
  policy's fit to its search targets is no better on training batches than the
  targets differ from the policy on new positions (KL 0.082 against 0.079):
  what the search adds is mostly its own value error.
- **About 70% of the network calls went into those searches.** A game cost
  1,420 evaluations, 165 of them to play it.
- **Setup is where the network is wrong, and self-play could not find out.**
  For ordinary decisions and for the robber, the policy's alternatives are not
  better. For setup settlements they often are, by a lot, while the policy
  plays its favourite spot about 95% of the time: the value only ever sees the
  result of that spot, at 0.8 value samples a game, against a result whose
  variance is largest there (0.24).
- **The setup search is right more often than the policy, but sees little of
  the gap.** Where playouts put the second spot more than 6 points ahead, the
  search raises it from 18% to 30%; its target explains 30% of the real gaps
  between spots, the policy 22%. What is missing is the value of the position
  after a placement, off by roughly 6 points; simple features of the spot do
  not predict the error, so it is not one bias to patch.
- Not the cause: hidden cards and whose view values a leaf, orientation, bf16,
  the noise of sampled moves in self-play, missing production features.

### Tools

- `catan_agent az-diag --checkpoint A.pt [rules] --games N --out-dir D`: plays
  network-only games and writes `viewgap.csv` (sampled end-turn decisions: own
  view, the next mover's view and the searching player's view after ending the
  turn, the search's verdict, the position in twelve orientations) and
  `luck.csv` (every decision: the value, the dice luck so far, simple
  features). `--other B.pt,C.pt` adds other networks' values of the same
  positions; comparing their squared errors against the result minus later luck
  resolves differences of about 0.0001.
- `catan_agent az-truth --checkpoint A.pt [rules] --kind main|setup|robber
  --config sims,considered,chance-values`: what a search's advice is really
  worth. With `--only-differ 1` (default) it plays out the policy's first
  choice and the search's move wherever they differ; with `--only-differ 0
  --candidates K` it plays out the policy's top K moves everywhere and reports
  how a judge using half the playouts does on the other half. Playouts sample
  the policy to the end of the game in worlds drawn from the mover's view, with
  the same world, dice and sampling seeds for every candidate of a position.
- `az-eval --candidate-temperature T` plays the candidate by sampling its
  policy; `--chance-values 1` searches with rolls as leaves.

### What was built

- **Exploring starts** (`--explore-setup P --explore-setup-temp T`): with
  probability P a game gets one exploratory setup settlement, drawn from the
  policy at temperature T. Value samples up to that move are dropped, so the
  value still describes the policy; everything after it is ordinary self-play.
- **Compute moved from search to games.** 64 simulations on 1% of decisions
  (3% of robber decisions), setup searches on 8% of placements: 422
  evaluations a game, about 900,000 games an hour instead of 360,000, with
  more search targets per second than before. By playouts, 64 simulations keep
  about three quarters of what 256 find (0.06 against 0.08 points per
  decision on the first new checkpoint, 0.03 on the old network).
- **More value samples, still used once** (`--value-batch-share`): the share of
  a batch that comes from the once-only queue, and a step runs whenever that
  many are waiting. 3,000 value samples a second instead of 540.
- **Dice luck out of the value targets** (`--value-luck 1`): every roll is
  expanded into its eleven outcomes and the luck (value after the roll minus
  the expectation) is subtracted from the result and from the TD return; rolls
  become value samples from every seat's view. It halves the target's variance
  but costs 912 evaluations a game against 165 to play it, so at this search
  budget plain games carry about twice the information per evaluation. Off in
  the current run; it pays when a game costs more than about 800 evaluations
  without it.
- **Rolls as search leaves** (`--chance-values 1`): the first visit to a roll
  is valued before the dice from the searching player's view. It needs the
  turn-start values that `--value-luck` trains; measured neutral at 256
  simulations (overrules worth +1.39 ± 0.36 against +1.40 ± 0.40).
- **A roll head** (`--value-luck-head 1`, `--roll-weight`): win logits per seat
  after each of the eleven dice sums, read from the position before the roll.
  For each sum it sums the hex tokens that carry that number, adds a projection
  of the summary token and applies a small MLP (the seven has a learned token
  in place of hexes). The luck of a roll is the head's prediction for the sum
  that came minus the predictions' expectation, which has mean zero whatever
  the head says, so targets stay unbiased; it costs one evaluation per roll
  instead of eleven (about 500 evaluations a game against 422). The head
  learns, on roll samples, the value target of the position after the roll.
  Within 900 steps the variance of the result around the value fell from
  0.145 to 0.077 (the full expansion: 0.062); a first version that read only
  the summary token had reached 0.124 after 9,000 steps. The compiled package
  needs the fourth output (`tools/az_compile.py export`); checkpoints from
  before load with a fresh head, a saved optimizer that lacks it is re-created,
  and the weight average follows the learner's head with a short horizon.
- **Short games** (`--short-games P --short-turns N --short-setup-prob`): a
  game gives one result for its whole setup, mostly the dice of seventy later
  turns. A short game stops at the first roll of turn N and its setup
  positions take the network's value there in place of the result. It costs a
  quarter of a full game and its setup targets carry a fraction of the noise.
- **Averaged weights for self-play and evaluation** (`--ema-decay`, existing).
  On the same positions at step 10,000 the averaged network's value error
  against luck-adjusted results was 0.00042 ± 0.00005 below the old network's,
  the learner's own weights 0.00025 ± 0.00007: most of what the value gained
  was hidden by the noise of the last few hundred steps.
- `--play-temperature` and the eval opponent `searchgain:sims:seeds`.

### Result so far (`runs/az_hu15_wide`, stopped at step 30,957)

The run started from the stalled network (after 6,364 steps of a first attempt
with the eleven-outcome luck expansion) and got the changes above in stages:
cheap searches, exploring starts and more value samples from step 0, averaged
weights and an outcome mix of 0.25 from step 5,715, the roll head from step
11,059 (the hex-pooled one from 21,322, with the learning rate raised from
1e-4 to 2.5e-4), short games and an exploratory settlement in every game from
step 15,657.

| Step | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw network against `hu15fr_62698` (4,096 games from step 10,000; ±0.8) | 51.5% | 51.7% | 52.0% | 52.3% | 51.6% | 51.9% |
| Value error against luck-adjusted results, relative to `hu15fr_62698` (±0.00006) | −0.00028 | −0.00035 | | −0.00048 | | −0.00062 |

About +12 to +16 Elo in 4.5 hours and no clear gain after step 20,000, while
the value kept getting more precise (on setup positions −0.00081, in turns
1–20 −0.00120 at step 30,000). Setup headroom was +1.23 ± 0.26 at step 10,000
(+1.59 and +1.42 on the old network) and was not measured again after short
games started. Open when the run was stopped: whether the higher learning rate
helps or hurts strength (the flat stretch begins where it was raised), and
whether the setup headroom has started to shrink.

## Heads-up, continued: the value is underfit (2026-11-26, evening)

The run resumed at step 30,957. This section is what was measured after that
and what was built for it; the run is `runs/az_hu15_wide` throughout.

### A sharper yardstick: the value against playouts

`az-truth --only-differ 0` now also reports the **value's own error**. A
position's real value is the playout result of the policy's top moves weighted
by the policy (256 playouts per move, top three moves cover 98–99% of the
policy); the product of the value's errors against the two halves of the
playouts has no playout noise in expectation.

| Network | Mid-game positions (600) | Setup placements (400) |
| --- | ---: | ---: |
| `hu15fr_62698` (before this work) | 6.08 points rms (squared 36.9 ± 3.2) | 8.48 (72.0 ± 5.7) |
| step 10,000 | 5.73 (32.9 ± 3.0) | |
| step 32,417 | 5.57 (31.0 ± 2.9) | 8.22 (67.6 ± 5.5) |
| step 50,000, averaged weights | 5.54 (30.7 ± 3.0) | 8.19 (67.0 ± 5.4) |
| step 50,000, raw weights | 5.72 (32.8 ± 3.1) | |

On the same mid-game positions the policy's second choice is really 0.91 ±
0.15 points behind its first and the third 2.43 ± 0.18. The value is wrong by
several times the differences it is asked to judge, which is the whole stall
in one line:

- Mid-game the value explains 97% of the real spread of win probabilities (34
  points) but is off by 5–6 points at every stage of the game and by 7.7 points
  where the game is balanced (value between 40% and 60%).
- At setup, where the playouts have no hidden cards to get wrong, it explains
  45% of the real spread (11.3 points; its own values spread 7.6). Before any
  settlement stands the real value of moving first varies by 9 points from
  board to board and the network's by 2.5.
- It is calibrated (truth regressed on value has slope 0.98–1.06) and the
  error does not follow VP, turn or production: a held-out linear fit on both
  players' production per resource, VP and turn explains none of it.
- It is not averaged away: the outputs of four snapshots 5,000 steps apart,
  averaged, are no better than the newest (they differ from each other by
  0.5–1.5 points while each is 5.5 from the truth). The averaged weights do
  remove the step-to-step noise of the raw learner (1.7 points).
- Fifty thousand steps of fresh games moved the squared error from 37 to 31
  mid-game and from 72 to 67 at setup.

An error that is shared by snapshots tens of millions of positions apart and
that more data barely moves is a network that cannot represent, or is not
being asked to learn, what the positions hold. The two answers to that are a
larger network and more to learn per game; both are below.

### Other measurements (playouts on positions of the step-32,417 network)

| Measurement | Result |
| --- | --- |
| 64 / 256 / 1,024 simulations on ordinary decisions: overrules, real gain there, gain per decision | 2.8% +1.71 ± 0.49, 0.05 / 4.6% +1.49 ± 0.35, 0.07 / 7.6% +1.33 ± 0.29, 0.10 |
| Setup search with 216 / 864 / 3,456 simulations: real gain per placement | +0.53 / +0.76 / +0.80 (best of the top three by half the playouts: +1.33 ± 0.24) |
| Step 10,000's first choice where it differs from step 32,417's (4.7% of ordinary decisions) | −0.03 ± 0.19: 22,000 steps taught ordinary decisions nothing measurable |
| Step 40,000's (policy gradient on since 32,417; differs in 2.3%) | +0.36 ± 0.23 |
| Setup: step 10,000 / 40,000 against step 32,417 where they differ | −2.4 ± 1.7 (8%) / +3.4 ± 2.2 (4.75%) |
| Whole classes of move (see below) | within ±0.03 points per decision of balanced |

`az-truth --other B.pt,C.pt` judges other networks on the same positions and
playouts: their first choice is treated like a search's move, and their value
is scored like the playing network's. It resolves a policy difference of a few
hundredths of a point per decision in ten minutes, where 4,096 games resolve
0.8 points of win rate.

### What was built

- **Policy gradient on value samples** (`--pg-weight W --pg-clip 0.2
  --pg-entropy B`). Every value sample at a decision whose move was drawn from
  the policy keeps that move and the acting network's probability of it. The
  learner adds the clipped surrogate of proximal policy optimisation, with the
  sample's value target (luck taken out) minus its own value of the position
  as the move's advantage. The exploratory setup settlement is always recorded
  and enters with the importance weight of its temperature-2 draw; samples
  before it carry no policy gradient. Searched decisions carry none (their
  move is the search's). Run with weight 4, entropy bonus 0.005 and
  `--value-prob 0.15`: about 1,200 samples a step, advantage 13 points rms.
- **A readout of whole classes of move** in the metrics (`pgClass_city`,
  `pgClassSe_city`, ...): the mean of advantage × (played the class − its
  probability) over decisions where the class competes with another, in points
  of win probability per unit of logit. It is the policy gradient along "play
  this kind of move more". Over 4 minutes: settlement +0.00 ± 0.02, city −0.00
  ± 0.02, road −0.00 ± 0.01, development card +0.01 ± 0.01, knight −0.03 ±
  0.01, bank trade −0.00 ± 0.01, end turn +0.00 ± 0.00: the policy has no
  systematic bias of that kind.
- **`--setup-road-sims 32`**: a setup road has two or three directions; its
  search no longer takes the settlement's 216 simulations (10% fewer
  evaluations per game).
- **The shadow network can copy first** (`--shadow-preset medium
  --shadow-distill-steps N`): for its first N steps it learns the played
  network's policy, value, VP and roll head on the batch instead of the batch's
  targets, then trains on the same batches as the main network. It keeps
  averaged weights of its own; its snapshots and the `shadow` evaluation
  opponent use them.
- **The final board as an auxiliary target** (`--future-weight 1`): every
  sample of a full game also carries who holds each intersection (settlement
  or city, by relative seat) and each path at the end of the game. Two
  training-only heads predict them from the intersection tokens and the path
  endpoints; the loss is the mean cross-entropy over the 126 targets. One win
  bit per game becomes 126 correlated targets about how the board fills in.
  The heads are not exported; checkpoints from before load with fresh ones.

### Results

Raw network, averaged weights, 4,096 games up to step 45,000 and 8,192 from
50,000 (± 0.8 and ± 0.55):

| Step | 35,000 | 40,000 | 45,000 | 50,000 | 55,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| against `hu15fr_62698` (52.0% on average over steps 15,000–30,000) | 53.6% | 52.8% | 53.3% | 54.0% | 53.5% |
| against the step-32,417 copy from just before the policy gradient | 50.9% | 50.6% | 51.1% | 50.9% | 51.2% |

The policy gradient is worth about one point of win rate, there by the first
evaluation and not growing since.

### The larger network, the final-board target and the pooled value branch (2026-11-27)

From step 58,530 the main network (`small`, 1.48M parameters with the new
heads) trained with the final-board target and the pooled value branch
(below), and a `medium` shadow (4.14M) copied it for 8,000 steps and then
trained on the same batches with the same targets. Both were scored every 15
minutes against two saved sets of played-out positions made with the step-58,530
network (800 mid-game positions, 400 setup placements).
Squared value error in points², averaged weights:

| Main-run step | 58,530 | 61,784 | 64,257 | 65,503 | 68,007 | 70,489 | 72,909 | 74,135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small`, mid-game | 44.2 | 43.5 | 42.6 | 42.4 | 42.5 | 42.4 | 42.3 | 42.4 |
| `small`, setup | 56.5 | 56.2 | 56.6 | 57.0 | 58.3 | 59.4 | 59.0 | 59.1 |
| `medium` shadow, mid-game | 45.3 (copying) | 45.3 | 40.1 | 39.8 | 40.1 | 39.7 | 38.9 | 38.4 |
| `medium` shadow, setup | 61.8 (copying) | 57.4 | 56.1 | 54.7 | 50.8 | 47.4 | 45.8 | 44.9 |

On the same sets the earlier networks read 50.4 / 59.2 (`hu15fr_62698`), 49.6
/ 54.1 (step 10,000), 45.0 / 53.3 (step 32,417), 43.8 / 53.8 (step 50,000) and
43.6 / 54.6 (step 55,000).

- **Size was a limit.** At the last reading the `medium` network is 14.2 ± 3.2
  points² better at setup and 4.0 ± 2.8 better mid-game than the `small` one on
  the same positions, 11,000 steps after it stopped copying, and its setup
  error was still falling. The earlier finding that size does not matter
  (`runs/az_v2`) compared raw, unaveraged networks by value loss against
  results and by games; neither can see a difference of this size.
- **The `small` network gained little from the two additions.** Its mid-game
  error fell by 1.8 ± 0.7 in 7,000 steps and then stopped. Its setup error
  rose by 2.7 ± 1.3, but that was the first placement only (see "Two flaws in
  the yardstick" below); on placements 2–4 it went from 51.2 to 49.5.
- The `medium` network's first choices were level with the `small` one's
  mid-game (+0.06 ± 0.08 points per decision) and at setup (−0.11 ± 0.15) at
  the switch; in games it scored 49.8% against it (4,096 games).
- The `small` network itself reached 55.4% against `hu15fr_62698` and 52.6%
  against the step-32,417 copy at step 70,000.

The run continues as `runs/az_hu15_med` (started 2026-11-27 03:22): the
`medium` network from the shadow's averaged weights, playing its own games
(224,000 games and 6,000 training steps an hour), every option carried over
from `runs/az_hu15_wide`, which is stopped at step 74,135. A `large` shadow (8
layers, width 256) next to it does not fit in 12 GB with a batch of 2,048.

- **Pooled value branch.** The value and VP heads read one summary token.
  They now add a second reading: every hex, intersection, player and global
  token goes through a shared layer (with the summary as context), the hexes
  and the intersections are averaged, the five player and global tokens are
  kept apart, and a hidden layer maps that to the seats (`pool_*` parameters).
  The roll head showed what this is worth: read from the summary it explained
  13% of the luck after 9,000 steps, read from the hex tokens 47% after 900.
  The branch's output layer starts at zero, so a network from before it keeps
  its exact outputs until the branch learns. It is part of inference: the
  compiled package and the ONNX export must be made again from a checkpoint
  that has it (the Python mirror agrees with C++ to 2.5e-5 on 512 positions
  with trained branch weights).
- **Saved truth sets.** `az-truth ... --save-set F` keeps the positions (the
  mover's observation, legal moves, the policy, the played-out moves and their
  results by half); `az-truth --device cpu --load-set F,G --other A.pt,B.pt`
  then scores any network's value error and first choices against them in
  seconds, without the GPU, with the difference to the set's network and to
  the first network listed.

### Two flaws in the yardstick, and the next size (2026-11-27, morning)

- **Hidden development cards.** The playouts draw the opponent's hidden cards
  uniformly from what is unseen. Where the opponent holds no development card
  the mid-game error of the `medium` network is 25 points², with one or two
  32–36, with three or more 92 ± 22: a player who has kept three cards for
  many turns mostly holds victory points, which the network has learned from
  real games and the playouts do not model. The mid-game numbers above mix
  both; **the positions without hidden opponent cards (389 of 800) are the
  ones to read.**
- **The first placement.** With `--explore-setup 1` every game has an
  exploratory setup settlement and value samples before it are dropped, so the
  position before the first settlement is never a value sample and its value
  drifts (squared error 44 on the original network, 73 and 92 on the `small`
  one at steps 58,530 and 74,135, 56 on the `medium` one; a constant would
  score 64). The search never uses that value for a decision. **Setup error is
  to be read on placements 2–4**; since 07:46 the run uses `--explore-setup
  0.5`, which also trains the first.

Both clean measures, on the same positions:

| Network | Mid-game, no hidden opponent cards | Setup, placements 2–4 |
| --- | ---: | ---: |
| `hu15fr_62698` | 37.0 | 63.7 |
| `small`, step 32,417 | 31.4 | 53.3 |
| `small`, step 58,530 | 29.7 | 51.2 |
| `small`, step 74,135 | 28.1 | 49.5 |
| `medium` at the switch | 27.4 | 44.4 |
| `medium`, 10,000 steps of its own run | 24.5 | 40.2 |
| `medium`, 13,455 steps | 23.9 | 39.1 |

On these the `medium` network is 4.2 ± 1.6 and 10.4 ± 2.8 better than the
`small` one it replaced, and it was still improving when it was paused for
the next test (the mixed numbers had looked flat).

**A `large` network (8 layers, width 256, 8.86M parameters) is not better.**
It copied the `medium` network for 8,045 steps as its shadow (`--freeze-main
1`: the `medium` network played and did not train; batches of 1,024 because
2,048 do not fit in 12 GB), then learned from results for 7,200 steps on the
same games: 26.2 against 23.9 mid-game (+2.3 ± 1.3) and 36.9 against 39.1 on
placements 2–4 (−2.2 ± 1.6), where the `medium` shadow at the same stage was
7–12 ahead of the `small` network at setup. Size stopped being the limit near
4M parameters. `hu15large_boot.pt` keeps it.

Strength of the `medium` run at its step 10,000 (4,096 games each): 51.9%
against the `small` network at step 74,135, 53.8% against step 32,417, 55.7%
against `hu15fr_62698`. The run's step counter went on during the `large`
test: 13,455 trained steps correspond to counter step 29,117.

At counter step 40,000 (24,300 trained steps, 2026-11-27 10:00) the `medium`
network scores 54.1% against the `small` network at step 74,135, 55.7% against
step 32,417 and 57.6% against `hu15fr_62698`; its clean value errors are 21.8
and 34.5 and still falling.

### The value from the view of a player who is not to move (2026-11-27)

The network is trained only on the view of the player to move, so its value
from another player's own view is not a prediction: over 80 games (`az-diag
--other X.pt --offview 1`) it was 7 points rms from the mover's-view value on
the `small` network and 65 points rms, 20 points optimistic, on the `medium`
one. An off-turn estimate should be taken from the mover's view, averaged over
worlds drawn from what the viewer knows, or be trained:

`--value-prob-offview P` records a decision's value sample a second time, with
probability P, from the view of a player who is not to move (no policy target).
With 0.3, after 1.7 hours the off-turn view was 2.8 points rms from the mover's
view, 0.7 points optimistic against results, and its squared error against
luck-adjusted results was 0.0094 against 0.0088.

Counter step 60,000 (44,300 trained steps, after the learning rate went from
2.5e-4 to 1e-4 at 54,696): 55.1% against the `small` network, 57.1% against
step 32,417, 60.7% against `hu15fr_62698`; clean value errors 20.7 and 30.9.

### What a play-time search is worth (2026-11-27, afternoon)

`az-truth --config SIMS,16,0,ROOTVIEW,8` searches the way one would for play (win
probability only, the board as played, batches of 64, 8 parallel leaves). On
the `medium` network at counter step 60,000, real gain per decision over the
policy's first choice by 256 playouts per move, paired:

| Decision | 96 sims | 800 sims | 6400 sims |
| --- | ---: | ---: | ---: |
| Main phase (1,200 positions) | 0.00 ± 0.03 | +0.07 ± 0.04 | +0.11 ± 0.05 |
| Setup placement (300) | +0.27 ± 0.13 | +0.53 ± 0.17 | +0.89 ± 0.21 |
| Robber (600) | −0.01 ± 0.01 | +0.02 ± 0.02 | +0.03 ± 0.03 |

6400 against 800, paired: +0.36 ± 0.14 per placement, +0.04 ± 0.03 per main
decision. Root-view values (possible since the off-view samples): +0.05 ±
0.03 on main decisions at 6400, −0.13 ± 0.10 at setup; not adopted.

In games (`az-eval --opponent self --opponent-sims 0 --compiled PKG`, the
same search options) the gain is smaller than a sum of these over a game
suggests (about 5 and 8 points):

| Search against the bare network | Win rate | VP |
| --- | ---: | ---: |
| 800 sims, 768 games | 52.7% ± 1.8 | 12.05 vs 11.68 |
| 6400 sims, 320 games | 52.5% ± 2.8 | 12.09 vs 11.67 |

So the search is sound and worth about 2.5 points; games do not show 6400
ahead of 800, playouts show it only at setup. 96 simulations
gain nothing outside setup.

### The end of the `medium` run (2026-11-28)

The run was stopped at counter step 167,039 (5.08M games) on 2026-11-28 at
10:37. Its evaluations from the afternoon of the 27th on (network only, 4,096
games each; `med60k` is the run's own counter step 60,000, an opponent since
step 110,000):

| Counter step | `hu15fr_62698` | `small` 32,417 | `small` 74,135 | `med60k` |
| ---: | ---: | ---: | ---: | ---: |
| 60,000 | 60.7% | 57.1% | 55.1% | |
| 80,000 | 60.6% | 57.2% | 56.7% | |
| 100,000 | 61.0% | 58.6% | 54.8% | |
| 110,000 | 62.9% | 58.4% | 57.0% | 52.0% |
| 130,000 | 62.7% | 59.9% | 58.4% | 52.4% |
| 150,000 | 62.7% | 61.2% | 58.7% | 52.5% |
| 160,000 | 62.1% | 60.2% | 58.4% | 52.3% |

The averaged weights at counter step 107,475 scored 52.6% ± 0.8 against
`med60k` in a separate match. Against `med60k` nothing moved from step
110,000 on; the old opponents are too weak to show gains of this size.

- A learning rate of 5e-5 (counter steps 111,930 to 131,834) changed nothing
  measurable; the run ended at 1e-4.
- The fixed truth sets were played out by the `small` network at step 58,530.
  Below about 19 (mid-game) and 27 (setup placements 2–4) their readings
  stopped following strength: they went from 18.5 / 28.5 to 19.3 / 27.7
  between counter steps 110,000 and 140,000. A set made with the current
  network is needed to go on reading value error.

### An attacker against the finished network (2026-12-22)

How far was the `medium` run's last network (step 167,039, "the target" here)
from its limit? `az-train --frozen-opponent P` trains a network only to beat a
fixed one: one seat a game learns, the other plays the target's first choice
without search. It started from the target's weights and used the policy
gradient without search, about 700,000 games an hour on a rented RTX 4090.

- **The policy gradient's own return.** Its advantages were mostly noise from
  the game's result. `--pg-td 0.8 --pg-outcome-mix 0` gives the policy
  gradient a return of its own that leans on the network's value (the value
  target is unchanged): the advantages went from 0.107 to 0.054 rms. The
  first run, without it, reached only 52%. `--pg-entropy` had
  to come down from 0.005 (the policy got more random) to 0.0005; a learning
  rate of 5e-5 worked, 2e-4 lost ground and 2e-5 stood still.
- **Averaged snapshots** scored 0.5 to 1 point above single ones. The result
  is the average of two such runs' snapshots, called `m1` below.

| The attacker against the target | Win rate |
| --- | ---: |
| Network only, 40,000 games | 54.5% ± 0.5 |
| 96 simulations each, 4,200 games | 55.6% ± 1.5 |

It is stronger in general, not only against its target. Network only, 95%
intervals ± 1.0 or less:

| Opponent | Target | Attacker |
| --- | ---: | ---: |
| `medium`, step 107,475 | 50.8% | 56.0% |
| `medium`, step 60,706 | 53.4% | 58.0% |
| `hu15fr_62698` | 63.4% | 67.5% |
| `small` (`az_hu15_wide`), step 30,957 | 60.5% | 65.1% |

**Where it comes from.** `az-compare --a A.pt --b B.pt --only KINDS` lets A
decide only some kinds of move and B the rest (`--except` the reverse); 40,000
games each, ± 0.5, on the same boards:

| The attacker decides | Win rate |
| --- | ---: |
| everything | 54.5% |
| everything but buying and playing development cards | 51.1% |
| playing development cards | 51.7% |
| buying development cards | 51.2% |
| roads | 51.0% |
| bank trades, discards, card choices | 51.0% |
| settlements and cities | 50.2% |
| the robber's place | 50.2% |
| setup | 49.9% |

A decision counts for a kind when either network's choice is of that kind. The
attacker buys more development cards, holds knights longer and has Largest Army
more often (0.55 a game against 0.44).

**It then stopped.** A second attacker against the first (48,000 steps) stayed
level with it: 50.3% ± 0.6 over 30,000 games for its averaged snapshots, and
53.5% ± 1.5 against the target with search. Two hours of ordinary self-play
from the attacker with the same return for the policy gradient gained nothing
either (49.5% on average over five evaluations). Not separated: what the
quieter return gave and what the fixed opponent gave.

### Small steps from the attacker (2026-12-23)

A day on two rented RTX 5070 Ti ($9.11) to improve on the attacker (`m1`). The
result is **the published 1v1 network, `models/1v1`**.
95% intervals, every board played from both seats:

| The new network against | Games | Win rate |
| --- | ---: | ---: |
| `m1`, network only, fresh boards | 80,000 | 51.2% ± 0.4 |
| `m1`, 96 simulations each | 4,096 | 51.7% ± 1.5 |
| the attacker's target (step 167,039), network only | 40,000 | 55.5% ± 0.5 |
| Catanatron's AlphaBeta, network only, 1v1 rules | 400 | 99.2% ± 0.8 |

With search the interval includes 50%: that match alone does not show a gain.
The Catanatron match is `tools/catanatron_eval.py --duel`.

**What it trains on.** `az-noise` splits the noise in a move's score. All
options are off by default:

- `--pg-pick C` records a move for the policy gradient with probability
  C·sqrt(1 − Σp²), clamped to 0.05–1, weighted by one over it: decisions the
  policy is unsure about are where there is something to learn. The gradient
  had about 1.3–1.5 times less noise.
- `--card-luck P` takes the luck of development card draws out of the returns,
  like `--value-luck-head` does for dice (19% less noise).
- `--own-view 1` scores a player's moves by the values from that player's own
  view. `--setup-td` gives the setup its own λ.
- `--explore-full 1 --explore-weight W` also learns from exploratory openings.

**The recipe.** The average of five networks from the day (`mix`: two attacker
runs, one self-play run, two opening runs), then self-play without search from
it: `--lr 1e-5 --ema-decay 0.9998 --own-view 1 --card-luck 0.3 --setup-td 0.97
--pg-pick 1.04 --pg-td 0.8`, 121,000 steps. A second run went on from this
one's averaged snapshots with `--lr 2e-5` for 44,000 steps. The result averages
the late snapshots of both. Against `m1`: `mix` about 50.5%, the first run at
step 54,000 51.1%, the end 51.2%. The last half added almost nothing.

**What gained nothing**, against the best network of the moment:

| Idea | Result |
| --- | ---: |
| A second attacker, against `mix`, 20,000 steps | 50.1% ± 0.7 |
| 12 layers instead of 6 (`az-deepen`, 2 hours of training) | 48.5% ± 0.6 |
| Policy taught by the search | 49.4% ± 0.4 |
| Self-play at `--lr 5e-5`, 2.5 hours | 49.8% ± 0.8 |
| Opening placements only, over a million short games an hour | no change in placement quality |
| Search's `--c-scale` 0.5, 1 or 2 (0.25 is worse) | 51.6–51.8% against no search |

A 96-simulation search is worth only 1.7 points over the network alone (51.7%
± 0.8), 400 simulations no more (± 1.6). 800 simulations on opening placements
found about 0.4 points of win rate a placement. A network of this size seems
close to what self-play can give it.

### How the 1v1 network plays (2026-12-23)

3,200 self-play games of the attacker (`m1`, the predecessor of `models/1v1`) and
1,500 of the 4-player network, both with `tools/onnx_library.py`, network only,
first choice, seed 20261223.

| | 1v1 | 4 players |
| --- | ---: | ---: |
| Turns per player | 40.1 | 16.8 |
| First seat wins | 52.0% ± 1.7 | |
| Win rate holding both Longest Road and Largest Army / neither | 98.1% / 1.8% | 99.0% / 5.3% |
| One player ends with both | 64.7% of games | 13.7% |
| Winners with Largest Army / Longest Road / neither | 77.9% / 84.3% / 1.2% | 39.1% / 62.7% / 11.7% |
| Knights played at the first chance / held 5 or more own turns | 40.6% / 27.8% | 65.3% / 3.2% |
| Own turns ended on the limit's last two cards / above the limit | 9.8% (8–9) / 0.3% | 18.6% (6–7) / 2.0% |
| Robber moves to a 6 or 8 | 40.5% | 43.4% |
| Win rate opening on 5 / 4 / 3 resources | 50.6 / 49.2 / 50.1% | 26.0 / 25.1 / 22.7% |

1v1 matches, each board from both seats: attacker against the 4-player network
97.3% ± 0.9 (1,200 games), attacker against the rule-based bot 95.5% ± 2.8
(200), 4-player network against the rule-based bot 55.0% ± 7.0 (200).

## Paired rollouts: the 1v1 play-time search (2026-12-24)

The tree search gains the 1v1 network next to nothing at play time (below, and
[above](#what-a-play-time-search-is-worth-2026-11-27-afternoon)): its simulations are
spread over a handful of turns of dice, hidden cards and replies, and the differences
between good moves are smaller than that noise. `src/rollout_search.cpp` compares the
network's best moves in the same sampled worlds instead
([how it works](how-it-works.md#playing-1v1-paired-rollouts)).

### Matches

1v1 rules with colonist.io's balanced dice, every board from both seats, played with
`models/1v1` in the harness the search was developed in. "Luck removed" subtracts, at every roll,
steal and draw, the network's value of what came less its expected value: the same win
rate on average, with a smaller error.

| | Games | Win rate | Luck removed |
| --- | ---: | ---: | ---: |
| Rollouts (an earlier version: 6 moves, "sure" moves left to the network) against the network alone | 300 | 59.3% ± 4.8 | 58.7% ± 4.3 |
| Rollouts (48 worlds, turns 3 and 4 played by a small network) against the tree search, 96 sims | 240 | 55.0% ± 5.7 | 55.0% ± 4.7 |
| Tree search, 96 sims, against the network alone | 200 | 50.0% ± 4.6 | 50.3% ± 3.5 |

These are not the settings `play` uses here. The matches had rounds of 8 worlds, a margin of
0.3 points and balanced dice; here it is rounds of 16, 0.1 points and independent dice. And
the default of 256 worlds, with the full network throughout, was compared with 48 on single
decisions (below), not in matches.

### What mattered

Measured by playing the network's own moves, recording the search's choice at each, and
valuing the difference with much longer rollouts in other worlds, in points of win rate
a game. The judge is the same network, so these run higher than the matches; they are for
comparing settings.

| | Points a game |
| --- | ---: |
| 2 / 4 turns, 16 worlds | +3.4 / +4.9 |
| 4 turns, 64 worlds | +6.6 ± 2.2 |
| Openings, 8 or 16 turns | +2.2 ± 1.2 |
| Searching also where the network gives one move 98% or more | +3.7 ± 1.9 |
| 256 worlds over 48, 4 turns (same positions) | +2.6 ± 2.2 |
| 128 worlds and 8 turns over 48 and 4 (same positions) | +2.1 ± 2.3 |

A move the network is sure of is not a safe one. The most common correction is to build
a road where the network ends its turn.

Tried without gain: 6 to 8 turns with the values along the way blended as in TD(λ), and
training the network on 100,000 of the search's corrections (+0.003 ± 0.005 points a
decision on held-out ones). Self-play with this search has not been tried,
so training still uses the tree search.
