# How it works

AlphaCatan learns Catan from self-play alone: no human games, no opening book,
no hand-written evaluation. Three things make Catan harder than the board games
AlphaZero was built for, and shape everything below:

- **Dice.** A roll decides more than most moves, so a single result says little
  about a single position.
- **Hidden cards.** Stolen resources, development cards and the deck are secret.
- **Up to four players** who all want something different.

```mermaid
flowchart LR
    W[Network weights] --> S[Self-play<br/>1,500 games at once]
    S -->|policy and value targets| Q[Replay buffer and<br/>once-only value queue]
    Q --> L[Learner]
    L -->|new weights| W
    L --> E[Arena: rule-based bot,<br/>earlier snapshots]
```

## The game

`include/catan/game.hpp` is the rules engine: the base game on the standard
19-hex island for 2–4 players. Random boards (no adjacent 6/8), snake setup,
production with the bank-shortage rule, discards and the robber, roads,
settlements and cities with piece limits, all five development cards (one per
turn, never on the turn bought, only the knight before the roll), longest road,
largest army, 4:1 / 3:1 / 2:1 trades with the bank, trades between players,
and the 10-VP win on the owner's turn (including at the start of a turn).

Trades between players: after rolling, the turn player may propose a trade
(one action among the building moves), then picks the offer: 1 or 2 cards of
one resource for 1 of another (40 of the 80 encoded offers; the asks for 2
cards are kept in the action space but never legal; at most 2 a turn, none
repeated, and only offers someone could pay). Every opponent who
could pay answers accept or decline in seat order; if anyone accepts, the
offerer trades with one of them or cancels. Answers are ordinary searched
decisions of the answering player, so each player accepts what raises its own
win probability. `--trade 0` plays without them. Decisions with at most 3
legal actions (answers, picking a partner) search with 16 simulations
(`--small-sims`) instead of 32; setup placements can get their own, larger
search (`--setup-sims`), since a starting road usually has only 2 or 3 options
and would otherwise fall under that cap.

Hidden information: every resource movement is public except which card a
robber steals, which only the thief and the victim see. Each player keeps a
card tracker of every other hand, the way a careful player at the table does:
the cards it knows for certain plus a count of unknown cards (hand size minus
the certain ones). A steal it did not see takes one certain card of each type
off the victim (any of them may be the one taken) and adds an unknown card to
the thief; spending, trading, discarding, monopolies, and making or accepting
an offer reveal cards again. The network sees the observer's own hand and its
trackers of the opponents (certain cards, unknown count, and how many of each
resource it cannot place), never the opponents' real hands. Development
cards in hand and the deck order are hidden too. Rules that depend on hands
use only what the deciding player knows: an offer is allowed when the offerer's
tracker says someone might pay, and every opponent who is not publicly unable
to pay is asked (one who cannot pay can only decline).

Deliberate simplifications:

- **Trades between players are simplified**: one resource type each way, up
  to 2 cards each, no counter-offers.
- Harbors sit on the printed board's nine coastal positions (the same as
  Catanatron's BASE map) with shuffled types.

`build/catan_tests` checks resource and card conservation, piece counts, the
distance rule, longest-road holder rules, that belief samples keep the
observer's observation and legal actions identical, a win at the start of
a turn, and the trade flow (offer encoding, limits, rule-based bots trading,
none with trading off). The engine runs about 1.5M actions/s on one core of an M4 Pro.

## The pieces

| Piece | Choice |
| --- | --- |
| Hidden information | Single-observer information-set search. Every simulation samples a world consistent with the searching player's view: the opponents' unknown resource cards (dealt from the cards its tracker cannot place), their development cards and the deck order, never giving an opponent enough hidden VP to have already won (`GameState::SampleBeliefState`). The opponents' trackers of one another, which the observer cannot see, become the common-knowledge tracker. |
| Chance | Dice rolls are explicit chance nodes: each simulation samples 2d6 and follows the child for that roll. Steals and card draws are sampled inside the world. |
| Root selection | Gumbel AlphaZero: Gumbel-top-k sampling of up to 16 actions, then sequential halving. |
| Interior selection | Gumbel MuZero's deterministic rule `argmax pi'(a) - N(a)/(1+ΣN)`. |
| Values | One win probability per seat (max^n backups), blended with a score share from predicted final VP (`--score-weight 0.5`). With `--value-prob` (see [Learning from results](experiments.md#learning-from-results-2026-11-23)) the value target is the game's result on a few positions per game, each trained on once. Without it: TD(λ) returns over later searched values, ending in the result, with λ per game turn (`--value-td 0.91`). |
| Policy target | The improved policy `softmax(logits + σ(completed Q))` over all legal actions. |
| Search budget | By default every non-forced move: 32 simulations over 16 considered moves, all recorded. With `--fast-sims 0 --record-fast 0` most moves are sampled from the network's policy (one evaluation) and only a share per kind of decision (`--full-prob`, `--full-prob-robber`, `--full-prob-trade`, `--setup-prob`) is searched and recorded. `--paired-rounds 1` plays each sequential-halving round in one sampled world with one set of dice for every candidate move. |
| Network | Entity transformer over 79 tokens: summary, 19 hexes, 54 intersections (each carrying its three incident paths), 4 players (observer-relative), global. Attention has a learned per-head bias for each board relation (hex–hex, hex–corner, corners on a common hex, two steps apart, adjacent). Settlement/city logits come from intersection tokens, road logits from the two endpoint tokens plus a path embedding, robber logits from hex tokens, everything else from the summary. Heads: win logits per seat, final VP per seat, and (auxiliary) the opponents' development cards and resource hands. |
| Self-play | `workers` threads × `games-per-worker` games, one batched forward per thread step, each thread with its own replica of the published weights. |
| Learner | AdamW, warmup, gradient clipping, bf16 autocast, on a **high-priority CUDA stream**: on a normal stream its kernels queue behind a dozen inference streams and a step takes seconds. Replay ratio 2. |
| Evaluation | Every `eval-interval` steps the raw policy (no search) plays one seat against three copies of each opponent, every seat rotated over common seeds: the heuristic bot, the previous snapshot, the untrained network. The opponent `searchgain[:sims]` instead plays the network with the self-play search against three copies without it. |

### Network presets

| Preset | Width | Layers | Heads | Parameters |
| --- | ---: | ---: | ---: | ---: |
| tiny | 64 | 2 | 4 | 0.29M |
| small (default; shape of `models/4p`) | 128 | 4 | 4 | 1.48M |
| medium (shape of `models/1v1`) | 192 | 6 | 6 | 4.14M |
| large | 256 | 8 | 8 | 8.86M |

Parameters include the heads used only in training (hidden cards, final board, dice).
`models/4p` is from before the pooled value branch and has 1.1M of the 1.48M in use.

On the RTX 4070 SUPER and a 16-thread CPU, `small` self-play runs about 70k
network evaluations/s (12 workers × 128 games), the forward pass alone about
70k/s at batch 256–512.

## Playing 1v1: paired rollouts

The search above is the one the networks train with. In games of two without trades,
`play`, `watch` and the Catanatron bridge use another (`src/rollout_search.cpp`). The
differences between good moves are smaller than the luck of a few turns, so instead of
spreading simulations over a tree it compares moves under the same luck:

1. The candidates are the network's 8 best moves.
2. Each is played on in the same sampled worlds (hidden cards, dice, steals and draws),
   both sides by the network's first choice, until our own turn comes round four turns
   on. The network values the position reached there from our own view.
3. Moves are compared by their difference within each world, which takes out the luck they
   share. What is left of the dice (cards produced and sevens thrown, less their
   expectation) is regressed out.
4. After every 16 worlds, moves clearly behind the best are dropped. It stops after 256
   worlds, or when nothing is left to decide.
5. The network's own move is replaced only by one that is ahead by more than a standard
   error plus 0.1 points.

Opening placements look 8 turns ahead in 128 worlds and need two standard errors.
[The lab notebook](experiments.md#paired-rollouts-the-1v1-play-time-search-2026-12-24) has the
measurements. Self-play does not use it: whether a network learns more from it is not known
yet. Four-player games keep the tree search, since this one was only made and measured for two.
