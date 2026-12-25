#pragma once

// Self-play games and evaluation arenas built on AzSearch. LibTorch-free.

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "catan/az_search.hpp"
#include "catan/game.hpp"
#include "catan/rollout_search.hpp"

namespace catan_ai {

std::uint16_t AzFloatToHalf(float value);
float AzHalfToFloat(std::uint16_t value);

struct AzSample {
  std::vector<std::uint16_t> observation;  // fp16 [kAzObservationSize]
  std::vector<std::uint16_t> action_ids;   // [n]
  std::vector<float> policy;               // improved policy [n]; all zero = value-only sample
  std::array<std::uint16_t, GameState::kHiddenSize> hidden{};  // fp16 auxiliary target
  std::array<float, kAzSeats> outcome{};       // win share, observer-relative seats
  std::array<float, kAzSeats> value_target{};  // TD(lambda) target, relative seats
  std::array<float, kAzSeats> final_vp{};      // final VP / 10, relative seats
  std::int8_t players = 4;
  std::uint8_t value_weight = 1;
  // Roll samples (value_luck_head): the dice sum that came, minus 2 (-1: not a
  // roll), and the value target of the position after it, relative seats.
  std::int8_t roll = -1;
  std::array<float, kAzSeats> roll_target{};
  // Policy gradient (pg_weight > 0): the move played here (index into
  // action_ids), the acting network's probability of it, and the importance
  // weight of the draw (1 when it was sampled from that policy). The learner
  // scores the move by value_target minus its own value of this position.
  std::int16_t taken = -1;
  float behavior = 0.0F;
  float pg_weight = 0.0F;
  // What the move is scored by: the mover's TD return with the policy
  // gradient's own lambda and outcome mix (AzSelfPlayConfig::pg_td_lambda).
  float pg_target = 0.0F;
  // The learner scores this policy temperature's probability of the move, and
  // `behavior` is the acting network's at the same temperature (not 1 for
  // exploratory moves with explore_full_weight).
  float pg_temperature = 1.0F;
  // The board at the end of the game (auxiliary target; empty = none, as for
  // short games): per intersection 0 = empty, else 1 + 2 * relative seat +
  // (city ? 1 : 0); then per path 0 = empty, else 1 + relative seat.
  std::vector<std::uint8_t> future;  // [kNumVertices + kNumEdges]
  float search_value = 0.0F;
  float network_value = 0.0F;

  std::size_t Bytes() const;
};

struct AzGameConfig {
  int players = 4;
  int max_turns = 400;
  // Extra starting VP (short-game curriculum) and the share of self-play games
  // that use it; evaluation always plays full games when the share is below 1.
  int bonus_vp = 0;
  double bonus_vp_probability = 1.0;
  bool domestic_trade = true;
  int victory_target = kVictoryTarget;
  int discard_limit = kDiscardLimit;
  int friendly_robber_vp = 0;
};

struct AzSelfPlayConfig {
  AzGameConfig game;
  AzSearchConfig full_search{.simulations = 32, .max_considered = 16, .score_weight = 0.5F};
  AzSearchConfig fast_search{.simulations = 16, .max_considered = 4, .score_weight = 0.5F};
  double full_search_probability = 1.0;
  // The same share for robber decisions (robber hex, victim, discards) and for
  // trade negotiation (the offer, answers, picking a partner); negative = the
  // share above. Trade negotiation is more than half of all decisions.
  double full_search_probability_robber = -1.0;
  double full_search_probability_trade = -1.0;
  // Decisions with at most 3 legal actions (answering an offer, picking a
  // trade partner, most steals and discards) search with this many
  // simulations instead (0 = same as the full search).
  int small_decision_simulations = 16;
  // Setup placements (settlements and their roads, 8 decisions a game) search
  // with this many simulations over up to setup_considered actions, always as
  // full, recorded searches and never capped as small decisions (0 = searched
  // like any other decision). They shape the whole game and cost little.
  int setup_simulations = 0;
  // Setup roads search with at most this many simulations (0 = setup_simulations).
  int setup_road_simulations = 0;
  int setup_considered = 16;
  // Share of setup placements that get that search (the rest are played like
  // an unsearched decision).
  double setup_search_probability = 1.0;
  // Which recorded positions carry the game's result as a value target. Every
  // position of a game shares its board and its winner, so a network shown many
  // of them learns to recognise the game instead of judging the position: after
  // 4 positions a game it still improved on unseen games, after 8 it got worse
  // (docs/experiments.md). With a share >= 0 each decision becomes a value
  // sample with that probability, searched or not (unsearched ones carry no
  // policy target), and searched positions outside the draw train the policy
  // only. Negative = every recorded position carries the result.
  double value_sample_probability = -1.0;
  double value_sample_probability_setup = -1.0;  // negative = the share above
  bool record_fast = true;
  // TD(lambda) value targets, with lambda applied per game turn rather than
  // per recorded decision: trades add many decisions per turn (offers,
  // answers), and a per-decision lambda would shrink the horizon to a few turns
  // and leave early positions learning from flat bootstrap values. 0.91 per turn
  // is what 0.97 per decision gave at about 3 decisions a turn without trading.
  double value_td_lambda = 0.91;
  // improved | visits | selected: the searched value of later recorded
  // positions. network: the network's own value at every later decision,
  // searched or not, which is what sparse value samples need (few positions
  // are recorded, but every decision has a root evaluation). With
  // value_outcome_mix m the target is m * result + (1 - m) * TD(lambda) return:
  // the return carries less dice luck than the bare result (it stops at the
  // network's opinion some turns later), the result keeps it honest.
  std::string value_bootstrap = "improved";
  double value_outcome_mix = 0.0;
  // Dice luck taken out of the value targets (value_bootstrap = network). At
  // every roll the game evaluates the position after each of the eleven sums
  // (and the position before the roll): the luck of the roll is the value
  // after the sum that came minus the expectation over all sums, per seat.
  // A target then subtracts the luck of every later roll from what it is made
  // of: result minus later luck has the same expectation as the result for any
  // network (each roll's luck has mean zero given the position before it) and
  // less variance the better the network is; the TD(lambda) return loses the
  // luck of the rolls it spans the same way and bootstraps on the roll's
  // expectation at each turn start. Measured on an early 1v1 network:
  // the result's variance around the network's value falls from 0.132 to 0.062.
  // Rolls also become value samples (the roller's view of the position before
  // the roll, probability value_sample_probability_roll, negative = the share
  // of ordinary decisions), so the network can value turn starts.
  bool value_luck = false;
  double value_sample_probability_roll = -1.0;
  // The same luck from one evaluation per roll: the network's roll head
  // predicts, from the position before the dice, the win probabilities after
  // each of the eleven sums, and the luck of a roll is its prediction for the
  // sum that came minus the predictions' expectation. That has mean zero for
  // any head, so targets stay unbiased; how much variance it removes depends
  // on how well the head predicts. The head is trained on roll samples (the
  // roller's view): its output for the sum that came learns the value target
  // of the position after the roll. Takes precedence over value_luck.
  bool value_luck_head = false;
  // Exploring starts. The policy puts about 95% on one spot for a setup
  // settlement, so self-play almost never plays another and the value never
  // learns what the others are worth: on an early 1v1 network the second choice was
  // really better by more than 6 points in 11% of setup positions (az-truth).
  // With this probability a game gets one exploratory setup
  // settlement (a uniformly drawn one of its 2 x players): that move is sampled
  // from the policy at explore_setup_temperature instead of the usual move.
  // Everything after it is ordinary self-play, so value samples after it are
  // values of the current policy; value samples up to and including it are
  // dropped (their result comes from a move the policy would not have made).
  double explore_setup_probability = 0.0;
  double explore_setup_temperature = 2.0;
  // Short games, for setup values. A game gives one result for its whole setup,
  // and that result is mostly the dice of seventy later turns. With this
  // probability a game stops at the first roll of turn short_game_turns and its
  // setup positions take the network's value there (and its predicted final VP)
  // in place of the result: a TD target over those few turns, with their luck
  // taken out by the roll head. Such a game costs about a fifth of a full one.
  // Only setup positions of a short game become value samples; its searched
  // positions train the policy as usual. Needs value_luck_head (the stop is
  // valued before a roll). short_setup_search_probability replaces
  // setup_search_probability in short games (negative = the same).
  double short_game_probability = 0.0;
  int short_game_turns = 14;
  double short_setup_search_probability = -1.0;
  // Policy gradient: recorded decisions whose move was drawn from the policy
  // carry that move (AzSample::taken, behavior, pg_weight), and the
  // exploratory setup settlement is always recorded with its importance
  // weight. Searched decisions carry none: their move is the search's.
  bool policy_gradient = false;
  // A value sample at a decision is recorded a second time, with this
  // probability, from the view of a player who is not to move (no policy
  // target). The value then also holds for a spectator of another player's
  // turn: what a panel shows off its owner's turn, and what root-view search
  // values need.
  double value_sample_probability_offview = 0.0;
  // Samples of full games carry the final board (AzSample::future).
  bool future_targets = false;
  // Decisions that are not value samples are recorded for the policy gradient
  // alone with this probability (needs policy_gradient).
  double policy_gradient_probability = 0.0;
  // The policy gradient's own TD(lambda) and outcome mix (negative = those of
  // the value target; value_bootstrap = network only). The value needs the real
  // result to stay honest, but a move's score needs little noise more: a
  // shorter return leaves out what happens many turns after the move.
  double pg_td_lambda = -1.0;
  double pg_outcome_mix = -1.0;
  // Self-play in which every player's positions are scored by what that player
  // saw: its own decisions, and every roll from its own view (one more network
  // row per roll and extra player). Without it a return bootstraps on whoever
  // is to move, who does not know the scored player's cards, so half of a
  // move's score ignores what the mover knew. Needs value_luck_head.
  bool own_view = false;
  // The luck of a development card draw comes out of the buyer's own-view
  // returns as well. The network's roll head predicts it from the position
  // before the purchase: there its first kNumDevTypes outputs stand for the
  // card drawn. This share of purchases trains that prediction. Needs own_view,
  // or a frozen opponent (there every value is the learner's view already).
  double card_luck_probability = 0.0;
  // Setup positions' own lambda, for values and scores alike (negative = the
  // ones above). A placement pays off over many turns, and the network judges
  // the turns right after it as badly as the placement itself.
  double setup_td_lambda = -1.0;
  // What the exploratory setup settlement teaches. Off: the policy's gradient,
  // through an importance weight, which gives a spot the policy plays 1% of the
  // time 1% of a voice however good it proves. On: the gradient of the policy
  // at the exploration temperature, which played the move and shares its
  // logits, so a spot is heard as often as it is tried.
  bool explore_full_weight = false;
  double explore_weight = 1.0;  // ... and how many ordinary moves it counts for
  // Learn from open choices: a decision that is not a value sample is recorded
  // for the policy gradient with probability c * sqrt(1 - sum p^2), at least
  // kPgPickFloor and at most 1, and every recorded move is weighted by the
  // inverse of its chance to be recorded. 40% of the shipped network's moves
  // have a first choice above 99%: they teach next to nothing. 0 = off (the
  // flat policy_gradient_probability).
  double pg_pick = 0.0;
  // Searched moves without a value or policy-gradient target wait in the replay.
  // When the replay fills no part of a batch (--value-batch-share 1) they are
  // learned from once, like everything else.
  bool replay_searches = true;
  // Training against a frozen network (az-train --frozen-opponent) instead of
  // self-play. One seat per game, alternating, belongs to the learner; the
  // others play the frozen network's first choice, without search. Only the
  // learner's decisions are recorded, and every position is valued from the
  // learner's seat: the same position is worth something else to the frozen
  // player, and the network cannot tell from an observation whose it is.
  // Search would play the other seats with the learner's own policy, so this
  // mode is meant for policy gradient without search.
  bool frozen_opponent = false;
};

struct AzGameRecord {
  int decisions = 0;
  int full_searches = 0;
  int recorded = 0;
  int steps = 0;
  int turns = 0;
  bool truncated = false;
  int winner = -1;
  int players = 4;
  std::array<float, kAzSeats> win_share{};
  std::array<int, kAzSeats> final_vp{};
  // Per-seat end-of-game profile.
  std::array<int, kAzSeats> settlements{}, cities{}, roads{}, knights{}, dev_bought{}, vp_cards{},
      trades{}, road_length{}, resources_gained{}, offers{}, domestic_trades{};
  int longest_road = -1, largest_army = -1;
  // Search diagnostics (sums over full searches).
  double policy_kl_sum = 0.0;
  double prior_entropy_sum = 0.0;
  double improved_entropy_sum = 0.0;
  double value_error_sum = 0.0;
  double search_value_error_sum = 0.0;
  double value_ce_sum = 0.0;
  double value_correct_sum = 0.0;
  double vp_error_sum = 0.0;
  std::array<double, 3> value_correct_by_third{};
  std::array<double, 3> vp_leader_correct_by_third{};
  std::array<double, 3> positions_by_third{};
  // After setup (the last recorded setup placement): did the network's
  // favourite win, and did the seat with the most production pips (ties split)?
  double opening_games = 0.0, opening_value_correct = 0.0, opening_pips_correct = 0.0;
  double interior_visits = 0, unseen_action_visits = 0, depth_sum = 0, evaluations = 0,
         simulations = 0, terminal_leaves = 0, collisions = 0;
  // value_luck: rolls expanded; seat 0's squared luck per roll; squared gap
  // between the network's value before a roll and the expectation over the
  // eleven sums (one-step consistency of the value); and, per value sample,
  // the squared error of the network's value against the result minus later luck.
  double rolls = 0, luck_sq_sum = 0, roll_gap_sq_sum = 0, adjusted_error_sum = 0;
  // Exploring starts: 1 when the game's exploratory setup move was not the
  // move self-play would have played.
  double explored = 0;
  int learner_seat = -1;  // frozen_opponent: the seat that learns
  bool short_game = false;  // stopped early by design: not a result, left out of the game statistics
};

GameState MakeAzGame(const AzGameConfig& config, std::uint64_t seed);
void FillRecordProfile(const GameState& state, AzGameRecord& record);

inline constexpr double kPgPickFloor = 0.05;

class AzSelfPlayGame {
 public:
  AzSelfPlayGame(AzSelfPlayConfig config, std::uint64_t seed);
  // `frozen` receives the frozen opponent's decisions (config.frozen_opponent).
  bool Advance(AzEvalBatch& batch, std::vector<AzSample>& samples, std::vector<AzGameRecord>& records,
               AzEvalBatch* frozen = nullptr);
  void Deliver(const AzEvalBatch& batch, const AzEvalBatch* frozen = nullptr);
  void SetConfig(const AzSelfPlayConfig& config) { config_ = config; }

 private:
  void StartGame();
  void FinishGame(std::vector<AzSample>& samples, std::vector<AzGameRecord>& records, bool short_end = false);
  void RecordSample(bool full, bool value);
  // value_luck: queues the position after each dice sum, then reads the values.
  void BeginRoll(AzEvalBatch& batch);
  void FinishRoll(const AzEvalBatch& batch);
  void FinishRollHead(const AzEvalBatch& batch);
  void RecordRollSample(int observer, const std::array<float, kAzSeats>& seen, const std::array<float, kAzSeats>& vps,
                        const std::array<float, kAzSeats>& expected, int roll);

  // Whose view values a roll: the roller, or the learner against a frozen opponent.
  int RollObserver() const { return learner_seat_ >= 0 ? learner_seat_ : state_.TurnPlayer(); }

  AzSelfPlayConfig config_;
  FastRng rng_;
  std::uint64_t seed_base_ = 0;
  std::uint64_t game_counter_ = 0;
  GameState state_;
  AzSearch search_;
  bool searching_ = false;
  bool root_pending_ = false;  // the next evaluation is of the decision itself, not of a position in its search
  int learner_seat_ = -1;        // -1: every seat learns (self-play)
  bool frozen_waiting_ = false;  // the frozen opponent's decision is being evaluated
  bool full_search_ = false;
  bool value_sample_ = true;
  double value_share_ = 0.0;  // the chance this decision had to be a value sample
  bool setup_decision_ = false;
  bool opening_seen_ = false;
  std::array<float, kAzSeats> opening_values_{};
  int request_ = -1;
  std::vector<int> legal_;
  std::vector<AzSample> pending_;
  std::vector<int> pending_players_;
  std::vector<std::array<float, kAzSeats>> pending_values_, pending_vps_, pending_search_,
      pending_improved_, pending_selected_;
  std::vector<std::array<int, kAzSeats>> pending_current_vp_;
  std::vector<int> pending_turns_;
  // Every decision of the game (value_bootstrap = network): the network's value
  // per seat and the turn; pending_trace_ maps recorded samples to them.
  std::vector<std::array<float, kAzSeats>> trace_values_;
  std::vector<int> trace_turns_;
  std::vector<int> pending_trace_;
  // value_luck: per trace entry, the luck realised right after it (rolls; zero
  // for decisions). A roll's trace value is its expectation over the sums.
  std::vector<std::array<float, kAzSeats>> trace_luck_;
  // own_view: the same three per player, of what that player saw, and for each
  // recorded sample its entry in its player's trace.
  struct OwnTrace {
    std::vector<std::array<float, kAzSeats>> values, luck;
    std::vector<int> turns;
  };
  std::array<OwnTrace, kAzSeats> own_traces_;
  std::vector<int> pending_own_;
  std::array<int, kAzSeats> roll_view_rows_{};
  std::array<float, kNumDevTypes * kAzSeats> card_values_{};  // per card, relative to the player to move
  bool short_game_ = false;     // this game stops at short_game_turns
  bool short_done_ = false;     // ... and has been valued there
  std::array<float, kAzSeats> short_values_{}, short_vps_{};
  std::array<std::array<float, kAzSeats>, kAzSeats> short_own_{};  // own_view: that value in each player's view
  int explore_setup_ = -1;      // which setup settlement of this game explores (-1 = none)
  int setup_settlements_ = 0;   // setup settlements decided so far
  int explored_trace_ = -1;     // trace index of the exploratory decision
  bool rolling_ = false;
  std::vector<GameState> roll_states_;  // after each sum 2..12, forced moves applied
  std::array<int, 11> roll_rows_{};      // batch rows, -1 = terminal
  int roll_self_row_ = -1;
  std::array<int, kAzSeats> opening_pips_{};
  AzGameRecord record_;
};

// ---------------------------------------------------------------------------
// Arena.

enum class AzAgentKind { kNetwork, kHeuristic, kRandom };

struct AzAgent {
  std::string name;
  AzAgentKind kind = AzAgentKind::kRandom;
  AzEvaluator* evaluator = nullptr;
  AzSearchConfig search{.simulations = 0, .max_considered = 1, .gumbel_noise = false};
  // Diagnostics: a network agent that leaves these decisions to the rule-based
  // bot (setup placements; robber hex and victim), to measure how much the
  // network loses there.
  bool heuristic_setup = false;
  bool heuristic_robber = false;
  // The candidate only: another network plays its setup placements, to tell
  // how much of a difference between two networks is the opening.
  AzEvaluator* setup_evaluator = nullptr;
  // Plays with this search instead of `search` (rollout_search.hpp).
  std::optional<RolloutConfig> rollouts;
};

struct AzArenaConfig {
  AzGameConfig game;
  int base_seeds = 32;  // each seed is played once per candidate seat
  int concurrent_games = 64;
  std::uint64_t seed = 1;
};

struct AzArenaResult {
  int games = 0;
  int candidate_wins = 0;
  double win_share = 0.0;
  double candidate_vp = 0.0;
  double opponent_vp = 0.0;
  double candidate_rank = 0.0;
  int truncated = 0;
  double turns = 0.0;
  double WinRate() const { return games > 0 ? win_share / games : 0.0; }
};

AzArenaResult RunAzArena(const AzArenaConfig& config, const AzAgent& candidate, const AzAgent& opponent);

// Elo implied by a 1-vs-(n-1) win probability (Plackett-Luce winner model).
double AzEloFromWinRate(double win_rate, int players);

}  // namespace catan_ai
