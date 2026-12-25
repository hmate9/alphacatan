#pragma once

// The play-time search for games of two without trades: paired rollouts.
//
// The network's best few moves are played on for a few turns, both sides by the
// network, in the same sampled worlds (hidden cards, dice, steals and draws),
// and the network values the positions they reach at the start of one of our own
// turns. What the moves have in common, luck included, cancels in their paired
// difference; moves that are clearly behind are dropped between rounds. The
// network's own move is kept unless another beats it by more than the noise.
//
// Self-play training searches with AzSearch (az_search.hpp), not with this.
// Used like it: Begin, then Step and Deliver until Step returns kDone.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "catan/az_search.hpp"
#include "catan/game.hpp"

namespace catan_ai {

// The defaults are the settings that did best (docs/experiments.md, "Paired rollouts").
struct RolloutConfig {
  int candidates = 8;          // the network's best moves, compared with one another
  int samples = 256;           // worlds per move still in the running; 0 = the network alone
  int round = 16;              // worlds between two rounds of dropping moves
  int turns = 4;               // turns (either player's) played before the network's verdict
  float drop_z = 2.0F;         // standard errors behind the best to be dropped
  float accept_z = 1.0F;       // standard errors ahead of the network's move to replace it
  float accept_gain = 0.001F;  // and by at least this much win probability
  // Opening placements.
  int setup_samples = 128;
  int setup_turns = 8;
  float setup_accept_z = 2.0F;
};

class RolloutSearch {
 public:
  using Status = AzSearch::Status;

  // The games it is made for: two players, no trades between them.
  static bool Supports(const GameState& state) { return state.NumPlayers() == 2 && !state.DomesticTrade(); }

  void Begin(const GameState& root, const RolloutConfig& config, std::uint64_t seed);
  // Queues the next positions in `batch` (which may hold other searches' rows)
  // and returns kNeedsEvaluation, or returns kDone. The queued states stay
  // valid until the next Step.
  Status Step(AzEvalBatch& batch, int& request);
  void Deliver(const AzEvalBatch& batch, int request);
  // Out of time: decide after the round in progress.
  void Hurry() { samples_ = std::min(samples_, samples_done_); }

  int SelectedAction() const { return action_; }
  // The win probability of the player to move: the network's, and with the
  // selected move's measured gain over the network's move added.
  float RootNetworkValue() const { return root_value_; }
  float SelectedValue() const { return selected_value_; }
  int Evaluations() const { return evaluations_; }

  // Mean-zero measures of a line's dice luck: cards produced less cards
  // expected, per player (ours first) and resource, and sevens thrown less
  // expected, per player. What the paired values owe to them is regressed out.
  static constexpr int kLuck = 2 * kNumResources + 2;
  using LuckVector = std::array<float, kLuck>;
  struct Candidate {
    int action = -1;
    float prior = 0.0F;
    std::vector<float> values;     // per world
    std::vector<LuckVector> luck;  // per world
    bool dropped = false;
  };
  // The network's move first.
  const std::vector<Candidate>& Candidates() const { return candidates_; }
  struct Paired {
    double mean = 0.0, error = 0.0;
  };
  // `a` less `b` over the worlds both were played in, without the dice luck.
  static Paired Difference(const Candidate& a, const Candidate& b);

 private:
  enum class Stage { kIdle, kRoot, kPlaying, kDone };
  // One candidate played on in one world.
  struct Line {
    GameState state;
    int candidate = 0, sample = 0;
    std::uint64_t seed = 0;  // the world's, the same for every candidate
    int turn = -1;           // the turn the state's generator was last restarted for
    int rolls = 0;           // thrown so far
    bool leaf = false;       // waits for the network's verdict
    std::vector<int> legal;  // waits for the network's move among these
    LuckVector luck{};
    std::size_t answer = 0;  // where the awaited answer is, or will be, in answers_
  };
  struct Answer {
    int action = -1;
    float value = 0.0F;
  };
  bool InSetup() const { return root_.CurrentPhase() == Phase::kSetupSettlement || root_.CurrentPhase() == Phase::kSetupRoad; }
  void ChooseCandidates(const float* logits);
  void StartRound();
  void Advance(Line& line);  // plays forced moves and dice up to the next question to the network, or the end
  void Play(Line& line, int action);
  void Roll(Line& line);
  void Finish(Line& line, float value);
  bool Ask(AzEvalBatch& batch);  // queues what the lines wait for; false when nothing is new
  void TakeAnswers();
  bool EndRound();  // drops candidates; true when the search is over
  void Choose();

  Stage stage_ = Stage::kIdle;
  GameState root_;
  RolloutConfig config_;
  FastRng rng_{1};
  std::vector<int> legal_;
  std::array<double, 2> dice_shift_{};
  int player_ = 0, horizon_ = 0, samples_ = 0, samples_done_ = 0, evaluations_ = 0;
  std::vector<Candidate> candidates_;
  std::vector<Line> lines_;
  // Lines often show the network the same thing (worlds differ in what it
  // cannot see), so every answer is kept and no question is asked twice.
  std::unordered_map<std::uint64_t, std::size_t> asked_;
  std::vector<Answer> answers_;
  std::vector<std::vector<int>> queued_legal_;  // per queued row: the moves to pick from (none: a verdict)
  int action_ = -1;
  float root_value_ = 0.5F, selected_value_ = 0.5F;
};

}  // namespace catan_ai
