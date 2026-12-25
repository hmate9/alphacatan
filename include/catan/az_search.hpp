#pragma once

// Gumbel AlphaZero search for Catan.
//
// The tree is a single-observer information-set tree keyed by the action
// sequence from the root. Every simulation samples a world consistent with the
// root player's view (opponents' development cards, the deck order, future
// random draws). Dice rolls are explicit chance nodes: a simulation samples a
// roll and follows (or creates) the child for that outcome, so subtrees after
// different rolls are kept apart.
//
//  * Root: Gumbel-top-k sampling plus sequential halving.
//  * Interior: the deterministic Gumbel MuZero rule argmax pi'(a) - N(a)/(1+sum N).
//  * Values: per-seat win probabilities (max^n backups) blended with a score
//    share computed from predicted final VP.
//
// LibTorch-free: leaves are evaluated through AzEvalBatch.

#include <array>
#include <cstdint>
#include <vector>

#include "catan/game.hpp"

namespace catan_ai {

inline constexpr int kAzSeats = kMaxPlayers;
inline constexpr int kAzObservationSize = GameState::kObservationSize;

struct AzEvalBatch {
  std::vector<float> observations;        // [B, kAzObservationSize]
  std::vector<std::int32_t> counts;       // [B]
  std::vector<std::int64_t> action_ids;   // [R]
  std::vector<std::int32_t> players;      // [B]
  std::vector<std::int32_t> row_offsets;  // [B]
  // The positions themselves (valid until Deliver), for evaluators that need
  // the full state, such as rollouts.
  std::vector<const GameState*> states;  // [B]
  // Outputs.
  std::vector<float> logits;  // [R]
  std::vector<float> values;  // [B, kAzSeats] win probability, observer-relative seats
  std::vector<float> vps;     // [B, kAzSeats] predicted final VP / 10, relative seats
  // [B, 11 * kAzSeats] win probability per relative seat after each dice sum
  // 2..12 (networks with a roll head; empty otherwise).
  std::vector<float> roll_values;

  int Size() const { return static_cast<int>(counts.size()); }
  int Rows() const { return static_cast<int>(action_ids.size()); }
  void Clear();
  // `symmetry` (catan/symmetry.hpp) evaluates the position's image under a
  // board symmetry: the observation and the action ids are the image's, so the
  // outputs still line up with `legal`.
  // `observer` (default: the player to move) is whose view the observation encodes.
  int Add(const GameState& state, const std::vector<int>& legal, int symmetry = 0, int observer = -1);
};

class AzEvaluator {
 public:
  virtual ~AzEvaluator() = default;
  virtual void Evaluate(AzEvalBatch& batch) = 0;
};

// Uniform priors and equal values (tests, benchmarks).
class AzUniformEvaluator : public AzEvaluator {
 public:
  void Evaluate(AzEvalBatch& batch) override;
};

// Network-free evaluator for a classic MCTS baseline: each leaf is valued by
// `rollouts` heuristic playouts of the sampled world, and the heuristic's move
// gets a prior bonus. Rollouts run on `threads` threads.
class AzRolloutEvaluator : public AzEvaluator {
 public:
  AzRolloutEvaluator(int rollouts, int threads, std::uint64_t seed);
  void Evaluate(AzEvalBatch& batch) override;

 private:
  int rollouts_;
  int threads_;
  std::uint64_t seed_;
  std::uint64_t calls_ = 0;
};

struct AzSearchConfig {
  int simulations = 32;
  int max_considered = 16;
  float c_visit = 50.0F;
  float c_scale = 0.5F;
  bool gumbel_noise = true;
  // Scale of the Gumbel noise. With no simulations the selected move is a
  // sample from the policy at this temperature (1 = the policy itself).
  float gumbel_scale = 1.0F;
  float q_prior_visits = 0.0F;
  float score_weight = 0.0F;
  float score_temperature = 1.0F;
  bool puct = false;
  float c_puct = 1.5F;
  // PUCT only: the move to play. false plays the most visited action; true
  // plays the improved policy's best action (the one the advice ranks first)
  // among actions with at least `select_min_visits` x the most visited
  // action's visits. With flat values (a decided game) visits mostly follow
  // the prior, so the most visited action can be one the search rates worse.
  // Policy selection scored 26.3% +/- 2.7 vs 3 visit-selecting copies of
  // small_700k (96 sims, 1024 games, parity 25%).
  bool select_by_policy = true;
  float select_min_visits = 0.5F;
  // Gumbel search only: every simulation of one sequential-halving round (one
  // visit to each remaining root action) plays in the same sampled world with
  // the same dice, so the actions' values differ by what the actions change,
  // not by which roll each happened to draw. Later rounds draw new worlds.
  bool paired_rounds = false;
  // Dice without sampling noise: the first simulation to reach a roll expands
  // all eleven sums (eleven evaluations, one simulation) and backs up their
  // probability-weighted value; later simulations sample a sum, go deeper below
  // it, and back up the roll node's updated expectation over all sums instead
  // of the one sampled outcome.
  bool expand_chance = false;
  // Evaluate positions in a random board orientation (a network trained with
  // --symmetry): the root in one, and every simulation's leaf in another, the
  // same for all simulations of a paired round, so that what the network gets
  // wrong about one orientation averages out over a search instead of deciding it.
  bool random_symmetry = false;
  // Gumbel search only (not with expand_chance): how many leaves one Step may
  // queue for a single evaluation. The simulations of a sequential-halving
  // round each descend a different root action's subtree, and nothing a
  // simulation reads (its subtree's statistics, the round's world) changes
  // until the phase ends, so a batch takes queued simulations in order until
  // the next one would revisit a root action still waiting for its value or
  // the phase is over. The search is the same as with 1, simulation for
  // simulation: only the number of network calls changes (800 simulations
  // over 16 actions: 801 calls -> about 190).
  int max_batch = 1;
  // With max_batch: while a batch holds fewer than this many leaves, it also
  // takes a simulation whose root action already has one in flight. Those
  // descend the same subtree before the first one's value is back, so the
  // selection counts in-flight simulations as visits (virtual visits) and a
  // second simulation reaching a leaf still waiting for its evaluation backs
  // up its own value without expanding it again. Not the same search as one
  // leaf at a time: it fills the last halving phases (two or four actions
  // left, most of the budget) up to this many leaves per network call, for
  // evaluators that run a batch's rows in parallel. 1 = off.
  int parallel_leaves = 1;
  // Leaves where an opponent is to move get their values (win and VP) from a
  // second evaluation of the same position seen from the searching player's
  // view; the policy still comes from the mover's view. Without it, a move
  // that hands the turn over is scored by the opponents' view of us, which
  // cannot see our hand or development cards: in one real game the network gave us 2.3% after ending the turn and 2.8% after
  // building a settlement from our own view, but 12.9% and 10.8% from the next
  // player's, so the search ended the turn. Costs a second row per such leaf.
  bool root_view_values = false;
  // Deals the opponents' hidden development cards by how long they have been
  // held (GameState::SampleBeliefState) instead of uniformly. Must outlive the search.
  const DevBelief* dev_belief = nullptr;
  // A roll reached for the first time is a leaf: the position before the dice
  // is valued by the network from the searching player's view (one value-only
  // row) and backed up; later visits sample a sum and go on below, as without
  // it. Needs a network trained on positions before the roll from every seat's
  // view (AzSelfPlayConfig::value_luck). Without it, ending the turn is scored
  // through one sampled roll per visit (about 3 points of dice noise each, and
  // through the next player's view) while a building move's first visit has
  // neither, so the two kinds of move are compared on unequal terms.
  bool chance_values = false;
};

struct AzSearchStats {
  int simulations = 0;
  int evaluations = 0;
  int terminal_leaves = 0;
  int collisions = 0;
  int interior_visits = 0;
  int unseen_action_visits = 0;
  int chance_visits = 0;
  int max_depth = 0;
  int tree_nodes = 0;
};

// Applies single-legal-action moves (never chance outcomes).
void AzAdvanceForced(GameState& state);

class AzSearch {
 public:
  enum class Status { kNeedsEvaluation, kDone };

  void Begin(const GameState& root, const AzSearchConfig& config, std::uint64_t seed);
  Status Step(AzEvalBatch& batch, int& request);
  void Deliver(const AzEvalBatch& batch, int request);

  bool Done() const { return phase_ == Phase::kDone; }
  int RootPlayer() const { return root_player_; }
  const std::vector<int>& RootActions() const { return root_actions_; }
  int SelectedAction() const { return selected_action_; }
  const std::vector<float>& ImprovedPolicy() const { return improved_policy_; }
  const std::vector<float>& PriorPolicy() const { return prior_policy_; }
  const std::vector<int>& RootVisits() const { return root_visits_; }
  // Per root action: the searching player's utility as the search saw it
  // (visited actions: their mean, shrunk by q_prior_visits; others: the mixed value).
  const std::vector<float>& RootQ() const { return root_q_; }
  float RootNetworkValue() const { return root_network_value_; }
  const std::array<float, kAzSeats>& RootNetworkValues() const { return root_network_values_; }
  const std::array<float, kAzSeats>& RootNetworkVps() const { return root_network_vps_; }
  float RootSearchValue() const { return root_search_value_; }
  const std::array<float, kAzSeats>& RootSearchValues() const { return root_search_values_; }
  const std::array<float, kAzSeats>& RootImprovedValues() const { return root_improved_values_; }
  const std::array<float, kAzSeats>& RootSelectedValues() const { return root_selected_values_; }
  const AzSearchStats& Stats() const { return stats_; }

 private:
  enum class Phase { kIdle, kRootEval, kSimulating, kDone };
  static constexpr int kChancePlayer = -2;
  static constexpr int kChanceAction = 100000;  // + dice sum
  struct Edge {
    int action = -1;
    float logit = 0.0F;
    int child = -1;
  };
  struct Node {
    int player = -1;
    int visits = 0;
    int in_flight = 0;  // simulations through this node waiting for their leaf's evaluation
    bool expanded = false;
    std::array<float, kAzSeats> value_sum{};
    std::array<float, kAzSeats> win_sum{};
    std::array<float, kAzSeats> network_value{};
    std::vector<Edge> edges;
  };

  int NewNode();
  void Expand(int node, const std::vector<int>& legal, const float* logits,
              const std::array<float, kAzSeats>& utility);
  float ChildQ(const Edge& edge, int player) const;
  int SelectInterior(int node, const std::vector<int>& legal);
  int SelectPuct(int node, const std::vector<int>& legal);
  int ChanceChild(int node, int outcome);
  void Backup(const std::vector<int>& path, const std::array<float, kAzSeats>& utility,
              const std::array<float, kAzSeats>& win);
  std::array<float, kAzSeats> Utility(const std::array<float, kAzSeats>& win,
                                      const std::array<float, kAzSeats>& vp) const;
  float Sigma(float q, int max_visits) const;
  void StartRootSearch(const float* logits, const std::array<float, kAzSeats>& win,
                       const std::array<float, kAzSeats>& vp);
  void FinishPhaseIfNeeded();
  void QueueRounds(int rounds);
  bool HasChanceChildren(int node) const;
  bool ChanceExpectation(int node, std::array<float, kAzSeats>& utility, std::array<float, kAzSeats>& win) const;
  void FinishChanceExpansion(const AzEvalBatch* batch, int request);
  void Finalize();
  std::array<float, kAzSeats> TerminalValue(const GameState& state) const;
  std::array<float, kAzSeats> RelativeToAbsolute(const float* rel, int observer) const;

  AzSearchConfig config_;
  FastRng rng_{1};
  Phase phase_ = Phase::kIdle;
  GameState root_;
  int root_player_ = -1;
  int players_ = 4;
  std::vector<int> root_actions_;
  std::vector<Node> nodes_;
  std::vector<float> root_logits_;
  std::vector<float> gumbel_;
  std::vector<int> remaining_;
  std::vector<int> phase_queue_;
  std::vector<std::uint64_t> phase_seeds_;  // per queue entry: its round's seed
  std::size_t phase_cursor_ = 0;
  int simulations_done_ = 0;
  std::vector<int> path_;
  // Leaves queued for evaluation (more than one only with max_batch > 1).
  // Reserved up front: the batch keeps pointers to their states.
  struct PendingLeaf {
    std::vector<int> path;
    int node = -1;
    int root_index = -1;
    int row = -1;
    int value_row = -1;  // root_view_values: the row seen from the searching player
    bool collision = false;
    bool chance = false;  // chance_values: a roll valued as a leaf
    GameState state;
    std::vector<int> legal;
  };
  std::vector<PendingLeaf> pending_;
  std::vector<int> root_in_flight_;
  void MarkInFlight(const std::vector<int>& path, int delta);
  // A roll being expanded: one entry per dice sum.
  struct ChanceLeaf {
    GameState state;
    std::vector<int> legal;
    int child = -1;
    float probability = 0.0F;
    bool evaluate = false;
  };
  std::vector<ChanceLeaf> pending_chance_;
  std::vector<int> scratch_legal_;
  int selected_action_ = -1;
  std::vector<float> improved_policy_;
  std::vector<float> prior_policy_;
  std::vector<int> root_visits_;
  std::vector<float> root_q_;
  float root_network_value_ = 0.0F;
  float root_utility_ = 0.0F;
  std::array<float, kAzSeats> root_network_values_{};
  std::array<float, kAzSeats> root_network_vps_{};
  float root_search_value_ = 0.0F;
  std::array<float, kAzSeats> root_search_values_{};
  std::array<float, kAzSeats> root_improved_values_{};
  std::array<float, kAzSeats> root_selected_values_{};
  AzSearchStats stats_;
};

void AzSoftmaxInPlace(std::vector<float>& values);

}  // namespace catan_ai
