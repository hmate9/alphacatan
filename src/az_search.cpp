// Gumbel AlphaZero search over sampled hidden-information worlds with explicit
// dice chance nodes.

#include "catan/az_search.hpp"

#include "catan/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

namespace catan_ai {
namespace {
constexpr int kMaxDescentDepth = 512;
}  // namespace

void AzAdvanceForced(GameState& state) {
  std::vector<int> legal;
  while (!state.IsTerminal() && !state.IsChanceNode()) {
    state.LegalActions(legal);
    if (legal.size() != 1) return;
    state.ApplyAction(legal.front());
  }
}

void AzSoftmaxInPlace(std::vector<float>& values) {
  if (values.empty()) return;
  const float peak = *std::max_element(values.begin(), values.end());
  double total = 0.0;
  for (float& value : values) {
    value = std::exp(value - peak);
    total += value;
  }
  for (float& value : values) value = static_cast<float>(value / total);
}

void AzEvalBatch::Clear() {
  observations.clear();
  counts.clear();
  action_ids.clear();
  players.clear();
  row_offsets.clear();
  states.clear();
  logits.clear();
  values.clear();
  vps.clear();
  roll_values.clear();
}

int AzEvalBatch::Add(const GameState& state, const std::vector<int>& legal, int symmetry, int observer) {
  const std::size_t offset = observations.size();
  observations.resize(offset + kAzObservationSize);
  if (observer < 0) observer = state.CurrentPlayer();
  if (symmetry == 0) {
    state.EncodeObservation(observer, observations.data() + offset);
  } else {
    float original[kAzObservationSize];
    state.EncodeObservation(observer, original);
    SymmetryObservation(symmetry, original, observations.data() + offset);
  }
  row_offsets.push_back(static_cast<std::int32_t>(action_ids.size()));
  for (const int action : legal) action_ids.push_back(SymmetryAction(symmetry, action));
  counts.push_back(static_cast<std::int32_t>(legal.size()));
  players.push_back(state.NumPlayers());
  states.push_back(&state);
  return static_cast<int>(counts.size()) - 1;
}

void AzUniformEvaluator::Evaluate(AzEvalBatch& batch) {
  batch.logits.assign(batch.action_ids.size(), 0.0F);
  batch.values.assign(static_cast<std::size_t>(batch.Size()) * kAzSeats, 0.0F);
  batch.vps.assign(static_cast<std::size_t>(batch.Size()) * kAzSeats, 0.0F);
  batch.roll_values.assign(static_cast<std::size_t>(batch.Size()) * 11 * kAzSeats, 0.0F);
  for (int decision = 0; decision < batch.Size(); ++decision) {
    const int players = batch.players[static_cast<std::size_t>(decision)];
    for (int seat = 0; seat < players; ++seat) {
      batch.values[static_cast<std::size_t>(decision * kAzSeats + seat)] = 1.0F / static_cast<float>(players);
      for (int k = 0; k < 11; ++k) {
        batch.roll_values[static_cast<std::size_t>((decision * 11 + k) * kAzSeats + seat)] = 1.0F / static_cast<float>(players);
      }
    }
  }
}

AzRolloutEvaluator::AzRolloutEvaluator(int rollouts, int threads, std::uint64_t seed)
    : rollouts_(std::max(1, rollouts)), threads_(std::max(1, threads)), seed_(seed) {}

void AzRolloutEvaluator::Evaluate(AzEvalBatch& batch) {
  const int decisions = batch.Size();
  batch.logits.assign(batch.action_ids.size(), 0.0F);
  batch.values.assign(static_cast<std::size_t>(decisions) * kAzSeats, 0.0F);
  batch.vps.assign(static_cast<std::size_t>(decisions) * kAzSeats, 0.0F);
  const std::uint64_t call = ++calls_;
  auto work = [&](int first, int stride) {
    std::vector<int> legal;
    for (int d = first; d < decisions; d += stride) {
      const GameState& leaf = *batch.states[static_cast<std::size_t>(d)];
      const int observer = leaf.CurrentPlayer();
      const int players = leaf.NumPlayers();
      FastRng rng(MixSeed(seed_ ^ MixSeed(call * 1000003ULL + static_cast<std::uint64_t>(d))));
      leaf.LegalActions(legal);
      const int preferred = HeuristicAction(leaf, legal);
      const int offset = batch.row_offsets[static_cast<std::size_t>(d)];
      for (std::size_t k = 0; k < legal.size(); ++k) {
        batch.logits[static_cast<std::size_t>(offset) + k] = legal[k] == preferred ? 2.0F : 0.0F;
      }
      std::array<float, kAzSeats> wins{}, vps{};
      for (int r = 0; r < rollouts_; ++r) {
        GameState world = leaf.SampleBeliefState(observer, rng);
        int guard = 0;
        while (!world.IsTerminal() && ++guard < 20000) {
          if (world.IsChanceNode()) {
            world.ApplyChance(GameState::SampleDice(rng));
            continue;
          }
          world.LegalActions(legal);
          world.ApplyAction(HeuristicAction(world, legal));
        }
        const auto shares = world.Returns();
        for (int seat = 0; seat < players; ++seat) {
          wins[static_cast<std::size_t>(seat)] += shares[static_cast<std::size_t>(seat)];
          vps[static_cast<std::size_t>(seat)] += static_cast<float>(world.VictoryPoints(seat)) / 10.0F;
        }
      }
      for (int rel = 0; rel < players; ++rel) {
        const auto seat = static_cast<std::size_t>((observer + rel) % players);
        batch.values[static_cast<std::size_t>(d * kAzSeats + rel)] = wins[seat] / static_cast<float>(rollouts_);
        batch.vps[static_cast<std::size_t>(d * kAzSeats + rel)] = vps[seat] / static_cast<float>(rollouts_);
      }
    }
  };
  const int threads = std::min(threads_, std::max(1, decisions));
  if (threads <= 1) {
    work(0, 1);
    return;
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back(work, t, threads);
  for (auto& thread : pool) thread.join();
}

int AzSearch::NewNode() {
  nodes_.emplace_back();
  return static_cast<int>(nodes_.size()) - 1;
}

std::array<float, kAzSeats> AzSearch::RelativeToAbsolute(const float* rel, int observer) const {
  std::array<float, kAzSeats> absolute{};
  for (int seat = 0; seat < players_; ++seat) {
    absolute[static_cast<std::size_t>((observer + seat) % players_)] = rel[seat];
  }
  return absolute;
}

std::array<float, kAzSeats> AzSearch::TerminalValue(const GameState& state) const {
  return state.Returns();
}

void AzSearch::Begin(const GameState& root, const AzSearchConfig& config, std::uint64_t seed) {
  if (root.IsTerminal() || root.IsChanceNode()) throw std::invalid_argument("search root must be a decision");
  config_ = config;
  rng_ = FastRng(seed);
  root_ = root;
  root_player_ = root.CurrentPlayer();
  players_ = root.NumPlayers();
  root_actions_ = root.LegalActions();
  nodes_.clear();
  nodes_.reserve(static_cast<std::size_t>(std::max(64, 4 * config.simulations)));
  NewNode();
  nodes_[0].player = root_player_;
  path_.clear();
  pending_chance_.clear();
  pending_.clear();
  // The batch points at the pending states: no reallocation while they wait.
  pending_.reserve(static_cast<std::size_t>(std::max(1, config.max_batch)));
  root_in_flight_.assign(root_actions_.size(), 0);
  remaining_.clear();
  phase_queue_.clear();
  phase_cursor_ = 0;
  simulations_done_ = 0;
  selected_action_ = -1;
  improved_policy_.clear();
  prior_policy_.clear();
  root_visits_.clear();
  stats_ = {};
  phase_ = Phase::kRootEval;
}

float AzSearch::Sigma(float q, int max_visits) const {
  return (config_.c_visit + static_cast<float>(max_visits)) * config_.c_scale * q;
}

std::array<float, kAzSeats> AzSearch::Utility(const std::array<float, kAzSeats>& win,
                                              const std::array<float, kAzSeats>& vp) const {
  if (config_.score_weight <= 0.0F) return win;
  const float scale = 10.0F / std::max(1e-3F, config_.score_temperature);
  float peak = -std::numeric_limits<float>::infinity();
  for (int seat = 0; seat < players_; ++seat) peak = std::max(peak, vp[static_cast<std::size_t>(seat)]);
  std::array<float, kAzSeats> share{};
  float total = 0.0F;
  for (int seat = 0; seat < players_; ++seat) {
    const auto s = static_cast<std::size_t>(seat);
    share[s] = std::exp((vp[s] - peak) * scale);
    total += share[s];
  }
  std::array<float, kAzSeats> utility{};
  for (int seat = 0; seat < players_; ++seat) {
    const auto s = static_cast<std::size_t>(seat);
    utility[s] = (1.0F - config_.score_weight) * win[s] + config_.score_weight * share[s] / total;
  }
  return utility;
}

void AzSearch::Expand(int node, const std::vector<int>& legal, const float* logits,
                      const std::array<float, kAzSeats>& utility) {
  Node& target = nodes_[static_cast<std::size_t>(node)];
  target.expanded = true;
  target.network_value = utility;
  float peak = -std::numeric_limits<float>::infinity();
  for (std::size_t index = 0; index < legal.size(); ++index) peak = std::max(peak, logits[index]);
  double total = 0.0;
  for (std::size_t index = 0; index < legal.size(); ++index) total += std::exp(logits[index] - peak);
  const float log_total = static_cast<float>(std::log(total)) + peak;
  target.edges.clear();
  target.edges.reserve(legal.size());
  for (std::size_t index = 0; index < legal.size(); ++index) {
    target.edges.push_back({legal[index], logits[index] - log_total, -1});
  }
}

float AzSearch::ChildQ(const Edge& edge, int player) const {
  const Node& child = nodes_[static_cast<std::size_t>(edge.child)];
  return child.value_sum[static_cast<std::size_t>(player)] / static_cast<float>(child.visits);
}

int AzSearch::ChanceChild(int node_index, int outcome) {
  const int action = kChanceAction + outcome;
  {
    Node& node = nodes_[static_cast<std::size_t>(node_index)];
    node.player = kChancePlayer;
    node.expanded = true;
    for (const Edge& edge : node.edges) {
      if (edge.action == action) return edge.child;
    }
  }
  const int child = NewNode();
  nodes_[static_cast<std::size_t>(node_index)].edges.push_back({action, 0.0F, child});
  return child;
}

int AzSearch::SelectPuct(int node_index, const std::vector<int>& legal) {
  std::vector<int> candidates;
  candidates.reserve(legal.size());
  bool unseen = false;
  {
    Node& node = nodes_[static_cast<std::size_t>(node_index)];
    const float fresh_logit = -std::log(static_cast<float>(legal.size()));
    for (const int action : legal) {
      int found = -1;
      for (std::size_t edge = 0; edge < node.edges.size(); ++edge) {
        if (node.edges[edge].action == action) {
          found = static_cast<int>(edge);
          break;
        }
      }
      if (found < 0) {
        node.edges.push_back({action, fresh_logit, -1});
        found = static_cast<int>(node.edges.size()) - 1;
        unseen = true;
      }
      candidates.push_back(found);
    }
  }
  if (unseen) ++stats_.unseen_action_visits;
  const Node& node = nodes_[static_cast<std::size_t>(node_index)];
  const int player = node.player;
  const std::size_t count = candidates.size();
  std::vector<float> prior(count);
  int sum_visits = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const Edge& edge = node.edges[static_cast<std::size_t>(candidates[index])];
    prior[index] = edge.logit;
    if (edge.child >= 0) sum_visits += nodes_[static_cast<std::size_t>(edge.child)].visits;
  }
  AzSoftmaxInPlace(prior);
  const float fpu = node.network_value[static_cast<std::size_t>(player)];
  const float explore = config_.c_puct * std::sqrt(static_cast<float>(std::max(1, sum_visits)));
  int best = 0;
  float best_score = -std::numeric_limits<float>::infinity();
  for (std::size_t index = 0; index < count; ++index) {
    const Edge& edge = node.edges[static_cast<std::size_t>(candidates[index])];
    const int n = edge.child >= 0 ? nodes_[static_cast<std::size_t>(edge.child)].visits : 0;
    const float q = n > 0 ? ChildQ(edge, player) : fpu;
    const float score = q + explore * prior[index] / (1.0F + static_cast<float>(n));
    if (score > best_score) {
      best_score = score;
      best = static_cast<int>(index);
    }
  }
  return candidates[static_cast<std::size_t>(best)];
}

int AzSearch::SelectInterior(int node_index, const std::vector<int>& legal) {
  if (config_.puct) return SelectPuct(node_index, legal);
  std::vector<int> candidates;
  candidates.reserve(legal.size());
  bool unseen = false;
  {
    Node& node = nodes_[static_cast<std::size_t>(node_index)];
    const float fresh_logit = -std::log(static_cast<float>(legal.size()));
    for (const int action : legal) {
      int found = -1;
      for (std::size_t edge = 0; edge < node.edges.size(); ++edge) {
        if (node.edges[edge].action == action) {
          found = static_cast<int>(edge);
          break;
        }
      }
      if (found < 0) {
        node.edges.push_back({action, fresh_logit, -1});
        found = static_cast<int>(node.edges.size()) - 1;
        unseen = true;
      }
      candidates.push_back(found);
    }
  }
  if (unseen) ++stats_.unseen_action_visits;
  const Node& node = nodes_[static_cast<std::size_t>(node_index)];
  const int player = node.player;
  const std::size_t count = candidates.size();
  std::vector<float> prior(count), visits(count), q(count), in_flight(count);
  int sum_visits = 0;
  int max_visits = 0;
  int sum_in_flight = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const Edge& edge = node.edges[static_cast<std::size_t>(candidates[index])];
    prior[index] = edge.logit;
    const int n = edge.child >= 0 ? nodes_[static_cast<std::size_t>(edge.child)].visits : 0;
    const int f = edge.child >= 0 ? nodes_[static_cast<std::size_t>(edge.child)].in_flight : 0;
    visits[index] = static_cast<float>(n);
    in_flight[index] = static_cast<float>(f);
    q[index] = n > 0 ? ChildQ(edge, player) : 0.0F;
    sum_visits += n;
    sum_in_flight += f;
    max_visits = std::max(max_visits, n);
  }
  AzSoftmaxInPlace(prior);
  const float network_value = node.network_value[static_cast<std::size_t>(player)];
  float visited_prior = 0.0F;
  float weighted_q = 0.0F;
  for (std::size_t index = 0; index < count; ++index) {
    if (visits[index] > 0.0F) {
      visited_prior += prior[index];
      weighted_q += prior[index] * q[index];
    }
  }
  const float mixed = visited_prior > 0.0F
                          ? (network_value + static_cast<float>(sum_visits) * weighted_q / visited_prior) /
                                (1.0F + static_cast<float>(sum_visits))
                          : network_value;
  std::vector<float> improved(count);
  for (std::size_t index = 0; index < count; ++index) {
    const Edge& edge = node.edges[static_cast<std::size_t>(candidates[index])];
    const float completed =
        visits[index] > 0.0F
            ? (visits[index] * q[index] + config_.q_prior_visits * mixed) / (visits[index] + config_.q_prior_visits)
            : mixed;
    improved[index] = edge.logit + Sigma(completed, max_visits);
  }
  AzSoftmaxInPlace(improved);
  int best = 0;
  float best_score = -std::numeric_limits<float>::infinity();
  // Simulations still waiting for their leaf's value count as visits here, so
  // that batched ones spread out (zero unless parallel_leaves > 1).
  const float denominator = 1.0F + static_cast<float>(sum_visits + sum_in_flight);
  for (std::size_t index = 0; index < count; ++index) {
    const float score = improved[index] - (visits[index] + in_flight[index]) / denominator;
    if (score > best_score) {
      best_score = score;
      best = static_cast<int>(index);
    }
  }
  return candidates[static_cast<std::size_t>(best)];
}

bool AzSearch::HasChanceChildren(int node) const {
  for (const Edge& edge : nodes_[static_cast<std::size_t>(node)].edges) {
    if (edge.action >= kChanceAction) return true;
  }
  return false;
}

// The roll node's value as the expectation over all eleven sums of its
// children's mean values; false when a sum has no visited child.
bool AzSearch::ChanceExpectation(int node, std::array<float, kAzSeats>& utility, std::array<float, kAzSeats>& win) const {
  std::array<float, kAzSeats> u{}, w{};
  int found = 0;
  for (const Edge& edge : nodes_[static_cast<std::size_t>(node)].edges) {
    if (edge.action < kChanceAction || edge.child < 0) continue;
    const Node& child = nodes_[static_cast<std::size_t>(edge.child)];
    if (child.visits <= 0) return false;
    const int sum = edge.action - kChanceAction;
    const float p = static_cast<float>(6 - std::abs(sum - 7)) / 36.0F;
    for (int seat = 0; seat < kAzSeats; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      u[s] += p * child.value_sum[s] / static_cast<float>(child.visits);
      w[s] += p * child.win_sum[s] / static_cast<float>(child.visits);
    }
    ++found;
  }
  if (found != 11) return false;
  utility = u;
  win = w;
  return true;
}

void AzSearch::MarkInFlight(const std::vector<int>& path, int delta) {
  for (const int node : path) nodes_[static_cast<std::size_t>(node)].in_flight += delta;
}

void AzSearch::Backup(const std::vector<int>& path, const std::array<float, kAzSeats>& leaf_utility,
                      const std::array<float, kAzSeats>& leaf_win) {
  std::array<float, kAzSeats> utility = leaf_utility, win = leaf_win;
  for (std::size_t index = path.size(); index-- > 0;) {
    const int node = path[index];
    // Below a roll: pass up the roll's expectation, not the sampled outcome.
    if (config_.expand_chance && index + 1 < path.size() && nodes_[static_cast<std::size_t>(node)].player == kChancePlayer) {
      ChanceExpectation(node, utility, win);
    }
    Node& target = nodes_[static_cast<std::size_t>(node)];
    ++target.visits;
    for (int seat = 0; seat < kAzSeats; ++seat) {
      target.value_sum[static_cast<std::size_t>(seat)] += utility[static_cast<std::size_t>(seat)];
      target.win_sum[static_cast<std::size_t>(seat)] += win[static_cast<std::size_t>(seat)];
    }
  }
  stats_.max_depth = std::max(stats_.max_depth, static_cast<int>(path.size()) - 1);
  ++simulations_done_;
}

void AzSearch::StartRootSearch(const float* logits, const std::array<float, kAzSeats>& win,
                               const std::array<float, kAzSeats>& vp) {
  Expand(0, root_actions_, logits, Utility(win, vp));
  const Node& root = nodes_[0];
  const std::size_t count = root_actions_.size();
  root_logits_.resize(count);
  gumbel_.assign(count, 0.0F);
  for (std::size_t index = 0; index < count; ++index) {
    root_logits_[index] = root.edges[index].logit;
    if (config_.gumbel_noise) gumbel_[index] = config_.gumbel_scale * static_cast<float>(-std::log(-std::log(rng_.UniformOpen())));
  }
  root_network_values_ = win;
  root_network_vps_ = vp;
  root_network_value_ = win[static_cast<std::size_t>(root_player_)];
  root_utility_ = root.network_value[static_cast<std::size_t>(root_player_)];
  const int budget = std::max(0, config_.simulations);
  const int considered = std::max(1, std::min({config_.max_considered, static_cast<int>(count), std::max(budget, 1)}));
  std::vector<int> order(count);
  for (std::size_t index = 0; index < count; ++index) order[index] = static_cast<int>(index);
  std::partial_sort(order.begin(), order.begin() + considered, order.end(), [&](int a, int b) {
    return gumbel_[static_cast<std::size_t>(a)] + root_logits_[static_cast<std::size_t>(a)] >
           gumbel_[static_cast<std::size_t>(b)] + root_logits_[static_cast<std::size_t>(b)];
  });
  remaining_.assign(order.begin(), order.begin() + considered);
  const int total_phases = considered > 1 ? static_cast<int>(std::ceil(std::log2(considered))) : 1;
  phase_queue_.clear();
  phase_cursor_ = 0;
  phase_ = Phase::kSimulating;
  if (budget == 0 || count == 1) {
    Finalize();
    return;
  }
  const int per_action = std::max(1, budget / (total_phases * static_cast<int>(remaining_.size())));
  QueueRounds(per_action);
}

void AzSearch::QueueRounds(int rounds) {
  phase_seeds_.clear();
  for (int round = 0; round < rounds; ++round) {
    phase_queue_.insert(phase_queue_.end(), remaining_.begin(), remaining_.end());
    if (config_.paired_rounds) phase_seeds_.insert(phase_seeds_.end(), remaining_.size(), rng_.NextU64());
  }
}

void AzSearch::FinishPhaseIfNeeded() {
  if (config_.puct) return;
  if (phase_cursor_ < phase_queue_.size()) return;
  if (remaining_.size() <= 1) {
    phase_queue_.clear();
    phase_cursor_ = 0;
    return;
  }
  const Node& root = nodes_[0];
  int max_visits = 0;
  for (const Edge& edge : root.edges) {
    if (edge.child >= 0) max_visits = std::max(max_visits, nodes_[static_cast<std::size_t>(edge.child)].visits);
  }
  auto score = [&](int index) {
    const Edge& edge = root.edges[static_cast<std::size_t>(index)];
    const bool visited = edge.child >= 0 && nodes_[static_cast<std::size_t>(edge.child)].visits > 0;
    float q = root_utility_;
    if (visited) {
      const float n = static_cast<float>(nodes_[static_cast<std::size_t>(edge.child)].visits);
      q = (n * ChildQ(edge, root_player_) + config_.q_prior_visits * root_utility_) / (n + config_.q_prior_visits);
    }
    return gumbel_[static_cast<std::size_t>(index)] + root_logits_[static_cast<std::size_t>(index)] + Sigma(q, max_visits);
  };
  std::stable_sort(remaining_.begin(), remaining_.end(), [&](int a, int b) { return score(a) > score(b); });
  remaining_.resize((remaining_.size() + 1) / 2);
  phase_queue_.clear();
  phase_cursor_ = 0;
  if (remaining_.size() <= 1) return;
  const int budget = std::max(0, config_.simulations);
  const int left = budget - simulations_done_;
  if (left <= 0) return;
  const int considered = std::max(1, std::min({config_.max_considered, static_cast<int>(root_actions_.size()), std::max(budget, 1)}));
  const int total_phases = considered > 1 ? static_cast<int>(std::ceil(std::log2(considered))) : 1;
  int per_action = std::max(1, budget / (total_phases * static_cast<int>(remaining_.size())));
  if (remaining_.size() == 2) per_action = std::max(per_action, left / 2);
  QueueRounds(per_action);
}

void AzSearch::Finalize() {
  const Node& root = nodes_[0];
  const std::size_t count = root_actions_.size();
  root_visits_.assign(count, 0);
  std::vector<float> q(count, 0.0F);
  int sum_visits = 0;
  int max_visits = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const Edge& edge = root.edges[index];
    const int n = edge.child >= 0 ? nodes_[static_cast<std::size_t>(edge.child)].visits : 0;
    root_visits_[index] = n;
    if (n > 0) q[index] = ChildQ(edge, root_player_);
    sum_visits += n;
    max_visits = std::max(max_visits, n);
  }
  prior_policy_ = root_logits_;
  AzSoftmaxInPlace(prior_policy_);
  float visited_prior = 0.0F;
  float weighted_q = 0.0F;
  for (std::size_t index = 0; index < count; ++index) {
    if (root_visits_[index] > 0) {
      visited_prior += prior_policy_[index];
      weighted_q += prior_policy_[index] * q[index];
    }
  }
  const float mixed = visited_prior > 0.0F
                          ? (root_utility_ + static_cast<float>(sum_visits) * weighted_q / visited_prior) /
                                (1.0F + static_cast<float>(sum_visits))
                          : root_utility_;
  std::vector<float> completed(count);
  improved_policy_.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const float n = static_cast<float>(root_visits_[index]);
    completed[index] = root_visits_[index] > 0
                           ? (n * q[index] + config_.q_prior_visits * mixed) / (n + config_.q_prior_visits)
                           : mixed;
    improved_policy_[index] = root_logits_[index] + Sigma(completed[index], max_visits);
  }
  AzSoftmaxInPlace(improved_policy_);
  root_q_ = completed;
  int best = remaining_.empty() ? 0 : remaining_.front();
  if (config_.puct && sum_visits > 0) {
    int best_n = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    float best_p = -std::numeric_limits<float>::infinity();
    for (std::size_t index = 0; index < count; ++index) {
      const int n = root_visits_[index];
      const float qi = n > 0 ? q[index] : -1.0F;
      const float pi = prior_policy_[index];
      if (n > best_n || (n == best_n && (qi > best_q || (qi == best_q && pi > best_p)))) {
        best_n = n;
        best_q = qi;
        best_p = pi;
        best = static_cast<int>(index);
      }
    }
    if (config_.select_by_policy) {
      const float min_visits = std::max(1.0F, config_.select_min_visits * static_cast<float>(max_visits));
      for (std::size_t index = 0; index < count; ++index) {
        if (static_cast<float>(root_visits_[index]) >= min_visits &&
            improved_policy_[index] > improved_policy_[static_cast<std::size_t>(best)]) {
          best = static_cast<int>(index);
        }
      }
    }
  } else {
    float best_score = -std::numeric_limits<float>::infinity();
    for (const int index : remaining_) {
      const float score = gumbel_[static_cast<std::size_t>(index)] + root_logits_[static_cast<std::size_t>(index)] +
                          Sigma(completed[static_cast<std::size_t>(index)], max_visits);
      if (score > best_score) {
        best_score = score;
        best = index;
      }
    }
  }
  selected_action_ = root_actions_[static_cast<std::size_t>(best)];
  root_search_values_ = root_network_values_;
  root_improved_values_ = root_network_values_;
  root_selected_values_ = root_network_values_;
  if (root.visits > 0) {
    auto child_win = [&](std::size_t index, std::size_t seat) {
      const Node& child = nodes_[static_cast<std::size_t>(root.edges[index].child)];
      return child.win_sum[seat] / static_cast<float>(child.visits);
    };
    for (int seat = 0; seat < kAzSeats; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      root_search_values_[s] = root.win_sum[s] / static_cast<float>(root.visits);
      float weighted_win = 0.0F;
      for (std::size_t index = 0; index < count; ++index) {
        if (root_visits_[index] > 0) weighted_win += prior_policy_[index] * child_win(index, s);
      }
      const float mixed_win =
          visited_prior > 0.0F
              ? (root_network_values_[s] + static_cast<float>(sum_visits) * weighted_win / visited_prior) /
                    (1.0F + static_cast<float>(sum_visits))
              : root_network_values_[s];
      float improved_win = 0.0F;
      for (std::size_t index = 0; index < count; ++index) {
        improved_win += improved_policy_[index] * (root_visits_[index] > 0 ? child_win(index, s) : mixed_win);
      }
      root_improved_values_[s] = improved_win;
      if (root_visits_[static_cast<std::size_t>(best)] > 0) root_selected_values_[s] = child_win(static_cast<std::size_t>(best), s);
    }
  }
  root_search_value_ = root_search_values_[static_cast<std::size_t>(root_player_)];
  stats_.simulations = simulations_done_;
  stats_.tree_nodes = static_cast<int>(nodes_.size());
  phase_ = Phase::kDone;
}

AzSearch::Status AzSearch::Step(AzEvalBatch& batch, int& request) {
  if (phase_ == Phase::kRootEval) {
    request = batch.Add(root_, root_actions_, config_.random_symmetry ? static_cast<int>(rng_.USize(kNumSymmetries)) : 0);
    return Status::kNeedsEvaluation;
  }
  if (phase_ != Phase::kSimulating) {
    if (phase_ == Phase::kDone) return Status::kDone;
    throw std::logic_error("search has not begun");
  }
  const int budget = std::max(0, config_.simulations);
  const bool batching = config_.max_batch > 1 && !config_.puct && !config_.expand_chance;
  if (!pending_.empty()) throw std::logic_error("search stepped before its evaluations were delivered");
  // Hands the queued leaves to the evaluator.
  auto evaluate = [&]() {
    request = pending_.front().row;
    return Status::kNeedsEvaluation;
  };
  while (true) {
    const int in_flight = static_cast<int>(pending_.size());
    if (simulations_done_ + in_flight >= budget || (!config_.puct && (phase_queue_.empty() || phase_cursor_ >= phase_queue_.size()))) {
      if (in_flight > 0) return evaluate();
      Finalize();
      return Status::kDone;
    }
    if (in_flight > 0 && (in_flight >= config_.max_batch ||
                          (root_in_flight_[static_cast<std::size_t>(phase_queue_[phase_cursor_])] != 0 &&
                           in_flight >= config_.parallel_leaves))) {
      return evaluate();
    }
    const bool paired = !config_.puct && config_.paired_rounds;
    FastRng round_rng(paired ? phase_seeds_[phase_cursor_] : 1);
    FastRng& sim_rng = paired ? round_rng : rng_;
    const int sim_symmetry = config_.random_symmetry ? static_cast<int>(sim_rng.USize(kNumSymmetries)) : 0;
    const int root_index = config_.puct ? SelectPuct(0, root_actions_) : phase_queue_[phase_cursor_++];
    GameState world = root_.SampleBeliefState(root_player_, sim_rng, config_.dev_belief);
    path_.assign(1, 0);
    world.ApplyAction(root_actions_[static_cast<std::size_t>(root_index)]);
    AzAdvanceForced(world);
    int node = nodes_[0].edges[static_cast<std::size_t>(root_index)].child;
    if (node < 0) {
      node = NewNode();
      nodes_[0].edges[static_cast<std::size_t>(root_index)].child = node;
    }
    path_.push_back(node);
    bool needs_eval = false;
    bool pending_collision = false;
    bool expanding_chance = false;
    bool chance_leaf = false;
    for (int depth = 1; depth < kMaxDescentDepth; ++depth) {
      if (world.IsTerminal()) break;
      if (world.IsChanceNode()) {
        ++stats_.chance_visits;
        if (config_.chance_values && nodes_[static_cast<std::size_t>(node)].visits == 0 &&
            nodes_[static_cast<std::size_t>(node)].in_flight == 0) {
          chance_leaf = true;
          needs_eval = true;
          break;
        }
        if (config_.expand_chance && !HasChanceChildren(node)) {
          pending_chance_.clear();
          pending_chance_.reserve(11);
          for (int sum = 2; sum <= 12; ++sum) {
            ChanceLeaf leaf;
            leaf.state = world;
            leaf.state.ApplyChance(sum);
            AzAdvanceForced(leaf.state);
            leaf.child = ChanceChild(node, sum);
            leaf.probability = static_cast<float>(6 - std::abs(sum - 7)) / 36.0F;
            leaf.evaluate = !leaf.state.IsTerminal() && !leaf.state.IsChanceNode();
            if (leaf.evaluate) leaf.state.LegalActions(leaf.legal);
            pending_chance_.push_back(std::move(leaf));
          }
          expanding_chance = true;
          break;
        }
        const int outcome = GameState::SampleDice(sim_rng);
        node = ChanceChild(node, outcome);
        world.ApplyChance(outcome);
        AzAdvanceForced(world);
        path_.push_back(node);
        continue;
      }
      const int current = world.CurrentPlayer();
      Node& target = nodes_[static_cast<std::size_t>(node)];
      if (!target.expanded || target.player != current) {
        if (!target.expanded) target.player = current;
        // A leaf already queued (parallel_leaves) is expanded by its first evaluation.
        pending_collision = target.expanded || target.in_flight > 0;
        needs_eval = true;
        break;
      }
      world.LegalActions(scratch_legal_);
      ++stats_.interior_visits;
      const int edge_index = SelectInterior(node, scratch_legal_);
      const int action = nodes_[static_cast<std::size_t>(node)].edges[static_cast<std::size_t>(edge_index)].action;
      world.ApplyAction(action);
      AzAdvanceForced(world);
      int child = nodes_[static_cast<std::size_t>(node)].edges[static_cast<std::size_t>(edge_index)].child;
      if (child < 0) {
        child = NewNode();
        nodes_[static_cast<std::size_t>(node)].edges[static_cast<std::size_t>(edge_index)].child = child;
      }
      node = child;
      path_.push_back(node);
    }
    if (expanding_chance) {
      int first = -1;
      for (ChanceLeaf& leaf : pending_chance_) {
        if (!leaf.evaluate) continue;
        const int index = batch.Add(leaf.state, leaf.legal, sim_symmetry);
        if (first < 0) first = index;
      }
      if (first >= 0) {
        request = first;
        return Status::kNeedsEvaluation;
      }
      FinishChanceExpansion(nullptr, 0);
      continue;
    }
    if (needs_eval) {
      PendingLeaf& leaf = pending_.emplace_back();
      leaf.path = path_;
      leaf.node = node;
      leaf.root_index = root_index;
      leaf.collision = pending_collision;
      leaf.chance = chance_leaf;
      if (chance_leaf) {
        leaf.state = std::move(world);
        leaf.row = batch.Add(leaf.state, leaf.legal, sim_symmetry, root_player_);
      } else {
        world.LegalActions(leaf.legal);
        leaf.state = std::move(world);
        leaf.row = batch.Add(leaf.state, leaf.legal, sim_symmetry);
        leaf.value_row = config_.root_view_values && leaf.state.CurrentPlayer() != root_player_
                             ? batch.Add(leaf.state, {}, sim_symmetry, root_player_)
                             : -1;
      }
      if (pending_collision) ++stats_.collisions;
      if (!batching) return evaluate();
      ++root_in_flight_[static_cast<std::size_t>(root_index)];
      MarkInFlight(leaf.path, 1);
      continue;
    }
    ++stats_.terminal_leaves;
    if (world.IsTerminal()) {
      const auto win = TerminalValue(world);
      std::array<float, kAzSeats> vp{};
      for (int seat = 0; seat < players_; ++seat) {
        vp[static_cast<std::size_t>(seat)] = static_cast<float>(world.VictoryPoints(seat)) / 10.0F;
      }
      Backup(path_, Utility(win, vp), win);
    } else {
      Backup(path_, nodes_[0].network_value, root_network_values_);
    }
    // Halving waits for the leaves still out: the phase ends only with all its values in.
    if (pending_.empty()) FinishPhaseIfNeeded();
  }
}

void AzSearch::Deliver(const AzEvalBatch& batch, int request) {
  if (phase_ != Phase::kRootEval && phase_ != Phase::kSimulating) {
    throw std::logic_error("unexpected search evaluation");
  }
  if (!pending_chance_.empty()) {
    FinishChanceExpansion(&batch, request);
    return;
  }
  const bool has_vp = batch.vps.size() == batch.values.size();
  // One row's outputs, in absolute seats.
  auto outputs = [&](int row, int observer, std::array<float, kAzSeats>& win, std::array<float, kAzSeats>& vp) {
    ++stats_.evaluations;
    const auto r = static_cast<std::size_t>(row);
    win = RelativeToAbsolute(batch.values.data() + r * kAzSeats, observer);
    vp = has_vp ? RelativeToAbsolute(batch.vps.data() + r * kAzSeats, observer) : std::array<float, kAzSeats>{};
    return batch.logits.data() + batch.row_offsets[r];
  };
  std::array<float, kAzSeats> win{}, vp{};
  if (phase_ == Phase::kRootEval) {
    const float* logits = outputs(request, root_player_, win, vp);
    StartRootSearch(logits, win, vp);
    return;
  }
  if (pending_.empty()) throw std::logic_error("no leaf awaits evaluation");
  for (const PendingLeaf& leaf : pending_) {
    if (leaf.chance) {
      // The position before the dice, from the searching player's view.
      outputs(leaf.row, root_player_, win, vp);
      Backup(leaf.path, Utility(win, vp), win);
      continue;
    }
    const float* logits = outputs(leaf.row, leaf.state.CurrentPlayer(), win, vp);
    if (leaf.value_row >= 0) outputs(leaf.value_row, root_player_, win, vp);
    const auto utility = Utility(win, vp);
    if (!leaf.collision) Expand(leaf.node, leaf.legal, logits, utility);
    Backup(leaf.path, utility, win);
  }
  for (const PendingLeaf& leaf : pending_) {
    if (root_in_flight_[static_cast<std::size_t>(leaf.root_index)] == 0) continue;  // queued unbatched
    --root_in_flight_[static_cast<std::size_t>(leaf.root_index)];
    MarkInFlight(leaf.path, -1);
  }
  pending_.clear();
  FinishPhaseIfNeeded();
}

// Gives each dice sum's child its value (from the batch, or the result when
// the roll ended the game) and backs up their expectation as one simulation.
void AzSearch::FinishChanceExpansion(const AzEvalBatch* batch, int request) {
  std::array<float, kAzSeats> expected_utility{}, expected_win{};
  const bool has_vp = batch != nullptr && batch->vps.size() == batch->values.size();
  int row = request;
  for (ChanceLeaf& leaf : pending_chance_) {
    std::array<float, kAzSeats> win{}, vp{};
    if (leaf.evaluate) {
      const auto r = static_cast<std::size_t>(row++);
      const int observer = leaf.state.CurrentPlayer();
      win = RelativeToAbsolute(batch->values.data() + r * kAzSeats, observer);
      if (has_vp) vp = RelativeToAbsolute(batch->vps.data() + r * kAzSeats, observer);
      ++stats_.evaluations;
    } else if (leaf.state.IsTerminal()) {
      win = TerminalValue(leaf.state);
      for (int seat = 0; seat < players_; ++seat) {
        vp[static_cast<std::size_t>(seat)] = static_cast<float>(leaf.state.VictoryPoints(seat)) / 10.0F;
      }
    } else {
      win = root_network_values_;
      vp = root_network_vps_;
    }
    const auto utility = Utility(win, vp);
    if (leaf.evaluate) {
      Node& child = nodes_[static_cast<std::size_t>(leaf.child)];
      if (!child.expanded) {
        child.player = leaf.state.CurrentPlayer();
        const auto r = static_cast<std::size_t>(row - 1);
        Expand(leaf.child, leaf.legal, batch->logits.data() + batch->row_offsets[r], utility);
      }
    }
    Node& child = nodes_[static_cast<std::size_t>(leaf.child)];
    ++child.visits;
    for (int seat = 0; seat < kAzSeats; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      child.value_sum[s] += utility[s];
      child.win_sum[s] += win[s];
      expected_utility[s] += leaf.probability * utility[s];
      expected_win[s] += leaf.probability * win[s];
    }
  }
  pending_chance_.clear();
  Backup(path_, expected_utility, expected_win);
  FinishPhaseIfNeeded();
}

}  // namespace catan_ai
