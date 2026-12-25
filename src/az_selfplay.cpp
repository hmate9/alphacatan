#include "catan/az_selfplay.hpp"

#include "catan/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace catan_ai {

std::uint16_t AzFloatToHalf(float value) {
  const _Float16 half = static_cast<_Float16>(value);
  std::uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

float AzHalfToFloat(std::uint16_t value) {
  _Float16 half;
  std::memcpy(&half, &value, sizeof(half));
  return static_cast<float>(half);
}

std::size_t AzSample::Bytes() const {
  return sizeof(AzSample) + observation.capacity() * 2 + action_ids.capacity() * 2 + policy.capacity() * 4 + future.capacity();
}

double AzEloFromWinRate(double win_rate, int players) {
  const double w = std::clamp(win_rate, 1e-4, 1.0 - 1e-4);
  return 400.0 * std::log10((players - 1) * w / (1.0 - w));
}

GameState MakeAzGame(const AzGameConfig& config, std::uint64_t seed) {
  GameConfig game;
  game.players = config.players;
  game.seed = seed;
  game.max_turns = config.max_turns;
  game.bonus_vp = config.bonus_vp;
  game.domestic_trade = config.domestic_trade;
  game.victory_target = config.victory_target;
  game.discard_limit = config.discard_limit;
  game.friendly_robber_vp = config.friendly_robber_vp;
  return GameState(game);
}

void FillRecordProfile(const GameState& state, AzGameRecord& record) {
  const int players = state.NumPlayers();
  record.players = players;
  record.turns = state.Turn();
  record.longest_road = state.LongestRoadHolder();
  record.largest_army = state.LargestArmyHolder();
  for (int p = 0; p < players; ++p) {
    const auto s = static_cast<std::size_t>(p);
    const PlayerState& ps = state.Player(p);
    record.final_vp[s] = state.VictoryPoints(p);
    record.settlements[s] = 5 - ps.settlements_left;
    record.cities[s] = 4 - ps.cities_left;
    record.roads[s] = 15 - ps.roads_left;
    record.knights[s] = ps.dev_played[kKnight];
    record.dev_bought[s] = ps.dev_bought;
    record.vp_cards[s] = ps.dev[kVictoryPoint];
    record.trades[s] = ps.trades;
    record.road_length[s] = ps.road_length;
    record.resources_gained[s] = ps.resources_gained;
    record.offers[s] = ps.offers_made;
    record.domestic_trades[s] = ps.domestic_trades;
  }
}

// ---------------------------------------------------------------------------
// Self-play.

AzSelfPlayGame::AzSelfPlayGame(AzSelfPlayConfig config, std::uint64_t seed)
    : config_(std::move(config)), rng_(MixSeed(seed)), seed_base_(MixSeed(seed ^ 0xA5A5ULL)) {
  StartGame();
}

void AzSelfPlayGame::StartGame() {
  const std::uint64_t game_seed = MixSeed(seed_base_ + 0x1000193ULL * ++game_counter_);
  AzGameConfig game = config_.game;
  if (game.bonus_vp > 0 && rng_.Uniform01() >= game.bonus_vp_probability) game.bonus_vp = 0;
  state_ = MakeAzGame(game, game_seed);
  record_ = {};
  pending_.clear();
  pending_players_.clear();
  pending_values_.clear();
  pending_vps_.clear();
  pending_search_.clear();
  pending_improved_.clear();
  pending_selected_.clear();
  pending_current_vp_.clear();
  pending_turns_.clear();
  trace_values_.clear();
  trace_turns_.clear();
  trace_luck_.clear();
  pending_trace_.clear();
  for (OwnTrace& own : own_traces_) own = {};
  pending_own_.clear();
  opening_seen_ = false;
  searching_ = false;
  rolling_ = false;
  frozen_waiting_ = false;
  learner_seat_ = config_.frozen_opponent ? static_cast<int>(game_counter_ % static_cast<std::uint64_t>(state_.NumPlayers())) : -1;
  record_.learner_seat = learner_seat_;
  setup_settlements_ = 0;
  explored_trace_ = -1;
  short_done_ = false;
  short_game_ = config_.value_luck_head && config_.short_game_probability > 0.0 &&
                rng_.Uniform01() < config_.short_game_probability;
  // Every short game explores when explored moves count in full: that is what it is for.
  explore_setup_ = config_.explore_setup_probability > 0.0 &&
                           ((short_game_ && config_.explore_full_weight) || rng_.Uniform01() < config_.explore_setup_probability)
                       ? static_cast<int>(rng_.USize(static_cast<std::size_t>(config_.frozen_opponent ? 2 : 2 * state_.NumPlayers())))
                       : -1;
}

namespace {

// A row's per-seat outputs in absolute seats.
std::array<float, kAzSeats> AbsoluteSeats(const std::vector<float>& rows, int row, int observer, int players) {
  std::array<float, kAzSeats> out{};
  for (int relative = 0; relative < players; ++relative) {
    out[static_cast<std::size_t>((observer + relative) % players)] =
        rows[static_cast<std::size_t>(row) * kAzSeats + static_cast<std::size_t>(relative)];
  }
  return out;
}

// Whose view values a position reached without a decision of ours in between.
int ValueObserver(const GameState& state) { return state.IsChanceNode() ? state.TurnPlayer() : state.CurrentPlayer(); }

}  // namespace

void AzSelfPlayGame::BeginRoll(AzEvalBatch& batch) {
  // One board orientation for the roll and its outcomes, like a paired round.
  const int symmetry = config_.full_search.random_symmetry ? static_cast<int>(rng_.USize(kNumSymmetries)) : 0;
  static const std::vector<int> no_actions;
  if (config_.value_luck_head) {
    // One row: the roll head gives all eleven outcomes.
    roll_self_row_ = batch.Add(state_, no_actions, symmetry, RollObserver());
    if (config_.own_view) {
      for (int seat = 0; seat < state_.NumPlayers(); ++seat) {
        roll_view_rows_[static_cast<std::size_t>(seat)] =
            seat == RollObserver() ? roll_self_row_ : batch.Add(state_, no_actions, symmetry, seat);
      }
    }
    rolling_ = true;
    return;
  }
  roll_states_.assign(11, state_);
  for (int sum = 2; sum <= 12; ++sum) {
    GameState& after = roll_states_[static_cast<std::size_t>(sum - 2)];
    after.ApplyChance(sum);
    AzAdvanceForced(after);
    roll_rows_[static_cast<std::size_t>(sum - 2)] =
        after.IsTerminal() ? -1 : batch.Add(after, no_actions, symmetry, ValueObserver(after));
  }
  roll_self_row_ = batch.Add(state_, no_actions, symmetry, state_.TurnPlayer());
  rolling_ = true;
}

void AzSelfPlayGame::RecordRollSample(int observer, const std::array<float, kAzSeats>& seen,
                                      const std::array<float, kAzSeats>& vps, const std::array<float, kAzSeats>& expected,
                                      int roll) {
  const int players = state_.NumPlayers();
  AzSample sample;
  sample.players = static_cast<std::int8_t>(players);
  std::vector<float> buffer(kAzObservationSize);
  state_.EncodeObservation(observer, buffer.data());
  sample.observation.resize(kAzObservationSize);
  for (int i = 0; i < kAzObservationSize; ++i) sample.observation[static_cast<std::size_t>(i)] = AzFloatToHalf(buffer[static_cast<std::size_t>(i)]);
  float hidden[GameState::kHiddenSize];
  state_.EncodeHidden(observer, hidden);
  for (int i = 0; i < GameState::kHiddenSize; ++i) sample.hidden[static_cast<std::size_t>(i)] = AzFloatToHalf(hidden[i]);
  sample.value_weight = 1;
  sample.roll = static_cast<std::int8_t>(roll);
  sample.search_value = expected[static_cast<std::size_t>(observer)];
  sample.network_value = seen[static_cast<std::size_t>(observer)];
  pending_.push_back(std::move(sample));
  pending_players_.push_back(observer);
  pending_values_.push_back(seen);
  pending_vps_.push_back(vps);
  pending_search_.push_back(expected);
  pending_improved_.push_back(expected);
  pending_selected_.push_back(expected);
  std::array<int, kAzSeats> current_vp{};
  for (int seat = 0; seat < players; ++seat) current_vp[static_cast<std::size_t>(seat)] = state_.VictoryPoints(seat);
  pending_current_vp_.push_back(current_vp);
  pending_turns_.push_back(state_.Turn());
  pending_trace_.push_back(static_cast<int>(trace_values_.size()) - 1);
  pending_own_.push_back(static_cast<int>(own_traces_[static_cast<std::size_t>(pending_players_.back())].values.size()) - 1);
  ++record_.recorded;
}

void AzSelfPlayGame::FinishRollHead(const AzEvalBatch& batch) {
  const int players = state_.NumPlayers();
  const int roller = RollObserver();
  if (batch.roll_values.size() != batch.values.size() * 11) {
    throw std::runtime_error("--value-luck-head needs a network evaluated with its roll head (re-export the compiled model)");
  }
  const auto direct = AbsoluteSeats(batch.values, roll_self_row_, roller, players);
  if (short_game_ && state_.Turn() >= config_.short_game_turns) {
    // A short game ends here, before this roll, with the network's view of it.
    short_values_ = direct;
    short_vps_ = batch.vps.size() == batch.values.size() ? AbsoluteSeats(batch.vps, roll_self_row_, roller, players)
                                                         : std::array<float, kAzSeats>{};
    if (config_.own_view) {
      for (int seat = 0; seat < players; ++seat) {
        short_own_[static_cast<std::size_t>(seat)] = AbsoluteSeats(batch.values, roll_view_rows_[static_cast<std::size_t>(seat)], seat, players);
      }
    }
    short_done_ = true;
    rolling_ = false;
    return;
  }
  // A view's roll head: per seat the value after each sum, and their mean.
  auto outcomes = [&](int row, int observer, std::array<std::array<float, kAzSeats>, 11>& after, std::array<float, kAzSeats>& mean) {
    const float* rolls = batch.roll_values.data() + static_cast<std::size_t>(row) * 11 * kAzSeats;
    for (int sum = 2; sum <= 12; ++sum) {
      const auto k = static_cast<std::size_t>(sum - 2);
      for (int relative = 0; relative < players; ++relative) {
        const auto seat = static_cast<std::size_t>((observer + relative) % players);
        after[k][seat] = rolls[k * kAzSeats + static_cast<std::size_t>(relative)];
        mean[seat] += GameState::DiceProbability(sum) * after[k][seat];
      }
    }
  };
  std::array<std::array<float, kAzSeats>, 11> after{};
  std::array<float, kAzSeats> expected{};
  outcomes(roll_self_row_, roller, after, expected);
  const int sum = GameState::SampleDice(rng_);
  std::array<float, kAzSeats> luck{};
  for (int seat = 0; seat < players; ++seat) {
    const auto s = static_cast<std::size_t>(seat);
    luck[s] = after[static_cast<std::size_t>(sum - 2)][s] - expected[s];
  }
  // The turn start bootstraps on the value head; the roll head only measures luck.
  trace_values_.push_back(direct);
  trace_turns_.push_back(state_.Turn());
  trace_luck_.push_back(luck);
  record_.rolls += 1;
  record_.luck_sq_sum += static_cast<double>(luck[0]) * luck[0];
  record_.roll_gap_sq_sum += static_cast<double>(direct[0] - expected[0]) * (direct[0] - expected[0]);
  record_.evaluations += 1;
  const double share = config_.value_sample_probability_roll >= 0.0 ? config_.value_sample_probability_roll
                                                                     : config_.value_sample_probability;
  const bool sampled = !short_game_ && share > 0.0 && rng_.Uniform01() < share;
  // With own views any player's may be the sample: each has to know its odds before a roll.
  const int watcher = config_.own_view && sampled ? static_cast<int>(rng_.USize(static_cast<std::size_t>(players))) : roller;
  if (config_.own_view) {
    for (int seat = 0; seat < players; ++seat) {
      const int row = roll_view_rows_[static_cast<std::size_t>(seat)];
      std::array<std::array<float, kAzSeats>, 11> seen{};
      std::array<float, kAzSeats> mean{}, own_luck{};
      outcomes(row, seat, seen, mean);
      for (std::size_t s = 0; s < static_cast<std::size_t>(players); ++s) own_luck[s] = seen[static_cast<std::size_t>(sum - 2)][s] - mean[s];
      OwnTrace& own = own_traces_[static_cast<std::size_t>(seat)];
      own.values.push_back(AbsoluteSeats(batch.values, row, seat, players));
      own.luck.push_back(own_luck);
      own.turns.push_back(state_.Turn());
      if (seat == watcher) expected = mean;
    }
    record_.evaluations += players - 1;
  }
  if (sampled) {
    const int row = config_.own_view ? roll_view_rows_[static_cast<std::size_t>(watcher)] : roll_self_row_;
    RecordRollSample(watcher, AbsoluteSeats(batch.values, row, watcher, players),
                     batch.vps.size() == batch.values.size() ? AbsoluteSeats(batch.vps, row, watcher, players)
                                                             : std::array<float, kAzSeats>{},
                     expected, sum - 2);
  }
  state_.ApplyChance(sum);
  ++record_.steps;
  rolling_ = false;
}

void AzSelfPlayGame::FinishRoll(const AzEvalBatch& batch) {
  if (config_.value_luck_head) {
    FinishRollHead(batch);
    return;
  }
  const int players = state_.NumPlayers();
  std::array<std::array<float, kAzSeats>, 11> values{};
  std::array<float, kAzSeats> expected{};
  for (int sum = 2; sum <= 12; ++sum) {
    const auto k = static_cast<std::size_t>(sum - 2);
    const GameState& after = roll_states_[k];
    values[k] = roll_rows_[k] < 0 ? after.Returns() : AbsoluteSeats(batch.values, roll_rows_[k], ValueObserver(after), players);
    const float p = GameState::DiceProbability(sum);
    for (int seat = 0; seat < players; ++seat) expected[static_cast<std::size_t>(seat)] += p * values[k][static_cast<std::size_t>(seat)];
  }
  const int roller = state_.TurnPlayer();
  const auto direct = AbsoluteSeats(batch.values, roll_self_row_, roller, players);
  const int sum = GameState::SampleDice(rng_);
  std::array<float, kAzSeats> luck{};
  for (int seat = 0; seat < players; ++seat) {
    const auto s = static_cast<std::size_t>(seat);
    luck[s] = values[static_cast<std::size_t>(sum - 2)][s] - expected[s];
  }
  trace_values_.push_back(expected);
  trace_turns_.push_back(state_.Turn());
  trace_luck_.push_back(luck);
  record_.rolls += 1;
  record_.luck_sq_sum += static_cast<double>(luck[0]) * luck[0];
  record_.roll_gap_sq_sum += static_cast<double>(direct[0] - expected[0]) * (direct[0] - expected[0]);
  record_.evaluations += 12;
  const double share = config_.value_sample_probability_roll >= 0.0 ? config_.value_sample_probability_roll
                                                                     : config_.value_sample_probability;
  if (share > 0.0 && rng_.Uniform01() < share) {
    // The position before the roll as a value sample, from every seat's view
    // (the search values a roll from the searching player's view, whoever rolls).
    const auto direct_vps = batch.vps.size() == batch.values.size() ? AbsoluteSeats(batch.vps, roll_self_row_, roller, players)
                                                                    : std::array<float, kAzSeats>{};
    std::array<int, kAzSeats> current_vp{};
    for (int seat = 0; seat < players; ++seat) current_vp[static_cast<std::size_t>(seat)] = state_.VictoryPoints(seat);
    std::vector<float> buffer(kAzObservationSize);
    for (int observer = 0; observer < players; ++observer) {
      AzSample sample;
      sample.players = static_cast<std::int8_t>(players);
      state_.EncodeObservation(observer, buffer.data());
      sample.observation.resize(kAzObservationSize);
      for (int i = 0; i < kAzObservationSize; ++i) sample.observation[static_cast<std::size_t>(i)] = AzFloatToHalf(buffer[static_cast<std::size_t>(i)]);
      float hidden[GameState::kHiddenSize];
      state_.EncodeHidden(observer, hidden);
      for (int i = 0; i < GameState::kHiddenSize; ++i) sample.hidden[static_cast<std::size_t>(i)] = AzFloatToHalf(hidden[i]);
      sample.value_weight = 1;
      sample.search_value = expected[static_cast<std::size_t>(observer)];
      // Only the roller's view was evaluated; the others report the expectation.
      const auto& seen = observer == roller ? direct : expected;
      sample.network_value = seen[static_cast<std::size_t>(observer)];
      pending_.push_back(std::move(sample));
      pending_players_.push_back(observer);
      pending_values_.push_back(seen);
      pending_vps_.push_back(direct_vps);
      pending_search_.push_back(expected);
      pending_improved_.push_back(expected);
      pending_selected_.push_back(expected);
      pending_current_vp_.push_back(current_vp);
      pending_turns_.push_back(state_.Turn());
      pending_trace_.push_back(static_cast<int>(trace_values_.size()) - 1);
      pending_own_.push_back(static_cast<int>(own_traces_[static_cast<std::size_t>(pending_players_.back())].values.size()) - 1);
      ++record_.recorded;
    }
  }
  state_.ApplyChance(sum);
  ++record_.steps;
  roll_states_.clear();
  rolling_ = false;
}

void AzSelfPlayGame::RecordSample(bool full, bool value) {
  const int player = search_.RootPlayer();
  AzSample sample;
  sample.players = static_cast<std::int8_t>(state_.NumPlayers());
  std::vector<float> buffer(kAzObservationSize);
  state_.EncodeObservation(player, buffer.data());
  sample.observation.resize(kAzObservationSize);
  for (int i = 0; i < kAzObservationSize; ++i) sample.observation[static_cast<std::size_t>(i)] = AzFloatToHalf(buffer[static_cast<std::size_t>(i)]);
  float hidden[GameState::kHiddenSize];
  state_.EncodeHidden(player, hidden);
  for (int i = 0; i < GameState::kHiddenSize; ++i) sample.hidden[static_cast<std::size_t>(i)] = AzFloatToHalf(hidden[i]);
  const auto& actions = search_.RootActions();
  sample.action_ids.assign(actions.begin(), actions.end());
  if (full) {
    sample.policy = search_.ImprovedPolicy();
  } else {
    sample.policy.assign(actions.size(), 0.0F);
  }
  sample.value_weight = value ? 1 : 0;
  sample.search_value = search_.RootSearchValue();
  sample.network_value = search_.RootNetworkValue();
  pending_.push_back(std::move(sample));
  pending_players_.push_back(player);
  pending_values_.push_back(search_.RootNetworkValues());
  pending_vps_.push_back(search_.RootNetworkVps());
  pending_search_.push_back(search_.RootSearchValues());
  pending_improved_.push_back(search_.RootImprovedValues());
  pending_selected_.push_back(search_.RootSelectedValues());
  std::array<int, kAzSeats> current_vp{};
  for (int seat = 0; seat < state_.NumPlayers(); ++seat) current_vp[static_cast<std::size_t>(seat)] = state_.VictoryPoints(seat);
  pending_current_vp_.push_back(current_vp);
  pending_turns_.push_back(state_.Turn());
  pending_trace_.push_back(static_cast<int>(trace_values_.size()) - 1);
  pending_own_.push_back(static_cast<int>(own_traces_[static_cast<std::size_t>(pending_players_.back())].values.size()) - 1);
  ++record_.recorded;
  if (value && config_.value_sample_probability_offview > 0.0 && state_.NumPlayers() > 1 &&
      rng_.Uniform01() < config_.value_sample_probability_offview) {
    // The same position seen by a player who is not to move: value targets only.
    const int players = state_.NumPlayers();
    const int watcher = (player + 1 + static_cast<int>(rng_.USize(static_cast<std::size_t>(players - 1)))) % players;
    AzSample twin;
    twin.players = static_cast<std::int8_t>(players);
    state_.EncodeObservation(watcher, buffer.data());
    twin.observation.resize(kAzObservationSize);
    for (int i = 0; i < kAzObservationSize; ++i) twin.observation[static_cast<std::size_t>(i)] = AzFloatToHalf(buffer[static_cast<std::size_t>(i)]);
    state_.EncodeHidden(watcher, hidden);
    for (int i = 0; i < GameState::kHiddenSize; ++i) twin.hidden[i] = AzFloatToHalf(hidden[i]);
    twin.value_weight = 1;
    twin.search_value = search_.RootSearchValues()[static_cast<std::size_t>(watcher)];
    twin.network_value = search_.RootNetworkValues()[static_cast<std::size_t>(watcher)];
    pending_.push_back(std::move(twin));
    pending_players_.push_back(watcher);
    pending_values_.push_back(search_.RootNetworkValues());
    pending_vps_.push_back(search_.RootNetworkVps());
    pending_search_.push_back(search_.RootSearchValues());
    pending_improved_.push_back(search_.RootImprovedValues());
    pending_selected_.push_back(search_.RootSelectedValues());
    pending_current_vp_.push_back(current_vp);
    pending_turns_.push_back(state_.Turn());
    pending_trace_.push_back(static_cast<int>(trace_values_.size()) - 1);
    pending_own_.push_back(static_cast<int>(own_traces_[static_cast<std::size_t>(pending_players_.back())].values.size()) - 1);
    ++record_.recorded;
  }
  if (!full) return;
  const auto& improved = search_.ImprovedPolicy();
  const auto& prior = search_.PriorPolicy();
  double kl = 0.0, prior_entropy = 0.0, improved_entropy = 0.0;
  for (std::size_t index = 0; index < improved.size(); ++index) {
    const double p = std::max(1e-12, static_cast<double>(improved[index]));
    const double q = std::max(1e-12, static_cast<double>(prior[index]));
    kl += p * std::log(p / q);
    improved_entropy -= p * std::log(p);
    prior_entropy -= q * std::log(q);
  }
  record_.policy_kl_sum += kl;
  record_.prior_entropy_sum += prior_entropy;
  record_.improved_entropy_sum += improved_entropy;
  record_.depth_sum += search_.Stats().max_depth;
  ++record_.full_searches;
}

void AzSelfPlayGame::FinishGame(std::vector<AzSample>& samples, std::vector<AzGameRecord>& records, bool short_end) {
  const int players = state_.NumPlayers();
  FillRecordProfile(state_, record_);
  if (!state_.IsTerminal() && !short_end) {
    record_.truncated = true;
    records.push_back(record_);
    return;
  }
  record_.truncated = !short_end && state_.Truncated();
  record_.short_game = short_end;
  // A short game's "result" is the network's value where it stopped.
  const auto shares = short_end ? short_values_ : state_.Returns();
  record_.win_share = shares;
  record_.winner = static_cast<int>(std::max_element(shares.begin(), shares.begin() + players) - shares.begin());
  const float lambda = static_cast<float>(std::clamp(config_.value_td_lambda, 0.0, 1.0));
  const float mix = static_cast<float>(std::clamp(config_.value_outcome_mix, 0.0, 1.0));
  const auto& bootstrap = config_.value_bootstrap == "improved"   ? pending_improved_
                          : config_.value_bootstrap == "selected" ? pending_selected_
                                                                  : pending_search_;
  const float pg_lambda = config_.pg_td_lambda >= 0.0 ? static_cast<float>(std::min(config_.pg_td_lambda, 1.0)) : lambda;
  const float pg_mix = config_.pg_outcome_mix >= 0.0 ? static_cast<float>(std::min(config_.pg_outcome_mix, 1.0)) : mix;
  std::vector<std::array<float, kAzSeats>> targets(pending_.size());
  std::vector<std::array<float, kAzSeats>> adjusted;  // per sample: result minus later luck
  std::array<float, kAzSeats> future = shares;
  if (config_.value_bootstrap == "network") {
    // TD(lambda) over every decision of the game with the network's values,
    // lambda per turn; recorded samples read their decision's target.
    // With value_luck every entry also carries the luck of the roll right
    // after it (zero for decisions): the result loses the luck of all later
    // rolls, the return the luck of the rolls it spans.
    struct Scores {
      std::vector<std::array<float, kAzSeats>> at, pg_at, adjusted;
    };
    auto score = [&](const std::vector<std::array<float, kAzSeats>>& values, const std::vector<std::array<float, kAzSeats>>& luck,
                     const std::vector<int>& turns, const std::array<float, kAzSeats>& result) {
      Scores out;
      out.at.resize(values.size());
      out.pg_at.resize(values.size());
      out.adjusted.resize(values.size());
      std::array<float, kAzSeats> next = result, pg_next = result, setup_next = result, later_luck{};
      const float setup_lambda = static_cast<float>(std::min(config_.setup_td_lambda, 1.0));
      for (std::size_t d = values.size(); d-- > 0;) {
        for (int seat = 0; seat < players; ++seat) {
          const auto s = static_cast<std::size_t>(seat);
          later_luck[s] += luck[d][s];
          next[s] -= luck[d][s];
          out.adjusted[d][s] = result[s] - later_luck[s];
          out.at[d][s] = mix * out.adjusted[d][s] + (1.0F - mix) * next[s];
          pg_next[s] -= luck[d][s];
          out.pg_at[d][s] = pg_mix * out.adjusted[d][s] + (1.0F - pg_mix) * pg_next[s];
          setup_next[s] -= luck[d][s];
          if (setup_lambda >= 0.0F && turns[d] == 0) {
            out.at[d][s] = mix * out.adjusted[d][s] + (1.0F - mix) * setup_next[s];
            out.pg_at[d][s] = pg_mix * out.adjusted[d][s] + (1.0F - pg_mix) * setup_next[s];
          }
        }
        if (d == 0) break;
        const int passed = std::max(0, turns[d] - turns[d - 1]);
        const float step = static_cast<float>(std::pow(static_cast<double>(lambda), passed));
        const float pg_step = static_cast<float>(std::pow(static_cast<double>(pg_lambda), passed));
        const float setup_step = static_cast<float>(std::pow(static_cast<double>(std::max(0.0F, setup_lambda)), passed));
        for (int seat = 0; seat < players; ++seat) {
          const auto s = static_cast<std::size_t>(seat);
          next[s] = (1.0F - step) * values[d][s] + step * next[s];
          pg_next[s] = (1.0F - pg_step) * values[d][s] + pg_step * pg_next[s];
          setup_next[s] = (1.0F - setup_step) * values[d][s] + setup_step * setup_next[s];
        }
      }
      return out;
    };
    // One trace of the whole game, or each player's own.
    std::vector<Scores> scores;
    if (config_.own_view) {
      for (int seat = 0; seat < players; ++seat) {
        const OwnTrace& own = own_traces_[static_cast<std::size_t>(seat)];
        scores.push_back(score(own.values, own.luck, own.turns, short_end ? short_own_[static_cast<std::size_t>(seat)] : shares));
      }
    } else {
      scores.push_back(score(trace_values_, trace_luck_, trace_turns_, shares));
    }
    adjusted.resize(pending_.size());
    for (std::size_t index = 0; index < pending_.size(); ++index) {
      const auto player = static_cast<std::size_t>(pending_players_[index]);
      const Scores& of = scores[config_.own_view ? player : 0];
      const auto d = static_cast<std::size_t>(config_.own_view ? pending_own_[index] : pending_trace_[index]);
      targets[index] = of.at[d];
      adjusted[index] = of.adjusted[d];
      pending_[index].pg_target = of.pg_at[d][player];
    }
  }
  for (std::size_t index = pending_.size(); config_.value_bootstrap != "network" && index-- > 0;) {
    for (int seat = 0; seat < players; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      targets[index][s] = mix * shares[s] + (1.0F - mix) * future[s];
    }
    if (index == 0) break;
    // lambda per turn between this position and the previous one: positions
    // in the same turn share a target.
    const int turns = pending_turns_[index] - pending_turns_[index - 1];
    const float step = static_cast<float>(std::pow(static_cast<double>(lambda), std::max(0, turns)));
    for (int seat = 0; seat < players; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      future[s] = (1.0F - step) * bootstrap[index][s] + step * future[s];
    }
  }
  for (std::size_t index = 0; index < pending_.size(); ++index) {
    AzSample& sample = pending_[index];
    const int player = pending_players_[index];
    if (config_.value_bootstrap != "network") sample.pg_target = targets[index][static_cast<std::size_t>(player)];
    double vp_error = 0.0;
    for (int relative = 0; relative < players; ++relative) {
      const auto seat = static_cast<std::size_t>((player + relative) % players);
      const auto r = static_cast<std::size_t>(relative);
      sample.outcome[r] = shares[seat];
      sample.value_target[r] = targets[index][seat];
      sample.final_vp[r] = short_end ? short_vps_[seat] : static_cast<float>(record_.final_vp[seat]) / 10.0F;
      const double gap = 10.0 * pending_vps_[index][seat] - record_.final_vp[seat];
      vp_error += gap * gap / players;
    }
    record_.vp_error_sum += vp_error;
    if (!short_end && config_.future_targets) {
      sample.future.resize(kNumVertices + kNumEdges);
      for (int v = 0; v < kNumVertices; ++v) {
        const int owner = state_.VertexOwner(v);
        sample.future[static_cast<std::size_t>(v)] = owner < 0 ? 0 : static_cast<std::uint8_t>(
            1 + 2 * ((owner - player + players) % players) + (state_.VertexIsCity(v) ? 1 : 0));
      }
      for (int e = 0; e < kNumEdges; ++e) {
        const int owner = state_.EdgeOwner(e);
        sample.future[static_cast<std::size_t>(kNumVertices + e)] =
            owner < 0 ? 0 : static_cast<std::uint8_t>(1 + (owner - player + players) % players);
      }
    }
    if (sample.roll >= 0) {
      // The position after the roll (or the card drawn): this sample's target with the roll's own luck back in.
      const auto& luck = config_.own_view ? own_traces_[static_cast<std::size_t>(player)].luck[static_cast<std::size_t>(pending_own_[index])]
                                          : trace_luck_[static_cast<std::size_t>(pending_trace_[index])];
      for (int relative = 0; relative < players; ++relative) {
        const auto seat = static_cast<std::size_t>((player + relative) % players);
        sample.roll_target[static_cast<std::size_t>(relative)] = sample.value_target[static_cast<std::size_t>(relative)] + luck[seat];
      }
    }
    // Exploring starts: the result of a position before the exploratory move
    // is not what the policy would have got from it.
    const bool before_exploration = pending_trace_[index] <= explored_trace_;
    if (before_exploration) {
      // The exploratory move itself keeps its policy-gradient sample (its
      // target is that move's result); moves before it lose theirs.
      if (pending_trace_[index] < explored_trace_) sample.pg_weight = 0.0F;
      --record_.recorded;  // not part of the value statistics below
      const bool searched = std::any_of(sample.policy.begin(), sample.policy.end(), [](float p) { return p > 0.0F; });
      if (searched || sample.pg_weight > 0.0F) {
        sample.value_weight = 0;
        samples.push_back(std::move(sample));
      }
      continue;
    }
    if (short_end) {
      samples.push_back(std::move(sample));
      continue;
    }
    const float error = sample.network_value - sample.outcome[0];
    const float search_error = sample.search_value - sample.outcome[0];
    if (!adjusted.empty()) {
      const float gap = sample.network_value - adjusted[index][static_cast<std::size_t>(player)];
      record_.adjusted_error_sum += gap * gap;
    }
    record_.value_error_sum += error * error;
    record_.search_value_error_sum += search_error * search_error;
    // Thirds of the game by turn (setup is turn 0).
    const std::size_t third = std::min<std::size_t>(
        2, static_cast<std::size_t>(pending_turns_[index]) * 3 / static_cast<std::size_t>(std::max(1, record_.turns)));
    record_.positions_by_third[third] += 1.0;
    const auto& values = pending_values_[index];
    int predicted = 0;
    double ce = 0.0;
    for (int seat = 0; seat < players; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      if (values[s] > values[static_cast<std::size_t>(predicted)]) predicted = seat;
      ce -= shares[s] * std::log(std::max(1e-6F, values[s]));
    }
    record_.value_ce_sum += ce;
    const double correct = predicted == record_.winner ? 1.0 : 0.0;
    record_.value_correct_sum += correct;
    record_.value_correct_by_third[third] += correct;
    int best_vp = -1, leaders = 0;
    for (int seat = 0; seat < players; ++seat) {
      const int vp = pending_current_vp_[index][static_cast<std::size_t>(seat)];
      if (vp > best_vp) {
        best_vp = vp;
        leaders = 1;
      } else if (vp == best_vp) {
        ++leaders;
      }
    }
    if (pending_current_vp_[index][static_cast<std::size_t>(record_.winner)] == best_vp) {
      record_.vp_leader_correct_by_third[third] += 1.0 / leaders;
    }
    samples.push_back(std::move(sample));
  }
  if (opening_seen_ && !short_end) {
    const auto& values = opening_values_;
    int favourite = 0, most = 0, tied = 0;
    for (int seat = 0; seat < players; ++seat) {
      const auto s = static_cast<std::size_t>(seat);
      if (values[s] > values[static_cast<std::size_t>(favourite)]) favourite = seat;
      most = std::max(most, opening_pips_[s]);
    }
    for (int seat = 0; seat < players; ++seat) tied += opening_pips_[static_cast<std::size_t>(seat)] == most;
    record_.opening_games = 1.0;
    record_.opening_value_correct = favourite == record_.winner ? 1.0 : 0.0;
    record_.opening_pips_correct = opening_pips_[static_cast<std::size_t>(record_.winner)] == most ? 1.0 / tied : 0.0;
  }
  records.push_back(record_);
}

bool AzSelfPlayGame::Advance(AzEvalBatch& batch, std::vector<AzSample>& samples,
                             std::vector<AzGameRecord>& records, AzEvalBatch* frozen) {
  if (config_.frozen_opponent && frozen == nullptr) throw std::logic_error("a frozen opponent needs its own batch");
  for (int guard = 0; guard < 1'000'000; ++guard) {
    if (!searching_) {
      if (short_done_) {
        FinishGame(samples, records, /*short_end=*/true);
        StartGame();
        continue;
      }
      if (state_.IsTerminal()) {
        FinishGame(samples, records);
        StartGame();
        continue;
      }
      if (state_.IsChanceNode()) {
        if (config_.value_luck || config_.value_luck_head) {
          BeginRoll(batch);
          return true;
        }
        state_.ApplyRandomChance();
        ++record_.steps;
        continue;
      }
      state_.LegalActions(legal_);
      if (legal_.empty()) throw std::logic_error("non-terminal state without legal actions:\n" + state_.ToString());
      if (legal_.size() == 1) {
        state_.ApplyAction(legal_.front());
        ++record_.steps;
        continue;
      }
      if (learner_seat_ >= 0 && state_.CurrentPlayer() != learner_seat_) {
        request_ = frozen->Add(state_, legal_);
        frozen_waiting_ = true;
        return true;
      }
      const Phase phase = state_.CurrentPhase();
      double share = config_.full_search_probability;
      if (phase == Phase::kMoveRobber || phase == Phase::kSteal || phase == Phase::kDiscard) {
        if (config_.full_search_probability_robber >= 0.0) share = config_.full_search_probability_robber;
      } else if (phase == Phase::kTradeResponse || phase == Phase::kTradeChoose || phase == Phase::kTradeOffer) {
        if (config_.full_search_probability_trade >= 0.0) share = config_.full_search_probability_trade;
      }
      const bool setup_phase = phase == Phase::kSetupSettlement || phase == Phase::kSetupRoad;
      setup_decision_ = setup_phase;
      const double setup_share = short_game_ && config_.short_setup_search_probability >= 0.0
                                     ? config_.short_setup_search_probability
                                     : config_.setup_search_probability;
      const bool setup = setup_phase && config_.setup_simulations > 0 && rng_.Uniform01() < setup_share;
      full_search_ = setup || (!(setup_phase && config_.setup_simulations > 0) && rng_.Uniform01() < share);
      value_sample_ = true;
      if (config_.value_sample_probability >= 0.0) {
        const double value_share = setup_phase && config_.value_sample_probability_setup >= 0.0
                                       ? config_.value_sample_probability_setup
                                       : config_.value_sample_probability;
        value_share_ = short_game_ && !setup_phase ? 0.0 : value_share;
        value_sample_ = rng_.Uniform01() < value_share_;
      }
      AzSearchConfig search = full_search_ ? config_.full_search : config_.fast_search;
      if (setup) {
        search.simulations = config_.setup_simulations;
        search.max_considered = config_.setup_considered;
        // A setup road has two or three directions: a fraction of the budget covers them.
        if (phase == Phase::kSetupRoad && config_.setup_road_simulations > 0) {
          search.simulations = std::min(search.simulations, config_.setup_road_simulations);
        }
      } else if (legal_.size() <= 3 && config_.small_decision_simulations > 0) {
        search.simulations = std::min(search.simulations, config_.small_decision_simulations);
      }
      search_.Begin(state_, search, rng_.NextU64());
      searching_ = true;
      root_pending_ = true;
    }
    int request = -1;
    if (search_.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
      request_ = request;
      return true;
    }
    const auto& stats = search_.Stats();
    record_.evaluations += stats.evaluations;
    record_.simulations += stats.simulations;
    record_.terminal_leaves += stats.terminal_leaves;
    record_.collisions += stats.collisions;
    record_.interior_visits += stats.interior_visits;
    record_.unseen_action_visits += stats.unseen_action_visits;
    if (!opening_seen_ && !setup_decision_) {
      // The first decision after setup: the network's view of who will win,
      // and each seat's production pips, for the opening gate.
      opening_seen_ = true;
      opening_values_ = search_.RootNetworkValues();
      opening_pips_ = {};
      for (int v = 0; v < kNumVertices; ++v) {
        const int owner = state_.VertexOwner(v);
        if (owner < 0) continue;
        for (int res = 0; res < kNumResources; ++res) opening_pips_[static_cast<std::size_t>(owner)] += state_.VertexPips(v, res);
      }
    }
    trace_values_.push_back(search_.RootNetworkValues());
    trace_turns_.push_back(state_.Turn());
    trace_luck_.emplace_back();
    const int mover = state_.CurrentPlayer();
    OwnTrace& own = own_traces_[static_cast<std::size_t>(mover)];
    if (config_.own_view) {
      own.values.push_back(search_.RootNetworkValues());
      own.turns.push_back(state_.Turn());
      own.luck.emplace_back();
    }
    const bool sparse_values = config_.value_sample_probability >= 0.0;
    const bool exploring = state_.CurrentPhase() == Phase::kSetupSettlement && setup_settlements_ == explore_setup_;
    bool recorded = false;
    double pick = config_.policy_gradient_probability;  // the chance to be recorded for the policy gradient alone
    if (config_.pg_pick > 0.0) {
      double square = 0.0;
      for (const float p : search_.PriorPolicy()) square += static_cast<double>(p) * p;
      pick = std::clamp(config_.pg_pick * std::sqrt(std::max(0.0, 1.0 - square)), kPgPickFloor, 1.0);
    }
    const std::size_t recorded_index = pending_.size();  // the mover's sample (an off-view twin may follow it)
    if (full_search_ || config_.record_fast || (sparse_values && value_sample_)) {
      RecordSample(full_search_, !sparse_values || value_sample_);
      recorded = true;
    } else if (exploring && config_.policy_gradient) {
      RecordSample(false, false);  // a policy-gradient sample only
      recorded = true;
    } else if (config_.policy_gradient && pick > 0.0 && rng_.Uniform01() < pick) {
      RecordSample(false, false);
      recorded = true;
    }
    int action = search_.SelectedAction();
    const bool card_recorded = config_.card_luck_probability > 0.0 && action == kActBuyDev && rng_.Uniform01() < config_.card_luck_probability;
    const bool card_only = card_recorded && !recorded;
    if (card_only) RecordSample(false, false);
    // The temperature the move is drawn at (0: not drawn from the policy).
    double drawn_temperature = full_search_ ? 0.0 : config_.fast_search.simulations > 0 || !config_.fast_search.gumbel_noise
                                                         ? 0.0
                                                         : static_cast<double>(config_.fast_search.gumbel_scale);
    if (state_.CurrentPhase() == Phase::kSetupSettlement && setup_settlements_++ == explore_setup_) {
      drawn_temperature = std::max(1e-3, config_.explore_setup_temperature);
      // The exploratory setup settlement: a sample from the policy at a higher temperature.
      const auto& prior = search_.PriorPolicy();
      const auto& actions = search_.RootActions();
      const double inverse = 1.0 / std::max(1e-3, config_.explore_setup_temperature);
      std::size_t best = 0;
      double best_score = -1e300;
      for (std::size_t k = 0; k < prior.size(); ++k) {
        const double score = inverse * std::log(std::max(1e-12, static_cast<double>(prior[k]))) - std::log(-std::log(rng_.UniformOpen()));
        if (score > best_score) best_score = score, best = k;
      }
      if (actions[best] != action) record_.explored = 1.0;
      action = actions[best];
      explored_trace_ = static_cast<int>(trace_values_.size()) - 1;
    }
    if (recorded && config_.policy_gradient && drawn_temperature > 0.0) {
      // The move was a draw from prior^(1/T): keep the policy's probability
      // of it and the weight that makes the draw one from the policy itself.
      const auto& prior = search_.PriorPolicy();
      const auto& actions = search_.RootActions();
      const double inverse = 1.0 / drawn_temperature;
      double total = 0.0;
      int taken = -1;
      for (std::size_t k = 0; k < prior.size(); ++k) {
        total += std::pow(std::max(1e-12, static_cast<double>(prior[k])), inverse);
        if (actions[k] == action) taken = static_cast<int>(k);
      }
      if (taken >= 0 && prior[static_cast<std::size_t>(taken)] > 0.0F) {
        const double p = std::max(1e-12, static_cast<double>(prior[static_cast<std::size_t>(taken)]));
        AzSample& sample = pending_[recorded_index];
        sample.taken = static_cast<std::int16_t>(taken);
        sample.behavior = static_cast<float>(p);
        const double drawn = std::pow(p, inverse) / total;  // the chance it had
        double weight = std::min(4.0, p / drawn);
        if (exploring && config_.explore_full_weight) {
          weight = config_.explore_weight;
          sample.behavior = static_cast<float>(drawn);
          sample.pg_temperature = static_cast<float>(drawn_temperature);
        }
        if (config_.pg_pick > 0.0 && !exploring) weight /= value_share_ + (1.0 - value_share_) * pick;
        sample.pg_weight = static_cast<float>(weight);
      }
    }
    if (config_.card_luck_probability > 0.0 && action == kActBuyDev) {
      // What the card drawn is worth to its buyer, against the average card in the deck.
      const int players = state_.NumPlayers();
      std::array<int, kNumDevTypes> deck{};
      for (int type = 0; type < kNumDevTypes; ++type) deck[static_cast<std::size_t>(type)] = state_.DevDeckCount(type);
      const double left = state_.DevDeckSize();
      state_.ApplyAction(action);
      int drawn = 0;
      while (drawn < kNumDevTypes - 1 && state_.DevDeckCount(drawn) == deck[static_cast<std::size_t>(drawn)]) ++drawn;
      for (int relative = 0; relative < players; ++relative) {
        double mean = 0.0;
        for (int type = 0; type < kNumDevTypes; ++type) {
          mean += deck[static_cast<std::size_t>(type)] / left * card_values_[static_cast<std::size_t>(type * kAzSeats + relative)];
        }
        (config_.own_view ? own.luck : trace_luck_).back()[static_cast<std::size_t>((mover + relative) % players)] =
            card_values_[static_cast<std::size_t>(drawn * kAzSeats + relative)] - static_cast<float>(mean);
      }
      if (card_recorded) pending_[recorded_index].roll = static_cast<std::int8_t>(drawn);
      ++record_.steps;
      ++record_.decisions;
      searching_ = false;
      continue;
    }
    state_.ApplyAction(action);
    ++record_.steps;
    ++record_.decisions;
    searching_ = false;
  }
  throw std::logic_error("self-play game failed to make progress");
}

void AzSelfPlayGame::Deliver(const AzEvalBatch& batch, const AzEvalBatch* frozen) {
  if (frozen_waiting_) {
    // The frozen network's first choice, as it plays without search.
    const float* logits = frozen->logits.data() + frozen->row_offsets[static_cast<std::size_t>(request_)];
    state_.ApplyAction(legal_[static_cast<std::size_t>(std::max_element(logits, logits + legal_.size()) - logits)]);
    ++record_.steps;
    frozen_waiting_ = false;
    return;
  }
  if (rolling_) {
    FinishRoll(batch);
    return;
  }
  if (root_pending_ && config_.card_luck_probability > 0.0) {
    if (batch.roll_values.size() != batch.values.size() * 11) throw std::runtime_error("--card-luck needs a network evaluated with its roll head");
    std::copy_n(batch.roll_values.begin() + static_cast<std::ptrdiff_t>(request_) * 11 * kAzSeats, card_values_.size(), card_values_.begin());
  }
  root_pending_ = false;
  search_.Deliver(batch, request_);
}

// ---------------------------------------------------------------------------
// Arena.

namespace {

struct ArenaGame {
  GameState state;
  int candidate_seat = 0;
  FastRng rng{1};
  AzSearch search;
  RolloutSearch rollouts;
  bool searching = false;
  bool rolling = false;  // by `rollouts`, not `search`
  int request = -1;
  bool done = false;
};

}  // namespace

AzArenaResult RunAzArena(const AzArenaConfig& config, const AzAgent& candidate, const AzAgent& opponent) {
  const AzAgent* agents[2] = {&candidate, &opponent};
  for (const AzAgent* agent : agents) {
    if (agent->kind == AzAgentKind::kNetwork && agent->evaluator == nullptr) {
      throw std::invalid_argument("network agent requires an evaluator");
    }
  }
  const int players = config.game.players;
  AzGameConfig game_config = config.game;
  if (game_config.bonus_vp_probability < 1.0) game_config.bonus_vp = 0;
  std::vector<std::pair<std::uint64_t, int>> schedule;
  for (int seed = 0; seed < config.base_seeds; ++seed) {
    for (int seat = 0; seat < players; ++seat) {
      schedule.emplace_back(MixSeed(config.seed * 1000003ULL + static_cast<std::uint64_t>(seed)), seat);
    }
  }
  AzArenaResult result;
  // Candidate, opponent, and the candidate's setup placements when another network plays them.
  AzEvalBatch batches[3];
  AzEvaluator* const evaluators[3] = {candidate.evaluator, opponent.evaluator, candidate.setup_evaluator};
  std::size_t next = 0;
  std::vector<ArenaGame> active;
  auto refill = [&] {
    while (active.size() < static_cast<std::size_t>(std::max(1, config.concurrent_games)) && next < schedule.size()) {
      ArenaGame game;
      game.state = MakeAzGame(game_config, schedule[next].first);
      game.candidate_seat = schedule[next].second;
      game.rng = FastRng(MixSeed(schedule[next].first ^ 0x5bd1e995ULL ^ static_cast<std::uint64_t>(schedule[next].second)));
      active.push_back(std::move(game));
      ++next;
    }
  };
  refill();
  std::vector<std::pair<int, int>> waiting;
  std::vector<int> legal;
  while (!active.empty()) {
    batches[0].Clear();
    batches[1].Clear();
    batches[2].Clear();
    waiting.clear();
    for (std::size_t index = 0; index < active.size(); ++index) {
      ArenaGame& game = active[index];
      while (!game.done) {
        if (game.state.IsTerminal()) {
          game.done = true;
          break;
        }
        if (game.state.IsChanceNode()) {
          game.state.ApplyRandomChance();
          continue;
        }
        const int seat = game.state.CurrentPlayer();
        const int agent_index = seat == game.candidate_seat ? 0 : 1;
        const AzAgent& agent = *agents[agent_index];
        if (!game.searching) {
          game.state.LegalActions(legal);
          if (legal.size() == 1) {
            game.state.ApplyAction(legal.front());
            continue;
          }
          const Phase phase = game.state.CurrentPhase();
          const bool scripted =
              agent.kind == AzAgentKind::kHeuristic ||
              (agent.heuristic_setup && (phase == Phase::kSetupSettlement || phase == Phase::kSetupRoad)) ||
              (agent.heuristic_robber && (phase == Phase::kMoveRobber || phase == Phase::kSteal));
          if (scripted) {
            game.state.ApplyAction(HeuristicAction(game.state, legal));
            continue;
          }
          if (agent.kind == AzAgentKind::kRandom) {
            game.state.ApplyAction(legal[game.rng.USize(legal.size())]);
            continue;
          }
          game.rolling = agent.rollouts.has_value();
          if (game.rolling) game.rollouts.Begin(game.state, *agent.rollouts, game.rng.NextU64());
          else game.search.Begin(game.state, agent.search, game.rng.NextU64());
          game.searching = true;
        }
        int request = -1;
        const Phase phase = game.state.CurrentPhase();
        const int batch_index = agent_index == 0 && candidate.setup_evaluator != nullptr &&
                                        (phase == Phase::kSetupSettlement || phase == Phase::kSetupRoad)
                                    ? 2
                                    : agent_index;
        AzEvalBatch& batch = batches[batch_index];
        if ((game.rolling ? game.rollouts.Step(batch, request) : game.search.Step(batch, request)) == AzSearch::Status::kNeedsEvaluation) {
          game.request = request;
          waiting.emplace_back(static_cast<int>(index), batch_index);
          break;
        }
        game.state.ApplyAction(game.rolling ? game.rollouts.SelectedAction() : game.search.SelectedAction());
        game.searching = false;
      }
    }
    for (int index = 0; index < 3; ++index) {
      if (batches[index].Size() > 0) evaluators[index]->Evaluate(batches[index]);
    }
    for (const auto& [index, batch_index] : waiting) {
      ArenaGame& game = active[static_cast<std::size_t>(index)];
      if (game.rolling) game.rollouts.Deliver(batches[batch_index], game.request);
      else game.search.Deliver(batches[batch_index], game.request);
    }
    std::vector<ArenaGame> still;
    still.reserve(active.size());
    for (auto& game : active) {
      if (!game.done) {
        still.push_back(std::move(game));
        continue;
      }
      ++result.games;
      if (game.state.Truncated()) ++result.truncated;
      const auto shares = game.state.Returns();
      const int seat = game.candidate_seat;
      result.win_share += shares[static_cast<std::size_t>(seat)];
      if (shares[static_cast<std::size_t>(seat)] >= 0.999F) ++result.candidate_wins;
      const int own_vp = game.state.VictoryPoints(seat);
      result.candidate_vp += own_vp;
      result.turns += game.state.Turn();
      int better = 0;
      double opponent_vp = 0.0;
      for (int other = 0; other < players; ++other) {
        if (other == seat) continue;
        const int vp = game.state.VictoryPoints(other);
        opponent_vp += vp;
        if (vp > own_vp || (vp == own_vp && shares[static_cast<std::size_t>(other)] > 0.5F)) ++better;
      }
      result.opponent_vp += opponent_vp / std::max(1, players - 1);
      result.candidate_rank += shares[static_cast<std::size_t>(seat)] >= 0.999F ? 1.0 : std::max(2, 1 + better);
    }
    active = std::move(still);
    refill();
  }
  if (result.games > 0) {
    result.candidate_vp /= result.games;
    result.opponent_vp /= result.games;
    result.candidate_rank /= result.games;
    result.turns /= result.games;
  }
  return result;
}

}  // namespace catan_ai
