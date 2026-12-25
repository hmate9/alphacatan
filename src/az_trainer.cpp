// AlphaZero trainer, evaluation, benchmark and play commands.

#include "catan/az_trainer.hpp"

#include "catan/symmetry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <tuple>
#include <variant>

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "catan/az_network.hpp"
#include "catan/board_text.hpp"
#include "catan/torch_util.hpp"

extern char** environ;  // not declared by the macOS headers

namespace catan_ai {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

std::atomic<int> g_interrupts{0};
void HandleInterrupt(int) {
  if (++g_interrupts >= 3) std::_Exit(130);
}

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string IsoNow() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buffer;
}

std::string Duration(double seconds) {
  const long s = static_cast<long>(seconds);
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%02ld:%02ld:%02ld", s / 3600, (s / 60) % 60, s % 60);
  return buffer;
}

std::string Compact(double value) {
  char buffer[32];
  if (std::abs(value) >= 1e6) {
    std::snprintf(buffer, sizeof(buffer), "%.2fM", value / 1e6);
  } else if (std::abs(value) >= 1e4) {
    std::snprintf(buffer, sizeof(buffer), "%.1fk", value / 1e3);
  } else {
    std::snprintf(buffer, sizeof(buffer), "%.0f", value);
  }
  return buffer;
}

std::string Fixed(double value, int digits) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(digits) << value;
  return out.str();
}

void AppendLine(const fs::path& path, const std::string& line) {
  std::ofstream out(path, std::ios::app);
  out << line << "\n";
}

torch::Device ResolveDevice(const std::string& name) {
  if (name == "auto") return torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);
  return torch::Device(name);
}

// ---------------------------------------------------------------------------
// Configuration fields (JSON round trip and --key value overrides).

using FieldPtr = std::variant<int*, double*, bool*, std::string*, float*, std::int64_t*, std::uint64_t*>;
struct Field {
  std::string key;
  FieldPtr ptr;
};

std::vector<Field> Fields(AzTrainConfig& c) {
  auto& sp = c.selfplay;
  return {
      {"run-dir", &c.run_dir},
      {"preset", &c.preset},
      {"width", &c.width},
      {"layers", &c.layers},
      {"heads", &c.heads},
      {"head-hidden", &c.head_hidden},
      {"players", &sp.game.players},
      {"max-turns", &sp.game.max_turns},
      {"bonus-vp", &sp.game.bonus_vp},
      {"bonus-vp-prob", &sp.game.bonus_vp_probability},
      {"trade", &sp.game.domestic_trade},
      {"vp-target", &sp.game.victory_target},
      {"discard-limit", &sp.game.discard_limit},
      {"friendly-robber", &sp.game.friendly_robber_vp},
      {"full-sims", &sp.full_search.simulations},
      {"full-considered", &sp.full_search.max_considered},
      {"fast-sims", &sp.fast_search.simulations},
      {"fast-considered", &sp.fast_search.max_considered},
      {"full-prob", &sp.full_search_probability},
      {"full-prob-robber", &sp.full_search_probability_robber},
      {"full-prob-trade", &sp.full_search_probability_trade},
      {"paired-rounds", &sp.full_search.paired_rounds},
      {"small-sims", &sp.small_decision_simulations},
      {"setup-sims", &sp.setup_simulations},
      {"setup-considered", &sp.setup_considered},
      {"setup-road-sims", &sp.setup_road_simulations},
      {"setup-prob", &sp.setup_search_probability},
      {"value-prob", &sp.value_sample_probability},
      {"value-prob-setup", &sp.value_sample_probability_setup},
      {"value-prob-offview", &sp.value_sample_probability_offview},
      {"record-fast", &sp.record_fast},
      {"c-scale", &sp.full_search.c_scale},
      {"c-visit", &sp.full_search.c_visit},
      {"score-weight", &sp.full_search.score_weight},
      {"score-temp", &sp.full_search.score_temperature},
      {"value-td", &sp.value_td_lambda},
      {"value-bootstrap", &sp.value_bootstrap},
      {"value-outcome-mix", &sp.value_outcome_mix},
      {"value-luck", &sp.value_luck},
      {"value-luck-head", &sp.value_luck_head},
      {"roll-weight", &c.roll_weight},
      {"pg-weight", &c.pg_weight},
      {"pg-clip", &c.pg_clip},
      {"pg-entropy", &c.pg_entropy},
      {"policy-weight", &c.policy_weight},
      {"future-weight", &c.future_weight},
      {"value-prob-roll", &sp.value_sample_probability_roll},
      {"value-batch-share", &c.value_batch_share},
      {"explore-setup", &sp.explore_setup_probability},
      {"explore-setup-temp", &sp.explore_setup_temperature},
      {"short-games", &sp.short_game_probability},
      {"short-turns", &sp.short_game_turns},
      {"short-setup-prob", &sp.short_setup_search_probability},
      {"workers", &c.workers},
      {"games-per-worker", &c.games_per_worker},
      {"device", &c.device},
      {"bf16", &c.bf16},
      {"compiled-model", &c.compiled_model},
      {"replay-capacity", &c.replay_capacity},
      {"min-replay", &c.min_replay},
      {"replay-ratio", &c.replay_ratio},
      {"batch-size", &c.batch_size},
      {"lr", &c.learning_rate},
      {"weight-decay", &c.weight_decay},
      {"warmup-steps", &c.warmup_steps},
      {"lr-final", &c.lr_final},
      {"lr-decay-steps", &c.lr_decay_steps},
      {"lr-decay-start", &c.lr_decay_start},
      {"shadow-preset", &c.shadow_preset},
      {"shadow-layers", &c.shadow_layers},
      {"shadow-lr", &c.shadow_lr},
      {"shadow-distill-steps", &c.shadow_distill_steps},
      {"shadow-batch", &c.shadow_batch},
      {"freeze-main", &c.freeze_main},
      {"symmetry", &c.symmetry},
      {"search-symmetry", &sp.full_search.random_symmetry},
      {"chance-values", &sp.full_search.chance_values},
      {"play-temperature", &sp.fast_search.gumbel_scale},
      {"ema-decay", &c.ema_decay},
      {"grad-clip", &c.grad_clip},
      {"value-weight", &c.value_weight},
      {"vp-weight", &c.vp_weight},
      {"hidden-weight", &c.hidden_weight},
      {"publish-interval", &c.publish_interval},
      {"log-interval", &c.log_interval_seconds},
      {"checkpoint-minutes", &c.checkpoint_interval_minutes},
      {"snapshot-interval", &c.snapshot_interval_steps},
      {"save-replay", &c.save_replay},
      {"eval-interval", &c.eval_interval_steps},
      {"eval-seeds", &c.eval_base_seeds},
      {"eval-sims", &c.eval_simulations},
      {"eval-opponents", &c.eval_opponents},
      {"external-eval", &c.external_eval},
      {"max-hours", &c.max_hours},
      {"max-steps", &c.max_steps},
      {"max-games", &c.max_games},
      {"seed", &c.seed},
      {"init-from", &c.init_from},
      {"frozen-opponent", &c.frozen_opponent},
      {"pg-prob", &sp.policy_gradient_probability},
      {"pg-pick", &sp.pg_pick},
      {"own-view", &sp.own_view},
      {"setup-td", &sp.setup_td_lambda},
      {"explore-full", &sp.explore_full_weight},
      {"explore-weight", &sp.explore_weight},
      {"card-luck", &sp.card_luck_probability},
      {"pg-td", &sp.pg_td_lambda},
      {"pg-outcome-mix", &sp.pg_outcome_mix},
  };
}

// Search settings shared by the full and fast searches.
void SyncSearch(AzTrainConfig& c) {
  auto& fast = c.selfplay.fast_search;
  const auto& full = c.selfplay.full_search;
  fast.c_scale = full.c_scale;
  fast.c_visit = full.c_visit;
  fast.score_weight = full.score_weight;
  fast.score_temperature = full.score_temperature;
  fast.paired_rounds = full.paired_rounds;
  fast.random_symmetry = full.random_symmetry;
  fast.chance_values = full.chance_values;
}

AzNetConfig ResolveNetwork(const AzTrainConfig& config) {
  AzNetConfig net = AzNetPreset(config.preset);
  if (config.width > 0) net.width = config.width;
  if (config.layers > 0) net.layers = config.layers;
  if (config.heads > 0) net.heads = config.heads;
  if (config.head_hidden > 0) net.head_hidden = config.head_hidden;
  return net;
}

}  // namespace

JsonValue AzTrainConfigJson(const AzTrainConfig& config) {
  AzTrainConfig copy = config;
  JsonValue::Object object;
  for (const auto& field : Fields(copy)) {
    std::visit(
        [&](auto* ptr) {
          using T = std::remove_pointer_t<decltype(ptr)>;
          if constexpr (std::is_same_v<T, std::string>) {
            object[field.key] = *ptr;
          } else if constexpr (std::is_same_v<T, bool>) {
            object[field.key] = *ptr;
          } else {
            object[field.key] = static_cast<double>(*ptr);
          }
        },
        field.ptr);
  }
  return object;
}

void AzTrainConfigFromJson(const JsonValue& json, AzTrainConfig& config) {
  const auto& object = JsonObjectAt(json, "training config");
  for (const auto& field : Fields(config)) {
    if (!object.contains(field.key)) continue;
    std::visit(
        [&](auto* ptr) {
          using T = std::remove_pointer_t<decltype(ptr)>;
          if constexpr (std::is_same_v<T, std::string>) {
            *ptr = JsonString(object, field.key, *ptr);
          } else if constexpr (std::is_same_v<T, bool>) {
            *ptr = JsonBool(object, field.key, *ptr);
          } else {
            *ptr = static_cast<T>(JsonNumber(object, field.key, static_cast<double>(*ptr)));
          }
        },
        field.ptr);
  }
  SyncSearch(config);
}

void ApplyAzTrainOverride(AzTrainConfig& config, const std::string& key, const std::string& value) {
  if (key == "duel" || key == "players") {  // --duel is a shorthand for five rules, which the run's config.json keeps
    SetRuleOption(config.selfplay.game, key, value);
    return;
  }
  for (const auto& field : Fields(config)) {
    if (field.key != key) continue;
    std::visit(
        [&](auto* ptr) {
          using T = std::remove_pointer_t<decltype(ptr)>;
          if constexpr (std::is_same_v<T, std::string>) {
            *ptr = value;
          } else if constexpr (std::is_same_v<T, bool>) {
            *ptr = value == "1" || value == "true" || value == "on" || value == "yes";
          } else if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
            *ptr = static_cast<T>(std::stod(value));
          } else {
            *ptr = static_cast<T>(std::stoll(value));
          }
        },
        field.ptr);
    SyncSearch(config);
    return;
  }
  throw std::invalid_argument("unknown option --" + key);
}

// ---------------------------------------------------------------------------
// Replay persistence.

namespace {
constexpr std::uint32_t kReplayMagic = 0x43415452;  // "CATR"
constexpr std::uint32_t kReplayVersion = 2;  // 2: 16-bit action ids (trade actions)

template <class T>
void WritePod(std::ostream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}
template <class T>
void ReadPod(std::istream& in, T& value) {
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
}
}  // namespace

void SaveAzSamples(const fs::path& path, const std::vector<AzSample>& samples, std::size_t first) {
  const auto temporary = path.string() + ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    WritePod(out, kReplayMagic);
    WritePod(out, kReplayVersion);
    const std::uint64_t count = samples.size();
    WritePod(out, count);
    for (std::size_t k = 0; k < samples.size(); ++k) {
      const AzSample& s = samples[(first + k) % samples.size()];
      out.write(reinterpret_cast<const char*>(s.observation.data()), static_cast<std::streamsize>(s.observation.size() * 2));
      const std::uint16_t n = static_cast<std::uint16_t>(s.action_ids.size());
      WritePod(out, n);
      out.write(reinterpret_cast<const char*>(s.action_ids.data()), static_cast<std::streamsize>(n * 2));
      out.write(reinterpret_cast<const char*>(s.policy.data()), static_cast<std::streamsize>(n * sizeof(float)));
      WritePod(out, s.hidden);
      WritePod(out, s.outcome);
      WritePod(out, s.value_target);
      WritePod(out, s.final_vp);
      WritePod(out, s.players);
      WritePod(out, s.value_weight);
      WritePod(out, s.search_value);
      WritePod(out, s.network_value);
    }
    if (!out) throw std::runtime_error("failed writing " + temporary);
  }
  fs::rename(temporary, path);
}

std::vector<AzSample> LoadAzSamples(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  std::uint32_t magic = 0, version = 0;
  std::uint64_t count = 0;
  ReadPod(in, magic);
  ReadPod(in, version);
  ReadPod(in, count);
  if (magic != kReplayMagic || version != kReplayVersion) throw std::runtime_error("bad replay file " + path.string());
  std::vector<AzSample> samples(count);
  for (auto& s : samples) {
    s.observation.resize(kAzObservationSize);
    in.read(reinterpret_cast<char*>(s.observation.data()), kAzObservationSize * 2);
    std::uint16_t n = 0;
    ReadPod(in, n);
    s.action_ids.resize(n);
    in.read(reinterpret_cast<char*>(s.action_ids.data()), static_cast<std::streamsize>(n * 2));
    s.policy.resize(n);
    in.read(reinterpret_cast<char*>(s.policy.data()), static_cast<std::streamsize>(n * sizeof(float)));
    ReadPod(in, s.hidden);
    ReadPod(in, s.outcome);
    ReadPod(in, s.value_target);
    ReadPod(in, s.final_vp);
    ReadPod(in, s.players);
    ReadPod(in, s.value_weight);
    ReadPod(in, s.search_value);
    ReadPod(in, s.network_value);
  }
  if (!in) throw std::runtime_error("truncated replay file " + path.string());
  return samples;
}

namespace {

// ---------------------------------------------------------------------------
// Replay buffer.

struct HostBatch {
  int size = 0;
  std::vector<std::uint16_t> observations;
  std::vector<std::uint8_t> mask;
  std::vector<float> policy;
  std::vector<float> outcome, value_target, vp, seat_mask, value_weight;
  std::vector<std::int64_t> roll;   // dice sum - 2 of a roll sample, else -1
  std::vector<float> roll_target;   // [B, kAzSeats]
  std::vector<std::int64_t> future;  // [B, kNumVertices + kNumEdges] final board classes, -1 = no target
  std::vector<std::int64_t> taken;  // the move played (action id), -1 without a policy-gradient sample
  std::vector<float> behavior, pg_weight, pg_target, pg_temperature;
  std::vector<std::uint16_t> hidden;
};

// `rows` evenly spaced rows of a batch (value rows lead a batch, replay rows
// follow: even spacing keeps their shares).
HostBatch ThinBatch(const HostBatch& full, int rows) {
  HostBatch out;
  out.size = rows;
  auto take = [&](const auto& from, auto& to) {
    const std::size_t width = from.size() / static_cast<std::size_t>(full.size);
    to.resize(static_cast<std::size_t>(rows) * width);
    for (int r = 0; r < rows; ++r) {
      const std::size_t source = static_cast<std::size_t>(r) * static_cast<std::size_t>(full.size) / static_cast<std::size_t>(rows);
      std::copy_n(from.begin() + static_cast<std::ptrdiff_t>(source * width), width,
                  to.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * width));
    }
  };
  take(full.observations, out.observations);
  take(full.mask, out.mask);
  take(full.policy, out.policy);
  take(full.outcome, out.outcome);
  take(full.value_target, out.value_target);
  take(full.vp, out.vp);
  take(full.seat_mask, out.seat_mask);
  take(full.value_weight, out.value_weight);
  take(full.roll, out.roll);
  take(full.roll_target, out.roll_target);
  take(full.future, out.future);
  take(full.taken, out.taken);
  take(full.behavior, out.behavior);
  take(full.pg_target, out.pg_target);
  take(full.pg_weight, out.pg_weight);
  take(full.pg_temperature, out.pg_temperature);
  take(full.hidden, out.hidden);
  return out;
}

class Replay {
 public:
  explicit Replay(std::size_t capacity) : capacity_(capacity) {}
  void Add(std::vector<AzSample>& samples) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& sample : samples) {
      if (ring_.size() < capacity_) {
        ring_.push_back(std::move(sample));
      } else {
        ring_[next_] = std::move(sample);
        next_ = (next_ + 1) % capacity_;
      }
    }
    samples.clear();
  }
  std::size_t Size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ring_.size();
  }
  // `first` fills the leading rows (value samples used once, see Shared); the
  // rest are drawn from the replay.
  void Fill(int count, FastRng& rng, HostBatch& batch, const std::vector<AzSample>& first = {},
            bool symmetry = false) const {
    batch.size = count;
    const std::size_t b = static_cast<std::size_t>(count);
    batch.observations.resize(b * kAzObservationSize);
    batch.mask.assign(b * kNumActions, 0);
    batch.policy.assign(b * kNumActions, 0.0F);
    batch.outcome.assign(b * kAzSeats, 0.0F);
    batch.value_target.assign(b * kAzSeats, 0.0F);
    batch.vp.assign(b * kAzSeats, 0.0F);
    batch.seat_mask.assign(b * kAzSeats, 0.0F);
    batch.value_weight.assign(b, 0.0F);
    batch.roll.assign(b, -1);
    batch.roll_target.assign(b * kAzSeats, 0.0F);
    batch.taken.assign(b, -1);
    batch.future.assign(b * (kNumVertices + kNumEdges), -1);
    batch.behavior.assign(b, 1.0F);
    batch.pg_target.assign(b, 0.0F);
    batch.pg_weight.assign(b, 0.0F);
    batch.pg_temperature.assign(b, 1.0F);
    batch.hidden.resize(b * GameState::kHiddenSize);
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t i = 0; i < b; ++i) {
      const AzSample& s = i < first.size() ? first[i] : ring_[rng.USize(ring_.size())];
      // A random orientation of the board per draw (0 = as played).
      const int g = symmetry ? static_cast<int>(rng.USize(kNumSymmetries)) : 0;
      if (g == 0) {
        std::memcpy(batch.observations.data() + i * kAzObservationSize, s.observation.data(), kAzObservationSize * 2);
      } else {
        SymmetryObservation(g, s.observation.data(), batch.observations.data() + i * kAzObservationSize);
      }
      for (std::size_t k = 0; k < s.action_ids.size(); ++k) {
        const auto action = static_cast<std::size_t>(SymmetryAction(g, s.action_ids[k]));
        batch.mask[i * kNumActions + action] = 1;
        batch.policy[i * kNumActions + action] = s.policy[k];
      }
      for (int seat = 0; seat < kAzSeats; ++seat) {
        const std::size_t j = i * kAzSeats + static_cast<std::size_t>(seat);
        batch.outcome[j] = s.outcome[static_cast<std::size_t>(seat)];
        batch.value_target[j] = s.value_target[static_cast<std::size_t>(seat)];
        batch.vp[j] = s.final_vp[static_cast<std::size_t>(seat)];
        batch.seat_mask[j] = seat < s.players ? 1.0F : 0.0F;
        batch.roll_target[j] = s.roll_target[static_cast<std::size_t>(seat)];
      }
      batch.roll[i] = s.roll;
      batch.value_weight[i] = s.value_weight;
      if (s.future.size() == static_cast<std::size_t>(kNumVertices + kNumEdges)) {
        const BoardSymmetry& image = BoardSymmetries()[static_cast<std::size_t>(g)];
        std::int64_t* row = batch.future.data() + i * (kNumVertices + kNumEdges);
        for (int v = 0; v < kNumVertices; ++v) row[image.vertex[static_cast<std::size_t>(v)]] = s.future[static_cast<std::size_t>(v)];
        for (int e = 0; e < kNumEdges; ++e) {
          row[kNumVertices + image.edge[static_cast<std::size_t>(e)]] = s.future[static_cast<std::size_t>(kNumVertices + e)];
        }
      }
      if (s.pg_weight > 0.0F && s.taken >= 0 && static_cast<std::size_t>(s.taken) < s.action_ids.size()) {
        batch.taken[i] = SymmetryAction(g, s.action_ids[static_cast<std::size_t>(s.taken)]);
        batch.behavior[i] = s.behavior;
        batch.pg_target[i] = s.pg_target;
        batch.pg_weight[i] = s.pg_weight;
        batch.pg_temperature[i] = s.pg_temperature;
      }
      std::memcpy(batch.hidden.data() + i * GameState::kHiddenSize, s.hidden.data(), GameState::kHiddenSize * 2);
    }
  }
  void Save(const fs::path& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ring_.empty()) return;
    SaveAzSamples(path, ring_, ring_.size() < capacity_ ? 0 : next_);
  }

 private:
  mutable std::mutex mutex_;
  std::vector<AzSample> ring_;
  std::size_t next_ = 0;
  std::size_t capacity_;
};

// ---------------------------------------------------------------------------
// Self-play telemetry.

enum TotalIndex {
  kGames, kTruncated, kDecisions, kFullSearches, kRecorded, kKl, kPriorEntropy, kImprovedEntropy,
  kValueError, kSearchValueError, kValueCe, kValueCorrect, kVpError, kInterior, kUnseen, kDepth,
  kEvaluations, kSimulations, kTerminal, kCollisions, kTurns, kNnBatches, kNnEvals, kNnRows,
  kNnSeconds, kCpuSeconds, kOpeningGames, kOpeningValue, kOpeningPips,
  kThirdPositions, kThirdPositions1, kThirdPositions2, kThirdValue, kThirdValue1, kThirdValue2,
  kThirdLeader, kThirdLeader1, kThirdLeader2, kRolls, kLuckSq, kRollGapSq, kAdjustedError, kExplored, kShortGames, kTotalCount
};

struct Totals {
  std::array<double, kTotalCount> v{};
  void Add(const AzGameRecord& r) {
    if (r.short_game) {
      // Stopped early by design: counted, and its search diagnostics kept.
      v[kShortGames] += 1;
      v[kFullSearches] += r.full_searches;
      v[kKl] += r.policy_kl_sum;
      v[kPriorEntropy] += r.prior_entropy_sum;
      v[kImprovedEntropy] += r.improved_entropy_sum;
      v[kDepth] += r.depth_sum;
      return;
    }
    v[kGames] += 1;
    v[kTruncated] += r.truncated ? 1 : 0;
    v[kDecisions] += r.decisions;
    v[kFullSearches] += r.full_searches;
    v[kRecorded] += r.recorded;
    v[kKl] += r.policy_kl_sum;
    v[kPriorEntropy] += r.prior_entropy_sum;
    v[kImprovedEntropy] += r.improved_entropy_sum;
    v[kValueError] += r.value_error_sum;
    v[kSearchValueError] += r.search_value_error_sum;
    v[kValueCe] += r.value_ce_sum;
    v[kValueCorrect] += r.value_correct_sum;
    v[kVpError] += r.vp_error_sum;
    v[kInterior] += r.interior_visits;
    v[kUnseen] += r.unseen_action_visits;
    v[kDepth] += r.depth_sum;
    v[kEvaluations] += r.evaluations;
    v[kSimulations] += r.simulations;
    v[kTerminal] += r.terminal_leaves;
    v[kCollisions] += r.collisions;
    v[kTurns] += r.turns;
    v[kOpeningGames] += r.opening_games;
    v[kOpeningValue] += r.opening_value_correct;
    v[kOpeningPips] += r.opening_pips_correct;
    v[kRolls] += r.rolls;
    v[kLuckSq] += r.luck_sq_sum;
    v[kRollGapSq] += r.roll_gap_sq_sum;
    v[kAdjustedError] += r.adjusted_error_sum;
    v[kExplored] += r.explored;
    for (int third = 0; third < 3; ++third) {
      const auto t = static_cast<std::size_t>(third);
      v[static_cast<std::size_t>(kThirdPositions + third)] += r.positions_by_third[t];
      v[static_cast<std::size_t>(kThirdValue + third)] += r.value_correct_by_third[t];
      v[static_cast<std::size_t>(kThirdLeader + third)] += r.vp_leader_correct_by_third[t];
    }
  }
  Totals operator-(const Totals& other) const {
    Totals out;
    for (int i = 0; i < kTotalCount; ++i) out.v[static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(i)] - other.v[static_cast<std::size_t>(i)];
    return out;
  }
};

constexpr std::size_t kAnalyticsWindow = 2000;

struct Shared {
  explicit Shared(std::size_t capacity) : replay(capacity) {}
  Replay replay;
  AzModelPublisher publisher;
  std::atomic<bool> stop{false};
  std::atomic<std::int64_t> samples_generated{0};
  std::atomic<std::int64_t> games{0};
  // Sparse value sampling (--value-prob >= 0): positions that carry the game's
  // result wait here and are trained on exactly once, a game's positions
  // together, so the result of a game never reaches the network before another
  // position of that game is trained on. The replay then holds search targets only.
  std::mutex value_mutex;
  std::deque<AzSample> value_queue;
  std::atomic<std::int64_t> value_generated{0}, value_dropped{0};
  std::mutex totals_mutex;
  Totals totals;
  std::deque<AzGameRecord> recent;
  std::mutex error_mutex;
  std::string error;
};

void SelfPlayWorker(int worker, const AzSelfPlayConfig& selfplay, int games_per_worker, std::uint64_t seed,
                    torch::Device device, bool bf16, const std::string& compiled, std::shared_ptr<AzNet> frozen,
                    Shared& shared) {
  try {
    torch::NoGradGuard no_grad;
    InferenceStream stream(device);
    AzTorchEvaluator evaluator(device, bf16);
    evaluator.Follow(&shared.publisher);
    if (!compiled.empty()) evaluator.UseCompiled(compiled);
    AzTorchEvaluator frozen_evaluator(device, bf16);
    if (frozen) {
      frozen_evaluator.SetNetwork(frozen);
      if (!compiled.empty()) frozen_evaluator.UseCompiled(compiled);
    }
    std::vector<AzSelfPlayGame> games;
    games.reserve(static_cast<std::size_t>(games_per_worker));
    for (int index = 0; index < games_per_worker; ++index) {
      games.emplace_back(selfplay, MixSeed(seed ^ MixSeed(static_cast<std::uint64_t>(worker) * 7919ULL + static_cast<std::uint64_t>(index))));
    }
    AzEvalBatch batch, frozen_batch;
    std::vector<int> waiting;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (!shared.stop.load(std::memory_order_relaxed)) {
      batch.Clear();
      frozen_batch.Clear();
      waiting.clear();
      const auto start = Clock::now();
      for (std::size_t index = 0; index < games.size(); ++index) {
        if (games[index].Advance(batch, samples, records, &frozen_batch)) waiting.push_back(static_cast<int>(index));
      }
      const auto cpu_mid = Clock::now();
      evaluator.Evaluate(batch);
      frozen_evaluator.Evaluate(frozen_batch);
      const auto nn_end = Clock::now();
      for (const int index : waiting) games[static_cast<std::size_t>(index)].Deliver(batch, &frozen_batch);
      const double cpu = std::chrono::duration<double>(cpu_mid - start).count() + SecondsSince(nn_end);
      const double nn = std::chrono::duration<double>(nn_end - cpu_mid).count();
      {
        std::lock_guard<std::mutex> lock(shared.totals_mutex);
        for (const auto& record : records) {
          shared.totals.Add(record);
          if (record.short_game) continue;
          shared.recent.push_back(record);
          if (shared.recent.size() > kAnalyticsWindow) shared.recent.pop_front();
        }
        shared.totals.v[kNnBatches] += 1;
        shared.totals.v[kNnEvals] += batch.Size() + frozen_batch.Size();
        shared.totals.v[kNnRows] += batch.Rows() + frozen_batch.Rows();
        shared.totals.v[kNnSeconds] += nn;
        shared.totals.v[kCpuSeconds] += cpu;
      }
      if (!records.empty()) {
        std::int64_t full_games = 0;
        for (const auto& record : records) full_games += record.short_game ? 0 : 1;
        shared.games.fetch_add(full_games);
        records.clear();
      }
      if (!samples.empty() && selfplay.value_sample_probability >= 0.0) {
        constexpr std::size_t kMaxValueQueue = 200000;
        std::vector<AzSample> searched;
        std::int64_t added = 0;
        {
          std::lock_guard<std::mutex> lock(shared.value_mutex);
          for (auto& sample : samples) {
            if (selfplay.replay_searches && sample.value_weight == 0 && sample.pg_weight <= 0.0F && sample.roll < 0) {
              searched.push_back(std::move(sample));
              continue;
            }
            shared.value_queue.push_back(std::move(sample));
            ++added;
          }
          while (shared.value_queue.size() > kMaxValueQueue) {
            shared.value_queue.pop_front();
            shared.value_dropped.fetch_add(1);
          }
        }
        shared.value_generated.fetch_add(added);
        samples = std::move(searched);
      }
      if (!samples.empty()) {
        shared.samples_generated.fetch_add(static_cast<std::int64_t>(samples.size()));
        shared.replay.Add(samples);
      }
    }
  } catch (const std::exception& error) {
    std::lock_guard<std::mutex> lock(shared.error_mutex);
    if (shared.error.empty()) shared.error = "self-play worker " + std::to_string(worker) + ": " + error.what();
    shared.stop = true;
  }
}

JsonValue GameAnalyticsJson(const std::deque<AzGameRecord>& games) {
  double learner_games = 0, learner_wins = 0;
  double n = 0, truncated = 0, turns = 0, winner_vp = 0, loser_vp = 0, losers = 0;
  std::array<double, kAzSeats> seat_wins{}, seat_games{};
  double lr_held = 0, lr_wins = 0, la_held = 0, la_wins = 0;
  // Per-player averages for winners and for everyone.
  std::array<double, 11> winner{}, everyone{};
  double people = 0;
  for (const auto& g : games) {
    ++n;
    truncated += g.truncated ? 1 : 0;
    turns += g.turns;
    if (g.learner_seat >= 0) {
      ++learner_games;
      learner_wins += g.win_share[static_cast<std::size_t>(g.learner_seat)];
    }
    for (int p = 0; p < g.players; ++p) {
      const auto s = static_cast<std::size_t>(p);
      seat_wins[s] += g.win_share[s];
      seat_games[s] += 1;
      const std::array<double, 11> profile = {
          static_cast<double>(g.settlements[s]), static_cast<double>(g.cities[s]), static_cast<double>(g.roads[s]),
          static_cast<double>(g.knights[s]), static_cast<double>(g.dev_bought[s]), static_cast<double>(g.vp_cards[s]),
          static_cast<double>(g.trades[s]), static_cast<double>(g.road_length[s]), static_cast<double>(g.resources_gained[s]),
          static_cast<double>(g.offers[s]), static_cast<double>(g.domestic_trades[s])};
      for (std::size_t k = 0; k < profile.size(); ++k) {
        everyone[k] += profile[k];
        if (p == g.winner && !g.truncated) winner[k] += profile[k];
      }
      people += 1;
      if (p == g.winner) {
        winner_vp += g.final_vp[s];
      } else {
        loser_vp += g.final_vp[s];
        losers += 1;
      }
    }
    if (g.longest_road >= 0) {
      ++lr_held;
      lr_wins += g.win_share[static_cast<std::size_t>(g.longest_road)];
    }
    if (g.largest_army >= 0) {
      ++la_held;
      la_wins += g.win_share[static_cast<std::size_t>(g.largest_army)];
    }
  }
  const double finished = std::max(1.0, n - truncated);
  JsonValue::Array seats;
  for (int p = 0; p < kAzSeats; ++p) {
    if (seat_games[static_cast<std::size_t>(p)] > 0) seats.emplace_back(seat_wins[static_cast<std::size_t>(p)] / seat_games[static_cast<std::size_t>(p)]);
  }
  static const char* kNames[11] = {"settlements", "cities", "roads", "knights", "devBought", "vpCards",
                                   "bankTrades", "roadLength", "resourcesGained", "offersMade", "playerTrades"};
  JsonValue::Object winners, all;
  for (std::size_t k = 0; k < 11; ++k) {
    winners[kNames[k]] = winner[k] / finished;
    all[kNames[k]] = everyone[k] / std::max(1.0, people);
  }
  return JsonValue::Object{
      {"games", n},
      // Against a frozen opponent: how often the learner wins as it trains (its
      // moves are drawn from the policy, so it plays below its strength).
      {"learnerWinRate", learner_wins / std::max(1.0, learner_games)},
      {"truncatedShare", truncated / std::max(1.0, n)},
      {"turnsPerGame", turns / std::max(1.0, n)},
      {"winnerVp", winner_vp / std::max(1.0, n)},
      {"loserVp", loser_vp / std::max(1.0, losers)},
      {"seatWinRate", seats},
      {"longestRoadHolderWinRate", lr_wins / std::max(1.0, lr_held)},
      {"longestRoadAwardedShare", lr_held / std::max(1.0, n)},
      {"largestArmyHolderWinRate", la_wins / std::max(1.0, la_held)},
      {"largestArmyAwardedShare", la_held / std::max(1.0, n)},
      {"winnerProfile", winners},
      {"playerProfile", all},
  };
}

// ---------------------------------------------------------------------------
// Learner.

// Action classes for the policy-gradient readout: is a whole kind of move
// played too rarely or too often?
inline constexpr int kPgTypes = 9;
inline constexpr const char* kPgTypeNames[kPgTypes] = {"settlement", "city", "road", "roll", "endTurn", "buyDev",
                                                       "knight", "otherDev", "bankTrade"};
int PgType(int action) {
  if (action < kActCity) return 0;
  if (action < kActRoad) return 1;
  if (action < kActRobber) return 2;
  if (action == kActRoll) return 3;
  if (action == kActEndTurn) return 4;
  if (action == kActBuyDev) return 5;
  if (action == kActPlayKnight) return 6;
  if (action == kActPlayRoadBuilding || action == kActPlayYearOfPlenty || action == kActPlayMonopoly) return 7;
  if (action >= kActTrade && action < kActDiscard) return 8;
  return -1;
}

struct StepMetrics {
  double loss = 0, policy = 0, value = 0, vp = 0, hidden = 0, entropy = 0, target_entropy = 0,
         value_accuracy = 0, grad_norm = 0, roll = 0;
  // Policy gradient, sums over its samples: advantage squared, clipped share,
  // log ratio to the acting network, entropy, and the advantage of the moves
  // that were the policy's first choice.
  double pg_samples = 0, pg_advantage_sq = 0, pg_clipped = 0, pg_log_ratio = 0, pg_entropy = 0, pg_top = 0,
         pg_top_advantage = 0, pg_loss = 0, future = 0;
  // Per action class, over the decisions where it is legal next to another
  // class: the sum and sum of squares of advantage x (played it - its
  // probability), the decisions, and how often it was played.
  std::array<double, kPgTypes> type_gradient{}, type_gradient_sq{}, type_rows{}, type_played{};
  // value, vp and value_accuracy are sums over value samples (not every batch
  // has the same number of them); Mean divides by value_samples.
  double value_samples = 0;
  int count = 0, skipped = 0;
  void Add(const StepMetrics& o) {
    loss += o.loss;
    policy += o.policy;
    value += o.value;
    vp += o.vp;
    hidden += o.hidden;
    roll += o.roll;
    entropy += o.entropy;
    target_entropy += o.target_entropy;
    value_accuracy += o.value_accuracy;
    grad_norm += o.grad_norm;
    value_samples += o.value_samples;
    pg_samples += o.pg_samples;
    pg_advantage_sq += o.pg_advantage_sq;
    pg_clipped += o.pg_clipped;
    pg_log_ratio += o.pg_log_ratio;
    pg_entropy += o.pg_entropy;
    pg_top += o.pg_top;
    pg_top_advantage += o.pg_top_advantage;
    pg_loss += o.pg_loss;
    future += o.future;
    for (int t = 0; t < kPgTypes; ++t) {
      const auto i = static_cast<std::size_t>(t);
      type_gradient[i] += o.type_gradient[i];
      type_gradient_sq[i] += o.type_gradient_sq[i];
      type_rows[i] += o.type_rows[i];
      type_played[i] += o.type_played[i];
    }
    count += o.count;
    skipped += o.skipped;
  }
  StepMetrics Mean() const {
    StepMetrics out = *this;
    const double n = std::max(1, count);
    out.loss /= n;
    out.policy /= n;
    const double values = std::max(1.0, value_samples);
    out.value /= values;
    out.vp /= values;
    out.hidden /= n;
    out.roll /= n;
    out.entropy /= n;
    out.target_entropy /= n;
    out.value_accuracy /= values;
    out.grad_norm /= n;
    return out;
  }
};

std::unique_ptr<torch::optim::AdamW> MakeOptimizer(AzNet& net, const AzTrainConfig& config) {
  std::vector<torch::Tensor> decay, no_decay;
  for (auto& item : net->named_parameters()) {
    const bool matrix = item.value().dim() >= 2 && item.key().find("token_identity") == std::string::npos &&
                        item.key().find("relation_bias") == std::string::npos;
    (matrix ? decay : no_decay).push_back(item.value());
  }
  std::vector<torch::optim::OptimizerParamGroup> groups;
  groups.emplace_back(decay, std::make_unique<torch::optim::AdamWOptions>(
                                 torch::optim::AdamWOptions(config.learning_rate).weight_decay(config.weight_decay)));
  groups.emplace_back(no_decay, std::make_unique<torch::optim::AdamWOptions>(
                                    torch::optim::AdamWOptions(config.learning_rate).weight_decay(0.0)));
  return std::make_unique<torch::optim::AdamW>(std::move(groups), torch::optim::AdamWOptions(config.learning_rate));
}

double LearningRate(const AzTrainConfig& config, std::int64_t step) {
  double lr = config.learning_rate;
  if (config.warmup_steps > 0 && step < config.warmup_steps) lr *= static_cast<double>(step + 1) / config.warmup_steps;
  if (config.lr_decay_steps > 0 && config.lr_final > 0.0 && step > config.lr_decay_start) {
    const double t = std::min(1.0, static_cast<double>(step - config.lr_decay_start) / static_cast<double>(config.lr_decay_steps));
    lr *= std::pow(config.lr_final / config.learning_rate, t);
  }
  return lr;
}

// `teacher`: learn that network's outputs on the batch instead of the batch's
// targets (distillation; no policy gradient).
StepMetrics TrainStep(AzNet& net, torch::optim::AdamW& optimizer, const HostBatch& host, const torch::Device& device,
                      bool bf16, const AzTrainConfig& config, double lr, AzNet* teacher = nullptr) {
  for (auto& group : optimizer.param_groups()) static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
  const long b = host.size;
  auto half = [&](const std::vector<std::uint16_t>& values, std::vector<std::int64_t> shape) {
    return CopyToDevice(torch::from_blob(const_cast<std::uint16_t*>(values.data()), shape, torch::kHalf), device).to(torch::kFloat);
  };
  auto single = [&](const std::vector<float>& values, std::vector<std::int64_t> shape) {
    return CopyToDevice(torch::from_blob(const_cast<float*>(values.data()), shape, torch::kFloat), device);
  };
  const auto observations = half(host.observations, {b, kAzObservationSize});
  const auto hidden_target = half(host.hidden, {b, GameState::kHiddenSize});
  const auto mask = CopyToDevice(torch::from_blob(const_cast<std::uint8_t*>(host.mask.data()), {b, kNumActions}, torch::kUInt8), device).to(torch::kBool);
  auto policy_target = single(host.policy, {b, kNumActions});
  const auto outcome = single(host.outcome, {b, kAzSeats});
  auto value_target = single(host.value_target, {b, kAzSeats});
  auto value_weight = single(host.value_weight, {b});
  auto vp_target = single(host.vp, {b, kAzSeats});
  const auto seat_mask = single(host.seat_mask, {b, kAzSeats});
  torch::Tensor teacher_roll;
  if (teacher != nullptr) {
    torch::NoGradGuard no_grad;
    AzNetOutput taught;
    {
      ScopedAutocast autocast(device, bf16 ? std::optional<at::ScalarType>(at::kBFloat16) : std::nullopt);
      taught = (*teacher)->Forward(observations, /*auxiliary=*/true);
    }
    const auto legal = mask.to(torch::kFloat);
    // Rows without legal actions (rolls) keep an empty policy target.
    policy_target = taught.logits.to(torch::kFloat).masked_fill(~mask, -1e9).softmax(-1) * legal *
                    (legal.sum(-1, true) > 0.5).to(torch::kFloat);
    value_target = taught.value_logits.to(torch::kFloat).masked_fill(seat_mask < 0.5, -1e9).softmax(-1);
    value_weight = torch::ones_like(value_weight);
    vp_target = taught.vp.to(torch::kFloat);
    teacher_roll = taught.roll.to(torch::kFloat).view({b, 11, kAzSeats}).masked_fill(seat_mask.unsqueeze(1) < 0.5, -1e9).softmax(-1);
  }
  const auto value_count = value_weight.sum().clamp_min(1.0);

  AzNetOutput output;
  {
    ScopedAutocast autocast(device, bf16 ? std::optional<at::ScalarType>(at::kBFloat16) : std::nullopt);
    output = net->Forward(observations, /*auxiliary=*/true);
  }
  const auto log_policy = output.logits.masked_fill(~mask, -1e9).log_softmax(-1).masked_fill(~mask, 0.0);
  const auto has_policy = (policy_target.sum(-1) > 0.5).to(torch::kFloat);
  const auto policy_count = has_policy.sum().clamp_min(1.0);
  const auto policy_loss = -(policy_target * log_policy).sum() / policy_count;
  const auto value_log = torch::log_softmax(output.value_logits, -1);
  const auto value_loss = (-(value_target * value_log).sum(-1) * value_weight).sum() / value_count;
  const auto vp_mask = seat_mask * value_weight.unsqueeze(1);
  const auto vp_loss = ((output.vp - vp_target).pow(2) * vp_mask).sum() / vp_mask.sum().clamp_min(1.0);
  const auto hidden_loss = (output.hidden - hidden_target).pow(2).sum() / b;
  // Roll head: its prediction for the sum that came learns the target of the
  // position after the roll (roll samples only).
  const auto roll_index = CopyToDevice(torch::from_blob(const_cast<std::int64_t*>(host.roll.data()), {b}, torch::kInt64), device);
  const auto has_roll = (roll_index >= 0).to(torch::kFloat);
  const auto roll_count = has_roll.sum().clamp_min(1.0);
  const auto roll_target = single(host.roll_target, {b, kAzSeats});
  const auto roll_picked = output.roll.view({b, 11, kAzSeats})
                               .gather(1, roll_index.clamp_min(0).view({b, 1, 1}).expand({b, 1, kAzSeats}))
                               .squeeze(1)
                               .masked_fill(seat_mask < 0.5, -1e9);
  auto roll_loss = (-(roll_target * torch::log_softmax(roll_picked, -1)).sum(-1) * has_roll).sum() / roll_count;
  if (teacher != nullptr) {
    // Every dice sum of the teacher's roll head, on the roll samples.
    const auto roll_log = output.roll.to(torch::kFloat).view({b, 11, kAzSeats}).masked_fill(seat_mask.unsqueeze(1) < 0.5, -1e9).log_softmax(-1);
    roll_loss = (-(teacher_roll * roll_log).sum(-1).mean(-1) * has_roll).sum() / roll_count;
  }
  // Policy gradient: the move played, scored by its target minus this
  // network's value of the position, through the clipped surrogate.
  const auto taken = CopyToDevice(torch::from_blob(const_cast<std::int64_t*>(host.taken.data()), {b}, torch::kInt64), device);
  const auto pg_weight = single(host.pg_weight, {b});
  const auto has_pg = (pg_weight > 0).to(torch::kFloat);
  // Moves recorded with unequal chances (pg_pick) count by their weights.
  const auto pg_share = config.selfplay.pg_pick > 0.0 ? pg_weight : has_pg;
  const auto pg_count = pg_share.sum().clamp_min(1.0);
  const auto own_value = output.value_logits.to(torch::kFloat).masked_fill(seat_mask < 0.5, -1e9).softmax(-1).select(1, 0).detach();
  const auto advantage = single(host.pg_target, {b}) - own_value;
  const auto pg_temperature = single(host.pg_temperature, {b});
  const auto log_played = (output.logits.to(torch::kFloat) / pg_temperature.unsqueeze(1)).masked_fill(~mask, -1e9).log_softmax(-1);
  const auto log_taken = log_played.gather(1, taken.clamp_min(0).unsqueeze(1)).squeeze(1);
  const auto log_ratio = (log_taken - single(host.behavior, {b}).clamp_min(1e-12).log()) * has_pg;
  const auto ratio = log_ratio.exp();
  const float clip = static_cast<float>(config.pg_clip);
  const auto surrogate = torch::min(ratio * advantage, ratio.clamp(1.0F - clip, 1.0F + clip) * advantage);
  const auto row_entropy = -(log_policy.exp() * log_policy).sum(-1);
  const auto pg_loss = -((surrogate * pg_weight).sum() + config.pg_entropy * (row_entropy * pg_share).sum()) / pg_count;
  auto loss = config.policy_weight * policy_loss + config.value_weight * value_loss + config.vp_weight * vp_loss +
              config.hidden_weight * hidden_loss + config.roll_weight * roll_loss;
  // The final board: cross-entropy per intersection and per path, each its mean.
  const auto future = CopyToDevice(torch::from_blob(const_cast<std::int64_t*>(host.future.data()),
                                                    {b, kNumVertices + kNumEdges}, torch::kInt64), device);
  const auto future_known = (future >= 0).to(torch::kFloat);
  const auto future_picked =
      torch::cat({output.future_vertex.log_softmax(-1).gather(2, future.narrow(1, 0, kNumVertices).clamp_min(0).unsqueeze(-1)).squeeze(-1),
                  output.future_edge.log_softmax(-1).gather(2, future.narrow(1, kNumVertices, kNumEdges).clamp_min(0).unsqueeze(-1)).squeeze(-1)},
                 1);
  const auto future_loss = -(future_picked * future_known).sum() / future_known.sum().clamp_min(1.0);
  if (config.future_weight > 0.0) loss = loss + config.future_weight * future_loss;
  if (config.pg_weight > 0.0 && teacher == nullptr) loss = loss + config.pg_weight * pg_loss;
  optimizer.zero_grad(true);
  if (!std::isfinite(loss.item<float>())) {
    StepMetrics skipped;
    skipped.skipped = 1;
    return skipped;
  }
  loss.backward();
  const double grad_norm = torch::nn::utils::clip_grad_norm_(net->parameters(), config.grad_clip);
  if (!std::isfinite(grad_norm)) {
    optimizer.zero_grad(true);
    StepMetrics skipped;
    skipped.skipped = 1;
    return skipped;
  }
  optimizer.step();

  torch::NoGradGuard no_grad;
  const auto probabilities = log_policy.exp() * mask.to(torch::kFloat);
  const auto entropy = -(probabilities * log_policy * has_policy.unsqueeze(1)).sum() / policy_count;
  const auto target_entropy = -(policy_target * (policy_target + 1e-12).log()).sum() / policy_count;
  const auto accuracy = ((output.value_logits.argmax(-1) == outcome.argmax(-1)).to(torch::kFloat) * value_weight).sum() / value_count;
  const auto outcome_loss = (-(outcome * value_log).sum(-1) * value_weight).sum() / value_count;
  // Clipped: the surrogate no longer follows the ratio (no gradient).
  const auto clipped = (((ratio > 1.0F + clip) & (advantage > 0)) | ((ratio < 1.0F - clip) & (advantage < 0))).to(torch::kFloat) * has_pg;
  const auto top = (log_policy.masked_fill(~mask, -1e9).argmax(-1) == taken).to(torch::kFloat) * has_pg;
  // Per action class: advantage x (played it - its probability) where the
  // class competes with another one.
  std::vector<float> class_table(static_cast<std::size_t>(kNumActions) * kPgTypes, 0.0F);
  for (int action = 0; action < kNumActions; ++action) {
    const int type = PgType(action);
    if (type >= 0) class_table[static_cast<std::size_t>(action) * kPgTypes + static_cast<std::size_t>(type)] = 1.0F;
  }
  const auto classes = single(class_table, {kNumActions, kPgTypes});
  const auto class_probability = probabilities.matmul(classes);
  const auto class_played = classes.index_select(0, taken.clamp_min(0));
  const auto class_open = ((class_probability > 1e-6) & (class_probability < 1.0 - 1e-4)).to(torch::kFloat) * has_pg.unsqueeze(1);
  const auto class_gradient = (pg_weight * advantage).unsqueeze(1) * (class_played - class_probability) * class_open;
  const auto class_packed = torch::stack({class_gradient.sum(0), class_gradient.pow(2).sum(0), class_open.sum(0),
                                          (class_played * class_open).sum(0)})
                                .to(torch::kCPU);
  const auto packed = torch::stack({loss.detach(), policy_loss.detach(), outcome_loss.detach(), vp_loss.detach(),
                                    hidden_loss.detach(), entropy, target_entropy, accuracy, value_weight.sum(),
                                    roll_loss.detach(), has_pg.sum(), (advantage.pow(2) * has_pg).sum(), clipped.sum(),
                                    log_ratio.detach().sum(), (row_entropy.detach() * has_pg).sum(), top.sum(),
                                    (advantage * top).sum(), pg_loss.detach(), future_loss.detach()})
                          .to(torch::kCPU);
  const float* v = packed.data_ptr<float>();
  StepMetrics m;
  m.loss = v[0];
  m.policy = v[1];
  m.value_samples = v[8];
  m.value = v[2] * v[8];
  m.vp = v[3] * v[8];
  m.hidden = v[4];
  m.entropy = v[5];
  m.target_entropy = v[6];
  m.value_accuracy = v[7] * v[8];
  m.roll = v[9];
  m.pg_samples = v[10];
  m.pg_advantage_sq = v[11];
  m.pg_clipped = v[12];
  m.pg_log_ratio = v[13];
  m.pg_entropy = v[14];
  m.pg_top = v[15];
  m.pg_top_advantage = v[16];
  m.pg_loss = v[17] * v[10];
  m.future = v[18];
  const float* c = class_packed.data_ptr<float>();
  for (int t = 0; t < kPgTypes; ++t) {
    const auto i = static_cast<std::size_t>(t);
    m.type_gradient[i] = c[t];
    m.type_gradient_sq[i] = c[kPgTypes + t];
    m.type_rows[i] = c[2 * kPgTypes + t];
    m.type_played[i] = c[3 * kPgTypes + t];
  }
  m.grad_norm = grad_norm;
  m.count = 1;
  return m;
}

// ---------------------------------------------------------------------------
// Evaluation.

struct EvalOutcome {
  std::string opponent;
  AzArenaResult result;
  double seconds = 0.0;
};

struct EvalReport {
  std::int64_t step = 0;
  int simulations = 0;  // candidate's search (0 = raw network)
  std::vector<EvalOutcome> outcomes;
};

std::vector<std::string> Split(const std::string& text, char separator) {
  std::vector<std::string> out;
  std::string current;
  for (const char c : text) {
    if (c == separator) {
      if (!current.empty()) out.push_back(current);
      current.clear();
    } else {
      current += c;
    }
  }
  if (!current.empty()) out.push_back(current);
  return out;
}

std::pair<std::string, std::string> SplitLabel(const std::string& entry) {
  const auto equals = entry.find('=');
  if (equals != std::string::npos && equals > 0 && entry.find(':') > equals) {
    return {entry.substr(0, equals), entry.substr(equals + 1)};
  }
  return {entry, entry};
}

AzSearchConfig EvalSearch(AzSearchConfig base, int simulations) {
  base.simulations = simulations;
  // Networks are compared in the orientation the game is played in; callers
  // that want a search in random orientations turn this back on.
  base.random_symmetry = false;
  base.gumbel_noise = false;
  if (simulations <= 0) base.max_considered = 1;
  return base;
}

// The rollout search with `worlds` sampled worlds per move (0 = the network alone).
RolloutConfig RolloutsWith(int worlds) {
  RolloutConfig config;
  config.samples = worlds;
  config.setup_samples = std::min(config.setup_samples, worlds);
  return config;
}

struct OpponentHolder {
  AzAgent agent;
  std::unique_ptr<AzEvaluator> evaluator;
};

OpponentHolder BuildOpponent(const std::string& spec, const fs::path& previous, const fs::path& initial,
                             const torch::Device& device, const AzSearchConfig& search, int simulations,
                             const std::string& compiled = "") {
  OpponentHolder holder;
  holder.agent.name = spec;
  if (spec == "heuristic") {
    holder.agent.kind = AzAgentKind::kHeuristic;
    return holder;
  }
  if (spec == "random") {
    holder.agent.kind = AzAgentKind::kRandom;
    return holder;
  }
  if (spec.rfind("rollout:", 0) == 0) {
    // rollout:<simulations>[:<playouts per leaf>] - MCTS over heuristic playouts.
    const auto parts = Split(spec.substr(8), ':');
    const int sims = parts.empty() ? 100 : std::stoi(parts[0]);
    const int playouts = parts.size() > 1 ? std::stoi(parts[1]) : 1;
    holder.evaluator = std::make_unique<AzRolloutEvaluator>(playouts, 12, 0x5EEDULL);
    holder.agent.kind = AzAgentKind::kNetwork;
    holder.agent.evaluator = holder.evaluator.get();
    AzSearchConfig rollout_search{.simulations = sims, .max_considered = 16, .c_scale = 0.5F, .gumbel_noise = false,
                                  .score_weight = 0.5F};
    holder.agent.search = rollout_search;
    return holder;
  }
  fs::path path;
  if (spec == "previous") {
    path = previous;
  } else if (spec == "initial") {
    path = initial;
  } else if (spec.rfind("az:", 0) == 0) {
    path = spec.substr(3);
  } else {
    throw std::invalid_argument("unknown opponent " + spec + " (heuristic, random, previous, initial, az:<path>)");
  }
  if (path.empty() || !fs::exists(path)) {
    holder.agent.kind = AzAgentKind::kRandom;
    holder.agent.name = "";  // skipped
    return holder;
  }
  auto evaluator = std::make_unique<AzTorchEvaluator>(device, false);
  evaluator->SetNetwork(std::make_shared<AzNet>(LoadAzNet(path, device)));
  // The compiled package fixes this run's network shape: only the run's own
  // snapshots can use it; an outside network (az:<path>) runs eagerly.
  if (!compiled.empty() && (spec == "previous" || spec == "initial")) evaluator->UseCompiled(compiled);
  holder.evaluator = std::move(evaluator);
  holder.agent.kind = AzAgentKind::kNetwork;
  holder.agent.evaluator = holder.evaluator.get();
  holder.agent.search = EvalSearch(search, simulations);
  return holder;
}

EvalReport RunEvaluation(const AzTrainConfig& config, std::int64_t step, const fs::path& candidate,
                         const fs::path& previous, const fs::path& initial, const torch::Device& device,
                         const fs::path& shadow = {}) {
  torch::NoGradGuard no_grad;
  InferenceStream stream(device);
  EvalReport report;
  report.step = step;
  report.simulations = config.eval_simulations;
  AzTorchEvaluator candidate_evaluator(device, false);
  candidate_evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(candidate, device)));
  // Evaluation games search too: the compiled network makes them about 2x faster.
  if (!config.compiled_model.empty()) candidate_evaluator.UseCompiled(config.compiled_model);
  AzAgent candidate_agent{.name = "candidate", .kind = AzAgentKind::kNetwork, .evaluator = &candidate_evaluator,
                          .search = EvalSearch(config.selfplay.full_search, config.eval_simulations)};
  AzArenaConfig arena;
  arena.game = config.selfplay.game;
  arena.base_seeds = config.eval_base_seeds;
  arena.concurrent_games = 512;
  arena.seed = 0xE7A1ULL + static_cast<std::uint64_t>(step);
  for (const auto& entry : Split(config.eval_opponents, ',')) {
    const auto [label, spec] = SplitLabel(entry);
    if (spec == "shadow") {
      // The shadow network against three copies of the main one, both raw.
      if (shadow.empty() || !fs::exists(shadow)) continue;
      AzTorchEvaluator shadow_evaluator(device, false);
      shadow_evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(shadow, device)));
      AzAgent challenger{.name = "shadow", .kind = AzAgentKind::kNetwork, .evaluator = &shadow_evaluator,
                         .search = EvalSearch(config.selfplay.full_search, 0)};
      AzAgent raw = candidate_agent;
      raw.search = EvalSearch(config.selfplay.full_search, 0);
      const auto start = Clock::now();
      EvalOutcome outcome;
      outcome.opponent = label;
      outcome.result = RunAzArena(arena, challenger, raw);
      outcome.seconds = SecondsSince(start);
      report.outcomes.push_back(outcome);
      continue;
    }
    if (spec.rfind("searchgain", 0) == 0) {
      // The candidate with the self-play search (searchgain[:sims]) against
      // three copies of itself without search: above parity while search still
      // improves on the policy, i.e. while self-play has something to teach.
      // searchgain[:sims[:seeds]]
      const auto fields = Split(spec, ':');
      const int sims = fields.size() > 1 ? std::stoi(fields[1]) : config.selfplay.full_search.simulations;
      const int gain_seeds = fields.size() > 2 ? std::stoi(fields[2]) : std::min(config.eval_base_seeds, 128);
      AzAgent searcher = candidate_agent;
      searcher.search = EvalSearch(config.selfplay.full_search, sims);
      searcher.search.random_symmetry = config.selfplay.full_search.random_symmetry;
      AzAgent raw = candidate_agent;
      raw.search = EvalSearch(config.selfplay.full_search, 0);
      const auto start = Clock::now();
      EvalOutcome outcome;
      outcome.opponent = label;
      // Search games cost far more than raw ones: at most 128 seeds unless asked.
      AzArenaConfig search_arena = arena;
      search_arena.base_seeds = gain_seeds;
      outcome.result = RunAzArena(search_arena, searcher, raw);
      outcome.seconds = SecondsSince(start);
      report.outcomes.push_back(outcome);
      continue;
    }
    const bool frozen = spec == "frozen";
    if (frozen && config.frozen_opponent.empty()) continue;
    auto opponent = BuildOpponent(frozen ? "az:" + config.frozen_opponent : spec, previous, initial, device,
                                  config.selfplay.full_search, 0, config.compiled_model);
    if (opponent.agent.name.empty()) continue;
    if (frozen && !config.compiled_model.empty()) {
      static_cast<AzTorchEvaluator&>(*opponent.evaluator).UseCompiled(config.compiled_model);
    }
    const auto start = Clock::now();
    EvalOutcome outcome;
    outcome.opponent = label;
    outcome.result = RunAzArena(arena, candidate_agent, opponent.agent);
    outcome.seconds = SecondsSince(start);
    report.outcomes.push_back(outcome);
  }
  return report;
}

JsonValue EvalJson(const EvalReport& report, int players, double elapsed) {
  JsonValue::Object results;
  for (const auto& o : report.outcomes) {
    results[o.opponent] = JsonValue::Object{
        {"games", o.result.games},
        {"winRate", o.result.WinRate()},
        {"elo", AzEloFromWinRate(o.result.WinRate(), players)},
        {"candidateVp", o.result.candidate_vp},
        {"opponentVp", o.result.opponent_vp},
        {"rank", o.result.candidate_rank},
        {"turns", o.result.turns},
        {"truncated", o.result.truncated},
        {"seconds", o.seconds},
    };
  }
  return JsonValue::Object{{"time", IsoNow()}, {"step", static_cast<double>(report.step)}, {"elapsed", elapsed},
                           {"evalSims", report.simulations}, {"results", results}};
}

std::string EvalSummary(const EvalReport& report, int players) {
  std::ostringstream out;
  out << "  eval @ step " << report.step << ":";
  for (const auto& o : report.outcomes) {
    out << "  vs " << o.opponent << " " << Fixed(100.0 * o.result.WinRate(), 1) << "% ("
        << (AzEloFromWinRate(o.result.WinRate(), players) >= 0 ? "+" : "")
        << Fixed(AzEloFromWinRate(o.result.WinRate(), players), 0) << " Elo, VP "
        << Fixed(o.result.candidate_vp, 1) << "/" << Fixed(o.result.opponent_vp, 1) << ")";
  }
  return out.str();
}

// ---------------------------------------------------------------------------
// Trainer state.

struct TrainerState {
  std::int64_t step = 0;
  std::int64_t trained_samples = 0;
  std::int64_t samples_generated = 0;
  std::int64_t games = 0;
  std::int64_t shadow_step = 0;
  double elapsed_seconds = 0.0;
  int resumes = 0;
  std::string previous_snapshot;
  std::string initial_snapshot;
};

JsonValue StateJson(const TrainerState& s) {
  return JsonValue::Object{{"step", static_cast<double>(s.step)},
                           {"trainedSamples", static_cast<double>(s.trained_samples)},
                           {"samplesGenerated", static_cast<double>(s.samples_generated)},
                           {"games", static_cast<double>(s.games)},
                           {"shadowStep", static_cast<double>(s.shadow_step)},
                           {"elapsedSeconds", s.elapsed_seconds},
                           {"resumes", s.resumes},
                           {"previousSnapshot", s.previous_snapshot},
                           {"initialSnapshot", s.initial_snapshot}};
}

TrainerState StateFromJson(const JsonValue& json) {
  const auto& o = JsonObjectAt(json, "trainer state");
  TrainerState s;
  s.step = static_cast<std::int64_t>(JsonNumber(o, "step", 0));
  s.trained_samples = static_cast<std::int64_t>(JsonNumber(o, "trainedSamples", 0));
  s.samples_generated = static_cast<std::int64_t>(JsonNumber(o, "samplesGenerated", 0));
  s.games = static_cast<std::int64_t>(JsonNumber(o, "games", 0));
  s.shadow_step = static_cast<std::int64_t>(JsonNumber(o, "shadowStep", 0));
  s.elapsed_seconds = JsonNumber(o, "elapsedSeconds", 0);
  s.resumes = static_cast<int>(JsonNumber(o, "resumes", 0));
  s.previous_snapshot = JsonString(o, "previousSnapshot", "");
  s.initial_snapshot = JsonString(o, "initialSnapshot", "");
  return s;
}

std::string SnapshotName(std::int64_t step) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "step_%08lld.pt", static_cast<long long>(step));
  return buffer;
}

JsonValue NetworkMetadata(const AzTrainConfig& config, const TrainerState& state, std::int64_t parameters) {
  return JsonValue::Object{{"step", static_cast<double>(state.step)},
                           {"games", static_cast<double>(state.games)},
                           {"parameters", static_cast<double>(parameters)},
                           {"players", config.selfplay.game.players},
                           {"saved", IsoNow()}};
}

int ResolveWorkers(int requested, const torch::Device& device) {
  if (requested > 0) return requested;
  const int cores = static_cast<int>(std::max(2U, std::thread::hardware_concurrency()));
  return device.is_cuda() ? std::max(2, std::min(cores - 3, 12)) : std::max(1, cores - 2);
}

std::vector<std::pair<std::string, std::string>> ParseOptions(int argc, char** argv, int first) {
  std::vector<std::pair<std::string, std::string>> options;
  for (int i = first; i < argc; ++i) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0) throw std::invalid_argument("expected --option, got " + key);
    key = key.substr(2);
    const auto equals = key.find('=');
    if (equals != std::string::npos) {
      options.emplace_back(key.substr(0, equals), key.substr(equals + 1));
    } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
      options.emplace_back(key, argv[++i]);
    } else {
      options.emplace_back(key, "1");
    }
  }
  return options;
}

int RunTraining(AzTrainConfig config) {
  if (config.selfplay.short_game_probability > 0.0 && !config.selfplay.value_luck_head) {
    throw std::invalid_argument("--short-games needs --value-luck-head");
  }
  if ((config.selfplay.value_luck || config.selfplay.value_luck_head) &&
      (config.selfplay.value_bootstrap != "network" || config.selfplay.value_sample_probability < 0.0)) {
    throw std::invalid_argument("--value-luck and --value-luck-head need --value-bootstrap network and --value-prob");
  }
  if ((config.selfplay.pg_td_lambda >= 0.0 || config.selfplay.pg_outcome_mix >= 0.0) && config.selfplay.value_bootstrap != "network") {
    throw std::invalid_argument("--pg-td and --pg-outcome-mix need --value-bootstrap network");
  }
  if (config.pg_weight > 0.0 && config.selfplay.value_sample_probability < 0.0) {
    throw std::invalid_argument("--pg-weight needs --value-prob");
  }
  if (config.selfplay.own_view && (!config.selfplay.value_luck_head || !config.frozen_opponent.empty() || config.selfplay.value_sample_probability_offview > 0.0)) {
    throw std::invalid_argument("--own-view needs --value-luck-head, self-play, and no --value-prob-offview");
  }
  if (config.selfplay.card_luck_probability > 0.0 && !config.selfplay.own_view &&
      (config.frozen_opponent.empty() || !config.selfplay.value_luck_head)) {
    throw std::invalid_argument("--card-luck needs --own-view, or --frozen-opponent with --value-luck-head");
  }
  config.selfplay.policy_gradient = config.pg_weight > 0.0;
  config.selfplay.future_targets = config.future_weight > 0.0;
  config.selfplay.replay_searches = config.value_batch_share < 1.0;
  config.selfplay.frozen_opponent = !config.frozen_opponent.empty();
  if (config.selfplay.frozen_opponent) {
    if (config.selfplay.value_sample_probability_offview > 0.0 || config.selfplay.value_luck) {
      throw std::invalid_argument("--frozen-opponent records the learner's view only: no --value-prob-offview or --value-luck");
    }
    if (!fs::exists(config.frozen_opponent)) throw std::invalid_argument("no checkpoint at " + config.frozen_opponent);
  }
  const fs::path run_dir = config.run_dir;
  const fs::path checkpoints = run_dir / "checkpoints";
  const fs::path snapshots = checkpoints / "snapshots";
  fs::create_directories(snapshots);
  const torch::Device device = ResolveDevice(config.device);
  const bool bf16 = config.bf16 && device.is_cuda();
  if (device.is_cuda()) at::set_num_threads(2);
  const int workers = ResolveWorkers(config.workers, device);
  // The learner shares the GPU with a dozen inference streams. On a normal
  // priority stream its ~1000 kernels per step each wait behind their queues
  // (seconds per step); a high-priority stream lets them go first.
  std::optional<c10::Stream> learner_stream;
  c10::OptionalStreamGuard learner_guard;
  if (device.is_cuda()) {
    c10::impl::VirtualGuardImpl guard(device.type());
    learner_stream = guard.getStreamFromGlobalPool(device.has_index() ? device : guard.getDevice(), /*isHighPriority=*/true);
    learner_guard.reset_stream(*learner_stream);
  }
  auto publish = [&](Shared& target, AzNet& source) {
    auto copy = std::make_shared<AzNet>(CloneAzNet(source, device));
    // Workers read the copy on their own streams: finish writing it first.
    if (learner_stream) learner_stream->synchronize();
    target.publisher.Publish(std::move(copy));
  };

  const fs::path latest = checkpoints / "latest.pt";
  const fs::path optimizer_path = checkpoints / "optimizer.pt";
  const fs::path state_path = checkpoints / "state.json";
  const fs::path replay_path = checkpoints / "replay.bin";
  const bool resumed = fs::exists(latest) && fs::exists(state_path);
  TrainerState state;
  AzNet net{nullptr};
  if (resumed) {
    state = StateFromJson(*ParseJson(ReadTextFile(state_path.string())));
    ++state.resumes;
    net = LoadAzNet(latest, device);
  } else if (!config.init_from.empty()) {
    net = LoadAzNet(config.init_from, device);
  } else {
    torch::manual_seed(config.seed);
    net = AzNet(ResolveNetwork(config));
    net->to(device);
  }
  net->train();
  const AzNetConfig network = net->Config();
  const std::int64_t parameters = AzParameterCount(net);
  auto optimizer = MakeOptimizer(net, config);
  if (resumed && fs::exists(optimizer_path)) {
    try {
      torch::load(*optimizer, optimizer_path.string());
    } catch (const std::exception&) {
      // Saved for a network without a head this one has: start the moments afresh.
      optimizer = MakeOptimizer(net, config);
      std::cout << "  optimizer state does not fit the network (a new head); starting it fresh\n";
    }
  }
  AzNet shadow{nullptr};
  std::unique_ptr<torch::optim::AdamW> shadow_optimizer;
  const fs::path shadow_path = checkpoints / "shadow.pt";
  const fs::path shadow_optimizer_path = checkpoints / "shadow_optimizer.pt";
  std::int64_t shadow_parameters = 0;
  // The shadow's averaged weights, as for the main network: what its
  // snapshots (and so its evaluations) hold.
  AzNet shadow_ema{nullptr};
  const fs::path shadow_ema_path = checkpoints / "shadow_ema.pt";
  std::vector<std::tuple<torch::Tensor, torch::Tensor, bool>> shadow_ema_pairs;
  if (!config.shadow_preset.empty()) {
    if (fs::exists(shadow_path)) {
      shadow = LoadAzNet(shadow_path, device);
    } else {
      AzNetConfig shape = AzNetPreset(config.shadow_preset);
      if (config.shadow_layers > 0) shape.layers = config.shadow_layers;
      torch::manual_seed(config.seed + 17);
      shadow = AzNet(shape);
      shadow->to(device);
      state.shadow_step = 0;
    }
    shadow->train();
    shadow_parameters = AzParameterCount(shadow);
    AzTrainConfig shadow_config = config;
    shadow_config.learning_rate = config.shadow_lr;
    shadow_optimizer = MakeOptimizer(shadow, shadow_config);
    if (fs::exists(shadow_path) && fs::exists(shadow_optimizer_path)) {
      try {
        torch::load(*shadow_optimizer, shadow_optimizer_path.string());
      } catch (const std::exception&) {
        // Saved before a head was added: its state no longer fits.
        std::cout << "  shadow optimizer state does not fit the network: starting it fresh\n";
        shadow_optimizer = MakeOptimizer(shadow, shadow_config);
      }
    }
    std::cout << "  shadow network " << shadow->Config().Name() << " (" << Compact(static_cast<double>(shadow_parameters))
              << " parameters) at step " << state.shadow_step << ", lr " << config.shadow_lr << "\n";
    if (config.ema_decay > 0.0) {
      shadow_ema = fs::exists(shadow_path) && fs::exists(shadow_ema_path) ? LoadAzNet(shadow_ema_path, device) : CloneAzNet(shadow, device);
      shadow_ema->eval();
      auto learner = shadow->named_parameters();
      for (auto& item : shadow_ema->named_parameters()) {
        shadow_ema_pairs.emplace_back(item.value(), learner[item.key()], item.key().rfind("roll", 0) == 0);
      }
    }
  }
  // Averaged weights (see AzTrainConfig::ema_decay): what self-play and
  // evaluation use when enabled.
  AzNet ema{nullptr};
  const fs::path ema_path = checkpoints / "ema.pt";
  // (average, learner, fast): the roll head only measures luck, so its average
  // follows the learner within a few hundred steps whatever the decay.
  std::vector<std::tuple<torch::Tensor, torch::Tensor, bool>> ema_pairs;
  if (config.ema_decay > 0.0) {
    std::vector<std::string> ema_missing;
    ema = resumed && fs::exists(ema_path) ? LoadAzNet(ema_path, device, nullptr, &ema_missing) : CloneAzNet(net, device);
    ema->eval();
    auto learner = net->named_parameters();
    if (!ema_missing.empty()) {
      // An average saved before a head existed: that head starts from the learner's.
      torch::NoGradGuard no_grad;
      for (auto& item : ema->named_parameters()) {
        const auto& key = item.key();
        if (key.rfind("roll", 0) == 0 || key.rfind("future", 0) == 0 || key.rfind("pool", 0) == 0) {
          item.value().copy_(learner[key]);
        }
      }
    }
    for (auto& item : ema->named_parameters()) {
      ema_pairs.emplace_back(item.value(), learner[item.key()],
                             item.key().rfind("roll", 0) == 0 || item.key().rfind("future", 0) == 0);
    }
    std::cout << "  self-play and evaluation use averaged weights, decay " << config.ema_decay << " per step\n";
  }
  auto played = [&]() -> AzNet& { return ema.is_empty() ? net : ema; };
  WriteTextFile((run_dir / "config.json").string(), AzTrainConfigJson(config).Dump());
  if (!resumed) {
    const fs::path initial = snapshots / SnapshotName(0);
    SaveAzNet(initial, net, NetworkMetadata(config, state, parameters));
    state.initial_snapshot = initial.string();
  }

  Shared shared(static_cast<std::size_t>(config.replay_capacity));
  if (resumed && fs::exists(replay_path)) {
    auto restored = LoadAzSamples(replay_path);
    if (restored.size() > static_cast<std::size_t>(config.replay_capacity)) {
      restored.erase(restored.begin(), restored.end() - static_cast<long>(config.replay_capacity));
    }
    shared.replay.Add(restored);
  }
  shared.samples_generated = state.samples_generated;
  shared.games = state.games;
  publish(shared, played());

  std::cout << "Catan AlphaZero  " << (resumed ? "resuming " : "starting ") << run_dir.string() << "\n"
            << "  network " << network.Name() << " (" << Compact(static_cast<double>(parameters)) << " parameters)"
            << "  device " << device.str() << (bf16 ? " bf16" : "") << "  workers " << workers << " x "
            << config.games_per_worker << " games\n"
            << "  search " << config.selfplay.full_search.simulations << " sims / "
            << config.selfplay.full_search.max_considered << " considered, c-scale " << config.selfplay.full_search.c_scale
            << ", score weight " << config.selfplay.full_search.score_weight << ", TD lambda "
            << config.selfplay.value_td_lambda << "\n"
            << "  players " << config.selfplay.game.players << "  replay " << Compact(config.replay_capacity)
            << " (ratio " << config.replay_ratio << ")  batch " << config.batch_size << "  lr " << config.learning_rate
            << "\n";
  if (resumed) {
    std::cout << "  restored step " << state.step << ", " << Compact(static_cast<double>(state.games)) << " games, "
              << Compact(static_cast<double>(shared.replay.Size())) << " replay samples\n";
  }
  std::cout << std::flush;

  g_interrupts = 0;
  std::signal(SIGINT, HandleInterrupt);
  std::signal(SIGTERM, HandleInterrupt);

  const std::uint64_t worker_seed = MixSeed(config.seed ^ MixSeed(static_cast<std::uint64_t>(state.resumes) + 1));
  std::shared_ptr<AzNet> frozen;
  if (config.selfplay.frozen_opponent) {
    frozen = std::make_shared<AzNet>(LoadAzNet(config.frozen_opponent, device));
    std::cout << "  playing against the frozen network " << config.frozen_opponent << std::endl;
  }
  std::vector<std::thread> threads;
  for (int worker = 0; worker < workers; ++worker) {
    threads.emplace_back(SelfPlayWorker, worker, std::cref(config.selfplay), config.games_per_worker, worker_seed,
                         device, bf16, std::cref(config.compiled_model), frozen, std::ref(shared));
  }

  const fs::path metrics_path = run_dir / "metrics.jsonl";
  const fs::path eval_path = run_dir / "eval.jsonl";
  const auto session_start = Clock::now();
  const double elapsed_before = state.elapsed_seconds;
  auto elapsed = [&] { return elapsed_before + SecondsSince(session_start); };
  auto last_log = Clock::now();
  auto last_checkpoint = Clock::now();
  auto last_replay_save = Clock::now();
  Totals last_totals;
  std::int64_t last_log_step = state.step;
  std::int64_t last_log_samples = state.samples_generated;
  std::int64_t last_log_games = state.games;
  StepMetrics interval_metrics, shadow_metrics;
  FastRng sample_rng(MixSeed(config.seed ^ 0xC0FFEEULL ^ static_cast<std::uint64_t>(state.resumes)));
  HostBatch host;
  std::vector<AzSample> value_rows;
  double interval_value_rows = 0.0;
  std::int64_t last_log_value = 0;

  std::thread eval_thread;
  std::atomic<bool> eval_running{false};
  std::mutex eval_mutex;
  std::optional<EvalReport> finished_eval;
  std::optional<EvalReport> last_eval;
  std::string eval_error;

  auto save_checkpoint = [&](bool with_replay) {
    state.samples_generated = shared.samples_generated.load();
    state.games = shared.games.load();
    state.elapsed_seconds = elapsed();
    SaveAzNet(latest, net, NetworkMetadata(config, state, parameters));
    if (!ema.is_empty()) SaveAzNet(ema_path, ema, NetworkMetadata(config, state, parameters));
    torch::save(*optimizer, optimizer_path.string());
    if (!shadow.is_empty()) {
      SaveAzNet(shadow_path, shadow, NetworkMetadata(config, state, shadow_parameters));
      if (!shadow_ema.is_empty()) SaveAzNet(shadow_ema_path, shadow_ema, NetworkMetadata(config, state, shadow_parameters));
      torch::save(*shadow_optimizer, shadow_optimizer_path.string());
    }
    WriteTextFile(state_path.string(), StateJson(state).Dump());
    if (with_replay && config.save_replay) shared.replay.Save(replay_path);
  };

  auto launch_eval = [&] {
    const fs::path candidate = snapshots / SnapshotName(state.step);
    if (!fs::exists(candidate)) SaveAzNet(candidate, played(), NetworkMetadata(config, state, parameters));
    const fs::path previous = state.previous_snapshot;
    const fs::path initial = state.initial_snapshot;
    state.previous_snapshot = candidate.string();
    fs::path shadow_snapshot;
    if (!shadow.is_empty()) {
      shadow_snapshot = snapshots / ("shadow_" + SnapshotName(state.step));
      SaveAzNet(shadow_snapshot, shadow_ema.is_empty() ? shadow : shadow_ema, NetworkMetadata(config, state, shadow_parameters));
    }
    if (eval_thread.joinable()) eval_thread.join();
    eval_running = true;
    const std::int64_t step = state.step;
    eval_thread = std::thread([&, candidate, previous, initial, step, shadow_snapshot] {
      try {
        auto report = RunEvaluation(config, step, candidate, previous, initial, device, shadow_snapshot);
        std::lock_guard<std::mutex> lock(eval_mutex);
        finished_eval = std::move(report);
      } catch (const std::exception& error) {
        std::lock_guard<std::mutex> lock(eval_mutex);
        eval_error = error.what();
      }
      eval_running = false;
    });
  };

  // Outside-bot benchmark (tools/external_eval.py) on the snapshot an
  // evaluation just measured: a child process in its own process group, at most
  // one at a time; an evaluation that finishes while one runs is skipped.
  pid_t external_pid = -1;
  auto external_running = [&] {
    if (external_pid <= 0) return false;
    int status = 0;
    if (waitpid(external_pid, &status, WNOHANG) == 0) return true;
    external_pid = -1;
    return false;
  };
  auto launch_external = [&](std::int64_t step) {
    if (config.external_eval.empty() || external_running()) return;
    const fs::path candidate = snapshots / SnapshotName(step);
    if (!fs::exists(candidate)) return;
    const std::string command = config.external_eval + " --run-dir '" + run_dir.string() + "' --step " +
                                std::to_string(step) + " --checkpoint '" + candidate.string() + "'";
    std::cout << std::flush;
    const char* argv[] = {"/bin/sh", "-c", command.c_str(), nullptr};
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attr, 0);
    if (posix_spawn(&external_pid, "/bin/sh", nullptr, &attr, const_cast<char**>(argv), environ) != 0) {
      std::cerr << "could not start external evaluation: " << command << std::endl;
      external_pid = -1;
    }
    posix_spawnattr_destroy(&attr);
  };

  auto value_queue_size = [&] {
    std::lock_guard<std::mutex> lock(shared.value_mutex);
    return shared.value_queue.size();
  };
  auto log = [&] {
    const double interval = std::max(1e-6, SecondsSince(last_log));
    Totals totals;
    std::deque<AzGameRecord> window;
    {
      std::lock_guard<std::mutex> lock(shared.totals_mutex);
      totals = shared.totals;
      window = shared.recent;
    }
    const Totals d = totals - last_totals;
    last_totals = totals;
    const std::int64_t samples_now = shared.samples_generated.load();
    const std::int64_t games_now = shared.games.load();
    state.samples_generated = samples_now;
    state.games = games_now;
    const StepMetrics m = interval_metrics.Mean();
    const double searches = std::max(1.0, d.v[kFullSearches]);
    const double positions = std::max(1.0, d.v[kRecorded]);
    const double games_d = std::max(1.0, d.v[kGames]);
    const double lr = LearningRate(config, state.step);
    JsonValue analytics = GameAnalyticsJson(window);
    if (!window.empty()) {
      JsonValue::Object stats = std::get<JsonValue::Object>(analytics.storage());
      stats["updated"] = IsoNow();
      stats["step"] = static_cast<double>(state.step);
      WriteTextFile((run_dir / "game_stats.json").string(), JsonValue(stats).Dump());
    }
    JsonValue::Object metrics{
        {"time", IsoNow()},
        {"elapsed", elapsed()},
        {"step", static_cast<double>(state.step)},
        {"games", static_cast<double>(games_now)},
        {"samples", static_cast<double>(samples_now)},
        {"trainedSamples", static_cast<double>(state.trained_samples)},
        {"replay", static_cast<double>(shared.replay.Size())},
        {"gamesPerHour", (games_now - last_log_games) / interval * 3600.0},
        {"samplesPerSecond", (samples_now - last_log_samples) / interval},
        {"stepsPerSecond", (state.step - last_log_step) / interval},
        {"evaluationsPerSecond", d.v[kNnEvals] / interval},
        {"meanBatch", d.v[kNnEvals] / std::max(1.0, d.v[kNnBatches])},
        {"selfplayNnFraction", d.v[kNnSeconds] / std::max(1e-9, d.v[kNnSeconds] + d.v[kCpuSeconds])},
        {"simulationsPerSearch", d.v[kSimulations] / std::max(1.0, d.v[kDecisions])},
        {"evaluationsPerGame", d.v[kEvaluations] / games_d},
        {"decisionsPerGame", d.v[kDecisions] / games_d},
        {"turnsPerGame", d.v[kTurns] / games_d},
        {"truncatedShare", d.v[kTruncated] / games_d},
        {"unseenActionShare", d.v[kUnseen] / std::max(1.0, d.v[kInterior])},
        {"collisionFraction", d.v[kCollisions] / std::max(1.0, d.v[kSimulations])},
        {"searchDepth", d.v[kDepth] / searches},
        {"policyImprovementKl", d.v[kKl] / searches},
        {"priorEntropy", d.v[kPriorEntropy] / searches},
        {"improvedEntropy", d.v[kImprovedEntropy] / searches},
        {"freshValueMse", d.v[kValueError] / positions},
        {"freshSearchValueMse", d.v[kSearchValueError] / positions},
        {"freshValueLoss", d.v[kValueCe] / positions},
        {"freshValueAccuracy", d.v[kValueCorrect] / positions},
        // Gates: the network's favourite after setup vs the seat with the most
        // pips, and value accuracy by third of the game vs the VP leader.
        {"freshOpeningAccuracy", d.v[kOpeningValue] / std::max(1.0, d.v[kOpeningGames])},
        {"freshOpeningPipAccuracy", d.v[kOpeningPips] / std::max(1.0, d.v[kOpeningGames])},
        {"freshValueAccEarly", d.v[kThirdValue] / std::max(1.0, d.v[kThirdPositions])},
        {"freshValueAccMid", d.v[kThirdValue1] / std::max(1.0, d.v[kThirdPositions1])},
        {"freshValueAccLate", d.v[kThirdValue2] / std::max(1.0, d.v[kThirdPositions2])},
        {"freshLeaderAccEarly", d.v[kThirdLeader] / std::max(1.0, d.v[kThirdPositions])},
        {"freshLeaderAccMid", d.v[kThirdLeader1] / std::max(1.0, d.v[kThirdPositions1])},
        {"freshLeaderAccLate", d.v[kThirdLeader2] / std::max(1.0, d.v[kThirdPositions2])},
        {"recordedPerGame", d.v[kRecorded] / games_d},
        {"valueSamplesPerSecond", (shared.value_generated.load() - last_log_value) / interval},
        {"valueSamplesPerStep", interval_value_rows / std::max<double>(1.0, static_cast<double>(state.step - last_log_step))},
        {"valueQueue", static_cast<double>(value_queue_size())},
        {"valueDropped", static_cast<double>(shared.value_dropped.load())},
        {"freshVpMse", d.v[kVpError] / positions},
        // value_luck gates, in points of win probability: the network's value
        // before a roll against its own expectation over the eleven sums
        // (one-step consistency), the luck of a roll, and the network's error
        // against the result with later luck taken out.
        {"rollGapRms", 100.0 * std::sqrt(d.v[kRollGapSq] / std::max(1.0, d.v[kRolls]))},
        {"rollLuckRms", 100.0 * std::sqrt(d.v[kLuckSq] / std::max(1.0, d.v[kRolls]))},
        {"freshAdjustedMse", d.v[kAdjustedError] / positions},
        {"exploredGameShare", d.v[kExplored] / games_d},
        {"shortGamesPerHour", d.v[kShortGames] / interval * 3600.0},
        {"loss", m.loss},
        {"policyLoss", m.policy},
        {"valueLoss", m.value},
        {"vpLoss", m.vp},
        {"hiddenLoss", m.hidden},
        {"rollLoss", m.roll},
        {"futureLoss", m.future / std::max(1, m.count)},
        // Policy gradient: samples per step, the advantage's spread, the share
        // of samples at the clip, the learner's log probability of the played
        // move over the acting network's, entropy at those decisions, how
        // often the played move is the first choice and its mean advantage.
        {"pgSamplesPerStep", m.pg_samples / std::max(1, m.count)},
        {"pgAdvantageRms", std::sqrt(m.pg_advantage_sq / std::max(1.0, m.pg_samples))},
        {"pgClippedShare", m.pg_clipped / std::max(1.0, m.pg_samples)},
        {"pgLogRatio", m.pg_log_ratio / std::max(1.0, m.pg_samples)},
        {"pgEntropy", m.pg_entropy / std::max(1.0, m.pg_samples)},
        {"pgTopShare", m.pg_top / std::max(1.0, m.pg_samples)},
        {"pgTopAdvantage", m.pg_top_advantage / std::max(1.0, m.pg_top)},
        {"pgLoss", m.pg_loss / std::max(1.0, m.pg_samples)},
        {"policyEntropy", m.entropy},
        {"targetEntropy", m.target_entropy},
        {"policyKl", m.policy - m.target_entropy},
        {"valueAccuracy", m.value_accuracy},
        {"gradNorm", m.grad_norm},
        {"skippedSteps", m.skipped},
        {"lr", lr},
    };
    if (m.pg_samples > 0) {
      // Per action class, in points of win probability per decision where the
      // class competes with another: the gain from one more unit of its logit
      // (advantage x (played - probability)), its standard error, the
      // decisions and the share where it was played.
      for (int t = 0; t < kPgTypes; ++t) {
        const auto i = static_cast<std::size_t>(t);
        const double rows = std::max(1.0, m.type_rows[i]);
        const double mean = m.type_gradient[i] / rows;
        const std::string name = kPgTypeNames[t];
        metrics["pgClass_" + name] = 100.0 * mean;
        metrics["pgClassSe_" + name] = 100.0 * std::sqrt(std::max(0.0, m.type_gradient_sq[i] / rows - mean * mean) / rows);
        metrics["pgClassRows_" + name] = m.type_rows[i];
        metrics["pgClassPlayed_" + name] = m.type_played[i] / rows;
      }
    }
    if (!shadow.is_empty()) {
      const StepMetrics sm = shadow_metrics.Mean();
      metrics["shadowPolicyLoss"] = sm.policy;
      metrics["shadowPolicyKl"] = sm.policy - sm.target_entropy;
      metrics["shadowValueLoss"] = sm.value;
      metrics["shadowValueAccuracy"] = sm.value_accuracy;
      metrics["shadowVpLoss"] = sm.vp;
      metrics["shadowStep"] = static_cast<double>(state.shadow_step);
      shadow_metrics = {};
    }
    AppendLine(metrics_path, JsonValue(metrics).Dump());
    JsonValue::Object status{{"updated", IsoNow()},       {"running", !shared.stop.load()},
                             {"runDir", run_dir.string()}, {"network", AzNetConfigJson(network)},
                             {"parameters", static_cast<double>(parameters)},
                             {"device", device.str()},      {"workers", workers},
                             {"config", AzTrainConfigJson(config)},
                             {"state", StateJson(state)},   {"metrics", metrics},
                             {"games", analytics}};
    if (last_eval) status["eval"] = EvalJson(*last_eval, config.selfplay.game.players, elapsed());
    WriteTextFile((run_dir / "status.json").string(), JsonValue(status).Dump());
    std::cout << "[" << Duration(elapsed()) << "] step " << state.step << "  games " << Compact(static_cast<double>(games_now))
              << " (" << Compact((games_now - last_log_games) / interval * 3600.0) << "/h)  pos/s "
              << Compact((samples_now - last_log_samples) / interval) << "  evals/s " << Compact(d.v[kNnEvals] / interval)
              << "  turns " << Fixed(d.v[kTurns] / games_d, 0) << "  loss p " << Fixed(m.policy, 3) << " v "
              << Fixed(m.value, 3) << "  vAcc " << Fixed(100.0 * m.value_accuracy, 1) << "% (new games "
              << Fixed(100.0 * d.v[kValueCorrect] / positions, 1) << "%)"
              << (d.v[kRolls] > 0 ? "  adjMSE " + Fixed(d.v[kAdjustedError] / positions, 4) + " gap " +
                                        Fixed(100.0 * std::sqrt(d.v[kRollGapSq] / std::max(1.0, d.v[kRolls])), 2)
                                  : std::string())
              << (m.pg_samples > 0 ? "  pg H " + Fixed(m.pg_entropy / m.pg_samples, 3) + " clip " +
                                         Fixed(100.0 * m.pg_clipped / m.pg_samples, 1) + "%"
                                   : std::string())
              << "  KL " << Fixed(d.v[kKl] / searches, 3)
              << "  replay " << Compact(static_cast<double>(shared.replay.Size())) << std::endl;
    interval_metrics = {};
    interval_value_rows = 0.0;
    last_log_value = shared.value_generated.load();
    last_log = Clock::now();
    last_log_step = state.step;
    last_log_samples = samples_now;
    last_log_games = games_now;
  };

  std::int64_t next_eval = config.eval_interval_steps > 0
                               ? (state.step / config.eval_interval_steps + 1) * config.eval_interval_steps
                               : 0;
  while (!shared.stop.load()) {
    if (g_interrupts > 0) {
      std::cout << "\nstopping: finishing self-play batches and checkpointing..." << std::endl;
      break;
    }
    if (config.max_hours > 0 && elapsed() >= config.max_hours * 3600.0) break;
    if (config.max_steps > 0 && state.step >= config.max_steps) break;
    if (config.max_games > 0 && shared.games.load() >= config.max_games) break;
    {
      std::lock_guard<std::mutex> lock(eval_mutex);
      if (finished_eval) {
        std::cout << EvalSummary(*finished_eval, config.selfplay.game.players) << std::endl;
        AppendLine(eval_path, EvalJson(*finished_eval, config.selfplay.game.players, elapsed()).Dump());
        launch_external(finished_eval->step);
        last_eval = std::move(finished_eval);
        finished_eval.reset();
      }
      if (!eval_error.empty()) {
        std::cerr << "evaluation failed: " << eval_error << std::endl;
        eval_error.clear();
      }
    }
    if (SecondsSince(last_log) >= config.log_interval_seconds) log();
    if (SecondsSince(last_checkpoint) >= config.checkpoint_interval_minutes * 60.0) {
      const bool with_replay = SecondsSince(last_replay_save) >= 3600.0;
      save_checkpoint(with_replay);
      if (with_replay) last_replay_save = Clock::now();
      last_checkpoint = Clock::now();
    }
    const auto replay_size = shared.replay.Size();
    const double allowed = config.replay_ratio * static_cast<double>(shared.samples_generated.load() - state.samples_generated) +
                           config.replay_ratio * static_cast<double>(state.samples_generated);
    // A step is due when the replay ratio allows more search targets, or when
    // a full share of value samples is waiting (they are trained on once, so
    // they must not pile up; the rest of that batch is drawn from the replay).
    const auto value_cap = static_cast<std::size_t>(
        std::clamp(config.value_batch_share, 0.0, 1.0) * static_cast<double>(config.batch_size));
    const bool value_due = config.selfplay.value_sample_probability >= 0.0 && value_cap > 0 && value_queue_size() >= value_cap;
    if (replay_size < static_cast<std::size_t>(config.min_replay) ||
        (static_cast<double>(state.trained_samples) >= allowed && !value_due)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(value_due ? 0 : 5));
      continue;
    }
    value_rows.clear();
    if (config.selfplay.value_sample_probability >= 0.0) {
      std::lock_guard<std::mutex> lock(shared.value_mutex);
      const std::size_t take = std::min<std::size_t>(shared.value_queue.size(), value_cap);
      for (std::size_t k = 0; k < take; ++k) {
        value_rows.push_back(std::move(shared.value_queue.front()));
        shared.value_queue.pop_front();
      }
    }
    shared.replay.Fill(config.batch_size, sample_rng, host, value_rows, config.symmetry);
    if (!config.freeze_main) {
      interval_metrics.Add(TrainStep(net, *optimizer, host, device, bf16, config, LearningRate(config, state.step)));
    }
    if (!shadow.is_empty()) {
      double shadow_lr = config.shadow_lr;
      if (config.warmup_steps > 0 && state.shadow_step < config.warmup_steps) {
        shadow_lr *= static_cast<double>(state.shadow_step + 1) / config.warmup_steps;
      }
      AzNet* teacher = state.shadow_step < config.shadow_distill_steps ? &played() : nullptr;
      if (config.shadow_batch > 0 && config.shadow_batch < host.size) {
        const HostBatch thin = ThinBatch(host, config.shadow_batch);
        shadow_metrics.Add(TrainStep(shadow, *shadow_optimizer, thin, device, bf16, config, shadow_lr, teacher));
      } else {
        shadow_metrics.Add(TrainStep(shadow, *shadow_optimizer, host, device, bf16, config, shadow_lr, teacher));
      }
      ++state.shadow_step;
      if (!shadow_ema.is_empty()) {
        torch::NoGradGuard no_grad;
        // The average follows a fresh network quickly, then settles to the main decay.
        const double keep = std::min(config.ema_decay, 1.0 - 1.0 / (1.0 + 0.1 * static_cast<double>(state.shadow_step)));
        for (auto& [average, learner, fast] : shadow_ema_pairs) {
          const double k = fast ? std::min(keep, 0.99) : keep;
          average.mul_(k).add_(learner, 1.0 - k);
        }
      }
    }
    ++state.step;
    state.trained_samples += config.batch_size - static_cast<std::int64_t>(value_rows.size());
    interval_value_rows += static_cast<double>(value_rows.size());
    if (!ema.is_empty() && !config.freeze_main) {
      torch::NoGradGuard no_grad;
      const double keep = config.ema_decay;
      for (auto& [average, learner, fast] : ema_pairs) {
        const double k = fast ? std::min(keep, 0.99) : keep;
        average.mul_(k).add_(learner, 1.0 - k);
      }
    }
    if (state.step % config.publish_interval == 0) publish(shared, played());
    if (config.snapshot_interval_steps > 0 && state.step % config.snapshot_interval_steps == 0) {
      SaveAzNet(snapshots / SnapshotName(state.step), played(), NetworkMetadata(config, state, parameters));
    }
    if (next_eval > 0 && state.step >= next_eval && !eval_running.load()) {
      launch_eval();
      next_eval += config.eval_interval_steps;
    }
  }
  shared.stop = true;
  if (external_running()) {
    kill(-external_pid, SIGTERM);
    waitpid(external_pid, nullptr, 0);
  }
  for (auto& thread : threads) thread.join();
  if (eval_thread.joinable()) eval_thread.join();
  if (finished_eval) {
    std::cout << EvalSummary(*finished_eval, config.selfplay.game.players) << std::endl;
    AppendLine(eval_path, EvalJson(*finished_eval, config.selfplay.game.players, elapsed()).Dump());
  }
  log();
  save_checkpoint(true);
  std::cout << "checkpoint saved: " << latest.string() << " (step " << state.step << ")" << std::endl;
  if (!shared.error.empty()) {
    std::cerr << "error: " << shared.error << std::endl;
    return 1;
  }
  return 0;
}

}  // namespace

int RunAzTrainCommand(int argc, char** argv) {
  AzTrainConfig config;
  SyncSearch(config);
  const auto options = ParseOptions(argc, argv, 2);
  for (const auto& [key, value] : options) {
    if (key == "run-dir") config.run_dir = value;
  }
  const fs::path saved = fs::path(config.run_dir) / "config.json";
  if (fs::exists(saved)) {
    const auto parsed = ParseJson(ReadTextFile(saved.string()));
    if (parsed) AzTrainConfigFromJson(*parsed, config);
  }
  const std::string started_from = config.init_from;
  for (const auto& [key, value] : options) ApplyAzTrainOverride(config, key, value);
  if (config.init_from != started_from && fs::exists(fs::path(config.run_dir) / "checkpoints/latest.pt")) {
    throw std::invalid_argument("--init-from starts a new run, but " + config.run_dir + " already has one; choose another --run-dir");
  }
  return RunTraining(config);
}

// ---------------------------------------------------------------------------
// az-eval

int RunAzEvalCommand(int argc, char** argv) {
  std::string checkpoint, candidate_spec, opponent = "heuristic";
  // --setup-checkpoint P: this network plays the candidate's setup placements.
  std::string setup_checkpoint;
  // --compiled PKG: the candidate's network runs from this compiled package
  // (az-compile, the same network shape), about twice as fast as eagerly.
  std::string compiled;
  // --search, --opponent-search: tree (AzSearch, set up by the options below) or
  // rollouts (what `play` uses in 1v1). --sims counts simulations or worlds.
  std::string search_name = "tree", opponent_search_name = "tree";
  std::optional<int> sims_given, opponent_sims_given;
  int seeds = 64, concurrent = 128;
  AzArenaConfig arena;
  bool heuristic_setup = false, heuristic_robber = false, symmetry = false;
  std::string device_name = "auto";
  std::uint64_t seed = 12345;
  AzSearchConfig search{.simulations = 0, .max_considered = 16, .score_weight = 0.5F};
  // AzSearchConfig::root_view_values for one side only.
  bool candidate_root_view = false, opponent_root_view = false;
  // The candidate samples its moves like self-play does (Gumbel noise scaled by
  // this temperature; 0 = the best move, as evaluation plays by default).
  float candidate_temperature = 0.0F;
  // --opponent self only: the opponent's PUCT move selection (default: the candidate's).
  std::string opponent_select;
  float opponent_select_min = -1.0F;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") checkpoint = value;
    else if (key == "candidate") candidate_spec = value;
    else if (key == "setup-checkpoint") setup_checkpoint = value;
    else if (key == "compiled") compiled = value;
    else if (key == "opponent") opponent = value;
    else if (key == "search") search_name = value;
    else if (key == "opponent-search") opponent_search_name = value;
    else if (key == "sims") sims_given = std::stoi(value);
    else if (key == "opponent-sims") opponent_sims_given = std::stoi(value);
    else if (key == "seeds") seeds = std::stoi(value);
    else if (SetRuleOption(arena.game, key, value)) continue;
    else if (key == "concurrent") concurrent = std::stoi(value);
    else if (key == "device") device_name = value;
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "heuristic-setup") heuristic_setup = std::stoi(value) != 0;
    else if (key == "heuristic-robber") heuristic_robber = std::stoi(value) != 0;
    else if (key == "symmetry") symmetry = std::stoi(value) != 0;
    else if (key == "considered") search.max_considered = std::stoi(value);
    else if (key == "c-scale") search.c_scale = std::stof(value);
    else if (key == "score-weight") search.score_weight = std::stof(value);
    else if (key == "puct") search.puct = std::stoi(value) != 0;
    else if (key == "paired") search.paired_rounds = std::stoi(value) != 0;
    else if (key == "max-batch") search.max_batch = std::stoi(value);
    else if (key == "parallel-leaves") search.parallel_leaves = std::stoi(value);
    else if (key == "chance-values") search.chance_values = std::stoi(value) != 0;
    else if (key == "candidate-temperature") candidate_temperature = std::stof(value);
    else if (key == "candidate-root-view") candidate_root_view = std::stoi(value) != 0;
    else if (key == "opponent-root-view") opponent_root_view = std::stoi(value) != 0;
    else if (key == "c-puct") search.c_puct = std::stof(value);
    else if (key == "select") search.select_by_policy = value == "policy";
    else if (key == "select-min") search.select_min_visits = std::stof(value);
    else if (key == "opponent-select") opponent_select = value;
    else if (key == "opponent-select-min") opponent_select_min = std::stof(value);
    else throw std::invalid_argument("unknown az-eval option --" + key);
  }
  if (checkpoint.empty() && candidate_spec.empty()) throw std::invalid_argument("az-eval needs --checkpoint or --candidate");
  if (candidate_spec.empty()) candidate_spec = "az:" + checkpoint;
  for (const auto& name : {search_name, opponent_search_name}) {
    if (name != "tree" && name != "rollouts") throw std::invalid_argument("--search and --opponent-search must be tree or rollouts");
  }
  const bool rollouts = search_name == "rollouts", opponent_rollouts = opponent_search_name == "rollouts";
  if ((rollouts || opponent_rollouts) && (arena.game.players != 2 || arena.game.domestic_trade)) {
    throw std::invalid_argument("--search rollouts plays games of two without trades: add --duel");
  }
  const int sims = sims_given.value_or(rollouts ? RolloutConfig{}.samples : 0);
  const int opponent_sims = opponent_sims_given.value_or(opponent_rollouts ? RolloutConfig{}.samples : 0);
  const torch::Device device = ResolveDevice(device_name);
  torch::NoGradGuard no_grad;
  OpponentHolder candidate_holder = BuildOpponent(candidate_spec, "", "", device, search, sims);
  if (candidate_holder.agent.name.empty()) throw std::invalid_argument("candidate not found: " + candidate_spec);
  if (!compiled.empty()) {
    if (auto* torch_evaluator = dynamic_cast<AzTorchEvaluator*>(candidate_holder.evaluator.get())) torch_evaluator->UseCompiled(compiled);
  }
  OpponentHolder holder;
  if (opponent == "self") holder.agent = candidate_holder.agent;
  // The candidate alone hands these decisions to the rule-based bot.
  candidate_holder.agent.heuristic_setup = heuristic_setup;
  candidate_holder.agent.heuristic_robber = heuristic_robber;
  OpponentHolder setup_holder;
  if (!setup_checkpoint.empty()) {
    setup_holder = BuildOpponent("az:" + setup_checkpoint, "", "", device, search, sims);
    if (setup_holder.agent.name.empty()) throw std::invalid_argument("setup network not found: " + setup_checkpoint);
    if (!compiled.empty()) static_cast<AzTorchEvaluator&>(*setup_holder.evaluator).UseCompiled(compiled);
    candidate_holder.agent.setup_evaluator = setup_holder.evaluator.get();
  }
  // The candidate alone evaluates in random board orientations (also without search).
  candidate_holder.agent.search.random_symmetry = symmetry;
  candidate_holder.agent.search.root_view_values = candidate_root_view;
  if (candidate_temperature > 0.0F) {
    candidate_holder.agent.search.gumbel_noise = true;
    candidate_holder.agent.search.gumbel_scale = candidate_temperature;
  }
  if (rollouts) candidate_holder.agent.rollouts = RolloutsWith(sims);
  const AzAgent& candidate = candidate_holder.agent;
  if (opponent == "self") {
    holder.agent.search = EvalSearch(search, opponent_sims);
    if (!opponent_select.empty()) holder.agent.search.select_by_policy = opponent_select == "policy";
    if (opponent_select_min >= 0.0F) holder.agent.search.select_min_visits = opponent_select_min;
    holder.agent.search.root_view_values = opponent_root_view;
  } else {
    holder = BuildOpponent(opponent, "", "", device, search, opponent_sims);
    if (holder.agent.name.empty()) throw std::invalid_argument("opponent checkpoint not found: " + opponent);
  }
  if (opponent_rollouts) holder.agent.rollouts = RolloutsWith(opponent_sims);
  for (const AzAgent* agent : {&candidate, &std::as_const(holder.agent)}) {
    if (agent->rollouts && agent->kind != AzAgentKind::kNetwork) throw std::invalid_argument("only a network can search with rollouts, not " + agent->name);
  }
  arena.base_seeds = seeds;
  arena.concurrent_games = concurrent;
  arena.seed = seed;
  const int players = arena.game.players;
  const auto start = Clock::now();
  const auto result = RunAzArena(arena, candidate, holder.agent);
  const double rate = result.WinRate();
  const double stderr_ = std::sqrt(std::max(1e-9, rate * (1 - rate) / std::max(1, result.games)));
  std::cout << candidate_spec << " (" << sims << (rollouts ? " worlds" : " sims") << ") vs " << players - 1 << "x " << opponent << " ("
            << opponent_sims << (opponent_rollouts ? " worlds" : " sims") << "): win " << Fixed(100 * rate, 1) << "% +/- " << Fixed(196 * stderr_, 1) << "  ("
            << result.games << " games, parity " << Fixed(100.0 / players, 1) << "%)  Elo "
            << Fixed(AzEloFromWinRate(rate, players), 0) << "  VP " << Fixed(result.candidate_vp, 2) << " vs "
            << Fixed(result.opponent_vp, 2) << "  rank " << Fixed(result.candidate_rank, 2) << "  turns "
            << Fixed(result.turns, 1) << "  truncated " << result.truncated << "  (" << Fixed(SecondsSince(start), 1)
            << " s)\n";
  return 0;
}

// ---------------------------------------------------------------------------
// az-bench: self-play and learner throughput.

int RunAzBenchCommand(int argc, char** argv) {
  AzTrainConfig config;
  SyncSearch(config);
  double seconds = 20;
  int learner_steps = 50;
  bool forward_only = false;
  std::string replay_file;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "forward") forward_only = value != "0";
    else if (key == "replay") replay_file = value;
    else if (key == "seconds") seconds = std::stod(value);
    else if (key == "learner-steps") learner_steps = std::stoi(value);
    else ApplyAzTrainOverride(config, key, value);
  }
  const torch::Device device = ResolveDevice(config.device);
  const bool bf16 = config.bf16 && device.is_cuda();
  if (device.is_cuda()) at::set_num_threads(2);
  int workers = ResolveWorkers(config.workers, device);
  torch::manual_seed(1);
  AzNet net(ResolveNetwork(config));
  net->to(device);
  if (forward_only && !config.compiled_model.empty()) {
    // Whole evaluator path (upload, forward, gather, download), eager vs compiled.
    torch::NoGradGuard no_grad;
    InferenceStream stream(device);
    if (!config.init_from.empty()) net = LoadAzNet(config.init_from, device);
    auto shared_net = std::make_shared<AzNet>(CloneAzNet(net, device));
    {
      // Agreement on real positions, with weights loaded into the package at runtime.
      AzEvalBatch reference, compiled_batch;
      GameState state;
      std::vector<int> legal;
      FastRng rng(11);
      while (reference.Size() < 256) {
        if (state.IsTerminal()) state = GameState(GameConfig{.seed = rng.NextU64()});
        if (state.IsChanceNode()) {
          state.ApplyRandomChance();
          continue;
        }
        state.LegalActions(legal);
        if (legal.size() > 1) reference.Add(state, legal);
        state.ApplyAction(legal[rng.USize(legal.size())]);
      }
      compiled_batch = reference;
      AzTorchEvaluator eager(device, false), fast(device, true);
      eager.SetNetwork(shared_net);
      fast.SetNetwork(shared_net);
      fast.UseCompiled(config.compiled_model);
      eager.Evaluate(reference);
      fast.Evaluate(compiled_batch);
      double value_error = 0, vp_error = 0, agree = 0;
      for (int d = 0; d < reference.Size(); ++d) {
        for (int s2 = 0; s2 < kAzSeats; ++s2) {
          const auto i = static_cast<std::size_t>(d * kAzSeats + s2);
          value_error = std::max(value_error, static_cast<double>(std::abs(reference.values[i] - compiled_batch.values[i])));
          vp_error = std::max(vp_error, 10.0 * std::abs(reference.vps[i] - compiled_batch.vps[i]));
        }
        const int offset = reference.row_offsets[static_cast<std::size_t>(d)];
        const int n = reference.counts[static_cast<std::size_t>(d)];
        const auto best = [&](const std::vector<float>& logits) {
          return std::max_element(logits.begin() + offset, logits.begin() + offset + n) - logits.begin();
        };
        agree += best(reference.logits) == best(compiled_batch.logits) ? 1 : 0;
      }
      std::cout << "compiled vs eager fp32 on 256 positions: top move agrees " << Fixed(100 * agree / 256, 1)
                << "%, max win-prob error " << Fixed(value_error, 4) << ", max VP error " << Fixed(vp_error, 3) << "\n";
    }
    for (int compiled = 0; compiled < 2; ++compiled) {
      AzTorchEvaluator evaluator(device, bf16);
      evaluator.SetNetwork(shared_net);
      if (compiled) evaluator.UseCompiled(config.compiled_model);
      for (const int b : {64, 128, 256, 512, 1024}) {
        AzEvalBatch batch;
        GameState state;
        std::vector<int> legal;
        FastRng rng(3);
        while (batch.Size() < b) {
          if (state.IsTerminal()) state = GameState(GameConfig{.seed = rng.NextU64()});
          if (state.IsChanceNode()) {
            state.ApplyRandomChance();
            continue;
          }
          state.LegalActions(legal);
          if (legal.size() > 1) batch.Add(state, legal);
          state.ApplyAction(HeuristicAction(state, legal));
        }
        for (int i = 0; i < 5; ++i) evaluator.Evaluate(batch);
        const auto t0 = Clock::now();
        const int reps = 30;
        for (int i = 0; i < reps; ++i) evaluator.Evaluate(batch);
        const double dt = SecondsSince(t0);
        std::cout << (compiled ? "compiled" : "eager   ") << " batch " << b << ": " << Fixed(1000 * dt / reps, 2)
                  << " ms, " << Compact(b * reps / dt) << " evals/s\n";
      }
    }
    return 0;
  }
  if (forward_only) {
    torch::NoGradGuard no_grad;
    net->eval();
    for (const int b : {128, 256, 512, 1024, 2048}) {
      auto obs = torch::rand({b, kAzObservationSize}, torch::TensorOptions().device(device));
      for (int i = 0; i < 3; ++i) {
        ScopedAutocast autocast(device, bf16 ? std::optional<at::ScalarType>(at::kBFloat16) : std::nullopt);
        net->Forward(obs, false);
      }
      if (device.is_cuda()) torch::cuda::synchronize();
      const auto t0 = Clock::now();
      const int reps = 20;
      for (int i = 0; i < reps; ++i) {
        ScopedAutocast autocast(device, bf16 ? std::optional<at::ScalarType>(at::kBFloat16) : std::nullopt);
        auto out = net->Forward(obs, false);
        out.logits.sum().item<float>();
      }
      const double dt = SecondsSince(t0);
      std::cout << "forward batch " << b << ": " << Fixed(1000 * dt / reps, 2) << " ms, " << Compact(b * reps / dt) << " evals/s\n";
    }
    return 0;
  }
  std::cout << "network " << net->Config().Name() << " " << Compact(static_cast<double>(AzParameterCount(net)))
            << " params, " << workers << " workers x " << config.games_per_worker << " games, " << seconds << " s\n";
  Shared shared(2000000);
  if (!replay_file.empty()) {
    auto loaded = LoadAzSamples(replay_file);
    shared.replay.Add(loaded);
    seconds = 0;
    workers = 0;
  }
  shared.publisher.Publish(std::make_shared<AzNet>(CloneAzNet(net, device)));
  std::vector<std::thread> threads;
  for (int worker = 0; worker < workers; ++worker) {
    threads.emplace_back(SelfPlayWorker, worker, std::cref(config.selfplay), config.games_per_worker, 99, device, bf16,
                         std::cref(config.compiled_model), nullptr, std::ref(shared));
  }
  const auto start = Clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<long>(seconds * 1000)));
  shared.stop = true;
  for (auto& thread : threads) thread.join();
  const double elapsed = std::max(1e-9, SecondsSince(start));
  if (!shared.error.empty()) throw std::runtime_error(shared.error);
  const auto& t = shared.totals;
  std::cout << "self-play: " << Compact(t.v[kNnEvals] / elapsed) << " evals/s, mean batch "
            << Fixed(t.v[kNnEvals] / std::max(1.0, t.v[kNnBatches]), 1) << ", NN share "
            << Fixed(100 * t.v[kNnSeconds] / std::max(1e-9, t.v[kNnSeconds] + t.v[kCpuSeconds]), 0) << "%, "
            << Compact(shared.samples_generated.load() / elapsed) << " positions/s, " << shared.games.load()
            << " games finished\n";
  if (shared.replay.Size() >= static_cast<std::size_t>(config.batch_size) && learner_steps > 0) {
    net->train();
    auto optimizer = MakeOptimizer(net, config);
    HostBatch host;
    FastRng rng(5);
    StepMetrics metrics;
    for (int step = 0; step < 5; ++step) {
      shared.replay.Fill(config.batch_size, rng, host);
      TrainStep(net, *optimizer, host, device, bf16, config, 1e-4);
    }
    if (device.is_cuda()) torch::cuda::synchronize();
    const auto learner_start = Clock::now();
    for (int step = 0; step < learner_steps; ++step) {
      shared.replay.Fill(config.batch_size, rng, host);
      metrics.Add(TrainStep(net, *optimizer, host, device, bf16, config, 1e-4));
    }
    if (device.is_cuda()) torch::cuda::synchronize();
    const double learner_seconds = SecondsSince(learner_start);
    std::cout << "learner: " << Fixed(learner_steps / learner_seconds, 1) << " steps/s at batch " << config.batch_size
              << " (" << Compact(learner_steps * config.batch_size / learner_seconds) << " samples/s), policy loss "
              << Fixed(metrics.Mean().policy, 3) << "\n";
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Play and watch.

namespace {

// How a network thinks in play, watch and bridge. Training has its own
// settings (AzTrainConfig) and takes nothing from here.
struct PlayOptions {
  std::string search = "auto";  // rollouts, tree, or whichever suits the game
  int sims = -1;                // worlds per move (rollouts) or simulations (tree); 0 = the network alone, -1 = the default
  int tree_sims = 64;           // the default for the tree search
  double seconds = 10.0;        // rollouts: no new worlds after this long on a move
  AzSearchConfig tree{.simulations = 64, .max_considered = 16, .gumbel_noise = false, .score_weight = 0.0F, .puct = true, .c_puct = 1.5F};

  bool Set(const std::string& key, const std::string& value) {
    if (key == "search") {
      if (value != "auto" && value != "rollouts" && value != "tree") throw std::invalid_argument("--search must be auto, rollouts or tree");
      search = value;
    } else if (key == "sims") {
      sims = std::max(0, std::stoi(value));
    } else if (key == "seconds") {
      seconds = std::stod(value);
    } else {
      return false;
    }
    return true;
  }
  void Check(const GameState& game) const {
    if (search == "rollouts" && !RolloutSearch::Supports(game)) {
      throw std::invalid_argument("--search rollouts plays games of two without trades: add --duel");
    }
  }
};

class SingleAgent {
 public:
  SingleAgent(const std::string& spec, const PlayOptions& options, const torch::Device& device) : spec_(spec), options_(options) {
    if (spec != "heuristic" && spec != "random") {
      const std::string path = spec.rfind("az:", 0) == 0 ? spec.substr(3) : spec;
      evaluator_ = std::make_unique<AzTorchEvaluator>(device, false);
      evaluator_->SetNetwork(std::make_shared<AzNet>(LoadAzNet(path, device)));
    }
  }
  int Choose(const GameState& state, FastRng& rng, std::string* note = nullptr) {
    const auto legal = state.LegalActions();
    if (legal.size() == 1) return legal.front();
    if (spec_ == "heuristic") return HeuristicAction(state, legal);
    if (spec_ == "random") return legal[rng.USize(legal.size())];
    torch::NoGradGuard no_grad;
    const bool rollouts = options_.search == "rollouts" || (options_.search == "auto" && RolloutSearch::Supports(state));
    const int sims = options_.sims >= 0 ? options_.sims : rollouts ? RolloutConfig{}.samples : options_.tree_sims;
    if (rollouts) {
      RolloutSearch search;
      search.Begin(state, RolloutsWith(sims), rng.NextU64());
      const auto start = Clock::now();
      Run(search, [&] {
        if (SecondsSince(start) > options_.seconds) search.Hurry();
      });
      if (note) *note = Note(search.RootNetworkValue(), sims > 0 ? std::optional(search.SelectedValue()) : std::nullopt);
      return search.SelectedAction();
    }
    AzSearch search;
    AzSearchConfig config = options_.tree;
    config.simulations = sims;
    if (sims == 0) config.max_considered = 1;
    search.Begin(state, config, rng.NextU64());
    Run(search, [] {});
    if (note) {
      *note = Note(search.RootNetworkValue(),
                   sims > 0 ? std::optional(search.RootSelectedValues()[static_cast<std::size_t>(search.RootPlayer())]) : std::nullopt);
    }
    return search.SelectedAction();
  }

 private:
  template <typename Search, typename Between>
  void Run(Search& search, const Between& between) {
    AzEvalBatch batch;
    int request = -1;
    while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
      evaluator_->Evaluate(batch);
      search.Deliver(batch, request);
      batch.Clear();
      between();
    }
  }
  static std::string Note(float network, std::optional<float> searched) {
    std::string out = "win% " + Fixed(100 * network, 0);
    if (searched) out += " -> " + Fixed(100 * *searched, 0);
    return out;
  }

  std::string spec_;
  PlayOptions options_;
  std::unique_ptr<AzTorchEvaluator> evaluator_;
};

}  // namespace

int RunWatchCommand(int argc, char** argv) {
  std::vector<std::string> specs;
  PlayOptions options;
  options.tree_sims = 0;
  GameConfig config;
  bool verbose = false;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "agent") specs.push_back(value);
    else if (options.Set(key, value)) continue;
    else if (key == "seed") config.seed = std::stoull(value);
    else if (SetRuleOption(config, key, value)) continue;
    else if (key == "verbose") verbose = value != "0";
    else throw std::invalid_argument("unknown watch option --" + key);
  }
  if (specs.empty()) specs.push_back("heuristic");
  const torch::Device device = ResolveDevice("auto");
  std::vector<std::unique_ptr<SingleAgent>> agents;
  for (int p = 0; p < config.players; ++p) {
    agents.push_back(std::make_unique<SingleAgent>(specs[static_cast<std::size_t>(p) % specs.size()], options, device));
  }
  GameState state(config);
  options.Check(state);
  FastRng rng(config.seed * 7 + 1);
  std::cout << state.ToString();
  while (!state.IsTerminal()) {
    if (state.IsChanceNode()) {
      state.ApplyRandomChance();
      if (verbose) std::cout << "  rolled " << state.LastRoll() << "\n";
      continue;
    }
    const int player = state.CurrentPlayer();
    std::string note;
    const int action = agents[static_cast<std::size_t>(player)]->Choose(state, rng, &note);
    if (verbose || (action != kActRoll && action != kActEndTurn)) {
      std::cout << "turn " << state.Turn() << " P" << player << ": " << state.ActionToString(action)
                << (note.empty() ? "" : "  [" + note + "]") << "\n";
    }
    state.ApplyAction(action);
  }
  std::cout << state.ToString() << "winner: P" << state.Winner() << " after " << state.Turn() << " turns\n";
  return 0;
}

// Answers one snapshot per stdin line with the move to play, as engine actions.
// Catanatron folds some of our steps into one action (Year of Plenty with its
// two picks, Monopoly with its resource, a robber move with its victim), so
// those steps are decided here and returned together.
int RunBridgeCommand(int argc, char** argv) {
  std::string agent_spec;
  PlayOptions play;
  std::string device_name = "auto";
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") agent_spec = "az:" + value;
    else if (key == "agent") agent_spec = value;
    else if (play.Set(key, value)) continue;
    else if (key == "device") device_name = value;
    else if (key == "puct") play.tree.puct = std::stoi(value) != 0;
    else if (key == "c-puct") play.tree.c_puct = std::stof(value);
    else if (key == "score-weight") play.tree.score_weight = std::stof(value);
    else throw std::invalid_argument("unknown bridge option --" + key);
  }
  if (agent_spec.empty()) throw std::invalid_argument("bridge needs --checkpoint or --agent");
  const torch::Device device = ResolveDevice(device_name);
  // Bridges usually run several at a time on the CPU: one thread each.
  if (!device.is_cuda()) at::set_num_threads(1);
  SingleAgent agent(agent_spec, play, device);
  std::string line;
  std::uint64_t counter = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    JsonValue::Object reply;
    try {
      const auto parsed = ParseJson(line);
      if (!parsed) throw std::invalid_argument("request is not JSON");
      const auto& request = JsonObjectAt(*parsed, "request");
      const int observer = static_cast<int>(JsonNumber(request, "observer", 0));
      const auto it = request.find("snapshot");
      if (it == request.end()) throw std::invalid_argument("request lacks snapshot");
      GameState state = GameState::FromSnapshot(it->second, observer);
      if (state.CurrentPlayer() != observer) throw std::invalid_argument("observer is not the player to act");
      FastRng rng(MixSeed(static_cast<std::uint64_t>(JsonNumber(request, "seed", 0)) ^ ++counter));
      JsonValue::Array legal_json, actions;
      for (const int a : state.LegalActions()) legal_json.emplace_back(a);
      std::string note;
      for (int guard = 0; guard < 8 && !state.IsTerminal() && !state.IsChanceNode(); ++guard) {
        const int action = agent.Choose(state, rng, actions.empty() ? &note : nullptr);
        actions.emplace_back(action);
        state.ApplyAction(action);
        const Phase phase = state.CurrentPhase();
        const bool folds = (phase == Phase::kYearOfPlenty && (action == kActPlayYearOfPlenty || (action >= kActChoose && action < kActTrade))) ||
                           (phase == Phase::kMonopoly && action == kActPlayMonopoly) ||
                           (phase == Phase::kSteal && action >= kActRobber && action < kActSteal);
        if (!folds || state.CurrentPlayer() != observer) break;
      }
      reply["actions"] = actions;
      reply["legal"] = legal_json;
      reply["note"] = note;
    } catch (const std::exception& error) {
      reply["error"] = std::string(error.what());
    }
    std::cout << JsonValue(reply).Dump() << std::endl;
  }
  return 0;
}

// Writes real positions and the network's fp32 outputs on them, so other
// implementations of the network (tools/az_model.py, compiled models) can be
// checked against this one: <out>.obs.f32 [N, obs] and <out>.ref.f32
// [N, actions + 2 * seats] (dense logits, value logits, VP).
int RunDumpCommand(int argc, char** argv) {
  std::string checkpoint, out = "dump";
  int count = 512;
  std::string device_name = "cpu";
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") checkpoint = value;
    else if (key == "out") out = value;
    else if (key == "count") count = std::stoi(value);
    else if (key == "device") device_name = value;
    else throw std::invalid_argument("unknown az-dump option --" + key);
  }
  const torch::Device device = ResolveDevice(device_name);
  torch::NoGradGuard no_grad;
  AzNet net = LoadAzNet(checkpoint, device);
  std::vector<float> observations;
  FastRng rng(17);
  std::vector<int> legal;
  for (std::uint64_t seed = 1; static_cast<int>(observations.size() / kAzObservationSize) < count; ++seed) {
    GameConfig config;
    config.seed = seed;
    GameState state(config);
    while (!state.IsTerminal() && static_cast<int>(observations.size() / kAzObservationSize) < count) {
      if (state.IsChanceNode()) {
        state.ApplyRandomChance();
        continue;
      }
      state.LegalActions(legal);
      if (legal.size() > 1 && rng.Uniform01() < 0.1) {
        const std::size_t offset = observations.size();
        observations.resize(offset + kAzObservationSize);
        state.EncodeObservation(state.CurrentPlayer(), observations.data() + offset);
      }
      state.ApplyAction(rng.Uniform01() < 0.2 ? legal[rng.USize(legal.size())] : HeuristicAction(state, legal));
    }
  }
  const auto obs = torch::from_blob(observations.data(), {count, kAzObservationSize}, torch::kFloat).to(device);
  const auto output = net->Forward(obs, false);
  const auto ref = torch::cat({output.logits, output.value_logits, output.vp, output.roll}, 1).to(torch::kCPU).contiguous();
  std::ofstream(out + ".obs.f32", std::ios::binary)
      .write(reinterpret_cast<const char*>(observations.data()), static_cast<std::streamsize>(observations.size() * 4));
  std::ofstream(out + ".ref.f32", std::ios::binary)
      .write(reinterpret_cast<const char*>(ref.data_ptr<float>()), static_cast<std::streamsize>(ref.numel() * 4));
  std::cout << "wrote " << count << " positions to " << out << ".obs.f32 and " << out << ".ref.f32\n";
  return 0;
}

// Writes a freshly initialized network (for exporting a compiled model before a
// run has a checkpoint). Takes the trainer's network options.
int RunInitCommand(int argc, char** argv) {
  AzTrainConfig config;
  std::string out = "initial.pt";
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "out") out = value;
    else ApplyAzTrainOverride(config, key, value);
  }
  torch::manual_seed(config.seed);
  AzNet net(ResolveNetwork(config));
  TrainerState state;
  SaveAzNet(out, net, NetworkMetadata(config, state, AzParameterCount(net)));
  std::cout << "wrote " << out << " (" << net->Config().Name() << ")\n";
  return 0;
}

// Shows what the search does at positions where building is possible: per
// root action the prior, visits, searched value and improved-policy target.
int RunExplainCommand(int argc, char** argv) {
  std::string checkpoint;
  int sims = 32, positions = 3;
  std::uint64_t seed = 1;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") checkpoint = value;
    else if (key == "sims") sims = std::stoi(value);
    else if (key == "positions") positions = std::stoi(value);
    else if (key == "seed") seed = std::stoull(value);
    else throw std::invalid_argument("unknown az-explain option --" + key);
  }
  const torch::Device device = ResolveDevice("auto");
  torch::NoGradGuard no_grad;
  AzTorchEvaluator evaluator(device, false);
  evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));
  GameConfig config;
  config.seed = seed;
  GameState state(config);
  FastRng rng(seed);
  std::vector<int> legal;
  int shown = 0;
  while (!state.IsTerminal() && shown < positions) {
    if (state.IsChanceNode()) {
      state.ApplyRandomChance();
      continue;
    }
    state.LegalActions(legal);
    const bool can_build = std::any_of(legal.begin(), legal.end(), [](int a) { return a < kActRobber && a >= kActSettlement; }) &&
                           state.CurrentPhase() == Phase::kMain;
    const bool settle_or_city = std::any_of(legal.begin(), legal.end(), [](int a) { return a < kActRoad; });
    if (can_build && settle_or_city) {
      ++shown;
      AzSearch search;
      AzSearchConfig sc{.simulations = sims, .max_considered = 16, .gumbel_noise = true, .score_weight = 0.5F};
      search.Begin(state, sc, rng.NextU64());
      AzEvalBatch batch;
      int request = -1;
      while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
        evaluator.Evaluate(batch);
        search.Deliver(batch, request);
        batch.Clear();
      }
      const int me = state.CurrentPlayer();
      std::cout << "\n== turn " << state.Turn() << " P" << me << " vp " << state.VictoryPoints(me) << ", network win "
                << Fixed(100 * search.RootNetworkValue(), 1) << "%, predicted VP "
                << Fixed(10 * search.RootNetworkVps()[static_cast<std::size_t>(me)], 1) << ", selected "
                << state.ActionToString(search.SelectedAction()) << "\n";
      const auto& actions = search.RootActions();
      std::vector<std::size_t> order(actions.size());
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](auto a, auto b) { return search.PriorPolicy()[a] > search.PriorPolicy()[b]; });
      for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), 14); ++k) {
        const auto i = order[k];
        std::cout << "  " << std::setw(28) << std::left << state.ActionToString(actions[i]) << std::right << " prior "
                  << Fixed(100 * search.PriorPolicy()[i], 1) << "%  visits " << std::setw(2) << search.RootVisits()[i]
                  << "  target " << Fixed(100 * search.ImprovedPolicy()[i], 1) << "%\n";
      }
    }
    state.ApplyAction(HeuristicAction(state, legal));
  }
  return 0;
}

// Studies one position, given as a snapshot (src/snapshot.cpp) from the
// observer's seat: for each legal action the network's prior and its value of
// the position after it, then `searches` searches that consider every action,
// then `playouts` games to the end after each action, every seat played by the
// network without search (its top move). Playout k starts from the same sampled
// world and dice seed whichever action came first, so the comparison between
// actions is paired.
int RunPositionCommand(int argc, char** argv) {
  std::string checkpoint, snapshot_path;
  int observer = 0, sims = 800, searches = 4, playouts = 2000, max_turns = 400;
  std::uint64_t seed = 1;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") checkpoint = value;
    else if (key == "snapshot") snapshot_path = value;
    else if (key == "observer") observer = std::stoi(value);
    else if (key == "sims") sims = std::stoi(value);
    else if (key == "searches") searches = std::stoi(value);
    else if (key == "playouts") playouts = std::stoi(value);
    else if (key == "max-turns") max_turns = std::stoi(value);
    else if (key == "seed") seed = std::stoull(value);
    else throw std::invalid_argument("unknown az-position option --" + key);
  }
  if (checkpoint.empty() || snapshot_path.empty()) throw std::invalid_argument("az-position needs --checkpoint and --snapshot");
  const torch::Device device = ResolveDevice("auto");
  torch::NoGradGuard no_grad;
  AzTorchEvaluator evaluator(device, false);
  evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));
  const auto parsed = ParseJson(ReadTextFile(snapshot_path));
  if (!parsed) throw std::invalid_argument("snapshot is not JSON");
  const auto& request = JsonObjectAt(*parsed, "position");
  const auto it = request.find("snapshot");
  const GameState root = GameState::FromSnapshot(it == request.end() ? *parsed : it->second, observer);
  if (root.CurrentPlayer() != observer) throw std::invalid_argument("the observer is not the player to act");
  const int n = root.NumPlayers();
  const std::vector<int> legal = root.LegalActions();
  auto mine = [&](const GameState& s, const float* seats) { return seats[(observer - s.CurrentPlayer() + n) % n]; };

  // 1. The network alone.
  AzEvalBatch batch;
  batch.Add(root, legal);
  evaluator.Evaluate(batch);
  std::vector<float> prior(batch.logits.begin(), batch.logits.end());
  AzSoftmaxInPlace(prior);
  std::cout << "P" << observer << " to act, " << legal.size() << " legal actions; network win " << Fixed(100 * batch.values[0], 1)
            << "%, predicted VP " << Fixed(10 * batch.vps[0], 1) << "\n";
  std::vector<float> after(legal.size(), -1.0F);
  for (std::size_t i = 0; i < legal.size(); ++i) {
    GameState child = root;
    child.ApplyAction(legal[i]);
    AzAdvanceForced(child);
    if (child.IsTerminal()) continue;
    // A dice roll next: average over the eleven sums.
    std::vector<std::pair<GameState, double>> outcomes;
    if (child.IsChanceNode()) {
      for (int sum = 2; sum <= 12; ++sum) {
        GameState rolled = child;
        rolled.ApplyChance(sum);
        AzAdvanceForced(rolled);
        outcomes.emplace_back(std::move(rolled), (6 - std::abs(sum - 7)) / 36.0);
      }
    } else {
      outcomes.emplace_back(child, 1.0);
    }
    double value = 0.0;
    for (auto& [s, weight] : outcomes) {
      if (s.IsTerminal() || s.IsChanceNode()) continue;
      AzEvalBatch b;
      b.Add(s, s.LegalActions());
      evaluator.Evaluate(b);
      value += weight * mine(s, b.values.data());
    }
    after[i] = static_cast<float>(value);
  }

  // 2. Searches over every action.
  std::vector<double> visits(legal.size(), 0.0), improved(legal.size(), 0.0);
  FastRng rng(MixSeed(seed));
  for (int k = 0; k < searches; ++k) {
    AzSearch search;
    AzSearchConfig sc{.simulations = sims, .max_considered = static_cast<int>(legal.size()), .gumbel_noise = false, .score_weight = 0.5F};
    search.Begin(root, sc, rng.NextU64());
    AzEvalBatch b;
    int req = -1;
    while (search.Step(b, req) == AzSearch::Status::kNeedsEvaluation) {
      evaluator.Evaluate(b);
      search.Deliver(b, req);
      b.Clear();
    }
    for (std::size_t i = 0; i < legal.size(); ++i) {
      const auto pos = std::find(search.RootActions().begin(), search.RootActions().end(), legal[i]) - search.RootActions().begin();
      if (pos >= static_cast<long>(search.RootActions().size())) continue;
      visits[i] += search.RootVisits()[static_cast<std::size_t>(pos)] / static_cast<double>(searches);
      improved[i] += search.ImprovedPolicy()[static_cast<std::size_t>(pos)] / static_cast<double>(searches);
    }
  }

  // 3. Paired playouts.
  std::vector<double> wins(legal.size(), 0.0), vp(legal.size(), 0.0);
  std::vector<int> truncated(legal.size(), 0);
  std::vector<std::vector<double>> outcome(legal.size(), std::vector<double>(static_cast<std::size_t>(playouts), 0.0));
  for (std::size_t i = 0; i < legal.size() && playouts > 0; ++i) {
    std::vector<GameState> games;
    games.reserve(static_cast<std::size_t>(playouts));
    for (int g = 0; g < playouts; ++g) {
      FastRng world_rng(MixSeed(seed * 1000003ULL + static_cast<std::uint64_t>(g)));
      games.push_back(root.SampleBeliefState(observer, world_rng));
      games.back().ApplyAction(legal[i]);
    }
    std::vector<char> done(games.size(), 0);
    std::vector<std::vector<int>> moves(games.size());
    std::vector<int> pending;
    for (;;) {
      AzEvalBatch b;
      pending.clear();
      for (std::size_t g = 0; g < games.size(); ++g) {
        if (done[g]) continue;
        GameState& s = games[g];
        for (;;) {
          if (s.IsTerminal() || s.Turn() >= max_turns) break;
          if (s.IsChanceNode()) {
            s.ApplyRandomChance();
            continue;
          }
          s.LegalActions(moves[g]);
          if (moves[g].size() != 1) break;
          s.ApplyAction(moves[g].front());
        }
        if (s.IsTerminal() || s.Turn() >= max_turns) {
          done[g] = 1;
          const int w = s.Winner();
          const double result = w == observer ? 1.0 : (w < 0 ? 1.0 / n : 0.0);
          outcome[i][g] = result;
          wins[i] += result;
          vp[i] += s.VictoryPoints(observer);
          truncated[i] += w < 0;
          continue;
        }
        b.Add(s, moves[g]);
        pending.push_back(static_cast<int>(g));
      }
      if (pending.empty()) break;
      evaluator.Evaluate(b);
      for (std::size_t k = 0; k < pending.size(); ++k) {
        const int offset = b.row_offsets[k], count = b.counts[k];
        const auto best = std::max_element(b.logits.begin() + offset, b.logits.begin() + offset + count) - (b.logits.begin() + offset);
        games[static_cast<std::size_t>(pending[k])].ApplyAction(moves[static_cast<std::size_t>(pending[k])][static_cast<std::size_t>(best)]);
      }
    }
  }

  std::vector<std::size_t> order(legal.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](auto a, auto b) { return prior[a] > prior[b]; });
  const std::size_t top = order.front();
  std::cout << "  " << std::setw(26) << std::left << "action" << std::right << "  prior  value-after  visits  target";
  if (playouts > 0) std::cout << "   playout win (vs top prior)   VP   cut";
  std::cout << "\n";
  for (const auto i : order) {
    std::cout << "  " << std::setw(26) << std::left << root.ActionToString(legal[i]) << std::right << std::setw(6) << Fixed(100 * prior[i], 1)
              << "%" << std::setw(11) << (after[i] < 0 ? std::string("-") : Fixed(100 * after[i], 1) + "%") << std::setw(8)
              << Fixed(visits[i], 0) << std::setw(7) << Fixed(100 * improved[i], 1) << "%";
    if (playouts > 0) {
      double mean = 0.0, sq = 0.0;
      for (int g = 0; g < playouts; ++g) {
        const double d = outcome[i][static_cast<std::size_t>(g)] - outcome[top][static_cast<std::size_t>(g)];
        mean += d;
        sq += d * d;
      }
      mean /= playouts;
      const double se = std::sqrt(std::max(0.0, sq / playouts - mean * mean) / playouts);
      std::cout << std::setw(8) << Fixed(100 * wins[i] / playouts, 1) << "%  (" << (mean >= 0 ? "+" : "") << Fixed(100 * mean, 1) << " +- "
                << Fixed(100 * se, 1) << ")" << std::setw(9) << Fixed(vp[i] / playouts, 2) << std::setw(6) << truncated[i];
    }
    std::cout << "\n";
  }
  return 0;
}

// How much a search setting's training target improves on the network's policy.
//
// Positions come from games the network plays by sampling its policy (as
// self-play does), at decisions with at least four legal actions. For each, a
// reference search without noise considers every action for at least
// `ref-visits` paired visits, which gives a reference utility per action. Each
// `--config sims,considered,c-scale,q-prior-visits` then searches the position
// `repeats` times as self-play would (Gumbel noise, paired rounds) and is
// scored by the reference:
//   gain     sum_a (target(a) - prior(a)) * Qref(a): what training on this
//            target adds to the policy, in points of utility (x100)
//   greedy   the most any target could add (max_a Qref - prior . Qref)
//   picked   the same for the move the search plays
//   KL       KL(target || prior); dH: entropy of the target minus the prior's
// The utility is the search's own (win probability blended with VP share), so
// the reference is the network's deeper judgement, not ground truth.
int RunTargetsCommand(int argc, char** argv) {
  std::string checkpoint, other_checkpoint;
  int positions = 300, repeats = 6, ref_visits = 64;
  bool ref_symmetry = false;  // reference searches in random board orientations
  std::uint64_t seed = 1;
  struct Setting {
    std::string name;
    AzSearchConfig search;
  };
  std::vector<Setting> settings;
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "checkpoint") checkpoint = value;
    else if (key == "other") other_checkpoint = value;
    else if (key == "positions") positions = std::stoi(value);
    else if (key == "repeats") repeats = std::stoi(value);
    else if (key == "ref-visits") ref_visits = std::stoi(value);
    else if (key == "ref-symmetry") ref_symmetry = std::stoi(value) != 0;
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "config") {
      const auto parts = Split(value, ',');
      if (parts.size() < 4) throw std::invalid_argument("--config sims,considered,c-scale,q-prior-visits");
      AzSearchConfig sc{.simulations = std::stoi(parts[0]), .max_considered = std::stoi(parts[1]), .c_scale = std::stof(parts[2]),
                        .gumbel_noise = true, .q_prior_visits = std::stof(parts[3]), .score_weight = 0.5F, .paired_rounds = true};
      if (parts.size() > 4) sc.c_visit = std::stof(parts[4]);
      if (parts.size() > 5) sc.expand_chance = std::stoi(parts[5]) != 0;
      if (parts.size() > 6) sc.random_symmetry = std::stoi(parts[6]) != 0;
      settings.push_back({value, sc});
    } else throw std::invalid_argument("unknown az-targets option --" + key);
  }
  if (checkpoint.empty()) throw std::invalid_argument("az-targets needs --checkpoint");
  if (settings.empty()) {
    settings.push_back({"64,16,0.5,0", AzSearchConfig{.simulations = 64, .max_considered = 16, .c_scale = 0.5F, .score_weight = 0.5F, .paired_rounds = true}});
    settings.push_back({"256,16,0.5,0", AzSearchConfig{.simulations = 256, .max_considered = 16, .c_scale = 0.5F, .score_weight = 0.5F, .paired_rounds = true}});
  }
  const torch::Device device = ResolveDevice("auto");
  torch::NoGradGuard no_grad;
  AzTorchEvaluator evaluator(device, false);
  evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));

  // Runs searches side by side, one network batch per step.
  AzEvaluator* active = &evaluator;
  auto run = [&](std::vector<AzSearch>& searches) {
    AzEvalBatch batch;
    std::vector<std::pair<std::size_t, int>> waiting;
    for (;;) {
      batch.Clear();
      waiting.clear();
      for (std::size_t i = 0; i < searches.size(); ++i) {
        if (searches[i].Done()) continue;
        int request = -1;
        if (searches[i].Step(batch, request) == AzSearch::Status::kNeedsEvaluation) waiting.emplace_back(i, request);
      }
      if (waiting.empty()) return;
      active->Evaluate(batch);
      for (const auto& [i, request] : waiting) searches[i].Deliver(batch, request);
    }
  };

  // 1. Positions: games played by sampling the policy, several at a time.
  struct Position {
    GameState state;
    int group = 0;  // 0 setup settlement, 1 robber hex, 2 everything else
  };
  std::vector<Position> chosen;
  FastRng rng(MixSeed(seed));
  {
    const int games = 96;
    std::vector<GameState> states;
    for (int g = 0; g < games; ++g) {
      GameConfig config;
      config.seed = MixSeed(seed * 7919ULL + static_cast<std::uint64_t>(g));
      states.emplace_back(config);
    }
    std::vector<int> legal;
    const AzSearchConfig sample{.simulations = 0, .max_considered = 1, .gumbel_noise = true};
    while (static_cast<int>(chosen.size()) < positions) {
      std::vector<AzSearch> searches(states.size());
      for (std::size_t g = 0; g < states.size(); ++g) {
        GameState& s = states[g];
        for (;;) {
          if (s.IsTerminal()) {
            GameConfig config;
            config.seed = rng.NextU64() >> 11;
            s = GameState(config);
          }
          if (s.IsChanceNode()) {
            s.ApplyRandomChance();
            continue;
          }
          s.LegalActions(legal);
          if (legal.size() > 1) break;
          s.ApplyAction(legal.front());
        }
        const Phase phase = s.CurrentPhase();
        const bool trade = phase == Phase::kTradeResponse || phase == Phase::kTradeChoose || phase == Phase::kTradeOffer;
        if (legal.size() >= 4 && static_cast<int>(chosen.size()) < positions) {
          const double share = phase == Phase::kSetupSettlement ? 0.08 : phase == Phase::kMoveRobber ? 0.05 : trade ? 0.002 : 0.012;
          if (rng.Uniform01() < share) {
            chosen.push_back({s, phase == Phase::kSetupSettlement ? 0 : phase == Phase::kMoveRobber ? 1 : 2});
          }
        }
        searches[g].Begin(s, sample, rng.NextU64());
      }
      run(searches);
      for (std::size_t g = 0; g < states.size(); ++g) states[g].ApplyAction(searches[g].SelectedAction());
    }
  }

  // 2. Reference utilities.
  std::vector<std::vector<float>> reference(chosen.size());
  auto reference_search = [&](std::vector<std::vector<float>>& out, bool symmetry) {
    std::vector<AzSearch> searches(chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      const int n = static_cast<int>(chosen[i].state.LegalActions().size());
      const int phases = static_cast<int>(std::ceil(std::log2(n)));
      AzSearchConfig sc{.simulations = ref_visits * phases * n, .max_considered = n, .gumbel_noise = false,
                        .score_weight = 0.5F, .paired_rounds = true, .random_symmetry = symmetry};
      searches[i].Begin(chosen[i].state, sc, rng.NextU64());
    }
    run(searches);
    out.resize(chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i) out[i] = searches[i].RootQ();
  };
  reference_search(reference, ref_symmetry);
  // --other B.pt: do two networks agree on which moves are better? The same
  // positions get a second reference from this network (search noise alone)
  // and one from the other network. Per position: the correlation of the
  // actions' utilities, whether the best action is the same, and how much of
  // the first reference's best move the second one confirms (its value for
  // that move above the prior's average, against its own best).
  if (!other_checkpoint.empty()) {
    std::vector<std::vector<float>> again, turned, other;
    reference_search(again, ref_symmetry);
    reference_search(turned, !ref_symmetry);
    AzTorchEvaluator other_evaluator(device, false);
    other_evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(other_checkpoint, device)));
    active = &other_evaluator;
    reference_search(other, ref_symmetry);
    active = &evaluator;
    // Priors of this network, for the baseline.
    std::vector<AzSearch> priors(chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      priors[i].Begin(chosen[i].state, AzSearchConfig{.simulations = 0, .max_considered = 1, .gumbel_noise = false}, 1);
    }
    run(priors);
    auto compare = [&](const std::vector<std::vector<float>>& second, const char* label) {
      double corr[3] = {0, 0, 0}, same[3] = {0, 0, 0}, confirmed[3] = {0, 0, 0}, own[3] = {0, 0, 0};
      int count[3] = {0, 0, 0};
      for (std::size_t i = 0; i < chosen.size(); ++i) {
        const auto& a = reference[i];
        const auto& b = second[i];
        const auto& prior = priors[i].PriorPolicy();
        const std::size_t n = a.size();
        double ma = 0, mb = 0, base = 0;
        for (std::size_t k = 0; k < n; ++k) {
          ma += a[k] / n;
          mb += b[k] / n;
          base += prior[k] * b[k];
        }
        double sab = 0, saa = 0, sbb = 0;
        std::size_t best_a = 0, best_b = 0;
        for (std::size_t k = 0; k < n; ++k) {
          sab += (a[k] - ma) * (b[k] - mb);
          saa += (a[k] - ma) * (a[k] - ma);
          sbb += (b[k] - mb) * (b[k] - mb);
          if (a[k] > a[best_a]) best_a = k;
          if (b[k] > b[best_b]) best_b = k;
        }
        const int g = chosen[i].group;
        ++count[g];
        corr[g] += saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
        same[g] += best_a == best_b;
        confirmed[g] += b[best_a] - base;
        own[g] += b[best_b] - base;
      }
      std::cout << std::left << std::setw(34) << label << std::right;
      for (int g = 0; g < 3; ++g) {
        const double c = std::max(1, count[g]);
        std::cout << "  | corr " << Fixed(corr[g] / c, 2) << "  same best " << std::setw(3) << Fixed(100 * same[g] / c, 0) << "%  confirms "
                  << Fixed(100 * confirmed[g] / c, 2) << " of " << Fixed(100 * own[g] / c, 2);
      }
      std::cout << "\n";
    };
    std::cout << "agreement on which moves are better (setup settlement | robber hex | other decisions)\n";
    compare(again, "same network, new search seeds");
    compare(turned, ref_symmetry ? "same network, board as played" : "same network, random orientations");
    compare(other, ("other: " + fs::path(other_checkpoint).filename().string()).c_str());
    return 0;
  }
  const char* group_names[3] = {"setup settlement", "robber hex", "other decisions"};
  int group_count[3] = {0, 0, 0};
  double greedy[3] = {0, 0, 0};
  for (std::size_t i = 0; i < chosen.size(); ++i) ++group_count[chosen[i].group];
  std::cout << chosen.size() << " positions (" << group_count[0] << " setup settlements, " << group_count[1] << " robber hexes, "
            << group_count[2] << " others), reference with at least " << ref_visits << " paired visits per action\n"
            << "points of utility x100; gain = what the target adds to the policy, greedy = the most possible, picked = the move played\n";

  // 3. Each setting.
  std::cout << std::left << std::setw(22) << "sims,cons,c,qprior" << std::right;
  for (const char* name : group_names) std::cout << "  | " << std::setw(16) << name << ": gain greedy picked   KL    dH evals";
  std::cout << "\n";
  for (const auto& setting : settings) {
    double gain[3] = {0, 0, 0}, picked[3] = {0, 0, 0}, kl[3] = {0, 0, 0}, dh[3] = {0, 0, 0}, evals[3] = {0, 0, 0};
    for (int g = 0; g < 3; ++g) greedy[g] = 0;
    for (int r = 0; r < repeats; ++r) {
      std::vector<AzSearch> searches(chosen.size());
      for (std::size_t i = 0; i < chosen.size(); ++i) searches[i].Begin(chosen[i].state, setting.search, rng.NextU64());
      run(searches);
      for (std::size_t i = 0; i < chosen.size(); ++i) {
        const auto& target = searches[i].ImprovedPolicy();
        const auto& prior = searches[i].PriorPolicy();
        const auto& q = reference[i];
        const int group = chosen[i].group;
        double base = 0, improved = 0, best = -1e9, k = 0, h = 0;
        for (std::size_t a = 0; a < q.size(); ++a) {
          base += prior[a] * q[a];
          improved += target[a] * q[a];
          best = std::max(best, static_cast<double>(q[a]));
          const double p = std::max(1e-12, static_cast<double>(target[a])), p0 = std::max(1e-12, static_cast<double>(prior[a]));
          k += p * std::log(p / p0);
          h += -p * std::log(p) + p0 * std::log(p0);
        }
        const auto& actions = searches[i].RootActions();
        const auto at = std::find(actions.begin(), actions.end(), searches[i].SelectedAction()) - actions.begin();
        evals[group] += searches[i].Stats().evaluations;
        gain[group] += improved - base;
        greedy[group] += best - base;
        picked[group] += q[static_cast<std::size_t>(at)] - base;
        kl[group] += k;
        dh[group] += h;
      }
    }
    std::cout << std::left << std::setw(22) << setting.name << std::right;
    for (int g = 0; g < 3; ++g) {
      const double n = std::max(1, group_count[g] * repeats);
      std::cout << "  | " << std::setw(16) << "" << " " << std::setw(5) << Fixed(100 * gain[g] / n, 2) << " " << std::setw(6)
                << Fixed(100 * greedy[g] / n, 2) << " " << std::setw(6) << Fixed(100 * picked[g] / n, 2) << " " << std::setw(5)
                << Fixed(kl[g] / n, 3) << " " << std::setw(5) << Fixed(dh[g] / n, 2) << " " << std::setw(5) << Fixed(evals[g] / n, 0);
    }
    std::cout << std::endl;
  }
  return 0;
}

int RunPlayCommand(int argc, char** argv) {
  std::string opponent = "heuristic";
  PlayOptions options;
  int seat = 0;
  GameConfig config;
  config.seed = static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  for (const auto& [key, value] : ParseOptions(argc, argv, 2)) {
    if (key == "opponent") opponent = value;
    else if (options.Set(key, value)) continue;
    else if (SetRuleOption(config, key, value)) continue;
    else if (key == "seat") seat = std::stoi(value);
    else if (key == "seed") config.seed = std::stoull(value);
    else throw std::invalid_argument("unknown play option --" + key);
  }
  if (seat < 0 || seat >= config.players) throw std::invalid_argument("--seat must be between 0 and " + std::to_string(config.players - 1));
  const torch::Device device = ResolveDevice("auto");
  SingleAgent bot(opponent, options, device);
  GameState state(config);
  options.Check(state);
  FastRng rng(config.seed);
  const bool color = isatty(STDOUT_FILENO) != 0;
  int shown_turn = -1;
  std::cout << "You are P" << seat << " (first to " << config.victory_target << " VP). Enter the number of an action, b for the board, q to quit.\n";
  while (!state.IsTerminal()) {
    if (state.IsChanceNode()) {
      state.ApplyRandomChance();
      std::cout << "  P" << state.TurnPlayer() << " rolled " << state.LastRoll() << "\n";
      continue;
    }
    const int player = state.CurrentPlayer();
    const auto legal = state.LegalActions();
    if (player != seat) {
      const int action = bot.Choose(state, rng);
      if (action != kActRoll) std::cout << "  P" << player << ": " << ActionText(state, action) << "\n";
      state.ApplyAction(action);
      continue;
    }
    if (legal.size() == 1) {
      state.ApplyAction(legal.front());
      continue;
    }
    // The whole board once a turn (every time in the setup), then only the own hand.
    if (state.Turn() == 0 || state.Turn() != shown_turn) std::cout << BoardText(state, seat, color);
    else std::cout << PlayerText(state, seat, seat, color);
    shown_turn = state.Turn();
    constexpr std::size_t kPerLine = 3;
    for (std::size_t i = 0; i < legal.size(); ++i) {
      const std::string text = "[" + std::to_string(i) + "] " + ActionText(state, legal[i]);
      const bool last = i % kPerLine == kPerLine - 1 || i + 1 == legal.size();
      std::cout << (i % kPerLine == 0 ? "  " : "") << text
                << (last ? "\n" : std::string(text.size() < 32 ? 32 - text.size() : 1, ' '));
    }
    std::string line;
    while (true) {
      std::cout << "> " << std::flush;
      if (!std::getline(std::cin, line)) return 0;
      if (line == "q") return 0;
      if (line == "b") {
        std::cout << BoardText(state, seat, color);
        continue;
      }
      try {
        const std::size_t pick = std::stoul(line);
        if (pick < legal.size()) {
          state.ApplyAction(legal[pick]);
          break;
        }
      } catch (...) {
      }
      std::cout << "enter a number between 0 and " << legal.size() - 1 << "\n";
    }
  }
  std::cout << BoardText(state, seat, color);
  if (state.Truncated()) std::cout << "turn limit reached\n";
  else std::cout << (state.Winner() == seat ? "You win!" : "P" + std::to_string(state.Winner()) + " wins.") << " (" << state.VictoryPoints(state.Winner()) << " VP)\n";
  return 0;
}

}  // namespace catan_ai
