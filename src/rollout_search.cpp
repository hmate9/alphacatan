#include "catan/rollout_search.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

#include "catan/board.hpp"
#include "catan/symmetry.hpp"

namespace catan_ai {
namespace {

int BestLegal(const std::vector<int>& legal, const float* logits) {
  return legal[static_cast<std::size_t>(std::max_element(logits, logits + legal.size()) - logits)];
}

// Of what the network is shown.
std::uint64_t ViewKey(const GameState& state, int observer, std::uint64_t kind) {
  std::array<float, kAzObservationSize> view{};
  state.EncodeObservation(observer, view.data());
  std::uint64_t key = kind + 1;
  for (const float v : view) {
    key = (key ^ std::bit_cast<std::uint32_t>(v)) * 0x9E3779B97F4A7C15ULL;
    key ^= key >> 32;
  }
  return key;
}

// The world's own draw for a turn (the same in every candidate's line).
double Uniform(std::uint64_t world, int turn, std::uint64_t salt) {
  return FastRng(MixSeed(world + 0x9E3779B9ULL * static_cast<std::uint64_t>(turn + 1) + salt * 1000003ULL)).Uniform01();
}

}  // namespace

RolloutSearch::Paired RolloutSearch::Difference(const Candidate& a, const Candidate& b) {
  const std::size_t n = std::min(a.values.size(), b.values.size());
  if (n < 2) return {};
  // Least squares of the paired difference on an intercept and the paired luck
  // (normal equations, a small ridge). The luck has mean zero by construction,
  // so the intercept is the difference without it.
  constexpr int kMost = kLuck + 1;
  std::array<int, kMost> columns{};
  int used = 1;
  const bool regress = n >= 3 * static_cast<std::size_t>(kMost);
  double sum = 0.0, squares = 0.0;
  std::array<double, kLuck> luck_squares{};
  for (std::size_t k = 0; k < n; ++k) {
    const double d = a.values[k] - b.values[k];
    sum += d;
    squares += d * d;
    for (std::size_t f = 0; regress && f < kLuck; ++f) {
      const double x = a.luck[k][f] - b.luck[k][f];
      luck_squares[f] += x * x;
    }
  }
  const auto count = static_cast<double>(n);
  const double mean = sum / count;
  const double variance = std::max(0.0, squares / count - mean * mean) * count / (count - 1.0);
  const Paired plain{mean, std::sqrt(variance / count)};
  if (!regress || variance <= 0.0) return plain;
  for (std::size_t f = 0; f < kLuck; ++f) {
    if (luck_squares[f] > 1e-6 * count) columns[static_cast<std::size_t>(used++)] = static_cast<int>(f);
  }
  if (used == 1) return plain;
  std::array<std::array<double, kMost + 1>, kMost> m{};  // X'X | X'y
  std::array<double, kMost + 1> row{};
  for (std::size_t k = 0; k < n; ++k) {
    row[0] = 1.0;
    for (int c = 1; c < used; ++c) {
      const auto f = static_cast<std::size_t>(columns[static_cast<std::size_t>(c)]);
      row[static_cast<std::size_t>(c)] = a.luck[k][f] - b.luck[k][f];
    }
    row[static_cast<std::size_t>(used)] = a.values[k] - b.values[k];
    for (int r = 0; r < used; ++r) {
      for (int c = r; c <= used; ++c) m[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] += row[static_cast<std::size_t>(r)] * row[static_cast<std::size_t>(c)];
    }
  }
  for (int r = 0; r < used; ++r) {
    for (int c = 0; c < r; ++c) m[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] = m[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)];
    if (r > 0) m[static_cast<std::size_t>(r)][static_cast<std::size_t>(r)] += 0.02 * count;
  }
  const auto normal = m;
  // Gauss-Jordan with the inverse's first diagonal entry on the side.
  std::array<double, kMost> unit{};
  unit[0] = 1.0;
  for (int c = 0; c < used; ++c) {
    const auto cu = static_cast<std::size_t>(c);
    if (std::abs(m[cu][cu]) < 1e-12) return plain;
    for (int r = 0; r < used; ++r) {
      if (r == c) continue;
      const auto ru = static_cast<std::size_t>(r);
      const double factor = m[ru][cu] / m[cu][cu];
      for (int k = c; k <= used; ++k) m[ru][static_cast<std::size_t>(k)] -= factor * m[cu][static_cast<std::size_t>(k)];
      unit[ru] -= factor * unit[cu];
    }
  }
  double explained = 0.0;
  std::array<double, kMost> beta{};
  for (int r = 0; r < used; ++r) {
    const auto ru = static_cast<std::size_t>(r);
    beta[ru] = m[ru][static_cast<std::size_t>(used)] / m[ru][ru];
  }
  // Residual sum of squares y'y - 2 b'X'y + b'X'X b.
  for (int r = 0; r < used; ++r) {
    const auto ru = static_cast<std::size_t>(r);
    explained += 2.0 * beta[ru] * normal[ru][static_cast<std::size_t>(used)];
    for (int c = 0; c < used; ++c) {
      const auto cu = static_cast<std::size_t>(c);
      explained -= beta[ru] * beta[cu] * (normal[ru][cu] - (r == c && r > 0 ? 0.02 * count : 0.0));
    }
  }
  const double residual = std::max(0.0, squares - explained) / (count - used);
  if (residual >= variance) return plain;
  return {beta[0], std::sqrt(residual * std::max(1.0 / count, unit[0] / m[0][0]))};
}

void RolloutSearch::Begin(const GameState& root, const RolloutConfig& config, std::uint64_t seed) {
  if (!Supports(root)) throw std::invalid_argument("the rollout search plays games of two without trades");
  if (root.IsTerminal() || root.IsChanceNode()) throw std::invalid_argument("rollout search root must be a decision");
  root_ = root;
  config_ = config;
  config_.round = std::max(2, config.round);
  rng_ = FastRng(MixSeed(seed));
  player_ = root.CurrentPlayer();
  root.LegalActions(legal_);
  candidates_.clear();
  lines_.clear();
  asked_.clear();
  answers_.clear();
  queued_legal_.clear();
  samples_done_ = evaluations_ = 0;
  action_ = legal_.front();
  root_value_ = selected_value_ = 0.5F;
  stage_ = Stage::kRoot;
}

RolloutSearch::Status RolloutSearch::Step(AzEvalBatch& batch, int& request) {
  if (stage_ == Stage::kIdle) throw std::logic_error("search has not begun");
  request = batch.Size();
  if (stage_ == Stage::kRoot) {
    batch.Add(root_, legal_);
    return Status::kNeedsEvaluation;
  }
  while (stage_ == Stage::kPlaying) {
    if (Ask(batch)) return Status::kNeedsEvaluation;
    const bool waiting = std::any_of(lines_.begin(), lines_.end(), [](const Line& line) { return line.leaf || !line.legal.empty(); });
    if (waiting) TakeAnswers();  // all of them known already
    else if (EndRound()) stage_ = Stage::kDone;
    else StartRound();
  }
  return Status::kDone;
}

void RolloutSearch::Deliver(const AzEvalBatch& batch, int request) {
  const auto row_logits = [&](std::size_t row) { return batch.logits.data() + batch.row_offsets[row]; };
  const auto row_value = [&](std::size_t row) { return batch.values[row * kAzSeats]; };  // the observer's
  const auto first = static_cast<std::size_t>(request);
  if (stage_ == Stage::kRoot) {
    ++evaluations_;
    root_value_ = selected_value_ = row_value(first);
    ChooseCandidates(row_logits(first));
    return;
  }
  if (queued_legal_.empty()) throw std::logic_error("no position awaits evaluation");
  for (std::size_t k = 0; k < queued_legal_.size(); ++k) {
    ++evaluations_;
    answers_.push_back({queued_legal_[k].empty() ? -1 : BestLegal(queued_legal_[k], row_logits(first + k)), row_value(first + k)});
  }
  queued_legal_.clear();
  TakeAnswers();
}

void RolloutSearch::ChooseCandidates(const float* logits) {
  action_ = BestLegal(legal_, logits);
  for (double& shift : dice_shift_) shift = rng_.Uniform01();
  samples_ = InSetup() ? config_.setup_samples : config_.samples;
  horizon_ = root_.Turn() + (InSetup() ? config_.setup_turns : config_.turns) - 1;
  std::vector<float> prior(logits, logits + legal_.size());
  AzSoftmaxInPlace(prior);
  for (std::size_t i = 0; i < legal_.size(); ++i) {
    Candidate& c = candidates_.emplace_back();
    c.action = legal_[i];
    c.prior = prior[i];
  }
  std::stable_sort(candidates_.begin(), candidates_.end(), [](const auto& a, const auto& b) { return a.prior > b.prior; });
  if (candidates_.size() > static_cast<std::size_t>(std::max(1, config_.candidates))) candidates_.resize(static_cast<std::size_t>(std::max(1, config_.candidates)));
  if (candidates_.size() < 2 || samples_ <= 0) {
    stage_ = Stage::kDone;
    return;
  }
  stage_ = Stage::kPlaying;
  StartRound();
}

bool RolloutSearch::Ask(AzEvalBatch& batch) {
  for (Line& line : lines_) {
    if (!line.leaf && line.legal.empty()) continue;
    // Each world's verdicts are asked for in a random board orientation, the
    // same for all candidates: what the network gets wrong about one averages out.
    const int symmetry = line.leaf ? static_cast<int>(MixSeed(line.seed + 77) % kNumSymmetries) : 0;
    const int observer = line.leaf ? player_ : line.state.CurrentPlayer();
    const std::uint64_t kind = line.leaf ? 1 + static_cast<std::uint64_t>(symmetry) : 0;
    const auto [at, fresh] = asked_.try_emplace(ViewKey(line.state, observer, kind), answers_.size() + queued_legal_.size());
    line.answer = at->second;
    if (!fresh) continue;
    batch.Add(line.state, line.legal, symmetry, observer);
    queued_legal_.push_back(line.legal);
  }
  return !queued_legal_.empty();
}

void RolloutSearch::TakeAnswers() {
  for (Line& line : lines_) {
    if (line.leaf) {
      line.leaf = false;
      Finish(line, answers_[line.answer].value);
    } else if (!line.legal.empty()) {
      Play(line, answers_[line.answer].action);
      Advance(line);
    }
  }
}

void RolloutSearch::StartRound() {
  lines_.clear();
  const int worlds = std::min(config_.round, samples_ - samples_done_);
  for (int k = 0; k < worlds; ++k) {
    const GameState world = root_.SampleBeliefState(player_, rng_, &HeadsUpDevBelief());
    const std::uint64_t seed = rng_.NextU64();
    for (std::size_t c = 0; c < candidates_.size(); ++c) {
      if (candidates_[c].dropped) continue;
      Line& line = lines_.emplace_back();
      line.state = world;
      line.candidate = static_cast<int>(c);
      line.sample = samples_done_ + k;
      line.seed = seed;
    }
  }
  samples_done_ += worlds;
  for (Line& line : lines_) {
    line.state.Reseed(MixSeed(line.seed));
    line.turn = root_.Turn();
    Play(line, candidates_[static_cast<std::size_t>(line.candidate)].action);
    Advance(line);
  }
}

void RolloutSearch::Advance(Line& line) {
  GameState& s = line.state;
  line.legal.clear();
  while (true) {
    if (s.IsTerminal()) {
      Finish(line, s.Returns()[static_cast<std::size_t>(player_)]);
      return;
    }
    // Each turn draws its luck from its own generator, so that lines which used
    // a different number of draws earlier still see the same luck.
    if (s.Turn() != line.turn) {
      line.turn = s.Turn();
      s.Reseed(MixSeed(line.seed ^ (0xD1CEULL * static_cast<std::uint64_t>(line.turn + 1))));
    }
    if (s.IsChanceNode()) {
      Roll(line);
      continue;
    }
    if (s.CurrentPhase() == Phase::kPreRoll && s.TurnPlayer() == player_ && s.Turn() > root_.Turn() && s.Turn() >= horizon_) {
      line.leaf = true;
      return;
    }
    s.LegalActions(line.legal);
    if (line.legal.size() > 1) return;
    const int forced = line.legal.front();
    line.legal.clear();
    Play(line, forced);
  }
}

void RolloutSearch::Play(Line& line, int action) {
  GameState& s = line.state;
  if (action < kActSteal || action >= kActRoll) {
    s.ApplyAction(action);
    return;
  }
  const PlayerState& victim = s.Player((s.TurnPlayer() + action - kActSteal + 1) % s.NumPlayers());
  int card = static_cast<int>(Uniform(line.seed, line.turn, 2) * victim.ResourceCount());
  int resource = 0;
  while (resource + 1 < kNumResources && (card -= victim.resources[static_cast<std::size_t>(resource)]) >= 0) ++resource;
  s.ApplySteal(action, resource);
}

void RolloutSearch::Roll(Line& line) {
  GameState& s = line.state;
  double u = Uniform(line.seed, line.turn, 1);
  if (line.rolls < 2) {
    // The first two rolls spread evenly over their odds across the worlds: a
    // two-dimensional low-discrepancy sequence.
    constexpr double kStep[2] = {0.7548776662466927, 0.5698402909980532};
    u = dice_shift_[static_cast<std::size_t>(line.rolls)] + kStep[line.rolls] * line.sample;
    u -= std::floor(u);
  }
  ++line.rolls;
  int total = 7;  // rounding only
  for (int sum = 2; sum <= 12; ++sum) {
    if ((u -= GameState::DiceProbability(sum)) < 0.0) {
      total = sum;
      break;
    }
  }
  // What the roll brings less what it was expected to (LuckVector).
  const auto less_expected = [&](int number) { return (number == total ? 1.0F : 0.0F) - GameState::DiceProbability(number); };
  line.luck[static_cast<std::size_t>(2 * kNumResources + (s.TurnPlayer() == player_ ? 0 : 1))] += less_expected(7);
  const Topology& board = Board();
  for (int h = 0; h < kNumHexes; ++h) {
    if (h == s.RobberHex() || s.HexTerrain(h) >= kNumResources) continue;
    const float weight = less_expected(s.HexNumber(h));
    for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) {
      const int owner = s.VertexOwner(v);
      if (owner < 0) continue;
      line.luck[static_cast<std::size_t>((owner == player_ ? 0 : kNumResources) + s.HexTerrain(h))] += s.VertexIsCity(v) ? 2.0F * weight : weight;
    }
  }
  s.ApplyChance(total);
}

void RolloutSearch::Finish(Line& line, float value) {
  auto& values = candidates_[static_cast<std::size_t>(line.candidate)].values;
  if (static_cast<int>(values.size()) <= line.sample) values.resize(static_cast<std::size_t>(line.sample) + 1, 0.0F);
  auto& luck = candidates_[static_cast<std::size_t>(line.candidate)].luck;
  luck.resize(values.size());
  luck[static_cast<std::size_t>(line.sample)] = line.luck;
  values[static_cast<std::size_t>(line.sample)] = value;
}

bool RolloutSearch::EndRound() {
  // The network's move is never dropped: everything is measured against it.
  const Candidate& base = candidates_.front();
  const Candidate* best = &base;
  double top = 0.0;
  for (const Candidate& c : candidates_) {
    if (c.dropped || &c == &base) continue;
    if (const double g = Difference(c, base).mean; g > top) {
      top = g;
      best = &c;
    }
  }
  int left = 0;
  for (Candidate& c : candidates_) {
    if (c.dropped) continue;
    if (&c != best && &c != &base) {
      const Paired d = Difference(c, *best);
      // Identical outcomes in every world: the same turn in another order.
      const bool same = d.mean == 0.0 && d.error == 0.0;
      if (same || d.mean < -config_.drop_z * d.error) c.dropped = true;
    }
    left += !c.dropped;
  }
  if (best != &base && left == 2) {
    // Only the best and the network's move remain: settled once they are far apart.
    const Paired d = Difference(*best, base);
    if (d.mean > (config_.drop_z + 1.0F) * d.error) left = 1;
  }
  if (left > 1 && samples_done_ < samples_) return false;
  Choose();
  return true;
}

void RolloutSearch::Choose() {
  const Candidate& base = candidates_.front();
  action_ = base.action;
  const double z = InSetup() ? config_.setup_accept_z : config_.accept_z;
  double most = 0.0;
  for (std::size_t k = 1; k < candidates_.size(); ++k) {
    const Candidate& c = candidates_[k];
    if (c.dropped) continue;
    const Paired d = Difference(c, base);
    const double gain = d.mean - z * d.error - config_.accept_gain;
    if (gain > most) {
      most = gain;
      action_ = c.action;
      selected_value_ = std::clamp(root_value_ + static_cast<float>(d.mean), 0.0F, 1.0F);
    }
  }
}

}  // namespace catan_ai
