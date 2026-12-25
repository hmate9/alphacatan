// Where the noise in a move's score comes from. Plays network-only self-play
// games (moves drawn from the policy) and follows the network's win chance for
// seat 0 from decision to decision; each step's change is noise in the TD
// return of every move shortly before it. Reports the squared changes by what
// happened in the step, with the luck of dice, of development card draws and of
// stolen cards subtracted (what the network says after the card drawn, minus
// its mean over the cards that could have been drawn).
//
//   catan_agent az-noise --checkpoint A.pt [rules] --games 200 [--compiled PKG]

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "catan/az_network.hpp"
#include "catan/az_search.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/az_trainer.hpp"
#include "catan/game.hpp"

namespace catan_ai {
namespace {

struct Step {
  double value[2] = {0, 0};  // seat 0's win chance: seen by the mover, by seat 0
  double luck[2] = {0, 0};   // of the step's card draw or dice
  std::string kind;
  int turn = 0;
  bool own = false;  // a decision of seat 0
  double top = 1;     // the policy's largest probability
  double spread = 0;  // 1 - sum p^2: how much there is to learn from this move
  double pull = 0;    // |e_move - p|^2, the size of its gradient per unit of advantage
  std::vector<double> ratio;  // per --other network: its probability of the move over the player's
  bool scored = false;        // the move was a choice drawn from the policy
};

struct Branch {
  double probability = 0;
  int row[2] = {-1, -1};
  double result = 0;  // when the game ends there
};

struct NoiseGame {
  GameState state;
  FastRng rng{1};
  std::vector<Step> steps;
  std::vector<int> legal;
  int row[2] = {-1, -1};
  // A card draw waiting for its branches' values.
  std::vector<Branch> branches;
  int drawn = -1;
};

double SeatZero(const std::vector<float>& rows, int row, int observer) {
  return rows[static_cast<std::size_t>(row) * kAzSeats + static_cast<std::size_t>(observer == 0 ? 0 : 1)];
}

std::string KindName(int action) {
  if (action < kActCity) return "settlement";
  if (action < kActRoad) return "city";
  if (action < kActRobber) return "road";
  if (action < kActSteal) return "robber";
  if (action < kActRoll) return "steal";
  if (action == kActEndTurn) return "endTurn";
  if (action == kActBuyDev) return "buyDev";
  if (action == kActPlayKnight) return "knight";
  if (action < kActTrade && action > kActPlayKnight) return "otherDev";
  if (action < kActDiscard && action >= kActTrade) return "bankTrade";
  return "other";
}

}  // namespace

int RunDeepenCommand(int argc, char** argv) {
  if (argc != 5) throw std::invalid_argument("usage: catan_agent az-deepen IN.pt LAYERS OUT.pt");
  JsonValue metadata;
  AzNet small = LoadAzNet(argv[2], torch::kCPU, &metadata);
  AzNet deep = DeepenAzNet(small, std::stoi(argv[3]));
  torch::NoGradGuard no_grad;
  // Both must say the same about real positions.
  double worst = 0;
  AzGameConfig config;
  config.players = 2;
  for (int game = 0; game < 4; ++game) {
    GameState state = MakeAzGame(config, 100 + static_cast<std::uint64_t>(game));
    FastRng rng(static_cast<std::uint64_t>(game));
    std::vector<int> legal;
    std::vector<float> rows;
    while (!state.IsTerminal() && rows.size() < 64U * kAzObservationSize) {
      if (state.IsChanceNode()) {
        state.ApplyRandomChance();
        continue;
      }
      rows.resize(rows.size() + kAzObservationSize);
      state.EncodeObservation(state.CurrentPlayer(), rows.data() + rows.size() - kAzObservationSize);
      state.LegalActions(legal);
      state.ApplyAction(legal[rng.USize(legal.size())]);
    }
    const auto x = torch::from_blob(rows.data(), {static_cast<std::int64_t>(rows.size()) / kAzObservationSize, kAzObservationSize});
    const auto a = small->Forward(x, false), b = deep->Forward(x, false);
    worst = std::max({worst, (a.logits - b.logits).abs().max().item<double>(), (a.roll - b.roll).abs().max().item<double>(),
                      (a.value_logits.softmax(-1) - b.value_logits.softmax(-1)).abs().max().item<double>()});
  }
  if (!(worst < 1e-4)) throw std::runtime_error("the deeper network plays differently");
  SaveAzNet(argv[4], deep, metadata);
  std::int64_t parameters = 0;
  for (const auto& p : deep->parameters()) parameters += p.numel();
  std::cout << argv[4] << ": " << deep->Config().Name() << ", " << parameters / 1e6 << "M parameters, largest difference " << worst << "\n";
  return 0;
}

int RunNoiseCommand(int argc, char** argv) {
  std::string checkpoint, compiled, device_name = "auto";
  std::vector<std::string> others;
  int games_target = 200, concurrent = 256;
  std::uint64_t seed = 1;
  AzGameConfig config;
  config.players = 2;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "checkpoint") checkpoint = value;
    else if (key == "compiled") compiled = value;
    else if (key == "other") others.push_back(value);
    else if (key == "device") device_name = value;
    else if (key == "games") games_target = std::stoi(value);
    else if (key == "concurrent") concurrent = std::stoi(value);
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "duel") SetRuleOption(config, key, value);
    else if (key == "trade") config.domestic_trade = std::stoi(value) != 0;
    else if (key == "vp-target") config.victory_target = std::stoi(value);
    else if (key == "discard-limit") config.discard_limit = std::stoi(value);
    else if (key == "friendly-robber") config.friendly_robber_vp = std::stoi(value);
    else throw std::invalid_argument("unknown az-noise option --" + key);
  }
  if (checkpoint.empty()) throw std::invalid_argument("az-noise needs --checkpoint");
  torch::NoGradGuard no_grad;
  const torch::Device device(device_name != "auto" ? device_name : torch::cuda::is_available() ? "cuda" : torch::mps::is_available() ? "mps" : "cpu");
  AzTorchEvaluator net(device, false);
  net.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));
  if (!compiled.empty()) net.UseCompiled(compiled);
  std::vector<std::unique_ptr<AzTorchEvaluator>> other_nets;
  for (const std::string& path : others) {
    other_nets.push_back(std::make_unique<AzTorchEvaluator>(device, false));
    other_nets.back()->SetNetwork(std::make_shared<AzNet>(LoadAzNet(path, device)));
    if (!compiled.empty()) other_nets.back()->UseCompiled(compiled);
  }
  // Per other network, kind of move and lambda: the sum over seat 0's moves of
  // (ratio - 1) x advantage. Its mean per game is, to first order, how much
  // more often that policy wins against this one; far less noisy than playing.
  constexpr double kGainLambdas[3] = {0.8, 0.91, 1.0};
  struct Gain { double sum[3] = {0, 0, 0}, square[3] = {0, 0, 0}; };
  std::vector<std::map<std::string, Gain>> gains(others.size());

  struct Sum { double n = 0, raw[2] = {0, 0}, clean[2] = {0, 0}; };
  std::map<std::string, Sum> kinds;
  // Squared advantage of seat 0's moves (and, for the mover's views, of
  // everybody's) with TD(0.8) per turn: dice luck removed, and cards' too.
  std::map<std::string, std::array<double, 3>> advantage;
  std::vector<std::array<double, 3>> learn;  // per scored move: spread, squared gradient, top probability
  FastRng master(MixSeed(seed));
  int started = 0;
  std::vector<NoiseGame> games;
  AzEvalBatch batch;
  static const std::vector<int> none;
  auto finish = [&](NoiseGame& g) {
    const double result = g.state.Returns()[0];
    if (!others.empty()) {
      std::vector<std::map<std::string, std::array<double, 3>>> own(others.size());
      for (int l = 0; l < 3; ++l) {
        double all = result;
        for (std::size_t t = g.steps.size(); t-- > 0;) {
          const Step& s = g.steps[t];
          // Seat 0's own view only: its moves and all rolls.
          if (s.own || s.kind == "roll") {
            all -= s.luck[1];
            if (s.scored && s.own) {
              for (std::size_t o = 0; o < others.size(); ++o) {
                const double gain = (s.ratio[o] - 1) * (all - s.value[1]);
                own[o][s.kind][static_cast<std::size_t>(l)] += gain;
                own[o]["all"][static_cast<std::size_t>(l)] += gain;
              }
            }
          }
          if (t == 0) break;
          const double keep = std::pow(kGainLambdas[l], s.turn - g.steps[t - 1].turn);
          if (s.own || s.kind == "roll") all = (1 - keep) * s.value[1] + keep * all;
          else if (keep < 1) all = (1 - keep) * s.value[1] + keep * all;
        }
      }
      for (std::size_t o = 0; o < others.size(); ++o) {
        for (const auto& [kind, sums] : own[o]) {
          for (std::size_t l = 0; l < 3; ++l) gains[o][kind].sum[l] += sums[l], gains[o][kind].square[l] += sums[l] * sums[l];
        }
      }
    }
    for (std::size_t t = 0; t < g.steps.size(); ++t) {
      Sum& sum = kinds[g.steps[t].kind];
      sum.n += 1;
      for (int v = 0; v < 2; ++v) {
        const double next = t + 1 < g.steps.size() ? g.steps[t + 1].value[v] : result;
        const double raw = next - g.steps[t].value[v], clean = raw - g.steps[t].luck[v];
        sum.raw[v] += raw * raw, sum.clean[v] += clean * clean;
      }
    }
    for (const double lambda : {0.8, 0.91}) {
      for (int v = 0; v < 2; ++v) {
        double dice = result, all = result;
        for (std::size_t t = g.steps.size(); t-- > 0;) {
          const Step& s = g.steps[t];
          const bool roll = s.kind == "roll";
          dice -= roll ? s.luck[v] : 0.0;
          all -= s.luck[v];
          if (lambda < 0.9 && v == 1 && !roll && s.own && s.spread > 0) learn.push_back({s.spread, s.pull * (dice - s.value[v]) * (dice - s.value[v]), s.top});
          if (!roll && (v == 0 || s.own)) {
            auto& sum = advantage[std::string("lambda ") + (lambda < 0.9 ? "0.80" : "0.91") + (v == 0 ? ", mover's view " : ", one seat's view")];
            sum[0] += 1, sum[1] += (dice - s.value[v]) * (dice - s.value[v]), sum[2] += (all - s.value[v]) * (all - s.value[v]);
          }
          if (t == 0) break;
          const double keep = std::pow(lambda, s.turn - g.steps[t - 1].turn);
          dice = (1 - keep) * s.value[v] + keep * dice;
          all = (1 - keep) * s.value[v] + keep * all;
        }
      }
    }
  };
  int finished = 0;
  while (true) {
    while (static_cast<int>(games.size()) < concurrent && started < games_target) {
      NoiseGame g;
      g.state = MakeAzGame(config, master.NextU64() >> 11);
      g.rng = FastRng(master.NextU64());
      games.push_back(std::move(g));
      ++started;
    }
    batch.Clear();
    std::vector<NoiseGame> live;
    for (NoiseGame& g : games) {
      if (g.branches.empty()) {
        while (!g.state.IsTerminal() && !g.state.IsChanceNode()) {
          g.state.LegalActions(g.legal);
          // A forced steal or purchase is a draw too: it goes through the network like a choice.
          if (g.legal.size() > 1 || g.state.CurrentPhase() == Phase::kSteal) break;
          g.state.ApplyAction(g.legal.front());
        }
        if (g.state.IsTerminal()) {
          finish(g);
          ++finished;
          continue;
        }
        const bool roll = g.state.IsChanceNode();
        const int mover = roll ? g.state.TurnPlayer() : g.state.CurrentPlayer();
        g.row[0] = batch.Add(g.state, roll ? none : g.legal, 0, mover);
        g.row[1] = mover == 0 ? g.row[0] : batch.Add(g.state, none, 0, 0);
      }
      live.push_back(std::move(g));
    }
    games = std::move(live);
    if (games.empty()) break;
    std::vector<std::vector<float>> other_logits;
    for (auto& other : other_nets) {
      other->Evaluate(batch);
      other_logits.push_back(batch.logits);
    }
    net.Evaluate(batch);
    // Moves, and the branches of card draws in a second batch.
    AzEvalBatch draws;
    for (NoiseGame& g : games) {
      Step step;
      const bool roll = g.state.IsChanceNode();
      const int mover = roll ? g.state.TurnPlayer() : g.state.CurrentPlayer();
      step.turn = g.state.Turn();
      step.own = mover == 0;
      const int observers[2] = {mover, 0};
      for (int v = 0; v < 2; ++v) step.value[v] = SeatZero(batch.values, g.row[v], observers[v]);
      if (roll) {
        const int sum = GameState::SampleDice(g.rng);
        for (int v = 0; v < 2; ++v) {
          const float* rolls = batch.roll_values.data() + static_cast<std::size_t>(g.row[v]) * 11 * kAzSeats;
          double expected = 0;
          for (int k = 0; k < 11; ++k) expected += GameState::DiceProbability(k + 2) * rolls[k * kAzSeats + (observers[v] == 0 ? 0 : 1)];
          step.luck[v] = rolls[(sum - 2) * kAzSeats + (observers[v] == 0 ? 0 : 1)] - expected;
        }
        step.kind = "roll";
        g.state.ApplyChance(sum);
        g.steps.push_back(step);
        continue;
      }
      const float* logits = batch.logits.data() + batch.row_offsets[static_cast<std::size_t>(g.row[0])];
      std::size_t best = 0;
      double best_score = -1e30;
      for (std::size_t k = 0; k < g.legal.size(); ++k) {
        const double score = logits[k] - std::log(-std::log(g.rng.UniformOpen()));
        if (score > best_score) best_score = score, best = k;
      }
      const int action = g.legal[best];
      if (g.legal.size() > 1) {
        double total = 0, square = 0, top = 0;
        const double peak = *std::max_element(logits, logits + g.legal.size());
        for (std::size_t k = 0; k < g.legal.size(); ++k) total += std::exp(logits[k] - peak);
        for (std::size_t k = 0; k < g.legal.size(); ++k) {
          const double p = std::exp(logits[k] - peak) / total;
          square += p * p, top = std::max(top, p);
        }
        step.top = top;
        step.spread = std::max(1e-12, 1 - square);
        step.pull = 1 - 2 * std::exp(logits[best] - peak) / total + square;
        step.scored = true;
        for (const auto& values : other_logits) {
          const float* theirs = values.data() + batch.row_offsets[static_cast<std::size_t>(g.row[0])];
          const double their_peak = *std::max_element(theirs, theirs + g.legal.size());
          double their_total = 0;
          for (std::size_t k = 0; k < g.legal.size(); ++k) their_total += std::exp(theirs[k] - their_peak);
          step.ratio.push_back(std::exp(theirs[best] - their_peak) / their_total / (std::exp(logits[best] - peak) / total));
        }
      }
      step.kind = g.state.Turn() == 0 ? "setup" : KindName(action);
      const bool steal = g.state.CurrentPhase() == Phase::kSteal, draw = action == kActBuyDev;
      if (steal || draw) {
        const PlayerState& victim = g.state.Player(1 - mover);
        const int kinds_count = steal ? kNumResources : kNumDevTypes;
        double total = steal ? victim.ResourceCount() : g.state.DevDeckSize();
        double pick = g.rng.Uniform01() * total;
        GameState before = g.state;
        for (int k = 0; k < kinds_count; ++k) {
          const int count = steal ? victim.resources[static_cast<std::size_t>(k)] : before.DevDeckCount(k);
          if (count == 0) continue;
          GameState after = before;
          if (steal) after.ApplySteal(action, k);
          else after.PutDevOnTop(k), after.ApplyAction(action);
          Branch branch;
          branch.probability = count / total;
          if (after.IsTerminal()) {
            branch.result = after.Returns()[0];
          } else {
            const int next = after.IsChanceNode() ? after.TurnPlayer() : after.CurrentPlayer();
            branch.row[0] = draws.Add(after, none, 0, next);
            branch.row[1] = next == 0 ? branch.row[0] : draws.Add(after, none, 0, 0);
          }
          if (g.drawn < 0 && (pick -= count) < 0) {
            g.drawn = static_cast<int>(g.branches.size());
            g.state = after;
          }
          g.branches.push_back(branch);
        }
      } else {
        g.state.ApplyAction(action);
      }
      g.steps.push_back(step);
    }
    if (draws.Size() > 0) net.Evaluate(draws);
    for (NoiseGame& g : games) {
      if (g.branches.empty()) continue;
      const int next = g.state.IsTerminal() ? 0 : g.state.IsChanceNode() ? g.state.TurnPlayer() : g.state.CurrentPlayer();
      for (int v = 0; v < 2; ++v) {
        double expected = 0, actual = 0;
        for (std::size_t k = 0; k < g.branches.size(); ++k) {
          const Branch& b = g.branches[k];
          const double value = b.row[v] < 0 ? b.result : SeatZero(draws.values, b.row[v], v == 0 ? next : 0);
          expected += b.probability * value;
          if (static_cast<int>(k) == g.drawn) actual = value;
        }
        g.steps.back().luck[v] = actual - expected;
      }
      g.branches.clear();
      g.drawn = -1;
    }
  }
  std::cout << std::fixed << std::setprecision(2) << finished << " games. Squared change of the win chance per game (points^2), by step:\n"
            << "  " << std::setw(12) << "step" << std::setw(9) << "a game" << "   mover's view: raw   luck out   one seat's view: raw   luck out\n";
  Sum total;
  auto line = [&](const std::string& name, const Sum& s) {
    std::cout << "  " << std::setw(12) << name << std::setw(9) << s.n / finished;
    for (int v = 0; v < 2; ++v) std::cout << std::setw(18) << 1e4 * s.raw[v] / finished << std::setw(11) << 1e4 * s.clean[v] / finished;
    std::cout << "\n";
  };
  for (const auto& [name, s] : kinds) {
    line(name, s);
    total.n += s.n;
    for (int v = 0; v < 2; ++v) total.raw[v] += s.raw[v], total.clean[v] += s.clean[v];
  }
  line("all", total);
  std::cout << "Advantage rms (points): dice luck out, then cards' too\n";
  for (const auto& [name, s] : advantage) {
    std::cout << "  " << name << "  " << 100 * std::sqrt(s[1] / s[0]) << "  " << 100 * std::sqrt(s[2] / s[0]) << "  (variance " << std::showpos
              << 100 * (s[2] / s[1] - 1) << std::noshowpos << "%)\n";
  }
  for (std::size_t o = 0; o < others.size(); ++o) {
    std::cout << others[o] << ": expected change of its win rate against this network, points, by TD lambda 0.80, 0.91, 1\n";
    for (const auto& [kind, g] : gains[o]) {
      std::cout << "  " << std::setw(12) << kind << std::showpos;
      for (std::size_t l = 0; l < 3; ++l) {
        const double mean = g.sum[l] / finished;
        std::cout << std::setw(9) << 100 * mean << " +-" << std::noshowpos << 196 * std::sqrt(std::max(0.0, g.square[l] / finished - mean * mean) / finished) << std::showpos;
      }
      std::cout << std::noshowpos << "\n";
    }
  }
  // Which moves to learn from when only some fit in the learner: noise of the
  // policy gradient per game (squared, relative to learning from every move).
  double all = 0, sure = 0, certain = 0;
  for (const auto& m : learn) all += m[1], sure += m[2] > 0.99, certain += m[2] > 0.999;
  std::cout << "Moves of one seat with a choice: " << static_cast<double>(learn.size()) / finished << " a game; policy above 99%: "
            << 100 * sure / learn.size() << "%, above 99.9%: " << 100 * certain / learn.size() << "%\n"
            << "  share learned   gradient noise, evenly drawn   drawn by sqrt(spread)\n";
  for (const double share : {0.1, 0.2, 0.28, 0.35, 0.42, 0.5}) {
    double low = 0, high = 1e6;
    for (int i = 0; i < 60; ++i) {
      const double c = std::sqrt(std::max(low, 1e-9) * high);
      double n = 0;
      for (const auto& m : learn) n += std::min(1.0, c * std::sqrt(m[0]));
      (n > share * learn.size() ? high : low) = c;
    }
    double noise = 0;
    for (const auto& m : learn) noise += m[1] / std::min(1.0, high * std::sqrt(m[0]));
    std::cout << "  " << share << "  " << 1 / share << "  " << noise / all << "  (factor " << high << ")\n";
  }
  return 0;
}

}  // namespace catan_ai
