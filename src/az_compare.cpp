// Where two networks differ, and which of those differences win games.
//
//   catan_agent az-compare --a ATTACKER.pt --b FROZEN.pt [rules] --seeds 2000
//                          [--compiled PKG] [--a-symmetries 12] [--only KINDS] [--except KINDS]
//
// Two players, no search: the candidate plays `a`'s first choices against
// `b`'s, each seed once per seat. At every candidate decision `b` is asked too,
// and the differing choices are counted by kind of move. --only restricts the
// candidate to `b`'s move except where one of the two choices is of a listed
// kind; --except is the reverse. Kinds: setup settlement city road robber roll
// endTurn buyDev knight otherDev choose bankTrade discard
// playerTrade.

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "catan/az_network.hpp"
#include "catan/az_search.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/az_trainer.hpp"
#include "catan/game.hpp"

namespace catan_ai {
namespace {

constexpr int kKinds = 14;
constexpr const char* kKindNames[kKinds] = {"setup",   "settlement", "city",   "road",     "robber",    "roll",   "endTurn",
                                            "buyDev", "knight",     "otherDev", "choose", "bankTrade", "discard", "playerTrade"};

int Kind(const GameState& state, int action) {
  const Phase phase = state.CurrentPhase();
  if (phase == Phase::kSetupSettlement || phase == Phase::kSetupRoad) return 0;
  if (action < kActCity) return 1;
  if (action < kActRoad) return 2;
  if (action < kActRobber) return 3;
  if (action < kActRoll) return 4;
  if (action == kActRoll) return 5;
  if (action == kActEndTurn) return 6;
  if (action == kActBuyDev) return 7;
  if (action == kActPlayKnight) return 8;
  if (action <= kActPlayMonopoly) return 9;
  if (action < kActTrade) return 10;
  if (action < kActDiscard) return 11;
  return action < kActOffer ? 12 : 13;
}

std::array<bool, kKinds> ParseKinds(const std::string& text) {
  std::array<bool, kKinds> out{};
  std::stringstream in(text);
  for (std::string name; std::getline(in, name, ',');) {
    const auto it = std::find_if(std::begin(kKindNames), std::end(kKindNames), [&](const char* k) { return name == k; });
    if (it == std::end(kKindNames)) throw std::invalid_argument("unknown kind of move: " + name);
    out[static_cast<std::size_t>(it - std::begin(kKindNames))] = true;
  }
  return out;
}

struct CompareGame {
  GameState state;
  int seat = 0;
  int row_a = -1, row_b = -1;
  std::vector<int> legal;
};

// The first choice after averaging the log probabilities of `count` board
// orientations, whose rows follow each other from `row`.
int FirstAveraged(const AzEvalBatch& batch, int row, int count, const std::vector<int>& legal) {
  std::vector<double> sum(legal.size(), 0.0);
  for (int k = 0; k < count; ++k) {
    const float* logits = batch.logits.data() + batch.row_offsets[static_cast<std::size_t>(row + k)];
    const double top = *std::max_element(logits, logits + legal.size());
    double total = 0.0;
    for (std::size_t i = 0; i < legal.size(); ++i) total += std::exp(logits[i] - top);
    for (std::size_t i = 0; i < legal.size(); ++i) sum[i] += logits[i] - top - std::log(total);
  }
  return legal[static_cast<std::size_t>(std::max_element(sum.begin(), sum.end()) - sum.begin())];
}

int First(const AzEvalBatch& batch, int row, const std::vector<int>& legal) {
  const float* logits = batch.logits.data() + batch.row_offsets[static_cast<std::size_t>(row)];
  return legal[static_cast<std::size_t>(std::max_element(logits, logits + legal.size()) - logits)];
}

}  // namespace

int RunCompareCommand(int argc, char** argv) {
  std::string a_path, b_path, compiled, device_name = "auto", only, except;
  int seeds = 500, concurrent = 1024, symmetries = 1;
  std::uint64_t seed = 1;
  AzGameConfig config;
  config.players = 2;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "a") a_path = value;
    else if (key == "b") b_path = value;
    else if (key == "compiled") compiled = value;
    else if (key == "device") device_name = value;
    else if (key == "only") only = value;
    else if (key == "except") except = value;
    else if (key == "a-symmetries") symmetries = std::clamp(std::stoi(value), 1, 12);
    else if (key == "seeds") seeds = std::stoi(value);
    else if (key == "concurrent") concurrent = std::stoi(value);
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "duel") SetRuleOption(config, key, value);
    else if (key == "trade") config.domestic_trade = std::stoi(value) != 0;
    else if (key == "vp-target") config.victory_target = std::stoi(value);
    else if (key == "discard-limit") config.discard_limit = std::stoi(value);
    else if (key == "friendly-robber") config.friendly_robber_vp = std::stoi(value);
    else throw std::invalid_argument("unknown az-compare option --" + key);
  }
  if (a_path.empty() || b_path.empty()) throw std::invalid_argument("az-compare needs --a and --b");
  if (!only.empty() && !except.empty()) throw std::invalid_argument("--only and --except exclude each other");
  const auto listed = ParseKinds(only.empty() ? except : only);
  const bool restricted = !only.empty() || !except.empty();

  torch::NoGradGuard no_grad;
  const torch::Device device(device_name != "auto"         ? device_name
                             : torch::cuda::is_available() ? "cuda"
                             : torch::mps::is_available()  ? "mps"
                                                           : "cpu");
  AzTorchEvaluator a(device, false), b(device, false);
  a.SetNetwork(std::make_shared<AzNet>(LoadAzNet(a_path, device)));
  b.SetNetwork(std::make_shared<AzNet>(LoadAzNet(b_path, device)));
  if (!compiled.empty()) {
    a.UseCompiled(compiled);
    b.UseCompiled(compiled);
  }

  std::array<std::array<long long, kKinds>, kKinds> differ{};  // [b's choice][a's choice], unlike moves
  std::array<long long, kKinds> chosen{};                      // decisions where b's choice is of this kind
  std::array<std::array<double, 11>, 2> profile{};             // candidate, opponent
  long long decisions = 0;
  double wins = 0.0, turns = 0.0, candidate_vp = 0.0, opponent_vp = 0.0;
  int games = 0, started = 0;
  std::vector<CompareGame> active;
  AzEvalBatch batch_a, batch_b;
  while (true) {
    while (static_cast<int>(active.size()) < concurrent && started < 2 * seeds) {
      CompareGame game;
      game.state = MakeAzGame(config, MixSeed(seed * 1000003ULL + static_cast<std::uint64_t>(started / 2)));
      game.seat = started % 2;
      active.push_back(std::move(game));
      ++started;
    }
    if (active.empty()) break;
    batch_a.Clear();
    batch_b.Clear();
    for (auto& game : active) {
      while (!game.state.IsTerminal()) {
        if (game.state.IsChanceNode()) {
          game.state.ApplyRandomChance();
          continue;
        }
        game.state.LegalActions(game.legal);
        if (game.legal.size() == 1) {
          game.state.ApplyAction(game.legal.front());
          continue;
        }
        break;
      }
      if (game.state.IsTerminal()) continue;
      game.row_a = game.state.CurrentPlayer() == game.seat ? batch_a.Add(game.state, game.legal) : -1;
      if (game.row_a >= 0) {
        for (int k = 1; k < symmetries; ++k) batch_a.Add(game.state, game.legal, k);
      }
      game.row_b = batch_b.Add(game.state, game.legal);
    }
    a.Evaluate(batch_a);
    b.Evaluate(batch_b);
    std::vector<CompareGame> still;
    still.reserve(active.size());
    for (auto& game : active) {
      if (game.state.IsTerminal()) {
        AzGameRecord record;
        FillRecordProfile(game.state, record);
        for (int side = 0; side < 2; ++side) {
          const auto s = static_cast<std::size_t>(side == 0 ? game.seat : 1 - game.seat);
          const std::array<double, 11> row = {
              static_cast<double>(record.settlements[s]), static_cast<double>(record.cities[s]),
              static_cast<double>(record.roads[s]),       static_cast<double>(record.dev_bought[s]),
              static_cast<double>(record.knights[s]),     static_cast<double>(record.vp_cards[s]),
              static_cast<double>(record.trades[s]),      static_cast<double>(record.resources_gained[s]),
              record.longest_road == static_cast<int>(s) ? 1.0 : 0.0, record.largest_army == static_cast<int>(s) ? 1.0 : 0.0,
              static_cast<double>(record.road_length[s])};
          for (std::size_t k = 0; k < row.size(); ++k) profile[static_cast<std::size_t>(side)][k] += row[k];
        }
        wins += game.state.Returns()[static_cast<std::size_t>(game.seat)];
        turns += game.state.Turn();
        candidate_vp += game.state.VictoryPoints(game.seat);
        opponent_vp += game.state.VictoryPoints(1 - game.seat);
        ++games;
        continue;
      }
      int action = First(batch_b, game.row_b, game.legal);
      if (game.row_a >= 0) {
        const int own = FirstAveraged(batch_a, game.row_a, symmetries, game.legal);
        const auto kind_a = static_cast<std::size_t>(Kind(game.state, own));
        const auto kind_b = static_cast<std::size_t>(Kind(game.state, action));
        ++decisions;
        ++chosen[kind_b];
        if (own != action) ++differ[kind_b][kind_a];
        const bool in_list = listed[kind_a] || listed[kind_b];
        if (!restricted || in_list == !only.empty()) action = own;
      }
      game.state.ApplyAction(action);
      still.push_back(std::move(game));
    }
    active = std::move(still);
  }

  const double n = std::max(1, games), rate = wins / n;
  std::cout << std::fixed << std::setprecision(2);
  if (restricted) std::cout << (only.empty() ? "except " + except : "only " + only) << ": ";
  std::cout << "win " << 100.0 * rate << "% +/- " << 196.0 * std::sqrt(rate * (1.0 - rate) / n) << "  (" << games << " games)  VP "
            << candidate_vp / n << " vs " << opponent_vp / n << "  turns " << turns / n << "\n";
  static const char* kNames[11] = {"settlements", "cities",    "roads",      "devBought",   "knights",   "vpCards",
                                   "bankTrades",  "resources", "longestRoad", "largestArmy", "roadLength"};
  std::cout << "per game, candidate / opponent:";
  for (std::size_t k = 0; k < 11; ++k) std::cout << "  " << kNames[k] << " " << profile[0][k] / n << "/" << profile[1][k] / n;
  std::cout << "\ndecisions per game " << static_cast<double>(decisions) / n << ", differing choices per game by b's choice -> a's:\n";
  std::vector<std::tuple<long long, int, int>> rows;
  long long total = 0;
  for (int x = 0; x < kKinds; ++x) {
    for (int y = 0; y < kKinds; ++y) {
      const long long count = differ[static_cast<std::size_t>(x)][static_cast<std::size_t>(y)];
      total += count;
      if (count > 0) rows.emplace_back(-count, x, y);
    }
  }
  std::sort(rows.begin(), rows.end());
  std::cout << "  all " << static_cast<double>(total) / n << " (" << 100.0 * static_cast<double>(total) / std::max(1.0, static_cast<double>(decisions)) << "%)\n";
  for (std::size_t k = 0; k < rows.size() && k < 24; ++k) {
    const auto [count, x, y] = rows[k];
    std::cout << "  " << std::setw(10) << kKindNames[x] << " -> " << std::setw(10) << kKindNames[y] << "  "
              << static_cast<double>(-count) / n << "\n";
  }
  return 0;
}

}  // namespace catan_ai
