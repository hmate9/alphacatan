// What an opponent's hidden development cards really are, against what the
// search assumes. Plays network-only self-play games (moves sampled from the
// policy) and writes one CSV row per sampled decision where the opponent holds
// development cards. Two players: every steal is seen by both, so these cards
// are the only hidden information.
//
//   catan_agent az-belief --checkpoint A.pt [rules] --games 4000 --out F.csv
//
// Columns: the game, the decision, the mover's win probability by the network
// (value) and the result (won); the opponent's cards by real type (c0..c4);
// the unseen cards by type from the mover's view (u0..u4: deck + the
// opponent's hand); and how many of the opponent's own turns each card has
// been held without being played, oldest first (h0..h7, -1 none), as an
// onlooker counts them (GameState::DevTurnsHeld); and the victory points to
// win (target).

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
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

struct BeliefGame {
  GameState state;
  FastRng rng{1};
  long long id = 0;
  std::vector<std::pair<std::string, int>> rows;  // text without the result, mover
};

}  // namespace

int RunBeliefCommand(int argc, char** argv) {
  std::string checkpoint, out_path = "belief.csv", device_name = "auto";
  int games_target = 4000, concurrent = 512;
  double sample = 0.15;
  std::uint64_t seed = 1;
  AzGameConfig config;
  config.players = 2;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "checkpoint") checkpoint = value;
    else if (key == "out") out_path = value;
    else if (key == "device") device_name = value;
    else if (key == "games") games_target = std::stoi(value);
    else if (key == "concurrent") concurrent = std::stoi(value);
    else if (key == "sample") sample = std::stod(value);
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "players") config.players = std::stoi(value);
    else if (key == "trade") config.domestic_trade = std::stoi(value) != 0;
    else if (key == "vp-target") config.victory_target = std::stoi(value);
    else if (key == "discard-limit") config.discard_limit = std::stoi(value);
    else if (key == "friendly-robber") config.friendly_robber_vp = std::stoi(value);
    else throw std::invalid_argument("unknown az-belief option --" + key);
  }
  if (checkpoint.empty()) throw std::invalid_argument("az-belief needs --checkpoint");
  if (config.players != 2) throw std::invalid_argument("az-belief is for two players");
  const torch::Device device = device_name == "auto"
                                   ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                   : torch::Device(device_name);
  torch::NoGradGuard no_grad;
  AzTorchEvaluator evaluator(device, false);
  evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));

  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("cannot write " + out_path);
  out << "game,turn,phase,value,own_vp,opp_vp,own_vp_cards,deck";
  for (int t = 0; t < kNumDevTypes; ++t) out << ",c" << t;
  for (int t = 0; t < kNumDevTypes; ++t) out << ",u" << t;
  for (int k = 0; k < 8; ++k) out << ",h" << k;
  out << ",target,won\n";

  FastRng master(MixSeed(seed));
  long long next_id = 0, finished = 0;
  auto start = [&](BeliefGame& g) {
    g.state = MakeAzGame(config, master.NextU64() >> 11);
    g.rng = FastRng(master.NextU64());
    g.id = next_id++;
    g.rows.clear();
  };
  // Exactly games_target games are started, so short games are not favoured.
  std::vector<BeliefGame> games(static_cast<std::size_t>(std::min(concurrent, games_target)));
  for (auto& g : games) start(g);
  AzEvalBatch batch;
  std::vector<int> legal;
  while (!games.empty()) {
    batch.Clear();
    for (std::size_t index = 0; index < games.size();) {
      BeliefGame& g = games[index];
      bool over = false;
      for (;;) {
        if (g.state.IsTerminal()) {
          const auto shares = g.state.Returns();
          for (const auto& [text, mover] : g.rows) out << text << ',' << shares[static_cast<std::size_t>(mover)] << '\n';
          ++finished;
          if (next_id >= games_target) {
            over = true;
            break;
          }
          start(g);
          continue;
        }
        if (g.state.IsChanceNode()) {
          g.state.ApplyRandomChance();
          continue;
        }
        g.state.LegalActions(legal);
        if (legal.size() > 1) break;
        g.state.ApplyAction(legal.front());
      }
      if (over) {
        std::swap(games[index], games.back());
        games.pop_back();
        continue;
      }
      batch.Add(g.state, legal);
      ++index;
    }
    if (games.empty()) break;
    evaluator.Evaluate(batch);
    for (std::size_t index = 0; index < games.size(); ++index) {
      BeliefGame& g = games[index];
      const int mover = g.state.CurrentPlayer(), other = 1 - mover;
      if (g.state.Player(other).DevCount() > 0 && g.rng.Uniform01() < sample) {
        const PlayerState& own = g.state.Player(mover);
        const PlayerState& opp = g.state.Player(other);
        std::ostringstream row;
        row << g.id << ',' << g.state.Turn() << ',' << static_cast<int>(g.state.CurrentPhase()) << ','
            << batch.values[index * kAzSeats] << ',' << g.state.VictoryPoints(mover) << ',' << g.state.PublicVictoryPoints(other) << ','
            << int(own.dev[kVictoryPoint]) << ',' << g.state.DevDeckSize();
        constexpr std::array<int, kNumDevTypes> total = {14, 5, 2, 2, 2};
        for (std::size_t t = 0; t < kNumDevTypes; ++t) row << ',' << int(opp.dev[t]);
        for (std::size_t t = 0; t < kNumDevTypes; ++t) {
          row << ',' << total[t] - own.dev[t] - own.dev_played[t] - opp.dev_played[t];
        }
        for (std::size_t k = 0; k < 8; ++k) {
          const int turns = static_cast<int>(k) < opp.DevCount() ? g.state.DevTurnsHeld(other, static_cast<int>(k)) : -1;
          row << ',' << turns;
        }
        row << ',' << g.state.VictoryTarget();
        g.rows.emplace_back(row.str(), mover);
      }
      const int offset = batch.row_offsets[index], n = batch.counts[index];
      int best = 0;
      double best_score = -1e30;
      for (int k = 0; k < n; ++k) {
        const double score = batch.logits[static_cast<std::size_t>(offset + k)] - std::log(-std::log(g.rng.UniformOpen()));
        if (score > best_score) best_score = score, best = k;
      }
      g.state.ApplyAction(static_cast<int>(batch.action_ids[static_cast<std::size_t>(offset + best)]));
    }
  }
  std::cout << "az-belief: " << finished << " games, " << evaluator.Stats().evaluations << " evaluations, " << evaluator.Stats().seconds
            << " s in the network, " << out_path << "\n";
  return 0;
}

}  // namespace catan_ai
