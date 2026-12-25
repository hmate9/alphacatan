// Training diagnostics that play network-only self-play games and measure
// what the trainer's search and value targets are made of.
//
//   catan_agent az-diag --checkpoint A.pt [rules] [--games 2000] [--out-dir DIR]
//       [--sample 0.03] [--sims 256] [--root-view 0|1]
//
// Writes two CSV files to --out-dir:
//
//  viewgap.csv  One row per sampled main-phase decision where ending the turn
//    is legal. The mover's win probability from its own view (v_root), and
//    after ending the turn (expectation over the next roll) as the search's
//    leaves would see it: from the next mover's view (v_end_mover, what
//    AzSearch uses by default) and from the root player's own view
//    (v_end_root, root_view_values). Then the training search's verdict on
//    ending the turn (prior, improved policy, utility) against its best other
//    move. Hidden development cards of the mover are listed so the gap can be
//    read against what only the mover knows.
//
//  luck.csv  One row per decision: seat 0's win probability as the mover's
//    network sees it, and the dice luck accumulated so far for seat 0 (sum over
//    past rolls of value after the roll minus its expectation over the eleven
//    sums). With the game's result this gives the variance of the value target
//    with and without the luck taken out.

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "catan/az_network.hpp"
#include "catan/az_search.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/az_trainer.hpp"
#include "catan/game.hpp"
#include "catan/symmetry.hpp"
#include "catan/torch_util.hpp"

namespace catan_ai {
namespace fs = std::filesystem;

namespace {

struct LuckRow {
  int index, turn, mover, phase;
  float v0, cumluck0;
  std::vector<float> other;
  // Seats 0 and 1: production pips per resource (cities double), cards in
  // hand, public VP: for regressing what the value misses on simple features.
  std::array<float, 14> simple{};
};

struct Probe {
  GameState state;
  float probability = 0.0F;
  int mover_row = -1, root_row = -1;
  bool terminal = false;
};

struct DiagGame {
  GameState state;
  AzSearch search;
  FastRng rng{1};
  long long id = 0;
  enum class Stage { kIdle, kChance, kProbe, kSearch } stage = Stage::kIdle;
  int request = -1;
  bool full = false;
  // Dice expansion.
  std::vector<Probe> outcomes;
  double cumluck0 = 0.0;
  std::vector<LuckRow> luck;
  // End-turn probe of a sampled decision.
  std::vector<Probe> probes;
  float v_end_mover = 0.0F, v_end_root = 0.0F;
  // The sampled position itself in each of the twelve board orientations.
  std::array<int, kNumSymmetries> symmetry_rows{};
  float sym_mean = 0.0F, sym_sd = 0.0F;
  int other_row = -1;
  std::vector<float> other_values;
  int decisions = 0;
};

}  // namespace

int RunDiagCommand(int argc, char** argv) {
  std::string checkpoint, out_dir = "runs/diag", device_name = "auto";
  // --offview 1: the --other networks value each decision from the view of the
  // player who is NOT to move (what a spectator's panel shows off its turn).
  bool off_view = false;
  int games_target = 2000, concurrent = 256, sims = 256, considered = 16;
  double sample = 0.03;
  bool root_view = false;
  // --compare-bf16 N: the first N batches are also evaluated in bf16 (through
  // --compiled PACKAGE when given, as self-play does) and compared with fp32.
  int compare_bf16 = 0;
  std::string compiled;
  // --other B.pt[,C.pt...]: these networks value every decision of the games too
  // (the mover's view), written to luck.csv as v0_other1.. next to the playing
  // network's v0: value precision of several networks on the same positions,
  // against the same luck-adjusted results.
  std::vector<std::string> other_paths;
  std::uint64_t seed = 1;
  AzGameConfig game_config;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "checkpoint") checkpoint = value;
    else if (key == "out-dir") out_dir = value;
    else if (key == "device") device_name = value;
    else if (key == "offview") off_view = std::stoi(value) != 0;
    else if (key == "games") games_target = std::stoi(value);
    else if (key == "concurrent") concurrent = std::stoi(value);
    else if (key == "sims") sims = std::stoi(value);
    else if (key == "considered") considered = std::stoi(value);
    else if (key == "sample") sample = std::stod(value);
    else if (key == "root-view") root_view = std::stoi(value) != 0;
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "compare-bf16") compare_bf16 = std::stoi(value);
    else if (key == "compiled") compiled = value;
    else if (key == "other") {
      std::stringstream stream(value);
      for (std::string part; std::getline(stream, part, ',');) other_paths.push_back(part);
    }
    else if (key == "players") game_config.players = std::stoi(value);
    else if (key == "trade") game_config.domestic_trade = std::stoi(value) != 0;
    else if (key == "vp-target") game_config.victory_target = std::stoi(value);
    else if (key == "discard-limit") game_config.discard_limit = std::stoi(value);
    else if (key == "friendly-robber") game_config.friendly_robber_vp = std::stoi(value);
    else if (key == "max-turns") game_config.max_turns = std::stoi(value);
    else throw std::invalid_argument("unknown az-diag option --" + key);
  }
  if (checkpoint.empty()) throw std::invalid_argument("az-diag needs --checkpoint");
  const torch::Device device = device_name == "auto"
                                   ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                   : torch::Device(device_name);
  torch::NoGradGuard no_grad;
  AzTorchEvaluator evaluator(device, false);
  auto network = std::make_shared<AzNet>(LoadAzNet(checkpoint, device));
  evaluator.SetNetwork(network);
  AzTorchEvaluator half_evaluator(device, true);
  half_evaluator.SetNetwork(network);
  if (!compiled.empty()) half_evaluator.UseCompiled(compiled);
  double half_n = 0, half_abs = 0, half_sq = 0, half_max = 0, logit_n = 0, logit_abs = 0;
  std::vector<std::unique_ptr<AzTorchEvaluator>> others;
  for (const std::string& path : other_paths) {
    others.push_back(std::make_unique<AzTorchEvaluator>(device, false));
    others.back()->SetNetwork(std::make_shared<AzNet>(LoadAzNet(path, device)));
  }
  AzEvalBatch other_batch;

  fs::create_directories(out_dir);
  std::ofstream gap(fs::path(out_dir) / "viewgap.csv");
  gap << "game,turn,mover,vp_m,vp_o,pubvp_m,hidden_vp,dev_unplayed,opp_dev,n_legal,v_root,v_end_mover,v_end_root,"
         "prior_end,improved_end,q_end,q_best_other,visits_end,selected_end,sym_mean,sym_sd,won\n";
  std::ofstream luck(fs::path(out_dir) / "luck.csv");
  luck << "game,index,turn,mover,phase,v0";
  for (std::size_t k = 0; k < others.size(); ++k) luck << ",v0_other" << k + 1;
  for (int seat = 0; seat < 2; ++seat) {
    for (int res = 0; res < kNumResources; ++res) luck << ",prod" << seat << "_" << res;
    luck << ",cards" << seat << ",vp" << seat;
  }
  luck << ",cumluck0,total_luck0,z0\n";
  gap << std::fixed << std::setprecision(5);
  luck << std::fixed << std::setprecision(5);

  const AzSearchConfig policy_sample{.simulations = 0, .max_considered = 1, .gumbel_noise = true};
  AzSearchConfig full{.simulations = sims, .max_considered = considered, .c_scale = 0.5F, .gumbel_noise = true,
                      .score_weight = 0.5F, .paired_rounds = true, .random_symmetry = true};
  full.root_view_values = root_view;

  FastRng master(MixSeed(seed));
  long long next_id = 0;
  auto start_game = [&](DiagGame& g) {
    g.state = MakeAzGame(game_config, master.NextU64() >> 11);
    g.rng = FastRng(master.NextU64());
    g.id = next_id++;
    g.stage = DiagGame::Stage::kIdle;
    g.cumluck0 = 0.0;
    g.luck.clear();
    g.decisions = 0;
  };
  std::vector<DiagGame> games(static_cast<std::size_t>(concurrent));
  for (auto& g : games) start_game(g);

  // Pending viewgap rows wait for the game's winner.
  struct GapRow {
    std::string text;
    int mover;
  };
  std::vector<std::vector<GapRow>> gap_rows(games.size());

  long long finished = 0, gap_count = 0;
  AzEvalBatch batch;
  std::vector<int> legal;
  const std::vector<int> no_actions;
  // Win probability of `seat` in a row encoded from `observer`'s view.
  auto row_win = [&](int row, int observer, int seat, int players) {
    return batch.values[static_cast<std::size_t>(row) * kAzSeats + static_cast<std::size_t>((seat - observer + players) % players)];
  };
  // Fills probes with the states after each dice sum of a chance node.
  auto expand_dice = [&](const GameState& chance, std::vector<Probe>& out) {
    out.clear();
    out.reserve(11);
    for (int sum = 2; sum <= 12; ++sum) {
      Probe probe;
      probe.state = chance;
      probe.state.ApplyChance(sum);
      AzAdvanceForced(probe.state);
      probe.probability = GameState::DiceProbability(sum);
      probe.terminal = probe.state.IsTerminal();
      out.push_back(std::move(probe));
    }
  };
  auto probe_observer = [](const GameState& s) { return s.IsChanceNode() ? s.TurnPlayer() : s.CurrentPlayer(); };

  while (finished < games_target) {
    batch.Clear();
    other_batch.Clear();
    for (std::size_t index = 0; index < games.size(); ++index) {
      DiagGame& g = games[index];
      for (;;) {
        if (g.stage != DiagGame::Stage::kIdle) break;
        if (g.state.IsTerminal()) {
          const auto shares = g.state.Returns();
          for (const LuckRow& row : g.luck) {
            luck << g.id << ',' << row.index << ',' << row.turn << ',' << row.mover << ',' << row.phase << ',' << row.v0;
            for (const float v : row.other) luck << ',' << v;
            for (const float v : row.simple) luck << ',' << v;
            luck << ',' << row.cumluck0 << ',' << g.cumluck0 << ',' << shares[0] << '\n';
          }
          for (const GapRow& row : gap_rows[index]) {
            gap << row.text << ',' << (shares[static_cast<std::size_t>(row.mover)] >= 0.999F ? 1 : 0) << '\n';
            ++gap_count;
          }
          gap_rows[index].clear();
          ++finished;
          start_game(g);
          continue;
        }
        if (g.state.IsChanceNode()) {
          expand_dice(g.state, g.outcomes);
          for (Probe& probe : g.outcomes) {
            if (probe.terminal) continue;
            probe.mover_row = batch.Add(probe.state, no_actions, 0, probe_observer(probe.state));
          }
          g.stage = DiagGame::Stage::kChance;
          break;
        }
        g.state.LegalActions(legal);
        if (legal.size() == 1) {
          g.state.ApplyAction(legal.front());
          continue;
        }
        if (!others.empty()) {
          g.other_row = other_batch.Add(g.state, no_actions, 0,
                                        off_view ? (g.state.CurrentPlayer() + 1) % g.state.NumPlayers() : g.state.CurrentPlayer());
          g.other_values.clear();
        }
        const bool can_end = g.state.CurrentPhase() == Phase::kMain && g.state.IsLegal(kActEndTurn);
        g.full = can_end && g.rng.Uniform01() < sample;
        if (g.full) {
          // What ending the turn leads to, before the next player's first decision.
          GameState after = g.state;
          after.ApplyAction(kActEndTurn);
          AzAdvanceForced(after);
          g.probes.clear();
          if (after.IsChanceNode()) {
            expand_dice(after, g.probes);
          } else {
            Probe probe;
            probe.state = std::move(after);
            probe.probability = 1.0F;
            probe.terminal = probe.state.IsTerminal();
            g.probes.push_back(std::move(probe));
          }
          const int mover = g.state.CurrentPlayer();
          for (Probe& probe : g.probes) {
            if (probe.terminal) continue;
            probe.mover_row = batch.Add(probe.state, no_actions, 0, probe_observer(probe.state));
            probe.root_row = batch.Add(probe.state, no_actions, 0, mover);
          }
          for (int symmetry = 0; symmetry < kNumSymmetries; ++symmetry) {
            g.symmetry_rows[static_cast<std::size_t>(symmetry)] = batch.Add(g.state, no_actions, symmetry, mover);
          }
          g.stage = DiagGame::Stage::kProbe;
          break;
        }
        g.search.Begin(g.state, policy_sample, g.rng.NextU64());
        g.stage = DiagGame::Stage::kSearch;
        break;
      }
      if (g.stage == DiagGame::Stage::kSearch) {
        int request = -1;
        if (g.search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
          g.request = request;
        } else {
          g.request = -2;  // done without another evaluation
        }
      }
    }
    if (batch.Size() > 0) evaluator.Evaluate(batch);
    if (other_batch.Size() > 0) {
      // Seat 0's win probability from each other network, mover's view.
      std::vector<std::vector<float>> seen(others.size());
      for (std::size_t k = 0; k < others.size(); ++k) {
        others[k]->Evaluate(other_batch);
        seen[k] = other_batch.values;
      }
      for (auto& g : games) {
        if (g.other_row < 0) continue;
        const int players = g.state.NumPlayers();
        const int mover = off_view ? (g.state.CurrentPlayer() + 1) % players : g.state.CurrentPlayer();
        for (std::size_t k = 0; k < others.size(); ++k) {
          g.other_values.push_back(seen[k][static_cast<std::size_t>(g.other_row) * kAzSeats + static_cast<std::size_t>((0 - mover + players) % players)]);
        }
        g.other_row = -1;
      }
    }
    if (batch.Size() > 0 && compare_bf16 > 0) {
      --compare_bf16;
      AzEvalBatch copy = batch;
      half_evaluator.Evaluate(copy);
      for (int row = 0; row < batch.Size(); ++row) {
        const auto i = static_cast<std::size_t>(row) * kAzSeats;
        const double gap = 100.0 * (copy.values[i] - batch.values[i]);
        half_n += 1;
        half_abs += std::abs(gap);
        half_sq += gap * gap;
        half_max = std::max(half_max, std::abs(gap));
      }
      for (std::size_t k = 0; k < batch.logits.size(); ++k) {
        logit_n += 1;
        logit_abs += std::abs(copy.logits[k] - batch.logits[k]);
      }
    }
    for (std::size_t index = 0; index < games.size(); ++index) {
      DiagGame& g = games[index];
      const int players = g.state.NumPlayers();
      if (g.stage == DiagGame::Stage::kChance) {
        double expected = 0.0;
        std::array<float, 13> value{};
        for (int sum = 2; sum <= 12; ++sum) {
          const Probe& probe = g.outcomes[static_cast<std::size_t>(sum - 2)];
          const float v = probe.terminal ? probe.state.Returns()[0]
                                         : row_win(probe.mover_row, probe_observer(probe.state), 0, players);
          value[static_cast<std::size_t>(sum)] = v;
          expected += probe.probability * v;
        }
        const int sum = GameState::SampleDice(g.rng);
        g.cumluck0 += value[static_cast<std::size_t>(sum)] - expected;
        g.state = g.outcomes[static_cast<std::size_t>(sum - 2)].state;
        g.stage = DiagGame::Stage::kIdle;
      } else if (g.stage == DiagGame::Stage::kProbe) {
        const int mover = g.state.CurrentPlayer();
        double by_mover = 0.0, by_root = 0.0;
        for (const Probe& probe : g.probes) {
          if (probe.terminal) {
            const float v = probe.state.Returns()[static_cast<std::size_t>(mover)];
            by_mover += probe.probability * v;
            by_root += probe.probability * v;
            continue;
          }
          by_mover += probe.probability * row_win(probe.mover_row, probe_observer(probe.state), mover, players);
          by_root += probe.probability * row_win(probe.root_row, mover, mover, players);
        }
        g.v_end_mover = static_cast<float>(by_mover);
        g.v_end_root = static_cast<float>(by_root);
        double sym_sum = 0.0, sym_sq = 0.0;
        for (const int row : g.symmetry_rows) {
          const double v = row_win(row, mover, mover, players);
          sym_sum += v;
          sym_sq += v * v;
        }
        g.sym_mean = static_cast<float>(sym_sum / kNumSymmetries);
        g.sym_sd = static_cast<float>(std::sqrt(std::max(0.0, sym_sq / kNumSymmetries - g.sym_mean * g.sym_mean) *
                                                kNumSymmetries / (kNumSymmetries - 1.0)));
        g.search.Begin(g.state, full, g.rng.NextU64());
        g.stage = DiagGame::Stage::kSearch;
        g.request = -3;  // first Step comes next round
      } else if (g.stage == DiagGame::Stage::kSearch) {
        if (g.request >= 0) g.search.Deliver(batch, g.request);
        if (g.request == -3) continue;
        if (!g.search.Done()) continue;
        const int mover = g.state.CurrentPlayer();
        const auto values = g.search.RootNetworkValues();
        LuckRow luck_row{g.decisions++, g.state.Turn(), mover, static_cast<int>(g.state.CurrentPhase()), values[0],
                         static_cast<float>(g.cumluck0), g.other_values, {}};
        for (int v = 0; v < kNumVertices; ++v) {
          const int owner = g.state.VertexOwner(v);
          if (owner < 0 || owner > 1) continue;
          for (int res = 0; res < kNumResources; ++res) {
            luck_row.simple[static_cast<std::size_t>(owner * 7 + res)] +=
                static_cast<float>(g.state.VertexPips(v, res) * (g.state.VertexIsCity(v) ? 2 : 1));
          }
        }
        for (int seat = 0; seat < std::min(2, players); ++seat) {
          luck_row.simple[static_cast<std::size_t>(seat * 7 + 5)] = static_cast<float>(g.state.Player(seat).ResourceCount());
          luck_row.simple[static_cast<std::size_t>(seat * 7 + 6)] = static_cast<float>(g.state.PublicVictoryPoints(seat));
        }
        g.luck.push_back(std::move(luck_row));
        if (g.full) {
          const auto& actions = g.search.RootActions();
          const auto& prior = g.search.PriorPolicy();
          const auto& improved = g.search.ImprovedPolicy();
          const auto& q = g.search.RootQ();
          const auto& visits = g.search.RootVisits();
          int end = -1;
          float best_other = -1.0F;
          for (std::size_t k = 0; k < actions.size(); ++k) {
            if (actions[k] == kActEndTurn) {
              end = static_cast<int>(k);
            } else if (visits[k] > 0) {
              best_other = std::max(best_other, q[k]);
            }
          }
          const PlayerState& me = g.state.Player(mover);
          const int other = (mover + 1) % players;
          std::ostringstream row;
          row << std::fixed << std::setprecision(5);
          row << g.id << ',' << g.state.Turn() << ',' << mover << ',' << g.state.VictoryPoints(mover) << ','
              << g.state.VictoryPoints(other) << ',' << g.state.PublicVictoryPoints(mover) << ','
              << static_cast<int>(me.dev[kVictoryPoint]) << ',' << me.DevCount() << ',' << g.state.Player(other).DevCount()
              << ',' << actions.size() << ',' << values[static_cast<std::size_t>(mover)] << ',' << g.v_end_mover << ','
              << g.v_end_root << ',' << prior[static_cast<std::size_t>(end)] << ',' << improved[static_cast<std::size_t>(end)]
              << ',' << q[static_cast<std::size_t>(end)] << ',' << best_other << ',' << visits[static_cast<std::size_t>(end)]
              << ',' << (g.search.SelectedAction() == kActEndTurn ? 1 : 0) << ',' << g.sym_mean << ',' << g.sym_sd;
          gap_rows[index].push_back({row.str(), mover});
        }
        g.state.ApplyAction(g.search.SelectedAction());
        g.stage = DiagGame::Stage::kIdle;
      }
    }
    // Searches that finished inside Step without an evaluation.
    for (auto& g : games) {
      if (g.stage == DiagGame::Stage::kSearch && g.request == -3) g.request = -1;
    }
  }
  if (half_n > 0) {
    std::cout << "bf16" << (compiled.empty() ? "" : " compiled") << " vs fp32 over " << half_n << " rows: win probability differs by "
              << half_abs / half_n << " points on average (rms " << std::sqrt(half_sq / half_n) << ", max " << half_max
              << "); logits by " << logit_abs / std::max(1.0, logit_n) << " on average\n";
  }
  std::cout << "az-diag: " << finished << " games, " << gap_count << " end-turn decisions -> " << out_dir << "\n";
  return 0;
}


// ---------------------------------------------------------------------------
// az-truth: what a search's advice is really worth.
//
//   catan_agent az-truth --checkpoint A.pt [rules] [--positions 200] [--kind main|setup|robber]
//       [--candidates 4] [--rollouts 256] [--config sims,considered,chance-values ...] [--compiled P.pt2]
//
// Samples decisions from network-only self-play, runs each --config search on
// them (noise-free, as an evaluation would), and measures the candidates'
// real values by playouts: every candidate move (the policy's top moves and
// each search's choice) is followed by `rollouts` games played to the end by
// sampling the policy, in worlds drawn from the mover's view, with the same
// world, dice and sampling seeds for every candidate of a position. Reported
// per search, in points of win probability: how much its chosen move really
// gains over the policy's first choice, how much its training target (the
// improved policy) gains over the policy on the candidates, and how often the
// two moves differ. `headroom` is what picking the candidate that did best in
// half of the playouts gains in the other half.

namespace {

struct TruthSearch {
  std::string name;
  AzSearchConfig config;
  std::vector<int> selected;                 // per position: action
  std::vector<std::vector<float>> improved;  // per position: improved policy over legal actions
};

struct TruthPosition {
  GameState state;
  int mover = 0;
  std::vector<int> legal;
  std::vector<float> prior;
  std::vector<int> candidates;  // indices into legal
  std::vector<std::array<double, 2>> wins;  // per candidate: split halves
  std::vector<float> values;  // the mover's win probability by the playing network, then by each --other
};

struct TruthTask {
  int position = -1, candidate = 0, rollout = 0;
  GameState state;
  FastRng dice{1}, pick{1};
  std::vector<int> legal;
  int row = -1;
};

// A saved set of positions with their playout results (az-truth --save-set):
// any network is scored against it in seconds (az-truth --load-set).
struct TruthRecord {
  int turn = 0, own_vp = 0, opp_vp = 0, players = 2, setup = 0;
  float reference_value = 0.0F;      // the playing network's value for the mover
  std::vector<int> legal;
  std::vector<float> prior;          // the playing network's policy over legal
  std::vector<int> candidates;       // indices into legal; [0] is the policy's first choice
  std::vector<std::array<double, 2>> wins;  // per candidate, split halves
  std::vector<float> observation;    // the mover's view
};
constexpr std::uint32_t kTruthMagic = 0x54525554;  // "TRUT"

template <class T>
void PutPod(std::ostream& out, const T& value) { out.write(reinterpret_cast<const char*>(&value), sizeof(T)); }
template <class T>
void GetPod(std::istream& in, T& value) { in.read(reinterpret_cast<char*>(&value), sizeof(T)); }

void SaveTruthSet(const std::string& path, const std::vector<TruthRecord>& records, int rollouts) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  PutPod(out, kTruthMagic);
  PutPod(out, static_cast<std::uint32_t>(1));
  PutPod(out, static_cast<std::uint32_t>(records.size()));
  PutPod(out, static_cast<std::uint32_t>(rollouts));
  PutPod(out, static_cast<std::uint32_t>(kAzObservationSize));
  for (const TruthRecord& r : records) {
    PutPod(out, r.turn), PutPod(out, r.own_vp), PutPod(out, r.opp_vp), PutPod(out, r.players), PutPod(out, r.setup);
    PutPod(out, r.reference_value);
    PutPod(out, static_cast<std::uint32_t>(r.legal.size()));
    for (std::size_t k = 0; k < r.legal.size(); ++k) PutPod(out, r.legal[k]), PutPod(out, r.prior[k]);
    PutPod(out, static_cast<std::uint32_t>(r.candidates.size()));
    for (std::size_t c = 0; c < r.candidates.size(); ++c) PutPod(out, r.candidates[c]), PutPod(out, r.wins[c]);
    out.write(reinterpret_cast<const char*>(r.observation.data()), kAzObservationSize * sizeof(float));
  }
  if (!out) throw std::runtime_error("failed writing " + path);
}

std::vector<TruthRecord> LoadTruthSet(const std::string& path, int& rollouts) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::uint32_t magic = 0, version = 0, count = 0, rolls = 0, size = 0;
  GetPod(in, magic), GetPod(in, version), GetPod(in, count), GetPod(in, rolls), GetPod(in, size);
  if (magic != kTruthMagic || version != 1 || size != static_cast<std::uint32_t>(kAzObservationSize)) {
    throw std::runtime_error(path + " is not a truth set of this engine");
  }
  rollouts = static_cast<int>(rolls);
  std::vector<TruthRecord> records(count);
  for (TruthRecord& r : records) {
    GetPod(in, r.turn), GetPod(in, r.own_vp), GetPod(in, r.opp_vp), GetPod(in, r.players), GetPod(in, r.setup);
    GetPod(in, r.reference_value);
    std::uint32_t n = 0;
    GetPod(in, n);
    r.legal.resize(n), r.prior.resize(n);
    for (std::size_t k = 0; k < n; ++k) GetPod(in, r.legal[k]), GetPod(in, r.prior[k]);
    GetPod(in, n);
    r.candidates.resize(n), r.wins.resize(n);
    for (std::size_t c = 0; c < n; ++c) GetPod(in, r.candidates[c]), GetPod(in, r.wins[c]);
    r.observation.resize(kAzObservationSize);
    in.read(reinterpret_cast<char*>(r.observation.data()), kAzObservationSize * sizeof(float));
  }
  if (!in) throw std::runtime_error("truncated truth set " + path);
  return records;
}

// Scores networks against saved sets: value error against the playouts, and
// what each network's first choice is really worth against the first choice
// of the network the set was made with.
int RunTruthSets(const std::vector<std::string>& sets, const std::vector<std::string>& networks, const torch::Device& device) {
  auto mean_se = [](const std::vector<double>& v) {
    double sum = 0, sq = 0;
    for (const double x : v) sum += x, sq += x * x;
    const double n = std::max<std::size_t>(1, v.size());
    const double mean = sum / n;
    return std::make_pair(mean, v.size() > 1 ? std::sqrt(std::max(0.0, sq / n - mean * mean) / (n - 1)) : 0.0);
  };
  std::cout << std::fixed << std::setprecision(2);
  for (const std::string& path : sets) {
    int rollouts = 0;
    const std::vector<TruthRecord> records = LoadTruthSet(path, rollouts);
    const double half = rollouts / 2.0;
    // Per position: the real value under the set's policy, by half.
    std::vector<std::array<double, 2>> truth(records.size());
    std::vector<double> reference_products;
    std::vector<char> balanced(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
      const TruthRecord& r = records[i];
      double mass = 0.0;
      truth[i] = {0.0, 0.0};
      for (std::size_t c = 0; c < r.candidates.size(); ++c) {
        const double p = r.prior[static_cast<std::size_t>(r.candidates[c])];
        mass += p;
        for (int h = 0; h < 2; ++h) truth[i][static_cast<std::size_t>(h)] += p * r.wins[c][static_cast<std::size_t>(h)] / half;
      }
      truth[i][0] /= mass, truth[i][1] /= mass;
      const double v = r.reference_value;
      reference_products.push_back(1e4 * (v - truth[i][0]) * (v - truth[i][1]));
      balanced[i] = v >= 0.4 && v < 0.6;
    }
    const auto reference = mean_se(reference_products);
    std::cout << path << ": " << records.size() << " positions, " << rollouts << " playouts per move; the network it was made with: value error "
              << std::sqrt(std::max(0.0, reference.first)) << " points rms (squared " << reference.first << " +/- " << reference.second << ")\n";
    std::vector<double> first_products;  // the first listed network's, for paired differences
    for (const std::string& name : networks) {
      AzTorchEvaluator net(device, false);
      net.SetNetwork(std::make_shared<AzNet>(LoadAzNet(name, device)));
      std::vector<double> products, paired, products_balanced, gains;
      int differs = 0, outside = 0;
      AzEvalBatch batch;
      for (std::size_t first = 0; first < records.size(); first += 256) {
        const std::size_t last = std::min(records.size(), first + 256);
        batch.Clear();
        for (std::size_t i = first; i < last; ++i) {
          const TruthRecord& r = records[i];
          batch.observations.insert(batch.observations.end(), r.observation.begin(), r.observation.end());
          batch.row_offsets.push_back(static_cast<std::int32_t>(batch.action_ids.size()));
          for (const int action : r.legal) batch.action_ids.push_back(action);
          batch.counts.push_back(static_cast<std::int32_t>(r.legal.size()));
          batch.players.push_back(r.players);
          batch.states.push_back(nullptr);
        }
        net.Evaluate(batch);
        for (std::size_t i = first; i < last; ++i) {
          const TruthRecord& r = records[i];
          const double v = batch.values[(i - first) * kAzSeats];
          const double product = 1e4 * (v - truth[i][0]) * (v - truth[i][1]);
          products.push_back(product);
          paired.push_back(product - reference_products[i]);
          if (balanced[i]) products_balanced.push_back(product);
          const int offset = batch.row_offsets[i - first];
          int best = 0;
          for (int k = 1; k < static_cast<int>(r.legal.size()); ++k) {
            if (batch.logits[static_cast<std::size_t>(offset + k)] > batch.logits[static_cast<std::size_t>(offset + best)]) best = k;
          }
          if (best == r.candidates[0]) {
            gains.push_back(0.0);
            continue;
          }
          ++differs;
          const auto it = std::find(r.candidates.begin(), r.candidates.end(), best);
          if (it == r.candidates.end()) {
            ++outside;
            continue;
          }
          const std::size_t c = static_cast<std::size_t>(it - r.candidates.begin());
          gains.push_back(100.0 * ((r.wins[c][0] + r.wins[c][1]) - (r.wins[0][0] + r.wins[0][1])) / rollouts);
        }
      }
      const auto all = mean_se(products), pair = mean_se(paired), close = mean_se(products_balanced), gain = mean_se(gains);
      std::string against_first;
      if (first_products.empty()) {
        first_products = products;
      } else {
        std::vector<double> difference(products.size());
        for (std::size_t i = 0; i < products.size(); ++i) difference[i] = products[i] - first_products[i];
        const auto d = mean_se(difference);
        std::ostringstream text;
        text << std::fixed << std::setprecision(2) << "; against the first listed " << std::showpos << d.first << std::noshowpos << " +/- " << d.second;
        against_first = text.str();
      }
      std::cout << "  " << name.substr(name.find_last_of('/') + 1) << ": value error " << std::sqrt(std::max(0.0, all.first))
                << " points rms (squared " << all.first << " +/- " << all.second << "; against the set's network " << std::showpos
                << pair.first << std::noshowpos << " +/- " << pair.second << against_first << "; balanced positions "
                << std::sqrt(std::max(0.0, close.first)) << " rms); first choice differs in "
                << 100.0 * differs / std::max<std::size_t>(1, records.size()) << "% (" << outside
                << " not played out), real gain per decision " << std::showpos << gain.first << std::noshowpos << " +/- "
                << gain.second << "\n";
    }
  }
  return 0;
}

}  // namespace

int RunTruthCommand(int argc, char** argv) {
  std::string checkpoint, compiled, kind = "main", device_name = "auto", out_path;
  int positions_target = 200, candidates = 4, rollouts = 256, pool_size = 4000;
  float temperature = 1.0F;
  // --only-differ 1 (default): playouts only where a search's move is not the
  // policy's first choice, between those moves (cheap: what the search's
  // disagreements are worth). 0: the policy's top --candidates moves everywhere,
  // with the spread of their real values (how far the policy is from the best
  // of them). --keep caps the positions that get playouts.
  bool only_differ = true;
  int keep = 400;
  std::uint64_t seed = 1;
  AzGameConfig game_config;
  std::vector<TruthSearch> searches;
  // --other B.pt,C.pt: other networks judged like a search, by their policy
  // alone on the same positions (their first choice always gets playouts).
  std::vector<std::string> others;
  // --save-set F: keep the positions and their playouts; --load-set F,G with
  // --other: score networks against saved sets (no playouts, runs in seconds).
  std::string save_set;
  std::vector<std::string> load_sets;
  // --belief 1: playouts deal the opponent's hidden development cards by how
  // long they have been held (HeadsUpDevBelief), not uniformly. --opp-dev N:
  // only positions where the opponent holds at least N of them.
  bool belief = false;
  int opp_dev = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "checkpoint") checkpoint = value;
    else if (key == "compiled") compiled = value;
    else if (key == "kind") kind = value;
    else if (key == "device") device_name = value;
    else if (key == "out") out_path = value;
    else if (key == "positions") positions_target = std::stoi(value);
    else if (key == "candidates") candidates = std::stoi(value);
    else if (key == "rollouts") rollouts = std::stoi(value);
    else if (key == "pool") pool_size = std::stoi(value);
    else if (key == "temperature") temperature = std::stof(value);
    else if (key == "only-differ") only_differ = std::stoi(value) != 0;
    else if (key == "keep") keep = std::stoi(value);
    else if (key == "seed") seed = std::stoull(value);
    else if (key == "other") {
      std::stringstream stream(value);
      for (std::string part; std::getline(stream, part, ',');) others.push_back(part);
    }
    else if (key == "belief") belief = std::stoi(value) != 0;
    else if (key == "opp-dev") opp_dev = std::stoi(value);
    else if (key == "save-set") save_set = value;
    else if (key == "load-set") {
      std::stringstream stream(value);
      for (std::string part; std::getline(stream, part, ',');) load_sets.push_back(part);
    }
    else if (key == "players") game_config.players = std::stoi(value);
    else if (key == "trade") game_config.domestic_trade = std::stoi(value) != 0;
    else if (key == "vp-target") game_config.victory_target = std::stoi(value);
    else if (key == "discard-limit") game_config.discard_limit = std::stoi(value);
    else if (key == "friendly-robber") game_config.friendly_robber_vp = std::stoi(value);
    else if (key == "max-turns") game_config.max_turns = std::stoi(value);
    else if (key == "config") {
      // sims,considered,chance-values[,root-view]
      std::vector<std::string> parts;
      std::stringstream stream(value);
      for (std::string part; std::getline(stream, part, ',');) parts.push_back(part);
      if (parts.size() < 3) throw std::invalid_argument("--config sims,considered,chance-values[,root-view]");
      TruthSearch search;
      search.name = value;
      search.config = AzSearchConfig{.simulations = std::stoi(parts[0]), .max_considered = std::stoi(parts[1]), .c_scale = 0.5F,
                                     .gumbel_noise = false, .score_weight = 0.5F, .paired_rounds = true, .random_symmetry = true};
      search.config.chance_values = std::stoi(parts[2]) != 0;
      if (parts.size() > 3) search.config.root_view_values = std::stoi(parts[3]) != 0;
      // A fifth field P > 0: the search for play
      // (`play`, `bridge`) with P parallel leaves: win probability only,
      // the board as played, batches of at most 64.
      if (parts.size() > 4 && std::stoi(parts[4]) > 0) {
        search.config.score_weight = 0.0F;
        search.config.random_symmetry = false;
        search.config.max_batch = 64;
        search.config.parallel_leaves = std::stoi(parts[4]);
      }
      // A sixth field 1: hidden development cards dealt by turns held.
      if (parts.size() > 5 && std::stoi(parts[5]) != 0) search.config.dev_belief = &HeadsUpDevBelief();
      searches.push_back(std::move(search));
    } else throw std::invalid_argument("unknown az-truth option --" + key);
  }
  if (!load_sets.empty()) {
    const torch::Device set_device = device_name == "auto"
                                         ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                         : torch::Device(device_name);
    torch::NoGradGuard no_grad;
    return RunTruthSets(load_sets, others, set_device);
  }
  if (checkpoint.empty()) throw std::invalid_argument("az-truth needs --checkpoint");
  if (opp_dev > 0 && kind == "setup") throw std::invalid_argument("--opp-dev: no one holds development cards during setup");
  if (searches.empty()) {
    TruthSearch search;
    search.name = "256,16,0";
    search.config = AzSearchConfig{.simulations = 256, .max_considered = 16, .c_scale = 0.5F, .gumbel_noise = false,
                                   .score_weight = 0.5F, .paired_rounds = true, .random_symmetry = true};
    searches.push_back(std::move(search));
  }
  const torch::Device device = device_name == "auto"
                                   ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                   : torch::Device(device_name);
  torch::NoGradGuard no_grad;
  InferenceStream stream(device);
  AzTorchEvaluator evaluator(device, !compiled.empty());
  evaluator.SetNetwork(std::make_shared<AzNet>(LoadAzNet(checkpoint, device)));
  if (!compiled.empty()) evaluator.UseCompiled(compiled);

  // 1. Positions from games played by sampling the policy.
  const Phase wanted = kind == "setup" ? Phase::kSetupSettlement : kind == "robber" ? Phase::kMoveRobber : Phase::kMain;
  const double share = kind == "setup" ? 0.1 : kind == "robber" ? 0.08 : 0.01;
  std::vector<TruthPosition> chosen;
  FastRng rng(MixSeed(seed));
  std::vector<int> legal;
  {
    std::vector<GameState> games;
    for (int g = 0; g < 256; ++g) games.push_back(MakeAzGame(game_config, rng.NextU64() >> 11));
    AzEvalBatch batch;
    while (static_cast<int>(chosen.size()) < positions_target) {
      batch.Clear();
      for (GameState& s : games) {
        for (;;) {
          if (s.IsTerminal()) s = MakeAzGame(game_config, rng.NextU64() >> 11);
          if (s.IsChanceNode()) {
            s.ApplyRandomChance();
            continue;
          }
          s.LegalActions(legal);
          if (legal.size() > 1) break;
          s.ApplyAction(legal.front());
        }
        if (s.CurrentPhase() == wanted && legal.size() >= 3 && static_cast<int>(chosen.size()) < positions_target &&
            (opp_dev == 0 || s.Player((s.CurrentPlayer() + 1) % s.NumPlayers()).DevCount() >= opp_dev) && rng.Uniform01() < share) {
          TruthPosition position;
          position.state = s;
          position.mover = s.CurrentPlayer();
          position.legal = legal;
          chosen.push_back(std::move(position));
        }
        batch.Add(s, legal);
      }
      evaluator.Evaluate(batch);
      for (std::size_t g = 0; g < games.size(); ++g) {
        const int offset = batch.row_offsets[g], n = batch.counts[g];
        int best = 0;
        double best_score = -1e30;
        for (int k = 0; k < n; ++k) {
          const double score = batch.logits[static_cast<std::size_t>(offset + k)] - std::log(-std::log(rng.UniformOpen()));
          if (score > best_score) best_score = score, best = k;
        }
        games[g].ApplyAction(static_cast<int>(batch.action_ids[static_cast<std::size_t>(offset + best)]));
      }
    }
  }

  // 2. The searches under test, side by side.
  for (TruthSearch& search : searches) {
    std::vector<AzSearch> running(chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i) running[i].Begin(chosen[i].state, search.config, rng.NextU64());
    AzEvalBatch batch;
    std::vector<std::pair<std::size_t, int>> waiting;
    // A chunk of positions at a time: with parallel leaves every search asks
    // for up to max_batch rows a step.
    const std::size_t chunk = search.config.max_batch > 1 ? 128 : running.size();
    for (std::size_t first = 0; first < running.size(); first += chunk) {
      const std::size_t last = std::min(running.size(), first + chunk);
      for (;;) {
        batch.Clear();
        waiting.clear();
        for (std::size_t i = first; i < last; ++i) {
          if (running[i].Done()) continue;
          int request = -1;
          if (running[i].Step(batch, request) == AzSearch::Status::kNeedsEvaluation) waiting.emplace_back(i, request);
        }
        if (waiting.empty()) break;
        evaluator.Evaluate(batch);
        for (const auto& [i, request] : waiting) running[i].Deliver(batch, request);
      }
    }
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      search.selected.push_back(running[i].SelectedAction());
      search.improved.push_back(running[i].ImprovedPolicy());
      if (chosen[i].prior.empty()) chosen[i].prior = running[i].PriorPolicy();
    }
  }
  // The playing network's value of every position, in the orientation played.
  auto value_all = [&](AzEvaluator& net) {
    AzEvalBatch batch;
    for (std::size_t first = 0; first < chosen.size(); first += 512) {
      const std::size_t last = std::min(chosen.size(), first + 512);
      batch.Clear();
      for (std::size_t i = first; i < last; ++i) batch.Add(chosen[i].state, chosen[i].legal);
      net.Evaluate(batch);
      for (std::size_t i = first; i < last; ++i) chosen[i].values.push_back(batch.values[(i - first) * kAzSeats]);
    }
  };
  value_all(evaluator);
  std::vector<std::string> value_names{"the playing network"};
  for (const std::string& path : others) {
    TruthSearch judge;
    judge.name = "net:" + path.substr(path.find_last_of('/') + 1);
    AzTorchEvaluator other(device, false);
    other.SetNetwork(std::make_shared<AzNet>(LoadAzNet(path, device)));
    AzEvalBatch batch;
    for (std::size_t first = 0; first < chosen.size(); first += 512) {
      const std::size_t last = std::min(chosen.size(), first + 512);
      batch.Clear();
      for (std::size_t i = first; i < last; ++i) batch.Add(chosen[i].state, chosen[i].legal);
      other.Evaluate(batch);
      for (std::size_t i = first; i < last; ++i) {
        const int offset = batch.row_offsets[i - first], n = batch.counts[i - first];
        std::vector<float> policy(static_cast<std::size_t>(n));
        float top = -1e30F;
        for (int k = 0; k < n; ++k) top = std::max(top, batch.logits[static_cast<std::size_t>(offset + k)]);
        double total = 0.0;
        int best = 0;
        for (int k = 0; k < n; ++k) {
          policy[static_cast<std::size_t>(k)] = std::exp(batch.logits[static_cast<std::size_t>(offset + k)] - top);
          total += policy[static_cast<std::size_t>(k)];
          if (batch.logits[static_cast<std::size_t>(offset + k)] > batch.logits[static_cast<std::size_t>(offset + best)]) best = k;
        }
        for (float& p : policy) p = static_cast<float>(p / total);
        judge.selected.push_back(chosen[i].legal[static_cast<std::size_t>(best)]);
        judge.improved.push_back(std::move(policy));
      }
    }
    searches.push_back(std::move(judge));
    value_all(other);
    value_names.push_back(path.substr(path.find_last_of('/') + 1));
  }
  // Candidates: the policy's top moves and every search's choice.
  const std::size_t searched = chosen.size();
  std::vector<std::size_t> differing(searches.size(), 0);
  {
    // only_differ: keep the positions where some search overrules the policy.
    std::vector<TruthPosition> kept;
    std::vector<std::size_t> kept_index;
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      const TruthPosition& position = chosen[i];
      const int top = position.legal[static_cast<std::size_t>(
          std::max_element(position.prior.begin(), position.prior.end()) - position.prior.begin())];
      bool differs = false;
      for (std::size_t k = 0; k < searches.size(); ++k) {
        if (searches[k].selected[i] != top) ++differing[k], differs = true;
      }
      if ((differs || !only_differ) && static_cast<int>(kept.size()) < keep) {
        kept.push_back(position);
        kept_index.push_back(i);
      }
    }
    for (TruthSearch& search : searches) {
      std::vector<int> selected;
      std::vector<std::vector<float>> improved;
      for (const std::size_t i : kept_index) {
        selected.push_back(search.selected[i]);
        improved.push_back(search.improved[i]);
      }
      search.selected = std::move(selected);
      search.improved = std::move(improved);
    }
    chosen = std::move(kept);
  }
  for (std::size_t i = 0; i < chosen.size(); ++i) {
    TruthPosition& position = chosen[i];
    std::vector<int> order(position.legal.size());
    for (std::size_t k = 0; k < order.size(); ++k) order[k] = static_cast<int>(k);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return position.prior[static_cast<std::size_t>(a)] > position.prior[static_cast<std::size_t>(b)];
    });
    order.resize(std::min<std::size_t>(order.size(), static_cast<std::size_t>(only_differ ? 1 : candidates)));
    position.candidates = order;
    for (const TruthSearch& search : searches) {
      const int index = static_cast<int>(std::find(position.legal.begin(), position.legal.end(), search.selected[i]) - position.legal.begin());
      if (std::find(position.candidates.begin(), position.candidates.end(), index) == position.candidates.end()) {
        position.candidates.push_back(index);
      }
    }
    position.wins.assign(position.candidates.size(), {0.0, 0.0});
  }

  // 3. Playouts.
  std::vector<TruthTask> pool(static_cast<std::size_t>(pool_size));
  std::size_t next_position = 0;
  int next_candidate = 0, next_rollout = 0;
  auto load = [&](TruthTask& task) {
    if (next_position >= chosen.size()) {
      task.position = -1;
      return false;
    }
    const TruthPosition& position = chosen[next_position];
    task.position = static_cast<int>(next_position);
    task.candidate = next_candidate;
    task.rollout = next_rollout;
    // The same world, dice and sampling seeds for every candidate of a position.
    const std::uint64_t base = MixSeed(seed * 1000003ULL + next_position * 7919ULL + static_cast<std::uint64_t>(next_rollout) * 104729ULL);
    FastRng world_rng(base);
    task.state = position.state.SampleBeliefState(position.mover, world_rng, belief ? &HeadsUpDevBelief() : nullptr);
    task.dice = FastRng(MixSeed(base ^ 0xD1CEULL));
    task.pick = FastRng(MixSeed(base ^ 0x91C4ULL));
    task.state.ApplyAction(position.legal[static_cast<std::size_t>(position.candidates[static_cast<std::size_t>(next_candidate)])]);
    if (++next_candidate >= static_cast<int>(position.candidates.size())) {
      next_candidate = 0;
      if (++next_rollout >= rollouts) {
        next_rollout = 0;
        ++next_position;
      }
    }
    return true;
  };
  for (TruthTask& task : pool) load(task);
  AzEvalBatch batch;
  long long playouts = 0;
  for (;;) {
    batch.Clear();
    bool any = false;
    for (TruthTask& task : pool) {
      task.row = -1;
      while (task.position >= 0) {
        GameState& s = task.state;
        if (s.IsTerminal()) {
          TruthPosition& position = chosen[static_cast<std::size_t>(task.position)];
          position.wins[static_cast<std::size_t>(task.candidate)][static_cast<std::size_t>(task.rollout & 1)] +=
              s.Returns()[static_cast<std::size_t>(position.mover)];
          ++playouts;
          load(task);
          continue;
        }
        if (s.IsChanceNode()) {
          s.ApplyChance(GameState::SampleDice(task.dice));
          continue;
        }
        s.LegalActions(task.legal);
        if (task.legal.size() == 1) {
          s.ApplyAction(task.legal.front());
          continue;
        }
        task.row = batch.Add(s, task.legal);
        any = true;
        break;
      }
    }
    if (!any) break;
    evaluator.Evaluate(batch);
    for (TruthTask& task : pool) {
      if (task.row < 0) continue;
      const int offset = batch.row_offsets[static_cast<std::size_t>(task.row)], n = batch.counts[static_cast<std::size_t>(task.row)];
      int best = 0;
      double best_score = -1e30;
      for (int k = 0; k < n; ++k) {
        const double score = batch.logits[static_cast<std::size_t>(offset + k)] / temperature - std::log(-std::log(task.pick.UniformOpen()));
        if (score > best_score) best_score = score, best = k;
      }
      task.state.ApplyAction(task.legal[static_cast<std::size_t>(best)]);
    }
  }

  if (!save_set.empty()) {
    std::vector<TruthRecord> records;
    for (const TruthPosition& position : chosen) {
      TruthRecord r;
      r.turn = position.state.Turn();
      r.own_vp = position.state.PublicVictoryPoints(position.mover);
      r.opp_vp = position.state.PublicVictoryPoints((position.mover + 1) % position.state.NumPlayers());
      r.players = position.state.NumPlayers();
      r.setup = kind == "setup" ? 1 : 0;
      r.reference_value = position.values.empty() ? 0.0F : position.values[0];
      r.legal = position.legal;
      r.prior = position.prior;
      r.candidates = position.candidates;
      r.wins = position.wins;
      r.observation.resize(kAzObservationSize);
      position.state.EncodeObservation(position.mover, r.observation.data());
      records.push_back(std::move(r));
    }
    SaveTruthSet(save_set, records, rollouts);
  }

  // 4. Report.
  std::ofstream out;
  if (!out_path.empty()) {
    out.open(out_path);
    out << "position,turn,n_legal,candidate,action,prior,true_win";
    // Setup settlements: the spot's pips per resource and harbor (-1 none), and
    // what the mover and the opponent already produce.
    for (int res = 0; res < kNumResources; ++res) out << ",pips" << res;
    out << ",port";
    for (int res = 0; res < kNumResources; ++res) out << ",own" << res;
    for (int res = 0; res < kNumResources; ++res) out << ",opp" << res;
    for (const TruthSearch& search : searches) out << ",improved[" << search.name << "],selected[" << search.name << "]";
    // The mover's win probability by the playing network and each --other, and
    // the position's cards in play: development cards held by the mover and
    // the opponent, and both public VP.
    for (std::size_t k = 0; k < value_names.size(); ++k) out << ",value" << k;
    out << ",own_vp,opp_vp\n";
  }
  const double half = rollouts / 2.0;
  auto mean_se = [](const std::vector<double>& v) {
    double sum = 0, sq = 0;
    for (const double x : v) sum += x, sq += x * x;
    const double n = std::max<std::size_t>(1, v.size());
    const double mean = sum / n;
    return std::make_pair(mean, v.size() > 1 ? std::sqrt(std::max(0.0, sq / n - mean * mean) / (n - 1)) : 0.0);
  };
  std::vector<double> headroom, top_value;
  std::vector<std::vector<double>> select_gain(searches.size()), select_gain_differs(searches.size()), target_gain(searches.size());
  for (std::size_t i = 0; i < chosen.size(); ++i) {
    const TruthPosition& position = chosen[i];
    const std::size_t count = position.candidates.size();
    std::vector<double> value(count);
    for (std::size_t c = 0; c < count; ++c) value[c] = (position.wins[c][0] + position.wins[c][1]) / rollouts;
    top_value.push_back(100.0 * value[0]);
    // Best candidate by one half, scored on the other; both ways.
    double gain = 0.0;
    for (int h = 0; h < 2; ++h) {
      std::size_t best = 0;
      for (std::size_t c = 1; c < count; ++c) {
        if (position.wins[c][static_cast<std::size_t>(h)] > position.wins[best][static_cast<std::size_t>(h)]) best = c;
      }
      gain += 0.5 * (position.wins[best][static_cast<std::size_t>(1 - h)] - position.wins[0][static_cast<std::size_t>(1 - h)]) / half;
    }
    headroom.push_back(100.0 * gain);
    for (std::size_t k = 0; k < searches.size(); ++k) {
      const TruthSearch& search = searches[k];
      const int index = static_cast<int>(std::find(position.legal.begin(), position.legal.end(), search.selected[i]) - position.legal.begin());
      const std::size_t c = static_cast<std::size_t>(std::find(position.candidates.begin(), position.candidates.end(), index) - position.candidates.begin());
      const double g = 100.0 * (value[c] - value[0]);
      select_gain[k].push_back(g);
      if (c != 0) select_gain_differs[k].push_back(g);
      double prior_mass = 0, prior_value = 0, improved_mass = 0, improved_value = 0;
      for (std::size_t j = 0; j < count; ++j) {
        const auto a = static_cast<std::size_t>(position.candidates[j]);
        prior_mass += position.prior[a];
        prior_value += position.prior[a] * value[j];
        improved_mass += search.improved[i][a];
        improved_value += search.improved[i][a] * value[j];
      }
      target_gain[k].push_back(100.0 * (improved_value / std::max(1e-9, improved_mass) - prior_value / std::max(1e-9, prior_mass)));
    }
    if (out.is_open()) {
      for (std::size_t c = 0; c < count; ++c) {
        const auto a = static_cast<std::size_t>(position.candidates[c]);
        out << i << ',' << position.state.Turn() << ',' << position.legal.size() << ',' << c << ','
            << ActionName(position.legal[a]) << ',' << position.prior[a] << ',' << value[c];
        {
          const int action = position.legal[a];
          const bool spot = action >= kActSettlement && action < kActSettlement + kNumVertices;
          for (int res = 0; res < kNumResources; ++res) out << ',' << (spot ? position.state.VertexPips(action - kActSettlement, res) : 0);
          out << ',' << (spot ? position.state.VertexPort(action - kActSettlement) : -1);
          std::array<int, kNumResources> own{}, opp{};
          for (int v = 0; v < kNumVertices; ++v) {
            const int owner = position.state.VertexOwner(v);
            if (owner < 0) continue;
            for (int res = 0; res < kNumResources; ++res) {
              (owner == position.mover ? own : opp)[static_cast<std::size_t>(res)] += position.state.VertexPips(v, res);
            }
          }
          for (const int x : own) out << ',' << x;
          for (const int x : opp) out << ',' << x;
        }
        for (const TruthSearch& search : searches) {
          out << ',' << search.improved[i][a] << ',' << (search.selected[i] == position.legal[a] ? 1 : 0);
        }
        for (const float v : position.values) out << ',' << v;
        out << ',' << position.state.PublicVictoryPoints(position.mover) << ','
            << position.state.PublicVictoryPoints(1 - position.mover) << "\n";
      }
    }
  }
  std::cout << std::fixed << std::setprecision(2);
  const auto top = mean_se(top_value);
  const auto room = mean_se(headroom);
  std::cout << "az-truth " << kind << ": " << searched << " positions searched, " << chosen.size() << " with playouts, "
            << playouts << " playouts (" << rollouts << " per candidate); the policy's first choice wins " << top.first << "%\n";
  if (!only_differ) {
    std::cout << "  best candidate by half the playouts, scored on the other half: +" << room.first << " +/- " << room.second
              << " points over the policy's first choice\n";
    // Value error against the playouts: the position's real value is the
    // candidates' playout results weighted by the policy; the product of the
    // errors against the two halves has no playout noise in expectation.
    double covered = 0.0;
    std::vector<std::vector<double>> products(value_names.size()), plain(value_names.size());
    for (const TruthPosition& position : chosen) {
      double mass = 0.0, truth[2] = {0.0, 0.0};
      for (std::size_t c = 0; c < position.candidates.size(); ++c) {
        const double p = position.prior[static_cast<std::size_t>(position.candidates[c])];
        mass += p;
        for (int h = 0; h < 2; ++h) truth[h] += p * position.wins[c][static_cast<std::size_t>(h)] / half;
      }
      covered += mass / chosen.size();
      for (std::size_t k = 0; k < value_names.size(); ++k) {
        const double v = position.values[k];
        products[k].push_back(1e4 * (v - truth[0] / mass) * (v - truth[1] / mass));
        plain[k].push_back(100.0 * (v - 0.5 * (truth[0] + truth[1]) / mass));
      }
    }
    for (std::size_t k = 0; k < value_names.size(); ++k) {
      const auto square = mean_se(products[k]);
      const auto bias = mean_se(plain[k]);
      std::cout << "  value of " << value_names[k] << " against the playouts: error " << std::sqrt(std::max(0.0, square.first))
                << " points rms (squared " << square.first << " +/- " << square.second << "), mean " << bias.first << " +/- "
                << bias.second << "; candidates cover " << 100.0 * covered << "% of the policy\n";
    }
    // Per rank: the real gap to the first choice. Its mean, and its spread
    // across positions from the covariance of the two halves (playout noise is
    // independent between halves, the real gap is shared).
    for (int rank = 1; rank < candidates; ++rank) {
      std::vector<double> a, b;
      for (const TruthPosition& position : chosen) {
        if (static_cast<int>(position.candidates.size()) <= rank) continue;
        const auto r = static_cast<std::size_t>(rank);
        a.push_back(100.0 * (position.wins[r][0] - position.wins[0][0]) / half);
        b.push_back(100.0 * (position.wins[r][1] - position.wins[0][1]) / half);
      }
      if (a.size() < 3) continue;
      double ma = 0, mb = 0, cov = 0;
      for (std::size_t i = 0; i < a.size(); ++i) ma += a[i], mb += b[i];
      ma /= a.size(), mb /= a.size();
      std::vector<double> both;
      for (std::size_t i = 0; i < a.size(); ++i) {
        cov += (a[i] - ma) * (b[i] - mb);
        both.push_back(0.5 * (a[i] + b[i]));
      }
      cov /= (a.size() - 1);
      const auto gap = mean_se(both);
      const double spread = cov > 0 ? std::sqrt(cov) : 0.0;
      // A perfect judge picking between the first choice and this one gains E[max(gap, 0)].
      double oracle = 0.0;
      if (spread > 0) {
        const double z = gap.first / spread;
        oracle = spread * std::exp(-0.5 * z * z) / std::sqrt(2 * M_PI) + gap.first * 0.5 * std::erfc(-z / std::sqrt(2.0));
      }
      std::cout << "  choice " << rank + 1 << " vs the first: real gap " << gap.first << " +/- " << gap.second
                << " points on average, spread across positions " << spread << " (covariance " << cov
                << "); a perfect judge between the two gains " << oracle << "\n";
    }
  }
  for (std::size_t k = 0; k < searches.size(); ++k) {
    const auto all = mean_se(select_gain[k]);
    const auto differs = mean_se(select_gain_differs[k]);
    const auto target = mean_se(target_gain[k]);
    const double share = 100.0 * differing[k] / std::max<std::size_t>(1, searched);
    std::cout << "  search " << searches[k].name << ": overrules the policy in " << share << "% of positions; there its move really gains "
              << differs.first << " +/- " << differs.second << " points (" << select_gain_differs[k].size()
              << " positions), i.e. " << share * differs.first / 100.0 << " per decision; its training target gains "
              << target.first << " +/- " << target.second << " on the positions with playouts\n";
    (void)all;
  }
  return 0;
}

}  // namespace catan_ai
