// Calibration of the network's win prediction: replays a self-play library
// (az-library) and, at the start of every turn, asks the network for every
// player's win probability from each seat's own point of view (the
// observation that seat sees, hidden cards included), then pairs each
// prediction with the game's outcome.
//
//   catan_agent az-calibration --library runs/calibration [--checkpoint runs/calibration/model.pt]
//       [--out runs/calibration/calibration.csv] [--device auto]
//
// One CSV row per game, turn, observer and player:
//   game,turn,observer,player,predicted,won,vp,observer_vp_lead
// `predicted` is the network's win probability for `player` as `observer`
// sees it; `won` is 1 for the winner (truncated games without a single winner
// are skipped).

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "catan/az_network.hpp"
#include "catan/az_search.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/game.hpp"
#include "catan/json.hpp"

namespace catan_ai {
namespace fs = std::filesystem;

namespace {

std::vector<int> Ints(const JsonValue::Object& o, const std::string& key) {
  std::vector<int> out;
  const auto it = o.find(key);
  if (it == o.end()) return out;
  for (const auto& item : JsonArrayAt(it->second, key)) {
    const auto* v = std::get_if<double>(&item.storage());
    out.push_back(v ? static_cast<int>(*v) : -1);
  }
  return out;
}

struct Sample {
  long long game;
  int turn, observer, n;
  std::array<int, kMaxPlayers> vp;
};

}  // namespace

int RunCalibrationCommand(int argc, char** argv) {
  std::string library = "runs/calibration", checkpoint, out_path, device_name = "auto";
  // --dump-observations FILE: also writes the turn player's observation at
  // turn starts (every turn up to 8, then every third) as binary records
  // {int32 game, turn, observer, winner seat relative to the observer; fp16 observation},
  // for training value heads on outcomes outside the trainer.
  std::string dump_path;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = std::string(argv[i]).substr(2), value = argv[i + 1];
    if (key == "library") library = value;
    else if (key == "checkpoint") checkpoint = value;
    else if (key == "out") out_path = value;
    else if (key == "device") device_name = value;
    else if (key == "dump-observations") dump_path = value;
    else throw std::invalid_argument("unknown az-calibration option --" + key);
  }
  const fs::path dir(library);
  if (checkpoint.empty()) checkpoint = (dir / "model.pt").string();
  if (out_path.empty()) out_path = (dir / "calibration.csv").string();
  const torch::Device device = device_name == "auto"
                                   ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                   : torch::Device(device_name);
  JsonValue metadata;
  auto net = std::make_shared<AzNet>(LoadAzNet(checkpoint, device, &metadata));
  AzTorchEvaluator evaluator(device, false);
  evaluator.SetNetwork(net);

  GameConfig base;
  base.players = 4;
  base.max_turns = 400;
  base.domestic_trade = true;
  const auto manifest = ParseJson(ReadTextFile((dir / "manifest.json").string()));
  if (manifest) {
    const auto& m = JsonObjectAt(*manifest, "manifest");
    if (JsonNumber(m, "rules", 1) != kRulesVersion) throw std::runtime_error("library from another rules version");
    const auto& game = JsonObjectAt(m.at("game"), "game");
    base.players = static_cast<int>(JsonNumber(game, "players", 4));
    base.max_turns = static_cast<int>(JsonNumber(game, "maxTurns", 400));
    base.bonus_vp = static_cast<int>(JsonNumber(game, "bonusVp", 0));
    base.domestic_trade = JsonBool(game, "domesticTrade", true);
    base.victory_target = static_cast<int>(JsonNumber(game, "victoryTarget", kVictoryTarget));
    base.discard_limit = static_cast<int>(JsonNumber(game, "discardLimit", kDiscardLimit));
    base.friendly_robber_vp = static_cast<int>(JsonNumber(game, "friendlyRobberVp", 0));
  }

  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    const auto name = entry.path().filename().string();
    if (name.rfind("games_", 0) == 0 && entry.path().extension() == ".jsonl") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());

  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("cannot write " + out_path);
  out << "game,turn,observer,player,predicted,won,vp,observer_vp_lead\n";
  std::ofstream dump;
  if (!dump_path.empty()) {
    dump.open(dump_path, std::ios::binary);
    if (!dump) throw std::runtime_error("cannot write " + dump_path);
  }
  long long games = 0, skipped = 0, rows = 0;
  for (const auto& file : files) {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      const auto parsed = ParseJson(line);
      if (!parsed) { ++skipped; continue; }
      const auto& record = JsonObjectAt(*parsed, "game");
      GameConfig config = base;
      config.seed = static_cast<std::uint64_t>(JsonNumber(record, "seed", 0));
      const long long id = static_cast<long long>(JsonNumber(record, "id", -1));
      const auto actions = Ints(record, "actions");
      GameState s(config);
      const int n = s.NumPlayers();
      // Every turn start (the turn player before rolling), seen by each seat.
      std::vector<GameState> states;
      std::vector<Sample> samples;
      int last_turn = -1;
      bool ok = true;
      auto sample = [&]() {
        if (s.CurrentPhase() != Phase::kPreRoll || s.Turn() == last_turn) return;
        last_turn = s.Turn();
        states.push_back(s);
        Sample x{id, s.Turn(), 0, n, {}};
        for (int p = 0; p < n; ++p) x.vp[static_cast<std::size_t>(p)] = s.VictoryPoints(p);
        samples.push_back(x);
      };
      for (const int action : actions) {
        sample();
        if (s.IsTerminal() || s.IsChanceNode() || !s.IsLegal(action)) { ok = false; break; }
        s.ApplyAction(action);
        while (s.IsChanceNode()) s.ApplyRandomChance();
      }
      const int winner = s.IsTerminal() ? s.Winner() : -1;
      if (!ok || winner < 0 || winner != static_cast<int>(JsonNumber(record, "winner", -9))) { ++skipped; continue; }
      ++games;
      // Evaluate in batches: each turn start once per observer.
      constexpr std::size_t kBatch = 512;
      std::vector<std::pair<std::size_t, int>> pending;  // (sample, observer)
      AzEvalBatch batch;
      auto flush = [&]() {
        if (pending.empty()) return;
        evaluator.Evaluate(batch);
        for (std::size_t b = 0; b < pending.size(); ++b) {
          const auto [k, observer] = pending[b];
          const Sample& x = samples[k];
          int best_other = 0;
          for (int p = 0; p < n; ++p) if (p != observer) best_other = std::max(best_other, x.vp[static_cast<std::size_t>(p)]);
          for (int rel = 0; rel < n; ++rel) {
            const int p = (observer + rel) % n;
            out << x.game << ',' << x.turn << ',' << observer << ',' << p << ',' << std::fixed << std::setprecision(4)
                << batch.values[b * kAzSeats + static_cast<std::size_t>(rel)] << ',' << (p == winner ? 1 : 0) << ','
                << x.vp[static_cast<std::size_t>(p)] << ',' << x.vp[static_cast<std::size_t>(observer)] - best_other << '\n';
            ++rows;
          }
        }
        pending.clear();
        batch.Clear();
      };
      for (std::size_t k = 0; dump.is_open() && k < states.size(); ++k) {
        const GameState& st = states[k];
        if (st.Turn() > 8 && st.Turn() % 3 != 0) continue;
        const int observer = st.CurrentPlayer();
        const std::int32_t header[4] = {static_cast<std::int32_t>(id), st.Turn(), observer, (winner - observer + n) % n};
        std::vector<float> obs(kAzObservationSize);
        st.EncodeObservation(observer, obs.data());
        std::vector<std::uint16_t> half(obs.size());
        for (std::size_t i = 0; i < obs.size(); ++i) half[i] = AzFloatToHalf(obs[i]);
        dump.write(reinterpret_cast<const char*>(header), sizeof(header));
        dump.write(reinterpret_cast<const char*>(half.data()), static_cast<std::streamsize>(half.size() * sizeof(std::uint16_t)));
      }
      for (std::size_t k = 0; k < states.size(); ++k) {
        const GameState& st = states[k];
        const auto legal = st.LegalActions();
        for (int observer = 0; observer < n; ++observer) {
          // AzEvalBatch::Add encodes the current player's view; re-encode for this observer.
          const int index = batch.Add(st, legal);
          st.EncodeObservation(observer, batch.observations.data() + static_cast<std::size_t>(index) * kAzObservationSize);
          pending.emplace_back(k, observer);
          if (pending.size() >= kBatch) flush();
        }
      }
      flush();
    }
  }
  out.close();
  if (!out) throw std::runtime_error("failed writing " + out_path);
  std::cout << "calibration: " << games << " games, " << rows << " predictions -> " << out_path << " (" << skipped
            << " records skipped)\n";
  return 0;
}

}  // namespace catan_ai
