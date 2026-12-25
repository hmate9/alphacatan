// Self-play library: games between four copies of one network, saved as full
// replays for later analysis (tools/library_*.py, `catan_agent library-export`).
//
//   catan_agent az-library --checkpoint models/4p/checkpoint.pt \
//       --compiled-model runs/alphazero/compiled/model.pt2 --out runs/library --games 5000
//
// Each game is one JSON line in <out>/games_NNNNN.jsonl:
//   {"id":7,"seed":...,"winner":2,"turns":71,"truncated":false,"vp":[..],
//    "actions":[...],            every action in order (dice are replayed from the seed)
//    "value":[...],              mover's network win probability per action, permille (-1: forced)
//    "search":[...]}             mover's searched value of the chosen action, permille (-1: forced)
// Replaying `actions` on GameState(seed) with the manifest's game config
// reproduces the game exactly. Resumable: rerunning continues after the
// highest saved id; Ctrl-C finishes the games in progress and stops.
//
// --snapshot S.json starts every game from that position instead (snapshot
// format in src/snapshot.cpp, seat 0 as the observer): each game samples the
// hidden cards and the dice from its own seed. Such replays start from the
// snapshot, not from GameState(seed).

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

#include "catan/az_network.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/az_trainer.hpp"
#include "catan/json.hpp"

namespace catan_ai {
namespace fs = std::filesystem;

namespace {

std::atomic<int> g_library_stop{0};
void HandleLibraryInterrupt(int) {
  if (++g_library_stop >= 3) std::_Exit(130);
}

struct LibraryOptions {
  std::string checkpoint = "models/4p/checkpoint.pt";
  std::string compiled;
  std::string snapshot;
  std::string out = "runs/library";
  std::string device = "auto";
  std::int64_t games = 100000;
  int workers = 12;
  int concurrent = 128;
  int sims = 32;
  int small_sims = 16;
  int considered = 16;
  bool noise = false;
  std::uint64_t seed = 20261121;
  int shard = 1000;
};

struct LibraryGame {
  std::int64_t id = 0;
  std::uint64_t seed = 0;
  GameState state;
  AzSearch search;
  FastRng rng{1};
  bool searching = false;
  int request = -1;
  std::vector<int> actions, value, searched;
};

std::int64_t MaxSavedId(const fs::path& dir) {
  std::int64_t best = -1;
  if (!fs::exists(dir)) return best;
  for (const auto& entry : fs::directory_iterator(dir)) {
    const auto name = entry.path().filename().string();
    if (name.rfind("games_", 0) != 0 || entry.path().extension() != ".jsonl") continue;
    std::ifstream in(entry.path());
    std::string line;
    while (std::getline(in, line)) {
      long long id = -1;
      if (std::sscanf(line.c_str(), "{\"id\":%lld", &id) == 1) best = std::max<std::int64_t>(best, id);
    }
  }
  return best;
}

std::string GameLine(const LibraryGame& game) {
  std::ostringstream out;
  const GameState& s = game.state;
  out << "{\"id\":" << game.id << ",\"seed\":" << game.seed << ",\"winner\":" << s.Winner() << ",\"turns\":" << s.Turn()
      << ",\"truncated\":" << (s.Truncated() ? "true" : "false") << ",\"vp\":[";
  for (int p = 0; p < s.NumPlayers(); ++p) out << (p ? "," : "") << s.VictoryPoints(p);
  const auto list = [&](const char* name, const std::vector<int>& values) {
    out << "],\"" << name << "\":[";
    for (std::size_t i = 0; i < values.size(); ++i) out << (i ? "," : "") << values[i];
  };
  list("actions", game.actions);
  list("value", game.value);
  list("search", game.searched);
  out << "]}";
  return out.str();
}

}  // namespace

int RunLibraryCommand(int argc, char** argv) {
  LibraryOptions o;
  for (int i = 2; i < argc; i += 2) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0 || i + 1 >= argc) throw std::invalid_argument("usage: az-library --key value ...");
    key = key.substr(2);
    const std::string value = argv[i + 1];
    if (key == "checkpoint") o.checkpoint = value;
    else if (key == "compiled-model") o.compiled = value;
    else if (key == "snapshot") o.snapshot = value;
    else if (key == "out") o.out = value;
    else if (key == "device") o.device = value;
    else if (key == "games") o.games = std::stoll(value);
    else if (key == "workers") o.workers = std::stoi(value);
    else if (key == "concurrent") o.concurrent = std::stoi(value);
    else if (key == "sims") o.sims = std::stoi(value);
    else if (key == "small-sims") o.small_sims = std::stoi(value);
    else if (key == "considered") o.considered = std::stoi(value);
    else if (key == "noise") o.noise = value != "0";
    else if (key == "seed") o.seed = std::stoull(value);
    else if (key == "shard") o.shard = std::stoi(value);
    else throw std::invalid_argument("unknown az-library option --" + key);
  }
  const fs::path out(o.out);
  fs::create_directories(out);
  const torch::Device device = o.device == "auto" ? (torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU))
                                                  : torch::Device(o.device);

  // The network, snapshotted next to the games so the library stays self-describing.
  const fs::path model = out / "model.pt";
  if (!fs::exists(model)) {
    fs::copy_file(o.checkpoint, model);
    fs::copy_file(o.checkpoint + ".json", model.string() + ".json");
  }
  JsonValue metadata;
  auto net = std::make_shared<AzNet>(LoadAzNet(model, device, &metadata));
  std::optional<GameState> start_position;
  if (!o.snapshot.empty()) {
    const auto parsed = ParseJson(ReadTextFile(o.snapshot));
    if (!parsed) throw std::invalid_argument(o.snapshot + " is not JSON");
    start_position = GameState::FromSnapshot(*parsed, 0);
    fs::copy_file(o.snapshot, out / "snapshot.json", fs::copy_options::overwrite_existing);
  }
  const fs::path manifest = out / "manifest.json";
  if (fs::exists(manifest)) {
    const auto existing = ParseJson(ReadTextFile(manifest.string()));
    if (!existing || JsonNumber(JsonObjectAt(*existing, "manifest"), "rules", 1) != kRulesVersion) {
      throw std::runtime_error(out.string() + " holds games from another rules version; use a new --out");
    }
  } else {
    const auto& meta = JsonObjectAt(metadata, "metadata");
    JsonValue step = meta.count("step") ? JsonValue(JsonNumber(meta, "step", 0)) : JsonValue(nullptr);
    WriteTextFile(manifest.string(), JsonValue(JsonValue::Object{
        {"rules", kRulesVersion}, {"checkpoint", o.checkpoint}, {"step", step}, {"model", "model.pt"},
        // The rules of the starting position (a snapshot can set them).
        {"game", JsonValue::Object{{"players", start_position ? start_position->NumPlayers() : 4},
                                   {"maxTurns", start_position ? start_position->MaxTurns() : 400}, {"bonusVp", 0},
                                   {"domesticTrade", start_position ? start_position->DomesticTrade() : true},
                                   {"victoryTarget", start_position ? start_position->VictoryTarget() : kVictoryTarget},
                                   {"discardLimit", start_position ? start_position->DiscardLimit() : kDiscardLimit},
                                   {"friendlyRobberVp", start_position ? start_position->FriendlyRobberVp() : 0}}},
        {"search", JsonValue::Object{{"simulations", o.sims}, {"smallDecisionSimulations", o.small_sims},
                                     {"maxConsidered", o.considered}, {"gumbelNoise", o.noise}, {"scoreWeight", 0.5},
                                     {"cScale", 0.5}, {"cVisit", 50}}},
        {"seed", static_cast<double>(o.seed)},
        {"snapshot", o.snapshot.empty() ? JsonValue(nullptr) : JsonValue("snapshot.json")},
        {"format", "games_NNNNN.jsonl: one game per line; replay actions on GameState(seed) with the game config"}}).Dump() + "\n");
  }

  const std::int64_t first = MaxSavedId(out) + 1;
  if (first >= o.games) {
    std::cout << "library already has " << first << " games (target " << o.games << ")\n";
    return 0;
  }
  std::cout << "self-play library " << out.string() << ": games " << first << ".." << o.games - 1 << ", " << o.workers
            << " workers x " << o.concurrent << " games, " << o.sims << " sims (" << o.small_sims << " for small decisions)"
            << (o.compiled.empty() ? ", eager" : ", compiled") << std::endl;

  std::signal(SIGINT, HandleLibraryInterrupt);
  std::signal(SIGTERM, HandleLibraryInterrupt);
  std::atomic<std::int64_t> next{first};
  std::atomic<std::int64_t> done{0};
  std::atomic<std::int64_t> positions{0};
  std::mutex write_mutex;
  std::string error;
  const auto write_game = [&](const LibraryGame& game) {
    const std::string line = GameLine(game);
    std::lock_guard<std::mutex> lock(write_mutex);
    char name[32];
    std::snprintf(name, sizeof(name), "games_%05lld.jsonl", static_cast<long long>(game.id / o.shard));
    std::ofstream file(out / name, std::ios::app);
    file << line << '\n';
  };

  AzGameConfig game_config;
  game_config.players = 4;
  const AzSearchConfig base{.simulations = o.sims, .max_considered = o.considered, .c_visit = 50.0F, .c_scale = 0.5F,
                            .gumbel_noise = o.noise, .score_weight = 0.5F};
  const auto worker = [&](int index) {
    try {
      AzTorchEvaluator evaluator(device, true);
      if (o.compiled.empty()) {
        evaluator.SetNetwork(std::make_shared<AzNet>(CloneAzNet(*net, device)));
      } else {
        evaluator.SetNetwork(net);
        evaluator.UseCompiled(o.compiled);
      }
      std::vector<LibraryGame> active;
      AzEvalBatch batch;
      std::vector<int> waiting, legal;
      FastRng seeds(MixSeed(o.seed ^ (0x9E37ULL * static_cast<std::uint64_t>(index + 1))));
      while (true) {
        while (!g_library_stop && active.size() < static_cast<std::size_t>(o.concurrent)) {
          const std::int64_t id = next.fetch_add(1);
          if (id >= o.games) break;
          LibraryGame game;
          game.id = id;
          // 53 bits: seeds survive JSON (doubles) exactly.
          game.seed = MixSeed(o.seed * 1000003ULL + static_cast<std::uint64_t>(id)) >> 11;
          if (start_position) {
            FastRng world(MixSeed(game.seed ^ 0x5A5AULL));
            game.state = start_position->SampleBeliefState(0, world);
          } else {
            game.state = MakeAzGame(game_config, game.seed);
          }
          game.rng = FastRng(MixSeed(game.seed ^ 0xA5A5ULL));
          active.push_back(std::move(game));
        }
        if (active.empty()) break;
        batch.Clear();
        waiting.clear();
        for (std::size_t g = 0; g < active.size(); ++g) {
          LibraryGame& game = active[g];
          while (!game.state.IsTerminal()) {
            if (game.state.IsChanceNode()) {
              game.state.ApplyRandomChance();
              continue;
            }
            if (!game.searching) {
              game.state.LegalActions(legal);
              if (legal.size() == 1) {
                game.actions.push_back(legal.front());
                game.value.push_back(-1);
                game.searched.push_back(-1);
                game.state.ApplyAction(legal.front());
                continue;
              }
              AzSearchConfig config = base;
              if (legal.size() <= 3 && o.small_sims > 0) config.simulations = std::min(config.simulations, o.small_sims);
              game.search.Begin(game.state, config, game.rng.NextU64());
              game.searching = true;
            }
            int request = -1;
            if (game.search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
              game.request = request;
              waiting.push_back(static_cast<int>(g));
              break;
            }
            const int action = game.search.SelectedAction();
            const int mover = game.search.RootPlayer();
            game.actions.push_back(action);
            game.value.push_back(static_cast<int>(std::lround(1000 * game.search.RootNetworkValue())));
            game.searched.push_back(static_cast<int>(std::lround(1000 * game.search.RootSelectedValues()[static_cast<std::size_t>(mover)])));
            game.state.ApplyAction(action);
            game.searching = false;
            positions.fetch_add(1);
          }
        }
        if (batch.Size() > 0) evaluator.Evaluate(batch);
        for (const int g : waiting) active[static_cast<std::size_t>(g)].search.Deliver(batch, active[static_cast<std::size_t>(g)].request);
        std::vector<LibraryGame> still;
        still.reserve(active.size());
        for (auto& game : active) {
          if (game.state.IsTerminal()) {
            write_game(game);
            done.fetch_add(1);
          } else {
            still.push_back(std::move(game));
          }
        }
        active.swap(still);
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(write_mutex);
      error = e.what();
      g_library_stop = 1;
    }
  };

  const auto start = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  for (int w = 0; w < o.workers; ++w) threads.emplace_back(worker, w);
  std::atomic<bool> finished{false};
  std::thread reporter([&] {
    auto last = std::chrono::steady_clock::now();
    while (!finished) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (std::chrono::steady_clock::now() - last < std::chrono::seconds(30) && !finished) continue;
      last = std::chrono::steady_clock::now();
      const double hours = std::chrono::duration<double>(last - start).count() / 3600.0;
      const auto n = done.load();
      const double rate = hours > 0 ? static_cast<double>(n) / hours : 0.0;
      const double left = rate > 0 ? static_cast<double>(o.games - first - n) / rate : 0.0;
      std::cout << "  " << first + n << " games (" << std::fixed << std::setprecision(0) << rate << "/h, "
                << static_cast<double>(positions.load()) / std::max(1e-9, hours * 3600.0) << " searches/s), about "
                << std::setprecision(1) << left << " h left" << (g_library_stop ? "  [stopping]" : "") << std::endl;
    }
  });
  for (auto& t : threads) t.join();
  finished = true;
  reporter.join();
  if (!error.empty()) {
    std::cerr << "error: " << error << std::endl;
    return 1;
  }
  std::cout << "saved " << done.load() << " games; library has " << MaxSavedId(out) + 1 << " ids" << std::endl;
  return 0;
}

}  // namespace catan_ai
