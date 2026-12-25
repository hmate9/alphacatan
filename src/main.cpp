#include <exception>
#include <iostream>
#include <string>

#include "catan/board.hpp"
#include "catan/json.hpp"
#include "catan/library.hpp"

#ifdef CATAN_ENABLE_TORCH
#include "catan/az_trainer.hpp"
#endif

namespace {

void Usage() {
  std::cout << "usage: catan_agent <command> [--option value ...]\n"
               "  az-train   train with AlphaZero self-play (see docs/training.md)\n"
               "  az-eval    --checkpoint A.pt --opponent heuristic|random|self|az:B.pt [--search tree|rollouts] [--opponent-search ...] [--sims N]\n"
               "  az-compare --a A.pt --b B.pt [--duel 1]   which decisions make A better than B\n"
               "  az-bench   self-play and learner throughput\n"
               "  watch      --agent heuristic|az:A.pt [--agent ...] [--search auto|rollouts|tree] [--sims N] [--verbose]\n"
               "  play       --opponent az:A.pt [--search auto|rollouts|tree] [--sims N] [--seconds 10] [--seat 0]   (play in the terminal)\n"
               "  bridge     --checkpoint A.pt [--search auto|rollouts|tree] [--sims N] [--seconds 10]   (snapshot-per-line move server, see tools/catanatron_bridge.py)\n"
               "  az-library     self-play library of full replays (see src/az_library.cpp)\n"
               "  library-export replay a library into analysis tables\n"
               "  az-position --checkpoint A.pt --snapshot S.json [--observer 0] [--playouts 2000]   (study one position)\n"
               "  az-targets --checkpoint A.pt [--positions 300] [--config sims,considered,c-scale,q-prior ...]   (how much the search target improves on the policy)\n"
               "  az-calibration --library DIR   network win predictions vs outcomes (CSV)\n"
               "  topology   board topology as JSON\n"
               "az-train, az-eval, watch and play take --duel for the 1v1 rules.\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    Usage();
    return 1;
  }
  const std::string command = argv[1];
  try {
    if (command == "topology") {
      // Board topology as JSON, for bridges to other engines.
      using catan_ai::JsonValue;
      const auto& b = catan_ai::Board();
      JsonValue::Array hexes, edges, ports;
      for (int h = 0; h < catan_ai::kNumHexes; ++h) {
        JsonValue::Array corners;
        for (const int v : b.hex_vertices[static_cast<std::size_t>(h)]) corners.emplace_back(v);
        hexes.emplace_back(JsonValue::Object{{"q", b.hex_coord[static_cast<std::size_t>(h)][0]},
                                             {"r", b.hex_coord[static_cast<std::size_t>(h)][1]},
                                             {"corners", corners}});
      }
      for (int e = 0; e < catan_ai::kNumEdges; ++e) {
        edges.emplace_back(JsonValue::Array{b.edge_vertices[static_cast<std::size_t>(e)][0],
                                            b.edge_vertices[static_cast<std::size_t>(e)][1]});
      }
      for (const int e : b.port_edges) ports.emplace_back(e);
      std::cout << JsonValue(JsonValue::Object{{"hexes", hexes}, {"edges", edges}, {"portEdges", ports}}).Dump() << "\n";
      return 0;
    }
    if (command == "library-export") return catan_ai::RunLibraryExportCommand(argc, argv);
#ifdef CATAN_ENABLE_TORCH
    if (command == "az-train") return catan_ai::RunAzTrainCommand(argc, argv);
    if (command == "az-eval") return catan_ai::RunAzEvalCommand(argc, argv);
    if (command == "az-bench") return catan_ai::RunAzBenchCommand(argc, argv);
    if (command == "watch") return catan_ai::RunWatchCommand(argc, argv);
    if (command == "play") return catan_ai::RunPlayCommand(argc, argv);
    if (command == "bridge") return catan_ai::RunBridgeCommand(argc, argv);
    if (command == "az-dump") return catan_ai::RunDumpCommand(argc, argv);
    if (command == "az-init") return catan_ai::RunInitCommand(argc, argv);
    if (command == "az-explain") return catan_ai::RunExplainCommand(argc, argv);
    if (command == "az-position") return catan_ai::RunPositionCommand(argc, argv);
    if (command == "az-targets") return catan_ai::RunTargetsCommand(argc, argv);
    if (command == "az-library") return catan_ai::RunLibraryCommand(argc, argv);
    if (command == "az-calibration") return catan_ai::RunCalibrationCommand(argc, argv);
    if (command == "az-diag") return catan_ai::RunDiagCommand(argc, argv);
    if (command == "az-truth") return catan_ai::RunTruthCommand(argc, argv);
    if (command == "az-belief") return catan_ai::RunBeliefCommand(argc, argv);
    if (command == "az-compare") return catan_ai::RunCompareCommand(argc, argv);
    if (command == "az-deepen") return catan_ai::RunDeepenCommand(argc, argv);
    if (command == "az-noise") return catan_ai::RunNoiseCommand(argc, argv);
#endif
    Usage();
    return 1;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
