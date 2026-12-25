// The engine side of tools/onnx_library.py: many games at once behind a C API
// (loaded with ctypes), so the network can run in batches in Python.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "catan/game.hpp"

using namespace catan_ai;

namespace {
struct Pool {
  GameConfig config;
  std::vector<GameState> games;
};
}  // namespace

extern "C" {

int lib_observation_size() { return GameState::kObservationSize; }
int lib_num_actions() { return kNumActions; }
int lib_rules_version() { return kRulesVersion; }

Pool* lib_new(int size, int players, int victory_target, int discard_limit, int friendly_robber_vp, int domestic_trade) {
  auto* pool = new Pool;
  pool->config.players = players;
  pool->config.victory_target = victory_target;
  pool->config.discard_limit = discard_limit;
  pool->config.friendly_robber_vp = friendly_robber_vp;
  pool->config.domestic_trade = domestic_trade != 0;
  pool->games.assign(static_cast<std::size_t>(size), GameState(pool->config));
  return pool;
}
void lib_free(Pool* pool) { delete pool; }

void lib_reset(Pool* pool, int slot, std::uint64_t seed) {
  GameConfig config = pool->config;
  config.seed = seed;
  pool->games[static_cast<std::size_t>(slot)] = GameState(config);
}

// The position of `slot` as the player to move sees it: observation, legal mask. Returns that player.
int lib_observe(Pool* pool, int slot, float* observation, std::uint8_t* legal) {
  const GameState& s = pool->games[static_cast<std::size_t>(slot)];
  s.EncodeObservation(s.CurrentPlayer(), observation);
  std::fill(legal, legal + kNumActions, std::uint8_t{0});
  for (const int a : s.LegalActions()) legal[a] = 1;
  return s.CurrentPlayer();
}

// The only legal move, or -1.
int lib_forced(Pool* pool, int slot) {
  const auto legal = pool->games[static_cast<std::size_t>(slot)].LegalActions();
  return legal.size() == 1 ? legal.front() : -1;
}

// The rule-based bot's move.
int lib_heuristic(Pool* pool, int slot) {
  const GameState& s = pool->games[static_cast<std::size_t>(slot)];
  return HeuristicAction(s, s.LegalActions());
}

// Plays `action` and any dice roll it leads to. Returns 1 when the game is over.
int lib_apply(Pool* pool, int slot, int action) {
  GameState& s = pool->games[static_cast<std::size_t>(slot)];
  s.ApplyAction(action);
  while (s.IsChanceNode()) s.ApplyRandomChance();
  return s.IsTerminal() ? 1 : 0;
}

int lib_mover(Pool* pool, int slot) { return pool->games[static_cast<std::size_t>(slot)].CurrentPlayer(); }
int lib_winner(Pool* pool, int slot) { return pool->games[static_cast<std::size_t>(slot)].Winner(); }
// `seat`'s share of the win: at the turn limit the VP leaders split it.
float lib_share(Pool* pool, int slot, int seat) {
  return pool->games[static_cast<std::size_t>(slot)].Returns()[static_cast<std::size_t>(seat)];
}
int lib_truncated(Pool* pool, int slot) { return pool->games[static_cast<std::size_t>(slot)].Truncated() ? 1 : 0; }
int lib_turn(Pool* pool, int slot) { return pool->games[static_cast<std::size_t>(slot)].Turn(); }
int lib_vp(Pool* pool, int slot, int seat) { return pool->games[static_cast<std::size_t>(slot)].VictoryPoints(seat); }

}  // extern "C"
