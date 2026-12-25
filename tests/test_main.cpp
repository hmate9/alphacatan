// Engine, belief-sampling and search tests. Run: build/catan_tests

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "catan/az_search.hpp"
#include "catan/az_selfplay.hpp"
#include "catan/board.hpp"
#include "catan/board_text.hpp"
#include "catan/game.hpp"
#include "catan/json.hpp"
#include "catan/rollout_search.hpp"
#include "catan/symmetry.hpp"

using namespace catan_ai;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

void CheckInvariants(const GameState& s) {
  const int n = s.NumPlayers();
  for (int r = 0; r < kNumResources; ++r) {
    int total = s.Bank(r);
    for (int p = 0; p < n; ++p) total += s.Player(p).resources[static_cast<std::size_t>(r)];
    CHECK(total == 19);
  }
  std::array<int, kNumDevTypes> dev{};
  int dev_total = s.DevDeckSize();
  for (int p = 0; p < n; ++p) {
    for (int t = 0; t < kNumDevTypes; ++t) {
      dev[static_cast<std::size_t>(t)] += s.Player(p).dev[static_cast<std::size_t>(t)] + s.Player(p).dev_played[static_cast<std::size_t>(t)];
      dev_total += s.Player(p).dev[static_cast<std::size_t>(t)] + s.Player(p).dev_played[static_cast<std::size_t>(t)];
      CHECK(s.Player(p).dev_new[static_cast<std::size_t>(t)] <= s.Player(p).dev[static_cast<std::size_t>(t)]);
    }
  }
  CHECK(dev_total == 25);
  for (int p = 0; p < n; ++p) {
    int settlements = 0, cities = 0, roads = 0;
    for (int v = 0; v < kNumVertices; ++v) {
      if (s.VertexOwner(v) == p) (s.VertexIsCity(v) ? cities : settlements)++;
    }
    for (int e = 0; e < kNumEdges; ++e) roads += s.EdgeOwner(e) == p;
    CHECK(settlements + s.Player(p).settlements_left == 5);
    CHECK(cities + s.Player(p).cities_left == 4);
    CHECK(roads + s.Player(p).roads_left == 15);
  }
  // Distance rule.
  for (int v = 0; v < kNumVertices; ++v) {
    if (s.VertexOwner(v) < 0) continue;
    for (const int w : Board().vertex_neighbors[static_cast<std::size_t>(v)]) CHECK(s.VertexOwner(w) < 0);
  }
  // Card trackers never claim a card the player lacks, every tracker knows at
  // least the public one, and the cards an observer cannot place are exactly
  // the opponents' unknown cards.
  for (int o = 0; o < n; ++o) {
    int unknown = 0;
    for (int p = 0; p < n; ++p) {
      if (p == o) continue;
      for (int r = 0; r < kNumResources; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        CHECK(s.KnownResources(o, p)[ru] <= s.Player(p).resources[ru]);
        CHECK(s.PublicKnownResources(p)[ru] <= s.KnownResources(o, p)[ru]);
      }
      CHECK(s.UnknownCards(o, p) >= 0);
      unknown += s.UnknownCards(o, p);
    }
    int unplaced = 0;
    for (const int k : s.UnplacedResources(o)) {
      CHECK(k >= 0);
      unplaced += k;
    }
    CHECK(unplaced == unknown);
  }
}

// A steal between two players: the thief and the victim see the card; every
// other tracker of the victim forgets one certain card of each type.
void TestHiddenSteal() {
  int steals = 0, varied = 0;
  for (std::uint64_t seed = 1; seed <= 30; ++seed) {
    GameConfig config;
    config.seed = seed;
    GameState s(config);
    FastRng rng(seed);
    std::vector<int> legal;
    while (!s.IsTerminal() && s.Turn() < 300) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      s.LegalActions(legal);
      const int action = HeuristicAction(s, legal);
      if (s.CurrentPhase() != Phase::kSteal) {
        s.ApplyAction(action);
        continue;
      }
      const GameState before = s;
      const int thief = s.CurrentPlayer();
      const int victim = (s.TurnPlayer() + action - kActSteal + 1) % s.NumPlayers();
      s.ApplyAction(action);
      CheckInvariants(s);
      int stolen = -1;
      for (int r = 0; r < kNumResources; ++r) {
        if (s.Player(victim).resources[static_cast<std::size_t>(r)] < before.Player(victim).resources[static_cast<std::size_t>(r)]) stolen = r;
      }
      CHECK(stolen >= 0);
      if (stolen < 0) continue;
      ++steals;
      for (int o = 0; o < s.NumPlayers(); ++o) {
        if (o == victim) continue;
        for (int r = 0; r < kNumResources; ++r) {
          const auto ru = static_cast<std::size_t>(r);
          const int was = before.KnownResources(o, victim)[ru];
          const int expect = o == thief ? (r == stolen ? std::max(0, was - 1) : was) : std::max(0, was - 1);
          CHECK(s.KnownResources(o, victim)[ru] == expect);
          if (o != thief) CHECK(s.KnownResources(o, thief)[ru] == before.KnownResources(o, thief)[ru]);
        }
      }
      for (int r = 0; r < kNumResources; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        CHECK(s.KnownResources(victim, thief)[ru] == before.KnownResources(victim, thief)[ru] + (r == stolen ? 1 : 0));
      }
      // An onlooker's belief samples do not always put the card with the thief.
      for (int o = 0; o < s.NumPlayers(); ++o) {
        if (o == thief || o == victim || s.UnknownCards(o, thief) == 0) continue;
        std::set<std::array<std::uint8_t, kNumResources>> hands;
        for (int k = 0; k < 20; ++k) hands.insert(s.SampleBeliefState(o, rng).Player(thief).resources);
        varied += hands.size() > 1;
        break;
      }
    }
  }
  std::cout << "hidden steals: " << steals << " checked, " << varied << " with varied belief samples\n";
  CHECK(steals > 20);
  CHECK(varied > 0);
}

void TestTopology() {
  const Topology& b = Board();
  int corner_hexes[4] = {0, 0, 0, 0};
  for (int v = 0; v < kNumVertices; ++v) {
    corner_hexes[b.vertex_hexes[static_cast<std::size_t>(v)].size()]++;
    CHECK(b.vertex_neighbors[static_cast<std::size_t>(v)].size() >= 2);
    CHECK(b.vertex_neighbors[static_cast<std::size_t>(v)].size() <= 3);
  }
  CHECK(corner_hexes[1] == 18);  // outer ring corners touching one hex
  CHECK(corner_hexes[2] == 12);
  CHECK(corner_hexes[3] == 24);
  std::set<int> port_vertices;
  for (const int e : b.port_edges) {
    for (const int v : b.edge_vertices[static_cast<std::size_t>(e)]) port_vertices.insert(v);
  }
  CHECK(port_vertices.size() == 18);
  int degree_sum = 0;
  for (int h = 0; h < kNumHexes; ++h) degree_sum += static_cast<int>(b.hex_neighbors[static_cast<std::size_t>(h)].size());
  CHECK(degree_sum == 2 * 42);
}

using Policy = std::function<int(const GameState&, const std::vector<int>&, FastRng&)>;

GameState PlayGame(int players, std::uint64_t seed, const std::vector<Policy>& policies, bool check,
                   int* decisions = nullptr) {
  GameConfig config;
  config.players = players;
  config.seed = seed;
  config.max_turns = 2000;
  GameState s(config);
  FastRng rng(seed * 31 + 7);
  std::vector<int> legal;
  int steps = 0;
  while (!s.IsTerminal() && steps < 200000) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    s.LegalActions(legal);
    if (legal.empty()) {
      std::cerr << "no legal actions\n" << s.ToString();
      ++g_failures;
      break;
    }
    const int action = policies[static_cast<std::size_t>(s.CurrentPlayer())](s, legal, rng);
    if (decisions && legal.size() > 1) ++*decisions;
    s.ApplyAction(action);
    if (check) CheckInvariants(s);
    if (check && (steps % 13 == 0) && !s.IsTerminal()) {
      // Belief samples keep every public quantity and the observer's view.
      const int observer = s.CurrentPlayer();
      // Every other one deals development cards by how long they have been held.
      GameState world = s.SampleBeliefState(observer, rng, steps % 2 ? &HeadsUpDevBelief() : nullptr);
      CheckInvariants(world);
      for (int p = 0; p < s.NumPlayers(); ++p) {
        CHECK(world.Player(p).DevCount() == s.Player(p).DevCount());
        int fresh = 0, fresh_real = 0;
        for (std::size_t t = 0; t < kNumDevTypes; ++t) fresh += world.Player(p).dev_new[t], fresh_real += s.Player(p).dev_new[t];
        CHECK(fresh == fresh_real);
      }
      std::vector<float> a(GameState::kObservationSize), b(GameState::kObservationSize);
      s.EncodeObservation(observer, a.data());
      world.EncodeObservation(observer, b.data());
      CHECK(a == b);
      std::vector<int> la, lb;
      s.LegalActions(la);
      world.LegalActions(lb);
      CHECK(la == lb);
      // No opponent may hold enough hidden VP to have won already (unless the
      // real state has them at 10+ too, e.g. a longest road just changed hands).
      for (int p = 0; p < s.NumPlayers(); ++p) {
        if (p != observer && world.VictoryPoints(p) >= kVictoryTarget) CHECK(s.VictoryPoints(p) >= kVictoryTarget);
      }
    }
    ++steps;
  }
  return s;
}

int RandomPolicy(const GameState&, const std::vector<int>& legal, FastRng& rng) {
  return legal[rng.USize(legal.size())];
}
int Heuristic(const GameState& s, const std::vector<int>& legal, FastRng&) { return HeuristicAction(s, legal); }

void TestRandomGames() {
  int finished = 0;
  for (int players = 2; players <= 4; ++players) {
    for (std::uint64_t seed = 1; seed <= 30; ++seed) {
      std::vector<Policy> policies(static_cast<std::size_t>(players), RandomPolicy);
      GameState s = PlayGame(players, seed, policies, true);
      finished += s.IsTerminal() && !s.Truncated();
    }
  }
  std::cout << "random games finished by VP: " << finished << "/90\n";
}

// A card kept for many turns is dealt as a victory point, a fresh one is not.
void TestDevBelief() {
  double kept_vp = 0, uniform_vp = 0, fresh_vp = 0;
  int kept = 0, fresh = 0;
  FastRng rng(5);
  std::vector<int> legal;
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    GameConfig config;
    config.players = 2;
    config.seed = seed;
    config.victory_target = 15;
    GameState s(config);
    while (!s.IsTerminal()) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      const int other = 1 - s.CurrentPlayer();
      if (s.Player(other).DevCount() == 1 && s.PublicVictoryPoints(other) < 12 && rng.Uniform01() < 0.2) {
        const int held = s.DevTurnsHeld(other, 0);
        const bool dealt = s.SampleBeliefState(s.CurrentPlayer(), rng, &HeadsUpDevBelief()).Player(other).dev[kVictoryPoint] > 0;
        if (held >= 8) ++kept, kept_vp += dealt, uniform_vp += s.SampleBeliefState(s.CurrentPlayer(), rng).Player(other).dev[kVictoryPoint] > 0;
        if (held == 0) ++fresh, fresh_vp += dealt;
      }
      s.LegalActions(legal);
      s.ApplyAction(HeuristicAction(s, legal));
    }
  }
  CHECK(kept > 100 && fresh > 100);
  CHECK(kept_vp / kept > 0.75);
  CHECK(uniform_vp / kept < 0.5);
  CHECK(fresh_vp / fresh < 0.4);
  std::cout << "development card belief: held 8+ turns dealt as VP " << kept_vp / kept << " (uniform deal " << uniform_vp / kept
            << "), just bought " << fresh_vp / fresh << "\n";
}

void TestHeuristicVsRandom() {
  double heuristic_wins = 0;
  int games = 0;
  std::map<int, int> turns;
  double total_turns = 0;
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    const int seat = static_cast<int>(seed % 4);
    std::vector<Policy> policies(4, RandomPolicy);
    policies[static_cast<std::size_t>(seat)] = Heuristic;
    GameState s = PlayGame(4, seed, policies, seed <= 20);
    heuristic_wins += s.Returns()[static_cast<std::size_t>(seat)];
    total_turns += s.Turn();
    ++games;
  }
  std::cout << "heuristic vs 3 random: " << 100.0 * heuristic_wins / games << "% wins, "
            << total_turns / games << " turns/game\n";
  CHECK(heuristic_wins / games > 0.8);
  double all_heuristic_turns = 0;
  long all_decisions = 0;
  int truncated = 0;
  std::array<double, 4> seat_wins{};
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    std::vector<Policy> policies(4, Heuristic);
    int d = 0;
    GameState s = PlayGame(4, seed + 1000, policies, seed <= 20, &d);
    all_decisions += d;
    all_heuristic_turns += s.Turn();
    truncated += s.Truncated();
    const auto r = s.Returns();
    for (int p = 0; p < 4; ++p) seat_wins[static_cast<std::size_t>(p)] += r[static_cast<std::size_t>(p)];
  }
  std::cout << "4 heuristics: " << all_heuristic_turns / 200 << " turns/game, "
            << static_cast<double>(all_decisions) / 200 << " non-forced decisions/game, truncated "
            << truncated << ", seat wins " << seat_wins[0] << " " << seat_wins[1] << " " << seat_wins[2]
            << " " << seat_wins[3] << "\n";
  CHECK(truncated == 0);
}

void TestLongestRoad() {
  // Build a straight-ish road for player 0 by direct play on an empty board.
  GameConfig config;
  config.players = 2;
  config.seed = 5;
  GameState s(config);
  // Setup: P0 settles at v, roads; then we just check the computation through
  // random legal play keeps road_length consistent with the holder rules.
  FastRng rng(3);
  std::vector<int> legal;
  for (int step = 0; step < 5000 && !s.IsTerminal(); ++step) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    s.LegalActions(legal);
    // Prefer roads to exercise the longest-road logic.
    int pick = legal[rng.USize(legal.size())];
    for (const int a : legal) {
      if (a >= kActRoad && a < kActRobber && rng.Uniform01() < 0.7) pick = a;
    }
    s.ApplyAction(pick);
    const int holder = s.LongestRoadHolder();
    if (holder >= 0) {
      CHECK(s.Player(holder).road_length >= 5);
      for (int p = 0; p < s.NumPlayers(); ++p) CHECK(s.Player(p).road_length <= s.Player(holder).road_length);
    }
  }
}

void TestTrading() {
  // Offer encoding round-trips over all 80 offers.
  std::set<int> seen;
  for (int i = 0; i < kNumOffers; ++i) {
    const TradeOffer o = DecodeOffer(i);
    CHECK(o.give != o.get);
    CHECK(o.give_count >= 1 && o.give_count <= 2 && o.get_count >= 1 && o.get_count <= 2);
    CHECK(EncodeOffer(o) == i);
    seen.insert(EncodeOffer(o));
  }
  CHECK(static_cast<int>(seen.size()) == kNumOffers);

  // Heuristic bots trade with each other; with trading off they never offer.
  bool seen_give_two = false;
  for (const bool enabled : {true, false}) {
    long offers = 0, trades = 0, max_offers_in_turn = 0;
    for (std::uint64_t seed = 1; seed <= 40; ++seed) {
      GameConfig config;
      config.seed = seed;
      config.domestic_trade = enabled;
      GameState s(config);
      std::vector<int> legal;
      int turn = -1, offers_this_turn = 0;
      while (!s.IsTerminal()) {
        if (s.IsChanceNode()) {
          s.ApplyRandomChance();
          continue;
        }
        s.LegalActions(legal);
        for (const int a : legal) {  // offers come in 1-for-1 and 2-for-1 only
          if (a < kActOffer || a >= kActOffer + kNumOffers) continue;
          const TradeOffer o = DecodeOffer(a - kActOffer);
          CHECK(o.get_count == 1);
          seen_give_two = seen_give_two || o.give_count == 2;
        }
        const int action = HeuristicAction(s, legal);
        CHECK(std::find(legal.begin(), legal.end(), action) != legal.end());
        if (s.Turn() != turn) {
          turn = s.Turn();
          offers_this_turn = 0;
        }
        if (action >= kActOffer && action < kActOffer + kNumOffers) {
          ++offers_this_turn;
          max_offers_in_turn = std::max<long>(max_offers_in_turn, offers_this_turn);
        }
        s.ApplyAction(action);
        CheckInvariants(s);
      }
      for (int p = 0; p < s.NumPlayers(); ++p) {
        offers += s.Player(p).offers_made;
        trades += s.Player(p).domestic_trades;
      }
    }
    std::cout << "heuristic trading " << (enabled ? "on" : "off") << ": " << offers / 40.0 << " offers, "
              << trades / 2 / 40.0 << " trades per game, at most " << max_offers_in_turn << " offers in a turn\n";
    if (enabled) {
      CHECK(trades > 0);
      CHECK(max_offers_in_turn <= kMaxOffersPerTurn);
    } else {
      CHECK(offers == 0 && trades == 0);
    }
  }
  CHECK(seen_give_two);  // 2-for-1 offers are still legal
}

void TestKnightOnlyBeforeRoll() {
  // Before rolling only the knight may be played; after the roll every card.
  const auto is_progress = [](int a) {
    return a == kActPlayRoadBuilding || a == kActPlayYearOfPlenty || a == kActPlayMonopoly;
  };
  long progress_pre = 0, progress_post = 0, knight_pre = 0;
  for (std::uint64_t seed = 1; seed <= 60; ++seed) {
    GameConfig config;
    config.seed = seed;
    GameState s(config);
    std::vector<int> legal;
    while (!s.IsTerminal()) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      s.LegalActions(legal);
      const long progress = std::count_if(legal.begin(), legal.end(), is_progress);
      if (s.CurrentPhase() == Phase::kPreRoll) {
        progress_pre += progress;
        knight_pre += std::count(legal.begin(), legal.end(), kActPlayKnight);
      } else if (s.CurrentPhase() == Phase::kMain) {
        progress_post += progress;
      }
      s.ApplyAction(HeuristicAction(s, legal));
      CheckInvariants(s);
    }
  }
  std::cout << "dev cards: knights playable before the roll " << knight_pre << " times, progress cards after it "
            << progress_post << " times\n";
  CHECK(progress_pre == 0);
  CHECK(knight_pre > 0);
  CHECK(progress_post > 0);
}

void TestWinAtTurnStart() {
  // With 8 bonus VP every player reaches 10 VP during setup; the first player
  // must win as soon as their first turn begins, without having to act.
  GameConfig config;
  config.seed = 3;
  config.bonus_vp = 8;
  GameState s(config);
  std::vector<int> legal;
  while (!s.IsTerminal() && (s.CurrentPhase() == Phase::kSetupSettlement || s.CurrentPhase() == Phase::kSetupRoad)) {
    s.LegalActions(legal);
    s.ApplyAction(HeuristicAction(s, legal));
  }
  CHECK(s.IsTerminal());
  CHECK(s.Winner() == 0);
}

void TestVictoryTarget() {
  // Heads-up variant: 2 players, no trades between players, 15 VP to win.
  // Bonus VP that reach 10 must not end the game; heuristic games end at 15+.
  GameConfig config;
  config.players = 2;
  config.domestic_trade = false;
  config.victory_target = 15;
  config.seed = 3;
  config.bonus_vp = 8;
  GameState s(config);
  CHECK(s.VictoryTarget() == 15);
  std::vector<int> legal;
  while (!s.IsTerminal() && (s.CurrentPhase() == Phase::kSetupSettlement || s.CurrentPhase() == Phase::kSetupRoad)) {
    s.LegalActions(legal);
    s.ApplyAction(HeuristicAction(s, legal));
  }
  CHECK(!s.IsTerminal());
  int finished = 0;
  for (std::uint64_t seed = 1; seed <= 20; ++seed) {
    config.seed = seed;
    config.bonus_vp = 0;
    GameState g(config);
    while (!g.IsTerminal()) {
      if (g.IsChanceNode()) {
        g.ApplyRandomChance();
        continue;
      }
      g.LegalActions(legal);
      for (const int a : legal) CHECK(a < kActOffer || a >= kActProposeTrade + 1);
      g.ApplyAction(HeuristicAction(g, legal));
    }
    if (!g.Truncated()) {
      ++finished;
      CHECK(g.VictoryPoints(g.Winner()) >= 15);
      CHECK(g.VictoryPoints(1 - g.Winner()) < 15);
    }
  }
  CHECK(finished >= 15);
}

void TestDiscardLimit() {
  // On a seven, only hands above the limit discard half (rounded down).
  for (const int limit : {7, 9}) {
    GameConfig config;
    config.players = 2;
    config.domestic_trade = false;
    config.discard_limit = limit;
    int sevens = 0, safe_big_hands = 0;
    for (std::uint64_t seed = 1; seed <= 30; ++seed) {
      config.seed = seed;
      GameState g(config);
      FastRng dice(seed);
      std::vector<int> legal;
      while (!g.IsTerminal()) {
        if (g.IsChanceNode()) {
          const int sum = GameState::SampleDice(dice);
          std::array<int, 2> before{};
          for (int p = 0; p < 2; ++p) before[static_cast<std::size_t>(p)] = g.Player(p).ResourceCount();
          g.ApplyChance(sum);
          if (sum == 7) {
            ++sevens;
            for (int p = 0; p < 2; ++p) {
              const int cards = before[static_cast<std::size_t>(p)];
              CHECK(g.Player(p).discard_owed == (cards > limit ? cards / 2 : 0));
              safe_big_hands += cards > 7 && cards <= limit;
            }
          }
          continue;
        }
        g.LegalActions(legal);
        g.ApplyAction(HeuristicAction(g, legal));
      }
    }
    CHECK(sevens > 100);
    if (limit == 9) CHECK(safe_big_hands > 0);
  }
}

void TestFriendlyRobber() {
  // Heads-up rules with the friendly robber: the robber never
  // lands next to a player showing fewer than 3 public VP, the mover included,
  // and such opponents are never robbed.
  GameConfig config;
  config.players = 2;
  config.domestic_trade = false;
  config.victory_target = 15;
  config.discard_limit = 9;
  config.friendly_robber_vp = 3;
  int robber_moves = 0, protected_moves = 0, steals = 0, finished = 0;
  std::vector<int> legal;
  for (std::uint64_t seed = 1; seed <= 30; ++seed) {
    config.seed = seed;
    GameState g(config);
    while (!g.IsTerminal()) {
      if (g.IsChanceNode()) {
        g.ApplyRandomChance();
        continue;
      }
      g.LegalActions(legal);
      const int me = g.TurnPlayer(), other = 1 - me;
      if (g.CurrentPhase() == Phase::kMoveRobber) {
        ++robber_moves;
        const bool other_protected = g.PublicVictoryPoints(other) < 3, me_protected = g.PublicVictoryPoints(me) < 3;
        if (other_protected || me_protected) {
          ++protected_moves;
          for (const int a : legal) {
            for (const int v : Board().hex_vertices[static_cast<std::size_t>(a - kActRobber)]) {
              if (other_protected) CHECK(g.VertexOwner(v) != other);
              if (me_protected) CHECK(g.VertexOwner(v) != me);
            }
          }
        }
      } else if (g.CurrentPhase() == Phase::kSteal) {
        ++steals;
        CHECK(g.PublicVictoryPoints(other) >= 3);
      }
      g.ApplyAction(HeuristicAction(g, legal));
    }
    finished += !g.Truncated();
  }
  CHECK(protected_moves > 0 && protected_moves < robber_moves && steals > 0 && finished >= 25);
  std::cout << "friendly robber: " << robber_moves << " robber moves (" << protected_moves << " protected), " << steals
            << " steals\n";
}

void TestSearch(bool expand_chance = false) {
  GameConfig config;
  config.seed = 11;
  GameState s(config);
  AzUniformEvaluator evaluator;
  AzSearch search;
  AzSearchConfig sc{.simulations = 64, .max_considered = 16};
  sc.expand_chance = expand_chance;
  FastRng rng(1);
  int searched = 0;
  std::vector<int> legal;
  const auto start = std::chrono::steady_clock::now();
  long sims = 0, expanded_evaluations = 0;
  while (!s.IsTerminal() && searched < 300) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    s.LegalActions(legal);
    if (legal.size() == 1) {
      s.ApplyAction(legal[0]);
      continue;
    }
    search.Begin(s, sc, rng.NextU64());
    AzEvalBatch batch;
    int request = -1;
    while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
      evaluator.Evaluate(batch);
      search.Deliver(batch, request);
      batch.Clear();
    }
    sims += search.Stats().simulations;
    // Expanding a roll costs eleven evaluations for one simulation.
    if (!expand_chance) CHECK(search.Stats().evaluations <= search.Stats().simulations + 1);
    expanded_evaluations += search.Stats().evaluations;
    const int action = search.SelectedAction();
    CHECK(std::find(legal.begin(), legal.end(), action) != legal.end());
    float total = 0;
    for (const float p : search.ImprovedPolicy()) total += p;
    CHECK(std::abs(total - 1.0F) < 1e-3F);
    s.ApplyAction(action);
    ++searched;
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (expand_chance) CHECK(expanded_evaluations > sims);
  std::cout << "uniform search" << (expand_chance ? " (rolls expanded)" : "") << ": " << searched << " searches, "
            << sims / seconds << " simulations/s, " << static_cast<double>(expanded_evaluations) / sims << " evaluations per simulation\n";
}

// Self-play with sparse value samples: most moves are sampled from the policy
// without search, a share is searched and recorded for the policy, and a
// separate share carries the game's result for the value.
void TestSparseSelfPlay() {
  AzSelfPlayConfig config;
  config.game.bonus_vp = 6;
  config.fast_search.simulations = 0;
  config.record_fast = false;
  config.full_search.simulations = 24;
  config.full_search.paired_rounds = true;
  config.full_search_probability = 0.1;
  config.full_search_probability_robber = 0.2;
  config.full_search_probability_trade = 0.02;
  config.setup_simulations = 60;
  config.setup_considered = 54;
  config.setup_search_probability = 0.5;
  config.value_sample_probability = 0.05;
  config.value_sample_probability_setup = 0.2;
  config.value_td_lambda = 1.0;
  AzSelfPlayGame game(config, 7);
  AzUniformEvaluator evaluator;
  AzEvalBatch batch;
  std::vector<AzSample> samples;
  std::vector<AzGameRecord> records;
  while (records.size() < 40) {
    batch.Clear();
    if (game.Advance(batch, samples, records)) {
      evaluator.Evaluate(batch);
      game.Deliver(batch);
    }
  }
  int value_only = 0, searched_only = 0, both = 0;
  long decisions = 0;
  for (const auto& record : records) {
    decisions += record.decisions;
    if (!record.truncated) CHECK(record.opening_games == 1.0);
    CHECK(record.opening_pips_correct >= 0.0 && record.opening_pips_correct <= 1.0);
  }
  for (const auto& sample : samples) {
    float policy = 0.0F;
    for (const float p : sample.policy) policy += p;
    const bool searched = policy > 0.5F;
    if (searched) CHECK(std::abs(policy - 1.0F) < 1e-3F);
    CHECK(sample.value_weight == 0 || sample.value_weight == 1);
    // Recorded for a reason: a search target, the result, or both.
    CHECK(searched || sample.value_weight == 1);
    value_only += !searched;
    searched_only += searched && sample.value_weight == 0;
    both += searched && sample.value_weight == 1;
    // lambda 1: the value target is the game's result.
    for (int seat = 0; seat < kAzSeats; ++seat) {
      CHECK(std::abs(sample.value_target[static_cast<std::size_t>(seat)] - sample.outcome[static_cast<std::size_t>(seat)]) < 1e-6F);
    }
  }
  CHECK(value_only > 0 && searched_only > 0);
  CHECK(static_cast<long>(samples.size()) * 3 < decisions);
  std::cout << "sparse self-play: " << records.size() << " games, " << decisions << " decisions, " << searched_only
            << " search targets, " << value_only + both << " value samples (" << both << " with a search target)\n";
}

// Value targets that blend the result with a TD return over every decision
// (value_bootstrap = network): still a distribution over seats, between the
// network's flat opinion and the result.
void TestBlendedValueTargets() {
  AzSelfPlayConfig config;
  config.game.bonus_vp = 6;
  config.fast_search.simulations = 0;
  config.record_fast = false;
  config.full_search.simulations = 16;
  config.full_search_probability = 0.05;
  config.value_sample_probability = 0.05;
  config.value_bootstrap = "network";
  config.value_td_lambda = 0.9;
  config.value_outcome_mix = 0.5;
  AzSelfPlayGame game(config, 11);
  AzUniformEvaluator evaluator;
  AzEvalBatch batch;
  std::vector<AzSample> samples;
  std::vector<AzGameRecord> records;
  while (records.size() < 20) {
    batch.Clear();
    if (game.Advance(batch, samples, records)) {
      evaluator.Evaluate(batch);
      game.Deliver(batch);
    }
  }
  int blended = 0;
  for (const auto& sample : samples) {
    float total = 0.0F;
    for (int seat = 0; seat < kAzSeats; ++seat) {
      const float target = sample.value_target[static_cast<std::size_t>(seat)];
      const float outcome = sample.outcome[static_cast<std::size_t>(seat)];
      total += target;
      // The uniform evaluator says 0.25 for everyone: targets lie between that and the result.
      CHECK(target >= std::min(0.25F, outcome) - 1e-4F && target <= std::max(0.25F, outcome) + 1e-4F);
      // At least the result's half.
      CHECK(std::abs(target - outcome) <= 0.5F * std::abs(0.25F - outcome) + 1e-4F);
      blended += std::abs(target - outcome) > 1e-3F;
    }
    CHECK(std::abs(total - 1.0F) < 1e-3F);
  }
  CHECK(!samples.empty() && blended > 0);
}

// Board symmetries: the 12 maps are distinct bijections that keep the
// topology, and the image of an observation is a consistent observation of the
// image board (checked against the fixed topology, which ties the hex,
// intersection, path and action maps to each other).
void TestSymmetry() {
  const Topology& board = Board();
  const auto& all = BoardSymmetries();
  std::set<std::vector<int>> distinct;
  for (int g = 0; g < kNumSymmetries; ++g) {
    const BoardSymmetry& m = all[static_cast<std::size_t>(g)];
    distinct.insert(std::vector<int>(m.vertex.begin(), m.vertex.end()));
    CHECK(std::set<int>(m.hex.begin(), m.hex.end()).size() == kNumHexes);
    CHECK(std::set<int>(m.vertex.begin(), m.vertex.end()).size() == kNumVertices);
    CHECK(std::set<int>(m.edge.begin(), m.edge.end()).size() == kNumEdges);
    CHECK(std::set<int>(m.slot.begin(), m.slot.end()).size() == 3);
    for (int h = 0; h < kNumHexes; ++h) {
      std::set<int> corners, expected;
      for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) corners.insert(m.vertex[static_cast<std::size_t>(v)]);
      for (const int v : board.hex_vertices[static_cast<std::size_t>(m.hex[static_cast<std::size_t>(h)])]) expected.insert(v);
      CHECK(corners == expected);
    }
    for (int v = 0; v < kNumVertices; ++v) {
      for (int slot = 0; slot < 3; ++slot) {
        const int e = board.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(slot)];
        const int there = board.vertex_edge_slots[static_cast<std::size_t>(m.vertex[static_cast<std::size_t>(v)])]
                                                 [static_cast<std::size_t>(m.slot[static_cast<std::size_t>(slot)])];
        CHECK(there == (e < 0 ? -1 : m.edge[static_cast<std::size_t>(e)]));
      }
    }
  }
  CHECK(distinct.size() == kNumSymmetries);
  for (int v = 0; v < kNumVertices; ++v) CHECK(all[0].vertex[static_cast<std::size_t>(v)] == v);

  // Observations of positions from heuristic games.
  constexpr int kOwn = 22, kSlot = 7;
  auto vertex = [](const float* obs, int v) { return obs + GameState::kVertexOffset + v * GameState::kVertexFeatures; };
  auto hex = [](const float* obs, int h) { return obs + GameState::kHexOffset + h * GameState::kHexFeatures; };
  FastRng rng(17);
  std::vector<int> legal;
  int checked = 0, robber_positions = 0, setup_positions = 0;
  for (int game = 0; game < 6; ++game) {
    GameConfig config;
    config.seed = 100 + static_cast<std::uint64_t>(game);
    GameState s(config);
    int step = 0;
    while (!s.IsTerminal() && step < 4000) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      s.LegalActions(legal);
      ++step;
      const Phase phase = s.CurrentPhase();
      if (legal.size() > 1 && (step % 23 == 0 || phase == Phase::kSetupSettlement || phase == Phase::kMoveRobber)) {
        const int observer = s.CurrentPlayer();
        float original[GameState::kObservationSize], image[GameState::kObservationSize], back[GameState::kObservationSize];
        s.EncodeObservation(observer, original);
        ++checked;
        robber_positions += phase == Phase::kMoveRobber;
        setup_positions += phase == Phase::kSetupSettlement;
        for (int g = 0; g < kNumSymmetries; ++g) {
          SymmetryObservation(g, original, image);
          // Pips of an intersection are the pips of the hexes around it.
          for (int v = 0; v < kNumVertices; ++v) {
            float around = 0.0F;
            for (const int h : board.vertex_hexes[static_cast<std::size_t>(v)]) around += hex(image, h)[16] * 5.0F;
            CHECK(std::abs(vertex(image, v)[21] * 13.0F - around) < 1e-3F);
          }
          // A path looks the same from both of its ends, and exists where the board has one.
          for (int v = 0; v < kNumVertices; ++v) {
            for (int slot = 0; slot < 3; ++slot) {
              const float* f = vertex(image, v) + kOwn + slot * kSlot;
              const int e = board.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(slot)];
              CHECK((f[0] > 0.5F) == (e >= 0));
              if (e < 0) continue;
              const auto& ends = board.edge_vertices[static_cast<std::size_t>(e)];
              const int other = ends[0] == v ? ends[1] : ends[0];
              for (int k = 0; k < 3; ++k) {
                if (board.vertex_edge_slots[static_cast<std::size_t>(other)][static_cast<std::size_t>(k)] != e) continue;
                const float* far = vertex(image, other) + kOwn + k * kSlot;
                for (int i = 0; i < kSlot; ++i) CHECK(f[i] == far[i]);
              }
            }
          }
          // Owned corners counted on each hex match the intersections around it.
          for (int h = 0; h < kNumHexes; ++h) {
            for (int rel = 0; rel < 4; ++rel) {
              float count = 0.0F;
              for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) {
                count += (vertex(image, v)[rel] > 0.5F ? 1.0F : 0.0F) + (vertex(image, v)[4 + rel] > 0.5F ? 2.0F : 0.0F);
              }
              CHECK(std::abs(hex(image, h)[18 + rel] * 4.0F - count) < 1e-3F);
            }
          }
          // Legal actions land where the image says they may.
          for (const int action : legal) {
            const int there = SymmetryAction(g, action);
            if (phase == Phase::kSetupSettlement) CHECK(vertex(image, there - kActSettlement)[9] > 0.5F);
            if (phase == Phase::kMoveRobber && action >= kActRobber && action < kActSteal) CHECK(hex(image, there - kActRobber)[17] < 0.5F);
            if (action >= kActRoad && action < kActRobber && phase == Phase::kMain) {
              const int e = there - kActRoad;
              const int v = board.edge_vertices[static_cast<std::size_t>(e)][0];
              for (int k = 0; k < 3; ++k) {
                if (board.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(k)] == e) CHECK(vertex(image, v)[kOwn + k * kSlot + 6] > 0.5F);
              }
            }
            if (action >= kActSteal) CHECK(there == action);
          }
          // Some symmetry undoes this one.
          bool undone = false;
          for (int inverse = 0; inverse < kNumSymmetries && !undone; ++inverse) {
            SymmetryObservation(inverse, image, back);
            undone = std::equal(original, original + GameState::kObservationSize, back);
          }
          CHECK(undone);
        }
      }
      s.ApplyAction(HeuristicAction(s, legal));
    }
  }
  CHECK(checked > 100 && robber_positions > 5 && setup_positions > 20);
  std::cout << "symmetry: " << checked << " positions x " << kNumSymmetries << " orientations (" << setup_positions << " setup, "
            << robber_positions << " robber)\n";
}

// Paired rounds: with no Gumbel noise, a search is a function of its seed, and
// the considered actions of one round see the same dice, so on a state whose
// next event is a roll they share the chance child they visit first.
void TestPairedRounds() {
  GameConfig config;
  config.seed = 5;
  GameState s(config);
  FastRng rng(3);
  std::vector<int> legal;
  AzUniformEvaluator evaluator;
  int checked = 0;
  while (!s.IsTerminal() && checked < 40) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    s.LegalActions(legal);
    if (legal.size() == 1) {
      s.ApplyAction(legal[0]);
      continue;
    }
    std::vector<float> first;
    for (int repeat = 0; repeat < 2; ++repeat) {
      AzSearch search;
      AzSearchConfig sc{.simulations = 32, .max_considered = 16, .gumbel_noise = false, .paired_rounds = true};
      search.Begin(s, sc, 99);
      AzEvalBatch batch;
      int request = -1;
      while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
        evaluator.Evaluate(batch);
        search.Deliver(batch, request);
        batch.Clear();
      }
      CHECK(search.Stats().simulations > 0);
      if (repeat == 0) first = search.ImprovedPolicy();
      else CHECK(first == search.ImprovedPolicy());
    }
    s.ApplyAction(legal[rng.USize(legal.size())]);
    ++checked;
  }
}

// Outputs that depend on the position (a hash of the observation), so that
// searches build uneven trees.
class HashEvaluator : public AzEvaluator {
 public:
  void Evaluate(AzEvalBatch& batch) override {
    ++calls;
    batch.logits.assign(batch.action_ids.size(), 0.0F);
    batch.values.assign(static_cast<std::size_t>(batch.Size()) * kAzSeats, 0.0F);
    batch.vps.assign(static_cast<std::size_t>(batch.Size()) * kAzSeats, 0.0F);
    for (int d = 0; d < batch.Size(); ++d) {
      std::uint64_t h = 1469598103934665603ULL;
      const float* obs = batch.observations.data() + static_cast<std::size_t>(d) * kAzObservationSize;
      for (int i = 0; i < kAzObservationSize; ++i) h = (h ^ static_cast<std::uint64_t>(obs[i] * 977.0F)) * 1099511628211ULL;
      FastRng rng(h);
      const auto du = static_cast<std::size_t>(d);
      for (int r = 0; r < batch.counts[du]; ++r) {
        batch.logits[static_cast<std::size_t>(batch.row_offsets[du] + r)] = 3.0F * static_cast<float>(rng.UniformOpen());
      }
      float total = 0.0F;
      for (int seat = 0; seat < batch.players[du]; ++seat) {
        const float v = static_cast<float>(rng.UniformOpen());
        batch.values[du * kAzSeats + static_cast<std::size_t>(seat)] = v;
        total += v;
      }
      for (int seat = 0; seat < batch.players[du]; ++seat) batch.values[du * kAzSeats + static_cast<std::size_t>(seat)] /= total;
    }
  }
  int calls = 0;
};

// Batching a halving round's simulations (max_batch) is the same search as one
// leaf at a time; parallel_leaves fills batches further and keeps the budget.
void TestBatchedSearch() {
  GameConfig config;
  config.seed = 21;
  GameState s(config);
  FastRng rng(8);
  std::vector<int> legal;
  int checked = 0;
  long calls_one = 0, calls_round = 0, calls_parallel = 0;
  while (!s.IsTerminal() && checked < 60) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    s.LegalActions(legal);
    if (legal.size() == 1) {
      s.ApplyAction(legal[0]);
      continue;
    }
    for (const bool paired : {true, false}) {
      auto run = [&](int max_batch, int parallel, long& calls) {
        AzSearch search;
        AzSearchConfig sc{.simulations = 200, .max_considered = 16, .c_scale = 2.0F, .gumbel_noise = false,
                          .paired_rounds = paired, .max_batch = max_batch, .parallel_leaves = parallel};
        search.Begin(s, sc, 1234 + static_cast<std::uint64_t>(checked));
        HashEvaluator evaluator;
        AzEvalBatch batch;
        int request = -1;
        while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
          CHECK(batch.Size() <= std::max(max_batch, 1));
          evaluator.Evaluate(batch);
          search.Deliver(batch, request);
          batch.Clear();
        }
        calls += evaluator.calls;
        return search;
      };
      const AzSearch one = run(1, 1, calls_one);
      const AzSearch round = run(64, 1, calls_round);
      CHECK(one.SelectedAction() == round.SelectedAction());
      CHECK(one.ImprovedPolicy() == round.ImprovedPolicy());
      CHECK(one.RootVisits() == round.RootVisits());
      CHECK(one.Stats().simulations == round.Stats().simulations);
      CHECK(one.RootSelectedValues() == round.RootSelectedValues());
      const AzSearch parallel = run(64, 8, calls_parallel);
      CHECK(parallel.Stats().simulations == one.Stats().simulations);
      CHECK(std::find(legal.begin(), legal.end(), parallel.SelectedAction()) != legal.end());
      float total = 0;
      for (const float p : parallel.ImprovedPolicy()) total += p;
      CHECK(std::abs(total - 1.0F) < 1e-3F);
    }
    s.ApplyAction(legal[rng.USize(legal.size())]);
    ++checked;
  }
  CHECK(calls_round < calls_one);
  CHECK(calls_parallel < calls_round);

  // root_view_values: every leaf with an opponent to move adds a row seen from
  // the searching player (no action rows), and the search still completes.
  {
    GameConfig gc;
    gc.seed = 4;
    GameState t(gc);
    while (t.IsChanceNode() || t.LegalActions().size() < 2) {
      if (t.IsChanceNode()) t.ApplyRandomChance();
      else t.ApplyAction(t.LegalActions().front());
    }
    AzSearch search;
    AzSearchConfig sc{.simulations = 64, .max_considered = 8, .gumbel_noise = false, .paired_rounds = true,
                      .max_batch = 64, .root_view_values = true};
    search.Begin(t, sc, 5);
    HashEvaluator evaluator;
    AzEvalBatch batch;
    int request = -1, value_rows = 0;
    while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
      for (int d = 0; d < batch.Size(); ++d) value_rows += batch.counts[static_cast<std::size_t>(d)] == 0;
      evaluator.Evaluate(batch);
      search.Deliver(batch, request);
      batch.Clear();
    }
    CHECK(search.Stats().simulations == 64);
    CHECK(value_rows > 0);
  }
  // chance_values: the first visit to a roll is a value-only leaf seen from the
  // searching player; the search completes with and without batching, and a
  // self-play game with value_luck yields value samples for rolls from every
  // seat's view whose targets sum to one across seats.
  for (const int max_batch : {1, 64}) {
    GameConfig gc;
    gc.seed = 6;
    gc.players = 2;
    gc.domestic_trade = false;
    GameState t(gc);
    while (t.CurrentPhase() != Phase::kMain || t.LegalActions().size() < 2) {
      if (t.IsChanceNode()) t.ApplyRandomChance();
      else t.ApplyAction(t.LegalActions().front());
    }
    AzSearch search;
    AzSearchConfig sc{.simulations = 96, .max_considered = 8, .gumbel_noise = false, .paired_rounds = true,
                      .max_batch = max_batch, .parallel_leaves = max_batch > 1 ? 4 : 1, .chance_values = true};
    search.Begin(t, sc, 5);
    HashEvaluator evaluator;
    AzEvalBatch batch;
    int request = -1, roll_rows = 0;
    while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
      for (int d = 0; d < batch.Size(); ++d) {
        if (batch.counts[static_cast<std::size_t>(d)] == 0) {
          CHECK(batch.states[static_cast<std::size_t>(d)]->IsChanceNode());
          ++roll_rows;
        }
      }
      evaluator.Evaluate(batch);
      search.Deliver(batch, request);
      batch.Clear();
    }
    CHECK(search.Stats().simulations == 96);
    CHECK(roll_rows > 0);
  }
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.full_search.simulations = 8;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.05;
    sp.record_fast = false;
    sp.value_sample_probability = 0.2;
    sp.value_bootstrap = "network";
    sp.value_td_lambda = 0.9;
    sp.value_outcome_mix = 0.5;
    sp.value_luck = true;
    sp.full_search.chance_values = true;
    AzSelfPlayGame game(sp, 77);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 3) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    int roll_samples = 0;
    for (const AzSample& sample : samples) {
      CHECK(std::abs(sample.value_target[0] + sample.value_target[1] - 1.0F) < 1e-4F);
      // A uniform network sees luck only in rolls that end the game.
      CHECK(sample.value_target[0] > -1.0F && sample.value_target[0] < 2.0F);
      if (sample.action_ids.empty()) ++roll_samples;
    }
    CHECK(roll_samples > 0 && roll_samples % 2 == 0);
    for (const AzGameRecord& record : records) CHECK(record.rolls > 0);
  }
  // value_luck_head: one row per roll; roll samples carry the sum that came and
  // a target for the position after it; a uniform head sees no luck at all.
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.2;
    sp.value_bootstrap = "network";
    sp.value_outcome_mix = 0.25;
    sp.value_luck_head = true;
    sp.explore_setup_probability = 1.0;
    AzSelfPlayGame game(sp, 78);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 3) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        CHECK(batch.Size() == 1);
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    int roll_samples = 0;
    for (const AzSample& sample : samples) {
      CHECK(sample.value_weight == 1);
      if (sample.roll < 0) continue;
      ++roll_samples;
      CHECK(sample.roll <= 10 && sample.action_ids.empty());
      CHECK(std::abs(sample.roll_target[0] + sample.roll_target[1] - 1.0F) < 1e-4F);
      CHECK(std::abs(sample.roll_target[0] - sample.value_target[0]) < 1e-5F);
    }
    CHECK(roll_samples > 0);
    for (const AzGameRecord& record : records) CHECK(record.rolls > 0 && record.luck_sq_sum < 1e-9);
  }
  // Short games: stop at the first roll of the given turn; only setup positions
  // are value samples and their target is the value where the game stopped.
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.5;
    sp.value_sample_probability_setup = 1.0;
    sp.value_bootstrap = "network";
    sp.value_outcome_mix = 0.25;
    sp.value_luck_head = true;
    sp.short_game_probability = 1.0;
    sp.short_game_turns = 6;
    AzSelfPlayGame game(sp, 79);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 4) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    for (const AzGameRecord& record : records) CHECK(record.short_game && record.turns == 6);
    CHECK(samples.size() == 4 * 8);
    for (const AzSample& sample : samples) {
      CHECK(sample.roll < 0);
      CHECK(std::abs(sample.value_target[0] - 0.5F) < 1e-5F);  // the uniform network's value at the stop
    }
  }
  // Policy gradient: decisions drawn from the policy carry the move played,
  // its probability and a weight of 1; the exploratory setup settlement is
  // always there, as a sample without a value target, and nothing before it is.
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.3;
    sp.value_sample_probability_setup = 1.0;
    sp.value_bootstrap = "network";
    sp.value_luck_head = true;
    sp.explore_setup_probability = 1.0;
    sp.policy_gradient = true;
    sp.future_targets = true;
    AzSelfPlayGame game(sp, 83);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 3) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    int with_move = 0, exploratory = 0;
    for (const AzSample& sample : samples) {
      // The final board: at least the four setup settlements and roads, two per seat.
      CHECK(sample.future.size() == static_cast<std::size_t>(kNumVertices + kNumEdges));
      int own = 0, other = 0, roads = 0;
      for (int v = 0; v < kNumVertices; ++v) {
        const int c = sample.future[static_cast<std::size_t>(v)];
        CHECK(c <= 4);  // two players: relative seats 0 and 1
        own += c == 1 || c == 2;
        other += c == 3 || c == 4;
      }
      for (int e = 0; e < kNumEdges; ++e) roads += sample.future[static_cast<std::size_t>(kNumVertices + e)] > 0;
      CHECK(own >= 2 && other >= 2 && roads >= 4);
      if (sample.roll >= 0) {
        CHECK(sample.pg_weight == 0.0F && sample.taken < 0);
        continue;
      }
      CHECK(sample.pg_weight > 0.0F);  // every decision here is drawn from the policy
      CHECK(sample.taken >= 0 && static_cast<std::size_t>(sample.taken) < sample.action_ids.size());
      // The uniform network: one over the number of legal moves, at any temperature.
      CHECK(std::abs(sample.behavior - 1.0F / static_cast<float>(sample.action_ids.size())) < 1e-5F);
      CHECK(std::abs(sample.pg_weight - 1.0F) < 1e-4F);
      ++with_move;
      if (sample.value_weight == 0) ++exploratory;
    }
    CHECK(with_move > 20);
    CHECK(exploratory == 3);  // one per game, the only sample kept from before the exploration ends
  }
  // Off-view value samples: every decision's value sample has a twin from the
  // other player's view, without actions, whose targets are the mover's with
  // the seats swapped.
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.3;
    sp.value_bootstrap = "network";
    sp.value_luck_head = true;
    sp.value_sample_probability_roll = 0.0;
    sp.value_sample_probability_offview = 1.0;
    sp.policy_gradient = true;
    AzSelfPlayGame game(sp, 91);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 2) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    CHECK(samples.size() >= 20 && samples.size() % 2 == 0);
    for (std::size_t i = 0; i + 1 < samples.size(); i += 2) {
      const AzSample& mover = samples[i];
      const AzSample& twin = samples[i + 1];
      CHECK(!mover.action_ids.empty() && mover.taken >= 0 && mover.pg_weight > 0.0F);
      CHECK(twin.action_ids.empty() && twin.taken < 0 && twin.pg_weight == 0.0F && twin.roll < 0 && twin.value_weight == 1);
      CHECK(std::abs(twin.value_target[0] - mover.value_target[1]) < 1e-6F);
      CHECK(std::abs(twin.value_target[1] - mover.value_target[0]) < 1e-6F);
      CHECK(twin.observation != mover.observation);
    }
  }
  // The policy gradient's own return: by default the value target's; with no
  // outcome mix and lambda 0 it is the next turn's value (a uniform network
  // says one half) except where the game ends first.
  for (const bool own : {false, true}) {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.5;
    sp.value_bootstrap = "network";
    sp.value_outcome_mix = 0.5;
    sp.value_luck_head = true;
    sp.policy_gradient = true;
    if (own) sp.pg_td_lambda = sp.pg_outcome_mix = 0.0;
    AzSelfPlayGame game(sp, 93);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 2) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    int scored = 0, half = 0;
    for (const AzSample& sample : samples) {
      if (sample.pg_weight <= 0.0F) continue;
      ++scored;
      if (std::abs(sample.pg_target - 0.5F) < 1e-6F) ++half;
      if (!own) CHECK(std::abs(sample.pg_target - sample.value_target[0]) < 1e-6F);
    }
    CHECK(scored > 20);
    CHECK(own ? half > scored * 9 / 10 && half < scored + 1 : half < scored / 2);
  }
  // A frozen opponent: its decisions go to its own batch, one seat a game learns
  // (alternating), and every sample is that seat's: a decision of its own or a
  // roll it watches.
  {
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.3;
    sp.value_sample_probability_roll = 0.3;
    sp.value_bootstrap = "network";
    sp.value_outcome_mix = 1.0;
    sp.value_luck_head = true;
    sp.policy_gradient = true;
    sp.policy_gradient_probability = 1.0;
    sp.frozen_opponent = true;
    sp.card_luck_probability = 1.0;
    int cards = 0;
    AzSelfPlayGame game(sp, 92);
    AzUniformEvaluator evaluator;
    AzEvalBatch batch, frozen;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    int learner_decisions = 0, frozen_decisions = 0, learner = -1;
    while (records.size() < 4) {
      batch.Clear();
      frozen.Clear();
      const std::size_t before = records.size();
      const std::size_t first = samples.size();
      const bool waiting = game.Advance(batch, samples, records, &frozen);
      if (records.size() > before) {
        const AzGameRecord& record = records.back();
        CHECK(record.learner_seat == static_cast<int>(records.size() % 2));
        CHECK(record.learner_seat == learner);
        const float won = record.win_share[static_cast<std::size_t>(learner)];
        int decisions = 0;
        for (std::size_t i = first; i < samples.size(); ++i) {
          if (!record.truncated) CHECK(std::abs(samples[i].outcome[0] - won) < 1e-6F);
          if (samples[i].action_ids.empty()) {
            CHECK(samples[i].roll >= 0 && samples[i].pg_weight == 0.0F);
          } else {
            CHECK(samples[i].taken >= 0 && samples[i].pg_weight > 0.0F);
            CHECK(samples[i].roll < kNumDevTypes);  // a purchase carries its card
            cards += samples[i].roll >= 0;
            ++decisions;
          }
        }
        CHECK(decisions == learner_decisions);
        learner_decisions = 0;
        learner = -1;
      }
      if (!waiting) continue;
      CHECK(batch.Size() + frozen.Size() == 1);
      if (frozen.Size() == 1) {
        ++frozen_decisions;
        CHECK(frozen.states[0]->CurrentPlayer() != static_cast<int>((records.size() + 1) % 2));
      } else if (batch.Rows() > 0) {
        ++learner_decisions;
        learner = batch.states[0]->CurrentPlayer();
        CHECK(learner == static_cast<int>((records.size() + 1) % 2));
      }
      evaluator.Evaluate(batch);
      evaluator.Evaluate(frozen);
      game.Deliver(batch, &frozen);
    }
    CHECK(frozen_decisions > 0 && cards > 0);
  }
  // own_view: every player's returns are made of what it saw itself. Here the
  // two disagree about the same game (seat 0 gives itself 70%, seat 1 gives
  // itself 40%); with lambda 0 a move's score is its player's own next opinion,
  // never the other's. Purchases carry the card drawn, and the luck of the card
  // (a roll head that grows with the card's index) leaves the score unbiased.
  for (const double card_luck : {0.0, 1.0}) {
    struct Opinions : AzEvaluator {
      void Evaluate(AzEvalBatch& batch) override {
        AzUniformEvaluator().Evaluate(batch);
        batch.roll_values.assign(batch.values.size() * 11, 0.0F);
        for (int row = 0; row < batch.Size(); ++row) {
          const GameState& s = *batch.states[static_cast<std::size_t>(row)];
          const int observer = s.IsChanceNode() ? (s.TurnPlayer() + row) % 2 : s.CurrentPlayer();
          const float win = observer == 0 ? 0.7F : 0.4F;
          float* values = batch.values.data() + row * kAzSeats;
          values[0] = win, values[1] = 1.0F - win;
          for (int k = 0; k < 11; ++k) {
            float* after = batch.roll_values.data() + (row * 11 + k) * kAzSeats;
            after[0] = win + 0.02F * static_cast<float>(k - 5), after[1] = 1.0F - after[0];
          }
        }
      }
    };
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.2;
    sp.value_bootstrap = "network";
    sp.value_luck_head = true;
    sp.policy_gradient = true;
    sp.pg_td_lambda = sp.pg_outcome_mix = 0.0;
    sp.own_view = true;
    sp.card_luck_probability = card_luck;
    sp.pg_pick = 0.4;
    AzSelfPlayGame game(sp, 94);
    Opinions evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 40) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        CHECK(batch.Size() == (batch.Rows() == 0 ? 2 : 1));
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    double decisions = 0, weight = 0, luck = 0, luck_sq = 0;
    int scored = 0, own = 0, cards = 0, rolls = 0;
    for (const AzGameRecord& record : records) decisions += record.decisions;
    for (const AzSample& sample : samples) {
      if (sample.roll >= 0) {
        const float gap = sample.roll_target[0] - sample.value_target[0];
        CHECK(std::abs(gap + sample.roll_target[1] - sample.value_target[1]) < 1e-4F);
        if (sample.action_ids.empty()) {
          ++rolls;
          CHECK(std::abs(gap - 0.02F * static_cast<float>(sample.roll - 5)) < 1e-4F);
        } else {
          ++cards;
          CHECK(sample.roll < kNumDevTypes && std::abs(gap) < 0.0801F);
          luck += gap, luck_sq += gap * gap;
        }
      }
      if (sample.pg_weight <= 0.0F) continue;
      ++scored;
      weight += sample.pg_weight;
      if (std::abs(sample.pg_target - 0.7F) < 1e-5F || std::abs(sample.pg_target - 0.4F) < 1e-5F) ++own;
      CHECK(std::abs(sample.pg_target - sample.network_value) < 0.35F || sample.pg_target > 0.9F || sample.pg_target < 0.1F);
    }
    CHECK(rolls > 100);
    CHECK(std::abs(weight / decisions - 1.0) < 0.05);
    if (card_luck == 0.0) {
      CHECK(cards == 0 && own > scored * 9 / 10);
    } else {
      CHECK(cards > 200 && std::abs(luck) < 4.0 * std::sqrt(luck_sq));
      CHECK(own < scored * 9 / 10);
    }
  }
  // Short exploring games: one exploratory settlement each, scored at its
  // temperature, and every setup score is a full return to the turn the game
  // stops at, in the mover's own view.
  {
    struct Views : AzEvaluator {
      void Evaluate(AzEvalBatch& batch) override {
        AzUniformEvaluator().Evaluate(batch);
        for (int row = 0; row < batch.Size(); ++row) {
          const GameState& s = *batch.states[static_cast<std::size_t>(row)];
          const int observer = s.IsChanceNode() ? (s.TurnPlayer() + row) % 2 : s.CurrentPlayer();
          float* values = batch.values.data() + row * kAzSeats;
          // Only the stop knows better than one half, and the two views differ.
          values[0] = s.IsChanceNode() && s.Turn() >= 5 ? (observer == 0 ? 0.9F : 0.3F) : 0.5F;
          values[1] = 1.0F - values[0];
          float* logits = batch.logits.data() + batch.row_offsets[static_cast<std::size_t>(row)];
          for (int k = 0; k < batch.counts[static_cast<std::size_t>(row)]; ++k) logits[k] = k == 0 ? 4.0F : 0.0F;
        }
        batch.roll_values.assign(batch.values.size() * 11, 0.5F);
      }
    };
    AzSelfPlayConfig sp;
    sp.game.players = 2;
    sp.game.domestic_trade = false;
    sp.fast_search.simulations = 0;
    sp.full_search_probability = 0.0;
    sp.record_fast = false;
    sp.value_sample_probability = 0.2;
    sp.value_bootstrap = "network";
    sp.value_luck_head = true;
    sp.policy_gradient = true;
    sp.pg_td_lambda = sp.pg_outcome_mix = 0.0;
    sp.own_view = true;
    sp.pg_pick = 1.0;
    sp.short_game_probability = 1.0;
    sp.short_game_turns = 5;
    sp.setup_td_lambda = 1.0;
    sp.explore_setup_probability = 0.1;
    sp.explore_full_weight = true;
    AzSelfPlayGame game(sp, 95);
    Views evaluator;
    AzEvalBatch batch;
    std::vector<AzSample> samples;
    std::vector<AzGameRecord> records;
    while (records.size() < 60) {
      batch.Clear();
      if (game.Advance(batch, samples, records)) {
        evaluator.Evaluate(batch);
        game.Deliver(batch);
      }
    }
    int explored = 0, full = 0, other = 0;
    for (const AzSample& sample : samples) {
      if (sample.pg_weight <= 0.0F) continue;
      if (sample.pg_temperature > 1.0F) {
        ++explored;
        CHECK(sample.pg_weight == 1.0F);
        const double n = static_cast<double>(sample.action_ids.size()), top = std::exp(2.0);
        CHECK(std::abs(sample.behavior - (sample.taken == 0 ? top : 1.0) / (top + n - 1.0)) < 1e-4);
      }
      if (std::abs(sample.pg_target - 0.9F) < 1e-5F || std::abs(sample.pg_target - 0.3F) < 1e-5F) ++full;
      else if (std::abs(sample.pg_target - 0.5F) < 1e-5F) ++other;
      else CHECK(false);
    }
    CHECK(explored == 60 && full > explored && other > 0);
  }
  std::cout << "batched search: " << checked << " positions, network calls " << calls_one << " one leaf, " << calls_round
            << " per round, " << calls_parallel << " with 8 parallel leaves\n";
}

// PUCT move selection: the most visited action, or with select_by_policy the
// improved policy's best among actions with enough visits.
void TestPuctSelection() {
  AzUniformEvaluator evaluator;
  FastRng rng(3);
  for (const bool by_policy : {false, true}) {
    GameConfig config;
    config.seed = 21;
    GameState s(config);
    AzSearchConfig sc{.simulations = 96, .max_considered = 16, .gumbel_noise = false, .puct = true,
                      .select_by_policy = by_policy, .select_min_visits = 0.5F};
    std::vector<int> legal;
    int searched = 0;
    while (!s.IsTerminal() && searched < 60) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      s.LegalActions(legal);
      if (legal.size() == 1) {
        s.ApplyAction(legal[0]);
        continue;
      }
      AzSearch search;
      search.Begin(s, sc, rng.NextU64());
      AzEvalBatch batch;
      int request = -1;
      while (search.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
        evaluator.Evaluate(batch);
        search.Deliver(batch, request);
        batch.Clear();
      }
      const auto& actions = search.RootActions();
      const auto& visits = search.RootVisits();
      const auto& policy = search.ImprovedPolicy();
      const std::size_t pick = std::find(actions.begin(), actions.end(), search.SelectedAction()) - actions.begin();
      CHECK(pick < actions.size());
      const int max_visits = *std::max_element(visits.begin(), visits.end());
      if (!by_policy) {
        CHECK(visits[pick] == max_visits);
      } else {
        const float floor = std::max(1.0F, 0.5F * static_cast<float>(max_visits));
        CHECK(static_cast<float>(visits[pick]) >= floor);
        for (std::size_t i = 0; i < actions.size(); ++i) {
          if (static_cast<float>(visits[i]) >= floor) CHECK(policy[pick] >= policy[i]);
        }
      }
      s.ApplyAction(search.SelectedAction());
      ++searched;
    }
  }
}

void BenchEngine() {
  const auto start = std::chrono::steady_clock::now();
  long actions = 0;
  int games = 0;
  std::vector<int> legal;
  FastRng rng(9);
  for (std::uint64_t seed = 1; seed <= 300; ++seed) {
    GameConfig config;
    config.seed = seed;
    GameState s(config);
    while (!s.IsTerminal()) {
      if (s.IsChanceNode()) {
        s.ApplyRandomChance();
        continue;
      }
      s.LegalActions(legal);
      s.ApplyAction(HeuristicAction(s, legal));
      ++actions;
    }
    ++games;
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << "engine: " << games / seconds << " heuristic games/s, " << actions / seconds << " actions/s\n";
}

}  // namespace

// The text board: every intersection shows, a rival's hidden cards do not, and
// the viewer's own hand does.
void TestBoardText() {
  GameConfig config;
  CHECK(SetRuleOption(config, "duel", "1") && !SetRuleOption(config, "sims", "1"));
  CHECK(config.players == 2 && config.victory_target == 15 && config.discard_limit == 9 && config.friendly_robber_vp == 3);
  CHECK(!config.domestic_trade);
  GameConfig table;  // four players: with two, both see every steal
  table.seed = 11;
  GameState s(table);
  const std::string empty = BoardText(s, 0, false);
  for (int v = 0; v < kNumVertices; ++v) CHECK(empty.find(std::to_string(v)) != std::string::npos);
  int hidden = 0;
  while (!s.IsTerminal()) {
    if (s.IsChanceNode()) {
      s.ApplyRandomChance();
      continue;
    }
    const std::string rival = PlayerText(s, 1, 0, false);
    CHECK(rival.find("victory point") == std::string::npos);
    CHECK(rival.find(" " + std::to_string(s.PublicVictoryPoints(1)) + " VP") != std::string::npos);
    CHECK((rival.find("unknown") != std::string::npos) == (s.UnknownCards(0, 1) > 0));
    hidden += s.UnknownCards(0, 1) > 0;
    if (s.Player(0).dev[kVictoryPoint] > 0) CHECK(PlayerText(s, 0, 0, false).find("victory point") != std::string::npos);
    s.ApplyAction(HeuristicAction(s, s.LegalActions()));
  }
  CHECK(hidden > 0);
  CHECK(BoardText(s, 0, true).find("\033[") != std::string::npos && BoardText(s, 0, false).find('\033') == std::string::npos);
}

// A snapshot of `g` as another program would send it for the player to move.
JsonValue::Object SnapshotOf(const GameState& g, int setup_index) {
  const int me = g.CurrentPlayer();
  const auto list = [](int size, const std::function<int(int)>& at) {
    JsonValue::Array out;
    for (int i = 0; i < size; ++i) out.push_back(static_cast<double>(at(i)));
    return JsonValue(out);
  };
  JsonValue::Array players;
  for (int p = 0; p < g.NumPlayers(); ++p) {
    const PlayerState& ps = g.Player(p);
    const auto counts = [&](const auto& of) { return list(static_cast<int>(of.size()), [&](int i) { return of[static_cast<std::size_t>(i)]; }); };
    players.push_back(JsonValue::Object{{"devPlayed", counts(ps.dev_played)}, {"dev", counts(ps.dev)}, {"devNew", counts(ps.dev_new)},
                                        {"devCount", ps.DevCount()}, {"discardOwed", ps.discard_owed},
                                        {"resources", counts(ps.resources)}, {"known", counts(p == me ? ps.resources : g.KnownResources(me, p))},
                                        {"publicKnown", counts(g.PublicKnownResources(p))}, {"cards", ps.ResourceCount()}});
  }
  const bool setup_road = g.CurrentPhase() == Phase::kSetupRoad;
  const int last = setup_road ? Board().edge_vertices[static_cast<std::size_t>(g.LegalActions()[0] - kActRoad)][0] : -1;
  return {{"players", g.NumPlayers()}, {"terrain", list(kNumHexes, [&](int h) { return g.HexTerrain(h); })},
          {"number", list(kNumHexes, [&](int h) { return g.HexNumber(h); })}, {"robber", g.RobberHex()},
          {"vertexPort", list(kNumVertices, [&](int v) { return g.VertexPort(v); })},
          {"vertexOwner", list(kNumVertices, [&](int v) { return g.VertexOwner(v); })},
          {"vertexCity", list(kNumVertices, [&](int v) { return g.VertexIsCity(v); })},
          {"edgeOwner", list(kNumEdges, [&](int e) { return g.EdgeOwner(e); })},
          {"bank", list(kNumResources, [&](int r) { return g.Bank(r); })},
          {"devDeck", list(kNumDevTypes, [&](int t) { return g.DevDeckCount(t); })},
          {"turnPlayer", me}, {"current", me},  // as other programs count it, in the setup too
          {"phase", std::string(setup_road ? "setup_road" : g.CurrentPhase() == Phase::kSetupSettlement ? "setup_settlement" : "main")},
          {"setupIndex", setup_index}, {"lastSetupVertex", last}, {"turn", g.Turn()}, {"rolled", g.CurrentPhase() == Phase::kMain},
          {"devPlayed", g.DevPlayedThisTurn()}, {"freeRoads", 0}, {"lastRoll", g.LastRoll()}, {"knightRobber", false},
          {"longestRoad", g.LongestRoadHolder()}, {"largestArmy", g.LargestArmyHolder()}, {"playerState", players}};
}

// A setup position loaded from a snapshot gives the network the same input as
// the position reached by playing, whichever seat is placing.
void TestSetupSnapshot() {
  GameConfig config;
  config.players = 2;
  config.domestic_trade = false;
  GameState g(config);
  for (int step = 0; step < 8; ++step) {
    const int me = g.CurrentPlayer();
    std::vector<float> played(GameState::kObservationSize), loaded(GameState::kObservationSize);
    g.EncodeObservation(me, played.data());
    GameState::FromSnapshot(SnapshotOf(g, step / 2), me).EncodeObservation(me, loaded.data());
    CHECK(played == loaded);
    g.ApplyAction(g.LegalActions()[0]);
  }
  CHECK(g.CurrentPhase() == Phase::kPreRoll);
}

// Snapshots carry how long development cards have been held; without that a
// card counts as new, which says nothing about its type.
void TestDevTurnsSnapshot() {
  GameConfig config;
  config.players = 2;
  config.domestic_trade = false;
  int compared = 0;
  for (std::uint64_t seed = 1; compared < 50; ++seed) {
    config.seed = seed;
    GameState g(config);
    while (!g.IsTerminal() && compared < 50) {
      if (g.IsChanceNode()) {
        g.ApplyRandomChance();
        continue;
      }
      const int me = g.CurrentPlayer(), cards = g.Player(1 - me).DevCount();
      if (g.CurrentPhase() == Phase::kMain && cards > 0) {
        JsonValue::Object snapshot = SnapshotOf(g, 4);
        const GameState bare = GameState::FromSnapshot(snapshot, me);
        JsonValue::Array turns;
        for (int slot = 0; slot < cards; ++slot) {
          CHECK(bare.DevTurnsHeld(1 - me, slot) == 0);
          turns.push_back(g.Turn() - 2 * g.DevTurnsHeld(1 - me, slot));
        }
        JsonValue::Array seats(2);
        seats[static_cast<std::size_t>(me)] = JsonValue::Array{};
        seats[static_cast<std::size_t>(1 - me)] = turns;
        snapshot["devTurns"] = seats;
        const GameState loaded = GameState::FromSnapshot(snapshot, me);
        for (int slot = 0; slot < cards; ++slot) CHECK(loaded.DevTurnsHeld(1 - me, slot) == g.DevTurnsHeld(1 - me, slot));
        ++compared;
      }
      g.ApplyAction(HeuristicAction(g, g.LegalActions()));
    }
  }
}

// A made-up network: it likes the rule-based bot's move best, and its win chance
// follows the points and cards of the player it looks at.
class PointsEvaluator : public AzEvaluator {
 public:
  void Evaluate(AzEvalBatch& batch) override {
    batch.logits.assign(static_cast<std::size_t>(batch.Rows()), 0.0F);
    batch.values.assign(static_cast<std::size_t>(batch.Size()) * kAzSeats, 0.0F);
    batch.vps.assign(batch.values.size(), 0.0F);
    for (std::size_t d = 0; d < static_cast<std::size_t>(batch.Size()); ++d) {
      if (batch.counts[d] > 0) {
        const auto legal = batch.states[d]->LegalActions();
        const auto liked = std::find(legal.begin(), legal.end(), HeuristicAction(*batch.states[d], legal)) - legal.begin();
        batch.logits[static_cast<std::size_t>(batch.row_offsets[d] + liked)] = 2.0F;
      }
      const float* players = batch.observations.data() + d * static_cast<std::size_t>(kAzObservationSize) + GameState::kPlayerOffset;
      const float first = 1.0F / (1.0F + std::exp(-(Strength(players) - Strength(players + GameState::kPlayerFeatures))));
      batch.values[d * kAzSeats] = first;
      batch.values[d * kAzSeats + 1] = 1.0F - first;
    }
    rows += batch.Size();
  }
  long rows = 0;

 private:
  // Victory points and cards in hand (GameState::EncodeObservation).
  static float Strength(const float* player) { return 8.0F * player[4] + player[10]; }
};

GameConfig DuelConfig(std::uint64_t seed) {
  GameConfig config;
  config.seed = seed;
  CHECK(SetRuleOption(config, "duel", "1"));
  return config;
}

// The play-time search of 1v1 games (rollout_search.hpp).
void TestRolloutSearch() {
  PointsEvaluator network;
  // `others`: rows of other searches in front, as in a match.
  const auto search = [&](const GameState& state, const RolloutConfig& config, std::uint64_t seed, int others) {
    RolloutSearch s;
    s.Begin(state, config, seed);
    AzEvalBatch batch;
    int request = -1;
    const GameState other;
    while (true) {
      batch.Clear();
      for (int k = 0; k < others; ++k) batch.Add(other, other.LegalActions());
      if (s.Step(batch, request) == AzSearch::Status::kDone) return s;
      network.Evaluate(batch);
      s.Deliver(batch, request);
    }
  };
  RolloutConfig config;
  config.samples = 32;
  config.setup_samples = 16;
  int searched = 0, overruled = 0, wins = 0;
  for (std::uint64_t seed = 1; searched < 60 || wins < 3; ++seed) {
    GameState g(DuelConfig(seed));
    FastRng rng(seed);
    while (!g.IsTerminal()) {
      if (g.IsChanceNode()) {
        g.ApplyRandomChance();
        continue;
      }
      const auto legal = g.LegalActions();
      int winning = -1;
      for (const int a : legal) {
        GameState next = g;
        next.ApplyAction(a);
        if (next.IsTerminal() && next.Winner() == g.CurrentPlayer()) winning = a;
      }
      if (legal.size() > 1 && (winning >= 0 || g.Turn() == 0 || rng.Uniform01() < 0.03)) {
        config.candidates = winning >= 0 ? kNumActions : 8;
        const RolloutSearch a = search(g, config, seed, 0), b = search(g, config, seed, 3);
        CHECK(g.IsLegal(a.SelectedAction()));
        CHECK(a.SelectedAction() == b.SelectedAction() && a.SelectedValue() == b.SelectedValue());
        ++searched;
        overruled += a.SelectedAction() != a.Candidates().front().action;
        if (winning >= 0) {
          // A win in hand is taken, unless the network's move wins as surely.
          GameState next = g;
          next.ApplyAction(a.SelectedAction());
          const auto& values = a.Candidates().front().values;
          const float sure = std::accumulate(values.begin(), values.end(), 0.0F) / static_cast<float>(values.size());
          CHECK((next.IsTerminal() && next.Winner() == g.CurrentPlayer()) || sure > 0.99F);
          ++wins;
        }
        // Without worlds it is the network's own choice, for one evaluation.
        RolloutConfig alone;
        alone.samples = alone.setup_samples = 0;
        const RolloutSearch c = search(g, alone, seed, 0);
        CHECK(c.SelectedAction() == HeuristicAction(g, legal) && c.Evaluations() == 1);
      }
      g.ApplyAction(HeuristicAction(g, legal));
    }
  }
  CHECK(overruled > 0);
  // Out of time: the round in progress is the last.
  GameState start(DuelConfig(3));
  RolloutSearch hurried;
  hurried.Begin(start, RolloutConfig{}, 1);
  AzEvalBatch batch;
  int request = -1;
  while (hurried.Step(batch, request) == AzSearch::Status::kNeedsEvaluation) {
    network.Evaluate(batch);
    hurried.Deliver(batch, request);
    hurried.Hurry();
    batch.Clear();
  }
  CHECK(hurried.Candidates().front().values.size() == static_cast<std::size_t>(RolloutConfig{}.round));
  // Only games of two without trades.
  for (const char* rule : {"players", "trade"}) {
    GameConfig other = DuelConfig(1);
    SetRuleOption(other, rule, rule == std::string("players") ? "3" : "1");
    bool refused = false;
    try {
      RolloutSearch s;
      s.Begin(GameState(other), config, 1);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused && !RolloutSearch::Supports(GameState(other)));
  }
  // In a match, one side alone searches this way.
  AzArenaConfig arena;
  CHECK(SetRuleOption(arena.game, "duel", "1"));
  arena.base_seeds = 4;
  PointsEvaluator searching_network;
  config.candidates = 8;
  AzAgent alone{.name = "alone", .kind = AzAgentKind::kNetwork, .evaluator = &network};
  AzAgent searching{.name = "searching", .kind = AzAgentKind::kNetwork, .evaluator = &searching_network, .rollouts = config};
  network.rows = 0;
  const AzArenaResult match = RunAzArena(arena, searching, alone);
  CHECK(match.games == 8);
  CHECK(network.rows > 0 && searching_network.rows > 50 * network.rows);
  std::cout << "rollout search: " << overruled << "/" << searched << " moves overruled, "
            << static_cast<double>(searching_network.rows) / static_cast<double>(network.rows) << " evaluations a decision\n";
}

int main() {
  TestTopology();
  TestRandomGames();
  TestDevBelief();
  TestHeuristicVsRandom();
  TestLongestRoad();
  TestWinAtTurnStart();
  TestVictoryTarget();
  TestDiscardLimit();
  TestFriendlyRobber();
  TestTrading();
  TestKnightOnlyBeforeRoll();
  TestHiddenSteal();
  TestSearch();
  TestSearch(true);
  TestPuctSelection();
  TestSymmetry();
  TestSparseSelfPlay();
  TestBlendedValueTargets();
  TestPairedRounds();
  TestBatchedSearch();
  TestSetupSnapshot();
  TestDevTurnsSnapshot();
  TestRolloutSearch();
  TestBoardText();
  BenchEngine();
  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "all tests passed\n";
  return 0;
}
