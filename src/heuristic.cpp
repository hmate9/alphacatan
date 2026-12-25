// Rule-based baseline player. It is the fixed yardstick for early training and a
// sanity check that the learned agent plays real Catan-like strategy.

#include <algorithm>
#include <array>
#include <limits>

#include "catan/game.hpp"

namespace catan_ai {
namespace {

constexpr std::array<double, kNumResources> kResourceWeight = {1.0, 1.0, 0.8, 1.1, 1.05};

bool Contains(const std::vector<int>& legal, int action) {
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

std::array<int, kNumResources> Production(const GameState& s, int player) {
  std::array<int, kNumResources> pips{};
  for (int v = 0; v < kNumVertices; ++v) {
    if (s.VertexOwner(v) != player) continue;
    for (int r = 0; r < kNumResources; ++r) pips[static_cast<std::size_t>(r)] += s.VertexPips(v, r) * (s.VertexIsCity(v) ? 2 : 1);
  }
  return pips;
}

double SpotScore(const GameState& s, int player, int v) {
  const auto production = Production(s, player);
  double score = 0.0;
  for (int r = 0; r < kNumResources; ++r) {
    const int pips = s.VertexPips(v, r);
    score += kResourceWeight[static_cast<std::size_t>(r)] * pips;
    if (pips > 0 && production[static_cast<std::size_t>(r)] == 0) score += 1.5;
  }
  const int port = s.VertexPort(v);
  if (port == kGenericPort) score += 0.8;
  if (port >= 0 && port < kNumResources) score += 0.25 * (production[static_cast<std::size_t>(port)] + s.VertexPips(v, port));
  return score;
}

bool OpenSpot(const GameState& s, int v) {
  if (s.VertexOwner(v) >= 0) return false;
  for (const int n : Board().vertex_neighbors[static_cast<std::size_t>(v)]) {
    if (s.VertexOwner(n) >= 0) return false;
  }
  return true;
}

// Value of extending a road along edge e: best open spot within two steps of
// the far endpoint.
double RoadScore(const GameState& s, int player, int e) {
  const Topology& board = Board();
  double best = 0.0;
  for (const int v : board.edge_vertices[static_cast<std::size_t>(e)]) {
    if (OpenSpot(s, v)) best = std::max(best, SpotScore(s, player, v));
    for (const int w : board.vertex_neighbors[static_cast<std::size_t>(v)]) {
      if (OpenSpot(s, w)) best = std::max(best, 0.7 * SpotScore(s, player, w));
    }
  }
  return best;
}

// Cards of `resource` held by all opponents together: public, since every
// card is either in the bank or in a hand.
int OpponentsHold(const GameState& s, int me, int resource) {
  return 19 - s.Bank(resource) - s.Player(me).resources[static_cast<std::size_t>(resource)];
}

std::array<int, kNumResources> Cost(int target) {
  switch (target) {
    case 0: return {0, 0, 0, 2, 3};  // city
    case 1: return {1, 1, 1, 1, 0};  // settlement
    case 2: return {0, 0, 1, 1, 1};  // development card
    default: return {1, 1, 0, 0, 0};  // road
  }
}

// What the player is saving for: 0 city, 1 settlement, 2 dev card, 3 road.
int Target(const GameState& s, int player) {
  const PlayerState& ps = s.Player(player);
  bool has_settlement = false, spot = false, any_open = false;
  for (int v = 0; v < kNumVertices; ++v) {
    if (s.VertexOwner(v) == player && !s.VertexIsCity(v)) has_settlement = true;
    if (OpenSpot(s, v)) {
      any_open = true;
      for (const int e : Board().vertex_edges[static_cast<std::size_t>(v)]) {
        if (s.EdgeOwner(e) == player) spot = true;
      }
    }
  }
  if (spot && ps.settlements_left > 0) return 1;
  if (has_settlement && ps.cities_left > 0) return 0;
  if (any_open && ps.roads_left > 0 && ps.settlements_left > 0) return 3;
  return 2;
}

int BestBy(const std::vector<int>& legal, int lo, int hi, auto score) {
  int best = -1;
  double best_score = -std::numeric_limits<double>::infinity();
  for (const int a : legal) {
    if (a < lo || a >= hi) continue;
    const double value = score(a);
    if (value > best_score) {
      best_score = value;
      best = a;
    }
  }
  return best;
}

bool RobberOnMe(const GameState& s, int player) {
  for (const int v : Board().hex_vertices[static_cast<std::size_t>(s.RobberHex())]) {
    if (s.VertexOwner(v) == player) return true;
  }
  return false;
}

// One spare card for one card the next build lacks; -1 when there is none.
int WantedOffer(const GameState& s, int me) {
  const PlayerState& ps = s.Player(me);
  const auto need = Cost(Target(s, me));
  int want = -1, deficit = 0;
  for (int r = 0; r < kNumResources; ++r) {
    const int gap = need[static_cast<std::size_t>(r)] - ps.resources[static_cast<std::size_t>(r)];
    if (gap > deficit) {
      deficit = gap;
      want = r;
    }
  }
  if (want < 0) return -1;
  int give = -1, most_spare = 0;
  for (int r = 0; r < kNumResources; ++r) {
    const int spare = ps.resources[static_cast<std::size_t>(r)] - need[static_cast<std::size_t>(r)];
    if (r != want && spare > most_spare) {
      most_spare = spare;
      give = r;
    }
  }
  return give < 0 ? -1 : EncodeOffer({give, 1, want, 1});
}

}  // namespace

int HeuristicAction(const GameState& s, const std::vector<int>& legal) {
  if (legal.size() == 1) return legal.front();
  const int me = s.CurrentPlayer();
  const PlayerState& ps = s.Player(me);
  const Topology& board = Board();
  switch (s.CurrentPhase()) {
    case Phase::kSetupSettlement:
      return BestBy(legal, kActSettlement, kActCity, [&](int a) { return SpotScore(s, me, a - kActSettlement); });
    case Phase::kSetupRoad:
    case Phase::kRoadBuilding:
      return BestBy(legal, kActRoad, kActRobber, [&](int a) { return RoadScore(s, me, a - kActRoad); });
    case Phase::kPreRoll:
      if (Contains(legal, kActPlayKnight) && RobberOnMe(s, me)) return kActPlayKnight;
      return kActRoll;
    case Phase::kDiscard: {
      const auto keep = Cost(Target(s, me));
      return BestBy(legal, kActDiscard, kNumActions, [&](int a) {
        const int r = a - kActDiscard;
        return ps.resources[static_cast<std::size_t>(r)] - 2.0 * keep[static_cast<std::size_t>(r)] + 0.01 * r;
      });
    }
    case Phase::kMoveRobber:
      return BestBy(legal, kActRobber, kActSteal, [&](int a) {
        const int hex = a - kActRobber;
        const double pips = GameState::NumberPips(s.HexNumber(hex));
        double score = 0.0;
        for (const int v : board.hex_vertices[static_cast<std::size_t>(hex)]) {
          const int owner = s.VertexOwner(v);
          if (owner < 0) continue;
          const double weight = (s.VertexIsCity(v) ? 2.0 : 1.0) * pips;
          if (owner == me) {
            score -= 3.0 * weight + 5.0;
          } else {
            score += weight * (1.0 + 0.25 * s.PublicVictoryPoints(owner));
            if (s.Player(owner).ResourceCount() > 0) score += 0.5;
          }
        }
        return score;
      });
    case Phase::kSteal:
      return BestBy(legal, kActSteal, kActRoll, [&](int a) {
        const int victim = (s.TurnPlayer() + a - kActSteal + 1) % s.NumPlayers();
        return 10.0 * s.PublicVictoryPoints(victim) + s.Player(victim).ResourceCount();
      });
    case Phase::kYearOfPlenty: {
      const auto need = Cost(Target(s, me));
      return BestBy(legal, kActChoose, kActTrade, [&](int a) {
        const int r = a - kActChoose;
        return need[static_cast<std::size_t>(r)] - ps.resources[static_cast<std::size_t>(r)] + 0.01 * r;
      });
    }
    case Phase::kMonopoly:
      return BestBy(legal, kActChoose, kActTrade, [&](int a) {
        const int r = a - kActChoose;
        return static_cast<double>(OpponentsHold(s, me, r));
      });
    case Phase::kTradeResponse: {
      // Accept when the offer brings a card the next build needs, costs only
      // spare cards, loses no cards overall and does not help a player near the target.
      const TradeOffer& offer = s.CurrentOffer();
      const auto need = Cost(Target(s, me));
      const int receive = offer.give, pay = offer.get;
      const bool useful = ps.resources[static_cast<std::size_t>(receive)] < need[static_cast<std::size_t>(receive)];
      const bool spare = ps.resources[static_cast<std::size_t>(pay)] - need[static_cast<std::size_t>(pay)] >= offer.get_count;
      const bool fair = offer.give_count >= offer.get_count;
      const bool safe = s.PublicVictoryPoints(s.TurnPlayer()) < s.VictoryTarget() - 2;
      if (useful && spare && fair && safe && Contains(legal, kActAcceptTrade)) return kActAcceptTrade;
      return kActDeclineTrade;
    }
    case Phase::kTradeOffer: {
      const int offer = WantedOffer(s, me);
      if (offer >= 0 && Contains(legal, kActOffer + offer)) return kActOffer + offer;
      return legal.front();
    }
    case Phase::kTradeChoose:
      return BestBy(legal, kActTradeWith, kActCancelTrade, [&](int a) {
        const int partner = (me + a - kActTradeWith + 1) % s.NumPlayers();
        return -static_cast<double>(s.PublicVictoryPoints(partner));
      });
    case Phase::kMain:
      break;
    default:
      return legal.front();
  }

  // Main phase: build the most valuable thing available.
  int best = BestBy(legal, kActCity, kActRoad, [&](int a) {
    int pips = 0;
    for (int r = 0; r < kNumResources; ++r) pips += s.VertexPips(a - kActCity, r);
    return static_cast<double>(pips);
  });
  if (best >= 0) return best;
  best = BestBy(legal, kActSettlement, kActCity, [&](int a) { return SpotScore(s, me, a - kActSettlement); });
  if (best >= 0) return best;
  const int target = Target(s, me);
  if (target == 3) {
    best = BestBy(legal, kActRoad, kActRobber, [&](int a) { return RoadScore(s, me, a - kActRoad); });
    if (best >= 0) return best;
  }
  if (Contains(legal, kActPlayKnight) && (RobberOnMe(s, me) || ps.dev_played[kKnight] >= 2)) return kActPlayKnight;
  if (Contains(legal, kActPlayRoadBuilding) && target == 3) return kActPlayRoadBuilding;
  if (Contains(legal, kActPlayYearOfPlenty)) return kActPlayYearOfPlenty;
  if (Contains(legal, kActPlayMonopoly)) {
    int most = 0;
    for (int r = 0; r < kNumResources; ++r) {
      most = std::max(most, OpponentsHold(s, me, r));
    }
    if (most >= 4) return kActPlayMonopoly;
  }
  if (Contains(legal, kActBuyDev) && (target == 2 || ps.ResourceCount() >= 6)) return kActBuyDev;
  // Trade surplus for what the target still needs.
  const auto need = Cost(target);
  int want = -1, deficit = 0;
  for (int r = 0; r < kNumResources; ++r) {
    const int gap = need[static_cast<std::size_t>(r)] - ps.resources[static_cast<std::size_t>(r)];
    if (gap > deficit) {
      deficit = gap;
      want = r;
    }
  }
  if (want >= 0) {
    // First try one spare card for the missing one with another player.
    if (Contains(legal, kActProposeTrade)) {
      const int offer = WantedOffer(s, me);
      std::vector<int> offers;
      if (offer >= 0) {
        // Propose only if that exact offer is allowed (not made yet this turn).
        GameState probe = s;
        probe.ApplyAction(kActProposeTrade);
        probe.LegalActions(offers);
        if (Contains(offers, kActOffer + offer)) return kActProposeTrade;
      }
    }
    best = BestBy(legal, kActTrade, kActDiscard, [&](int a) {
      const int index = a - kActTrade;
      const int give = index / 4;
      const int j = index % 4;
      const int get = j < give ? j : j + 1;
      if (get != want) return -1e9;
      const int spare = ps.resources[static_cast<std::size_t>(give)] - need[static_cast<std::size_t>(give)];
      if (spare < s.TradeRate(me, give)) return -1e9;
      return static_cast<double>(spare);
    });
    if (best >= 0) {
      const int index = best - kActTrade;
      const int give = index / 4;
      if (ps.resources[static_cast<std::size_t>(give)] - need[static_cast<std::size_t>(give)] >= s.TradeRate(me, give)) return best;
    }
  }
  if (Contains(legal, kActBuyDev)) return kActBuyDev;
  if (ps.ResourceCount() > s.DiscardLimit()) {
    // Avoid losing half the hand to a seven: build a road if nothing else.
    best = BestBy(legal, kActRoad, kActRobber, [&](int a) { return RoadScore(s, me, a - kActRoad); });
    if (best >= 0) return best;
  }
  return kActEndTurn;
}

}  // namespace catan_ai
