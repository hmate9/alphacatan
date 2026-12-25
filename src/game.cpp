#include "catan/game.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace catan_ai {
namespace {

constexpr std::array<int, kNumResources> kResourceCount = {19, 19, 19, 19, 19};
// 4 forest, 3 hills, 4 pasture, 4 fields, 3 mountains, 1 desert.
constexpr std::array<int, kNumHexes> kTerrainBag = {0, 0, 0, 0, 1, 1, 1, 2, 2, 2,
                                                    2, 3, 3, 3, 3, 4, 4, 4, 5};
constexpr std::array<int, 18> kNumberBag = {2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12};
constexpr std::array<int, kNumPorts> kPortBag = {0, 1, 2, 3, 4, 5, 5, 5, 5};
constexpr std::array<int, kNumDevTypes> kDevCounts = {14, 5, 2, 2, 2};
constexpr const char* kResourceNames[kNumResources] = {"wood", "brick", "sheep", "wheat", "ore"};
constexpr const char* kDevNames[kNumDevTypes] = {"knight", "vp", "road_building", "year_of_plenty",
                                                 "monopoly"};
constexpr const char* kTerrainNames[6] = {"forest", "hills", "pasture", "fields", "mountains",
                                          "desert"};

inline int TradeGet(int index) {
  const int give = index / 4;
  const int j = index % 4;
  return j < give ? j : j + 1;
}

}  // namespace

TradeOffer DecodeOffer(int index) {
  TradeOffer offer;
  offer.get_count = index % 2 + 1;
  index /= 2;
  offer.give_count = index % 2 + 1;
  index /= 2;
  offer.give = index / 4;
  const int j = index % 4;
  offer.get = j < offer.give ? j : j + 1;
  return offer;
}

int EncodeOffer(const TradeOffer& offer) {
  const int j = offer.get < offer.give ? offer.get : offer.get - 1;
  return ((offer.give * 4 + j) * 2 + offer.give_count - 1) * 2 + offer.get_count - 1;
}

int PlayerState::ResourceCount() const {
  int total = 0;
  for (const auto count : resources) total += count;
  return total;
}

int PlayerState::DevCount() const {
  int total = 0;
  for (const auto count : dev) total += count;
  return total;
}

int GameState::NumberPips(int number) {
  if (number < 2 || number > 12 || number == 7) return 0;
  return 6 - std::abs(7 - number);
}

float GameState::DiceProbability(int sum) {
  if (sum < 2 || sum > 12) return 0.0F;
  return static_cast<float>(6 - std::abs(7 - sum)) / 36.0F;
}

int GameState::SampleDice(FastRng& rng) { return 2 + rng.Int(6) + rng.Int(6); }

GameState::GameState(const GameConfig& config)
    : players_(std::clamp(config.players, 2, kMaxPlayers)),
      max_turns_(config.max_turns),
      domestic_trade_(config.domestic_trade),
      victory_target_(std::max(3, config.victory_target)),
      discard_limit_(std::clamp(config.discard_limit, 1, 95)),
      friendly_robber_vp_(std::max(0, config.friendly_robber_vp)),
      rng_(MixSeed(config.seed)) {
  const Topology& board = Board();
  // Terrain and numbers: shuffle until no 6/8 tokens touch.
  std::array<int, kNumHexes> terrain = kTerrainBag;
  std::array<int, 18> numbers = kNumberBag;
  while (true) {
    rng_.Shuffle(terrain);
    rng_.Shuffle(numbers);
    int cursor = 0;
    for (int hex = 0; hex < kNumHexes; ++hex) {
      terrain_[static_cast<std::size_t>(hex)] = static_cast<std::uint8_t>(terrain[static_cast<std::size_t>(hex)]);
      if (terrain[static_cast<std::size_t>(hex)] == kDesert) {
        number_[static_cast<std::size_t>(hex)] = 0;
        robber_ = hex;
      } else {
        number_[static_cast<std::size_t>(hex)] = static_cast<std::uint8_t>(numbers[static_cast<std::size_t>(cursor++)]);
      }
    }
    bool ok = true;
    for (int hex = 0; hex < kNumHexes && ok; ++hex) {
      const int n = number_[static_cast<std::size_t>(hex)];
      if (n != 6 && n != 8) continue;
      for (const int other : board.hex_neighbors[static_cast<std::size_t>(hex)]) {
        const int m = number_[static_cast<std::size_t>(other)];
        if (m == 6 || m == 8) {
          ok = false;
          break;
        }
      }
    }
    if (ok) break;
  }
  std::array<int, kNumPorts> ports = kPortBag;
  rng_.Shuffle(ports);
  vertex_port_.fill(kNoPort);
  for (int port = 0; port < kNumPorts; ++port) {
    port_type_[static_cast<std::size_t>(port)] = static_cast<std::int8_t>(ports[static_cast<std::size_t>(port)]);
    for (const int v : board.edge_vertices[static_cast<std::size_t>(board.port_edges[static_cast<std::size_t>(port)])]) {
      vertex_port_[static_cast<std::size_t>(v)] = static_cast<std::int8_t>(ports[static_cast<std::size_t>(port)]);
    }
  }
  vertex_owner_.fill(-1);
  vertex_city_.fill(0);
  edge_owner_.fill(-1);
  for (int r = 0; r < kNumResources; ++r) bank_[static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(kResourceCount[static_cast<std::size_t>(r)]);
  int cursor = 0;
  for (int type = 0; type < kNumDevTypes; ++type) {
    for (int count = 0; count < kDevCounts[static_cast<std::size_t>(type)]; ++count) {
      dev_deck_[static_cast<std::size_t>(cursor++)] = static_cast<std::uint8_t>(type);
    }
  }
  dev_deck_size_ = static_cast<std::uint8_t>(cursor);
  rng_.Shuffle(dev_deck_.data(), dev_deck_size_);
  for (int p = 0; p < players_; ++p) {
    player_state_[static_cast<std::size_t>(p)].building_vp =
        static_cast<std::uint8_t>(std::clamp(config.bonus_vp, 0, 8));
  }
  phase_ = Phase::kSetupSettlement;
  setup_index_ = 0;
  current_ = 0;
  turn_player_ = 0;
}

int GameState::VertexPips(int v, int resource) const {
  int pips = 0;
  for (const int hex : Board().vertex_hexes[static_cast<std::size_t>(v)]) {
    if (terrain_[static_cast<std::size_t>(hex)] == resource) pips += NumberPips(number_[static_cast<std::size_t>(hex)]);
  }
  return pips;
}

int GameState::TradeRate(int player, int resource) const {
  const auto ports = player_state_[static_cast<std::size_t>(player)].ports;
  if (ports & (1U << resource)) return 2;
  if (ports & (1U << kGenericPort)) return 3;
  return 4;
}

int GameState::VictoryPoints(int player) const {
  return PublicVictoryPoints(player) + player_state_[static_cast<std::size_t>(player)].dev[kVictoryPoint];
}

int GameState::PublicVictoryPoints(int player) const {
  int vp = player_state_[static_cast<std::size_t>(player)].building_vp;
  if (longest_road_holder_ == player) vp += 2;
  if (largest_army_holder_ == player) vp += 2;
  return vp;
}

std::array<float, kMaxPlayers> GameState::Returns() const {
  std::array<float, kMaxPlayers> out{};
  if (!IsTerminal()) return out;
  if (winner_ >= 0) {
    out[static_cast<std::size_t>(winner_)] = 1.0F;
    return out;
  }
  int best = -1, leaders = 0;
  for (int p = 0; p < players_; ++p) {
    const int vp = VictoryPoints(p);
    if (vp > best) {
      best = vp;
      leaders = 1;
    } else if (vp == best) {
      ++leaders;
    }
  }
  for (int p = 0; p < players_; ++p) {
    if (VictoryPoints(p) == best) out[static_cast<std::size_t>(p)] = 1.0F / static_cast<float>(leaders);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Legality.

bool GameState::CanPlaceSettlement(int player, int v, bool setup) const {
  const Topology& board = Board();
  if (vertex_owner_[static_cast<std::size_t>(v)] >= 0) return false;
  for (const int n : board.vertex_neighbors[static_cast<std::size_t>(v)]) {
    if (vertex_owner_[static_cast<std::size_t>(n)] >= 0) return false;
  }
  if (setup) return true;
  for (const int e : board.vertex_edges[static_cast<std::size_t>(v)]) {
    if (edge_owner_[static_cast<std::size_t>(e)] == player) return true;
  }
  return false;
}

bool GameState::CanPlaceRoad(int player, int e) const {
  const Topology& board = Board();
  if (edge_owner_[static_cast<std::size_t>(e)] >= 0) return false;
  for (const int v : board.edge_vertices[static_cast<std::size_t>(e)]) {
    const int owner = vertex_owner_[static_cast<std::size_t>(v)];
    if (owner == player) return true;
    if (owner >= 0) continue;  // an opponent's building blocks the connection
    for (const int other : board.vertex_edges[static_cast<std::size_t>(v)]) {
      if (other != e && edge_owner_[static_cast<std::size_t>(other)] == player) return true;
    }
  }
  return false;
}

bool GameState::HasAnyRoadSpot(int player) const {
  if (player_state_[static_cast<std::size_t>(player)].roads_left == 0) return false;
  for (int e = 0; e < kNumEdges; ++e) {
    if (CanPlaceRoad(player, e)) return true;
  }
  return false;
}

bool GameState::CanPlayDev(int player, int card) const {
  if (dev_played_this_turn_ || player != turn_player_) return false;
  const PlayerState& ps = player_state_[static_cast<std::size_t>(player)];
  if (ps.dev[static_cast<std::size_t>(card)] <= ps.dev_new[static_cast<std::size_t>(card)]) return false;
  // Before rolling only the knight: road building, year of plenty and monopoly wait for the roll.
  if (card != kKnight && !rolled_this_turn_) return false;
  switch (card) {
    case kKnight:
      return true;
    case kRoadBuilding:
      return HasAnyRoadSpot(player);
    case kYearOfPlenty: {
      int bank = 0;
      for (const auto count : bank_) bank += count;
      return bank > 0;
    }
    case kMonopoly:
      return true;
    default:
      return false;
  }
}

bool GameState::CanPay(int player, int resource, int count) const {
  return player_state_[static_cast<std::size_t>(player)].resources[static_cast<std::size_t>(resource)] >= count;
}

bool GameState::CanOffer(int player, int offer_index) const {
  if (!domestic_trade_ || offers_this_turn_ >= kMaxOffersPerTurn) return false;
  const std::uint64_t word = offer_index < 64 ? offers_made_mask_ : offers_made_mask_hi_;
  if ((word >> (offer_index % 64)) & 1U) return false;
  const TradeOffer offer = DecodeOffer(offer_index);
  // Offers ask for a single card (1 for 1, or 2 for 1 in the taker's favour):
  // asking 2 for 1 in the offerer's favour almost never gets accepted, so those
  // offers were mostly wasted moves. The offer encoding still covers all 80 so
  // the network's action head is unchanged.
  if (offer.get_count != 1) return false;
  if (!CanPay(player, offer.give, offer.give_count)) return false;
  // Only offers some opponent might be able to pay, as far as the offerer's
  // card tracker can tell: otherwise the offer is a wasted move.
  for (int k = 1; k < players_; ++k) {
    const int other = (player + k) % players_;
    if (MostPossible(known_[static_cast<std::size_t>(player)][static_cast<std::size_t>(other)], other, offer.get) >=
        offer.get_count) {
      return true;
    }
  }
  return false;
}

int GameState::MostPossible(const std::array<std::uint8_t, kNumResources>& known, int player, int resource) const {
  int most = player_state_[static_cast<std::size_t>(player)].ResourceCount();
  for (int r = 0; r < kNumResources; ++r) {
    if (r != resource) most -= known[static_cast<std::size_t>(r)];
  }
  return most;
}

int GameState::UnknownCards(int observer, int player) const {
  int unknown = player_state_[static_cast<std::size_t>(player)].ResourceCount();
  for (const auto k : known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(player)]) unknown -= k;
  return unknown;
}

std::array<int, kNumResources> GameState::UnplacedResources(int observer) const {
  std::array<int, kNumResources> out{};
  for (int r = 0; r < kNumResources; ++r) {
    const auto ru = static_cast<std::size_t>(r);
    int held = kResourceCount[ru] - bank_[ru] - player_state_[static_cast<std::size_t>(observer)].resources[ru];
    for (int p = 0; p < players_; ++p) {
      if (p != observer) held -= known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(p)][ru];
    }
    out[ru] = held;
  }
  return out;
}

void GameState::LegalActions(std::vector<int>& out) const {
  out.clear();
  const Topology& board = Board();
  const int p = current_;
  const PlayerState& ps = player_state_[static_cast<std::size_t>(p)];
  const auto& r = ps.resources;
  switch (phase_) {
    case Phase::kSetupSettlement:
      for (int v = 0; v < kNumVertices; ++v) {
        if (CanPlaceSettlement(p, v, true)) out.push_back(kActSettlement + v);
      }
      break;
    case Phase::kSetupRoad:
      for (const int e : board.vertex_edges[static_cast<std::size_t>(last_setup_vertex_)]) {
        if (edge_owner_[static_cast<std::size_t>(e)] < 0) out.push_back(kActRoad + e);
      }
      break;
    case Phase::kPreRoll:
      out.push_back(kActRoll);
      if (CanPlayDev(p, kKnight)) out.push_back(kActPlayKnight);
      break;
    case Phase::kRollDice:
    case Phase::kGameOver:
      break;
    case Phase::kDiscard:
      for (int res = 0; res < kNumResources; ++res) {
        if (r[static_cast<std::size_t>(res)] > 0) out.push_back(kActDiscard + res);
      }
      break;
    case Phase::kMoveRobber: {
      const std::size_t first = out.size();
      for (int hex = 0; hex < kNumHexes; ++hex) {
        if (hex == robber_) continue;
        bool open = true;
        for (const int v : board.hex_vertices[static_cast<std::size_t>(hex)]) {
          const int owner = vertex_owner_[static_cast<std::size_t>(v)];
          if (owner >= 0 && RobberProtected(owner)) open = false;
        }
        if (open) out.push_back(kActRobber + hex);
      }
      if (out.size() == first) {  // nowhere open: the rule lifts for this move
        for (int hex = 0; hex < kNumHexes; ++hex) {
          if (hex != robber_) out.push_back(kActRobber + hex);
        }
      }
      break;
    }
    case Phase::kSteal:
      for (int k = 1; k < players_; ++k) {
        if (CanStealFrom((turn_player_ + k) % players_)) out.push_back(kActSteal + k - 1);
      }
      break;
    case Phase::kMain: {
      const bool settle = ps.settlements_left > 0 && r[kWood] && r[kBrick] && r[kSheep] && r[kWheat];
      if (settle) {
        for (int v = 0; v < kNumVertices; ++v) {
          if (CanPlaceSettlement(p, v, false)) out.push_back(kActSettlement + v);
        }
      }
      if (ps.cities_left > 0 && r[kWheat] >= 2 && r[kOre] >= 3) {
        for (int v = 0; v < kNumVertices; ++v) {
          if (vertex_owner_[static_cast<std::size_t>(v)] == p && !vertex_city_[static_cast<std::size_t>(v)]) {
            out.push_back(kActCity + v);
          }
        }
      }
      if (ps.roads_left > 0 && r[kWood] && r[kBrick]) {
        for (int e = 0; e < kNumEdges; ++e) {
          if (CanPlaceRoad(p, e)) out.push_back(kActRoad + e);
        }
      }
      out.push_back(kActEndTurn);
      if (dev_deck_size_ > 0 && r[kSheep] && r[kWheat] && r[kOre]) out.push_back(kActBuyDev);
      if (CanPlayDev(p, kKnight)) out.push_back(kActPlayKnight);
      if (CanPlayDev(p, kRoadBuilding)) out.push_back(kActPlayRoadBuilding);
      if (CanPlayDev(p, kYearOfPlenty)) out.push_back(kActPlayYearOfPlenty);
      if (CanPlayDev(p, kMonopoly)) out.push_back(kActPlayMonopoly);
      for (int give = 0; give < kNumResources; ++give) {
        if (r[static_cast<std::size_t>(give)] < TradeRate(p, give)) continue;
        for (int j = 0; j < 4; ++j) {
          const int get = j < give ? j : j + 1;
          if (bank_[static_cast<std::size_t>(get)] > 0) out.push_back(kActTrade + give * 4 + j);
        }
      }
      if (domestic_trade_ && offers_this_turn_ < kMaxOffersPerTurn) {
        for (int offer = 0; offer < kNumOffers; ++offer) {
          if (CanOffer(p, offer)) {
            out.push_back(kActProposeTrade);
            break;
          }
        }
      }
      break;
    }
    case Phase::kTradeOffer:
      for (int offer = 0; offer < kNumOffers; ++offer) {
        if (CanOffer(p, offer)) out.push_back(kActOffer + offer);
      }
      break;
    case Phase::kTradeResponse:
      out.push_back(kActDeclineTrade);
      if (CanPay(p, offer_.get, offer_.get_count)) out.push_back(kActAcceptTrade);
      break;
    case Phase::kTradeChoose:
      out.push_back(kActCancelTrade);
      for (int k = 1; k < players_; ++k) {
        if (trade_answer_[static_cast<std::size_t>((turn_player_ + k) % players_)] == 1) out.push_back(kActTradeWith + k - 1);
      }
      break;
    case Phase::kRoadBuilding:
      for (int e = 0; e < kNumEdges; ++e) {
        if (CanPlaceRoad(p, e)) out.push_back(kActRoad + e);
      }
      break;
    case Phase::kYearOfPlenty:
      for (int res = 0; res < kNumResources; ++res) {
        if (bank_[static_cast<std::size_t>(res)] > 0) out.push_back(kActChoose + res);
      }
      break;
    case Phase::kMonopoly:
      for (int res = 0; res < kNumResources; ++res) out.push_back(kActChoose + res);
      break;
  }
}

std::vector<int> GameState::LegalActions() const {
  std::vector<int> out;
  out.reserve(32);
  LegalActions(out);
  return out;
}

bool GameState::IsLegal(int action) const {
  const auto legal = LegalActions();
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

// ---------------------------------------------------------------------------
// Transitions.

void GameState::Gain(int player, int resource, int amount) {
  PlayerState& ps = player_state_[static_cast<std::size_t>(player)];
  Transfer(-1, player, resource, amount);
  ps.resources_gained = static_cast<std::uint16_t>(ps.resources_gained + amount);
}

// Public movement of `count` cards; -1 is the bank.
void GameState::Transfer(int from, int to, int resource, int count) {
  if (count <= 0) return;
  const auto r = static_cast<std::size_t>(resource);
  if (from < 0) {
    bank_[r] = static_cast<std::uint8_t>(bank_[r] - count);
  } else {
    auto& have = player_state_[static_cast<std::size_t>(from)].resources[r];
    if (have < count) throw std::logic_error("cannot afford");
    have = static_cast<std::uint8_t>(have - count);
    KnowSpend(from, resource, count);
  }
  if (to < 0) {
    bank_[r] = static_cast<std::uint8_t>(bank_[r] + count);
  } else {
    auto& have = player_state_[static_cast<std::size_t>(to)].resources[r];
    have = static_cast<std::uint8_t>(have + count);
    KnowGain(to, resource, count);
  }
}

void GameState::KnowGain(int player, int resource, int count) {
  const auto p = static_cast<std::size_t>(player), r = static_cast<std::size_t>(resource);
  for (int o = 0; o < players_; ++o) {
    if (o != player) known_[static_cast<std::size_t>(o)][p][r] = static_cast<std::uint8_t>(known_[static_cast<std::size_t>(o)][p][r] + count);
  }
  public_known_[p][r] = static_cast<std::uint8_t>(public_known_[p][r] + count);
}

// Cards of a known type leave the hand: certain ones first, the rest were
// among the unknown cards.
void GameState::KnowSpend(int player, int resource, int count) {
  const auto p = static_cast<std::size_t>(player), r = static_cast<std::size_t>(resource);
  auto spend = [&](std::uint8_t& known) { known = static_cast<std::uint8_t>(std::max(0, known - count)); };
  for (int o = 0; o < players_; ++o) {
    if (o != player) spend(known_[static_cast<std::size_t>(o)][p][r]);
  }
  spend(public_known_[p][r]);
}

void GameState::KnowReveal(int player, int resource, int count) {
  const auto p = static_cast<std::size_t>(player), r = static_cast<std::size_t>(resource);
  auto reveal = [&](std::uint8_t& known) { known = static_cast<std::uint8_t>(std::max<int>(known, count)); };
  for (int o = 0; o < players_; ++o) {
    if (o != player) reveal(known_[static_cast<std::size_t>(o)][p][r]);
  }
  reveal(public_known_[p][r]);
}

// The thief and the victim see the card; everyone else only knows the victim
// lost one card, which may have been any of the certain ones.
void GameState::KnowSteal(int thief, int victim, int resource) {
  const auto t = static_cast<std::size_t>(thief), v = static_cast<std::size_t>(victim), r = static_cast<std::size_t>(resource);
  auto blur = [](std::array<std::uint8_t, kNumResources>& known) {
    for (auto& k : known) k = static_cast<std::uint8_t>(std::max(0, k - 1));
  };
  for (int o = 0; o < players_; ++o) {
    if (o == victim) continue;
    auto& known = known_[static_cast<std::size_t>(o)][v];
    if (o == thief) {
      known[r] = static_cast<std::uint8_t>(std::max(0, known[r] - 1));
    } else {
      blur(known);
    }
  }
  blur(public_known_[v]);
  known_[v][t][r] = static_cast<std::uint8_t>(known_[v][t][r] + 1);
}

void GameState::Pay(int player, int wood, int brick, int sheep, int wheat, int ore) {
  const PlayerState& ps = player_state_[static_cast<std::size_t>(player)];
  const int cost[kNumResources] = {wood, brick, sheep, wheat, ore};
  for (int r = 0; r < kNumResources; ++r) {
    if (ps.resources[static_cast<std::size_t>(r)] < cost[r]) throw std::logic_error("cannot afford");
  }
  for (int r = 0; r < kNumResources; ++r) Transfer(player, -1, r, cost[r]);
}

int GameState::RandomResourceOf(int player) {
  const PlayerState& ps = player_state_[static_cast<std::size_t>(player)];
  int pick = rng_.Int(ps.ResourceCount());
  for (int r = 0; r < kNumResources; ++r) {
    pick -= ps.resources[static_cast<std::size_t>(r)];
    if (pick < 0) return r;
  }
  return -1;
}

void GameState::PlaceSettlement(int player, int v) {
  PlayerState& ps = player_state_[static_cast<std::size_t>(player)];
  vertex_owner_[static_cast<std::size_t>(v)] = static_cast<std::int8_t>(player);
  --ps.settlements_left;
  ++ps.building_vp;
  const int port = vertex_port_[static_cast<std::size_t>(v)];
  if (port >= 0) ps.ports = static_cast<std::uint8_t>(ps.ports | (1U << port));
}

void GameState::Finish(int winner, bool truncated) {
  winner_ = winner;
  truncated_ = truncated;
  phase_ = Phase::kGameOver;
}

void GameState::CheckWin() {
  if (phase_ == Phase::kGameOver || phase_ == Phase::kSetupSettlement || phase_ == Phase::kSetupRoad) return;
  if (VictoryPoints(turn_player_) >= victory_target_) Finish(turn_player_, false);
}

int GameState::ComputeRoadLength(int player) const {
  const Topology& board = Board();
  std::bitset<kNumEdges> used;
  // Iterative-deepening style DFS with an explicit recursion helper.
  struct Dfs {
    const Topology& board;
    const std::array<std::int8_t, kNumEdges>& edges;
    const std::array<std::int8_t, kNumVertices>& vertices;
    int player;
    std::bitset<kNumEdges>& used;
    int Run(int v) {
      int best = 0;
      for (const int e : board.vertex_edges[static_cast<std::size_t>(v)]) {
        if (edges[static_cast<std::size_t>(e)] != player || used[static_cast<std::size_t>(e)]) continue;
        used.set(static_cast<std::size_t>(e));
        const auto& ends = board.edge_vertices[static_cast<std::size_t>(e)];
        const int w = ends[0] == v ? ends[1] : ends[0];
        int length = 1;
        const int owner = vertices[static_cast<std::size_t>(w)];
        if (owner < 0 || owner == player) length += Run(w);
        used.reset(static_cast<std::size_t>(e));
        best = std::max(best, length);
      }
      return best;
    }
  } dfs{board, edge_owner_, vertex_owner_, player, used};
  int best = 0;
  for (int v = 0; v < kNumVertices; ++v) {
    bool touches = false;
    for (const int e : board.vertex_edges[static_cast<std::size_t>(v)]) {
      if (edge_owner_[static_cast<std::size_t>(e)] == player) touches = true;
    }
    if (touches) best = std::max(best, dfs.Run(v));
  }
  return best;
}

void GameState::UpdateLongestRoad() {
  std::array<int, kMaxPlayers> length{};
  for (int p = 0; p < players_; ++p) {
    length[static_cast<std::size_t>(p)] = ComputeRoadLength(p);
    player_state_[static_cast<std::size_t>(p)].road_length = static_cast<std::uint8_t>(length[static_cast<std::size_t>(p)]);
  }
  if (longest_road_holder_ >= 0) {
    const int held = length[static_cast<std::size_t>(longest_road_holder_)];
    bool keeps = held >= 5;
    for (int p = 0; p < players_ && keeps; ++p) {
      if (p != longest_road_holder_ && length[static_cast<std::size_t>(p)] > held) keeps = false;
    }
    if (keeps) return;
    longest_road_holder_ = -1;
  }
  int best = 4, holder = -1, count = 0;
  for (int p = 0; p < players_; ++p) {
    const int l = length[static_cast<std::size_t>(p)];
    if (l > best) {
      best = l;
      holder = p;
      count = 1;
    } else if (l == best && best >= 5) {
      ++count;
    }
  }
  if (holder >= 0 && count == 1) longest_road_holder_ = holder;
}

void GameState::UpdateLargestArmy(int player) {
  const int knights = player_state_[static_cast<std::size_t>(player)].dev_played[kKnight];
  if (knights < 3 || largest_army_holder_ == player) return;
  if (largest_army_holder_ < 0 ||
      knights > player_state_[static_cast<std::size_t>(largest_army_holder_)].dev_played[kKnight]) {
    largest_army_holder_ = player;
  }
}

void GameState::Produce(int sum) {
  const Topology& board = Board();
  std::array<std::array<int, kNumResources>, kMaxPlayers> demand{};
  for (int hex = 0; hex < kNumHexes; ++hex) {
    if (number_[static_cast<std::size_t>(hex)] != sum || hex == robber_) continue;
    const int res = terrain_[static_cast<std::size_t>(hex)];
    for (const int v : board.hex_vertices[static_cast<std::size_t>(hex)]) {
      const int owner = vertex_owner_[static_cast<std::size_t>(v)];
      if (owner >= 0) demand[static_cast<std::size_t>(owner)][static_cast<std::size_t>(res)] += vertex_city_[static_cast<std::size_t>(v)] ? 2 : 1;
    }
  }
  for (int res = 0; res < kNumResources; ++res) {
    int total = 0, claimants = 0;
    for (int p = 0; p < players_; ++p) {
      const int d = demand[static_cast<std::size_t>(p)][static_cast<std::size_t>(res)];
      total += d;
      claimants += d > 0 ? 1 : 0;
    }
    if (total == 0) continue;
    const int bank = bank_[static_cast<std::size_t>(res)];
    if (total <= bank) {
      for (int p = 0; p < players_; ++p) {
        const int d = demand[static_cast<std::size_t>(p)][static_cast<std::size_t>(res)];
        if (d > 0) Gain(p, res, d);
      }
    } else if (claimants == 1) {
      for (int p = 0; p < players_; ++p) {
        if (demand[static_cast<std::size_t>(p)][static_cast<std::size_t>(res)] > 0 && bank > 0) Gain(p, res, bank);
      }
    }
  }
}

void GameState::StartDiscardsOrRobber() {
  for (int p = 0; p < players_; ++p) {
    PlayerState& ps = player_state_[static_cast<std::size_t>(p)];
    const int cards = ps.ResourceCount();
    ps.discard_owed = static_cast<std::uint8_t>(cards > discard_limit_ ? cards / 2 : 0);
  }
  return_phase_ = Phase::kMain;
  phase_ = Phase::kDiscard;
  current_ = turn_player_;
  AdvanceDiscard();
}

void GameState::AdvanceDiscard() {
  for (int k = 0; k < players_; ++k) {
    const int p = (current_ + k) % players_;
    if (player_state_[static_cast<std::size_t>(p)].discard_owed > 0) {
      current_ = p;
      return;
    }
  }
  current_ = turn_player_;
  phase_ = Phase::kMoveRobber;
}

bool GameState::RobberProtected(int player) const {
  return friendly_robber_vp_ > 0 && PublicVictoryPoints(player) < friendly_robber_vp_;
}

bool GameState::CanStealFrom(int victim) const {
  if (victim == turn_player_ || player_state_[static_cast<std::size_t>(victim)].ResourceCount() == 0) return false;
  if (RobberProtected(victim)) return false;
  for (const int v : Board().hex_vertices[static_cast<std::size_t>(robber_)]) {
    if (vertex_owner_[static_cast<std::size_t>(v)] == victim) return true;
  }
  return false;
}

void GameState::AfterRobberMoved() {
  for (int k = 1; k < players_; ++k) {
    if (CanStealFrom((turn_player_ + k) % players_)) {
      phase_ = Phase::kSteal;
      return;
    }
  }
  FinishRobber();
}

void GameState::FinishRobber() { phase_ = return_phase_; }

void GameState::ApplySteal(int action, int resource) {
  const int victim = (turn_player_ + (action - kActSteal) + 1) % players_;
  if (resource >= 0) {
    player_state_[static_cast<std::size_t>(victim)].resources[static_cast<std::size_t>(resource)]--;
    player_state_[static_cast<std::size_t>(turn_player_)].resources[static_cast<std::size_t>(resource)]++;
    KnowSteal(turn_player_, victim, resource);
  }
  FinishRobber();
}

int GameState::DevDeckCount(int type) const {
  return static_cast<int>(std::count(dev_deck_.begin(), dev_deck_.begin() + dev_deck_size_, static_cast<std::uint8_t>(type)));
}

void GameState::PutDevOnTop(int type) {
  const auto end = dev_deck_.begin() + dev_deck_size_;
  const auto at = std::find(dev_deck_.begin(), end, static_cast<std::uint8_t>(type));
  if (at == end) throw std::logic_error("no such development card in the deck");
  std::iter_swap(at, end - 1);
}

void GameState::EndTurn() {
  PlayerState& ps = player_state_[static_cast<std::size_t>(turn_player_)];
  ps.dev_new.fill(0);
  dev_played_this_turn_ = false;
  rolled_this_turn_ = false;
  ResetTradeTurn();
  ++turn_;
  if (max_turns_ > 0 && turn_ >= max_turns_) {
    Finish(-1, true);
    return;
  }
  turn_player_ = (turn_player_ + 1) % players_;
  current_ = turn_player_;
  phase_ = Phase::kPreRoll;
  // Points gained on another player's turn (a longest road changing hands)
  // win as soon as this player's turn begins.
  CheckWin();
}

void GameState::ResetTradeTurn() {
  offers_this_turn_ = 0;
  offers_made_mask_ = 0;
  offers_made_mask_hi_ = 0;
  trade_answer_.fill(0);
}

// Moves to the first opponent (in seat order from the turn player) who has not
// answered the offer and might be able to pay for it; with none left, to the
// offerer's choice or back to the main phase. In play, opponents answer in seat
// order, so this is the next one after the last to answer; a trade imported
// from a snapshot (where answers arrive in any order) asks exactly the players
// still pending.
void GameState::AdvanceTradeResponse() {
  for (int k = 1; k < players_; ++k) {
    const int seat = (turn_player_ + k) % players_;
    // Skip only players everyone can see are unable to pay: asking the rest
    // reveals nothing (a player who cannot pay simply declines).
    if (trade_answer_[static_cast<std::size_t>(seat)] == 0 && MostPossible(public_known_[static_cast<std::size_t>(seat)], seat, offer_.get) >= offer_.get_count) {
      current_ = seat;
      phase_ = Phase::kTradeResponse;
      return;
    }
  }
  current_ = turn_player_;
  bool accepted = false;
  for (int k = 1; k < players_; ++k) accepted = accepted || trade_answer_[static_cast<std::size_t>((turn_player_ + k) % players_)] == 1;
  phase_ = accepted ? Phase::kTradeChoose : Phase::kMain;
}

void GameState::ApplyChance(int sum) {
  if (phase_ != Phase::kRollDice) throw std::logic_error("not a chance node");
  last_roll_ = sum;
  rolled_this_turn_ = true;
  if (sum == 7) {
    StartDiscardsOrRobber();
  } else {
    Produce(sum);
    phase_ = Phase::kMain;
  }
}

void GameState::ApplyAction(int action) {
  const Topology& board = Board();
  const int p = current_;
  PlayerState& ps = player_state_[static_cast<std::size_t>(p)];
  switch (phase_) {
    case Phase::kSetupSettlement: {
      const int v = action - kActSettlement;
      PlaceSettlement(p, v);
      if (setup_index_ >= players_) {
        for (const int hex : board.vertex_hexes[static_cast<std::size_t>(v)]) {
          const int res = terrain_[static_cast<std::size_t>(hex)];
          if (res < kNumResources && bank_[static_cast<std::size_t>(res)] > 0) Gain(p, res, 1);
        }
      }
      last_setup_vertex_ = v;
      phase_ = Phase::kSetupRoad;
      return;
    }
    case Phase::kSetupRoad: {
      const int e = action - kActRoad;
      edge_owner_[static_cast<std::size_t>(e)] = static_cast<std::int8_t>(p);
      --ps.roads_left;
      ++setup_index_;
      if (setup_index_ >= 2 * players_) {
        UpdateLongestRoad();
        turn_player_ = 0;
        current_ = 0;
        turn_ = 0;
        phase_ = Phase::kPreRoll;
        CheckWin();
      } else {
        current_ = setup_index_ < players_ ? setup_index_ : 2 * players_ - 1 - setup_index_;
        phase_ = Phase::kSetupSettlement;
      }
      return;
    }
    case Phase::kDiscard: {
      Transfer(p, -1, action - kActDiscard, 1);
      if (--ps.discard_owed == 0) AdvanceDiscard();
      return;
    }
    case Phase::kMoveRobber:
      robber_ = action - kActRobber;
      AfterRobberMoved();
      return;
    case Phase::kSteal:
      ApplySteal(action, RandomResourceOf((turn_player_ + (action - kActSteal) + 1) % players_));
      return;
    case Phase::kRoadBuilding: {
      const int e = action - kActRoad;
      edge_owner_[static_cast<std::size_t>(e)] = static_cast<std::int8_t>(p);
      --ps.roads_left;
      --free_roads_;
      UpdateLongestRoad();
      if (free_roads_ <= 0 || !HasAnyRoadSpot(p)) {
        free_roads_ = 0;
        phase_ = return_phase_;
      }
      CheckWin();
      return;
    }
    case Phase::kYearOfPlenty: {
      Gain(p, action - kActChoose, 1);
      int bank = 0;
      for (const auto count : bank_) bank += count;
      if (--yop_picks_ <= 0 || bank == 0) {
        yop_picks_ = 0;
        phase_ = return_phase_;
      }
      return;
    }
    case Phase::kMonopoly: {
      const int res = action - kActChoose;
      // Every victim hands over its cards in the open.
      for (int other = 0; other < players_; ++other) {
        if (other != p) Transfer(other, p, res, player_state_[static_cast<std::size_t>(other)].resources[static_cast<std::size_t>(res)]);
      }
      phase_ = return_phase_;
      return;
    }
    case Phase::kTradeOffer: {
      const int index = action - kActOffer;
      offer_ = DecodeOffer(index);
      ++offers_this_turn_;
      (index < 64 ? offers_made_mask_ : offers_made_mask_hi_) |= std::uint64_t{1} << (index % 64);
      trade_answer_.fill(0);
      ++ps.offers_made;
      KnowReveal(p, offer_.give, offer_.give_count);  // only offers the offerer can pay
      AdvanceTradeResponse();
      return;
    }
    case Phase::kTradeResponse:
      trade_answer_[static_cast<std::size_t>(p)] = action == kActAcceptTrade ? 1 : 2;
      if (action == kActAcceptTrade) KnowReveal(p, offer_.get, offer_.get_count);
      AdvanceTradeResponse();
      return;
    case Phase::kTradeChoose: {
      if (action != kActCancelTrade) {
        const int partner = (turn_player_ + action - kActTradeWith + 1) % players_;
        PlayerState& other = player_state_[static_cast<std::size_t>(partner)];
        Transfer(p, partner, offer_.give, offer_.give_count);
        Transfer(partner, p, offer_.get, offer_.get_count);
        ++ps.domestic_trades;
        ++other.domestic_trades;
      }
      trade_answer_.fill(0);
      phase_ = Phase::kMain;
      current_ = turn_player_;
      return;
    }
    case Phase::kPreRoll:
    case Phase::kMain:
      break;
    case Phase::kRollDice:
    case Phase::kGameOver:
      throw std::logic_error("no actions in this phase");
  }

  // Pre-roll and main phase actions.
  if (action == kActRoll) {
    phase_ = Phase::kRollDice;
    return;
  }
  if (action == kActEndTurn) {
    EndTurn();
    return;
  }
  if (action >= kActPlayKnight && action <= kActPlayMonopoly) {
    const int card = action == kActPlayKnight         ? kKnight
                     : action == kActPlayRoadBuilding ? kRoadBuilding
                     : action == kActPlayYearOfPlenty ? kYearOfPlenty
                                                      : kMonopoly;
    {
      auto& bought = dev_bought_turn_[static_cast<std::size_t>(p)];
      const int held = ps.DevCount();
      int slot = held - 1;
      while (slot > 0 && bought[static_cast<std::size_t>(slot)] >= turn_) --slot;
      for (; slot + 1 < held; ++slot) bought[static_cast<std::size_t>(slot)] = bought[static_cast<std::size_t>(slot) + 1];
    }
    ps.dev[static_cast<std::size_t>(card)]--;
    ps.dev_played[static_cast<std::size_t>(card)]++;
    dev_played_this_turn_ = true;
    return_phase_ = rolled_this_turn_ ? Phase::kMain : Phase::kPreRoll;
    switch (card) {
      case kKnight:
        UpdateLargestArmy(p);
        phase_ = Phase::kMoveRobber;
        CheckWin();
        break;
      case kRoadBuilding:
        free_roads_ = std::min<int>(2, ps.roads_left);
        phase_ = Phase::kRoadBuilding;
        break;
      case kYearOfPlenty:
        yop_picks_ = 2;
        phase_ = Phase::kYearOfPlenty;
        break;
      default:
        phase_ = Phase::kMonopoly;
        break;
    }
    return;
  }
  if (action == kActProposeTrade) {
    phase_ = Phase::kTradeOffer;
    return;
  }
  if (action == kActBuyDev) {
    Pay(p, 0, 0, 1, 1, 1);
    const int card = dev_deck_[static_cast<std::size_t>(--dev_deck_size_)];
    dev_bought_turn_[static_cast<std::size_t>(p)][static_cast<std::size_t>(ps.DevCount())] = static_cast<std::int16_t>(turn_);
    ps.dev[static_cast<std::size_t>(card)]++;
    ps.dev_new[static_cast<std::size_t>(card)]++;
    ps.dev_bought++;
    CheckWin();
    return;
  }
  if (action >= kActTrade && action < kActTrade + 20) {
    const int index = action - kActTrade;
    const int give = index / 4;
    const int get = TradeGet(index);
    Transfer(p, -1, give, TradeRate(p, give));
    Transfer(-1, p, get, 1);
    ps.trades++;
    return;
  }
  if (action >= kActSettlement && action < kActCity) {
    Pay(p, 1, 1, 1, 1, 0);
    PlaceSettlement(p, action - kActSettlement);
    UpdateLongestRoad();  // may cut an opponent's road
    CheckWin();
    return;
  }
  if (action >= kActCity && action < kActRoad) {
    const int v = action - kActCity;
    Pay(p, 0, 0, 0, 2, 3);
    vertex_city_[static_cast<std::size_t>(v)] = 1;
    --ps.cities_left;
    ++ps.settlements_left;
    ++ps.building_vp;
    CheckWin();
    return;
  }
  if (action >= kActRoad && action < kActRobber) {
    Pay(p, 1, 1, 0, 0, 0);
    edge_owner_[static_cast<std::size_t>(action - kActRoad)] = static_cast<std::int8_t>(p);
    --ps.roads_left;
    UpdateLongestRoad();
    CheckWin();
    return;
  }
  throw std::logic_error("illegal action " + std::to_string(action));
}

// ---------------------------------------------------------------------------
// Hidden information.

// Gives every opponent of `observer` its known cards plus a random share of
// the cards `observer` cannot place. Needs consistent trackers: the unplaced
// cards add up to the opponents' unknown cards.
void GameState::DealUnknownResources(int observer, FastRng& rng) {
  const auto unplaced = UnplacedResources(observer);
  std::array<std::uint8_t, kNumResources * 19> pool{};
  int count = 0;
  for (int r = 0; r < kNumResources; ++r) {
    if (unplaced[static_cast<std::size_t>(r)] < 0) throw std::logic_error("card tracker overcounts a resource");
    for (int k = 0; k < unplaced[static_cast<std::size_t>(r)]; ++k) pool[static_cast<std::size_t>(count++)] = static_cast<std::uint8_t>(r);
  }
  rng.Shuffle(pool.data(), static_cast<std::size_t>(count));
  int next = 0;
  for (int p = 0; p < players_; ++p) {
    if (p == observer) continue;
    const int unknown = UnknownCards(observer, p);
    if (unknown < 0 || next + unknown > count) throw std::logic_error("card tracker inconsistent with hand sizes");
    auto& hand = player_state_[static_cast<std::size_t>(p)].resources;
    hand = known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(p)];
    for (int k = 0; k < unknown; ++k) hand[pool[static_cast<std::size_t>(next++)]]++;
  }
  if (next != count) throw std::logic_error("card tracker inconsistent with the bank");
}

const DevBelief& HeadsUpDevBelief() {
  // Fitted to 1,600 games of a 1v1 network (step 167,039). On held-out games the deal
  // expects 1.27 hidden victory points where opponents held 1.30; the uniform
  // deal expects 0.65.
  static const DevBelief belief{
      .log_knight = {0.00F, -1.09F, -1.72F, -2.00F, -2.28F, -2.48F, -2.67F, -2.84F, -3.00F, -3.14F, -3.27F, -3.41F, -3.73F, -4.05F,
                     -4.37F, -4.69F, -5.01F},
      .log_progress = {0.00F, -0.65F, -1.19F, -1.65F, -2.01F, -2.31F, -2.62F, -2.81F, -3.01F, -3.35F, -3.69F, -4.03F, -4.30F, -4.56F,
                       -4.82F, -5.08F, -5.35F},
      .crowding = 0.12F};
  return belief;
}

int GameState::DevTurnsHeld(int player, int slot) const {
  const int since = turn_ - dev_bought_turn_[static_cast<std::size_t>(player)][static_cast<std::size_t>(slot)];
  // Its own turns come every players_ turns; the current one counts once begun.
  return std::max(0, since) / players_;
}

GameState GameState::SampleBeliefState(int observer, FastRng& rng, const DevBelief* belief) const {
  GameState world = *this;
  world.rng_ = FastRng(rng.NextU64());
  world.DealUnknownResources(observer, rng);
  // What the opponents know of each other's hands is not visible to the
  // observer: give them the common-knowledge trackers, which every sampled
  // hand satisfies (any tracker knows at least what the public one knows).
  // What they know of the observer's hand follows from what the observer saw.
  for (int p = 0; p < players_; ++p) {
    for (int q = 0; q < players_; ++q) {
      if (p != observer && q != observer && p != q) {
        world.known_[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)] = public_known_[static_cast<std::size_t>(q)];
      }
    }
  }
  std::array<std::uint8_t, 25 + kMaxPlayers * 25> pool{};
  int count = 0;
  std::array<int, kMaxPlayers> hand{}, fresh{};
  for (int p = 0; p < players_; ++p) {
    if (p == observer) continue;
    const PlayerState& ps = player_state_[static_cast<std::size_t>(p)];
    for (int t = 0; t < kNumDevTypes; ++t) {
      for (int k = 0; k < ps.dev[static_cast<std::size_t>(t)]; ++k) pool[static_cast<std::size_t>(count++)] = static_cast<std::uint8_t>(t);
      fresh[static_cast<std::size_t>(p)] += ps.dev_new[static_cast<std::size_t>(t)];
    }
    hand[static_cast<std::size_t>(p)] = ps.DevCount();
  }
  for (int k = 0; k < dev_deck_size_; ++k) pool[static_cast<std::size_t>(count++)] = dev_deck_[static_cast<std::size_t>(k)];
  if (belief && !IsTerminal()) {
    // Card by card, oldest first: a type's chance is its unseen count times
    // how likely such a card would still be unplayed.
    std::array<int, kNumDevTypes> left{};
    for (int k = 0; k < count; ++k) left[pool[static_cast<std::size_t>(k)]]++;
    bool ok = true;
    for (int p = 0; p < players_ && ok; ++p) {
      if (p == observer || hand[static_cast<std::size_t>(p)] == 0) continue;
      PlayerState& ws = world.player_state_[static_cast<std::size_t>(p)];
      ws.dev.fill(0);
      ws.dev_new.fill(0);
      const int n = hand[static_cast<std::size_t>(p)];
      const int vp_cap = std::max(0, victory_target_ - 1 - PublicVictoryPoints(p));
      const float scale = std::pow(static_cast<float>(n), -belief->crowding);
      for (int slot = 0; slot < n && ok; ++slot) {
        const auto held = static_cast<std::size_t>(std::min(DevTurnsHeld(p, slot), DevBelief::kMaxHeld));
        std::array<float, kNumDevTypes> weight{};
        float total = 0.0F;
        for (int t = 0; t < kNumDevTypes; ++t) {
          const auto i = static_cast<std::size_t>(t);
          if (t == kVictoryPoint && ws.dev[kVictoryPoint] >= vp_cap) continue;
          const float log_kept = t == kVictoryPoint ? 0.0F : t == kKnight ? belief->log_knight[held] : belief->log_progress[held];
          weight[i] = static_cast<float>(left[i]) * std::exp(scale * log_kept);
          total += weight[i];
        }
        ok = total > 0.0F;
        if (!ok) break;
        double pick = rng.Uniform01() * total;
        int type = -1;
        for (int t = 0; t < kNumDevTypes; ++t) {
          if (weight[static_cast<std::size_t>(t)] <= 0.0F) continue;
          type = t;
          pick -= weight[static_cast<std::size_t>(t)];
          if (pick < 0.0) break;
        }
        left[static_cast<std::size_t>(type)]--;
        ws.dev[static_cast<std::size_t>(type)]++;
        // The newest cards are the ones bought this turn.
        if (slot >= n - fresh[static_cast<std::size_t>(p)]) ws.dev_new[static_cast<std::size_t>(type)]++;
      }
    }
    if (ok) {
      int size = 0;
      for (int t = 0; t < kNumDevTypes; ++t) {
        for (int k = 0; k < left[static_cast<std::size_t>(t)]; ++k) world.dev_deck_[static_cast<std::size_t>(size++)] = static_cast<std::uint8_t>(t);
      }
      world.dev_deck_size_ = static_cast<std::uint8_t>(size);
      rng.Shuffle(world.dev_deck_.data(), static_cast<std::size_t>(size));
      return world;
    }
  }
  // Deal each opponent's hand from a shuffled pool, skipping victory point
  // cards that would put them at the victory target (they would already have won). The real
  // hands are always a valid deal, so they are the fallback if dealing fails.
  for (int attempt = 0; attempt < 32; ++attempt) {
    rng.Shuffle(pool.data(), static_cast<std::size_t>(count));
    std::array<bool, 25 + kMaxPlayers * 25> used{};
    bool ok = true;
    for (int p = 0; p < players_ && ok; ++p) {
      if (p == observer) continue;
      PlayerState& ws = world.player_state_[static_cast<std::size_t>(p)];
      ws.dev.fill(0);
      ws.dev_new.fill(0);
      const int vp_cap = IsTerminal() ? 25 : std::max(0, victory_target_ - 1 - PublicVictoryPoints(p));
      int dealt = 0;
      for (int k = 0; k < count && dealt < hand[static_cast<std::size_t>(p)]; ++k) {
        const int card = pool[static_cast<std::size_t>(k)];
        if (used[static_cast<std::size_t>(k)]) continue;
        if (card == kVictoryPoint && ws.dev[kVictoryPoint] >= vp_cap) continue;
        used[static_cast<std::size_t>(k)] = true;
        ws.dev[static_cast<std::size_t>(card)]++;
        if (dealt < fresh[static_cast<std::size_t>(p)]) ws.dev_new[static_cast<std::size_t>(card)]++;
        ++dealt;
      }
      ok = dealt == hand[static_cast<std::size_t>(p)];
    }
    if (!ok) continue;
    int size = 0;
    for (int k = 0; k < count; ++k) {
      if (!used[static_cast<std::size_t>(k)]) world.dev_deck_[static_cast<std::size_t>(size++)] = pool[static_cast<std::size_t>(k)];
    }
    world.dev_deck_size_ = static_cast<std::uint8_t>(size);
    return world;
  }
  for (int p = 0; p < players_; ++p) {
    world.player_state_[static_cast<std::size_t>(p)].dev = player_state_[static_cast<std::size_t>(p)].dev;
    world.player_state_[static_cast<std::size_t>(p)].dev_new = player_state_[static_cast<std::size_t>(p)].dev_new;
  }
  world.dev_deck_ = dev_deck_;
  rng.Shuffle(world.dev_deck_.data(), dev_deck_size_);
  return world;
}

// ---------------------------------------------------------------------------
// Observation.

void GameState::EncodeObservation(int observer, float* out) const {
  std::fill(out, out + kObservationSize, 0.0F);
  const Topology& board = Board();
  auto rel = [&](int seat) { return (seat - observer + players_) % players_; };
  const bool setup = phase_ == Phase::kSetupSettlement;
  for (int hex = 0; hex < kNumHexes; ++hex) {
    float* f = out + kHexOffset + hex * kHexFeatures;
    const int terrain = terrain_[static_cast<std::size_t>(hex)];
    f[terrain] = 1.0F;
    const int number = number_[static_cast<std::size_t>(hex)];
    if (number > 0) f[6 + (number < 7 ? number - 2 : number - 3)] = 1.0F;
    f[16] = static_cast<float>(NumberPips(number)) / 5.0F;
    f[17] = hex == robber_ ? 1.0F : 0.0F;
    for (const int v : board.hex_vertices[static_cast<std::size_t>(hex)]) {
      const int owner = vertex_owner_[static_cast<std::size_t>(v)];
      if (owner >= 0) f[18 + rel(owner)] += (vertex_city_[static_cast<std::size_t>(v)] ? 2.0F : 1.0F) / 4.0F;
    }
  }
  for (int v = 0; v < kNumVertices; ++v) {
    float* f = out + kVertexOffset + v * kVertexFeatures;
    const int owner = vertex_owner_[static_cast<std::size_t>(v)];
    if (owner >= 0) f[(vertex_city_[static_cast<std::size_t>(v)] ? 4 : 0) + rel(owner)] = 1.0F;
    f[8] = CanPlaceSettlement(observer, v, true) ? 1.0F : 0.0F;
    f[9] = CanPlaceSettlement(observer, v, setup) ? 1.0F : 0.0F;
    const int port = vertex_port_[static_cast<std::size_t>(v)];
    if (port >= 0) f[10 + port] = 1.0F;
    int total = 0;
    for (int res = 0; res < kNumResources; ++res) {
      const int pips = VertexPips(v, res);
      f[16 + res] = static_cast<float>(pips) / 5.0F;
      total += pips;
    }
    f[21] = static_cast<float>(total) / 13.0F;
  }
  for (int v = 0; v < kNumVertices; ++v) {
    float* f = out + kVertexOffset + v * kVertexFeatures + 22;
    for (int slot = 0; slot < 3; ++slot, f += 7) {
      const int e = board.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(slot)];
      if (e < 0) continue;
      f[0] = 1.0F;
      const int owner = edge_owner_[static_cast<std::size_t>(e)];
      if (owner >= 0) {
        f[1 + rel(owner)] = 1.0F;
      } else {
        f[5] = 1.0F;
        f[6] = CanPlaceRoad(observer, e) ? 1.0F : 0.0F;
      }
    }
  }
  for (int r = 0; r < players_; ++r) {
    const int seat = (observer + r) % players_;
    const PlayerState& ps = player_state_[static_cast<std::size_t>(seat)];
    float* f = out + kPlayerOffset + r * kPlayerFeatures;
    f[0] = 1.0F;
    f[1] = seat == turn_player_ ? 1.0F : 0.0F;
    f[2] = seat == current_ ? 1.0F : 0.0F;
    f[3] = static_cast<float>(PublicVictoryPoints(seat)) / 10.0F;
    f[4] = static_cast<float>(r == 0 ? VictoryPoints(seat) : PublicVictoryPoints(seat)) / 10.0F;
    // The observer's own hand, or what its card tracker knows of an opponent's.
    const auto& hand = r == 0 ? ps.resources : known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(seat)];
    for (int res = 0; res < kNumResources; ++res) f[5 + res] = static_cast<float>(hand[static_cast<std::size_t>(res)]) / 8.0F;
    if (r != 0) f[42] = static_cast<float>(UnknownCards(observer, seat)) / 8.0F;
    const int cards = ps.ResourceCount();
    f[10] = static_cast<float>(cards) / 15.0F;
    f[11] = cards > discard_limit_ ? 1.0F : 0.0F;  // would discard on a seven
    f[12] = static_cast<float>(ps.DevCount()) / 5.0F;
    if (r == 0) {
      for (int t = 0; t < kNumDevTypes; ++t) {
        f[13 + t] = static_cast<float>(ps.dev[static_cast<std::size_t>(t)]) / 3.0F;
        f[18 + t] = static_cast<float>(ps.dev_new[static_cast<std::size_t>(t)]) / 3.0F;
      }
    }
    for (int t = 0; t < kNumDevTypes; ++t) f[23 + t] = static_cast<float>(ps.dev_played[static_cast<std::size_t>(t)]) / 5.0F;
    f[28] = static_cast<float>(ps.road_length) / 15.0F;
    f[29] = longest_road_holder_ == seat ? 1.0F : 0.0F;
    f[30] = largest_army_holder_ == seat ? 1.0F : 0.0F;
    f[31] = static_cast<float>(ps.settlements_left) / 5.0F;
    f[32] = static_cast<float>(ps.cities_left) / 4.0F;
    f[33] = static_cast<float>(ps.roads_left) / 15.0F;
    for (int port = 0; port < 6; ++port) f[34 + port] = (ps.ports >> port) & 1U ? 1.0F : 0.0F;
    f[40] = static_cast<float>(ps.discard_owed) / 10.0F;
    int pips = 0;
    for (int v = 0; v < kNumVertices; ++v) {
      if (vertex_owner_[static_cast<std::size_t>(v)] != seat) continue;
      int here = 0;
      for (int res = 0; res < kNumResources; ++res) here += VertexPips(v, res);
      pips += here * (vertex_city_[static_cast<std::size_t>(v)] ? 2 : 1);
    }
    f[41] = static_cast<float>(pips) / 30.0F;
  }
  float* g = out + kGlobalOffset;
  const int phase_index = static_cast<int>(phase_);
  g[phase_index < 12 ? phase_index : phase_index < 14 ? 38 + phase_index - 12 : 59] = 1.0F;
  g[12 + players_ - 2] = 1.0F;
  g[15] = static_cast<float>(turn_) / 200.0F;
  for (int res = 0; res < kNumResources; ++res) g[16 + res] = static_cast<float>(bank_[static_cast<std::size_t>(res)]) / 19.0F;
  g[21] = static_cast<float>(dev_deck_size_) / 25.0F;
  if (last_roll_ >= 2) g[22 + last_roll_ - 2] = 1.0F;
  g[33] = static_cast<float>(free_roads_) / 2.0F;
  g[34] = static_cast<float>(yop_picks_) / 2.0F;
  g[35] = dev_played_this_turn_ ? 1.0F : 0.0F;
  g[36] = rolled_this_turn_ ? 1.0F : 0.0F;
  g[37] = static_cast<float>(std::min(setup_index_, 2 * players_)) / 8.0F;
  if (phase_ == Phase::kTradeResponse || phase_ == Phase::kTradeChoose) {
    g[40 + offer_.give] = static_cast<float>(offer_.give_count) / 2.0F;
    g[45 + offer_.get] = static_cast<float>(offer_.get_count) / 2.0F;
  }
  g[50] = static_cast<float>(offers_this_turn_) / static_cast<float>(kMaxOffersPerTurn);
  for (int r = 0; r < players_; ++r) {
    const int answer = trade_answer_[static_cast<std::size_t>((observer + r) % players_)];
    if (answer == 1) g[51 + 2 * r] = 1.0F;
    if (answer == 2) g[52 + 2 * r] = 1.0F;
  }
  const auto unplaced = UnplacedResources(observer);
  for (int res = 0; res < kNumResources; ++res) g[60 + res] = static_cast<float>(unplaced[static_cast<std::size_t>(res)]) / 19.0F;
}

void GameState::EncodeHidden(int observer, float* out) const {
  std::fill(out, out + kHiddenSize, 0.0F);
  for (int r = 1; r < players_; ++r) {
    const PlayerState& ps = player_state_[static_cast<std::size_t>((observer + r) % players_)];
    float* f = out + (r - 1) * kHiddenPerSeat;
    for (int t = 0; t < kNumDevTypes; ++t) f[t] = static_cast<float>(ps.dev[static_cast<std::size_t>(t)]) / 3.0F;
    for (int res = 0; res < kNumResources; ++res) f[kNumDevTypes + res] = static_cast<float>(ps.resources[static_cast<std::size_t>(res)]) / 8.0F;
  }
}

// ---------------------------------------------------------------------------
// Text.

std::string ActionName(int action) {
  std::ostringstream out;
  if (action < kActCity) {
    out << "settlement@v" << action - kActSettlement;
  } else if (action < kActRoad) {
    out << "city@v" << action - kActCity;
  } else if (action < kActRobber) {
    out << "road@e" << action - kActRoad;
  } else if (action < kActSteal) {
    out << "robber@h" << action - kActRobber;
  } else if (action < kActRoll) {
    out << "steal(+" << action - kActSteal + 1 << ")";
  } else if (action == kActRoll) {
    out << "roll";
  } else if (action == kActEndTurn) {
    out << "end_turn";
  } else if (action == kActBuyDev) {
    out << "buy_dev";
  } else if (action == kActPlayKnight) {
    out << "play_knight";
  } else if (action == kActPlayRoadBuilding) {
    out << "play_road_building";
  } else if (action == kActPlayYearOfPlenty) {
    out << "play_year_of_plenty";
  } else if (action == kActPlayMonopoly) {
    out << "play_monopoly";
  } else if (action < kActTrade) {
    out << "choose_" << kResourceNames[action - kActChoose];
  } else if (action < kActDiscard) {
    const int index = action - kActTrade;
    out << "trade_" << kResourceNames[index / 4] << "_for_" << kResourceNames[TradeGet(index)];
  } else if (action < kActOffer) {
    out << "discard_" << kResourceNames[action - kActDiscard];
  } else if (action < kActAcceptTrade) {
    const TradeOffer offer = DecodeOffer(action - kActOffer);
    out << "offer_" << offer.give_count << "_" << kResourceNames[offer.give] << "_for_" << offer.get_count << "_"
        << kResourceNames[offer.get];
  } else if (action == kActAcceptTrade) {
    out << "accept_trade";
  } else if (action == kActDeclineTrade) {
    out << "decline_trade";
  } else if (action < kActCancelTrade) {
    out << "trade_with(+" << action - kActTradeWith + 1 << ")";
  } else if (action == kActCancelTrade) {
    out << "cancel_trade";
  } else if (action == kActProposeTrade) {
    out << "propose_trade";
  } else {
    out << "invalid(" << action << ")";
  }
  return out.str();
}

std::string GameState::ActionToString(int action) const {
  std::string name = ActionName(action);
  if (action >= kActTrade && action < kActDiscard) {
    name += "@" + std::to_string(TradeRate(current_, (action - kActTrade) / 4)) + ":1";
  }
  if (action >= kActSteal && action < kActRoll) {
    name += "=P" + std::to_string((turn_player_ + action - kActSteal + 1) % players_);
  }
  if (action >= kActTradeWith && action < kActCancelTrade) {
    name += "=P" + std::to_string((turn_player_ + action - kActTradeWith + 1) % players_);
  }
  return name;
}

std::string GameState::ToString() const {
  std::ostringstream out;
  static const char* kPhaseNames[kNumPhases] = {"setup_settlement", "setup_road", "pre_roll", "roll",
                                               "discard", "move_robber", "steal", "main",
                                               "road_building", "year_of_plenty", "monopoly",
                                               "game_over", "trade_response", "trade_choose", "trade_offer"};
  out << "turn " << turn_ << "  phase " << kPhaseNames[static_cast<int>(phase_)] << "  turn player P"
      << turn_player_ << "  to act P" << current_ << "  last roll " << last_roll_ << "  robber h"
      << robber_ << "\n";
  out << "bank";
  for (int r = 0; r < kNumResources; ++r) out << " " << kResourceNames[r] << "=" << int(bank_[static_cast<std::size_t>(r)]);
  out << "  dev deck " << int(dev_deck_size_) << "\n";
  for (int hex = 0; hex < kNumHexes; ++hex) {
    out << "  h" << hex << " " << kTerrainNames[terrain_[static_cast<std::size_t>(hex)]] << " "
        << int(number_[static_cast<std::size_t>(hex)]) << (hex == robber_ ? " [robber]" : "") << "\n";
  }
  for (int p = 0; p < players_; ++p) {
    const PlayerState& ps = player_state_[static_cast<std::size_t>(p)];
    out << "P" << p << " vp=" << VictoryPoints(p) << " (public " << PublicVictoryPoints(p) << ")";
    for (int r = 0; r < kNumResources; ++r) out << " " << kResourceNames[r] << "=" << int(ps.resources[static_cast<std::size_t>(r)]);
    out << " dev[";
    for (int t = 0; t < kNumDevTypes; ++t) out << (t ? "," : "") << kDevNames[t] << "=" << int(ps.dev[static_cast<std::size_t>(t)]);
    out << "] knights=" << int(ps.dev_played[kKnight]) << " road=" << int(ps.road_length)
        << (longest_road_holder_ == p ? " [LR]" : "") << (largest_army_holder_ == p ? " [LA]" : "")
        << "\n    buildings:";
    for (int v = 0; v < kNumVertices; ++v) {
      if (vertex_owner_[static_cast<std::size_t>(v)] == p) out << (vertex_city_[static_cast<std::size_t>(v)] ? " C" : " S") << v;
    }
    out << "\n    roads:";
    for (int e = 0; e < kNumEdges; ++e) {
      if (edge_owner_[static_cast<std::size_t>(e)] == p) out << " e" << e;
    }
    out << "\n";
  }
  return out.str();
}

}  // namespace catan_ai
