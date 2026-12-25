// GameState from an external description, for bridges to other engines.
//
// Snapshot JSON (all indices in this engine's topology, seats 0..n-1):
//   players, terrain[19], number[19], robber, vertexPort[54] (-1, 0-4, 5=3:1),
//   vertexOwner[54], vertexCity[54], edgeOwner[72], bank[5], devDeck[5]
//   (counts in DevCard order), turnPlayer, current, phase (setup_settlement,
//   setup_road, pre_roll, main, discard, move_robber, steal, road_building,
//   monopoly, year_of_plenty with yopPicks, trade_response, trade_choose),
//   setupIndex,
//   lastSetupVertex, turn, rolled, devPlayed, freeRoads, lastRoll, knightRobber
//   (robber moved by a knight), longestRoad, largestArmy, and playerState[n] with
//   devCount, dev[5] and devNew[5] (observer only), devPlayed[5], discardOwed,
//   resources[5] (observer only), and for the other seats the observer's card
//   tracker: known[5] (cards it holds for certain) and cards (hand size).
//   publicKnown[5] (any seat, optional) is the tracker of an onlooker who saw
//   no steal; it defaults to known for opponents and to nothing for the
//   observer. domesticTrade (optional, default false) allows offers between
//   players; maxTurns (optional, default 0) is the
//   turn limit; victoryTarget (optional, default 10) the VP needed to win;
//   discardLimit (optional, default 7) the most cards held safely on a seven;
//   friendlyRobberVp (optional, default 0 = off) the friendly-robber threshold;
//   devTurns[n] (optional) per seat the `turn` each unplayed development card
//   was bought in, oldest first (default: this turn, which says nothing about it).
//   The opponents' unknown cards are dealt from the cards nobody accounts for;
//   searches resample them anyway.
// Trades between players: domesticTrade (default off: Catanatron's protocol
//   has none), offersThisTurn and offersMade (offer indices) for the turn
//   player's offers so far, and in the trade phases offer {give, giveCount,
//   get, getCount} plus answers[n] (0 pending, 1 accepted, 2 declined).

#include <algorithm>
#include <stdexcept>
#include <string>

#include "catan/game.hpp"
#include "catan/json.hpp"

namespace catan_ai {
namespace {

const JsonValue& At(const JsonValue::Object& o, const std::string& key) {
  const auto it = o.find(key);
  if (it == o.end()) throw std::invalid_argument("snapshot lacks " + key);
  return it->second;
}

int Int(const JsonValue::Object& o, const std::string& key) {
  const auto* v = std::get_if<double>(&At(o, key).storage());
  if (!v) throw std::invalid_argument("snapshot field " + key + " must be a number");
  return static_cast<int>(*v);
}

bool Bool(const JsonValue::Object& o, const std::string& key) { return JsonBool(o, key, false); }

std::vector<int> Ints(const JsonValue::Object& o, const std::string& key, std::size_t size) {
  const auto& array = JsonArrayAt(At(o, key), key);
  if (array.size() != size) throw std::invalid_argument("snapshot field " + key + " has the wrong length");
  std::vector<int> out;
  for (const auto& item : array) {
    const auto* v = std::get_if<double>(&item.storage());
    out.push_back(v ? static_cast<int>(*v) : -1);
  }
  return out;
}

}  // namespace

GameState GameState::FromSnapshot(const JsonValue& snapshot, int observer) {
  const auto& o = JsonObjectAt(snapshot, "snapshot");
  GameConfig config;
  config.players = Int(o, "players");
  if (config.players < 2 || config.players > kMaxPlayers) throw std::invalid_argument("snapshot players out of range");
  // Catanatron's stdio protocol only accepts its playable actions, which never
  // include offers to other players: play without them unless asked.
  config.domestic_trade = Bool(o, "domesticTrade");
  config.max_turns = static_cast<int>(JsonNumber(o, "maxTurns", 0));
  config.victory_target = static_cast<int>(JsonNumber(o, "victoryTarget", kVictoryTarget));
  config.discard_limit = static_cast<int>(JsonNumber(o, "discardLimit", kDiscardLimit));
  config.friendly_robber_vp = static_cast<int>(JsonNumber(o, "friendlyRobberVp", 0));
  GameState s(config);
  const int n = std::min(s.players_, kMaxPlayers);
  if (n < 2 || observer < 0 || observer >= n) throw std::invalid_argument("snapshot observer or player count out of range");
  const auto terrain = Ints(o, "terrain", kNumHexes);
  const auto number = Ints(o, "number", kNumHexes);
  for (int h = 0; h < kNumHexes; ++h) {
    s.terrain_[static_cast<std::size_t>(h)] = static_cast<std::uint8_t>(terrain[static_cast<std::size_t>(h)]);
    s.number_[static_cast<std::size_t>(h)] = static_cast<std::uint8_t>(std::max(0, number[static_cast<std::size_t>(h)]));
  }
  s.robber_ = Int(o, "robber");
  const auto ports = Ints(o, "vertexPort", kNumVertices);
  const auto owners = Ints(o, "vertexOwner", kNumVertices);
  const auto cities = Ints(o, "vertexCity", kNumVertices);
  const auto roads = Ints(o, "edgeOwner", kNumEdges);
  for (int v = 0; v < kNumVertices; ++v) {
    s.vertex_port_[static_cast<std::size_t>(v)] = static_cast<std::int8_t>(ports[static_cast<std::size_t>(v)]);
    s.vertex_owner_[static_cast<std::size_t>(v)] = static_cast<std::int8_t>(owners[static_cast<std::size_t>(v)]);
    s.vertex_city_[static_cast<std::size_t>(v)] = cities[static_cast<std::size_t>(v)] > 0 ? 1 : 0;
  }
  for (int e = 0; e < kNumEdges; ++e) s.edge_owner_[static_cast<std::size_t>(e)] = static_cast<std::int8_t>(roads[static_cast<std::size_t>(e)]);
  // Harbor types by slot, for display only.
  for (int port = 0; port < kNumPorts; ++port) {
    const int v = Board().edge_vertices[static_cast<std::size_t>(Board().port_edges[static_cast<std::size_t>(port)])][0];
    s.port_type_[static_cast<std::size_t>(port)] = s.vertex_port_[static_cast<std::size_t>(v)];
  }
  const auto bank = Ints(o, "bank", kNumResources);
  for (int r = 0; r < kNumResources; ++r) s.bank_[static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(bank[static_cast<std::size_t>(r)]);

  const JsonValue::Array players = JsonArrayAt(At(o, "playerState"), "playerState");
  if (static_cast<int>(players.size()) != n) throw std::invalid_argument("playerState must list every seat");
  std::array<int, kNumDevTypes> unseen = {14, 5, 2, 2, 2};
  const auto deck = Ints(o, "devDeck", kNumDevTypes);
  for (int t = 0; t < kNumDevTypes; ++t) unseen[static_cast<std::size_t>(t)] -= deck[static_cast<std::size_t>(t)];
  std::array<int, kMaxPlayers> hidden_count{};
  for (int p = 0; p < n; ++p) {
    const auto& po = JsonObjectAt(players[static_cast<std::size_t>(p)], "player");
    PlayerState& ps = s.player_state_[static_cast<std::size_t>(p)];
    const auto played = Ints(po, "devPlayed", kNumDevTypes);
    if (p == observer) {
      const auto resources = Ints(po, "resources", kNumResources);
      for (int r = 0; r < kNumResources; ++r) ps.resources[static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(std::max(0, resources[static_cast<std::size_t>(r)]));
    } else {
      // Placeholder hand of the right size; the tracker and the deal below fill it.
      const auto known = Ints(po, "known", kNumResources);
      int cards = std::max(0, Int(po, "cards"));
      auto& tracker = s.known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(p)];
      for (int r = 0; r < kNumResources; ++r) {
        const int k = std::clamp(known[static_cast<std::size_t>(r)], 0, cards);
        tracker[static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(k);
        cards -= k;
      }
      ps.resources = tracker;
      ps.resources[0] = static_cast<std::uint8_t>(ps.resources[0] + cards);
    }
    const auto it = po.find("publicKnown");
    if (it != po.end()) {
      const auto pub = Ints(po, "publicKnown", kNumResources);
      for (int r = 0; r < kNumResources; ++r) s.public_known_[static_cast<std::size_t>(p)][static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(std::max(0, pub[static_cast<std::size_t>(r)]));
    } else if (p != observer) {
      s.public_known_[static_cast<std::size_t>(p)] = s.known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(p)];
    }
    for (int t = 0; t < kNumDevTypes; ++t) {
      ps.dev_played[static_cast<std::size_t>(t)] = static_cast<std::uint8_t>(played[static_cast<std::size_t>(t)]);
      unseen[static_cast<std::size_t>(t)] -= played[static_cast<std::size_t>(t)];
    }
    if (p == observer) {
      const auto dev = Ints(po, "dev", kNumDevTypes);
      const auto fresh = Ints(po, "devNew", kNumDevTypes);
      for (int t = 0; t < kNumDevTypes; ++t) {
        ps.dev[static_cast<std::size_t>(t)] = static_cast<std::uint8_t>(dev[static_cast<std::size_t>(t)]);
        ps.dev_new[static_cast<std::size_t>(t)] = static_cast<std::uint8_t>(std::min(dev[static_cast<std::size_t>(t)], fresh[static_cast<std::size_t>(t)]));
        unseen[static_cast<std::size_t>(t)] -= dev[static_cast<std::size_t>(t)];
      }
    } else {
      hidden_count[static_cast<std::size_t>(p)] = Int(po, "devCount");
    }
    ps.discard_owed = static_cast<std::uint8_t>(Int(po, "discardOwed"));
    int settlements = 0, cities_built = 0, roads_built = 0;
    for (int v = 0; v < kNumVertices; ++v) {
      if (s.vertex_owner_[static_cast<std::size_t>(v)] != p) continue;
      (s.vertex_city_[static_cast<std::size_t>(v)] ? cities_built : settlements)++;
      const int port = s.vertex_port_[static_cast<std::size_t>(v)];
      if (port >= 0) ps.ports = static_cast<std::uint8_t>(ps.ports | (1U << port));
    }
    for (int e = 0; e < kNumEdges; ++e) roads_built += s.edge_owner_[static_cast<std::size_t>(e)] == p;
    ps.settlements_left = static_cast<std::uint8_t>(5 - settlements);
    ps.cities_left = static_cast<std::uint8_t>(4 - cities_built);
    ps.roads_left = static_cast<std::uint8_t>(15 - roads_built);
    ps.building_vp = static_cast<std::uint8_t>(settlements + 2 * cities_built);
  }
  // Opponents' hidden cards: whatever the deck, the played cards and the
  // observer's hand leave over.
  for (int p = 0; p < n; ++p) {
    if (p == observer) continue;
    PlayerState& ps = s.player_state_[static_cast<std::size_t>(p)];
    for (int k = 0; k < hidden_count[static_cast<std::size_t>(p)]; ++k) {
      int type = kKnight;
      for (int t = 0; t < kNumDevTypes; ++t) {
        if (unseen[static_cast<std::size_t>(t)] > 0 && t != kVictoryPoint) {
          type = t;
          break;
        }
      }
      if (unseen[static_cast<std::size_t>(type)] <= 0 && unseen[kVictoryPoint] > 0) type = kVictoryPoint;
      unseen[static_cast<std::size_t>(type)] = std::max(0, unseen[static_cast<std::size_t>(type)] - 1);
      ps.dev[static_cast<std::size_t>(type)]++;
    }
  }
  // Card trackers. The observer's must fit the bank: an estimate claiming more
  // of a resource than the opponents hold together gives the excess back.
  for (int r = 0; r < kNumResources; ++r) {
    int excess = -s.UnplacedResources(observer)[static_cast<std::size_t>(r)];
    for (int p = 0; p < n && excess > 0; ++p) {
      if (p == observer) continue;
      auto& k = s.known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(p)][static_cast<std::size_t>(r)];
      const int give = std::min<int>(k, excess);
      k = static_cast<std::uint8_t>(k - give);
      excess -= give;
    }
  }
  // Public trackers know no more than any other (they never see a steal), and
  // stand in for what the opponents know of one another.
  for (int q = 0; q < n; ++q) {
    auto& pub = s.public_known_[static_cast<std::size_t>(q)];
    const auto& bound = q == observer ? s.player_state_[static_cast<std::size_t>(q)].resources
                                      : s.known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(q)];
    for (int r = 0; r < kNumResources; ++r) pub[static_cast<std::size_t>(r)] = std::min(pub[static_cast<std::size_t>(r)], bound[static_cast<std::size_t>(r)]);
    for (int p = 0; p < n; ++p) {
      if (p != q && p != observer) s.known_[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)] = pub;
    }
  }
  s.DealUnknownResources(observer, s.rng_);

  s.dev_deck_size_ = 0;
  for (int t = 0; t < kNumDevTypes; ++t) {
    for (int k = 0; k < deck[static_cast<std::size_t>(t)] && s.dev_deck_size_ < 25; ++k) s.dev_deck_[s.dev_deck_size_++] = static_cast<std::uint8_t>(t);
  }
  s.rng_.Shuffle(s.dev_deck_.data(), s.dev_deck_size_);

  for (int p = 0; p < n; ++p) s.player_state_[static_cast<std::size_t>(p)].road_length = static_cast<std::uint8_t>(s.ComputeRoadLength(p));
  s.longest_road_holder_ = Int(o, "longestRoad");
  s.largest_army_holder_ = Int(o, "largestArmy");
  s.turn_player_ = Int(o, "turnPlayer");
  s.current_ = Int(o, "current");
  if (s.turn_player_ < 0 || s.turn_player_ >= n || s.current_ < 0 || s.current_ >= n) {
    throw std::invalid_argument("snapshot turnPlayer or current out of range");
  }
  s.turn_ = Int(o, "turn");
  for (auto& bought : s.dev_bought_turn_) bought.fill(static_cast<std::int16_t>(s.turn_));
  if (o.find("devTurns") != o.end()) {
    const JsonValue::Array seats = JsonArrayAt(At(o, "devTurns"), "devTurns");
    if (static_cast<int>(seats.size()) != n) throw std::invalid_argument("devTurns must list every seat");
    for (int p = 0; p < n; ++p) {
      const JsonValue::Array turns = JsonArrayAt(seats[static_cast<std::size_t>(p)], "devTurns");
      auto& bought = s.dev_bought_turn_[static_cast<std::size_t>(p)];
      for (std::size_t slot = 0; slot < std::min(turns.size(), bought.size()); ++slot) {
        const auto* v = std::get_if<double>(&turns[slot].storage());
        if (!v) throw std::invalid_argument("devTurns must be numbers");
        bought[slot] = static_cast<std::int16_t>(*v);
      }
    }
  }
  s.setup_index_ = Int(o, "setupIndex");
  s.last_setup_vertex_ = Int(o, "lastSetupVertex");
  s.rolled_this_turn_ = Bool(o, "rolled");
  s.dev_played_this_turn_ = Bool(o, "devPlayed");
  s.free_roads_ = Int(o, "freeRoads");
  s.last_roll_ = Int(o, "lastRoll");
  const std::string phase = JsonString(o, "phase", "");
  const Phase after_robber = Bool(o, "knightRobber") && !s.rolled_this_turn_ ? Phase::kPreRoll : Phase::kMain;
  if (phase == "setup_settlement") s.phase_ = Phase::kSetupSettlement;
  else if (phase == "setup_road") s.phase_ = Phase::kSetupRoad;
  else if (phase == "pre_roll") s.phase_ = Phase::kPreRoll;
  else if (phase == "main") s.phase_ = Phase::kMain;
  else if (phase == "discard") s.phase_ = Phase::kDiscard;
  else if (phase == "move_robber") s.phase_ = Phase::kMoveRobber;
  else if (phase == "steal") s.phase_ = Phase::kSteal;
  else if (phase == "monopoly") s.phase_ = Phase::kMonopoly;
  else if (phase == "year_of_plenty") s.phase_ = Phase::kYearOfPlenty;
  else if (phase == "road_building") s.phase_ = Phase::kRoadBuilding;
  else if (phase == "trade_response") s.phase_ = Phase::kTradeResponse;
  else if (phase == "trade_choose") s.phase_ = Phase::kTradeChoose;
  else throw std::invalid_argument("unknown snapshot phase " + phase);
  if (s.phase_ == Phase::kSetupSettlement || s.phase_ == Phase::kSetupRoad) {
    // As in a game played here, which the networks learned from: seat 0 holds the
    // turn for the whole setup, and road lengths are first counted after it.
    s.turn_player_ = 0;
    for (auto& ps : s.player_state_) ps.road_length = 0;
  }
  const bool card_phase = s.phase_ == Phase::kRoadBuilding || s.phase_ == Phase::kMonopoly || s.phase_ == Phase::kYearOfPlenty;
  s.return_phase_ = card_phase ? (s.rolled_this_turn_ ? Phase::kMain : Phase::kPreRoll) : after_robber;
  s.offers_this_turn_ = std::clamp(static_cast<int>(JsonNumber(o, "offersThisTurn", 0)), 0, kMaxOffersPerTurn);
  if (o.find("offersMade") != o.end()) {
    const JsonValue::Array made = JsonArrayAt(At(o, "offersMade"), "offersMade");
    for (const auto& item : made) {
      const auto* v = std::get_if<double>(&item.storage());
      const int index = v ? static_cast<int>(*v) : -1;
      if (index < 0 || index >= kNumOffers) continue;
      (index < 64 ? s.offers_made_mask_ : s.offers_made_mask_hi_) |= std::uint64_t{1} << (index % 64);
    }
  }
  if (s.phase_ == Phase::kTradeResponse || s.phase_ == Phase::kTradeChoose) {
    if (!s.domestic_trade_) throw std::invalid_argument("trade phases need domesticTrade");
    const JsonValue::Object offer = JsonObjectAt(At(o, "offer"), "offer");
    s.offer_ = TradeOffer{Int(offer, "give"), Int(offer, "giveCount"), Int(offer, "get"), Int(offer, "getCount")};
    if (s.offer_.give == s.offer_.get || s.offer_.give < 0 || s.offer_.give >= kNumResources || s.offer_.get < 0 ||
        s.offer_.get >= kNumResources || s.offer_.give_count < 1 || s.offer_.give_count > 2 || s.offer_.get_count < 1 ||
        s.offer_.get_count > 2) {
      throw std::invalid_argument("offer outside the engine's trade rules");
    }
    const auto answers = Ints(o, "answers", static_cast<std::size_t>(n));
    for (int p = 0; p < n; ++p) s.trade_answer_[static_cast<std::size_t>(p)] = static_cast<std::int8_t>(std::clamp(answers[static_cast<std::size_t>(p)], 0, 2));
    s.trade_answer_[static_cast<std::size_t>(s.turn_player_)] = 0;
    s.rolled_this_turn_ = true;
    s.return_phase_ = Phase::kMain;
  }
  if (s.phase_ == Phase::kYearOfPlenty) s.yop_picks_ = std::clamp(static_cast<int>(JsonNumber(o, "yopPicks", 2)), 1, 2);
  return s;
}

}  // namespace catan_ai
