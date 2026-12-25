#pragma once

// Rules engine for the base game on the standard 19-hex island, 2-4 players.
//
// Covered: random boards (no adjacent 6/8), snake-order setup, dice production
// with the bank-shortage rule, the robber (discards, moving, stealing),
// roads/settlements/cities with piece limits, development cards (knight, road
// building, year of plenty, monopoly, victory point; one per turn, never on the
// turn bought, and only the knight before rolling), longest road and largest
// army, 4:1 bank and 3:1/2:1 harbor trades, and the win on the owner's turn at
// GameConfig::victory_target VP (10 by default; the heads-up variant uses 15).
// On a seven, players holding more than GameConfig::discard_limit cards (7 by
// default; 9 in the heads-up variant) discard half, rounded down.
// Friendly robber (GameConfig::friendly_robber_vp > 0, 3 in the heads-up
// variant): the robber may not go on a hex touching a
// building of any player who shows fewer public VP than the threshold, the
// player moving it included, and such an opponent cannot be robbed; hexes
// without buildings stay open. If no other hex is open the rule lifts for the
// move (stealing stays limited).
// Trades between players: after rolling, the turn player may offer 1 or 2
// cards of one resource for 1 card of another to the table (at most 2 offers a
// turn, none repeated; the encoding has room for 2-card asks, which are only
// accepted from snapshots of other games); each opponent who could pay answers accept or decline
// in seat order, and the offerer picks one accepting player or cancels.
// GameConfig::domestic_trade turns this off.
//
// Information model: every resource movement is public except which card a
// robber steals, which only the thief and the victim see. Each player keeps a
// card tracker of the others' hands, as a careful player at the table would:
// the cards it knows for certain (lower bounds per resource) plus a count of
// unknown cards (hand size minus the known ones). A steal the tracker did not
// see removes one known card of every type, since any of them may be the one
// taken; trades, builds, discards, monopolies and accepted offers reveal cards
// again. Development cards in hand and the order of the development deck are
// hidden too. SampleBeliefState deals the unknown resource cards (from the
// cards no tracker accounts for) and the hidden development cards.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "catan/board.hpp"
#include "catan/rng.hpp"

namespace catan_ai {

class JsonValue;

inline constexpr int kMaxPlayers = 4;
inline constexpr int kNumResources = 5;
inline constexpr int kNumDevTypes = 5;
inline constexpr int kVictoryTarget = 10;  // default GameConfig::victory_target
inline constexpr int kDiscardLimit = 7;  // default GameConfig::discard_limit

enum Resource : int { kWood = 0, kBrick = 1, kSheep = 2, kWheat = 3, kOre = 4 };
// Terrain t < 5 produces resource t.
enum Terrain : int { kForest = 0, kHills = 1, kPasture = 2, kFields = 3, kMountains = 4, kDesert = 5 };
enum DevCard : int { kKnight = 0, kVictoryPoint = 1, kRoadBuilding = 2, kYearOfPlenty = 3, kMonopoly = 4 };
// Port types: 0-4 = 2:1 for that resource, 5 = generic 3:1.
inline constexpr int kGenericPort = 5;
inline constexpr int kNoPort = -1;

// Action ids (a fixed space shared by the engine and the network).
inline constexpr int kActSettlement = 0;                       // + vertex
inline constexpr int kActCity = kActSettlement + kNumVertices;  // + vertex
inline constexpr int kActRoad = kActCity + kNumVertices;        // + edge
inline constexpr int kActRobber = kActRoad + kNumEdges;         // + hex
inline constexpr int kActSteal = kActRobber + kNumHexes;        // + (relative seat - 1), 3
inline constexpr int kActRoll = kActSteal + 3;
inline constexpr int kActEndTurn = kActRoll + 1;
inline constexpr int kActBuyDev = kActEndTurn + 1;
inline constexpr int kActPlayKnight = kActBuyDev + 1;
inline constexpr int kActPlayRoadBuilding = kActPlayKnight + 1;
inline constexpr int kActPlayYearOfPlenty = kActPlayRoadBuilding + 1;
inline constexpr int kActPlayMonopoly = kActPlayYearOfPlenty + 1;
inline constexpr int kActChoose = kActPlayMonopoly + 1;           // + resource (YoP / monopoly)
inline constexpr int kActTrade = kActChoose + kNumResources;      // + give * 4 + get index
inline constexpr int kActDiscard = kActTrade + kNumResources * 4;  // + resource
// Offers to the table: ((give * 4 + get index) * 2 + give count - 1) * 2 + get count - 1.
inline constexpr int kActOffer = kActDiscard + kNumResources;
inline constexpr int kNumOffers = kNumResources * 4 * 2 * 2;
inline constexpr int kActAcceptTrade = kActOffer + kNumOffers;
inline constexpr int kActDeclineTrade = kActAcceptTrade + 1;
inline constexpr int kActTradeWith = kActDeclineTrade + 1;  // + (relative seat - 1), 3
inline constexpr int kActCancelTrade = kActTradeWith + 3;
// Opens the offer step. Offers are a separate decision so that 80 of them do
// not crowd out building in the main phase (in the policy and in the search).
inline constexpr int kActProposeTrade = kActCancelTrade + 1;
inline constexpr int kNumActions = kActProposeTrade + 1;
inline constexpr int kMaxOffersPerTurn = 2;
// Version of the rules and the information model. Saved replays record it:
// moves saved under another version do not replay the same way. 2: steals are
// hidden from onlookers (card trackers); 1 treated every hand as public.
inline constexpr int kRulesVersion = 2;

struct TradeOffer {
  int give = 0, give_count = 1, get = 1, get_count = 1;
};
TradeOffer DecodeOffer(int offer_index);
int EncodeOffer(const TradeOffer& offer);

enum class Phase : std::uint8_t {
  kSetupSettlement,
  kSetupRoad,
  kPreRoll,
  kRollDice,  // chance node: the dice outcome comes from ApplyChance
  kDiscard,
  kMoveRobber,
  kSteal,
  kMain,
  kRoadBuilding,
  kYearOfPlenty,
  kMonopoly,
  kGameOver,
  kTradeResponse,  // an opponent answers the turn player's offer
  kTradeChoose,    // the turn player picks one of the accepting players
  kTradeOffer,     // the turn player picks the offer after proposing a trade
};
inline constexpr int kNumPhases = 15;

struct GameConfig {
  int players = 4;
  std::uint64_t seed = 1;
  // Turns (one player's turn each) after which the game ends; the VP leaders
  // share the win. 0 = no limit.
  int max_turns = 400;
  // Every player starts with this many extra VP (short-game curriculum).
  int bonus_vp = 0;
  // Trades between players (see the header comment).
  bool domestic_trade = true;
  // VP needed to win.
  int victory_target = kVictoryTarget;
  // A seven makes players with more than this many resource cards discard half.
  int discard_limit = kDiscardLimit;
  // Friendly robber: players with fewer public VP are protected (0 = off).
  int friendly_robber_vp = 0;
};

// Applies a rules option of the command line (--players, --trade, --vp-target,
// --discard-limit, --friendly-robber) to a GameConfig or AzGameConfig; false
// when `key` is not one. --duel sets all five to the one-against-one rules the
// 1v1 network is trained on.
template <typename Config>
bool SetRuleOption(Config& config, const std::string& key, const std::string& value) {
  if (key == "players") {
    config.players = std::stoi(value);
    if (config.players < 2 || config.players > kMaxPlayers) throw std::invalid_argument("--players must be 2, 3 or 4");
  }
  else if (key == "trade") config.domestic_trade = std::stoi(value) != 0;
  else if (key == "vp-target") config.victory_target = std::stoi(value);
  else if (key == "discard-limit") config.discard_limit = std::stoi(value);
  else if (key == "friendly-robber") config.friendly_robber_vp = std::stoi(value);
  else if (key == "duel") {
    if (std::stoi(value) == 0) return true;
    config.players = 2;
    config.domestic_trade = false;
    config.victory_target = 15;
    config.discard_limit = 9;
    config.friendly_robber_vp = 3;
  } else {
    return false;
  }
  return true;
}

struct PlayerState {
  std::array<std::uint8_t, kNumResources> resources{};
  std::array<std::uint8_t, kNumDevTypes> dev{};      // unplayed cards in hand (incl. new)
  std::array<std::uint8_t, kNumDevTypes> dev_new{};  // bought this turn (subset of dev)
  std::array<std::uint8_t, kNumDevTypes> dev_played{};
  std::uint8_t settlements_left = 5;
  std::uint8_t cities_left = 4;
  std::uint8_t roads_left = 15;
  std::uint8_t road_length = 0;  // longest continuous road
  std::uint8_t ports = 0;        // bit r: 2:1 for resource r; bit 5: 3:1
  std::uint8_t discard_owed = 0;
  std::uint8_t building_vp = 0;  // settlements + 2 * cities (+ bonus)
  // Analytics.
  std::uint16_t dev_bought = 0;
  std::uint16_t trades = 0;           // with the bank or a harbor
  std::uint16_t offers_made = 0;
  std::uint16_t domestic_trades = 0;  // completed, as either side
  std::uint16_t resources_gained = 0;

  int ResourceCount() const;
  int DevCount() const;
};

std::string ActionName(int action);

// How likely an opponent's unplayed development card is still in hand after h
// of its owner's turns, by type, relative to a victory point card (which is
// never played): players use knights and progress cards within a few turns, so
// a card held for ten is nearly always a victory point. Fitted to self-play
// (`catan_agent az-belief` writes the data). With n cards in hand (at most one is
// played a turn) the logarithm is scaled by n^-crowding.
struct DevBelief {
  static constexpr int kMaxHeld = 16;
  std::array<float, kMaxHeld + 1> log_knight{};    // by turns held, the last entry for more
  std::array<float, kMaxHeld + 1> log_progress{};
  float crowding = 0.0F;
};
// The fit to the heads-up network's own games.
const DevBelief& HeadsUpDevBelief();

class GameState {
 public:
  GameState() : GameState(GameConfig{}) {}
  explicit GameState(const GameConfig& config);

  int NumPlayers() const { return players_; }
  // The player to act. During a discard this is the discarding player.
  int CurrentPlayer() const { return current_; }
  int TurnPlayer() const { return turn_player_; }
  Phase CurrentPhase() const { return phase_; }
  bool IsTerminal() const { return phase_ == Phase::kGameOver; }
  bool IsChanceNode() const { return phase_ == Phase::kRollDice; }
  int Turn() const { return turn_; }
  int Winner() const { return winner_; }
  bool Truncated() const { return truncated_; }

  std::vector<int> LegalActions() const;
  void LegalActions(std::vector<int>& out) const;
  bool IsLegal(int action) const;
  void ApplyAction(int action);

  // Chance (dice). Outcomes are the dice sums 2..12.
  static float DiceProbability(int sum);
  static int SampleDice(FastRng& rng);
  void ApplyChance(int sum);
  // Rolls with the state's own generator.
  void ApplyRandomChance() { ApplyChance(SampleDice(rng_)); }
  // Restarts the state's own generator (steals and ApplyRandomChance).
  void Reseed(std::uint64_t seed) { rng_ = FastRng(seed); }

  // Win share per seat at a terminal state (winner 1; truncated games split
  // between the VP leaders).
  std::array<float, kMaxPlayers> Returns() const;
  int VictoryPoints(int player) const;        // including hidden VP cards
  int PublicVictoryPoints(int player) const;  // what opponents can see

  // A copy whose hidden information (opponents' unknown resource cards and
  // development cards, the development deck order, future random draws) is
  // resampled consistently with `observer`'s view. The observer's own hand
  // stays.
  // Opponents' development cards are dealt uniformly from the unseen ones, or,
  // given a `belief`, by how long each has been held.
  GameState SampleBeliefState(int observer, FastRng& rng, const DevBelief* belief = nullptr) const;

  // The two draws of a card, for whoever compares what might have been drawn:
  // how many cards of a type are left in the deck, putting one of them on top,
  // and a steal (`action`) that takes `resource`. Training subtracts their luck.
  int DevDeckCount(int type) const;
  void PutDevOnTop(int type);
  void ApplySteal(int action, int resource);

  // How many of its own turns `player` has had to play its `slot`-th oldest
  // unplayed development card (0 while it could not be played yet). Public:
  // when a card is played, onlookers cannot tell which one it was, and the
  // count assumes the newest playable one.
  int DevTurnsHeld(int player, int slot) const;

  // `observer`'s card tracker for `player` (observer != player): resource cards
  // `player` certainly holds, and how many more cards are unaccounted for.
  const std::array<std::uint8_t, kNumResources>& KnownResources(int observer, int player) const {
    return known_[static_cast<std::size_t>(observer)][static_cast<std::size_t>(player)];
  }
  int UnknownCards(int observer, int player) const;
  // The same tracker for an onlooker who saw no steal: common knowledge.
  const std::array<std::uint8_t, kNumResources>& PublicKnownResources(int player) const {
    return public_known_[static_cast<std::size_t>(player)];
  }
  // Cards of each resource that `observer` cannot place: held by opponents
  // beyond what its tracker knows. Sums to the opponents' unknown cards.
  std::array<int, kNumResources> UnplacedResources(int observer) const;

  // Network input from `observer`'s point of view; seats are observer-relative.
  void EncodeObservation(int observer, float* out) const;
  // Auxiliary target per opponent (relative seats): development cards in hand,
  // then resource cards in hand.
  void EncodeHidden(int observer, float* out) const;

  // Accessors.
  const PlayerState& Player(int seat) const { return player_state_[static_cast<std::size_t>(seat)]; }
  int HexTerrain(int hex) const { return terrain_[static_cast<std::size_t>(hex)]; }
  int HexNumber(int hex) const { return number_[static_cast<std::size_t>(hex)]; }
  int RobberHex() const { return robber_; }
  int VertexOwner(int v) const { return vertex_owner_[static_cast<std::size_t>(v)]; }
  bool VertexIsCity(int v) const { return vertex_city_[static_cast<std::size_t>(v)] != 0; }
  int EdgeOwner(int e) const { return edge_owner_[static_cast<std::size_t>(e)]; }
  int PortType(int port) const { return port_type_[static_cast<std::size_t>(port)]; }
  int VertexPort(int v) const { return vertex_port_[static_cast<std::size_t>(v)]; }
  int Bank(int resource) const { return bank_[static_cast<std::size_t>(resource)]; }
  int DevDeckSize() const { return static_cast<int>(dev_deck_size_); }
  int LongestRoadHolder() const { return longest_road_holder_; }
  int LargestArmyHolder() const { return largest_army_holder_; }
  int LastRoll() const { return last_roll_; }
  bool DevPlayedThisTurn() const { return dev_played_this_turn_; }
  bool DomesticTrade() const { return domestic_trade_; }
  int VictoryTarget() const { return victory_target_; }
  int MaxTurns() const { return max_turns_; }  // 0 = no limit
  int DiscardLimit() const { return discard_limit_; }
  int FriendlyRobberVp() const { return friendly_robber_vp_; }
  // Friendly robber: the robber may not touch `player`'s buildings yet (any
  // player, the turn player included), and an opponent cannot be robbed.
  bool RobberProtected(int player) const;
  const TradeOffer& CurrentOffer() const { return offer_; }
  int TradeAnswer(int seat) const { return trade_answer_[static_cast<std::size_t>(seat)]; }
  int TradeRate(int player, int resource) const;
  // Pips (ways to roll out of 36) a vertex collects per resource.
  int VertexPips(int v, int resource) const;
  static int NumberPips(int number);

  std::string ActionToString(int action) const;
  std::string ToString() const;

  // Builds a state from an external description (see src/snapshot.cpp), for
  // playing inside another engine. `observer` is the seat whose development
  // cards are listed; the other seats' cards are filled from what the deck
  // and the played cards leave over (searches resample them anyway).
  static GameState FromSnapshot(const JsonValue& snapshot, int observer);

  // Observation layout (floats).
  static constexpr int kHexFeatures = 22;
  // 22 intersection features + 3 incident-path slots x 7.
  static constexpr int kVertexFeatures = 43;
  // Per player: resources are the exact hand for the observer and the tracked
  // (certain) cards for opponents; the last feature counts unknown cards.
  static constexpr int kPlayerFeatures = 43;
  // 38 base features, then trading: 2 phase flags, the offer (give and get by
  // type, x count / 2), offers made this turn, accept/decline per seat, and a
  // third phase flag (choosing an offer); then the unplaced cards per resource.
  static constexpr int kGlobalFeatures = 65;
  static constexpr int kHexOffset = 0;
  static constexpr int kVertexOffset = kHexOffset + kNumHexes * kHexFeatures;
  static constexpr int kPlayerOffset = kVertexOffset + kNumVertices * kVertexFeatures;
  static constexpr int kGlobalOffset = kPlayerOffset + kMaxPlayers * kPlayerFeatures;
  static constexpr int kObservationSize = kGlobalOffset + kGlobalFeatures;
  static constexpr int kHiddenPerSeat = kNumDevTypes + kNumResources;
  static constexpr int kHiddenSize = (kMaxPlayers - 1) * kHiddenPerSeat;

 private:
  bool CanPlaceSettlement(int player, int v, bool setup) const;
  bool CanPlaceRoad(int player, int e) const;
  bool HasAnyRoadSpot(int player) const;
  bool CanPlayDev(int player, int card) const;
  void Produce(int sum);
  void StartDiscardsOrRobber();
  void AdvanceDiscard();
  void AfterRobberMoved();
  bool CanStealFrom(int victim) const;  // adjacent to the robber, has cards, not protected
  void FinishRobber();
  void EndTurn();
  void CheckWin();
  void UpdateLongestRoad();
  int ComputeRoadLength(int player) const;
  void UpdateLargestArmy(int player);
  void PlaceSettlement(int player, int v);
  void Pay(int player, int wood, int brick, int sheep, int wheat, int ore);
  void Gain(int player, int resource, int amount);
  int RandomResourceOf(int player);
  void Finish(int winner, bool truncated);
  bool CanOffer(int player, int offer_index) const;
  bool CanPay(int player, int resource, int count) const;
  // Card trackers. Public events update every tracker of `player`.
  void Transfer(int from, int to, int resource, int count);  // public; -1 = bank
  void KnowGain(int player, int resource, int count);
  void KnowSpend(int player, int resource, int count);
  void KnowReveal(int player, int resource, int count);  // holds at least `count`
  void KnowSteal(int thief, int victim, int resource);
  // Most of `resource` that `player` could hold given a tracker.
  int MostPossible(const std::array<std::uint8_t, kNumResources>& known, int player, int resource) const;
  void DealUnknownResources(int observer, FastRng& rng);
  void AdvanceTradeResponse();
  void ResetTradeTurn();

  int players_ = 4;
  int max_turns_ = 400;
  int current_ = 0;
  int turn_player_ = 0;
  int turn_ = 0;  // turns since setup ended
  Phase phase_ = Phase::kSetupSettlement;
  Phase return_phase_ = Phase::kMain;  // where the robber / dev card flow returns
  int setup_index_ = 0;
  int last_setup_vertex_ = -1;
  int robber_ = 0;
  int last_roll_ = 0;
  int winner_ = -1;
  bool truncated_ = false;
  bool dev_played_this_turn_ = false;
  bool rolled_this_turn_ = false;
  int free_roads_ = 0;
  int yop_picks_ = 0;
  bool domestic_trade_ = true;
  int victory_target_ = kVictoryTarget;
  int discard_limit_ = kDiscardLimit;
  int friendly_robber_vp_ = 0;
  int offers_this_turn_ = 0;
  std::uint64_t offers_made_mask_ = 0;  // bit per offer index (80 bits: two words)
  std::uint64_t offers_made_mask_hi_ = 0;
  TradeOffer offer_{};
  std::array<std::int8_t, kMaxPlayers> trade_answer_{};  // 0 not asked/pending, 1 accept, 2 decline
  int longest_road_holder_ = -1;
  int largest_army_holder_ = -1;
  std::array<std::uint8_t, kNumHexes> terrain_{};
  std::array<std::uint8_t, kNumHexes> number_{};
  std::array<std::int8_t, kNumPorts> port_type_{};
  std::array<std::int8_t, kNumVertices> vertex_port_{};
  std::array<std::int8_t, kNumVertices> vertex_owner_{};
  std::array<std::uint8_t, kNumVertices> vertex_city_{};
  std::array<std::int8_t, kNumEdges> edge_owner_{};
  std::array<std::uint8_t, kNumResources> bank_{};
  std::array<std::uint8_t, 25> dev_deck_{};  // draw from the back
  std::uint8_t dev_deck_size_ = 0;
  std::array<PlayerState, kMaxPlayers> player_state_{};
  // The turn each unplayed development card was bought in, oldest first.
  std::array<std::array<std::int16_t, 25>, kMaxPlayers> dev_bought_turn_{};
  // known_[o][p]: o's tracker of p's certain cards (o != p).
  std::array<std::array<std::array<std::uint8_t, kNumResources>, kMaxPlayers>, kMaxPlayers> known_{};
  std::array<std::array<std::uint8_t, kNumResources>, kMaxPlayers> public_known_{};
  FastRng rng_;
};

// Rule-based baseline: greedy builder with sensible setup, robber and trade
// choices. Deterministic given the state.
int HeuristicAction(const GameState& state, const std::vector<int>& legal);

}  // namespace catan_ai
