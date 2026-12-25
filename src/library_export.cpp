// Replays a self-play library (catan_agent az-library) into analysis tables.
// LibTorch-free.
//
//   catan_agent library-export --library runs/library [--threads 16]
//
// For every games_NNNNN.jsonl, writes into <library>/tables/:
//   games_NNNNN.csv   one row per game
//   seats_NNNNN.csv   one row per game and seat (seat = turn order): VP sources,
//                     opening placement, production, cards, trading, robber, ports, milestones
//   turns_NNNNN.csv   one row per game and turn: every seat's VP, cards and pieces at the turn's end
//   events_NNNNN.csv  one row per event: rolls, production, builds, development
//                     cards, robber, steals, discards, offers, answers, trades
// Shards whose tables are newer than the games file are skipped.
// tools/library_tables.py turns the CSVs into Parquet for DuckDB/pandas.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "catan/board.hpp"
#include "catan/game.hpp"
#include "catan/json.hpp"
#include "catan/library.hpp"

namespace catan_ai {
namespace fs = std::filesystem;

namespace {

#define SEAT_COLUMNS(X)                                                                                              \
  X(won) X(final_vp) X(vp_settlements) X(vp_cities) X(vp_longest_road) X(vp_largest_army) X(vp_cards)                \
  X(settlements_final) X(cities_final) X(settlements_built) X(cities_built) X(roads_built) X(road_length) X(knights)  \
  X(dev_bought) X(drew_knight) X(drew_vp) X(drew_road_building) X(drew_year_of_plenty) X(drew_monopoly)              \
  X(played_knight) X(played_road_building) X(played_year_of_plenty) X(played_monopoly)                               \
  X(prod_wood) X(prod_brick) X(prod_sheep) X(prod_wheat) X(prod_ore) X(prod_total)                                   \
  X(start_cards) X(yop_cards) X(monopoly_cards) X(stolen_gained) X(stolen_lost) X(times_robbed) X(discarded)         \
  X(discard_events) X(robber_moves) X(robber_on_own_hex_rolls)                                                       \
  X(bank4_trades) X(port3_trades) X(port2_trades) X(bank_given) X(bank_received)                                     \
  X(offers_made) X(trades_proposed) X(trades_partnered) X(accepts) X(declines) X(dom_given) X(dom_received)          \
  X(port_generic) X(port_wood) X(port_brick) X(port_sheep) X(port_wheat) X(port_ore) X(ports_total) X(first_port_turn) \
  X(s1_vertex) X(s1_pips) X(s1_resources) X(s1_port) X(s2_vertex) X(s2_pips) X(s2_resources) X(s2_port)              \
  X(setup_pips) X(setup_resources) X(setup_pips_wood) X(setup_pips_brick) X(setup_pips_sheep) X(setup_pips_wheat)    \
  X(setup_pips_ore) X(first_road_turn) X(first_settlement_turn) X(first_city_turn) X(first_dev_turn) X(turn_vp5)     \
  X(turn_vp8) X(longest_road_gained) X(largest_army_gained) X(max_hand) X(opening_value)

enum SeatColumn {
#define X(name) k_##name,
  SEAT_COLUMNS(X)
#undef X
  kSeatColumns
};
const char* kSeatNames[] = {
#define X(name) #name,
    SEAT_COLUMNS(X)
#undef X
};

const char* kPhase[kNumPhases] = {"setup_settlement", "setup_road", "pre_roll", "roll", "discard", "move_robber", "steal",
                                  "main", "road_building", "year_of_plenty", "monopoly", "game_over", "trade_response",
                                  "trade_choose", "trade_offer"};

struct Shard {
  fs::path games;
  std::string suffix;  // "_NNNNN"
};

struct ExportTotals {
  std::atomic<long long> games{0}, failed{0}, events{0};
};

std::vector<int> IntList(const JsonValue::Object& o, const char* key) {
  std::vector<int> out;
  const auto it = o.find(key);
  if (it == o.end()) return out;
  for (const auto& v : JsonArrayAt(it->second, key)) out.push_back(static_cast<int>(std::get<double>(v.storage())));
  return out;
}

class Writer {
 public:
  explicit Writer(const fs::path& path) : out_(path) {}
  template <typename... T>
  void Row(const T&... values) {
    bool first = true;
    ((out_ << (first ? "" : ",") << values, first = false), ...);
    out_ << '\n';
  }
  std::ofstream& Stream() { return out_; }

 private:
  std::ofstream out_;
};

struct Blank {};
std::ostream& operator<<(std::ostream& os, const Blank&) { return os; }

int VertexPipTotal(const GameState& s, int v) {
  int total = 0;
  for (int r = 0; r < kNumResources; ++r) total += s.VertexPips(v, r);
  return total;
}
int VertexResourceCount(const GameState& s, int v) {
  int n = 0;
  for (int r = 0; r < kNumResources; ++r) n += s.VertexPips(v, r) > 0;
  return n;
}

// Replays one game; returns false if the record does not replay.
bool ExportGame(const JsonValue::Object& record, const GameConfig& base, Writer& games, Writer& seats, Writer& turns,
                Writer& events, long long& event_count) {
  const long long id = static_cast<long long>(JsonNumber(record, "id", -1));
  GameConfig config = base;
  config.seed = static_cast<std::uint64_t>(JsonNumber(record, "seed", 0));
  const auto actions = IntList(record, "actions");
  const auto values = IntList(record, "value");
  const auto searched = IntList(record, "search");
  GameState s(config);
  const int n = s.NumPlayers();
  const Topology& board = Board();
  std::vector<std::array<int, kSeatColumns>> st(static_cast<std::size_t>(n));
  for (auto& row : st) {
    row.fill(0);
    for (const int c : {k_first_port_turn, k_first_road_turn, k_first_settlement_turn, k_first_city_turn, k_first_dev_turn,
                        k_turn_vp5, k_turn_vp8, k_s1_vertex, k_s2_vertex, k_s1_port, k_s2_port, k_opening_value}) {
      row[static_cast<std::size_t>(c)] = -1;
    }
  }
  const auto S = [&](int p, int c) -> int& { return st[static_cast<std::size_t>(p)][static_cast<std::size_t>(c)]; };
  std::vector<int> setup_count(static_cast<std::size_t>(n), 0);
  std::vector<int> last_value(static_cast<std::size_t>(n), -1);
  std::vector<std::array<int, kNumResources>> hand(static_cast<std::size_t>(n));
  std::vector<std::array<int, kNumDevTypes>> dev(static_cast<std::size_t>(n)), played(static_cast<std::size_t>(n));
  std::vector<int> ports(static_cast<std::size_t>(n), 0);
  const auto snapshot = [&] {
    for (int p = 0; p < n; ++p) {
      const auto& ps = s.Player(p);
      for (int r = 0; r < kNumResources; ++r) hand[static_cast<std::size_t>(p)][static_cast<std::size_t>(r)] = ps.resources[static_cast<std::size_t>(r)];
      for (int t = 0; t < kNumDevTypes; ++t) {
        dev[static_cast<std::size_t>(p)][static_cast<std::size_t>(t)] = ps.dev[static_cast<std::size_t>(t)];
        played[static_cast<std::size_t>(p)][static_cast<std::size_t>(t)] = ps.dev_played[static_cast<std::size_t>(t)];
      }
      ports[static_cast<std::size_t>(p)] = ps.ports;
    }
  };
  const auto delta = [&](int p, int r) {
    return static_cast<int>(s.Player(p).resources[static_cast<std::size_t>(r)]) - hand[static_cast<std::size_t>(p)][static_cast<std::size_t>(r)];
  };
  long long step = 0;
  const auto event = [&](int player, const char* kind, auto a, auto b, auto c, auto d, auto e, int value, int search) {
    events.Stream() << id << ',' << step << ',' << s.Turn() << ',' << kPhase[static_cast<int>(s.CurrentPhase())] << ','
                    << player << ',' << kind << ',' << a << ',' << b << ',' << c << ',' << d << ',' << e << ',';
    if (value >= 0) events.Stream() << value;
    events.Stream() << ',';
    if (search >= 0) events.Stream() << search;
    events.Stream() << '\n';
    ++event_count;
  };
  const Blank _;
  int last_discarder = -1;

  const auto end_turn_row = [&](int player) {
    std::ostringstream row;
    row << id << ',' << s.Turn() << ',' << player << ',';
    if (last_value[static_cast<std::size_t>(player)] >= 0) row << last_value[static_cast<std::size_t>(player)];
    for (int p = 0; p < n; ++p) {
      int settlements = 0, cities = 0;
      for (int v = 0; v < kNumVertices; ++v) {
        if (s.VertexOwner(v) == p) (s.VertexIsCity(v) ? cities : settlements)++;
      }
      const auto& ps = s.Player(p);
      row << ',' << s.VictoryPoints(p) << ',' << s.PublicVictoryPoints(p) << ',' << ps.ResourceCount() << ',' << ps.DevCount()
          << ',' << settlements << ',' << cities << ',' << 15 - ps.roads_left << ',' << int(ps.dev_played[kKnight]) << ','
          << int(ps.road_length);
    }
    turns.Stream() << row.str() << '\n';
  };

  for (std::size_t i = 0; i < actions.size(); ++i) {
    const int action = actions[i];
    if (s.IsTerminal() || s.IsChanceNode() || !s.IsLegal(action)) return false;
    const int p = s.CurrentPlayer();
    const int tp = s.TurnPlayer();
    const Phase phase = s.CurrentPhase();
    const int value = i < values.size() ? values[i] : -1;
    const int search = i < searched.size() ? searched[i] : -1;
    if (value >= 0) {
      last_value[static_cast<std::size_t>(p)] = value;
      if (S(p, k_opening_value) < 0) S(p, k_opening_value) = value;
    }
    const int lr_before = s.LongestRoadHolder(), la_before = s.LargestArmyHolder();
    const TradeOffer offer = s.CurrentOffer();
    const int turn = s.Turn();
    const bool setup = phase == Phase::kSetupSettlement || phase == Phase::kSetupRoad;
    snapshot();
    s.ApplyAction(action);
    ++step;

    if (action < kActCity) {
      const int v = action - kActSettlement;
      event(p, "settlement", v, setup ? 1 : 0, s.VertexPort(v), VertexPipTotal(s, v), VertexResourceCount(s, v), value, search);
      S(p, k_settlements_built)++;
      if (setup) {
        const int k = setup_count[static_cast<std::size_t>(p)]++;
        S(p, k == 0 ? k_s1_vertex : k_s2_vertex) = v;
        S(p, k == 0 ? k_s1_pips : k_s2_pips) = VertexPipTotal(s, v);
        S(p, k == 0 ? k_s1_resources : k_s2_resources) = VertexResourceCount(s, v);
        S(p, k == 0 ? k_s1_port : k_s2_port) = s.VertexPort(v);
        for (int r = 0; r < kNumResources; ++r) {
          S(p, k_setup_pips_wood + r) += s.VertexPips(v, r);
          if (const int g = delta(p, r); g > 0) {
            S(p, k_start_cards) += g;
            event(p, "start", r, g, _, _, _, -1, -1);
          }
        }
      } else if (S(p, k_first_settlement_turn) < 0) {
        S(p, k_first_settlement_turn) = turn;
      }
    } else if (action < kActRoad) {
      const int v = action - kActCity;
      event(p, "city", v, VertexPipTotal(s, v), _, _, _, value, search);
      S(p, k_cities_built)++;
      if (S(p, k_first_city_turn) < 0) S(p, k_first_city_turn) = turn;
    } else if (action < kActRobber) {
      const int e = action - kActRoad;
      const int how = setup ? 1 : (phase == Phase::kRoadBuilding ? 2 : 0);
      event(p, "road", e, how, _, _, _, value, search);
      S(p, k_roads_built)++;
      if (!setup && S(p, k_first_road_turn) < 0) S(p, k_first_road_turn) = turn;
    } else if (action < kActSteal) {
      const int h = action - kActRobber;
      int victims = 0;
      for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) victims += s.VertexOwner(v) >= 0 && s.VertexOwner(v) != p;
      event(p, "robber", h, s.HexNumber(h), victims, _, _, value, search);
      S(p, k_robber_moves)++;
    } else if (action < kActRoll) {
      const int victim = (tp + action - kActSteal + 1) % n;
      int got = -1;
      for (int r = 0; r < kNumResources; ++r) {
        if (delta(p, r) > 0) got = r;
      }
      event(p, "steal", victim, got, _, _, _, value, search);
      S(victim, k_times_robbed)++;
      if (got >= 0) {
        S(p, k_stolen_gained)++;
        S(victim, k_stolen_lost)++;
      }
    } else if (action == kActRoll || action == kActProposeTrade) {
      // The roll is the chance node below; an offer follows a proposal.
    } else if (action == kActEndTurn) {
      event(p, "end_turn", _, _, _, _, _, value, search);
      end_turn_row(p);
    } else if (action == kActBuyDev) {
      int drew = -1;
      for (int t = 0; t < kNumDevTypes; ++t) {
        if (s.Player(p).dev[static_cast<std::size_t>(t)] > dev[static_cast<std::size_t>(p)][static_cast<std::size_t>(t)]) drew = t;
      }
      event(p, "buy_dev", drew, _, _, _, _, value, search);
      S(p, k_dev_bought)++;
      if (drew >= 0) S(p, k_drew_knight + drew)++;
      if (S(p, k_first_dev_turn) < 0) S(p, k_first_dev_turn) = turn;
    } else if (action >= kActPlayKnight && action <= kActPlayMonopoly) {
      static const int kCard[4] = {kKnight, kRoadBuilding, kYearOfPlenty, kMonopoly};
      static const int kCol[4] = {k_played_knight, k_played_road_building, k_played_year_of_plenty, k_played_monopoly};
      event(p, "play_dev", kCard[action - kActPlayKnight], _, _, _, _, value, search);
      S(p, kCol[action - kActPlayKnight])++;
    } else if (action < kActTrade) {
      const int r = action - kActChoose;
      if (phase == Phase::kMonopoly) {
        const int got = delta(p, r);
        event(p, "monopoly", r, got, _, _, _, value, search);
        S(p, k_monopoly_cards) += got;
      } else {
        event(p, "year_of_plenty", r, _, _, _, _, value, search);
        S(p, k_yop_cards)++;
      }
    } else if (action < kActDiscard) {
      const int give = (action - kActTrade) / 4, j = (action - kActTrade) % 4;
      const int get = j < give ? j : j + 1;
      const int paid = -delta(p, give);
      event(p, "bank_trade", give, paid, get, _, _, value, search);
      S(p, paid == 4 ? k_bank4_trades : paid == 3 ? k_port3_trades : k_port2_trades)++;
      S(p, k_bank_given) += paid;
      S(p, k_bank_received)++;
    } else if (action < kActOffer) {
      const int r = action - kActDiscard;
      event(p, "discard", r, _, _, _, _, value, search);
      S(p, k_discarded)++;
      if (last_discarder != p) S(p, k_discard_events)++;  // a new discard (one per 7 for each player)
    } else if (action < kActAcceptTrade) {
      const TradeOffer o = DecodeOffer(action - kActOffer);
      event(p, "offer", o.give, o.give_count, o.get, o.get_count, _, value, search);
      S(p, k_offers_made)++;
    } else if (action == kActAcceptTrade || action == kActDeclineTrade) {
      event(p, action == kActAcceptTrade ? "accept" : "decline", tp, offer.give, offer.give_count, offer.get, offer.get_count, value, search);
      S(p, action == kActAcceptTrade ? k_accepts : k_declines)++;
    } else if (action < kActCancelTrade) {
      const int partner = (tp + action - kActTradeWith + 1) % n;
      event(p, "trade", partner, offer.give, offer.give_count, offer.get, offer.get_count, value, search);
      S(p, k_trades_proposed)++;
      S(partner, k_trades_partnered)++;
      S(p, k_dom_given) += offer.give_count;
      S(p, k_dom_received) += offer.get_count;
      S(partner, k_dom_given) += offer.get_count;
      S(partner, k_dom_received) += offer.give_count;
    } else if (action == kActCancelTrade) {
      event(p, "cancel_trade", _, _, _, _, _, value, search);
    }

    last_discarder = action >= kActDiscard && action < kActOffer ? p : -1;

    if (s.LongestRoadHolder() != lr_before && s.LongestRoadHolder() >= 0) {
      event(s.LongestRoadHolder(), "longest_road", lr_before, _, _, _, _, -1, -1);
      S(s.LongestRoadHolder(), k_longest_road_gained)++;
    }
    if (s.LargestArmyHolder() != la_before && s.LargestArmyHolder() >= 0) {
      event(s.LargestArmyHolder(), "largest_army", la_before, _, _, _, _, -1, -1);
      S(s.LargestArmyHolder(), k_largest_army_gained)++;
    }

    if (s.IsChanceNode()) {
      snapshot();
      s.ApplyRandomChance();
      const int roll = s.LastRoll();
      event(tp, "roll", roll, _, _, _, _, -1, -1);
      for (int q = 0; q < n; ++q) {
        for (int r = 0; r < kNumResources; ++r) {
          if (const int g = delta(q, r); g > 0) {
            event(q, "produce", r, g, _, _, _, -1, -1);
            S(q, k_prod_wood + r) += g;
            S(q, k_prod_total) += g;
          }
        }
        // Rolls of a number the robber was blocking on this player's hex.
        for (int h = 0; h < kNumHexes; ++h) {
          if (h != s.RobberHex() || s.HexNumber(h) != roll) continue;
          for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) {
            if (s.VertexOwner(v) == q) S(q, k_robber_on_own_hex_rolls) += s.VertexIsCity(v) ? 2 : 1;
          }
        }
      }
    }
    for (int q = 0; q < n; ++q) {
      const int vp = s.VictoryPoints(q);
      if (vp >= 5 && S(q, k_turn_vp5) < 0) S(q, k_turn_vp5) = s.Turn();
      if (vp >= 8 && S(q, k_turn_vp8) < 0) S(q, k_turn_vp8) = s.Turn();
      S(q, k_max_hand) = std::max(S(q, k_max_hand), s.Player(q).ResourceCount());
      if (s.Player(q).ports != 0 && S(q, k_first_port_turn) < 0) S(q, k_first_port_turn) = s.Turn();
    }
  }
  if (!s.IsTerminal()) return false;
  // Check the replay against the record.
  if (s.Winner() != static_cast<int>(JsonNumber(record, "winner", -9))) return false;
  end_turn_row(s.TurnPlayer());
  event(s.Winner(), "win", s.VictoryPoints(s.Winner()), _, _, _, _, -1, -1);

  games.Row(id, config.seed, s.Winner(), s.Turn(), s.Truncated() ? 1 : 0, s.VictoryPoints(std::max(0, s.Winner())), actions.size(),
            s.LongestRoadHolder(), s.LargestArmyHolder());
  for (int p = 0; p < n; ++p) {
    const auto& ps = s.Player(p);
    int settlements = 0, cities = 0;
    for (int v = 0; v < kNumVertices; ++v) {
      if (s.VertexOwner(v) == p) (s.VertexIsCity(v) ? cities : settlements)++;
    }
    S(p, k_won) = s.Winner() == p ? 1 : 0;
    S(p, k_final_vp) = s.VictoryPoints(p);
    S(p, k_vp_settlements) = settlements;
    S(p, k_vp_cities) = 2 * cities;
    S(p, k_vp_longest_road) = s.LongestRoadHolder() == p ? 2 : 0;
    S(p, k_vp_largest_army) = s.LargestArmyHolder() == p ? 2 : 0;
    S(p, k_vp_cards) = ps.dev[kVictoryPoint];
    S(p, k_settlements_final) = settlements;
    S(p, k_cities_final) = cities;
    S(p, k_road_length) = ps.road_length;
    S(p, k_knights) = ps.dev_played[kKnight];
    S(p, k_port_generic) = (ps.ports >> kGenericPort) & 1;
    for (int r = 0; r < kNumResources; ++r) S(p, k_port_wood + r) = (ps.ports >> r) & 1;
    S(p, k_ports_total) = __builtin_popcount(ps.ports);
    S(p, k_setup_pips) = S(p, k_s1_pips) + S(p, k_s2_pips);
    int distinct = 0;
    for (int r = 0; r < kNumResources; ++r) distinct += S(p, k_setup_pips_wood + r) > 0;
    S(p, k_setup_resources) = distinct;
    std::ostringstream row;
    row << id << ',' << p;
    for (int c = 0; c < kSeatColumns; ++c) row << ',' << S(p, c);
    seats.Stream() << row.str() << '\n';
  }
  return true;
}

void ExportShard(const Shard& shard, const fs::path& tables, const GameConfig& base, ExportTotals& totals) {
  Writer games(tables / ("games" + shard.suffix + ".csv.tmp"));
  Writer seats(tables / ("seats" + shard.suffix + ".csv.tmp"));
  Writer turns(tables / ("turns" + shard.suffix + ".csv.tmp"));
  Writer events(tables / ("events" + shard.suffix + ".csv.tmp"));
  games.Row("game", "seed", "winner", "turns", "truncated", "winner_vp", "actions", "longest_road", "largest_army");
  {
    std::ostringstream h;
    h << "game,seat";
    for (int c = 0; c < kSeatColumns; ++c) h << ',' << kSeatNames[c];
    seats.Stream() << h.str() << '\n';
  }
  {
    std::ostringstream h;
    h << "game,turn,player,value";
    for (int p = 0; p < base.players; ++p) {
      for (const char* f : {"vp", "public_vp", "cards", "dev", "settlements", "cities", "roads", "knights", "road_length"}) h << ",s" << p << '_' << f;
    }
    turns.Stream() << h.str() << '\n';
  }
  events.Row("game", "step", "turn", "phase", "player", "kind", "a", "b", "c", "d", "e", "value", "search");
  std::ifstream in(shard.games);
  std::string line;
  long long count = 0, failed = 0, event_count = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto parsed = ParseJson(line);
    if (!parsed) { ++failed; continue; }
    if (ExportGame(JsonObjectAt(*parsed, "game"), base, games, seats, turns, events, event_count)) ++count;
    else ++failed;
  }
  for (const char* t : {"games", "seats", "turns", "events"}) {
    fs::rename(tables / (std::string(t) + shard.suffix + ".csv.tmp"), tables / (std::string(t) + shard.suffix + ".csv"));
  }
  totals.games += count;
  totals.failed += failed;
  totals.events += event_count;
}

}  // namespace

int RunLibraryExportCommand(int argc, char** argv) {
  fs::path library = "runs/library";
  int threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
  bool force = false;
  for (int i = 2; i < argc; ++i) {
    const std::string key = argv[i];
    const std::string value = i + 1 < argc ? argv[i + 1] : "";
    if (key == "--library") { library = value; ++i; }
    else if (key == "--threads") { threads = std::stoi(value); ++i; }
    else if (key == "--force") force = true;
    else throw std::invalid_argument("unknown library-export option " + key);
  }
  const auto manifest = ParseJson(ReadTextFile((library / "manifest.json").string()));
  if (!manifest) throw std::runtime_error("bad manifest.json");
  if (JsonNumber(JsonObjectAt(*manifest, "manifest"), "rules", 1) != kRulesVersion) {
    throw std::runtime_error(library.string() + " holds games from another rules version (opponents' hands public); "
                             "generate a new library");
  }
  const auto& game = JsonObjectAt(JsonObjectAt(*manifest, "manifest").at("game"), "game");
  GameConfig base;
  base.players = static_cast<int>(JsonNumber(game, "players", 4));
  base.max_turns = static_cast<int>(JsonNumber(game, "maxTurns", 400));
  base.bonus_vp = static_cast<int>(JsonNumber(game, "bonusVp", 0));
  base.domestic_trade = JsonBool(game, "domesticTrade", true);
  base.victory_target = static_cast<int>(JsonNumber(game, "victoryTarget", kVictoryTarget));
  base.discard_limit = static_cast<int>(JsonNumber(game, "discardLimit", kDiscardLimit));
  base.friendly_robber_vp = static_cast<int>(JsonNumber(game, "friendlyRobberVp", 0));

  const fs::path tables = library / "tables";
  fs::create_directories(tables);
  std::vector<Shard> shards;
  for (const auto& entry : fs::directory_iterator(library)) {
    const auto name = entry.path().filename().string();
    if (name.rfind("games_", 0) != 0 || entry.path().extension() != ".jsonl") continue;
    Shard shard{entry.path(), name.substr(5, name.size() - 5 - 6)};
    const fs::path done = tables / ("events" + shard.suffix + ".csv");
    if (!force && fs::exists(done) && fs::last_write_time(done) >= fs::last_write_time(entry.path())) continue;
    shards.push_back(shard);
  }
  std::sort(shards.begin(), shards.end(), [](const Shard& a, const Shard& b) { return a.suffix < b.suffix; });
  std::cout << "exporting " << shards.size() << " shard(s) of " << library.string() << " with " << threads << " threads" << std::endl;
  ExportTotals totals;
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (std::size_t i = next++; i < shards.size(); i = next++) ExportShard(shards[i], tables, base, totals);
    });
  }
  for (auto& t : pool) t.join();
  std::cout << "exported " << totals.games << " games (" << totals.events << " events), " << totals.failed
            << " did not replay" << std::endl;
  return totals.failed > 0 ? 2 : 0;
}

}  // namespace catan_ai
