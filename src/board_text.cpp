#include "catan/board_text.hpp"

#include <array>
#include <cmath>
#include <sstream>
#include <vector>

#include "catan/board.hpp"

namespace catan_ai {
namespace {

constexpr const char* kResources[kNumResources] = {"wood", "brick", "sheep", "wheat", "ore"};
constexpr const char* kLands[6] = {"wood", "brick", "sheep", "wheat", "ore", "desert"};
constexpr const char* kCards[kNumDevTypes] = {"knight", "victory point", "road building", "year of plenty", "monopoly"};
constexpr const char* kSeatColors[kMaxPlayers] = {"\033[1;31m", "\033[1;34m", "\033[1;33m", "\033[1;32m"};
constexpr const char* kDim = "\033[2m";
constexpr const char* kReset = "\033[0m";

// A grid of characters, each with the escape sequence it is printed in.
class Canvas {
 public:
  Canvas(int rows, int columns) : columns_(columns), cells_(static_cast<std::size_t>(rows * columns)) {}
  // Writes `text` centered on `column`.
  void Put(int row, int column, const std::string& text, const char* style) {
    int c = column - static_cast<int>(text.size()) / 2;
    for (const char ch : text) cells_[static_cast<std::size_t>(row * columns_ + c++)] = {ch, style};
  }
  std::string Text(bool color) const {
    std::string out;
    for (std::size_t start = 0; start < cells_.size(); start += static_cast<std::size_t>(columns_)) {
      std::string line;
      std::size_t end = static_cast<std::size_t>(columns_);
      while (end > 0 && cells_[start + end - 1].ch == ' ') --end;
      for (std::size_t c = 0; c < end; ++c) {
        const Cell& cell = cells_[start + c];
        if (color && cell.style != nullptr) {
          line += cell.style;
          line += cell.ch;
          line += kReset;
        } else {
          line += cell.ch;
        }
      }
      out += line + "\n";
    }
    return out;
  }

 private:
  struct Cell {
    char ch = ' ';
    const char* style = nullptr;
  };
  int columns_;
  std::vector<Cell> cells_;
};

// Hexes are 12 columns wide; their centers are 6 rows apart.
int Column(float x) { return static_cast<int>(std::lround(x / (std::sqrt(3.0F) / 2.0F))) * 6 + 32; }
int Row(float y) { return static_cast<int>(std::lround(y * 4.0F)) + 16; }

std::string Cards(const std::array<std::uint8_t, kNumResources>& cards) {
  std::string out;
  for (std::size_t r = 0; r < kNumResources; ++r) {
    if (cards[r] > 0) out += (out.empty() ? "" : ", ") + std::to_string(int(cards[r])) + " " + kResources[r];
  }
  return out;
}

}  // namespace

std::string PlayerText(const GameState& state, int player, int viewer, bool color) {
  const PlayerState& ps = state.Player(player);
  const bool own = player == viewer;
  std::ostringstream out;
  out << (color ? kSeatColors[player] : "") << "P" << player << (own ? " (you)" : "") << (color ? kReset : "") << "  "
      << (own ? state.VictoryPoints(player) : state.PublicVictoryPoints(player)) << " VP, " << ps.ResourceCount() << " cards";
  std::string cards = Cards(own ? ps.resources : state.KnownResources(viewer, player));
  if (!own && state.UnknownCards(viewer, player) > 0) {
    cards += (cards.empty() ? "" : ", ") + std::to_string(state.UnknownCards(viewer, player)) + " unknown";
  }
  if (!cards.empty()) out << " (" << cards << ")";
  out << ", " << ps.DevCount() << " development";
  if (own && ps.DevCount() > 0) {
    std::string held;
    for (std::size_t t = 0; t < kNumDevTypes; ++t) {
      if (ps.dev[t] > 0) held += (held.empty() ? "" : ", ") + std::to_string(int(ps.dev[t])) + " " + kCards[t];
    }
    out << " (" << held << ")";
  }
  out << ", " << int(ps.dev_played[kKnight]) << (ps.dev_played[kKnight] == 1 ? " knight played" : " knights played") << (state.LargestArmyHolder() == player ? " [Largest Army]" : "")
      << ", road " << int(ps.road_length) << (state.LongestRoadHolder() == player ? " [Longest Road]" : "") << "\n";
  return out.str();
}

std::string BoardText(const GameState& state, int viewer, bool color) {
  const Topology& board = Board();
  Canvas canvas(33, 66);
  for (std::size_t h = 0; h < kNumHexes; ++h) {
    const int hex = static_cast<int>(h), row = Row(board.hex_xy[h][1]), column = Column(board.hex_xy[h][0]);
    const int number = state.HexNumber(hex);
    canvas.Put(row - 1, column, kLands[state.HexTerrain(hex)], nullptr);
    if (number > 0) canvas.Put(row, column, std::to_string(number), number == 6 || number == 8 ? "\033[1;31m" : "\033[1m");
    canvas.Put(row + 1, column, (state.RobberHex() == hex ? "ROBBER h" : "h") + std::to_string(hex),
               state.RobberHex() == hex ? "\033[7m" : kDim);
  }
  for (std::size_t e = 0; e < kNumEdges; ++e) {
    const auto& a = board.vertex_xy[static_cast<std::size_t>(board.edge_vertices[e][0])];
    const auto& b = board.vertex_xy[static_cast<std::size_t>(board.edge_vertices[e][1])];
    const int row = (Row(a[1]) + Row(b[1])) / 2, column = (Column(a[0]) + Column(b[0])) / 2;
    const int owner = state.EdgeOwner(static_cast<int>(e));
    const char* style = owner >= 0 ? kSeatColors[owner] : kDim;
    if (Column(a[0]) == Column(b[0])) {
      for (int r = row - 1; r <= row + 1; ++r) canvas.Put(r, column, owner >= 0 ? std::to_string(owner) : "|", style);
    } else {
      const bool falling = (Column(b[0]) - Column(a[0])) * (Row(b[1]) - Row(a[1])) > 0;
      canvas.Put(row, column, owner >= 0 ? std::string(3, static_cast<char>('0' + owner)) : (falling ? "\\" : "/"), style);
    }
  }
  for (std::size_t v = 0; v < kNumVertices; ++v) {
    const int vertex = static_cast<int>(v), owner = state.VertexOwner(vertex);
    std::string label = owner >= 0 ? (state.VertexIsCity(vertex) ? "C" : "S") + std::to_string(owner) : std::to_string(vertex);
    canvas.Put(Row(board.vertex_xy[v][1]), Column(board.vertex_xy[v][0]), label, owner >= 0 ? kSeatColors[owner] : kDim);
  }
  std::string out = canvas.Text(color) + "harbors:";
  for (int port = 0; port < kNumPorts; ++port) {
    const auto& ends = board.edge_vertices[static_cast<std::size_t>(board.port_edges[static_cast<std::size_t>(port)])];
    const int type = state.PortType(port);
    out += (port > 0 ? ", " : " ") + (type == kGenericPort ? std::string("3:1") : "2:1 " + std::string(kResources[type])) + " at " +
           std::to_string(ends[0]) + "-" + std::to_string(ends[1]);
  }
  out += "\n";
  for (int p = 0; p < state.NumPlayers(); ++p) out += PlayerText(state, p, viewer, color);
  return out;
}

std::string ActionText(const GameState& state, int action) {
  std::string out = state.ActionToString(action);
  if (action >= kActRoad && action < kActRobber) {
    const auto& ends = Board().edge_vertices[static_cast<std::size_t>(action - kActRoad)];
    out += " (" + std::to_string(ends[0]) + "-" + std::to_string(ends[1]) + ")";
  }
  return out;
}

}  // namespace catan_ai
