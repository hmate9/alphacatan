#include "catan/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace catan_ai {
namespace {

constexpr int kVertexOwnFeatures = 22;  // then three path slots of kSlotFeatures
constexpr int kSlotFeatures = 7;

std::array<BoardSymmetry, kNumSymmetries> Build() {
  const Topology& board = Board();
  std::array<BoardSymmetry, kNumSymmetries> all{};
  for (int index = 0; index < kNumSymmetries; ++index) {
    const bool reflect = index >= 6;
    const double angle = (index % 6) * 3.14159265358979323846 / 3.0;
    const double c = std::cos(angle), s = std::sin(angle);
    auto image = [&](float x, float y) {
      const double rx = reflect ? -x : x;
      return std::pair<double, double>{c * rx - s * y, s * rx + c * y};
    };
    auto nearest = [&](const auto& points, float x, float y) {
      const auto [tx, ty] = image(x, y);
      int best = -1;
      double best_distance = 1e9;
      for (std::size_t k = 0; k < points.size(); ++k) {
        const double d = std::hypot(points[k][0] - tx, points[k][1] - ty);
        if (d < best_distance) {
          best_distance = d;
          best = static_cast<int>(k);
        }
      }
      if (best_distance > 1e-3) throw std::logic_error("the board is not symmetric");
      return best;
    };
    BoardSymmetry& g = all[static_cast<std::size_t>(index)];
    for (int h = 0; h < kNumHexes; ++h) {
      g.hex[static_cast<std::size_t>(h)] = nearest(board.hex_xy, board.hex_xy[static_cast<std::size_t>(h)][0], board.hex_xy[static_cast<std::size_t>(h)][1]);
    }
    for (int v = 0; v < kNumVertices; ++v) {
      g.vertex[static_cast<std::size_t>(v)] =
          nearest(board.vertex_xy, board.vertex_xy[static_cast<std::size_t>(v)][0], board.vertex_xy[static_cast<std::size_t>(v)][1]);
    }
    for (int e = 0; e < kNumEdges; ++e) {
      const int a = g.vertex[static_cast<std::size_t>(board.edge_vertices[static_cast<std::size_t>(e)][0])];
      const int b = g.vertex[static_cast<std::size_t>(board.edge_vertices[static_cast<std::size_t>(e)][1])];
      int found = -1;
      for (const int candidate : board.vertex_edges[static_cast<std::size_t>(a)]) {
        const auto& ends = board.edge_vertices[static_cast<std::size_t>(candidate)];
        if ((ends[0] == a && ends[1] == b) || (ends[0] == b && ends[1] == a)) found = candidate;
      }
      if (found < 0) throw std::logic_error("a path has no image");
      g.edge[static_cast<std::size_t>(e)] = found;
    }
    // Slots are axes, so one permutation serves every intersection.
    g.slot = {-1, -1, -1};
    for (int v = 0; v < kNumVertices; ++v) {
      const int w = g.vertex[static_cast<std::size_t>(v)];
      for (int slot = 0; slot < 3; ++slot) {
        const int e = board.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(slot)];
        if (e < 0) continue;
        int there = -1;
        for (int k = 0; k < 3; ++k) {
          if (board.vertex_edge_slots[static_cast<std::size_t>(w)][static_cast<std::size_t>(k)] == g.edge[static_cast<std::size_t>(e)]) there = k;
        }
        if (there < 0) throw std::logic_error("a path slot has no image");
        int& known = g.slot[static_cast<std::size_t>(slot)];
        if (known >= 0 && known != there) throw std::logic_error("path slots are not axes");
        known = there;
      }
    }
    for (const int slot : g.slot) {
      if (slot < 0) throw std::logic_error("a path slot has no image");
    }
  }
  return all;
}

template <typename T>
void Transform(int symmetry, const T* in, T* out) {
  const BoardSymmetry& g = BoardSymmetries()[static_cast<std::size_t>(symmetry)];
  std::memcpy(out, in, sizeof(T) * GameState::kObservationSize);  // players and global features stay
  for (int h = 0; h < kNumHexes; ++h) {
    std::memcpy(out + GameState::kHexOffset + g.hex[static_cast<std::size_t>(h)] * GameState::kHexFeatures,
                in + GameState::kHexOffset + h * GameState::kHexFeatures, sizeof(T) * GameState::kHexFeatures);
  }
  for (int v = 0; v < kNumVertices; ++v) {
    const T* from = in + GameState::kVertexOffset + v * GameState::kVertexFeatures;
    T* to = out + GameState::kVertexOffset + g.vertex[static_cast<std::size_t>(v)] * GameState::kVertexFeatures;
    std::memcpy(to, from, sizeof(T) * kVertexOwnFeatures);
    for (int slot = 0; slot < 3; ++slot) {
      std::memcpy(to + kVertexOwnFeatures + g.slot[static_cast<std::size_t>(slot)] * kSlotFeatures,
                  from + kVertexOwnFeatures + slot * kSlotFeatures, sizeof(T) * kSlotFeatures);
    }
  }
}

}  // namespace

const std::array<BoardSymmetry, kNumSymmetries>& BoardSymmetries() {
  static const std::array<BoardSymmetry, kNumSymmetries> all = Build();
  return all;
}

int SymmetryAction(int symmetry, int action) {
  if (symmetry == 0 || action >= kActSteal) return action;
  const BoardSymmetry& g = BoardSymmetries()[static_cast<std::size_t>(symmetry)];
  if (action >= kActRobber) return kActRobber + g.hex[static_cast<std::size_t>(action - kActRobber)];
  if (action >= kActRoad) return kActRoad + g.edge[static_cast<std::size_t>(action - kActRoad)];
  if (action >= kActCity) return kActCity + g.vertex[static_cast<std::size_t>(action - kActCity)];
  return kActSettlement + g.vertex[static_cast<std::size_t>(action - kActSettlement)];
}

void SymmetryObservation(int symmetry, const float* in, float* out) { Transform(symmetry, in, out); }
void SymmetryObservation(int symmetry, const std::uint16_t* in, std::uint16_t* out) { Transform(symmetry, in, out); }

}  // namespace catan_ai
