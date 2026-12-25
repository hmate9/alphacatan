#include "catan/board.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace catan_ai {
namespace {

Topology Build() {
  Topology t;
  // Hexes of radius 2 in axial coordinates, row by row (top to bottom).
  int index = 0;
  for (int r = -2; r <= 2; ++r) {
    for (int q = -2; q <= 2; ++q) {
      if (std::abs(q + r) > 2) continue;
      t.hex_coord[static_cast<std::size_t>(index++)] = {q, r};
    }
  }
  if (index != kNumHexes) throw std::logic_error("hex count");
  // Pointy-top corners in integer coordinates: x in units of sqrt(3)/2, y in
  // units of 1/2. Center (2q + r, 3r); corner offsets clockwise from the top.
  constexpr int kCornerDx[6] = {0, 1, 1, 0, -1, -1};
  constexpr int kCornerDy[6] = {-2, -1, 1, 2, 1, -1};
  std::map<std::pair<int, int>, int> corner_ids;  // (y, x) -> provisional id
  std::vector<std::pair<int, int>> corners;
  std::array<std::array<std::pair<int, int>, 6>, kNumHexes> hex_corner_keys{};
  for (int hex = 0; hex < kNumHexes; ++hex) {
    const auto [q, r] = t.hex_coord[static_cast<std::size_t>(hex)];
    for (int corner = 0; corner < 6; ++corner) {
      const std::pair<int, int> key{3 * r + kCornerDy[corner], 2 * q + r + kCornerDx[corner]};
      hex_corner_keys[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)] = key;
      if (!corner_ids.contains(key)) {
        corner_ids[key] = 0;
        corners.push_back(key);
      }
    }
  }
  if (corners.size() != kNumVertices) throw std::logic_error("vertex count");
  std::sort(corners.begin(), corners.end());  // by y, then x: reading order
  for (std::size_t id = 0; id < corners.size(); ++id) corner_ids[corners[id]] = static_cast<int>(id);
  for (int v = 0; v < kNumVertices; ++v) {
    const auto [y, x] = corners[static_cast<std::size_t>(v)];
    t.vertex_xy[static_cast<std::size_t>(v)] = {static_cast<float>(x) * 0.8660254F,
                                                 static_cast<float>(y) * 0.5F};
  }
  std::map<std::pair<int, int>, int> edge_ids;
  std::vector<std::pair<int, int>> edges;
  for (int hex = 0; hex < kNumHexes; ++hex) {
    const auto [q, r] = t.hex_coord[static_cast<std::size_t>(hex)];
    t.hex_xy[static_cast<std::size_t>(hex)] = {static_cast<float>(2 * q + r) * 0.8660254F,
                                                static_cast<float>(3 * r) * 0.5F};
    for (int corner = 0; corner < 6; ++corner) {
      const int v = corner_ids.at(hex_corner_keys[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)]);
      t.hex_vertices[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)] = v;
      t.vertex_hexes[static_cast<std::size_t>(v)].push_back(hex);
    }
    for (int corner = 0; corner < 6; ++corner) {
      int a = t.hex_vertices[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)];
      int b = t.hex_vertices[static_cast<std::size_t>(hex)][static_cast<std::size_t>((corner + 1) % 6)];
      if (a > b) std::swap(a, b);
      if (!edge_ids.contains({a, b})) {
        edge_ids[{a, b}] = 0;
        edges.emplace_back(a, b);
      }
    }
  }
  if (edges.size() != kNumEdges) throw std::logic_error("edge count");
  std::sort(edges.begin(), edges.end());
  for (std::size_t id = 0; id < edges.size(); ++id) {
    edge_ids[edges[id]] = static_cast<int>(id);
    t.edge_vertices[id] = {edges[id].first, edges[id].second};
    t.vertex_edges[static_cast<std::size_t>(edges[id].first)].push_back(static_cast<int>(id));
    t.vertex_edges[static_cast<std::size_t>(edges[id].second)].push_back(static_cast<int>(id));
    t.vertex_neighbors[static_cast<std::size_t>(edges[id].first)].push_back(edges[id].second);
    t.vertex_neighbors[static_cast<std::size_t>(edges[id].second)].push_back(edges[id].first);
  }
  for (int hex = 0; hex < kNumHexes; ++hex) {
    for (int corner = 0; corner < 6; ++corner) {
      int a = t.hex_vertices[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)];
      int b = t.hex_vertices[static_cast<std::size_t>(hex)][static_cast<std::size_t>((corner + 1) % 6)];
      if (a > b) std::swap(a, b);
      const int e = edge_ids.at({a, b});
      t.hex_edges[static_cast<std::size_t>(hex)][static_cast<std::size_t>(corner)] = e;
      t.edge_hexes[static_cast<std::size_t>(e)].push_back(hex);
    }
  }
  for (int e = 0; e < kNumEdges; ++e) {
    for (const int v : t.edge_vertices[static_cast<std::size_t>(e)]) {
      for (const int other : t.vertex_edges[static_cast<std::size_t>(v)]) {
        if (other != e) t.edge_neighbors[static_cast<std::size_t>(e)].push_back(other);
      }
    }
  }
  for (int a = 0; a < kNumHexes; ++a) {
    for (int b = 0; b < kNumHexes; ++b) {
      if (a == b) continue;
      const auto [qa, ra] = t.hex_coord[static_cast<std::size_t>(a)];
      const auto [qb, rb] = t.hex_coord[static_cast<std::size_t>(b)];
      const int dq = qa - qb, dr = ra - rb;
      if ((std::abs(dq) + std::abs(dr) + std::abs(dq + dr)) == 2) {
        t.hex_neighbors[static_cast<std::size_t>(a)].push_back(b);
      }
    }
  }
  for (int v = 0; v < kNumVertices; ++v) {
    t.vertex_edge_slots[static_cast<std::size_t>(v)] = {-1, -1, -1};
    for (const int e : t.vertex_edges[static_cast<std::size_t>(v)]) {
      const auto& ends = t.edge_vertices[static_cast<std::size_t>(e)];
      const int w = ends[0] == v ? ends[1] : ends[0];
      const auto& a = t.vertex_xy[static_cast<std::size_t>(v)];
      const auto& b = t.vertex_xy[static_cast<std::size_t>(w)];
      double angle = std::atan2(b[1] - a[1], b[0] - a[0]) * 180.0 / 3.14159265358979323846;
      if (angle < 0) angle += 360.0;
      const int bin = static_cast<int>(std::lround((angle - 30.0) / 60.0)) % 6;
      auto& slot = t.vertex_edge_slots[static_cast<std::size_t>(v)][static_cast<std::size_t>(((bin % 3) + 3) % 3)];
      if (slot != -1) throw std::logic_error("edge slot collision");
      slot = e;
    }
  }
  // Harbors on the coastal edges of the printed board (the same positions as
  // Catanatron's BASE map), given as intersection pairs in this topology.
  constexpr int kPortVertices[kNumPorts][2] = {{0, 3},   {1, 5},   {10, 15}, {11, 16}, {26, 32},
                                               {33, 38}, {42, 46}, {47, 51}, {49, 52}};
  for (int port = 0; port < kNumPorts; ++port) {
    const auto it = edge_ids.find({kPortVertices[port][0], kPortVertices[port][1]});
    if (it == edge_ids.end()) throw std::logic_error("harbor is not an edge");
    if (t.edge_hexes[static_cast<std::size_t>(it->second)].size() != 1) throw std::logic_error("harbor is not coastal");
    t.port_edges[static_cast<std::size_t>(port)] = it->second;
  }
  return t;
}

}  // namespace

const Topology& Board() {
  static const Topology topology = Build();
  return topology;
}

}  // namespace catan_ai
