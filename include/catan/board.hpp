#pragma once

// Fixed topology of the standard 19-hex island: hexes, intersections
// (vertices), paths (edges), coastal port slots, and the relations between
// them. Every game shares this topology; only terrain, numbers and port types
// differ, so a network can learn the geometry once.

#include <array>
#include <cstdint>
#include <vector>

namespace catan_ai {

inline constexpr int kNumHexes = 19;
inline constexpr int kNumVertices = 54;
inline constexpr int kNumEdges = 72;
inline constexpr int kNumPorts = 9;

struct Topology {
  // Axial coordinates of every hex.
  std::array<std::array<int, 2>, kNumHexes> hex_coord{};
  // Corners of each hex (clockwise), and the hex's six edges.
  std::array<std::array<int, 6>, kNumHexes> hex_vertices{};
  std::array<std::array<int, 6>, kNumHexes> hex_edges{};
  std::array<std::vector<int>, kNumHexes> hex_neighbors;
  // Up to three hexes touching a vertex.
  std::array<std::vector<int>, kNumVertices> vertex_hexes;
  std::array<std::vector<int>, kNumVertices> vertex_neighbors;  // adjacent vertices
  std::array<std::vector<int>, kNumVertices> vertex_edges;      // incident edges
  // Incident edges by axis (60-degree direction bin mod 3), -1 on the coast.
  // Opposite directions share a slot, so every intersection type uses the same
  // three slots for the same three axes.
  std::array<std::array<int, 3>, kNumVertices> vertex_edge_slots{};
  std::array<std::array<int, 2>, kNumEdges> edge_vertices{};
  std::array<std::vector<int>, kNumEdges> edge_neighbors;  // edges sharing a vertex
  std::array<std::vector<int>, kNumEdges> edge_hexes;
  // Each port sits on one coastal edge; both endpoints get the port.
  std::array<int, kNumPorts> port_edges{};
  // Drawing positions (vertex/hex centers in unit-hex coordinates).
  std::array<std::array<float, 2>, kNumHexes> hex_xy{};
  std::array<std::array<float, 2>, kNumVertices> vertex_xy{};
};

const Topology& Board();

}  // namespace catan_ai
