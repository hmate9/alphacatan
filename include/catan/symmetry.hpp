#pragma once

// The 12 rotations and reflections of the island (the dihedral group of the
// hexagon). The rules do not depend on orientation, so a position and its image
// have the same value and the same policy up to renaming the board actions.
// Port positions are the exception: the nine printed harbor slots do not map
// onto themselves, so an image can carry ports where no real board has them.
// The network sees ports as features of intersections and learns the images
// when it is trained on them (--symmetry).

#include <array>
#include <cstdint>

#include "catan/board.hpp"
#include "catan/game.hpp"

namespace catan_ai {

inline constexpr int kNumSymmetries = 12;

struct BoardSymmetry {
  std::array<int, kNumHexes> hex{};        // image of each hex
  std::array<int, kNumVertices> vertex{};  // image of each intersection
  std::array<int, kNumEdges> edge{};       // image of each path
  // An intersection's three path slots are axes; the image of slot s at any
  // intersection is slot[s] at its image.
  std::array<int, 3> slot{};
};

// [0] is the identity.
const std::array<BoardSymmetry, kNumSymmetries>& BoardSymmetries();

// The action that does in the image what `action` does in the original.
int SymmetryAction(int symmetry, int action);

// The observation of the image position (GameState::EncodeObservation layout).
void SymmetryObservation(int symmetry, const float* in, float* out);
void SymmetryObservation(int symmetry, const std::uint16_t* in, std::uint16_t* out);

}  // namespace catan_ai
