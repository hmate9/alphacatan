#pragma once

// The board and the players as text, for playing in the terminal.

#include <string>

#include "catan/game.hpp"

namespace catan_ai {

// The island as a map: intersections by number, S1 / C1 = player 1's settlement
// / city, a road as its owner's number three times, hexes with their resource,
// number and id. Below it the harbors and what `viewer` knows of every player.
// `color` adds ANSI colors.
std::string BoardText(const GameState& state, int viewer, bool color);

// One line on `player`, as `viewer` knows them: the exact hand when it is the
// viewer's own, else the cards it can be sure of and how many it cannot place.
std::string PlayerText(const GameState& state, int player, int viewer, bool color);

// An action by name; a road also names the two intersections it joins.
std::string ActionText(const GameState& state, int action);

}  // namespace catan_ai
