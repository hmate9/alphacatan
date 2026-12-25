#pragma once

// Self-play library tools. The generator (az-library) needs LibTorch and lives
// in src/az_library.cpp; the exporter is LibTorch-free.

namespace catan_ai {

// catan_agent library-export --library runs/library: replays every saved game
// into CSV tables (src/library_export.cpp).
int RunLibraryExportCommand(int argc, char** argv);

}  // namespace catan_ai
