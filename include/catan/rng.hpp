#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace catan_ai {

__extension__ typedef unsigned __int128 Uint128;

inline std::uint64_t MixSeed(std::uint64_t value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

// Small, fast, copyable generator (splitmix64 stream). Copies of a game state
// carry their own generator, so search worlds never share mutable state.
class FastRng {
 public:
  explicit FastRng(std::uint64_t seed = 1) : state_(seed) {}
  std::uint64_t NextU64() {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  // Uniform in [0, upper).
  std::size_t USize(std::size_t upper) {
    return static_cast<std::size_t>((static_cast<Uint128>(NextU64()) * upper) >> 64U);
  }
  int Int(int upper) { return static_cast<int>(USize(static_cast<std::size_t>(upper))); }
  double Uniform01() { return static_cast<double>(NextU64() >> 11U) * (1.0 / 9007199254740992.0);}
  // (0, 1) exclusive, for Gumbel noise.
  double UniformOpen() {
    return (static_cast<double>(NextU64() >> 11U) + 0.5) * (1.0 / 9007199254740992.0);
  }
  template <class Container>
  void Shuffle(Container& values) {
    for (std::size_t index = values.size(); index > 1; --index) {
      std::swap(values[index - 1], values[USize(index)]);
    }
  }
  template <class T>
  void Shuffle(T* values, std::size_t count) {
    for (std::size_t index = count; index > 1; --index) {
      std::swap(values[index - 1], values[USize(index)]);
    }
  }

 private:
  std::uint64_t state_;
};

}  // namespace catan_ai
