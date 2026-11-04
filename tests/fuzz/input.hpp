// Fuzz input helpers: little-endian fields taken from the front of the input, zero once it runs out.
#pragma once
#include <pageencode/pageencode.hpp>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fuzz {
struct In {
  const uint8_t* p; size_t n;
  uint64_t take(int bytes) { uint64_t v = 0; for (int i = 0; i < bytes && n; i++, p++, n--) v |= uint64_t(*p) << (8 * i); return v; }
  std::vector<uint8_t> bytes(size_t k) { k = k < n ? k : n; std::vector<uint8_t> v(p, p + k); p += k; n -= k; return v; }
};
// a page's buffers on the heap at exactly their size, so AddressSanitizer sees any access past them
inline std::vector<uint8_t> exact(size_t n) { return std::vector<uint8_t>(n); }
}  // namespace fuzz
