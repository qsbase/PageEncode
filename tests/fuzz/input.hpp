// Fuzz input helpers: little-endian fields taken from the front of the input, zero once it runs out.
#ifndef PAGEENCODE_TESTS_FUZZ_INPUT_HPP
#define PAGEENCODE_TESTS_FUZZ_INPUT_HPP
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
// Fixtures of different physical types can be interleaved in PAGEENCODE_FUZZ_MODELS.
inline const pageencode::Model* model_for(const std::vector<pageencode::Model>& models,
                                          pageencode::PhysicalType type, unsigned index) {
  size_t count = 0;
  for (const auto& model : models) if (model.type() == type) ++count;
  if (!count) return nullptr;
  index %= count;
  for (const auto& model : models) if (model.type() == type && index-- == 0) return &model;
  return nullptr;
}
}  // namespace fuzz

#endif  // PAGEENCODE_TESTS_FUZZ_INPUT_HPP
