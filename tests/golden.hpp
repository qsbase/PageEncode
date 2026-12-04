// The golden cases: synthetic pages grouped by (type, distribution, encoding), each group's encoded bytes (values,
// dictionary, levels; every size and null pattern) folded into one FNV-1a hash. tests/golden.tsv stores the reference
// hashes, including rounded dictionary ID widths.
#ifndef PAGEENCODE_TESTS_GOLDEN_HPP
#define PAGEENCODE_TESTS_GOLDEN_HPP
#include "gen.hpp"

namespace golden {

struct Hash {
  uint64_t h = 1469598103934665603ull;
  void bytes(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < 8; i++) { h ^= uint8_t(uint64_t(n) >> (8 * i)); h *= 1099511628211ull; }   // the length first
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
  }
};

constexpr size_t SIZES[] = {0, 1, 2, 31, 33, 1000, 4097, size_t(1) << 17};
constexpr int NULLS[] = {0, 1, 2, 3};   // gen::page: none, ~10%, all null, required column

// f(type, dist, encoding, page) for every case; pages of a group in a fixed order
template <class F>
void each_case(F&& f) {
  const pageencode::PhysicalType types[] = {pageencode::PhysicalType::Int32, pageencode::PhysicalType::Int64, pageencode::PhysicalType::Double};
  for (auto t : types)
    for (int d = 0; d < gen::NDIST; d++)
      for (int e = 0; e <= int(pageencode::Encoding::Alp); e++) {
        if (!pageencode::applies(pageencode::Encoding(e), t)) continue;
        uint64_t seed = 1000 * uint64_t(t) + 10 * uint64_t(d) + 1;
        for (size_t n : SIZES)
          for (int nulls : NULLS) {
            if (n == (size_t(1) << 17) && nulls == 2) continue;
            f(t, d, pageencode::Encoding(e), gen::page(t, d, n, nulls, false, seed++));
          }
      }
}

inline const char* type_name(pageencode::PhysicalType t) {
  return t == pageencode::PhysicalType::Int32 ? "int32" : t == pageencode::PhysicalType::Int64 ? "int64" : "double";
}
inline const char* encoding_name(pageencode::Encoding e) {
  static const char* names[] = {"PLAIN", "BSS", "DBP", "DICT", "DICT_SORTED", "ALP"};
  return names[int(e)];
}

}  // namespace golden

#endif  // PAGEENCODE_TESTS_GOLDEN_HPP
