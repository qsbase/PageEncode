// Synthetic test pages: value distributions, sizes, null patterns. Deterministic (seeded).
#ifndef PAGEENCODE_TESTS_GEN_HPP
#define PAGEENCODE_TESTS_GEN_HPP
#include <pageencode/pageencode.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace gen {

using pageencode::PhysicalType;

// A page's buffers: values (packed non-null ones, stored one byte past an 8-byte boundary when misaligned) and the
// validity bitmap.
struct TestPage {
  PhysicalType type;
  std::vector<uint8_t> store, validity;
  size_t n_rows = 0, n_nulls = 0, offset = 0;
  bool nullable = true;
  const uint8_t* values() const { return store.data() + offset; }
  pageencode::Page page() const {
    pageencode::Page p;
    p.type = type; p.values = values(); p.n_rows = n_rows; p.n_nulls = n_nulls; p.nullable = nullable;
    p.validity = validity.empty() ? nullptr : validity.data();
    return p;
  }
};

constexpr int NDIST = 9;
inline const char* dist_name(int d) {
  static const char* names[NDIST] = {"constant", "small", "wide", "sorted", "few distinct", "decimals", "any bits", "runs", "specials"};
  return names[d];
}

// n non-null values of distribution d as raw little-endian bytes.
inline std::vector<uint8_t> values(PhysicalType t, int d, size_t n, std::mt19937_64& rng) {
  const size_t w = pageencode::value_width(t);
  std::vector<uint8_t> out(n * w);
  int64_t acc = int64_t(rng() % 1000000);
  std::vector<uint64_t> pool(16);
  for (auto& x : pool) x = rng();
  for (size_t i = 0; i < n; i++) {
    uint64_t bits = 0;
    if (t == PhysicalType::Double) {
      double v = 0;
      switch (d) {
        case 0: v = 3.25; break;
        case 1: v = double(rng() % 100); break;
        case 2: { const int e = int(rng() % 200) - 100; v = std::ldexp(double(rng() >> 11), e); break; }   // sequenced: argument order is unspecified
        case 3: acc += int64_t(rng() % 1000); v = double(acc) / 100.0; break;
        case 4: v = double(pool[rng() % 16] % 1000) / 10.0; break;
        case 5: v = double(int64_t(rng() % 2000000) - 1000000) / 1000.0; break;
        case 6: { bits = rng(); std::memcpy(&v, &bits, 8); break; }
        case 7: v = double((i / 50) % 7) * 0.1; break;
        default: {
          const double sp[] = {0.0, -0.0, std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN(), 1e300, -1e-300, 5e-324, 1.0 / 3};
          v = sp[rng() % 9];
        }
      }
      std::memcpy(&bits, &v, 8);
    } else {
      int64_t v = 0;
      switch (d) {
        case 0: v = 42; break;
        case 1: v = int64_t(rng() % 200) - 100; break;
        case 2: v = int64_t(rng()); break;
        case 3: acc += int64_t(rng() % 1000); v = acc; break;
        case 4: v = int64_t(pool[rng() % 16]); break;
        case 5: v = (int64_t(rng() % 20000) - 10000) * 1000; break;
        case 6: v = int64_t(rng()); break;
        case 7: v = int64_t((i / 50) % 7); break;
        default: {
          const int64_t sp[] = {0, -1, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
                                std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
          v = sp[rng() % 6];
        }
      }
      bits = uint64_t(v);
    }
    // native values, as Page::values holds them: an int32 keeps the low 4 bytes of bits
    if (w == 4) { const uint32_t x = uint32_t(bits); std::memcpy(out.data() + i * w, &x, 4); }
    else std::memcpy(out.data() + i * w, &bits, 8);
  }
  return out;
}

// nulls: 0 none (no bitmap), 1 ~10% random, 2 all null, 3 a required column, 4 none but a bitmap given
inline TestPage page(PhysicalType t, int d, size_t n_rows, int nulls, bool misaligned, uint64_t seed) {
  std::mt19937_64 rng(seed);
  TestPage p; p.type = t; p.n_rows = n_rows; p.nullable = nulls != 3;
  std::vector<bool> valid(n_rows, true);
  if (nulls == 1) for (size_t i = 0; i < n_rows; i++) valid[i] = rng() % 10 != 0;
  if (nulls == 2) valid.assign(n_rows, false);
  if (nulls == 1 || nulls == 2 || nulls == 4) {
    p.validity.assign((n_rows + 7) / 8, 0);
    for (size_t i = 0; i < n_rows; i++) if (valid[i]) p.validity[i / 8] |= uint8_t(1u << (i % 8)); else p.n_nulls++;
  }
  const auto v = values(t, d, n_rows - p.n_nulls, rng);
  p.offset = misaligned ? 1 : 0;
  p.store.assign(v.size() + 8, 0);
  // the store's data is 8-byte aligned (operator new), so offset 1 misaligns every type
  if (!v.empty()) std::memcpy(p.store.data() + p.offset, v.data(), v.size());
  return p;
}

}  // namespace gen

#endif  // PAGEENCODE_TESTS_GEN_HPP
