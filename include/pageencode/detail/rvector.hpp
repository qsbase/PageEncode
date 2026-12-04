// R vectors (RPage, Decoder::decode with an RType): R's NA values found, packed out and written back in bulk. See
// docs/API.md, "R vectors".
//   Integer    int32, NA = INT32_MIN (NA_integer_)
//   Integer64  int64 (bit64::integer64), NA = INT64_MIN
//   Real       double, NA = R_IsNA: a NaN whose low 32 bits are 1954 (any sign, quiet or signalling); a NaN that is not
//              NA is a value. Written back as R's NA_real_, 0x7FF00000000007A2.
// Values are moved as unsigned integers of their width, so a double's bits are never touched by floating point.
#ifndef PAGEENCODE_DETAIL_RVECTOR_HPP
#define PAGEENCODE_DETAIL_RVECTOR_HPP
#include "common.hpp"
#include <cstdint>
#include <cstring>

namespace pageencode {
namespace detail {
namespace rvec {

constexpr uint32_t na_integer = 0x80000000u;              // INT32_MIN
constexpr uint64_t na_integer64 = 0x8000000000000000ull;  // INT64_MIN
constexpr uint64_t na_real = 0x7ff00000000007a2ull;       // NA_real_
constexpr uint64_t exp_mask = 0x7ff0000000000000ull, frac_mask = 0x000fffffffffffffull;

// R_IsNA on a double's bits.
// Bitwise &, not &&: no branches, so the packing loop below stays branch-free.
PAGEENCODE_INLINE bool real_na(uint64_t b) { return ((b & exp_mask) == exp_mask) & ((b & frac_mask) != 0) & (uint32_t(b) == 1954u); }

// kind: 0 Integer (u32), 1 Integer64 (u64), 2 Real (u64)
#ifdef PAGEENCODE_SHUFFLE
#define PAGEENCODE_RVEC_LANES32 1
#else
#define PAGEENCODE_RVEC_LANES32 0
#endif

template <int K> struct Kind;
template <> struct Kind<0> { using U = uint32_t; static constexpr U na = na_integer; static bool is_na(U v) { return v == na_integer; } };
template <> struct Kind<1> { using U = uint64_t; static constexpr U na = na_integer64; static bool is_na(U v) { return v == na_integer64; } };
template <> struct Kind<2> { using U = uint64_t; static constexpr U na = na_real; static bool is_na(U v) { return real_na(v); } };

// The number of NA values among n, two 16-byte vectors at a time (vector extensions: GCC at -O2 does not vectorize the
// scalar loops, and not the Real test at all). Real: NaN exponent and low word 1954 (a nonzero fraction follows from
// the low word), the same as real_na. Any alignment.
template <int K>
inline size_t count_na(const void* data, size_t n) {
  using U = typename Kind<K>::U;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t i = 0, c = 0;
  if constexpr (sizeof(U) == 4) {
    typedef int32_t V __attribute__((vector_size(16)));
    const V s = V{} + int32_t(na_integer);
    V a = {}, b = {};
    for (; i + 8 <= n; i += 8) {
      V u, v;
      std::memcpy(&u, p + 4 * i, 16); std::memcpy(&v, p + 4 * i + 16, 16);
      a += (u == s); b += (v == s);   // a true lane is -1
    }
    a += b;
    c = size_t(-(int64_t(a[0]) + a[1] + a[2] + a[3]));
  } else if (K == 2 && PAGEENCODE_RVEC_LANES32) {
#if PAGEENCODE_RVEC_LANES32
    // 32-bit lanes (SSE2 has no 64-bit compare): a double's low word must be 1954 and its high word hold the NaN
    // exponent; each element's two tests meet in its low-word lane, and the other lane is masked out.
    typedef uint32_t W __attribute__((vector_size(16)));
    typedef int32_t M __attribute__((vector_size(16)));
#if PAGEENCODE_BIG_ENDIAN
    const M keep = {0, -1, 0, -1};   // the low word is the second of the pair
#else
    const M keep = {-1, 0, -1, 0};
#endif
    const W id = W{} + 1954u, e = W{} + 0x7ff00000u;
    M a = {}, b = {};
    for (; i + 4 <= n; i += 4) {
      W u, v;
      std::memcpy(&u, p + 8 * i, 16); std::memcpy(&v, p + 8 * i + 16, 16);
      const M hu = ((u & e) == e), hv = ((v & e) == e);
      a += (u == id) & PAGEENCODE_SHUFFLE(hu, hu, 1, 0, 3, 2) & keep;
      b += (v == id) & PAGEENCODE_SHUFFLE(hv, hv, 1, 0, 3, 2) & keep;
    }
    a += b;
    c = size_t(-(int64_t(a[0]) + a[1] + a[2] + a[3]));
#endif
  } else {
    typedef uint64_t V __attribute__((vector_size(16)));
    typedef int64_t M __attribute__((vector_size(16)));
    M a = {}, b = {};
    for (; i + 4 <= n; i += 4) {
      V u, v;
      std::memcpy(&u, p + 8 * i, 16); std::memcpy(&v, p + 8 * i + 16, 16);
      if constexpr (K == 1) {
        const V s = V{} + na_integer64;
        a += (u == s); b += (v == s);
      } else {
        const V e = V{} + exp_mask, lo = V{} + uint64_t(0xffffffffu), id = V{} + uint64_t(1954);
        a += ((u & e) == e) & ((u & lo) == id);
        b += ((v & e) == e) & ((v & lo) == id);
      }
    }
    a += b;
    c = size_t(-(a[0] + a[1]));
  }
  for (; i < n; ++i) { U v; std::memcpy(&v, p + sizeof(U) * i, sizeof(U)); c += Kind<K>::is_na(v); }
  return c;
}

// Rows with an NA: the validity bitmap (bit i set when row i is not NA, LSB first; bitmap_capacity(n) bytes, the
// padding zeroed) and the non-NA values packed into out (n values of room). Blocks of 64 rows: one without an NA is
// a copy (most of them, unless NAs are dense), the others a branch-free step per row. Returns the values packed.
template <int K>
inline size_t pack(const void* data, size_t n, uint8_t* bm, void* out) {
  using U = typename Kind<K>::U;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  U* o = static_cast<U*>(out);
  size_t k = 0, i = 0;
  auto rows = [&](size_t at, size_t m) {   // rows [at, at + m), at a multiple of 8
    for (size_t j0 = 0; j0 < m; j0 += 8) {
      unsigned byte = 0;
      for (size_t j = j0; j < j0 + 8 && j < m; ++j) {
        U v; std::memcpy(&v, p + sizeof(U) * (at + j), sizeof(U));
        const unsigned keep = !Kind<K>::is_na(v);
        byte |= keep << (j - j0); o[k] = v; k += keep;   // k <= at + j: always inside out
      }
      bm[(at + j0) >> 3] = uint8_t(byte);
    }
  };
  for (; i + 64 <= n; i += 64) {
    if (count_na<K>(p + sizeof(U) * i, 64) == 0) {
      std::memcpy(o + k, p + sizeof(U) * i, 64 * sizeof(U)); k += 64;
      std::memset(bm + i / 8, 0xFF, 8);
    } else {
      rows(i, 64);
    }
  }
  if (i < n) rows(i, n - i);
  std::memset(bm + (n + 7) / 8, 0, 16);
  return k;
}

// Back to rows: row i gets the next packed value when bit i of the bitmap is set, else NA. vals holds `present` values
// and one more of room (the branch-free step reads, and does not use, the one past the last). Whole words of 64 rows:
// all set is a copy, none set a fill. The bitmap was checked by the caller (exactly `present` rows set); the bounds are
// checked here again all the same, and more set rows than values returns present + 1 (the caller fails).
template <int K>
inline size_t expand(const uint8_t* bm, size_t n, const void* vals, size_t present, void* out) {
  using U = typename Kind<K>::U;
  const U* v = static_cast<const U*>(vals);
  U* o = static_cast<U*>(out);
  size_t k = 0, i = 0;
  auto careful = [&](uint64_t w, size_t at, size_t rows) {   // one value at a time, checked (the last values only)
    for (size_t j = 0; j < rows; ++j) {
      if (w >> j & 1u) { if (k >= present) return false; o[at + j] = v[k++]; }
      else o[at + j] = Kind<K>::na;
    }
    return true;
  };
  for (; i + 64 <= n; i += 64) {
    const uint64_t w = load_le<uint64_t>(bm + i / 8);
    if (w == 0) {
      for (int j = 0; j < 64; ++j) o[i + size_t(j)] = Kind<K>::na;
    } else if (present - k < 64) {
      if (!careful(w, i, 64)) return present + 1;
    } else if (w == ~uint64_t(0)) {
      std::memcpy(o + i, v + k, 64 * sizeof(U)); k += 64;
    } else {
      for (int j = 0; j < 64; ++j) { const unsigned s = unsigned(w >> j) & 1u; o[i + size_t(j)] = s ? v[k] : Kind<K>::na; k += s; }
    }
  }
  if (i < n) {
    const size_t r = n - i;
    const uint64_t w = load_le_low(bm + i / 8, (r + 7) / 8) & (~uint64_t(0) >> (64 - r));
    if (!careful(w, i, r)) return present + 1;
  }
  return k;
}

}  // namespace rvec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_RVECTOR_HPP
