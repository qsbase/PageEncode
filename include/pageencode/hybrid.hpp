// HybridEncoder: Parquet's RLE/bit-packed hybrid for a writer's other streams (level streams of non-numeric and list
// columns, dictionary ids it writes itself), without a length prefix. See docs/API.md.
#pragma once
#include "types.hpp"
#include "detail/levels.hpp"
#include "detail/codec/dict.hpp"
#include <vector>

namespace pageencode {

class HybridEncoder {
 public:
  // n levels of 0 or 1 as a bitmap (bit i is level i, least significant bit first; bits past n may hold anything),
  // `zeros` of them 0. Below max_rows levels: the smallest encoding at bit width 1 (the definition-levels encoder, as
  // Encoder writes a page's levels). From max_rows on: encode's greedy rule. The bitmap is not read when the levels are
  // all 0 or all 1 (it may then be nullptr). Appends to out.
  void encode_bits(const uint8_t* bits, size_t n, size_t zeros, std::vector<uint8_t>& out) {
    if (zeros > n) throw Error("pageencode: more zero levels than levels");
    if (n == 0) return;
    if (n < max_rows || zeros == 0 || zeros == n) {
      const size_t at = out.size();
      out.resize(at + detail::levels::max_bytes(n));
      const size_t k = detail::levels::encode_levels(bits, n, zeros, out.data() + at, levels_);
      out.resize(at + k);
      return;
    }
    wide_.resize(n);
    for (size_t i = 0; i < n; ++i) wide_[i] = uint32_t(bits[i >> 3] >> (i & 7) & 1);
    encode(wide_.data(), n, 1, out);
  }

  // n values of `width` bits (0 to 32; each value below 2^width), greedy: runs of 8 or more equal values become RLE
  // runs, the rest bit-packed groups of 8, at most 63 groups per literal run, the last group padded with 0s (the rule of
  // the Dictionary encodings' ids). For dictionary ids and for levels above 1. Appends to out.
  void encode(const uint32_t* values, size_t n, int width, std::vector<uint8_t>& out) {
    if (width < 0 || width > 32) throw Error("pageencode: bad bit width");
    uint32_t any = 0;
    for (size_t i = 0; i < n; ++i) any |= values[i];
    if (width < 32 && (uint64_t(any) >> width)) throw Error("pageencode: a value does not fit the bit width");
    buf_.clear();
    detail::codec::hybrid_encode(values, n, width, buf_);
    out.insert(out.end(), buf_.begin(), buf_.end());
  }

 private:
  detail::levels::Scratch levels_;
  detail::Bytes buf_;
  std::vector<uint32_t> wide_;   // levels from max_rows on, one per value
};

}  // namespace pageencode
