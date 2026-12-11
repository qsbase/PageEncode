// Parquet level and ID streams without a length prefix, with reusable scratch for bitmap levels and
// arbitrary-width values. See docs/API.md.
#ifndef PAGEENCODE_LEVELS_HPP
#define PAGEENCODE_LEVELS_HPP
#include "types.hpp"
#include "detail/common.hpp"
#include "detail/codec/bitmap_levels.hpp"
#include "detail/codec/rle_bit_packed.hpp"
#include <vector>

namespace pageencode {

class LevelEncoder {
 public:
  // n levels of 0 or 1 as a bitmap (bit i is level i, least significant bit first; bits past n may hold anything),
  // `zeros` of them 0. Below max_rows levels: the smallest encoding at bit width 1 (the definition-levels encoder, as
  // Encoder writes a page's levels). From max_rows on: the fast greedy encoder (RLE for runs of
  // 24+ levels), as Encoder writes those pages' levels. The bitmap is not read when the levels are all 0 or all 1 (it
  // may then be nullptr). Appends to out.
  void encode_bitmap(const uint8_t* bits, size_t n, size_t zeros, std::vector<uint8_t>& out) {
    if (zeros > n) throw Error("pageencode: more zero levels than levels");
    if (n == 0) return;
    const size_t at = out.size();
    out.resize(at + detail::page_levels::max_bytes(n, zeros));
    out.resize(at + detail::page_levels::encode(bits, n, zeros, out.data() + at, levels_));
  }

  // n values of `width` bits (0 to 32; each value below 2^width), greedy: runs of 8 or more equal values become RLE
  // runs, the rest bit-packed groups of 8, at most 63 groups per literal run, the last group padded with 0s (the rule of
  // the Dictionary encodings' ids). For dictionary ids and for levels above 1. Appends to out.
  void encode_rle_bit_packed(const uint32_t* values, size_t n, int width, std::vector<uint8_t>& out) {
    if (width < 0 || width > 32) throw Error("pageencode: bad bit width");
    uint32_t any = 0;
    for (size_t i = 0; i < n; ++i) any |= values[i];
    if (width < 32 && (uint64_t(any) >> width)) throw Error("pageencode: a value does not fit the bit width");
    buf_.clear();
    detail::codec::rle_bit_packed_encode(values, n, width, buf_);
    out.insert(out.end(), buf_.begin(), buf_.end());
  }

 private:
  detail::levels::Scratch levels_;
  detail::Bytes buf_;
};

class LevelDecoder {
 public:
  static size_t validity_bytes(size_t n) { return detail::levels::bitmap_capacity(n); }

  // One bit per row, LSB first. The output has validity_bytes(n) writable bytes.
  static void decode_bitmap(ByteView stream, size_t n, uint8_t* out) {
    if (!n && !stream.size) return;
    if (!n || !stream.data || !stream.size || !out ||
        !detail::levels::decode_levels(stream.data, stream.size, n, out))
      throw Error("pageencode: malformed bitmap level stream");
  }

  // The width comes from the caller. Writes n levels or IDs without dictionary lookup.
  static void decode_rle_bit_packed(ByteView stream, size_t n, int width, uint32_t* out) {
    if (width < 0 || width > 32) throw Error("pageencode: bad bit width");
    if (!n && !stream.size) return;
    if (!n || !stream.data || !stream.size || !out) throw Error("pageencode: invalid level or ID stream");
    const uint8_t* p = stream.data;
    const uint8_t* end = p + stream.size;
    const auto unpack = detail::codec::unpack_table<uint32_t>()[size_t(width)];
    while (n) {
      const uint64_t header = detail::get_var(p, end);
      const uint64_t count = header >> 1;
      if (count == 0) throw Error("pageencode: empty level or ID run");
      if (header & 1) {
        const size_t groups_left = 1 + (n - 1) / 8;
        if (count > groups_left || (width && count > size_t(end - p) / size_t(width)))
          throw Error("pageencode: invalid bit-packed run");
        const uint8_t* next = p + size_t(count) * size_t(width);
        const size_t take = count == groups_left ? n : size_t(count) * 8;
        size_t i = 0;
        for (; take - i >= 32; i += 32) p = unpack(p, out + i);
        if (i < take) detail::codec::unpack_tail(p, take - i, width, out + i);
        p = next;  // includes the last group's padding
        out += take;
        n -= take;
      } else {
        const size_t bytes = (size_t(width) + 7) / 8;
        if (count > n || size_t(end - p) < bytes) throw Error("pageencode: invalid RLE run");
        const auto value = uint32_t(detail::load_le_low(p, bytes));
        if ((uint64_t(value) >> width) != 0) throw Error("pageencode: RLE value exceeds bit width");
        std::fill_n(out, size_t(count), value);
        p += bytes;
        out += size_t(count);
        n -= size_t(count);
      }
    }
    if (p != end) throw Error("pageencode: trailing level or ID bytes");
  }
};

}  // namespace pageencode

#endif  // PAGEENCODE_LEVELS_HPP
