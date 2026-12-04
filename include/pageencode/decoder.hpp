// Decoder: an encoded page's values and validity back, from untrusted input. See docs/API.md.
#ifndef PAGEENCODE_DECODER_HPP
#define PAGEENCODE_DECODER_HPP
#include "types.hpp"
#include "detail/common.hpp"
#include "detail/codec/alp.hpp"
#include "detail/codec/bss.hpp"
#include "detail/codec/dbp.hpp"
#include "detail/codec/dict.hpp"
#include "detail/codec/bitmap_levels.hpp"
#include "detail/rvector.hpp"
#include <cstring>
#include <vector>

namespace pageencode {

class Decoder {
 public:
  // values: n_rows - n_nulls values of page.type, any alignment. validity: validity_bytes(n_rows) writable, or nullptr
  // when page.levels is empty (no nulls); then a non-null one is set to all rows non-null.
  void decode(const EncodedPage& page, void* values, uint8_t* validity) {
    using detail::fail;
    check_header(page);
    // levels first: they fix the value count
    if (page.levels.size) {
      if (!validity) fail("no validity buffer for the levels");
      if (!detail::levels::decode_levels(page.levels.data, page.levels.size, page.n_rows, validity)) fail("malformed definition levels");
      if (detail::levels::count_nulls(validity, page.n_rows) != page.n_nulls) fail("the levels do not match n_nulls");
    } else {
      if (page.n_nulls) fail("nulls without definition levels");
      if (validity) {
        const size_t nb = (page.n_rows + 7) / 8;
        std::memset(validity, 0xFF, nb);
        if (page.n_rows & 7) validity[nb - 1] = uint8_t((1u << (page.n_rows & 7)) - 1);
        std::memset(validity + nb, 0, validity_bytes(page.n_rows) - nb);
      }
    }
    const size_t n = page.n_rows - page.n_nulls, w = value_width(page.type), bytes = n * w;
    if (n && !values) fail("no values buffer");
    // the codecs store typed values: through an aligned buffer when the caller's is not
    const bool direct = reinterpret_cast<uintptr_t>(values) % w == 0;
    if (!direct) buf_.resize((bytes + 7) / 8);
    uint8_t* out = direct ? static_cast<uint8_t*>(values) : reinterpret_cast<uint8_t*>(buf_.data());
    const uint8_t* in = page.values.data;
    const size_t size = page.values.size;
    switch (page.encoding) {
      case Encoding::Plain:
        if (size != bytes) fail("PLAIN size does not match the page");
#if PAGEENCODE_BIG_ENDIAN
        detail::reverse_each_value(out, in, n, w);
#else
        if (bytes) std::memcpy(out, in, bytes);
#endif
        break;
      case Encoding::ByteStreamSplit: detail::codec::bss_decode(in, size, n, w, out); break;
      case Encoding::DeltaBinaryPacked:
        if (!size) fail("empty DBP section");
        if (w == 4) detail::codec::dbp_decode<int32_t>(in, size, n, reinterpret_cast<int32_t*>(out));
        else detail::codec::dbp_decode<int64_t>(in, size, n, reinterpret_cast<int64_t*>(out));
        break;
      case Encoding::Dictionary: case Encoding::DictionarySorted:
        if (w == 4) detail::codec::dict_decode<uint32_t>(in, size, page.dictionary.data, page.dictionary.size, n, reinterpret_cast<uint32_t*>(out));
        else detail::codec::dict_decode<uint64_t>(in, size, page.dictionary.data, page.dictionary.size, n, reinterpret_cast<uint64_t*>(out));
        break;
      case Encoding::Alp: detail::codec::alp_decode(in, size, n, reinterpret_cast<double*>(out)); break;
      case Encoding::Model: fail("bad type or encoding");
    }
    if (!direct && bytes) std::memcpy(values, out, bytes);
  }

  // Bytes decode() may write to validity: ceil(n_rows / 8) + 16.
  static size_t validity_bytes(size_t n_rows) { return detail::levels::bitmap_capacity(n_rows); }

  // An R vector (docs/API.md, "R vectors"): out receives n_rows values as R stores them, any alignment: each row's
  // value, R's NA at a null row (NA_real_, 0x7FF00000000007A2, for Real). A non-null value that R would read as NA
  // throws (INT32_MIN, INT64_MIN, or a Real whose bits are R_IsNA). The sections must not overlap out, with one
  // exception: a PLAIN page without nulls may have its values at out itself (decompressed straight into the vector),
  // and is then only checked.
  void decode(const EncodedPage& page, RType type, void* out) {
    using detail::fail;
    if (int(type) > int(RType::Integer64)) fail("bad R type");
    check_header(page);
    if (physical_type(type) != page.type) fail("the R type does not match the page");
    const size_t n = page.n_rows, w = value_width(page.type), present = n - page.n_nulls;
    if (n && !out) fail("no output buffer");
    const uintptr_t o0 = reinterpret_cast<uintptr_t>(out), o1 = o0 + n * w;
    auto overlaps = [&](ByteView v) {
      const uintptr_t a = reinterpret_cast<uintptr_t>(v.data);
      return v.size && n && a < o1 && o0 < a + v.size;
    };
    const bool in_place = page.encoding == Encoding::Plain && !page.n_nulls && n && page.values.data == out;
    if ((!in_place && overlaps(page.values)) || overlaps(page.dictionary) || overlaps(page.levels)) fail("a section overlaps the output");
    const int k = type == RType::Integer ? 0 : type == RType::Integer64 ? 1 : 2;
    if (!page.n_nulls) {
      if (in_place) {   // decode()'s checks (the header's above), then nothing to move (native order on a big-endian host)
        if (page.values.size != n * w) fail("PLAIN size does not match the page");
        if (page.levels.size) {
          rbits_.resize(validity_bytes(n));
          if (!detail::levels::decode_levels(page.levels.data, page.levels.size, n, rbits_.data())) fail("malformed definition levels");
          if (detail::levels::count_nulls(rbits_.data(), n) != 0) fail("the levels do not match n_nulls");
        }
#if PAGEENCODE_BIG_ENDIAN
        uint8_t* b = static_cast<uint8_t*>(out);
        for (size_t i = 0; i < n; ++i) std::reverse(b + i * w, b + (i + 1) * w);
#endif
      } else {
        if (page.levels.size) rbits_.resize(validity_bytes(n));
        decode(page, out, page.levels.size ? rbits_.data() : nullptr);
      }
      if (count_na(k, out, n)) fail("a value is R's NA");
      return;
    }
    rbits_.resize(validity_bytes(n));
    rvals_.resize(present + 1);
    decode(page, rvals_.data(), rbits_.data());   // checks the levels against n_nulls
    if (count_na(k, rvals_.data(), present)) fail("a value is R's NA");
    // rows are stored typed: through an aligned buffer when out is not (R's vectors always are)
    const bool direct = o0 % w == 0;
    if (!direct) buf_.resize(n);
    void* dst = direct ? out : static_cast<void*>(buf_.data());
    const size_t used = k == 0 ? detail::rvec::expand<0>(rbits_.data(), n, rvals_.data(), present, dst)
                      : k == 1 ? detail::rvec::expand<1>(rbits_.data(), n, rvals_.data(), present, dst)
                      : detail::rvec::expand<2>(rbits_.data(), n, rvals_.data(), present, dst);
    if (used != present) fail("the levels do not match the values");
    if (!direct) std::memcpy(out, dst, n * w);
  }

 private:
  // The header and the sections' pointers, before anything is read.
  static void check_header(const EncodedPage& page) {
    using detail::fail;
    if (int(page.type) > int(PhysicalType::Double) || int(page.encoding) > int(Encoding::Alp)) fail("bad type or encoding");
    if (!applies(page.encoding, page.type)) fail("the encoding does not apply to the type");
    if (page.n_rows >= max_page_rows) fail("too many rows");
    if (page.n_nulls > page.n_rows) fail("more nulls than rows");
    const bool dict = page.encoding == Encoding::Dictionary || page.encoding == Encoding::DictionarySorted;
    if (!dict && page.dictionary.size) fail("a dictionary for an encoding without one");
    if ((!page.values.data && page.values.size) || (!page.dictionary.data && page.dictionary.size) ||
        (!page.levels.data && page.levels.size))
      fail("null section");
  }
  static size_t count_na(int k, const void* v, size_t n) {
    return k == 0 ? detail::rvec::count_na<0>(v, n) : k == 1 ? detail::rvec::count_na<1>(v, n) : detail::rvec::count_na<2>(v, n);
  }
  std::vector<uint64_t> buf_;
  std::vector<uint8_t> rbits_;    // R decode: the validity
  std::vector<uint64_t> rvals_;   // R decode: the non-null values
};

}  // namespace pageencode

#endif  // PAGEENCODE_DECODER_HPP
