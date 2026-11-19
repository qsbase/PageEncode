// Decoder: an encoded page's values and validity back, from untrusted input. See docs/API.md.
#pragma once
#include "types.hpp"
#include "detail/codec/alp.hpp"
#include "detail/codec/bss.hpp"
#include "detail/codec/dbp.hpp"
#include "detail/codec/dict.hpp"
#include "detail/levels.hpp"
#include <vector>

namespace pageencode {

class Decoder {
 public:
  // values: n_rows - n_nulls values of page.type, any alignment. validity: validity_bytes(n_rows) writable, or nullptr
  // when page.levels is empty (no nulls); then a non-null one is set to all rows non-null.
  void decode(const EncodedPage& page, void* values, uint8_t* validity) {
    using detail::fail;
    if (int(page.type) > int(PhysicalType::Double) || int(page.encoding) > int(Encoding::Alp)) fail("bad type or encoding");
    if (!applies(page.encoding, page.type)) fail("the encoding does not apply to the type");
    if (page.n_rows >= max_rows) fail("too many rows");
    if (page.n_nulls > page.n_rows) fail("more nulls than rows");
    const bool dict = page.encoding == Encoding::Dictionary || page.encoding == Encoding::DictionarySorted;
    if (!dict && page.dictionary.size) fail("a dictionary for an encoding without one");
    if ((!page.values.data && page.values.size) || (!page.dictionary.data && page.dictionary.size) ||
        (!page.levels.data && page.levels.size))
      fail("null section");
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
    }
    if (!direct && bytes) std::memcpy(values, out, bytes);
  }

  // Bytes decode() may write to validity: ceil(n_rows / 8) + 16.
  static size_t validity_bytes(size_t n_rows) { return detail::levels::bitmap_capacity(n_rows); }

 private:
  std::vector<uint64_t> buf_;
};

}  // namespace pageencode
