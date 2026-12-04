// Parquet's RLE/bit-packed writer for arrays of fixed-width unsigned values.
#ifndef PAGEENCODE_DETAIL_CODEC_RLE_BIT_PACKED_HPP
#define PAGEENCODE_DETAIL_CODEC_RLE_BIT_PACKED_HPP
#include "../common.hpp"
#include "bitpack.hpp"

namespace pageencode {
namespace detail {
namespace codec {

// ids [s, t) as literal runs of at most 63 groups of 8, packed 32 at a time straight from idx; the last group of the
// stretch is padded with 0s.
inline void rle_bit_packed_literals(const uint32_t* idx, size_t s, size_t t, int w, Bytes& out) {
    const auto& pack = pack_table<uint32_t>();
    while (s < t) {
        const size_t m = std::min<size_t>(504, t - s), groups = (m + 7) / 8;
        put_var(out, (uint64_t(groups) << 1) | 1);
        const size_t at = out.size();
        out.resize(at + groups * size_t(w));
        uint8_t* p = out.data() + at;
        size_t j = 0;
        for (; j + 32 <= m; j += 32) p = pack[size_t(w)](idx + s + j, p);
        if (j < m) {
            uint32_t tmp[32] = {};
            std::copy(idx + s + j, idx + s + m, tmp);
            uint8_t buf[4 * 32 + 8];
            pack[size_t(w)](tmp, buf);
            std::memcpy(p, buf, (groups * 8 - j) * size_t(w) / 8);
        }
        s += m;
    }
}

// Parquet RLE/bit-packing hybrid for dictionary indices and levels, the usual greedy writer rule: runs
// of 8+ equal values become RLE runs, other values bit-packed groups of 8, at most 63 groups per literal run. The rule, greedy: a run
// first completes the open literal group (the literals since the last RLE run number (start - last) mod 8; flushes at
// the cap keep that), and what is left becomes an RLE run when it is 8 or longer. So only runs of 8+ matter, and each
// holds a whole aligned block of 4 equal ids: one pass over the blocks of 4 finds them (as the definition-levels
// encoder finds its candidate runs), and the stretches between are packed in bulk. tests/levels.cpp checks the
// output against a per-value reference.
inline void rle_bit_packed_encode(const uint32_t* idx, size_t n, int w, Bytes& out) {
    const size_t value_bytes = (size_t(w) + 7) / 8;
    size_t last = 0, k = 0;   // last: the end of the last RLE run (literals since then start there)
    while (k + 4 <= n) {
        if (idx[k] != idx[k + 1] || idx[k] != idx[k + 2] || idx[k] != idx[k + 3]) { k += 4; continue; }
        const uint32_t v = idx[k];
        size_t a = k, e = k + 4;   // the whole run [a, e)
        while (a > last && idx[a - 1] == v) --a;
        for (; e + 8 <= n; e += 8) {   // long runs 8 ids at a time (a fixed-length compare that vectorizes)
            uint32_t diff = 0;
            for (size_t j = 0; j < 8; ++j) diff |= idx[e + j] ^ v;
            if (diff) break;
        }
        while (e < n && idx[e] == v) ++e;
        const size_t len = e - a, open = (a - last) % 8, take = open ? std::min(len, 8 - open) : 0;
        if (len - take >= 8) {
            rle_bit_packed_literals(idx, last, a + take, w, out);
            put_var(out, uint64_t(len - take) << 1);
            for (size_t b = 0; b < value_bytes; ++b) out.push_back(uint8_t(v >> (8 * b)));
            last = e;
        }
        k = (e + 3) & ~size_t(3);
    }
    rle_bit_packed_literals(idx, last, n, w, out);
}

}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_RLE_BIT_PACKED_HPP
