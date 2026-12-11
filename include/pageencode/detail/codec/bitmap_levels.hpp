// Definition levels of a flat nullable column (max level 1) as DataPageV2 stores them: Parquet's RLE/bit-packed
// hybrid at bit width 1, no length prefix. The input is a validity bitmap in Arrow's layout (bit i = 1 when row i is
// non-null, least significant bit first, byte-aligned at the page's first row) of n rows, n < 2^20. Runs:
//   RLE of L equal rows       varint(L << 1), then 1 value byte          hdr(2L) + 1 bytes
//   bit-packed of g groups    varint(g << 1 | 1), then g bytes (8g rows)  hdr(2g + 1) + g bytes
// Only the last run may cover rows past n (a bit-packed run padded with 0s).
//   encode_levels  the smallest encoding, with a fast path
//                  for pages without nulls or all null: one RLE run.
//   decode_levels  the bitmap back, a word at a time.
// Little-endian; padding bits past row n in the bitmap's last byte may hold anything.
#ifndef PAGEENCODE_DETAIL_CODEC_BITMAP_LEVELS_HPP
#define PAGEENCODE_DETAIL_CODEC_BITMAP_LEVELS_HPP
#include "../../types.hpp"
#include "../common.hpp"
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pageencode {
namespace detail {
namespace levels {

inline int hdr(uint64_t x) { int k = 1; while (x >= 128) { x >>= 7; ++k; } return k; }
inline uint8_t* put_vlq(uint8_t* p, uint64_t x) { while (x >= 128) { *p++ = uint8_t(x | 128); x >>= 7; } *p++ = uint8_t(x); return p; }
inline int get_bit(const uint8_t* bm, size_t i) { return bm[i >> 3] >> (i & 7) & 1; }
// bytes encode_levels may write for n rows (all bit-packed is ceil(n/8) + 3; this leaves room to spare)
inline size_t max_bytes(size_t n) { return (n + 7) / 8 + 16; }
// bytes decode_levels may touch in the bitmap it writes (it stores whole words)
inline size_t bitmap_capacity(size_t n) { return n / 8 + (n % 8 != 0) + 16; }
// the zero bits of rows [0, n) (bits past row n are ignored)
inline size_t count_nulls(const uint8_t* bm, size_t n) {
#if defined(__aarch64__) || defined(__POPCNT__)
    // a popcount instruction: the byte loop vectorizes with it (NEON cnt on arm64)
    size_t ones = 0, full = n / 8;
    for (size_t b = 0; b < full; ++b) ones += size_t(__builtin_popcount(bm[b]));
    if (n & 7) ones += size_t(__builtin_popcount(bm[full] & ((1u << (n & 7)) - 1)));
    return n - ones;
#else
    // Without a popcount instruction, count eight bytes at a time to avoid per-byte library calls. Accumulate
    // the per-byte counts of 16 words before folding them. Each byte stays at or below 128.
    constexpr uint64_t m1 = 0x5555555555555555ull, m2 = 0x3333333333333333ull, m4 = 0x0f0f0f0f0f0f0f0full, m8 = 0x00ff00ff00ff00ffull;
    auto bytes = [](uint64_t w) { w -= (w >> 1) & m1; w = (w & m2) + ((w >> 2) & m2); return (w + (w >> 4)) & m4; };   // a count per byte
    auto fold = [](uint64_t a) { a = (a & m8) + ((a >> 8) & m8); return size_t((a * 0x0001000100010001ull) >> 48); };  // their sum
    size_t ones = 0, i = 0;   // i: rows counted, a multiple of 64
    for (; i + 1024 <= n; i += 1024) {
        uint64_t acc = 0;
        for (size_t k = 0; k < 16; ++k) { uint64_t w; std::memcpy(&w, bm + i / 8 + 8 * k, 8); acc += bytes(w); }
        ones += fold(acc);
    }
    for (; i + 64 <= n; i += 64) { uint64_t w; std::memcpy(&w, bm + i / 8, 8); ones += fold(bytes(w)); }
    if (i < n) {   // the last 1-63 rows: only the bytes that hold them are read
#if PAGEENCODE_BIG_ENDIAN
        const uint64_t w = load_le_low(bm + i / 8, (n - i + 7) / 8);
#else
        uint64_t w = 0; std::memcpy(&w, bm + i / 8, (n - i + 7) / 8);
#endif
        ones += fold(bytes(w & (~uint64_t(0) >> (64 - (n - i)))));
    }
    return n - ones;
#endif
}

// rows [j, j + 8g) of the bitmap as g bytes, rows from n on as 0
inline uint8_t* put_rows(uint8_t* p, const uint8_t* bm, size_t n, size_t j, size_t g) {
    size_t nb = (n + 7) / 8, b = j >> 3; int s = j & 7;
    if (s == 0) {
        size_t m = std::min(g, nb - b); std::memcpy(p, bm + b, m); std::memset(p + m, 0, g - m);
    } else {
        size_t k = 0;
        for (; k + 8 <= g && b + 9 <= nb; k += 8, b += 8) {   // 8 bytes from 9 (little-endian)
#if PAGEENCODE_BIG_ENDIAN
            uint64_t w = load_le<uint64_t>(bm + b); w = w >> s | uint64_t(bm[b + 8]) << (64 - s); store_le(p + k, w);
#else
            uint64_t w; std::memcpy(&w, bm + b, 8); w = w >> s | uint64_t(bm[b + 8]) << (64 - s); std::memcpy(p + k, &w, 8);
#endif
        }
        for (; k < g; ++k, ++b) {
            unsigned lo = b < nb ? bm[b] : 0, hi = b + 1 < nb ? bm[b + 1] : 0;
            p[k] = uint8_t((lo | hi << 8) >> s);
        }
    }
    if (j + 8 * g > n) {   // clear rows from n on
        size_t keep = n - j; p[keep >> 3] &= uint8_t((1u << (keep & 7)) - 1);
        std::memset(p + (keep >> 3) + 1, 0, g - (keep >> 3) - 1);
    }
    return p + g;
}
inline uint8_t* put_rle(uint8_t* p, size_t L, int v) { p = put_vlq(p, uint64_t(L) << 1); *p++ = uint8_t(v); return p; }
inline uint8_t* put_bp(uint8_t* p, const uint8_t* bm, size_t n, size_t j, size_t g) { return put_rows(put_vlq(p, uint64_t(g) << 1 | 1), bm, n, j, g); }

// A run of 64-77 or 8192-8205 rows: its RLE header can change size within the normal form (starts and ends within 7
// rows of the run's ends), so it keeps up to two end states.
inline bool boundary_run(int64_t L) { return (L >= 64 && L <= 77) || (L >= 8192 && L <= 8205); }

// Bounded nondominated frontier of u_j = 8 cost_j - e_j over nodes j with e_j < t, by bit-packed header size: e_j in
// [t-504, t-1] (g in [1,63]), [t-65528, t-505] ([64,8191]) and below (8192+). t never decreases.
struct Win {
    struct Entry { int32_t end, key, node; };
    std::array<Entry,16> a;
    size_t used = 0, next = 0, p1 = 0, p2 = 0;
    void reset(size_t) {
        used = next = p1 = p2 = 0;
    }
    [[gnu::always_inline]] inline int32_t query(int32_t t, size_t done, const std::vector<int32_t>& e,
                  const std::vector<int32_t>& u, int32_t& jj) {
        for (; next < done && e[next] < t; ++next) {
            if (used && u[next] - a[0].key >= (e[next] - a[0].end < 65025 ? 8 : 16)) continue;
            while (used && a[used - 1].key >= u[next]) --used;
            p1 = std::min(p1, used); p2 = std::min(p2, used);
            a[used++] = {e[next], u[next], int32_t(next)};
        }
        while (p1 < used && a[p1].end < t - 504) ++p1;
        while (p2 < used && a[p2].end < t - 65528) ++p2;
        int32_t k = INT32_MAX;
        if (p1 < used) { jj = a[p1].node; k = ((a[p1].key + t + 7) >> 3) + 1; }
        if (p2 < p1 && ((a[p2].key + t + 7) >> 3) + 2 < k) {
            jj = a[p2].node; k = ((a[p2].key + t + 7) >> 3) + 2;
        }
        if (p2 > 0 && ((a[0].key + t + 7) >> 3) + 3 < k) {
            jj = a[0].node; k = ((a[0].key + t + 7) >> 3) + 3;
        }
        return k;
    }
};

// Scratch, reused across pages (one per thread). Node arrays keep their high-water size.
struct Scratch {
    std::vector<int32_t> rs, e, from, u, chain;
    Win w;
};

// Maximal runs of 9+ equal bits, in row order, as [cs, ce); returns the node storage the DP needs and whether any
// run has 16+ rows. d marks bit changes: bit i of word k is set when rows 64k+i and 64k+i+1 differ, so a run is the
// rows between two consecutive changes. Runs strictly inside a word exist only where d has 8+ zero bits between its
// first and last set bit, and only then are the word's changes walked one by one.
inline size_t candidates(const uint8_t* bm, size_t n, std::vector<int32_t>& cs, std::vector<int32_t>& ce, bool& long16) {
    cs.clear(); ce.clear();
    size_t slots = 1; long16 = false;
    if (n == 0) return slots;
    size_t nb = (n + 7) / 8, nw = (n + 63) / 64;
    auto word = [&](size_t k) -> uint64_t {
#if PAGEENCODE_BIG_ENDIAN
        if (8 * k + 8 <= nb) return load_le<uint64_t>(bm + 8 * k);
        return 8 * k < nb ? load_le_low(bm + 8 * k, nb - 8 * k) : uint64_t(0);
#else
        if (8 * k + 8 <= nb) { uint64_t w; std::memcpy(&w, bm + 8 * k, 8); return w; }
        uint64_t w = 0; if (8 * k < nb) std::memcpy(&w, bm + 8 * k, nb - 8 * k); return w;
#endif
    };
    int64_t last = -1;   // the previous change: a run starts at last + 1
    auto emit = [&](int64_t c) {
        if (c - last >= 9) { long16 |= c - last >= 16; slots += 1 + boundary_run(c - last); cs.push_back(int32_t(last + 1)); ce.push_back(int32_t(c + 1)); }
        last = c;
    };
    auto process = [&](uint64_t d, size_t base) {
        if (!d) return;
        int f = __builtin_ctzll(d), l = 63 - __builtin_clzll(d);
        emit(int64_t(base) + f);
        if (f == l) return;
        uint64_t z = ~d, m2 = z & z >> 1, m4 = m2 & m2 >> 2, m8 = m4 & m4 >> 4;
        uint64_t inside = (l - 8 > f) ? m8 & ((~uint64_t(0) << (f + 1)) & ((uint64_t(1) << (l - 7)) - 1)) : 0;
        // Each zero stretch of length >=8 between change bits is exactly one
        // candidate. Visit those stretches directly, skipping shorter runs.
        while (inside) {
            const int start = __builtin_ctzll(inside);
            const int end = __builtin_ctzll(d & (~uint64_t(0) << start));
            last = int64_t(base) + start - 1;
            emit(int64_t(base) + end);
            inside &= ~uint64_t(0) << end;
        }
        last = int64_t(base) + l;
    };
    size_t full = n / 64, k = 0;
    uint64_t w = word(0);
    for (; k + 1 < full; ++k) {   // whole words with a whole next word
#if PAGEENCODE_BIG_ENDIAN
        const uint64_t nx = load_le<uint64_t>(bm + 8 * (k + 1));
#else
        uint64_t nx; std::memcpy(&nx, bm + 8 * (k + 1), 8);
#endif
        process(w ^ (w >> 1 | nx << 63), 64 * k); w = nx;
    }
    for (; k < nw; ++k) {   // the last one or two words: changes only before row n-1
        uint64_t nx = k + 1 < nw ? word(k + 1) : 0, d = w ^ (w >> 1 | nx << 63);
        size_t base = 64 * k;
        if (base + 64 >= n) d &= (uint64_t(1) << (n - 1 - base)) - 1;
        process(d, base); w = nx;
    }
    emit(int64_t(n) - 1);   // the last run ends at n
    return slots;
}

template<class Emit> inline void visit_candidates(const uint8_t* bm, size_t n, Emit&& emit_run) {
    if (n == 0) return;
    size_t nb = (n + 7) / 8, nw = (n + 63) / 64;
    auto word = [&](size_t k) -> uint64_t {
#if PAGEENCODE_BIG_ENDIAN
        if (8 * k + 8 <= nb) return load_le<uint64_t>(bm + 8 * k);
        return 8 * k < nb ? load_le_low(bm + 8 * k, nb - 8 * k) : uint64_t(0);
#else
        if (8 * k + 8 <= nb) { uint64_t w; std::memcpy(&w, bm + 8 * k, 8); return w; }
        uint64_t w = 0; if (8 * k < nb) std::memcpy(&w, bm + 8 * k, nb - 8 * k); return w;
#endif
    };
    int64_t last = -1;   // the previous change: a run starts at last + 1
    auto emit = [&](int64_t c) {
        if (c - last >= 9) emit_run(int32_t(last + 1), int32_t(c + 1));
        last = c;
    };
    auto process = [&](uint64_t d, size_t base) {
        if (!d) return;
        int f = __builtin_ctzll(d), l = 63 - __builtin_clzll(d);
        emit(int64_t(base) + f);
        if (f == l) return;
        uint64_t z = ~d, m2 = z & z >> 1, m4 = m2 & m2 >> 2, m8 = m4 & m4 >> 4;
        uint64_t inside = (l - 8 > f) ? m8 & ((~uint64_t(0) << (f + 1)) & ((uint64_t(1) << (l - 7)) - 1)) : 0;
        // Each zero stretch of length >=8 between change bits is exactly one
        // candidate. Visit those stretches directly, skipping shorter runs.
        while (inside) {
            const int start = __builtin_ctzll(inside);
            const int end = __builtin_ctzll(d & (~uint64_t(0) << start));
            last = int64_t(base) + start - 1;
            emit(int64_t(base) + end);
            inside &= ~uint64_t(0) << end;
        }
        last = int64_t(base) + l;
    };
    size_t full = n / 64, k = 0;
    uint64_t w = word(0);
    for (; k + 1 < full; ++k) {   // whole words with a whole next word
#if PAGEENCODE_BIG_ENDIAN
        const uint64_t nx = load_le<uint64_t>(bm + 8 * (k + 1));
#else
        uint64_t nx; std::memcpy(&nx, bm + 8 * (k + 1), 8);
#endif
        process(w ^ (w >> 1 | nx << 63), 64 * k); w = nx;
    }
    for (; k < nw; ++k) {   // the last one or two words: changes only before row n-1
        uint64_t nx = k + 1 < nw ? word(k + 1) : 0, d = w ^ (w >> 1 | nx << 63);
        size_t base = 64 * k;
        if (base + 64 >= n) d &= (uint64_t(1) << (n - 1 - base)) - 1;
        process(d, base); w = nx;
    }
    emit(int64_t(n) - 1);   // the last run ends at n

}

// The smallest encoding of a page with nulls (and not all null). A DP over the candidate runs: a non-boundary run
// keeps one node (RLE to its end, any start in its first 8 rows costs the same), a boundary run at most two (its full
// end, and the last end before its RLE header grows a byte), each from the least-cost prefix (latest start on ties).
// Nodes' bit-packed gaps come from the bounded frontier.
// True iff the real bitmap contains 16 consecutive equal bits.
// Fifteen consecutive zero change bits are necessary and sufficient.
inline bool has_run16(const uint8_t* bm, size_t n) {
    if (n < 16) return false;
    unsigned carry = 0;
    for (size_t base = 0; base < n - 1; base += 64) {
        uint64_t w = 0;
        const size_t bytes = std::min(size_t(8), (n - base + 7) / 8);
#if PAGEENCODE_BIG_ENDIAN
        w = load_le_low(bm + base / 8, bytes);
#else
        std::memcpy(&w, bm + base / 8, bytes);
#endif
        uint64_t d = w ^ (w >> 1);
        if (base + 64 < n) d ^= uint64_t(bm[base / 8 + 8] & 1) << 63;
        const size_t valid = std::min(size_t(64), n - 1 - base);
        if (valid < 64) d |= ~uint64_t(0) << valid;
        if (!d || carry + unsigned(__builtin_ctzll(d)) >= 15) return true;
        const uint64_t z = ~d, m2 = z & (z >> 1), m4 = m2 & (m2 >> 2), m8 = m4 & (m4 >> 4);
        if (m8 & (m8 >> 7)) return true;
        carry = unsigned(__builtin_clzll(d));
    }
    return false;
}

inline size_t encode_dp(const uint8_t* bm, size_t n, uint8_t* out, Scratch& F) {
    if (n == 0) return 0;
    if (((n >= 617 && n <= 65528) || n >= 65761) && !has_run16(bm, n))
        return size_t(put_bp(out, bm, n, 0, (n + 7) / 8) - out);
    auto &rs = F.rs, &e = F.e, &from = F.from, &u = F.u;
    auto ensure = [&](size_t K) {
        if (u.size() >= K) return;
        const size_t cap = std::max(K, std::max(size_t(64), u.size() * 2));
        rs.resize(cap); e.resize(cap); from.resize(cap); u.resize(cap);
    };
    ensure(1); F.w.reset(u.size());
    rs[0] = e[0] = u[0] = 0; from[0] = -1;   // node 0: the page start
    size_t used = 1;
    auto add = [&](int32_t st, int32_t en, int32_t c, int32_t f) __attribute__((always_inline)) { if (used == u.size()) ensure(used + 1); rs[used] = st; e[used] = en; from[used] = f; u[used] = int32_t(8 * c - en); ++used; };
    auto cost = [&](int32_t j) -> int32_t { return (u[j] + e[j]) >> 3; };
    int32_t full_prev = 0;   // the node ending at the previous candidate's end
    visit_candidates(bm, n, [&](int32_t a, int32_t b) {
        int32_t L = b - a; size_t done = used;
        if (!boundary_run(L)) {   // one node, RLE to b; its header is the same for every start in [a, a+7]
            int32_t h = (L <= 63 ? 2 : L <= 8191 ? 3 : 4), c = INT32_MAX; int32_t f = -1, st = a, jj = 0;
            if (e[full_prev] == a) { c = cost(full_prev) + h; f = full_prev; }
            int32_t k = F.w.query(a, done, e, u, jj);
            if (k != INT32_MAX && k + h < c) { c = k + h; f = jj; st = e[jj] + ((a - e[jj] + 7) & ~int32_t(7)); }
            add(st, b, c, f); full_prev = int32_t(used - 1);
            return;
        }
        // the least prefix cost (RLE costs here differ by at most one); among equal costs the latest start
        int32_t pc = INT32_MAX; int32_t start = a, parent = 0;
        if (e[full_prev] == a) { pc = cost(full_prev); parent = full_prev; }
        for (int32_t t = a; t < a + 8;) {   // a returned start st covers every start in [t, st]
            int32_t jj = 0;
            int32_t q = F.w.query(t, done, e, u, jj);
            if (q > pc) break;   // larger prefix costs cannot win: the RLE costs differ by at most one
            if (q == INT32_MAX) { ++t; continue; }
            int32_t st = e[jj] + ((t - e[jj] + 7) & ~int32_t(7));
            if (q < pc || (q == pc && st > start)) { pc = q; start = st; parent = jj; }
            t = st + 1;
        }
        int32_t threshold = L < 8192 ? 63 : 8191, cheap = L < 8192 ? 2 : 3, cut = start + threshold;
        if (cut >= b - 7 && cut < b) add(start, cut, pc + cheap, parent);   // the last end at the cheaper header
        add(start, b, pc + cheap + (b > cut), parent);
        full_prev = int32_t(used - 1);
    });
    // the end: a padded bit-packed run from any node (the window's ceiling), or none from a node ending at n
    int32_t last = 0;
    int32_t fin = F.w.query(int32_t(n), used, e, u, last);
    if (e[used - 1] == int32_t(n) && cost(int32_t(used - 1)) <= fin) last = int32_t(used - 1);
    auto& chain = F.chain; chain.clear(); for (int32_t m = last; m > 0; m = from[m]) chain.push_back(m);
    uint8_t* p = out; int32_t at = 0;
    for (size_t q = chain.size(); q-- > 0;) {
        int32_t m = chain[q];
        if (rs[m] > at) p = put_bp(p, bm, n, size_t(at), size_t(rs[m] - at) / 8);
        p = put_rle(p, size_t(e[m] - rs[m]), get_bit(bm, size_t(rs[m]))); at = e[m];
    }
    if (at < int32_t(n)) p = put_bp(p, bm, n, size_t(at), (n - size_t(at) + 7) / 8);
    return size_t(p - out);
}

// The page's levels: one RLE run without nulls or with every row null (the bitmap is not read; it may be absent),
// else the DP. out needs max_bytes(n).
inline size_t encode_levels(const uint8_t* bm, size_t n, size_t n_nulls, uint8_t* out, Scratch& s) {
    if (n == 0) return 0;
    if (n_nulls == 0 || n_nulls == n) return size_t(put_rle(out, n, n_nulls == 0) - out);
    return encode_dp(bm, n, out, s);
}

// Rows [i, i + L) set to 1 (the bitmap is zero there).
inline void set_ones(uint8_t* bm, size_t i, size_t L) {
    size_t e = i + L, b0 = i >> 3, b1 = e >> 3;
    if (b0 == b1) { bm[b0] |= uint8_t(((1u << (e - i)) - 1) << (i & 7)); return; }
    bm[b0] |= uint8_t(0xFFu << (i & 7));
    if (b1 > b0 + 1) std::memset(bm + b0 + 1, 0xFF, b1 - b0 - 1);
    if (e & 7) bm[b1] |= uint8_t((1u << (e & 7)) - 1);
}

// n levels back into a validity bitmap (bitmap_capacity(n) bytes writable; bits past row n come out 0). False unless
// the bytes are a valid encoding of exactly n rows (the last run may pad).
inline bool decode_levels(const uint8_t* in, size_t len, size_t n, uint8_t* bm) {
    const size_t nb = n / 8 + (n % 8 != 0);
    if (n && len >= 2) {   // one run for the whole page (every page without nulls, every all-null page): one pass
        uint64_t h = 0; int sh = 0; size_t q = 0;
        do { h |= uint64_t(in[q] & 127) << sh; sh += 7; } while ((in[q++] & 128) && q < len && sh <= 28);
        const bool ended = !(in[q - 1] & 128);   // the header's last byte ends it (else the general decoder rejects it)
        const bool rle = ended && !(h & 1) && (h >> 1) == n && q + 1 == len && in[q] <= 1;
        const bool bp = ended && (h & 1) && (h >> 1) == nb && nb == len - q;
        if (rle || bp) {
            if (rle) std::memset(bm, in[q] ? 0xFF : 0, nb); else std::memcpy(bm, in + q, nb);
            if (n & 7) bm[nb - 1] &= uint8_t((1u << (n & 7)) - 1);
            std::memset(bm + nb, 0, 8);
            return true;
        }
    }
    std::memset(bm, 0, nb + 8);
    size_t i = 0, q = 0;
    while (i < n) {
        uint64_t h = 0; int sh = 0;
        do { if (q >= len || sh > 28) return false; h |= uint64_t(in[q] & 127) << sh; sh += 7; } while (in[q++] & 128);
        if (h & 1) {   // bit-packed: g bytes of rows at row i
            const size_t groups_left = 1 + (n - i - 1) / 8;
            if (!(h >> 1) || (h >> 1) > groups_left || (h >> 1) > len - q) return false;
            const size_t g = size_t(h >> 1);
            const uint8_t* src = in + q; size_t b = i >> 3; int s = i & 7;
            if (s == 0) std::memcpy(bm + b, src, g);
            else {   // shifted: OR whole words in (the rows from i on are 0 until now)
                for (size_t k = 0; k < g; k += 8) {
#if PAGEENCODE_BIG_ENDIAN
                    const uint64_t w = load_le_low(src + k, std::min<size_t>(8, g - k));
                    uint64_t x = load_le<uint64_t>(bm + b + k); x |= w << s; store_le(bm + b + k, x);
#else
                    uint64_t w = 0; std::memcpy(&w, src + k, std::min<size_t>(8, g - k));
                    uint64_t x; std::memcpy(&x, bm + b + k, 8); x |= w << s; std::memcpy(bm + b + k, &x, 8);
#endif
                    bm[b + k + 8] |= uint8_t(w >> (64 - s));
                }
            }
            i = g == groups_left ? n : i + 8 * g;
            q += g;
            if (i >= n && q != len) return false;
        } else {   // RLE: L rows of one value
            if (!(h >> 1) || (h >> 1) > n - i || q >= len || in[q] > 1) return false;
            const size_t L = size_t(h >> 1);
            if (in[q++]) set_ones(bm, i, L);
            i += L;
        }
    }
    if (n & 7) bm[nb - 1] &= uint8_t((1u << (n & 7)) - 1);   // clear the padding past row n
    std::memset(bm + nb, 0, 8);
    return q == len;
}

}  // namespace levels
}  // namespace detail
}  // namespace pageencode

// A page's definition levels at any size (the exact encoder above is exact, and proven, only below max_rows rows):
//   encode      one RLE run without nulls or with every row null; below max_rows rows the smallest encoding
//               (levels::encode_levels); from max_rows on encode_greedy.
//   max_bytes   the bytes encode may write for n rows (encode_greedy's include 8 bytes of slack it may store past its
//               output).
// The bitmap is n bits, Arrow's layout, (n + 7) / 8 bytes; bits past row n may hold anything and are not read as rows.
// Decoding needs nothing new: levels::decode_levels reads any valid stream of any length.
//
// encode_greedy, the rule: walk the maximal runs of equal rows. A run of L rows starting `open` rows into a literal
// group first tops the group up (take = min(L, 8 - open) rows, 0 when the group is closed); if L - take >= 24 rows are
// left they become one RLE run, else the run stays in the literal. Each stretch between RLE runs is one bit-packed run
// (no cap on its groups), its last group padded with 0 only at the page's end. 24 rows: the least that pays for an RLE
// run (2 bytes up to 63 rows) and the literal header it starts.
// The scan: per 64-row word the change bits d (bit i: row i differs from row i + 1); a change ends a run of 24+ rows
// when the 23 change bits before it are clear (d smeared, and the changes in the previous word's last 23 rows), so
// short runs are never visited; a word without a change skips the words equal to it, four at a time.
// The bound: an RLE run of L >= 24 rows costs varint(2L) + 1 <= L/8 - 1 bytes, at most the literal bytes it replaces
// less the header of the literal after it when that literal has fewer than 64 groups (a 1-byte header); longer
// literals (512+ rows each) add at most 4 more header bytes. So encode_greedy writes at most nb + nb/64 + 6 bytes.

namespace pageencode {
namespace detail {
namespace page_levels {

constexpr size_t greedy_rle = 24;   // the least rows an RLE run takes

inline size_t max_bytes(size_t n) {
    const size_t nb = (n + 7) / 8;
    return n < max_rows ? levels::max_bytes(n) : nb + nb / 64 + 24;
}

// Uniform levels use a single RLE packet: at most ten VLQ bytes and one value byte.
inline size_t max_bytes(size_t n, size_t zeros) {
    if (n == 0) return 0;
    return zeros == 0 || zeros == n ? 11 : max_bytes(n);
}

// 64 rows from row i (bit 0 = row i), reading only the bitmap's nb bytes (missing bytes as 0)
inline uint64_t rows64(const uint8_t* bm, size_t nb, size_t i) {
    const size_t b = i >> 3; const int s = int(i & 7);
    uint64_t w, hi;
    if (b + 9 <= nb) { w = load_le<uint64_t>(bm + b); hi = bm[b + 8]; }
    else { w = b < nb ? load_le_low(bm + b, std::min<size_t>(8, nb - b)) : 0; hi = b + 8 < nb ? bm[b + 8] : 0; }
    return s ? w >> s | hi << (64 - s) : w;
}

// y | y << 1 | ... | y << (S - 1), by doubling
template <size_t S, size_t Have = 1> PAGEENCODE_INLINE uint64_t smear(uint64_t y) {
    if constexpr (Have >= S) return y;
    else if constexpr (2 * Have <= S) return smear<S, 2 * Have>(y | y << Have);
    else return y | y << (S - Have);
}

class Greedy {
 public:
    Greedy(const uint8_t* bm, size_t n, uint8_t* out) : bm_(bm), n_(n), nb_((n + 7) / 8), out_(out), p_(out) {}

    size_t encode() {
        if (!n_) return 0;
        const size_t nw = (n_ + 63) / 64;
        size_t start = 0, k = 0;   // start: the row after the last change before the current word
        for (; k + 1 < nw; ++k) {   // interior words: the next word's first byte exists
            const uint64_t x = load_le<uint64_t>(bm_ + 8 * k);
            const uint64_t d = x ^ (x >> 1 | uint64_t(bm_[8 * k + 8] & 1) << 63);
            if (d) { word(x, d, 64 * k, start); continue; }
            // no change: skip the next words equal to x while the word after each starts with x's row
            while (k + 5 < nw) {
                const uint8_t* q = bm_ + 8 * k + 8;
                const uint64_t a = load_le<uint64_t>(q) ^ x, b = load_le<uint64_t>(q + 8) ^ x, c = load_le<uint64_t>(q + 16) ^ x,
                               e = load_le<uint64_t>(q + 24) ^ x;
                if ((a | b | c | e | ((q[32] ^ x) & 1)) != 0) break;
                k += 4;
            }
        }
        {   // the last word: rows past n masked off, a change at row n - 1 ends the last run
            const size_t r0 = 64 * k;
            const uint64_t x = rows64(bm_, nb_, r0);
            const int t = int(n_ - 1 - r0);
            uint64_t d = x ^ (x >> 1);
            d = (t < 63 ? d & ((uint64_t(1) << t) - 1) : d) | uint64_t(1) << t;
            word(x, d, r0, start);
        }
        if (last_ < n_) {   // the last literal, its padding past row n cleared
            const size_t g = (n_ - last_ + 7) / 8;
            p_ = levels::put_vlq(p_, uint64_t(g) << 1 | 1);
            p_ = levels::put_rows(p_, bm_, n_, last_, g);
        }
        return size_t(p_ - out_);
    }

 private:
    static constexpr size_t T = greedy_rle;
    const uint8_t* bm_;
    size_t n_, nb_;
    uint8_t* out_;
    uint8_t* p_;
    size_t last_ = 0;   // the first row not yet written

    // one word's changes d (rows r0 .. r0 + 63), its rows x
    PAGEENCODE_INLINE void word(uint64_t x, uint64_t d, size_t r0, size_t& start) {
        const size_t dist = r0 - start;   // rows before the word since the last change
        const uint64_t carry = dist >= T - 1 ? 0 : (uint64_t(2) << (T - 2 - dist)) - 1;
        uint64_t ends = d & ~(smear<T - 1>(d << 1) | carry);   // changes that end a run of T+ rows
        while (ends) {
            const int i = __builtin_ctzll(ends);
            const uint64_t below = d & ((uint64_t(1) << i) - 1);
            const size_t s = below ? r0 + size_t(64 - __builtin_clzll(below)) : start;
            run(s, r0 + size_t(i) + 1, int(x >> i & 1));
            ends &= ends - 1;
        }
        start = r0 + size_t(64 - __builtin_clzll(d));
    }
    // a maximal run [s, e) of value v
    PAGEENCODE_INLINE void run(size_t s, size_t e, int v) {
        const size_t L = e - s, open = (8 - ((s - last_) & 7)) & 7, take = open < L ? open : L;
        if (L - take < T) return;
        literal(s + take);
        p_ = levels::put_vlq(p_, uint64_t(L - take) << 1);
        *p_++ = uint8_t(v);
        last_ = e;
    }
    // rows [last_, to), a multiple of 8 rows before the page's end: 8-byte stores (the last may run up to 7 bytes past)
    PAGEENCODE_INLINE void literal(size_t to) {
        const size_t g = (to - last_) >> 3;
        if (!g) return;
        p_ = levels::put_vlq(p_, uint64_t(g) << 1 | 1);
        size_t a = last_;
        uint8_t* q = p_;
        p_ += g;
        for (; q < p_; q += 8, a += 64) store_le(q, rows64(bm_, nb_, a));
        last_ = to;
    }
};

// out: max_bytes(n) bytes
inline size_t encode_greedy(const uint8_t* bm, size_t n, uint8_t* out) { return Greedy(bm, n, out).encode(); }

inline size_t encode(const uint8_t* bm, size_t n, size_t n_nulls, uint8_t* out, levels::Scratch& s) {
    if (n < max_rows || n_nulls == 0 || n_nulls == n) return levels::encode_levels(bm, n, n_nulls, out, s);
    return encode_greedy(bm, n, out);
}

}  // namespace page_levels
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_BITMAP_LEVELS_HPP
