// Definition levels of a flat nullable column (max level 1) as DataPageV2 stores them: Parquet's RLE/bit-packed
// hybrid at bit width 1, no length prefix. The input is a validity bitmap in Arrow's layout (bit i = 1 when row i is
// non-null, least significant bit first, byte-aligned at the page's first row) of n rows, n < 2^20. Runs:
//   RLE of L equal rows       varint(L << 1), then 1 value byte          hdr(2L) + 1 bytes
//   bit-packed of g groups    varint(g << 1 | 1), then g bytes (8g rows)  hdr(2g + 1) + g bytes
// Only the last run may cover rows past n (a bit-packed run padded with 0s).
//   encode_levels  a minimum-size stream.
//   decode_levels  the bitmap back, a word at a time.
// Little-endian; padding bits past row n in the bitmap's last byte may hold anything.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace levels {

inline int hdr(uint64_t x) { int k = 1; while (x >= 128) { x >>= 7; ++k; } return k; }
inline uint8_t* put_vlq(uint8_t* p, uint64_t x) { while (x >= 128) { *p++ = uint8_t(x | 128); x >>= 7; } *p++ = uint8_t(x); return p; }
inline int get_bit(const uint8_t* bm, size_t i) { return bm[i >> 3] >> (i & 7) & 1; }
// bytes encode_levels may write for n rows (all bit-packed is ceil(n/8) + 3; this leaves room to spare)
inline size_t max_bytes(size_t n) { return (n + 7) / 8 + 16; }
// bytes decode_levels may touch in the bitmap it writes (it stores whole words)
inline size_t bitmap_capacity(size_t n) { return (n + 7) / 8 + 16; }

// rows [j, j + 8g) of the bitmap as g bytes, rows from n on as 0
inline uint8_t* put_rows(uint8_t* p, const uint8_t* bm, size_t n, size_t j, size_t g) {
    size_t nb = (n + 7) / 8, b = j >> 3; int s = j & 7;
    if (s == 0) {
        size_t m = std::min(g, nb - b); std::memcpy(p, bm + b, m); std::memset(p + m, 0, g - m);
    } else {
        size_t k = 0;
        for (; k + 8 <= g && b + 9 <= nb; k += 8, b += 8) {   // 8 bytes from 9 (little-endian)
            uint64_t w; std::memcpy(&w, bm + b, 8); w = w >> s | uint64_t(bm[b + 8]) << (64 - s); std::memcpy(p + k, &w, 8);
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

// A monotone deque of indices with nondecreasing keys, for sliding-window minima.
struct MinQ {
    std::vector<int32_t> a; size_t h = 0, t = 0;
    void reset(size_t cap) { if (a.size() < cap) a.resize(cap); h = t = 0; }
    bool empty() const { return h == t; }
    int32_t front() const { return a[h]; }
    template <class K> void push(int32_t j, K key) { auto kj = key(j); while (t > h && key(a[t - 1]) >= kj) --t; a[t++] = j; }
};

// A run of 64-77 or 8192-8205 rows: its RLE header can change size within the normal form (starts and ends within 7
// rows of the run's ends), so it keeps up to two end states.
inline bool boundary_run(int64_t L) { return (L >= 64 && L <= 77) || (L >= 8192 && L <= 8205); }

// Sliding-window minima of u_j = 8 cost_j - e_j over nodes j with e_j < t, by bit-packed header size: e_j in
// [t-504, t-1] (g in [1,63]), [t-65528, t-505] ([64,8191]) and below (8192+). t never decreases.
struct Win {
    MinQ w1, w2; int32_t m3; size_t p1, p2, p3;
    void reset(size_t K) { w1.reset(K + 1); w2.reset(K + 1); m3 = -1; p1 = p2 = p3 = 0; }
    // the least cost_j + g + hdr(2g+1), g = ceil((t - e_j) / 8), over nodes [0, done); its j in jj
    int64_t query(int64_t t, size_t done, const std::vector<int32_t>& e, const std::vector<int32_t>& u, int32_t& jj) {
        auto uf = [&](int32_t j) { return u[j]; };
        for (; p1 < done && e[p1] <= t - 1; ++p1) w1.push(int32_t(p1), uf);
        while (!w1.empty() && e[w1.front()] < t - 504) ++w1.h;
        for (; p2 < done && e[p2] <= t - 505; ++p2) w2.push(int32_t(p2), uf);
        while (!w2.empty() && e[w2.front()] < t - 65528) ++w2.h;
        for (; p3 < done && e[p3] <= t - 65529; ++p3) if (m3 < 0 || u[p3] < u[m3]) m3 = int32_t(p3);
        int64_t k = INT64_MAX;
        if (!w1.empty()) { k = ((u[w1.front()] + t + 7) >> 3) + 1; jj = w1.front(); }
        if (!w2.empty() && ((u[w2.front()] + t + 7) >> 3) + 2 < k) { k = ((u[w2.front()] + t + 7) >> 3) + 2; jj = w2.front(); }
        if (m3 >= 0 && ((u[m3] + t + 7) >> 3) + 3 < k) { k = ((u[m3] + t + 7) >> 3) + 3; jj = m3; }
        return k;
    }
};

// Scratch, reused across pages (one per thread). Node arrays keep their high-water size.
struct Scratch {
    std::vector<int32_t> cs, ce, rs, e, from, u, chain;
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
        if (8 * k + 8 <= nb) { uint64_t w; std::memcpy(&w, bm + 8 * k, 8); return w; }
        uint64_t w = 0; if (8 * k < nb) std::memcpy(&w, bm + 8 * k, nb - 8 * k); return w;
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
        if (inside) { for (uint64_t r = d & (d - 1); r; r &= r - 1) emit(int64_t(base) + __builtin_ctzll(r)); }
        else last = int64_t(base) + l;
    };
    size_t full = n / 64, k = 0;
    uint64_t w = word(0);
    for (; k + 1 < full; ++k) {   // whole words with a whole next word
        uint64_t nx; std::memcpy(&nx, bm + 8 * (k + 1), 8);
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

// The smallest encoding of a page with nulls (and not all null). A DP over the candidate runs: a non-boundary run
// keeps one node (RLE to its end, any start in its first 8 rows costs the same), a boundary run at most two (its full
// end, and the last end before its RLE header grows a byte), each from the least-cost prefix (latest start on ties).
// Nodes' bit-packed gaps come from the sliding window.
inline size_t encode_dp(const uint8_t* bm, size_t n, uint8_t* out, Scratch& F) {
    if (n == 0) return 0;
    bool long16; size_t K = candidates(bm, n, F.cs, F.ce, long16);
    auto& cs = F.cs; auto& ce = F.ce; size_t C = cs.size();
    // no run of 16+ rows: all bit-packed is optimal at these page lengths
    if (C == 0 || (!long16 && ((n >= 617 && n <= 65528) || n >= 65761))) return size_t(put_bp(out, bm, n, 0, (n + 7) / 8) - out);
    auto &rs = F.rs, &e = F.e, &from = F.from, &u = F.u;
    auto grow = [K](auto& v) { if (v.size() < K) v.resize(K); };
    grow(rs); grow(e); grow(from); grow(u); F.w.reset(K);
    rs[0] = e[0] = u[0] = 0; from[0] = -1;   // node 0: the page start
    size_t used = 1;
    auto add = [&](int32_t st, int32_t en, int64_t c, int32_t f) { rs[used] = st; e[used] = en; from[used] = f; u[used] = int32_t(8 * c - en); ++used; };
    auto cost = [&](int32_t j) -> int64_t { return (int64_t(u[j]) + e[j]) / 8; };
    int32_t full_prev = 0;   // the node ending at the previous candidate's end
    for (size_t m = 0; m < C; ++m) {
        int32_t a = cs[m], b = ce[m], L = b - a; size_t done = used;
        if (!boundary_run(L)) {   // one node, RLE to b; its header is the same for every start in [a, a+7]
            int64_t h = (L <= 63 ? 2 : L <= 8191 ? 3 : 4), c = INT64_MAX; int32_t f = -1, st = a, jj = 0;
            if (e[full_prev] == a) { c = cost(full_prev) + h; f = full_prev; }
            int64_t k = F.w.query(a, done, e, u, jj);
            if (k != INT64_MAX && k + h < c) { c = k + h; f = jj; st = e[jj] + ((a - e[jj] + 7) & ~int32_t(7)); }
            add(st, b, c, f); full_prev = int32_t(used - 1);
            continue;
        }
        // the least prefix cost (RLE costs here differ by at most one); among equal costs the latest start
        int64_t pc = INT64_MAX; int32_t start = a, parent = 0;
        if (e[full_prev] == a) { pc = cost(full_prev); parent = full_prev; }
        for (int32_t t = a; t < a + 8;) {   // a returned start st covers every start in [t, st]
            int32_t jj = 0;
            int64_t q = F.w.query(t, done, e, u, jj);
            if (q > pc) break;   // larger prefix costs cannot win: the RLE costs differ by at most one
            if (q == INT64_MAX) { ++t; continue; }
            int32_t st = e[jj] + ((t - e[jj] + 7) & ~int32_t(7));
            if (q < pc || (q == pc && st > start)) { pc = q; start = st; parent = jj; }
            t = st + 1;
        }
        int32_t threshold = L < 8192 ? 63 : 8191, cheap = L < 8192 ? 2 : 3, cut = start + threshold;
        if (cut >= b - 7 && cut < b) add(start, cut, pc + cheap, parent);   // the last end at the cheaper header
        add(start, b, pc + cheap + (b > cut), parent);
        full_prev = int32_t(used - 1);
    }
    // the end: a padded bit-packed run from any node (the window's ceiling), or none from a node ending at n
    int32_t last = 0;
    int64_t fin = F.w.query(int64_t(n), used, e, u, last);
    if (e[used - 1] == int32_t(n) && cost(int32_t(used - 1)) <= fin) last = int32_t(used - 1);
    auto& chain = F.chain; chain.clear(); for (int32_t m = last; m > 0; m = from[m]) chain.push_back(m);
    uint8_t* p = out; int64_t at = 0;
    for (size_t q = chain.size(); q-- > 0;) {
        int32_t m = chain[q];
        if (rs[m] > at) p = put_bp(p, bm, n, size_t(at), size_t(rs[m] - at) / 8);
        p = put_rle(p, size_t(e[m] - rs[m]), get_bit(bm, size_t(rs[m]))); at = e[m];
    }
    if (at < int64_t(n)) p = put_bp(p, bm, n, size_t(at), (n - size_t(at) + 7) / 8);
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
    const size_t nb = (n + 7) / 8;
    std::memset(bm, 0, nb + 8);
    size_t i = 0, q = 0;
    while (i < n) {
        uint64_t h = 0; int sh = 0;
        do { if (q >= len || sh > 28) return false; h |= uint64_t(in[q] & 127) << sh; sh += 7; } while (in[q++] & 128);
        if (h & 1) {   // bit-packed: g bytes of rows at row i
            size_t g = h >> 1; if (g == 0 || q + g > len || 8 * (g - 1) >= n - i) return false;
            const uint8_t* src = in + q; size_t b = i >> 3; int s = i & 7;
            if (s == 0) std::memcpy(bm + b, src, g);
            else {   // shifted: OR whole words in (the rows from i on are 0 until now)
                for (size_t k = 0; k < g; k += 8) {
                    uint64_t w = 0; std::memcpy(&w, src + k, std::min<size_t>(8, g - k));
                    uint64_t x; std::memcpy(&x, bm + b + k, 8); x |= w << s; std::memcpy(bm + b + k, &x, 8);
                    bm[b + k + 8] |= uint8_t(w >> (64 - s));
                }
            }
            i += 8 * g; q += g;
            if (i >= n && q != len) return false;
        } else {   // RLE: L rows of one value
            size_t L = h >> 1; if (L == 0 || q >= len || i + L > n || in[q] > 1) return false;
            if (in[q++]) set_ones(bm, i, L);
            i += L;
        }
    }
    if (n & 7) bm[nb - 1] &= uint8_t((1u << (n & 7)) - 1);   // clear the padding past row n
    std::memset(bm + nb, 0, 8);
    return q == len;
}

}  // namespace levels
