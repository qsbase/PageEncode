#include <pageencode/detail/levels.hpp>
#include <cstdio>
using namespace levels;

namespace ref {   // the row-level DP: best[i], the fewest bytes for rows [0, i), sliding-window minima per header size
struct RefQ {
    std::vector<int32_t> a; size_t h = 0, t = 0;
    void reset(size_t cap) { if (a.size() < cap) a.resize(cap); h = t = 0; }
    void clear() { h = t = 0; }
    bool empty() const { return h == t; }
    int32_t front() const { return a[h]; }
    template <class K> void push(int32_t j, K key) { auto kj = key(j); while (t > h && key(a[t - 1]) >= kj) --t; a[t++] = j; }
    void drop_below(int64_t lo) { while (h < t && a[h] < lo) ++h; }
};
#define MinQ RefQ
struct Opt {   // scratch for encode_opt, reused across pages
    std::vector<int32_t> best, from; std::vector<uint8_t> kind; MinQ r1, r2, b1[8], b2[8];
};

// The smallest encoding. best[i]: the fewest bytes for rows [0, i) with no padding. The last run into i is
//   RLE over [j, i), j at or after the start of row i-1's run of equal bits: best[j] + hdr(2(i-j)) + 1
//   bit-packed over [j, i), i - j = 8g: best[j] + hdr(2g+1) + g = (best[j] - j/8) + i/8 + hdr(2g+1)
// hdr is 1, 2 or 3 bytes over fixed ranges of L or g (n < 2^20), so each range is a sliding window: RLE over
// L in [1,63], [64,8191], [8192,..); bit-packed per residue i mod 8 over g in [1,63], [64,8191], [8192,..).
// The windows of the last range never close (a running minimum). The answer may end in a padded bit-packed run.
inline size_t encode_opt(const uint8_t* bm, size_t n, uint8_t* out, Opt& s) {
    if (n == 0) return 0;
    auto& best = s.best; auto& from = s.from; auto& kind = s.kind;
    best.assign(n + 1, 0); from.assign(n + 1, 0); kind.assign(n + 1, 0);
    s.r1.reset(n + 1); s.r2.reset(n + 1);
    for (int r = 0; r < 8; ++r) { s.b1[r].reset(n / 8 + 2); s.b2[r].reset(n / 8 + 2); }
    auto rkey = [&](int32_t j) { return best[j]; };
    auto bkey = [&](int32_t j) { return best[j] - (j >> 3); };
    int32_t r3 = -1, b3[8]; std::fill(b3, b3 + 8, -1);
    int64_t rs = 0;
    for (int64_t i = 1; i <= int64_t(n); ++i) {
        if (i >= 2 && get_bit(bm, i - 1) != get_bit(bm, i - 2)) { rs = i - 1; s.r1.clear(); s.r2.clear(); r3 = -1; }
        s.r1.push(int32_t(i - 1), rkey); s.r1.drop_below(std::max(rs, i - 63));
        if (i - 64 >= rs) { s.r2.push(int32_t(i - 64), rkey); s.r2.drop_below(i - 8191); }
        if (i - 8192 >= rs && (r3 < 0 || best[i - 8192] < best[r3])) r3 = int32_t(i - 8192);
        int32_t c = best[s.r1.front()] + 2, f = s.r1.front(); uint8_t k = 0;
        if (!s.r2.empty() && best[s.r2.front()] + 3 < c) { c = best[s.r2.front()] + 3; f = s.r2.front(); }
        if (r3 >= 0 && best[r3] + 4 < c) { c = best[r3] + 4; f = r3; }
        int r = i & 7; int32_t ib = int32_t(i >> 3);
        if (i >= 8) { s.b1[r].push(int32_t(i - 8), bkey); s.b1[r].drop_below(i - 8 * 63); }
        if (i >= 8 * 64) { s.b2[r].push(int32_t(i - 8 * 64), bkey); s.b2[r].drop_below(i - 8 * 8191); }
        if (i >= 8 * 8192 && (b3[r] < 0 || bkey(int32_t(i - 8 * 8192)) < bkey(b3[r]))) b3[r] = int32_t(i - 8 * 8192);
        if (!s.b1[r].empty() && bkey(s.b1[r].front()) + ib + 1 < c) { c = bkey(s.b1[r].front()) + ib + 1; f = s.b1[r].front(); k = 1; }
        if (!s.b2[r].empty() && bkey(s.b2[r].front()) + ib + 2 < c) { c = bkey(s.b2[r].front()) + ib + 2; f = s.b2[r].front(); k = 1; }
        if (b3[r] >= 0 && bkey(b3[r]) + ib + 3 < c) { c = bkey(b3[r]) + ib + 3; f = b3[r]; k = 1; }
        best[i] = c; from[i] = f; kind[i] = k;
    }
    // a padded last run from j: g = ceil((n - j) / 8) groups
    int64_t fin = best[n], tj = int64_t(n);
    for (int64_t j = 0; j < int64_t(n); ++j) {
        if ((n - j) % 8 == 0) continue;
        int64_t g = (int64_t(n) - j + 7) / 8, c = best[j] + hdr(2 * g + 1) + g;
        if (c < fin) { fin = c; tj = j; }
    }
    // runs back from the end, then written forward
    std::vector<std::pair<int32_t, int32_t>> runs;   // (start, end), the kind in kind[end]
    int64_t i = tj;
    while (i > 0) { runs.push_back({from[i], int32_t(i)}); i = from[i]; }
    uint8_t* p = out;
    for (size_t q = runs.size(); q-- > 0;) {
        auto [j, e] = runs[q];
        p = kind[e] ? put_bp(p, bm, n, j, size_t(e - j) / 8) : put_rle(p, size_t(e - j), get_bit(bm, j));
    }
    if (tj < int64_t(n)) p = put_bp(p, bm, n, tj, (n - tj + 7) / 8);
    return size_t(p - out);
}
#undef MinQ
// O(n^2) over all run splits
int64_t brute(const uint8_t* bm, size_t n) {
    std::vector<int64_t> b(n + 1, INT64_MAX / 4); b[0] = 0;
    for (size_t i = 1; i <= n; ++i) {
        for (size_t j = i; j-- > 0;) { b[i] = std::min(b[i], b[j] + hdr(2 * (i - j)) + 1); if (j > 0 && get_bit(bm, j - 1) != get_bit(bm, j)) break; }
        for (size_t g = 1; 8 * g <= i; ++g) b[i] = std::min(b[i], b[i - 8 * g] + hdr(2 * g + 1) + int64_t(g));
    }
    int64_t f = b[n];
    for (size_t j = 0; j < n; ++j) { size_t g = (n - j + 7) / 8; f = std::min(f, b[j] + hdr(2 * g + 1) + int64_t(g)); }
    return n ? f : 0;
}
}  // namespace ref

static size_t nulls_of(const uint8_t* bm, size_t n) { size_t k = 0; for (size_t i = 0; i < n; ++i) k += !get_bit(bm, i); return k; }

int main() {
    ref::Opt op; Scratch sc; std::vector<uint8_t> out(max_bytes(1 << 20)), back(bitmap_capacity(1 << 20));
    long bad = 0, cases = 0;
    auto check = [&](const std::vector<uint8_t>& bm, size_t n, bool brute) {
        size_t nn = nulls_of(bm.data(), n);
        size_t so = ref::encode_opt(bm.data(), n, out.data(), op);
        size_t s = encode_levels(bm.data(), n, nn, out.data(), sc);
        bool ok = s == so && decode_levels(out.data(), s, n, back.data());
        for (size_t i = 0; ok && i < n; ++i) ok = get_bit(back.data(), i) == get_bit(bm.data(), i);
        for (size_t i = n; ok && i < 8 * ((n + 7) / 8); ++i) ok = !get_bit(back.data(), i);   // padding comes out 0
        if (brute) ok &= int64_t(so) == ref::brute(bm.data(), n);
        ++cases; if (!ok && ++bad <= 5) std::printf("FAIL n %zu nulls %zu: %zu bytes, optimum %zu\n", n, nn, s, so);
    };
    // 1. exhaustive through 16 rows, padding bits set
    for (int n = 0; n <= 16; ++n) for (uint32_t mask = 0; mask < (1u << n); ++mask) {
        std::vector<uint8_t> bm((n + 7) / 8 + 1, 0); for (int i = 0; i < n; ++i) if (mask >> i & 1) bm[i >> 3] |= uint8_t(1u << (i & 7));
        if (n & 7) bm[n >> 3] |= uint8_t(0xFF << (n & 7));
        check(bm, size_t(n), n <= 12);
    }
    std::printf("exhaustive through 16 rows: %ld cases, %ld bad\n", cases, bad);
    return bad != 0;
}
