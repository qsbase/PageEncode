// hybrid_encode (detail/codec/dict.hpp) against the per-value encoder it replaced, frozen below for comparison:
// the same bytes for every array of up to 14 ids over 2 values and up to 9 over 3, and for random arrays
// (n 0 to 20,000; runs of every length around the RLE threshold, the open group and the 504-value literal cap, and
// long ones; minimal, whole-byte and 32-bit widths). Then every result decodes back with dict_decode. Then the public
// HybridEncoder: encode_bits is the levels encoder below max_rows levels and the greedy rule from max_rows on (sizes
// around 2^20, all-equal levels with no bitmap, n = 0), encode is hybrid_encode with its checks.        hybrid
#include <pageencode/pageencode.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace pageencode::detail;
namespace levels = pageencode::detail::levels;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

// The replaced encoder, unchanged apart from its name.
static void hybrid_encode_v1(const uint32_t* idx, size_t n, int w, Bytes& out) {
    constexpr size_t literal_cap = 504;
    uint32_t lit[literal_cap + 32];
    size_t lit_n = 0;
    const auto& pack = codec::pack_table<uint32_t>();
    const size_t value_bytes = (size_t(w) + 7) / 8;
    auto flush = [&]() {
        if (!lit_n) return;
        while (lit_n % 8) lit[lit_n++] = 0;
        put_var(out, (uint64_t(lit_n / 8) << 1) | 1);
        const size_t at = out.size();
        out.resize(at + lit_n / 8 * size_t(w));
        uint8_t* p = out.data() + at;
        size_t j = 0;
        for (; j + 32 <= lit_n; j += 32) p = pack[size_t(w)](lit + j, p);
        if (j < lit_n) {
            uint32_t tmp[32] = {};
            std::copy(lit + j, lit + lit_n, tmp);
            uint8_t buf[4 * 32 + 8];
            pack[size_t(w)](tmp, buf);
            std::memcpy(p, buf, (lit_n - j) * size_t(w) / 8);
        }
        lit_n = 0;
    };
    size_t i = 0, next_check = 0;
    while (i < n) {
        if (i >= next_check && i + 32 < n) {
            uint32_t eq = 0;
            for (size_t k = 0; k < 32; ++k) eq |= uint32_t(idx[i + k] == idx[i + k + 1]);
            if (!eq) {
                size_t k = 0;
                while (k < 32) {
                    const size_t take = std::min<size_t>(32 - k, literal_cap - lit_n);
                    std::memcpy(lit + lit_n, idx + i + k, take * 4);
                    lit_n += take;
                    k += take;
                    if (lit_n == literal_cap) flush();
                }
                i += 32;
                continue;
            }
            next_check = i + 32;
        }
        const uint32_t value = idx[i];
        if (i + 1 < n && idx[i + 1] != value) {
            lit[lit_n++] = value;
            if (lit_n == literal_cap) flush();
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < n && idx[end] == value) ++end;
        size_t run = end - i;
        if (lit_n % 8) {
            const size_t take = std::min(run, 8 - lit_n % 8);
            for (size_t t = 0; t < take; ++t) lit[lit_n++] = value;
            run -= take;
            if (lit_n == literal_cap) flush();
        }
        if (run >= 8) {
            flush();
            put_var(out, uint64_t(run) << 1);
            for (size_t b = 0; b < value_bytes; ++b) out.push_back(uint8_t(value >> (8 * b)));
        } else {
            for (size_t t = 0; t < run; ++t) {
                lit[lit_n++] = value;
                if (lit_n == literal_cap) flush();
            }
        }
        i = end;
    }
    flush();
}

static size_t cases = 0;
static void same(const std::vector<uint32_t>& ids, int w) {
    Bytes a, b;
    a.push_back(uint8_t(w)); b.push_back(uint8_t(w));
    hybrid_encode_v1(ids.data(), ids.size(), w, a);
    codec::hybrid_encode(ids.data(), ids.size(), w, b);
    ++cases;
    CHECK(a == b, "n %zu w %d: %zu bytes, the replaced encoder %zu", ids.size(), w, b.size(), a.size());
    if (a != b || ids.empty()) return;
    // decodes back (a dictionary of 32-bit values: id i holds i * 3 + 1)
    uint32_t mx = 0;
    for (uint32_t v : ids) mx = std::max(mx, v);
    std::vector<uint32_t> dict(size_t(mx) + 1), back(ids.size());
    for (size_t j = 0; j < dict.size(); ++j) dict[j] = uint32_t(j * 3 + 1);
    std::vector<uint8_t> page_dict(dict.size() * 4);   // as a dictionary page stores it: little-endian
    for (size_t j = 0; j < dict.size(); ++j) for (int k = 0; k < 4; ++k) page_dict[4 * j + k] = uint8_t(dict[j] >> (8 * k));
    codec::dict_decode<uint32_t>(b.data(), b.size(), page_dict.data(), page_dict.size(), ids.size(), back.data());
    for (size_t j = 0; j < ids.size(); ++j) if (back[j] != dict[ids[j]]) { CHECK(false, "n %zu w %d: decodes wrong at %zu", ids.size(), w, j); break; }
}
static int width(uint32_t ndv) { return ndv > 1 ? codec::bits_for(uint64_t(ndv - 1)) : 0; }

// HybridEncoder::encode_bits: the exact levels encoder below max_rows, the greedy rule from max_rows on; decodes back.
static size_t bit_cases = 0;
static void bits_case(const std::vector<uint8_t>& bm, size_t n, bool pass_null) {
    size_t zeros = 0;
    for (size_t i = 0; i < n; ++i) zeros += !(bm[i >> 3] >> (i & 7) & 1);
    pageencode::HybridEncoder enc;
    std::vector<uint8_t> out = {0xAB};   // appends after what is there
    enc.encode_bits(pass_null ? nullptr : bm.data(), n, zeros, out);
    ++bit_cases;
    CHECK(out[0] == 0xAB, "n %zu: overwrote the output's existing bytes", n);
    std::vector<uint8_t> got(out.begin() + 1, out.end());
    if (n < pageencode::max_rows) {
        levels::Scratch sc;
        std::vector<uint8_t> want(levels::max_bytes(n));
        want.resize(levels::encode_levels(bm.data(), n, zeros, want.data(), sc));
        CHECK(got == want, "n %zu: %zu bytes, the levels encoder %zu", n, got.size(), want.size());
    } else if (zeros != 0 && zeros != n) {
        std::vector<uint32_t> wide(n);
        for (size_t i = 0; i < n; ++i) wide[i] = bm[i >> 3] >> (i & 7) & 1;
        Bytes want;
        hybrid_encode_v1(wide.data(), n, 1, want);
        CHECK(Bytes(got.begin(), got.end()) == want, "n %zu: greedy fallback differs", n);
    }
    if (!n) { CHECK(got.empty(), "n 0: wrote bytes"); return; }
    // decodes back (as dictionary ids into {0, 1} at width 1, for any n)
    std::vector<uint8_t> data = {1};
    data.insert(data.end(), got.begin(), got.end());
    const uint8_t dict[8] = {0, 0, 0, 0, 1, 0, 0, 0};   // the values 0 and 1, little-endian as a dictionary page
    std::vector<uint32_t> back(n);
    codec::dict_decode<uint32_t>(data.data(), data.size(), dict, 8, n, back.data());
    for (size_t i = 0; i < n; ++i) if (back[i] != uint32_t(bm[i >> 3] >> (i & 7) & 1)) { CHECK(false, "n %zu: level %zu decodes wrong", n, i); break; }
}
static void hybrid_encoder_api() {
    std::mt19937_64 rng(7);
    auto bitmap = [&](size_t n, int shape) {
        std::vector<uint8_t> bm((n + 7) / 8 + 16, 0);
        size_t i = 0;
        while (i < n) {
            const int b = int(rng() & 1);
            size_t len = shape == 0 ? 1 : shape == 1 ? 1 + rng() % 20 : 1 + rng() % 3000;
            for (; len-- && i < n; ++i) if (b) bm[i >> 3] = uint8_t(bm[i >> 3] | (1u << (i & 7)));
        }
        return bm;
    };
    const size_t M = pageencode::max_rows;
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9), size_t(100), size_t(617), size_t(65536),
                     size_t(1) << 17, M - 1, M, M + 1, M + 63})
        for (int shape = 0; shape < 3; ++shape) bits_case(bitmap(n, shape), n, false);
    for (size_t n : {size_t(5), size_t(1) << 17, M - 1, M, M + 9}) {   // all 0 and all 1: the bitmap is not read
        std::vector<uint8_t> zeros((n + 7) / 8 + 16, 0), ones((n + 7) / 8 + 16, 0xFF);
        bits_case(zeros, n, true);
        bits_case(ones, n, true);
    }
    pageencode::HybridEncoder enc;
    std::vector<uint8_t> out;
    bool threw = false;
    try { const uint8_t b = 1; enc.encode_bits(&b, 3, 4, out); } catch (const pageencode::Error&) { threw = true; }
    CHECK(threw, "encode_bits: more zeros than levels did not throw");
    // encode: hybrid_encode's bytes, appended; bad widths and wide values throw
    for (int t = 0; t < 3000; ++t) {
        const int w = int(rng() % 33);
        const size_t n = rng() % 3000;
        std::vector<uint32_t> v(n);
        const uint64_t lim = uint64_t(1) << w;
        for (auto& x : v) { x = uint32_t(rng() % lim); if (rng() % 3 == 0 && &x != v.data()) x = *(&x - 1); }
        std::vector<uint8_t> got = {7};
        enc.encode(v.data(), n, w, got);
        Bytes want;
        hybrid_encode_v1(v.data(), n, w, want);
        CHECK(got.size() == want.size() + 1 && got[0] == 7 && std::equal(want.begin(), want.end(), got.begin() + 1), "encode: n %zu w %d differs", n, w);
    }
    for (auto [w, value] : {std::pair<int, uint32_t>{2, 4}, {0, 1}, {31, 0x80000000u}}) {
        threw = false;
        try { enc.encode(&value, 1, w, out); } catch (const pageencode::Error&) { threw = true; }
        CHECK(threw, "encode: value %u at width %d did not throw", value, w);
    }
    for (int w : {-1, 33}) {
        threw = false;
        const uint32_t z = 0;
        try { enc.encode(&z, 1, w, out); } catch (const pageencode::Error&) { threw = true; }
        CHECK(threw, "encode: width %d did not throw", w);
    }
}

int main() {
    // exhaustive: every array of up to 14 ids over {0, 1} and up to 9 over {0, 1, 2}
    for (uint32_t base : {2u, 3u}) {
        const size_t maxn = base == 2 ? 14 : 9;
        for (size_t n = 0; n <= maxn; ++n) {
            size_t total = 1;
            for (size_t j = 0; j < n; ++j) total *= base;
            std::vector<uint32_t> ids(n);
            for (size_t c = 0; c < total; ++c) {
                size_t x = c;
                for (size_t j = 0; j < n; ++j) { ids[j] = uint32_t(x % base); x /= base; }
                same(ids, width(base));
                same(ids, 8);
            }
        }
    }
    // random: runs of 1-17 (around the threshold and the open group), of up to 600 (around the cap), and long runs
    std::mt19937_64 rng(20261117);
    for (int t = 0; t < 60000; ++t) {
        const size_t n = t % 50 == 0 ? rng() % 20001 : rng() % (t % 7 ? 200 : 2000);
        const uint32_t ndv = 1 + uint32_t(t % 5 == 0 ? rng() % 100000 : rng() % 6);
        const int shape = t % 4;
        std::vector<uint32_t> ids;
        while (ids.size() < n) {
            const uint32_t v = uint32_t(rng() % ndv);
            size_t len = shape == 0 ? 1 + rng() % 17 : shape == 1 ? 1 + rng() % 600 : shape == 2 ? (rng() % 8 ? 1 : 1 + rng() % 5000) : 1 + rng() % 3;
            while (len-- && ids.size() < n) ids.push_back(v);
        }
        const int w = width(ndv);
        same(ids, w);
        same(ids, (w + 7) / 8 * 8);
        if (t % 10 == 0) same(ids, 32);
    }
    hybrid_encoder_api();
    if (failures) { std::fprintf(stderr, "hybrid: %d failures\n", failures); return 1; }
    std::printf("hybrid: %zu arrays, the same bytes as the replaced encoder, every one decodes back; HybridEncoder: %zu "
                "level streams (exact below max_rows, greedy from it), encode and its checks\n", cases, bit_cases);
    return 0;
}
