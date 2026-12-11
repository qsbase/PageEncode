// rle_bit_packed_encode (detail/codec/rle_bit_packed.hpp) against the scalar reference below: the same bytes for every array of up
// to 14 IDs over 2 values and up to 9 over 3, and for random arrays
// (n 0 to 20,000; runs of every length around the RLE threshold, the open group and the 504-value literal cap, and
// long ones; minimal, whole-byte and 32-bit widths). Then every result decodes back with dict_decode. Then the public
// LevelEncoder: encode_bitmap is the levels encoder below max_rows levels and the greedy encoder from max_rows on (sizes
// around 2^20, all-equal levels with no bitmap, n = 0), encode_rle_bit_packed checks its inputs before writing. Then the greedy levels
// encoder (detail/codec/bitmap_levels.hpp: encode_greedy) against its rule written one row at a time (greedy_ref below): every
// bitmap of up to 14 rows; random ones of every n mod 64 (runs around 24 rows, straddling 64-row words at every offset,
// long ones, runs of exactly 24 and of 8); pages past 2^21 rows with a run of 2^20+ rows; bitmaps of exactly
// (n + 7) / 8 bytes with garbage past row n, outputs of exactly the bound (ASan sees any read or write past either);
// within nb + nb/64 + 6 bytes; decoded back.
#include <pageencode/levels.hpp>
#include <pageencode/detail/codec/dict.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace pageencode::detail;
namespace levels = pageencode::detail::levels;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

// The replaced encoder, unchanged apart from its name.
static void reference_rle_bit_packed(const uint32_t* idx, size_t n, int w, Bytes& out) {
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
    reference_rle_bit_packed(ids.data(), ids.size(), w, a);
    codec::rle_bit_packed_encode(ids.data(), ids.size(), w, b);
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

// the greedy rule one row at a time: maximal runs; a run of L rows tops up the open literal group (take rows), and if
// 24+ rows are left they become one RLE run; each stretch between RLE runs is one bit-packed run, its last group padded
// with 0 only at the end
static std::vector<uint8_t> greedy_ref(const std::vector<uint8_t>& rows) {
    const size_t n = rows.size(), T = pageencode::detail::page_levels::greedy_rle;
    std::vector<uint8_t> out;
    size_t last = 0;
    auto var = [&](uint64_t x) { while (x >= 128) { out.push_back(uint8_t(x | 128)); x >>= 7; } out.push_back(uint8_t(x)); };
    auto literal = [&](size_t to) {
        if (to <= last) return;
        const size_t g = (to - last + 7) / 8;
        var(uint64_t(g) << 1 | 1);
        for (size_t j = 0; j < g; ++j) {
            unsigned b = 0;
            for (size_t r = 0; r < 8; ++r) { const size_t i = last + 8 * j + r; if (i < to && rows[i]) b |= 1u << r; }
            out.push_back(uint8_t(b));
        }
        last = to;
    };
    for (size_t s = 0; s < n;) {
        size_t e = s + 1;
        while (e < n && rows[e] == rows[s]) ++e;
        const size_t L = e - s, open = (8 - (s - last) % 8) % 8, take = std::min(L, open);
        if (L - take >= T) { literal(s + take); var(uint64_t(L - take) << 1); out.push_back(rows[s]); last = e; }
        s = e;
    }
    literal(n);
    return out;
}

// LevelEncoder::encode_bitmap: the exact levels encoder below max_rows, the greedy encoder from max_rows on; decodes back.
static size_t bit_cases = 0;
static void bits_case(const std::vector<uint8_t>& bm, size_t n, bool pass_null) {
    size_t zeros = 0;
    for (size_t i = 0; i < n; ++i) zeros += !(bm[i >> 3] >> (i & 7) & 1);
    pageencode::LevelEncoder enc;
    std::vector<uint8_t> out = {0xAB};   // appends after what is there
    enc.encode_bitmap(pass_null ? nullptr : bm.data(), n, zeros, out);
    ++bit_cases;
    CHECK(out[0] == 0xAB, "n %zu: overwrote the output's existing bytes", n);
    std::vector<uint8_t> got(out.begin() + 1, out.end());
    if (n < pageencode::max_rows) {
        levels::Scratch sc;
        std::vector<uint8_t> want(levels::max_bytes(n));
        want.resize(levels::encode_levels(bm.data(), n, zeros, want.data(), sc));
        CHECK(got == want, "n %zu: %zu bytes, the levels encoder %zu", n, got.size(), want.size());
    } else if (zeros != 0 && zeros != n) {
        std::vector<uint8_t> rows(n);
        for (size_t i = 0; i < n; ++i) rows[i] = uint8_t(bm[i >> 3] >> (i & 7) & 1);
        CHECK(got == greedy_ref(rows), "n %zu: not the greedy rule's bytes", n);
    }
    std::vector<uint8_t> bits(pageencode::LevelDecoder::validity_bytes(n), 0xff);
    pageencode::LevelDecoder::decode_bitmap({got.data(), got.size()}, n, bits.data());
    for (size_t i = 0; i < n; ++i)
        if ((bits[i / 8] ^ bm[i / 8]) & (1u << (i % 8))) { CHECK(false, "bitmap differs at row %zu", i); break; }
    if (!n) { CHECK(got.empty(), "n 0: wrote bytes"); return; }
    // decodes back (as dictionary ids into {0, 1} at width 1, for any n)
    std::vector<uint8_t> data = {1};
    data.insert(data.end(), got.begin(), got.end());
    const uint8_t dict[8] = {0, 0, 0, 0, 1, 0, 0, 0};   // the values 0 and 1, little-endian as a dictionary page
    std::vector<uint32_t> back(n);
    codec::dict_decode<uint32_t>(data.data(), data.size(), dict, 8, n, back.data());
    for (size_t i = 0; i < n; ++i) if (back[i] != uint32_t(bm[i >> 3] >> (i & 7) & 1)) { CHECK(false, "n %zu: level %zu decodes wrong", n, i); break; }
}
static void level_encoder_api() {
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
    pageencode::LevelEncoder enc;
    std::vector<uint8_t> out;
    bool threw = false;
    try { const uint8_t b = 1; enc.encode_bitmap(&b, 3, 4, out); } catch (const pageencode::Error&) { threw = true; }
    CHECK(threw, "encode_bitmap: more zeros than levels did not throw");
    // A uniform page at the row limit fits in a single packet in the existing output buffer.
    const size_t largest = pageencode::max_page_rows - 1;
    for (size_t zeros : {size_t(0), largest}) {
        out.clear();
        out.reserve(16);
        const auto capacity = out.capacity();
        enc.encode_bitmap(nullptr, largest, zeros, out);
        const std::vector<uint8_t> expected = {0xfe, 0xff, 0xff, 0xff, 0x0f, uint8_t(zeros == 0)};
        CHECK(out == expected && out.capacity() == capacity, "uniform levels at the row limit");
    }
    // encode_rle_bit_packed: the writer's bytes, appended; bad widths and wide values throw
    for (int t = 0; t < 3000; ++t) {
        const int w = int(rng() % 33);
        const size_t n = rng() % 3000;
        std::vector<uint32_t> v(n);
        const uint64_t lim = uint64_t(1) << w;
        for (auto& x : v) { x = uint32_t(rng() % lim); if (rng() % 3 == 0 && &x != v.data()) x = *(&x - 1); }
        std::vector<uint8_t> got = {7};
        enc.encode_rle_bit_packed(v.data(), n, w, got);
        std::vector<uint32_t> decoded(n);
        pageencode::LevelDecoder::decode_rle_bit_packed({got.data() + 1, got.size() - 1}, n, w, decoded.data());
        CHECK(decoded == v, "standalone ID round trip: n %zu w %d", n, w);
        Bytes want;
        reference_rle_bit_packed(v.data(), n, w, want);
        CHECK(got.size() == want.size() + 1 && got[0] == 7 && std::equal(want.begin(), want.end(), got.begin() + 1), "encode_rle_bit_packed: n %zu w %d differs", n, w);
    }
    for (auto [w, value] : {std::pair<int, uint32_t>{2, 4}, {0, 1}, {31, 0x80000000u}}) {
        threw = false;
        try { enc.encode_rle_bit_packed(&value, 1, w, out); } catch (const pageencode::Error&) { threw = true; }
        CHECK(threw, "encode_rle_bit_packed: value %u at width %d did not throw", value, w);
    }
    for (int w : {-1, 33}) {
        threw = false;
        const uint32_t z = 0;
        try { enc.encode_rle_bit_packed(&z, 1, w, out); } catch (const pageencode::Error&) { threw = true; }
        CHECK(threw, "encode_rle_bit_packed: width %d did not throw", w);
    }
}

// encode_greedy against greedy_ref, from a bitmap of exactly (n + 7) / 8 bytes whose bits past row n are garbage, into
// an output of exactly the bound it is given (nb + nb/64 + 24: its content at most nb + nb/64 + 6, and up to 7 bytes of
// stores past its last literal); decoded back.
static size_t greedy_cases = 0;
static void greedy_case(const std::vector<uint8_t>& rows, uint8_t garbage) {
    const size_t n = rows.size(), nb = (n + 7) / 8;
    std::vector<uint8_t> bm(nb, 0);
    for (size_t i = 0; i < n; ++i) if (rows[i]) bm[i >> 3] = uint8_t(bm[i >> 3] | (1u << (i & 7)));
    if (n & 7) bm[nb - 1] = uint8_t(bm[nb - 1] | (garbage & ~((1u << (n & 7)) - 1)));
    std::vector<uint8_t> out(nb + nb / 64 + 24);
    const size_t got = pageencode::detail::page_levels::encode_greedy(bm.data(), n, out.data());
    ++greedy_cases;
    CHECK(got <= nb + nb / 64 + 6, "greedy n %zu: %zu bytes, past nb + nb/64 + 6", n, got);
    const std::vector<uint8_t> want = greedy_ref(rows);
    CHECK(got == want.size() && (got == 0 || std::memcmp(out.data(), want.data(), got) == 0), "greedy n %zu: %zu bytes, the rule %zu", n, got, want.size());
    std::vector<uint8_t> back(levels::bitmap_capacity(n));
    CHECK(levels::decode_levels(out.data(), got, n, back.data()), "greedy n %zu: does not decode", n);
    for (size_t i = 0; i < n; ++i) if ((back[i >> 3] >> (i & 7) & 1) != rows[i]) { CHECK(false, "greedy n %zu: row %zu decodes wrong", n, i); break; }
}
static void greedy_levels() {
    std::vector<uint8_t> rows;
    for (size_t n = 0; n <= 14; ++n)   // every bitmap of up to 14 rows
        for (size_t c = 0; c < (size_t(1) << n); ++c) {
            rows.assign(n, 0);
            for (size_t j = 0; j < n; ++j) rows[j] = uint8_t(c >> j & 1);
            greedy_case(rows, uint8_t(c * 37));
        }
    std::mt19937_64 rng(20261122);
    auto runs = [&](size_t n, int shape) {
        rows.clear();
        int b = int(rng() & 1);
        while (rows.size() < n) {
            size_t len = shape == 0 ? 1 + rng() % 40 : shape == 1 ? 1 + rng() % 600 : shape == 2 ? (rng() % 8 ? 1 : 1 + rng() % 5000)
                       : shape == 3 ? 8 : shape == 4 ? 24 : shape == 5 ? 20 + rng() % 9 : 1 + rng() % 3;
            while (len-- && rows.size() < n) rows.push_back(uint8_t(b));
            b ^= 1;
        }
    };
    for (int t = 0; t < 30000; ++t) { runs(1 + rng() % (t % 10 ? 700 : 6000), t % 7); greedy_case(rows, uint8_t(rng())); }
    // runs of 7 to 30 rows starting at every offset of a 64-row word, between noise
    for (size_t len = 7; len <= 30; ++len)
        for (size_t at = 0; at < 64; ++at)
            for (int v : {0, 1}) {
                rows.assign(192, 0);
                for (size_t i = 0; i < 192; ++i) rows[i] = uint8_t(i & 1);
                for (size_t i = 64 + at; i < 64 + at + len; ++i) rows[i] = uint8_t(v);
                greedy_case(rows, 0xA5);
            }
    // past 2^21 rows: a run of 2^20 + 5 rows (a 4-byte RLE header) between random stretches; runs of exactly 24; and
    // through LevelEncoder::encode_bitmap, which takes this path from max_rows rows on
    const size_t M = pageencode::max_rows;
    for (int shape = 0; shape < 5; ++shape) {
        runs(2 * M + 13, shape);
        if (shape < 3) for (size_t i = 300000; i < 300000 + M + 5; ++i) rows[i] = 1;
        greedy_case(rows, 0xFF);
        const size_t n = rows.size();
        std::vector<uint8_t> bm((n + 7) / 8, 0);
        size_t zeros = 0;
        for (size_t i = 0; i < n; ++i) { if (rows[i]) bm[i >> 3] = uint8_t(bm[i >> 3] | (1u << (i & 7))); else ++zeros; }
        std::vector<uint8_t> api;
        pageencode::LevelEncoder().encode_bitmap(bm.data(), n, zeros, api);
        std::vector<uint8_t> direct(pageencode::detail::page_levels::max_bytes(n));
        direct.resize(pageencode::detail::page_levels::encode_greedy(bm.data(), n, direct.data()));
        CHECK(api == direct, "encode_bitmap n %zu: not the greedy encoder's bytes", n);
    }
}

// Independent minimum over all legal packets. Small pages keep exhaustive transitions inexpensive.
static void check_minimum_size() {
    std::mt19937_64 rng(491);
    pageencode::LevelEncoder encoder;
    for (size_t trial = 0; trial < 450; ++trial) {
        const size_t n = rng() % 780;
        std::vector<uint8_t> bitmap((n + 7) / 8);
        std::vector<int> minimum(n + 1, int(n) + 8);
        size_t zeros = 0, remaining = 0;
        bool bit = false;
        for (size_t i = 0; i < n; ++i) {
            if (remaining == 0) {
                bit = !bit;
                remaining = 1 + rng() % (trial % 3 == 0 ? 8 : 79);
            }
            if (bit) bitmap[i / 8] |= uint8_t(1u << (i % 8));
            else ++zeros;
            --remaining;
        }
        minimum[0] = 0;
        for (size_t i = 0; i < n; ++i) {
            const int first = (bitmap[i / 8] >> (i % 8)) & 1;
            for (size_t end = i + 1; end <= n; ++end) {
                const size_t last = end - 1;
                if (((bitmap[last / 8] >> (last % 8)) & 1) != first) break;
                const int cost = end - i <= 63 ? 2 : 3;
                minimum[end] = std::min(minimum[end], minimum[i] + cost);
            }
            for (size_t groups = 1; (groups - 1) * 8 < n - i; ++groups) {
                const size_t end = std::min(n, i + groups * 8);
                const int cost = int(groups) + (groups <= 63 ? 1 : 2);
                minimum[end] = std::min(minimum[end], minimum[i] + cost);
            }
        }
        std::vector<uint8_t> stream;
        encoder.encode_bitmap(bitmap.data(), n, zeros, stream);
        CHECK(stream.size() == size_t(minimum[n]), "minimum size at n=%zu: got %zu, expected %d", n, stream.size(), minimum[n]);
    }
}

static void standalone_decode_cases() {
    using pageencode::LevelDecoder;
    auto rejects = [](auto read) {
        try { read(); } catch (const pageencode::Error&) { return true; }
        return false;
    };
    // Two RLE values followed by three literals, with five padding slots.
    const uint8_t mixed[] = {4, 3, 3, 0x24, 0xff};
    uint32_t ids[5] = {};
    LevelDecoder::decode_rle_bit_packed({mixed, sizeof(mixed)}, 5, 2, ids);
    const uint32_t expected[] = {3, 3, 0, 1, 2};
    CHECK(std::equal(ids, ids + 5, expected), "mixed standalone stream");
    LevelDecoder::decode_bitmap({}, 0, nullptr);
    LevelDecoder::decode_rle_bit_packed({}, 0, 0, nullptr);
    for (const Bytes& bad : {Bytes{}, Bytes{0}, Bytes{1}, Bytes{0x80}, Bytes{2},
                            Bytes{4, 0}, Bytes{2, 2}, Bytes{5, 0, 0}, Bytes{3}, Bytes{3, 0, 0}}) {
        const pageencode::ByteView stream{bad.data(), bad.size()};
        Bytes bitmap(LevelDecoder::validity_bytes(1));
        CHECK(rejects([&] { LevelDecoder::decode_bitmap(stream, 1, bitmap.data()); }), "bad bitmap accepted");
        CHECK(rejects([&] { LevelDecoder::decode_rle_bit_packed(stream, 1, 1, ids); }), "bad ID stream accepted");
    }
    for (int width : {-1, 33})
        CHECK(rejects([&] { LevelDecoder::decode_rle_bit_packed({}, 0, width, nullptr); }), "bad width accepted");
}

int main() {
    standalone_decode_cases();
    check_minimum_size();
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
    level_encoder_api();
    greedy_levels();
    if (failures) { std::fprintf(stderr, "levels: %d failures\n", failures); return 1; }
    std::printf("levels: %zu arrays, the same bytes as the replaced encoder, every one decodes back; LevelEncoder: %zu "
                "level streams (exact below max_rows, greedy from it), encode and its checks; greedy levels encoder: %zu "
                "bitmaps, the rule's bytes, within nb + nb/64 + 6, decoded back\n", cases, bit_cases, greedy_cases);
    return 0;
}
