// ALP for doubles (parquet-format 2.14.0): sampled exponent/factor search, bit-packed integers, exceptions.
#ifndef PAGEENCODE_DETAIL_CODEC_ALP_HPP
#define PAGEENCODE_DETAIL_CODEC_ALP_HPP
#include "../common.hpp"
#include "bitpack.hpp"

namespace pageencode {
namespace detail {
namespace codec {
// ---------------------------------------------------------------------- ALP
// Parquet ALP, doubles only: 7-byte page header, uint32 vector offsets, then
// per vector AlpInfo (4 B), ForInfo (9 B), LSB-first packed (value - FOR) at
// bit_width, uint16 exception positions, and 8-byte exception values.
//
// Encoding and decoding are branch-free so the compiler can vectorize them:
// for |x| < 2^51, x + M (M = 1.5 * 2^52) rounds x to an integer k held in the
// low mantissa bits, so bits(x + M) - bits(M) == k and (x + M) - M == k
// exactly. Larger magnitudes take a scalar path.

constexpr int alp_log_vector = 10;
constexpr size_t alp_vector = size_t(1) << alp_log_vector;
constexpr int alp_max_e = 18;
constexpr double alp_magic = 6755399441055744.0;       // 1.5 * 2^52
constexpr double alp_fast_limit = 2251799813685248.0;  // 2^51
constexpr size_t alp_l1_vectors = 8, alp_l1_values = 32, alp_l2_values = 32;

// Correctly rounded literals, as the spec requires (never pow()).
inline constexpr double F10[19] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,
                        1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
inline constexpr double IF10[19] = {1e0,   1e-1,  1e-2,  1e-3,  1e-4,  1e-5,  1e-6,  1e-7,  1e-8,  1e-9,
                         1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18};

inline uint64_t dbits(double x) {
    uint64_t b;
    std::memcpy(&b, &x, 8);
    return b;
}
inline double bitsd(uint64_t b) {
    double x;
    std::memcpy(&x, &b, 8);
    return x;
}

// Scalar encoder for one value, any magnitude the format allows. Returns
// false for an exception (NaN, Inf, -0, out of range, or no round trip).
PAGEENCODE_INLINE bool alp_one(double v, int e, int f, int64_t& out) {
    if (!std::isfinite(v) || (v == 0.0 && std::signbit(v))) return false;
    const double x = v * F10[e] * IF10[f];
    if (!(std::fabs(x) < 9.0e18)) return false;
    int64_t r;
    if (std::fabs(x) < alp_fast_limit) r = int64_t((x + alp_magic) - alp_magic);
    else r = int64_t(x);  // integral already at this magnitude
    const double back = double(r) * F10[f] * IF10[e];
    if (dbits(back) != dbits(v)) return false;
    out = r;
    return true;
}

// Two lanes (SSE2, NEON) in the plain copies, four in the AVX2 copies; per lane the same operations as
// the scalar code that follows each loop, so the bytes are the same.
typedef double alp_d2 __attribute__((vector_size(16)));
typedef uint64_t alp_u2 __attribute__((vector_size(16)));
typedef int64_t alp_i2 __attribute__((vector_size(16)));
template <bool A>
struct AlpLanes { using D = alp_d2; using U = alp_u2; using I = alp_i2; };
#if PAGEENCODE_X86_DISPATCH
typedef double alp_d4 __attribute__((vector_size(32)));
typedef uint64_t alp_u4 __attribute__((vector_size(32)));
typedef int64_t alp_i4 __attribute__((vector_size(32)));
template <>
struct AlpLanes<true> { using D = alp_d4; using U = alp_u4; using I = alp_i4; };
#endif
// Signed 64-bit lane compares in one instruction: the AVX2 copies, arm64, x86 built with SSE4.2. Baseline x86-64 has
// none, and there the minimum and maximum are scalar.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SSE4_2__)
template <bool A> constexpr bool alp_vector_minmax = A;
#else
template <bool A> constexpr bool alp_vector_minmax = true;
#endif

// One pass over m values under (e, f): r[j] and the flags exc[j] (bit 0: outside the fast range, retry on the scalar
// path; bit 1: no round trip). Returns how many values have a flag. A: the AVX2 copy.
template <bool A>
PAGEENCODE_INLINE size_t alp_scan(const double* __restrict s, size_t m, int e, int f, int64_t* __restrict r,
                                  uint64_t* __restrict exc) {
    using D = typename AlpLanes<A>::D; using U = typename AlpLanes<A>::U; using I = typename AlpLanes<A>::I;
    constexpr size_t L = sizeof(D) / 8;
    const double a = F10[e], b = IF10[f], c = F10[f], d = IF10[e];
    const uint64_t mbits = dbits(alp_magic), absmask = ~(uint64_t(1) << 63);
    I usable = I{};   // minus the count of values without a flag
    size_t j = 0;
    for (const size_t whole = m - m % L; j < whole; j += L) {   // (an end computed once: clang's loop is shorter)
        D v;
        std::memcpy(&v, s + j, sizeof v);
        const D x = v * a * b;
        const I in = (D)((U)x & absmask) < alp_fast_limit;   // all ones inside the fast range; 0 for NaN and Inf
        const D y = (D)((U)x & (U)in) + alp_magic;
        const D back = (y - alp_magic) * c * d;
        const I ok = in & ((U)back == (U)v);                 // in range and a round trip: all ones
        const I ri = (I)((U)y - mbits);
        // 1 outside the range, 2 inside it without a round trip, 0 when usable: with all ones as -1, 2 ok - in + 1
        const U ex = (U)(ok + ok - in) + 1;
        std::memcpy(r + j, &ri, sizeof ri);
        std::memcpy(exc + j, &ex, sizeof ex);
        usable += ok;
    }
    size_t flagged = j;
    for (size_t k = 0; k < L; ++k) flagged += size_t(usable[k]);
    for (; j < m; ++j) {   // the last m % L values: the same steps, one value at a time
        const double v = s[j];
        const double x = v * a * b;
        const uint64_t in = uint64_t(std::fabs(x) < alp_fast_limit);
        const double y = bitsd(dbits(x) & (uint64_t(0) - in)) + alp_magic;
        const double back = (y - alp_magic) * c * d;
        const uint64_t bad = uint64_t(dbits(back) != dbits(v));
        r[j] = int64_t(dbits(y) - mbits);
        exc[j] = (in ^ 1) | ((in & bad) << 1);
        flagged += exc[j] != 0;
    }
    return flagged;
}

// The minimum and maximum of r[0, m), into mn and mx (which hold the range so far): with exc, of the values whose
// flags are 0 only. Where 64-bit lanes compare, four independent pairs of running vectors: a minimum is a compare
// and a select on the one before, five cycles in a chain, and one pair would bound the loop.
template <bool A>
PAGEENCODE_INLINE void alp_range(const int64_t* r, const uint64_t* exc, size_t m, int64_t& mn, int64_t& mx) {
    size_t j = 0;
    if constexpr (alp_vector_minmax<A>) {
        using U = typename AlpLanes<A>::U; using I = typename AlpLanes<A>::I;
        constexpr size_t L = sizeof(I) / 8, K = 4;
        const I mn0 = I{} + mn, mx0 = I{} + mx;
        I mnv[K] = {mn0, mn0, mn0, mn0}, mxv[K] = {mx0, mx0, mx0, mx0};
        const auto step = [&](size_t at, size_t k) __attribute__((always_inline)) {
            I x;
            std::memcpy(&x, r + at, sizeof x);
            I lt = x < mnv[k], gt = x > mxv[k];
            if (exc) {
                U ex;
                std::memcpy(&ex, exc + at, sizeof ex);
                const I ok = ex == 0;
                lt &= ok;
                gt &= ok;
            }
            mnv[k] = (x & lt) | (mnv[k] & ~lt);
            mxv[k] = (x & gt) | (mxv[k] & ~gt);
        };
        for (const size_t whole = m - m % (K * L); j < whole; j += K * L)
            unrolled<K>([&](size_t k) __attribute__((always_inline)) { step(j + k * L, k); });
        for (const size_t whole = m - m % L; j < whole; j += L) step(j, 0);
        unrolled<K>([&](size_t k) __attribute__((always_inline)) {
            for (size_t i = 0; i < L; ++i) {
                mn = mnv[k][i] < mn ? mnv[k][i] : mn;
                mx = mxv[k][i] > mx ? mxv[k][i] : mx;
            }
        });
    }
    for (; j < m; ++j) {
        if (exc && exc[j]) continue;
        mn = r[j] < mn ? r[j] : mn;
        mx = r[j] > mx ? r[j] : mx;
    }
}

// Exact bits for m contiguous values under (e, f): bit_width * m + 80 per
// exception (16-bit position + 64-bit value).
template <bool A>
PAGEENCODE_INLINE double alp_cost(const double* s, size_t m, int e, int f, int64_t* r, uint64_t* exc) {
    const size_t flagged = alp_scan<A>(s, m, e, f, r, exc);
    int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
    alp_range<A>(r, exc, m, mn, mx);
    size_t n_exc = flagged;
    if (flagged) {
        for (size_t j = 0; j < m; ++j) {
            int64_t value;
            if ((exc[j] & 1) && alp_one(s[j], e, f, value)) {  // large magnitudes
                --n_exc;
                mn = std::min(mn, value);
                mx = std::max(mx, value);
            }
        }
    }
    const int bw = n_exc == m ? 0 : bits_for(uint64_t(mx) - uint64_t(mn));
    return double(bw) * double(m) + double(n_exc) * 80.0;
}

struct AlpScratch {
    std::vector<int64_t> ints, r;
    std::vector<uint64_t> exc, exc2;
    std::vector<double> sample;
    std::vector<uint64_t> rel;
    std::vector<uint16_t> exc_pos;
    std::vector<double> exc_val;
    std::vector<std::pair<int, int>> combos;
};

// Up to `want` equidistant values of v[0, count), copied contiguously.
PAGEENCODE_INLINE size_t alp_sample(const double* v, size_t count, size_t want, std::vector<double>& out) {
    const size_t m = std::min(count, want);
    const size_t step = count <= want ? 1 : count / want;
    out.resize(m);
    for (size_t j = 0; j < m; ++j) out[j] = v[j * step];
    return m;
}

template <bool A>
PAGEENCODE_INLINE void alp_choose_combos(const double* v, size_t n, AlpScratch& s) {
    const size_t nv = (n + alp_vector - 1) / alp_vector;
    const size_t sampled = std::min(alp_l1_vectors, nv);
    std::array<int, (alp_max_e + 1) * (alp_max_e + 1)> wins{};   // fixed-size: no allocation per page
    std::array<double, (alp_max_e + 1) * (alp_max_e + 1)> cost_sum{};
    s.ints.resize(alp_vector);
    s.exc.resize(alp_vector);
    for (size_t k = 0; k < sampled; ++k) {
        const size_t vec = sampled == 1 ? 0 : k * (nv - 1) / (sampled - 1);
        const size_t first = vec * alp_vector, count = std::min(alp_vector, n - first);
        const size_t m = alp_sample(v + first, count, alp_l1_values, s.sample);
        double best = std::numeric_limits<double>::infinity();
        int be = 0, bf = 0;
        for (int e = alp_max_e; e >= 0; --e) {
            for (int f = e; f >= 0; --f) {
                const double c = alp_cost<A>(s.sample.data(), m, e, f, s.ints.data(), s.exc.data());
                cost_sum[size_t(e * (alp_max_e + 1) + f)] += c;
                if (c < best) {
                    best = c;
                    be = e;
                    bf = f;
                }
            }
        }
        ++wins[size_t(be * (alp_max_e + 1) + bf)];
    }
    std::array<int, alp_l1_vectors> order;   // each sampled vector wins one combination: at most alp_l1_vectors
    size_t no = 0;
    for (int i = 0; i < int(wins.size()) && no < order.size(); ++i)   // the bound always holds; it tells GCC so
        if (wins[size_t(i)] > 0) order[no++] = i;
    // Most wins first, then the lower cost. A stable insertion sort: ties keep index order on every platform (std::sort
    // is not stable, and libc++ orders small ranges differently); for up to 16 values it is what libstdc++'s
    // std::sort does, so the bytes are unchanged.
    auto before = [&](int a, int b) {
        if (wins[size_t(a)] != wins[size_t(b)]) return wins[size_t(a)] > wins[size_t(b)];
        return cost_sum[size_t(a)] < cost_sum[size_t(b)];
    };
    for (size_t i = 1; i < no; ++i) {
        const int v = order[i];
        size_t j = i;
        for (; j > 0 && before(v, order[j - 1]); --j) order[j] = order[j - 1];
        order[j] = v;
    }
    no = std::min<size_t>(no, 5);
    s.combos.clear();
    for (size_t k = 0; k < no; ++k) s.combos.emplace_back(order[k] / (alp_max_e + 1), order[k] % (alp_max_e + 1));
    if (s.combos.empty()) s.combos.emplace_back(0, 0);
}

template <bool A>
PAGEENCODE_INLINE void alp_encode_vector(const double* v, size_t count, int e, int f, AlpScratch& s, Bytes& out) {
    s.ints.resize(count);
    s.exc.resize(count);
    s.exc_pos.clear();
    s.exc_val.clear();
    if (alp_scan<A>(v, count, e, f, s.ints.data(), s.exc.data())) {   // only then is there anything to retry or store
        for (size_t j = 0; j < count; ++j) {
            if (!s.exc[j]) continue;
            int64_t r;
            if (!(s.exc[j] & 2) && alp_one(v[j], e, f, r)) {
                s.ints[j] = r;
                s.exc[j] = 0;
            } else {
                s.exc_pos.push_back(uint16_t(j));
                s.exc_val.push_back(v[j]);
            }
        }
    }
    if (!s.exc_pos.empty()) {
        int64_t placeholder = 0;  // the first non-exception value, or 0 (spec)
        for (size_t j = 0; j < count; ++j)
            if (!s.exc[j]) {
                placeholder = s.ints[j];
                break;
            }
        for (uint16_t j : s.exc_pos) s.ints[j] = placeholder;
    }
    int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
    alp_range<A>(s.ints.data(), nullptr, count, mn, mx);
    if (!count) mn = mx = 0;
    const int bw = bits_for(uint64_t(mx) - uint64_t(mn));
    s.rel.resize(count);
    {
        using U = typename AlpLanes<A>::U;
        constexpr size_t L = sizeof(U) / 8;
        const int64_t* __restrict ints = s.ints.data();
        uint64_t* __restrict rel = s.rel.data();
        const uint64_t base = uint64_t(mn);
        size_t j = 0;
        for (const size_t whole = count - count % L; j < whole; j += L) {
            U x;
            std::memcpy(&x, ints + j, sizeof x);
            x -= base;
            std::memcpy(rel + j, &x, sizeof x);
        }
        for (; j < count; ++j) rel[j] = uint64_t(ints[j]) - base;
    }
    out.push_back(uint8_t(e));
    out.push_back(uint8_t(f));
    put_le<uint16_t>(out, uint16_t(s.exc_pos.size()));
    put_le<int64_t>(out, mn);
    out.push_back(uint8_t(bw));
    const auto& pack = pack_table<uint64_t>();
    const size_t full = count - count % 32;
    {
        const size_t at = out.size();
        out.resize(at + full / 32 * size_t(bw) * 4);
        uint8_t* p = out.data() + at;
        for (size_t j = 0; j < full; j += 32) p = pack[size_t(bw)](s.rel.data() + j, p);
    }
    if (full < count) pack_tail<uint64_t>(s.rel.data() + full, count - full, bw, out);
    const size_t at = out.size();
    out.resize(at + s.exc_pos.size() * 10);
    if (!s.exc_pos.empty()) {
#if PAGEENCODE_BIG_ENDIAN
        copy_to_le(out.data() + at, s.exc_pos.data(), s.exc_pos.size());
        copy_to_le(out.data() + at + s.exc_pos.size() * 2, s.exc_val.data(), s.exc_val.size());
#else
        std::memcpy(out.data() + at, s.exc_pos.data(), s.exc_pos.size() * 2);
        std::memcpy(out.data() + at + s.exc_pos.size() * 2, s.exc_val.data(), s.exc_val.size() * 8);
#endif
    }
}

template <bool A>
PAGEENCODE_INLINE void alp_encode_body(const double* v, size_t n, AlpScratch& s, Bytes& out) {
    out.clear();
    out.push_back(0);  // compression_mode: ALP
    out.push_back(0);  // integer_encoding: FOR + bit packing
    out.push_back(uint8_t(alp_log_vector));
    put_le<int32_t>(out, int32_t(n));
    const size_t nv = (n + alp_vector - 1) / alp_vector;
    const size_t offsets_at = out.size();
    out.resize(offsets_at + nv * 4);
    alp_choose_combos<A>(v, n, s);
    s.r.resize(alp_vector);
    s.exc2.resize(alp_vector);
    for (size_t k = 0; k < nv; ++k) {
        const size_t first = k * alp_vector, count = std::min(alp_vector, n - first);
        int e = s.combos[0].first, f = s.combos[0].second;
        if (s.combos.size() > 1) {
            const size_t m = alp_sample(v + first, count, alp_l2_values, s.sample);
            double best = std::numeric_limits<double>::infinity();
            for (const auto& c : s.combos) {
                const double cost = alp_cost<A>(s.sample.data(), m, c.first, c.second, s.r.data(), s.exc2.data());
                if (cost < best) {
                    best = cost;
                    e = c.first;
                    f = c.second;
                }
            }
        }
        if (out.size() - offsets_at > UINT32_MAX) fail("ALP: the page is too large for its 32-bit offsets");   // past 4 GiB
        const uint32_t offset = uint32_t(out.size() - offsets_at);
#if PAGEENCODE_BIG_ENDIAN
        store_le(out.data() + offsets_at + k * 4, offset);
#else
        std::memcpy(out.data() + offsets_at + k * 4, &offset, 4);
#endif
        alp_encode_vector<A>(v + first, count, e, f, s, out);
    }
}

inline void alp_encode_plain(const double* v, size_t n, AlpScratch& s, Bytes& out) { alp_encode_body<false>(v, n, s, out); }
#if PAGEENCODE_X86_DISPATCH
PAGEENCODE_AVX2 inline void alp_encode_avx2(const double* v, size_t n, AlpScratch& s, Bytes& out) { alp_encode_body<true>(v, n, s, out); }
#endif
inline void alp_encode(const double* v, size_t n, AlpScratch& s, Bytes& out) {
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return alp_encode_avx2(v, n, s, out);
#endif
    alp_encode_plain(v, n, s, out);
}

// Every offset, width, exponent and exception is checked against the buffer and the vector before it is used. The
// vectors are contiguous: the first right after the offset table, each next where the one before ends, the last at
// the end of the buffer (no trailing bytes).
inline void alp_decode(const uint8_t* p, size_t size, size_t n, double* out) {
    if (size < 7 || p[0] != 0 || p[1] != 0) fail("bad ALP header");
    if (p[2] < 3 || p[2] > 15) fail("bad ALP vector size");   // log2 of the vector size: 3-15, as the spec requires
    const size_t vs = size_t(1) << p[2];
    const int32_t total = get_le<int32_t>(p + 3);
    if (total < 0 || size_t(total) != n) fail("unexpected ALP header");
    const size_t nv = (n + vs - 1) / vs;
    const uint8_t* end = p + size;
    const uint8_t* offsets = p + 7;
    if (size_t(end - offsets) / 4 < nv) fail("truncated ALP offsets");
    size_t at = nv * 4;   // where the next vector must start, from the offset table's start
    const auto& unpack = unpack_table<uint64_t>();
    const uint64_t mbits = dbits(alp_magic);
    uint64_t buf[32];
    for (size_t k = 0; k < nv; ++k) {
        const uint32_t off = get_le<uint32_t>(offsets + k * 4);
        if (off != at || size_t(end - offsets) - off < 13) fail("bad ALP vector offset");
        const uint8_t* q = offsets + off;
        const int e = q[0], f = q[1];
        const size_t exc = get_le<uint16_t>(q + 2);
        const int64_t mn = get_le<int64_t>(q + 4);
        const int bw = q[12];
        const uint8_t* data = q + 13;
        const size_t first = k * vs, count = std::min(vs, n - first);
        if (e > alp_max_e || f > e || bw > 64 || exc > count) fail("bad ALP vector header");
        const size_t body = (count * size_t(bw) + 7) / 8 + exc * 10;
        if (size_t(end - data) < body) fail("truncated ALP vector");
        at = off + 13 + body;
        const double a = F10[f], b = IF10[e];
        double* o = out + first;
        // Fast conversion when every value of this vector is within +-2^51.
        const uint64_t span = bw >= 64 ? ~uint64_t(0) : (uint64_t(1) << bw) - 1;
        const bool fast = mn >= -int64_t(alp_fast_limit) && span < uint64_t(alp_fast_limit) &&
                          mn < int64_t(alp_fast_limit) - int64_t(span);   // mn + span < 2^51, without overflow
        auto convert = [&](const uint64_t* u, size_t m, double* dst) {
            if (fast) {
                for (size_t t = 0; t < m; ++t) dst[t] = (bitsd(u[t] + uint64_t(mn) + mbits) - alp_magic) * a * b;
            } else {
                for (size_t t = 0; t < m; ++t) dst[t] = double(int64_t(u[t] + uint64_t(mn))) * a * b;
            }
        };
        size_t j = 0;
        for (; j + 32 <= count; j += 32) {
            data = unpack[size_t(bw)](data, buf);
            convert(buf, 32, o + j);
        }
        if (j < count) {
            unpack_tail<uint64_t>(data, count - j, bw, buf);
            data += ((count - j) * size_t(bw) + 7) / 8;
            convert(buf, count - j, o + j);
        }
        const uint8_t* pos = data;
        const uint8_t* val = data + exc * 2;
        uint16_t last = 0;   // the largest position, in a loop of its own (vectorized), then the stores unchecked
        for (size_t x = 0; x < exc; ++x) last = std::max(last, get_le<uint16_t>(pos + x * 2));
        if (exc && last >= count) fail("ALP exception position out of range");
        for (size_t x = 0; x < exc; ++x) o[get_le<uint16_t>(pos + x * 2)] = get_le<double>(val + x * 8);
    }
    if (at != size_t(end - offsets)) fail("trailing ALP bytes");
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_ALP_HPP
