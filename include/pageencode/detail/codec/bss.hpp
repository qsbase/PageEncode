// BYTE_STREAM_SPLIT encode and decode, with the AVX2 wide kernels and the alignment peel.
#ifndef PAGEENCODE_DETAIL_CODEC_BSS_HPP
#define PAGEENCODE_DETAIL_CODEC_BSS_HPP
#include "../common.hpp"

namespace pageencode {
namespace detail {
namespace codec {
// ---------------------------------------------------------------------- BSS
// BYTE_STREAM_SPLIT: stream k holds byte k of every value. 16 values at a time
// as a byte transpose of W 16-byte registers by interleave stages: register j
// of the next stage is the low (j even) or high (j odd) byte interleave of
// registers j/2 and j/2 + W/2. log2(W) stages turn streams into values
// (decode); 4 stages turn values into streams (encode). Portable vector
// extensions (SSE2, AVX2 or NEON shuffles); scalar for the tail and other widths.

typedef uint8_t bv16 __attribute__((vector_size(16)));

#if defined(PAGEENCODE_SHUFFLE) && PAGEENCODE_X86_DISPATCH
// 32-byte registers for the AVX2 copies: each 128-bit half holds its own block of 16 values, and the interleaves stay
// within halves (as AVX2's byte unpacks do), so it is the same network on two blocks at once. The interleaves are
// macros (expressions), not functions: a function returning a 32-byte vector, compiled without AVX, changes the ABI.
#define PAGEENCODE_BSS_WIDE 1
typedef uint8_t bv32 __attribute__((vector_size(32)));
#define PAGEENCODE_ZIPLO8_32(a, b)                                                                                    \
    PAGEENCODE_SHUFFLE(a, b, 0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 16, 48, 17, 49, 18, 50, 19, 51, \
               20, 52, 21, 53, 22, 54, 23, 55)
#define PAGEENCODE_ZIPHI8_32(a, b)                                                                                      \
    PAGEENCODE_SHUFFLE(a, b, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47, 24, 56, 25, 57, 26, 58, 27, \
               59, 28, 60, 29, 61, 30, 62, 31, 63)
#endif

#ifdef PAGEENCODE_SHUFFLE
// Everything below that runs over the registers of one step, or over the stages, is straight-line code (unrolled<N>
// or a template recursion). This lets the compiler keep the temporaries in registers at -O2.

// The low and the high byte interleave of a and b (by reference: see the note on 32-byte vectors above).
template <class V>
PAGEENCODE_INLINE void bss_zip(const V& a, const V& b, V& lo, V& hi) {
    if constexpr (sizeof(V) == 16) {
        lo = PAGEENCODE_SHUFFLE(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        hi = PAGEENCODE_SHUFFLE(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    } else {
#ifdef PAGEENCODE_BSS_WIDE
        lo = PAGEENCODE_ZIPLO8_32(a, b);
        hi = PAGEENCODE_ZIPHI8_32(a, b);
#endif
    }
}
// S interleave stages on W registers, alternating between r and t; returns the array that holds the result (r when
// S is even).
template <int W, int S, class V>
PAGEENCODE_INLINE V* bss_stages(V* r, V* t) {
    if constexpr (S == 0) {
        (void)t;
        return r;
    } else {
        unrolled<W / 2>([&](size_t j) __attribute__((always_inline)) { bss_zip(r[j], r[j + W / 2], t[2 * j], t[2 * j + 1]); });
        return bss_stages<W, S - 1, V>(t, r);
    }
}
#endif

// The AVX2 encode writes W streams in lockstep, n bytes apart. A scalar prefix aligns stream zero's first
// 32-byte store and avoids split cache-line stores in all streams when n is a multiple of 32.

// Rev: stream k at position W - 1 - k instead of k (a big-endian host's little-endian streams; see
// byte_stream_split.hpp). The same code with Rev false.
template <int W, bool Wide, bool Rev = false>
PAGEENCODE_INLINE void bss_encode_w(const uint8_t* src, size_t n, uint8_t* out) {
    constexpr auto at = [](size_t k) constexpr { return Rev ? size_t(W) - 1 - k : k; };   // stream k's position
    size_t i = 0;
#ifdef PAGEENCODE_BSS_WIDE
    if constexpr (Wide) {
        // the peel: one value at a time up to stream 0's 32-byte boundary
        for (const size_t h = std::min(n, size_t((32 - reinterpret_cast<uintptr_t>(out) % 32) % 32)); i < h; ++i)
            for (int k = 0; k < W; ++k) out[at(size_t(k)) * n + i] = src[i * W + k];
        for (; i + 32 <= n; i += 32) {
            bv32 r[W], t[W];
            unrolled<W>([&](size_t j) __attribute__((always_inline)) {
                std::memcpy(reinterpret_cast<uint8_t*>(&r[j]), src + i * W + 16 * j, 16);
                std::memcpy(reinterpret_cast<uint8_t*>(&r[j]) + 16, src + (i + 16) * W + 16 * j, 16);
            });
            const bv32* q = bss_stages<W, 4, bv32>(r, t);
            unrolled<W>([&](size_t k) __attribute__((always_inline)) { std::memcpy(out + at(k) * n + i, &q[k], 32); });
        }
    }
#endif
#ifdef PAGEENCODE_SHUFFLE
    for (; i + 16 <= n; i += 16) {
        bv16 r[W], t[W];
        unrolled<W>([&](size_t j) __attribute__((always_inline)) { std::memcpy(&r[j], src + i * W + 16 * j, 16); });
        const bv16* q = bss_stages<W, 4, bv16>(r, t);
        unrolled<W>([&](size_t k) __attribute__((always_inline)) { std::memcpy(out + at(k) * n + i, &q[k], 16); });
    }
#endif
    for (; i < n; ++i)
        for (int k = 0; k < W; ++k) out[at(size_t(k)) * n + i] = src[i * W + k];
}
#ifdef PAGEENCODE_BSS_WIDE
// 8-byte decode for the AVX2 copy, 32 values per step: byte, then 16-bit interleaves of register pairs, a 64-bit
// lane permute (0, 2, 1, 3), then 32-bit interleaves; same sequence as blosc's unshuffle8 (one instruction each).
typedef uint16_t hv16 __attribute__((vector_size(32)));
typedef uint32_t wv8 __attribute__((vector_size(32)));
typedef uint64_t qv4 __attribute__((vector_size(32)));
PAGEENCODE_INLINE void bss_decode8_wide(const uint8_t* const sp[8], size_t i, uint8_t* dst) {
    bv32 a[8], b[8];
    unrolled<8>([&](size_t j) __attribute__((always_inline)) { std::memcpy(&a[j], sp[j] + i, 32); });
    unrolled<4>([&](size_t j) __attribute__((always_inline)) { bss_zip(a[2 * j], a[2 * j + 1], b[j], b[4 + j]); });
    unrolled<4>([&](size_t j) __attribute__((always_inline)) {
        const hv16 x = (hv16)b[2 * j], y = (hv16)b[2 * j + 1];
        a[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 16, 1, 17, 2, 18, 3, 19, 8, 24, 9, 25, 10, 26, 11, 27);
        a[4 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 4, 20, 5, 21, 6, 22, 7, 23, 12, 28, 13, 29, 14, 30, 15, 31);
    });
    unrolled<8>([&](size_t j) __attribute__((always_inline)) { const qv4 q = (qv4)a[j]; a[j] = (bv32)PAGEENCODE_SHUFFLE(q, q, 0, 2, 1, 3); });
    unrolled<4>([&](size_t j) __attribute__((always_inline)) {
        const wv8 x = (wv8)a[2 * j], y = (wv8)a[2 * j + 1];
        b[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 8, 1, 9, 4, 12, 5, 13);
        b[4 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 2, 10, 3, 11, 6, 14, 7, 15);
    });
    // stored in the order 0, 2, 1, 3, 4, 6, 5, 7
    unrolled<8>([&](size_t j) __attribute__((always_inline)) { std::memcpy(dst + 32 * j, &b[(j & 4) | ((j & 1) << 1) | ((j >> 1) & 1)], 32); });
}

// 4-byte decode for the AVX2 copy, 32 values per step: byte, then 16-bit interleaves of register pairs, then 128-bit
// lane combines (blosc's unshuffle4 sequence, one instruction each).
PAGEENCODE_INLINE void bss_decode4_wide(const uint8_t* const sp[4], size_t i, uint8_t* dst) {
    bv32 a[4], b[4];
    unrolled<4>([&](size_t j) __attribute__((always_inline)) { std::memcpy(&a[j], sp[j] + i, 32); });
    unrolled<2>([&](size_t j) __attribute__((always_inline)) { bss_zip(a[2 * j], a[2 * j + 1], b[j], b[2 + j]); });
    unrolled<2>([&](size_t j) __attribute__((always_inline)) {
        const hv16 x = (hv16)b[2 * j], y = (hv16)b[2 * j + 1];
        a[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 16, 1, 17, 2, 18, 3, 19, 8, 24, 9, 25, 10, 26, 11, 27);
        a[2 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 4, 20, 5, 21, 6, 22, 7, 23, 12, 28, 13, 29, 14, 30, 15, 31);
    });
    const qv4 q0 = (qv4)a[0], q1 = (qv4)a[1], q2 = (qv4)a[2], q3 = (qv4)a[3];
    const qv4 r0 = PAGEENCODE_SHUFFLE(q0, q2, 0, 1, 4, 5), r1 = PAGEENCODE_SHUFFLE(q1, q3, 0, 1, 4, 5);
    const qv4 r2 = PAGEENCODE_SHUFFLE(q0, q2, 2, 3, 6, 7), r3 = PAGEENCODE_SHUFFLE(q1, q3, 2, 3, 6, 7);
    std::memcpy(dst, &r0, 32);
    std::memcpy(dst + 32, &r1, 32);
    std::memcpy(dst + 64, &r2, 32);
    std::memcpy(dst + 96, &r3, 32);
}
#endif

// W is 4 or 8 (2 and 3 interleave stages). Rev: stream k read from position W - 1 - k.
template <int W, bool Wide, bool Rev = false>
PAGEENCODE_INLINE void bss_decode_w(const uint8_t* in, size_t n, uint8_t* out) {
    constexpr int stages = W == 4 ? 2 : 3;
    constexpr auto at = [](size_t k) constexpr { return Rev ? size_t(W) - 1 - k : k; };
    size_t i = 0;
#ifdef PAGEENCODE_SHUFFLE
    const uint8_t* sp[W];   // stream pointers, computed once
    unrolled<W>([&](size_t k) __attribute__((always_inline)) { sp[k] = in + at(k) * n; });
#ifdef PAGEENCODE_BSS_WIDE
    if constexpr (Wide && W == 8)
        for (; i + 32 <= n; i += 32) bss_decode8_wide(sp, i, out + i * W);
    if constexpr (Wide && W == 4)
        for (; i + 32 <= n; i += 32) bss_decode4_wide(sp, i, out + i * W);
#endif
    for (; i + 16 <= n; i += 16) {
        bv16 r[W], t[W];
        unrolled<W>([&](size_t k) __attribute__((always_inline)) { std::memcpy(&r[k], sp[k] + i, 16); });
        const bv16* q = bss_stages<W, stages, bv16>(r, t);
        unrolled<W>([&](size_t j) __attribute__((always_inline)) { std::memcpy(out + i * W + 16 * j, &q[j], 16); });
    }
#endif
    for (; i < n; ++i)
        for (int k = 0; k < W; ++k) out[i * W + k] = in[at(size_t(k)) * n + i];
}
// any width w (vector kernels for 4 and 8); Rev: stream k at position w - 1 - k
template <bool Wide, bool Rev = false>
PAGEENCODE_INLINE void bss_encode_body(const uint8_t* src, size_t n, size_t w, uint8_t* out) {
    if (w == 4) bss_encode_w<4, Wide, Rev>(src, n, out);
    else if (w == 8) bss_encode_w<8, Wide, Rev>(src, n, out);
    else
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < w; ++k) out[(Rev ? w - 1 - k : k) * n + i] = src[i * w + k];
}
template <bool Wide, bool Rev = false>
PAGEENCODE_INLINE void bss_decode_body(const uint8_t* in, size_t n, size_t w, uint8_t* out) {
    if (w == 4) bss_decode_w<4, Wide, Rev>(in, n, out);
    else if (w == 8) bss_decode_w<8, Wide, Rev>(in, n, out);
    else
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < w; ++k) out[i * w + k] = in[(Rev ? w - 1 - k : k) * n + i];
}
template <bool Rev = false>
inline void bss_encode_plain(const uint8_t* src, size_t n, size_t w, uint8_t* out) { bss_encode_body<false, Rev>(src, n, w, out); }
template <bool Rev = false>
inline void bss_decode_plain(const uint8_t* in, size_t n, size_t w, uint8_t* out) { bss_decode_body<false, Rev>(in, n, w, out); }
#if PAGEENCODE_X86_DISPATCH
template <bool Rev = false>
PAGEENCODE_AVX2 inline void bss_encode_avx2(const uint8_t* src, size_t n, size_t w, uint8_t* out) { bss_encode_body<true, Rev>(src, n, w, out); }
template <bool Rev = false>
PAGEENCODE_AVX2 inline void bss_decode_avx2(const uint8_t* in, size_t n, size_t w, uint8_t* out) { bss_decode_body<true, Rev>(in, n, w, out); }
#endif

inline void bss_encode(const uint8_t* src, size_t n, size_t w, Bytes& out) {
    out.resize(n * w);
#if PAGEENCODE_BIG_ENDIAN
    // stream k is byte k of each value's little-endian form: its native byte w - 1 - k
    for (size_t k = 0; k < w; ++k)
        for (size_t i = 0; i < n; ++i) out[k * n + i] = src[i * w + w - 1 - k];
    return;
#endif
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return bss_encode_avx2(src, n, w, out.data());
#endif
    bss_encode_plain(src, n, w, out.data());
}
// size: the encoded bytes, exactly n * w.
inline void bss_decode(const uint8_t* in, size_t size, size_t n, size_t w, uint8_t* out) {
    if (w == 0 || size % w || size / w != n) fail("BSS size does not match the page");
#if PAGEENCODE_BIG_ENDIAN
    // stream k is byte k of each value's little-endian form: its native byte w - 1 - k
    for (size_t k = 0; k < w; ++k)
        for (size_t i = 0; i < n; ++i) out[i * w + w - 1 - k] = in[k * n + i];
    return;
#endif
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return bss_decode_avx2(in, n, w, out);
#endif
    bss_decode_plain(in, n, w, out);
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_BSS_HPP
