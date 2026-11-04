#pragma once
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

#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
#define PAGEENCODE_SHUFFLE __builtin_shufflevector
#endif

typedef uint8_t bv16 __attribute__((vector_size(16)));

#ifdef PAGEENCODE_SHUFFLE
PAGEENCODE_INLINE bv16 zip_lo8(bv16 a, bv16 b) {
    return PAGEENCODE_SHUFFLE(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}
PAGEENCODE_INLINE bv16 zip_hi8(bv16 a, bv16 b) {
    return PAGEENCODE_SHUFFLE(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}
template <int W>
PAGEENCODE_INLINE void bss_stages(bv16 (&r)[W], int stages) {
    for (int st = 0; st < stages; ++st) {
        bv16 t[W];
        for (int j = 0; j < W / 2; ++j) {
            t[2 * j] = zip_lo8(r[j], r[j + W / 2]);
            t[2 * j + 1] = zip_hi8(r[j], r[j + W / 2]);
        }
        for (int j = 0; j < W; ++j) r[j] = t[j];
    }
}

#endif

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
template <int W>
PAGEENCODE_INLINE void bss_stages_v(bv32 (&r)[W], int stages) {
    for (int st = 0; st < stages; ++st) {
        bv32 t[W];
        for (int j = 0; j < W / 2; ++j) {
            t[2 * j] = PAGEENCODE_ZIPLO8_32(r[j], r[j + W / 2]);
            t[2 * j + 1] = PAGEENCODE_ZIPHI8_32(r[j], r[j + W / 2]);
        }
        for (int j = 0; j < W; ++j) r[j] = t[j];
    }
}
#endif

#ifndef PAGEENCODE_BSS_PEEL
#define PAGEENCODE_BSS_PEEL 0
#endif

template <int W, bool Wide>
PAGEENCODE_INLINE void bss_encode_w(const uint8_t* src, size_t n, uint8_t* out) {
    size_t i = 0;
#ifdef PAGEENCODE_BSS_WIDE
    if constexpr (Wide) {
#if PAGEENCODE_BSS_PEEL
        for (const size_t h = std::min(n, size_t((32 - reinterpret_cast<uintptr_t>(out) % 32) % 32)); i < h; ++i)
            for (int k = 0; k < W; ++k) out[size_t(k) * n + i] = src[i * W + k];
#endif
        for (; i + 32 <= n; i += 32) {
            bv32 r[W];
            for (int j = 0; j < W; ++j) {
                std::memcpy(reinterpret_cast<uint8_t*>(&r[j]), src + i * W + 16 * j, 16);
                std::memcpy(reinterpret_cast<uint8_t*>(&r[j]) + 16, src + (i + 16) * W + 16 * j, 16);
            }
            bss_stages_v<W>(r, 4);
            for (int k = 0; k < W; ++k) std::memcpy(out + size_t(k) * n + i, &r[k], 32);
        }
    }
#endif
#ifdef PAGEENCODE_SHUFFLE
    for (; i + 16 <= n; i += 16) {
        bv16 r[W];
        for (int j = 0; j < W; ++j) std::memcpy(&r[j], src + i * W + 16 * j, 16);
        bss_stages<W>(r, 4);
        for (int k = 0; k < W; ++k) std::memcpy(out + size_t(k) * n + i, &r[k], 16);
    }
#endif
    for (; i < n; ++i)
        for (int k = 0; k < W; ++k) out[size_t(k) * n + i] = src[i * W + k];
}
#ifdef PAGEENCODE_BSS_WIDE
// 8-byte decode for the AVX2 copy, 32 values per step: byte, then 16-bit interleaves of register pairs, a 64-bit
// lane permute (0, 2, 1, 3), then 32-bit interleaves; same sequence as blosc's unshuffle8 (one instruction each).
typedef uint16_t hv16 __attribute__((vector_size(32)));
typedef uint32_t wv8 __attribute__((vector_size(32)));
typedef uint64_t qv4 __attribute__((vector_size(32)));
PAGEENCODE_INLINE void bss_decode8_wide(const uint8_t* const sp[8], size_t i, uint8_t* dst) {
    bv32 a[8], b[8];
    for (int j = 0; j < 8; ++j) std::memcpy(&a[j], sp[j] + i, 32);
    for (int j = 0; j < 4; ++j) {
        b[j] = PAGEENCODE_ZIPLO8_32(a[2 * j], a[2 * j + 1]);
        b[4 + j] = PAGEENCODE_ZIPHI8_32(a[2 * j], a[2 * j + 1]);
    }
    for (int j = 0; j < 4; ++j) {
        const hv16 x = (hv16)b[2 * j], y = (hv16)b[2 * j + 1];
        a[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 16, 1, 17, 2, 18, 3, 19, 8, 24, 9, 25, 10, 26, 11, 27);
        a[4 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 4, 20, 5, 21, 6, 22, 7, 23, 12, 28, 13, 29, 14, 30, 15, 31);
    }
    for (int j = 0; j < 8; ++j) { const qv4 q = (qv4)a[j]; a[j] = (bv32)PAGEENCODE_SHUFFLE(q, q, 0, 2, 1, 3); }
    for (int j = 0; j < 4; ++j) {
        const wv8 x = (wv8)a[2 * j], y = (wv8)a[2 * j + 1];
        b[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 8, 1, 9, 4, 12, 5, 13);
        b[4 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 2, 10, 3, 11, 6, 14, 7, 15);
    }
    static constexpr int order[8] = {0, 2, 1, 3, 4, 6, 5, 7};
    for (int j = 0; j < 8; ++j) std::memcpy(dst + 32 * j, &b[order[j]], 32);
}
#endif

#ifdef PAGEENCODE_BSS_WIDE
// 4-byte decode for the AVX2 copy, 32 values per step: byte, then 16-bit interleaves of register pairs, then 128-bit
// lane combines (blosc's unshuffle4 sequence, one instruction each).
PAGEENCODE_INLINE void bss_decode4_wide(const uint8_t* const sp[4], size_t i, uint8_t* dst) {
    bv32 a[4], b[4];
    for (int j = 0; j < 4; ++j) std::memcpy(&a[j], sp[j] + i, 32);
    for (int j = 0; j < 2; ++j) {
        b[j] = PAGEENCODE_ZIPLO8_32(a[2 * j], a[2 * j + 1]);
        b[2 + j] = PAGEENCODE_ZIPHI8_32(a[2 * j], a[2 * j + 1]);
    }
    for (int j = 0; j < 2; ++j) {
        const hv16 x = (hv16)b[2 * j], y = (hv16)b[2 * j + 1];
        a[j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 0, 16, 1, 17, 2, 18, 3, 19, 8, 24, 9, 25, 10, 26, 11, 27);
        a[2 + j] = (bv32)PAGEENCODE_SHUFFLE(x, y, 4, 20, 5, 21, 6, 22, 7, 23, 12, 28, 13, 29, 14, 30, 15, 31);
    }
    const qv4 q0 = (qv4)a[0], q1 = (qv4)a[1], q2 = (qv4)a[2], q3 = (qv4)a[3];
    const qv4 r0 = PAGEENCODE_SHUFFLE(q0, q2, 0, 1, 4, 5), r1 = PAGEENCODE_SHUFFLE(q1, q3, 0, 1, 4, 5);
    const qv4 r2 = PAGEENCODE_SHUFFLE(q0, q2, 2, 3, 6, 7), r3 = PAGEENCODE_SHUFFLE(q1, q3, 2, 3, 6, 7);
    std::memcpy(dst, &r0, 32);
    std::memcpy(dst + 32, &r1, 32);
    std::memcpy(dst + 64, &r2, 32);
    std::memcpy(dst + 96, &r3, 32);
}
#endif

template <int W, bool Wide>
PAGEENCODE_INLINE void bss_decode_w(const uint8_t* in, size_t n, uint8_t* out) {
    constexpr int stages = W == 2 ? 1 : W == 4 ? 2 : W == 8 ? 3 : 4;
    size_t i = 0;
#ifdef PAGEENCODE_SHUFFLE
    const uint8_t* sp[W];   // stream pointers, computed once
    for (int k = 0; k < W; ++k) sp[k] = in + size_t(k) * n;
    (void)sp;
#ifdef PAGEENCODE_BSS_WIDE
    if constexpr (Wide && W == 8)
        for (; i + 32 <= n; i += 32) bss_decode8_wide(sp, i, out + i * W);
    if constexpr (Wide && W == 4)
        for (; i + 32 <= n; i += 32) bss_decode4_wide(sp, i, out + i * W);
    if constexpr (Wide)
        for (; i + 32 <= n; i += 32) {
            bv32 r[W];
            for (int k = 0; k < W; ++k) std::memcpy(&r[k], sp[k] + i, 32);
            bss_stages_v<W>(r, stages);
            // pair the low halves (block A) and the high halves (block B) of registers j, j + 1: full 32-byte stores
            for (int j = 0; j < W; j += 2) {
                const bv32 a = PAGEENCODE_SHUFFLE(r[j], r[j + 1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                          32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47);
                const bv32 b = PAGEENCODE_SHUFFLE(r[j], r[j + 1], 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                          48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63);
                std::memcpy(out + i * W + 16 * j, &a, 32);
                std::memcpy(out + (i + 16) * W + 16 * j, &b, 32);
            }
        }
#endif
    for (; i + 16 <= n; i += 16) {
        bv16 r[W];
        for (int k = 0; k < W; ++k) std::memcpy(&r[k], in + size_t(k) * n + i, 16);
        bss_stages<W>(r, stages);
        for (int j = 0; j < W; ++j) std::memcpy(out + i * W + 16 * j, &r[j], 16);
    }
#endif
    for (; i < n; ++i)
        for (int k = 0; k < W; ++k) out[i * W + k] = in[size_t(k) * n + i];
}
template <bool Wide>
PAGEENCODE_INLINE void bss_encode_body(const uint8_t* src, size_t n, size_t w, uint8_t* out) {
    if (w == 4) bss_encode_w<4, Wide>(src, n, out);
    else if (w == 8) bss_encode_w<8, Wide>(src, n, out);
    else
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < w; ++k) out[k * n + i] = src[i * w + k];
}
template <bool Wide>
PAGEENCODE_INLINE void bss_decode_body(const uint8_t* in, size_t n, size_t w, uint8_t* out) {
    if (w == 4) bss_decode_w<4, Wide>(in, n, out);
    else if (w == 8) bss_decode_w<8, Wide>(in, n, out);
    else
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < w; ++k) out[i * w + k] = in[k * n + i];
}
inline void bss_encode_plain(const uint8_t* src, size_t n, size_t w, uint8_t* out) { bss_encode_body<false>(src, n, w, out); }
inline void bss_decode_plain(const uint8_t* in, size_t n, size_t w, uint8_t* out) { bss_decode_body<false>(in, n, w, out); }
#if PAGEENCODE_X86_DISPATCH
PAGEENCODE_AVX2 inline void bss_encode_avx2(const uint8_t* src, size_t n, size_t w, uint8_t* out) { bss_encode_body<true>(src, n, w, out); }
PAGEENCODE_AVX2 inline void bss_decode_avx2(const uint8_t* in, size_t n, size_t w, uint8_t* out) { bss_decode_body<true>(in, n, w, out); }
#endif

inline void bss_encode(const uint8_t* src, size_t n, size_t w, Bytes& out) {
    out.resize(n * w);
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return bss_encode_avx2(src, n, w, out.data());
#endif
    bss_encode_plain(src, n, w, out.data());
}
// size: the encoded bytes, exactly n * w.
inline void bss_decode(const uint8_t* in, size_t size, size_t n, size_t w, uint8_t* out) {
    if (w == 0 || size % w || size / w != n) fail("BSS size does not match the page");
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return bss_decode_avx2(in, n, w, out);
#endif
    bss_decode_plain(in, n, w, out);
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode
