// Bit packing of 32-value groups at every width, with AVX2 unpack tables (DBP, DICT indices, ALP).
#ifndef PAGEENCODE_DETAIL_CODEC_BITPACK_HPP
#define PAGEENCODE_DETAIL_CODEC_BITPACK_HPP
#include "../common.hpp"
#if defined(__SSE2__) && !PAGEENCODE_BIG_ENDIAN
#include <emmintrin.h>
#define PAGEENCODE_SSE2_PACK 1
#else
#define PAGEENCODE_SSE2_PACK 0
#endif

namespace pageencode {
namespace detail {
namespace codec {
// ------------------------------------------------------------- bit packing

inline int bits_for(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }

template <class U>
using UnpackFn = const uint8_t* (*)(const uint8_t*, U*);
template <class U>
using PackFn = uint8_t* (*)(const U*, uint8_t*);

// Unpack 32 values of W bits (LSB first, as Parquet stores them) from exactly
// 4 * W bytes. Straight-line code (unrolled<32>), every word index and shift is a constant; loads
// stay within the 4 * W bytes.
template <class U, int W>
PAGEENCODE_INLINE const uint8_t* unpack32_w(const uint8_t* in, U* out) {
    if constexpr (W == 0) {
        std::fill(out, out + 32, U(0));
        return in;
    } else if constexpr (W == int(sizeof(U) * 8)) {
#if PAGEENCODE_BIG_ENDIAN
        copy_from_le(out, in, 32);
#else
        std::memcpy(out, in, 32 * sizeof(U));
#endif
        return in + 32 * sizeof(U);
    } else {
        constexpr U mask = U((U(1) << W) - 1);
        unrolled<32>([&](size_t i) __attribute__((always_inline)) {
            const unsigned off = unsigned(i) * W, k = off / 32, s = off % 32;
            uint64_t acc;
#if PAGEENCODE_BIG_ENDIAN
            if (32 - s < unsigned(W)) acc = load_le<uint64_t>(in + 4 * k) >> s;
            else acc = uint64_t(load_le<uint32_t>(in + 4 * k)) >> s;
            if constexpr (sizeof(U) == 8) {
                if (64 - s < unsigned(W)) acc |= uint64_t(load_le<uint32_t>(in + 4 * (k + 2))) << (64 - s);
            }
#else
            if (32 - s < unsigned(W)) {
                uint64_t x;
                std::memcpy(&x, in + 4 * k, 8);
                acc = x >> s;
            } else {
                uint32_t x;
                std::memcpy(&x, in + 4 * k, 4);
                acc = uint64_t(x) >> s;
            }
            if constexpr (sizeof(U) == 8) {
                if (64 - s < unsigned(W)) {
                    uint32_t x;
                    std::memcpy(&x, in + 4 * (k + 2), 4);
                    acc |= uint64_t(x) << (64 - s);
                }
            }
#endif
            out[i] = U(acc) & mask;
        });
        return in + 4 * W;
    }
}

#if PAGEENCODE_SSE2_PACK
// 32-bit values at 4, 8 or 16 bits with SSE2 packs (x86-64's baseline, so also at -O2, where the shift loop below does
// not vectorize). The values fit in W bits, so the saturating packs never saturate: at 16 bits each value is moved
// into int16's range first and back after.
template <int W>
PAGEENCODE_INLINE uint8_t* pack32_sse2(const uint32_t* in, uint8_t* out) {
    auto ld = [in](int k) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 4 * k)); };
    if constexpr (W == 16) {
        const __m128i bias32 = _mm_set1_epi32(32768), bias16 = _mm_set1_epi16(int16_t(-32768));
        for (int k = 0; k < 8; k += 2) {
            const __m128i r = _mm_packs_epi32(_mm_sub_epi32(ld(k), bias32), _mm_sub_epi32(ld(k + 1), bias32));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 8 * k), _mm_xor_si128(r, bias16));
        }
        return out + 64;
    } else {
        const __m128i lo = _mm_packus_epi16(_mm_packs_epi32(ld(0), ld(1)), _mm_packs_epi32(ld(2), ld(3)));   // a byte each
        const __m128i hi = _mm_packus_epi16(_mm_packs_epi32(ld(4), ld(5)), _mm_packs_epi32(ld(6), ld(7)));
        if constexpr (W == 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), lo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), hi);
            return out + 32;
        } else {   // W == 4: in each 16-bit lane even | odd << 8 becomes even | odd << 4
            const __m128i m = _mm_set1_epi16(0x0F), mh = _mm_set1_epi16(0xF0);
            auto nib = [&](__m128i x) { return _mm_or_si128(_mm_and_si128(x, m), _mm_and_si128(_mm_srli_epi16(x, 4), mh)); };
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_packus_epi16(nib(lo), nib(hi)));
            return out + 16;
        }
    }
}
#endif

// Pack 32 values of W bits (LSB first) into exactly 4 * W bytes. Values must
// fit in W bits.
template <class U, int W>
uint8_t* pack32_w(const U* in, uint8_t* out) {
    if constexpr (W == 0) {
        return out;
    } else if constexpr (W == int(sizeof(U) * 8)) {
#if PAGEENCODE_BIG_ENDIAN
        copy_to_le(out, in, 32);
#else
        std::memcpy(out, in, 32 * sizeof(U));
#endif
        return out + 32 * sizeof(U);
#if PAGEENCODE_SSE2_PACK
    } else if constexpr (sizeof(U) == 4 && (W == 4 || W == 8 || W == 16)) {
        return pack32_sse2<W>(reinterpret_cast<const uint32_t*>(in), out);
#endif
    } else {
        uint64_t acc = 0;
        unsigned bits = 0;
        unrolled<32>([&](size_t i) __attribute__((always_inline)) {
            const uint64_t v = uint64_t(in[i]);
            acc |= v << bits;
            const unsigned total = bits + unsigned(W);
            if (total >= 64) {
#if PAGEENCODE_BIG_ENDIAN
                store_le(out, acc);
#else
                std::memcpy(out, &acc, 8);
#endif
                out += 8;
                acc = bits ? (v >> (64 - bits)) : 0;
                bits = total - 64;
            } else {
                bits = total;
            }
        });
        if (bits) {  // 32 * W bits leave 0 or 32 bits here
#if PAGEENCODE_BIG_ENDIAN
            store_le_low(out, acc, bits / 8);
#else
            std::memcpy(out, &acc, bits / 8);
#endif
            out += bits / 8;
        }
        return out;
    }
}

template <class U, size_t... W>
std::array<UnpackFn<U>, sizeof...(W)> unpack_table_impl(std::index_sequence<W...>) {
    return {{&unpack32_w<U, int(W)>...}};
}
template <class U, size_t... W>
std::array<PackFn<U>, sizeof...(W)> pack_table_impl(std::index_sequence<W...>) {
    return {{&pack32_w<U, int(W)>...}};
}
#if PAGEENCODE_X86_DISPATCH
// AVX2 copies of the unpackers (the body is always inline), for the AVX2 copies of the decoders: they reach the
// unpackers through a table, so they would otherwise run the plain ones. AVX2's per-lane shifts help here.
template <class U, int W>
PAGEENCODE_AVX2 const uint8_t* unpack32_w_avx2(const uint8_t* in, U* out) {
    return unpack32_w<U, W>(in, out);
}
template <class U, size_t... W>
std::array<UnpackFn<U>, sizeof...(W)> unpack_table_avx2_impl(std::index_sequence<W...>) {
    return {{&unpack32_w_avx2<U, int(W)>...}};
}
#endif
// The unpacker table for the plain (A = false) or AVX2 (A = true) copies.
template <class U, bool A>
const std::array<UnpackFn<U>, sizeof(U) * 8 + 1>& unpack_table_for() {
#if PAGEENCODE_X86_DISPATCH
    if constexpr (A) {
        static const auto table = unpack_table_avx2_impl<U>(std::make_index_sequence<sizeof(U) * 8 + 1>{});
        return table;
    }
#endif
    static const auto table = unpack_table_impl<U>(std::make_index_sequence<sizeof(U) * 8 + 1>{});
    return table;
}
template <class U>
const std::array<UnpackFn<U>, sizeof(U) * 8 + 1>& unpack_table() {
    static const auto table = unpack_table_impl<U>(std::make_index_sequence<sizeof(U) * 8 + 1>{});
    return table;
}
template <class U>
const std::array<PackFn<U>, sizeof(U) * 8 + 1>& pack_table() {
    static const auto table = pack_table_impl<U>(std::make_index_sequence<sizeof(U) * 8 + 1>{});
    return table;
}

// Fewer than 32 values: exactly ceil(n * w / 8) bytes, through a padded buffer.
template <class U>
void pack_tail(const U* in, size_t n, int w, Bytes& out) {
    U tmp[32] = {};
    std::copy(in, in + n, tmp);
    uint8_t buf[8 * 32 + 8];
    pack_table<U>()[size_t(w)](tmp, buf);
    const size_t bytes = (n * size_t(w) + 7) / 8;
    out.insert(out.end(), buf, buf + bytes);
}
template <class U>
void unpack_tail(const uint8_t* in, size_t n, int w, U* out) {
    uint8_t buf[8 * 32 + 8] = {};
    std::memcpy(buf, in, (n * size_t(w) + 7) / 8);
    U tmp[32];
    unpack_table<U>()[size_t(w)](buf, tmp);
    std::copy(tmp, tmp + n, out);
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_BITPACK_HPP
