#pragma once
#include "../common.hpp"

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
