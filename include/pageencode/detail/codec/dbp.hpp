// DELTA_BINARY_PACKED. The writer uses 128-value blocks of four 32-value miniblocks.
#ifndef PAGEENCODE_DETAIL_CODEC_DBP_HPP
#define PAGEENCODE_DETAIL_CODEC_DBP_HPP
#include "../common.hpp"
#include "bitpack.hpp"

namespace pageencode {
namespace detail {
namespace codec {
// ---------------------------------------------------------------------- DBP

inline uint8_t* put_var_p(uint8_t* p, uint64_t v) {
    while (v >= 0x80) {
        *p++ = uint8_t(v) | 0x80;
        v >>= 7;
    }
    *p++ = uint8_t(v);
    return p;
}

template <class T>
PAGEENCODE_INLINE void dbp_encode_body(const T* v, size_t n, Bytes& out) {
    using U = std::make_unsigned_t<T>;
    // Worst case: 4 header varints, then per 128-value block a varint min, 4 widths, and 128 values at full width.
    // Sized once and written through a pointer (growing the vector per miniblock cost more than the packing).
    const size_t nd = n ? n - 1 : 0, blocks = (nd + 127) / 128;
    out.resize(40 + blocks * (10 + 4 + 128 * sizeof(U)));
    uint8_t* p = out.data();
    p = put_var_p(p, 128);
    p = put_var_p(p, 4);
    p = put_var_p(p, n);
    if (!n) {
        p = put_var_p(p, 0);
        out.resize(size_t(p - out.data()));
        return;
    }
    p = put_var_p(p, zig(int64_t(v[0])));
    T d[128];
    U rel[128];
    const auto& pack = pack_table<U>();
    // One block of cnt deltas. A whole block is the same code with cnt a constant (128): its loops then have known
    // lengths, which GCC needs to vectorize them at -O2.
    const auto block = [&](size_t b, const size_t cnt) __attribute__((always_inline)) {
        for (size_t i = 0; i < cnt; ++i) d[i] = T(U(U(v[b + i + 1]) - U(v[b + i])));
        T mn = std::numeric_limits<T>::max();
        if constexpr (sizeof(T) == 4) {
            // signed 32-bit min with SSE2's pcmpgtd and a select (pminsd is SSE4.1); vector extensions, 4 lanes
            typedef int32_t v4 __attribute__((vector_size(16)));
            v4 m = {mn, mn, mn, mn};
            size_t i = 0;
            for (; i + 4 <= cnt; i += 4) {
                v4 x;
                std::memcpy(&x, d + i, 16);
                const v4 lt = x < m;
                m = (x & lt) | (m & ~lt);
            }
            for (int k = 0; k < 4; ++k) mn = std::min(mn, m[k]);
            for (; i < cnt; ++i) mn = std::min(mn, d[i]);
        } else {
            for (size_t i = 0; i < cnt; ++i) mn = std::min(mn, d[i]);
        }
        p = put_var_p(p, zig(int64_t(mn)));
        const size_t minis = (cnt + 31) / 32;
        uint8_t* widths = p;
        p += 4;
        widths[0] = widths[1] = widths[2] = widths[3] = 0;
        for (size_t m = 0; m < minis; ++m) {
            // the bit width of the largest value equals that of the OR of all values (same top bit)
            U any = 0;
            for (size_t i = m * 32; i < m * 32 + 32; ++i) {
                const U r = i < cnt ? U(U(d[i]) - U(mn)) : U(0);
                rel[i] = r;
                any |= r;
            }
            widths[m] = uint8_t(bits_for(uint64_t(any)));
        }
        for (size_t m = 0; m < minis; ++m) p = pack[widths[m]](rel + m * 32, p);
    };
    for (size_t b = 0; b < nd; b += 128) {
        if (nd - b >= 128) block(b, 128);
        else block(b, nd - b);
    }
    out.resize(size_t(p - out.data()));
}

template <class T>
void dbp_encode_plain(const T* v, size_t n, Bytes& out) {
    dbp_encode_body(v, n, out);
}
#if PAGEENCODE_X86_DISPATCH
template <class T>
PAGEENCODE_AVX2 void dbp_encode_avx2(const T* v, size_t n, Bytes& out) {
    dbp_encode_body(v, n, out);
}
#endif
template <class T>
void dbp_encode(const T* v, size_t n, Bytes& out) {
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return dbp_encode_avx2(v, n, out);
#endif
    dbp_encode_plain(v, n, out);
}

// A whole miniblock: out[k] = running + the sum over j <= k of (mn + buf[j]), modular; returns out[31]. Per 16-byte
// register (four int32 or two int64 lanes): the prefix sums within the register by lane shifts, plus the sum of
// everything before it, a carry that advances by one add per register. Uses vector extensions (SSE2, AVX, NEON).
template <class U, class T>
PAGEENCODE_INLINE U dbp_sums(const U* buf, U mn, U running, T* out) {
#ifdef PAGEENCODE_SHUFFLE
    typedef U V __attribute__((vector_size(16)));
    constexpr size_t L = 16 / sizeof(U);
    const V zero = {};
    const V base = zero + mn;
    V carry = zero + running;
    for (size_t g = 0; g < 32; g += L) {
        V x;
        std::memcpy(&x, buf + g, 16);
        x += base;
        if constexpr (L == 4) {
            x += PAGEENCODE_SHUFFLE(zero, x, 0, 4, 5, 6);
            x += PAGEENCODE_SHUFFLE(zero, x, 0, 1, 4, 5);
        } else {
            x += PAGEENCODE_SHUFFLE(zero, x, 0, 2);
        }
        const V y = x + carry;
        std::memcpy(out + g, &y, 16);
        if constexpr (L == 4) carry += PAGEENCODE_SHUFFLE(x, x, 3, 3, 3, 3);
        else carry += PAGEENCODE_SHUFFLE(x, x, 1, 1);
    }
    return carry[0];
#else
    for (size_t k = 0; k < 32; ++k) {
        running = U(running + mn + buf[k]);
        out[k] = T(running);
    }
    return running;
#endif
}

// Keep the common 32-value miniblock a single unpack and prefix sum.
template <class T, bool A, bool Standard>
PAGEENCODE_INLINE void dbp_decode_blocks(const uint8_t* p, const uint8_t* end, size_t n, T* out,
                                         size_t nmini, size_t per_mini) {
    using U = std::make_unsigned_t<T>;
    U running = U(out[0]);
    U buf[32];
    const auto& unpack = unpack_table_for<U, A>();
    size_t i = 1;
    while (i < n) {
        const U mn = U(T(unzig(get_var(p, end))));
        if (size_t(end - p) < nmini) fail("truncated DBP block");
        const uint8_t* widths = p;
        p += nmini;
        for (size_t m = 0; m < nmini && i < n; ++m) {
            const auto width = widths[m];
            const uint64_t bytes = uint64_t(per_mini / 8) * width;
            if (width > sizeof(U) * 8 || bytes > size_t(end - p)) fail("bad DBP miniblock");
            const uint8_t* next = p + size_t(bytes);
            if constexpr (!Standard) {
                size_t remaining = std::min(per_mini, n - i);
                while (remaining > 32) {
                    p = unpack[width](p, buf);
                    running = dbp_sums(buf, mn, running, out + i);
                    i += 32;
                    remaining -= 32;
                }
            }
            p = unpack[width](p, buf);
            const size_t take = std::min<size_t>(32, n - i);
            if (take == 32) running = dbp_sums(buf, mn, running, out + i);
            else for (size_t k = 0; k < take; ++k) {
                running = U(running + mn + buf[k]);
                out[i + k] = T(running);
            }
            i += take;
            if constexpr (!Standard) p = next;  // skip padding in the last used miniblock
        }
    }
    if (p != end) fail("trailing DBP bytes");
}

template <class T, bool A>
PAGEENCODE_INLINE void dbp_decode_body(const uint8_t* p, size_t size, size_t n, T* out) {
    const uint8_t* end = p + size;
    const uint64_t block = get_var(p, end), minis = get_var(p, end), total = get_var(p, end);
    const int64_t first = unzig(get_var(p, end));
    if (!block || block > UINT32_MAX || block % 128 || !minis || block % minis || (block / minis) % 32 || total != n)
        fail("unexpected DBP header");
    if (!n) {
        if (p != end) fail("trailing DBP bytes");
        return;
    }
    out[0] = T(first);
    if (block == 128 && minis == 4) dbp_decode_blocks<T, A, true>(p, end, n, out, 4, 32);
    else dbp_decode_blocks<T, A, false>(p, end, n, out, size_t(minis), size_t(block / minis));
}

template <class T>
void dbp_decode_plain(const uint8_t* p, size_t size, size_t n, T* out) {
    dbp_decode_body<T, false>(p, size, n, out);
}
#if PAGEENCODE_X86_DISPATCH
template <class T>
PAGEENCODE_AVX2 void dbp_decode_avx2(const uint8_t* p, size_t size, size_t n, T* out) {
    dbp_decode_body<T, true>(p, size, n, out);
}
#endif
template <class T>
void dbp_decode(const uint8_t* p, size_t size, size_t n, T* out) {
#if PAGEENCODE_X86_DISPATCH
    if (use_avx2()) return dbp_decode_avx2(p, size, n, out);
#endif
    dbp_decode_plain(p, size, n, out);
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_DBP_HPP
