#pragma once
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
    for (size_t b = 0; b < nd; b += 128) {
        const size_t cnt = std::min<size_t>(128, nd - b);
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

template <class T, bool A>
PAGEENCODE_INLINE void dbp_decode_body(const uint8_t* p, size_t size, size_t n, T* out) {
    using U = std::make_unsigned_t<T>;
    const uint8_t* end = p + size;
    const uint64_t block = get_var(p, end), minis = get_var(p, end), total = get_var(p, end);
    const int64_t first = unzig(get_var(p, end));
    if (block != 128 || minis != 4 || total != n) fail("unexpected DBP header");
    if (!n) {
        if (p != end) fail("trailing DBP bytes");
        return;
    }
    out[0] = T(first);
    U running = U(T(first));
    size_t i = 1;
    U buf[32];
    const auto& unpack = unpack_table_for<U, A>();
    while (i < n) {
        const U mn = U(T(unzig(get_var(p, end))));
        if (end - p < 4) fail("truncated DBP block");
        const uint8_t* widths = p;
        p += 4;
        for (size_t m = 0; m < 4 && i < n; ++m) {   // widths of miniblocks past n are not read (they may be anything)
            if (widths[m] > sizeof(U) * 8 || size_t(end - p) < 4 * size_t(widths[m])) fail("bad DBP miniblock");
            p = unpack[widths[m]](p, buf);
            const size_t take = std::min<size_t>(32, n - i);
            if (take == 32) {   // a whole miniblock: prefix sums of four 8-value runs (independent chains), then the
                U t[32];        // carries; the same sums as the running loop (modular), with a quarter of its critical path
                for (int k = 0; k < 32; ++k) t[k] = U(mn + buf[k]);
                for (int g = 0; g < 4; ++g)
                    for (int k = 1; k < 8; ++k) t[8 * g + k] = U(t[8 * g + k] + t[8 * g + k - 1]);
                const U c1 = t[7], c2 = U(c1 + t[15]), c3 = U(c2 + t[23]);
                for (int k = 8; k < 16; ++k) t[k] = U(t[k] + c1);
                for (int k = 16; k < 24; ++k) t[k] = U(t[k] + c2);
                for (int k = 24; k < 32; ++k) t[k] = U(t[k] + c3);
                for (int k = 0; k < 32; ++k) out[i + k] = T(U(running + t[k]));
                running = U(running + t[31]);
                i += 32;
                continue;
            }
            for (size_t k = 0; k < take; ++k) {
                running = U(running + mn + buf[k]);
                out[i + k] = T(running);
            }
            i += take;
        }
    }
    if (p != end) fail("trailing DBP bytes");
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
