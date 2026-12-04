// Shared internals: no-init byte buffers, errors, CPU dispatch, byte helpers, and bounded reads of untrusted bytes.
#ifndef PAGEENCODE_DETAIL_COMMON_HPP
#define PAGEENCODE_DETAIL_COMMON_HPP
#include "../types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <new>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pageencode {
namespace detail {

// Byte buffers whose resize does not zero-fill: every codec writes what it later reads, and filling the space a
// buffer is sized to (a whole page, or a worst-case bound) is pure overhead.
// GCC (12-15) can report -Wstringop-overflow inside construct() when a vector's
// growth path is inlined and vectorized (it misjudges the destination size);
// a false positive, silenced for this function only.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
template <class T>
struct NoInit : std::allocator<T> {
    using std::allocator<T>::allocator;
    template <class U>
    struct rebind {
        using other = NoInit<U>;
    };
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        if constexpr (sizeof...(A) == 0) ::new (static_cast<void*>(p)) U;
        else ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
using Bytes = std::vector<uint8_t, NoInit<uint8_t>>;

// Every error: malformed input, a corrupt model, a bad argument. Cold, so the checks' branches are laid out as not taken.
[[noreturn]] __attribute__((cold, noinline)) inline void fail(const std::string& msg) { throw Error("pageencode: " + msg); }

// ---------------------------------------------------------- CPU dispatch
// Runtime dispatch for the hot kernels (feature kernel, ALP, BSS, DBP): each body is an always-inline template,
// instantiated once plain and once inside a function compiled for AVX2 (target attribute, no build flags), and the
// AVX2 copy is taken only on CPUs that report AVX2 (checked once). AVX2 adds lanes
// only (no FMA), so both copies give identical output; the environment variable PAGEENCODE_NO_AVX2=1 forces the plain
// copies (to check that). Elsewhere (arm64 has NEON as baseline) only the plain copies exist.
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define PAGEENCODE_X86_DISPATCH 1
#define PAGEENCODE_AVX2 __attribute__((target("avx2")))
#else
#define PAGEENCODE_X86_DISPATCH 0
#endif
#define PAGEENCODE_INLINE inline __attribute__((always_inline))
// f(0), f(1), ..., f(N - 1) as straight-line code (a pack expansion), for short fixed loops inside hot kernels: pass
// a lambda marked always_inline. GCC at -O2, and clang for arm64 at -O2 and -O3, do not unroll such loops, and what the
// loop indexes (registers, counters) then stays in memory.
template <class F, size_t... J>
PAGEENCODE_INLINE void unrolled(F&& f, std::index_sequence<J...>) { (f(J), ...); }
template <size_t N, class F>
PAGEENCODE_INLINE void unrolled(F&& f) { unrolled(f, std::make_index_sequence<N>{}); }

// __builtin_shufflevector (clang, GCC 12+), for the kernels written with vector extensions; without it they fall back
// to scalar code.
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
#define PAGEENCODE_SHUFFLE __builtin_shufflevector
#endif

inline bool use_avx2() {
#if PAGEENCODE_X86_DISPATCH
    static const bool yes = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && !std::getenv("PAGEENCODE_NO_AVX2");
    }();
    return yes;
#else
    return false;
#endif
}


// ------------------------------------------------------------ byte helpers

inline void put_var(Bytes& o, uint64_t v) {
    while (v >= 0x80) {
        o.push_back(uint8_t(v) | 0x80);
        v >>= 7;
    }
    o.push_back(uint8_t(v));
}
inline uint64_t get_var(const uint8_t*& p, const uint8_t* end) {   // at most 64 bits: a 10th byte is 0 or 1
    uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (p >= end) fail("truncated varint");
        const uint8_t b = *p++;
        if (shift == 63 && b > 1) fail("varint too long");   // bits past 63, or an 11th byte
        v |= uint64_t(b & 0x7f) << shift;
        if (!(b & 0x80)) return v;
    }
    fail("varint too long");
}
inline uint64_t zig(int64_t v) { return (uint64_t(v) << 1) ^ uint64_t(v >> 63); }
inline int64_t unzig(uint64_t v) { return int64_t(v >> 1) ^ -int64_t(v & 1); }

// ------------------------------------------------------------ byte order
// A page's values are native in memory (Page::values, Decoder::decode's output); every section PageEncode writes or
// reads, and a model file, is little-endian (the wire, as Parquet stores it). Wire reads and writes go through these;
// on a little-endian target each is the plain copy it stands for.
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define PAGEENCODE_BIG_ENDIAN 1
#else
#define PAGEENCODE_BIG_ENDIAN 0
#endif
template <class T>
PAGEENCODE_INLINE T byte_swapped(T v) {
    // numbers only: a struct reversed whole would be wrong without a warning (read structs field by field)
    static_assert(std::is_arithmetic<T>::value, "byte_swapped: an arithmetic type");
    if constexpr (sizeof(T) == 1) {
        return v;
    } else if constexpr (sizeof(T) == 2) {
        uint16_t u; std::memcpy(&u, &v, 2); u = __builtin_bswap16(u); std::memcpy(&v, &u, 2); return v;
    } else if constexpr (sizeof(T) == 4) {
        uint32_t u; std::memcpy(&u, &v, 4); u = __builtin_bswap32(u); std::memcpy(&v, &u, 4); return v;
    } else {
        static_assert(sizeof(T) == 8, "byte_swapped: 1, 2, 4 or 8 bytes");
        uint64_t u; std::memcpy(&u, &v, 8); u = __builtin_bswap64(u); std::memcpy(&v, &u, 8); return v;
    }
}
// One value from or to little-endian bytes.
template <class T>
PAGEENCODE_INLINE T load_le(const void* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
#if PAGEENCODE_BIG_ENDIAN
    v = byte_swapped(v);
#endif
    return v;
}
template <class T>
PAGEENCODE_INLINE void store_le(void* p, T v) {
#if PAGEENCODE_BIG_ENDIAN
    v = byte_swapped(v);
#endif
    std::memcpy(p, &v, sizeof(T));
}
// The k (<= 8) bytes at p as the low bytes of a word, and the low k bytes of a word to p, little-endian.
PAGEENCODE_INLINE uint64_t load_le_low(const void* p, size_t k) {
    uint64_t v = 0;
#if PAGEENCODE_BIG_ENDIAN
    for (size_t i = 0; i < k; ++i) v |= uint64_t(static_cast<const uint8_t*>(p)[i]) << (8 * i);
#else
    std::memcpy(&v, p, k);
#endif
    return v;
}
PAGEENCODE_INLINE void store_le_low(void* p, uint64_t v, size_t k) {
#if PAGEENCODE_BIG_ENDIAN
    for (size_t i = 0; i < k; ++i) static_cast<uint8_t*>(p)[i] = uint8_t(v >> (8 * i));
#else
    std::memcpy(p, &v, k);
#endif
}
// n native values to little-endian bytes and back.
template <class T>
PAGEENCODE_INLINE void copy_to_le(void* dst, const T* src, size_t n) {
#if PAGEENCODE_BIG_ENDIAN
    for (size_t i = 0; i < n; ++i) store_le(static_cast<uint8_t*>(dst) + i * sizeof(T), src[i]);
#else
    if (n) std::memcpy(dst, src, n * sizeof(T));
#endif
}
template <class T>
PAGEENCODE_INLINE void copy_from_le(T* dst, const void* src, size_t n) {
#if PAGEENCODE_BIG_ENDIAN
    for (size_t i = 0; i < n; ++i) dst[i] = load_le<T>(static_cast<const uint8_t*>(src) + i * sizeof(T));
#else
    if (n) std::memcpy(dst, src, n * sizeof(T));
#endif
}

// n native values of w bytes, any alignment, to their little-endian bytes (and back: the same reversal).
inline void reverse_each_value(uint8_t* dst, const uint8_t* src, size_t n, size_t w) {
    for (size_t i = 0; i < n; ++i)
        for (size_t b = 0; b < w; ++b) dst[i * w + b] = src[i * w + w - 1 - b];
}

template <class T>
inline void put_le(Bytes& o, T v) {
    const size_t at = o.size();
    o.resize(at + sizeof(T));
#if PAGEENCODE_BIG_ENDIAN
    store_le(o.data() + at, v);
#else
    std::memcpy(o.data() + at, &v, sizeof(T));
#endif
}
template <class T>
inline T get_le(const uint8_t* p) {
#if PAGEENCODE_BIG_ENDIAN
    return load_le<T>(p);
#else
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
#endif
}

// Little-endian fields from untrusted bytes: every read is checked against the end.
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    const char* what;   // for the error message
    size_t left() const { return size_t(end - p); }
    const uint8_t* take(size_t n) {
        if (left() < n) fail(std::string("truncated ") + what);
        const uint8_t* q = p;
        p += n;
        return q;
    }
    template <class T>
    T get() { return get_le<T>(take(sizeof(T))); }
    template <class T>
    void get_array(T* out, size_t n) {
        if (n > left() / sizeof(T)) fail(std::string("truncated ") + what);
#if PAGEENCODE_BIG_ENDIAN
        if (n) copy_from_le(out, take(n * sizeof(T)), n);   // numbers only (byte_swapped checks): structs field by field
#else
        if (n) std::memcpy(out, take(n * sizeof(T)), n * sizeof(T));
#endif
    }
};

}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_COMMON_HPP
