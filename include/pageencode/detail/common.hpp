#pragma once
#include <zstd.h>
#include "../types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(PAGEENCODE_ALLOW_ANY_ZSTD) && ZSTD_VERSION_NUMBER != 10507
#error "PageEncode needs zstd 1.5.7: the models read zstd's compressed sizes. Define PAGEENCODE_ALLOW_ANY_ZSTD to override."
#endif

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

template <class T>
inline void put_le(Bytes& o, T v) {
    const size_t at = o.size();
    o.resize(at + sizeof(T));
    std::memcpy(o.data() + at, &v, sizeof(T));
}
template <class T>
inline T get_le(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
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
        if (n) std::memcpy(out, take(n * sizeof(T)), n * sizeof(T));
    }
};

// ------------------------------------------------------------ zstd

struct CCtxFree {
    void operator()(ZSTD_CCtx* c) const { ZSTD_freeCCtx(c); }
};
using CCtxPtr = std::unique_ptr<ZSTD_CCtx, CCtxFree>;
inline CCtxPtr make_cctx() {
    ZSTD_CCtx* c = ZSTD_createCCtx();
    if (!c) throw std::bad_alloc();
    return CCtxPtr(c);
}
// A zstd return value checked (none is expected: valid levels and buffers above the bound).
inline size_t zcheck(size_t r) {
    if (ZSTD_isError(r)) fail(std::string("zstd: ") + ZSTD_getErrorName(r));
    return r;
}

}  // namespace detail
}  // namespace pageencode
