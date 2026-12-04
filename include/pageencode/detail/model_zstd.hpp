// Zstd version and helpers for model files, feature probes, and trial compression.
#ifndef PAGEENCODE_DETAIL_MODEL_ZSTD_HPP
#define PAGEENCODE_DETAIL_MODEL_ZSTD_HPP
#include <zstd.h>
#include "common.hpp"
#include <memory>
#include <new>
#include <string>

#if !defined(PAGEENCODE_ALLOW_ANY_ZSTD) && ZSTD_VERSION_NUMBER != 10600
#error "PageEncode needs zstd 1.6.0: the models read zstd's compressed sizes. Define PAGEENCODE_ALLOW_ANY_ZSTD to override."
#endif

namespace pageencode {
namespace detail {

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

#endif  // PAGEENCODE_DETAIL_MODEL_ZSTD_HPP
