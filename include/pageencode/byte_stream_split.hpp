// Byte stream split for general buffers: n elements of `width` bytes into
// `width` streams of n bytes (stream k at dst + k * n), and back. PageEncode's BYTE_STREAM_SPLIT kernels (vector code
// for widths 4 and 8, AVX2 chosen at run time on x86-64; plain loops for other widths). See docs/API.md.
#ifndef PAGEENCODE_BYTE_STREAM_SPLIT_HPP
#define PAGEENCODE_BYTE_STREAM_SPLIT_HPP
#include "types.hpp"
#include "detail/common.hpp"
#include "detail/codec/bss.hpp"

namespace pageencode {

// Which byte of an element goes to stream k.
enum class ByteOrder : uint8_t {
  Native,   // byte k as the element lies in memory
  Little,   // byte k of the element's little-endian form: Parquet's BYTE_STREAM_SPLIT. The same as Native on a
            // little-endian host; on a big-endian one, the streams in reverse order.
};

// n elements of width bytes from src into width streams of n bytes at dst. src and dst must not overlap; any
// alignment. No checks: the caller owns both buffers (n * width bytes each).
template <ByteOrder O = ByteOrder::Native>
inline void byte_stream_split(const void* src, size_t n, size_t width, void* dst) noexcept {
  constexpr bool rev = O == ByteOrder::Little && PAGEENCODE_BIG_ENDIAN;
  const uint8_t* s = static_cast<const uint8_t*>(src);
  uint8_t* d = static_cast<uint8_t*>(dst);
#if PAGEENCODE_X86_DISPATCH
  if (detail::use_avx2()) return detail::codec::bss_encode_avx2<rev>(s, n, width, d);
#endif
  detail::codec::bss_encode_plain<rev>(s, n, width, d);
}

// The inverse: width streams of n bytes at src into n elements of width bytes at dst.
template <ByteOrder O = ByteOrder::Native>
inline void byte_stream_join(const void* src, size_t n, size_t width, void* dst) noexcept {
  constexpr bool rev = O == ByteOrder::Little && PAGEENCODE_BIG_ENDIAN;
  const uint8_t* s = static_cast<const uint8_t*>(src);
  uint8_t* d = static_cast<uint8_t*>(dst);
#if PAGEENCODE_X86_DISPATCH
  if (detail::use_avx2()) return detail::codec::bss_decode_avx2<rev>(s, n, width, d);
#endif
  detail::codec::bss_decode_plain<rev>(s, n, width, d);
}

}  // namespace pageencode

#endif  // PAGEENCODE_BYTE_STREAM_SPLIT_HPP
