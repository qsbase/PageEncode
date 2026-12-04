// byte_stream_split.hpp: byte_stream_split and byte_stream_join against plain loops, for widths 1-9 and 16, element
// counts 0-300 and large blocks (32 KiB and 1 MiB blocks of 8-byte elements, a 2^17 + 13 page), source and
// destination at offsets 0-31 (exact-size buffers: ASan sees any read or write past them). Both byte orders: Native
// is the plain transpose; Little equals Parquet's BYTE_STREAM_SPLIT (the codec's own bss_encode / bss_decode) on
// this host. The reversed-stream kernels a big-endian host runs for Little are checked here against reversed loops,
// through both dispatch paths (plain, and AVX2 where the CPU has it): the same bytes either way.        bss
#include <pageencode/pageencode.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace pageencode;
namespace codec = pageencode::detail::codec;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

static size_t cases = 0;
static void one(size_t n, size_t w, size_t so, size_t dof, std::mt19937_64& rng) {
  const size_t bytes = n * w;
  std::vector<uint8_t> src(bytes + so), want(bytes), wantr(bytes);
  for (auto& x : src) x = uint8_t(rng());
  const uint8_t* s = src.data() + so;
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < w; ++k) { want[k * n + i] = s[i * w + k]; wantr[(w - 1 - k) * n + i] = s[i * w + k]; }
  auto split_into = [&](auto&& f, const std::vector<uint8_t>& ref, const char* what) {
    std::vector<uint8_t> out(bytes + dof, 0xA5);
    f(s, out.data() + dof);
    CHECK(bytes == 0 || std::memcmp(out.data() + dof, ref.data(), bytes) == 0, "%s: n %zu w %zu offsets %zu %zu", what, n, w, so, dof);
    std::vector<uint8_t> back(bytes + so, 0x5A);   // and back, at the source's offset
    return std::pair<std::vector<uint8_t>, std::vector<uint8_t>>(std::move(out), std::move(back));
  };
  // Native: the plain transpose; Little on this host
  auto [o1, b1] = split_into([&](const uint8_t* a, uint8_t* b) { byte_stream_split(a, n, w, b); }, want, "split Native");
  byte_stream_join(o1.data() + dof, n, w, b1.data() + so);
  CHECK(bytes == 0 || std::memcmp(b1.data() + so, s, bytes) == 0, "join Native: n %zu w %zu", n, w);
  auto [o2, b2] = split_into([&](const uint8_t* a, uint8_t* b) { byte_stream_split<ByteOrder::Little>(a, n, w, b); }, PAGEENCODE_BIG_ENDIAN ? wantr : want, "split Little");
  byte_stream_join<ByteOrder::Little>(o2.data() + dof, n, w, b2.data() + so);
  CHECK(bytes == 0 || std::memcmp(b2.data() + so, s, bytes) == 0, "join Little: n %zu w %zu", n, w);
  // the reversed-stream kernels (big-endian Little), both dispatch paths, and the plain path unreversed
  for (int path = 0; path < 2; ++path) {
#if PAGEENCODE_X86_DISPATCH
    if (path == 1 && !detail::use_avx2()) continue;
#else
    if (path == 1) continue;
#endif
    for (int rev = 0; rev < 2; ++rev) {
      std::vector<uint8_t> out(bytes + dof, 0xA5), back(bytes + so, 0x5A);
      uint8_t* o = out.data() + dof;
#if PAGEENCODE_X86_DISPATCH
      if (path == 1) { if (rev) codec::bss_encode_avx2<true>(s, n, w, o); else codec::bss_encode_avx2<false>(s, n, w, o); }
      else
#endif
      { if (rev) codec::bss_encode_plain<true>(s, n, w, o); else codec::bss_encode_plain<false>(s, n, w, o); }
      CHECK(bytes == 0 || std::memcmp(o, (rev ? wantr : want).data(), bytes) == 0, "kernel split path %d rev %d: n %zu w %zu offsets %zu %zu", path, rev, n, w, so, dof);
      uint8_t* bk = back.data() + so;
#if PAGEENCODE_X86_DISPATCH
      if (path == 1) { if (rev) codec::bss_decode_avx2<true>(o, n, w, bk); else codec::bss_decode_avx2<false>(o, n, w, bk); }
      else
#endif
      { if (rev) codec::bss_decode_plain<true>(o, n, w, bk); else codec::bss_decode_plain<false>(o, n, w, bk); }
      CHECK(bytes == 0 || std::memcmp(bk, s, bytes) == 0, "kernel join path %d rev %d: n %zu w %zu", path, rev, n, w);
    }
  }
  // Little is Parquet's BYTE_STREAM_SPLIT: the codec's encode and decode agree (widths 4 and 8, the page types)
  if (w == 4 || w == 8) {
    detail::Bytes enc;
    codec::bss_encode(s, n, w, enc);
    CHECK(enc.size() == bytes && (bytes == 0 || std::memcmp(enc.data(), o2.data() + dof, bytes) == 0), "Little against the codec: n %zu w %zu", n, w);
  }
  ++cases;
}

int main() {
  std::mt19937_64 rng(20261122);
  for (size_t w : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(6), size_t(7), size_t(8), size_t(9), size_t(16)})
    for (size_t n = 0; n <= 300; ++n)
      for (size_t so : {size_t(0), size_t(1), size_t(7), size_t(16), size_t(31)})
        one(n, w, so, (n * 7 + w) % 32, rng);
  for (size_t n : {size_t(32768 / 8), size_t(1048576 / 8), (size_t(1) << 17) + 13})
    for (size_t w : {size_t(4), size_t(8)})
      for (size_t off : {size_t(0), size_t(5), size_t(16), size_t(24)}) one(n, w, off, (off * 3) % 32, rng);
  if (failures) { std::fprintf(stderr, "bss: %d failures\n", failures); return 1; }
  std::printf("bss: %zu cases, byte_stream_split and byte_stream_join (Native, Little) against plain loops, the reversed "
              "kernels, both dispatch paths, Little = the codec's BYTE_STREAM_SPLIT\n", cases);
  return 0;
}
