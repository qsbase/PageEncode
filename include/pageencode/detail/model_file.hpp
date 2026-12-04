// The model file reader. A model file is one zstd frame; decompressed, it holds (little-endian, docs/MODEL_FORMAT.md):
//   "PEMODEL\0"  u32 format version (1)  u32 metadata size, metadata (JSON, not parsed here)  u32 type (0 int32,
//   1 int64, 2 double)  genome  policy  u32 trees size, trees
// with nothing after the trees. Every field is checked before it is used; the decompressed size is capped.
#ifndef PAGEENCODE_DETAIL_MODEL_FILE_HPP
#define PAGEENCODE_DETAIL_MODEL_FILE_HPP
#include "model_zstd.hpp"
#include "common.hpp"
#include "policy.hpp"
#include "trees.hpp"

namespace pageencode {
namespace detail {
namespace model_file {

constexpr uint32_t version = 1;
constexpr size_t max_decompressed = size_t(64) << 20;

struct Contents {
  std::string metadata;
  policy::Plan plan;
};

// The decompressed contents (separate so that the fuzz target reaches it directly).
inline Contents parse_raw(const uint8_t* p, size_t n) {
  if (!p && n) fail("model: null data");
  Reader in{p, p + n, "model file"};
  if (std::memcmp(in.take(8), "PEMODEL\0", 8) != 0) fail("model: bad magic number");
  if (in.get<uint32_t>() != version) fail("model: unsupported format version");
  const uint32_t meta = in.get<uint32_t>();
  Contents c;
  const uint8_t* m = in.take(meta);
  c.metadata.assign((const char*)m, meta);
  const uint32_t type = in.get<uint32_t>(); if (type > 2) fail("model: bad type");
  const policy::Genome G = policy::parse_genome(in);
  policy::Policy pol = policy::parse_policy(in, G);
  const uint32_t tsize = in.get<uint32_t>();
  const uint8_t* t = in.take(tsize);
  if (in.left()) fail("model: trailing bytes");
  auto groups = trees::parse(t, tsize, pol.ncol);
  c.plan = policy::make_plan(int(type), G, std::move(pol), std::move(groups));
  return c;
}

// A model file: one zstd frame, its content size declared and capped, nothing after it.
inline Contents parse(const uint8_t* p, size_t n) {
  if (!p && n) fail("model: null data");
  const unsigned long long size = ZSTD_getFrameContentSize(p, n);
  if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN) fail("model: not a zstd frame with a known size");
  if (size > max_decompressed) fail("model: too large");
  const size_t frame = ZSTD_findFrameCompressedSize(p, n);
  if (ZSTD_isError(frame) || frame != n) fail("model: not exactly one zstd frame");
  std::vector<uint8_t> raw(size_t(size) + 1);   // + 1: never a zero-size buffer
  const size_t got = ZSTD_decompress(raw.data(), raw.size(), p, n);
  if (ZSTD_isError(got) || got != size) fail("model: corrupt zstd frame");
  return parse_raw(raw.data(), got);
}

}  // namespace model_file
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_MODEL_FILE_HPP
