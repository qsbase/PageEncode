// One zstd frame containing the fixed-size v1 prefix and the trees (docs/MODEL_FORMAT.md).
#ifndef PAGEENCODE_DETAIL_MODEL_FILE_HPP
#define PAGEENCODE_DETAIL_MODEL_FILE_HPP
#include "../version.hpp"
#include "model_zstd.hpp"
#include "common.hpp"
#include "policy.hpp"
#include "trees.hpp"

namespace pageencode {
namespace detail {
namespace model_file {

constexpr uint32_t version = 1;
static_assert(version == PAGEENCODE_VERSION_MAJOR, "library major version must match the model format");
constexpr size_t prefix_size = 676;
constexpr size_t max_decompressed = size_t(64) << 20;

struct Contents {
  int level;
  policy::Plan plan;
};

// The decompressed contents (separate so that the fuzz target reaches it directly).
inline Contents parse_raw(const uint8_t* p, size_t n) {
  if (!p || n < prefix_size || n > max_decompressed) fail("model: invalid payload size");
  Reader in{p, p + prefix_size, "model prefix"};
  if (std::memcmp(in.take(8), "PEMODEL\0", 8) != 0) fail("model: bad magic number");
  if (in.get<uint32_t>() != version) fail("model: unsupported format version");
  const uint32_t type = in.get<uint32_t>();
  const uint32_t level = in.get<uint32_t>();
  if (type > 2 || level < 1 || level > 22) fail("model: bad type or level");
  const double alpha = in.get<double>();
  const policy::Genome genome = policy::parse_genome(in);
  policy::Policy policy = policy::parse_policy(in, genome, alpha);
  const uint32_t tree_bytes = in.get<uint32_t>();
  if (in.left() || tree_bytes != n - prefix_size) fail("model: wrong tree data size");
  auto groups = trees::parse(p + prefix_size, tree_bytes, policy.ncol);
  Contents c{int(level), policy::make_plan(int(type), genome, std::move(policy), std::move(groups))};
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
