// A one-leaf model with a constant cost per candidate, built entirely from the test's inputs.
#ifndef PAGEENCODE_TESTS_SYNTHETIC_MODEL_HPP
#define PAGEENCODE_TESTS_SYNTHETIC_MODEL_HPP
#include <pageencode/model.hpp>
#include <initializer_list>
#include <utility>

namespace synthetic {
inline pageencode::detail::Bytes constant_model(pageencode::PhysicalType type,
                                               std::initializer_list<std::pair<uint32_t, float>> candidates) {
  using namespace pageencode;
  detail::Bytes raw(676, 0);
  std::memcpy(raw.data(), "PEMODEL\0", 8);
  auto u32 = [&](size_t offset, uint32_t value) { detail::store_le(raw.data() + offset, value); };
  const auto count = uint32_t(candidates.size());
  u32(8, 1); u32(12, uint32_t(type)); u32(16, 7);
  detail::store_le(raw.data() + 20, 2.5);
  u32(88, 1); u32(92, 1); u32(96, 1);    // lags and probe level
  u32(112, 1); u32(124, count); u32(148, 1);  // combined scores, one input
  size_t i = 0;
  for (auto candidate : candidates) {
    u32(128 + i * 4, candidate.first);
    detail::store_le(raw.data() + 372 + i * 12, int32_t(-1));
    detail::store_le(raw.data() + 512 + i * 8, 1.0);
    ++i;
  }
  detail::put_le(raw, uint32_t(1));   // one output group
  detail::put_le(raw, count);
  for (auto candidate : candidates) detail::put_le(raw, candidate.second);  // base scores
  for (uint32_t field : {0, 1, 1, 0, 1, 0}) detail::put_le(raw, field);  // no features, one float32 leaf
  detail::put_le(raw, uint64_t(0));   // leaf node
  for (uint32_t j = 0; j < count; ++j) detail::put_le(raw, 0.0f);
  u32(672, uint32_t(raw.size() - 676));
  return raw;
}

inline pageencode::Model load(const pageencode::detail::Bytes& raw) {
  std::vector<uint8_t> frame(ZSTD_compressBound(raw.size()));
  const size_t size = ZSTD_compress(frame.data(), frame.size(), raw.data(), raw.size(), 1);
  if (ZSTD_isError(size)) throw pageencode::Error(ZSTD_getErrorName(size));
  return pageencode::Model::load(frame.data(), size);
}
}  // namespace synthetic
#endif  // PAGEENCODE_TESTS_SYNTHETIC_MODEL_HPP
