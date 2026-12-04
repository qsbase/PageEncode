// Heuristic for choosing the model or a fixed encoding before encoding a page.
#ifndef PAGEENCODE_ENCODING_HEURISTIC_HPP
#define PAGEENCODE_ENCODING_HEURISTIC_HPP
#include "types.hpp"

namespace pageencode {

namespace detail {

constexpr int heuristic_max_level = 22;

// Minimum rows for the model at each compression level. The integer cutoff
// in log2 rows is 123/8 through CL2, then falls by 11/8 per level to CL6 and
// 39/128 per level to CL22. Double subtracts 5 from the log2 cutoff.
// Store ceil(2^cutoff) so routing uses only integer operations.
inline constexpr uint16_t heuristic_min_rows[2][heuristic_max_level] = {
    {42495, 42495, 16384, 6317, 2436, 940, 761, 616, 499, 404, 327,
     265, 215, 174, 141, 114, 92, 75, 61, 49, 40, 32},
    {1328, 1328, 512, 198, 77, 30, 24, 20, 16, 13, 11,
     9, 7, 6, 5, 4, 3, 3, 2, 2, 2, 1},
};

}  // namespace detail

// Use the zstd compression level of the page and count all its rows, including nulls.
// Level 0 means zstd's default, 3. Clamp other levels to the modeled range, 1–22.
constexpr Encoding suggest_encoding(PhysicalType type, int level, size_t n_rows) noexcept {
  const bool dbl = type == PhysicalType::Double;
  if (n_rows >= max_rows) return dbl ? Encoding::Plain : Encoding::ByteStreamSplit;
  const int cl = level == 0 ? 3 : level < 1 ? 1 : level > detail::heuristic_max_level ? detail::heuristic_max_level : level;
  if (n_rows >= detail::heuristic_min_rows[dbl][cl - 1]) return Encoding::Model;
  return dbl ? Encoding::ByteStreamSplit : Encoding::DeltaBinaryPacked;
}

}  // namespace pageencode

#endif  // PAGEENCODE_ENCODING_HEURISTIC_HPP
