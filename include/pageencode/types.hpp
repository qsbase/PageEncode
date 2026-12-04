// The public types: physical and logical types, encodings, the page the encoder reads and the encoded page the decoder
// reads, and the one exception type. See docs/API.md.
#ifndef PAGEENCODE_TYPES_HPP
#define PAGEENCODE_TYPES_HPP
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace pageencode {

// Every failure: malformed input to the decoder, a corrupt model file, an argument out of range.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class PhysicalType : uint8_t { Int32, Int64, Double };

enum class Encoding : uint8_t {
  Plain,
  ByteStreamSplit,
  DeltaBinaryPacked,   // Int32, Int64
  Dictionary,          // dictionary in first-occurrence order
  DictionarySorted,    // dictionary in ascending order
  Alp,                 // Double
  Model,               // routing result: call Encoder::encode with a Model
};

enum class LogicalType : uint8_t { None, Date, Time, TimestampMillis, TimestampMicros, TimestampNanos };

struct ByteView {
  const uint8_t* data = nullptr;
  size_t size = 0;
};

// What the encoder reads: a page as the writer holds it.
struct Page {
  PhysicalType type = PhysicalType::Int32;
  const void* values = nullptr;        // the non-null values, packed: n_rows - n_nulls of them, any alignment
  const uint8_t* validity = nullptr;   // n_rows bits, LSB first, 1 = non-null (Arrow layout); nullptr = no nulls
  size_t n_rows = 0;                   // < max_page_rows (2^31); with a model < max_rows (2^20)
  size_t n_nulls = 0;                  // checked against validity
  bool nullable = true;                // false: a required column, no definition levels (validity must be nullptr)
  LogicalType logical = LogicalType::None;   // optional model input
  bool utc = false;                          // optional model input: a timestamp adjusted to UTC
  bool write_levels = true;   // false: no definition levels (for a writer that writes its own, e.g. list children);
                              // validity is not read (may be nullptr), n_nulls only informs the model
};

// An R vector's storage type (docs/API.md, "R vectors"): Integer is INTSXP (int32, NA = INT32_MIN), Real is REALSXP
// (double, NA = R_IsNA: a NaN whose low 32 bits are 1954; other NaNs are values), Integer64 is bit64::integer64
// (int64 in a double vector, NA = INT64_MIN).
enum class RType : uint8_t { Integer, Real, Integer64 };

constexpr PhysicalType physical_type(RType t) {
  return t == RType::Integer ? PhysicalType::Int32 : t == RType::Real ? PhysicalType::Double : PhysicalType::Int64;
}

// What the encoder reads instead of a Page: a page of an R vector as R stores it, NA in place. The encoder finds the
// NA rows (the null count and validity are its own, so they always agree) and packs the other values.
struct RPage {
  RType type = RType::Integer;
  const void* values = nullptr;        // n_rows values, NA included, any alignment
  size_t n_rows = 0;                   // < max_page_rows (2^31); with a model < max_rows (2^20)
  bool nullable = true;                // false: a required column, no definition levels (an NA throws)
  LogicalType logical = LogicalType::None;   // optional model input
  bool utc = false;                          // optional model input: a timestamp adjusted to UTC
};

// What the encoder writes and the decoder reads: the page's sections, uncompressed.
struct EncodedPage {
  PhysicalType type = PhysicalType::Int32;
  Encoding encoding = Encoding::Plain;
  ByteView values;       // the value section
  ByteView dictionary;   // Dictionary, DictionarySorted: the dictionary, PLAIN; otherwise empty
  ByteView levels;       // the definition levels; empty for a required column or without write_levels
  size_t n_rows = 0;
  size_t n_nulls = 0;
};

constexpr size_t max_rows = size_t(1) << 20;        // the models: n_rows < max_rows
constexpr size_t max_page_rows = size_t(1) << 31;   // a fixed encoding: n_rows < max_page_rows (Parquet's num_values is int32)

constexpr size_t value_width(PhysicalType t) { return t == PhysicalType::Int32 ? 4 : 8; }

// Whether an encoding applies to a type: DBP to integers only, ALP to doubles only, Model to none.
constexpr bool applies(Encoding e, PhysicalType t) {
  if (e == Encoding::Model) return false;
  return e == Encoding::DeltaBinaryPacked ? t != PhysicalType::Double : e == Encoding::Alp ? t == PhysicalType::Double : true;
}

// The parquet.thrift Encoding value, for page headers and ColumnMetaData.encodings. DictionarySorted is
// RLE_DICTIONARY too (its dictionary page sets is_sorted); ALP is 10 from parquet-format 2.14.0.
constexpr int32_t parquet_encoding_id(Encoding e) {
  switch (e) {
    case Encoding::Plain: return 0;
    case Encoding::ByteStreamSplit: return 9;
    case Encoding::DeltaBinaryPacked: return 5;
    case Encoding::Dictionary: case Encoding::DictionarySorted: return 8;
    case Encoding::Alp: return 10;
    case Encoding::Model: return -1;
  }
  return -1;
}

}  // namespace pageencode

#endif  // PAGEENCODE_TYPES_HPP
