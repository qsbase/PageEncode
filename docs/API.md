# PageEncode API

PageEncode works on one page of a flat numeric column:

- **`Model`** picks the encoding.
- **`suggest_encoding()`** recommends a fixed encoding or the model using the physical type, row count, and zstd level.
- **`Encoder`** encodes the values and definition levels, in the model's pick or in a given encoding.
- **`Decoder`** decodes them back, treating its input as untrusted.

The encoder returns uncompressed sections. The consumer handles final compression, page headers, and file I/O.
Multiple pages in one column chunk can share a `ChunkDictionary`.

## Requirements

- C++17, with either byte order. Include `<pageencode/pageencode.hpp>`. The big-endian test targets use s390x
  under emulation.
- The umbrella, model, and encoder headers require zstd 1.6.0. Compile and link one copy of the vendored build in
  `third_party/zstd/`. Model probes and trials use compressed sizes, which can vary by zstd version. Define
  `PAGEENCODE_ALLOW_ANY_ZSTD` to use another version. The decoder, level encoder, byte-stream helpers, and encoding
  heuristic can be used from their own headers without zstd.
- Optimized for -O3 with no `-march`; -O2 is supported and tracked. On x86-64 the AVX2 kernels are chosen at run
  time, with identical output.

## Errors

Every failure throws `pageencode::Error` (derived from `std::runtime_error`, messages start with `pageencode:`):
malformed input to the decoder, a corrupt model file, an argument out of range. Allocation failure throws
`std::bad_alloc`. Nothing exits, aborts or prints. After an exception every object is still valid and can be reused.

## Pages

```cpp
namespace pageencode {

enum class PhysicalType : uint8_t { Int32, Int64, Double };

enum class Encoding : uint8_t {
  Plain, ByteStreamSplit, DeltaBinaryPacked /* integers */, Dictionary, DictionarySorted, Alp /* Double */,
  Model,  // use a model to choose the encoding
};

enum class LogicalType : uint8_t { None, Date, Time, TimestampMillis, TimestampMicros, TimestampNanos };

struct ByteView { const uint8_t* data = nullptr; size_t size = 0; };

// What the encoder reads: a page as the writer holds it.
struct Page {
  PhysicalType type;
  const void* values;          // the non-null values, packed: n_rows - n_nulls of them, any alignment
  const uint8_t* validity;     // n_rows bits, LSB first, 1 = non-null (Arrow layout); nullptr = no nulls
  size_t n_rows;               // < max_page_rows with a fixed encoding, < max_rows with a model
  size_t n_nulls;              // checked against validity
  bool nullable = true;        // false: a required column, no definition levels (validity must be nullptr)
  LogicalType logical = LogicalType::None;   // optional model input (below)
  bool utc = false;                          // optional model input: a timestamp adjusted to UTC
  bool write_levels = true;    // false: no definition levels; validity is not read, n_nulls only informs the model
};

// What the encoder writes and the decoder reads: the page's sections, uncompressed.
struct EncodedPage {
  PhysicalType type;
  Encoding encoding;
  ByteView values;       // the value section
  ByteView dictionary;   // Dictionary, DictionarySorted: the dictionary, PLAIN; otherwise empty
  ByteView levels;       // the definition levels; empty for a required column or without write_levels
  size_t n_rows;
  size_t n_nulls;
};

constexpr size_t max_rows = size_t(1) << 20;            // with a model: n_rows < max_rows
constexpr size_t max_page_rows = size_t(1) << 31;       // with a fixed encoding: n_rows < max_page_rows
constexpr size_t value_width(PhysicalType t);           // 4 or 8
constexpr bool applies(Encoding e, PhysicalType t);      // DBP: integers only; ALP: Double only; Model: none

}
```

`EncodedPage` is the decoder's whole input, so a page from anywhere can be decoded once it is massaged into these
seven fields. Everything else (the value count, dictionary entries, bytes used) follows from them and is not stored.

Doubles are taken as bit patterns: every NaN payload, -0.0 and infinity round-trips exactly.

**Logical type.** `logical` and `utc` are optional model inputs that can affect the encoding pick. The codecs
interpret values according to their physical type.

**Values only.** A writer that writes its own levels (Parquet list children: the list's repetition and definition
levels mark NA elements together with NULL and empty rows) sets `write_levels = false`. The encoder then neither reads
`validity` (it may be nullptr with nulls) nor writes `levels`; `n_nulls` still feeds the model (the page's null
share), so the pick and every section are the ones a full encode gives. Decode such a page's values as a page of
`n_rows - n_nulls` rows without nulls (`n_rows` the value count, `n_nulls` 0): the decoder rejects nulls without
levels.

**Page size.** With a fixed encoding a page holds fewer than `max_page_rows` = 2^31 rows, Parquet's own limit
(`num_values` is an int32); with a model, fewer than `max_rows` = 2^20 rows, the models' limit. More throws. Parquet
also stores a page's sizes as int32, so a caller whose page could pass 2^31 − 1 bytes checks that itself (2^20 values
take at most 8 MiB). Any size in range encodes and round-trips the same way; from 2^20 rows on, the definition levels
are the greedy encoding (see Encoder). On smaller pages, the time
spent deciding can outweigh the gains from the model's pick. See [Encoding heuristic](#encoding-heuristic) for the row cutoffs.

## Model

```cpp
class Model {
 public:
  static Model load(const uint8_t* p, size_t n);        // a model file's bytes; copies what it needs
  static Model load_file(const std::string& path);

  PhysicalType type() const;
  double alpha() const;                  // stored byte weight in ns per byte
  int level() const;                     // page compression level
};
```

A `Model` picks the encoding for pages of one physical type. It is immutable once loaded, so one instance can be
shared by any number of threads and encoders; copies share it.

**Kernel versions are chosen at load.** Loading resolves each of the model's feature schemes once, to function
pointers for this CPU (AVX2 or plain) and type, including the value-table and delta-table pass versions its feature
mask needs (template flags CNT, POS, REP, LZ, LZM). Pages then run with no dispatch, and a new template flag changes
only the resolver.

The caller selects the model file for the page's physical type and zstd level. When using `suggest_encoding()`, select
the model for the effective level described below.

### Model files

The caller loads a fixture for the page's type and effective compression level. To embed a fixture, compile its
bytes into the application and pass them to `Model::load`. [Fixture names and binary format](MODEL_FORMAT.md)

## Encoding heuristic

```cpp
constexpr Encoding suggest_encoding(PhysicalType type, int level, size_t n_rows) noexcept;
```

Include `<pageencode/encoding_heuristic.hpp>`. Call `suggest_encoding()` before encoding with the page's physical
type, zstd level, and row count including nulls. Level 0 means zstd's default level, 3. Other levels are clamped to 1–22.

| Page size | Integers | Double |
| --- | --- | --- |
| Below the model cutoff | DELTA_BINARY_PACKED | BYTE_STREAM_SPLIT |
| From the cutoff through 2^20 − 1 rows | `Encoding::Model` | `Encoding::Model` |
| From 2^20 rows | BYTE_STREAM_SPLIT | PLAIN |

The cutoff drops with compression level. It is 42,495 integer rows or 1,328 double rows at levels 1–2, 940 or 30 at
level 6, and 32 or 1 at level 22. The table in `encoding_heuristic.hpp` gives the cutoff for each type and level.

```cpp
const auto choice = pageencode::suggest_encoding(page.type, level, page.n_rows);
const auto encoded = choice == pageencode::Encoding::Model
    ? encoder.encode(page, model)
    : encoder.encode(page, choice);
```

Here `model` is the loaded model for the page's type and effective level. Use `physical_type(rpage.type)` with an
`RPage`. Pass the chunk dictionary to either overload when using append mode. `Encoding::Model` has no Parquet ID
(`parquet_encoding_id` returns −1). Fixed-encoding calls and decoders reject it.

## Encoder

```cpp
class Encoder {
 public:
  Encoder();

  EncodedPage encode(const Page& page, const Model& model);   // the model picks the encoding
  EncodedPage encode(const Page& page, Encoding encoding);     // a fixed encoding
};
```

An `Encoder` holds all mutable state: codec and feature scratch, zstd contexts for the model's probes and trials, and
output buffers. Use one per thread; it can be moved, not copied. Reused across pages and models, it keeps its buffers.

- `encode(page, model)` computes the page's features, runs the model and encodes the values in the encoding it
  picks, reusing the trial encodes the model already made. It throws if `model.type() != page.type`, or from
  `max_rows` rows on (an RPage before its values are read).
- `encode(page, encoding)` throws if the encoding does not apply to the type (DBP on Double, ALP on integers).
- The definition levels are the smallest possible encoding (exact) below `max_rows` rows. From `max_rows` on (fixed
  encodings only) they are a fast greedy encoding, the same bytes as `LevelEncoder::encode_bitmap`. Its rule:
  - Each maximal run of 24 or more equal rows (after completing the open literal group) is one RLE run.
  - Everything between is one bit-packed run.
  - Its size is bounded by the bitmap size plus 1/64 of that size and six bytes.
  A page without nulls or with every row null is one RLE run at any size.
- The views in the result point into the encoder, or into `page.values` for Plain. They stay valid until the next
  `encode()` on that encoder, and for Plain while `page.values` does.

## Chunk dictionaries

```cpp
class ChunkDictionary {
 public:
  // limit: the dictionary's largest size in bytes, at most max_bytes (suggested: 2^16 entries x the value width)
  explicit ChunkDictionary(PhysicalType type = PhysicalType::Int64, size_t limit = max_bytes);
  PhysicalType type() const;
  size_t limit() const;
  void clear();                        // start the next column chunk
  void reset(PhysicalType type);       // ... of another type
  size_t size() const;                 // entries
  ByteView values() const;             // the dictionary page's values, PLAIN, in id order
  bool sorted() const;                 // every entry ascends: the dictionary page may set is_sorted
  static constexpr size_t max_bytes;   // INT32_MAX
};

class Encoder {
 public:
  EncodedPage encode(const Page& page, const Model& model, ChunkDictionary& dictionary);
  EncodedPage encode(const Page& page, Encoding encoding, ChunkDictionary& dictionary);
};
```

Parquet allows one dictionary page per column chunk, and every dictionary-encoded page of the chunk indexes it.
When a column chunk has several pages (a list column's children, for example), each page still gets its own
encoding, and the pages that get a dictionary encoding share the chunk's `ChunkDictionary`. Encoding with it is
**append mode**.

- **Per chunk.** Every page of a chunk goes through the `ChunkDictionary` overloads, or none does. A chunk whose first
  pages are not dictionary-encoded is in append mode all the same; its dictionary stays empty until a page is.
- **Encoding.** A Dictionary or DictionarySorted page looks its distinct values up in the dictionary. Values it holds
  keep their ids; the new ones get the next ids, in first occurrence for Dictionary and ascending for
  DictionarySorted. The ids take the rounded width of "Wire formats" for the largest id the page uses. Ids already
  given out never change, so every page is final when encoded and can be compressed and written at once; the
  dictionary page, complete only at the chunk's end, goes in front of them.
- **Output.** `values` holds the width and the page's ids into the whole dictionary; `dictionary` holds only the
  entries this page appended (none when the dictionary holds all its values). So the chunk's dictionary page is the
  pages' `dictionary` sections concatenated in order, which is `ChunkDictionary::values()`. The result's views last
  until the encoder's next `encode()`, `values()` until the dictionary next changes.
- **Choosing.** A model picks with the page's inputs against the chunk's dictionary. Among the features, the DICT
  probe and the DICT size estimate count only the values new to the dictionary and size the ids by the largest chunk
  id; the Dictionary and DictionarySorted trials encode the page as above, and their sizes are its ids and new
  entries. Every other input is the page's own. When the encoder already produced the chosen encoding in a trial,
  it uses that result.
- **Nothing else changes the dictionary.** A page that is not dictionary-encoded, the trials, and a refused request
  leave it as it was.
- **While the dictionary is empty**, a page gives the same bytes and pick as `encode(page, ...)` without one, at about
  the same cost (the lookup map is built only when a later page needs it). So a chunk of one page, as for flat
  columns, is the same either way.
- **The limit.** Parquet stores a page's size as 32-bit, so a dictionary holds at most `max_bytes`; `limit` sets a
  smaller one. Only the page's new entries count against it, exactly, so a full dictionary still serves pages whose
  values it holds. A model's Dictionary or DictionarySorted pick whose new entries would pass the limit falls back to
  the model's best other encoding (the next-lowest cost); a fixed Dictionary or DictionarySorted request throws
  `Error`. Set the limit to 2^16 times the value width to keep dictionary IDs within 16 bits.
- **`sorted()`** is true when every entry ascends (integers by signed value, doubles in IEEE total order), which a
  single DictionarySorted page always gives; only then may the dictionary page set `is_sorted`. A DictionarySorted
  page's new entries ascend among themselves, and keep `sorted()` only if they continue the order.
- **Exceptions** leave the dictionary valid: its one change, appending a page's new entries, comes after everything
  that can throw, and a lookup map left behind by an exception is rebuilt from the entries.
- **Decoding** needs no change: decode each dictionary-encoded page with `dictionary` set to the whole chunk
  dictionary.

## Decoder

```cpp
class Decoder {
 public:
  Decoder();
  // values: n_rows - n_nulls values of page.type, any alignment. validity: validity_bytes(n_rows) writable; it may
  // be nullptr only when page.levels is empty (no nulls; a non-null one is then set to all rows non-null).
  void decode(const EncodedPage& page, void* values, uint8_t* validity);
  static size_t validity_bytes(size_t n_rows);   // ceil(n_rows / 8) + 16
};
```

The decoder's input is untrusted. Any length, width, offset, index or count inconsistent with the sections and the
counts throws `Error`, as does any missing or trailing byte. It never reads outside the sections or writes outside
its outputs, and caps what it allocates by the sizes it was given. It takes pages of up to `max_page_rows` − 1 rows,
so what it allocates (an aligned copy of the values, an R decode's buffers) grows with the page's `n_rows`: a caller
decoding untrusted pages bounds `n_rows` itself. Empty `levels` means no nulls (`n_nulls` must be 0). Use one per
thread.

## R vectors

A page of an R vector as R stores it, NA in place, without a validity bitmap or a null count from the caller: the
encoder finds the NA rows, the decoder writes them back.

```cpp
enum class RType : uint8_t { Integer, Real, Integer64 };
constexpr PhysicalType physical_type(RType t);   // Int32, Double, Int64

struct RPage {
  RType type = RType::Integer;
  const void* values = nullptr;        // n_rows values, NA included, any alignment
  size_t n_rows = 0;                   // < 2^20
  bool nullable = true;                // false: a required column, no definition levels (an NA throws)
  LogicalType logical = LogicalType::None;   // optional model input
  bool utc = false;
};

class Encoder {
  EncodedPage encode(const RPage& page, const Model& model);
  EncodedPage encode(const RPage& page, Encoding encoding);
  EncodedPage encode(const RPage& page, const Model& model, ChunkDictionary& dictionary);
  EncodedPage encode(const RPage& page, Encoding encoding, ChunkDictionary& dictionary);
};
class Decoder {
  // out: n_rows values as R stores them, any alignment
  void decode(const EncodedPage& page, RType type, void* out);
};
```

| RType | R | Physical type | NA |
| --- | --- | --- | --- |
| `Integer` | integer (`INTSXP`) | Int32 | `INT32_MIN` (`NA_integer_`) |
| `Real` | double (`REALSXP`) | Double | R's `R_IsNA`: a NaN whose low 32 bits are 1954, any sign, quiet or signalling. Other NaNs are values. |
| `Integer64` | `bit64::integer64` (int64 bits in a double vector) | Int64 | `INT64_MIN` |

- **Encode.** The NA rows are the null rows, so the null count and the validity always agree, and are not
  checked again.
  - A page without an NA is read in place: no copy, no bitmap.
  - A page with some has its other values packed and its validity built, in one branch-free pass.
  - The result is byte for byte that of `encode(page, ...)` on the equivalent `Page`, so the model picks the same.
  - Views into packed values last until the encoder's next call.
  - An NA in a required column (`nullable = false`) throws.
- **Decode.** Each row gets its value, and a null row gets R's NA. For `Real` that is `NA_real_`,
  `0x7FF00000000007A2`, so an NA comes back canonical whatever its payload was.
- **A stored value that R would read as NA throws**, as R cannot hold it as a value: `INT32_MIN`, `INT64_MIN`, or a
  `Real` whose bits are `R_IsNA`. Such files come from writers outside R.
- **After a throw, `out` may be partly written.** A page without nulls is decoded straight into it before its values
  are checked.
- **The sections must not overlap `out`.** The one exception is a PLAIN page without nulls, whose values may already
  be at `out` (decompressed straight into the vector); it is then only checked.
- **The levels** are any width-1 RLE/bit-packed hybrid stream without a length prefix, as `decode` reads them.
  Zero-length runs, and RLE runs past `n_rows`, are rejected.
- **Not covered:** R types that need converting are the caller's (a Date, POSIXct or hms held as double, an integer
  stored as a double), and so are list columns' children. They keep the `Page` API.

## Level streams and IDs

Include `<pageencode/levels.hpp>` to write Parquet's RLE/bit-packed level and dictionary ID streams without a length
prefix. The same encoders can serve strings, booleans, and lists.

```cpp
class LevelEncoder {
 public:
  // n levels of 0 or 1 as a bitmap (bit i is level i, least significant bit first), zeros of them 0: the smallest
  // encoding below max_rows levels, the fast greedy one (see Encoder) from max_rows on. The bitmap is not read when
  // the levels are all equal.
  void encode_bitmap(const uint8_t* bits, size_t n, size_t zeros, std::vector<uint8_t>& out);
  // n values of width bits (0 to 32), for dictionary IDs and levels above 1. Uses the dictionary codecs' rule.
  void encode_rle_bit_packed(const uint32_t* values, size_t n, int width, std::vector<uint8_t>& out);
};
```

Both append to `out`. `encode_bitmap` uses the same rules as `EncodedPage::levels`. It uses the exact encoder below
`max_rows` levels and the greedy encoder at that limit and above. `encode_rle_bit_packed` throws `Error` for a width
outside 0–32 or a value that does not fit it. Use one instance per thread to keep the scratch buffers local.

## Byte stream split

The BYTE_STREAM_SPLIT kernels also work on general buffers. They use
vector code for widths 4 and 8, with AVX2 chosen at run time on x86-64, and plain loops for other widths. There are no
checks and no nulls: the caller owns both buffers.

```cpp
enum class ByteOrder : uint8_t {
  Native,   // stream k: byte k of each element as it lies in memory (a plain byte transpose; the same bytes on every host)
  Little,   // stream k: byte k of each element's little-endian form (Parquet's BYTE_STREAM_SPLIT)
};
template <ByteOrder O = ByteOrder::Native>
void byte_stream_split(const void* src, size_t n, size_t width, void* dst) noexcept;   // n elements -> width streams
template <ByteOrder O = ByteOrder::Native>
void byte_stream_join(const void* src, size_t n, size_t width, void* dst) noexcept;    // width streams -> n elements
```

- **The layout:** stream k is at `dst + k * n` (split) or `src + k * n` (join).
- **The buffers:** `src` and `dst` must not overlap; any alignment is fine.
- **The byte order is a per-call template argument.** A program can use native order for raw blocks and little-endian
  order for Parquet pages.
- **On a little-endian host** the two orders are the same bytes.
- **On a big-endian host,** `Little` is the same transpose with the streams in reverse order, so it runs the same
  vector code.

## Parquet ids

```cpp
constexpr int32_t parquet_encoding_id(Encoding e);   // the parquet.thrift Encoding value, for page headers
```

PLAIN 0, BYTE_STREAM_SPLIT 9, DELTA_BINARY_PACKED 5, RLE_DICTIONARY 8 (both dictionary encodings; DictionarySorted
also sets the dictionary page's `is_sorted`), ALP 10 (added in parquet-format 2.14.0). The dictionary page's own
encoding is PLAIN.

## Wire formats

All little-endian. Each is an uncompressed section of `EncodedPage`.

**Byte order.** A page's values (`Page::values`) and the decoder's output are native values in memory; every section
(`values`, `dictionary`, `levels`), `ChunkDictionary::values()` and a model file are little-endian, as Parquet stores
them. On a little-endian target the PLAIN section is the caller's values, without a copy; on a big-endian one it is an
owned little-endian copy, valid until the encoder's next call.

| Section | Layout |
| --- | --- |
| Plain | The values. |
| ByteStreamSplit | Byte k of every value, for k = 0 .. width-1, one stream after another. |
| DeltaBinaryPacked | The writer uses 128-value blocks with four 32-value miniblocks. The decoder also accepts other Parquet block and miniblock sizes, including the 256-value blocks used by Arrow for INT64. |
| Dictionary, DictionarySorted | Values: 1 byte bit width, then the indices as the RLE/bit-packed hybrid. The width is the minimal width of the largest index rounded up so that no index straddles a byte: 3 to 4 and 5-7 to 8, and for DictionarySorted 9-15 to 16; other widths stay minimal. For a chunk dictionary's page the largest index is the largest it uses. The decoder reads any width up to 32, as Parquet allows. Dictionary: the distinct values (a chunk dictionary's page: the entries it appended), PLAIN. Sorted: integers by signed value, doubles in IEEE total order (-NaN first, -0 before +0, +NaN last). |
| Alp | parquet-format 2.14.0 ALP: 7-byte header (compression mode 0, integer encoding 0, log2 vector size 10, value count), one 4-byte offset per vector of 1024, then per vector its exponent, factor, exception count, frame of reference, bit width, packed integers and exceptions. |
| Levels | DataPageV2 definition levels of a flat optional column (max level 1): the RLE/bit-packed hybrid at bit width 1, no length prefix. |

## Guarantees

- **Determinism:** the encoders emit little-endian sections. Model inputs and near-tie picks can vary with zstd's
  compressed sizes or floating-point rounding. `make parity-check PARITY_ARGS=--pick` compares feature values,
  model inputs, and picks across byte orders for the fixtures passed with `MODELS`.
- **Round trip:** decoding what the encoder produced gives the page back bit for bit, for every encoding valid for
  the type.
- **Reference bytes:** `tests/golden.tsv` records expected output hashes for synthetic cases, including rounded
  dictionary ID widths.
- **Safe on untrusted input:** `Decoder::decode` and `Model::load` are tested on corrupt input (truncations, byte
  flips, wrong counts; models that still load are run) and fuzzed with libFuzzer, under AddressSanitizer and
  UndefinedBehaviorSanitizer (`make sanitize`, `make fuzz`).
- **Page size:** model-based encoding accepts fewer than 2^20 rows. Fixed encodings accept fewer than 2^31 rows.
- **Chunk dictionaries:** a page of a chunk whose dictionary has entries is encoded and picked against it (append
  mode), so its bytes and pick can differ from a page-local encode's by design.

## Code structure

```
include/pageencode/
  pageencode.hpp         everything below
  types.hpp              PhysicalType, Encoding, LogicalType, ByteView, Page, RType, RPage, EncodedPage, Error,
                         parquet_encoding_id
  model.hpp              Model
  encoder.hpp            Encoder, ChunkDictionary
  decoder.hpp            Decoder
  encoding_heuristic.hpp suggest_encoding
  levels.hpp             LevelEncoder
  byte_stream_split.hpp  byte_stream_split, byte_stream_join, ByteOrder
  detail/
    common.hpp           buffers, errors, CPU dispatch, byte reader (detail)
    codec/               bss, dbp, dict, alp, bitpack              (detail::codec)
      bitmap_levels.hpp  exact and greedy bitmap encoders and the checked decoder (detail::levels, detail::page_levels)
      rle_bit_packed.hpp  shared arbitrary-width writer            (detail::codec)
    rvector.hpp          R vectors: NA scan, pack, expand         (detail::rvec)
    features.hpp         the feature kernel and its resolver      (detail::feat)
    trees.hpp            the compact tree walker                  (detail::trees)
    policy.hpp           genome, policy and the pick              (detail::policy)
    model_file.hpp       the model file reader                    (detail::model_file)
    model_zstd.hpp       zstd version check, context, and error helper (detail)
models/                  model fixtures and checksum manifests (docs/MODEL_FORMAT.md)
third_party/zstd/        the vendored zstd 1.6.0 build
tests/                   build checks (make check-headers); golden bytes, round trips, corrupt input (make test, make sanitize);
                         fuzz targets (tests/fuzz, make fuzz)
```

Public names are in `pageencode::`, everything else in `pageencode::detail::`. Every macro starts with
`PAGEENCODE_`. The public headers hold only declarations and thin wrappers, so reading them is reading the API.
