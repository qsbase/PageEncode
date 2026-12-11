# PageEncode API

PageEncode encodes and decodes numeric Parquet page sections. The caller handles compression, page headers, and file I/O.
The public API is in `<pageencode/pageencode.hpp>`, in the `pageencode` namespace. It requires C++17 and links against zstd (tested with 1.6.0). [Complete example](../README.md#example-usage)

The version macros are available from `<pageencode/version.hpp>` or the umbrella header.
`PAGEENCODE_VERSION_STRING` gives the library version as text. `PAGEENCODE_VERSION_MAJOR`,
`PAGEENCODE_VERSION_MINOR`, and `PAGEENCODE_VERSION_PATCH` are integers. The major version is the model file format version.

## Main classes and structs

| Class | Role |
| --- | --- |
| `Encoder` | Encodes a `Page` or and returns an `EncodedPage`. |
| `Decoder` | Reads an `EncodedPage`. |
| `Model` | Load and run a GBM model to select an encoding.  |
| `Page` | Input to Encoder, output of Decoder.  |
| `EncodedPage` | Output of Encoder, input to Decoder.  |

## Pages

`Page` describes the input values and any null rows.

```cpp
enum class PhysicalType : uint8_t { Int32, Int64, Double };
enum class LogicalType : uint8_t { None, Date, Time, TimestampMillis, TimestampMicros, TimestampNanos };

struct Page {
    PhysicalType type = PhysicalType::Int32;
    const void* values = nullptr;      // n_rows - n_nulls consecutive values
    const uint8_t* validity = nullptr; // one bit per row, least significant first; 1 means present
    size_t n_rows = 0;                 // includes null rows
    size_t n_nulls = 0;
    bool nullable = true;              // false for required columns (no nulls or bitmap)
    LogicalType logical = LogicalType::None;
    bool utc = false;                  // timestamp adjusted to UTC
    bool write_levels = true;          // false when the caller supplies its own levels
};
```

`EncodedPage` describes the uncompressed sections returned by the encoder and accepted by the decoder.

```cpp
struct ByteView {
    const uint8_t* data = nullptr;
    size_t size = 0;                   // bytes
};

struct EncodedPage {
    PhysicalType type = PhysicalType::Int32;
    Encoding encoding = Encoding::Plain;
    ByteView values;
    ByteView dictionary;               // empty for non-dictionary encodings
    ByteView levels;                   // empty for required columns or when write_levels is false
    size_t n_rows = 0;
    size_t n_nulls = 0;
};
```

## Encoding heuristic

`suggest_encoding(type, level, n_rows)` recommends a model or a fixed encoding. The models were trained on 131,072-row pages.
On small pages, particularly at low zstd levels, choosing an encoding can cost more than it saves. The lower cutoff depends on the physical type and zstd level.

| Row count (including nulls) | Integers | Doubles |
| --- | --- | --- |
| Below the cutoff | `DeltaBinaryPacked` | `ByteStreamSplit` |
| From the cutoff to just under 2^20 | `Model` | `Model` |
| From 2^20 to just under 2^31 | `ByteStreamSplit` | `Plain` |

## Encoding a page

A model file corresponds to a physical type and zstd level. `Model::load_file(path)` loads a file and
`Model::load(data, size)` loads its bytes from memory. The model exposes its physical type, page compression level, and price per byte through `type()`, `level()`, and `alpha()`. [Model files](MODEL_FORMAT.md)

```cpp
Encoder encoder;
const auto choice = suggest_encoding(page.type, level, page.n_rows);
const auto encoded = encoder.encode(page, model, choice);
```

| Call | Behavior |
| --- | --- |
| `encode(page, choice)` | Uses a fixed encoding without loading a model. Passing `Encoding::Model` throws `Error`. |
| `encode(page, model)` | Lets the model choose the encoding. |
| `encode(page, model, choice)` | Uses the model only when `choice == Encoding::Model`.  |

Both integer types and doubles support `Plain`, `ByteStreamSplit`, `Dictionary`, and `DictionarySorted`.
Integers also support `DeltaBinaryPacked`. For doubles, `encoder.set_alp_enabled(true)` allows that encoder to write ALP pages when the intended reader supports them. ALP is off by default. While it is off, the model chooses among the other encodings and an explicit `Encoding::Alp` request throws `Error`. A model can still use an ALP trial to inform its choice.

`parquet_encoding_id(encoded.encoding)` gives the Parquet page-header ID.

## Decoding a page

`decoder.decode(encoded, values, validity)` takes an `EncodedPage` with uncompressed sections. It writes
`n_rows - n_nulls` packed values of the page's physical type. The validity buffer needs `Decoder::validity_bytes(n_rows)` bytes.
It can be `nullptr` when the levels section is empty and there are no nulls.

```cpp
Decoder decoder;
std::vector<int64_t> values(encoded.n_rows - encoded.n_nulls);  // INT64 page
std::vector<uint8_t> validity(Decoder::validity_bytes(encoded.n_rows));
decoder.decode(encoded, values.data(), validity.data());
```

Each thread needs its own `Decoder`. Decoding requires no model. Invalid inputs throw `pageencode::Error`.

## Chunk dictionaries

Pages in the same column chunk can share a `ChunkDictionary`. All three forms of `encode()` accept it as the last optional argument.

```cpp
ChunkDictionary dictionary(page.type, byte_limit);
const auto encoded = encoder.encode(page, model, dictionary);
```

For a dictionary-encoded page, `encoded.dictionary` contains only the entries that page added.
At the end of the chunk, `dictionary.values()` gives the complete dictionary for the Parquet dictionary page. `dictionary.sorted()`
indicates whether it may carry the `is_sorted` flag.

The maximum dictionary size is 2^31 - 1 bytes. If adding entries would exceed the limit, the model chooses another encoding. An explicit dictionary encoding throws `Error` in that case.
`clear()` starts a new chunk of the same type, and `reset(type)` also changes the type.

## Level streams and IDs

`LevelEncoder` and `LevelDecoder` work on individual streams. For a validity bitmap, each bit represents one row, with zero for null. The encoder appends to the byte buffer.

```cpp
LevelEncoder encoder;
std::vector<uint8_t> levels;
encoder.encode_bitmap(validity, n_rows, n_nulls, levels);

std::vector<uint8_t> bitmap(LevelDecoder::validity_bytes(n_rows));
LevelDecoder::decode_bitmap({levels.data(), levels.size()}, n_rows, bitmap.data());
```

For levels above 1 or dictionary IDs, `encoder.encode_rle_bit_packed(values, n, width, bytes)` takes `n` unsigned 32-bit values. `LevelDecoder::decode_rle_bit_packed(stream, n, width, out)` writes those same levels or IDs to an array of `n` elements. Both calls take the bit width (0–32) separately. The stream contains just the encoded runs, without a length or width prefix.

## R vectors

An `RPage` takes an `RType` (`Integer`, `Real`, or `Integer64`), a pointer to the vector, and its row count.
It works with the same `encode()` overloads as `Page`. NA values stay in place in the input vector.

`decoder.decode(encoded, r_type, out)` writes all `n_rows` values, restoring NA at null rows. It throws if a non-null value would be indistinguishable from R's NA.

Normally the destination R vector occupies separate memory from the encoded sections. *For a PLAIN page with no nulls*, the caller can decompress the values directly into the vector and pass that same address as both `encoded.values.data` and `out`.
