# PageEncode

PageEncode encodes and decodes numeric Parquet page sections. It can apply a fixed encoding or use a model to
select one by estimated time and stored bytes. It is a header-only C++17 library and uses the vendored zstd 1.6.0.

## Quick start

Save this as `example.cpp` in the repository root. The example chooses an encoding for an integer page and checks
that decoding recovers its values.

```cpp
#include <pageencode/pageencode.hpp>
#include <array>
#include <cstdint>

int main() {
    using namespace pageencode;

    std::array<std::int64_t, 1024> values{}, decoded{};
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<std::int64_t>(i);

    const Page page{PhysicalType::Int64, values.data(), nullptr, values.size(), 0, false};
    const auto encoding = suggest_encoding(page.type, 7, page.n_rows);
    Encoder encoder;
    const auto encoded = encoding == Encoding::Model
        ? encoder.encode(page, Model::load_file("models/x86-64-zstd-1.5.7/int64-CL07-int16-quantized.pemodel.zst"))
        : encoder.encode(page, encoding);

    Decoder().decode(encoded, decoded.data(), nullptr);
    return decoded == values ? 0 : 1;
}
```

```bash
mkdir -p build
cc -O3 -pthread -c third_party/zstd/zstd.c -o build/example-zstd.o
c++ -std=c++17 -O3 -Iinclude -Ithird_party/zstd example.cpp build/example-zstd.o -pthread -o build/example
./build/example
```

The encoder returns uncompressed little-endian sections. The caller handles final compression, page headers, and
file I/O. The library also supports shared chunk dictionaries, R vectors with NA values in place, and standalone
level-stream and byte-stream-split helpers. [API reference](docs/API.md)

## Model fixtures

Fixture names encode the physical type and zstd level. Load the fixture that matches the page type and the
effective level used by `suggest_encoding()`. [Fixture inventory and model format](docs/MODEL_FORMAT.md)

## Tests

```bash
make check-headers
make test MODELS="models/x86-64-zstd-1.5.7/int64-CL07-int16-quantized.pemodel.zst"
```

`make test` checks golden bytes, round trips, malformed inputs, chunk dictionaries, R vectors, and the standalone
encoders. Pass fixture paths in `MODELS` to include model-dependent cases. The Makefile also provides
`sanitize`, `fuzz`, `fuzz-gcc`, and the s390x cross-endian checks.

## Credits and license

The encodings follow the [Apache Parquet specification](https://github.com/apache/parquet-format/blob/apache-parquet-format-2.14.0/Encodings.md). The floating-point codec implements [ALP](https://doi.org/10.1145/3626717) by Afroozeh, Kuffó, and Boncz. The INT64 delta compatibility test uses bytes emitted by [Apache Arrow C++](https://github.com/apache/arrow) 25.0.1 for the integer sequence described in the fixture.

PageEncode and its bundled models are distributed under the [MIT license](LICENSE). The vendored zstd, xxHash, and libdivsufsort notices are listed in [third_party/zstd](third_party/zstd/README.md).
