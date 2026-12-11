# PageEncode

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24990708.svg)](https://doi.org/10.5281/zenodo.24990708)

PageEncode is an encoding library for Parquet format to losslessly improve numeric data compression. It uses gradient-boosted machines trained on 772 diverse datasets (46 GiB) to select an appropriate encoding before zstd compression.

Across 137 held-out datasets (8.5 GiB), PageEncode stored fewer bytes than the best fixed encoding at all 22 zstd levels for all physical types. [Technical report](https://doi.org/10.5281/zenodo.24990708)
![Compression ratio versus combined write and read time for PageEncode (orange) and each fixed encoding (blue) on INT32, INT64, and DOUBLE pages.](docs/encoding-tradeoffs.png)
The plot shows compression performance for PageEncode (dynamically choosing encoding) vs. fixed encoding across data types in the held-out datasets. The DOUBLE results include ALP, which requires `encoder.set_alp_enabled(true)`.

## Example Usage

PageEncode is a header-only C++17 library and requires linkage to zstd (tested with v 1.6.0). The example round-trips 128 KiB of INT64 timestamps spaced one minute apart, using zstd level 7. PageEncode was trained on pages of 131,072 rows (1 MiB for INT64 and DOUBLE, 512 KiB for INT32). `suggest_encoding` will choose whether to route to the model or pick a fixed heuristically chosen encoding.

```cpp
#include <pageencode/pageencode.hpp>
#include <zstd.h>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

std::vector<std::uint8_t> compress(pageencode::ByteView section, int level) {
    if (section.size == 0) return {};
    std::vector<std::uint8_t> compressed(ZSTD_compressBound(section.size));
    const auto n = ZSTD_compress(compressed.data(), compressed.size(), section.data, section.size, level);
    compressed.resize(n);
    return compressed;
}

std::vector<std::uint8_t> decompress(const std::vector<std::uint8_t>& compressed, std::size_t size) {
    if (size == 0) return {};
    std::vector<std::uint8_t> restored(size);
    ZSTD_decompress(restored.data(), restored.size(), compressed.data(), compressed.size());
    return restored;
}

int main() {
    using namespace pageencode;
    constexpr int level = 7;
    const auto model = Model::load_file("models/x86-64-zstd-1.5.7/int64-CL07-int16-quantized.pemodel.zst");

    constexpr std::size_t raw_bytes = 1u << 17;
    std::vector<std::int64_t> values(raw_bytes / sizeof(std::int64_t));
    std::iota(values.begin(), values.end(), std::int64_t{0});
    std::transform(values.begin(), values.end(), values.begin(),
                   [](std::int64_t minute) { return 1700000000 + 60 * minute; });

    const Page page{PhysicalType::Int64, values.data(), nullptr, values.size(), 0, false};
    const auto choice = suggest_encoding(page.type, level, page.n_rows);
    Encoder encoder;
    auto encoded = encoder.encode(page, model, choice);

    const auto compressed_values = compress(encoded.values, level);
    const auto compressed_dict = compress(encoded.dictionary, level);

    const auto value_bytes = decompress(compressed_values, encoded.values.size);
    const auto dict_bytes = decompress(compressed_dict, encoded.dictionary.size);
    encoded.values = {value_bytes.data(), value_bytes.size()};
    encoded.dictionary = {dict_bytes.data(), dict_bytes.size()};

    std::vector<std::int64_t> decoded(values.size());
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

More details in [API reference](docs/API.md)


## Credits and license

The encodings follow the [Apache Parquet specification](https://github.com/apache/parquet-format/blob/apache-parquet-format-2.14.0/Encodings.md). The floating-point codec implements [ALP](https://doi.org/10.1145/3626717) by Afroozeh, Kuffó, and Boncz. The INT64 delta compatibility test uses bytes emitted by [Apache Arrow C++](https://github.com/apache/arrow) 25.0.1 for the integer sequence described in the fixture.

PageEncode and its bundled models are distributed under the [MIT license](LICENSE). The vendored zstd, xxHash, and libdivsufsort notices are listed in [third_party/zstd](third_party/zstd/README.md).
