# PageEncode

PageEncode is a header-only C++17 library for encoding and decoding numeric Parquet pages. Include `<pageencode/pageencode.hpp>` for the Model, Encoder, and Decoder API.

Run `make check-headers` and `make test`.

The encodings follow the [Apache Parquet specification](https://parquet.apache.org/docs/file-format/data-pages/encodings/). The floating-point codec implements [ALP](https://doi.org/10.1145/3626717). The bundled dependencies and their licenses are listed in [third_party/zstd](third_party/zstd/README.md).

PageEncode code is distributed under the [MIT license](LICENSE).
