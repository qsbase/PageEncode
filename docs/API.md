# PageEncode API

Include `<pageencode/pageencode.hpp>` and link the vendored zstd. A `Page` describes the physical type, packed non-null values, row count, and optional validity bitmap.

Pass a page and an `Encoding` to `Encoder::encode` to use a fixed encoding. To choose an encoding with a model, pass a `Model` loaded with `Model::load` or `Model::load_file`. The model must match the physical type. Encoders can also append pages to a shared chunk dictionary.

The encoder returns views of the page sections. Consume them before reusing the encoder and keep the input values alive while reading a borrowed PLAIN section. Use `Decoder::decode` to recover the values. The caller handles compression and file I/O. See the [model file format](MODEL_FORMAT.md).
