// Standalone stream round trips and level decoders on arbitrary bytes.
#include "input.hpp"
#include <cstdlib>

using namespace pageencode;

static void split_join(fuzz::In input) {
  const size_t width = 1 + input.take(1) % 32;
  const size_t n = input.n / width;
  const size_t bytes = n * width;
  std::vector<uint8_t> split(bytes), joined(bytes);
  byte_stream_split(input.p, n, width, split.data());
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < width; ++j)
      if (split[j * n + i] != input.p[i * width + j]) std::abort();
  byte_stream_join(split.data(), n, width, joined.data());
  if (bytes && std::memcmp(joined.data(), input.p, bytes)) std::abort();
}

static void bitmap(fuzz::In input) {
  const size_t padding = input.take(1) % 8;
  const size_t n = input.n ? 8 * input.n - padding : 0;
  size_t zeros = 0;
  for (size_t i = 0; i < n; ++i) zeros += ((input.p[i / 8] >> (i % 8)) & 1) == 0;
  std::vector<uint8_t> encoded{73}, decoded(LevelDecoder::validity_bytes(n));
  LevelEncoder().encode_bitmap(input.p, n, zeros, encoded);
  if (encoded.front() != 73) std::abort();
  LevelDecoder::decode_bitmap({encoded.data() + 1, encoded.size() - 1}, n, decoded.data());
  for (size_t i = 0; i < n; ++i)
    if ((decoded[i / 8] ^ input.p[i / 8]) & (1u << (i % 8))) std::abort();
}

static void ids(fuzz::In input) {
  const unsigned width = unsigned(input.take(1) % 33);
  const auto mask = (uint64_t(1) << width) - 1;
  std::vector<uint32_t> values(input.n), decoded(input.n);
  for (size_t i = 0; i < input.n; ++i) values[i] = uint32_t(input.p[i] & mask);
  // PLAIN little-endian dictionary: the low byte is the index; the other bytes are zero.
  uint8_t dictionary[256 * 4] = {};
  for (unsigned i = 0; i < 256; ++i) dictionary[4 * i] = uint8_t(i);
  std::vector<uint8_t> encoded{uint8_t(width)};
  LevelEncoder().encode_rle_bit_packed(values.data(), values.size(), int(width), encoded);
  detail::codec::dict_decode(encoded.data(), encoded.size(), dictionary, sizeof(dictionary),
                             values.size(), decoded.data());
  if (values != decoded) std::abort();
  std::fill(decoded.begin(), decoded.end(), UINT32_MAX);
  LevelDecoder::decode_rle_bit_packed({encoded.data() + 1, encoded.size() - 1}, values.size(), int(width), decoded.data());
  if (values != decoded) std::abort();
}

static void read_stream(fuzz::In input, bool bitmap) {
  const size_t n = input.take(2) % 2048;
  try {
    if (bitmap) {
      std::vector<uint8_t> bits(LevelDecoder::validity_bytes(n));
      LevelDecoder::decode_bitmap({input.p, input.n}, n, bits.data());
    } else {
      const int width = int(input.take(1) % 35) - 1;
      std::vector<uint32_t> ids(n);
      LevelDecoder::decode_rle_bit_packed({input.p, input.n}, n, width, ids.data());
    }
  } catch (const Error&) {}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In input{data, size};
  switch (input.take(1) % 5) {
    case 0: split_join(input); break;
    case 1: bitmap(input); break;
    case 2: ids(input); break;
    case 3: read_stream(input, true); break;
    case 4: read_stream(input, false); break;
  }
  return 0;
}
