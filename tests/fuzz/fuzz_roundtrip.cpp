// Every encoding on arbitrary values (and a validity bitmap from the input): the encoder must accept them and the
// decoder must give them back bit for bit.
//   u8 type (% 3), u8 encoding (% 6), u8 nulls (% 3: none, bitmap from the input, required column), [u16 n_rows and
//   the bitmap's bytes], then the values (as many as the bitmap's non-null rows, or all whole values left)
#include "input.hpp"
#include <cstdlib>
using namespace pageencode;
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In in{data, size};
  Page p; p.type = PhysicalType(in.take(1) % 3); const Encoding enc = Encoding(in.take(1) % 6); const int nulls = int(in.take(1) % 3);
  if (!applies(enc, p.type)) return 0;
  const size_t w = value_width(p.type);
  std::vector<uint8_t> bm;
  if (nulls == 1) {
    p.n_rows = in.take(2); bm = in.bytes((p.n_rows + 7) / 8); bm.resize((p.n_rows + 7) / 8);
    p.n_nulls = 0; for (size_t i = 0; i < p.n_rows; i++) p.n_nulls += !(bm[i / 8] >> (i % 8) & 1);
    p.validity = bm.data();
  }
  const size_t want = nulls == 1 ? p.n_rows - p.n_nulls : in.n / w;
  if (want * w > in.n) return 0;
  const auto vals = in.bytes(want * w);
  if (nulls != 1) p.n_rows = want;
  p.nullable = nulls != 2; p.values = vals.data();
  Encoder e;
  e.set_alp_enabled(true);
  const EncodedPage r = e.encode(p, enc);
  auto out = fuzz::exact(vals.size()), validity = fuzz::exact(Decoder::validity_bytes(p.n_rows));
  Decoder().decode(r, out.data(), p.nullable ? validity.data() : nullptr);
  if (out != vals) std::abort();
  if (nulls == 1) for (size_t i = 0; i < p.n_rows; i++) if ((validity[i / 8] ^ bm[i / 8]) >> (i % 8) & 1) std::abort();
  return 0;
}
