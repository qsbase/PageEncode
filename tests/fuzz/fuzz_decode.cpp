// The decoder on arbitrary input: type, encoding and counts (any value, invalid ones included) from the header, then
// the dictionary, levels and values sections. Outputs are sized exactly from the counts (or kept small when the counts
// are out of range, which the decoder must reject). Only pageencode::Error may come out.
//   header: u8 type (& 3), u8 encoding (% 7), u8 flags (bit 0: misaligned values output, bit 1: no validity buffer),
//           u24 n_rows, u24 n_nulls, u16 dictionary bytes, u16 levels bytes; then those sections; the rest = values
#include "input.hpp"
using namespace pageencode;
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In in{data, size};
  EncodedPage e;
  e.type = PhysicalType(in.take(1) & 3); e.encoding = Encoding(in.take(1) % 7); const unsigned flags = unsigned(in.take(1));
  e.n_rows = in.take(3); e.n_nulls = in.take(3);
  const size_t dn = in.take(2), ln = in.take(2);
  const auto dict = in.bytes(dn), lev = in.bytes(ln), vals = in.bytes(in.n);
  e.dictionary = {dict.data(), dict.size()}; e.levels = {lev.data(), lev.size()}; e.values = {vals.data(), vals.size()};
  const bool counts_ok = e.n_rows < max_page_rows && e.n_nulls <= e.n_rows;
  const size_t rows = counts_ok ? e.n_rows : 64, nv = counts_ok ? e.n_rows - e.n_nulls : 64;
  auto out = fuzz::exact(nv * value_width(e.type) + (flags & 1)), validity = fuzz::exact(Decoder::validity_bytes(rows));
  try { Decoder().decode(e, out.data() + (flags & 1), (flags & 2) ? nullptr : validity.data()); } catch (const Error&) {}
  return 0;
}
