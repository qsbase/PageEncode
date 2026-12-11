// R vectors on arbitrary input. Models, optional: PAGEENCODE_FUZZ_MODELS (colon-separated files), loaded once.
//   u8 mode (& 1)
//   mode 0, round trip: u8 R type (% 3), u8 encoding (% 8: 6 and 7 a model of the type, when given), u8 flags (bit 0:
//     required column, bit 1: misaligned output, bit 2: every value whose first byte is 0 mod 5 becomes NA), then the
//     rows (whole values left). The RPage's encoding must equal the equivalent Page's (a scalar pack), an NA in a
//     required column must throw, and the R decode, into a buffer of exactly n_rows values, must give the rows back
//     (NA rows as NA, the others bit for bit).
//   mode 1, untrusted sections: u8 R type (% 4, 3 invalid), u8 encoding (% 7), u24 n_rows, u24 n_nulls, u16 dictionary
//     bytes, u16 levels bytes, u8 flags (bit 0: misaligned output, bit 1: the values at the output, as a PLAIN page in
//     place), those sections, the rest = values. Only pageencode::Error may come out.
#include "input.hpp"
#include <cstdlib>
#include <string>
using namespace pageencode;
static std::vector<Model> models;
extern "C" int LLVMFuzzerInitialize(int*, char***) {
  const char* env = std::getenv("PAGEENCODE_FUZZ_MODELS");
  if (!env || !*env) return 0;
  std::string s = env; size_t at = 0;
  while (at <= s.size()) { const size_t e = s.find(':', at); const std::string f = s.substr(at, e == std::string::npos ? std::string::npos : e - at); if (!f.empty()) models.push_back(Model::load_file(f)); if (e == std::string::npos) break; at = e + 1; }
  return 0;
}
static bool na(RType t, const uint8_t* p) {
  if (t == RType::Integer) { int32_t v; std::memcpy(&v, p, 4); return v == INT32_MIN; }
  uint64_t b; std::memcpy(&b, p, 8);
  if (t == RType::Integer64) return b == 0x8000000000000000ULL;
  return (b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL && (b & 0x000fffffffffffffULL) != 0 && uint32_t(b) == 1954u;
}
static void put_na(RType t, uint8_t* p) {
  if (t == RType::Integer) { const int32_t v = INT32_MIN; std::memcpy(p, &v, 4); }
  else { const uint64_t v = t == RType::Integer64 ? 0x8000000000000000ULL : 0x7ff00000000007a2ULL; std::memcpy(p, &v, 8); }
}
static bool same(ByteView a, ByteView b) { return a.size == b.size && (!a.size || std::memcmp(a.data, b.data, a.size) == 0); }

static void round_trip(fuzz::In& in) {
  const RType t = RType(in.take(1) % 3); const int mode = int(in.take(1) % 8); const unsigned flags = unsigned(in.take(1));
  const PhysicalType pt = physical_type(t); const size_t w = value_width(pt);
  const Model* m = nullptr;
  if (mode >= 6) {
    m = fuzz::model_for(models, pt, (unsigned(mode) - 6) + 2 * (flags >> 3));
    if (!m) return;
  } else if (!applies(Encoding(mode), pt)) return;
  const size_t rows = std::min<size_t>(in.n / w, max_rows - 1);
  auto vals = fuzz::exact(rows * w);
  const auto src = in.bytes(rows * w);
  if (rows) std::memcpy(vals.data(), src.data(), rows * w);
  if (flags & 4) for (size_t i = 0; i < rows; i++) if (vals[i * w] % 5 == 0) put_na(t, vals.data() + i * w);
  // the oracle Page
  std::vector<uint8_t> bm(Decoder::validity_bytes(rows), 0), packed;
  size_t nulls = 0;
  for (size_t i = 0; i < rows; i++) {
    if (na(t, vals.data() + i * w)) { nulls++; continue; }
    bm[i / 8] = uint8_t(bm[i / 8] | (1u << (i % 8)));
    packed.insert(packed.end(), vals.data() + i * w, vals.data() + (i + 1) * w);
  }
  packed.resize(packed.size() + 8);
  RPage r; r.type = t; r.values = vals.data(); r.n_rows = rows; r.nullable = !(flags & 1);
  Encoder er, ep;
  er.set_alp_enabled(true);
  ep.set_alp_enabled(true);
  if (!r.nullable && nulls) {
    try { er.encode(r, Encoding::Plain); std::abort(); } catch (const Error&) {}
    return;
  }
  Page p; p.type = pt; p.values = packed.data(); p.n_rows = rows; p.n_nulls = nulls; p.nullable = r.nullable; p.validity = nulls ? bm.data() : nullptr;
  const EncodedPage a = m ? er.encode(r, *m) : er.encode(r, Encoding(mode));
  const EncodedPage b = m ? ep.encode(p, *m) : ep.encode(p, Encoding(mode));
  if (a.encoding != b.encoding || a.n_nulls != b.n_nulls || !same(a.values, b.values) || !same(a.dictionary, b.dictionary) || !same(a.levels, b.levels)) std::abort();
  auto out = fuzz::exact(rows * w + ((flags & 2) ? 1 : 0));
  uint8_t* o = out.data() + ((flags & 2) ? 1 : 0);
  Decoder().decode(a, t, o);
  for (size_t i = 0; i < rows; i++) {
    if (na(t, vals.data() + i * w)) { if (!na(t, o + i * w)) std::abort(); }
    else if (std::memcmp(o + i * w, vals.data() + i * w, w) != 0) std::abort();
  }
}

static void sections(fuzz::In& in) {
  const int ti = int(in.take(1) % 4); EncodedPage e;
  e.encoding = Encoding(in.take(1) % 7); e.n_rows = in.take(3); e.n_nulls = in.take(3);
  const RType t = RType(ti);
  e.type = ti < 3 ? physical_type(t) : PhysicalType::Int32;
  const size_t dn = in.take(2), ln = in.take(2); const unsigned flags = unsigned(in.take(1));
  const auto dict = in.bytes(dn), lev = in.bytes(ln), vals = in.bytes(in.n);
  e.dictionary = {dict.data(), dict.size()}; e.levels = {lev.data(), lev.size()};
  const bool counts_ok = e.n_rows < max_page_rows && e.n_nulls <= e.n_rows;
  const size_t rows = counts_ok ? e.n_rows : 64, w = 8;
  auto out = fuzz::exact(rows * (ti == 0 ? 4 : w) + (flags & 1));
  uint8_t* o = out.data() + (flags & 1);
  std::vector<uint8_t> v(vals);
  if ((flags & 2) && vals.size() <= rows * (ti == 0 ? 4 : w)) {   // in place: the values at the output
    if (!vals.empty()) std::memcpy(o, vals.data(), vals.size());
    e.values = {o, vals.size()};
  } else {
    e.values = {v.data(), v.size()};
  }
  try { Decoder().decode(e, t, o); } catch (const Error&) {}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In in{data, size};
  if (in.take(1) & 1) sections(in); else round_trip(in);
  return 0;
}
