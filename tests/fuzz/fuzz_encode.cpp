// Encoding with real models on arbitrary values: features, trials and trees on any data. Models: the files listed in
// PAGEENCODE_FUZZ_MODELS (colon-separated), loaded once. The pick's encoding must decode back to the values.
//   u8 model index, u8 flags (bit 0: insert nulls, bits 1-3: logical type, bit 4: UTC, bit 5: allow ALP), then the values (whole values only)
#include "input.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace pageencode;
static std::vector<Model> models;
extern "C" int LLVMFuzzerInitialize(int*, char***) {
  const char* env = std::getenv("PAGEENCODE_FUZZ_MODELS");
  if (!env || !*env) { std::fprintf(stderr, "set PAGEENCODE_FUZZ_MODELS to model files (colon-separated)\n"); std::exit(2); }
  std::string s = env; size_t at = 0;
  while (at <= s.size()) { const size_t e = s.find(':', at); const std::string f = s.substr(at, e == std::string::npos ? std::string::npos : e - at); if (!f.empty()) models.push_back(Model::load_file(f)); if (e == std::string::npos) break; at = e + 1; }
  return 0;
}
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In in{data, size};
  const Model& m = models[in.take(1) % models.size()]; const unsigned flags = unsigned(in.take(1));
  Page p; p.type = m.type(); const size_t w = value_width(p.type);
  p.logical = LogicalType(((flags >> 1) & 7) % 6);
  p.utc = (flags & 16) != 0;
  const size_t n = in.n / w; const auto vals = in.bytes(n * w);
  std::vector<uint8_t> bm;
  if (flags & 1) {   // a null after every value whose low byte is 0 mod 8
    std::vector<int> valid;
    for (size_t i = 0; i < n; i++) { valid.push_back(1); if (vals[i * w] % 8 == 0) valid.push_back(0); }
    p.n_rows = valid.size(); bm.assign((p.n_rows + 7) / 8, 0);
    for (size_t i = 0; i < p.n_rows; i++) if (valid[i]) bm[i / 8] |= uint8_t(1u << (i % 8)); else p.n_nulls++;
    p.validity = bm.data();
  } else p.n_rows = n;
  p.values = vals.data();
  static Encoder e;
  e.set_alp_enabled((flags & 32) != 0);
  const EncodedPage r = e.encode(p, m);
  if (!(flags & 32) && r.encoding == Encoding::Alp) std::abort();
  auto out = fuzz::exact(vals.size()), validity = fuzz::exact(Decoder::validity_bytes(p.n_rows));
  Decoder().decode(r, out.data(), validity.data());
  if (out != vals) std::abort();
  for (size_t i = 0; i < p.n_rows; ++i) {
    const bool expected = bm.empty() || ((bm[i / 8] >> (i % 8)) & 1);
    if (((validity[i / 8] >> (i % 8)) & 1) != expected) std::abort();
  }
  return 0;
}
