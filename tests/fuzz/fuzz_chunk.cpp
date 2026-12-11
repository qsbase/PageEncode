// Pages of one column chunk sharing a chunk dictionary (append mode), on arbitrary values, under its default limit or a
// small one: every page encodes, except a Dictionary or DictionarySorted request past the limit, which throws and
// leaves the dictionary as it was; a non-dictionary page leaves it as it was, a dictionary page appends its new
// entries to its tail; each page decodes back bit for bit against the chunk's final dictionary; the entries are
// distinct, within the limit, and sorted() is whether they ascend. Models are optional (PAGEENCODE_FUZZ_MODELS,
// colon-separated, as for fuzz_encode): a page whose encoding byte is 6 or 7 lets a model of the chunk's type pick,
// when one is loaded.
//   u8 type (% 3), u8 pages (% 8 + 1), u8 limit (below 128: the default; else (limit - 128) entries), then per page:
//   u8 encoding (% 8), u8 flags (bit 0: nulls), u16 values, and the values (with nulls, a null follows every value
//   whose low byte is 0 mod 8, as in fuzz_encode)
#include "input.hpp"
#include <cstdio>
#include <cstdlib>
#include <set>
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
// the order sorted() means: integers signed, doubles by IEEE total order
static uint64_t key_of(const uint8_t* p, PhysicalType t) {
  if (t == PhysicalType::Int32) { uint32_t u; std::memcpy(&u, p, 4); return uint64_t(u ^ 0x80000000u); }
  uint64_t u; std::memcpy(&u, p, 8);
  if (t == PhysicalType::Int64) return u ^ (uint64_t(1) << 63);
  return (u >> 63) ? ~u : u | (uint64_t(1) << 63);
}
struct Stored { Encoding encoding; size_t n_rows, n_nulls; std::vector<uint8_t> raw, bitmap, values, levels; };
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fuzz::In in{data, size};
  const PhysicalType t = PhysicalType(in.take(1) % 3); const size_t w = value_width(t);
  const int pages = int(in.take(1) % 8) + 1;
  const unsigned lb = unsigned(in.take(1));
  const size_t limit = lb < 128 ? ChunkDictionary::max_bytes : (lb - 128) * w;
  static Encoder e;   // reused across inputs, as a worker's encoder is across chunks
  e.set_alp_enabled(true);
  ChunkDictionary d(t, limit);
  std::vector<Stored> st;
  for (int k = 0; k < pages && in.n; k++) {
    const unsigned encoding_byte = unsigned(in.take(1)), flags = unsigned(in.take(1));
    const unsigned pick = encoding_byte % 8;
    const bool nulls = flags & 1;
    size_t n = size_t(in.take(2)); if (n * w > in.n) n = in.n / w;
    Stored s; s.raw = in.bytes(n * w);
    Page p; p.type = t; p.values = s.raw.data(); p.nullable = true;
    if (nulls) {
      std::vector<int> valid;
      for (size_t i = 0; i < n; i++) { valid.push_back(1); if (s.raw[i * w] % 8 == 0) valid.push_back(0); }
      p.n_rows = valid.size(); s.bitmap.assign((p.n_rows + 7) / 8, 0);
      for (size_t i = 0; i < p.n_rows; i++) if (valid[i]) s.bitmap[i / 8] |= uint8_t(1u << (i % 8)); else p.n_nulls++;
      p.validity = s.bitmap.data();
    } else p.n_rows = n;
    const Model* m = nullptr;
    if (pick >= 6) m = fuzz::model_for(models, t, (encoding_byte >> 3) | ((flags >> 1) << 5));
    Encoding fixed = Encoding(pick % 6);
    if (!applies(fixed, t)) fixed = Encoding::Plain;
    const std::vector<uint8_t> before(d.values().data, d.values().data + d.values().size);
    EncodedPage r;
    try {
      r = m ? e.encode(p, *m, d) : e.encode(p, fixed, d);
    } catch (const Error&) {   // only a dictionary request past the limit, which changes nothing
      if (m || (fixed != Encoding::Dictionary && fixed != Encoding::DictionarySorted) || limit == ChunkDictionary::max_bytes) std::abort();
      if (d.values().size != before.size() || (!before.empty() && std::memcmp(d.values().data, before.data(), before.size()))) std::abort();
      continue;
    }
    const ByteView now = d.values();
    const bool dict = r.encoding == Encoding::Dictionary || r.encoding == Encoding::DictionarySorted;
    if (now.size != before.size() + (dict ? r.dictionary.size : 0) || (!dict && r.dictionary.size)) std::abort();
    if (!before.empty() && std::memcmp(now.data, before.data(), before.size())) std::abort();
    if (r.dictionary.size && std::memcmp(now.data + before.size(), r.dictionary.data, r.dictionary.size)) std::abort();
    s.encoding = r.encoding; s.n_rows = r.n_rows; s.n_nulls = r.n_nulls;
    s.values.assign(r.values.data, r.values.data + r.values.size);
    s.levels.assign(r.levels.data, r.levels.data + r.levels.size);
    st.push_back(std::move(s));
  }
  const ByteView v = d.values();
  if (v.size % w || v.size / w != d.size() || v.size > limit) std::abort();
  std::set<uint64_t> seen; bool ascending = true;
  for (size_t j = 0; j < d.size(); j++) {
    const uint64_t key = key_of(v.data + j * w, t);
    if (!seen.insert(key).second) std::abort();
    if (j && key <= key_of(v.data + (j - 1) * w, t)) ascending = false;
  }
  if (d.sorted() != ascending) std::abort();
  for (const Stored& s : st) {
    EncodedPage r; r.type = t; r.encoding = s.encoding; r.n_rows = s.n_rows; r.n_nulls = s.n_nulls;
    r.values = {s.values.data(), s.values.size()}; r.levels = {s.levels.data(), s.levels.size()};
    if (s.encoding == Encoding::Dictionary || s.encoding == Encoding::DictionarySorted) r.dictionary = v;
    auto out = fuzz::exact(s.raw.size()), validity = fuzz::exact(Decoder::validity_bytes(s.n_rows));
    Decoder().decode(r, out.data(), validity.data());
    if (out != s.raw) std::abort();
    if (!s.bitmap.empty()) for (size_t i = 0; i < s.n_rows; i++) if ((validity[i / 8] ^ s.bitmap[i / 8]) >> (i % 8) & 1) std::abort();
  }
  return 0;
}
