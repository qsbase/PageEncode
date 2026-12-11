// R vectors (RPage, Decoder::decode with an RType) against independent oracles:
//   encode: a scalar pack gives the equivalent Page, whose encoding must
//           be byte-identical to the RPage's (every encoding, every model given, with and without a chunk dictionary)
//   decode: Decoder::decode into packed values and validity, then a scalar scatter with R's NA, must equal the R decode
// Sizes 0, 1, 7, 63, 64, 65, 100, 1000, 4096 + 13 and 2^17; NA none, first, last, all, sparse, dense, runs, 64-row
// blocks. The Real NA test against the oracle on special and random bit patterns. Errors: an NA in a required column,
// a stored value that is R's NA, a type mismatch, overlapping sections; the objects are reused after each.
//   rvector [MODEL_FILE ...]
#include "gen.hpp"
#include <cstdio>
#include <cstdlib>

using namespace pageencode;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

// Scalar reference for R's NA bit pattern.
static bool r_na_bits(uint64_t bits) {
    return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL && (bits & 0x000fffffffffffffULL) != 0 &&
           uint32_t(bits) == 1954u;
}
static const uint64_t NA_REAL = 0x7ff00000000007a2ULL;
static const char* rname(RType t) { return t == RType::Integer ? "Integer" : t == RType::Real ? "Real" : "Integer64"; }
static size_t width(RType t) { return t == RType::Integer ? 4 : 8; }
static bool oracle_na(RType t, const uint8_t* p) {
  if (t == RType::Integer) { int32_t v; std::memcpy(&v, p, 4); return v == INT32_MIN; }
  uint64_t b; std::memcpy(&b, p, 8);
  return t == RType::Integer64 ? b == 0x8000000000000000ULL : r_na_bits(b);
}
static void put_na(RType t, uint8_t* p) {
  if (t == RType::Integer) { const int32_t v = INT32_MIN; std::memcpy(p, &v, 4); }
  else { const uint64_t v = t == RType::Integer64 ? 0x8000000000000000ULL : NA_REAL; std::memcpy(p, &v, 8); }
}

// An R vector: rows values (native), NA where na(i).
struct RVec { RType type; std::vector<uint8_t> v; size_t rows; };
static RVec make(RType t, int dist, size_t rows, int pattern, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const size_t w = width(t);
  const PhysicalType pt = physical_type(t);
  const std::vector<uint8_t> le = gen::values(pt, dist, rows, rng);   // little-endian bytes
  RVec r{t, std::vector<uint8_t>(rows * w + 16), rows};
  for (size_t i = 0; i < rows; i++) {
    if (w == 4) { const uint32_t x = detail::load_le<uint32_t>(le.data() + 4 * i); std::memcpy(r.v.data() + 4 * i, &x, 4); }
    else { const uint64_t x = detail::load_le<uint64_t>(le.data() + 8 * i); std::memcpy(r.v.data() + 8 * i, &x, 8); }
    bool na = false;
    switch (pattern) {
      case 0: break;                                    // none
      case 1: na = i == 0; break;                       // first
      case 2: na = i + 1 == rows; break;                // last
      case 3: na = true; break;                         // all
      case 4: na = rng() % 100 == 0; break;             // sparse
      case 5: na = rng() % 2 == 0; break;               // dense
      case 6: na = (i / 100) % 3 == 1; break;           // runs of 100
      default: na = (i / 64) % 2 == 1 || i % 64 == 63;  // whole 64-row blocks, and a row at each block's end
    }
    if (na) put_na(t, r.v.data() + i * w);
  }
  if (t == RType::Real && pattern == 4 && rows > 8) {   // NA variants R reads as NA, and NaNs R reads as values
    const uint64_t na_like[] = {0xfff00000000007a2ULL, 0x7ff80000000007a2ULL, 0x7ff12345000007a2ULL};
    const uint64_t values[] = {0x7ff8000000000000ULL, 0x7ff00000000007a3ULL, 0x3ff00000000007a2ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL};
    for (size_t k = 0; k < 3; k++) std::memcpy(r.v.data() + 8 * (k * rows / 9), &na_like[k], 8);
    for (size_t k = 0; k < 5; k++) std::memcpy(r.v.data() + 8 * ((k + 3) * rows / 9 + 1), &values[k], 8);
  }
  return r;
}

// The oracle Page: the validity and the packed non-NA values, by a scalar loop.
struct OPage { std::vector<uint8_t> bm, packed; size_t nulls = 0; Page page; };
static OPage oracle_page(const RVec& r, bool nullable) {
  OPage o; const size_t w = width(r.type);
  o.bm.assign(Decoder::validity_bytes(r.rows), 0);
  for (size_t i = 0; i < r.rows; i++) {
    if (oracle_na(r.type, r.v.data() + i * w)) { o.nulls++; continue; }
    o.bm[i / 8] = uint8_t(o.bm[i / 8] | (1u << (i % 8)));
    o.packed.insert(o.packed.end(), r.v.data() + i * w, r.v.data() + (i + 1) * w);
  }
  o.packed.resize(o.packed.size() + 8);
  o.page.type = physical_type(r.type); o.page.n_rows = r.rows; o.page.n_nulls = o.nulls; o.page.nullable = nullable;
  o.page.values = o.packed.data(); o.page.validity = o.nulls ? o.bm.data() : nullptr;
  return o;
}
static RPage rpage(const RVec& r, bool nullable) { RPage p; p.type = r.type; p.values = r.v.data(); p.n_rows = r.rows; p.nullable = nullable; return p; }

static bool same(ByteView a, ByteView b) { return a.size == b.size && (a.size == 0 || std::memcmp(a.data, b.data, a.size) == 0); }
static bool same_page(const EncodedPage& a, const EncodedPage& b) {
  return a.type == b.type && a.encoding == b.encoding && a.n_rows == b.n_rows && a.n_nulls == b.n_nulls && same(a.values, b.values) &&
         same(a.dictionary, b.dictionary) && same(a.levels, b.levels);
}
struct Copy { std::vector<uint8_t> v, d, l; EncodedPage e; };
static Copy keep(const EncodedPage& e) {
  Copy c{std::vector<uint8_t>(e.values.data, e.values.data + e.values.size), std::vector<uint8_t>(e.dictionary.data, e.dictionary.data + e.dictionary.size),
         std::vector<uint8_t>(e.levels.data, e.levels.data + e.levels.size), e};
  c.e.values = {c.v.data(), c.v.size()}; c.e.dictionary = {c.d.data(), c.d.size()}; c.e.levels = {c.l.data(), c.l.size()};
  return c;
}

// R decode of e against the oracle: the packed decode, then a scalar scatter with R's NA; out misaligned when asked.
static long decodes = 0;
static void check_decode(const RVec& r, const EncodedPage& e, bool misaligned, const char* what) {
  const size_t w = width(r.type), n = r.rows, present = n - e.n_nulls;
  std::vector<uint8_t> packed(present * w + 8), validity(Decoder::validity_bytes(n));
  Decoder d;
  d.decode(e, packed.data(), e.levels.size ? validity.data() : nullptr);
  std::vector<uint8_t> want(n * w);
  size_t k = 0;
  for (size_t i = 0; i < n; i++) {
    const bool is = e.levels.size ? (validity[i / 8] >> (i % 8) & 1) : true;
    if (is) std::memcpy(want.data() + i * w, packed.data() + (k++) * w, w); else put_na(r.type, want.data() + i * w);
  }
  std::vector<uint8_t> out(n * w + 9, 0xEE);
  uint8_t* o = out.data() + (misaligned ? 1 : 0);
  try {
    Decoder().decode(e, r.type, o);
    CHECK(n == 0 || std::memcmp(o, want.data(), n * w) == 0, "%s: R decode differs", what);
    CHECK(out[misaligned ? 0 : n * w] == 0xEE, "%s: R decode wrote outside out", what);
    // every R NA row of the input comes back as R's NA, every other row with its bits
    for (size_t i = 0; i < n; i++) {
      const bool na_in = oracle_na(r.type, r.v.data() + i * w);
      if (na_in) CHECK(oracle_na(r.type, o + i * w), "%s: row %zu: NA lost", what, i);
      else CHECK(std::memcmp(o + i * w, r.v.data() + i * w, w) == 0, "%s: row %zu differs", what, i);
    }
    decodes++;
  } catch (const Error& ex) { CHECK(false, "%s: R decode threw: %s", what, ex.what()); }
}

template <class F> static bool throws(F f) { try { f(); } catch (const Error&) { return true; } return false; }

template <class PageType>
static void check_choice(const PageType& page, PhysicalType type, const Model& model) {
  Encoder routed, direct;
  ChunkDictionary actual_dict(type), expected_dict(type);
  if (model.type() != type) {
    CHECK(throws([&] { routed.encode(page, model, Encoding::Plain); }), "fixed choice accepted a mismatched model");
    CHECK(throws([&] { routed.encode(page, model, Encoding::Dictionary, actual_dict); }), "chunk accepted a mismatched model");
    CHECK(actual_dict.size() == 0, "rejected call changed the dictionary");
    return;
  }
  if (type == PhysicalType::Double) {
    CHECK(throws([&] { routed.encode(page, model, Encoding::Alp, actual_dict); }), "chunk accepted ALP without opt-in");
    CHECK(actual_dict.size() == 0, "rejected ALP request changed the dictionary");
  }
  for (Encoding choice : {Encoding::Plain, Encoding::Dictionary, Encoding::Model}) {
    const auto expected = choice == Encoding::Model ? direct.encode(page, model) : direct.encode(page, choice);
    CHECK(same_page(routed.encode(page, model, choice), expected), "routed page differs from direct encode");
    const auto expected_chunk = choice == Encoding::Model ? direct.encode(page, model, expected_dict)
                                                          : direct.encode(page, choice, expected_dict);
    CHECK(expected_chunk.encoding != Encoding::Alp, "default chunk encoder selected ALP");
    CHECK(same_page(routed.encode(page, model, choice, actual_dict), expected_chunk), "routed chunk page differs");
    CHECK(same(actual_dict.values(), expected_dict.values()), "routed chunk dictionary differs");
  }
}

int main(int argc, char** argv) {
  std::vector<Model> models;
  for (int a = 1; a < argc; a++) models.push_back(Model::load_file(argv[a]));
  long encodes = 0, picks = 0;

  // the Real NA test: count_na<2> and real_na against the oracle
  {
    std::mt19937_64 rng(11);
    std::vector<uint64_t> bits;
    const uint64_t special[] = {NA_REAL, 0xfff00000000007a2ULL, 0x7ff80000000007a2ULL, 0x7ff12345000007a2ULL, 0x7ff00000000007a3ULL,
                                0x3ff00000000007a2ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000000ULL, 0x7fffffffffffffffULL,
                                0x000007a2ULL, 0x7ff00001000007a2ULL, 0x7fe00000000007a2ULL, 0x8000000000000000ULL, 0};
    for (uint64_t s : special) bits.push_back(s);
    for (int i = 0; i < 200000; i++) {
      uint64_t b = rng();
      if (i % 4 == 0) b = (b & 0x800fffff00000000ULL) | 0x7ff00000000007a2ULL;   // NaN exponent, low word 1954
      if (i % 4 == 1) b = (b & ~0xffffffffULL) | 1954u;                            // low word 1954, any exponent
      if (i % 4 == 2) b |= 0x7ff0000000000000ULL;                                  // NaN or infinity
      bits.push_back(b);
    }
    size_t want = 0;
    for (size_t i = 0; i < bits.size(); i++) {
      want += r_na_bits(bits[i]);
      CHECK(detail::rvec::real_na(bits[i]) == r_na_bits(bits[i]), "real_na(%016llx)", (unsigned long long)bits[i]);
    }
    for (size_t off : {size_t(0), size_t(1), size_t(3)})   // and the vector count at every lane offset
      CHECK(detail::rvec::count_na<2>(bits.data() + off, bits.size() - off) == want - (off ? [&] { size_t c = 0; for (size_t i = 0; i < off; i++) c += r_na_bits(bits[i]); return c; }() : 0),
            "count_na<2> at offset %zu", off);
  }

  const size_t sizes[] = {0, 1, 7, 63, 64, 65, 100, 1000, 4096 + 13, size_t(1) << 17, max_rows + 13};   // the last past the models' limit
  int seed = 0;
  for (RType t : {RType::Integer, RType::Real, RType::Integer64}) {
    const PhysicalType pt = physical_type(t);
    Encoder enc_r, enc_p;   // reused across every page (and after the error cases below)
    enc_r.set_alp_enabled(true);
    enc_p.set_alp_enabled(true);
    const RVec sample = make(t, 1, 1000, 4, 900);
    const OPage packed = oracle_page(sample, true);
    for (const Model& model : models) {
      check_choice(packed.page, pt, model);
      check_choice(rpage(sample, true), pt, model);
    }
    for (size_t rows : sizes) for (int pattern = 0; pattern < 8; pattern++) for (int dist = 0; dist < gen::NDIST; dist++) {
      if (rows == (size_t(1) << 17) && dist % 3) continue;   // the large size on a third of the distributions
      if (rows > (size_t(1) << 17) && dist != 4) continue;    // past max_rows: one distribution, every NA pattern
      if (rows == 0 && pattern) continue;
      const RVec r = make(t, dist, rows, pattern, uint64_t(++seed));
      for (bool nullable : {true, false}) {
        const OPage o = oracle_page(r, nullable);
        if (!nullable && o.nulls) {
          CHECK(throws([&] { enc_r.encode(rpage(r, false), Encoding::Plain); }), "%s: an NA in a required column must throw", rname(t));
          continue;
        }
        char what[160];
        for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
          if (!applies(Encoding(ei), pt)) continue;
          std::snprintf(what, sizeof what, "%s rows %zu pattern %d dist %d nullable %d enc %d", rname(t), rows, pattern, dist, int(nullable), ei);
          const Copy a = keep(enc_r.encode(rpage(r, nullable), Encoding(ei)));
          const EncodedPage b = enc_p.encode(o.page, Encoding(ei));
          CHECK(same_page(a.e, b), "%s: RPage bytes differ from the Page's", what);
          encodes++;
          check_decode(r, a.e, (encodes & 1) != 0, what);
          // a chunk dictionary: the same calls, the same bytes
          if (ei == int(Encoding::Dictionary) && rows <= 1000) {
            ChunkDictionary dr(pt), dp(pt);
            const Copy ca = keep(enc_r.encode(rpage(r, nullable), Encoding(ei), dr));
            const EncodedPage cb = enc_p.encode(o.page, Encoding(ei), dp);
            CHECK(same_page(ca.e, cb), "%s: chunk: RPage bytes differ", what);
          }
        }
        for (const Model& m : models) {
          if (m.type() != pt || rows > 4096 + 13) continue;
          std::snprintf(what, sizeof what, "%s rows %zu pattern %d dist %d nullable %d model", rname(t), rows, pattern, dist, int(nullable));
          const Copy a = keep(enc_r.encode(rpage(r, nullable), m));
          const EncodedPage b = enc_p.encode(o.page, m);
          CHECK(same_page(a.e, b), "%s: RPage bytes differ from the Page's", what);
          check_decode(r, a.e, false, what);
          picks++;
        }
      }
    }

    // a stored value that is R's NA (through the Page API, which takes any value): every encoding, the R decode throws
    for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
      if (!applies(Encoding(ei), pt)) continue;
      const RVec base = make(t, 1, 300, 0, 777);
      std::vector<uint8_t> vals = base.v; put_na(t, vals.data() + 5 * width(t));
      Page p; p.type = pt; p.values = vals.data(); p.n_rows = 300;
      const Copy c = keep(enc_p.encode(p, Encoding(ei)));
      std::vector<uint8_t> out(300 * width(t));
      Decoder d;
      CHECK(throws([&] { d.decode(c.e, t, out.data()); }), "%s enc %d: a stored NA must throw", rname(t), ei);
      // with nulls too: the same value among the present ones
      std::vector<uint8_t> bm(Decoder::validity_bytes(301), 0xFF); bm[0] = 0xFE; bm[301 / 8] &= uint8_t((1u << (301 % 8)) - 1);
      std::memset(bm.data() + 301 / 8 + 1, 0, bm.size() - 301 / 8 - 1);
      Page q = p; q.n_rows = 301; q.n_nulls = 1; q.validity = bm.data();
      const Copy c2 = keep(enc_p.encode(q, Encoding(ei)));
      std::vector<uint8_t> out2(301 * width(t));
      CHECK(throws([&] { d.decode(c2.e, t, out2.data()); }), "%s enc %d (nulls): a stored NA must throw", rname(t), ei);
      // the decoder is reusable after the throws
      const RVec ok = make(t, 1, 300, 4, 778);
      check_decode(ok, keep(enc_r.encode(rpage(ok, true), Encoding(ei))).e, false, "after a throw");
    }
    // a type mismatch, and an RType out of range
    {
      const RVec r = make(t, 1, 100, 4, 900);
      const Copy c = keep(enc_r.encode(rpage(r, true), Encoding::Plain));
      std::vector<uint8_t> out(100 * 8);
      const RType other = t == RType::Integer ? RType::Real : RType::Integer;
      CHECK(throws([&] { Decoder().decode(c.e, other, out.data()); }), "%s: a type mismatch must throw", rname(t));
      CHECK(throws([&] { Decoder().decode(c.e, RType(7), out.data()); }), "%s: a bad RType must throw", rname(t));
      RPage bad = rpage(r, true); bad.type = RType(9);
      CHECK(throws([&] { enc_r.encode(bad, Encoding::Plain); }), "%s: a bad RType must throw", rname(t));
      bad = rpage(r, true); bad.n_rows = max_page_rows;
      CHECK(throws([&] { enc_r.encode(bad, Encoding::Plain); }), "%s: too many rows must throw", rname(t));
      bad = rpage(r, true); bad.n_rows = max_rows;   // a model's limit, checked before the values are read
      for (const Model& m : models) if (m.type() == physical_type(t)) { CHECK(throws([&] { enc_r.encode(bad, m); }), "%s: too many rows for a model must throw", rname(t)); break; }
      bad = rpage(r, true); bad.values = nullptr;
      CHECK(throws([&] { enc_r.encode(bad, Encoding::Plain); }), "%s: no values must throw", rname(t));
      if (!models.empty()) {
        for (const Model& m : models) if (m.type() != physical_type(t)) { CHECK(throws([&] { enc_r.encode(rpage(r, true), m); }), "%s: a model of another type must throw", rname(t)); break; }
      }
      ChunkDictionary wrong(t == RType::Integer ? PhysicalType::Int64 : PhysicalType::Int32);
      CHECK(throws([&] { enc_r.encode(rpage(r, true), Encoding::Dictionary, wrong); }), "%s: a dictionary of another type must throw", rname(t));
    }
    // PLAIN in place: the values decompressed straight into the vector (with and without levels), only checked
    {
      for (bool nullable : {true, false}) {
        const RVec r = make(t, 2, 1000, 0, 901);
        const Copy c = keep(enc_r.encode(rpage(r, nullable), Encoding::Plain));
        std::vector<uint8_t> vec(c.v);   // the "R vector", holding the page's PLAIN bytes
        EncodedPage e = c.e; e.values = {vec.data(), vec.size()};
        try {
          Decoder().decode(e, t, vec.data());
          CHECK(std::memcmp(vec.data(), r.v.data(), 1000 * width(t)) == 0, "%s: in place: values changed", rname(t));
        } catch (const Error& ex) { CHECK(false, "%s: in place threw: %s", rname(t), ex.what()); }
        // a stored NA in place throws
        put_na(t, vec.data() + 7 * width(t));
        CHECK(throws([&] { Decoder().decode(e, t, vec.data()); }), "%s: in place: a stored NA must throw", rname(t));
        // partly overlapping: refused
        std::vector<uint8_t> big(vec.size() + 16);
        std::memcpy(big.data() + 8, c.v.data(), c.v.size());
        EncodedPage f = c.e; f.values = {big.data() + 8, c.v.size()};
        CHECK(throws([&] { Decoder().decode(f, t, big.data()); }), "%s: an overlapping section must throw", rname(t));
      }
      // null section pointers with sizes: refused before anything is read, in place too
      {
        const RVec r0 = make(t, 2, 1000, 0, 903);
        const Copy c0 = keep(enc_r.encode(rpage(r0, true), Encoding::Plain));
        std::vector<uint8_t> vec(c0.v);
        EncodedPage e = c0.e; e.values = {vec.data(), vec.size()}; e.levels = {nullptr, 3};
        CHECK(throws([&] { Decoder().decode(e, t, vec.data()); }), "%s: in place with a null levels section must throw", rname(t));
        e.levels = c0.e.levels; e.dictionary = {nullptr, 2};
        CHECK(throws([&] { Decoder().decode(e, t, vec.data()); }), "%s: in place with a null dictionary section must throw", rname(t));
      }
      // a page with nulls never decodes in place
      const RVec r = make(t, 2, 1000, 4, 902);
      const Copy c = keep(enc_r.encode(rpage(r, true), Encoding::Plain));
      std::vector<uint8_t> vec(1000 * width(t));
      std::memcpy(vec.data(), c.v.data(), c.v.size());
      EncodedPage e = c.e; e.values = {vec.data(), c.v.size()};
      CHECK(throws([&] { Decoder().decode(e, t, vec.data()); }), "%s: in place with nulls must throw", rname(t));
    }
  }
  // The pages of a column chunk go through one ChunkDictionary (model picks when models are given, else
  // Dictionary and DictionarySorted in turn), each decoded through the R decode against the chunk's final dictionary;
  // the same bytes as the Page API with its own ChunkDictionary.
  long chunk_pages = 0;
  for (RType t : {RType::Integer, RType::Real, RType::Integer64}) {
    const PhysicalType pt = physical_type(t);
    std::vector<const Model*> ms;
    for (const Model& m : models) if (m.type() == pt) ms.push_back(&m);
    for (int chunk = 0; chunk < 12; chunk++) {
      Encoder er, ep; ChunkDictionary dr(pt), dp(pt);
      std::vector<RVec> rows; std::vector<Copy> pages;
      const int npages = 2 + chunk % 4;
      for (int q = 0; q < npages; q++) {
        rows.push_back(make(t, q % 2 ? 4 : 1, q % 3 ? 1000 : 3000, (chunk + q) % 8, uint64_t(5000 + 100 * chunk + q)));
        const RVec& r = rows.back(); const OPage o = oracle_page(r, true);
        char what[120]; std::snprintf(what, sizeof what, "%s chunk %d page %d", rname(t), chunk, q);
        EncodedPage a, b;
        if (!ms.empty() && (chunk + q) % 3) {
          const Model& m = *ms[size_t(chunk + q) % ms.size()];
          a = er.encode(rpage(r, true), m, dr); pages.push_back(keep(a));
          b = ep.encode(o.page, m, dp);
        } else {
          const Encoding e = (chunk + q) % 2 ? Encoding::DictionarySorted : Encoding::Dictionary;
          a = er.encode(rpage(r, true), e, dr); pages.push_back(keep(a));
          b = ep.encode(o.page, e, dp);
        }
        CHECK(same_page(pages.back().e, b), "%s: chunk bytes differ from the Page API's", what);
      }
      const ByteView dv = dr.values();
      const std::vector<uint8_t> dict(dv.data, dv.data + dv.size);
      for (int q = 0; q < npages; q++) {
        EncodedPage e = pages[size_t(q)].e;
        if (e.encoding == Encoding::Dictionary || e.encoding == Encoding::DictionarySorted) e.dictionary = {dict.data(), dict.size()};
        const RVec& r = rows[size_t(q)]; const size_t w = width(t);
        std::vector<uint8_t> out(r.rows * w);
        try {
          Decoder().decode(e, t, out.data());
          for (size_t i = 0; i < r.rows; i++) {
            if (oracle_na(t, r.v.data() + i * w)) CHECK(oracle_na(t, out.data() + i * w), "%s chunk %d page %d row %zu: NA lost", rname(t), chunk, q, i);
            else CHECK(std::memcmp(out.data() + i * w, r.v.data() + i * w, w) == 0, "%s chunk %d page %d row %zu differs", rname(t), chunk, q, i);
          }
        } catch (const Error& ex) { CHECK(false, "%s chunk %d page %d: R decode threw: %s", rname(t), chunk, q, ex.what()); }
        chunk_pages++;
      }
    }
  }
  std::printf("R vectors: %ld encodings byte-identical to the Page API, %ld model picks, %ld R decodes against the oracle, "
              "%ld chunk pages%s\n", encodes, picks, decodes, chunk_pages, models.empty() ? " (no models given)" : "");
  if (failures) return 1;
  std::printf("ok\n");
  return 0;
}
