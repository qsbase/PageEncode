// Round trips: every type x applicable encoding x distribution x size x null pattern x alignment, encoded and decoded
// back bit for bit (values and validity); then the same through every model file given on the command line.
// Also the encoder's argument checks.        roundtrip [MODEL_FILE ...]
#include "gen.hpp"
#include <cstdio>
#include <cstdlib>

using namespace pageencode;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

static const char* type_name(PhysicalType t) { return t == PhysicalType::Int32 ? "int32" : t == PhysicalType::Int64 ? "int64" : "double"; }

// Decode e and compare with p; misaligned: decode into a buffer one byte off.
static void check_roundtrip(const gen::TestPage& p, const EncodedPage& e, bool misaligned, const char* what) {
  Decoder dec;
  const size_t n = p.n_rows - p.n_nulls, bytes = n * value_width(p.type);
  std::vector<uint8_t> out(bytes + 9, 0xAB), validity(Decoder::validity_bytes(p.n_rows), 0xCD);
  uint8_t* o = out.data() + (misaligned ? 1 : 0);
  try {
    dec.decode(e, o, p.nullable ? validity.data() : nullptr);
  } catch (const Error& ex) {
    CHECK(false, "%s: decode threw: %s", what, ex.what());
    return;
  }
  CHECK(bytes == 0 || std::memcmp(o, p.values(), bytes) == 0, "%s: values differ", what);
  if (p.nullable) {
    for (size_t i = 0; i < p.n_rows; i++) {
      const bool want = p.validity.empty() || (p.validity[i / 8] >> (i % 8) & 1), got = validity[i / 8] >> (i % 8) & 1;
      if (want != got) { CHECK(false, "%s: validity differs at row %zu", what, i); break; }
    }
  }
  CHECK(e.n_rows == p.n_rows && e.n_nulls == p.n_nulls, "%s: counts", what);
  CHECK(p.nullable == (e.levels.size > 0) || p.n_rows == 0, "%s: levels present iff nullable", what);
}

template <class F>
static void each_page(F&& f) {
  const PhysicalType types[] = {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double};
  const size_t sizes[] = {0, 1, 2, 7, 31, 32, 33, 1000, 1025, 4097, size_t(1) << 17};
  uint64_t seed = 1;
  for (PhysicalType t : types)
    for (int d = 0; d < gen::NDIST; d++)
      for (size_t n : sizes)
        for (int nulls = 0; nulls < 5; nulls++) {
          if (n == (size_t(1) << 17) && (nulls == 2 || nulls == 4)) continue;
          const bool mis = (seed % 3) == 0;
          f(gen::page(t, d, n, nulls, mis, seed++), d, nulls, mis);
        }
}

int main(int argc, char** argv) {
  // fixed encodings
  Encoder enc;
  size_t pages = 0;
  each_page([&](const gen::TestPage& p, int d, int nulls, bool mis) {
    for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
      const Encoding e = Encoding(ei);
      char what[160];
      std::snprintf(what, sizeof what, "%s %s n=%zu nulls=%d enc=%d%s", type_name(p.type), gen::dist_name(d), p.n_rows, nulls, ei, mis ? " misaligned" : "");
      if (!applies(e, p.type)) {
        bool threw = false;
        try { enc.encode(p.page(), e); } catch (const Error&) { threw = true; }
        CHECK(threw, "%s: no error for an encoding that does not apply", what);
        continue;
      }
      check_roundtrip(p, enc.encode(p.page(), e), !mis, what);
      pages++;
    }
  });
  std::printf("fixed encodings: %zu round trips\n", pages);

  // models
  for (int a = 1; a < argc; a++) {
    const Model m = Model::load_file(argv[a]);
    size_t k = 0, picks[6] = {};
    each_page([&](const gen::TestPage& p, int d, int nulls, bool mis) {
      if (p.type != m.type()) {
        bool threw = false;
        try { enc.encode(p.page(), m); } catch (const Error&) { threw = true; }
        CHECK(threw, "%s: no error for a model of another type", argv[a]);
        return;
      }
      char what[200];
      std::snprintf(what, sizeof what, "%s: %s %s n=%zu nulls=%d", argv[a], type_name(p.type), gen::dist_name(d), p.n_rows, nulls);
      const EncodedPage e = enc.encode(p.page(), m);
      picks[int(e.encoding)]++;
      check_roundtrip(p, e, mis, what);
      k++;
    });
    std::printf("%s: %zu round trips; picks P/BSS/DBP/D/DS/ALP %zu %zu %zu %zu %zu %zu\n", argv[a], k, picks[0], picks[1], picks[2], picks[3], picks[4], picks[5]);
  }

  // argument checks
  auto throws = [&](Page p, const char* what) {
    bool threw = false;
    try { enc.encode(p, Encoding::Plain); } catch (const Error&) { threw = true; }
    CHECK(threw, "no error: %s", what);
  };
  const gen::TestPage tp = gen::page(PhysicalType::Int64, 1, 100, 1, false, 99);
  Page p = tp.page(); p.n_nulls++; throws(p, "n_nulls does not match the bitmap");
  p = tp.page(); p.validity = nullptr; throws(p, "nulls without a bitmap");
  p = tp.page(); p.nullable = false; throws(p, "nulls in a required column");
  p = tp.page(); p.n_rows = max_rows; throws(p, "too many rows");
  p = tp.page(); p.values = nullptr; throws(p, "no values");
  p = tp.page(); p.type = PhysicalType(7); throws(p, "bad type");
  p = tp.page(); p.logical = LogicalType(9); throws(p, "bad logical type");

  if (failures) { std::printf("%d failures\n", failures); return 1; }
  std::printf("ok\n");
  return 0;
}
