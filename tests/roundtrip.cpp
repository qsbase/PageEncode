// Round trips: every type x applicable encoding x distribution x size x null pattern x alignment, encoded and decoded
// back bit for bit (values and validity); then the same through every model file given on the command line, and the
// largest pages for the models (max_rows - 1 rows) with every encoding and model, alone and through a chunk dictionary;
// pages past that (to 2^21 + 4093 rows) with every fixed encoding, their greedy levels, and the models refusing them.
// Also the encoder's argument checks.        roundtrip [MODEL_FILE ...]
#include "gen.hpp"
#include "synthetic_model.hpp"
#include "arrow_delta_fixture.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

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

static void check_arrow_delta_layout() {
  EncodedPage page;
  page.type = PhysicalType::Int64;
  page.encoding = Encoding::DeltaBinaryPacked;
  page.n_rows = 75;
  auto check = [&](ByteView values) {
    page.values = values;
    int64_t out[75];
    Decoder().decode(page, out, nullptr);
    for (int i = 0; i < 75; ++i)
      CHECK(out[i] == i / 2, "INT64 delta layout: wrong value at row %d", i);
  };
  check({arrow_delta_int64, sizeof arrow_delta_int64});

  // The same two used miniblocks also fit a block of 128 with no unused width bytes.
  std::vector<uint8_t> two(arrow_delta_int64, arrow_delta_int64 + sizeof arrow_delta_int64);
  two[1] = 1;
  two[2] = 2;
  two.erase(two.begin() + 8, two.begin() + 10);
  check({two.data(), two.size()});
}

static void check_encoding_heuristic(Encoder& enc) {
  static_assert(parquet_encoding_id(Encoding::Model) == -1);
  static_assert(suggest_encoding(PhysicalType::Int64, 22, 32) == Encoding::Model);

  for (PhysicalType t : {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double}) {
    const bool dbl = t == PhysicalType::Double;
    const Encoding small = dbl ? Encoding::ByteStreamSplit : Encoding::DeltaBinaryPacked;
    const Encoding large = dbl ? Encoding::Plain : Encoding::ByteStreamSplit;
    CHECK(!applies(Encoding::Model, t), "%s: Model is a routing result", type_name(t));
    for (int level = 1; level <= 22; ++level) {
      // Independently evaluate the fit behind the heuristic table.
      const double log_rows = level <= 2 ? 123.0 / 8
                            : level <= 6 ? (123.0 - 11 * (level - 2)) / 8
                                         : 79.0 / 8 - 39.0 * (level - 6) / 128;
      const double exponent = log_rows - (dbl ? 5 : 0);
      const int whole = int(exponent);
      const size_t cutoff = exponent == whole ? size_t(1) << whole : size_t(std::ceil(std::exp2(exponent)));
      CHECK(suggest_encoding(t, level, cutoff - 1) == small && suggest_encoding(t, level, cutoff) == Encoding::Model,
            "%s CL%d: model cutoff %zu", type_name(t), level, cutoff);
    }
    const size_t cl1 = dbl ? 1328 : 42495, cl3 = dbl ? 512 : 16384, cl22 = dbl ? 1 : 32;
    for (auto boundary : {std::pair{std::numeric_limits<int>::min(), cl1}, std::pair{0, cl3},
                          std::pair{std::numeric_limits<int>::max(), cl22}}) {
      const auto [level, cutoff] = boundary;
      CHECK(suggest_encoding(t, level, cutoff - 1) == small && suggest_encoding(t, level, cutoff) == Encoding::Model,
            "%s CL%d: normalized cutoff %zu", type_name(t), level, cutoff);
    }
    CHECK(suggest_encoding(t, 7, max_rows - 1) == Encoding::Model && suggest_encoding(t, 7, max_rows) == large &&
              suggest_encoding(t, 7, max_page_rows - 1) == large,
          "%s: large-page fallback", type_name(t));

    const gen::TestPage p = gen::page(t, 4, 32, 1, false, 73);
    const EncodedPage e = enc.encode(p.page(), suggest_encoding(t, 1, p.n_rows));
    CHECK(e.encoding == small, "%s: heuristic fixed encoding", type_name(t));
    check_roundtrip(p, e, false, "heuristic fixed encoding");

    bool threw = false;
    try { enc.encode(p.page(), Encoding::Model); } catch (const Error&) { threw = true; }
    CHECK(threw, "%s: fixed encoder accepted Model", type_name(t));

    EncodedPage invalid = e;
    invalid.encoding = Encoding::Model;
    std::vector<uint8_t> out(p.n_rows * value_width(t)), validity(Decoder::validity_bytes(p.n_rows));
    threw = false;
    try { Decoder().decode(invalid, out.data(), validity.data()); } catch (const Error&) { threw = true; }
    CHECK(threw, "%s: decoder accepted Model", type_name(t));
  }
}

// The same page encoded without levels (validity nullptr, so a read would crash): the same encoding, values and
// dictionary as `full` (whose views stay valid: `bare` is another encoder), and no levels.
static size_t values_only = 0;
template <class Encode>
static void check_values_only(const gen::TestPage& p, const EncodedPage& full, Encode&& encode, const char* what) {
  Page q = p.page();
  q.write_levels = false;
  q.validity = nullptr;
  EncodedPage e;
  try {
    e = encode(q);
  } catch (const Error& ex) {
    CHECK(false, "%s: values-only encode threw: %s", what, ex.what());
    return;
  }
  auto same = [](ByteView a, ByteView b) { return a.size == b.size && (!a.size || std::memcmp(a.data, b.data, a.size) == 0); };
  CHECK(e.encoding == full.encoding && same(e.values, full.values) && same(e.dictionary, full.dictionary), "%s: values-only sections differ", what);
  CHECK(e.levels.size == 0 && e.n_rows == full.n_rows && e.n_nulls == full.n_nulls, "%s: values-only levels or counts", what);
  values_only++;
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

static void check_alp_setting() {
  const auto data = gen::page(PhysicalType::Double, 1, 100, 0, false, 81);
  const Page page = data.page();
  Encoder writer, other;
  auto rejects_alp = [&](Encoder& enc) {
    try { enc.encode(page, Encoding::Alp); } catch (const Error&) { return true; }
    return false;
  };
  CHECK(rejects_alp(writer), "ALP must be off by default");
  writer.set_alp_enabled(true);
  check_roundtrip(data, writer.encode(page, Encoding::Alp), false, "ALP opt-in");
  CHECK(rejects_alp(other), "enabling ALP affected a second encoder");
  writer.set_alp_enabled(false);
  CHECK(rejects_alp(writer), "ALP still enabled after disabling it");

  // Synthetic DOUBLE scores: ALP, dictionary, BSS, PLAIN in order of increasing cost.
  const Model ranked = synthetic::load(synthetic::constant_model(PhysicalType::Double,
                                         {{0, 4.0f}, {1, 3.0f}, {2, 2.0f}, {4, 1.0f}}));
  writer.set_alp_enabled(true);
  CHECK(writer.encode(page, ranked).encoding == Encoding::Alp, "model should prefer ALP");
  writer.set_alp_enabled(false);
  CHECK(writer.encode(page, ranked).encoding == Encoding::Dictionary, "dictionary is the runner-up");
  ChunkDictionary full(page.type, 0);
  CHECK(writer.encode(page, ranked, full).encoding == Encoding::ByteStreamSplit, "BSS is next with a full dictionary");
}

int main(int argc, char** argv) {
  // fixed encodings
  check_alp_setting();
  Encoder enc, bare, compatible;
  enc.set_alp_enabled(true);
  bare.set_alp_enabled(true);
  check_arrow_delta_layout();
  check_encoding_heuristic(enc);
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
      const EncodedPage full = enc.encode(p.page(), e);
      check_roundtrip(p, full, !mis, what);
      if (p.n_nulls) check_values_only(p, full, [&](const Page& q) { return bare.encode(q, e); }, what);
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
      if (e.encoding == Encoding::Alp) {
        const auto fallback = compatible.encode(p.page(), m);
        CHECK(fallback.encoding != Encoding::Alp, "default encoder selected ALP");
        check_roundtrip(p, fallback, mis, what);
      }
      picks[int(e.encoding)]++;
      check_roundtrip(p, e, mis, what);
      if (p.n_nulls) check_values_only(p, e, [&](const Page& q) { return bare.encode(q, m); }, what);
      k++;
    });
    std::printf("%s: %zu round trips; picks P/BSS/DBP/D/DS/ALP %zu %zu %zu %zu %zu %zu\n", argv[a], k, picks[0], picks[1], picks[2], picks[3], picks[4], picks[5]);
  }

  // The largest pages for models (n_rows = max_rows - 1): every encoding, every model, and
  // two such pages through one chunk dictionary
  {
    size_t k = 0;
    for (PhysicalType t : {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double})
      for (int d : {2, 4, 7}) {
        const gen::TestPage p = gen::page(t, d, max_rows - 1, 1, d == 4, uint64_t(700 + d)), q = gen::page(t, d, max_rows - 1, 0, false, uint64_t(800 + d));
        char what[160];
        for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
          if (!applies(Encoding(ei), t)) continue;
          std::snprintf(what, sizeof what, "largest page: %s %s enc=%d", type_name(t), gen::dist_name(d), ei);
          check_roundtrip(p, enc.encode(p.page(), Encoding(ei)), false, what);
          k++;
        }
        for (int a = 1; a < argc; a++) {
          const Model m = Model::load_file(argv[a]);
          if (m.type() != t) continue;
          std::snprintf(what, sizeof what, "largest page: %s %s, %s", type_name(t), gen::dist_name(d), argv[a]);
          check_roundtrip(p, enc.encode(p.page(), m), false, what);
          ChunkDictionary chunk(t);
          enc.encode(q.page(), m, chunk);
          const EncodedPage e = enc.encode(p.page(), m, chunk);
          EncodedPage whole = e;
          if (e.encoding == Encoding::Dictionary || e.encoding == Encoding::DictionarySorted) whole.dictionary = chunk.values();
          check_roundtrip(p, whole, false, what);
          k += 2;
        }
      }
    std::printf("largest pages (%zu rows): %zu round trips\n", max_rows - 1, k);
  }

  // pages past the models' limit (fixed encodings take up to max_page_rows - 1 rows): every encoding, alone and (few
  // distinct, runs) through a chunk dictionary; no nulls, ~10% (the greedy levels), all null, required; the values-only
  // sections; every model given must refuse them
  {
    size_t k = 0, seed = 900;
    for (PhysicalType t : {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double})
      for (size_t n : {max_rows, 2 * max_rows + 4093})
        for (int d : {2, 4, 7})
          for (int nulls : {0, 1, 2, 3}) {
            const gen::TestPage p = gen::page(t, d, n, nulls, seed % 3 == 0, seed);
            ++seed;
            char what[160];
            for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
              const Encoding e = Encoding(ei);
              if (!applies(e, t)) continue;
              std::snprintf(what, sizeof what, "past max_rows: %s %s n=%zu nulls=%d enc=%d", type_name(t), gen::dist_name(d), n, nulls, ei);
              const EncodedPage full = enc.encode(p.page(), e);
              check_roundtrip(p, full, false, what);
              if (p.n_nulls && p.n_nulls < p.n_rows) {   // the levels are the greedy encoder's
                std::vector<uint8_t> want(detail::page_levels::max_bytes(n));
                want.resize(detail::page_levels::encode_greedy(p.validity.data(), n, want.data()));
                CHECK(full.levels.size == want.size() && std::memcmp(full.levels.data, want.data(), want.size()) == 0, "%s: not the greedy levels", what);
              }
              if (p.n_nulls && ei == int(Encoding::ByteStreamSplit)) check_values_only(p, full, [&](const Page& q) { return bare.encode(q, e); }, what);
              k++;
              if ((e == Encoding::Dictionary || e == Encoding::DictionarySorted) && d != 2) {
                ChunkDictionary chunk(t);
                const EncodedPage c = enc.encode(p.page(), e, chunk);
                EncodedPage whole = c;
                whole.dictionary = chunk.values();
                check_roundtrip(p, whole, false, what);
                k++;
              }
            }
            for (int a = 1; a < argc; a++) {
              const Model m = Model::load_file(argv[a]);
              if (m.type() != t) continue;
              bool threw = false;
              try { enc.encode(p.page(), m); } catch (const Error&) { threw = true; }
              CHECK(threw, "past max_rows: %s n=%zu: %s did not refuse the page", type_name(t), n, argv[a]);
            }
          }
    std::printf("pages past max_rows (%zu to %zu rows): %zu round trips with fixed encodings, the levels greedy; models refuse them\n",
                max_rows, 2 * max_rows + 4093, k);
  }

  // Values only through chunk dictionaries: pages with nulls appended to two dictionaries, one with
  // levels and one without, give the same sections page by page and the same dictionary
  for (PhysicalType t : {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double}) {
    ChunkDictionary d_full(t), d_bare(t);
    for (int k = 0; k < 6; k++) {
      const gen::TestPage p = gen::page(t, 4, 4097, 1 + k % 2, false, uint64_t(500 + k));
      const Encoding e = k % 3 == 2 ? Encoding::DictionarySorted : Encoding::Dictionary;
      char what[120];
      std::snprintf(what, sizeof what, "chunk dictionary %s page %d", type_name(t), k);
      const EncodedPage full = enc.encode(p.page(), e, d_full);
      check_values_only(p, full, [&](const Page& q) { return bare.encode(q, e, d_bare); }, what);
    }
    const ByteView a = d_full.values();
    std::vector<uint8_t> av(a.data, a.data + a.size);
    const ByteView b = d_bare.values();
    CHECK(av.size() == b.size && (av.empty() || std::memcmp(av.data(), b.data, b.size) == 0) && d_full.sorted() == d_bare.sorted(),
          "chunk dictionary %s: the dictionaries differ", type_name(t));
  }
  std::printf("values only (write_levels = false): %zu pages, the same sections without levels\n", values_only);

  // argument checks
  auto throws = [&](Page p, const char* what) {
    bool threw = false;
    try { enc.encode(p, Encoding::Plain); } catch (const Error&) { threw = true; }
    CHECK(threw, "no error: %s", what);
  };
  const gen::TestPage tp = gen::page(PhysicalType::Int64, 1, 100, 1, false, 99);
  Page p = tp.page(); p.n_nulls++; throws(p, "n_nulls does not match the bitmap");
  p = tp.page(); p.validity = nullptr; throws(p, "nulls without a bitmap");
  p = tp.page(); p.write_levels = false; p.nullable = false; throws(p, "nulls in a required column, without levels");
  p = tp.page(); p.write_levels = false; p.n_nulls = p.n_rows + 1; throws(p, "more nulls than rows, without levels");
  p = tp.page(); p.nullable = false; throws(p, "nulls in a required column");
  p = tp.page(); p.n_rows = max_page_rows; throws(p, "too many rows");
  p = tp.page(); p.values = nullptr; throws(p, "no values");
  p = tp.page(); p.type = PhysicalType(7); throws(p, "bad type");
  p = tp.page(); p.logical = LogicalType(9); throws(p, "bad logical type");

  if (failures) { std::printf("%d failures\n", failures); return 1; }
  std::printf("ok\n");
  return 0;
}
