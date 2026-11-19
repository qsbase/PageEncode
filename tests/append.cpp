// Chunk dictionaries (ChunkDictionary): chunks of several pages, each page in a fixed encoding (dictionary encodings
// mixed with the others) or a model's pick, sharing one dictionary. Every page decodes back bit for bit against the
// chunk's final dictionary (ids never change once given out); a chunk's first dictionary-encoded page has the bytes of
// a page-local encode; entries are distinct; sorted() is right. Then fixed cases.        append [MODEL_FILE ...]
#include "gen.hpp"
#include <cstdio>
#include <cstdlib>
#include <set>

using namespace pageencode;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

static bool is_dict(Encoding e) { return e == Encoding::Dictionary || e == Encoding::DictionarySorted; }

// The library's sort key: integers by signed value, doubles in IEEE total order. p: a dictionary entry as the page
// stores it, little-endian (read byte by byte, so on any target).
static uint64_t key_of(const uint8_t* p, PhysicalType t) {
  const size_t w = t == PhysicalType::Int32 ? 4 : 8;
  uint64_t u = 0;
  for (size_t b = 0; b < w; ++b) u |= uint64_t(p[b]) << (8 * b);
  if (t == PhysicalType::Int32) return uint32_t(u) ^ 0x80000000u;
  if (t == PhysicalType::Int64) return u ^ (uint64_t(1) << 63);
  return (u >> 63) ? ~u : u | (uint64_t(1) << 63);
}

// A page's sections, copied out of the encoder (its views last until the next encode).
struct Stored {
  const gen::TestPage* page;
  Encoding encoding;
  std::vector<uint8_t> values, levels;
};

static void check_dictionary(const ChunkDictionary& d, const char* what) {
  const ByteView v = d.values();
  const size_t w = value_width(d.type()), n = v.size / w;
  CHECK(n == d.size() && v.size % w == 0, "%s: dictionary size", what);
  std::set<uint64_t> seen;
  bool ascending = true;
  for (size_t j = 0; j < n; j++) {
    const uint64_t k = key_of(v.data + j * w, d.type());
    CHECK(seen.insert(k).second, "%s: duplicate dictionary entry %zu", what, j);
    if (j && k <= key_of(v.data + (j - 1) * w, d.type())) ascending = false;
  }
  CHECK(d.sorted() == ascending, "%s: sorted() is %d, entries ascending %d", what, int(d.sorted()), int(ascending));
}

static void check_page(const Stored& s, const ChunkDictionary& d, const char* what) {
  const gen::TestPage& p = *s.page;
  EncodedPage e;
  e.type = p.type; e.encoding = s.encoding; e.n_rows = p.n_rows; e.n_nulls = p.n_nulls;
  e.values = {s.values.data(), s.values.size()};
  e.levels = {s.levels.data(), s.levels.size()};
  if (is_dict(s.encoding)) e.dictionary = d.values();
  const size_t bytes = (p.n_rows - p.n_nulls) * value_width(p.type);
  std::vector<uint8_t> out(bytes + 8), validity(Decoder::validity_bytes(p.n_rows));
  try {
    Decoder().decode(e, out.data(), p.nullable ? validity.data() : nullptr);
  } catch (const Error& ex) {
    CHECK(false, "%s: decode threw: %s", what, ex.what());
    return;
  }
  CHECK(bytes == 0 || std::memcmp(out.data(), p.values(), bytes) == 0, "%s: values differ", what);
}

int main(int argc, char** argv) {
  std::vector<Model> models;
  for (int a = 1; a < argc; a++) models.push_back(Model::load_file(argv[a]));
  const PhysicalType types[] = {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double};
  const size_t sizes[] = {0, 1, 7, 1000, 4097, size_t(1) << 17};
  std::mt19937_64 rng(7);
  Encoder enc, plain_enc;
  size_t chunks = 0, pages = 0, dict_pages = 0, sorted_chunks = 0;
  // Model picks by encoding. The mock models trial DICT_SORTED after DICT, leaving the encoder's dictionary scratch
  // sorted, so a DICT pick on a chunk's later page goes through the reorder.
  size_t model_picks[6] = {}, later_dict_picks = 0;
  for (PhysicalType t : types) {
    // models of this type (index -1: fixed encodings)
    std::vector<int> pickers{-1};
    for (size_t m = 0; m < models.size(); m++) if (models[m].type() == t) pickers.push_back(int(m));
    for (int picker : pickers) {
      for (int c = 0; c < 150; c++, chunks++) {
        ChunkDictionary d(t);
        const int n_pages = 1 + int(rng() % 6);
        std::vector<gen::TestPage> test_pages;
        test_pages.reserve(size_t(n_pages));
        std::vector<Stored> stored;
        bool first_dict = true;
        for (int k = 0; k < n_pages; k++) {
          // chunks of related pages (one distribution) and of mixed ones
          const int dist = c % 2 ? int(rng() % gen::NDIST) : c / 2 % gen::NDIST;
          const size_t n = sizes[rng() % (sizeof sizes / sizeof *sizes)];
          // one draw per statement: the order of a call's arguments is unspecified, and differs between targets
          const uint64_t seed = rng();
          const bool misaligned = rng() % 3 == 0;
          const int nulls = int(rng() % 5);
          test_pages.push_back(gen::page(t, dist, n, nulls, misaligned, seed));
          const gen::TestPage& p = test_pages.back();
          char what[200];
          std::snprintf(what, sizeof what, "type %d picker %d chunk %d page %d (%s, n=%zu)", int(t), picker, c, k, gen::dist_name(dist), n);
          EncodedPage e, local;
          if (picker < 0) {
            Encoding pick;
            do pick = Encoding(rng() % 6); while (!applies(pick, t));
            if (rng() % 2) pick = rng() % 2 ? Encoding::Dictionary : Encoding::DictionarySorted;
            e = enc.encode(p.page(), pick, d);
            if (first_dict && is_dict(e.encoding)) local = plain_enc.encode(p.page(), pick);
          } else {
            e = enc.encode(p.page(), models[size_t(picker)], d);
            model_picks[int(e.encoding)]++;
            if (!first_dict && e.encoding == Encoding::Dictionary) later_dict_picks++;
            if (first_dict && is_dict(e.encoding)) {
              local = plain_enc.encode(p.page(), models[size_t(picker)]);
              CHECK(local.encoding == e.encoding, "%s: the pick differs without the dictionary", what);
            }
          }
          if (first_dict && is_dict(e.encoding)) {
            CHECK(e.values.size == local.values.size && !std::memcmp(e.values.data, local.values.data, e.values.size),
                  "%s: first dictionary page's values differ from a page-local encode", what);
            CHECK(e.dictionary.size == local.dictionary.size &&
                  (!e.dictionary.size || !std::memcmp(e.dictionary.data, local.dictionary.data, e.dictionary.size)),
                  "%s: first dictionary page's dictionary differs from a page-local encode", what);
            first_dict = false;
          }
          if (is_dict(e.encoding)) {
            dict_pages++;
            // the appended entries are the dictionary's tail
            const ByteView all = d.values();
            CHECK(e.dictionary.size <= all.size &&
                  (!e.dictionary.size || !std::memcmp(e.dictionary.data, all.data + all.size - e.dictionary.size, e.dictionary.size)),
                  "%s: appended entries are not the dictionary's tail", what);
          } else {
            CHECK(!e.dictionary.size, "%s: a dictionary for a non-dictionary page", what);
          }
          stored.push_back({&p, e.encoding, std::vector<uint8_t>(e.values.data, e.values.data + e.values.size),
                            std::vector<uint8_t>(e.levels.data, e.levels.data + e.levels.size)});
          check_page(stored.back(), d, what);   // with the dictionary so far
          pages++;
        }
        char what[120];
        std::snprintf(what, sizeof what, "type %d picker %d chunk %d", int(t), picker, c);
        check_dictionary(d, what);
        if (d.sorted() && d.size() > 1) sorted_chunks++;
        for (size_t k = 0; k < stored.size(); k++) {   // every page against the final dictionary
          char w2[200];
          std::snprintf(w2, sizeof w2, "%s page %zu, final dictionary", what, k);
          check_page(stored[k], d, w2);
        }
      }
    }
  }
  std::printf("chunk dictionaries: %zu chunks, %zu pages (%zu dictionary-encoded), %zu chunks sorted\n", chunks, pages,
              dict_pages, sorted_chunks);
  if (!models.empty())
    std::printf("model picks P/BSS/DBP/D/DS/ALP %zu %zu %zu %zu %zu %zu; DICT on a chunk's later page %zu\n", model_picks[0],
                model_picks[1], model_picks[2], model_picks[3], model_picks[4], model_picks[5], later_dict_picks);

  // Fixed cases: the sorted flag across pages, widths, reuse of earlier ids, reset, type checks.
  auto int_page = [](std::vector<int64_t> v) {
    gen::TestPage p; p.type = PhysicalType::Int64; p.n_rows = v.size(); p.nullable = false;
    p.store.resize(v.size() * 8 + 8); if (!v.empty()) std::memcpy(p.store.data(), v.data(), v.size() * 8);
    return p;
  };
  {
    ChunkDictionary d(PhysicalType::Int64);
    const auto a = int_page({9, 1, 5, 1}), b = int_page({7, 3, 9});
    enc.encode(a.page(), Encoding::DictionarySorted, d);
    CHECK(d.sorted() && d.size() == 3, "one sorted page: sorted, 3 entries");
    const EncodedPage e = enc.encode(b.page(), Encoding::DictionarySorted, d);
    CHECK(!d.sorted() && d.size() == 5, "{1,5,9} then {3,7}: not sorted, 5 entries");
    CHECK(e.dictionary.size == 16, "page b appends 3 and 7 only");
    d.clear();
    CHECK(d.size() == 0 && d.sorted(), "clear() empties the dictionary");
    enc.encode(int_page({1, 2, 2}).page(), Encoding::Dictionary, d);
    enc.encode(int_page({3, 4, 1}).page(), Encoding::DictionarySorted, d);
    CHECK(d.sorted() && d.size() == 4, "rising blocks stay sorted");
  }
  {
    // a page that uses only early ids gets a narrow width
    ChunkDictionary d(PhysicalType::Int64);
    std::vector<int64_t> many(100);
    for (int i = 0; i < 100; i++) many[size_t(i)] = i * 3;
    enc.encode(int_page(many).page(), Encoding::Dictionary, d);
    const EncodedPage e = enc.encode(int_page({0, 3, 6, 9, 0, 3}).page(), Encoding::Dictionary, d);
    CHECK(e.values.size && e.values.data[0] == 2 && !e.dictionary.size, "ids 0..3 take 2 bits, nothing appended");
    const EncodedPage f = enc.encode(int_page({1000}).page(), Encoding::Dictionary, d);
    CHECK(f.values.data[0] == 7 && f.dictionary.size == 8, "id 100 takes 7 bits, one entry appended");
  }
  {
    // a page that could take the dictionary past its limit falls back to Plain (and decodes as such)
    ChunkDictionary d(PhysicalType::Int64, 16);
    const auto a = int_page({1, 2, 1}), b = int_page({3, 3});
    enc.encode(a.page(), Encoding::Dictionary, d);
    const EncodedPage e = enc.encode(b.page(), Encoding::Dictionary, d);
    CHECK(e.encoding == Encoding::Plain && !e.dictionary.size && d.size() == 2, "past the limit: Plain, nothing appended");
    Stored st{&b, e.encoding, std::vector<uint8_t>(e.values.data, e.values.data + e.values.size), {}};
    check_page(st, d, "Plain fallback");
    bool threw = false;
    try { ChunkDictionary big(PhysicalType::Int64, ChunkDictionary::max_bytes + 1); } catch (const Error&) { threw = true; }
    CHECK(threw, "a limit above max_bytes is refused");
  }
  {
    bool threw = false;
    ChunkDictionary d(PhysicalType::Int32);
    try { enc.encode(int_page({1}).page(), Encoding::Dictionary, d); } catch (const Error&) { threw = true; }
    CHECK(threw, "a dictionary of another type is refused");
    threw = false;
    try { d.reset(PhysicalType(7)); } catch (const Error&) { threw = true; }
    CHECK(threw, "a bad type is refused");
  }

  if (failures) { std::printf("%d failures\n", failures); return 1; }
  std::printf("ok\n");
  return 0;
}
