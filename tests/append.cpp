// Chunk dictionaries (ChunkDictionary, append mode): chunks of several pages, each page in a fixed encoding (dictionary
// encodings mixed with the others) or a model's pick, sharing one dictionary, some under small limits. Every page
// decodes back bit for bit against the dictionary then and the chunk's final one (ids never change once given out).
// A page appends exactly its values new to the dictionary, in first occurrence (Dictionary) or ascending
// (DictionarySorted); its ids take dict_id_width of the largest it uses; a model's dictionary pick has the bytes of a
// fixed encode against the same dictionary (the trial is the output); while the dictionary is empty, a page has the
// bytes and pick of a page-local encode; other pages leave the dictionary as it was, as does a refused request.
// Entries are distinct and sorted() is right. Then fixed cases: the same page twice, disjoint pages, widths, the
// limit (refusals, a full dictionary serving pages it holds, a model's fallback), reset, type checks.
//   append [MODEL_FILE ...]
#include "gen.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <unordered_map>

using namespace pageencode;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); if (++failures > 20) std::exit(1); } } while (0)

static bool is_dict(Encoding e) { return e == Encoding::Dictionary || e == Encoding::DictionarySorted; }

// The library's sort key (integers by signed value, doubles in IEEE total order) of a value's bits u: one-to-one, so
// it also identifies the value.
static uint64_t key_bits(uint64_t u, PhysicalType t) {
  if (t == PhysicalType::Int32) return uint32_t(u) ^ 0x80000000u;
  if (t == PhysicalType::Int64) return u ^ (uint64_t(1) << 63);
  return (u >> 63) ? ~u : u | (uint64_t(1) << 63);
}
// p: a dictionary entry as the page stores it, little-endian (read byte by byte, so on any target)
static uint64_t key_of(const uint8_t* p, PhysicalType t) {
  uint64_t u = 0;
  for (size_t b = 0; b < value_width(t); ++b) u |= uint64_t(p[b]) << (8 * b);
  return key_bits(u, t);
}
// p: a value in memory (native byte order)
static uint64_t native(const uint8_t* p, PhysicalType t) {
  if (t == PhysicalType::Int32) { uint32_t v; std::memcpy(&v, p, 4); return v; }
  uint64_t v; std::memcpy(&v, p, 8); return v;
}
static std::vector<uint64_t> keys_of(ByteView v, PhysicalType t) {
  std::vector<uint64_t> k;
  for (size_t j = 0; j + value_width(t) <= v.size; j += value_width(t)) k.push_back(key_of(v.data + j, t));
  return k;
}
static bool same_bytes(ByteView a, ByteView b) { return a.size == b.size && (!a.size || !std::memcmp(a.data, b.data, a.size)); }
static bool same_dictionary(const ChunkDictionary& a, const ChunkDictionary& b) {
  return a.size() == b.size() && a.sorted() == b.sorted() && same_bytes(a.values(), b.values());
}

// A page's sections, copied out of the encoder (its views last until the next encode).
struct Stored {
  const gen::TestPage* page;
  Encoding encoding;
  std::vector<uint8_t> values, levels;
};
static Stored store(const gen::TestPage& p, const EncodedPage& e) {
  return {&p, e.encoding, std::vector<uint8_t>(e.values.data, e.values.data + e.values.size),
          std::vector<uint8_t>(e.levels.data, e.levels.data + e.levels.size)};
}

static void check_dictionary(const ChunkDictionary& d, const char* what) {
  const ByteView v = d.values();
  const size_t w = value_width(d.type()), n = v.size / w;
  CHECK(n == d.size() && v.size % w == 0, "%s: dictionary size", what);
  CHECK(v.size <= d.limit(), "%s: the dictionary is past its limit", what);
  std::set<uint64_t> seen;
  bool ascending = true;
  for (size_t j = 0; j < n; j++) {
    const uint64_t k = key_of(v.data + j * w, d.type());
    CHECK(seen.insert(k).second, "%s: duplicate dictionary entry %zu", what, j);
    if (j && k <= key_of(v.data + (j - 1) * w, d.type())) ascending = false;
  }
  CHECK(d.sorted() == ascending, "%s: sorted() is %d, entries ascending %d", what, int(d.sorted()), int(ascending));
}

// The page decoded with `dictionary` as its dictionary section (dictionary pages); false if decoding threw.
static bool decode(const Stored& s, ByteView dictionary, std::vector<uint8_t>& out, const char* what) {
  const gen::TestPage& p = *s.page;
  EncodedPage e;
  e.type = p.type; e.encoding = s.encoding; e.n_rows = p.n_rows; e.n_nulls = p.n_nulls;
  e.values = {s.values.data(), s.values.size()};
  e.levels = {s.levels.data(), s.levels.size()};
  if (is_dict(s.encoding)) e.dictionary = dictionary;
  out.assign((p.n_rows - p.n_nulls) * value_width(p.type) + 8, 0);
  std::vector<uint8_t> validity(Decoder::validity_bytes(p.n_rows));
  try {
    Decoder().decode(e, out.data(), p.nullable ? validity.data() : nullptr);
  } catch (const Error& ex) {
    CHECK(false, "%s: decode threw: %s", what, ex.what());
    return false;
  }
  return true;
}
static void check_page(const Stored& s, const ChunkDictionary& d, const char* what) {
  std::vector<uint8_t> out;
  const size_t bytes = (s.page->n_rows - s.page->n_nulls) * value_width(s.page->type);
  if (decode(s, d.values(), out, what))
    CHECK(bytes == 0 || std::memcmp(out.data(), s.page->values(), bytes) == 0, "%s: values differ", what);
}
// A dictionary page's ids: decoded against a dictionary whose entry j is j.
static std::vector<uint64_t> ids_of(const Stored& s, size_t entries, const char* what) {
  const PhysicalType t = s.page->type;
  const size_t w = value_width(t);
  std::vector<uint8_t> identity(entries * w);
  for (size_t j = 0; j < entries; j++)
    for (size_t b = 0; b < w; b++) identity[j * w + b] = uint8_t(uint64_t(j) >> (8 * b));
  std::vector<uint8_t> out;
  std::vector<uint64_t> ids;
  if (!decode(s, {identity.data(), identity.size()}, out, what)) return ids;
  for (size_t i = 0; i < s.page->n_rows - s.page->n_nulls; i++) ids.push_back(native(out.data() + i * w, t));
  return ids;
}

// A dictionary page's checks against the dictionary before it (prev): its new entries are the page's distinct values
// prev lacks, in the page's order; prev's entries keep their ids; the width covers the largest id.
static void check_append(const Stored& s, const EncodedPage& e, const ChunkDictionary& prev, const char* what) {
  const gen::TestPage& p = *s.page;
  const PhysicalType t = p.type;
  const size_t w = value_width(t);
  const std::vector<uint64_t> had = keys_of(prev.values(), t);
  std::unordered_map<uint64_t, uint64_t> held;   // key -> id
  for (size_t j = 0; j < had.size(); j++) held[had[j]] = j;
  std::vector<uint64_t> fresh;
  std::set<uint64_t> seen;
  for (size_t i = 0; i < p.n_rows - p.n_nulls; i++) {
    const uint64_t k = key_bits(native(p.values() + i * w, t), t);
    if (!held.count(k) && seen.insert(k).second) fresh.push_back(k);
  }
  if (e.encoding == Encoding::DictionarySorted) std::sort(fresh.begin(), fresh.end());
  CHECK(keys_of(e.dictionary, t) == fresh, "%s: the new entries are not the page's new values in its order", what);
  const std::vector<uint64_t> ids = ids_of(s, prev.size() + fresh.size(), what);
  uint64_t top = 0;
  for (size_t i = 0; i < ids.size(); i++) {
    top = std::max(top, ids[i]);
    const auto at = held.find(key_bits(native(p.values() + i * w, t), t));
    if (at != held.end()) CHECK(ids[i] == at->second, "%s: value %zu lost its id", what, i);
  }
  const int want = detail::codec::dict_id_width(detail::codec::bits_for(top), e.encoding == Encoding::DictionarySorted);
  CHECK(e.values.size && e.values.data[0] == want, "%s: width %d, the largest id %llu takes %d", what,
        e.values.size ? int(e.values.data[0]) : -1, (unsigned long long)top, want);
}

int main(int argc, char** argv) {
  std::vector<Model> models;
  for (int a = 1; a < argc; a++) models.push_back(Model::load_file(argv[a]));
  const PhysicalType types[] = {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double};
  const size_t sizes[] = {0, 1, 7, 1000, 4097, size_t(1) << 17};
  std::mt19937_64 rng(7);
  Encoder enc, plain_enc, again_enc;
  enc.set_alp_enabled(true);
  plain_enc.set_alp_enabled(true);
  again_enc.set_alp_enabled(true);
  size_t chunks = 0, pages = 0, dict_pages = 0, later_dict_pages = 0, sorted_chunks = 0, refused = 0;
  size_t model_picks[6] = {}, later_model_dict_picks = 0;
  for (PhysicalType t : types) {
    const size_t w = value_width(t);
    // models of this type (index -1: fixed encodings)
    std::vector<int> pickers{-1};
    for (size_t m = 0; m < models.size(); m++) if (models[m].type() == t) pickers.push_back(int(m));
    for (int picker : pickers) {
      for (int c = 0; c < 150; c++, chunks++) {
        // every fourth chunk under a small limit: refusals, and a model's fallback
        const size_t limit = c % 4 == 3 ? (1 + rng() % 64) * w : ChunkDictionary::max_bytes;
        ChunkDictionary d(t, limit);
        const int n_pages = 1 + int(rng() % 6);
        std::vector<gen::TestPage> test_pages;
        test_pages.reserve(size_t(n_pages));
        std::vector<Stored> stored;
        for (int k = 0; k < n_pages; k++) {
          // chunks of related pages (one distribution) and of mixed ones; some pages repeat the last
          const int dist = c % 2 ? int(rng() % gen::NDIST) : c / 2 % gen::NDIST;
          const size_t n = sizes[rng() % (sizeof sizes / sizeof *sizes)];
          // one draw per statement: the order of a call's arguments is unspecified, and differs between targets
          const uint64_t seed = rng();
          const bool misaligned = rng() % 3 == 0;
          const int nulls = int(rng() % 5);
          if (k && rng() % 4 == 0) test_pages.push_back(test_pages.back());
          else test_pages.push_back(gen::page(t, dist, n, nulls, misaligned, seed));
          const gen::TestPage& p = test_pages.back();
          char what[200];
          std::snprintf(what, sizeof what, "type %d picker %d chunk %d page %d (%s, n=%zu, limit %zu)", int(t), picker, c, k,
                        gen::dist_name(dist), p.n_rows, limit);
          const ChunkDictionary prev = d;   // the dictionary before the page
          EncodedPage e;
          Encoding pick = Encoding::Plain;
          if (picker < 0) {
            do pick = Encoding(rng() % 6); while (!applies(pick, t));
            if (rng() % 2) pick = rng() % 2 ? Encoding::Dictionary : Encoding::DictionarySorted;
            try {
              e = enc.encode(p.page(), pick, d);
            } catch (const Error&) {
              CHECK(is_dict(pick) && limit < ChunkDictionary::max_bytes, "%s: refused", what);
              CHECK(same_dictionary(d, prev), "%s: a refused page changed the dictionary", what);
              refused++;
              continue;
            }
          } else {
            e = enc.encode(p.page(), models[size_t(picker)], d);
            model_picks[int(e.encoding)]++;
            if (prev.size() && is_dict(e.encoding)) later_model_dict_picks++;
          }
          if (!prev.size()) {
            // an empty dictionary: the page-local encode's bytes and pick (unless the pick's entries pass the limit)
            const EncodedPage local = picker < 0 ? plain_enc.encode(p.page(), pick) : plain_enc.encode(p.page(), models[size_t(picker)]);
            const bool fell_back = is_dict(local.encoding) && local.dictionary.size > limit;
            CHECK(fell_back ? !is_dict(e.encoding) : local.encoding == e.encoding, "%s: the pick differs from a page-local one", what);
            if (local.encoding == e.encoding)
              CHECK(same_bytes(e.values, local.values) && same_bytes(e.dictionary, local.dictionary), "%s: bytes differ from a page-local encode", what);
          }
          const Stored s = store(p, e);
          if (is_dict(e.encoding)) {
            dict_pages++;
            if (prev.size()) later_dict_pages++;
            check_append(s, e, prev, what);
            // the appended entries are the dictionary's tail
            const ByteView all = d.values();
            CHECK(all.size == prev.values().size + e.dictionary.size &&
                  (!e.dictionary.size || !std::memcmp(e.dictionary.data, all.data + all.size - e.dictionary.size, e.dictionary.size)),
                  "%s: appended entries are not the dictionary's tail", what);
            if (picker >= 0) {   // the model's trial is the output: a fixed encode against the same dictionary
              ChunkDictionary same = prev;
              const EncodedPage f = again_enc.encode(p.page(), e.encoding, same);
              CHECK(same_bytes(f.values, e.values) && same_bytes(f.dictionary, e.dictionary) && same_dictionary(same, d),
                    "%s: a model's dictionary pick differs from the fixed encode", what);
            }
          } else {
            CHECK(!e.dictionary.size, "%s: a dictionary for a non-dictionary page", what);
            CHECK(same_dictionary(d, prev), "%s: a non-dictionary page changed the dictionary", what);
          }
          stored.push_back(s);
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
  std::printf("chunk dictionaries: %zu chunks, %zu pages (%zu dictionary-encoded, %zu of them later pages), %zu refused past "
              "the limit, %zu chunks sorted\n", chunks, pages, dict_pages, later_dict_pages, refused, sorted_chunks);
  if (!models.empty())
    std::printf("model picks P/BSS/DBP/D/DS/ALP %zu %zu %zu %zu %zu %zu; dictionary picks on a chunk's later page %zu\n",
                model_picks[0], model_picks[1], model_picks[2], model_picks[3], model_picks[4], model_picks[5], later_model_dict_picks);

  // Fixed cases.
  auto int_page = [](std::vector<int64_t> v) {
    gen::TestPage p; p.type = PhysicalType::Int64; p.n_rows = v.size(); p.nullable = false;
    p.store.resize(v.size() * 8 + 8); if (!v.empty()) std::memcpy(p.store.data(), v.data(), v.size() * 8);
    return p;
  };
  {
    // the sorted flag across pages, reuse of earlier ids, clear()
    ChunkDictionary d(PhysicalType::Int64);
    const auto a = int_page({9, 1, 5, 1}), b = int_page({7, 3, 9});
    enc.encode(a.page(), Encoding::DictionarySorted, d);
    CHECK(d.sorted() && d.size() == 3, "one sorted page: sorted, 3 entries");
    const EncodedPage e = enc.encode(b.page(), Encoding::DictionarySorted, d);
    CHECK(!d.sorted() && d.size() == 5, "{1,5,9} then {3,7}: not sorted, 5 entries");
    CHECK(keys_of(e.dictionary, PhysicalType::Int64) == std::vector<uint64_t>({key_bits(3, PhysicalType::Int64), key_bits(7, PhysicalType::Int64)}),
          "page b appends 3 and 7 only, ascending");
    d.clear();
    CHECK(d.size() == 0 && d.sorted(), "clear() empties the dictionary");
    enc.encode(int_page({1, 2, 2}).page(), Encoding::Dictionary, d);
    enc.encode(int_page({3, 4, 1}).page(), Encoding::DictionarySorted, d);
    CHECK(d.sorted() && d.size() == 4, "rising blocks stay sorted");
  }
  {
    // the same page twice: the second appends nothing and has the first's ids, so the same bytes (both orders, and
    // every model)
    std::vector<int64_t> v(5000);
    std::mt19937_64 r(3);
    for (auto& x : v) x = int64_t(r() % 300) * 1000003;
    const auto p = int_page(v);
    for (Encoding e : {Encoding::Dictionary, Encoding::DictionarySorted}) {
      ChunkDictionary d(PhysicalType::Int64);
      const EncodedPage first = enc.encode(p.page(), e, d);
      const std::vector<uint8_t> fv(first.values.data, first.values.data + first.values.size);
      const EncodedPage second = enc.encode(p.page(), e, d);
      CHECK(!second.dictionary.size && second.values.size == fv.size() && !std::memcmp(second.values.data, fv.data(), fv.size()),
            "the same page twice (%d): nothing appended, the same ids", int(e));
    }
    for (const Model& m : models) if (m.type() == PhysicalType::Int64) {
      ChunkDictionary d(PhysicalType::Int64);
      enc.encode(p.page(), Encoding::Dictionary, d);
      const EncodedPage second = enc.encode(p.page(), m, d);
      CHECK(!is_dict(second.encoding) || !second.dictionary.size, "the same page twice, a model's dictionary pick appends nothing");
    }
  }
  {
    // disjoint pages: every value new, numbered after the dictionary's entries
    ChunkDictionary d(PhysicalType::Int64);
    const auto a = int_page({5, 6, 5, 7}), b = int_page({30, 10, 20, 10});
    enc.encode(a.page(), Encoding::Dictionary, d);
    const EncodedPage e = enc.encode(b.page(), Encoding::DictionarySorted, d);
    const Stored s = store(b, e);
    CHECK(ids_of(s, 6, "disjoint") == std::vector<uint64_t>({5, 3, 4, 3}) && e.values.data[0] == 4,
          "disjoint pages: ids 3-5 in ascending order of the new values, 4 bits (3 bits rounded)");
  }
  {
    // widths: a page that uses only early ids gets a narrow width
    ChunkDictionary d(PhysicalType::Int64);
    std::vector<int64_t> many(100);
    for (int i = 0; i < 100; i++) many[size_t(i)] = i * 3;
    enc.encode(int_page(many).page(), Encoding::Dictionary, d);
    const EncodedPage e = enc.encode(int_page({0, 3, 6, 9, 0, 3}).page(), Encoding::Dictionary, d);
    CHECK(e.values.size && e.values.data[0] == 2 && !e.dictionary.size, "ids 0..3 take 2 bits, nothing appended");
    const EncodedPage f = enc.encode(int_page({1000}).page(), Encoding::Dictionary, d);
    CHECK(f.values.data[0] == 8 && f.dictionary.size == 8, "id 100 takes 8 bits (7 rounded), one entry appended");
    ChunkDictionary big(PhysicalType::Int64);
    std::vector<int64_t> lots(600);
    for (int i = 0; i < 600; i++) lots[size_t(i)] = i;
    enc.encode(int_page(lots).page(), Encoding::Dictionary, big);
    CHECK(enc.encode(int_page({599, 1}).page(), Encoding::Dictionary, big).values.data[0] == 10, "id 599, Dictionary: 10 bits");
    CHECK(enc.encode(int_page({599, 1}).page(), Encoding::DictionarySorted, big).values.data[0] == 16, "id 599, DictionarySorted: 16 bits (10 rounded)");
  }
  {
    // the limit: a request whose new entries would pass it is refused and changes nothing; a full dictionary still
    // serves pages whose values it holds
    ChunkDictionary d(PhysicalType::Int64, 24);
    enc.encode(int_page({1, 2, 1}).page(), Encoding::Dictionary, d);
    bool threw = false;
    try { enc.encode(int_page({3, 4, 2}).page(), Encoding::Dictionary, d); } catch (const Error&) { threw = true; }
    CHECK(threw && d.size() == 2, "two new entries past the limit: refused, nothing appended");
    const EncodedPage e = enc.encode(int_page({3, 2, 3}).page(), Encoding::DictionarySorted, d);
    CHECK(d.size() == 3 && e.dictionary.size == 8, "one new entry fills the dictionary");
    const auto held = int_page({3, 1, 2, 2});
    const EncodedPage f = enc.encode(held.page(), Encoding::Dictionary, d);
    CHECK(f.encoding == Encoding::Dictionary && !f.dictionary.size && d.size() == 3, "a full dictionary serves values it holds");
    check_page(store(held, f), d, "a full dictionary");
    threw = false;
    try { ChunkDictionary over(PhysicalType::Int64, ChunkDictionary::max_bytes + 1); } catch (const Error&) { threw = true; }
    CHECK(threw, "a limit above max_bytes is refused");
  }
  {
    // a model's dictionary pick past the limit falls back to its best other encoding: a page of 16 distinct wide
    // values, which a model with a dictionary encoding usually picks, with room for 8 entries (an empty dictionary,
    // page-local) and with 8 entries held and room for 12 (append mode)
    std::vector<int64_t> v(size_t(1) << 17);
    std::mt19937_64 r(11);
    std::vector<int64_t> pool(16);
    for (auto& x : pool) x = int64_t(r());
    for (auto& x : v) x = pool[r() % 16];
    const auto p = int_page(v), half = int_page(std::vector<int64_t>(pool.begin(), pool.begin() + 8));
    size_t fell_back = 0, fell_back_later = 0, tried = 0;
    for (const Model& m : models) if (m.type() == PhysicalType::Int64) {
      if (!is_dict(plain_enc.encode(p.page(), m).encoding)) continue;
      tried++;
      ChunkDictionary small(PhysicalType::Int64, 8 * 8);
      const EncodedPage e = enc.encode(p.page(), m, small);
      CHECK(!is_dict(e.encoding) && small.size() == 0, "an empty dictionary with room for 8: the model falls back");
      check_page(store(p, e), small, "fallback, empty dictionary");
      fell_back += !is_dict(e.encoding);
      ChunkDictionary later(PhysicalType::Int64, 12 * 8), open(PhysicalType::Int64);
      enc.encode(half.page(), Encoding::Dictionary, later);
      enc.encode(half.page(), Encoding::Dictionary, open);
      const bool wants = is_dict(enc.encode(p.page(), m, open).encoding);
      const EncodedPage f = enc.encode(p.page(), m, later);
      CHECK(!is_dict(f.encoding) && later.size() == 8, "8 entries held, room for 12: the model falls back");
      check_page(store(p, f), later, "fallback, later page");
      fell_back_later += wants && !is_dict(f.encoding);
    }
    if (!models.empty())
      std::printf("limit fallback: %zu int64 models pick a dictionary on the test page; %zu fell back on an empty dictionary, "
                  "%zu on a later page they would have dictionary-encoded\n", tried, fell_back, fell_back_later);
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
