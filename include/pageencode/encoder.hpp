// Encoder: a page's values and definition levels, in the model's pick or a given encoding. See docs/API.md.
#ifndef PAGEENCODE_ENCODER_HPP
#define PAGEENCODE_ENCODER_HPP
#include "types.hpp"
#include "model.hpp"
#include "detail/common.hpp"
#include "detail/codec/bitmap_levels.hpp"
#include "detail/codec/dict.hpp"
#include "detail/policy.hpp"
#include "detail/rvector.hpp"
#include <cstring>
#include <memory>

namespace pageencode {

// A column chunk's dictionary. Parquet allows one dictionary page per column chunk, so the pages of a chunk that are
// dictionary-encoded share it. Encoding a page with it (Encoder::encode(page, ..., dictionary)) is append mode: a
// Dictionary or DictionarySorted page appends the values the dictionary does not hold yet, in the page's order (first
// occurrence for Dictionary, ascending for DictionarySorted), and gets ids into the whole dictionary; a model picks
// with the page's inputs against it. Ids already given out never change, so pages are final when encoded. One per
// chunk being written; clear() or reset() starts the next chunk.
class ChunkDictionary {
 public:
  // limit: the dictionary's largest size in bytes, at most max_bytes (suggested: 2^16 entries x the value width).
  explicit ChunkDictionary(PhysicalType type = PhysicalType::Int64, size_t limit = max_bytes) {
    if (limit > max_bytes) detail::fail("dictionary limit above max_bytes");
    limit_ = limit;
    reset(type);
  }

  PhysicalType type() const { return type_; }
  size_t limit() const { return limit_; }
  void clear() { reset(type_); }
  void reset(PhysicalType type) {
    if (int(type) > int(PhysicalType::Double)) detail::fail("bad physical type");
    type_ = type;
    v32_.clear(); v64_.clear();
    indexed_ = 0;   // the lookup map is built when a second page needs it
    sorted_ = true; last_key_ = 0;
  }
  size_t size() const { return type_ == PhysicalType::Int32 ? v32_.size() : v64_.size(); }
  // The dictionary page's values, PLAIN, in id order. Valid until the dictionary next changes.
  ByteView values() const {
#if PAGEENCODE_BIG_ENDIAN
    // the entries as the dictionary page stores them: little-endian
    const size_t w = type_ == PhysicalType::Int32 ? 4 : 8, n = size();
    le_.resize(n * w);
    detail::reverse_each_value(le_.data(), type_ == PhysicalType::Int32 ? reinterpret_cast<const uint8_t*>(v32_.data())
                                                                       : reinterpret_cast<const uint8_t*>(v64_.data()), n, w);
    return {le_.data(), le_.size()};
#else
    if (type_ == PhysicalType::Int32) return {reinterpret_cast<const uint8_t*>(v32_.data()), v32_.size() * 4};
    return {reinterpret_cast<const uint8_t*>(v64_.data()), v64_.size() * 8};
#endif
  }
  // Every entry ascends (integers by signed value, doubles in IEEE total order): the dictionary page may set
  // is_sorted. Always true for a single DictionarySorted page.
  bool sorted() const { return sorted_; }

  // Parquet stores page sizes as 32-bit. A page whose new entries would take the dictionary past its limit is not
  // dictionary-encoded: a model's pick falls back to its best other encoding, and a Dictionary or DictionarySorted
  // request throws.
  static constexpr size_t max_bytes = size_t(INT32_MAX);

 private:
  friend class Encoder;
  PhysicalType type_ = PhysicalType::Int64;
  size_t limit_ = max_bytes;
  // value -> id for the first indexed_ entries; behind the entries until a page needs it (a chunk's first
  // dictionary page never does), and rebuilt from them after an exception left it behind
  detail::codec::IdMap<uint32_t> m32_;
  detail::codec::IdMap<uint64_t> m64_;
  size_t indexed_ = 0;
  std::vector<uint32_t> v32_;
  std::vector<uint64_t> v64_;
  bool sorted_ = true;
  uint64_t last_key_ = 0;
#if PAGEENCODE_BIG_ENDIAN
  mutable std::vector<uint8_t> le_;   // values() in little-endian
#endif

  detail::policy::ChunkRef ref() const { return {m32_, m64_, size()}; }
  // Whether a page's new entries (bytes) fit under the limit.
  bool fits(size_t bytes) const { return bytes <= limit_ - size() * value_width(type_); }
  // The lookup map over every entry, for a page's lookups (the dictionary is not empty).
  void index() {
    if (type_ == PhysicalType::Int32) index(m32_, v32_); else index(m64_, v64_);
  }
  template <class U>
  void index(detail::codec::IdMap<U>& map, const std::vector<U>& values) {
    if (indexed_ == values.size()) return;
    indexed_ = 0;
    map.reset(2 * values.size());   // room for later pages' entries (grown 2x in commit)
    bool inserted;
    for (size_t i = 0; i < values.size(); ++i) map.find_or_insert(values[i], int32_t(i), inserted);
    indexed_ = values.size();
  }
  // A dictionary-encoded page's new entries (PLAIN, little-endian), appended in order: the only change a page makes.
  // Everything that can throw comes first; the map is kept current once a page has indexed it.
  void commit(const detail::Bytes& fresh) {
    if (type_ == PhysicalType::Int32) commit(m32_, v32_, fresh, false); else commit(m64_, v64_, fresh, type_ == PhysicalType::Double);
  }
  template <class U>
  void commit(detail::codec::IdMap<U>& map, std::vector<U>& values, const detail::Bytes& fresh, bool is_float) {
    const size_t before = values.size(), k = fresh.size() / sizeof(U);
    if (values.capacity() < before + k) values.reserve(std::max(before + k, 2 * values.capacity()));
    const bool live = before && indexed_ == before;
    if (live && map.load_factor(map.mask + 1) * (before + k) > map.mask + 1) {
      indexed_ = 0;
      map.reset(2 * (before + k));
      bool inserted;
      for (size_t i = 0; i < before; ++i) map.find_or_insert(values[i], int32_t(i), inserted);
    }
    for (size_t j = 0; j < k; ++j) {
#if PAGEENCODE_BIG_ENDIAN
      const U v = detail::load_le<U>(fresh.data() + j * sizeof(U));
#else
      U v;
      std::memcpy(&v, fresh.data() + j * sizeof(U), sizeof(U));
#endif
      bool inserted;
      if (live) map.find_or_insert(v, int32_t(before + j), inserted);
      values.push_back(v);
      note_order(v, is_float, before + j == 0);
    }
    if (live) indexed_ = values.size();
  }
  // One appended entry's place in the order.
  template <class U>
  void note_order(U value, bool is_float, bool first) {
    const uint64_t key = uint64_t(detail::codec::order_key(value, is_float));
    if (!first && key <= last_key_) sorted_ = false;
    last_key_ = key;
  }
};

class Encoder {
 public:
  Encoder() : w_(std::make_unique<detail::policy::State>()) {}

  // Allow writing ALP pages when the intended reader supports them.
  void set_alp_enabled(bool enabled) noexcept { w_->alp_enabled = enabled; }

  // Append mode, with a column chunk's dictionary (docs/API.md, "Chunk dictionaries"): a Dictionary or
  // DictionarySorted page indexes `dictionary`, and the result's `dictionary` holds only the entries this page
  // appended. Decode such a page with the whole dictionary (dictionary.values()). Until the dictionary has an entry,
  // a page gives the same bytes and pick as encode(page, ...) without one.
  EncodedPage encode(const Page& page, const Model& model, ChunkDictionary& dictionary) {
    if (page.type != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    return encode_model(page, model, dictionary, true);
  }
  EncodedPage encode(const Page& page, Encoding encoding, ChunkDictionary& dictionary) {
    if (page.type != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    return encode_fixed(page, encoding, dictionary, true);
  }

  // The model picks the encoding.
  EncodedPage encode(const Page& page, const Model& model) { return encode_model(page, model, true); }

  // A fixed encoding.
  EncodedPage encode(const Page& page, Encoding encoding) { return encode_fixed(page, encoding, true); }

  // A fixed choice bypasses inference and uses the fixed-encoding row limit.
  EncodedPage encode(const Page& page, const Model& model, Encoding choice) {
    check_model_type(page.type, model);
    return choice == Encoding::Model ? encode(page, model) : encode(page, choice);
  }
  EncodedPage encode(const Page& page, const Model& model, Encoding choice, ChunkDictionary& dictionary) {
    check_model_type(page.type, model);
    return choice == Encoding::Model ? encode(page, model, dictionary) : encode(page, choice, dictionary);
  }

  // An R vector (docs/API.md, "R vectors"): the same calls on an RPage. The encoder finds the NA rows; a page
  // without one is read in place (no copy, no bitmap), a page with some has its other values packed and its validity
  // built here. The bytes are those of encode(page, ...) with the equivalent Page. The result's views into packed
  // values last until the encoder's next call.
  EncodedPage encode(const RPage& page, const Model& model) { const Page p = from_r(page, max_rows); return encode_model(p, model, false); }
  EncodedPage encode(const RPage& page, Encoding encoding) { const Page p = from_r(page, max_page_rows); return encode_fixed(p, encoding, false); }
  EncodedPage encode(const RPage& page, const Model& model, ChunkDictionary& dictionary) {
    if (physical_type(page.type) != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    const Page p = from_r(page, max_rows);
    return encode_model(p, model, dictionary, false);
  }
  EncodedPage encode(const RPage& page, Encoding encoding, ChunkDictionary& dictionary) {
    if (physical_type(page.type) != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    const Page p = from_r(page, max_page_rows);
    return encode_fixed(p, encoding, dictionary, false);
  }

  EncodedPage encode(const RPage& page, const Model& model, Encoding choice) {
    check_model_type(physical_type(page.type), model);
    return choice == Encoding::Model ? encode(page, model) : encode(page, choice);
  }
  EncodedPage encode(const RPage& page, const Model& model, Encoding choice, ChunkDictionary& dictionary) {
    check_model_type(physical_type(page.type), model);
    return choice == Encoding::Model ? encode(page, model, dictionary) : encode(page, choice, dictionary);
  }

 private:
  static void check_model_type(PhysicalType type, const Model& model) {
    if (type != model.type()) throw Error("pageencode: the model is for another physical type");
  }

  // recount: count the validity's nulls against n_nulls (a caller's Page); an RPage's are the encoder's own
  EncodedPage encode_model(const Page& page, const Model& model, bool recount) {
    const auto& plan = model.c_->plan;
    const int type = check(page, recount, max_rows);
    if (type != plan.type) throw Error("pageencode: the model is for another physical type");
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    unsigned done = 0;
    const int c = detail::policy::pick(plan, *w_, src, n, page.n_rows, page.n_nulls, int(page.logical), page.utc ? 1 : 0, done);
    const Encoding e = detail::policy::candidate(type, c);
    if (!(done >> c & 1)) w_->cd.encode(type, e, src, n, w_->enc[c]);
    return finish(page, e, w_->enc[c]);
  }
  EncodedPage encode_fixed(const Page& page, Encoding encoding, bool recount) {
    const int type = check(page, recount, max_page_rows);
    if (encoding == Encoding::Model) throw Error("pageencode: Encoding::Model requires encode(page, model)");
    if (encoding == Encoding::Alp && !w_->alp_enabled) throw Error("pageencode: ALP encoding is disabled");
    if (int(encoding) > int(Encoding::Alp) || !applies(encoding, page.type)) throw Error("pageencode: the encoding does not apply to the type");
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    w_->cd.next_item();
    w_->cd.encode(type, encoding, src, n, w_->enc[0]);
    return finish(page, encoding, w_->enc[0]);
  }

  // Append mode. While the dictionary is empty, the page-local pick and encode are append mode's (no entry to look
  // up), so they run as they are; after that, pick_append. A dictionary pick's trial is its output, its new entries
  // are committed, and a pick whose new entries would pass the dictionary's limit falls back to the model's best
  // other encoding.
  static bool is_dict(Encoding e) { return e == Encoding::Dictionary || e == Encoding::DictionarySorted; }
  EncodedPage encode_model(const Page& page, const Model& model, ChunkDictionary& d, bool recount) {
    const auto& plan = model.c_->plan;
    const int type = check(page, recount, max_rows);
    if (type != plan.type) throw Error("pageencode: the model is for another physical type");
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    unsigned done = 0;
    const int logical = int(page.logical), tz = page.utc ? 1 : 0;
    int c;
    if (!d.size()) {
      c = detail::policy::pick(plan, *w_, src, n, page.n_rows, page.n_nulls, logical, tz, done);
    } else {
      d.index();
      c = detail::policy::pick_append(plan, *w_, src, n, page.n_rows, page.n_nulls, logical, tz, d.ref(), done);
    }
    Encoding e = detail::policy::candidate(type, c);
    if (is_dict(e)) {
      if (!(done >> c & 1)) encode_dict(type, e, src, n, d, w_->enc[c]);
      if (d.fits(w_->enc[c].dict.size())) {
        const EncodedPage result = finish(page, e, w_->enc[c]);
        d.commit(w_->enc[c].dict);
        return result;
      }
      c = detail::policy::choose(plan, *w_, false);
      e = detail::policy::candidate(type, c);
    }
    if (!(done >> c & 1)) w_->cd.encode(type, e, src, n, w_->enc[c]);
    return finish(page, e, w_->enc[c]);
  }
  EncodedPage encode_fixed(const Page& page, Encoding encoding, ChunkDictionary& d, bool recount) {
    if (!is_dict(encoding)) return encode_fixed(page, encoding, recount);   // the dictionary takes no part
    const int type = check(page, recount, max_page_rows);
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    w_->cd.next_chunk_item();
    if (d.size()) d.index();
    encode_dict(type, encoding, src, n, d, w_->enc[0]);
    if (!d.fits(w_->enc[0].dict.size())) throw Error("pageencode: the page's new entries would take the dictionary past its limit");
    const EncodedPage result = finish(page, encoding, w_->enc[0]);
    d.commit(w_->enc[0].dict);
    return result;
  }
  // A Dictionary or DictionarySorted encode of the page against d (page-local while d is empty; d indexed).
  void encode_dict(int type, Encoding e, const uint8_t* src, size_t n, const ChunkDictionary& d, detail::policy::Encoded& out) {
    if (!d.size()) w_->cd.encode(type, e, src, n, out);
    else w_->cd.encode_chunk(type, e, src, n, d.m32_, d.m64_, d.size(), out);
  }

  // An RPage as a Page: no NA, the R values in place; else the validity in rbits_ and the other values in rpack_.
  // limit: the rows the call takes (checked before the values are read).
  Page from_r(const RPage& r, size_t limit) {
    if (int(r.type) > int(RType::Integer64)) throw Error("pageencode: bad R type");
    too_many(r.n_rows, limit);
    if (!r.values && r.n_rows) throw Error("pageencode: no values");
    Page p;
    p.type = physical_type(r.type); p.n_rows = r.n_rows; p.nullable = r.nullable; p.logical = r.logical; p.utc = r.utc;
    p.values = r.values;
    const size_t na = r.type == RType::Integer ? detail::rvec::count_na<0>(r.values, r.n_rows)
                    : r.type == RType::Integer64 ? detail::rvec::count_na<1>(r.values, r.n_rows)
                    : detail::rvec::count_na<2>(r.values, r.n_rows);
    if (!na) return p;
    if (!r.nullable) throw Error("pageencode: NA in a required column");
    rbits_.resize(detail::levels::bitmap_capacity(r.n_rows));
    rpack_.resize(r.n_rows);
    const size_t k = r.type == RType::Integer ? detail::rvec::pack<0>(r.values, r.n_rows, rbits_.data(), rpack_.data())
                   : r.type == RType::Integer64 ? detail::rvec::pack<1>(r.values, r.n_rows, rbits_.data(), rpack_.data())
                   : detail::rvec::pack<2>(r.values, r.n_rows, rbits_.data(), rpack_.data());
    p.values = rpack_.data(); p.validity = rbits_.data(); p.n_nulls = r.n_rows - k;
    return p;
  }

  std::unique_ptr<detail::policy::State> w_;   // large (feature scratch): kept off the stack and cheap to move
  detail::levels::Scratch ls_;
  detail::Bytes levels_;
  std::vector<uint64_t> aligned_;
  std::vector<uint8_t> rbits_;    // an RPage's validity
  std::vector<uint64_t> rpack_;   // an RPage's values without its NA rows
#if PAGEENCODE_BIG_ENDIAN
  detail::Bytes plain_le_;   // a PLAIN section, little-endian
  ByteView plain_section(const Page& page, size_t n) {
    const size_t w = value_width(page.type);
    plain_le_.resize(n * w);
    detail::reverse_each_value(plain_le_.data(), static_cast<const uint8_t*>(page.values), n, w);
    return {plain_le_.data(), plain_le_.size()};
  }
#endif

  static void too_many(size_t n_rows, size_t limit) {
    if (n_rows < limit) return;
    throw Error(limit == max_rows ? "pageencode: too many rows for a model (2^20 or more; a fixed encoding takes up to 2^31 - 1)"
                                  : "pageencode: too many rows (2^31 or more)");
  }
  // The page's type index (0 int32, 1 int64, 2 double), after every field is checked. limit: max_rows with a model,
  // max_page_rows with a fixed encoding.
  static int check(const Page& page, bool recount, size_t limit) {
    if (int(page.type) > int(PhysicalType::Double)) throw Error("pageencode: bad physical type");
    if (int(page.logical) > int(LogicalType::TimestampNanos)) throw Error("pageencode: bad logical type");
    too_many(page.n_rows, limit);
    if (page.n_nulls > page.n_rows) throw Error("pageencode: more nulls than rows");
    if (!page.values && page.n_nulls < page.n_rows) throw Error("pageencode: no values");
    if (!page.nullable && (page.validity || page.n_nulls)) throw Error("pageencode: nulls in a required column");
    if (!page.write_levels) return int(page.type);   // validity is not read: n_nulls only informs the model
    if (!page.validity) {
      if (page.n_nulls) throw Error("pageencode: nulls without a validity bitmap");
    } else if (recount && detail::levels::count_nulls(page.validity, page.n_rows) != page.n_nulls) {
      throw Error("pageencode: n_nulls does not match the validity bitmap");
    }
    return int(page.type);
  }
  // The values, aligned for their type (copied only when they are not).
  const uint8_t* aligned(const Page& page, size_t n) {
    const size_t bytes = n * value_width(page.type);
    if (!n) return reinterpret_cast<const uint8_t*>(&aligned_);   // never read: a valid pointer for the empty page
    if (reinterpret_cast<uintptr_t>(page.values) % value_width(page.type) == 0) return static_cast<const uint8_t*>(page.values);
    aligned_.resize((bytes + 7) / 8);
    std::memcpy(aligned_.data(), page.values, bytes);
    return reinterpret_cast<const uint8_t*>(aligned_.data());
  }
  EncodedPage finish(const Page& page, Encoding e, const detail::policy::Encoded& enc) {
    EncodedPage r;
    r.type = page.type; r.encoding = e; r.n_rows = page.n_rows; r.n_nulls = page.n_nulls;
    const size_t n = page.n_rows - page.n_nulls;
#if PAGEENCODE_BIG_ENDIAN
    if (e == Encoding::Plain) r.values = plain_section(page, n);
#else
    if (e == Encoding::Plain) r.values = {static_cast<const uint8_t*>(page.values), n * value_width(page.type)};
#endif
    else r.values = {enc.data.data(), enc.data.size()};
    if (e == Encoding::Dictionary || e == Encoding::DictionarySorted) r.dictionary = {enc.dict.data(), enc.dict.size()};
    if (page.nullable && page.write_levels) {
      levels_.resize(detail::page_levels::max_bytes(page.n_rows, page.n_nulls));
      const size_t got = detail::page_levels::encode(page.validity, page.n_rows, page.n_nulls, levels_.data(), ls_);
      r.levels = {levels_.data(), got};
    }
    return r;
  }
};

}  // namespace pageencode

#endif  // PAGEENCODE_ENCODER_HPP
