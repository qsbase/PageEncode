// Encoder: a page's values and definition levels, in the model's pick or a given encoding. See docs/API.md.
#pragma once
#include "types.hpp"
#include "model.hpp"
#include "detail/levels.hpp"
#include "detail/policy.hpp"
#include <memory>

namespace pageencode {

// A column chunk's dictionary. Parquet allows one dictionary page per column chunk, so the pages of a chunk that are
// dictionary-encoded share it. Encoding a page with it (Encoder::encode(page, ..., dictionary)) appends the page's
// values the dictionary does not hold yet, in the page's order (first occurrence for Dictionary, ascending for
// DictionarySorted), and gives the page ids into the whole dictionary. Ids already given out never change, so pages
// are final when encoded. One per chunk being written; clear() or reset() starts the next chunk.
class ChunkDictionary {
 public:
  // limit: the dictionary's largest size in bytes; at most max_bytes (smaller ones are for tests).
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

  // Parquet stores page sizes as 32-bit: a page whose values could grow the dictionary past the limit is not
  // dictionary-encoded (it falls back to Plain).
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

  // The same with a column chunk's dictionary: a Dictionary or DictionarySorted page indexes `dictionary`, and the
  // result's `dictionary` holds only the entries this page appended (valid until the dictionary next changes). Decode
  // such a page with the whole dictionary (dictionary.values()). The first dictionary-encoded page of a chunk gives the
  // same bytes as encode(page, ...) without one. The model picks as without one: on the page alone.
  EncodedPage encode(const Page& page, const Model& model, ChunkDictionary& dictionary) {
    if (page.type != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    return to_chunk(page, encode(page, model), dictionary);
  }
  EncodedPage encode(const Page& page, Encoding encoding, ChunkDictionary& dictionary) {
    if (page.type != dictionary.type()) throw Error("pageencode: the dictionary is for another physical type");
    return to_chunk(page, encode(page, encoding), dictionary);
  }

  // The model picks the encoding.
  EncodedPage encode(const Page& page, const Model& model) {
    const auto& plan = model.c_->plan;
    const int type = check(page);
    if (type != plan.type) throw Error("pageencode: the model is for another physical type");
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    unsigned done = 0;
    const int c = detail::policy::pick(plan, *w_, src, n, page.n_rows, page.n_nulls, int(page.logical), page.utc ? 1 : 0, done);
    const Encoding e = detail::policy::candidate(type, c);
    if (!(done >> c & 1)) w_->cd.encode(type, e, src, n, w_->enc[c]);
    return finish(page, e, w_->enc[c]);
  }

  // A fixed encoding.
  EncodedPage encode(const Page& page, Encoding encoding) {
    const int type = check(page);
    if (int(encoding) > int(Encoding::Alp) || !applies(encoding, page.type)) throw Error("pageencode: the encoding does not apply to the type");
    const size_t n = page.n_rows - page.n_nulls;
    const uint8_t* src = aligned(page, n);
    w_->cd.next_item();
    w_->cd.encode(type, encoding, src, n, w_->enc[0]);
    return finish(page, encoding, w_->enc[0]);
  }

 private:
  std::unique_ptr<detail::policy::State> w_;   // large (feature scratch): kept off the stack and cheap to move
  detail::levels::Scratch ls_;
  detail::Bytes levels_;
  std::vector<uint64_t> aligned_;
  // chunk dictionaries: page-local id -> chunk id, the page's chunk ids, its value section, and scratch for a reorder
  std::vector<uint32_t> remap_, ids_;
  detail::Bytes chunk_values_, reorder_data_, reorder_dict_;
#if PAGEENCODE_BIG_ENDIAN
  detail::Bytes plain_le_, dict_le_;   // a PLAIN section and a chunk page's new entries, little-endian
  ByteView plain_section(const Page& page, size_t n) {
    const size_t w = value_width(page.type);
    plain_le_.resize(n * w);
    detail::reverse_each_value(plain_le_.data(), static_cast<const uint8_t*>(page.values), n, w);
    return {plain_le_.data(), plain_le_.size()};
  }
#endif

  // A page-local dictionary encoding (r) rewritten against the chunk's dictionary.
  EncodedPage to_chunk(const Page& page, EncodedPage r, ChunkDictionary& d) {
    if (r.encoding != Encoding::Dictionary && r.encoding != Encoding::DictionarySorted) return r;
    const bool sorted = r.encoding == Encoding::DictionarySorted;
    const size_t n = page.n_rows - page.n_nulls;
    if (page.type == PhysicalType::Int32) return append(page, r, d, w_->cd.d32, d.m32_, d.v32_, sorted, false, n);
    return append(page, r, d, w_->cd.d64, d.m64_, d.v64_, sorted, page.type == PhysicalType::Double, n);
  }
  template <class U>
  EncodedPage append(const Page& page, EncodedPage r, ChunkDictionary& d, detail::codec::DictScratch<U>& s,
                     detail::codec::IdMap<U>& map, std::vector<U>& values, bool sorted, bool is_float, size_t n) {
    const size_t before = values.size(), ndv = r.dictionary.size / sizeof(U);
    // Conservative: as if every distinct value of the page were new.
    if (ndv > (d.limit_ - before * sizeof(U)) / sizeof(U)) {
      r.encoding = Encoding::Plain;   // past the dictionary's limit: not dictionary-encoded
#if PAGEENCODE_BIG_ENDIAN
      r.values = plain_section(page, n);
#else
      r.values = {static_cast<const uint8_t*>(page.values), n * sizeof(U)};
#endif
      r.dictionary = {};
      return r;
    }
    values.reserve(before + ndv);   // nothing below allocates for `values`: it never holds an entry the map lacks
    if (!before) {
      // The chunk's first dictionary page: its page-local encoding is already right (ids 0..ndv-1 into its own
      // values, in the order picked), so keep it and append its dictionary as it is.
      for (size_t j = 0; j < ndv; ++j) {
#if PAGEENCODE_BIG_ENDIAN
        const U v = detail::load_le<U>(r.dictionary.data + j * sizeof(U));
#else
        U v;
        std::memcpy(&v, r.dictionary.data + j * sizeof(U), sizeof(U));
#endif
        values.push_back(v);
        d.note_order(v, is_float, j == 0);
      }
      return r;
    }
    // The scratch holds this page's dictionary (the pick's encode, or a trial of either dictionary encoding), maybe
    // in the other order: bring it to the order picked.
    if ((sorted && !s.sorted && s.values.size() > 1) || (!sorted && s.sorted))
      detail::codec::dict_finish(n, sorted, is_float, s, reorder_data_, reorder_dict_);
    // The map holds every entry, with room for this page's without growing (grown 2x to amortize).
    const size_t room = before + ndv;
    if (d.indexed_ != before || map.load_factor(map.mask + 1) * room > map.mask + 1) {
      d.indexed_ = 0;
      map.reset(2 * room);
      bool inserted;
      for (size_t i = 0; i < before; ++i) map.find_or_insert(values[i], int32_t(i), inserted);
      d.indexed_ = before;
    }
    remap_.resize(ndv);
    for (size_t j = 0; j < ndv; ++j) {
      bool inserted;
      const int32_t id = map.find_or_insert(s.values[j], int32_t(values.size()), inserted);
      if (inserted) {
        values.push_back(s.values[j]);
        d.note_order(s.values[j], is_float, false);
      }
      remap_[j] = uint32_t(id);
    }
    d.indexed_ = values.size();
    ids_.resize(n);
    uint32_t top = 0;
    for (size_t i = 0; i < n; ++i) {
      ids_[i] = remap_[s.idx[i]];
      top = std::max(top, ids_[i]);
    }
    // The width covers the largest id this page uses.
    const int w = detail::codec::bits_for(top);
    chunk_values_.clear();
    chunk_values_.push_back(uint8_t(w));
    detail::codec::hybrid_encode(ids_.data(), n, w, chunk_values_);
    r.values = {chunk_values_.data(), chunk_values_.size()};
#if PAGEENCODE_BIG_ENDIAN
    dict_le_.resize((values.size() - before) * sizeof(U));
    detail::copy_to_le(dict_le_.data(), values.data() + before, values.size() - before);
    r.dictionary = {dict_le_.data(), dict_le_.size()};
#else
    r.dictionary = {reinterpret_cast<const uint8_t*>(values.data() + before), (values.size() - before) * sizeof(U)};
#endif
    return r;
  }

  // The page's type index (0 int32, 1 int64, 2 double), after every field is checked.
  static int check(const Page& page) {
    if (int(page.type) > int(PhysicalType::Double)) throw Error("pageencode: bad physical type");
    if (int(page.logical) > int(LogicalType::TimestampNanos)) throw Error("pageencode: bad logical type");
    if (page.n_rows >= max_rows) throw Error("pageencode: too many rows");
    if (page.n_nulls > page.n_rows) throw Error("pageencode: more nulls than rows");
    if (!page.values && page.n_nulls < page.n_rows) throw Error("pageencode: no values");
    if (!page.nullable && (page.validity || page.n_nulls)) throw Error("pageencode: nulls in a required column");
    if (!page.write_levels) return int(page.type);   // validity is not read: n_nulls only informs the model
    if (!page.validity) {
      if (page.n_nulls) throw Error("pageencode: nulls without a validity bitmap");
    } else if (detail::levels::count_nulls(page.validity, page.n_rows) != page.n_nulls) {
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
      levels_.resize(detail::levels::max_bytes(page.n_rows));
      const size_t got = detail::levels::encode_levels(page.validity, page.n_rows, page.n_nulls, levels_.data(), ls_);
      r.levels = {levels_.data(), got};
    }
    return r;
  }
};

}  // namespace pageencode
