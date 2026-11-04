// Encoder: a page's values and definition levels, in the model's pick or a given encoding. See docs/API.md.
#pragma once
#include "types.hpp"
#include "model.hpp"
#include "detail/levels.hpp"
#include "detail/policy.hpp"
#include <memory>

namespace pageencode {

class Encoder {
 public:
  Encoder() : w_(std::make_unique<detail::policy::State>()) {}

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

  // The page's type index (0 int32, 1 int64, 2 double), after every field is checked.
  static int check(const Page& page) {
    if (int(page.type) > int(PhysicalType::Double)) throw Error("pageencode: bad physical type");
    if (int(page.logical) > int(LogicalType::TimestampNanos)) throw Error("pageencode: bad logical type");
    if (page.n_rows >= max_rows) throw Error("pageencode: too many rows");
    if (page.n_nulls > page.n_rows) throw Error("pageencode: more nulls than rows");
    if (!page.values && page.n_nulls < page.n_rows) throw Error("pageencode: no values");
    if (!page.nullable && (page.validity || page.n_nulls)) throw Error("pageencode: nulls in a required column");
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
    if (e == Encoding::Plain) r.values = {static_cast<const uint8_t*>(page.values), n * value_width(page.type)};
    else r.values = {enc.data.data(), enc.data.size()};
    if (e == Encoding::Dictionary || e == Encoding::DictionarySorted) r.dictionary = {enc.dict.data(), enc.dict.size()};
    if (page.nullable) {
      levels_.resize(detail::levels::max_bytes(page.n_rows));
      const size_t got = detail::levels::encode_levels(page.validity, page.n_rows, page.n_nulls, levels_.data(), ls_);
      r.levels = {levels_.data(), got};
    }
    return r;
  }
};

}  // namespace pageencode
