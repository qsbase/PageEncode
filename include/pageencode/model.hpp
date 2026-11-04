// Model: an encoding selector for one physical type, loaded from a model file. See docs/API.md.
#pragma once
#include "types.hpp"
#include "detail/model_file.hpp"
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace pageencode {

class Encoder;

class Model {
 public:
  // A model file's bytes; copies what it needs.
  static Model load(const uint8_t* p, size_t n) { return Model(detail::model_file::parse(p, n)); }
  static Model load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw Error("pageencode: cannot open model file " + path);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) throw Error("pageencode: cannot read model file " + path);
    return load(b.data(), b.size());
  }

  PhysicalType type() const { return PhysicalType(c_->plan.type); }
  // ns per byte: the time + alpha x bytes trade-off used by the model
  double alpha() const { return c_->plan.pol.alpha; }
  const std::string& metadata() const { return c_->metadata; }

 private:
  friend class Encoder;
  explicit Model(detail::model_file::Contents c) : c_(std::make_shared<const detail::model_file::Contents>(std::move(c))) {}
  // immutable once loaded: copies share it
  std::shared_ptr<const detail::model_file::Contents> c_;
};

}  // namespace pageencode
