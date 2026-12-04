// Exercise both layers of a model file. Raw PEMODEL seeds reach the policy and trees directly.
// Framed seeds go through the same zstd and model parsers as Model::load. Run each accepted plan on two pages.
#include "input.hpp"
#include <cstdlib>
using namespace pageencode;
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  detail::model_file::Contents c;
  try {
    if (size >= 8 && std::memcmp(data, "PEMODEL\0", 8) == 0)
      c = detail::model_file::parse_raw(data, size);
    else
      c = detail::model_file::parse(data, size);
  } catch (const Error&) { return 0; }
  detail::policy::State st;
  const int type = c.plan.type; const size_t w = type == 0 ? 4 : 8;
  for (size_t n : {size_t(40), size_t(3000)}) {
    std::vector<uint8_t> v(n * w);
    for (size_t i = 0; i < v.size(); i++) v[i] = uint8_t((i * 2654435761u) >> (i % 13));
    unsigned done = 0;
    const int pick = detail::policy::pick(c.plan, st, v.data(), n, n, 0, 0, 0, done);
    if (pick < 0 || pick >= detail::policy::NCAND) std::abort();
  }
  return 0;
}
