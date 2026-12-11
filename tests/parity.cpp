// Picks, model inputs and features, as numbers, for generated pages and the model files given. Per model: for every
// genome scheme, every feature (all of them, not only the model's) on each page's sample, as float bit patterns; then,
// with --pick, one line per page with the pick and every model input (header: each input's kind, m metadata, e ENC
// encoded bytes, d ENC dictionary bytes, t TRIAL stored bytes, f feature slot). Not a pass/fail test: run it on two
// targets (make parity, make parity-s390x) and diff the outputs; equal output means equal features, inputs and picks.
//   parity [--pick] MODEL_FILE ...
#include "gen.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace pageencode;

int main(int argc, char** argv) {
  int a = 1; bool picks = false;
  if (a < argc && std::string(argv[a]) == "--pick") { picks = true; a++; }
  if (a >= argc) { std::fprintf(stderr, "usage: parity [--pick] MODEL_FILE ...\n"); return 2; }
  detail::policy::State st;
  st.alp_enabled = true;   // compare unrestricted model picks
  for (; a < argc; a++) {
    std::ifstream f(argv[a], std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const detail::model_file::Contents c = detail::model_file::parse(bytes.data(), bytes.size());
    const auto& plan = c.plan;
    const PhysicalType type = PhysicalType(plan.type);
    const char* kinds = "medtf";
    std::string head;
    for (int j = 0; j < plan.pol.ncol; j++) {
      const auto [kind, arg] = plan.pol.src[size_t(j)];
      head += " "; head += kinds[kind]; head += std::to_string(arg);
    }
    std::printf("model %s columns%s\n", argv[a], head.c_str());
    const auto& G = plan.G;
    auto pages = [&](auto&& f) {
      int page_no = 0;
      for (int d = 0; d < gen::NDIST; d++)
        for (size_t n_rows : {size_t(1000), size_t(4096), size_t(70000)})
          for (int nulls : {0, 1}) f(page_no++, gen::page(type, d, n_rows, nulls, false, uint64_t(1000 * d + n_rows + nulls)));
    };
    for (int k = 0; k < 3; k++) {   // every feature, at each scheme's sample size, layout and distinct cap
      const auto& sc = G.sc[k];
      if (!sc.mask) continue;
      const auto k32 = detail::feat::resolve<uint32_t>(detail::feat::M_ALL);
      const auto k64 = detail::feat::resolve<uint64_t>(detail::feat::M_ALL);
      pages([&](int page_no, const gen::TestPage& p) {
        float out[detail::feat::NOUT];
        std::fill(out, out + detail::feat::NOUT, detail::feat::NA);
        const size_t n = p.n_rows - p.n_nulls;
        if (type == PhysicalType::Int32) {
          st.m32[k].take((const uint32_t*)p.values(), n, sc.S, sc.L);
          k32(st.m32[k].x, st.m32[k].n, false, sc.K, G.lagv, G.lagd, G.plevel, st.s32, out, detail::feat::M_ALL);
        } else {
          st.m64[k].take((const uint64_t*)p.values(), n, sc.S, sc.L);
          k64(st.m64[k].x, st.m64[k].n, type == PhysicalType::Double, sc.K, G.lagv, G.lagd, G.plevel, st.s64, out, detail::feat::M_ALL);
        }
        std::printf("scheme %d page %d", k, page_no);
        for (int f = 0, o = 0; f < detail::feat::NFEAT; f++) {
          std::printf(" f%d:", f);
          for (int j = 0; j < detail::feat::NSLOT[f]; j++, o++) { uint32_t u; std::memcpy(&u, &out[o], 4); std::printf("%s%08x", j ? "," : "", u); }
        }
        std::printf("\n");
      });
    }
    if (!picks) continue;
    int page_no = 0;
    for (int d = 0; d < gen::NDIST; d++)
      for (size_t n_rows : {size_t(1000), size_t(4096), size_t(70000)})
        for (int nulls : {0, 1}) {
          const gen::TestPage p = gen::page(type, d, n_rows, nulls, false, uint64_t(1000 * d + n_rows + nulls));
          const size_t n = p.n_rows - p.n_nulls;
          unsigned done = 0;
          const int pick = detail::policy::pick(plan, st, p.values(), n, p.n_rows, p.n_nulls, 0, 0, done);
          std::printf("page %d pick %d", page_no++, pick);
          for (int j = 0; j < plan.pol.ncol; j++) {
            uint32_t u; std::memcpy(&u, &st.x[size_t(j)], 4);
            std::printf(" %08x", u);
          }
          std::printf("\n");
        }
  }
  return 0;
}
