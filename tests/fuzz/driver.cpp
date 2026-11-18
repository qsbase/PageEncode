// A stand-in for libFuzzer where it is unavailable (no compiler-rt): links with one fuzz target, runs each seed file
// once, then randomly mutated seeds (byte flips, inserts, deletions, truncation, splices). Not coverage-guided: it
// exercises the target under the sanitizers, it does not replace a libFuzzer run.
//   driver ITERATIONS RNG_SEED [SEED_FILE_OR_DIR ...]
// Deterministic for given arguments: rerunning them reproduces a failure.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);
extern "C" __attribute__((weak)) int LLVMFuzzerInitialize(int* argc, char*** argv);

static std::vector<uint8_t> read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "driver ITERATIONS RNG_SEED [SEED_FILE_OR_DIR ...]\n"); return 2; }
  if (LLVMFuzzerInitialize) LLVMFuzzerInitialize(&argc, &argv);
  const long iterations = std::atol(argv[1]);
  std::mt19937_64 rng(std::strtoull(argv[2], nullptr, 10));
  std::vector<std::vector<uint8_t>> seeds;
  for (int a = 3; a < argc; a++) {
    const std::filesystem::path p(argv[a]);
    if (std::filesystem::is_directory(p)) {
      for (const auto& e : std::filesystem::directory_iterator(p)) if (e.is_regular_file()) seeds.push_back(read_file(e.path()));
    } else seeds.push_back(read_file(p));
  }
  for (const auto& s : seeds) LLVMFuzzerTestOneInput(s.data(), s.size());
  std::fprintf(stderr, "%zu seeds ok\n", seeds.size());
  auto below = [&](size_t n) { return n ? size_t(rng() % n) : size_t(0); };
  for (long i = 0; i < iterations; i++) {
    std::vector<uint8_t> x = seeds.empty() ? std::vector<uint8_t>() : seeds[below(seeds.size())];
    const int edits = 1 + int(below(8));
    for (int k = 0; k < edits; k++) {
      switch (below(5)) {
        case 0: if (!x.empty()) x[below(x.size())] = uint8_t(rng()); break;                                    // flip
        case 1: x.insert(x.begin() + long(below(x.size() + 1)), uint8_t(rng())); break;                       // insert
        case 2: if (!x.empty()) x.erase(x.begin() + long(below(x.size()))); break;                             // delete
        case 3: if (!x.empty()) x.resize(below(x.size())); break;                                              // truncate
        default:                                                                                               // splice
          if (!seeds.empty()) {
            const auto& o = seeds[below(seeds.size())];
            const size_t at = below(x.size() + 1), from = below(o.size() + 1), len = below(o.size() - from + 1);
            x.insert(x.begin() + long(at), o.begin() + long(from), o.begin() + long(from + len));
          }
      }
    }
    if (x.size() > (1u << 20)) x.resize(1u << 20);
    LLVMFuzzerTestOneInput(x.data(), x.size());
    if ((i + 1) % 2000 == 0) std::fprintf(stderr, "%ld inputs ok\n", i + 1);
  }
  std::fprintf(stderr, "done: %zu seeds, %ld mutated inputs\n", seeds.size(), iterations);
  return 0;
}
