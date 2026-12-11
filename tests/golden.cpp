// Check encoded bytes against tests/golden.tsv for every group of types, distributions, and encodings.
#include "golden.hpp"
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: golden tests/golden.tsv\n"); return 2; }
  std::map<std::string, std::pair<int, std::string>> want;   // "type dist encoding" -> (cases, hash)
  { std::ifstream f(argv[1]); std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ss(line); std::string t, d, e, h; int c;
      std::getline(ss, t, '\t'); std::getline(ss, d, '\t'); std::getline(ss, e, '\t'); ss >> c >> h;
      want[t + " " + d + " " + e] = {c, h};
    } }
  if (want.empty()) { std::fprintf(stderr, "no golden hashes in %s\n", argv[1]); return 2; }
  std::map<std::string, std::pair<int, golden::Hash>> got;
  pageencode::Encoder enc;
  enc.set_alp_enabled(true);
  golden::each_case([&](pageencode::PhysicalType t, int d, pageencode::Encoding e, const gen::TestPage& p) {
    const pageencode::EncodedPage r = enc.encode(p.page(), e);
    auto& g = got[std::string(golden::type_name(t)) + " " + gen::dist_name(d) + " " + golden::encoding_name(e)];
    g.first++; g.second.bytes(r.values.data, r.values.size); g.second.bytes(r.dictionary.data, r.dictionary.size); g.second.bytes(r.levels.data, r.levels.size);
  });
  int bad = 0;
  for (const auto& [k, g] : got) {
    char h[17]; std::snprintf(h, sizeof h, "%llx", (unsigned long long)g.second.h);
    const auto it = want.find(k);
    if (it == want.end() || it->second.first != g.first || it->second.second != h) { std::fprintf(stderr, "FAIL golden: %s\n", k.c_str()); bad++; }
  }
  if (got.size() != want.size()) { std::fprintf(stderr, "FAIL golden: %zu groups, %zu expected\n", got.size(), want.size()); bad++; }
  std::printf("golden: %zu groups, %d differ\n", got.size(), bad);
  return bad ? 1 : 0;
}
