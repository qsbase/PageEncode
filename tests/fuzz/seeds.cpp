// Seed corpora for the fuzz targets: seeds DIR [MODEL_FILE ...] writes DIR/{decode,roundtrip,encode,model,chunk}/.
#include "../gen.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
using namespace pageencode;
static void put(std::vector<uint8_t>& o, uint64_t v, int bytes) { for (int i = 0; i < bytes; i++) o.push_back(uint8_t(v >> (8 * i))); }
static void write(const std::string& path, const std::vector<uint8_t>& b) { std::ofstream(path, std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size()); }
int main(int argc, char** argv) {
  const std::string dir = argv[1]; Encoder enc; int k = 0;
  for (int t = 0; t < 3; t++) for (int d = 0; d < gen::NDIST; d++) for (size_t n : {size_t(0), size_t(5), size_t(100), size_t(2000)}) for (int nulls : {0, 1}) {
    const gen::TestPage p = gen::page(PhysicalType(t), d, n, nulls, false, uint64_t(++k));
    for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
      if (!applies(Encoding(ei), PhysicalType(t))) continue;
      const EncodedPage e = enc.encode(p.page(), Encoding(ei));
      if (e.dictionary.size > 65535 || e.levels.size > 65535) continue;
      std::vector<uint8_t> s; put(s, t, 1); put(s, ei, 1); put(s, 0, 1); put(s, e.n_rows, 3); put(s, e.n_nulls, 3);
      put(s, e.dictionary.size, 2); put(s, e.levels.size, 2);
      s.insert(s.end(), e.dictionary.data, e.dictionary.data + e.dictionary.size); s.insert(s.end(), e.levels.data, e.levels.data + e.levels.size);
      s.insert(s.end(), e.values.data, e.values.data + e.values.size);
      write(dir + "/decode/" + std::to_string(k) + "_" + std::to_string(ei), s);
      std::vector<uint8_t> r; put(r, t, 1); put(r, ei, 1); put(r, 0, 1); r.insert(r.end(), p.values(), p.values() + (p.n_rows - p.n_nulls) * value_width(PhysicalType(t)));
      write(dir + "/roundtrip/" + std::to_string(k) + "_" + std::to_string(ei), r);
    }
    std::vector<uint8_t> m; put(m, uint64_t(k), 1); put(m, nulls, 1); m.insert(m.end(), p.values(), p.values() + (p.n_rows - p.n_nulls) * value_width(PhysicalType(t)));
    write(dir + "/encode/" + std::to_string(k), m);
  }
  // chunk: 1-4 pages of one type (distributions and sizes vary), mixed encodings with dictionaries and model picks
  int c = 0;
  for (int t = 0; t < 3; t++) for (int combo = 0; combo < 24; combo++) {
    const int pages = 1 + combo % 4;
    std::vector<uint8_t> s; put(s, t, 1); put(s, pages - 1, 1);
    for (int q = 0; q < pages; q++) {
      const gen::TestPage p = gen::page(PhysicalType(t), (combo + q) % gen::NDIST, q % 2 ? 2000 : 300, 0, false, uint64_t(1000 + ++c));
      const int enc = (combo + 3 * q) % 8;   // 3, 4: dictionaries; 6, 7: a model, when given
      const size_t n = p.n_rows - p.n_nulls;
      put(s, enc, 1); put(s, (combo >> 2) & 1, 1); put(s, n, 2);
      s.insert(s.end(), p.values(), p.values() + n * value_width(PhysicalType(t)));
    }
    write(dir + "/chunk/" + std::to_string(c), s);
  }
  for (int a = 2; a < argc; a++) {   // models: decompressed
    std::ifstream f(argv[a], std::ios::binary); const std::vector<uint8_t> z((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<uint8_t> raw(size_t(ZSTD_getFrameContentSize(z.data(), z.size())));
    ZSTD_decompress(raw.data(), raw.size(), z.data(), z.size());
    write(dir + "/model/" + std::to_string(a), raw);
  }
  std::printf("seeds written to %s\n", dir.c_str());
  return 0;
}
