// Seed corpora for the fuzz targets: seeds DIR [MODEL_FILE ...] writes DIR/{decode,roundtrip,encode,model,chunk,rvector,streams}/.
#include "../gen.hpp"
#include "../arrow_delta_fixture.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
using namespace pageencode;
static void put(std::vector<uint8_t>& o, uint64_t v, int bytes) { for (int i = 0; i < bytes; i++) o.push_back(uint8_t(v >> (8 * i))); }
static void write(const std::string& path, const std::vector<uint8_t>& b) { std::ofstream(path, std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size()); }
int main(int argc, char** argv) {
  const std::string dir = argv[1]; Encoder enc; int k = 0;
  enc.set_alp_enabled(true);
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
      // rvector: a round trip (NA from the values every other page), and the sections as untrusted input
      const int rt = t == 0 ? 0 : t == 1 ? 2 : 1;   // Int32 Integer, Int64 Integer64, Double Real
      std::vector<uint8_t> rv; put(rv, 0, 1); put(rv, rt, 1); put(rv, ei, 1); put(rv, (k & 1) ? 4 : 0, 1);
      rv.insert(rv.end(), p.values(), p.values() + (p.n_rows - p.n_nulls) * value_width(PhysicalType(t)));
      write(dir + "/rvector/r" + std::to_string(k) + "_" + std::to_string(ei), rv);
      std::vector<uint8_t> rs; put(rs, 1, 1); put(rs, rt, 1); put(rs, ei, 1); put(rs, e.n_rows, 3); put(rs, e.n_nulls, 3);
      put(rs, e.dictionary.size, 2); put(rs, e.levels.size, 2); put(rs, (k & 3) == 2 && ei == 0 && !e.n_nulls ? 2 : 0, 1);
      rs.insert(rs.end(), e.dictionary.data, e.dictionary.data + e.dictionary.size); rs.insert(rs.end(), e.levels.data, e.levels.data + e.levels.size);
      rs.insert(rs.end(), e.values.data, e.values.data + e.values.size);
      write(dir + "/rvector/s" + std::to_string(k) + "_" + std::to_string(ei), rs);
    }
    std::vector<uint8_t> m; put(m, uint64_t(k), 1); put(m, nulls, 1); m.insert(m.end(), p.values(), p.values() + (p.n_rows - p.n_nulls) * value_width(PhysicalType(t)));
    write(dir + "/encode/" + std::to_string(k), m);
  }
  std::vector<uint8_t> arrow_page;
  put(arrow_page, unsigned(PhysicalType::Int64), 1);
  put(arrow_page, unsigned(Encoding::DeltaBinaryPacked), 1);
  put(arrow_page, 0, 1);
  put(arrow_page, 75, 3);
  put(arrow_page, 0, 3); // no nulls, dictionary or levels
  put(arrow_page, 0, 2);
  put(arrow_page, 0, 2);
  arrow_page.insert(arrow_page.end(), std::begin(arrow_delta_int64), std::end(arrow_delta_int64));
  write(dir + "/decode/arrow-int64-delta", arrow_page);
  // chunk: 1-4 pages of one type (distributions and sizes vary), mixed encodings with dictionaries and model picks
  int c = 0;
  for (int t = 0; t < 3; t++) for (int combo = 0; combo < 24; combo++) {
    const int pages = 1 + combo % 4;
    std::vector<uint8_t> s; put(s, t, 1); put(s, pages - 1, 1); put(s, combo % 3 == 2 ? 128 + 40 * (combo % 4) : 0, 1);   // some small limits
    for (int q = 0; q < pages; q++) {
      const gen::TestPage p = gen::page(PhysicalType(t), (combo + q) % gen::NDIST, q % 2 ? 2000 : 300, 0, false, uint64_t(1000 + ++c));
      const int enc = (combo + 3 * q) % 8;   // 3, 4: dictionaries; 6, 7: a model, when given
      const size_t n = p.n_rows - p.n_nulls;
      put(s, enc, 1); put(s, (combo >> 2) & 1, 1); put(s, n, 2);
      s.insert(s.end(), p.values(), p.values() + n * value_width(PhysicalType(t)));
    }
    write(dir + "/chunk/" + std::to_string(c), s);
  }
  for (unsigned mode = 0; mode < 3; ++mode) {
    for (unsigned width : {0u, 1u, 7u, 8u, 16u, 31u, 32u}) {
      std::vector<uint8_t> seed{uint8_t(mode), uint8_t(width)};
      for (unsigned i = 0; i < 520; ++i) seed.push_back(i < 256 ? 0 : uint8_t(i));
      write(dir + "/streams/" + std::to_string(mode) + "_" + std::to_string(width), seed);
    }
  }
  for (int a = 2; a < argc; a++) {   // models: both the stored frame and the contents
    std::ifstream f(argv[a], std::ios::binary); const std::vector<uint8_t> z((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto size = ZSTD_getFrameContentSize(z.data(), z.size());
    if (size > detail::model_file::max_decompressed) {
      std::fprintf(stderr, "invalid seed model: %s\n", argv[a]);
      return 1;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    if (ZSTD_decompress(raw.data(), raw.size(), z.data(), z.size()) != size) return 1;
    write(dir + "/model/frame-" + std::to_string(a), z);
    write(dir + "/model/" + std::to_string(a), raw);
  }
  std::printf("seeds written to %s\n", dir.c_str());
  return 0;
}
