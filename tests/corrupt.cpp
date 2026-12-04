// Corrupt input: the decoder and the model loader must either succeed or throw pageencode::Error, never crash, read
// out of bounds or allocate beyond their caps. Run under AddressSanitizer and UndefinedBehaviorSanitizer (make
// sanitize). Valid encoded pages and model files are truncated at every length (small ones), have bytes flipped at
// random, and get wrong counts.        corrupt [MODEL_FILE ...]
#include "gen.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>

using namespace pageencode;

static size_t ok = 0, rejected = 0;

// Decode e with its sections replaced by (values, dictionary, levels) copies, into exact-size outputs.
static void try_decode(EncodedPage e, std::vector<uint8_t> v, std::vector<uint8_t> d, std::vector<uint8_t> l) {
  e.values = {v.data(), v.size()}; e.dictionary = {d.data(), d.size()}; e.levels = {l.data(), l.size()};
  if (e.n_rows >= max_rows || e.n_nulls > e.n_rows) { e.n_rows = 10; e.n_nulls = 0; }   // the caller sizes outputs from these
  std::vector<uint8_t> out((e.n_rows - e.n_nulls) * value_width(e.type)), validity(Decoder::validity_bytes(e.n_rows));
  Decoder dec;
  try { dec.decode(e, out.data(), validity.data()); ok++; } catch (const Error&) { rejected++; }
}

static std::vector<uint8_t> copy(ByteView b) { return std::vector<uint8_t>(b.data, b.data + b.size); }

// A one-candidate model exercises padding that a five-candidate fixture cannot cover.
static void check_model_prefix() {
  detail::Bytes raw(676, 0);
  std::memcpy(raw.data(), "PEMODEL\0", 8);
  auto u32 = [&](size_t offset, uint32_t value) { detail::store_le(raw.data() + offset, value); };
  u32(8, 1); u32(16, 7);
  detail::store_le(raw.data() + 20, 2.5);   // alpha
  u32(88, 1); u32(92, 1); u32(96, 1);    // lags, probe level
  u32(112, 1); u32(124, 1); u32(148, 1);  // one combined output, one candidate, one input
  detail::store_le(raw.data() + 512, 1.0); // active standard deviation
  // One group, one output, no features, one tree with one leaf.
  for (int v : {1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0}) detail::put_le(raw, int32_t(v));
  u32(672, uint32_t(raw.size() - 676));
  std::vector<uint8_t> frame(ZSTD_compressBound(raw.size()));
  frame.resize(ZSTD_compress(frame.data(), frame.size(), raw.data(), raw.size(), 1));
  const Model m = Model::load(frame.data(), frame.size());
  if (m.level() != 7 || m.alpha() != 2.5 || m.type() != PhysicalType::Int32) std::exit(1);

  auto must_reject = [&](size_t offset, uint8_t value) {
    auto bad = raw;
    bad[offset] = value;
    try { detail::model_file::parse_raw(bad.data(), bad.size()); }
    catch (const Error&) { return; }
    std::fprintf(stderr, "accepted invalid model field at byte %zu\n", offset);
    std::exit(1);
  };
  // Nonzero unused slots in each array, including the sign bit of an unused double.
  for (size_t offset : {132, 154, 384, 447, 527, 607, 647}) must_reject(offset, 128);
  must_reject(16, 23);     // page compression level
  must_reject(104, 1);     // trial level with an empty mask
  must_reject(108, 1);     // trial mask without a level
  must_reject(124, 2);     // duplicate candidate
  must_reject(148, 2);     // duplicate input
  must_reject(148, 111);   // input count exceeds fixed capacity
  must_reject(672, 0);     // length must account for the entire tree section
}

int main(int argc, char** argv) {
  check_model_prefix();
  std::mt19937_64 rng(7);
  Encoder enc;
  const PhysicalType types[] = {PhysicalType::Int32, PhysicalType::Int64, PhysicalType::Double};
  const size_t sizes[] = {0, 1, 33, 300, 5000};
  for (PhysicalType t : types)
    for (int d = 0; d < gen::NDIST; d++)
      for (size_t n : sizes)
        for (int nulls : {0, 1}) {
          const gen::TestPage p = gen::page(t, d, n, nulls, false, rng());
          for (int ei = 0; ei <= int(Encoding::Alp); ei++) {
            if (!applies(Encoding(ei), t)) continue;
            const EncodedPage e = enc.encode(p.page(), Encoding(ei));
            const auto v = copy(e.values), dd = copy(e.dictionary), l = copy(e.levels);
            // truncations and extensions of each section
            for (size_t k = 0; k < v.size() && k < 600; k++) try_decode(e, std::vector<uint8_t>(v.begin(), v.begin() + k), dd, l);
            for (size_t k = 0; k < dd.size() && k < 100; k++) try_decode(e, v, std::vector<uint8_t>(dd.begin(), dd.begin() + k), l);
            for (size_t k = 0; k < l.size(); k++) try_decode(e, v, dd, std::vector<uint8_t>(l.begin(), l.begin() + k));
            { auto v2 = v; v2.push_back(0); try_decode(e, v2, dd, l); }
            // random byte flips
            for (int r = 0; r < 200; r++) {
              auto v2 = v, d2 = dd, l2 = l;
              auto& s = r % 4 == 3 && !d2.empty() ? d2 : r % 4 == 2 && !l2.empty() ? l2 : v2;
              if (s.empty()) continue;
              for (int f = 0; f < 1 + int(rng() % 3); f++) s[rng() % s.size()] = uint8_t(rng());
              try_decode(e, v2, d2, l2);
            }
            // wrong counts, encodings and types
            for (int r = 0; r < 20; r++) {
              EncodedPage e2 = e;
              switch (r % 4) {
                case 0: e2.n_rows = rng() % 6000; break;
                case 1: e2.n_nulls = rng() % (e.n_rows + 2); break;
                case 2: e2.encoding = Encoding(rng() % 7); break;
                default: e2.type = PhysicalType(rng() % 4); break;
              }
              try_decode(e2, v, dd, l);
            }
          }
        }
  std::printf("decoder: %zu decoded, %zu rejected\n", ok, rejected);

  // model files: corrupt the decompressed contents, then compress them again so they reach the parser
  for (int a = 1; a < argc; a++) {
    std::ifstream f(argv[a], std::ios::binary);
    const std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const unsigned long long size = ZSTD_getFrameContentSize(file.data(), file.size());
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    ZSTD_decompress(raw.data(), raw.size(), file.data(), file.size());
    size_t mok = 0, mrej = 0, ran = 0;
    // a model that loads is run: a small page and a 5000-value page of its type, decoded back
    auto run = [&](const Model& m) {
      for (size_t n : {size_t(40), size_t(5000)}) {
        const uint64_t seed = rng();   // one draw per statement: the order of a call's arguments is unspecified
        const gen::TestPage p = gen::page(m.type(), int(rng() % gen::NDIST), n, 1, false, seed);
        const EncodedPage e = enc.encode(p.page(), m);
        std::vector<uint8_t> out((p.n_rows - p.n_nulls) * value_width(p.type)), validity(Decoder::validity_bytes(p.n_rows));
        Decoder().decode(e, out.data(), validity.data());
        if (!out.empty() && std::memcmp(out.data(), p.values(), out.size()) != 0) { std::printf("FAIL: corrupt model round trip\n"); std::exit(1); }
        ran++;
      }
    };
    auto try_load = [&](const std::vector<uint8_t>& r) {
      std::vector<uint8_t> z(ZSTD_compressBound(r.size()));
      z.resize(ZSTD_compress(z.data(), z.size(), r.data(), r.size(), 1));
      bool loaded = false;
      try { const Model m = Model::load(z.data(), z.size()); loaded = true; mok++; run(m); }
      catch (const Error&) { if (!loaded) mrej++; else throw; }
    };
    for (size_t k = 0; k < raw.size(); k += 1 + raw.size() / 400) try_load(std::vector<uint8_t>(raw.begin(), raw.begin() + k));
    for (int r = 0; r < 2000; r++) {
      auto r2 = raw;
      // flips mostly in the header, genome and policy (the first 2 KB), some anywhere
      const size_t span = r % 4 ? std::min<size_t>(r2.size(), 2048) : r2.size();
      for (int fl = 0; fl < 1 + int(rng() % 2); fl++) r2[rng() % span] = uint8_t(rng());
      try_load(r2);
    }
    for (size_t k = 0; k < file.size(); k += 1 + file.size() / 200) {   // the compressed file itself, truncated
      try { (void)Model::load(file.data(), k); mok++; } catch (const Error&) { mrej++; }
    }
    std::printf("%s: %zu loaded (%zu pages run), %zu rejected\n", argv[a], mok, ran, mrej);
  }
  std::printf("ok\n");
  return 0;
}
