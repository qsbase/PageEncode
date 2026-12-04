// The feature library: a page's features, computed on samples of it. A genome assigns each feature to one of up to
// three schemes (a sample: size, layout, distinct cap); each feature is off or assigned to one scheme. Within a
// scheme each family the mask needs runs as its own tight pass (byte histograms, delta stream and its histograms, value
// table, delta table, ...), then each feature is finished from it. The mask is checked at run time, once per family;
// the value- and delta-table passes, the hot ones, come in versions without the counters a mask does not need, and
// resolve() picks those versions (and the AVX2 or plain kernel) once, when a model is loaded.
//
// Values are the page's non-null values: uint32 (int32) or uint64 (int64, float64 bit patterns).
// DICT probes use the codec's rounded ID widths. In append mode the dictionary features use the chunk dictionary.
#ifndef PAGEENCODE_DETAIL_FEATURES_HPP
#define PAGEENCODE_DETAIL_FEATURES_HPP
#include "model_zstd.hpp"
#include "common.hpp"
#include "codec/bss.hpp"
#include "codec/dbp.hpp"
#include "codec/dict.hpp"
#include "codec/rle_bit_packed.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace pageencode {
namespace detail {
namespace feat {

constexpr float NA = std::numeric_limits<float>::quiet_NaN();

// ------------------------------------------------------------------ features (switches) and their output slots
enum Feat : int {
  PL_SUM, PL_POOL, PL_PER,          // byte-plane histograms: summary (mean/min/max entropy, constant planes), pooled, per plane
  RUNS, DSIGN, RANGE, XOR,          // neighbour statistics
  DPL_SUM, DPL_POOL, DBP, DZ2,      // delta stream: delta-plane entropies, pooled, DBP miniblock width, 2nd-difference zeros
  VDIST, VCOUNT, VREP, VDICT,       // value table: distinct, top-1 and entropy, repeat distances, DICT size estimate
  VLZ, VLZMODE,                     // value table positions: match continuation, most common repeat distance
  DLZ, DLZMODE, DDIST,              // delta table: continuation, repeat distance, distinct and entropy of deltas
  LAGV, LAGD,                       // exact-equality autocorrelation (param: max lag) on values, on deltas
  FSPEC, FINT, FEXP, ALP,           // float64: specials, integral/f32 shares, exponent/mantissa, ALP exponent search
  IWID, IDEC,                       // integers: width fits and negatives, decimal trailing zeros
  PRB_PLAIN, PRB_BSS,               // zstd of the sample (param: level), PLAIN and BSS layouts, streamed with a flush
                                    // halfway: ratio, first-half ratio, marginal bytes per raw byte of the second half
  PRB_DBP, PRB_DICT,                // the same for the DBP encoding (integers) and the DICT encoding (indices; + dict)
  NFEAT
};
constexpr int NSLOT[NFEAT] = {4, 1, 8, 2, 5, 2, 4, 3, 1, 1, 1, 2, 2, 5, 1, 3, 2, 3, 2, 2, 2, 2, 2, 2, 3, 3, 4, 1, 3, 3, 3, 4};
constexpr int slot_offset(int f) { int o = 0; for (int i = 0; i < f; i++) o += NSLOT[i]; return o; }
constexpr int NOUT = slot_offset(NFEAT);
constexpr uint64_t B(int f) { return 1ull << f; }
constexpr uint64_t M_BH = B(PL_SUM) | B(PL_POOL) | B(PL_PER);
constexpr uint64_t M_DH = B(DPL_SUM) | B(DPL_POOL);
constexpr uint64_t M_VT = B(VDIST) | B(VCOUNT) | B(VREP) | B(VDICT) | B(VLZ) | B(VLZMODE);
constexpr uint64_t M_VPOS = B(VREP) | B(VLZ) | B(VLZMODE);
constexpr uint64_t M_DT = B(DLZ) | B(DLZMODE) | B(DDIST);
constexpr uint64_t M_DELTA = M_DH | B(DBP) | B(DZ2) | M_DT | B(LAGD);
constexpr uint64_t M_FLOAT = B(FSPEC) | B(FINT) | B(FEXP) | B(ALP);
constexpr uint64_t M_INT = B(IWID) | B(IDEC);
constexpr uint64_t M_INTONLY = M_INT | B(PRB_DBP);   // features that only apply to integer types
constexpr uint64_t M_PRB = B(PRB_PLAIN) | B(PRB_BSS) | B(PRB_DBP) | B(PRB_DICT);
constexpr uint64_t M_ALL = (1ull << NFEAT) - 1;

// ------------------------------------------------------------------ shared helpers
// c * log2(c) for counts up to 2^17 (+1), built once per process (a constant table, like the CRC table of a codec)
struct CLog { std::vector<float> t; CLog() : t((1 << 17) + 2) { t[0] = 0; for (size_t c = 1; c < t.size(); c++) t[c] = (float)(c * std::log2((double)c)); } };
inline const CLog& clog() { static CLog c; return c; }
inline float clog2(uint32_t c) { const auto& t = clog().t; return c < t.size() ? t[c] : (float)(c * std::log2((double)c)); }
// entropy (bits) of counts summing to n: log2(n) - sum(c log2 c) / n
inline float entropy(const uint32_t* c, int k, uint32_t n) {
  if (!n) return 0.f;
  // Zero counts add exactly 0, so skipping them leaves the float sum (same order) bit-identical; small samples touch
  // few of the 256 byte values, so most of the dependent adds go.
  float s = 0; for (int i = 0; i < k; i++) if (c[i]) s += clog2(c[i]);
  return std::log2((float)n) - s / n;
}
inline int bits64(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
template <class U> inline int64_t sval(U v) { return sizeof(U) == 4 ? (int64_t)(int32_t)v : (int64_t)v; }
inline uint64_t zigzag(int64_t d) { return ((uint64_t)d << 1) ^ (uint64_t)(d >> 63); }

// Hash table key -> (count, last position), reused across pages; a generation stamp marks live slots, so it is
// never cleared. Capacity: power of two >= 2 * min(cap, n). Layout (PAGEENCODE_FEAT_TABLE; outputs identical in all three):
//   2  (default) separate arrays in one block, with starts staggered by five cache lines to reduce cache set conflicts.
//   0  separate arrays, allocated apart
//   1  one packed entry per slot. The finishing scan reads only stamp and count.
#ifndef PAGEENCODE_FEAT_TABLE
#define PAGEENCODE_FEAT_TABLE 2
#endif
template <class U>
struct Table {
#if PAGEENCODE_FEAT_TABLE == 1
  struct E { U k; uint32_t c, l, s; }; std::vector<E> e;
  U& key(size_t i) { return e[i].k; } uint32_t& cnt(size_t i) { return e[i].c; } uint32_t& last(size_t i) { return e[i].l; }
  uint32_t& stamp(size_t i) { return e[i].s; } const uint32_t& stamp(size_t i) const { return e[i].s; }
  void alloc(size_t cap) { e.assign(cap, E{}); }
#elif PAGEENCODE_FEAT_TABLE == 2
  // One zeroed malloc block; each array is created in it by placement new (so every access is to an object of its
  // own type), the stamps value-initialized because they are read before they are written. Move-only.
  struct Free { void operator()(void* p) const { std::free(p); } };
  std::unique_ptr<void, Free> blk; U* k_ = nullptr; uint32_t *c_ = nullptr, *l_ = nullptr, *s_ = nullptr;
  U& key(size_t i) { return k_[i]; } uint32_t& cnt(size_t i) { return c_[i]; } uint32_t& last(size_t i) { return l_[i]; }
  uint32_t& stamp(size_t i) { return s_[i]; } const uint32_t& stamp(size_t i) const { return s_[i]; }
  void alloc(size_t cap) {
    const size_t gap = 5 * 64, kb = cap * sizeof(U) + gap, wb = cap * 4 + gap;     // array starts 5 cache lines apart (mod)
    blk.reset(std::calloc(kb + 3 * wb + 64, 1)); if (!blk) throw std::bad_alloc();
    unsigned char* p = static_cast<unsigned char*>(blk.get());
    k_ = ::new (static_cast<void*>(p)) U[cap]; c_ = ::new (static_cast<void*>(p + kb)) uint32_t[cap];
    l_ = ::new (static_cast<void*>(p + kb + wb)) uint32_t[cap]; s_ = ::new (static_cast<void*>(p + kb + 2 * wb)) uint32_t[cap]();
  }
#else
  std::vector<U> k_; std::vector<uint32_t> c_, l_, s_;
  U& key(size_t i) { return k_[i]; } uint32_t& cnt(size_t i) { return c_[i]; } uint32_t& last(size_t i) { return l_[i]; }
  uint32_t& stamp(size_t i) { return s_[i]; } const uint32_t& stamp(size_t i) const { return s_[i]; }
  void alloc(size_t cap) { k_.resize(cap); c_.resize(cap); l_.resize(cap); s_.assign(cap, 0); }
#endif
  size_t capacity = 0; uint32_t gen = 0; size_t mask = 0, size = 0; int shift = 0;
  void reset(size_t want) {
    size_t cap = 16; int bits = 4; while (cap < 2 * want) { cap <<= 1; bits++; }
    if (capacity < cap) { alloc(cap); capacity = cap; gen = 0; }
    mask = cap - 1; shift = 64 - bits; size = 0;
    if (++gen == 0) { for (size_t i = 0; i < capacity; i++) stamp(i) = 0; gen = 1; }   // the 32-bit stamp wrapped: old stamps would look live
  }
  inline size_t slot(U v) const { return (size_t)(((uint64_t)v * 0x9E3779B97F4A7C15ull) >> shift); }
  // slot of v; inserts if absent and allowed; SIZE_MAX if absent and not inserted. *fresh: inserted now.
  inline size_t find(U v, bool insert, bool* fresh) {
    size_t i = slot(v);
    while (stamp(i) == gen) { if (key(i) == v) { *fresh = false; return i; } i = (i + 1) & mask; }
    if (!insert) return SIZE_MAX;
    stamp(i) = gen; key(i) = v; cnt(i) = 0; size++; *fresh = true; return i;
  }
};

// ------------------------------------------------------------------ sampling
enum Layout : int { CH1 = 0, CH4 = 1, CH16 = 2, STRIDE = 3 };
template <class U>
struct Sample {
  const U* x; size_t n; std::vector<U> buf;
  void take(const U* data, size_t N, size_t S, int layout) {
    if (S == 0 || N <= S) { x = data; n = N; return; }
    if (layout == CH1) { x = data; n = S; return; }                  // the head: no copy
    buf.resize(S);
    if (layout == STRIDE) {
      double step = (double)N / S;
      for (size_t i = 0; i < S; i++) buf[i] = data[(size_t)(i * step)];
    } else {
      int C = layout == CH4 ? 4 : 16; size_t m = S / C;
      for (int i = 0; i < C; i++) {
        size_t st = (size_t)((double)i * (N - m) / (C - 1) + 0.5);
        std::memcpy(buf.data() + i * m, data + st, m * sizeof(U));
      }
      buf.resize(m * C);
    }
    x = buf.data(); n = buf.size();
  }
};

// ------------------------------------------------------------------ per-thread scratch
template <class U>
struct Scratch {
  Table<U> vt, dt;
  std::vector<uint32_t> vdc, vds, ddc, dds; uint32_t vgen = 0, dgen = 0;   // repeat-distance histograms (stamped)
  std::vector<U> delta;
  std::vector<uint8_t> tr;
  CCtxPtr cctx = make_cctx(); std::vector<uint8_t> zbuf;
  Bytes enc, enc2; std::vector<uint32_t> idx, remap; std::vector<U> dvals; Table<U> pt;   // probe encodings (remap: append mode)
#if PAGEENCODE_BIG_ENDIAN
  std::vector<uint8_t> le, le_dvals;   // the sample's and the probe dictionary's bytes, little-endian as stored
#endif
};

// Drive one streaming call to completion; an error or a full output buffer (neither expected: valid levels, an output
// buffer above the bound) throws instead of looping forever. Same outputs as the bare loop.
inline void zloop(ZSTD_CCtx* c, ZSTD_outBuffer* out, ZSTD_inBuffer* in, ZSTD_EndDirective e) {
  while (zcheck(ZSTD_compressStream2(c, out, in, e)) != 0)
    if (out->pos == out->size) fail("zstd: output buffer full");   // not an error to zstd: it would return > 0 forever
}
// One streaming zstd pass over src with a flush halfway: *s1 = compressed bytes after the first half (frame header
// included), *s2 = after all of it. s2 - s1 is what the second half costs with the first as history, i.e. the
// marginal rate that extrapolates to longer inputs, without compressing anything twice.
template <class U>
inline void zstream(Scratch<U>& s, const uint8_t* src, size_t len, int level, size_t* s1, size_t* s2) {
  ZSTD_CCtx_reset(s.cctx.get(), ZSTD_reset_session_and_parameters);
  ZSTD_CCtx_setParameter(s.cctx.get(), ZSTD_c_compressionLevel, level);
  ZSTD_CCtx_setPledgedSrcSize(s.cctx.get(), len);
  s.zbuf.resize(ZSTD_compressBound(len) + 64);
  ZSTD_outBuffer out{s.zbuf.data(), s.zbuf.size(), 0};
  size_t h = len / 2;
  ZSTD_inBuffer a{src, h, 0};
  zloop(s.cctx.get(), &out, &a, ZSTD_e_flush);
  *s1 = out.pos;
  ZSTD_inBuffer b{src + h, len - h, 0};
  zloop(s.cctx.get(), &out, &b, ZSTD_e_end);
  *s2 = out.pos;
  ZSTD_CCtx_reset(s.cctx.get(), ZSTD_reset_session_and_parameters);
}
// BSS: planes are laid out one after another, so the stream's second half is just the upper planes. Flush halfway
// through every plane instead: s1 = bytes for the first halves (with everything before as history), marginal = the
// second halves'. Same pass, 2W flush points.
template <class U>
inline void probe_planes(Scratch<U>& s, const uint8_t* src, size_t n, int W, int level, float* o) {
  size_t rawlen = n * W;
  if (!rawlen) { o[0] = o[1] = o[2] = NA; return; }
  ZSTD_CCtx_reset(s.cctx.get(), ZSTD_reset_session_and_parameters);
  ZSTD_CCtx_setParameter(s.cctx.get(), ZSTD_c_compressionLevel, level);
  ZSTD_CCtx_setPledgedSrcSize(s.cctx.get(), rawlen);
  s.zbuf.resize(ZSTD_compressBound(rawlen) + 64 * W + 64);
  ZSTD_outBuffer out{s.zbuf.data(), s.zbuf.size(), 0};
  size_t h = n / 2, first = 0, second = 0;
  for (int k = 0; k < W; k++) {
    size_t before = out.pos;
    ZSTD_inBuffer a{src + k * n, h, 0};
    zloop(s.cctx.get(), &out, &a, ZSTD_e_flush);
    first += out.pos - before; before = out.pos;
    ZSTD_inBuffer b{src + k * n + h, n - h, 0};
    zloop(s.cctx.get(), &out, &b, k == W - 1 ? ZSTD_e_end : ZSTD_e_flush);
    second += out.pos - before;
  }
  ZSTD_CCtx_reset(s.cctx.get(), ZSTD_reset_session_and_parameters);
  double half = h * (double)W;
  o[0] = (float)std::log2((double)out.pos / rawlen);
  o[1] = h ? (float)std::log2((double)first / half) : NA;   // one value: no first half
  o[2] = (float)std::log2(std::max<double>((double)second, 0.5) / (rawlen - half));
}

// probe outputs, relative to the sample's raw bytes: log2 ratio, log2 first-half ratio, log2 marginal bytes per raw
// byte of the second half (encoded streams are split at their byte midpoint)
template <class U>
inline void probe(Scratch<U>& s, const uint8_t* src, size_t len, size_t rawlen, int level, float* o) {
  if (!len || !rawlen) { o[0] = o[1] = o[2] = NA; return; }
  size_t s1, s2; zstream(s, src, len, level, &s1, &s2);
  double half = rawlen / 2.0;
  o[0] = (float)std::log2((double)s2 / rawlen);
  o[1] = (float)std::log2((double)s1 / half);
  o[2] = (float)std::log2(std::max<double>((double)(s2 - s1), 0.5) / (rawlen - half));
}

// The DICT probe in two steps: the sample's dictionary (s.dvals, first occurrence) and ids (s.idx); then the ids at
// width w and the dictionary's first ndv entries, compressed.
template <class U>
PAGEENCODE_INLINE void dict_probe_build(Scratch<U>& s, const U* x, size_t n) {
  s.idx.resize(n); s.dvals.clear(); s.pt.reset(n);
  for (size_t i = 0; i < n; i++) {
    if (i && x[i] == x[i - 1]) { s.idx[i] = s.idx[i - 1]; continue; }
    bool fresh; size_t k = s.pt.find(x[i], true, &fresh);
    if (fresh) { s.pt.last(k) = (uint32_t)s.dvals.size(); s.dvals.push_back(x[i]); }
    s.idx[i] = s.pt.last(k);
  }
}
template <class U>
PAGEENCODE_INLINE void dict_probe_emit(Scratch<U>& s, size_t n, int w, size_t ndv, int level, float* o) {
  s.enc.clear(); s.enc.push_back((uint8_t)w); codec::rle_bit_packed_encode(s.idx.data(), n, w, s.enc);   // the codec's DICT index stream
  // indices streamed with the halfway flush; the dictionary compressed on its own
  size_t raw = n * sizeof(U), s1, s2; double half = raw / 2.0;
  zstream(s, s.enc.data(), s.enc.size(), level, &s1, &s2);
  double zd = 0;
#if PAGEENCODE_BIG_ENDIAN
  if (ndv) {
    s.le_dvals.resize(ndv * sizeof(U)); copy_to_le(s.le_dvals.data(), s.dvals.data(), ndv);
    s.zbuf.resize(ZSTD_compressBound(ndv * sizeof(U))); zd = (double)zcheck(ZSTD_compressCCtx(s.cctx.get(), s.zbuf.data(), s.zbuf.size(), s.le_dvals.data(), ndv * sizeof(U), level));
  }
#else
  if (ndv) { s.zbuf.resize(ZSTD_compressBound(ndv * sizeof(U))); zd = (double)zcheck(ZSTD_compressCCtx(s.cctx.get(), s.zbuf.data(), s.zbuf.size(), s.dvals.data(), ndv * sizeof(U), level)); }
#endif
  o[0] = (float)std::log2(((double)s2 + zd) / raw);
  o[1] = (float)std::log2((double)s1 / half);
  o[2] = (float)std::log2(std::max<double>((double)(s2 - s1), 0.5) / (raw - half));
  o[3] = (float)std::log2(std::max(zd, 1.0) / raw);
}
template <class U>
PAGEENCODE_INLINE void dict_probe(Scratch<U>& s, const U* x, size_t n, int level, float* o) {
  dict_probe_build(s, x, n);
  const size_t ndv = s.dvals.size();
  dict_probe_emit(s, n, codec::dict_id_width(ndv > 1 ? bits64(ndv - 1) : 0, false), ndv, level, o);   // DICT's id width
}

// Append mode (a page of a column chunk whose dictionary has `before` entries, looked up in `chunk`; docs/API.md,
// "Chunk dictionaries"): the two dictionary features against it. Computed after the scheme (scheme_body leaves the
// value table of its sample in s.vt), for that scheme's sample x of n values, n > 0.
// PRB_DICT: the sample's values already in the dictionary keep their ids, new ones follow its entries in first
// occurrence (DICT's order); the ids at DICT's width for the largest, and only the new entries compressed.
template <class U>
void dict_probe_chunk(Scratch<U>& s, const U* x, size_t n, int level, float* o, const codec::IdMap<U>& chunk, size_t before) {
  dict_probe_build(s, x, n);
  const size_t ndv = s.dvals.size();
  s.remap.resize(ndv);
  size_t k = 0; uint32_t top = 0;
  for (size_t j = 0; j < ndv; j++) {
    const int32_t id = chunk.find(s.dvals[j]);
    const uint32_t c = id >= 0 ? uint32_t(id) : uint32_t(before + k);
    if (id < 0) s.dvals[k++] = s.dvals[j];   // the new entries, in order, at the front
    s.remap[j] = c; top = std::max(top, c);
  }
  for (size_t i = 0; i < n; i++) s.idx[i] = s.remap[s.idx[i]];
  dict_probe_emit(s, n, codec::dict_id_width(bits64(top), false), k, level, o);
}
// VDICT: (new values x W x 8 + n x id bits) / raw bits, with ceil(log2(top + 1)) ID bits for the highest ID top.
// Count values beyond the table's cap K per occurrence. Use a floor of one bit when the dictionary already holds
// every value and only one ID exists.
template <class U>
float vdict_chunk(Scratch<U>& s, const U* x, size_t n, size_t K, const codec::IdMap<U>& chunk, size_t before) {
  constexpr int W = sizeof(U);
  const size_t vcap = std::min(K ? K : n, n);
  size_t fresh = 0, tracked = 0; uint64_t top = 0;
  if (vcap < n && s.vt.size >= vcap)   // the table filled up: some values may have gone untracked
    for (size_t i = 0; i < n; i++) { bool f; if (s.vt.find(x[i], false, &f) == SIZE_MAX) fresh++; }
  for (size_t i = 0; i <= s.vt.mask && tracked < s.vt.size; i++) {
    if (s.vt.stamp(i) != s.vt.gen) continue;
    tracked++;
    const int32_t id = chunk.find(s.vt.key(i));
    if (id < 0) fresh++; else top = std::max<uint64_t>(top, uint64_t(id));
  }
  if (fresh) top = std::max<uint64_t>(top, before + fresh - 1);
  const double nn = (double)n, ib = top ? std::ceil(std::log2((double)top + 1)) : 0;
  return (float)std::log2(std::max((double)fresh * W * 8 + nn * ib, 1.0) / (nn * W * 8));
}

// Number of i < n with a[i] == b[i]. GCC/Clang vector extensions: one source that compiles to SSE2 (x86-64
// baseline: 64-bit lanes compare as two 32-bit compares), AVX2 or NEON; integer counts, so exact.
template <class U>
PAGEENCODE_INLINE size_t count_eq(const U* a, const U* b, size_t n) {
  typedef U V __attribute__((vector_size(16)));
  constexpr size_t L = 16 / sizeof(U);
  V acc0 = {}, acc1 = {}; size_t i = 0;
  for (; i + 2 * L <= n; i += 2 * L) {
    V x0, y0, x1, y1;
    std::memcpy(&x0, a + i, 16); std::memcpy(&y0, b + i, 16); std::memcpy(&x1, a + i + L, 16); std::memcpy(&y1, b + i + L, 16);
    acc0 -= (V)(x0 == y0); acc1 -= (V)(x1 == y1);     // a true lane is all ones (-1): subtracting counts it
  }
  acc0 += acc1; size_t c = 0;
  for (size_t k = 0; k < L; k++) c += acc0[k];
  for (; i < n; i++) c += a[i] == b[i];
  return c;
}
template <class U>
PAGEENCODE_INLINE void bestlag(const U* y, size_t n, int maxlag, float* o) {
  // Counts per lag over blocks of 2,048 positions, so a block and the maxlag values before it stay in L1 while every
  // lag runs over it (one pass per lag over the whole sample streams it from L2 instead). Same counts as one pass per lag.
  constexpr size_t BLK = 2048;
  size_t c[65] = {0}; int ml = std::min<int>(maxlag, 64);
  for (size_t b = 0; b < n; b += BLK) {
    size_t e = std::min(n, b + BLK);
    for (int L = 1; L <= ml && (size_t)L < n; L++) {
      size_t st = std::max(b, (size_t)L);
      if (st < e) c[L] += count_eq(y + st, y + st - L, e - st);
    }
  }
  int best = 1; size_t bc = 0;
  for (int L = 1; L <= ml && (size_t)L < n; L++) if (c[L] > bc) { bc = c[L]; best = L; }
  o[0] = (float)std::log2((double)best); o[1] = n > 1 ? (float)(bc / (double)(n - 1)) : 0.f;
}

// ALP exponent search (one pass): per value the smallest exponent e in 0..18 at which it is exact
// (round(v * 10^e) / 10^e == v); exactness is taken as monotone in e, so the exact set at e is {e_min <= e} and its
// integer range is (max v - min v) * 10^e over that set. cost(e) = width(e) * n + 80 * exceptions(e); best e.
PAGEENCODE_INLINE void alp(const uint64_t* x, size_t n, float* o) {
  static const double P10[19] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
  uint32_t cnt[20] = {0}; double vmin[19], vmax[19];
  for (int e = 0; e < 19; e++) { vmin[e] = 1e308; vmax[e] = -1e308; }
  for (size_t i = 0; i < n; i++) {
    double v; std::memcpy(&v, &x[i], 8);
    int e = 19;
    if (std::isfinite(v) && !(v == 0 && std::signbit(v)))
      for (int k = 0; k < 19; k++) {
        // The test (r = nearbyint(v * 10^k), |r| < 2^51, r / 10^k == v), cheaper:
        // - |v * 10^k| grows with k, so once it reaches 2^51 no larger k can pass: stop.
        // - nearbyint without a libm call (baseline x86-64 has no SSE4.1 round): adding and subtracting 1.5 * 2^52
        //   rounds to nearest-even exactly for |y| < 2^51.
        // - r / 10^k == v implies |y - r| <= |y| * 2^-52 (both roundings are within half an ulp), so a larger gap
        //   fails without the division.
        double y = v * P10[k];
        if (!(std::fabs(y) < 2251799813685248.0)) break;
        double r = (y + 6755399441055744.0) - 6755399441055744.0;
        if (std::fabs(y - r) > std::fabs(y) * 0x1p-50) continue;
        if (std::fabs(r) < 2251799813685248.0 && r / P10[k] == v) { e = k; break; }
      }
    cnt[e]++;
    if (e < 19) { vmin[e] = std::min(vmin[e], v); vmax[e] = std::max(vmax[e], v); }
  }
  double best = 1e300, bexc = 1, bw = 64; int be = 0; uint32_t acc = 0; double mn = 1e308, mx = -1e308;
  for (int e = 0; e < 19; e++) {
    acc += cnt[e]; mn = std::min(mn, vmin[e]); mx = std::max(mx, vmax[e]);
    // Keep the feature expression together. Fused multiply-add can change the last bit of the intermediate result.
    double w = acc ? (mx == mn ? 0 : std::ceil(std::log2((mx - mn) * P10[e] + 1))) : 64;
    double cost = w * n + 80.0 * (n - acc);
    if (cost < best) { best = cost; be = e; bexc = 1 - acc / (double)n; bw = w; }
  }
  o[0] = (float)be; o[1] = (float)bexc; o[2] = (float)bw;
}

// ------------------------------------------------------------------ byte stream split (for PRB_BSS)
// The codec's 16-values-at-a-time kernel (the same bytes as bss_encode).
template <int W>
PAGEENCODE_INLINE void bss_split(const uint8_t* src, size_t n, uint8_t* out) { codec::bss_encode_w<W, false>(src, n, out); }

// ------------------------------------------------------------------ table passes (template variants, see scheme)
template <class U> struct VTOut { size_t untracked = 0, rep = 0, r1 = 0, r16 = 0, r256 = 0, r4k = 0, vcont = 0, vcontw = 0, vstr = 0; uint32_t vbest = 0, vbc = 0; };
// Value table: CNT counts per value (VCOUNT), POS repeat distances (VREP/VLZ/VLZMODE), REP their counts (VREP), LZ
// match continuation (VLZ), LZM most common repeat distance (VLZMODE). Same per-value steps, in the same order, as one
// fused loop. REP is its own switch so that a run-time pass without VREP skips the counters, as a compiled one does.
template <bool CNT, bool POS, bool REP, bool LZ, bool LZM, class U>
__attribute__((always_inline)) inline void vt_pass(const U* x, size_t n, size_t vcap, Scratch<U>& s, VTOut<U>& out) {
  constexpr int W = sizeof(U);
  // counters are locals (registers): as members of `out` some would alias the uint32 table arrays and be stored every step
  size_t untracked = 0, rep = 0, r1 = 0, r16 = 0, r256 = 0, r4k = 0, vcont = 0, vcontw = 0, vstr = 0; uint32_t vbest = 0, vbc = 0;
  uint32_t voff = 0; bool vin = false;
  for (size_t i = 0; i < n; i++) {
    U v = x[i];
    if constexpr (LZ) {
      bool c = voff && i >= voff && v == x[i - voff];
      vcont += c; vcontw += c && (size_t)voff * W <= (1u << 19); vstr += c && !vin; vin = c;
    }
    bool fresh; size_t sl = s.vt.find(v, s.vt.size < vcap, &fresh);
    if (sl == SIZE_MAX) { untracked++; voff = 0; continue; }
    if constexpr (CNT) s.vt.cnt(sl)++;
    if constexpr (POS) {
      uint32_t d = fresh ? 0 : (uint32_t)(i - s.vt.last(sl));
      if constexpr (REP) if (d) { rep++; r1 += d <= 1; r16 += d <= 16; r256 += d <= 256; r4k += d <= 4096; }
      s.vt.last(sl) = (uint32_t)i; voff = d;
      if constexpr (LZM) if (d) {
        uint32_t c = s.vds[d] == s.vgen ? ++s.vdc[d] : (s.vds[d] = s.vgen, s.vdc[d] = 1);
        if (c > vbc) { vbc = c; vbest = d; }
      }
    }
  }
  out.untracked = untracked; out.rep = rep; out.r1 = r1; out.r16 = r16; out.r256 = r256; out.r4k = r4k;
  out.vcont = vcont; out.vcontw = vcontw; out.vstr = vstr; out.vbest = vbest; out.vbc = vbc;
}
template <class U> struct DTOut { size_t dcont = 0, dcontw = 0, dstr = 0; uint32_t dbest = 0, dbc = 0; };
// Delta table over the delta stream y (m = n - 1 values): CNT counts (DDIST), LZ continuation (DLZ), LZM repeat
// distance (DLZMODE). The last positions are kept in every case.
template <bool CNT, bool LZ, bool LZM, class U>
__attribute__((always_inline)) inline void dt_pass(const U* y, size_t m, Scratch<U>& s, DTOut<U>& out) {
  constexpr int W = sizeof(U);
  size_t dcont = 0, dcontw = 0, dstr = 0; uint32_t dbest = 0, dbc = 0;
  uint32_t doff = 0; bool din = false;
  for (size_t j = 0; j < m; j++) {
    U dv = y[j];
    if constexpr (LZ) {
      bool c = doff && j >= doff && y[j] == y[j - doff];
      dcont += c; dcontw += c && (size_t)doff * W <= (1u << 19); dstr += c && !din; din = c;
    }
    bool fresh; size_t sl = s.dt.find(dv, true, &fresh);
    if constexpr (CNT) s.dt.cnt(sl)++;
    uint32_t dd = fresh ? 0 : (uint32_t)(j - s.dt.last(sl));
    s.dt.last(sl) = (uint32_t)j; doff = dd;
    if constexpr (LZM) if (dd) {
      uint32_t c = s.dds[dd] == s.dgen ? ++s.ddc[dd] : (s.dds[dd] = s.dgen, s.ddc[dd] = 1);
      if (c > dbc) { dbc = c; dbest = dd; }
    }
  }
  out.dcont = dcont; out.dcontw = dcontw; out.dstr = dstr; out.dbest = dbest; out.dbc = dbc;
}

// Every valid version of each pass, plain and AVX2, behind one pointer type; index = the flag bits as resolve() packs
// them (value table: 1 CNT, 2 POS, 4 LZ, 8 LZM, 16 REP; delta table: 1 LZ, 2 LZM, 4 CNT). Invalid indices are null:
// LZ, LZM and REP without POS (all three are in M_VPOS), and a delta table with nothing to do.
template <class U> using VtFn = void (*)(const U*, size_t, size_t, Scratch<U>&, VTOut<U>&);
template <class U> using DtFn = void (*)(const U*, size_t, Scratch<U>&, DTOut<U>&);
template <int C, class U>
void vt_plain(const U* x, size_t n, size_t vcap, Scratch<U>& s, VTOut<U>& o) {
  vt_pass<(C & 1) != 0, (C & 2) != 0, (C & 16) != 0, (C & 4) != 0, (C & 8) != 0>(x, n, vcap, s, o);
}
template <int C, class U>
void dt_plain(const U* y, size_t m, Scratch<U>& s, DTOut<U>& o) { dt_pass<(C & 4) != 0, (C & 1) != 0, (C & 2) != 0>(y, m, s, o); }
#if PAGEENCODE_X86_DISPATCH
template <int C, class U>
PAGEENCODE_AVX2 void vt_avx2(const U* x, size_t n, size_t vcap, Scratch<U>& s, VTOut<U>& o) {
  vt_pass<(C & 1) != 0, (C & 2) != 0, (C & 16) != 0, (C & 4) != 0, (C & 8) != 0>(x, n, vcap, s, o);
}
template <int C, class U>
PAGEENCODE_AVX2 void dt_avx2(const U* y, size_t m, Scratch<U>& s, DTOut<U>& o) { dt_pass<(C & 4) != 0, (C & 1) != 0, (C & 2) != 0>(y, m, s, o); }
#endif
template <class U, bool A, int C>
constexpr VtFn<U> vt_entry() {
  if constexpr ((C & (4 | 8 | 16)) != 0 && (C & 2) == 0) return nullptr;
#if PAGEENCODE_X86_DISPATCH
  else if constexpr (A) return &vt_avx2<C, U>;
#endif
  else return &vt_plain<C, U>;
}
template <class U, bool A, int C>
constexpr DtFn<U> dt_entry() {
  if constexpr (C == 0) return nullptr;
#if PAGEENCODE_X86_DISPATCH
  else if constexpr (A) return &dt_avx2<C, U>;
#endif
  else return &dt_plain<C, U>;
}
template <class U, bool A, int... C>
constexpr std::array<VtFn<U>, sizeof...(C)> vt_table_impl(std::integer_sequence<int, C...>) { return {{vt_entry<U, A, C>()...}}; }
template <class U, bool A, int... C>
constexpr std::array<DtFn<U>, sizeof...(C)> dt_table_impl(std::integer_sequence<int, C...>) { return {{dt_entry<U, A, C>()...}}; }

// ------------------------------------------------------------------ one scheme: per-family passes + finishing
// out[slot_offset(f) + k] for every feature f in the mask rm (others untouched). K: distinct cap of the value table
// (0: none). vt, dt: the table pass versions resolve() chose for rm. Separate passes let the kernel check each feature
// mask once per family and vectorize the inner loops. Integer-valued sums use exact integer accumulators.
template <class U>
PAGEENCODE_INLINE void scheme_body(const U* x, size_t n, bool isf, size_t K, int lagv, int lagd, int level, Scratch<U>& s, float* out,
                                   uint64_t rm, VtFn<U> vt, DtFn<U> dt) {
  constexpr int W = sizeof(U);
#define PAGEENCODE_ANY(mask) ((rm & (mask)) != 0)
#define PAGEENCODE_ON(f) PAGEENCODE_ANY(B(f))
  const bool BH = PAGEENCODE_ANY(M_BH), DH = PAGEENCODE_ANY(M_DH), VT = PAGEENCODE_ANY(M_VT), DT = PAGEENCODE_ANY(M_DT);
  if (n == 0) return;
  // byte histograms, two interleaved copies per plane (constant planes otherwise stall on one counter)
  alignas(64) uint32_t bh[2][W][256];
  alignas(64) uint32_t dh[2][W][256];
  // neighbour state
  size_t runs = 1, maxrun = 1, pos = 0, neg = 0, flat = 0, same = 0, xz = 0, nnz = 0, z2 = 0;
  double lzs = 0, tzs = 0, tops = 0, dbits = 0; size_t blocks = 0; int inb = 0;
  int64_t mn = sval(x[0]), mx = mn, dmn = INT64_MAX, dmx = INT64_MIN, bmn = INT64_MAX, bmx = INT64_MIN;
  // value / delta tables
  size_t vcap = 0, untracked = 0, rep = 0, r1 = 0, r16 = 0, r256 = 0, r4k = 0, vcont = 0, vcontw = 0, vstr = 0;
  size_t dcont = 0, dcontw = 0, dstr = 0;
  uint32_t vbest = 0, vbc = 0, dbest = 0, dbc = 0;
  // shape state
  size_t nonfin = 0, negz = 0, integ = 0, f32 = 0, mz = 0, nzm = 0, f8 = 0, f16 = 0, fi32 = 0, ng = 0, dnz = 0;
  double mtz = 0, dtz = 0; uint64_t expbits[32] = {0};
#if PAGEENCODE_BIG_ENDIAN
  // the byte histograms and the PLAIN and BSS probes read the sample as stored: little-endian
  if (BH || PAGEENCODE_ON(PRB_PLAIN) || PAGEENCODE_ON(PRB_BSS)) { s.le.resize(n * W); copy_to_le(s.le.data(), x, n); }
  const uint8_t* bytes = s.le.data();
#else
  const uint8_t* bytes = (const uint8_t*)x;
#endif

  // the delta stream y[j] = x[j + 1] - x[j] (wrapping, as U), for every family that reads it
  const bool NEEDD = DT || PAGEENCODE_ON(LAGD);   // the others compute deltas on the fly (an extra pass over an array costs more)
  const size_t m = n - 1;   // deltas
  if (NEEDD) { if (s.delta.size() < n) s.delta.resize(n); for (size_t j = 0; j < m; j++) s.delta[j] = (U)(x[j + 1] - x[j]); }
  const U* y = s.delta.data();
  auto dsv = [&](size_t j) -> int64_t { return sval((U)(x[j + 1] - x[j])); };   // delta j as a signed 64-bit value

  if (BH) {
    std::memset(bh, 0, sizeof bh);
    for (size_t i = 0; i < n; i++) { auto& h = bh[i & 1]; unrolled<W>([&](size_t k) __attribute__((always_inline)) { h[k][bytes[i * W + k]]++; }); }
  }
  if (DH) {
    std::memset(dh, 0, sizeof dh);
    for (size_t j = 0; j < m; j++) { uint64_t z = zigzag(dsv(j)); auto& h = dh[j & 1]; unrolled<W>([&](size_t k) __attribute__((always_inline)) { h[k][(z >> (8 * k)) & 255]++; }); }
  }
  if (PAGEENCODE_ON(RUNS)) {
    size_t cur = 1;
    for (size_t i = 1; i < n; i++) { bool eq = x[i] == x[i - 1]; runs += !eq; cur = eq ? cur + 1 : 1; maxrun = cur > maxrun ? cur : maxrun; }
  }
  if (PAGEENCODE_ON(DSIGN) || PAGEENCODE_ON(DZ2)) { for (size_t i = 1; i + 1 < n; i++) same += (U)(x[i + 1] - x[i]) == (U)(x[i] - x[i - 1]); if (PAGEENCODE_ON(DZ2)) z2 = same; }
  if (PAGEENCODE_ON(DSIGN)) {
    if constexpr (W == 8) if (isf) {
      for (size_t i = 1; i < n; i++) {
        double da, db; std::memcpy(&da, &x[i - 1], 8); std::memcpy(&db, &x[i], 8);
        pos += db > da; neg += db < da;
      }
      flat = m - pos - neg;
    }
    if (!isf) {
      for (size_t i = 1; i < n; i++) { int64_t a = sval(x[i - 1]), b = sval(x[i]); pos += b > a; neg += b < a; }
      flat = m - pos - neg;
    }
  }
  if (PAGEENCODE_ON(RANGE)) {
    for (size_t i = 1; i < n; i++) {
      int64_t b = sval(x[i]), d = sval((U)(x[i] - x[i - 1]));
      mn = b < mn ? b : mn; mx = b > mx ? b : mx; dmn = d < dmn ? d : dmn; dmx = d > dmx ? d : dmx;
    }
  }
  if (PAGEENCODE_ON(XOR)) {
    uint64_t sl = 0, st = 0, sp = 0;
    for (size_t i = 1; i < n; i++) {
      uint64_t xr = (uint64_t)x[i] ^ (uint64_t)x[i - 1];
      if (!xr) xz++; else { nnz++; int lz = __builtin_clzll(xr) - (64 - 8 * W); sl += lz; st += __builtin_ctzll(xr); sp += lz / 8; }
    }
    lzs = (double)sl; tzs = (double)st; tops = (double)sp;
  }
  if (PAGEENCODE_ON(DBP)) {
    uint64_t sb = 0;
    for (size_t j = 0; j < m; j++) {
      int64_t d = dsv(j); bmn = d < bmn ? d : bmn; bmx = d > bmx ? d : bmx;
      if (++inb == 32) { sb += bits64((uint64_t)bmx - (uint64_t)bmn); blocks++; inb = 0; bmn = INT64_MAX; bmx = INT64_MIN; }
    }
    dbits = (double)sb;
  }
  if (VT) {
    vcap = std::min(K ? K : n, n); s.vt.reset(vcap);
    if (PAGEENCODE_ON(VLZMODE)) { if (s.vdc.size() < n + 1) { s.vdc.assign(n + 1, 0); s.vds.assign(n + 1, 0); s.vgen = 0; } if (++s.vgen == 0) { std::fill(s.vds.begin(), s.vds.end(), 0u); s.vgen = 1; } }
    VTOut<U> o;
    vt(x, n, vcap, s, o);
    untracked = o.untracked; rep = o.rep; r1 = o.r1; r16 = o.r16; r256 = o.r256; r4k = o.r4k;
    vcont = o.vcont; vcontw = o.vcontw; vstr = o.vstr; vbest = o.vbest; vbc = o.vbc;
  }
  if (DT) {
    s.dt.reset(n);
    if (PAGEENCODE_ON(DLZMODE)) { if (s.ddc.size() < n + 1) { s.ddc.assign(n + 1, 0); s.dds.assign(n + 1, 0); s.dgen = 0; } if (++s.dgen == 0) { std::fill(s.dds.begin(), s.dds.end(), 0u); s.dgen = 1; } }
    DTOut<U> o;
    dt(y, m, s, o);
    dcont = o.dcont; dcontw = o.dcontw; dstr = o.dstr; dbest = o.dbest; dbc = o.dbc;
  }
  if constexpr (W == 8) if (isf) {
    if (PAGEENCODE_ON(FSPEC)) for (size_t i = 0; i < n; i++) { double fv; std::memcpy(&fv, &x[i], 8); nonfin += !std::isfinite(fv); negz += fv == 0 && std::signbit(fv); }
    if (PAGEENCODE_ON(FINT)) for (size_t i = 0; i < n; i++) { double fv; std::memcpy(&fv, &x[i], 8); bool fin = std::isfinite(fv); integ += fin && fv == std::trunc(fv); f32 += fin && (double)(float)fv == fv; }
    if (PAGEENCODE_ON(FEXP)) {
      uint64_t st = 0;
      for (size_t i = 0; i < n; i++) {
        uint64_t v = (uint64_t)x[i], e = (v >> 52) & 0x7ff; expbits[e >> 6] |= 1ull << (e & 63);
        uint64_t mm = v & ((1ull << 52) - 1); if (!mm) mz++; else { nzm++; st += __builtin_ctzll(mm); }
      }
      mtz = (double)st;
    }
  }
  if (!isf) {
    if (PAGEENCODE_ON(IWID)) for (size_t i = 0; i < n; i++) { int64_t iv = sval(x[i]); f8 += iv >= -128 && iv < 128; f16 += iv >= -32768 && iv < 32768; fi32 += iv >= INT32_MIN && iv <= INT32_MAX; ng += iv < 0; }
    if (PAGEENCODE_ON(IDEC)) {
      uint64_t st = 0;
      for (size_t i = 0; i < n; i++) { int64_t iv = sval(x[i]); if (iv) { dnz++; int z = 0; while (z < 18 && iv % 10 == 0) { iv /= 10; z++; } st += z; } }
      dtz = (double)st;
    }
  }

  auto put = [&](int f, int k, double val) { out[slot_offset(f) + k] = (float)val; };
  const double nn = (double)n, m1 = n > 1 ? n - 1.0 : 1.0;
  if (BH) {
    float h[W]; uint32_t pool[256] = {0};
    for (int k = 0; k < W; k++) {
      uint32_t c[256];
      for (int j = 0; j < 256; j++) { c[j] = bh[0][k][j] + bh[1][k][j]; pool[j] += c[j]; }   // fused: measured faster than skipping pool
      if (PAGEENCODE_ON(PL_SUM) || PAGEENCODE_ON(PL_PER)) h[k] = entropy(c, 256, (uint32_t)n);                  // per-plane entropies only when used
    }
    if (PAGEENCODE_ON(PL_SUM)) {
      float sm = 0, lo = 1e9f, hi = 0; int cst = 0;
      for (int k = 0; k < W; k++) { sm += h[k]; lo = std::min(lo, h[k]); hi = std::max(hi, h[k]); cst += h[k] == 0; }
      put(PL_SUM, 0, sm / W); put(PL_SUM, 1, lo); put(PL_SUM, 2, hi); put(PL_SUM, 3, cst);
    }
    if (PAGEENCODE_ON(PL_POOL)) put(PL_POOL, 0, entropy(pool, 256, (uint32_t)(n * W)));
    if (PAGEENCODE_ON(PL_PER)) for (int k = W - 1, j = 0; k >= 0; k--, j++) put(PL_PER, j, h[k]);
  }
  if (n > 1) {
    if (PAGEENCODE_ON(RUNS)) { put(RUNS, 0, std::log2(nn / runs)); put(RUNS, 1, std::log2((double)maxrun)); }
    if (PAGEENCODE_ON(DSIGN)) { put(DSIGN, 0, pos / m1); put(DSIGN, 1, flat / m1); put(DSIGN, 2, neg / m1); put(DSIGN, 3, n > 2 ? same / (m1 - 1) : 0); put(DSIGN, 4, pos == 0 || neg == 0); }
    if (PAGEENCODE_ON(RANGE)) { put(RANGE, 0, std::log2((double)((uint64_t)mx - (uint64_t)mn) + 1)); put(RANGE, 1, std::log2((double)((uint64_t)dmx - (uint64_t)dmn) + 1)); }
    if (PAGEENCODE_ON(XOR)) { put(XOR, 0, xz / m1); put(XOR, 1, nnz ? lzs / nnz : NA); put(XOR, 2, nnz ? tzs / nnz : NA); put(XOR, 3, (tops + xz * W) / m1); }
  }
  if (DH) if (n > 2) {
    uint32_t pool[256] = {0}; float lo = 1e9f, hi = 0, sm = 0;
    for (int k = 0; k < W; k++) {
      uint32_t c[256];
      for (int j = 0; j < 256; j++) { c[j] = dh[0][k][j] + dh[1][k][j]; pool[j] += c[j]; }
      if (PAGEENCODE_ON(DPL_SUM)) { float h = entropy(c, 256, (uint32_t)(n - 1)); sm += h; lo = std::min(lo, h); hi = std::max(hi, h); }
    }
    if (PAGEENCODE_ON(DPL_SUM)) { put(DPL_SUM, 0, sm / W); put(DPL_SUM, 1, lo); put(DPL_SUM, 2, hi); }
    if (PAGEENCODE_ON(DPL_POOL)) put(DPL_POOL, 0, entropy(pool, 256, (uint32_t)((n - 1) * W)));
  }
  if (PAGEENCODE_ON(DBP)) if (n > 2) { if (inb) { dbits += bits64((uint64_t)bmx - (uint64_t)bmn); blocks++; } put(DBP, 0, blocks ? dbits / blocks : NA); }
  if (PAGEENCODE_ON(DZ2)) if (n > 2) put(DZ2, 0, z2 / (nn - 2));
  if (VT) {
    double ndv = (double)s.vt.size + untracked;
    if (PAGEENCODE_ON(VDIST)) { put(VDIST, 0, std::log2(ndv)); put(VDIST, 1, ndv / nn); }
    if (PAGEENCODE_ON(VCOUNT)) {
      uint32_t top = 0; double sc = 0;
      for (size_t i = 0; i <= s.vt.mask; i++) if (s.vt.stamp(i) == s.vt.gen) { top = std::max(top, s.vt.cnt(i)); sc += clog2(s.vt.cnt(i)); }
      put(VCOUNT, 0, top / nn); put(VCOUNT, 1, std::log2(nn) - sc / nn);       // untracked values count as singletons
    }
    if (PAGEENCODE_ON(VREP)) { put(VREP, 0, rep / nn); put(VREP, 1, r1 / nn); put(VREP, 2, r16 / nn); put(VREP, 3, r256 / nn); put(VREP, 4, r4k / nn); }
    if (PAGEENCODE_ON(VDICT)) { double ib = ndv > 1 ? std::ceil(std::log2(ndv)) : 0; put(VDICT, 0, std::log2((ndv * W * 8 + nn * ib) / (nn * W * 8))); }
    if (PAGEENCODE_ON(VLZ)) { put(VLZ, 0, vcont / m1); put(VLZ, 1, vcontw / m1); put(VLZ, 2, vstr ? std::log2((double)vcont / vstr + 1) : 0); }
    if (PAGEENCODE_ON(VLZMODE)) { put(VLZMODE, 0, vbest ? std::log2((double)vbest) : 0); put(VLZMODE, 1, vbc / nn); }
  }
  if (DT) if (n > 3) {
    double md = n - 2.0;
    if (PAGEENCODE_ON(DLZ)) { put(DLZ, 0, dcont / md); put(DLZ, 1, dcontw / md); put(DLZ, 2, dstr ? std::log2((double)dcont / dstr + 1) : 0); }
    if (PAGEENCODE_ON(DLZMODE)) { put(DLZMODE, 0, dbest ? std::log2((double)dbest) : 0); put(DLZMODE, 1, dbc / (nn - 1)); }
    if (PAGEENCODE_ON(DDIST)) {
      double sc = 0; for (size_t i = 0; i <= s.dt.mask; i++) if (s.dt.stamp(i) == s.dt.gen) sc += clog2(s.dt.cnt(i));
      put(DDIST, 0, std::log2((double)s.dt.size)); put(DDIST, 1, std::log2(nn - 1) - sc / (nn - 1));
    }
  }
  if (PAGEENCODE_ON(LAGV)) if (n > 3) bestlag(x, n, lagv, out + slot_offset(LAGV));
  if (PAGEENCODE_ON(LAGD)) if (n > 3) bestlag(s.delta.data(), n - 1, lagd, out + slot_offset(LAGD));
  if constexpr (W == 8) if (isf) {
    if (PAGEENCODE_ON(FSPEC)) { put(FSPEC, 0, nonfin / nn); put(FSPEC, 1, negz / nn); }
    if (PAGEENCODE_ON(FINT)) { put(FINT, 0, integ / nn); put(FINT, 1, f32 / nn); }
    if (PAGEENCODE_ON(FEXP)) { int e = 0; for (uint64_t b : expbits) e += __builtin_popcountll(b); put(FEXP, 0, e); put(FEXP, 1, mz / nn); put(FEXP, 2, nzm ? mtz / nzm : NA); }
    if (PAGEENCODE_ON(ALP)) alp((const uint64_t*)x, n, out + slot_offset(ALP));
  }
  if (!isf) {
    if (PAGEENCODE_ON(IWID)) { put(IWID, 0, f8 / nn); put(IWID, 1, f16 / nn); put(IWID, 2, fi32 / nn); put(IWID, 3, ng / nn); }
    if (PAGEENCODE_ON(IDEC)) put(IDEC, 0, dnz ? dtz / dnz : NA);
  }
#if PAGEENCODE_BIG_ENDIAN
  if (PAGEENCODE_ON(PRB_PLAIN)) probe(s, bytes, n * W, n * W, level, out + slot_offset(PRB_PLAIN));
#else
  if (PAGEENCODE_ON(PRB_PLAIN)) probe(s, (const uint8_t*)x, n * W, n * W, level, out + slot_offset(PRB_PLAIN));
#endif
  if (PAGEENCODE_ON(PRB_BSS)) {
    s.tr.resize(n * W);
    bss_split<W>(bytes, n, s.tr.data());
    probe_planes(s, s.tr.data(), n, W, level, out + slot_offset(PRB_BSS));
  }
  if (!isf) if (PAGEENCODE_ON(PRB_DBP)) { codec::dbp_encode<std::make_signed_t<U>>((const std::make_signed_t<U>*)x, n, s.enc2); probe(s, s.enc2.data(), s.enc2.size(), n * W, level, out + slot_offset(PRB_DBP)); }
  if (PAGEENCODE_ON(PRB_DICT)) dict_probe(s, x, n, level, out + slot_offset(PRB_DICT));
#undef PAGEENCODE_ANY
#undef PAGEENCODE_ON
}

template <class U>
using KernelFn = void (*)(const U*, size_t, bool, size_t, int, int, int, Scratch<U>&, float*, uint64_t, VtFn<U>, DtFn<U>);
template <class U>
void scheme_plain(const U* x, size_t n, bool isf, size_t K, int lagv, int lagd, int level, Scratch<U>& s, float* out, uint64_t rm,
                  VtFn<U> vt, DtFn<U> dt) {
  scheme_body(x, n, isf, K, lagv, lagd, level, s, out, rm, vt, dt);
}
#if PAGEENCODE_X86_DISPATCH
template <class U>
PAGEENCODE_AVX2 void scheme_avx2(const U* x, size_t n, bool isf, size_t K, int lagv, int lagd, int level, Scratch<U>& s, float* out,
                                 uint64_t rm, VtFn<U> vt, DtFn<U> dt) {
  scheme_body(x, n, isf, K, lagv, lagd, level, s, out, rm, vt, dt);
}
#endif

// One scheme's code, resolved once for its mask and this CPU: the kernel (AVX2 or plain) and the value- and delta-table
// pass versions the mask needs (null when the mask has no feature of that table).
template <class U>
struct Kernel {
  KernelFn<U> run = nullptr;
  VtFn<U> vt = nullptr;
  DtFn<U> dt = nullptr;
  void operator()(const U* x, size_t n, bool isf, size_t K, int lagv, int lagd, int level, Scratch<U>& s, float* out, uint64_t rm) const {
    run(x, n, isf, K, lagv, lagd, level, s, out, rm, vt, dt);
  }
};
template <class U>
Kernel<U> resolve(uint64_t rm) {
  auto on = [rm](int f) { return (rm & B(f)) != 0; };
  const int vk = (on(VCOUNT) ? 1 : 0) | ((rm & M_VPOS) ? 2 : 0) | (on(VLZ) ? 4 : 0) | (on(VLZMODE) ? 8 : 0) | (on(VREP) ? 16 : 0);
  const int dk = (on(DLZ) ? 1 : 0) | (on(DLZMODE) ? 2 : 0) | (on(DDIST) ? 4 : 0);
  const bool vt = (rm & M_VT) != 0, dt = (rm & M_DT) != 0;
  Kernel<U> k;
#if PAGEENCODE_X86_DISPATCH
  if (use_avx2()) {
    static constexpr auto VT = vt_table_impl<U, true>(std::make_integer_sequence<int, 32>{});
    static constexpr auto DT = dt_table_impl<U, true>(std::make_integer_sequence<int, 8>{});
    k.run = &scheme_avx2<U>; k.vt = vt ? VT[vk] : nullptr; k.dt = dt ? DT[dk] : nullptr;
    return k;
  }
#endif
  static constexpr auto VT = vt_table_impl<U, false>(std::make_integer_sequence<int, 32>{});
  static constexpr auto DT = dt_table_impl<U, false>(std::make_integer_sequence<int, 8>{});
  k.run = &scheme_plain<U>; k.vt = vt ? VT[vk] : nullptr; k.dt = dt ? DT[dk] : nullptr;
  return k;
}

}  // namespace feat
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_FEATURES_HPP
