// A model's genome (feature schemes and trials) and policy (model columns and decision rule), their parsers, the
// candidate encoders, and pick(): a page's features, trials and model inference, then the pick.
// The loader validates the inputs and resolves the feature kernels once. Trials reuse the feature scratch's zstd
// context. Page-local and chunk-dictionary picks share the same feature, trial, and inference steps.
#ifndef PAGEENCODE_DETAIL_POLICY_HPP
#define PAGEENCODE_DETAIL_POLICY_HPP
#include "model_zstd.hpp"
#include "common.hpp"
#include "codec/alp.hpp"
#include "codec/bss.hpp"
#include "codec/dbp.hpp"
#include "codec/dict.hpp"
#include "features.hpp"
#include "trees.hpp"

namespace pageencode {
namespace detail {
namespace policy {

// Candidates, by index in the type's list: integers PLAIN BSS DBP DICT DICT_SORTED, doubles PLAIN BSS DICT DICT_SORTED ALP.
constexpr int NCAND = 5;
inline Encoding candidate(int type, int c) {
  static constexpr Encoding INT[NCAND] = {Encoding::Plain, Encoding::ByteStreamSplit, Encoding::DeltaBinaryPacked, Encoding::Dictionary, Encoding::DictionarySorted};
  static constexpr Encoding FLT[NCAND] = {Encoding::Plain, Encoding::ByteStreamSplit, Encoding::Dictionary, Encoding::DictionarySorted, Encoding::Alp};
  return type == 2 ? FLT[c] : INT[c];
}
inline int candidate_index(int type, Encoding e) {   // -1: not a candidate for the type
  for (int c = 0; c < NCAND; c++) if (candidate(type, c) == e) return c;
  return -1;
}

// ------------------------------------------------------------------ genome: the feature schemes and trials
// Three schemes (sample size S, layout L, distinct cap K, feature mask), lags, the probes' zstd level; encmask: the
// candidates encoded (their sizes are model inputs); trialmask: the candidates also compressed, at triallevel.
struct Genome {
  struct Sch { size_t S = 0; int L = 0; size_t K = 0; uint64_t mask = 0; } sc[3];
  int lagv = 8, lagd = 8, plevel = 1, triallevel = 0; unsigned encmask = 0, trialmask = 0;
};
inline Genome parse_genome(Reader& in) {
  Genome G;
  for (auto& c : G.sc) {
    c.S = in.get<uint32_t>(); c.L = int(in.get<uint32_t>()); c.K = in.get<uint32_t>(); c.mask = in.get<uint64_t>();
    if (c.S > (1u << 20) || c.L < 0 || c.L > 3 || c.K > (1u << 16) || (c.mask & ~feat::M_ALL)) fail("bad genome scheme");
  }
  G.lagv = int(in.get<uint32_t>()); G.lagd = int(in.get<uint32_t>()); G.plevel = int(in.get<uint32_t>());
  G.encmask = in.get<uint32_t>(); G.triallevel = int(in.get<uint32_t>()); G.trialmask = in.get<uint32_t>();
  if (G.lagv < 1 || G.lagv > 64 || G.lagd < 1 || G.lagd > 64 || G.plevel < 1 || G.plevel > 22 || G.triallevel < 0 ||
      G.triallevel > 22 || G.encmask > 31 || G.trialmask > 31 || ((G.triallevel == 0) != (G.trialmask == 0))) fail("bad genome parameters");
  return G;
}

// ------------------------------------------------------------------ policy: model input map and decision rule
// target 0: the model predicts log2 time and log2 size per candidate, combined with alpha; 1: a score per candidate.
// src: per model column (kind, arg): 0 metadata arg, 1 ENC encoded bytes of candidate arg, 2 ENC dictionary bytes,
// 3 TRIAL stored bytes, 4 feature slot arg. ps: per output, the prior's probe (first feature slot or -1, its
// scheme's sample size, 1 if it has a dictionary slot). mu, sd: output standardization; lo, hi: the size clip range.
constexpr int NMETA = 9;
struct Policy {
  int target = 0, nout = 0, ncol = 0; double alpha = 0, prior = 0; std::vector<int> act;
  std::vector<std::pair<int, int>> src; struct PS { int slot; size_t S; int dict; }; std::vector<PS> ps;
  std::vector<double> mu, sd, lo, hi;
};
// Only the leading entries of each fixed-size array are active. Check the rest byte by byte
// so that even negative zero is rejected in unused floating-point slots.
inline void zero_padding(Reader& in, size_t bytes) {
  const uint8_t* padding = in.take(bytes);
  for (size_t i = 0; i < bytes; ++i)
    if (padding[i] != 0) fail("policy: nonzero padding");
}

inline Policy parse_policy(Reader& in, const Genome& G, double alpha) {
  constexpr int input_capacity = 110;
  static_assert(input_capacity == NMETA + 3 * NCAND + feat::NOUT, "v1 input table capacity");
  auto finite = [](double v) { if (!std::isfinite(v)) fail("bad policy value"); return v; };
  Policy p;
  p.alpha = finite(alpha);
  p.target = int(in.get<uint32_t>());
  p.prior = finite(in.get<double>());
  const uint32_t A = in.get<uint32_t>();
  if (p.target < 0 || p.target > 1 || A < 1 || A > NCAND) fail("bad policy header");
  p.nout = p.target ? int(A) : 2 * int(A);
  bool candidates[NCAND] = {};
  for (uint32_t i = 0; i < A; ++i) {
    const uint32_t candidate = in.get<uint32_t>();
    if (candidate >= NCAND || candidates[candidate]) fail("policy: invalid or duplicate candidate");
    candidates[candidate] = true;
    p.act.push_back(int(candidate));
  }
  zero_padding(in, (NCAND - A) * 4);

  const uint32_t ncol = in.get<uint32_t>();
  if (ncol < 1 || ncol > input_capacity) fail("bad policy input count");
  p.ncol = int(ncol);
  const unsigned encoded = G.encmask | G.trialmask;
  bool used[5][feat::NOUT] = {};
  for (uint32_t i = 0; i < ncol; ++i) {
    const unsigned kind = in.get<uint8_t>();
    const unsigned arg = in.get<uint8_t>();
    const bool valid = kind == 0 ? arg < NMETA
                     : kind == 4 ? arg < feat::NOUT
                     : kind >= 1 && kind <= 3 && arg < NCAND && ((kind == 3 ? G.trialmask : encoded) >> arg & 1);
    if (!valid || used[kind][arg]) fail("policy: invalid or duplicate input");
    used[kind][arg] = true;
    p.src.emplace_back(kind, arg);
  }
  zero_padding(in, (input_capacity - ncol) * 2);

  p.ps.resize(A);
  for (auto& s : p.ps) {
    s.slot = in.get<int32_t>(); s.S = in.get<uint32_t>(); s.dict = int(in.get<uint32_t>());
    if (s.slot < -1 || s.slot > feat::NOUT - 4 || s.dict < 0 || s.dict > 1 || s.S > (1u << 20)) fail("policy: bad prior slot");
  }
  zero_padding(in, (NCAND - A) * 12);
  auto read_values = [&](std::vector<double>& values, size_t active, size_t capacity) {
    values.resize(active);
    for (double& value : values) value = finite(in.get<double>());
    zero_padding(in, (capacity - active) * 8);
  };
  read_values(p.mu, p.nout, 2 * NCAND);
  read_values(p.sd, p.nout, 2 * NCAND);
  read_values(p.lo, A, NCAND);
  read_values(p.hi, A, NCAND);
  return p;
}

// ------------------------------------------------------------------ a loaded model, ready to run
struct Plan {
  int type = 0;   // 0 int32, 1 int64, 2 double
  Genome G; Policy pol; std::vector<trees::Group> groups; int maxF = 1;
  feat::Kernel<uint32_t> k32[3]; feat::Kernel<uint64_t> k64[3];   // per scheme with a mask; the model's type only
};
inline Plan make_plan(int type, Genome G, Policy pol, std::vector<trees::Group> groups) {
  int K = 0; for (auto& g : groups) K += g.K;
  if (K != pol.nout) fail("model outputs do not match its policy");
  Plan P; P.type = type; P.G = G; P.pol = std::move(pol); P.groups = std::move(groups);
  for (const auto& g : P.groups) P.maxF = std::max(P.maxF, g.F);
  for (int k = 0; k < 3; k++) {
    if (!G.sc[k].mask) continue;
    if (type == 0) P.k32[k] = feat::resolve<uint32_t>(G.sc[k].mask); else P.k64[k] = feat::resolve<uint64_t>(G.sc[k].mask);
  }
  return P;
}

// ------------------------------------------------------------------ encoders by candidate index
struct Encoded {
  Bytes data, dict;   // dict is non-empty only for DICT
};
struct Codecs {
  codec::DictScratch<uint32_t> d32; codec::DictScratch<uint64_t> d64; codec::AlpScratch alp;
  const uint8_t* dict_of = nullptr;   // the page whose dictionary the scratch holds (a DICT or DICT_SORTED encode of it)
  void next_item() { dict_of = nullptr; }
  // append mode (encode_chunk): the page whose chunk lookups c32 / c64 hold, with d32 / d64 as dict_build left them
  codec::ChunkScratch<uint32_t> c32; codec::ChunkScratch<uint64_t> c64;
  const uint8_t* chunk_of = nullptr;
  void next_chunk_item() { next_item(); chunk_of = nullptr; }
  // returns false for PLAIN (a reference to the values: nothing to do)
  bool encode(int type, Encoding e, const uint8_t* src, size_t n, Encoded& out) {
    const bool f64 = type == 2, i32 = type == 0; const size_t w = i32 ? 4 : 8;
    switch (e) {
      case Encoding::Plain: return false;
      case Encoding::ByteStreamSplit: codec::bss_encode(src, n, w, out.data); break;
      case Encoding::DeltaBinaryPacked:
        if (i32) codec::dbp_encode<int32_t>((const int32_t*)src, n, out.data); else codec::dbp_encode<int64_t>((const int64_t*)src, n, out.data);
        break;
      case Encoding::Dictionary: case Encoding::DictionarySorted: {
        // after the other dictionary encode of this item's page, its dictionary is reused: sorted or unsorted instead
        // of built again (same bytes)
        const bool sorted = e == Encoding::DictionarySorted, reuse = dict_of == src;
        if (i32) { if (!reuse) codec::dict_build<uint32_t>((const uint32_t*)src, n, d32); codec::dict_finish<uint32_t>(n, sorted, false, d32, out.data, out.dict); }
        else { if (!reuse) codec::dict_build<uint64_t>((const uint64_t*)src, n, d64); codec::dict_finish<uint64_t>(n, sorted, f64, d64, out.data, out.dict); }
        dict_of = src;
        break;
      }
      case Encoding::Alp: codec::alp_encode((const double*)src, n, alp, out.data); break;
      case Encoding::Model: fail("unexpected routing result during encoding");
    }
    if (e != Encoding::Dictionary && e != Encoding::DictionarySorted) out.dict.clear();
    return true;
  }
  // Append mode: DICT and DICT_SORTED against a column chunk's dictionary of `before` entries (m32 / m64, the type's
  // lookup map; codec::dict_chunk_finish): out.data holds the page's chunk ids, out.dict only the new entries. One build
  // and lookup per page serves both orders. Other encodings as encode().
  bool encode_chunk(int type, Encoding e, const uint8_t* src, size_t n, const codec::IdMap<uint32_t>& m32,
                    const codec::IdMap<uint64_t>& m64, size_t before, Encoded& out) {
    if (e != Encoding::Dictionary && e != Encoding::DictionarySorted) return encode(type, e, src, n, out);
    const bool sorted = e == Encoding::DictionarySorted;
    if (type == 0) chunk_dict<uint32_t>(src, n, sorted, false, m32, before, d32, c32, out);
    else chunk_dict<uint64_t>(src, n, sorted, type == 2, m64, before, d64, c64, out);
    return true;
  }
  template <class U>
  void chunk_dict(const uint8_t* src, size_t n, bool sorted, bool is_float, const codec::IdMap<U>& map, size_t before,
                  codec::DictScratch<U>& d, codec::ChunkScratch<U>& c, Encoded& out) {
    // d is still as dict_build left it unless a page-local DICT_SORTED sorted it since
    if (chunk_of != src || d.sorted) {
      codec::dict_build<U>((const U*)src, n, d);
      codec::dict_lookup(d, map, c);
      chunk_of = src;
    }
    codec::dict_chunk_finish(n, sorted, is_float, before, d, c, out.data, out.dict);
  }
};

// The writer-known metadata, the first model columns: log2 values, null share, logical type one-hots (plain, date,
// time, timestamp ms, us, ns), tz.
inline void page_meta(size_t values, size_t rows, size_t nulls, int logical, int tz, float* m) {
  m[0] = (float)std::log2((double)std::max<size_t>(values, 1)); m[1] = (float)((double)nulls / (double)std::max<size_t>(rows, 1));
  for (int k = 0; k < 6; k++) m[2 + k] = logical == k ? 1.0f : 0.0f;
  m[8] = tz ? 1.0f : 0.0f;
}

// ------------------------------------------------------------------ per-encoder state, reused by every page
struct State {
  bool alp_enabled = false;
  Codecs cd; Bytes zout; Encoded enc[NCAND]; float out[feat::NOUT], meta[NMETA];
  size_t esz[NCAND] = {}, edict[NCAND] = {}, tsz[NCAND] = {};   // this page's ENC encoded and dictionary bytes, TRIAL stored bytes
  std::vector<float> x; std::vector<uint8_t> bins; double P[16], cost[NCAND]; float acc[16];   // cost: per action
#if PAGEENCODE_BIG_ENDIAN
  Bytes le;   // the page's values little-endian, as a candidate not coded is stored (PLAIN)
#endif
  feat::Scratch<uint32_t> s32; feat::Scratch<uint64_t> s64; feat::Sample<uint32_t> m32[3]; feat::Sample<uint64_t> m64[3];
};

// ------------------------------------------------------------------ one page
// pick() runs a page's features, trials and model in steps that pick_append() shares.

// The start of a page: scratch sized for the model, and no codec state carried over from another page.
PAGEENCODE_INLINE void begin(const Plan& M, State& w) {
  if (w.x.size() < size_t(M.pol.ncol)) w.x.resize(size_t(M.pol.ncol));
  if (w.bins.size() < size_t(M.maxF) + 1) w.bins.resize(size_t(M.maxF) + 1);
  w.cd.next_item();
}
// Scheme k's features on its sample of the page, for the features in mask, into w.out.
PAGEENCODE_INLINE void scheme(const Plan& M, State& w, int k, const uint8_t* src, size_t n, uint64_t mask) {
  using U64 = uint64_t; using U32 = uint32_t;
  const Genome& G = M.G; const auto& sc = G.sc[k];
  if (M.type == 0) { w.m32[k].take((const U32*)src, n, sc.S, sc.L); M.k32[k](w.m32[k].x, w.m32[k].n, false, sc.K, G.lagv, G.lagd, G.plevel, w.s32, w.out, mask); }
  else { w.m64[k].take((const U64*)src, n, sc.S, sc.L); M.k64[k](w.m64[k].x, w.m64[k].n, M.type == 2, sc.K, G.lagv, G.lagd, G.plevel, w.s64, w.out, mask); }
}
// The genome's full-page trial encodes and compressions, whose sizes are model inputs (w.esz, w.edict, w.tsz).
// encode(e, c): candidate c (encoding e) into w.enc[c], false for PLAIN (nothing to encode). Returns the candidates
// encoded, so the pick's encode can be skipped.
template <class Encode>
PAGEENCODE_INLINE unsigned trials(const Plan& M, State& w, const uint8_t* src, size_t n, Encode&& encode) {
  const Genome& G = M.G; const int phys = M.type; const size_t W = phys == 0 ? 4 : 8;
  ZSTD_CCtx* z = phys == 0 ? w.s32.cctx.get() : w.s64.cctx.get();
  auto zsize = [&](const uint8_t* p, size_t len) -> size_t {   // an empty input also gets a valid pointer
    static const uint8_t empty = 0; w.zout.resize(ZSTD_compressBound(len));
    return zcheck(ZSTD_compressCCtx(z, w.zout.data(), w.zout.size(), len ? p : &empty, len, G.triallevel)); };
  unsigned done = 0;
#if PAGEENCODE_BIG_ENDIAN
  bool le_done = false;
#endif
  for (int c = 0; c < NCAND; c++) if ((G.encmask | G.trialmask) >> c & 1) {
    Encoded* enc = w.enc; const Encoding e = candidate(phys, c);
    const bool coded = encode(e, c); if (coded) done |= 1u << c;
    w.esz[c] = coded ? enc[c].data.size() + enc[c].dict.size() : n * W; w.edict[c] = coded ? enc[c].dict.size() : 0;
    if (G.trialmask >> c & 1) {
#if PAGEENCODE_BIG_ENDIAN
      if (!coded && !le_done) {
        w.le.resize(n * W); le_done = true;
        if (W == 4) copy_to_le(w.le.data(), (const uint32_t*)src, n); else copy_to_le(w.le.data(), (const uint64_t*)src, n);
      }
      w.tsz[c] = coded ? zsize(enc[c].data.data(), enc[c].data.size()) : zsize(w.le.data(), n * W);
#else
      w.tsz[c] = coded ? zsize(enc[c].data.data(), enc[c].data.size()) : zsize(src, n * W);
#endif
      if (e == Encoding::Dictionary || e == Encoding::DictionarySorted) w.tsz[c] += zsize(enc[c].dict.data(), enc[c].dict.size());   // also an empty one
    }
  }
  return done;
}
// The model input (metadata, ENC and TRIAL sizes, feature slots), the trees, and each action's cost in w.cost:
// time + alpha x bytes from the predicted log2 time and size (target 0), or the predicted score (target 1).
PAGEENCODE_INLINE void infer(const Plan& M, State& w, size_t n, size_t rows, size_t nulls, int logical, int tz) {
  const Policy& pol = M.pol; const size_t W = M.type == 0 ? 4 : 8;
  // the model input: metadata (derived from the page), ENC and TRIAL sizes (log2 per raw byte),
  // feature slots
  const float* out = w.out; float* meta = w.meta; float* x = w.x.data(); float* acc = w.acc; double* P = w.P;
  const size_t* esz = w.esz; const size_t* edict = w.edict; const size_t* tsz = w.tsz;
  page_meta(n, rows, nulls, logical, tz, meta);
  const double raw = std::max<double>((double)(n * W), 1), nv = std::max<double>((double)n, 1);
  for (int j = 0; j < pol.ncol; j++) {
    const auto [kind, a] = pol.src[size_t(j)];
    x[j] = kind == 0 ? meta[a] : kind == 4 ? out[a]
         : (float)std::log2(std::max<double>((double)(kind == 1 ? esz[a] : kind == 2 ? edict[a] : tsz[a]), 1) / raw);
  }
  const int A = (int)pol.act.size();
  // start values: XGBoost's base score, or with the prior gene its base margin, which replaces the base score in every
  // output of every group (0 where there is no probe estimate)
  int o = 0;
  for (const auto& gr : M.groups) {
    for (int k = 0; k < gr.K; k++) {
      if (pol.prior == 0) { acc[k] = gr.base[size_t(k)]; continue; }
      acc[k] = 0; const int j = o + k;
      if (j < A && pol.ps[size_t(j)].slot >= 0) {   // the probe's estimate of stored bytes, extrapolated to the page
        const auto& s = pol.ps[size_t(j)]; const double N = (double)n, nsm = (s.S == 0 || n <= s.S) ? N : (double)s.S, half = nsm * W / 2;
        double est = std::exp2((double)out[s.slot + 1]) * half + std::exp2((double)out[s.slot + 2]) * std::max(N * W - half, 0.0);
        if (s.dict) est += std::exp2((double)out[s.slot + 3]) * nsm * W;
        const double v = std::log2(std::max(est, 1.0) / (N * W)), c = std::min(std::max(v, pol.lo[size_t(j)]), pol.hi[size_t(j)]);
        const double m = pol.prior * (c - pol.mu[size_t(j)]) / pol.sd[size_t(j)];
        acc[k] = std::isnan(m) ? 0.0f : (float)std::clamp(m, -3.4e38, 3.4e38);
      }
    }
    trees::walk(gr, x, w.bins.data(), acc);
    for (int k = 0; k < gr.K; k++) P[o + k] = (double)acc[k] * pol.sd[size_t(o + k)] + pol.mu[size_t(o + k)];
    o += gr.K;
  }
  for (int a = 0; a < A; a++) w.cost[a] = pol.target ? P[a] : std::exp2(P[A + a]) * nv + pol.alpha * std::exp2(P[a]) * raw;
}
// Lowest-cost eligible candidate, first on a tie. Fall back to PLAIN if none is eligible.
inline int choose(const Plan& M, const State& w, bool dict) {
  const Policy& pol = M.pol; const int A = (int)pol.act.size();
  int best = -1; double bv = 0;
  for (int a = 0; a < A; a++) {
    const Encoding e = candidate(M.type, pol.act[size_t(a)]);
    if (e == Encoding::Alp && !w.alp_enabled) continue;
    if (!dict && (e == Encoding::Dictionary || e == Encoding::DictionarySorted)) continue;
    if (best < 0 || w.cost[a] < bv) { bv = w.cost[a]; best = a; }
  }
  return best < 0 ? 0 : pol.act[size_t(best)];
}

// src: the page's n non-null values (aligned for the type); rows, nulls, logical, tz: the page's metadata. Runs the
// genome's features and trials and the model, and returns the candidate picked (an index in the type's list). done:
// the candidates the trials encoded (in w.enc), so the pick's encode can be skipped.
inline int pick(const Plan& M, State& w, const uint8_t* src, size_t n, size_t rows, size_t nulls, int logical, int tz, unsigned& done) {
  begin(M, w);
  // features, into a buffer reset for every page (a scheme writes only the features defined at its sample size)
  std::fill(w.out, w.out + feat::NOUT, feat::NA);
  for (int k = 0; k < 3; k++) if (M.G.sc[k].mask) scheme(M, w, k, src, n, M.G.sc[k].mask);
  done = trials(M, w, src, n, [&](Encoding e, int c) { return w.cd.encode(M.type, e, src, n, w.enc[c]); });
  infer(M, w, n, rows, nulls, logical, tz);
  return choose(M, w, true);
}

// ------------------------------------------------------------------ one page of a column chunk (append mode)
// A column chunk's dictionary as pick_append() reads it: the lookup map (value -> id) of its `size` entries, for the
// page's type (docs/API.md, "Chunk dictionaries").
struct ChunkRef {
  const codec::IdMap<uint32_t>& m32; const codec::IdMap<uint64_t>& m64; size_t size;
};
// The two dictionary features of scheme k against the chunk's dictionary (feat::vdict_chunk, feat::dict_probe_chunk),
// over the page-local ones, right after the scheme (its value table is still in s.vt).
template <class U>
PAGEENCODE_INLINE void chunk_features(const Plan& M, int k, const feat::Sample<U>& sm, feat::Scratch<U>& s, const codec::IdMap<U>& map,
                                      size_t before, float* out) {
  const auto& sc = M.G.sc[k];
  if (!sm.n) return;   // as scheme_body: no features
  if (sc.mask >> feat::VDICT & 1) out[feat::slot_offset(feat::VDICT)] = feat::vdict_chunk(s, sm.x, sm.n, sc.K, map, before);
  if (sc.mask >> feat::PRB_DICT & 1) feat::dict_probe_chunk(s, sm.x, sm.n, M.G.plevel, out + feat::slot_offset(feat::PRB_DICT), map, before);
}
// pick() for a page of a column chunk whose dictionary ch is not empty. The inputs that depend on the dictionary are
// the page's against ch: PRB_DICT and VDICT (chunk_features; the kernel skips the page-local DICT probe), and the DICT
// and DICT_SORTED trials, which encode chunk ids and only the new entries (Codecs::encode_chunk). The rest as pick().
inline int pick_append(const Plan& M, State& w, const uint8_t* src, size_t n, size_t rows, size_t nulls, int logical, int tz,
                       const ChunkRef& ch, unsigned& done) {
  begin(M, w); w.cd.next_chunk_item();
  std::fill(w.out, w.out + feat::NOUT, feat::NA);
  for (int k = 0; k < 3; k++) {
    const uint64_t mask = M.G.sc[k].mask;
    if (!mask) continue;
    scheme(M, w, k, src, n, mask & ~feat::B(feat::PRB_DICT));
    if (M.type == 0) chunk_features(M, k, w.m32[k], w.s32, ch.m32, ch.size, w.out);
    else chunk_features(M, k, w.m64[k], w.s64, ch.m64, ch.size, w.out);
  }
  done = trials(M, w, src, n, [&](Encoding e, int c) { return w.cd.encode_chunk(M.type, e, src, n, ch.m32, ch.m64, ch.size, w.enc[c]); });
  infer(M, w, n, rows, nulls, logical, tz);
  return choose(M, w, true);
}

}  // namespace policy
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_POLICY_HPP
