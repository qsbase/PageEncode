// The compact tree model: its parser (every field the walker reads is checked, so a corrupt or untrusted model is
// refused, not run) and the walker.
#ifndef PAGEENCODE_DETAIL_TREES_HPP
#define PAGEENCODE_DETAIL_TREES_HPP
#include "common.hpp"

namespace pageencode {
namespace detail {
namespace trees {

// Format (little-endian int32 fields): groups; per group K, base[K], F, cols[F], cut tables
// (m, then m fp32), T trees; per tree n, depth, nleaves, leaf format (0 fp32, 1 int8 or 2 int16 with one fp32 scale
// per tree), n nodes of 8 bytes, leaves.
struct Node { uint16_t lf; uint8_t bin; uint8_t flags; uint16_t right; uint16_t leaf; };
static_assert(sizeof(Node) == 8, "Node is the file's 8-byte node");
struct Group {
  int K = 0, F = 0, T = 0; std::vector<float> base; std::vector<int> cols; std::vector<std::vector<float>> cuts;
  std::vector<uint32_t> off, loff; std::vector<int> depth, bdepth; std::vector<Node> nodes; std::vector<float> leaves;
};

// ncol: the model's input columns (every column index must be below it).
inline std::vector<Group> parse(const uint8_t* p, size_t size, int ncol) {
  Reader in{p, p + size, "model trees"};
  const int ng = in.get<int32_t>(); if (ng < 1 || ng > 2) fail("bad model groups");
  std::vector<Group> gs(static_cast<size_t>(ng));
  for (auto& g : gs) {
    g.K = in.get<int32_t>(); if (g.K < 1 || g.K > 16) fail("bad model outputs");
    g.base.resize(size_t(g.K)); in.get_array(g.base.data(), size_t(g.K));
    g.F = in.get<int32_t>(); if (g.F < 0 || g.F > 4096) fail("bad model features");
    g.cols.resize(size_t(g.F)); in.get_array(g.cols.data(), size_t(g.F));
    for (int c : g.cols) if (c < 0 || c >= ncol) fail("model column out of range");
    g.cuts.resize(size_t(g.F));
    for (auto& c : g.cuts) {   // sorted, no NaN: the walker's binary search needs it
      const int m = in.get<int32_t>(); if (m < 1 || m > 254) fail("bad cut table"); c.resize(size_t(m)); in.get_array(c.data(), size_t(m));
      for (size_t i = 0; i < c.size(); i++) if (std::isnan(c[i]) || (i && !(c[i - 1] <= c[i]))) fail("bad cut table");
    }
    g.T = in.get<int32_t>(); if (g.T < 1 || g.T > 100000) fail("bad tree count");
    for (int t = 0; t < g.T; t++) {
      const int n = in.get<int32_t>(), d = in.get<int32_t>(), nl = in.get<int32_t>(), fmt = in.get<int32_t>();
      if (n < 1 || n > 65535 || d < 0 || d > 30 || nl < 1 || nl > n || fmt < 0 || fmt > 2) fail("bad tree");
      g.off.push_back(uint32_t(g.nodes.size())); g.loff.push_back(uint32_t(g.leaves.size() / size_t(g.K))); g.depth.push_back(d);
      const size_t o = g.nodes.size(); g.nodes.resize(o + size_t(n));
#if PAGEENCODE_BIG_ENDIAN
      {   // the file's 8-byte nodes, little-endian, field by field
        const uint8_t* q = in.take(size_t(n) * sizeof(Node));
        for (int k = 0; k < n; k++) {
          Node& w = g.nodes[o + size_t(k)]; const uint8_t* b = q + size_t(k) * sizeof(Node);
          w.lf = load_le<uint16_t>(b); w.bin = b[2]; w.flags = b[3]; w.right = load_le<uint16_t>(b + 4); w.leaf = load_le<uint16_t>(b + 6);
        }
      }
#else
      in.get_array(&g.nodes[o], size_t(n));
#endif
      for (int k = 0; k < n; k++) { const Node& w = g.nodes[o + size_t(k)];
        // every field the walker reads: it reads bins[lf] at every step, also on a leaf, whose lf must be 0 (bins holds
        // at least one entry); a leaf's right offset is 0, so the walker stays on it
        if ((w.flags & 2) ? (w.lf >= g.F || k + w.right >= n || k + 1 >= n || w.leaf >= nl) : (w.leaf >= nl || w.right != 0 || w.lf != 0 || (w.flags & ~1) != 0))
          fail("bad tree node"); }
      {   // pre-order: node k's children are k + 1 and k + right; every node reached once, its leaves numbered in
          // order, internal nodes above depth d (the walker takes d steps; a leaf keeps it in place, right = 0)
        std::vector<std::pair<int, int>> st{{0, 0}}; int next = 0, leaves = 0, deepest = 0;
        while (!st.empty()) {
          const auto [k, dk] = st.back(); st.pop_back(); const Node& w = g.nodes[o + size_t(k)];
          if (k != next++) fail("bad tree shape");
          deepest = std::max(deepest, dk);
          if (w.flags & 2) { if (dk >= d) fail("bad tree depth"); st.push_back({k + w.right, dk + 1}); st.push_back({k + 1, dk + 1}); }
          else if (w.leaf != leaves++) fail("bad leaf order");
        }
        if (next != n || leaves != nl || deepest != d) fail("bad tree shape");
      }
      const size_t lo = g.leaves.size(), cnt = size_t(nl) * size_t(g.K); g.leaves.resize(lo + cnt);
      if (fmt == 0) in.get_array(&g.leaves[lo], cnt);
      else if (fmt == 1) {   // int8 leaves, expanded to fp32 once here
        const float sc = in.get<float>(); const uint8_t* q = in.take(cnt);
        for (size_t i = 0; i < cnt; i++) g.leaves[lo + i] = sc * (float)int8_t(q[i]);
      } else {   // int16 leaves (the shipping format), expanded to fp32 once here
        const float sc = in.get<float>(); const uint8_t* q = in.take(2 * cnt);
        for (size_t i = 0; i < cnt; i++) g.leaves[lo + i] = sc * (float)get_le<int16_t>(q + 2 * i);
      }
    }
    for (int t = 0; t < g.T; t += 8) { int d = 0; for (int w = t; w < std::min(t + 8, g.T); w++) d = std::max(d, g.depth[size_t(w)]); g.bdepth.push_back(d); }
  }
  if (in.left()) fail("trailing model tree bytes");
  return gs;
}

template <int W>
inline void wblock(const Group& g, int t0, int d, const uint8_t* bins, float* acc) {
  uint32_t idx[W];
  for (int w = 0; w < W; w++) idx[w] = g.off[size_t(t0 + w)];
  for (int l = 0; l < d; l++)
    for (int w = 0; w < W; w++) {
      const Node& n = g.nodes[idx[w]]; uint32_t v = bins[n.lf];
      uint32_t left = (v <= n.bin) ^ ((v == 255) & (n.flags & 1)), l1 = (n.flags >> 1) & 1;
      idx[w] += (l1 & (0u - left)) | (n.right & (left - 1u));
    }
  for (int w = 0; w < W; w++) { const float* lv = &g.leaves[((size_t)g.loff[size_t(t0 + w)] + g.nodes[idx[w]].leaf) * size_t(g.K)]; for (int k = 0; k < g.K; k++) acc[k] += lv[k]; }
}
// one group's outputs, from start values acc (the base score, or the base margin when the model has a prior);
// bins: at least F + 1 entries
inline void walk(const Group& g, const float* x, uint8_t* bins, float* acc) {
  for (int f = 0; f < g.F; f++) { float v = x[g.cols[size_t(f)]]; const auto& c = g.cuts[size_t(f)]; bins[f] = std::isnan(v) ? 255 : (uint8_t)(std::upper_bound(c.begin(), c.end(), v) - c.begin()); }
  int t = 0, b = 0;
  for (; t + 8 <= g.T; t += 8, b++) wblock<8>(g, t, g.bdepth[size_t(b)], bins, acc);
  for (; t < g.T; t++) wblock<1>(g, t, g.depth[size_t(t)], bins, acc);
}

}  // namespace trees
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_TREES_HPP
