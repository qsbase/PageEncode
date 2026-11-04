# Model file format

## Binary layout

A model file is exactly one zstd frame with its content size declared, capped at 64 MiB decompressed. The fields
below are little-endian. The frame payload ends at the end of the trees.

| Field | Type | Contents |
| --- | --- | --- |
| magic | 8 bytes | `PEMODEL\0` |
| version | u32 | 1 |
| metadata size | u32 | |
| metadata | bytes | Opaque JSON exposed by `Model::metadata()`. |
| type | u32 | 0 int32, 1 int64, 2 double |
| genome | | 3 schemes of (u32 sample size S ≤ 2^20, u32 layout 0–3, u32 distinct cap K ≤ 2^16, u64 feature mask); u32 lagv, lagd (1–64), probe level (1–22), encoded candidates (5-bit mask), trial level (0–22), trial candidates (5-bit mask) |
| policy | | u32 target (0: time and size per candidate, 1: a score); f64 alpha; f64 prior weight; u32 A (1–5) candidates, A × u32 candidate index; u32 ncol, ncol × (u32 kind, u32 arg); A × (i32 probe slot or -1, u32 sample size, u32 has dictionary); f64 mu, sd (one per output: A or 2A), f64 lo, hi (A each) |
| trees size | u32 | |
| trees | bytes | compact tree groups, cut tables, tree nodes, and leaves. See [the tree reader](../include/pageencode/detail/trees.hpp) for their layout. |

Candidates are indices into the type's list: integers PLAIN, BSS, DBP, DICT, DICT_SORTED; doubles PLAIN, BSS, DICT,
DICT_SORTED, ALP. Model column kinds: 0 page metadata (0–8: log2 values, null share, six logical-type one-hots,
UTC), 1 encoded bytes of a candidate, 2 its dictionary bytes, 3 its trial's compressed bytes, 4 a feature slot. A
column of kind 1 or 2 must name an encoded or trial candidate, kind 3 a trial candidate.

The loader checks every field before use (ranges, counts against the bytes left, tree shapes, sorted cut tables,
finite policy values) and throws `pageencode::Error` on anything else.
