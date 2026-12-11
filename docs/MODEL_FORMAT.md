# Model file format

PageEncode stores models as `.pemodel.zst` files. Pass the compressed file to `Model::load_file(path)`,
or pass its bytes to `Model::load(data, size)`. The loader handles decompression.

## Model bundles

`models/x86-64-zstd-1.5.7/` and `models/mac-arm-zstd-1.5.7/` each contain a model for every combination of
physical type (`int32`, `int64`, or `float64`) and zstd level (1 through 22). Either bundle works on either architecture
with the bundled zstd 1.6.0.

Choose the file named `<type>-CL<two-digit level>-int16-quantized.pemodel.zst` for the page's type and
[effective zstd level](API.md#encoding-heuristic). For example, `CL07` selects a model for pages compressed at level 7.
The model files themselves use level 22. Each bundle's `manifest.tsv` lists filenames, types, page compression
levels, file sizes, and SHA-256 checksums.

From the repository root, `python3 tools/validate_models.py` checks each model against its bundle manifest
and prints the SHA-256 digest of its tree section. It checks file sizes, header fields, padding, tree structure,
and the numeric parameters used for prediction. The script requires Python 3.14 or later.

## Version 1 layout

The model version matches the library's major version. Minor and patch releases share the same model format.

One zstd frame holds a 676-byte prefix followed by the trees. The frame declares the decompressed size
(at most 64 MiB). The tables list fields in wire order, little-endian, with no alignment padding.

| Field | Type | Contents |
| --- | --- | --- |
| Magic | 8 bytes | `PEMODEL\0` |
| Version | u32 | 1 |
| Physical type | u32 | 0 = INT32, 1 = INT64, 2 = DOUBLE |
| Compression level | u32 | Page compression level, 1 to 22 |
| Alpha | f64 | Price of a stored byte in ns/byte |
| Genome and policy | 644 bytes | Sampling, trials, and prediction settings, listed below |
| Tree data size | u32 | Number of bytes following the prefix |
| Tree data | bytes | Tree groups, cut tables, nodes, and leaves. [Tree reader](../include/pageencode/detail/trees.hpp) |

### Genome and policy

The first 84 bytes specify what to measure on a page. The next 560 describe how those measurements
map to tree inputs and how to convert tree outputs into a cost for each candidate encoding.

| Field | Type | Contents |
| --- | --- | --- |
| Sampling schemes | 3 records of (u32, u32, u32, u64) | Sample size (0 to 2^20), layout (0 to 3), distinct-value cap (0 to 2^16), feature mask |
| Value lag, delta lag | 2 u32 values | Each 1 to 64 |
| Probe level | u32 | Zstd level for sample compression, 1 to 22 |
| Encoded candidates | u32 | Five-bit candidate mask |
| Trial level | u32 | Zstd level for full-page trial compression. Zero when the trial mask is empty, otherwise 1 to 22. |
| Trial candidates | u32 | Five-bit mask selecting which encodings to trial-compress |
| Target | u32 | 0 predicts size and time separately, 1 predicts a combined score |
| Prior weight | f64 | Weight on the compression probe's estimate |
| Candidate count (`A`) | u32 | 1 to 5 |
| Candidates | 5 u32 values | First `A` candidate indices in model output order |
| Input count (`ncol`) | u32 | 1 to 110 |
| Inputs | 110 pairs of (u8 kind, u8 index) | First `ncol` pairs identify input columns in the order the trees expect |
| Size probes | 5 records of (i32, u32, u32) | First feature slot (-1 for none), sample size, and dictionary flag (0 or 1) for each candidate |
| Means | 10 f64 values | One mean per active output |
| Standard deviations | 10 f64 values | One standard deviation per active output |
| Lower bounds | 5 f64 values | Lower limit on the size estimate for each active candidate |
| Upper bounds | 5 f64 values | Upper limit on the size estimate for each active candidate |

For separate predictions, the first `A` outputs are sizes and the next `A` are times.
For combined scores there are `A` outputs. Candidate indices and input pairs must each
be unique within their active entries. All bytes in unused array entries must be zero.

Candidate indices 0 to 4 denote PLAIN, BSS, DBP, DICT, DICT_SORTED for integers, and
PLAIN, BSS, DICT, DICT_SORTED, ALP for doubles.

### Input column codes

Each pair in the `Inputs` field identifies one measurement. The first byte gives its kind.
The second selects a page property, encoding, or feature slot, depending on the kind.
For example, `(0, 1)` tells the model to use the page's null fraction for that input column.

| Kind | Measurement | Meaning of the index |
| --- | --- | --- |
| 0 | Page property | 0 = log2 of the non-null count (at least one before taking the log), 1 = null fraction, 2 to 7 = logical-type indicators, 8 = UTC flag |
| 1 | Encoded byte count | Candidate index |
| 2 | Dictionary byte count | Candidate index |
| 3 | Trial compressed byte count | Candidate index |
| 4 | Sampled feature | Feature slot, 0 to 85 |
