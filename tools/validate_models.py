"""Check release models against their manifests and inspect the fixed v1 prefix (Python 3.14+)."""
import csv
import hashlib
import math
import struct
import sys
from compression import zstd
from pathlib import Path


MAX_PAYLOAD = 64 << 20
MAX_FRAME = MAX_PAYLOAD + (MAX_PAYLOAD >> 8)  # ZSTD_compressBound at 64 MiB
FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def check_nodes(block, features, depth, leaves):
    """Check the pre-order traversal, child offsets, leaf numbering, and maximum depth."""
    pending = [(0, 0)]
    next_leaf = deepest = 0
    for i, (feature, _, flags, right, leaf) in enumerate(struct.iter_unpack("<HBBHH", block)):
        if not pending:
            raise ValueError("unreachable tree nodes")
        expected, level = pending.pop()
        if i != expected or leaf >= leaves:
            raise ValueError("invalid child offset or leaf index")
        deepest = max(deepest, level)
        if flags & 2:
            if feature >= features or level >= depth or flags & ~3:
                raise ValueError("invalid split node")
            pending.extend(((i + right, level + 1), (i + 1, level + 1)))
        else:
            if feature or right or flags & ~1 or leaf != next_leaf:
                raise ValueError("invalid leaf node")
            next_leaf += 1
    if pending or next_leaf != leaves or deepest != depth:
        raise ValueError("tree shape differs from header")


def check_leaf_values(block, encoding, scale):
    if encoding == 0:
        if any(not math.isfinite(x) for x, in struct.iter_unpack("<f", block)):
            raise ValueError("nonfinite leaf value")
    elif not math.isfinite(scale):
        raise ValueError("nonfinite leaf scale")
    elif abs(scale) * (128 if encoding == 1 else 32768) > FLOAT32_MAX:
        # For an unusually large scale, check the quantized values actually present.
        fmt = "<b" if encoding == 1 else "<h"
        if any(abs(scale * x) > FLOAT32_MAX for x, in struct.iter_unpack(fmt, block)):
            raise ValueError("scaled leaf exceeds float32 range")


def check_tree_layout(trees, columns, outputs):
    """Account for every byte in the tree section using the sizes of its numeric records."""
    offset = 0

    def take(size):
        nonlocal offset
        end = offset + size
        if end > len(trees):
            raise ValueError("truncated tree section")
        block = trees[offset:end]
        offset = end
        return block

    def count(low, high):
        value, = struct.unpack("<i", take(4))
        if not low <= value <= high:
            raise ValueError("tree field out of range")
        return value

    total_outputs = 0
    for _ in range(count(1, 2)):
        k = count(1, 16)
        total_outputs += k
        if not all(math.isfinite(x) for x in struct.unpack(f"<{k}f", take(4 * k))):
            raise ValueError("nonfinite tree base score")
        features = count(0, 4096)
        for _ in range(features):
            count(0, columns - 1)           # input column
        for _ in range(features):
            m = count(1, 254)
            cuts = struct.unpack(f"<{m}f", take(4 * m))
            if any(math.isnan(x) for x in cuts) or any(x > y for x, y in zip(cuts, cuts[1:])):
                raise ValueError("invalid cut points")
        for _ in range(count(1, 100000)):
            nodes = count(1, 65535)
            depth = count(0, 30)
            leaves = count(1, nodes)
            encoding = count(0, 2)          # float32, int8, int16
            check_nodes(take(8 * nodes), features, depth, leaves)
            scale = struct.unpack("<f", take(4))[0] if encoding else 1.0
            check_leaf_values(take(leaves * k * (4, 1, 2)[encoding]), encoding, scale)
    if offset != len(trees) or total_outputs != outputs:
        raise ValueError("tree data size or output count mismatch")


def check_genome(raw):
    for sample_size, layout, cap, mask in struct.iter_unpack("<IIIQ", raw[28:88]):
        if sample_size > 2**20 or layout > 3 or cap > 2**16 or mask >> 32:
            raise ValueError("invalid sampling scheme")
    lag_v, lag_d, probe, encoded, trial_level, trial = struct.unpack_from("<6I", raw, 88)
    if not (1 <= lag_v <= 64 and 1 <= lag_d <= 64 and 1 <= probe <= 22):
        raise ValueError("invalid lag or probe level")
    if encoded > 31 or trial > 31 or trial_level > 22 or bool(trial_level) != bool(trial):
        raise ValueError("invalid trial settings")
    return encoded | trial, trial


def check_policy(raw, actions, columns, outputs):
    encoded, trial = check_genome(raw)
    candidates = struct.unpack_from(f"<{actions}I", raw, 128)
    if max(candidates) >= 5 or len(set(candidates)) != actions:
        raise ValueError("invalid or duplicate candidate")
    inputs = list(struct.iter_unpack("BB", raw[152:152 + 2 * columns]))
    if len(set(inputs)) != columns:
        raise ValueError("duplicate input")
    limits = (9, 5, 5, 5, 86)
    for kind, arg in inputs:
        if kind >= len(limits) or arg >= limits[kind]:
            raise ValueError("invalid input source")
        if kind in (1, 2, 3) and not ((trial if kind == 3 else encoded) & (1 << arg)):
            raise ValueError("byte-count input has no corresponding trial or encoding")
    for slot, sample, dictionary in struct.iter_unpack("<iII", raw[372:372 + 12 * actions]):
        if not -1 <= slot <= 82 or sample > 2**20 or dictionary > 1:
            raise ValueError("invalid size probe")
    means = struct.unpack_from(f"<{outputs}d", raw, 432)
    deviations = struct.unpack_from(f"<{outputs}d", raw, 512)
    lo = struct.unpack_from(f"<{actions}d", raw, 592)
    hi = struct.unpack_from(f"<{actions}d", raw, 632)
    if not all(map(math.isfinite, (*means, *deviations, *lo, *hi))):
        raise ValueError("nonfinite policy coefficient")
    if min(deviations) <= 0 or any(low > high for low, high in zip(lo, hi)):
        raise ValueError("invalid standard deviation or size bounds")


def validate_model(path, entry):
    """Verify the file digest, frame, fixed header and unused slots. Return its tree digest."""
    size = path.stat().st_size
    if not 0 < size <= MAX_FRAME or size != int(entry["bytes"]):
        raise ValueError("invalid compressed file size")
    frame = path.read_bytes()
    if len(frame) != int(entry["bytes"]) or hashlib.sha256(frame).hexdigest() != entry["sha256"]:
        raise ValueError("size or SHA-256 differs from manifest")
    raw_size = zstd.get_frame_info(frame).decompressed_size
    if raw_size is None or not 676 < raw_size <= MAX_PAYLOAD:
        raise ValueError("invalid declared payload size")
    decoder = zstd.ZstdDecompressor()
    raw = decoder.decompress(frame, raw_size + 1)
    if not decoder.eof or decoder.unused_data or len(raw) != raw_size:
        raise ValueError("expected one complete zstd frame")

    magic, version, kind, level, alpha = struct.unpack_from("<8sIIId", raw)
    types = ("int32", "int64", "float64")
    if magic != b"PEMODEL\0" or version != 1 or kind >= len(types) or not math.isfinite(alpha):
        raise ValueError("invalid model header")
    if types[kind] != entry["type"] or level != int(entry["level"]) or not 1 <= level <= 22:
        raise ValueError("type or compression level differs from manifest")
    target, prior, actions = struct.unpack_from("<IdI", raw, 112)
    columns, = struct.unpack_from("<I", raw, 148)
    if target > 1 or not math.isfinite(prior) or not 1 <= actions <= 5 or not 1 <= columns <= 110:
        raise ValueError("invalid policy header")
    outputs = actions if target else 2 * actions

    check_policy(raw, actions, columns, outputs)

    # Offset, active count, capacity, and bytes per entry, in wire order.
    arrays = ((128, actions, 5, 4), (152, columns, 110, 2), (372, actions, 5, 12),
              (432, outputs, 10, 8), (512, outputs, 10, 8),
              (592, actions, 5, 8), (632, actions, 5, 8))
    for offset, count, capacity, width in arrays:
        if any(raw[offset + count * width : offset + capacity * width]):
            raise ValueError(f"nonzero padding in array at offset {offset}")
    tree_bytes, = struct.unpack_from("<I", raw, 672)
    trees = memoryview(raw)[676:]
    if len(trees) != tree_bytes:
        raise ValueError("tree size differs from remaining payload")
    check_tree_layout(trees, columns, outputs)
    return hashlib.sha256(trees).hexdigest()


def validate_bundle(bundle):
    with (bundle / "manifest.tsv").open() as file:
        entries = list(csv.DictReader(file, delimiter="\t"))
    expected = {e["file"] for e in entries}
    if len(entries) != len(expected):
        raise ValueError(f"{bundle}: duplicate manifest entries")
    if {p.name for p in bundle.glob("*.pemodel.zst")} != expected:
        raise ValueError(f"{bundle}: model files differ from manifest")
    for entry in entries:
        path = bundle / entry["file"]
        try:
            if path.name != f"{entry['type']}-CL{int(entry['level']):02d}-int16-quantized.pemodel.zst":
                raise ValueError("type or level differs from filename")
            digest = validate_model(path, entry)
        except (ValueError, zstd.ZstdError) as err:
            raise ValueError(f"{path}: {err}") from err
        print(f"{path}\t{digest}")


if __name__ == "__main__":
    bundles = sys.argv[1:] or sorted(p for p in (Path(__file__).resolve().parents[1] / "models").iterdir() if p.is_dir())
    for bundle in bundles:
        validate_bundle(Path(bundle))
