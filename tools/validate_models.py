"""Check release models against their manifests and inspect the fixed v1 prefix (Python 3.14+)."""
import csv
import hashlib
import math
import struct
import sys
from compression import zstd
from pathlib import Path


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
        take(4 * k)                         # base scores
        features = count(0, 4096)
        for _ in range(features):
            count(0, columns - 1)           # input column
        for _ in range(features):
            take(4 * count(1, 254))         # cut points
        for _ in range(count(1, 100000)):
            nodes = count(1, 65535)
            count(0, 30)                    # depth
            leaves = count(1, nodes)
            encoding = count(0, 2)          # float32, int8, int16
            take(8 * nodes)
            if encoding:
                take(4)                     # quantization scale
            take(leaves * k * (4, 1, 2)[encoding])
    if offset != len(trees) or total_outputs != outputs:
        raise ValueError("tree data size or output count mismatch")


def validate_model(path, entry):
    """Verify the file digest, frame, fixed header and unused slots. Return its tree digest."""
    frame = path.read_bytes()
    if len(frame) != int(entry["bytes"]) or hashlib.sha256(frame).hexdigest() != entry["sha256"]:
        raise ValueError("size or SHA-256 differs from manifest")
    raw_size = zstd.get_frame_info(frame).decompressed_size
    if raw_size is None or not 676 < raw_size <= 64 * 1024 * 1024:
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
    expected = {f"{kind}-CL{level:02d}-int16-quantized.pemodel.zst"
                for kind in ("int32", "int64", "float64") for level in range(1, 23)}
    with (bundle / "manifest.tsv").open() as file:
        entries = list(csv.DictReader(file, delimiter="\t"))
    if len(entries) != len(expected) or {e["file"] for e in entries} != expected:
        raise ValueError(f"{bundle}: incomplete or duplicate manifest entries")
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
    bundles = sys.argv[1:] or sorted((Path(__file__).resolve().parents[1] / "models").iterdir())
    for bundle in bundles:
        validate_bundle(Path(bundle))
