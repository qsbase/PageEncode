"""Release-validator regressions using a generated single-leaf model."""
import csv
import hashlib
import io
import struct
import sys
import tempfile
import unittest
from compression import zstd
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from validate_models import MAX_FRAME, validate_bundle


class ModelValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bundle = Path(tmp.name)
        self.path = self.bundle / "float64-CL01-int16-quantized.pemodel.zst"

    def write_model(self, base=0.0, scale=1.0, leaf=0, encoding=2, deviation=1.0):
        prefix = bytearray(676)
        struct.pack_into("<8sIIId", prefix, 0, b"PEMODEL\0", 1, 2, 1, 1.0)
        struct.pack_into("<3I", prefix, 88, 1, 1, 1)  # lags and probe level
        struct.pack_into("<IdI", prefix, 112, 1, 0.0, 1)  # combined score, one action
        struct.pack_into("<I", prefix, 148, 1)
        struct.pack_into("<i", prefix, 372, -1)
        struct.pack_into("<d", prefix, 512, deviation)
        trees = struct.pack("<IIf6I8x", 1, 1, base, 0, 1, 1, 0, 1, encoding)
        if encoding:
            trees += struct.pack("<f", scale)
        trees += struct.pack(("<f", "<b", "<h")[encoding], leaf)
        struct.pack_into("<I", prefix, 672, len(trees))
        frame = zstd.compress(prefix + trees)
        self.path.write_bytes(frame)
        with (self.bundle / "manifest.tsv").open("w", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(("file", "type", "level", "bytes", "sha256"))
            writer.writerow((self.path.name, "float64", 1, len(frame), hashlib.sha256(frame).hexdigest()))

    def test_single_model_bundle(self):
        for encoding in (0, 1, 2):
            self.write_model(leaf=-1, encoding=encoding)
            with redirect_stdout(io.StringIO()):
                validate_bundle(self.bundle)

    def test_oversize_file(self):
        self.write_model()
        with self.path.open("ab") as file:
            file.truncate(MAX_FRAME + 1)
        with self.assertRaisesRegex(ValueError, "compressed file size"):
            validate_bundle(self.bundle)

    def test_invalid_parameters(self):
        for kwargs, error in [
            ({"base": float("nan")}, "base score"),
            ({"encoding": 0, "leaf": float("inf")}, "leaf value"),
            ({"encoding": 1, "scale": float("-inf")}, "leaf scale"),
            ({"scale": 1e38, "leaf": 100}, "scaled leaf"),
            ({"deviation": 0.0}, "standard deviation"),
        ]:
            with self.subTest(kwargs=kwargs):
                self.write_model(**kwargs)
                with self.assertRaisesRegex(ValueError, error):
                    validate_bundle(self.bundle)

if __name__ == "__main__":
    unittest.main()
