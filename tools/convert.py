"""Convert the official frozen student_w4 decoder with standard Python."""
import argparse
from array import array
import hashlib
import math
from pathlib import Path
import pickle
import struct
import sys
import zipfile

KINDS = {"FloatStorage": "f", "LongStorage": "q", "DoubleStorage": "d"}


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: (storage, offset, size, stride)
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        if module == "torch" and name in KINDS:
            return KINDS[name]
        raise pickle.UnpicklingError(f"unexpected {module}.{name}")

    def persistent_load(self, pid):
        return pid[1], pid[2]


def panels(f, x, rows, width, taps, transpose=False):
    for start in range(0, rows, 32):
        for tap in range(taps):
            block = array("f", bytes(4 * 32 * width))
            for lane in range(min(32, rows - start)):
                r = start + lane
                if transpose:
                    block[lane::32] = x[r*taps+tap::rows*taps]
                else:
                    block[lane::32] = x[r*width*taps+tap:(r+1)*width*taps:taps]
            f.write(block)


def convert(source, output):
    if sys.byteorder != "little" or source.resolve() == output.resolve():
        raise ValueError("use a separate output file on a little-endian host")
    with zipfile.ZipFile(source) as archive:
        constants = Reader(archive.open("decoder/constants.pkl")).load()
        fingerprint = hashlib.sha256(str([list(c[2]) for c in constants]).encode()).hexdigest()
        if fingerprint != "8e1b7664bce376f410efe8af0d334f23cae84f5e2c414abe6990e2c19f56c018":
            raise ValueError(f"unsupported decoder layout {fingerprint}")
        with output.open("wb") as f:
            f.write(b"KNAUD001")
            for i, ((kind, key), offset, shape, stride) in enumerate(constants):
                x = array(kind, archive.read("decoder/constants/" + key))
                n = math.prod(shape)
                if offset or len(x) != n or len(shape) != len(stride) or any(
                        d > 1 and stride[j] != math.prod(shape[j+1:]) for j, d in enumerate(shape)):
                    raise ValueError(f"noncontiguous constant {i}")
                if kind != "f":
                    x = array("f", x)
                swap = i in (1145, 1245, 1345)
                if (len(shape) >= 2 and shape[0] > 1 and i != 3 and tuple(shape) != (8, 46)) or i == 1125:
                    rows, width = shape[:2][::-1] if swap else shape[:2]
                    taps = n // (rows * width)
                    f.write(struct.pack("<III", rows, width, taps))
                    panels(f, x, rows, width, taps, swap)
                else:
                    f.write(struct.pack("<III", n, 0, 0))
                    f.write(x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    folder = args.assets / "cpp/student_w4"
    convert(folder / "decoder.pt", args.output or folder / "decoder.bin")
