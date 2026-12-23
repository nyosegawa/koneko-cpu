"""Pack the voice encoder networks from local snapshots or verified Hugging Face ranges."""
import argparse
from array import array
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import zlib

from convert import panels
from download import digest, download

# Each header and the one contiguous span of tensor data consumed by the encoder.
RANGES = {
    "speaker/model.safetensors": (
        (0, 4352, "35ddb32ab4b719f1cc66e9e4d6da2d0c883def33b4bf573522c5f833d6260ef0"),
        (4392, 17413848, "4763c5ee299bc4e22ab85d74727e59f66f335b222d8b9375de1cae7b4af69d08")),
    "lm/model-ternary.safetensors": (
        (0, 77976, "fb23fb3fcdb84ee9a8d651c9b72d90a69c1fde14f1355f271afebbd319c7f02c"),
        (670501016, 2109440, "b1d226ff7b74c98de7264f55340c5e22862352b9b44e86cc9d4f770824bf82ab")),
    "s3gen_meanflow.safetensors": (
        (0, 317168, "4f8f23743c4e1a3654a3ec24deeb1e1e34fd06c64734a68013dbbf1339dd7d1f"),
        (542189372, 522685664, "600feda9d388489095f714484c79451959502f028d583c899fc96f28cdafae0d")),
}


def write(f, name, x, shape):
    if len(shape) == 1:
        dims = (len(x), 0, 0)
    else:
        rows = shape[0]
        width = math.prod(shape[1:3]) if len(shape) == 4 else shape[1]
        dims = (rows, width, len(x) // (rows * width))
    f.write(struct.pack("<4I", len(name), *dims))
    f.write(name.encode("ascii"))
    if dims[1]:
        panels(f, x, *dims)
    else:
        f.write(x)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def sinc(low, band):
    result = array("f")
    for odd in (False, True):
        for lo, bw in zip(low, band):
            lo = f32(50 + abs(lo))
            hi = min(8000, f32(f32(lo + 50) + abs(bw)))
            left = []
            for i in range(125):
                t = f32(f32(math.tau) * f32((i - 125) / 16000))
                a, b = f32(lo * t), f32(hi * t)
                diff = math.cos(a) - math.cos(b) if odd else math.sin(b) - math.sin(a)
                window = .54 - .46 * math.cos(math.tau * i / 250)
                left.append(diff * window / (t * (hi - lo)))
            result.extend(left + [0 if odd else 1] + [(-x if odd else x) for x in reversed(left)])
    return result


def network(out, path, prefixes):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 2**20:
            raise ValueError("invalid safetensors header")
        table = json.loads(f.read(size))
        base = f.tell()

        def read(name):
            item = table[name]
            a, b = item["data_offsets"]
            kind = {"BF16": "H", "F32": "f"}[item["dtype"]]
            count = math.prod(item["shape"])
            x = array(kind)
            if not 0 < count <= 10000000 or a < 0 or b-a != count * x.itemsize:
                raise ValueError(f"invalid tensor {name}")
            f.seek(base + a)
            x.fromfile(f, count)
            if kind == "H":
                pairs = array("H", bytes(4 * count))
                pairs[1::2] = x
                return array("f", pairs.tobytes())
            return x

        if "sincnet." in prefixes:
            key = "sincnet.conv1d.0.filterbank."
            x = sinc(read(key + "low_hz_"), read(key + "band_hz_"))
            write(out, "sincnet.conv1d.0.weight", x, (80, 1, 251))
        for key in sorted(table):
            if not key.startswith(prefixes) or "filterbank." in key or key.endswith("num_batches_tracked"):
                continue
            x = read(key)
            write(out, key, x, [len(x)] if "fsmn_block" in key else table[key]["shape"])


def convert(model, s3, output):
    speaker = model / "speaker/model.safetensors"
    lm = model / "lm/model-ternary.safetensors"
    if sys.byteorder != "little" or output.resolve() in (speaker.resolve(), s3.resolve(), lm.resolve()):
        raise ValueError("use a separate output file on a little-endian host")
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        sources = {}
        for name, ranges in RANGES.items():
            local = s3 if name.startswith("s3gen") else model / name
            if local.is_file():
                with local.open("rb") as src:
                    for start, size, sha in ranges:
                        src.seek(start)
                        if digest(src, size) != sha:
                            raise ValueError(f"{local}: SHA-256 mismatch")
                sources[name] = local
            else:
                dest = Path(work) / Path(name).name
                with dest.open("wb") as f:
                    for start, size, sha in ranges:
                        download(name, f, start, size, sha, True)
                sources[name] = dest
        pack(sources["speaker/model.safetensors"], sources["lm/model-ternary.safetensors"],
             sources["s3gen_meanflow.safetensors"], output)


def pack(speaker, lm, s3, output):
    with output.open("wb") as out:
        out.write(b"KNREF001")
        out.write(zlib.decompress(Path(__file__).with_name("filters.z").read_bytes()))
        network(out, speaker, ("sincnet.", "tdnns.", "embedding."))
        network(out, lm, ("spk_proj.",))
        network(out, s3, ("tokenizer.", "speaker_encoder."))
        out.write(bytes(16))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("s3", type=Path)
    p.add_argument("output", type=Path)
    convert(**vars(p.parse_args()))
