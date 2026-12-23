"""Pack the S3Gen meanflow decoder with standard Python."""
import argparse
from array import array
import json
import math
import operator
from pathlib import Path
import struct
import sys

from download import digest

SOURCE = "s3gen_meanflow.safetensors"
SIZE = 257345840
SPAN = (542189372, "c62352e71f001fe8a1cc0809530379b79f530c537fc3ec4f2c425a348d703484")


def panels(f, x, rows, width, taps, transpose=False, reduced=False):
    for start in range(0, rows, 32):
        for tap in range(taps):
            block = array("f", bytes(4 * 32 * width))
            for lane in range(min(32, rows - start)):
                r = start + lane
                if transpose:
                    block[lane::32] = x[r*taps+tap::rows*taps]
                else:
                    block[lane::32] = x[r*width*taps+tap:(r+1)*width*taps:taps]
            if reduced:
                halves = bf16(block)
                pairs = array("H", bytes(len(block)*2))
                for lane in range(32):
                    pairs[2*lane::64] = halves[lane::64]
                    pairs[2*lane+1::64] = halves[lane+32::64]
                f.write(pairs)
            else:
                f.write(block)


def bf16(x):
    # Round finite FP32 lanes to nearest even in parallel using Python's arbitrary precision ints.
    bits = int.from_bytes(x.tobytes(), "little")
    ones = int.from_bytes(b"\x01\0\0\0" * len(x), "little")
    bits += ones * 32767 + ((bits >> 16) & ones)
    return array("H", bits.to_bytes(len(x)*4, "little"))[1::2]


class Writer:
    def __init__(self, src, out):
        self.src, self.out = src, out
        self.table = json.loads(src.read(struct.unpack("<Q", src.read(8))[0]))
        self.base = src.tell()
        self.out.write(b"KNAUD002")
        self.layout = 2166136261

    def read(self, key):
        item = self.table[key]
        start, end = item["data_offsets"]
        self.src.seek(self.base + start)
        return array("f", self.src.read(end-start))

    def header(self, *dims):
        self.out.write(struct.pack("<3I", *dims))
        for d in dims:
            self.layout = ((self.layout ^ d) * 16777619) & 0xffffffff

    def vector(self, x):
        self.header(len(x), 0, 0)
        self.out.write(x)

    def layer(self, name, bias=True, transpose=False):
        key = name + ".weight"
        if key in self.table:
            x = self.read(key)
        else:
            key = name + ".parametrizations.weight.original1"
            x = self.read(key)
            gains = self.read(key[:-1] + "0")
            width = len(x) // len(gains)
            for i, gain in enumerate(gains):
                part = x[i*width:(i+1)*width]
                scale = gain / math.sqrt(sum(map(operator.mul, part, part)))
                x[i*width:(i+1)*width] = array("f", (v*scale for v in part))
        shape = self.table[key]["shape"]
        if len(shape) == 1:
            self.vector(x)
        else:
            rows, width = shape[:2][::-1] if transpose else shape[:2]
            taps = math.prod(shape[2:])
            self.header(rows, width, taps)
            panels(self.out, x, rows, width, taps, transpose, True)
        if bias:
            self.vector(self.read(name + ".bias"))

    def linear(self, name, x, bias=True):
        weights = self.read(name + ".weight")
        n = len(x)
        y = self.read(name + ".bias") if bias else array("f", [0]) * (len(weights)//n)
        for i in range(len(y)):
            y[i] += sum(map(operator.mul, weights[i*n:(i+1)*n], x))
        return y

    def times(self, base):
        times = []
        for t in (0, 500, 1000):
            angles = [t * math.exp(-math.log(10000)*i/159) for i in range(160)]
            x = [fn(a) for fn in (math.sin, math.cos) for a in angles]
            y = self.linear(base + "time_mlp.linear_1", x)
            times.append(self.linear(base + "time_mlp.linear_2", [a/(1+math.exp(-a)) for a in y]))
        for i, j in ((0, 2), (0, 1), (1, 2)):
            mixed = self.linear(base + "time_embed_mixer", times[i]+times[j], False)
            yield [v * math.tanh(math.log1p(math.exp(v))) for v in mixed]

    def encoder(self):
        self.layer("flow.spk_embed_affine_layer")
        self.vector(bf16(self.read("flow.input_embedding.weight")))
        base = "flow.encoder."
        for stage in ("", "up_"):
            if stage:
                self.layer(base + "up_layer.conv")
            for i in range(2):
                self.layer(base + stage + f"embed.out.{i}")
            if not stage:
                for i in (1, 2):
                    self.layer(base + f"pre_lookahead_layer.conv{i}")
            for i in range(4 if stage else 6):
                layer = base + stage + f"encoders.{i}."
                self.layer(layer + "norm_mha")
                attn = layer + "self_attn."
                for key in ("q", "k", "v", "pos"):
                    self.layer(attn + "linear_" + key, key != "pos")
                for key in ("u", "v"):
                    self.vector(self.read(attn + "pos_bias_" + key))
                self.layer(attn + "linear_out")
                self.layer(layer + "norm_ff")
                for j in (1, 2):
                    self.layer(layer + f"feed_forward.w_{j}")
        self.layer(base + "after_norm")
        self.layer("flow.encoder_proj")

    def estimator(self):
        base = "flow.decoder.estimator."
        times = list(self.times(base))
        blocks = ["down_blocks.0", *(f"mid_blocks.{i}" for i in range(12)), "up_blocks.0"]
        for block in blocks:
            prefix = base + block
            for part in (1, 2):
                layer = prefix + f".0.block{part}.block."
                self.layer(layer + "0")
                self.layer(layer + "2")
                if part == 1:
                    offsets = array("f")
                    for time in times:
                        offsets.extend(self.linear(prefix + ".0.mlp.1", time))
                    self.vector(offsets)
            self.layer(prefix + ".0.res_conv")
            for i in range(4):
                layer = prefix + f".1.{i}."
                self.layer(layer + "norm1")
                for key in ("q", "k", "v"):
                    self.layer(layer + "attn1.to_" + key, False)
                for key in ("attn1.to_out.0", "norm3", "ff.net.0.proj", "ff.net.2"):
                    self.layer(layer + key)
            if block in (blocks[0], blocks[-1]):
                self.layer(prefix + ".2")
        for name in ("final_block.block.0", "final_block.block.2", "final_proj"):
            self.layer(base + name)

    def vocoder(self):
        for i in range(0, 10, 2):
            self.layer(f"mel2wav.f0_predictor.condnet.{i}")
        self.layer("mel2wav.f0_predictor.classifier")
        for key in ("weight", "bias"):
            self.vector(self.read("mel2wav.m_source.l_linear." + key))
        self.vector(array("f", (.5-.5*math.cos(math.tau*i/16) for i in range(16))))
        self.layer("mel2wav.conv_pre")
        for i in range(3):
            self.layer(f"mel2wav.ups.{i}", transpose=True)
            self.layer(f"mel2wav.source_downs.{i}")
            for block in [f"source_resblocks.{i}", *(f"resblocks.{3*i+j}" for j in range(3))]:
                for j in range(3):
                    for k in (1, 2):
                        alpha = self.read(f"mel2wav.{block}.activations{k}.{j}.alpha")
                        self.vector(alpha)
                        self.vector(array("f", (1/(a+1e-9) for a in alpha)))
                        self.layer(f"mel2wav.{block}.convs{k}.{j}")
        self.layer("mel2wav.conv_post")
        self.vector(array("f", [0]*480 + [.5-.5*math.cos(math.pi*i/479) for i in range(480)]))


def convert(source, output):
    if sys.byteorder != "little" or source.resolve() == output.resolve():
        raise ValueError("use a separate output file on a little-endian host")
    with source.open("rb") as src:
        if digest(src, SPAN[0]) != SPAN[1]:
            raise ValueError("decoder source SHA-256 mismatch")
        src.seek(0)
        with output.open("wb") as out:
            writer = Writer(src, out)
            for fn in (writer.encoder, writer.estimator, writer.vocoder):
                fn()
            if writer.layout != 445848492 or out.tell() != SIZE:
                raise ValueError("unexpected decoder layout")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    folder = args.assets / "cpp/default"
    folder.mkdir(parents=True, exist_ok=True)
    convert(args.assets / SOURCE, args.output or folder / "decoder.bin")
