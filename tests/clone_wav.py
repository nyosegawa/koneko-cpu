"""Exercise PCM sign extension, floating-point data, channel mixing and rejection of unusable input."""
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, "tools")
from clone import read_wav


def check(path):
    def decode(tag, bits, channels, data):
        step = bits // 8 * channels
        fmt = struct.pack("<HHIIHH", tag, channels, 16000, 16000 * step, step, bits)
        body = b"WAVEJUNK\x01\x00\x00\x00x\0fmt " + struct.pack("<I", len(fmt)) + fmt
        body += b"data" + struct.pack("<I", len(data)) + data
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        return read_wav(path)

    for bits in (16, 24, 32, 64):
        def encode(x):
            if bits >= 32:
                return struct.pack("<f" if bits == 32 else "<d", x)
            return int(x * 2**(bits-1)).to_bytes(bits//8, "little", signed=True)

        for channels in (1, 2):
            pattern = [-.75, .5, -.25, .125]
            data = b"".join(encode(v) for v in pattern)
            rate, samples = decode(1 if bits < 32 else 3, bits, channels, data * (4000 * channels))
            expected = pattern if channels == 1 else [-.125, -.0625]
            if rate != 16000 or len(samples) != rate or list(samples) != expected * (rate // len(expected)):
                raise ValueError("WAV samples changed")

    for bad in (bytes(32000), b"\xff\x7f"*16000, struct.pack("<hh", -600, 700)*10):
        try:
            decode(1, 16, 1, bad)
        except ValueError:
            continue
        raise ValueError("accepted an unusable recording")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp) / "input.wav")
