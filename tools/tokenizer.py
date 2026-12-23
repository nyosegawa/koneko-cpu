"""The model's byte-level BPE, read from the GGUF file, for ordinary normalized sentences."""
import mmap
import re
import struct


def strings(data, name):
    """The items of the tokenizer's string array `name`."""
    key = f"tokenizer.ggml.{name}".encode()
    start = data.find(struct.pack("<Q", len(key)) + key)
    if start < 0:
        raise ValueError(f"the model has no tokenizer {name}")
    start += len(key) + 8
    kind, item, count = struct.unpack_from("<IIQ", data, start)
    if (kind, item) != (9, 8):
        raise ValueError("expected a GGUF string array")
    start += 16
    for _ in range(count):
        size, = struct.unpack_from("<Q", data, start)
        start += 8
        yield data[start:start+size].decode()
        start += size


def byte_characters():
    """The printable character that stands for each byte in the vocabulary."""
    spare = iter(range(256, 512))
    return [chr(b) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174 else chr(next(spare)) for b in range(256)]


class Tokenizer:
    pattern = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+"
                         r"|\s+(?!\S)|\s+")

    def __init__(self, model):
        with model.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            self.ids = {s: i for i, s in enumerate(strings(data, "tokens"))}
            self.rank = {s: i for i, s in enumerate(strings(data, "merges"))}
        self.characters = byte_characters()

    def encode(self, text):
        ids = []
        for piece in self.pattern.findall(text):
            parts = [self.characters[b] for b in piece.encode()]
            while len(parts) > 1:
                rank, i = min((self.rank.get(f"{a} {b}", float("inf")), i)
                              for i, (a, b) in enumerate(zip(parts, parts[1:])))
                if rank == float("inf"):
                    break
                parts[i:i+2] = [parts[i] + parts[i+1]]
            ids.extend(self.ids[s] for s in parts)
        return ids
