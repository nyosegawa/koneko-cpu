"""Install verified generation assets and optionally the bundled voices or recording encoder."""
import argparse
from pathlib import Path
import tempfile

import convert
import convert_voice
from download import digest, download, valid

FILES = {
    "cpp/model-tq2_1.gguf": (1029076832, "c6ad7ee1dbda3fd7a2b3dc3b8b1689f4687f761b7bd6509569b5592f543548f7"),
    "cpp/student_w4/decoder.pt": (312339253, "47ea803ad46a87f876c1b3b02f05e93dad15e4d2b58eafeb34884f52cdec0268"),
    "cpp/student_w4/voices.json": (41084348, "5aa77686471a5fedfb6452322bce06d8bfdec8af33329aa24f450b9d71918d8b"),
}
DECODER = (319455036, "6b01d3b1bc3ccf6f7626f2efaad26d7550649a855cb6437f6e23fd151f9999d0")


def fetch(root, tmp, name, keep=True):
    path = root / name
    if valid(path, *FILES[name]):
        return path
    part = tmp / path.name
    with part.open("wb") as f:
        download(name, f, 0, *FILES[name])
    return part.replace(path) if keep else part


def voice_weights(root, tmp):
    target = root / "voice.bin"
    receipt = root / ".voice-v1.sha256"
    if receipt.exists() and valid(target, 554375370, receipt.read_text().strip()):
        return
    output = tmp / "voice.bin"
    convert_voice.convert(root, root / "s3gen_meanflow.safetensors", output)
    with output.open("rb") as f:
        sha = digest(f, 554375370)
        if f.read(1):
            raise ValueError("unexpected voice weights size")
    output.replace(target)
    receipt.write_text(sha + "\n")


def install(root, voices=False, clone=False):
    folder = root / "cpp/student_w4"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        tmp = Path(work)
        fetch(root, tmp, "cpp/model-tq2_1.gguf")
        if voices:
            fetch(root, tmp, "cpp/student_w4/voices.json")
        decoder = folder / "decoder.bin"
        if not valid(decoder, *DECODER):
            source = fetch(root, tmp, "cpp/student_w4/decoder.pt", False)
            output = tmp / "decoder.bin"
            convert.convert(source, output)
            if not valid(output, *DECODER):
                raise ValueError("decoder conversion failed verification")
            output.replace(decoder)
            if source.parent == tmp:
                source.unlink()
        if clone:
            voice_weights(root, tmp)
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(f"{root}: {total:,} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--voices", action="store_true", help="also install the supplied voice collection")
    p.add_argument("--clone", action="store_true", help="also install voice.bin for making new voices")
    install(**vars(p.parse_args()))
