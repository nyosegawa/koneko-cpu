"""Install verified generation assets and optionally the bundled voices or recording encoder."""
import argparse
from pathlib import Path
import tempfile

import convert
import convert_voice
from download import digest, download, valid

FILES = {
    "cpp/model-tq2_1.gguf": (1029076832, "c6ad7ee1dbda3fd7a2b3dc3b8b1689f4687f761b7bd6509569b5592f543548f7"),
    "cpp/default/voices.json": (96939292, "216b2432eed1d46169bcfd19ab8f15cc1695b3120825c6dbbd9b66e128754ee8"),
}


def fetch(root, tmp, name):
    path = root / name
    if valid(path, *FILES[name]):
        return path
    part = tmp / path.name
    with part.open("wb") as f:
        download(name, f, 0, *FILES[name])
    return part.replace(path)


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
    folder = root / "cpp/default"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        tmp = Path(work)
        fetch(root, tmp, "cpp/model-tq2_1.gguf")
        if voices:
            fetch(root, tmp, "cpp/default/voices.json")
        decoder = folder / "decoder.bin"
        receipt = folder / ".decoder-v2.sha256"
        if not receipt.exists() or not valid(decoder, convert.SIZE, receipt.read_text().strip()):
            source = root / convert.SOURCE
            if not source.is_file():
                source = tmp / convert.SOURCE
                with source.open("wb") as f:
                    download(convert.SOURCE, f, 0, *convert.SPAN, True)
            output = tmp / "decoder.bin"
            convert.convert(source, output)
            with output.open("rb") as f:
                sha = digest(f, convert.SIZE)
            output.replace(decoder)
            receipt.write_text(sha + "\n")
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
