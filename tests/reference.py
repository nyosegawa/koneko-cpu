"""Generate local references with the speech-only upstream executable."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

LINES = {
    "en": "That sounds like a really long day. Do you want to talk about it?",
    "es": "Parece que ha sido un día muy largo. ¿Quieres contarme qué pasó?",
    "zh": "今天过得怎么样？想和我聊聊吗？",
}


def reference(exe, assets, out, threads):
    out.mkdir(parents=True, exist_ok=True)
    for lang, line in LINES.items():
        report = out / f"{lang}.json"
        force = out / f"{lang}.ids"
        cmd = [exe, "--decoder", "student_w4", "--assets", assets, "--tokens-only",
               "--voice", "Bella", "--text", line, "--no-normalize", "--seed", "1",
               "--threads", str(threads), "--report", report]
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = Path(tmp) / "raw"
            subprocess.run(cmd + ["--max-tokens", "132" if lang == "en" else "32"],
                           stdout=subprocess.DEVNULL, check=True)
            chunk, = json.loads(report.read_text())["chunks"]
            force.write_text(json.dumps(chunk["generated"]))
            subprocess.run(cmd + ["--force-tokens", force, "--logits", raw],
                           stdout=subprocess.DEVNULL, check=True)
            with raw.open("rb") as src, (out / f"{lang}.f32").open("wb") as dst:
                for _ in range(len(chunk["generated"]) + 1):
                    row = src.read(158241 * 4)
                    if len(row) != 158241 * 4:
                        raise ValueError("short logit dump")
                    dst.write(row[151669 * 4:])
                if src.read(1):
                    raise ValueError("extra logit rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("assets")
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=8)
    reference(**vars(p.parse_args()))
