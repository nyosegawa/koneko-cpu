"""Render reports from tests/listen.py with a selected CPU kernel."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "tools")
from generate import conditioning, load_voice


def render(assets, dest, decoder):
    folder = assets / "cpp/student_w4"
    voice = conditioning(load_voice(folder / "voices.json", "Bella"))
    for report in sorted(dest.glob("*.json")):
        ids = json.loads(report.read_text())["chunks"][0]["audio_tokens"]
        request = " ".join(map(str, [*voice, *ids]))
        subprocess.run(["build/audio-check", decoder or folder / "decoder.bin", "2", "1", dest / (report.stem + "-ours.wav")],
                       input=request, text=True, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--decoder", type=Path)
    render(**vars(p.parse_args()))
