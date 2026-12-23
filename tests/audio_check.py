"""Compare the decoder with tests/audio_reference.py at fixed noise."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from generate import load_voice, conditioning


def compare(ref, output, steps):
    limits = {"xs0": .012, "h": .01, "input445": .012, "f0": .12, "input463": .001,
              "input490": .15, "input516": .26, "input543": .35, "x425": .25, "wav": .65}
    bad = []
    blocks = [f"time{t}-block{i}" for t in range(steps-1, 2*steps-1) for i in range(14)]
    for name in [*limits, *blocks]:
        a, b = (np.fromfile(p / (name + ".f32"), dtype="<f4").astype(float) for p in (ref, output))
        err = np.linalg.norm(a - b) / np.linalg.norm(a)
        print(f"{name:10} relative RMS {err:.6f} max {abs(a-b).max():.6f}")
        if name == "wav":
            print(f"SNR {-20*np.log10(err):.2f} dB")
        if not err <= limits.get(name, .05):
            bad.append(name)
    if bad:
        raise ValueError(f"divergence at {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("--voice-file", type=Path)
    p.add_argument("--voice", default="Bella")
    p.add_argument("--decoder", type=Path)
    p.add_argument("--steps", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    folder = args.assets / "cpp/default"
    voice = load_voice(args.voice_file or folder / "voices.json", args.voice)
    ids = json.loads(args.report.read_text())["chunks"][0]["audio_tokens"]
    request = " ".join(map(str, [*conditioning(voice), *ids]))
    with tempfile.TemporaryDirectory() as tmp:
        for threads in (1, 2):
            wav = Path(tmp) / "out.wav"
            subprocess.run(["build/audio-check", args.decoder or folder / "decoder.bin", str(threads),
                            "1", wav, tmp, args.ref / "noise.f32", str(args.steps)], input=request, text=True, check=True)
            if threads == 1:
                compare(args.ref, Path(tmp), args.steps)
                first = (Path(tmp) / "wav.f32").read_bytes()
            elif first != (Path(tmp) / "wav.f32").read_bytes():
                raise ValueError("waveform depends on thread count")
