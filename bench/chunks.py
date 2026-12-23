"""Compare independent windows with whole-utterance decoding, at the same noise on the same frames."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
from generate import load_voice, conditioning


def bands(wav):
    # A 20 ms Hann window every 5 ms, with 80 triangular mel filters up to 12 kHz.
    frames = np.lib.stride_tricks.sliding_window_view(wav, 480)[::120]
    power = abs(np.fft.rfft(frames * np.hanning(480), n=512))**2
    hz = np.linspace(0, 12000, 257)
    mel = np.log1p(hz / 700)
    centers = np.linspace(0, mel[-1], 82)
    filters = np.maximum(0, 1 - abs(mel[:, None] - centers[1:-1]) / centers[1])
    return 10 * np.log10(np.maximum(1e-6, power @ filters))


def run(args, folder):
    root = args.assets / "cpp/student_w4"
    voice = load_voice(root / "voices.json", "Bella")
    ids = json.loads(args.report.read_text())["chunks"][0]["audio_tokens"]
    z, phase, noise = np.split(np.fromfile(args.ref / "noise.f32", "<f4"),
                               [80 * (len(ids) + len(voice["prompt_token"][0]) + 3) * 2,
                                80 * (len(ids) + len(voice["prompt_token"][0]) + 3) * 2 + 9])
    z = z.reshape(80, -1)
    noise = noise.reshape(9, -1)
    prefix = len(voice["prompt_token"][0]) * 2

    def window(start, stop):
        samples = slice(start * 960, (stop + 3) * 960)
        with (folder / "noise").open("wb") as f:
            np.concatenate((z[:, :prefix], z[:, prefix + 2 * start:prefix + 2 * (stop+3)]), axis=1).tofile(f)
            phase.tofile(f)
            noise[:, samples].tofile(f)
        request = " ".join(map(str, [*conditioning(voice), *ids[start:stop]]))
        times = subprocess.check_output(["build/audio-check", args.decoder or root / "decoder.bin", "2", "1",
                                         folder / "out.wav", folder, folder / "noise"], text=True, input=request)
        return np.fromfile(folder / "wav.f32", "<f4"), float(times.split()[-1])

    total = len(ids)
    whole, seconds = window(0, total)
    print("whole", seconds)
    for size in (44, 66):
        for margin in (0, 8, 16):
            joined = np.zeros_like(whole)
            elapsed = 0
            errors = []
            for i in range(0, total, size):
                start = max(0, i - margin)
                stop = min(total, i + size + margin)
                wav, t = window(start, stop)
                elapsed += t
                if not i:
                    first = t
                a, b = i * 960, min((i + size) * 960, len(whole))
                if stop == total and i + size >= total:
                    b = len(whole)
                if i and margin:
                    fade = np.linspace(0, 1, 960)
                    joined[a-960:a] *= 1 - fade
                    joined[a-960:a] += wav[a-960-start*960:a-start*960] * fade
                joined[a:b] = wav[a-start*960:b-start*960]
                if i:
                    errors.append((a, abs(float(joined[a] - joined[a-1]))))

            def snr(x, y):
                return 20*np.log10(np.linalg.norm(x) / np.linalg.norm(x-y))

            seams = np.concatenate([np.arange(t-1200, t+1200) for t, _ in errors])
            error = abs(bands(whole) - bands(joined))
            at = np.arange(len(error)) * 120 + 240
            near = np.any([abs(at - t) < 1200 for t, _ in errors], axis=0)
            print("mel MAE (dB)", error.mean(), "near seams", error[near].mean())
            print(size, margin, "first", first, "total", elapsed, "SNR", snr(whole, joined),
                  "seam SNR", snr(whole[seams], joined[seams]), "max jump", max(v for _, v in errors), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("--decoder", type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        run(p.parse_args(), Path(tmp))
