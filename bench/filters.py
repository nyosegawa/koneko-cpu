"""Rebuild the fixed DSP table only. No checkpoint or speech data is read."""
import math
from pathlib import Path
import struct

import librosa
import numpy as np
import zlib
import io
import soxr
import torch
from torchaudio.compliance.kaldi import get_mel_banks



def write(out, key, array):
    a = np.asarray(array, dtype="<f4")
    if key.startswith("hq."):
        a[np.abs(a) < 1e-8] = 0
    out.write(struct.pack("<4I", len(key), a.size, 0, 0))
    out.write(key.encode("ascii"))
    out.write(a.tobytes())


def resampling(src, dst):
    # Probe each input phase far enough apart that the impulse responses do not overlap.
    g = math.gcd(src, dst)
    down, up = src // g, dst // g
    radius = 256 * max(1, math.ceil(src / dst))
    spacing = math.ceil((2 * radius + 8) / down) * down
    centers = (np.arange(down) + 1) * spacing + np.arange(down)
    x = np.zeros(centers[-1] + spacing, dtype="f")
    x[centers] = 1
    y = soxr.resample(x, src, dst, quality="HQ")
    phase = np.arange(up)[:, None]
    offsets = phase * down // up + np.arange(-radius, radius + 1)
    taps = y[phase + (centers[offsets % down] - offsets) // down * up]
    # Some multistage filters suppress contributions before sample zero at an intermediate rate.
    edge = np.concatenate([soxr.resample(np.eye(4096, 128, dtype="f")[:, j:j+16], src, dst,
                                         quality="HQ")[:256] for j in range(0, 128, 16)], axis=1)
    i = np.arange(256)[:, None]
    k = np.arange(128) - i * down // up + radius
    edge -= np.where(k >= 0, taps[i % up, k.clip(min=0)], 0)
    return taps.flatten(), edge.flatten()


def filters(out):
    for src in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000):
        for dst in (16000, 24000):
            if src != dst:
                taps, edge = resampling(src, dst)
                write(out, f"hq.{src}.{dst}", taps)
                write(out, f"hq.{src}.{dst}.edge", edge)
    for name, rate, size, bands in [("mel", 24000, 1920, 80), ("log", 16000, 400, 128)]:
        write(out, name + ".window", torch.hann_window(size))
        write(out, name, librosa.filters.mel(sr=rate, n_fft=size, n_mels=bands, fmax=8000).flatten())
    write(out, "bank.window", torch.hann_window(400, periodic=False).pow(.85))
    bank, _ = get_mel_banks(80, 512, 16000, 20, 0, 100, -500, 1)
    write(out, "bank", torch.nn.functional.pad(bank, (0, 1)).flatten())


if __name__ == "__main__":
    buf = io.BytesIO()
    filters(buf)
    Path("tools/filters.z").write_bytes(zlib.compress(buf.getvalue(), 9))
