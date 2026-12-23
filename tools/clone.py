"""Make a voice from a recording and its transcript. Obtain the speaker's consent first."""
import argparse
from array import array
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

from generate import load_voice

ROOT = Path(__file__).resolve().parent.parent


def pcm(stream, size, fmt):
    if len(fmt) < 16:
        raise ValueError("truncated WAV format")
    tag, channels, rate, _, stride, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 65534 and len(fmt) >= 40:
        tag = struct.unpack_from("<I", fmt, 24)[0]
    if channels not in (1, 2) or not 8000 <= rate <= 384000:
        raise ValueError("use mono or stereo WAV at 8 to 384 kHz")
    code = {(1, 16): "h", (1, 24): "i", (3, 32): "f", (3, 64): "d"}.get((tag, bits))
    if not code or stride != channels * (bits // 8) or size % stride:
        raise ValueError("use 16-bit PCM, 24-bit PCM or floating-point WAV")
    if size < rate * stride:
        raise ValueError("recording too short, provide at least one second of speech")
    if size > 120 * rate * stride:
        raise ValueError("choose up to two minutes of clean speech")
    samples = array("f")
    peak = energy = run = hits = 0
    scale = {16: 32768, 24: 2147483648}.get(bits, 1)
    while size:
        n = min(size, 8192 * stride)
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("truncated WAV data")
        size -= n
        if bits == 24:
            padded = bytearray(n // 3 * 4)
            for k in range(3):
                padded[k+1::4] = data[k::3]
            data = padded
        for frame in struct.iter_unpack("<" + code * channels, data):
            a = sum(frame) / (scale * channels)
            if not math.isfinite(a):
                raise ValueError("non-finite audio sample")
            level = max(map(abs, frame)) / scale
            hits += level >= .9999
            run = run + 1 if level >= .9999 else 0
            if run >= 3 or level > 1.0001:
                raise ValueError("recording is clipped, lower the recording level")
            samples.append(a)
            energy += a * a
            peak = max(peak, abs(a))
    if hits > .001 * len(samples):
        raise ValueError("recording is clipped, lower the recording level")
    if peak < .001 or energy < 1e-8 * len(samples) or max(samples) - min(samples) < .001:
        raise ValueError("recording is silent or too quiet")
    return rate, samples


def read_wav(path):
    with path.open("rb") as f:
        header = f.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("expected a little-endian WAV file")
        fmt = b""
        while len(chunk := f.read(8)) == 8:
            name, size = struct.unpack("<4sI", chunk)
            if name == b"data":
                return pcm(f, size, fmt)
            if name == b"fmt ":
                fmt = f.read(min(size, 40))
                size -= len(fmt)
            f.seek(size + size % 2, 1)
    raise ValueError("WAV has no audio data")


def clone(wav, transcript, weights, threads=0, exe=ROOT / "build/voice-encoder", trace="", reference="",
          prompt_seconds=6):
    if not transcript.strip():
        raise ValueError("supply the words spoken in the recording")
    rate, samples = read_wav(wav)
    if not weights.is_file():
        raise ValueError(f"{weights} is missing, run tools/convert_voice.py first")
    cmd = [exe, weights, str(rate), str(len(samples)), str(threads), trace, reference, str(prompt_seconds)]
    result = subprocess.run(cmd, input=samples.tobytes(), stdout=subprocess.PIPE, check=True)
    speaker, full, prompt, feat, embedding = result.stdout.splitlines()
    frames = list(map(float, feat.split()))
    return dict(transcript=transcript, reference_tokens=list(map(int, full.split())),
                speaker=list(map(float, speaker.split())), prompt_token=[list(map(int, prompt.split()))],
                prompt_feat=[[frames[i:i+80] for i in range(0, len(frames), 80)]],
                embedding=[list(map(float, embedding.split()))])


def read_like(voice, model):
    """Pronounce as `model` does, in the voice of the recording."""
    return {**voice, "transcript": model["transcript"], "reference_tokens": model["reference_tokens"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path)
    p.add_argument("--transcript", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-seconds", type=int, choices=range(1, 11), default=6,
                   help="seconds from the start for the audio decoder, looping short clips (default 6)")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--read-like", metavar="NAME", help="take the pronunciation from this supplied voice, "
                   "for a recording in another language than the one to speak")
    p.add_argument("--voices", type=Path, help="the supplied collection, voices.json, for --read-like")
    args = p.parse_args()
    try:
        if args.output.resolve() in (args.wav.resolve(), args.weights.resolve()):
            raise ValueError("choose a separate output file")
        if args.read_like and not args.voices:
            raise ValueError("--read-like needs --voices")
        voice = clone(args.wav, args.transcript, args.weights, args.threads, prompt_seconds=args.prompt_seconds)
        if args.read_like:
            voice = read_like(voice, load_voice(args.voices, args.read_like))
        args.output.write_text(json.dumps(voice, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except KeyError as e:
        p.error(f"no voice named {e}")
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.error(str(e))
