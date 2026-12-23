"""Run the encoder with reference inputs at every stage, then from the WAV alone."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, "tools")
from clone import clone


def check(args, dest, isolated):
    voice = clone(args.wav, "test", args.weights, args.threads, trace=dest,
                  reference=args.ref if isolated else "")

    def read(folder, name):
        return np.fromfile(folder / (name + ".f32"), "<f4").astype(float)

    print("isolated" if isolated else "end to end")
    for key in ("wave", "clip", "full", "prompt", "bank", "prompt_mel", "full_mel", "unit",
                "full_proj", "prompt_proj", "speaker", "prompt_feat", "embedding"):
        x, y = read(dest, key), read(args.ref, key)
        rel = np.linalg.norm(x-y) / np.linalg.norm(y)
        cosine = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
        print(f"{key:14} relative RMS {rel:.8g} cosine {cosine:.12f}")
        limit = .0001 if isolated else .001
        if key == "speaker":
            limit = .0005 if isolated else .005
        if not rel < limit:
            raise ValueError(f"{key} differs from reference")
    for key in ("reference_tokens", "prompt_token", "speaker", "prompt_feat", "embedding"):
        x = np.asarray(voice[key], dtype=np.float32).ravel()
        y = read(args.ref, key)
        if x.shape != y.shape:
            raise ValueError(f"{key} length mismatch")
        if "token" in key:
            print(key, (x == y).sum(), "of", len(y))
            if np.mean(x == y) < (.999 if isolated else .99):
                raise ValueError("incorrect speech codes")
        elif not np.array_equal(x, read(dest, key)):
            raise ValueError(f"{key} changed in serialization")
    if len(voice["prompt_feat"][0]) != len(voice["prompt_token"][0])*2:
        raise ValueError("decoder prompt lengths disagree")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "wav", "ref"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for isolated in (True, False):
            check(args, Path(tmp), isolated)
