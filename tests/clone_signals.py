"""Make non-speech fixtures for sample-rate, overlap and stereo regression checks."""
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


def fixtures(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for rate, seconds, fmt in [(44100, 2.5, "PCM_24"), (22050, 5.723, "FLOAT"), (48000, 10, "PCM_16")]:
        rng = np.random.default_rng(3)
        t = np.arange(round(rate * seconds)) / rate
        x = .12*np.sin(2*np.pi*(200*t + 34*t**2)) + .08*np.sin(2*np.pi*364*t) + .025*rng.normal(size=t.shape)
        sf.write(dest / f"test{rate}.wav", np.stack([x, .9*x], axis=1), rate, subtype=fmt)
    stereo, rate = sf.read(dest / "test48000.wav")
    sf.write(dest / "long.wav", np.tile(stereo[:, 0], 4)[:rate*31], rate)


if __name__ == "__main__":
    fixtures(Path(sys.argv[1]))
