"""Isolate HiFT at equal mel, fixed noise and the same BF16 weights, with FP32 accumulation."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from kittenml.kittentts2.vocoder import S3Codec

sys.path.insert(0, "tools")
from generate import conditioning, load_voice


@torch.inference_mode()
def official(mel, noise):
    module = S3Codec(device="cpu").s3gen
    voc = module.mel2wav
    for layer in voc.modules():
        if isinstance(layer, (torch.nn.Conv1d, torch.nn.ConvTranspose1d, torch.nn.Linear)):
            if isinstance(layer, torch.nn.Linear) and layer.in_features == 9:
                continue
            if torch.nn.utils.parametrize.is_parametrized(layer, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(layer, "weight")
            layer.weight.copy_(layer.weight.bfloat16())
    n = mel.size(2) * 480
    # Replay the phase and source noise from the reference, regardless of the RNG state before HiFT.
    draws = torch.from_numpy(np.fromfile(noise, "<f4")[-(9+n*9):])
    phase = draws[:9].view(1, 9, 1) * (2*torch.pi) - torch.pi
    with patch.object(torch.distributions.Uniform, "sample", return_value=phase), \
            patch.object(torch, "randn_like", side_effect=[draws[9:].view(1, 9, n), torch.zeros(1, 1, n)]):
        wav, _ = module.hift_inference(mel)
    wav[:, :960] *= module.trim_fade
    return wav.numpy().ravel()


def main():
    torch.set_num_threads(1)
    assets, report, reference = map(Path, sys.argv[1:4])
    folder = assets / "cpp/default"
    decoder = Path(sys.argv[4]) if len(sys.argv) > 4 else folder / "decoder.bin"
    voice = load_voice(folder / "voices.json", "Bella")
    ids = json.loads(report.read_text())["chunks"][0]["audio_tokens"]
    with tempfile.TemporaryDirectory() as tmp:
        request = " ".join(map(str, [*conditioning(voice), *ids]))
        subprocess.run(["build/audio-check", decoder, "2", "1", f"{tmp}/out.wav", tmp, reference / "noise.f32"],
                       input=request, text=True, check=True, env={**os.environ, "KONEKO_AUDIO_F32": "1"})
        mel, ours = (np.fromfile(f"{tmp}/{n}.f32", "<f4") for n in ("input445", "wav"))
    expected = official(torch.tensor(mel.reshape(1, -1, 80)).transpose(1, 2).contiguous(), reference / "noise.f32")
    error = np.linalg.norm(expected - ours) / np.linalg.norm(expected)
    print(f"waveform relative RMS at equal mel: {error:.6f}")
    if not error <= .0001:
        raise SystemExit("the source or the vocoder differs from the official one")


if __name__ == "__main__":
    main()
