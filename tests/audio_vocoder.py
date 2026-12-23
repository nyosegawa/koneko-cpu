"""Feed our mel frames to the official vocoder and compare the waveforms at the same noise.

Rounding differences in the quantized layers before it change the mel by about 0.6%, and that alone changes the waveform
by about a third. With equal mel frames, only the source and the vocoder can differ, so the limit is tight.
Run tests/audio_check.py's reference first: python3 tests/audio_vocoder.py <assets> build/ref/en.json build/stages
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "tools")
from generate import conditioning, load_voice

LIMIT = 0.0001


def official(folder, voice, ids, mel):
    """The official waveform with the flow's result replaced."""
    module = torch.jit.load(str(folder / "decoder.pt"), map_location="cpu").eval()
    graph = module.graph.copy()
    old = next(v for n in graph.nodes() for v in n.outputs() if v.debugName().split(".")[0] == "input445")
    new = graph.addInput("mel")
    new.setType(old.type())
    old.replaceAllUsesWith(new)
    # Without a use, the flow would be removed together with its random draw, and the source would get other noise.
    result = graph.create("prim::TupleConstruct", [next(graph.outputs()), old])
    result.output().setType(torch._C.TupleType([v.type() for v in result.inputs()]))
    graph.appendNode(result)
    graph.eraseOutput(0)
    graph.registerOutput(result.output())
    run = torch._C._create_function_from_graph("vocoder", graph)
    inputs = [torch.tensor([ids + [4299] * 3])]
    inputs += [torch.tensor(voice[k]) for k in ("prompt_token", "prompt_feat", "embedding")]
    torch.manual_seed(1)
    with torch.inference_mode():
        return run(module, *inputs, mel)[0].numpy().ravel()


def main():
    torch.set_num_threads(1)
    assets, report, reference = map(Path, sys.argv[1:4])
    folder = assets / "cpp/student_w4"
    decoder = Path(sys.argv[4]) if len(sys.argv) > 4 else folder / "decoder.bin"
    voice = load_voice(folder / "voices.json", "Bella")
    ids = json.loads(report.read_text())["chunks"][0]["audio_tokens"]
    with tempfile.TemporaryDirectory() as tmp:
        request = " ".join(map(str, [*conditioning(voice), *ids]))
        subprocess.run(["build/audio-check", decoder, "2", "1", f"{tmp}/out.wav", tmp, reference / "noise.f32"],
                       input=request, text=True, check=True, env={**os.environ, "KONEKO_AUDIO_F32": "1"})
        mel, ours = (np.fromfile(f"{tmp}/{n}.f32", "<f4") for n in ("input445", "wav"))
    expected = official(folder, voice, ids, torch.tensor(mel.reshape(1, -1, 80)).transpose(1, 2).contiguous())
    error = np.linalg.norm(expected - ours) / np.linalg.norm(expected)
    print(f"waveform relative RMS at equal mel: {error:.6f}")
    if not error <= LIMIT:
        raise SystemExit("the source or the vocoder differs from the official one")


if __name__ == "__main__":
    main()
