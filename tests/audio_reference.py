"""Trace the Python meanflow decoder and record the actual draws used for synthesis."""
import argparse
import json
from pathlib import Path
import sys

import torch
from kittenml.kittentts2.vocoder import S3Codec

sys.path.insert(0, "tools")
from generate import load_voice


@torch.inference_mode()
def dump(folder, voice, ids, dest, seed, voice_file=None, steps=1):
    module = S3Codec(device="cpu").s3gen
    r = load_voice(voice_file or folder / "voices.json", voice)
    ref = {k: torch.tensor(r[k]) for k in ("prompt_token", "prompt_feat", "embedding")}
    n = ref["prompt_token"].shape[1]
    ref.update(prompt_token_len=torch.tensor([n]), prompt_feat_len=None)
    ref["prompt_feat"] = ref["prompt_feat"][:, :2*n]
    dest.mkdir(exist_ok=True, parents=True)

    def save(name, x):
        x.contiguous().numpy().tofile(dest / (name + ".f32"))

    flow, voc = module.flow, module.mel2wav
    flow.encoder.encoders[-1].register_forward_hook(lambda m, a, y: save("xs0", y[0]))
    flow.encoder_proj.register_forward_hook(lambda m, a, y: save("h", y))
    est = flow.decoder.estimator
    blocks = [*est.down_blocks, *est.mid_blocks, *est.up_blocks]
    noise = []
    time = steps - 1

    def begin(m, args):
        if not noise:
            noise.append(args[0][:, :80].clone())

    def capture(i):
        def hook(m, a, y):
            nonlocal time
            save(f"time{time}-block{i}", y)
            if i == len(blocks)-1:
                time += 1
        return hook

    blocks[0][0].register_forward_pre_hook(begin)
    for i, block in enumerate(blocks):
        block[1][-1].register_forward_hook(capture(i))

    def source(m, args):
        with torch.random.fork_rng(devices=[]):
            noise.extend([torch.rand(1, 9, 1), torch.randn(1, 9, args[0].shape[1])])

    voc.m_source.register_forward_pre_hook(source)
    voc.f0_predictor.register_forward_hook(lambda m, a, y: save("f0", y))
    voc.conv_pre.register_forward_pre_hook(lambda m, a: save("input445", a[0].transpose(1, 2)))
    voc.source_downs[0].register_forward_pre_hook(lambda m, a: save("input463", a[0].transpose(1, 2)))
    parts = []
    for i, name in enumerate(("input490", "input516", "input543")):
        def summed(m, args, y, name=name):
            parts.append(y.clone())
            if len(parts) == 3:
                save(name, (sum(parts)/3).transpose(1, 2))
                parts.clear()
        for j in range(3):
            voc.resblocks[3*i+j].register_forward_hook(summed)
    voc.conv_post.register_forward_hook(lambda m, a, y: save("x425", y.transpose(1, 2)))
    torch.manual_seed(seed)
    wav, _ = module.inference(speech_tokens=torch.tensor([ids + [4299]*3]), ref_dict=ref, n_cfm_timesteps=steps)
    save("wav", wav)
    with (dest / "noise.f32").open("wb") as f:
        for x in noise:
            x.contiguous().numpy().tofile(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--voice-file", type=Path)
    p.add_argument("--voice", default="Bella")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    torch.set_num_threads(2)
    dump(args.assets / "cpp/default", args.voice, json.loads(args.report.read_text())["chunks"][0]["audio_tokens"],
         args.dest, args.seed, args.voice_file, args.steps)
