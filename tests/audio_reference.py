"""Expose the official graph's intermediate results, including all three random draws."""
import argparse
import json
from pathlib import Path

import torch
import sys

sys.path.insert(0, "tools")
from generate import load_voice


def instrument(module):
    graph = module.graph.copy()
    values = {v.debugName().split(".")[0]: v for n in graph.nodes() for v in n.outputs()}
    normal = [n.output() for n in graph.nodes() if n.kind() == "aten::randn_like"]
    names = ["xs0", "h", "x65", "x89", *[f"x{i}" for i in range(110, 321, 21)], "x343",
             "input445", "f0", "input463", "input490", "input516", "input543", "x425"]
    outputs = [normal[0], values["rand"], normal[1], *(values[n] for n in names), next(graph.outputs())]
    graph.eraseOutput(0)
    node = graph.create("prim::TupleConstruct", outputs)
    node.output().setType(torch._C.TupleType([v.type() for v in outputs]))
    graph.appendNode(node)
    graph.registerOutput(node.output())
    return torch._C._create_function_from_graph("reference", graph), names


def dump(folder, voice, ids, dest, seed, voice_file=None):
    module = torch.jit.load(str(folder / "decoder.pt"), map_location="cpu").eval()
    r = load_voice(voice_file or folder / "voices.json", voice)
    inputs = [torch.tensor([ids + [4299] * 3])]
    inputs.extend(torch.tensor(r[k]) for k in ("prompt_token", "prompt_feat", "embedding"))
    fn, names = instrument(module)
    with torch.inference_mode():
        torch.manual_seed(seed)
        results = fn(module, *inputs)
        torch.manual_seed(seed)
        torch.testing.assert_close(results[-1], module(*inputs), atol=0, rtol=0)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "noise.f32").open("wb") as f:
        for x in results[:3]:
            x.contiguous().numpy().tofile(f)
    for name, x in zip(names + ["wav"], results[3:]):
        if name.startswith("input") or name == "x425":
            x = x.transpose(1, 2)
        x.contiguous().numpy().tofile(dest / (name + ".f32"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--voice-file", type=Path)
    p.add_argument("--voice", default="Bella")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    dump(args.assets / "cpp/student_w4", args.voice, json.loads(args.report.read_text())["chunks"][0]["audio_tokens"],
         args.dest, args.seed, args.voice_file)
