"""Check retries, isolated RNG streams and the exhausted-attempt report on a real model."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, "tools")
from generate import generate


def check(root, assets, decoder):
    def run(text, threads, seed=1, prompt=None, audio=False):
        paths = [root / f"{i}.wav" for i in range(len(text))] if audio else []
        args = Namespace(assets=assets, exe="build/koneko-cpu", cache=root / "test.kv", voice="Bella",
                         voice_file=None, greedy=False, seed=seed, threads=threads, text=text, prompt=prompt,
                         max_tokens=500, force_tokens=[], logits="-", wav=paths, decoder=decoder, steps=1)
        chunks = generate(args)["chunks"]
        for c in chunks:
            if audio:
                c["pcm"] = Path(c.pop("wav")).read_bytes()
        return chunks

    question = "Where did you put the keys?"
    reply = "I made some tea for you."
    pair = run([question, reply], 2, audio=True)
    if pair != run([question], 1, audio=True) + run([reply], 3, audio=True):
        raise ValueError("retry depends on neighboring sentences or threads")
    for chunk in pair:
        path = root / "prompt.json"
        path.write_text(json.dumps(chunk["prompt"]))
        replay, = run(None, 2, chunk["seed"], [path])
        if replay["generated"] != chunk["generated"] or replay["retries"]:
            raise ValueError("retry changed the original sampling algorithm or the prompt path")
    # Force every attempt past a deliberately tiny budget, even on a CPU that speaks on the first try.
    with patch("generate.speech_limit", return_value=4):
        failed, = run([reply], 2)
    if not failed.get("failure") or not failed["retries"] or failed["terminated"]:
        raise ValueError("exhausted attempts reported as successful")
    if len(failed["generated"]) != 4 or any(d["tokens"] != 4 for d in failed["discarded"]):
        raise ValueError("a length-limited generation overran its budget")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
