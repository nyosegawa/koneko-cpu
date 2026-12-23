"""Check forced logits, prefill, cache and independent stochastic sequences."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import compare
from reference import LINES


def check(args, root):
    cache = root / "test.kv"

    def run(threads, *options, **env):
        cmd = [sys.executable, "tools/generate.py", "--assets", args.assets, "--exe", args.exe,
               "--threads", str(threads), "--cache", cache, "--seed", "1", *options]
        return json.loads(subprocess.check_output(cmd, env={**os.environ, **env}))

    requests = []
    rows = []
    for lang in LINES:
        text = json.loads((args.ref / f"{lang}.json").read_text())["chunks"][0]["text"]
        path = root / f"{lang}.f32"
        options = ["--text", text, "--force-tokens", args.ref / f"{lang}.ids"]
        result = run(2, *options, "--logits", path)
        (root / f"{lang}.json").write_text(json.dumps(result))
        worst, rms, rate = compare(args.ref, root, lang)
        if not (worst < 1.5 and rms < 0.15 and rate >= 0.85):
            raise ValueError(f"{lang} diverges from the upstream model")
        prompt = root / f"{lang}.prompt"
        prompt.write_text(json.dumps(result["chunks"][0]["prompt"]))
        requests.extend(["--prompt", prompt, *options[2:]])
        data = path.read_bytes()
        rows.append([data[i:i+6572*4] for i in range(0, len(data), 6572*4)])
    # Compare every float, including after shorter sequences have finished.
    dump = root / "batched.f32"
    result = run(3, *requests, "--logits", dump)
    expected = b"".join(r[i] for i in range(max(map(len, rows))) for r in rows if i < len(r))
    if not result["cache_hit"] or dump.read_bytes() != expected:
        raise ValueError("cached batched logits differ from independent histories")

    for sampling in ([], ["--greedy"]):
        opts = ["--max-tokens", "24", *sampling]
        solo = [run(1, "--text", LINES[lang], *opts)["chunks"][0] for lang in ("en", "zh")]
        pair = run(2, "--text", LINES["zh"], "--text", LINES["en"], *opts)["chunks"]
        if solo[::-1] != pair:
            raise ValueError("sampling depends on batching or thread count")
        for chunk in pair:
            if not chunk["audio_tokens"] or chunk["audio_tokens"] != [
                i-151675 for i in chunk["generated"] if 151675 <= i < 158236
            ]:
                raise ValueError("incorrect speech IDs")
    # Running a repeated token one pass ahead, and changing the thread count while decoding, alter no score.
    opts = ["--text", LINES["en"], "--text", LINES["zh"], "--max-tokens", "160"]
    plain = run(2, *opts, "--logits", root / "plain.f32", KONEKO_GUESS="0")
    for threads in (2, 0):
        ahead = run(threads, *opts, "--logits", root / "ahead.f32")
        if not ahead["accepted"]:
            raise ValueError("no guess was accepted, so its effect was not checked")
        if ahead["chunks"] != plain["chunks"] or (root / "ahead.f32").read_bytes() != (root / "plain.f32").read_bytes():
            raise ValueError("guessing ahead or tuning the threads changed the result")
    print(result["kernels"], "cached logits and generated sequences match")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("assets")
    p.add_argument("ref", type=Path)
    p.add_argument("--exe", default="build/koneko-cpu")
    with tempfile.TemporaryDirectory() as tmp:
        check(p.parse_args(), Path(tmp))
