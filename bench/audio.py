"""Time one fixed history against the official executable, then complete requests. Run inside taskset."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")
from generate import conditioning, load_voice
from muse import LINES


def run(command, request=None, **env):
    start = time.monotonic()
    result = subprocess.check_output(["/usr/bin/time", "-o", "build/peak-rss", "-f", "%M", *command],
                                     input=request, env={**os.environ, **env}, text=True)
    return result, time.monotonic() - start, int(Path("build/peak-rss").read_text())


def measure(args):
    weights = args.assets / "cpp/student_w4"
    voice = load_voice(weights / "voices.json", "Bella")
    ids = json.loads(args.report.read_text())["chunks"][0]["audio_tokens"]
    tokens = Path("build/codes.json")
    tokens.write_text(json.dumps(ids))
    request = " ".join(map(str, [*conditioning(voice), *ids]))
    upstream = [args.upstream, "--assets", args.assets, "--decoder", "student_w4", "--decode-tokens", tokens,
                "--output", "build/upstream.wav", "--voice", "Bella", "--seed", "1", "--threads", "2"]
    ours = ["build/audio-check", weights / "decoder.bin", "2", "1", "build/ours.wav"]
    command = [sys.executable, "tools/generate.py", "--assets", args.assets, "--threads", "2",
               "--cache", "build/bench-audio.kv", "--seed", "1"]
    subprocess.run([*command, "--text", LINES[0], "--max-tokens", "1"], check=True, stdout=subprocess.DEVNULL)
    history = {}

    def record(label, **values):
        print(label, json.dumps(values), flush=True)
        history.setdefault(label, []).append(values)

    for _ in range(3):
        result, wall, rss = run(upstream)
        info = json.loads(result)
        record("upstream", decoder=info["decoder_seconds"], wall=wall, rss=rss, samples=info["samples"])
        for label, env in [("f32", {"KONEKO_AUDIO_F32": "1"}), ("auto", {})]:
            result, wall, rss = run(ours, request, **env)
            load, encoder, flow, source, vocoder, decoder = map(float, result.split())
            record(label, load=load, encoder=encoder, flow=flow, source=source, vocoder=vocoder,
                   decoder=decoder, wall=wall, rss=rss)
        for count in (1, 3):
            files = [f"build/sentence{i}.wav" for i in range(count)]
            options = [arg for s, f in zip(LINES, files) for arg in ("--text", s, "--wav", f)]
            result, wall, rss = run(command + options)
            info = json.loads(result)
            seconds = {k: v for k, v in info.items() if k.endswith("_s")}
            record(f"wav{count}", wall=wall, rss=rss, samples=sum((os.stat(f).st_size - 44)//2 for f in files),
                   **seconds)
    for label, rows in history.items():
        print("median", label, json.dumps({k: statistics.median(r[k] for r in rows) for k in rows[0]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("report", type=Path)
    measure(p.parse_args())
