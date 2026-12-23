"""Run inside taskset and, for Muse-like runs, a 150% systemd scope."""
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "tests")
from reference import LINES


def baseline(args):
    cmd = [args.upstream, "--assets", args.assets, "--tokens-only", "--no-normalize",
           "--decoder", "student_w4", "--threads", "2", "--voice", "Bella", "--seed", "1",
           "--text", LINES["en"], "--force-tokens", args.ref / "en.ids"]
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    prompt, = re.findall(r"prompt eval time\s*=\s*([\d.]+) ms", result.stderr)
    decode, = re.findall(r"\s+eval time\s*=\s*([\d.]+) ms /\s*(\d+) runs", result.stderr)
    ms, n = decode
    if int(n) != len(json.loads((args.ref / "en.ids").read_text())):
        raise ValueError("upstream pass count differs")
    return dict(prefill=float(prompt)/1000, ms=float(ms)/int(n))


def measure(args, pair=False):
    cmd = [sys.executable, "tools/generate.py", "--assets", args.assets, "--cache", args.cache,
           "--threads", "2", "--text", LINES["en"], "--force-tokens", args.ref / "en.ids"]
    if pair:
        cmd.extend(["--text", LINES["es"], "--force-tokens", args.ref / "en.ids"])
    data = json.loads(subprocess.check_output(cmd))
    n = data["passes"]
    return dict(prefill=data["voice_s"]+data["prefill_s"], ms=1000*data["decode_s"]/n,
                matrix_ms=1000*data["matrix_s"]/n, attention_ms=1000*data["attention_s"]/n,
                load=data["load_s"], frontend=data["frontend_s"], cache=data["voice_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("upstream")
    p.add_argument("assets")
    p.add_argument("ref", type=Path)
    p.add_argument("cache")
    args = p.parse_args()
    print("warm", measure(args), flush=True)
    results = {"baseline": [], "single": [], "pair": []}
    for _ in range(3):
        for name, fn in zip(results, (baseline, measure, lambda args: measure(args, True))):
            row = fn(args)
            print(name, json.dumps(row), flush=True)
            results[name].append(row)
    for name, rows in results.items():
        print(name, "median", json.dumps({k: statistics.median(r[k] for r in rows) for k in rows[0]}))
