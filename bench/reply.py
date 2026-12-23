"""Time complete WAV files on Linux, from the old command and a prepared HTTP server."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
import urllib.request

from muse import LINES


def baseline(args, work):
    paths = [work / f"{i}.wav" for i in range(len(LINES))]
    command = [sys.executable, args.before / "tools/generate.py", "--assets", args.assets,
               "--threads", "2", "--cache", work / "voice.kv"]
    if not (work / "voice.kv").exists():
        subprocess.check_output(command + ["--text", LINES[0], "--max-tokens", "1"])
    for path, text in zip(paths, LINES):
        path.unlink(missing_ok=True)
        command += ["--text", text, "--wav", path]
    start = time.monotonic()
    times = []
    with subprocess.Popen(command, stdout=subprocess.DEVNULL) as proc:
        for path in paths:
            while proc.poll() is None:
                if path.exists() and path.stat().st_size >= 44:
                    with path.open("rb") as f:
                        n = int.from_bytes(f.read(8)[4:], "little")
                    if n+8 == path.stat().st_size:
                        break
                time.sleep(.005)
            times.append(time.monotonic() - start)
        if proc.wait():
            raise RuntimeError("baseline failed")
    return times, [p.read_bytes() for p in paths]


def memory(pids):
    values = [0, 0, 0]
    for pid in pids:
        for row in Path(f"/proc/{pid}/status").read_text().splitlines():
            for i, key in enumerate(("VmRSS:", "RssAnon:", "VmHWM:")):
                if row.startswith(key):
                    values[i] += int(row.split()[1])
    return [round(n/1024, 1) for n in values]


def ticks(pids):
    return sum(sum(map(int, Path(f"/proc/{pid}/stat").read_text().split()[13:15])) for pid in pids)


def serve(args, mode):
    command = [sys.executable, "tools/serve.py", "--assets", args.assets, "--port", "0", "--add-voice", "Bella",
               "--schedule", mode.removesuffix("-ram")]
    if mode.endswith("-ram"):
        command += ["--ram"]
    start = time.monotonic()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        url = proc.stdout.readline().decode().strip()
        startup = time.monotonic()-start
        children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
        pids = [proc.pid, *children]
        done = threading.Event()
        def sample():
            peak = 0
            while not done.wait(.02):
                peak = max(peak, memory(pids)[0])
            print("sampled peak RSS MiB", peak)
        monitor = threading.Thread(target=sample, daemon=True)
        if args.memory:
            monitor.start()
        times, waves = [], []
        start = time.monotonic()
        with urllib.request.urlopen(url + "/v1/audio/reply", json.dumps({"input": LINES}).encode(), timeout=120) as f:
            for raw in f:
                waves.append(base64.b64decode(json.loads(raw)["audio"]))
                times.append(time.monotonic() - start)
        if args.memory:
            done.set()
            monitor.join()
        before = ticks(pids)
        time.sleep(1)
        print(mode, "startup", round(startup, 3), "idle RSS, anon, sum of high-water marks MiB", memory(pids),
              "idle ticks", ticks(pids)-before)
        return times, waves
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--memory", action="store_true", help="sample the sum of RSS, discard timings")
    p.add_argument("--before", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--modes", nargs="+", default=["batch", "first", "overlap", "first-ram"])
    args = p.parse_args()
    expected = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.rounds):
            for mode in (["cli"] if args.before else []) + args.modes:
                times, waves = baseline(args, Path(tmp)) if mode == "cli" else serve(args, mode)
                result = [hashlib.sha256(w).hexdigest() for w in waves]
                if len(result) != len(LINES) or expected and result != expected:
                    raise RuntimeError("audio differs")
                expected = result
                print(mode, [round(t, 3) for t in times], [round((len(w)-44)/48000, 3) for w in waves], flush=True)
