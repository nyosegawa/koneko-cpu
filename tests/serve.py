"""Integration test against a prepared model, including a broken streaming connection."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen
import wave


def check(assets, tmp, schedule, steps):
    question = "Where did you put the keys?"
    text = "I made some tea for you."
    sample = tmp / "single.wav"
    report = json.loads(subprocess.check_output([sys.executable, "tools/generate.py", "--assets", assets,
                        "--steps", steps, "--text", question, "--threads", "1", "--wav", sample]))
    cli = report["chunks"][0]
    proc = subprocess.Popen([sys.executable, "tools/serve.py", "--assets", assets, "--port", "0",
                             "--steps", steps, "--add-voice", "Bella", "--add-voice", "Bruno", "--schedule", schedule],
                            stdout=subprocess.PIPE)
    try:
        url = proc.stdout.readline().decode().strip()
        if len(json.load(urlopen(url + "/health"))["voices"]) != 2:
            raise RuntimeError("incomplete startup")

        def post(value, stream=False, **kwargs):
            route = "reply" if stream else "speech"
            body = json.dumps({"input": value, **kwargs}).encode()
            return urlopen(url + "/v1/audio/" + route, body, timeout=120)

        for value in ([], " ", "x"*381, "🌸", "\ud800", "x"*70000):
            try:
                post(value)
            except HTTPError as e:
                if not 400 <= e.code < 500 or not json.load(e)["error"]:
                    raise
            else:
                raise RuntimeError("bad request accepted")

        with post([question, text, "你好。"], True) as response:
            parts = [json.loads(row) for row in response]
        if [p["index"] for p in parts] != [0, 1, 2] or parts[0]["retries"] != cli["retries"]:
            raise RuntimeError("missing, reordered or incorrectly retried sentence")
        if base64.b64decode(parts[0]["audio"]) != sample.read_bytes():
            raise RuntimeError("server differs from CLI")
        with post([text, question], True) as response:
            response.readline()
        with ThreadPoolExecutor(2) as pool:
            def speak(t):
                with post(t + " 😊", response_format="pcm") as r:
                    if json.loads(r.headers["X-Skipped"]) != ["😊"]:
                        raise RuntimeError("missing skipped character")
                    return r.read()
            for p, pcm in zip(parts, pool.map(speak, [question, text])):
                with wave.open(io.BytesIO(base64.b64decode(p["audio"]))) as f:
                    if not pcm or f.readframes(f.getnframes()) != pcm:
                        raise RuntimeError("stale or incorrect response")
        with post("Tea!", voice="Bruno") as response:
            with wave.open(io.BytesIO(response.read())) as f:
                if not f.getnframes():
                    raise RuntimeError("empty second voice")
    finally:
        proc.terminate()
        if proc.wait(timeout=10):
            raise RuntimeError("shutdown failed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(sys.argv[1], Path(folder), sys.argv[2] if len(sys.argv) > 2 else "overlap",
              sys.argv[3] if len(sys.argv) > 3 else "1")
