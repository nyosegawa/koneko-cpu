"""Replay two different lengths alone and together. Check LM ids, sample counts and PCM bytes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

sys.path.insert(0, "tools")
from generate import load_voice


def check(args, root):
    texts = ["That sounds like a really long day.", "请进。"]
    command = [sys.executable, "tools/generate.py", "--assets", args.assets, "--cache", root / "voice.kv",
               "--max-tokens", "48"]
    if args.decoder:
        command += ["--decoder", args.decoder]

    def run(indices, threads, audio, *options):
        cmd = command + ["--threads", str(threads), *options]
        for i in indices:
            cmd += ["--text", texts[i]]
            if audio:
                cmd += ["--wav", root / f"{i}.wav"]
        chunks = json.loads(subprocess.check_output(cmd))["chunks"]
        out = []
        for chunk in chunks:
            if audio:
                with wave.open(chunk.pop("wav")) as wav:
                    codes = chunk["audio_tokens"]
                    if not codes or wav.getnframes() != (len(codes) + 3)*960:
                        raise ValueError("wrong output duration")
                    chunk["samples"] = wav.readframes(wav.getnframes())
            out.append(chunk)
        return out

    pair = run([1, 0], 2, True)
    if pair != run([1], 1, True) + run([0], 3, True):
        raise ValueError("WAV depends on order, batching or thread count")
    two = run([1, 0], 2, True, "--steps", "2")
    if two != run([1], 1, True, "--steps", "2") + run([0], 3, True, "--steps", "2"):
        raise ValueError("two-step WAV depends on batching or threads")
    for a, b in zip(pair, two):
        if a["samples"] == b["samples"] or a["generated"] != b["generated"]:
            raise ValueError("step count ignored or changed LM history")
    voice = load_voice(args.assets / "cpp/default/voices.json", "Bella")
    external = root / "external.json"
    external.write_text(json.dumps(voice))
    if run([1], 2, True, "--voice-file", external)[0] != pair[0]:
        raise ValueError("standalone voice changed the speech")
    # Changing only the acoustic prompt must affect the waveform while preserving the LM history.
    voice["prompt_token"][0] = voice["prompt_token"][0][:-8]
    voice["prompt_feat"][0] = voice["prompt_feat"][0][:-16]
    external.write_text(json.dumps({"other": voice}))
    changed, = run([1], 2, True, "--voice-file", external, "--voice", "other")
    if changed["samples"] == pair[0]["samples"] or changed["generated"] != pair[0]["generated"]:
        raise ValueError("decoder ignored a shorter prompt or changed the LM history")
    for c in pair:
        del c["samples"]
    if pair != run([1, 0], 2, False):
        raise ValueError("audio request changed the language model result")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--decoder", type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        check(p.parse_args(), Path(tmp))
