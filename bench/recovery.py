"""Run with both executables on the same machine and compare the saved reports."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

LINES = {
    "en": ["Where did you put the keys?", "Are you sure?", "How was your day?",
           "I made some tea for you.", "That sounds like a really long day. Do you want to talk about it?"],
    "es": ["¿Dónde dejaste las llaves?", "¿Estás bien?", "¿Qué hora es?",
           "Te preparé un poco de té.", "Cuando llegues a la estación, llámame y te iré a buscar."],
    "zh": ["你把钥匙放在哪里了？", "你还好吗？", "几点了？",
           "我给你泡了一杯茶。", "今天过得怎么样？想和我聊聊吗？"],
    "ko": ["열쇠를 어디에 뒀어요?", "괜찮아요?", "몇 시예요?",
           "차를 좀 만들었어요.", "역에 도착하면 전화해 주세요. 데리러 갈게요."],
}


def compare(before, after):
    def failure(chunk):
        x = chunk["audio_tokens"]
        return not chunk["terminated"] or len(x) > 300 or x.count(4299) > len(x) * .65

    total = old = new = false = 0
    for name in ("Bella", "Cute"):
        rates = {lang: [] for lang in LINES}
        texts = [(lang, t) for lang, lines in LINES.items() for t in lines]
        for seed in range(1, 7):
            file = f"{name}{seed}.json"
            a, b = [json.loads((folder / file).read_text())["chunks"] for folder in (before, after)]
            if len(a) != len(b) or len(a) != len(texts):
                raise ValueError("incomplete run")
            for (lang, t), x, y in zip(texts, a, b):
                total += 1
                old += failure(x)
                new += failure(y) or bool(y.get("failure"))
                if not failure(x):
                    rates[lang].append(len(x["audio_tokens"]) / sum(c.isalnum() for c in t))
                    false += bool(y["retries"])
                if not y["retries"] and x["generated"] != y["generated"]:
                    raise ValueError(f"changed {file} {t}")
                if y["retries"]:
                    print(file, t, len(x["audio_tokens"]), y["discarded"], len(y["audio_tokens"]))
        print(name, {k: round(statistics.median(v), 2) for k, v in rates.items()})
    print(total, "before", old, "after", new, "false positives", false, "of", total - old)


def run(args):
    args.dest.mkdir(exist_ok=True, parents=True)
    texts = [t for lines in LINES.values() for t in lines]
    for seed in range(1, 7):
        for name in ("Bella", "Cute"):
            path = args.dest / f"{name}{seed}.json"
            if path.exists():
                continue
            cmd = [sys.executable, args.script, "--assets", args.assets, "--threads", "4", "--seed", str(seed),
                   "--cache", args.dest / f"{name}.kv", "--voice", name, "--output", path]
            if name == "Cute":
                cmd += ["--voice-file", args.voice]
            subprocess.run(cmd + [v for t in texts for v in ("--text", t)], check=True)
            print(path, [len(c["audio_tokens"]) for c in json.loads(path.read_text())["chunks"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets")
    p.add_argument("voice")
    p.add_argument("dest", type=Path)
    p.add_argument("--script", default="tools/generate.py")
    p.add_argument("--before", type=Path)
    args = p.parse_args()
    run(args)
    if args.before:
        compare(args.before, args.dest)
