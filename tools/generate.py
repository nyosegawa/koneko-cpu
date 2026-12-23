"""Turn normalized sentences, or complete prompt ids, into speech tokens and optional WAV files. Standard library only."""
import argparse
import hashlib
import json
import mmap
import re
import subprocess
import time
import unicodedata
from pathlib import Path

from tokenizer import Tokenizer
from text import clean, CONTROL

ROOT = Path(__file__).resolve().parent.parent
FIRST_SPEECH = 151675
SPEAKER, REFERENCE_TEXT, REFERENCE_TEXT_END = 151673, 158239, 158240
REFERENCE_SPEECH, REFERENCE_SPEECH_END = 158237, 158238
TEXT, TEXT_END, SPEECH = 151671, 158236, 151669


def read_ids(path):
    ids = json.loads(path.read_text())
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):
        raise ValueError(f"{path}: expected a JSON array of integers")
    return ids


def load_voice(path, name):
    # The file also holds millions of decoder values of the other voices, so parse only the object wanted.
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        match = re.search(re.escape(json.dumps(name).encode()) + rb'\s*:\s*(?=\{)', data)
        if match:
            try:
                voice, _ = json.JSONDecoder().raw_decode(data[match.end():match.end()+1024*1024].decode())
                if "speaker" in voice:
                    return voice
            except ValueError:
                pass
        voices = json.loads(data[:])
        return voices if "speaker" in voices and "reference_tokens" in voices else voices[name]


def conditioning(voice):
    tokens, features, embedding = (voice[key][0] for key in ("prompt_token", "prompt_feat", "embedding"))
    if len(features) == 2 * len(tokens) + 1:
        features = features[:-1]
    if len(features) != 2 * len(tokens) or any(len(row) != 80 for row in features) or len(embedding) != 192:
        raise ValueError("bad decoder prompt")
    return [len(tokens), *tokens, *(v for row in features for v in row), *embedding]


def voice_prefix(encode, voice):
    return [SPEAKER, REFERENCE_TEXT, *encode(voice["transcript"]), REFERENCE_TEXT_END, REFERENCE_SPEECH,
            *(FIRST_SPEECH + code for code in voice["reference_tokens"]), REFERENCE_SPEECH_END]


def sentence_ids(encode, text):
    control = encode("{emo: 1}") if CONTROL.search(text) else []
    return [*control, TEXT, *encode(text), TEXT_END, SPEECH]


def build_prompts(args, model, voice):
    """The prompts, and the part they share: the speaker's position and the reference recording."""
    if args.text:
        encode = Tokenizer(model).encode
        prefix = voice_prefix(encode, voice)
        return prefix, [[*prefix, *sentence_ids(encode, text)] for text in args.text]
    prompts = [read_ids(path) for path in args.prompt]
    first = prompts[0]
    prefix = first[:first.index(REFERENCE_SPEECH_END)+1] if REFERENCE_SPEECH_END in first else first[:1]
    if any(p[:len(prefix)] != prefix for p in prompts):
        raise ValueError("the prompts must use the same voice")
    return prefix, prompts


def speech_units(text):
    return sum(3 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text if c.isalnum())


def speech_limit(text, voice):
    rate = len(voice["reference_tokens"]) / max(1, speech_units(voice["transcript"]))
    return min(4096, 80 + round(max(4.5, min(8, 2 * rate)) * speech_units(text)))


def generate(args):
    start = time.monotonic()
    model = args.assets / "cpp/model-tq2_1.gguf"
    voice = load_voice(args.voice_file or args.assets / "cpp/default/voices.json", args.voice)
    speaker = voice["speaker"]
    if len(speaker) != 2048:
        raise ValueError("bad speaker vector")
    if args.text:
        import copy
        args = copy.copy(args)
        args.text, skipped = zip(*(clean(t) for t in args.text))
        for t, ignored in zip(args.text, skipped):
            if not any(c.isalnum() for c in t):
                raise ValueError(f"no speakable text, skipped {ascii(ignored)}")
    prefix, prompts = build_prompts(args, model, voice)
    forced = [read_ids(path) for path in args.force_tokens]
    if forced and len(forced) != len(prompts):
        raise ValueError("supply one forced history per sentence")

    stat = model.stat()
    identity = [str(model.resolve()), stat.st_mtime_ns, stat.st_size, speaker, prefix]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    request = [args.threads, args.seed, args.max_tokens, int(args.greedy), int(bool(forced)),
               key, *speaker, len(prefix), *prefix, len(prompts)]
    limits = [0] * len(prompts)
    if args.text and not (forced or args.greedy):
        limits = [speech_limit(t, voice) for t in args.text]
    for limit, prompt, history in zip(limits, prompts, forced or [[]] * len(prompts)):
        sentence = prompt[len(prefix):]
        request += [limit, len(sentence), *sentence, len(history), *history]
    command = [args.exe, model, args.cache, args.logits]
    if args.wav:
        if len(args.wav) != len(prompts) or len({p.resolve() for p in args.wav}) != len(prompts):
            raise ValueError("supply one distinct --wav path per sentence")
        decoder = args.decoder or args.assets / "cpp/default/decoder.bin"
        if not decoder.is_file():
            raise FileNotFoundError(f"{decoder}: run tools/convert.py first")
        command += [decoder, *args.wav]
        request += [args.steps, *conditioning(voice)]
    prepared = time.monotonic()
    result = subprocess.run(command, check=True,
                            input=" ".join(map(str, request)), stdout=subprocess.PIPE, text=True)
    report = json.loads(result.stdout)
    report["frontend_s"] = prepared - start
    report["prefix_tokens"] = len(prefix)
    for chunk, prompt in zip(report["chunks"], prompts):
        chunk["prompt"] = prompt
    if args.text:
        for chunk, ignored in zip(report["chunks"], skipped):
            if ignored:
                chunk["skipped"] = ignored
    for chunk, limit in zip(report["chunks"], limits):
        if limit:
            chunk["speech_limit"] = limit
    if args.wav:
        for chunk, path in zip(report["chunks"], args.wav):
            chunk["wav"] = str(path)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True, help="the model directory created by setup.py")
    p.add_argument("--voice-file", type=Path, help="one voice object or a JSON map keyed by --voice")
    p.add_argument("--voice", default="Bella", help="a name in the model's voices.json")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", action="append", help="a sentence; repeat it to generate several together")
    group.add_argument("--prompt", type=Path, action="append", help="a JSON array of a complete prompt's ids")
    p.add_argument("--cache", default="-", help="the voice's file, made when missing; one for each voice")
    p.add_argument("--wav", type=Path, action="append", help="one output WAV per sentence, in order")
    p.add_argument("--steps", type=int, choices=(1, 2), default=1, help="meanflow steps per sentence")
    p.add_argument("--decoder", type=Path, help="converted weights, by default cpp/default/decoder.bin")
    p.add_argument("--output", type=Path, help="where the JSON goes instead of standard output")
    p.add_argument("--threads", type=int, default=0, help="0, the default, times the passes and keeps the fastest")
    p.add_argument("--max-tokens", type=int, default=1000, help="for each sentence")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--greedy", action="store_true", help="always take the likeliest token")
    p.add_argument("--force-tokens", type=Path, action="append", default=[], help="replay these ids, for the tests")
    p.add_argument("--logits", default="-", help="write every score as float32, for the tests")
    p.add_argument("--exe", default=ROOT / "build/koneko-cpu")
    args = p.parse_args()
    report = json.dumps(generate(args))
    if args.output:
        args.output.write_text(report)
    else:
        print(report)


if __name__ == "__main__":
    main()
