"""Persistent language model and decoder. The two pipes allow one lookahead batch."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile

from generate import ROOT, conditioning, load_voice, sentence_ids, speech_limit, voice_prefix
from tokenizer import Tokenizer


def send(proc, values):
    proc.stdin.write((" ".join(map(str, values)) + "\n").encode())
    proc.stdin.flush()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    proc.stdin.close()
    proc.stdout.close()


def worker(stack, mode, path, threads, mapped):
    with tempfile.TemporaryFile(dir=path.parent) if mapped else ExitStack() as tmp:
        fd = tmp.fileno() if mapped else -1
        command = [ROOT / "build/koneko-cpu", mode, path, str(threads), str(fd)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                pass_fds=(fd,) if mapped else ())
    stack.callback(stop, proc)
    return proc


class Engine:
    def __init__(self, stack, assets, specs, threads, mapped=True, steps=1):
        folder = assets / "cpp/default"
        model = assets / "cpp/model-tq2_1.gguf"
        self.voices = {}
        self.encode = Tokenizer(model).encode
        self.lm = worker(stack, "--language", model, threads, mapped)
        self.decoder = worker(stack, "--render", folder / "decoder.bin", threads, False)
        send(self.decoder, [steps])
        for proc in (self.lm, self.decoder):
            send(proc, [len(specs)])
        for i, spec in enumerate(specs):
            name, sep, path = spec.partition("=")
            if not name or name in self.voices:
                raise ValueError("use a distinct name for each voice")
            v = load_voice(Path(path) if sep else folder / "voices.json", name)
            prefix = voice_prefix(self.encode, v)
            if len(v["speaker"]) != 2048 or len(prefix) > 4096:
                raise ValueError("invalid speaker vector or reference length")
            send(self.lm, [*v["speaker"], len(prefix), *prefix])
            send(self.decoder, conditioning(v))
            self.voices[name] = i, v
        for proc in (self.lm, self.decoder):
            if proc.stdout.readline() != b"ready\n":
                raise RuntimeError("worker failed during initialization")

    def healthy(self):
        return all(proc.poll() is None for proc in (self.lm, self.decoder))

    def start(self, name, seed, batch):
        index, voice = self.voices[name]
        request = [index, seed, len(batch)]
        for text in batch:
            ids = sentence_ids(self.encode, text)
            request.extend([speech_limit(text, voice), len(ids), *ids])
        send(self.lm, request)

    def finish(self):
        line = self.lm.stdout.readline()
        if not line:
            raise RuntimeError("language worker exited")
        return json.loads(line)

    def render(self, name, chunk):
        if chunk.get("failure") or not chunk["terminated"] or not chunk["audio_tokens"]:
            raise RuntimeError(chunk.get("failure") or "no complete speech within the token limit")
        codes = chunk["audio_tokens"]
        send(self.decoder, [self.voices[name][0], chunk["seed"], len(codes), *codes])
        size = self.decoder.stdout.readline()
        if not size:
            raise RuntimeError("decoder exited")
        wav = self.decoder.stdout.read(int(size))
        if len(wav) != int(size):
            raise RuntimeError("incomplete audio")
        return wav

    def reply(self, name, seed, texts, schedule):
        batch = 1 if schedule == "serial" else 3
        first = batch if schedule == "batch" else 1
        groups = [texts[:first]] + [texts[i:i+batch] for i in range(first, len(texts), batch)]
        pending = False
        try:
            for i, group in enumerate(groups):
                if not pending:
                    self.start(name, seed, group)
                pending = False
                chunks = self.finish()
                if schedule == "overlap" and i+1 < len(groups):
                    self.start(name, seed, groups[i+1])
                    pending = True
                for chunk in chunks:
                    yield self.render(name, chunk), chunk
        finally:
            if pending:
                self.finish()  # Drain lookahead even after a broken HTTP connection.
            if self.healthy():
                for proc in (self.lm, self.decoder):
                    send(proc, [-1])
