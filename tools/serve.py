"""Serve local speech requests with one active generation and a bounded connection queue."""
import argparse
import base64
from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import signal
import select
import socket
import sys

from engine import Engine
from text import clean


def line(obj):
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


class Request(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def respond(self, status, data, mime="application/json", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        self.respond(code, line({"error": message or self.responses[code][0]}))

    def do_GET(self):
        if self.path != "/health":
            return self.send_error(404)
        if not self.server.engine.healthy():
            return self.send_error(503, "worker exited")
        self.respond(200, line({"status": "ok", "voices": list(self.server.engine.voices)}))

    def parse(self, stream, size):
        raw = self.rfile.read(size)
        if len(raw) != size:
            raise ValueError("incomplete body")
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("expected JSON object")
        if body.keys() - {"input", "voice", "seed", "response_format"}:
            raise ValueError("unknown field, put expression markup in input")
        voices = self.server.engine.voices
        name = body.get("voice", next(iter(voices)))
        seed = body.get("seed", 1)
        fmt = body.get("response_format", "wav")
        if not isinstance(name, str) or name not in voices:
            raise ValueError("unknown voice")
        if type(seed) is not int or not 0 <= seed <= 2147483647:
            raise ValueError("seed must be an integer from 0 through 2147483647")
        if fmt not in ("pcm", "wav"):
            raise ValueError("response_format must be pcm or wav")
        texts = body.get("input") if stream else [body.get("input")]
        if not isinstance(texts, list) or not 1 <= len(texts) <= 32:
            raise ValueError("expected an array of 1 to 32 sentences")
        normalized, skipped = [], []
        for text in texts:
            if not isinstance(text, str) or not 1 <= len(text) <= 380:
                raise ValueError("each sentence must be a string of 1 to 380 characters")
            spoken, ignored = clean(text)
            if not any(c.isalnum() for c in spoken):
                raise ValueError(f"no speakable text at index {len(normalized)}, skipped {ascii(ignored)}")
            normalized.append(spoken)
            skipped.append(ignored)
        return name, seed, fmt, normalized, skipped

    def do_POST(self):
        stream = self.path == "/v1/audio/reply"
        if not stream and self.path != "/v1/audio/speech":
            return self.send_error(404)
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.send_error(411, "send one Content-Length")
        try:
            size = int(self.headers["Content-Length"])
            if not 1 <= size <= 65536:
                return self.send_error(413)
            name, seed, fmt, texts, skipped = self.parse(stream, size)
        except (ValueError, RecursionError) as exc:
            return self.send_error(400, str(exc))
        except TimeoutError:
            return self.send_error(408)

        started = False
        index = 0
        try:
            engine = self.server.engine
            if not engine.healthy():
                return self.send_error(503, "worker exited")
            with closing(engine.reply(name, seed, texts, self.server.schedule)) as results:
                for wav, chunk in results:
                    audio = wav if fmt == "wav" else wav[44:]
                    if not stream:
                        return self.respond(200, audio, "audio/" + fmt, {
                            "X-Sample-Rate": "24000", "X-Skipped": json.dumps(skipped[0], separators=(",", ":")),
                            "X-Seed": chunk["seed"], "X-Retries": chunk["retries"]})
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson")
                        self.end_headers()
                        started = True
                    self.wfile.write(line(dict(index=index, sample_rate=24000, seed=chunk["seed"],
                                               retries=chunk["retries"], skipped=skipped[index],
                                               audio=base64.b64encode(audio).decode())))
                    index += 1
                    if index < len(texts):
                        try:
                            if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                                return
                        except BlockingIOError:
                            pass
        except (ConnectionError, TimeoutError):
            return
        except RuntimeError as exc:
            if started:
                self.wfile.write(line(dict(index=index, error=str(exc))))
            else:
                self.send_error(500, str(exc))


class Server(HTTPServer):
    request_queue_size = 8

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--add-voice", action="append", required=True, metavar="NAME[=FILE]")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--steps", type=int, choices=(1, 2), default=1, help="meanflow steps per sentence")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--schedule", choices=["first", "batch", "serial", "overlap"], default="first")
    p.add_argument("--ram", action="store_true", help="keep packed weights in private memory")
    args = p.parse_args()
    if not 1 <= args.threads <= 256 or len(args.add_voice) > 32:
        p.error("expected 1 to 256 threads and 1 to 32 voices")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with ExitStack() as stack:
        server = stack.enter_context(Server(("127.0.0.1", args.port), Request, bind_and_activate=False))
        server.server_bind()
        server.engine = Engine(stack, args.assets, args.add_voice, args.threads, not args.ram, args.steps)
        server.schedule = args.schedule
        server.server_activate()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        while True:
            server.handle_request()


if __name__ == "__main__":
    main()
