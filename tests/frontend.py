"""Exercise cleanup, control placement, and verified byte-range recovery without model files."""
import hashlib
import io
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import Reader
from generate import sentence_ids, TEXT
from download import download
from text import clean


class Response(io.BytesIO):
    status = 206

    def __init__(self, data, start):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes {start}-7/10"}


class Frontend(unittest.TestCase):
    def test_mixed(self):
        for text in ["오늘은 ABC 12km", "我用 USB 充电。", "Café élan", "हिन्दी २०"]:
            spoken, skipped = clean(text + " 🔔 https://example.org/x")
            self.assertEqual(spoken, text)
            self.assertCountEqual(skipped, ["🔔", "https://example.org/x"])
        self.assertFalse(clean("🫠\u200d\ufe0f\ud800")[0])

    def test_expression(self):
        for text in ("[joyful] Yes.", "One <pause> two.", "Only (((you)))."):
            ids = sentence_ids(lambda x: list(x.encode()), clean(text)[0])
            self.assertEqual(bytes(ids[:ids.index(TEXT)]), b"{emo: 1}")
            self.assertEqual(bytes(ids[ids.index(TEXT)+1:-2]), text.encode())
        self.assertEqual(sentence_ids(lambda x: list(x.encode()), "[3]")[0], TEXT)

    def test_resume(self):
        out = io.BytesIO()
        requests = []

        def reply(req, **kw):
            requests.append(req.get_header("Range"))
            return Response(b"ab", 4) if len(requests) == 1 else Response(b"cd", 6)

        with patch("urllib.request.urlopen", reply):
            download("test", out, 4, 4, hashlib.sha256(b"abcd").hexdigest(), True)
        self.assertEqual(out.getvalue(), b"\0"*4 + b"abcd")
        self.assertEqual(requests, ["bytes=4-7", "bytes=6-7"])

    def test_corruption(self):
        with patch("urllib.request.urlopen", return_value=Response(b"abce", 4)):
            with self.assertRaises(ValueError):
                download("test", io.BytesIO(), 4, 4, hashlib.sha256(b"abcd").hexdigest(), True)

    def test_unexpected_global(self):
        with self.assertRaises(pickle.UnpicklingError):
            Reader(io.BytesIO(pickle.dumps(eval))).load()


if __name__ == "__main__":
    unittest.main()
