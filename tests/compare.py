import json
import math
import struct
from pathlib import Path


def compare(ref, test, lang):
    a = json.loads((ref / f"{lang}.json").read_text())["chunks"][0]
    b = json.loads((test / f"{lang}.json").read_text())["chunks"][0]
    for key in ("prompt", "generated"):
        if a[key] != b[key]:
            raise ValueError(f"{lang}: {key} mismatch: {len(a[key])}, {len(b[key])}")
    row = struct.Struct("<6572f")
    src = (ref / f"{lang}.f32").read_bytes()
    dst = (test / f"{lang}.f32").read_bytes()
    n = len(a["generated"]) + 1
    if len(src) != len(dst) or len(src) != n * row.size:
        raise ValueError("wrong logit count")
    max_err = total = same = 0
    for x, y in zip(row.iter_unpack(src), row.iter_unpack(dst)):
        err = [abs(i-j) for i, j in zip(x, y)]
        max_err = max(max_err, max(err))
        total += sum(d*d for d in err)
        same += x.index(max(x)) == y.index(max(y))
    rmse = math.sqrt(total / (n*6572))
    print(f"{lang} prompt={len(a['prompt'])} max={max_err:.6g} rms={rmse:.6g} argmax={same}/{n}")
    return max_err, rmse, same/n


if __name__ == "__main__":
    import sys
    for lang in ("en", "es", "zh"):
        compare(Path(sys.argv[1]), Path(sys.argv[2]), lang)
