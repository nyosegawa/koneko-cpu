"""Compare speaker and last prompt residuals. Run on one sentence without a saved cache."""
import math
import struct
import sys
from pathlib import Path

fmt = struct.Struct("<2048f")
ref, ours = [list(fmt.iter_unpack(Path(p).read_bytes())) for p in sys.argv[1:]]
if len(ref) != 56 or len(ours) < 84:
    raise ValueError("expected exactly one upstream speaker pass and one prefill")
for name, a, b in (("speaker", ref[:28], ours[:56:2]), ("prompt", ref[28:], ours[-28:])):
    for layer, (x, y) in enumerate(zip(a, b)):
        diff = [abs(i-j) for i, j in zip(x, y)]
        rel = math.sqrt(sum(d*d for d in diff)/max(1e-30,sum(i*i for i in x)))
        print(name, layer, f"max={max(diff):.6g} relative_L2={rel:.6g}")
