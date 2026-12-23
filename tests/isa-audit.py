"""Check that vector instructions stay in their kernel set: python3 tests/isa-audit.py build/koneko-cpu, on Linux.

The linker keeps one copy of an inline function or template instance that several files use. Kept from a kernel set's
file, it holds that set's instructions and stops every caller on a CPU without them. So this fails when a global x86
function other than the sets' *_kernels() uses ymm or zmm, or a weak ARM one uses instructions above ARMv8.0.
"""
import platform
import re
import subprocess
import sys

ARM_SET_INSTRUCTIONS = re.compile(r"\s(sdot|udot|usdot|sudot|smmla|ummla|usmmla|bfmmla|bfdot|bfmlal[bt]|bfcvtn?2?|smstart|smstop)\s")


def main():
    binary = sys.argv[1]
    x86 = platform.machine() in ("x86_64", "AMD64")
    binding = {}
    nm = subprocess.run(["nm", "--defined-only", binary], capture_output=True, text=True, check=True).stdout
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3:
            binding[int(parts[0], 16)] = parts[1]
    dis = subprocess.run(["objdump", "-d", "--no-show-raw-insn", binary], capture_output=True, text=True, check=True).stdout
    found, wrong, name, address, uses = 0, [], None, 0, False

    def close():
        nonlocal found
        if not name or not uses:
            return
        found += 1
        kind = binding.get(address, "?")
        if (kind in "TW" and not name.endswith("_kernelsEv")) if x86 else kind in "WV":
            wrong.append((kind, name))

    for line in dis.splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
        if m:
            close()
            name, address, uses = m.group(2), int(m.group(1), 16), False
        elif not uses:
            uses = ("%ymm" in line or "%zmm" in line) if x86 else bool(ARM_SET_INSTRUCTIONS.search(line))
    close()
    what = "ymm or zmm" if x86 else "a set's instructions above ARMv8.0"
    print(f"{found} functions use {what}; {len(wrong)} of them are shared with the other code")
    for kind, n in wrong:
        demangled = subprocess.run(["c++filt", n], capture_output=True, text=True).stdout.strip()
        print(f"  {kind} {demangled[:200]}")
    if x86 and found == 0:
        sys.exit("no function uses ymm or zmm, so the x86 sets are missing from the build")
    sys.exit(1 if wrong else 0)


main()
