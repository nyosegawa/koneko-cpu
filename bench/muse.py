"""Measure this machine for the questions that decide what to build next. About two minutes after the build.

    python3 bench/muse.py /path/to/assets

It prints the CPU topology and limits, sustained rates of memory and of the product kernel on 1 to 3 threads, and the
time per token, the decoder time for 132 codes and wall time from text to WAV. Use --full for the pinning sweep.
CPU counters include stolen and throttled time. "auto" is --threads 0, which times the passes and keeps the fastest thread count; "use" shows it. Send back
everything it prints.
"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINES = ["That sounds like a really long day. Do you want to talk about it?",
         "I made some tea for you. Come and sit with me for a while.",
         "I can stay with you for a while if that would help."]


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def group():
    """The directory of this process's cgroup v2, or of the root one."""
    for line in (read("/proc/self/cgroup") or "").splitlines():
        if line.startswith("0::"):
            return "/sys/fs/cgroup" + line[3:].rstrip("/")
    return "/sys/fs/cgroup"


def counters():
    """Seconds stolen by the hypervisor on all CPUs, and the cgroup's throttled seconds and periods."""
    out = {}
    stat = read("/proc/stat")
    if stat:
        out["steal_s"] = int(stat.splitlines()[0].split()[8]) / os.sysconf("SC_CLK_TCK")
    for directory in dict.fromkeys([group(), "/sys/fs/cgroup"]):
        for line in (read(directory + "/cpu.stat") or "").splitlines():
            key, value = line.split()
            if key == "throttled_usec" and "throttled_s" not in out:
                out["throttled_s"] = int(value) / 1e6
            if key == "nr_throttled" and "throttled_periods" not in out:
                out["throttled_periods"] = int(value)
    return out


def change(before):
    after = counters()
    return " ".join(f"{k}=+{after[k] - before[k]:.2f}" for k in after if k in before) or "counters unreadable"


def topology():
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count()))
    cores = {}
    for cpu in allowed:
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
        cores.setdefault((read(base + "physical_package_id"), read(base + "core_id")), []).append(cpu)
    try:
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except OSError:
        lscpu = ""
    keep = ("Model name", "CPU(s):", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "Hypervisor", "L2", "L3",
            "NUMA node(s)")
    for line in lscpu.splitlines():
        if line.strip().startswith(keep) and "NUMA node0" not in line:
            print("lscpu:", " ".join(line.split()))
    print("allowed CPUs:", allowed)
    print("CPUs by core:", list(cores.values()))
    for name in ("cpu.max", "cpu.weight", "cpuset.cpus.effective"):
        for directory in dict.fromkeys([group(), "/sys/fs/cgroup"]):
            print(f"{directory}/{name}:", read(f"{directory}/{name}") or "unreadable")
    print("cpu pressure:", (read("/proc/pressure/cpu") or "unreadable").replace("\n", " | "))
    print("transparent huge pages:", read("/sys/kernel/mm/transparent_hugepage/enabled") or "unreadable")
    for line in (read("/proc/meminfo") or "").splitlines():
        if line.startswith(("MemTotal", "MemAvailable", "AnonHugePages")):
            print("meminfo:", " ".join(line.split()))
    return list(cores.values())


def pinned(cpus):
    return (lambda: os.sched_setaffinity(0, cpus)) if cpus and hasattr(os, "sched_setaffinity") else None


def generate(args, threads, sentences, cpus=None, tokens=60, audio=False):
    cmd = [sys.executable, "tools/generate.py", "--assets", args.assets, "--cache", "build/muse.kv",
           "--threads", str(threads), "--seed", "1", "--max-tokens", str(tokens)]
    for line in LINES[:sentences]:
        cmd += ["--text", line]
    if audio:
        for i in range(sentences):
            cmd += ["--wav", f"build/muse-{i}.wav"]
    before, used, start = counters(), resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
    data = json.loads(subprocess.check_output(cmd, cwd=ROOT, preexec_fn=pinned(cpus)))
    wall, now = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    count = max(len(c["generated"]) for c in data["chunks"])
    passes = max(data["passes"], 1)
    part = lambda key: f"{1000 * data[key] / passes:5.2f}"
    print(f"{threads if threads else 'auto':>4} {data['decode_threads']:>3} {sentences:>3}  {str(cpus or '-'):<10}"
          f"{1000 * data['decode_s'] / count:7.2f} {data['passes']:>4}/{count:<4}"
          f"{part('matrix_s')} {part('attention_s')} "
          f"{part('other_s')} {part('logits_s')} {data['voice_s'] + data['prefill_s']:6.3f} {data['load_s']:5.2f} "
          f"{(now.ru_utime + now.ru_stime - used.ru_utime - used.ru_stime) / wall:5.2f} "
          f"{now.ru_nivcsw - used.ru_nivcsw:>6}  {change(before)}", flush=True)
    if audio:
        samples = 0
        for item in data["chunks"]:
            with wave.open(str(ROOT / item["wav"])) as f:
                samples += f.getnframes()
        print("audio", json.dumps(dict(sentences=sentences, wall_s=wall, audio_s=samples/24000,
                                     max_child_rss_so_far=now.ru_maxrss, kernels=data["kernels"],
                                     codes=[len(c["audio_tokens"]) for c in data["chunks"]],
                                     **{k: v for k, v in data.items() if k.endswith("_s")})))
    return data


def decoder_budget(assets, codes):
    """Measure a 5.4 s input even when the LM stops at a different length on this machine."""
    sys.path.insert(0, str(ROOT / "tools"))
    from generate import conditioning, load_voice

    folder = Path(assets) / "cpp/student_w4"
    voice = load_voice(folder / "voices.json", "Bella")
    pad = max(0, 132 - len(codes))
    request = " ".join(map(str, [*conditioning(voice), *codes[:132], *([4299] * pad)]))
    cmd = ["build/audio-check", folder / "decoder.bin", "2", "1", "build/muse-budget.wav"]
    keys = ("load_s", "encoder_s", "flow_s", "source_s", "vocoder_s", "decoder_s")
    times = []
    for _ in range(3):
        raw = subprocess.check_output(cmd, input=request, cwd=ROOT, text=True)
        times.append(list(map(float, raw.split())))
    print("decoder (2 threads, 132 codes, median of 3)", json.dumps(dict(
        padded_codes=pad, **dict(zip(keys, map(statistics.median, zip(*times)))))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("assets", help="the directory that holds cpp/model-tq2_1.gguf")
    p.add_argument("--seconds", type=float, default=1.5, help="how long each sustained rate runs")
    p.add_argument("--full", action="store_true", help="include all pinning and thread combinations")
    args = p.parse_args()
    args.assets = str(Path(args.assets).resolve())
    if not (Path(args.assets) / "cpp/student_w4/decoder.bin").is_file():
        p.error("copy the converted cpp/student_w4/decoder.bin into the assets directory")
    sys.stdout.reconfigure(line_buffering=True)
    if not (ROOT / "build/CMakeCache.txt").exists():
        subprocess.run(["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", "build", "-j", str(os.cpu_count())], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    revision = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    print("revision:", revision.strip() or "unknown")
    cores = topology()
    first, start = counters(), time.monotonic()
    print("counters at start:", first or "unreadable")

    print(f"\nsustained rates, {args.seconds} s each (GB/s summed over the threads; wake in microseconds)")
    before = counters()
    subprocess.run(["build/probe", str(args.seconds), "1", "1", "2", "3"], cwd=ROOT, check=True)
    print("during the rates:", change(before))
    if len(cores) >= 2:
        apart = [c[0] for c in cores[:2]]
        print(f"the same for 2 threads pinned to CPUs {apart}")
        subprocess.run(["build/probe", str(args.seconds), "1", "2"], cwd=ROOT, check=True, preexec_fn=pinned(apart))

    print("\nsampled generation of up to 60 tokens a sentence, seed 1")
    print("(ms per token, then per pass by part; prefill and load in seconds; cpus = CPU time / wall)")
    print(" thr use sen  pinned    ms/tok pass/tok  matrix attn other logit prefill load  cpus preempt  counters")
    generate(args, 2, 1)  # its prefill includes making the voice cache when that is missing
    if args.full:
        for sentences in (1, 2, 3):
            for threads in (1, 2, 3, 0):
                generate(args, threads, sentences)
        if len(cores) >= 2:
            generate(args, 2, 1, [c[0] for c in cores[:2]])
            generate(args, 2, 2, [c[0] for c in cores[:2]])
        if len(cores) >= 3:
            generate(args, 3, 1, [c[0] for c in cores[:3]])
        siblings = next((c[:2] for c in cores if len(c) >= 2), None)
        if siblings:
            print("2 threads on the two hardware threads of one core:")
            generate(args, 2, 1, siblings)
        print("1 CPU only:")
        generate(args, 1, 1, cores[0][:1])
        generate(args, 2, 1, cores[0][:1])
    else:
        for threads in (1, 3, 0):
            generate(args, threads, 1)
        generate(args, 2, 2)
        generate(args, 2, 3)
    print("whole sentences, up to 1000 tokens each:")
    for sentences in ((1, 2, 3) if args.full else (1, 3)):
        result = generate(args, 0, sentences, tokens=1000, audio=True)
        if sentences == 1:
            decoder_budget(args.assets, result["chunks"][0]["audio_tokens"])
    print(f"\nmeasured for {time.monotonic() - start:.0f} s; in total: {change(first)}")


if __name__ == "__main__":
    main()
