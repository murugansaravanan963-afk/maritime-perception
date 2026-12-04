#!/usr/bin/env python3
"""CPU efficiency run of the integer C++ post-processing on a Raspberry Pi 5.

Records what the CPU vs FPGA comparison needs: latency (median, P95), utilization of
the pinned core, core frequency, temperature/throttling, and power idle vs loaded.

Power comes from `vcgencmd pmic_read_adc`: the sum of V x I over the PMIC rails. That
covers the SoC and on-board rails, NOT the whole board (5 V input conversion, USB, fan
and the AI HAT are missing). If you have a USB-C power meter, read it during the idle
and load phases and pass --meter-idle-w / --meter-load-w; those are recorded separately.

  python3 pi_efficiency.py --vectors powerline_real_20261021_194236/rtl_vectors
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent

def command(args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=10, check=False)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None

def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None

PMIC_LINE = re.compile(r"^\s*(\S+)_([AV])\s+\w+\(\d+\)=([0-9.]+)[AV]\s*$")

def parse_pmic(text):
    """Sum V x I over rails reported with both a current and a voltage."""
    amps, volts = {}, {}
    for line in (text or "").splitlines():
        m = PMIC_LINE.match(line)
        if m:
            (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    rails = {name: volts[name] * amps[name] for name in amps if name in volts}
    return {"total_w": sum(rails.values()), "rails_w": rails} if rails else None

THROTTLE_BITS = {0: "under_voltage_now", 1: "arm_freq_capped_now", 2: "throttled_now", 3: "soft_temp_limit_now",
                 16: "under_voltage_occurred", 17: "arm_freq_capped_occurred", 18: "throttled_occurred",
                 19: "soft_temp_limit_occurred"}

def decode_throttled(text):
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", text or "")
    if not m:
        return None
    v = int(m.group(1), 16)
    return {"raw": m.group(1), "flags": [name for bit, name in THROTTLE_BITS.items() if v >> bit & 1]}

def cpu_times():
    """Per-core (busy, total) jiffies from /proc/stat."""
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        f = line.split()
        if re.fullmatch(r"cpu\d+", f[0]):
            v = list(map(int, f[1:9]))
            idle = v[3] + v[4]
            out[int(f[0][3:])] = (sum(v) - idle, sum(v))
    return out

def sample(cpu):
    temp = re.search(r"temp=([0-9.]+)", command(["vcgencmd", "measure_temp"]) or "")
    arm = re.search(r"=(\d+)", command(["vcgencmd", "measure_clock", "arm"]) or "")
    freq = read_text(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    pmic = parse_pmic(command(["vcgencmd", "pmic_read_adc"]))
    return {"t": time.monotonic(), "temp_c": float(temp.group(1)) if temp else None,
            "arm_clock_hz": int(arm.group(1)) if arm else None,
            "pinned_core_khz": int(freq) if freq else None,
            "pmic_w": pmic["total_w"] if pmic else None,
            "throttled": decode_throttled(command(["vcgencmd", "get_throttled"]))}

def monitor(cpu, seconds, interval, stop=None):
    """Sample until `seconds` elapse or `stop` is set; utilization from /proc/stat deltas."""
    samples, t_end = [], time.monotonic() + seconds
    prev = cpu_times()
    while time.monotonic() < t_end and not (stop and stop.is_set()):
        time.sleep(interval)
        cur = cpu_times()
        s = sample(cpu)
        s["core_util"] = {c: (cur[c][0] - prev[c][0]) / max(1, cur[c][1] - prev[c][1]) for c in cur}
        prev = cur
        samples.append(s)
    return samples

def summarize(samples, cpu):
    def stat(key, fn=lambda s, k: s[k]):
        v = [fn(s, key) for s in samples if fn(s, key) is not None]
        return {"min": min(v), "median": statistics.median(v), "max": max(v), "mean": statistics.fmean(v)} if v else None
    flags = sorted({f for s in samples if s["throttled"] for f in s["throttled"]["flags"]})
    cores = sorted(samples[0]["core_util"]) if samples else []
    return {"samples": len(samples), "temp_c": stat("temp_c"), "arm_clock_hz": stat("arm_clock_hz"),
            "pinned_core_khz": stat("pinned_core_khz"), "pmic_w": stat("pmic_w"),
            "pinned_core_util": stat(cpu, lambda s, k: s["core_util"].get(k)),
            "other_cores_util_mean": {c: statistics.fmean(s["core_util"][c] for s in samples) for c in cores if c != cpu},
            "throttle_flags_seen": flags,
            "throttled_raw_values": sorted({s["throttled"]["raw"] for s in samples if s["throttled"]})}

def build(exe):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise SystemExit("Install g++: sudo apt install g++")
    cmd = [compiler, "-O3", "-DNDEBUG", "-std=c++17", str(ROOT / "cpu_bench.cpp"), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return {"command": cmd, "compiler": command([compiler, "--version"]),
            "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest()}

def run_bench(exe, vectors, iterations, warmup, cpu):
    """cpu_bench verifies all golden checkpoints before timing and prints JSON."""
    p = subprocess.run([str(exe), str(vectors), str(iterations), str(warmup)], text=True,
                       capture_output=True, check=True, preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))
    return json.loads(p.stdout)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vectors", type=Path, required=True, help="rtl_vectors folder of a real capture")
    ap.add_argument("--cpu", type=int, default=3, help="core for the benchmark (sampler uses another core)")
    ap.add_argument("--idle-seconds", type=float, default=60)
    ap.add_argument("--load-seconds", type=float, default=60)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--settle-seconds", type=float, default=30, help="wait before the idle phase")
    ap.add_argument("--meter-idle-w", type=float, help="USB-C meter reading during the idle phase")
    ap.add_argument("--meter-load-w", type=float, help="USB-C meter reading during the load phase")
    ap.add_argument("--out", type=Path, default=ROOT / "pi_efficiency_results.json")
    a = ap.parse_args()
    if not Path("/proc/stat").exists() or not shutil.which("vcgencmd"):
        raise SystemExit("Run this on the Raspberry Pi 5 (needs /proc/stat and vcgencmd).")
    cores = sorted(os.sched_getaffinity(0))
    if a.cpu not in cores or len(cores) < 2:
        raise SystemExit(f"--cpu {a.cpu} must be one of {cores}, with another core free for sampling")
    sampler = next(c for c in cores if c != a.cpu)
    os.sched_setaffinity(0, {sampler})
    vectors = a.vectors.resolve()
    exe = ROOT / "cpu_bench"
    report = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "model": read_text("/proc/device-tree/model"), "kernel": command(["uname", "-a"]),
              "pinned_cpu": a.cpu, "sampler_cpu": sampler,
              "governor": read_text(f"/sys/devices/system/cpu/cpu{a.cpu}/cpufreq/scaling_governor"),
              "vectors": str(vectors), "build": build(exe),
              "power_method": "vcgencmd pmic_read_adc: sum of V x I over PMIC rails (SoC + on-board rails; excludes 5 V input conversion, USB, fan, AI HAT)"}
    print("1/4 latency run (1000 iterations per frame, golden checkpoints verified first)...", flush=True)
    std = run_bench(exe, vectors, 1000, 30, a.cpu)
    report["latency"] = {"pooled": std["pooled_latency"], "frames": len(std["frames"]), "iterations_per_frame": 1000}
    frame_ms = std["pooled_latency"]["median_ms"]
    print(f"   median {frame_ms:.4f} ms, p95 {std['pooled_latency']['p95_ms']:.4f} ms", flush=True)
    print(f"2/4 settling {a.settle_seconds:.0f} s, then idle phase {a.idle_seconds:.0f} s (do not touch the Pi)...", flush=True)
    time.sleep(a.settle_seconds)
    idle = monitor(a.cpu, a.idle_seconds, a.interval)
    print(f"3/4 load phase {a.load_seconds:.0f} s on core {a.cpu}...", flush=True)
    iters = max(1, min(1_000_000, math.ceil(a.load_seconds * 1000 / (frame_ms * len(std["frames"])))))
    result, stop = {}, threading.Event()
    def worker():
        try:
            result["bench"] = run_bench(exe, vectors, iters, 30, a.cpu)
        finally:
            stop.set()
    th = threading.Thread(target=worker)
    th.start()
    time.sleep(5)  # skip vector parsing, checkpoint verification and warmup
    load = monitor(a.cpu, a.load_seconds * 3, a.interval, stop)
    th.join()
    load = load[:-1]  # last sample may include the benchmark's exit
    print("4/4 summarizing...", flush=True)
    report["sustained_latency"] = {"pooled": result["bench"]["pooled_latency"], "iterations_per_frame": iters}
    report["idle"], report["load"] = summarize(idle, a.cpu), summarize(load, a.cpu)
    p_idle = report["idle"]["pmic_w"]["mean"] if report["idle"]["pmic_w"] else None
    p_load = report["load"]["pmic_w"]["mean"] if report["load"]["pmic_w"] else None
    med, p95 = report["latency"]["pooled"]["median_ms"], report["latency"]["pooled"]["p95_ms"]
    def energy(p_i, p_l):
        if p_i is None or p_l is None:
            return None
        return {"idle_w": p_i, "load_w": p_l, "delta_w": p_l - p_i,
                "energy_per_frame_total_mj": p_l * med, "energy_per_frame_above_idle_mj": (p_l - p_i) * med}
    report["energy"] = {"pmic_rails": energy(p_idle, p_load),
                        "usb_meter": energy(a.meter_idle_w, a.meter_load_w),
                        "basis": "median latency x power; W x ms = mJ"}
    report["cpu_resources"] = {"cores_used": 1, "cpu_time_per_frame_ms": med,
                               "core_duty_at_30fps": med * 30 / 1000, "core_duty_at_30fps_p95": p95 * 30 / 1000,
                               "note": "Single-threaded busy loop: the pinned core is ~100% during the load phase by design; duty at 30 FPS is the deployable share."}
    report["samples"] = {"idle": idle, "load": load}
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    L, I = report["load"], report["idle"]
    print(f"\nLatency: median {med:.4f} ms, p95 {p95:.4f} ms (sustained run median {report['sustained_latency']['pooled']['median_ms']:.4f} ms)")
    print(f"Pinned core {a.cpu} utilization under load: {L['pinned_core_util']['mean']*100:.1f}%; at 30 FPS it would be {med*3:.2f}%")
    print(f"Core frequency under load: {L['pinned_core_khz']['min']/1000:.0f}-{L['pinned_core_khz']['max']/1000:.0f} MHz (governor {report['governor']})")
    print(f"Temperature: idle {I['temp_c']['max']:.1f} C, load max {L['temp_c']['max']:.1f} C; throttle flags seen: {L['throttle_flags_seen'] or 'none'}")
    if report["energy"]["pmic_rails"]:
        e = report["energy"]["pmic_rails"]
        print(f"PMIC rails: idle {e['idle_w']:.3f} W, load {e['load_w']:.3f} W, +{e['delta_w']:.3f} W; "
              f"energy/frame {e['energy_per_frame_total_mj']:.3f} mJ total, {e['energy_per_frame_above_idle_mj']:.3f} mJ above idle")
    print(f"Saved {a.out}")

if __name__ == "__main__":
    main()
