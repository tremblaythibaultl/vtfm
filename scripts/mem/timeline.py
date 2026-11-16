#!/usr/bin/env python3
"""The memory of a process stage by stage, from the standard error of a run of
scripts/mem/profile.sbatch: for each `profile stage` line, its time, its duration, the
resident memory at its end and the largest sample of ZKTFM_PROFILE_RSS during it.

    python3 scripts/mem/timeline.py runs/mem-profile-<job>/base-block3-N2048.err ...
"""
import re
import sys

for path in sys.argv[1:]:
    print(f"== {path}")
    samples, stages = [], []
    peak_rss = None
    for line in open(path, errors="replace"):
        m = re.match(r"profile rss t=([\d.]+) gb=([\d.]+)", line)
        if m:
            samples.append((float(m[1]), float(m[2])))
            continue
        m = re.match(r"profile stage (.*?) t=([\d.]+) dt=([\d.]+)(?: rss_gb=([\d.]+) peak_gb=([\d.]+))?", line)
        if m:
            stages.append((m[1], float(m[2]), float(m[3]), m[4], m[5]))
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", line)
        if m:
            peak_rss = int(m[1]) / 1048576
    print(f"{'stage':<58} {'t':>8} {'dt':>7} {'rss':>7} {'max in':>7} {'peak':>7}")
    prev = 0.0
    for name, t, dt, rss, peak in stages:
        inside = [g for (s, g) in samples if prev <= s <= t]
        mx = max(inside) if inside else float("nan")
        print(f"{name[:58]:<58} {t:8.2f} {dt:7.2f} {rss or '':>7} {mx:7.1f} {peak or '':>7}")
        prev = t
    if peak_rss:
        print(f"peak (GNU time): {peak_rss:.1f} GiB")
