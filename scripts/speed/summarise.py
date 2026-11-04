"""Summarise the outputs of the jobs of speed.md: one row per measured process, then
the median and the range over the repeats of each variant.

    python3 scripts/speed/summarise.py speed/single-hash-<job> [more directories...]

A process is the pair <label>.txt, <label>.time of `common.sh`'s `run` or of
`chunk_task.sh`; the label ends in -<repeat> when the run is repeated. The prover,
verifier and proof size come from the binary's printout, the rest from GNU time.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

TIME = {
    "user": r"User time \(seconds\): ([\d.]+)",
    "sys": r"System time \(seconds\): ([\d.]+)",
    "peak_gb": r"Maximum resident set size \(kbytes\): (\d+)",
    "faults": r"Minor \(reclaiming a frame\) page faults: (\d+)",
    "vcs": r"Voluntary context switches: (\d+)",
    "ics": r"Involuntary context switches: (\d+)",
    "wall": r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)",
}


def seconds(clock):
    parts = [float(p) for p in clock.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def row(txt, time):
    out = {}
    text = txt.read_text(errors="replace") if txt.exists() else ""
    m = re.search(r"^time: .*prover ([\d.]+) s, verifier ([\d.]+) s", text, re.M)  # a query
    if m:
        out["prover"], out["verifier"] = float(m[1]), float(m[2])
        m = re.search(r"^proof: .* total (\d+) B", text, re.M)
        out["bytes"] = int(m[1]) if m else None
    else:  # chunks of phase A, summed
        chunks = re.findall(r"prover ([\d.]+) s  verifier ([\d.]+) s  proof (\d+) B", text)
        if chunks:
            out["prover"] = sum(float(c[0]) for c in chunks)
            out["verifier"] = sum(float(c[1]) for c in chunks)
            out["bytes"] = sum(int(c[2]) for c in chunks)
            out["chunks"] = len(chunks)
        m = re.search(r"verifier ([\d.]+) s, proofs (\d+) B", text)  # verify-offline
        if m and not chunks:
            out["verifier"], out["bytes"] = float(m[1]), int(m[2])
    t = time.read_text(errors="replace") if time.exists() else ""
    for k, pat in TIME.items():
        m = re.search(pat, t)
        if m:
            out[k] = seconds(m[1]) if k == "wall" else float(m[1])
    if "peak_gb" in out:
        out["peak_gb"] /= 1024 * 1024
    if "user" in out and "sys" in out:
        out["sys_share"] = out["sys"] / (out["user"] + out["sys"])
    return out


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if v < 10 else f"{v:.1f}"
    return str(v)


def main():
    keys = ["prover", "verifier", "bytes", "peak_gb", "wall", "user", "sys", "sys_share",
            "faults", "vcs", "ics"]
    groups = defaultdict(list)
    print("dir,label," + ",".join(keys))
    for d in map(Path, sys.argv[1:]):
        for time in sorted(d.glob("*.time")):
            label = time.stem
            r = row(d / f"{label}.txt", time)
            print(f"{d.name},{label}," + ",".join(fmt(r.get(k)) for k in keys))
            groups[(d.name, re.sub(r"-\d+$", "", label))].append(r)
    print("\nmedian (range) over the repeats")
    print("dir,variant,n," + ",".join(keys))
    for (d, v), rs in groups.items():
        cells = []
        for k in keys:
            xs = [r[k] for r in rs if r.get(k) is not None]
            if not xs:
                cells.append("-")
            elif min(xs) == max(xs):
                cells.append(fmt(xs[0]))
            else:
                xs.sort()
                cells.append(f"{fmt(xs[len(xs) // 2])} ({fmt(xs[0])} to {fmt(xs[-1])})")
        print(f"{d},{v},{len(rs)}," + ",".join(cells))


if __name__ == "__main__":
    main()
