"""The tables of t3.md from the outputs of onetime.sbatch: the one-time phase of each
run, TACO's and TabPFN v2's, per kind of chunk and summed, and O1, the median and the
range of the prover of a query against the proven cache and of today's.

    python3 scripts/t3/summarise.py <out>
"""

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def kind(label):
    """The kind of a chunk: the compressor's blocks, its test rows, the predictor."""
    if label.startswith("g0 block"):
        return "compressor, phase A"
    if label.startswith("g0 rows"):
        return "compressor, test rows"
    if label.startswith("f "):
        return "predictor, MLP and phase A"
    return "phase A"


def peak_gb(path):
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", path.read_text())
    return int(m.group(1)) / 1e6 if m else float("nan")


def wall(path):
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", path.read_text())
    if not m:
        return float("nan")
    parts = [float(x) for x in m.group(1).split(":")]
    s = 0.0
    for x in parts:
        s = 60 * s + x
    return s


def onetime(out):
    print("run,model,kind,chunks,pairs,committed,advice_s,limbs_s,prover_s,verifier_s,proof_MB")
    for p in sorted(Path(out).glob("*.csv")):
        m = re.match(r"(taco|v2)-(\w+)-N(\d+)\.csv", p.name)
        if not m:
            continue
        model, run, n = m.groups()
        sums = defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0])
        for r in csv.DictReader(p.open()):
            for k in (kind(r["chunk"]), "total"):
                s = sums[k]
                s[0] += 1
                s[1] += int(r["pairs"])
                s[2] += int(r["committed_entries"])
                s[3] += float(r["advice_s"])
                s[4] += float(r["complete_s"])
                s[5] += float(r["prover_s"])
                s[6] += float(r["verifier_s"])
                s[7] += sum(int(r[c]) for c in ("messages_bytes", "commitment_bytes", "opening_bytes"))
        for k, s in sums.items():
            print(
                f"{run} N={n},{model},{k},{s[0]},{s[1]},{s[2]},{s[3]:.1f},{s[4]:.1f},{s[5]:.1f},"
                f"{s[6]:.2f},{s[7] / 1e6:.1f}"
            )
        label = f"{model}-{run}-N{n}"
        t = Path(out) / f"{label}.time"
        if t.exists():
            print(f"{run} N={n},{model},process,wall {wall(t):.0f} s,peak {peak_gb(t):.1f} GB")
        txt = Path(out) / f"{label}.txt"
        if txt.exists():
            for line in txt.read_text().splitlines():
                if line.startswith("setup:"):
                    print(f"{run} N={n},{model},{line}")


def o1(out):
    rows = defaultdict(list)
    for p in sorted(Path(out).glob("o1-*.txt")):
        m = re.match(r"o1-(taco|v2)-(\w+)-b(\d+)-(\d+)\.txt", p.name)
        text = p.read_text()
        r = re.search(r"prover ([0-9.]+) s, verifier ([0-9.]+) s", text)
        if not m or not r:
            print(f"no result in {p.name}", file=sys.stderr)
            continue
        rows[m.groups()[:3]].append((float(r.group(1)), float(r.group(2)), peak_gb(p.with_suffix(".time"))))
    print("model,run,batch,n,prover_median,prover_min,prover_max,verifier_median,peak_GB")
    for (model, run, batch), xs in sorted(rows.items()):
        pr = [x[0] for x in xs]
        print(
            f"{model},{run},{batch},{len(xs)},{statistics.median(pr):.2f},{min(pr):.2f},{max(pr):.2f},"
            f"{statistics.median(x[1] for x in xs):.3f},{statistics.median(x[2] for x in xs):.1f}"
        )


if __name__ == "__main__":
    onetime(sys.argv[1])
    print()
    o1(sys.argv[1])
