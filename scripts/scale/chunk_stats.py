#!/usr/bin/env python3
"""The chunks of a run of scale/phase.sbatch, one row each: its kind, the process
which proved it, its wall time in that process (from the end of the chunk before, or
of the statement, to its proof written), its prover time and binary proof size (the
printout), its JSON file, and its peak, the largest resident memory sampled while it
ran (ZKTFM_PROFILE_RSS, every 2 s), in GiB; under GNU time's peak for a process of one
chunk. Then each kind's count and ranges.
    chunk_stats.py <run directory> [<csv out>]
"""
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
labels = {}
for line in (run / "chunks.txt").read_text().splitlines():
    i, label = line.split(" ", 1)
    labels[label] = int(i)
json_size = {}
for line in (run / "proofs.txt").read_text().splitlines():
    m = re.fullmatch(r"chunk-(\d+)\.json (\d+)", line.strip())
    if m:
        json_size[int(m[1])] = int(m[2])
host = {}
for line in (run / "tasks.txt").read_text().splitlines():
    m = re.match(r"(\S+) \[\S+\] on (\S+),", line)
    if m:
        host[m[1]] = m[2]

CHUNK = re.compile(r"^(\S.*?)\s+\d+ nodes .* prover ([\d.]+) s\s+verifier [\d.]+ s\s+proof (\d+) B")
STAGE = re.compile(r"^profile stage (.*) t=([\d.]+) dt=[\d.]+(?: rss_gb=([\d.]+) peak_gb=([\d.]+))?")
RSS = re.compile(r"^profile rss t=([\d.]+) gb=([\d.]+)")
GIB = 1e9 / 2**30

rows = []
for txt in sorted(run.glob("chunk-*.txt")) + sorted(run.glob("task-*.txt")):
    task = txt.stem
    err = txt.with_suffix(".err").read_text().splitlines()
    chunks = [CHUNK.match(l) for l in txt.read_text().splitlines()]
    chunks = [(m[1], float(m[2]), int(m[3])) for m in chunks if m]
    stages, samples, time_peak = [], [], None
    for l in err:
        if m := STAGE.match(l):
            stages.append((m[1], float(m[2]), float(m[3]) if m[3] else 0.0))
            if m[3]:
                samples.append((float(m[2]), float(m[3])))
        elif m := RSS.match(l):
            samples.append((float(m[1]), float(m[2])))
        elif "Maximum resident" in l:
            time_peak = int(l.split()[-1]) / 2**20
    # The windows: from the stage before each chunk's graph to its proof written.
    ends = [t for name, t, _ in stages if name == "the proof written"]
    starts = []
    for k, (name, t, _) in enumerate(stages):
        if name == "the graph of the chunk":
            starts.append(stages[k - 1][1])
    for k, (label, prover, proof) in enumerate(chunks):
        a, b = starts[k], ends[k]
        peak = max((g for t, g in samples if a - 1e-9 <= t <= b), default=0.0) * GIB
        if len(chunks) == 1 and time_peak:
            peak = time_peak
        idx = labels[label]
        rows.append(dict(index=idx, label=label, task=task, host=host.get(task, "?"),
                         wall=b - a, prover=prover, peak=peak, proof=proof,
                         json=json_size.get(idx, 0)))

rows.sort(key=lambda r: r["index"])


def kind(label):
    p = label.split()
    return "f" if p[0] == "f" else p[1]


head = "index,label,kind,task,host,wall_s,prover_s,peak_gib,proof_bytes,json_bytes"
out = [head] + [
    f'{r["index"]},{r["label"]},{kind(r["label"])},{r["task"]},{r["host"]},{r["wall"]:.1f},'
    f'{r["prover"]:.1f},{r["peak"]:.1f},{r["proof"]},{r["json"]}' for r in rows]
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text("\n".join(out) + "\n")
print(f"{len(rows)} chunks, proofs {sum(r['proof'] for r in rows)} B binary, "
      f"{sum(r['json'] for r in rows)} B JSON")
print(f"{'kind':<7}{'count':>6}  {'prover s':>14}  {'wall s':>14}  {'peak GiB':>14}  {'proof MB':>14}  {'JSON MB':>14}")
for k in ["pre", "column", "post", "block", "rows", "f"]:
    rs = [r for r in rows if kind(r["label"]) == k]
    if not rs:
        continue

    def rng(key, scale=1.0, fmt="{:.1f}"):
        v = [r[key] * scale for r in rs]
        return (fmt.format(min(v)) + " to " + fmt.format(max(v))).rjust(14)

    print(f"{k:<7}{len(rs):>6}  {rng('prover')}  {rng('wall')}  {rng('peak')}  "
          f"{rng('proof', 1e-6, '{:.2f}')}  {rng('json', 1e-6, '{:.2f}')}")
