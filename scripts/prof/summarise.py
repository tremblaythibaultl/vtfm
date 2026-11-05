"""The time tables of the profiling runs (scripts/prof): where the prover's time goes.

Reads the printouts of query.sbatch and offline.sbatch (stdout `.txt`, the
`ZKTFM_PROFILE` lines and GNU time's report in `.err`) and prints, per N and variant,
the median over the repeats of every component, in seconds, and a CSV of the same.

    python scripts/prof/summarise.py <dir of the job outputs>... [--csv out.csv]
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WITNESS_KINDS = {"limbs", "multiplicity"}  # timed in the witness completion, not the prover


def kinds(txt: str) -> dict[str, float]:
    """The `prover, node type` block: seconds per kind."""
    out, on = {}, False
    for line in txt.splitlines():
        if line.startswith("prover, node type"):
            on = True
            continue
        if on:
            if not line.strip():
                break
            parts = line.split()
            out[parts[0]] = float(parts[1])
    return out


def label_group(first: str) -> str:
    """The commitment a group belongs to, from the name of its first member."""
    if first == "advice":
        return "advice"
    if first == "cache":
        return "com_KV"
    if first.startswith("stream"):
        return "boundary"
    if first.startswith("in."):
        return "com_X"
    return "com_W"  # the parameters, the column embeddings and the large tables


def profile_lines(err: str):
    for line in err.splitlines():
        if line.startswith("profile "):
            words = line.split()
            kv = dict(w.split("=", 1) for w in words[2:] if "=" in w)
            yield words[1], kv


def openings(err: str) -> dict[str, float]:
    """Opening time per group label, and of each stack's three parts summed."""
    out: dict[str, float] = defaultdict(float)
    pending: list[dict] = []
    for what, kv in profile_lines(err):
        if what == "whir-open-stack":
            pending.append(kv)
        elif what == "open":
            g = label_group(kv["first"])
            out[f"open {g}"] += float(kv["s"])
            for p in pending:
                out[f"open {g}: box values"] += float(p["values_s"])
                out[f"open {g}: batch sumcheck"] += float(p["batch_s"])
                out[f"open {g}: WHIR"] += float(p["whir_s"])
            pending = []
        elif what == "commit":
            out["commit advice"] += float(kv["s"])
    return out


def setup(err: str) -> dict[str, float]:
    out = {}
    for line in err.splitlines():
        m = re.match(r"profile setup (\w+)(?: .*)? s=([0-9.]+)", line)
        if m:
            out[f"setup {m.group(1)}"] = float(m.group(2))
    return out


def gnu_time(err: str) -> dict[str, float]:
    out = {}
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)
    if m:
        out["peak GB"] = int(m.group(1)) / 2**20
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", err)
    if m:
        secs = 0.0
        for p in m.group(1).split(":"):
            secs = 60 * secs + float(p)
        out["process wall"] = secs
    return out


def query(txt: str, err: str) -> dict[str, float]:
    m = re.search(
        r"time: com_W ([0-9.]+) s and com_KV ([0-9.]+) s once; graph ([0-9.]+) s, advice ([0-9.]+) s, "
        r"limbs and multiplicities ([0-9.]+) s, prover ([0-9.]+) s, verifier ([0-9.]+) s",
        txt,
    )
    r = dict(zip(["once com_W", "once com_KV", "graph", "advice", "limbs+mult", "prover", "verifier"], map(float, m.groups())))
    r.update({f"kind {k}": v for k, v in kinds(txt).items() if k not in WITNESS_KINDS})
    r.update(openings(err))
    r.update(gnu_time(err))
    m = re.search(r"total (\d+) B", txt)
    r["proof MB"] = int(m.group(1)) / 1e6
    return r


def offline(txt: str, err: str) -> dict[str, float]:
    m = re.search(r"setup: com_W and com_X ([0-9.]+) s, the pass of phase A ([0-9.]+) s, com_KV and (\d+) boundaries ([0-9.]+) s", txt)
    r = {"setup com_W+com_X": float(m.group(1)), "setup pass of phase A": float(m.group(2)), "setup com_KV+boundaries": float(m.group(4))}
    r.update(setup(err))
    chunks = re.findall(r"advice ([0-9.]+) s  limbs ([0-9.]+) s  prover ([0-9.]+) s  verifier ([0-9.]+) s  proof (\d+) B", txt)
    r["chunk advice"] = sum(float(c[0]) for c in chunks)
    r["chunk limbs+mult"] = sum(float(c[1]) for c in chunks)
    r["prover"] = sum(float(c[2]) for c in chunks)
    r["longest chunk prover"] = max(float(c[2]) for c in chunks)
    r["verifier"] = sum(float(c[3]) for c in chunks)
    r["proof MB"] = sum(int(c[4]) for c in chunks) / 1e6
    r["chunks"] = len(chunks)
    r.update({f"kind {k}": v for k, v in kinds(txt).items() if k not in WITNESS_KINDS})
    r.update(openings(err))
    r.update(gnu_time(err))
    return r


def main() -> None:
    args = sys.argv[1:]
    csv_out = None
    if "--csv" in args:
        i = args.index("--csv")
        csv_out = Path(args[i + 1])
        del args[i : i + 2]
    runs: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for d in map(Path, args):
        for txt_path in sorted(d.glob("*.txt")):
            m = re.match(r"(query|offline)-N(\d+)-(\w+?)(?:-\d+)?$", txt_path.stem)
            if not m:
                continue
            txt, err = txt_path.read_text(), txt_path.with_suffix(".err").read_text()
            if "prover" not in txt:
                print(f"skipping {txt_path}: incomplete", file=sys.stderr)
                continue
            phase, n, h = m.group(1), int(m.group(2)), m.group(3)
            runs[(phase, n, h)].append((query if phase == "query" else offline)(txt, err))
    rows = []
    for (phase, n, h), rs in sorted(runs.items()):
        keys = sorted({k for r in rs for k in r})
        med = {k: statistics.median(r.get(k, 0.0) for r in rs) for k in keys}
        tracked = sum(v for k, v in med.items() if k.startswith("kind "))
        med["prover untracked"] = med["prover"] - tracked
        rows.append((phase, n, h, len(rs), med))
    for phase, n, h, reps, med in rows:
        print(f"\n== {phase} N={n} {h} ({reps} runs, median)")
        for k in sorted(med):
            print(f"  {k:<40} {med[k]:>12.3f}")
    if csv_out:
        keys = sorted({k for *_, med in rows for k in med})
        with csv_out.open("w") as f:
            f.write("phase,N,variant,runs," + ",".join(keys) + "\n")
            for phase, n, h, reps, med in rows:
                f.write(f"{phase},{n},{h},{reps}," + ",".join(f"{med.get(k, 0.0):.6f}" for k in keys) + "\n")
        print(f"\nwrote {csv_out}")


if __name__ == "__main__":
    main()
