"""The tables of o1n_gap.sbatch: per variant (model, binding, threads, binary,
profile), the median over the repeats of the prover, the process and GNU time's
counters, and of every component of the prover's time, i.e. the node types and
categories the binary prints and the openings of ZKTFM_PROFILE by commitment.

    python scripts/t2/o1n_gap.py <job output dir> <variants.csv> <components.csv>
"""

import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROW = re.compile(r"^(.+?)\s+([0-9.]+)\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+[0-9.]+%$")


def blocks(txt):
    out, on = {}, None
    for line in txt.splitlines():
        if line.startswith("prover, node type"):
            on = "type"
            continue
        if line.startswith("prover, category"):
            on = "category"
            continue
        if on:
            m = ROW.match(line.strip())
            if not m:
                on = None
                continue
            out[f"{on} {m.group(1)}"] = float(m.group(2))
    return out


def group(first):
    return {"advice": "advice", "cache": "com_KV"}.get(first, "stats" if first.startswith("stats") or first.startswith("prep") else "com_W")


def profile(err):
    out = defaultdict(float)
    pending = []
    for line in err.splitlines():
        if not line.startswith("profile "):
            continue
        w = line.split()
        kv = dict(x.split("=", 1) for x in w[2:] if "=" in x)
        if w[1] == "whir-open-stack":
            pending.append(kv)
        elif w[1] == "open":
            g = group(kv.get("first", ""))
            out[f"open {g}"] += float(kv["s"])
            for p in pending:
                out[f"open {g}: values"] += float(p["values_s"])
                out[f"open {g}: batch sumcheck"] += float(p["batch_s"])
                out[f"open {g}: WHIR"] += float(p["whir_s"])
            pending = []
        elif w[1] == "commit":
            out["commit advice"] += float(kv["s"])
    return out


def gnu(err):
    out = {}
    for key, pat in (
        ("user s", r"User time \(seconds\): ([0-9.]+)"),
        ("sys s", r"System time \(seconds\): ([0-9.]+)"),
        ("voluntary switches", r"Voluntary context switches: (\d+)"),
        ("involuntary switches", r"Involuntary context switches: (\d+)"),
        ("minor faults", r"Minor \(reclaiming a frame\) page faults: (\d+)"),
    ):
        m = re.search(pat, err)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)
    if m:
        out["peak GB"] = int(m.group(1)) / 2**20
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", err)
    if m:
        s = 0.0
        for p in m.group(1).split(":"):
            s = 60 * s + float(p)
        out["process wall s"] = s
    b = re.search(r"^numa before (.*)$", err, re.M)
    a = re.search(r"^numa after (.*)$", err, re.M)
    if a and b:
        kb = dict(x.split("=") for x in b.group(1).split())
        ka = dict(x.split("=") for x in a.group(1).split())
        for k in ("numa_local", "numa_other", "numa_miss"):
            out[f"{k} M pages"] = (int(ka[k]) - int(kb[k])) / 1e6
    return out


def parse(txt, err):
    m = re.search(
        r"time: com_W ([0-9.]+) s and com_KV ([0-9.]+) s once; graph ([0-9.]+) s, advice ([0-9.]+) s, "
        r"limbs and multiplicities ([0-9.]+) s, prover ([0-9.]+) s, verifier ([0-9.]+) s",
        txt,
    )
    r = dict(zip(["setup com_W", "setup com_KV", "graph", "advice", "limbs+mult", "prover", "verifier"], map(float, m.groups())))
    r.update(blocks(txt))
    r.update(profile(err))
    r.update(gnu(err))
    return r


def main(out, variants_csv, components_csv):
    runs = defaultdict(list)
    for p in sorted(Path(out).glob("*.txt")):
        m = re.match(r"(.+)-(none|cores|socket|node0|spread)-(\d+)-(t2|profbin)-(prof|noprof)-(\d+)$", p.stem)
        if not m:
            continue
        try:
            runs[m.groups()[:5]].append(parse(p.read_text(), p.with_suffix(".time").read_text()))
        except AttributeError:
            print(f"no result in {p.name}", file=sys.stderr)
    head = ["prover", "verifier", "process wall s", "user s", "sys s", "voluntary switches", "involuntary switches",
            "minor faults", "numa_local M pages", "numa_other M pages", "numa_miss M pages", "peak GB"]
    with open(variants_csv, "w") as f:
        f.write("model,binding,threads,binary,profile,n,prover_median,prover_min,prover_max," + ",".join(h.replace(" ", "_") for h in head[1:]) + "\n")
        for k, rs in sorted(runs.items()):
            pr = [r["prover"] for r in rs]
            med = [statistics.median(r.get(h, float("nan")) for r in rs) for h in head[1:]]
            f.write(",".join(k) + f",{len(rs)},{statistics.median(pr):.3f},{min(pr):.3f},{max(pr):.3f}," + ",".join(f"{v:.3f}" for v in med) + "\n")
            print(f"{' '.join(k):<60} n={len(rs)} prover {statistics.median(pr):.3f} ({min(pr):.3f} to {max(pr):.3f})")
    comps = sorted({c for rs in runs.values() for r in rs for c in r if c not in head[1:]})
    with open(components_csv, "w") as f:
        f.write("model,binding,threads,binary,profile,component,median_s\n")
        for k, rs in sorted(runs.items()):
            for c in comps:
                vals = [r[c] for r in rs if c in r]
                if vals:
                    f.write(",".join(k) + f",{c},{statistics.median(vals):.4f}\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
