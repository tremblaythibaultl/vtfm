"""The node measurements of M10a and M11 (scripts/m10/node.sbatch) as one CSV: the
median of the three repetitions of each run and mode, with the fields of
summarise.py and the wall time and peak memory of GNU time, which the node writes
next to each printout. Usage, from the root of the crate:
python3 scripts/m10/summarise_node.py results/m10/fir > results/m10/fir.csv"""

import collections
import csv
import pathlib
import re
import statistics
import sys

from summarise import FIELDS, num

MODES = ["whir-zk-hidden", "whir-zk", "whir-hidden", "whir", "zk-hidden", "zk"]


def wall(text):
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", text)
    if not m:
        return ""
    s = 0.0
    for part in m.group(1).split(":"):
        s = 60 * s + float(part)
    return s


def parse(path):
    text = path.read_text()
    kind, rest = path.stem.split("-", 1)
    rest = rest.rsplit("-", 1)[0]
    mode = next(m for m in MODES if rest == m or rest.endswith("-" + m))
    run = rest[: -len(mode) - 1] if kind != "setup" else ""
    row = {"kind": kind, "run": run, "mode": mode}
    timing = path.with_suffix(".time").read_text()
    row["peak_gb"] = round(num(r"Maximum resident set size \(kbytes\): (\d+)", timing, int) / 2**20, 2)
    row["wall_s"] = wall(timing)
    if kind == "setup":
        row["commit_s"] = num(r"commit ([\d.]+) s", text)
        row["setup_proof_s"] = num(r"declared width: prove ([\d.]+) s", text)
        row["setup_proof_b"] = num(r"declared width: prove [\d.]+ s, (\d+) B", text, int)
        row["views_prove_s"] = num(r"same tensors: prove ([\d.]+) s", text)
        row["views_verify_s"] = num(r"same tensors: prove [\d.]+ s, verify ([\d.]+) s", text)
        row["views_b"] = num(r"same tensors: .*, (\d+) B", text, int)
    elif kind == "block3":
        line = next(l for l in text.splitlines() if l.startswith("block 3"))
        row["prover_s"] = num(r"prover ([\d.]+) s", line)
        row["verifier_s"] = num(r"verifier ([\d.]+) s", line)
        row["proof_b"] = num(r"proof (\d+) B", line, int)
    else:
        row["prover_s"] = num(r"prover ([\d.]+) s, verifier", text)
        row["verifier_s"] = num(r"verifier ([\d.]+) s\n", text)
        row["proof_b"] = num(r"total (\d+) B", text, int)
        row["openings_b"] = num(r"openings (\d+) B", text, int)
        row["per_query_prover_s"] = num(r"per query: prover ([\d.]+) s", text)
        row["per_query_proof_b"] = num(r"per query: .*proof (\d+) B", text, int)
    return row


def main():
    groups = collections.defaultdict(list)
    for path in sorted(pathlib.Path(sys.argv[1]).glob("*.txt")):
        row = parse(path)
        groups[(row["kind"], row["run"], row["mode"])].append(row)
    out = csv.DictWriter(sys.stdout, FIELDS + ["wall_s", "reps"])
    out.writeheader()
    for key in sorted(groups, key=lambda k: (k[0], k[1], MODES[::-1].index(k[2]))):
        rows = groups[key]
        merged = dict(zip(("kind", "run", "mode"), key), reps=len(rows))
        for field in FIELDS[3:] + ["wall_s"]:
            values = [r[field] for r in rows if r.get(field, "") != ""]
            if values:
                merged[field] = statistics.median(values)
        out.writerow(merged)


if __name__ == "__main__":
    main()
