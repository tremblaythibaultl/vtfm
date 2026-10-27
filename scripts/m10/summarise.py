"""The measurements of M10a on the laptop as one CSV: one row per printout of
results/m10/raw/ (scripts/m10/laptop.sh), with the prover, the verifier, the proof,
the openings and the peak memory of GNU time. Usage, from the root of the crate:
python3 scripts/m10/summarise.py > results/m10/laptop.csv"""

import csv
import pathlib
import re
import sys

RAW = pathlib.Path("results/m10/raw")
FIELDS = ["kind", "run", "mode", "prover_s", "verifier_s", "proof_b", "openings_b",
          "per_query_prover_s", "per_query_proof_b", "setup_proof_s", "setup_proof_b",
          "views_prove_s", "views_verify_s", "views_b", "commit_s", "peak_gb"]


def num(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else ""


def main():
    out = csv.DictWriter(sys.stdout, FIELDS)
    out.writeheader()
    for path in sorted(RAW.glob("*.txt")):
        text = path.read_text()
        kind, rest = path.stem.split("_", 1)
        mode = next(m for m in ["whir-zk-hidden", "whir-zk", "whir-hidden", "whir"]
                    if rest.endswith(m))
        run = rest[: -len(mode) - 1] if kind != "setup" else ""
        row = {"kind": kind, "run": run, "mode": mode}
        rss = num(r"(\d+)\s+maximum resident set size", text, int)
        row["peak_gb"] = round(rss / 2**30, 2) if rss != "" else ""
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
        out.writerow(row)


if __name__ == "__main__":
    main()
