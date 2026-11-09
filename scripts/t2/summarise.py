"""The O1 table of t2.md from the outputs of o1.sbatch: per run, model and batch, the
median and the range of the prover, the verifier and the proof size over the repeats.

    python3 scripts/t2/summarise.py t2/t2-o1-<job>
"""

import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def parse(path):
    text = path.read_text()
    prover = float(re.search(r"prover ([0-9.]+) s, verifier", text).group(1))
    verifier = float(re.search(r"verifier ([0-9.]+) s\n", text).group(1))
    size = int(re.search(r"^proof: .* total (\d+) B", text, re.M).group(1))
    return prover, verifier, size


def main(out):
    rows = defaultdict(list)
    for p in sorted(Path(out).glob("*.txt")):
        m = re.match(r"(taco|v2)-(.+)-(model|raw)-b(\d+)-(\d+)\.txt", p.name)
        if not m:
            continue
        try:
            result = parse(p)
        except AttributeError:
            print(f"no result in {p.name}", file=sys.stderr)
            continue
        rows[m.groups()[:4]].append(result)
    print("model,run,inputs,batch,n,prover_median,prover_min,prover_max,verifier_median,proof_bytes")
    for (model, run, inputs, batch), xs in sorted(rows.items()):
        pr = [x[0] for x in xs]
        print(
            f"{model},{run},{inputs},{batch},{len(xs)},{statistics.median(pr):.3f},{min(pr):.3f},"
            f"{max(pr):.3f},{statistics.median(x[1] for x in xs):.3f},{xs[0][2]}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
