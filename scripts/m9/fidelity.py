"""M9: the agreement of zktfm-v2 under the fixed-point preprocessing with float, against
the same configuration under the float preprocessing (the M5 run zktfm_v2), and the
rows whose prediction the preprocessing changes.

Run from ../quantization_experiments:

    PYTHONPATH=. .venv/bin/python ../zktfm/scripts/m9/fidelity.py zktfm_v2_intprep [...]

Each argument is an experiment under results/ whose per-row logits are in
results/<name>/rows/ (run with --save-rows); its parts are read directly, so that an
unmerged run can be summarised.
"""

from __future__ import annotations

import csv
import glob
import sys
from collections import defaultdict

import numpy as np

from qtab.experiment import RESULTS_DIR

BASE = "zktfm_v2"
VARIANT = "zktfm-v2"


def rows_of(name: str) -> dict[tuple[str, str, str], dict]:
    files = glob.glob(str(RESULTS_DIR / name / "part-*.csv")) or [str(RESULTS_DIR / f"{name}.csv")]
    return {(r["dataset"], r["seed"], r["N"]): r for f in files for r in csv.DictReader(open(f))}


def logits(name: str, key: tuple[str, str, str]) -> np.ndarray:
    d, s, n = key
    return np.load(RESULTS_DIR / name / "rows" / f"{VARIANT}__{d}_s{s}_N{n}.npz")["logits"]


def main() -> None:
    base = rows_of(BASE)
    for name in sys.argv[1:]:
        ours = rows_of(name)
        by_n: dict[str, list] = defaultdict(lambda: [0, 0, 0, 0])  # rows, ours off float, base off float, prediction changed
        for key, r in sorted(ours.items()):
            m = int(r["M"])
            b = base[key]
            changed = int((logits(name, key).argmax(1) != logits(BASE, key).argmax(1)).sum())
            for k in (key[2], "all"):
                acc = by_n[k]
                acc[0] += m
                acc[1] += round(m * (1 - float(r["agreement"])))
                acc[2] += round(m * (1 - float(b["agreement"])))
                acc[3] += changed
        print(f"{name}: {len(ours)} runs")
        print("| N | Test rows | Agreement, fixed-point preprocessing | Agreement, float preprocessing | Predictions changed |")
        print("|---|---|---|---|---|")
        for k in sorted((k for k in by_n if k != "all"), key=int) + ["all"]:
            rows, a, b, c = by_n[k]
            print(f"| {k} | {rows:,} | {100 * (1 - a / rows):.3f}% ({a}) | {100 * (1 - b / rows):.3f}% ({b}) | {c} |")


if __name__ == "__main__":
    main()
