"""The constants of the sumcheck cost model of cost_model.md from the M8 runs, the
model's account of the measured provers, and the crossover N of its Table 4 with
the fitted constants (docs/m8.md).

The constants are attributed per node type, as in tabpfn.md and offline.md:
c_lookup is the time of the trees of the table lookups per lookup, c_range that of
the trees of the range-check limbs per limb, c_mm that of the matrix products per
term of matmul_sumcheck, c_mul that of the element-wise and vanishing products per
product, and c_commit that of the commitments and openings of the advice per
committed entry, which WHIR makes real. It reads results/m8/runs.csv and
results/m8/kinds.csv (scripts/m8/summarise.py) and needs qtab, so it runs from
../quantization_experiments:

    cd ../quantization_experiments
    PYTHONPATH=. .venv/bin/python ../zktfm/scripts/m8/fit.py

It writes results/m8/constants.csv and results/m8/crossover.csv.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd

from qtab import cost
from qtab.op_count import ArchDims
from qtab.qconfig import named_config

ROOT = Path(__file__).resolve().parents[2] / "results" / "m8"
CONFIG = named_config("zktfm-v2")
ARITH = "deferred-64"
LIMB_BITS = 20
CLASSES = {"cmc": 3, "PhishingWebsites": 2, "pendigits": 10, "phoneme": 2}
# The clean runs: queries at 16 threads, block chunks at 32, the whole phase cut by
# blocks at 64.
SETS = {
    "query": ("m8-queries16-23496702", "grid"),
    "block 3": ("m8-chunks32-23496703", "block3"),
    "phase A, cut by blocks": ("m8-offline-23489884", "full"),
}


def counts(kind: str, N: int, G: int, dataset: str) -> pd.Series:
    """The counts of qtab.cost for what a run proves, summed over the categories."""
    if kind == "query":
        b = cost.phase_b_builder(CONFIG, N, 1, G, CLASSES[dataset], arith=ARITH)
    elif kind == "block 3":
        b = cost._builder(CONFIG, ArchDims(), None, ARITH)
        b.block(N, G + 1, N, train=True)
    else:
        b = cost.phase_a_builder(CONFIG, N, G, arith=ARITH)
    frame = cost.summarize(b.records, cost.CostParams(limb_bits=LIMB_BITS))
    return frame.drop(columns=["category"]).sum()


def constants(kinds: pd.DataFrame) -> dict[str, float]:
    """The constants of one run in ns, by node type."""
    k = kinds.set_index("kind")
    s = lambda name: float(k.loc[name, "seconds"]) if name in k.index else 0.0  # noqa: E731
    total = kinds.sum(numeric_only=True)
    return {
        "c_lookup": 1e9 * s("lookup") / float(k.loc["lookup", "lookups"]),
        "c_range": 1e9 * s("range") / float(total["range_limbs"]),
        "c_mm": 1e9 * s("matmul") / float(total["matmul_sumcheck"]),
        "c_mul": 1e9 * (s("hadamard") + s("product")) / float(total["mults_elementwise"]),
        "c_commit": 1e9 * (s("commit") + s("open")) / float(total["committed_entries"]),
        "named_s": s("lookup") + s("range") + s("matmul") + s("hadamard") + s("product") + s("commit") + s("open"),
        "sheet_s": float(total["seconds"]),
    }


def main() -> None:
    pd.set_option("display.width", 250)
    runs = pd.read_csv(ROOT / "runs.csv")
    kinds = pd.read_csv(ROOT / "kinds.csv")
    rows = []
    for what, (job, part) in SETS.items():
        sel = runs[(runs.job == job) & (runs.part == part) & (runs.pcs == "whir")]
        for _, r in sel.iterrows():
            k = kinds[(kinds.job == job) & (kinds.label == r.label)]
            if k.empty:
                continue
            c = constants(k)
            q = counts(what, int(r.N), int(r.G), r.dataset)
            rows.append({"what": what, "dataset": r.dataset, "N": int(r.N), "F": int(r.F), "rep": int(r.rep), "prover_s": r.prover_s,
                         **c, "committed": float(k.committed_entries.sum()), "qtab_committed": float(q["committed"]),
                         **{f"qtab_{n}": float(q[n]) for n in ("matmul_sumcheck", "mults_elementwise", "lookups", "range_limbs")}})
    table = pd.DataFrame(rows)
    cats = pd.read_csv(ROOT / "categories.csv")
    shares = []
    for _, r in table.iterrows():
        job = SETS[r.what][0]
        label = runs[(runs.job == job) & (runs.part == SETS[r.what][1]) & (runs.pcs == "whir") & (runs.dataset == r.dataset)
                     & (runs.N == r.N) & (runs.rep == r.rep)].label.iloc[0]
        c = cats[(cats.job == job) & (cats.label == label)].set_index("category").seconds
        model = c[c.index.isin(cost.CATEGORIES)]
        shares.append(float(model[model.index.isin(cost.ATTENTION)].sum() / model.sum()))
    table["attention_share"] = shares
    table.to_csv(ROOT / "constants.csv", index=False)
    med = table.groupby(["what", "dataset", "N", "F"], sort=False).median(numeric_only=True).reset_index()
    print("== the constants by node type, ns, median of the repeats")
    print(med[["what", "dataset", "N", "c_lookup", "c_range", "c_mm", "c_mul", "c_commit", "prover_s", "attention_share"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # The model at the constants of the largest proof of each kind, against every run.
    print("\n== the model priced on the counts of qtab.cost, against the measured prover")
    out = []
    for what in SETS:
        sub = med[med.what == what]
        ref = sub.sort_values(["F", "N"]).iloc[-1]
        p = cost.CostParams(c_mul=ref.c_mul, c_mm=ref.c_mm, c_lookup=ref.c_lookup, c_range=ref.c_range, limb_bits=LIMB_BITS,
                            c_commit=ref.c_commit * ref.committed / ref.qtab_committed)
        for _, r in sub.iterrows():
            model = 1e-9 * (p.c_mm * r.qtab_matmul_sumcheck + p.c_mul * r.qtab_mults_elementwise + p.c_lookup * r.qtab_lookups
                            + p.c_range * r.qtab_range_limbs + p.c_commit * r.qtab_committed)
            out.append({"what": what, "dataset": r.dataset, "N": r.N, "prover_s": r.prover_s, "model_s": model, "share": model / r.prover_s})
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # The crossover of cost_model.md, Table 4, separated into its causes: Table 4
    # itself (big-field, the arithmetisation before the deferral, unit constants,
    # limbs of 12 bits), the deferred arithmetisation of zktfm-v2 at unit constants
    # (limbs of 12, then of 20 bits), and the fitted constants of the whole phase cut
    # by blocks at N = 1024 and F = 30 (phase A) and of the query at N = 1024 and
    # F = 30 (phase B), without and with the commitment.
    cross = []
    for phase, what in (("A", "phase A, cut by blocks"), ("B", "query")):
        ref = med[(med.what == what)].sort_values(["F", "N"]).iloc[-1]
        fitted = cost.CostParams(c_mul=ref.c_mul, c_mm=ref.c_mm, c_lookup=ref.c_lookup, c_range=ref.c_range, limb_bits=LIMB_BITS)
        variants = [
            ("cost_model.md Table 4", named_config("big-field"), "current", cost.CostParams(limb_bits=12)),
            ("deferred, unit, limbs of 12", CONFIG, ARITH, cost.CostParams(limb_bits=12)),
            ("deferred, unit, limbs of 20", CONFIG, ARITH, cost.CostParams(limb_bits=LIMB_BITS)),
            ("deferred, fitted", CONFIG, ARITH, fitted),
            ("deferred, fitted, commitment", CONFIG, ARITH,
             dataclasses.replace(fitted, c_commit=ref.c_commit * ref.committed / ref.qtab_committed)),
        ]
        for variant, config, arith, p in variants:
            for F in (10, 30):
                G = -(-F // 2)

                def of_n(n: int, phase=phase, G=G, p=p, config=config, arith=arith) -> pd.DataFrame:
                    if phase == "A":
                        recs = cost.phase_a_records(config, n, G, arith=arith)
                    else:
                        recs = cost.phase_b_records(config, n, 1, G, 2, arith=arith)
                    return cost.summarize(recs, p)

                n = cost.crossover(of_n, lo=1, hi=1 << 16)["cost_sumcheck"]
                share = cost.attention_share(of_n(1024), "cost_sumcheck")
                cross.append({"phase": phase, "F": F, "variant": variant, "crossover_N": n, "attention_share_1024": share})
    cross = pd.DataFrame(cross)
    cross.to_csv(ROOT / "crossover.csv", index=False)
    print("\n== crossover N of the attention, sumcheck model, by cause")
    print(cross.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
