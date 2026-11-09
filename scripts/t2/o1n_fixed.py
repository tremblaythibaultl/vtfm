"""The fixed cost of a TACO query: from the components of o1n_gap.py, at PhishingWebsites
and K_tot = 2, 11, 41 and 44 (N = 128, 1024 and 4096 with one and four shards), the
least-squares line a + b * K_tot of the prover and of each component, under one binding.

    python scripts/t2/o1n_fixed.py <components.csv> <out.csv> [binding]
"""

import csv
import sys
from collections import defaultdict

K = {
    "taco-PhishingWebsites_s0_N128_r1_m4096": 2,
    "taco-PhishingWebsites_s0_N1024_r1_m4096": 11,
    "taco-PhishingWebsites_s0_N4096_r1_m4096": 41,
    "taco-PhishingWebsites_s0_N4096_r1_m1024": 44,
}


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def main(path, out, binding="cores"):
    vals = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["model"] in K and r["binding"] == binding and r["threads"] == "16":
            vals[r["component"]][K[r["model"]]] = float(r["median_s"])
    with open(out, "w") as f:
        f.write("component,at_K2,at_K11,at_K41,at_K44,intercept_s,slope_ms_per_key\n")
        for c in sorted(vals, key=lambda c: (c != "prover", c)):
            v = vals[c]
            if len(v) < 4:
                continue
            ks = sorted(v)
            a, b = fit(ks, [v[k] for k in ks])
            f.write(f"{c}," + ",".join(f"{v[k]:.4f}" for k in ks) + f",{a:.4f},{1000 * b:.3f}\n")
            print(f"{c:<40} " + " ".join(f"{v[k]:8.3f}" for k in ks) + f"   a {a:7.3f} s  b {1000 * b:7.2f} ms/key")


if __name__ == "__main__":
    main(*sys.argv[1:4])
