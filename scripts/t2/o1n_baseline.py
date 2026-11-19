"""The float baseline of a run of TabPFN v2 at the split of a TACO record, for
`../quantization_experiments/scripts/export_zktfm.py`, which reads the model inputs of
a run from `results/float_baseline/<dataset>_s<seed>_N<N>.npz`.

No float baseline of PhishingWebsites at N = 4096 exists. The TACO record of the same
dataset, seed and N holds the model inputs of the same split (`model_x`, `model_y`,
`model_x_test`, `y_test`); at N = 128, 256, 512 and 1024 they equal those of the float
baseline bit for bit, which `--check` asserts. The exporter reads `model_x`, `model_y`,
`y_test` and the number of classes from `proba`; `proba` is written as NaN, since no
float TabPFN v2 ran on this split.

    python scripts/t2/o1n_baseline.py <quantization_experiments>/results <out dir> PhishingWebsites 0 4096 [--check]
"""

import sys
from pathlib import Path

import numpy as np


def main(results: Path, out: Path, dataset: str, seed: int, n: int, check: bool) -> None:
    if check:
        for m in (128, 256, 512, 1024):
            f = np.load(results / "float_baseline" / f"{dataset}_s{seed}_N{m}.npz")
            t = np.load(results / "taco_reference_cuda" / f"{dataset}_s{seed}_N{m}_r1_m4096.npz")
            x = f["model_x"][:, 0]
            assert np.array_equal(x[:m], t["model_x"], equal_nan=True), m
            assert np.array_equal(x[m:], t["model_x_test"], equal_nan=True), m
            assert np.array_equal(f["model_y"], t["model_y"]) and np.array_equal(f["y_test"], t["y_test"]), m
            print(f"N = {m}: the TACO record has the float baseline's split")
    refs = sorted((results / "taco_reference_cuda").glob(f"{dataset}_s{seed}_N{n}_r*_m*.npz"))
    t = np.load(refs[0])
    for p in refs[1:]:
        assert all(np.array_equal(np.load(p)[k], t[k], equal_nan=True) for k in ("model_x", "model_y", "model_x_test", "y_test")), p
    x = np.concatenate([t["model_x"], t["model_x_test"]])[:, None, :]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dataset}_s{seed}_N{n}.npz"
    np.savez_compressed(
        path,
        model_x=x.astype(np.float32),
        model_y=t["model_y"].astype(np.float32),
        y_test=t["y_test"].astype(np.int64),
        proba=np.full(t["proba"].shape, np.nan, dtype=np.float32),
        source=np.array(f"model inputs of {refs[0].name}, the {len(refs)} records equal"),
    )
    print(f"{path}: model_x {x.shape}, {len(refs)} records of the same split")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), Path(a[1]), a[2], int(a[3]), int(a[4]), "--check" in a)
