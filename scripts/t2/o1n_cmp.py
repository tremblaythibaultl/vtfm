"""Compare two run exports tensor by tensor and their metadata, key by key: the check
that the exporter of today reproduces an export of T2.

    python scripts/t2/o1n_cmp.py <a.safetensors> <b.safetensors>
"""

import json
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    meta = head.pop("__metadata__", {})
    tensors = {}
    for k, v in head.items():
        a, b = v["data_offsets"]
        tensors[k] = np.frombuffer(data[a:b], dtype="<i8").reshape(v["shape"])
    return meta, tensors


def main(pa, pb):
    ma, ta = load(pa)
    mb, tb = load(pb)
    bad = 0
    for k in sorted(set(ma) | set(mb)):
        if ma.get(k) != mb.get(k):
            print(f"metadata {k} differs")
            bad += 1
    for k in sorted(set(ta) | set(tb)):
        if k not in ta or k not in tb:
            print(f"tensor {k} in one file only")
            bad += 1
        elif ta[k].shape != tb[k].shape or not np.array_equal(ta[k], tb[k]):
            print(f"tensor {k} differs")
            bad += 1
    print(f"{pa} vs {pb}: {len(ta)} tensors, {len(ma)} metadata keys, {bad} differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
