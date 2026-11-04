"""Summarise the runs of phase.sbatch: one row per job, from its output directory.

    python3 scripts/speed/phases.py speed/phase-*

The wall-clock time is that of the proving, setup included (`wall.txt`); the prover
is the sum over the 12 chunks of the binary's prover time, and the longest chunk's;
the verifier is that of `verify-offline` on the 12 files, or the sum of the in-process
verifications of a sequential run; the peak is the largest process's, and with 6
processes to a node, the sum of the 6 largest (an upper bound on a node's peak, the
processes overlapping in time).
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from summarise import row  # noqa: E402


def main():
    print("dir,wall_s,prover_sum_s,prover_max_s,verifier_s,proof_bytes,peak_max_gb,"
          "node_peak_bound_gb,sys_share")
    for d in map(Path, sys.argv[1:]):
        text = (d / "wall.txt").read_text() if (d / "wall.txt").exists() else ""
        wall = re.search(r"wall ([\d.]+) s", text)
        chunks = sorted(d.glob("chunk-*.time"))
        if chunks:
            rows = [row(d / f"{c.stem}.txt", c) for c in chunks]
            provers = [r.get("prover", 0.0) for r in rows]
        else:
            rows = [row(d / "phase.txt", d / "phase.time")]
            m = re.findall(r"prover ([\d.]+) s  verifier", (d / "phase.txt").read_text())
            provers = [float(x) for x in m]
        peaks = [r.get("peak_gb", 0.0) for r in rows]
        user = sum(r.get("user", 0.0) for r in rows)
        sys_ = sum(r.get("sys", 0.0) for r in rows)
        if (d / "verify.txt").exists():
            v = row(d / "verify.txt", d / "verify.time")
            verifier, size = v.get("verifier"), v.get("bytes")
        else:
            verifier, size = rows[0].get("verifier"), rows[0].get("bytes")
        bound = sum(sorted(peaks, reverse=True)[:6])
        print(f"{d.name},{wall[1] if wall else '-'},{sum(provers):.1f},{max(provers):.1f},"
              f"{verifier},{size},{max(peaks):.1f},{bound:.1f},{sys_ / max(user + sys_, 1e-9):.3f}")


if __name__ == "__main__":
    main()
