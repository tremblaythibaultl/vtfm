#!/bin/bash
# The MAP of scale/phase.sbatch which spreads the chunks of `--list` over <tasks>
# processes, the longest first, each to the process of least work so far (LPT). The
# work of a chunk is the weight of its kind in WEIGHTS, e.g. its prover time in seconds:
# `pre`, `column`, `post`, `block`, `rows` (the test rows) and `f` (the predictor's
# chunks). A process then proves its chunks in the order of the cut.
#     balance.sh <chunks.txt> <tasks>
set -euo pipefail
LIST=$1 TASKS=$2
WEIGHTS=${WEIGHTS:-pre=30 column=12 post=25 block=180 rows=20 f=20}
awk -v tasks="$TASKS" -v weights="$WEIGHTS" '
  BEGIN { n = split(weights, w, " "); for (k = 1; k <= n; k++) { split(w[k], kv, "="); wt[kv[1]] = kv[2] } }
  {
    kind = ($2 == "f") ? "f" : $3
    if (!(kind in wt)) { print "no weight for " kind > "/dev/stderr"; exit 1 }
    idx[NR] = $1; work[NR] = wt[kind]; m = NR
  }
  END {
    # Insertion sort of the chunks by decreasing work, ties in order.
    for (a = 1; a <= m; a++) ord[a] = a
    for (a = 2; a <= m; a++) { x = ord[a]; b = a - 1
      while (b >= 1 && work[ord[b]] < work[x]) { ord[b + 1] = ord[b]; b-- }
      ord[b + 1] = x }
    for (t = 0; t < tasks; t++) load[t] = 0
    for (a = 1; a <= m; a++) {
      c = ord[a]; best = 0
      for (t = 1; t < tasks; t++) if (load[t] < load[best]) best = t
      load[best] += work[c]; on[c] = best
    }
    for (t = 0; t < tasks; t++) { s = ""
      for (c = 1; c <= m; c++) if (on[c] == t) s = s (s == "" ? "" : ",") idx[c]
      printf "%s%s", (t ? " " : ""), (s == "" ? "-" : s) }
    printf "\n"
    max = 0; for (t = 0; t < tasks; t++) if (load[t] > max) max = load[t]
    printf "balance: %d chunks over %d tasks, the largest load %s\n", m, tasks, max > "/dev/stderr"
  }' "$LIST"
