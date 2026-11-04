# zktfm: a plan for proving the integer inference of TabPFN v2

This note plans the Rust project which proves the correct inference of the
integer-only TabPFN v2 of `../quantization_experiments`. It fixes the statement, the
proof system, the arithmetisation of every operation and the layout of the code, and
it cuts the work in milestones with acceptance tests. It builds on the notes of
`../quantization_experiments/docs/`, which we cite by file name, and on their code,
which we cite by module. Section 0 gives the state of the work, the two repositories, the commands and the
rules an agent follows; every number which is not taken from a note or a result file
is an estimate and is marked as such.

## 0. Status, repositories and working rules

This section is for an agent which starts a milestone with nothing but this plan and
the two repositories. It says what is done, where everything is, how it is run and
which rules the work follows.

*Status.* Table 0 gives the state of each milestone on 2026-10-26. The semantics to
prove is v2 (Section 4). v1 stays supported by the model and the loader, and its
tests keep passing.

**Table 0: milestones.**

| Milestone | State | Commit | Note | Delivered |
|---|---|---|---|---|
| Simulation study | done | `../quantization_experiments`, no git | `report.md`, `summary.md` and the notes they cite | integer-only TabPFN v2 at 99.95% agreement, the two-phase split, the cost model |
| M0 | done | `d1b09d7` | `semantics.md` | the v1 semantics at 99.92% on 216 runs, the export format, the crate skeleton |
| M1 | done for v1 and v2 | `5e3ca48`, v2 in `d69f821` | `model.md` | `model::ops` and `model::forward`, bit-exact with the Python traces of both semantics on 7 runs |
| M2 | done | `bd414cd` | `sumcheck.md` | `poly` and `sumcheck`: layouts, masks, restriction, Thaler product, zero-check, fraction, sum and product trees, claim batching, 45 tests, benchmarks |
| v2 adoption | done | `d69f821` | `field_choice.md`, addendum of `semantics.md` | the deferred arithmetisation, v2 at 99.96% on 216 runs, exports in `exports/v2` |
| M3 | done | `2c31355` | `logup.md` | `logup`: tables with a closed-form index, tuple lookups, multiplicities, range tables and limbs, small and pair tables, three groupings, signed range checks, 14 tests, benchmarks |
| M4 | done | `411d926` | `gkr.md` | `pcs` (trait, trivial Merkle commitment) and `gkr`: graph, commit policy, claim manager, instance grouping by powers of two, prover, verifier, per-node cost CSV, a toy v2 block at 2¹² tokens |
| M5 | done | `fec78b5` | `tabpfn.md` | `tabpfn`: com_W with a digest which binds the metadata, com_KV, the v2 graph of a query, its advice from `model`, `commit-params` and `prove-online`, the six runs verified bit for bit, every advice class mutated |
| M6 | done on the M3 | `a2da655` | `offline.md` | `tabpfn` offline: com_X with its in-proof input clamps, the phase A graph from the shared relations, the cuts by block, by column and none, the statement digest of the boundaries, the cache pinned to com_KV, `prove-offline`, the full run at N = 1024 and F = 30 cut by blocks on the laptop; the cluster run is deferred to M8 |
| M7 | done | `59986b9` | `whir.md` | `pcs::whir` over `p3-whir`, the default: groups of tensors, real positions committed as aligned power-of-two boxes, stacks of at most 2²⁴ each batched to one claim and opened once, unique decoding with grinding, com_W in two views with a consistency proof, LogUp grinding, public inputs evaluated by the verifier |
| M8 | done, cluster runs on the M7 code | `b608741` | `m8.md` | the grids of a query and a chunk under WHIR and trivial on Rorqual, the whole one-time phase under the three cuts at every N, the settings and the thread count, the constants of the cost model and its crossover N, the decisions of Table 1c; the sites of a LogUp instance stacked into trees of 2²², the claims on committed leaves sent to the opening unbatched, proofs of a query divided by 2.1 to 2.4; several queries in one proof, `prove-online --batch k` |
| M9 | done | `fc37e09` | `m9.md` | the fixed-point preprocessing `qtab.intprep` at 99.964% on 216 runs (99.959% for the float preprocessing); `com_R` of the raw training rows and `com_S` of the statistics, a preprocessing proof that `com_X` and `com_S` are functions of `com_R` before the unchanged chunks of M6, labels proven class codes with every class present, N ≤ 4096 enforced; queries from the raw row, `prove-online --raw`, `prove-prep`, exports in `exports/v2p` |
| M10a | done, not zero-knowledge | `7095464` | `m10.md`, `final.md` | `pcs::hiding`, the hiding WHIR behind `--pcs whir-zk`, keyed by `$ZKTFM_ZK_KEY` and tagged per commitment; hidden weights behind `--hidden` and `--width-floor`: declared widths in the digest, the tables in a commitment the verifier remakes, the setup proof of every parameter's width, the bounds of Section 3.8 re-derived (`hidden::bounds`), the embedding's range check restored; the M5 to M9 tests under `ZKTFM_HIDDEN=1`; ensembles of permuted members bound to one com_W and one com_R; the final write-up |
| M11 | done | `0a5e0cd` | `m11.md` | zero-knowledge behind `--zk`: every message of the plain proof under a one-time pad committed with the advice, and one masked end phase proving the padded checks (Libra masks in its own sumchecks only); published commitments sized for `--zk-openings` Q openings (default 64), Q bound in their digests and tags, openings counted in a ledger next to the key; the views proof and every claim on com_W masked under hidden weights; the M5 to M10a tests under `ZKTFM_ZK=1`, the walk's and end's messages checked for uniformity and for linear independence of the witness |

*Repositories.* Two sibling directories. `../quantization_experiments` is the Python
simulation: the package `qtab` (reference forward pass, fake quantization, strict
int64 path, two-phase split, cost model), the experiment configurations in
`configs/`, the results in `results/` (one CSV per experiment, merged from
`results/<name>/part-*.csv`, the per-row logits in `results/<name>/rows/`), the
exports in `exports/` for v1 and `exports/v2/` for v2, the notes in `docs/` and the
SLURM scripts in `cluster/`. It is not a git repository. `zktfm` is the Rust crate of
Section 6, a git repository, with its notes in `docs/` and its cluster script in
`scripts/`. The Python environment is `.venv` in the simulation repository, run as
`PYTHONPATH=. .venv/bin/python`. The Rust side finds the exports through
`ZKTFM_EXPORT_DIR` and `ZKTFM_EXPORT_DIR_V2`, by default
`../quantization_experiments/exports` and its `v2` subdirectory.

**Table 0b: commands, from the root of the repository concerned.**

| Task | Command |
|---|---|
| Evaluate a configuration on the 216 runs | `PYTHONPATH=. .venv/bin/python scripts/run_experiment.py configs/<name>.yaml --device cpu --shard i/n --save-rows`, one process per shard, then `scripts/merge_parts.py <name>`; about 20 minutes per configuration in 4 shards of 2 threads on the M3, or `cluster/run_experiment.sbatch` on Rorqual |
| Export parameters and witnesses | `PYTHONPATH=. .venv/bin/python scripts/export_zktfm.py --config zktfm-v2 --out exports/v2 --small --full-trace --run cmc:0:128 ...`; with the raw rows and the statistics of M9, `--prep int --out exports/v2p` |
| Prove the preprocessing, then queries from the raw row | `cargo run --release -- prove-prep --run PhishingWebsites_s0_N1024` and `cargo run --release -- prove-online --run cmc_s0_N128 --raw`, on the exports of `ZKTFM_EXPORT_DIR_V2P`, by default `v2p` |
| Cost a configuration under an arithmetisation | `qtab.cost.phase_a_builder(config, N, G, widths=w, arith="deferred-64")`, as `scripts/field_choice.py` does |
| Rust unit tests and the small case, the inner loop | `cargo test`, about 2.5 minutes at M11, to be kept under 3 (see the test budget below) |
| The six evaluation runs, v1 and v2, and the large tests of every module | `cargo test --release -- --ignored`, about 25 minutes at M11, run once per milestone before the commit |
| The large tests of one module | `cargo test --release --test <module> -- --ignored` |
| Every exported run against its trace, with the widths | `cargo run --release -- check-model [--dir ../quantization_experiments/exports/v2] [--widths widths.csv]` |
| Sumcheck benchmarks | `cargo run --release -- bench [--sizes 20,23,26] [--only zerocheck,matmul] [--csv bench.csv]`; `sbatch scripts/bench_rorqual.sbatch` on a node |
| Lint | `cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings` |
| The hiding commitment and hidden weights | `--pcs whir-zk` on `commit-params` and both provers, with a key file in `$ZKTFM_ZK_KEY` (refused without it); `--hidden [--width-floor w]`; `ZKTFM_HIDDEN=1 [ZKTFM_WIDTH_FLOOR=24] cargo test ...` runs the M5 to M9 tests under hidden weights; `scripts/m10/laptop.sh`, and `scripts/m10/submit.sh` on Rorqual |
| Zero-knowledge | `--zk [--zk-openings Q]` on `commit-params` and both provers, implying `--pcs whir-zk`; `ZKTFM_ZK=1 cargo test --release --features test-hooks ...` runs the M5 to M10a tests masked; `scripts/m11/laptop.sh`; `cargo run --release --example fingerprint` with `RAYON_NUM_THREADS=1` hashes the default proofs |

*Reading list.* Before a milestone, read this plan, then the note of every milestone
before it (`semantics.md`, `model.md`, `sumcheck.md`, `logup.md`, `gkr.md`, `tabpfn.md`, `offline.md`, `whir.md`, `m8.md`, `m9.md`, `m10.md`, `m11.md`, `final.md`), then the quantization notes it
cites: `fixed_point.md` for the integer semantics, `two_phase.md` for the split and
the cache, `cost_model.md` for the counts and the two cost models, `field_choice.md`
for the deferred arithmetisation and the field. Each note ends with a paragraph on
what it leaves to the next milestone, which is binding.

*What M2 leaves to M3 and M4*, restated from `sumcheck.md` since it shapes their
interfaces. The grouping of an instance count by powers of two (96 as 64 plus 32)
is not implemented and falls to the graph prover. The batching of claims from
several consumers exists as the `batch` driver; the bookkeeping of which claims to
batch is the claim manager of M4. The zero-check samples its own challenge, so M4
must observe the commitments to the tensors of a relation before it calls the
driver. The fraction tree keeps its numerators in the extension field, and M3 may
keep the multiplicities in the base field for the first layer. There is no grinding
and no zero-knowledge mask.

*What M3 leaves to M4*, restated from `logup.md`. The lookup prover samples its
challenges α and β itself, after the shape of the instance, so M4 observes the
commitments to the looked-up columns and to the multiplicities before it calls it.
The claims on the looked-up columns enter the graph like any other claim, and a
looked-up column which is an expression, e.g. the exponential index
h = (d − ρ) / 2⁷, is a tensor of the graph whose claim reduces by linearity. The
multiplicities are committed advice; the value columns of the tables are committed
with the parameters, padded by repeating the last row, and the index column is never
committed. The recomposition of the limbs of a range check is a zero-check of the
caller. A narrow value or a narrow top limb is looked up in a table of its own width
(Section 3.2), and the scaled lookup is chosen only where another relation bounds the
value. On the M3 a site holds at most 2²³ lookups, since a tree of 2²⁶ leaves pages.

*What M5 leaves to M6*, restated from `tabpfn.md`. The cache of a query is taken
from the export: it is committed under com_KV, of axes (kv, block, column, key,
dim) with the target column of the last block at C − 1, but not proven, and M6
commits it under that layout. The verifier recomputes the digests of com_W and
com_KV from the metadata, so a cut proof of M6 must bind its boundary commitments
the same way. The commitment is still trivial, so a query's proof carries the
parameters it reads and the whole cache. The variance of the LayerNorm has no
calibrated width in the export, and the arithmetisation takes 36 bits and
s_max = 12. About a third of a query's prover is fixed cost (the table side, the
batching of the claims and the commitments), and the time per pair of phase A,
whose sites hold millions of lookups, is still to be measured.

*What M6 leaves to M7*, restated from `offline.md`. Under the trivial commitment
the proofs of the one-time phase are of 67 GB cut by blocks and about 91 GB cut by
columns at N = 1024 and F = 30, of which the sumcheck messages are 26 MB; WHIR must
open com_X and the boundaries as well as com_W and com_KV, prove their zero padding
or commit their real positions only, and every block chunk opens the whole cache.
A block chunk holds its whole witness until its proof is done, 28 GB of footprint at
N = 1024 and F = 30, and the completion of the witness (limbs and multiplicities)
adds 29% to the prover. Proofs have no serialised form, so there is no `verify`
subcommand, and the cluster script `scripts/prove_offline_rorqual.sbatch` has not
been run.

*What M7 leaves to M8*, restated from `whir.md`. WHIR makes the prover about four
times slower than the trivial commitment, three quarters of it in the commitment,
and the sumcheck messages are now 43 to 78% of a proof, so they are what to shrink
next. Each stack of at most 2²⁴ entries is one WHIR proof, about 84 per block chunk
at N = 1024 (estimate; M8 counts 41 to 55), and the soundness of a proof is the
union of its openings:
about 100 bits per Fiat-Shamir round, but of the order of 96 bits for a query and
88 bits for the whole one-time phase as an interactive union bound (`whir.md`).
Queries are not batched in one proof, the cache opening of 16 queries was measured
alone, proofs have no serialised form, the peak memory of a chunk is three times
that of the trivial commitment, and the block chunk at N = 1024 was not tried.

*What M8 leaves to M9*, restated from `m8.md`. A query's proof is 1.8 to 2.0 MB alone
and 0.9 to 1.05 MB per query in a batch of 8, and the one-time phase at N = 1024
and F = 30 is about 200 MB cut by blocks, 20 minutes on one process or about 2.5
minutes as 12 (estimate). The prover is half commitment, and a committed entry, 45 to
74 ns, is as dear as a lookup or dearer, so that M9 should commit as little new
advice as it can. On a node a query alone takes 3.4 to 6.7 s, and a batch of 8 takes 1.6 to 1.7 times less prover per query, at 7 to 15 GB (`m8.md`, Table 14). Processes side by side on a node, the security levels of 110 bits for WHIR and LogUp,
the merging of the zero-checks of one layout, and a serialised proof with a `verify`
subcommand are not done.

*What M9 leaves to M10a and M11*, restated from `m9.md`. A query starts from its raw row, at
about 1.5% of its proof and within the noise of its prover, and the one-time phase
starts from the raw training rows, at under a second and 0.6 MB more. L1 to L3 of
`sanity.md`, Table 5 (column selection, order, ordinal recoding) stay outside the
statement. N is at most 4096, below the 10,000 rows TabPFN v2 accepts: larger N needs
a coarser grid of the schema, a change of semantics, not wider checks. The schema
reveals each feature's standard deviation to within a factor of 2, and `com_S` is
bound but not hidden; under zero-knowledge the exponents are fixed per dataset and
`com_S` is masked like `com_KV`. The preprocessing proof pays its own range tables
of 2^19 and 2^20 rows, which merging it into the chunk of block 0 would avoid.

*What M11 leaves*, restated from `m11.md`. The proofs are honest-verifier
zero-knowledge under `--zk`, of the training set, the cache, the statistics and, under
hidden weights, the weights, at 3.4 to 3.7 MB a query and 6 to 38% more prover than
the hiding commitment of M10a, the end phase running on unpacked extension-field
tables (a packed version is the first optimisation). Three things are open: the
exponents of the schema of M9 are still fitted on the training rows and reveal each
feature's σ to within a factor of 2, which a per-dataset schema, a new v2p export and
a new fidelity run would fix; a published commitment serves Q proofs (Q − 1 for com_W
after its views proof), after which the one-time phase is remade, the ledger has no
lock between concurrent provers, and the composition of `p3-whir`'s simulator over Q
openings of one encoding is our argument, not `p3-whir`'s; and on a node the end
does not scale with threads, so that a masked query costs 2.6 to 2.7 times the hiding
one there (`m11.md`, Table 6, a Fir node, Rorqual being down for maintenance), against
1.07 to 1.38 on the laptop, and the hiding opening stalls at 16 threads on that node.

*What M10a leaves to M11*, restated from `m10.md`. The proofs are not zero-knowledge
under any flag: every claim, every sumcheck round, the multiplicities of a batch and,
under hidden weights, the values of the views proof are sent in the clear. The hiding
commitment is argued for one opening of an encoding only, while com_W and com_KV are
opened once per query and the parts of com_W once per chunk; M11 sizes the randomness
for Q openings (an upstream knob 0.9.0-rc.1 lacks), recommits com_W and com_KV per
proof with an equality argument (2 to 3 s and 0.1 to 1.5 s, estimate), or caps the
openings. The masking of option A touches `zerocheck`, `matmul`, `hadamard`,
`fraction`, `tree` and `batch` of `src/sumcheck/`, the LogUp instance and the claim
manager, at 5 to 15% of a query's prover and 0.2 to 0.3 MB of messages (estimate).
The measurements of `m10.md`, Table 1, at the scale of M8 were run after M11 on a Fir
node (`m11.md`, Table 6).

*Measured so far.* Table 0c gives the constants which exist, for the cost model of
Section 8 and for sizing the next milestones.

**Table 0c: measurements to date. M3 is the Apple M3 with 8 threads, node is one
Rorqual CPU node with 192 threads, or 32 cores of a Fir CPU node where said.**

| Quantity | M3 | Node | Source |
|---|---|---|---|
| Goldilocks multiply-add, scalar inner product of 2²⁰ | 1.8 ns | | `semantics.md` |
| Checked i64 multiply-add of the integer model, wall-clock | 0.09 ns | | `model.md`, Table 2 |
| Integer phase A at N = 1024 and C = 16, without trace | 16.5 s | | `model.md` |
| Zero-check, per term at 2²⁶ | 45 to 66 ns | 7.1 ns | `sumcheck.md`, Tables 1 and 4 |
| Restriction of a product operand, per entry at 2²⁶ | 0.61 ns | 0.27 ns | `sumcheck.md`, Tables 2 and 4 |
| Product sumcheck step, per term at 2²⁶ | 12 ns | 3.1 ns | `sumcheck.md`, Tables 3 and 4 |
| Verifier of one driver | 0.1 ms | | `sumcheck.md` |
| v2 lookups, phase A at N = 1024 and F = 30 | 1.26 · 10⁹, of which 1.12 · 10⁹ exponential and 1.4 · 10⁸ GELU | | `qtab.cost`, `deferred-64` on `zktfm-v2` |
| v2 range-check limbs of 12 bits, phase A / phase B at N = 1024 | 6.1 · 10⁹ / 5.9 · 10⁶ | | `qtab.cost`, `deferred-64` on `zktfm-v2` |
| v2 range-check limbs of 20 bits, phase A at N = 1024 | 4.16 · 10⁹ | | `qtab.cost` with `limb_bits = 20`, `logup.md` |
| LogUp, per lookup, sites of 2²² to 2²³ | 30 to 47 ns, 33 to 37 ns repeated in one process | | `logup.md`, Tables 1 and 3 |
| LogUp, per table row | 31 to 39 ns | | `logup.md`, Table 2 |
| Toy v2 block of 2¹² tokens, prover / verifier | 0.53 to 0.57 s / 0.13 to 0.15 s | | `gkr.md`, Table 1 |
| LogUp inside the toy, per lookup with the table side | 92 ns | | `gkr.md`, Table 2 |
| com_W, 131 tensors of 1.42 · 10⁷ entries, trivial commitment | 0.19 s | | `tabpfn.md` |
| Query at N = 1024 and F = 30, prover / verifier, trivial commitment | 2.79 to 2.99 s / 1.25 to 1.26 s, proof of 354 MB, peak 2.5 to 2.9 GB | | `tabpfn.md` |
| Query, marginal cost of one attention pair | 0.80 µs | | `tabpfn.md` |
| c_lookup, c_range per limb, c_mm, c_mul, by node type in the largest query | 106, 185, 1.96 and 50 ns | | `tabpfn.md` |
| One-time phase at N = 1024 and F = 30, cut by blocks, trivial commitment | 21 min wall-clock, 4,853 s user; prover 824 s, witness completion 237 s, advice 71 s, verifier 129 s; proofs of 67 GB; footprint 29 GB | | `offline.md` |
| One-time phase, marginal cost of one attention pair | 0.37 to 0.42 µs in a column chunk, 0.64 to 0.69 µs in a block chunk; 4.3 µs single-core with everything included | | `offline.md` |
| c_lookup, c_range per limb, c_mm, c_mul, by node type in the one-time phase | 57, 47, 0.54 and 25 ns | | `offline.md` |
| Query at N = 128 / N = 1024 under WHIR, prover (commitment share) / verifier / proof | 6.7 s (79%) / 0.55 s / 3.9 MB; 12.1 s (77%) / 0.63 s / 4.7 MB; one run each, timings noisy to 2× | | `whir.md` |
| Block chunk at N = 128 under WHIR, prover / verifier / proof / peak | 11.0 s (76%) / 0.29 s / 2.7 MB / 3.4 GB | | `whir.md` |
| Cache opening of 1 and of 16 queries under WHIR | 0.19 and 0.18 s, 219 KB, at N = 128; 2.7 and 3.4 s, 327 KB, at N = 1024 | | `whir.md` |
| com_W under WHIR, both views / their consistency proof, made once | 2.7 s / 5.0 s to prove, 0.09 s to verify, 3.4 MB | | `whir.md` |
| Multiplicities, per lookup | 5 to 16 ns | | `logup.md`, Table 1 |
| Query at N = 128 / N = 1024 and F = 30 under WHIR, M7 code, prover (commitment share) / verifier / proof | | 4.7 to 6.4 s (37 to 47%) / 1.0 to 1.2 s / 3.9 to 4.5 MB; 8.2 to 9.3 s (44 to 46%) / 1.2 s / 4.7 MB, at 16 threads | `m8.md`, Table 1 |
| Block chunk at N = 1024 and F = 30 under WHIR, M7 code, prover / verifier / proof / peak | | 77 to 80 s / 1.08 s / 18.9 MB / 58 GB, at 32 threads; 755 to 786 ns per pair | `m8.md`, Table 3 |
| One-time phase at N = 1024 and F = 30, cut by blocks / columns / none, summed prover / proof / peak | | 1,039 s / 202 MB / 60 GB; 1,560 s / 536 MB / 26 GB per task; 1,689 s / 186 MB / 544 GB | `m8.md`, Table 4 |
| Best thread count per process | | 16 for a query, 16 to 32 for a chunk; 64 is slower and varies by 2× | `m8.md`, Table 7 |
| c_lookup, c_range per limb, c_mm, c_mul, c_commit per committed entry, phase A at N = 1024 and F = 30 under WHIR | | 34.5, 47, 0.15, 12.4 and 74 ns at 64 threads; a query's are 8 to 40 times higher | `m8.md`, Table 8 |
| Crossover N, phase A / phase B, F = 10 and 30: before the deferral at unit constants; deferred at unit constants; deferred at the fitted constants with the commitment | | 146 and 134 / 523 and 248; 320 and 298 / 967 and 433; 318 and 299 / 752 and 390 | `m8.md`, Table 9 |
| Query after the M8 code items, alone / per query in a batch of 8, prover / verifier / proof | one run each: 5.9 to 10.9 s / 0.21 to 0.25 s / 1.8 to 2.0 MB; 2.9 s / 0.22 s / 0.93 MB at N = 128 | 3.4 to 6.7 s / 0.37 to 0.46 s / 1.8 to 2.0 MB; 2.0 to 4.2 s / 0.29 to 0.36 s / 0.93 to 1.05 MB, at 16 threads | `m8.md`, Tables 10, 11 and 14 |
| Block chunk at N = 1024 and F = 30 after the M8 code items | | 80 to 82 s / 0.82 s / 17.95 MB / 58 GB, at 32 threads | `m8.md`, Table 14 |
| Query from the raw row against from the model inputs, WHIR | proof +20 to 29 KB (1.1 to 1.7%), one more opening, 208 to 416 more committed entries, prover within single-run noise | | `m9.md`, Table 4 |
| Preprocessing proof, WHIR, prover / verifier / proof / peak | 0.58 to 0.66 s / 19 to 25 ms / 445 to 597 KB / 0.5 to 0.7 GB, N = 128 to 1024 | | `m9.md`, Table 5 |
| Query at N = 128 / N = 1024 and F = 30, WHIR / hiding WHIR / masked, prover / proof | | Fir, 32 threads: 3.2 / 3.3 / 9.0 s and 1.81 / 3.27 / 3.38 MB; 5.4 / 5.9 / 15.6 s and 1.97 / 3.54 / 3.74 MB | `m11.md`, Table 6 |
| Block chunk at N = 1024 and F = 30, WHIR / hiding WHIR / masked, prover / proof / peak | | Fir, 32 threads: 82 / 75 / 133 s, 17.9 / 44.7 / 67.3 MB, 58 / 52 / 70 GB | `m11.md`, Table 6 |
| Hiding WHIR query at N = 1024 by thread count, 4 / 8 / 16 / 32 | | Fir: 9.7 to 10.6 / 7.6 to 8.2 / 14.5 to 17.9 / 6.8 to 7.0 s, the plain one 6.0 s at 16 | `m11.md`, *Sixteen threads* |

*Working rules.* Several agents work in the same checkout, one per module. Before
editing, run `git status` and leave alone every file modified by someone else; do
not touch `Cargo.toml`, `Cargo.lock` or another module to make a test pass. A
milestone is its code, its tests, its note in `docs/` in the format of the existing
notes and the README lines for its commands; M0, M1 and M2 were each one commit
after their note. Run only the tests you own while others work, and the whole suite
before the note. The Rust model never computes in floating point; the tables and the
parameters are inputs. The acceptance oracle of anything which touches the model is
the exported trace, v2 in `exports/v2` and v1 in `exports`, and both must keep
passing. Every number in a note is measured or marked as an estimate; the per-pair
counts of Section 3.8 and the widths of `semantics.md` are what the measurements
are compared to.

*Test and measurement budget.* The cycle of a milestone is bounded by its tests and
its measurements, which took hours per milestone up to M6, so the tests are tiered
and the large runs are deferred to the milestone which needs them.

1. `cargo test` is the inner loop and stays under 3 minutes in debug. A test which
   takes more than about 20 seconds there is `#[ignore]`d. Every soundness test, i.e.
   a mutation or a forgery, runs on the smallest case which exercises its relation:
   the toy of M4, `small_segment_N40` or a synthetic graph, never a full run. A test
   over the chunks of the one-time phase proves one cut in full and samples a few
   chunks of the others; the full runs of every cut are an ignored test of M8.
2. An implementer runs the ignored tests of its own module, once its code is final,
   and not after each fix. The whole ignored set runs once per milestone, before the
   commit, by whoever commits. The fix of a review finding re-runs the plain suite
   and the tests the finding names.
3. Until WHIR is in (M7), the prover times, the memories and the proof sizes are those
   of the trivial commitment and decide nothing. A milestone therefore measures one
   run per setting, on the small case and at N = 128, plus one point at N = 1024
   when it takes under 5 minutes, enough to check the counts against `qtab.cost` and
   to see that the code scales. There is no grid over N and F, no repeated run, no
   full one-time phase at N = 1024 and no cluster run. The scale measurements, i.e.
   the grids over N and F with three runs each, the full one-time phase at N = 1024
   and F = 30, the cluster node and the fit of the constants of Section 8, are made
   once, at M8, on the final commitment.
4. A reviewer runs the plain suite and targeted tests of under 10 minutes, and
   confirms a forgery on the small case.
5. No run of more than about 10 minutes is started unless the milestone text asks
   for it by name. If an acceptance criterion seems to need one, the agent reports
   that and stops.

## 1. What we start from

The simulation study settled four things which the proof system inherits.

*The integer semantics.* The forward pass is a function from integers to integers
(`fixed_point.md`). Linear layers are integer matrix products followed by a rescale,
i.e. a floor division by a public power of two. Attention is scores, max-subtract,
exponential by table, integer division and weighted sum. GELU is a table, LayerNorm
is an integer mean, an integer variance and a reciprocal square root supplied as a
witness and checked by two inequalities. The reference configuration `big-field`
(16-bit weights, 12 fractional bits, tables of at most 4096 entries) agrees with
float on 99.95% of the test rows over 216 runs, and every integer of the inference
fits in 43 bits except the reciprocal square root check, which needs 63
(`cost_model.md`, Table 5).

*The two-phase split.* The training rows never see the test rows (`two_phase.md`).
The one-time phase runs the N training rows and outputs a cache of head-0 keys and
values, 2 · 32 · N · (11 · C + 1) integers of 20 bits, i.e. 1.16 · 10⁷ values (29 MB)
at N = 1024 and 30 features. The per-query phase computes one test row from the
cache alone and is bit-exact with the one-shot inference. The float preprocessing is
outside the integer inference and uses statistics of the training rows only.

*The counts.* At N = 1024 and F = 30, the one-time phase has 1.1 · 10¹¹ weight
multiplications, 1.1 · 10⁹ attention pairs and 4.6 · 10⁸ linear outputs. A query has
1.1 · 10⁶ attention pairs and 1000 times less of everything (`cost_model.md`,
Table 2). Under a sumcheck cost model the matrix products become cheap and the
softmax is 65% of the one-time cost. As such, the design below spends its effort on
the attention pairs.

*The deferral study.* The range checks of the rescales and clamps are 64% of the
one-time phase under the sumcheck cost model at N = 1024 and F = 30, and 88% of
them sit on the attention pairs (`field_choice.md`). Deferring every rescale which
a lookup or a LayerNorm can absorb divides the one-time phase by 2.3 and a query by
1.6, keeps every integer below 63 bits, and agrees with float on 99.96% of the test
rows over the 216 runs, as `big-field` does. A 254-bit field,
which would defer the remaining rescales, saves a further 2% and loses as soon as
its multiplication costs 3 to 7% more than a 64-bit one. Section 3.8 states the
design, Section 4 the resulting semantics, v2, and Section 3.9 the decisions which
are left to measurement.

*The code.* `qtab/reference.py` is the forward pass written against an `ops` object
with one method per primitive and a site name per call. `qtab/quant.py` and
`qtab/strict.py` are two bit-identical integer implementations of these primitives,
and both can record a trace, i.e. the integer output of every operation keyed by
site. `qtab/twophase.py` is the split, `qtab/cost.py` the arithmetisation counts.
The trace is the witness the user refers to, and it is the oracle against which the
Rust model is tested.

## 2. Statement

We prove two relations and set up one commitment, as follows.

*Setup, once per checkpoint.* The public parameters are the integer weights of every
linear layer, their biases, the column embeddings, the lookup tables, the per-layer
shifts and the clamp widths. All of them are deterministic functions of the
checkpoint and of the configuration, and all are integers. We commit to them once,
with a multilinear polynomial commitment, and we call the commitment com_W. A
verifier which trusts the checkpoint only needs com_W, as a digest which binds the
commitments of the tensors together with the metadata the graphs are built from:
the shifts, the calibrated clamp widths, the formats and the table sizes, and under
WHIR the parameters of the commitment. Under WHIR com_W has two views, the whole
parameter set as one stack, which a query opens once, and one part per block plus
the embedding, the head and the tables, which a chunk of the one-time phase opens;
the digest binds both, and nothing in the queries or the chunks relates them, so a
digest with whole(W₁) and parts(W₂) would prove PhaseB(W₁, PhaseA(W₂, X), x)
(`whir.md`). A verifier therefore accepts a com_W digest only when it recomputes it
from the checkpoint, or with the consistency proof made once at setup, which opens
both views at a random point per tensor drawn from the digest and compares, 16
WHIR openings checked in 0.09 s (`whir.md`); a published com_W digest comes with
that proof. The metadata do
not appear in the commitments of the tensors, and a verifier which checked the
tensors alone could be handed a parameter file with another shift, i.e. another
statement (`tabpfn.md`). The verifier recomputes the digest from the metadata and
the commitments it is given and rejects on a mismatch; com_KV likewise has a digest
which binds N and C.

*Hidden weights, an option of M10a and M11.* Everything above takes the weights as public: a
verifier may recompute com_W from the checkpoint, and the openings of com_W reveal
evaluations of the weights. M10a and M11 add the variant in which the weights are
the prover's secret and the verifier sees com_W only, M10a its soundness and M11 its
hiding. The statement becomes: there are
integer parameters W, each tensor within the width its metadata declares, committed
under com_W, such that KV = PhaseA(W, X) and logits = PhaseB(W, KV, x). The
architecture, the shapes, the shifts, the clamp widths, the formats and the tables
stay public and bound by the digest, as now. Four parts of the design assume public
weights, and the variant replaces each:

1. *The digest.* A hiding com_W is randomised and cannot be recomputed from the
   checkpoint, so the verifier accepts a published digest with its setup proofs only.
   The lookup tables are public functions of the metadata: they move to a commitment
   of their own, non-hiding, which the verifier recomputes, so that the hidden part
   holds the parameters alone;
2. *The width of the parameters.* The bounds of Section 3.8, item 3, which keep the
   unclamped sites below the field, use the widths of the committed terms, which a
   verifier of public weights can read off the checkpoint. With hidden weights, a
   prover could commit field elements of any size, and the proof would then show the
   computation modulo p, which no integer model computes. The setup therefore proves
   a range check of every parameter to its declared width, once, at most 1.42 · 10⁷
   entries, the size of com_W (about a second at the constants of M8, estimate), and
   M10a re-derives the bounds of Section 3.8 from the declared widths rather than from
   the weights of the checkpoint. At M10a (`m10.md`) a linear layer whose bound then
   reaches 2⁶³ is refused, the declared widths being the prover's to lower, and the
   embedding addition, whose bound is below the field but above its public 20 bits,
   gets its range check back once the embeddings are declared wider than 20 bits;
3. *The views proof.* It opens both views of com_W at 16 points in the clear, which
   reveals evaluations of the weights. M10a keeps it, sound under a hiding com_W, and
   it carries the declared widths from the whole to the parts the chunks open. At
   M11 (`m11.md`) it is replaced, under `--zk`, by a zero-knowledge proof
   that the two views agree, e.g. one masked opening of their difference at a random
   point per tensor, or the two views are given up for one, at the cost of a chunk
   opening the whole of com_W (Table 1c);
4. *The openings and the messages.* Every claim on a parameter, in a query or in a
   chunk, is an evaluation of the weights sent in the clear. The hiding WHIR and the
   masking of the sumchecks and claims which hide X and KV at M11 must cover com_W
   and its claims too,
   in both statements, and the multiplicities of the lookups, which reveal how often
   each table row is hit. Under `--zk` at M11 every one of these is sent under a pad.

What the variant does not hide: the architecture and the metadata, the logits of
every proven query, from which a model can be learned by enough queries, and the cost
of a proof, which depends on N and the shapes only.

*Offline phase, once per training set.* The public input is a commitment com_X to
the model inputs of the N training rows, i.e. the features of shape (N, G, 4) and the
targets of shape (N, 2) on the 12-bit grid, together with N and G. The prover outputs
a commitment com_KV to the cache and a proof that the cache is the image of the
committed inputs under the committed parameters, i.e. KV = PhaseA(W, X). The digest
of com_X binds N and G, and since the verifier sees the inputs through their
commitment only, their clamps are range-checked in the proof. The proof pins every
entry of com_KV, including the columns of the last block other than the target's,
which are zero, and the verifier returns the digest of com_KV, which the verifier of
a query then trusts.

*Online phase, once per query.* The public inputs are com_W, com_KV, the model inputs
of one test row and the 10 logits. The verifier rejects a model input outside the
clamps of the input sites, which it can check itself since the inputs are public.
The proof shows logits = PhaseB(W, KV, x), with PhaseB the v2 function without the
clamps listed in Section 3.8, item 3. The
predicted class is the argmax of the logits, which the verifier computes itself. The
class probabilities, which need an output softmax, are not part of the statement in
the first version.

Two things were deliberately left outside the statement at first. The float
preprocessing stayed outside until M9, as in the simulation. Since M9 it is in, in
fixed point (`m9.md`): a query's public input is its raw row on the public grid of
the schema, the one-time phase commits to the raw training rows as `com_R`, and a
preprocessing proof shows that the model inputs `com_X` and the statistics `com_S`
are functions of `com_R`; a query derives its model inputs from its raw row and
`com_S`. The selection, order and ordinal recoding of the columns which the library
does first (L1 to L3 of `sanity.md`, Table 5) stay outside, and N is at most 4096.
Zero-knowledge is not a
goal of the first version: the proof is a proof of correct computation, and nothing
in it hides the training set or the weights. The choice of commitment keeps the door open, see
Section 3.5.

## 3. Design decisions

### 3.1 Field

The witness lives in Goldilocks, p = 2⁶⁴ − 2³² + 1, and the challenges in its
quadratic extension F_p[X]/(X² − 7). An integer z is embedded as z mod p, and a
signed value of b bits is range-checked as z + 2^(b−1) in [0, 2^b). Every relation of
Section 5 is checked modulo p, and it holds over the integers provided its terms are
small enough not to wrap. Range checks on the advice guarantee this: the widest
honest term is the reciprocal square root check at 62 bits, and we show in Section 5
how to keep every checked difference below 2⁴⁶.

The extension is not optional. A sumcheck over a 64-bit field with 10¹⁰ terms loses
about 2⁻⁴⁰ of soundness per proof, which is too little. With challenges in the
quadratic extension the error is of the order of 2⁻¹²⁰, and the witness, the tables
and most of the prover's arithmetic stay in the base field.

*Security budget (M7).* The target is 100 bits per Fiat-Shamir round. A sumcheck
round over the 128-bit extension errs with probability degree / |F|, about 2⁻¹²⁵.
A WHIR round reaches 100 bits under unique decoding, which is provable, with
rate 1/2, folding by 2⁴ and 16 bits of grinding on the queries. The weakest round
was the α of LogUp, whose error is about 2(N + M) / |F| for an instance of N
lookups into M rows, i.e. 2⁻⁹⁸·⁵ for a block chunk at N = 1024 and F = 30 and 2⁻⁹⁵
for the single sweep; the prover therefore grinds before α and β by
max(0, 1 + ⌈log₂(N + M)⌉ + 100 − 127) bits, which the verifier derives from the
instance shape and binds in the transcript, so that no instance of at most 2²⁶ leaves grinds. A proof is a union
of many such rounds and of many WHIR openings, and its interactive union bound is
lower, of the order of 96 bits for a query and 88 bits for the one-time phase at
N = 1024 (`whir.md`). M8 computes the union from the graphs
(`tests/tabpfn.rs::security_budget`): 96.0 bits for a query, 95.2 for a batch of 4,
91.9 to 92.3 for a block chunk and 88.5 for the phase cut by blocks at N = 1024 and
F = 30, of which 567 WHIR stacks. It recommends 100 bits per round, 100 bits for any
one query, batch or chunk and 96 bits for the whole phase, which 110 bits per WHIR
term and per LogUp instance meet (103.7, 103.0, 99.8 to 100.2 and 96.4 bits) for 10%
more bytes per opening and 10 more bits of grinding per instance (`m8.md`, Tables 12
and 13); the defaults are still 100 bits.

The code is generic over the field, through the `Field` and `ExtensionField` traits
of Plonky3. The integer-to-field embedding and the range-check widths are
parameters. A 31-bit field would need a decomposition of every product in limbs
(`cost_model.md`, C4), which the first version does not implement; the traits are
chosen so that it could be added as a separate witness layout, not as a rewrite.
A 254-bit field, which would allow to defer every rescale to the next LayerNorm,
was costed and rejected in Section 3.8.

### 3.2 Shape of the proof system

We do not compile the model to a gate-level circuit. The matrix products are proven
with Thaler's sumcheck, which costs the size of the inputs and output instead of the
number of multiplications, and this is the factor 40 which the sumcheck cost model
credits to the linear layers. A gate-level GKR with wiring predicates would lose it.

More precisely, the prover works on a directed acyclic graph of tensor operations.
Every node is a tensor, seen as a multilinear polynomial over the bits of its
coordinates, and every edge is one of a small set of operations: a matrix product,
an element-wise sum or product, a product by a public tensor, a rescale with advice,
a lookup, a sum tree, a product tree. The proof walks the graph backwards, from a
claim on the outputs to claims on the inputs. Each operation reduces a claim on its
output, i.e. an evaluation at a random point, to claims on its inputs, with one
sumcheck. When a tensor has several consumers, their claims are batched by a random
linear combination before the reduction continues. The claims which reach the leaves
are opened against the commitments: com_W, com_KV, com_X and the commitments to the
advice of this proof. This is the structure of zkLLM and zkGPT (`zkllm.md`,
`zkgpt_report.md`), and it is what we mean by GKR in what follows.

Lookups use the logarithmic-derivative identity proven by GKR, i.e. LogUp-GKR. For a
column s of n looked-up values and a table t of m entries with multiplicities μ, the
prover shows Σ_i 1/(α − s_i) = Σ_j μ_j/(α − t_j) at a random α. Each side is a
fraction computed by a binary tree of (numerator, denominator) pairs, and the tree is
a layered circuit of depth log n whose output claim reduces, one sumcheck of degree
three per layer, to claims on s, t and μ. The claim on s then enters the graph like
any other claim, so a looked-up tensor need not be committed. Pairs (input, output)
are looked up as s_i = in_i + β · out_i against t_j = j + β · T[j] for a second
challenge β. Range checks are lookups into the table [0, 2²⁰). A value of 20 bits is
looked up directly, and a wider value is split in limbs of 20 bits, each limb being
advice. A value v of b < 20 bits, and the top limb of a wider value, is looked up in
the table [0, 2^b) of its own width, whose table side costs 2^b per proof
(`Narrow::OwnTable` of `logup`, the default). Looking up v · 2^(20−b) in [0, 2²⁰)
instead is sound only when another relation shows v to be an integer of magnitude
below p / 2²⁰, which suffices for every b: on its own, the lookup proves that v · 2^(20−b) mod p lies in
[0, 2²⁰), which v = 2^(−(20−b)) mod p satisfies (`logup.md`). This scaled lookup
(`Narrow::Scaled`) is used for the 7-bit remainder of the v2 exponential, where the
bound holds, and nowhere else by default. The table-side cost of LogUp-GKR is linear in the size
of the table and is paid once per proof, so tables of 2²⁰ entries are affordable
against 10⁷ lookups, and most of our range checks need a single lookup.

### 3.3 What is committed

The verifier holds commitments to the parameters, the inputs and the cache. Inside a
proof, the prover commits to the advice, i.e. the tensors which no arithmetic
operation produces: the quotients and remainders of the rescales, the maxima of the
softmax rows, the quotients and remainders of the softmax divisions, the LayerNorm
statistics and reciprocal square roots, the lookup multiplicities and the limbs. We
commit to the quotient of every rescale rather than derive it, because the quotient
is the activation which feeds the next layer and the next layer needs a claim on it.
As such, the committed data of a proof is of the order of the number of rescaled
values, which is also the number of range checks of `cost_model.md`.

This sets the memory of the one-time phase. At N = 1024 and F = 30, the attention
pairs of one (block, column) instance number 6 · N² = 6.3 · 10⁶, and each pair has
about five committed values (the rescale remainder of its score, the score, the
exponential, the probability and the division remainder). This is of 250 MB in the
base field per instance, and of about 1 GB with the extension-field working tables
of the sumchecks. Under v2 (Section 3.8) a pair has two committed values, the
exponential and a 7-bit remainder, and the instance is of about 100 MB (estimate);
M6 measured 4.5 · 10⁷ committed entries per (block, column) chunk at this size, a
proof of 369 MB under the trivial commitment and 4 to 6 GB per process, since the
prover holds the whole witness and its extension-field tables. We therefore cut the
one-time phase into chunks by default, see
Section 3.6.

### 3.4 Shapes and padding

A multilinear polynomial has a power-of-two number of entries per axis. The model
has E = 192, X = 768, H = 6 and C = G + 1 columns, none of which is a power of two
in general, and N is one in our runs but need not be. We pad: E to 256, X to 1024, C
to the next power of two, N likewise. The padded weight rows and columns are zero,
so a padded lane of a linear output is zero. LayerNorm centres its inputs, which
would make a padded lane equal to minus the mean; the centred tensor is therefore
multiplied by a public mask over the E axis. Padded keys of an attention map take
no probability mass: under v1 e_i is multiplied by a public mask over the key axis,
and under v2 the committed e_i is zero off its real positions, which the opening
checks (below), so that no mask product is needed. Padded rows and columns are
treated the same way.

The padding must also be pinned in the proof. The relations of Section 5 read the
padded positions (the sum of a LayerNorm over its lanes, the contraction of a
product, the recomposition of limbs) and the lookups do not, so a prover could put
values there which no lookup sees: e.g. q + 1 and r − 2^s on a padded lane of the
queries satisfy the rescale relation, and the same change on the keys moves the
real scores through the contraction over lanes (`gkr.md`). Every tensor which no
relation defines, i.e. the inputs, the parameters, the advice, the limbs and the
multiplicities, is therefore zero off its real positions, and the opening checks it:
the trivial commitment rejects a nonzero padded value, and the WHIR adapter of M7
commits the real positions only, as aligned power-of-two boxes from which the
verifier recombines a claim on the zero-padded tensor in closed form, so that the
padding is zero by construction (Section 3.5). A derived tensor which is
cut and committed is pinned by its definition and is exempt. A derived value which
is range-checked must be zero on the padding as well, since its recomposition holds
at every position; a term broadcast over an axis therefore carries the mask of that
axis, e.g. S − 1 − ρ over the lanes, and the bias of a linear layer is
mask_tokens ⊗ B.

Padding E to 256 is padding H to 8 heads of 32, since a head is a slice of 32 lanes
of E. The attention is nonetheless proven for 6 heads only: the heads are the
instance index of the batched attention sumchecks, and the instances of one block
and one column are the 6 heads, not 8. More generally the instances of a batched
matrix product are grouped by powers of two (96 instances as 64 plus 32), so that
the dominant term, the N² pairs of the item attention, carries no padding waste. The
linear layers and the LayerNorms pay a factor 1.33 on the E and X axes, which the
sumcheck cost model makes cheap. We accept this in the first version and list the
exact split of E = 128 + 64 as an optimisation.

### 3.5 Polynomial commitment

The leaves of the graph are opened with a multilinear polynomial commitment. We use
two implementations behind one trait. The first is a trivial commitment: a Merkle
root over the values, opened by sending the values, i.e. a proof of the size of the
witness. It is sound, it costs the prover one hash per value and it is what the
milestones M4 to M6 use to measure the sumcheck and lookup costs alone. com_W holds
the weights, the biases, the column embeddings and the value columns of the
exponential table (with its select column) and of the GELU table; the 15 rows of
the powers-of-two table and the small table [0, E) are public constants which the
verifier evaluates. The public inputs of a query, i.e. the test row, the one-hot of
its target and the selection of the column embeddings, and the column inputs of a
chunk, are values held by the verifier, bound to the transcript before any
challenge and evaluated by the verifier itself, under both commitments. The second
is WHIR, which Plonky3 implements over two-adic prime fields as `p3-whir` with the
`MultilinearPcs` interface of `p3-commit`, and which has a hiding variant, `HidingWhirPcs`, honest-verifier zero-knowledge
behind the same interface. Its masked sumcheck is WHIR's own internal one:
`p3-sumcheck` masks nothing of our sumchecks, so the zero-knowledge of the training
set, the cache and, as an option, the weights (Section 2) needs our own masking of
every sumcheck and claim, at M11, on top of the hiding commitment of M10a. Measured
at M10a's start on the laptop, one opening of 4 claims: prover time unchanged, the
opening 0.38 to 0.49 MB larger (218 KB to 599 KB at 2^20, 326 KB to 814 KB at 2^24)
and about 25 ms slower to verify. At M10a (`m10.md`) the adapter `pcs::hiding` keeps
our batching and swaps only the final opening; its smallest stack is 2^13, a
long-lived commitment takes its randomness from a key and a domain tag of its label,
and the advice fresh randomness. One hiding opening is 97.4 to 98.8 bits as a union,
and a whole proof loses 0.1 to 0.2 bits against WHIR. Goldilocks has 2³² roots of
unity, which is enough for every polynomial we commit to.

*The WHIR adapter (M7, `whir.md`).* The trait commits a group of tensors, opened
once per proof for all its claims; the graph prover makes one group of all the
advice of a proof. The real positions of each tensor are split into aligned
power-of-two boxes, and the verifier recombines a claim as Σ_B eq_B(r) · T_B(r_B),
with closed-form factors, so that the padding is never committed. The boxes are
stacked into polynomials of at most 2²⁴ entries, laid out by the verifier from the
members of the group; the claims on a stack are reduced to one point by the `batch`
driver, with its coefficients drawn after the claims, and WHIR opens that point.
WHIR runs on the transcript of the proof after the sweep, so that its challenges
follow from the whole statement and every earlier message; its commit phase samples
nothing under unique decoding, and the roots are observed where the statement places
them. The parameters are those of the security budget of Section 3.1, and they are
bound by the com_W digest and the transcript.

The cache is one polynomial, with the block index among its variables, of axes
(kv, block, column, key, dim). The last block caches the target column only, which
sits at column C − 1; its other columns are zero, which the offline proof pins by a
zero-check, and never read. A query then
makes 24 claims on it, two per block, which are batched into one opening. The
openings of several queries against the same cache can be batched further, which is
the amortisation lever of `zkllm.md`, Section 3. M7 measured the opening of 16
queries' points at about the cost of one, about 220 KB at N = 128 and 330 KB at
N = 1024; batching several queries in one proof, which would share the openings of
com_W as well, is left to M8.

### 3.6 Cuts in the one-time phase

The graph prover takes a set of cut tensors, which are committed instead of reduced
through. With no cut, the one-time phase is one transcript: a claim on the cache
walks backwards through the 12 blocks to the committed inputs and parameters. With
the residual stream cut at every block boundary, the phase is one proof per block,
each opening the stream at its input and at its output, and the proofs are otherwise
independent. Inside a block, cutting the queries, keys and values makes the
train-train attention of each column an independent proof too. The head-0 keys and
values of every block are the cache, which is what com_KV commits to in every case.

The cut costs little. The usual argument for GKR, that intermediate layers are never
committed, is already spent here: every rescale needs one committed advice value per
output (Section 3.3), i.e. about 5 · 10⁹ elements for the phase at N = 1024 and
F = 30 under v1, and of the order of 2 · 10⁹ under v2 (estimates). The residual
stream at the 11 boundaries is 3.4 · 10⁷ elements, 0.6% of that under v1 and 2%
under v2, and the queries, keys and values of a block are of the same order. What the
cut buys is independence: the chunks run on separate nodes with no coordination, a
failed chunk is redone alone. A block proof was estimated at about 1 GB; M6
measured 2 GB at N = 128 and a footprint of 28 GB at N = 1024 and F = 30, since the
prover holds every node's values until the proof is done, while a (block, column)
chunk stays under 8 GB at every size.
What it loses is proof size and verifier work: each chunk opens the parameters and
the tables itself, and with WHIR that is of the order of 100 KB per chunk, i.e. some
20 MB for 200 chunks against under 1 MB for one transcript (estimates). The prover
does the same sumchecks in the same order in both cases, since block i + 1 reads the
output of block i, so the single sweep is not faster. It needs the witness streamed
from disk, 44 GB at this size, and a distributed sumcheck to use more than one node.

*How the chunks are bound (M6).* Every boundary, i.e. the stream at a block
boundary, and under the column cut the input, the queries, keys and values and the
attention output of each column, is committed once, and the commitments are bound in
a statement digest with com_W, com_X, com_KV and the name of the cut. Each chunk has
its own transcript, seeded with the statement digest and its chunk label, so that a
chunk proof cannot be moved to another statement, another cut or another position.
The chunk which produces a boundary zero-checks it against what it computes, over
the whole padded layout, and every chunk which reads it opens it as an input. The
verifier requires exactly the chunks of the cut, in order, and may insist on one
cut; every cut proves the same statement. The prover reads the exported cache only
to compare with it, when the run carries one. Under the column cut the
heads are the instance axis, so the sumchecks skip the padded heads (6 as 4 + 2),
but the committed advice and the zero-checks span 8 heads, a third more entries
than cut by blocks.

As such, the per-block cut is the default for development. The single sweep costs
the same as the block cut at N = 128 and fits the laptop only there (17 to 35 GB at
N = 256); it is measured at M8 on a cluster node where the witness fits, which gives
the proof-size and verifier numbers of the write-up. If the chunk proofs turn out too large, the
fix is aggregation, not fewer cuts. We do not aggregate by recursion in this plan.

### 3.7 What we reuse and what we write

Table 1 lists the components and their source. We build on Plonky3, whose
0.9 release candidate ships, besides the fields, a multilinear utility crate (dense
polynomials, equality tables, restriction), a sumcheck engine (quadratic products
with SIMD packing, a generic-degree driver, small-value optimisation,
honest-verifier zero-knowledge masks), WHIR, Merkle trees, Fiat-Shamir challengers
and the hash functions. Goldilocks has NEON, AVX2 and AVX-512 backends there, which
matters since development happens on an Apple M3 and the one-time phase will run on
x86 cluster nodes. We checked the crate list and the Goldilocks sources on the main
branch; the sumcheck and WHIR APIs are recent and may still move, so we pin a version
and wrap them behind our own traits.

**Table 1: components.**

| Component | Source | Note |
|---|---|---|
| Fields, extension, packing | `p3-field`, `p3-goldilocks` | NEON and AVX backends, X² − 7 extension |
| Multilinear polynomials, eq tables | `p3-multilinear-util` | restriction, evaluation, batched eq |
| Sumcheck rounds | `p3-sumcheck` | quadratic products and generic degree; our drivers on top |
| Transcript, hashing, Merkle | `p3-challenger`, `p3-blake3` or `p3-keccak`, `p3-merkle-tree` | no recursion, so a fast hash |
| Polynomial commitment | trivial (ours), `p3-whir` | behind one trait |
| LogUp-GKR | ours | fraction trees, multi-column lookups, multiplicities, range tables |
| Tensor-op GKR | ours | graph, reductions, claim batching, prover and verifier |
| Integer model | ours | TabPFN v2 in integers, phase A, phase B, trace |
| Witness and advice | ours | remainders, maxima, LayerNorm witnesses, limbs |
| Parameter export | Python, in `../quantization_experiments` | weights, tables, config, traces |

We considered three alternatives. Expander (Polyhedra) is a fast GKR prover but is
written for Mersenne-31 and BN254, and its circuits are gate-level. Ceno (Scroll) has
a sumcheck, a GKR and a Basefold commitment over Goldilocks, but it is a zkVM with
large dependencies and its lookup argument is shaped for execution traces. The GKR
of lambdaworks and the sumcheck of arkworks are educational or tied to BN254. None
of them gives us the tensor-level reductions, which are the part that matters, so we
write them.

### 3.8 Deferred rescaling

Every rescale costs the proof a committed quotient, a committed remainder and two
range checks, and every clamp costs a range check. Under the sumcheck cost model
these range checks are 64% of the one-time phase at N = 1024 and F = 30, and 88% of
them are on the attention pairs. The counts are those of `field_choice.md`, which
extends `cost_model.md` with the variants below. As such, the arithmetisation should rescale as late and
as rarely as the integers allow. Three facts bound how far this goes. A lookup
needs a bounded index, so the exponential and the GELU each need a rescaled input,
and the remainder of that rescale must be range-checked for soundness, while the
lookup itself bounds the quotient. A chained product adds 16 to 30 bits, so a
64-bit field holds one product between two rescales, and the LayerNorm squares its
input, which must therefore be of about 20 bits. Finally, the LayerNorm is
scale-invariant and the model is post-norm: whatever is not rescaled between two
LayerNorms is absorbed by the second one, provided the field holds it.

We apply this in four places:

1. The softmax division is deferred to the attention output. The weighted sum is
   taken on the unnormalised exponentials, O = Σ_i e'_i · V_i, and the division
   ⌊O / S⌋ by the row sum is done once per output, i.e. 32 times per query row
   instead of once per pair. The 2¹⁶ of the exponentials cancels against S, so the
   quotient is directly in the format of the attention output. The rounding happens
   once instead of N times, and the fidelity is unchanged: 99.965% agreement on
   the 216 runs, against 99.949% for `big-field`;
2. The queries and keys leave their linear layer with k fractional bits instead of
   12. The scores Q · Kᵀ then carry 2k fractional bits and index the exponential
   table directly, with no rescale per pair. This moves a rescale from the N² pairs
   to the 2 · T · E outputs of two linear layers, and it shrinks the keys of the
   cache. The price is in fidelity, since the rounding errors of Q and K multiply.
   On the 216 runs, k = 4 with a table of 2¹⁵ entries gives 99.52%. With k = 8 the
   table has 2¹⁶ entries indexed by the high bits of the difference, the 7 low bits
   being a remainder checked per pair, and the agreement is of 99.96%, that of the
   per-pair rescale. We take k = 8, which costs 8% more than k = 4;
3. A rescale which a lookup follows is checked by its remainder only, since the
   lookup bounds the quotient. A residual addition is not range-checked. The
   LayerNorm which consumes it range-checks its mean and variance, not its input.
   The proven function therefore has no clamp at four kinds of site: the residual
   additions; the addition of the column embeddings to the embedded inputs; the
   scores, which are never rescaled; and the linear layers which feed a GELU, whose
   quotients the GELU lookup bounds to the 20 bits of its table instead of their
   18-bit and 19-bit clamps. It agrees with v2 wherever those clamps do not clip,
   which the calibrated clamps never do on the 216 runs and the exported runs
   (`sanity.md`, A5; `model.md`), and its values stay bounded, since each such value
   is a sum or a product of range-checked or committed terms; the widest are of
   about 2⁵⁶ (the LayerNorm product) and 2⁵² (the sum of squares). A committed
   parameter is bounded because the verifier knows the checkpoint; with hidden
   weights it is bounded by the range check of the setup, and the bounds are
   re-derived from the declared widths (Section 2, hidden weights). For an honest
   prover a clip at the scores or at a GELU input shows as a disagreement between
   the advice and the model, and a clip at a residual or at the embedding addition
   as a rejected proof; against a malicious prover the statement is the function
   without these clamps, which Section 2 states. The clamps of the input sites are
   kept, and checked by the verifier on the public inputs;
4. The rescales after the other linear layers are kept. Deferring them to the next
   LayerNorm needs integers of up to 93 bits, i.e. a 254-bit field.

Table 1b gives what one attention pair and one attention output cost under the
arithmetisation of `cost_model.md` and under the deferred one, at N = 1024, as
`qtab.cost.Arithmetization` counts them. The v1 of Section 5 sits between the two:
it already has the single lookup, with 7 range checks per pair.

**Table 1b: cost of one attention pair and of one attention output (32 per query
row), item attention, N = 1024 (`results/field_choice_per_pair.csv`).**

| Arithmetisation | Per pair: lookups | products | range checks | 12-bit limbs | Per output: products | range checks | limbs |
|---|---|---|---|---|---|---|---|
| `cost_model.md` | 2 | 5 | 8 | 17 | 0 | 2 | 4 |
| deferred, 64-bit field, k = 4 | 1 | 3 | 1 | 2 | 1 | 3 | 8 |
| deferred, 64-bit field, k = 8 (v2) | 1 | 3 | 2 | 3 | 1 | 3 | 8 |
| deferred, 254-bit field, k = 4 | 1 | 3 | 1 | 2 | 1 | 3 | 10 |

We observe that the deferred arithmetisation leaves one lookup, three products and
one range check per pair, the check being that a difference beyond the table gives
0, plus the 7-bit remainder check of k = 8, and moves the division to the outputs,
where it is N / 32 times cheaper. In the
sumcheck model this divides the one-time phase by 2.47 at N = 1024 (1.45 at
N = 128) and a query by 1.64 (1.21 at N = 128); with the remainder check of k = 8
the factors are 2.26 and 1.58. The range-check limbs fall from 64% to 36% of the
cost. The constraint model gains 11%, since the 10¹¹ weight
multiplications are untouched. The widest integer remains the 63-bit reciprocal
square root check. The committed values per pair fall from five to two, the
exponential and the 7-bit remainder, which divides the memory of Section 3.3 by
about two and a half (estimate).

*The 254-bit field.* The fourth deferral is the only one a larger field buys, and
it is worth 1.8% of the one-time phase and 0.3% of a query at equal field cost. We
let k denote the cost of a 254-bit multiplication and of a committed element
relative to Goldilocks. BN254 loses from k = 1.03 to 1.07 in every model and phase,
and at k = 10 the one-time proof costs 6 times more and a query 8 times more
(`field_choice.md`, Table 3). A Montgomery multiplication at 254 bits is of the order
of 10 to 20 64-bit ones on a CPU (approximate). As such, we stay in Goldilocks and
defer everything which Goldilocks holds. The cache then holds the keys at 8
fractional bits and the values at 12, as before.

### 3.9 Open design decisions

Several choices of this plan cannot be made before a proof of the model has been
profiled, since each one trades a cost against another and the constants are not
known. We do not make them now. Instead, the code exposes each one as a parameter
and the milestones measure it, so that the choice is read off a table rather than
argued. Table 1c lists them with their default, which is what the milestones build
first.

**Table 1c: decisions deferred to measurement.**

| Decision | Parameter | Default until measured | Measured at | Decided at M8 (`m8.md`, Table 15) |
|---|---|---|---|---|
| Which tensors are committed and which are reduced through: block boundaries, Q/K/V per column, the quotients of the rescales | the commit policy of the graph prover | per-block cut, every quotient committed | M6 (cuts), M7 (commitment cost) | every quotient committed for a query; `--policy reduced` for the one-time phase, 7% smaller proofs and 5% less memory |
| How the lookups are grouped into LogUp instances: per site, per table, per chunk | the grouping policy of `logup` | one instance per table per proof; per site is ruled out for a query (28.4 s and 4.6 GB, `tabpfn.md`) | M3, M5 | one instance per table per proof and per batch of queries; per chunk is the same |
| Where the one-time phase is cut and how large a chunk is | the cut set and the chunk size | one block; a column chunk stays under 8 GB, a block chunk needs 28 GB at N = 1024 and F = 30, the single sweep fits 16 GB at N = 128 only, and the column cut pads 6 heads to 8 (`offline.md`) | M6 | the cut by blocks, about 60 GB per chunk at N = 1024 and F = 30; the cut by columns on small nodes or for wide parallelism; the single sweep not used |
| The completion of the witness, i.e. the limbs and multiplicities, 29% of the prover of the one-time phase | the witness code of `logup` and `gkr` | as built | M6 | as built, 12% of a block chunk under WHIR |
| The limb width of the range checks | `limb_bits` | 20, the fastest for a query against 16 and 12 (`tabpfn.md`) | M3, M5 | 20, by 15 to 40% in a chunk |
| k = 4 or k = 8 for the queries and keys (Section 4) | `qk_frac_bits` | 8 | M5 | 8, from the 216 runs of `field_choice.md` |
| The exponential output format | the output bits of the table | 16 | M5, with a fidelity run | 16, from the sweep of M5 |
| The split of E = 192 and of the instance counts into powers of two (Section 3.4) | the padding policy of `poly` | pad to 256 | M5 | pad to 256, about 4% of a proof at N = 1024 (estimate) |
| The decoding regime of WHIR: unique decoding, provable, against the Johnson bound, whose openings are 0.6 times the size but which caps a stack at 2²² with 16 bits of grinding | `WhirParams` | unique decoding, rate 1/2, folding 2⁴, 16 bits of grinding | M7 | unique decoding |
| The size of a stack and the grinding budget | `WhirParams::max_stack` | 2²⁴ | M7 | 2²⁴ and 16 bits; 110 bits per WHIR term and per LogUp instance recommended |
| The views of com_W: one stack for a query against parts for a chunk, i.e. the size of a query's opening against a chunk's time | the setup of `tabpfn` | two views and a consistency proof | M7 | two views |
| The batching of several queries in one proof, to share the openings of com_W and com_KV | the query prover | one query per proof | M7 (cache only) | built; batches of 8, or 16 when memory allows |
| Whether the weights are public or hidden, and with them the views of com_W and the table commitment (Section 2) | the setup of `tabpfn` | public | M10a | M10a, hiding at M11 |
| The thread count per process | `RAYON_NUM_THREADS` | all cores | M8 | 16 per query, 32 per chunk, several processes per node |

Three provisions make this possible. First, the cut set of Section 3.6 is
generalised to a commit policy: any tensor of the graph, including the quotient of a
rescale, is either committed or reduced through, and the policy chooses per tensor
class. Decision 4 of Section 10 is then the default of this policy and not a
property of the prover, and "commit the quotients or derive them" is one more
setting of it. This is a contained change in the `gkr` module, cheap to build at M4
and expensive to retrofit. Second, the `logup` module batches lookup columns into
instances by a grouping policy rather than always into one instance per table; the
batching code is the same, the grouping is exposed. Third, the graph prover
attributes its cost to its nodes: wall-clock time, sumcheck terms, committed
elements and lookups are counted per node type and per site and written in the CSV
shape of `qtab/cost.py` (`results/p2_cost.csv`). The constants c_mm, c_lookup,
c_range and c_mul of `qtab.cost.CostParams` are then fitted per operation from the
model's own proofs at M5, not from microbenchmarks alone, and the bottleneck is
read off the same table. The decisions are taken at M8, after M7 has made the
commitment cost real and before the one-time phase is run at scale.

## 4. The integer semantics to prove

The Rust prover implements one integer semantics, fixed before any proof code is
written. We call it v1. It is the `big-field` configuration with four changes which
cost nothing in fidelity, each of them already supported by `qtab.qconfig.QConfig`,
so that the 216-run harness can measure it before Rust exists. The changes are:

1. The per-channel power-of-two weight scales are brought to one scale per layer.
   More precisely, the integer weights of channel c are multiplied by 2^(g_max − g_c),
   so that every channel is rescaled by the same shift g_max. The quotients are
   identical, since ⌊a · 2^d / 2^(s+d)⌋ = ⌊a / 2^s⌋. The cost is as many more bits
   on the weights and the accumulators as the spread of the exponents of the layer,
   which M0 measures. A spread above 12 bits in a layer is capped by coarsening its
   outlying channels, which is a change of semantics and is covered by the M0
   fidelity run. Otherwise this is a change of representation only, and it removes
   the variable-width remainder check which per-channel shifts would need;
2. The attention scores keep 4 fractional bits instead of 12, and the exponential is
   a single table indexed by max − score over the whole clamped range of the scores,
   with 0 beyond the exponent range. The sweeps give 99.97% for 4-bit scores alone
   and under 0.1 point for the single table (`experiments.md`, Tables 1 and 4). One
   lookup per pair replaces two lookups, one product and one rescale, and the lookup
   proves that max − score is non-negative at the same time;
3. GELU is a direct table over the signed 20-bit range, i.e. 2²⁰ entries at full
   resolution, which contains every GELU input since the clamps of those sites are
   of at most 19 bits. This is the exact rounded GELU, which is at least as good as
   the 4096-entry correction table of `big-field`, and it is one lookup with no
   select;
4. The reciprocal square root is the exact variant with t = 31, as in `big-field`, but
   its check is written with two differences below 2⁴⁶, see Section 5.

The calibrated clamp of the scores with 4 fractional bits is of 21 bits, so the
exponential table of the circuit has 2²¹ entries, of which the first 1067 are
non-zero, against 2²⁰ for the GELU table. The rounding mode is floor everywhere. The v1 configuration is written as a `QConfig`,
run on the 216 runs with `scripts/run_experiment.py` and reported in a note of this
repository with the same tables as `sanity.md`. We expect about 99.9% agreement
(estimate). The Python export of Section 6 serialises this configuration, and the
Rust model reads it and refuses any other.

The deferred arithmetisation of Section 3.8 is v2: v1 with the softmax division
deferred to the attention output and the queries and keys rescaled per token to 8
fractional bits. The scores then carry 16 fractional bits, and the exponential
table has 2¹⁶ entries indexed by the 16 high bits of max − score, with 0 beyond; the
7 low bits are a remainder, range-checked per pair. Both changes are implemented in
`QuantOps` and in the strict path (`deferred_division` and `qk_frac_bits` of
`QConfig`, `deferred_config(qk_frac_bits=8, table_bits=16)`), which agree bit for
bit on the 970 traced operations of the small case. Table 1d gives the fidelity of
each piece on the 216 runs, added one at a time to `big-field`
(`results/field_choice_fidelity_full.csv` of the quantization repository).

**Table 1d: argmax agreement with float over the 216 runs, deferred pieces added to
`big-field`.**

| Variant | Agreement | Worst run | Mean KL | Per pair |
|---|---|---|---|---|
| `big-field` (`sanity.md`) | 99.949% | | 1.0 · 10⁻⁴ | 2 lookups, 1 rescale, 1 division |
| + deferred division | 99.965% | 99.56% | 0.9 · 10⁻⁴ | 2 lookups, 1 rescale |
| + single 2¹² table on 4-bit scores, per-pair rescale | 99.962% | 99.33% | 0.9 · 10⁻⁴ | 1 lookup, 1 rescale |
| + Q, K at 4 fractional bits, 2¹⁵ table | 99.523% | 97.66% | 4.1 · 10⁻⁴ | 1 lookup, 1 range check |
| + Q, K at 6 fractional bits, 2¹⁶ table | 99.862% | 98.63% | 1.1 · 10⁻⁴ | 1 lookup, 2 range checks |
| + Q, K at 8 fractional bits, 2¹⁶ table | 99.960% | 99.61% | 0.9 · 10⁻⁴ | 1 lookup, 2 range checks |
| v2 proper: v1 with both changes (`zktfm_v2`) | 99.959% | 99.41% | 0.6 · 10⁻⁴ | 1 lookup, 2 range checks |

We observe that the deferred division and the single table cost nothing: both are
at 99.96%, above `big-field`, since they round fewer times. The per-token rescale
of the queries and keys is the one piece with a price, and it falls with k: 0.44
point at k = 4, 0.10 at k = 6 and none at k = 8. At k = 8 the remainder check of
the dropped bits is the 20-bit remainder check of the per-pair rescale of v1, made
13 bits narrower. We take k = 8. It costs 8% more than k = 4 in the one-time phase
(1.52 · 10¹⁰ against 1.41 · 10¹⁰ at N = 1024 in the sumcheck model) and 4% more per
query, and it keeps the fidelity of v1. The last row is v2 proper, i.e. v1 with
both changes, run on the 216 runs (`configs/zktfm_v2.yaml`,
`results/zktfm_v2.csv`): 99.959% agreement against 99.922% for v1, a worst dataset
at 99.84% (steel-plates-fault), 45 changed rows all with a float margin below 0.05,
and no metric detectably worse than float (p ≥ 0.59). The widest integers are the
attention accumulator at 41 bits and the LayerNorm product at 40, as in
`semantics.md`. A cheaper exponential output
format remains open and is milestone M8.

## 5. Arithmetisation

This section gives, for each operation, the relation the prover proves, the advice
it commits to and the lookups it makes. We let f = 12 denote the fractional bits of
the residual format, b_s the calibrated clamp width of site s, which the export
carries and which runs from 13 to 22 bits, and E = 192 the LayerNorm width. A range
check to b_s bits is one lookup into [0, 2²⁰) when b_s ≤ 20 and two when it is
wider. Table 2 summarises and the paragraphs give the details.

**Table 2: arithmetisation of each operation.**

| Operation | Sumchecks | Advice per value | Lookups per value |
|---|---|---|---|
| Linear layer, n → m on T tokens | 1 matrix product (T × n)(n × m) | quotient, remainder | 2 range checks (remainder of s bits, quotient of b_s bits) |
| Residual addition | none, linear | none | 1 range check (b_s bits); none under v2 |
| Scores, Sq × Sk per instance | 1 batched product (Sq × 32)(32 × Sk) | quotient, remainder | 2 range checks |
| Softmax, per pair | 1 sum tree, 1 product tree | e, p, division remainder | 1 pair lookup (exp table), 2 comparisons (2 range checks each), 1 range check (p) |
| Softmax, per row | | maximum m, sum S | |
| Weighted sum | 1 batched product (Sq × Sk)(Sk × 32) | quotient, remainder | 2 range checks |
| Scores (v2) | 1 batched product (Sq × 32)(32 × Sk) | none | none |
| Softmax, per pair (v2) | 1 sum tree, 1 product tree | e, ρ, σ | 1 triple lookup (exp table with its select column), 2 range checks (ρ of 7 bits, beyond the table) |
| Weighted sum and division, per output (v2) | 1 batched product (Sq × Sk)(Sk × 32) | y, ρ | 3 range checks (ρ, S − 1 − ρ, y) |
| GELU | none | output | 1 pair lookup (GELU table); the linear layer before it has 1 range check (its remainder) |
| LayerNorm, per token | 1 sum tree, 1 square-sum sumcheck, 5 products | μ, r_μ, V, r_V, m, s, ρ, r | 2 small-table lookups, 3 powers of two, range checks on μ, V (2), m (2), ρ (2) and r, 2 comparisons of 46 bits |
| LayerNorm, per value | | output, remainder | 2 range checks |

Under v2, the three rows marked (v2) replace the rows Scores, Softmax per pair and
Weighted sum; the other rows are unchanged.

*Linear layer.* The accumulator is acc = X · Wᵀ + B, with X the input tokens
(T × n), W the pre-shifted integer weights (m × n) and B the bias at the accumulator
scale, all integers. A claim acc(r_t, r_m) reduces by Thaler's sumcheck over the n
axis to a claim on X at (r_t, ·) and a claim on W at (r_m, ·), the prover cost being
O(Tn + nm). The output is q with acc = q · 2^s + r, s the shift of the layer, r in
[0, 2^s) and q in the signed range of b_s bits. The quotient q is committed, the remainder
r is committed, and the relation is a zero-check, i.e. a sumcheck of
eq(ρ, x) · (acc(x) − 2^s q(x) − r(x)) over the output positions, whose claim on acc
is the one reduced above. The shift s is the largest per-channel exponent of the layer,
of 21 bits in `big-field` (`cost_model.md`, C1), so r needs two limbs. The clamp is the range
check on q: the calibrated clamps never clip (`sanity.md`, A5), so the prover asserts
the range instead of saturating, as `cost_model.md` does. A shift of 0 has no
remainder: a range check of r to one bit would admit r ∈ {0, 1} and two quotients.

*Residual addition.* y = x + a is linear: a claim y(ρ) is the sum of two claims. The
sum is range-checked to the clamp width of its site, which is what keeps the next
LayerNorm's squares below 2⁴¹. Under v2 it is not, as Section 3.8 states: the clamp
of a residual site is dropped from the proven function, which agrees with v2
wherever it does not clip, and the sum of two range-checked summands is bounded.

*Attention scores.* For one instance, the scores are Q · Kᵀ with Q (Sq × 32) and K
(Sk × 32), and the instances of a column (the heads) or of a row (the heads of the
feature attention) are batched: the instance index becomes variables of the sumcheck
and the reduction lands on one point of the batched Q and K tensors. The test rows'
6 query heads read the head-0 keys, so their instance is one product (6M × 32)(32 × N)
per column. The accumulator has 2f = 24 fractional bits and is rescaled to 4, i.e.
a shift of 20 bits, with quotient and remainder as above.

*Softmax.* For each row, the prover commits to the maximum m over the real keys and
shows that it is one of them. Padded keys have score 0 and must play no part, so
every relation of the row reads the masked difference d_i = mask_i · (m − s_i),
which is 0 on a padded key. The product tree Π_i (d_i + 1 − mask_i) over the keys
of the row must evaluate to zero: a padded leaf is 1 and a real leaf is m − s_i, so
the product vanishes only if m equals a real score. This is a GKR product tree of
depth log Sk with one degree-two sumcheck per layer, and its leaves are linear in m
and s. The exponential e_i = T_exp[d_i] is a pair lookup of (d_i, e_i) in a table
which covers every value of d_i up to the clamp of the scores, 2²¹ entries, with
entry 0 beyond the exponent range; the lookup therefore proves 0 ≤ m − s_i < 2²¹ on
every real key, i.e. that m is at least every real score, and a padded key looks up
(0, 2¹⁶). The mask is then applied to the exponentials, e'_i = e_i · mask_i. The row
sum S = Σ_i e'_i is a sum tree. The division is e'_i · 2¹⁶ = p_i · S + ρ_i with
0 ≤ ρ_i < S. It is checked as a zero-check, two range checks of 27 bits on ρ_i and
on S − 1 − ρ_i, and one range check of 17 bits on p_i. S is never zero, since the
row holds its maximum and T_exp[0] = 2¹⁶.

*Weighted sum.* P · V is a batched product (Sq × Sk)(Sk × 32), rescaled from 16 + f
to f fractional bits, i.e. a shift of 16.

*Deferred attention (v2).* Under v2 the scores are not rescaled. The queries and
keys are the quotients of their linear layers at 8 fractional bits, the product
Q · Kᵀ carries 16, and the masked difference d_i = mask_i · (m − s_i) is an
expression in m, Q and K, so that a claim on s_i reduces through the product
sumcheck to Q and K with no advice. The exponential table has 2¹⁶ entries, indexed
by the high bits h_i of d_i = h_i · 2⁷ + ρ_i, which cover every exponent above −16
at 16 fractional bits with the factor 1/√32 folded in, and a trailing entry 0 at
index 2¹⁶ for every difference beyond. The model looks up index min(h_i, 2¹⁶)
(`model::ops`), and honest differences reach 28 bits (`model.md`, Table 4), so h_i
itself is the index only on the pairs within the table. The remainder ρ_i, the 7 low
bits of d_i on every pair, is committed, and h_i = (d_i − ρ_i) / 2⁷ is linear in d_i
and ρ_i and needs no advice. A committed σ_i selects the pairs beyond the table: the looked-up index is ι_i = h_i + σ_i · (2¹⁶ − h_i), and
σ_i · (h_i − 2¹⁶) is range-checked to the width of the scores less 7 bits, which is
the check that a difference beyond the table gives 0. A σ_i of 0 on a pair beyond
the table looks up an index past the table and is rejected, and a σ_i of 1 on a pair
within it makes h_i − 2¹⁶ negative. σ_i is looked up with the index and the
exponential, as the triple (ι_i, e_i, σ_i) against a table whose third column is 1
at the trailing row only, so that σ_i is a bit with no further check, and ι_i is
reduced through the one element-wise product σ_i · h_i (`gkr.md`). ρ_i is
range-checked to 7 bits, either in the table [0, 2⁷) of its own width, as the toy of
M4 does, which needs no argument, or by one lookup of ρ_i · 2¹³ into [0, 2²⁰). The
scaled lookup is sound here
(Section 3.2), and the bound does not come from the check itself: once the product
tree has shown m to be a real score, d_i is a difference of two scores, of at most
40 bits with queries and keys of at most 18 bits; h_i is an integer of at most 34
bits, through the lookup when σ_i = 0 and through the range check when σ_i = 1; and
ρ_i = d_i − 2⁷ h_i is an integer of magnitude below 2⁴², under p / 2²⁰, so that
ρ_i · 2¹³ does not wrap past p. The committed e_i is zero on the padded keys
(Section 3.4), so e'_i = e_i needs no mask product, and the row sum
S = Σ_i e_i is a sum tree as before. The weighted sum is
O = Σ_i e_i · V_i, a batched product (Sq × Sk)(Sk × 32) on the exponentials,
with no probabilities; it is of 46 bits at N = 1024. The division is then per
output: O_j = y_j · S + ρ_j with 0 ≤ ρ_j < S, a zero-check with two range checks of
27 bits on ρ_j and on S − 1 − ρ_j, and y_j is range-checked to the clamp of the
attention output. Per pair this leaves three committed values, e_i, ρ_i and the bit
σ_i, the bit being one more than Section 3.8 and Table 1b count, one pair
lookup, the leaf of the product tree and two range checks; per
output it adds one product and three range checks. The quotient and the 20-bit
remainder of the score rescale, the probabilities and the per-pair division
remainders are gone.

*GELU.* y = T_gelu[x] is one pair lookup of (x + 2¹⁹, y) in a table of 2²⁰ entries,
where the offset makes the index non-negative. The input x is the committed quotient
of the previous linear layer, whose remainder that layer range-checks and whose
range the lookup itself bounds (Section 3.8, item 3). A variant which keeps the
per-channel shifts, at the price of one degree-two sumcheck per linear layer, is to
look up r · 2^(20 − s_c) with 2^(20 − s_c) a public tensor over the channel axis; we
keep it in reserve. It is subject to the condition of Section 3.2: r = acc − 2^s q is
an integer there, but before the check it is bounded only by the accumulator, of up
to about 54 bits from the widths of the inputs and of the pre-shifted weights over
768 inputs (estimate), so the scaled lookup could wrap past p and needs a second
check.

*LayerNorm.* On one token of E values with mask over the padded lanes, the prover
commits to the mean μ, range-checked to the clamp width of the stream, and shows
Σ_i x_i = μ · E + r_μ with r_μ in [0, E), the remainder being looked up in the small
table [0, E). The centred values c_i = (x_i − μ) · mask_i are linear. The sum of
squares is a degree-two sumcheck, Q = Σ_i c_i², and the variance is V = ⌊Q / E⌋ + ε
with Q = (V − ε) · E + r_V, r_V in [0, E), and V is range-checked to the 36 bits of
its width, two limbs. The export carries no calibrated width of the variance, so the
36 bits and s_max = 12 below are constants of the arithmetisation, bound by the
graph description in the transcript, until it does; the exported runs reach 2³³. The kernel writes V as m · 2^s with s
even and 2²² ≤ m < 2²⁴, dropping the low s bits of V when s > 0 and shifting V left
when s < 0. With a = max(−s, 0) and c = max(s, 0), the relation is
V · 2^a = m · 2^c + ρ with 0 ≤ ρ < 2^c, and ρ = 0 when c = 0. The powers 2^a and 2^c
are read from a public table indexed by the committed exponent s, whose rows are
the even s from −16 to s_max = 12 only, two small-table lookups. The table is indexed
by s/2, i.e. the site looks up s with the public scale ½, so that an odd s, whose
half is no integer index, is rejected by the lookup itself. Two range checks of 24 bits on m − 2²² and on 2²⁴ − 1 − m bound m to
[2²², 2²⁴), which makes (m, s) unique since s is even, and ρ is bounded by two range checks of
s_max = 12 bits, on ρ and on 2^c − 1 − ρ, the latter linear in the looked-up 2^c
since c ≤ s_max; with c = 0 they force ρ = 0. Both the check on V and the direct checks on ρ are needed. Without
the check on V, the relation on Q holds modulo p only and leaves V one of E field
elements, one per r_V. An r_V three above the honest one gives V − 1/64; on a token
with V = 5000 and s = −10, V · 2^a = m · 2^c + ρ then holds with ρ = 0 and the
mantissa m − 16, which every check of this paragraph accepts. With V an integer
below 2³⁶, ρ = V · 2^a − m · 2^c is an integer, but of up to 52 bits, so a scaled
check ρ · 2^(20 − c) < 2²⁰, which an earlier version of this plan used, could wrap
past p (Section 3.2); the direct checks cannot. The relation then holds over the
integers, since V · 2^a < 2⁵² and m · 2^c + ρ < 2³⁷. The
reciprocal square root r = ⌊2^t / √m⌋ with t = 31 satisfies r² m ≤ 4^t < (r + 1)² m.
The prover commits to r and checks r − 1 in [0, 2²⁰), i.e. r in [1, 2²⁰], its
range since m ≥ 2²². This check is not optional: without it, an r' of about √5 · r
makes r'² m wrap past p and the two differences below pass. With it,
r² m ≤ 2⁴⁰ (2²⁴ − 1) < p never wraps. A check of 21 bits, which [0, 2²⁰] would
take as written, is not enough: it lets r² m reach 2⁶⁶, and for m = 2²³ the value
r' = 1,657,944 against the honest 741,455 passes both differences (`gkr.md`). Rather than range-checking a 63-bit
difference, we check two differences: A = 4^t − r² m lies in [0, 2⁴⁶), and
(2r + 1) m − 1 − A lies in [0, 2⁴⁶), since (2r + 1) m < 2⁴⁶ for r ≤ 2²⁰ and
m < 2²⁴. The outputs are y_i = ⌊c_i · r / 2^(t + s/2 − f)⌋, whose shift depends on
s. We normalise it. With s_max the largest even exponent allowed by the clamp of the
variance, the relation is c_i · r · 2^((s_max − s)/2) = y_i · 2^(t + s_max/2 − f) + r_i.
The factor 2^((s_max − s)/2) is a third lookup in the powers-of-two table, the
shift t + s_max/2 − f is fixed, r_i is range-checked to that many bits (two limbs)
and y_i to the clamp width of the LayerNorm output. With the calibrated variance
width of 36 bits, s_max = 12 and the shift is of 25 bits; the smallest variance is
ε, i.e. s ≥ −16, so the left-hand side is below 2⁵⁵ (estimate, from the 39-bit
product and a factor of at most 2¹⁴), which does not wrap. All the per-token advice
is of eight values, against 2E values of output and remainder, so the LayerNorm
costs about 4 committed values and 3 lookups per value.

*Head.* The two linear layers and the GELU of the head are as above, on M tokens.
The logits are public, so the final claim on them is evaluated by the verifier.

*Claim batching.* Every tensor with more than one consumer, e.g. the keys of the item
attention of a training block, which feed the train-train attention and the cache,
or the residual stream, which feeds a linear layer and the residual addition, gets
one claim per consumer. The prover batches them with a random linear combination,
Σ_j λ_j T(r_j), reduced to a single point by one sumcheck of
(Σ_j λ_j eq(r_j, x)) · T(x). This is the only place where the number of consumers
matters, and it is where the cost of the cache openings is counted.

*Verifier.* The verifier replays the reductions, which cost O(log n) field
operations per sumcheck plus the final evaluations: the eq and mask polynomials in
closed form, the public inputs of a query directly, from its own copy, and the committed tensors (the
parameters, the tables, the cache, the inputs and the advice) through the
commitment openings. The parameters and the tables are committed precisely so that
the verifier never evaluates a multilinear polynomial of 7.2 · 10⁶ or 2²⁰ entries
itself. Before any of this it recomputes the digests of com_W and com_KV from the
metadata and checks them against the ones it trusts (Section 2), and it rejects
public inputs outside their clamps.

## 6. Repository layout

The project is one crate, `zktfm`, with one module per part, in dependency order:

1. `poly`: tensors as multilinear polynomials with named axes, padding, masks, bit
   layouts and the restriction of a tensor to a point on some axes. A transpose,
   a reshape or a head split is a permutation of variables and costs nothing;
2. `sumcheck`: the drivers we need on top of `p3-sumcheck`: Thaler's matrix
   product, batched over instances; the zero-check of a linear relation; the
   degree-three layer of a fraction tree; the sum and product trees. Each has a
   prover, a verifier and a transcript shape;
3. `logup`: LogUp-GKR, with multi-column lookups, multiplicities, the range table,
   the small tables and the grouping of the lookups of a proof into instances, one
   per table by default (Section 3.9);
4. `pcs`: the commitment trait, the trivial commitment and the WHIR adapter;
5. `gkr`: the tensor-operation graph, its node and edge types, the claim manager,
   the commit policy, the per-node cost attribution, the Fiat-Shamir transcript,
   the prover and the verifier;
6. `model`: the integer TabPFN v2: the v1 configuration, the parameter file, the
   tables, phase A, phase B, the one-shot pass and the trace keyed by site name,
   written on `i64` with overflow checks and no floating point anywhere;
7. `tabpfn`: the mapping of the model to the graph: the graph of a query, the
   graph of a block chunk, the advice generation, the statements and the proofs;
8. `main.rs`: the subcommands `check-export`, `commit-params`, `prove-offline`,
   `prove-online`, `verify` and `bench`. As of M5, `prove-online` verifies its
   proof in the same process, and `prove-offline` verifies each chunk as soon as it
   is proven; there is no separate `verify` yet, since proofs have no serialised
   form.

The Python side gets one script in `../quantization_experiments/scripts/`,
`export_zktfm.py`. It writes the parameters (pre-shifted integer weights, biases,
column embeddings, tables, shifts, clamp widths and the configuration) and, for a
run, its inputs, its trace, its cache and its logits, in safetensors with a JSON
header and a hash of the configuration. The trace comes from `QuantOps(trace=...)`,
which is exact below 2⁵³ and fast on GPU; the strict path is used on the small cases.

Three conventions hold throughout. The Rust model never computes in floating point;
the tables are inputs, produced in Python, hashed and committed. Every protocol has a
completeness test, a soundness test which mutates one witness value and expects a
rejection, and a benchmark at 2²⁰ to 2²⁶ entries. Every milestone ends with a note in
`docs/` in the format of the quantization notes, with its tables generated by the
`bench` subcommand.

## 7. Milestones

Each milestone states what it delivers, how it is accepted and how long we expect it
to take. The durations are estimates for one person and add up to about 30 weeks.

**M0. Freeze and skeleton (2 weeks). Done, `semantics.md`.** The v1 configuration of Section 4 is written as
a `QConfig`, run on the 216 runs and reported, with the integer widths and clip rates
measured as in `experiments.md`. The export script is written and run on the small
case of `tests/test_twophase.py` (40 training rows, 8 test rows) and on six
evaluation runs covering N = 128 and 1024 and F = 9 and 30. The crate is
created with the modules of Section 6 as empty shells, Plonky3 pinned, continuous
integration, benchmarks and this plan. Accepted when the fidelity note is written and
the exports load.

**M1. Integer model (2 weeks). Done for v1 and v2, `model.md`.** `model` runs phase A, phase B and the one-shot
pass of v1 and of v2. Accepted when its trace is bit-identical to the Python trace on every
site of the small case and of the six runs, when phase A followed by phase B equals
the one-shot pass, when each test row alone equals its batch, and when the cache
sizes match `two_phase.md`, Table 2. The i64 overflow checks are on in tests and the
widest value observed is recorded per site.

**M2. Polynomials and sumchecks (2 weeks). Done, `sumcheck.md`.** `poly` and `sumcheck`.
Accepted when every driver has its completeness and soundness tests against a naive
evaluation. The benchmarks give the time per term of a batched matrix product and
of a zero-check at 2²⁰, 2²³ and 2²⁶ terms, in the base field with extension
challenges, on the M3 and on one cluster node.

**M3. LogUp-GKR (3 weeks). Done, `logup.md`.** `logup`, on the fraction tree layer of M2 and the
claim it returns on the looked-up column. It provides multi-column lookups,
multiplicities, the range table [0, 2²⁰) with the limb split of wider values, the
small tables, and the grouping of the lookup columns of a proof into instances by a
policy (Section 3.9): one instance per table per proof by default, per site and per
chunk as the alternatives. The tables of v2 are the attention exponential (2¹⁶
entries plus the trailing 0, indexed by the 16 high bits of max − score), the head
exponential (2¹⁶), GELU (2²⁰), the powers of two of the LayerNorm (one row per even exponent in [−16, 12]) and [0, 192)
for its remainders. One proof makes 1.1 · 10⁹ exponential lookups, 1.4 · 10⁸ GELU
lookups and 6.1 · 10⁹ range-check limbs in the one-time phase at N = 1024 and
F = 30, and 1.1 · 10⁶, 1.4 · 10⁵ and 5.9 · 10⁶ for a query (`qtab.cost`,
`deferred-64` on `zktfm-v2`). Accepted when a lookup of 2²⁶ values into the range
table, into a pair table of 2²⁰ entries and into a small table passes, when the
7-bit remainder check of a pair is one lookup of ρ · 2¹³, and when a wrong value, a
wrong multiplicity and a value outside the table are rejected. The benchmark gives
the time per lookup and per table entry, for one instance per table and for the
other groupings. The time per lookup is the constant which the cost model of
`cost_model.md` calls c_lookup, and this is where we first calibrate it.

**M4. Graph prover (3 weeks). Done, `gkr.md`.** `gkr` and `pcs` with the trivial commitment. The
graph takes a commit policy (Section 3.9): every tensor, including the quotient of a
rescale, is either committed or reduced through, chosen per tensor class, with the
per-block cut and every quotient committed as the default. The prover observes the
commitments to the tensors of a relation before it calls the zero-check, which
samples its own challenge (`sumcheck.md`); it groups instance counts by powers of
two; its claim manager batches the claims on a tensor with several consumers
through the `batch` driver. The prover attributes its cost per node type and per
site: wall-clock time, sumcheck terms, restricted entries, committed elements,
lookups and range-check limbs, written as a CSV in the category rows and count
columns of `results/p2_cost.csv` (`category`, `mults_wa`, `mults_aa`,
`matmul_sumcheck`, `mults_elementwise`, `lookups`, `range_checks`, `range_limbs`),
with the site name, the committed entries and the seconds as additional columns;
`gkr.md` states where a count differs from `qtab.cost`. Accepted on a toy model: a two-layer MLP with
rescales, a GELU table, a residual addition, a LayerNorm and one deferred attention
of Section 5 (scores without rescale, the exponential lookup with its 7-bit
remainder, the row sums, the weighted sum on the raw exponentials and the
per-output division), on 2¹² tokens, proven and verified, and rejected under a
mutation of any advice tensor. The claim manager is tested on a tensor with three
consumers, and the commit policy on the same toy model with its quotients committed
and reduced through.

**M5. Online phase (3 weeks). Done, `tabpfn.md`.** `tabpfn` builds the graph of a query against a
committed cache, with every operation of Section 5 under v2, and its advice from
`model::ops`: the 7-bit remainders of the exponential indices, the division
remainders, the LayerNorm witnesses, the rescale remainders. Accepted when the proof
of a query verifies for the six runs of `exports/v2`, with the logits of the
statement equal to the exported logits, and when a mutated advice value is
rejected. The prover time, the peak memory and the proof size are measured at N in
{128, 256, 512, 1024} and F in {10, 30}, with the per-node attribution of M4. This
milestone is the first next step of `report.md`, Section 7. The note compares the
measured time per pair with the unit costs of `cost_model.md` and
`field_choice.md`, and its per-node table is the first cost table of the model,
from which the constants of Section 8 are fitted.

**M6. Offline phase (4 weeks). Done on the M3, `offline.md`.** The cut set of Section 3.6, the boundary
commitments, the cache commitment and the verifier of a cut proof, with the single
sweep as the empty cut set. Accepted when
the chunk proofs of the small case and of a run at N = 128 verify on the M3, and
when a run at N = 1024 and F = 30 is proven. The time per chunk,
the number of chunks and the total are measured. The one-time phase has 1.1 · 10⁹
attention pairs. At a time per pair of 1 to 10 µs (hypothesis), its attention was
estimated at 20 minutes to 3 hours of single-core time, i.e. 6 s to 1 minute per
(block, column) instance. *Outcome.* The run at N = 1024 and F = 30 was proven on
the M3, cut by blocks, in 21 minutes of wall-clock and 81 minutes of single-core
time for the whole phase, i.e. 4.3 µs per pair with everything included and 0.37
to 0.69 µs per marginal pair (`offline.md`), and the counts of the attention
products and of the 1.12 · 10⁹ exponential lookups equal those of `qtab.cost`. The
cluster run was not made: under the trivial commitment its timings decide nothing,
so it is deferred to M8, under WHIR, with `scripts/prove_offline_rorqual.sbatch`,
a job array which spreads the chunks over the cores of a node and over nodes.

**M7. WHIR (2 weeks). Done, `whir.md`.** The `p3-whir` adapter replaces the trivial commitment,
for com_W, com_KV, com_X, the boundaries of the cuts and the advice, each with its
zero padding proven or its real positions committed only, and with the opening of the
whole cache by every block chunk of the one-time phase.
Accepted when M5 and M6 pass with it, the one-time phase on the small case and at
N = 128, and when the proof sizes, the verifier times and the commitment share of
the prover time are measured, on a query at N = 128 and N = 1024 and on one chunk
of the one-time phase at N = 128, including the cost of opening the cache for one
query and for a batch of 16 queries. The larger runs wait for M8 (Section 0, test
budget).

**M8. Design review and cost tuning (2 weeks).** This milestone makes the scale
measurements which the test budget of Section 0 defers: the grids over N in
{128, 256, 512, 1024} and F in {10, 30} with three runs each, the full one-time
phase at N = 1024 and F = 30 on a cluster node (`scripts/prove_offline_rorqual.sbatch`)
and the fit of the constants of Section 8, all under WHIR, including the memory of
the block chunk at N = 1024 under WHIR. It also batches several queries in one proof,
to share the openings of com_W and com_KV, and reduces the number of sumcheck
messages, which are most of a WHIR proof. The decisions of Table 1c are
taken from these measurements and those of M5 to M7: the commit policy, the lookup grouping, the
cut set and the chunk size, the limb width, k, the exponential output format and the
padding. Each is set by its measured cost, with a fidelity run where the semantics
changes, and the thread count is tuned. The note re-estimates the cost model with
the measured constants, under the deferred arithmetisation, gives the crossover N of
`cost_model.md`, Table 4, with those constants, and records each decision with the
table that made it.

*Outcome.* Done (`m8.md`). Every cluster run completed and verified, on the M7 code.
A query under WHIR takes 4.5 to 9.3 s at 16 threads, a block chunk at N = 1024 and F
= 30 takes 78 s and 58 GB at 32 threads, and the whole one-time phase cut by blocks
1,039 s of prover for 202 MB. The constants are fitted per node type, the model
accounts for 71 to 86% of the largest proofs, and the crossover of phase A moves from
about 140 to about 300, which the deferral does and the fitted constants barely
change. The stacked LogUp trees and the unbatched leaves divide a query's proof by
2.1 to 2.4, and on a node a query is a quarter to a third faster and a batch of 8 queries takes 1.6 to 1.7 times less prover per query. The union bound of a whole proof is
computed from the graphs, 88.5 bits for the phase cut by blocks at the defaults. No
decision changes the v2 semantics, so no new fidelity run was made.

**M9. Preprocessing (3 weeks).** The fixed-point version of the float preprocessing of
`sanity.md`, Table 5, is specified and simulated in Python first, with its own
fidelity run, then added to the two statements: the one-time phase commits to the
per-feature statistics and the per-query phase derives the model inputs from the raw
test row, the statistics and the target code. Accepted when the statement of a query
starts from the raw row.

*Outcome.* Done (`m9.md`). The fixed-point preprocessing agrees with float on 99.964%
of the 109,836 test predictions of the 216 runs, against 99.959% for the float
preprocessing, and its model inputs differ from float-then-round in 0.13% of the cells,
by one unit (Tables 2 and 3). The labels are proven class codes with every class
present, and N ≤ 4096 is enforced, past which the grid would have to be coarser. A
query from its raw row costs 1.1 to 1.7% more proof and one more opening (Table 4),
and the preprocessing proof under a second and 0.6 MB at N = 1024 (Table 5).

**M10a. Hiding commitment, hidden weights, ensembling, write-up (2 to 3 weeks,
estimate).** M10 as first planned counted on the masked sumchecks of `p3-sumcheck`;
they mask only WHIR's internal sumcheck, while a query's proof sends some 50 to 60
thousand witness-derived values in the clear (the claims of every derived tensor,
the fraction-tree layers and the multiplicities). Zero-knowledge is therefore split
off to M11 (decided by the user, 2026-10-27), and M10a does what does not depend on
it. `HidingWhirPcs` behind a flag for com_KV, com_S, the advice and com_W, the
default proofs of M5 to M9 unchanged, and its cost measured; it is not
zero-knowledge until M11. The soundness side of hidden weights, under the statement
of Section 2, *hidden weights*: com_W hiding and recommitted with randomness, the
tables split into a public commitment the verifier recomputes, a setup proof which
range-checks every parameter to its declared width, and the bounds of Section 3.8,
item 3, re-derived from the declared widths with a range check restored at any site
they no longer cover. The option is a flag of `commit-params` and of both provers,
and public weights stay the default. Accepted when, with hidden weights, a query and
a chunk at N = 128 verify against a published com_W digest and its setup proofs; the
soundness tests of M5 to M9 pass under the option, and new ones reject a committed
parameter outside its width, a table commitment other than the recomputed one and
two views which disagree; and the note measures the cost of the hiding commitment
and of hidden weights against Tables 1 and 3 of `m8.md`. The ensemble of K members
which differ by permutations is K caches and K query proofs. The final note gathers
the prover times, memories, proof sizes and verifier times of both phases against N
and F, and positions them against zkLLM and zkGPT with the caveats of `zkllm.md` and
`zkgpt_report.md`, zero-knowledge pending M11.

*Outcome.* Done, without zero-knowledge (`m10.md`, `final.md`). Under the hiding
commitment a query's proof grows from 1.8 to 2.0 MB to 3.3 to 3.5 MB, and with hidden
weights to 3.9 to 4.2 MB, the prover within the noise of single runs and the verifier
at most 0.11 s slower (Table 1); the setup of hidden weights is about 10 s and 11 MB,
once (Table 3). With hidden weights, a query and a chunk at N = 128 verify against the
published digest and the setup proofs, the M5 to M9 tests pass under the option at a
width floor of 0 and of 24, and the new tests reject a parameter beyond its width, a
table commitment other than the remade one, two views which disagree and an embedding
beyond its restored clamp. An ensemble member is a preprocessing proof from the base
com_R, the group order as public wiring and the class map through the one-hot of M9,
a one-time phase against the shared com_W and a raw-row query, at the cost of the
training set's own preprocessing proof (Table 4).

**M11. Zero-knowledge (3 to 4 weeks, estimate).** Libra-style masking written in this
repository: each sumcheck gets a random mask polynomial of known sum, committed with
the advice so that no opening is added, each derived tensor's evaluations are
randomised by a term which vanishes on the hypercube so that every claim sent is
uniform, and the multiplicities are masked alike. It touches every sumcheck kernel
(zero-check, matrix product, Hadamard, fraction, tree, batching), the LogUp instance
and the claim manager, and raises the round degree by one: 20 to 40% more sumcheck
prover and one more coefficient per round (estimate). Under hidden weights it
covers com_W and its claims, and the views proof becomes a zero-knowledge proof
that the two views agree, or one view replaces the two. With hidden training data,
`com_S` is opened under the masks like `com_KV`, and the exponents of the schema are
fixed per dataset rather than fitted on the training rows, which they would
otherwise reveal to within a factor of 2. The encoding budget of repeated openings
(`m10.md`, *What M10a leaves to M11*) is settled by one of its three remedies, and the
measurements of `scripts/m10/submit.sh` are run on a node. Accepted with a simulator argument for
both statements, the proofs of M5 to M10a unchanged without the flag, and the cost
of zero-knowledge measured against Tables 1 and 3 of `m8.md`.

*Outcome.* Done (`m11.md`), with two changes of design accepted by the user on
2026-10-27. In place of Libra's masks in every kernel, every message of the plain
proof is sent under a one-time pad committed with the advice before any challenge,
the verifier runs the plain checks on the padded values, and one end phase proves
the resulting relations on the pads, with Libra's masks in its own sumchecks only;
no kernel's rounds change, and since m = y − p is fixed by the commitment, a pad
cannot rescue a wrong witness. In place of remedy 2, each published commitment
carries a tail of randomness sized for Q openings and their values, Q bound in its
digest and counted in a ledger, since an equality proof against the published
commitment would spend one of its openings per proof anyway. A masked query is 3.38
to 3.74 MB against 3.26 to 3.54 MB, its prover 6 to 38% slower and its verifier 0.05
to 0.11 s faster than under the hiding commitment of M10a (Table 1); a query at
N = 1024 and F = 30 is 95.7 bits and phase A cut by blocks 87.8 bits as unions. The
M5 to M10a tests pass masked, the default proofs hash as at M10a, and the masked
messages are checked uniform and, on a toy, linearly independent of the witness.
On a Fir node at 32 threads (`m11.md`, Table 6), the hiding commitment costs 5 to 10%
of a query's prover and none of block 3's at N = 1024, whose proof grows from 17.9 to
44.7 MB, and the masked proofs cost 1.8 to 2.7 times the hiding prover and 67.3 MB
for block 3, the end not scaling with threads.

## 8. What we measure

Every milestone reports the same quantities, so that the notes compose. For the
prover: wall-clock time, split between sumchecks, lookups and commitments, peak
memory and the number of committed field elements, each attributed per node type
and per site (Section 3.9). For the verifier: time and proof size. For the statement: the agreement with float is that of v1 by construction,
since the prover's integers are the model's integers, and it is reported once at
M0; the Rust model's bit-exactness with Python is re-checked at every milestone which
touches the model. The constants c_mm, c_lookup, c_range and c_mul of
`qtab.cost.CostParams` are estimated from the measurements of M2, M3 and M5, which
turns the unit cost model of `cost_model.md` into a predictive one.

## 9. Risks and open points

*The Plonky3 APIs.* The sumcheck and WHIR crates are at a 0.9 release candidate and
their interfaces may change. We pin the version, keep every use behind our own
traits in the `sumcheck` and `pcs` modules, and accept rewriting an adapter rather
than the project.

*Zero-knowledge is our own construction.* Only the commitment's hiding comes from
Plonky3 (`HidingWhirPcs`, eprint 2026/391); the masking of our sumcheck kernels, the
claims and the multiplicities is written here at M11, with its own simulator
argument, and is the part of the project most likely to hide a mistake. M11 pads
every message and proves the padded checks in an end phase (`m11.md`), reviewed
line by line against the plain checks and tested by distributional and linear-span
checks of the messages; the non-ZK proofs stay the default. *A published commitment
serves a bounded number of proofs.* Under `--zk` a published commitment hides Q
openings, Q bound in its digest and counted by the prover's ledger; past it the
commitment and the one-time phase built on it are remade. The ledger has no lock
between provers which run at once, and deleting it resets the counts.

*Memory of the one-time phase.* The 1 GB per instance of Section 3.3 was an
estimate; M6 measured 4 to 6 GB per (block, column) chunk and 28 GB of footprint per
block chunk at N = 1024 and F = 30, since the prover keeps every node's values until
the proof is done. Freeing a node once its claims are reduced, or streaming the
witness, is the fix; until then the column cut is the one which fits 16 GB. The cut
set is a parameter, and a column can be split over its heads if needed.

*The cost of the attention pairs.* Nothing in this plan reduces the number of pairs,
which is the term that dominates beyond N = 131 in the sumcheck model. The per-pair
cost in v1 is of about 5 committed values, 1 pair lookup, 7 range checks and 6
sumcheck terms. v2 brings it to 2 committed values, 1 pair lookup, 3 products and 2
range checks (Section 3.8), which is zkGPT's count of 1 exponential lookup and 2
range lookups per pair (`zkgpt_report.md`), and that is the point where this
project's numbers will be compared to its.

*The fidelity of v2.* The per-token rescale of the queries and keys is the one
deferral with a price, and k = 8 removes it on the 216 runs (Table 1d). If the
one-time phase turns out to be bound by its range checks, k = 4 saves 8% of it for
0.44 point of agreement; the graph supports both, since they differ by the width of
one remainder.

*Goldilocks margins.* The LayerNorm relations are the only ones near 2⁶⁰. If the M1
measurements show wider products than estimated, t is reduced from 31 to 28, which
changes the semantics and needs a fidelity run; `experiments.md` reports no
difference between the exact and the two-step Newton variants, so the margin exists.

*Non-power-of-two sizes.* The padding of Section 3.4 is simple but costs a third on
the token-wise layers. The split of the inner dimension and of the instance count
into powers of two removes it and is a contained change in the `poly` module.

*The commitment's cost and the composition of its soundness.* Under WHIR the prover
of a query or a chunk is about four times slower than under the trivial commitment,
three quarters of it in the commitment, and the peak memory of a chunk triples. A
round of the proof reaches 100 bits, but a one-time phase opens of the order of a
thousand stacks, so its union bound is of about 88 bits (`whir.md`); if a higher
bound is wanted, the grinding, the stack size and the regime of Table 1c are the
levers, and the Johnson bound, which would shrink the openings, is limited by the
128-bit extension. M8 sets a target for whole proofs and budgets the openings
against it, by raising the bits per WHIR term or by batching openings.

*Preprocessing and zero-knowledge* are the two parts of the statement which the
simulation did not settle, and they are last for that reason. Hiding the weights
also changes what the earlier soundness arguments may assume: the bounds of the
unclamped sites rest on the widths of the parameters, which become a proven claim
of the setup rather than a fact the verifier checks (Section 2). If the declared
widths give bounds above the field at some site, that site needs its range check
back under hidden weights, and the cost of a query or a chunk rises with it
(estimate: at most the share of the range checks in Table 6 of `m8.md`). Since M9, a proof says
that the logits follow from the raw rows, after the column selection, order and
recoding of the library (L1 to L3), which stay outside.

## 10. Decisions to take now

We recommend the following, which the milestones above assume:

1. Goldilocks with the quadratic extension, generic traits, no 31-bit field in the
   first version, and no 254-bit field (Section 3.8);
2. Tensor-level GKR with sumcheck reductions and LogUp-GKR lookups, written in this
   repository on Plonky3 primitives, not a circuit compiler;
3. The v1 semantics of Section 4 at M0 and M1, and the deferred semantics v2 of
   Section 3.8, at 99.96% agreement on the 216 runs, for the proofs from M5 on;
4. By default, the quotient of every rescale committed, remainders committed, the
   rest derived, as the commit policy of Section 3.9; no rescale on the attention
   pairs and no range check on the residual additions (Section 3.8);
5. The cut set of the one-time phase as a parameter, with the per-block cut as the
   development default and the single sweep measured on a cluster node;
6. A trivial commitment until M7, WHIR after, zero-knowledge at M11, with hidden
   weights as an option and public weights the default;
7. The float preprocessing outside the statement until M9, then in it in fixed point,
   L1 to L3 outside and N at most 4096;
8. The decisions of Table 1c are not taken now: each is a parameter with the default
   of the table, measured at M5 to M7 and decided at M8.

In the next note, `docs/semantics.md`, we fix the v1 configuration, give its
fidelity on the 216 runs and define the export format.
