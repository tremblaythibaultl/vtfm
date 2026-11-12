# Streamlining zktfm: a plan

This plan makes the crate small enough to understand line by line, without losing the
protocol of `final.md`. That protocol is: the setup with its views proof, the
preprocessing from raw rows, the one-time phase cut by blocks, queries and batches of
queries, WHIR, hidden weights and `--zk`.

It rests on a read of every file of `src/`, `tests/`, `examples/`, `benches/` and
`scripts/` at `22cf78c`. Every claim of dead or duplicated code was checked by grep.
Line counts are estimates from reading, not measurements.

## 1. Where the lines are

**Table 1: lines at `22cf78c`. "Tests" are the `#[cfg(test)]` modules inside `src/`.**

| Area | Lines | Of which tests | Main content |
|---|---|---|---|
| `poly`, `sumcheck` | 4,829 | 1,196 | layouts, tensors, the six drivers, their masked verifiers |
| `logup` | 2,128 | 448 | instances, range checks, tables, groupings |
| `pcs` | 3,480 | 885 | the trait, trivial, WHIR, hiding WHIR, a serde size counter |
| `gkr` | 6,424 | 1,326 | graph, prover/verifier, masked walk, cost, toy |
| `zk` | 2,155 | 137 | pads, symbolic forms, masked sumcheck, end phase |
| `model` | 2,578 | 378 | export loader, integer ops, forward pass, trace checks |
| `tabpfn` | 8,345 | 459 | setup, query, chunks, prep, hidden, ensembles |
| `main.rs` | 1,781 | 0 | CLI; 390 lines of bench, 280 of export checks |
| `tests/` | 5,788 | all | 67 tests, 37 of them `#[ignore]` |
| `scripts/`, `results/` | 1,519 / 386 files, 4.6 MB | | per-milestone measurement drivers and outputs |
| **Total `.rs`** | **37,620** | **10,617** | |

Comments are only about 10% of the lines, so trimming them is not where the gain lies.
The lines come from four sources:

1. **Modes built so that one milestone could measure or try something.** These were
   the candidates for removal of Section 3; Table 2a records which ones go and which
   stay:
   - commit policies and LogUp groupings;
   - `Narrow::Scaled`;
   - the column cut and the whole-phase cut;
   - ensembles;
   - queries from model inputs;
   - the v1 semantics;
   - hiding WHIR without `--zk`;
   - the microbenchmarks, the export checks, and the per-node cost attribution.
2. **Two copies of each verifier.** Every subprotocol has a plain verifier and a
   masked one (`verify_masked`): rounds, engine, hadamard, batch, fraction, matmul,
   tree, zerocheck, the LogUp instance, and the GKR walk. That is about 1,000 lines
   that check the same relations twice.
3. **Two arithmetisations of the model.** `gkr::toy` builds by hand, in 968 lines,
   the same attention, LayerNorm and MLP relations as `tabpfn::arith` and
   `tabpfn::advice`. The two can drift apart.
4. **Plumbing and copies within an area:**
   - generic `<F, EF>` where only Goldilocks exists;
   - ladders of public wrappers (`prove` → `prove_with` → `prove_batch`, and ten
     entry points in `tabpfn.rs`);
   - the `Settings` triple threaded through about 25 signatures;
   - five copies of `load()` in `tests/`;
   - helpers copied between the query and the chunk.

## 2. Rules for the work

- **The fingerprint is the safety net.** `examples/fingerprint.rs` hashes a default
  query and block 3. Phase 0 extends it to every proof kind. Each step is one of two
  classes:
  - **Class A (pure refactor):** the fingerprint is unchanged.
  - **Class B (intentional format change):** the commit message names the change, and
    the fingerprint is re-baselined in that same commit and nowhere else.
- **One step, one commit.** Each step:
  - leaves `cargo fmt --check`, `cargo clippy --all-targets -D warnings` and
    `cargo test` green;
  - keeps `cargo test` under 3 minutes;
  - runs the ignored tests of the touched area once;
  - runs the full ignored set once per phase, not per step (the test budget of
    `plan.md`, Section 0).
- **Delete before refactoring.** Phases 1 and 2 remove code before Phase 3 reshapes
  what is left, so that no effort goes into refactoring code that is about to go.
- **The invariants of Section 10 are a checklist.** Every Class B step and every step
  touching a verifier is checked against it in review.
- **Nothing is lost.** Before Phase 1, tag the current head (`m11-final`). Every
  removed mode stays reachable there, together with the scripts and results that
  measured it.

**The test budget, after Phase 1.** On `e57e53a` a plain `cargo test` took 11
minutes on the laptop (8 cores, 16 GB), 7 of them in the unit tests of the library.
The debug build was the cause: the field arithmetic, the hashing and above all the
grinding of WHIR ran unoptimised. We now build the dependencies at opt-level 3 in every
debug build (`[profile.dev.package."*"]`) and the crate's tests at opt-level 1
(`[profile.test]`), which keeps the debug assertions and the overflow checks. Four
tests ran the hiding WHIR at its default target for logic which does not depend on it:
`forged_ends_are_refused`, `hiding_open_and_reject`, `published_openings_are_counted`
and `hidden_setup_is_accepted`. They now run it at 40 bits with 4 bits of grinding.
The first three and `hiding_security_at_sizes` have since left with the hiding WHIR,
and `hidden_setup_is_accepted` and `hidden_query_and_chunk` with hidden weights.
`hiding_security_at_sizes` still checks the default parameters, and
`hidden_query_and_chunk` proves under them with `--ignored`. `mutations_are_rejected`
proves its mutations in parallel, and the model's small case checks two rows alone
instead of eight. No test is removed or newly ignored, and the fingerprint is
unchanged. A warm `cargo test` now takes about 20 s. A cold build takes about 140 s,
against 40 s before.

## 3. Decisions for the author

*Taken by the author on 2026-10-28.* The principle is to keep the versatility needed
to optimise later: the knobs that prove the same statement at another cost stay. The
decisions are:

**Table 2a: the decisions taken.**

| Group | Decisions | What happens |
|---|---|---|
| Removed | D3 (the groupings `PerSite`/`PerChunk` and the grouped API), D4 (`Narrow::Scaled`), D6 (ensembles) | Phase 2 removes them |
| Kept as they are | D2 (the commit policy: committed or reduced quotients, and the cut set), D5 (all three cuts), D7 (queries from model inputs), D8 (the v1 semantics), D12 (the hiding commitment and hidden weights without `--zk`), D13 (`limb_bits` and `Settings`, now policy and `limb_bits` only) | They stay; Phase 3 only refactors them |
| As recommended | D1 (the toy rebuilt through the real graph), D9 (one test of the cache and the logits; the rest of the model tooling removed), D10 (measurement tooling removed, `security_budget` to an example), D11 in its lighter form (keep the prover's time per node type, the breakdown of `m8.md`, Table 6, for later optimisation; drop the per-site attribution and the structural `qtab` counts), D14 (one verifier, option b), D15 (scripts and results archived under a tag) | Phases 2, 4 and 5 |

Table 2 below is the analysis that led to these decisions, kept for the record. Its
"Recommendation" column is superseded by Table 2a wherever they differ.

Each decision of Table 2 removes a feature. The recommendation is mine. "Bytes" says
whether the remaining proofs or digests change.

**Table 2: decisions.**

| # | Decision | Recommendation | Saves | What breaks | Bytes |
|---|---|---|---|---|---|
| D1 | The M4 toy (`gkr/toy.rs`, `prove-toy`, `tests/gkr.rs`) | Replace with a small synthetic `Params` run through the real query and chunk graphs (step 8.1); drop `prove-toy` | ~1,200 net | Nothing, if the replacement keeps fast end-to-end tests that need no export; `tests/hidden.rs` and `setup.rs:1191` move to the new fixture | none |
| D2 | Commit policies: quotients committed or reduced through, and a set of cut classes | Remove the cut set, which nothing uses. Keep one quotient mode: committed, which every published number and mutation test uses, or reduced, which M8 recommended for the one-time phase (Section 3.1) | ~160 src + 70 tests | m8 scripts; the other quotient mode | B: `Graph::describe` binds the policy |
| D3 | LogUp groupings `PerSite`/`PerChunk`, and the grouped API of `logup::group` | Remove (`plan.md:831`, `m8.md:556` already rule them out); the graph calls `instance::*` directly | ~190 + group API 120 | bench, `tests/logup.rs::groupings` | B: `LookupShape::describe` binds `#{chunk}` |
| D4 | `Narrow::Scaled` range checks | Remove; the graph always uses `OwnTable` | ~100 | `tests/logup.rs` exponential case | none |
| D5 | Cuts of the one-time phase | Remove `Cut::None` (whole). **Column: your call**: `final.md` cites it as the memory fallback (under 26 GB at N = 1024) | whole ~45 + 50; column ~245 src + 150 tests | whole: the 88.5-bit union bound of the whole phase, which can be computed from the block chunks; column: the claim in `final.md` | A, if the cut label `"block"` stays in `statement_digest` |
| D6 | Ensembles (`tabpfn/ensemble.rs`, the member parts of `prep.rs`, `tests/ensemble.rs`) | Your call (Section 3.1). TabPFN's default is 8 members, but `final.md` claims none and our members are only a partial model of TabPFN's | ~525 src + 270 tests | the proof that K members derive from one `com_R` | none for non-members |
| D7 | Queries from model inputs (`prove-online` without `--raw`) | Remove: the statement of `final.md` is the raw row. Tests move to the v2p exports | ~120 | `final.md` Table 1 was measured without `--raw` (raw adds 1–2% of proof) | none for raw queries |
| D8 | The v1 semantics | Remove the loader fallbacks, the v1 tests and the v1 default directory. Keep the `Formats` fields in the digest as checked constants | ~15 src + 135 tests | nothing proven: `arith.rs:88` already refuses v1 | A, if the digest encoding is kept |
| D9 | Model tooling: `check-export`, `check-model`, the width tables, the per-operation trace comparison (`CheckSink`, `TraceError`), the one-shot `forward`/`predict`, `SiteStats` | Middle ground: keep one test that checks the cache and the logits against the export; drop the rest. Drop `SiteStats` once D1 is done (the toy calibrates from it) | ~400 to 950 | bit-exactness against the Python per-operation trace, which is what `model.md` reports | none |
| D10 | Measurement tooling | Remove: the `bench` subcommand, `benches/`, `criterion`, `--cache-openings`, the `--csv` outputs, `million_terms`, `lookups_of_2_26`, `m8_full_cuts_under_whir`, the WHIR experiment tests (`security_cost`, `tables_cost`, `WhirParams.assumption`). Move `security_budget` and its helpers to `examples/security.rs`, since `final.md`'s bits come from it | ~1,300 | the m8–m11 summarise scripts, which are archived anyway | none |
| D11 | Per-node cost attribution (`gkr/cost.rs`, the category/site labels on nodes, `Builder::scope`, 44 `CostSheet` arguments, the structural `qtab` counts) | Keep one timer per phase (lookups, walk, openings, end) and drop the per-node and per-site attribution | ~500 | the per-category tables of `m8.md` | none |
| D12 | Hiding WHIR without `--zk` (the M10a mode, `--pcs whir-zk`), and `--hidden` without `--zk` | Make the hiding commitment the commitment of `--zk` only, and make `--hidden` require `--zk`: without masks, claims leak the weights anyway. Removes `without_masks`, `commit_seeded` and `masks: Option` | ~60 + CLI | the M10a measurements | none for `--zk` |
| D13 | `Settings` (policy, grouping, `limb_bits`) | After D2 and D3, make `limb_bits` a constant and delete `Settings` from about 25 signatures | ~100 | `--limb-bits` | none at the default |
| D14 | One verifier for plain and masked proofs | Do it last (step 8.2): (b) below | ~1,000 | none, if done right | B: plain proofs become a flat message stream |
| D15 | `scripts/`, `results/`, and the milestone notes `m8.md` to `m11.md` and `plan.md` | Tag, then remove `scripts/` and `results/` from `main`; move the milestone notes to `docs/history/`, and point the citations at the tag | 1,519 script lines, 4.6 MB | nothing | none |

For D14 there are three options:

- **(a)** keep both verifiers;
- **(b)** one verifier over a value domain: the plain verifier is the masked one with
  zero pads, checking each relation when it is recorded instead of in the end phase.
  The prover may keep p3-sumcheck's packing;
- **(c)** `--zk` only, so the plain path disappears entirely, at +6 to 38% prover and
  +0.1 to 0.6 MB per proof.

I recommend (b). (c) is the smallest code, but it makes every number of `final.md`
a masked number.

### 3.1 What each decision is about

The decisions fall into four kinds. **Statement** decisions change what a proof shows:
D6, D7, D8 and D12. **Performance alternatives** prove the same statement at another
cost: D2, D3, D4, D5 and D13. **Tooling** is code that measures or checks the prover
rather than proving: D1, D9, D10 and D11. **Structure** changes the code, not the
proofs: D14 and D15.

None of them is needed for the protocol of `final.md`. Three come closest to
mattering:

- D5, the column cut, for N above 1024;
- D6, ensembles, for faithfulness to TabPFN as it is used;
- D9, the trace checks, which tie the proven function to the measured fidelity.

**D1. The toy (M4).** One block of v2 in miniature:
- one deferred attention, LayerNorm, the MLP with a GELU table, and the residuals;
- random weights and its own tables, built in `gkr::toy` with its own copy of the
  arithmetisation;
- two sizes: a small one, 3 groups of 5 tokens with limbs of 12 bits, so that every
  axis is padded and every range check has several limbs; and an acceptance one of
  2¹² tokens.

It was built to accept the graph prover before the real model was wired in (M5).
Today it is the only end-to-end proof that needs no export, so it is the only one
that runs in plain `cargo test` and in CI. Its cost is a second arithmetisation which
nothing keeps equal to `tabpfn::arith`.

*Verdict:* test infrastructure, meaningful, not part of the protocol. Keep the
coverage and drop the copy: a small synthetic `Params` through the real graphs, step
8.1. With D13, that fixture must still produce values wider than 20 bits, or keep
`limb_bits` as a test parameter, so that the fast tests exercise multi-limb range
checks.

**D2. The commit policy (M4, decided at M8).** Every rescale `y = ⌊acc / 2^s⌋` needs
a remainder `r`, range-checked, and a quotient `q`. There are two ways to give `q`:

- *Committed* (the default): `q` is advice and a zero-check proves
  `acc = 2^s q + r`.
- *Reduced through*: `q` is the linear expression `(acc − r) / 2^s`. Nothing is
  committed for it, and claims on `q` pass through to `acc` and `r`.

The `cut` set additionally commits whole classes of derived tensors, e.g. the residual
stream inside a chunk. It was the generalisation of the cuts of Section 3.6 of
`plan.md`, so that M8 could measure the choices instead of arguing them.

M8 measured them (`m8.md`, Tables 5 and 14):

- reduced quotients make a block chunk's proof 7% smaller and use 5% less memory at
  the same time, and change a query by 1.5%. M8 recommended them for the one-time
  phase;
- the cut set gains nothing: the stream cut adds 262,144 committed entries to the
  toy.

But the code default stayed committed, and every published run used it: the full
phase of M8, M10 and M11.

*Verdict:* a performance alternative. Drop the cut set. For the quotients, keeping
only *committed* changes no published number and keeps the mutation tests of M4 to M7
as they are. Keeping only *reduced* takes M8's 7%, at the price of re-measuring and
reworking those tests. My recommendation is committed only, with the 7% recorded as a
known lever.

**D3. The LogUp grouping (M3, decided at M8).** All the lookups of a proof into one
table can be proven as one instance (per table), one per site, or one per chunk. An
instance pays the tree over its table once, so more instances mean more table-side
work.

- Per site was ruled out at M5: 28.4 s and 4.6 GB for a query, and on the toy 130 MB
  against 45 MB of proof.
- Per chunk is identical to per table, since a proof is one chunk (`m8.md`, Table 15).

*Verdict:* an experiment whose answer is known. Remove. The grouped API of
`logup::group`, used only by the bench and its own tests, goes with it.

**D4. `Narrow::Scaled` (M3).** A value of `w < 20` bits can be range-checked by
looking up `v · 2^(20 − w)` in the shared table of 20 bits. That is *scaled*, the
plan's original idea. The alternative is to look up `v` itself in a table of exactly
`w` bits, *own table*.

M3 found the scaled lookup unsound in general: `v = 2^(−(20 − w)) mod p` passes it.
It is sound only where another relation already bounds `v`. So own table became the
default, and the graph never uses scaled. Its only gain is saving the `2^w` rows of a
small table.

*Verdict:* an unused footgun. Remove.

**D5. The cuts of the one-time phase (M6, decided at M8).** All three cuts prove the
same statement, `KV = PhaseA(W, X)`. They differ in how it is split into independent
proofs.

**Table 2b: the cuts at N = 1024 and F = 30 (`m8.md`, Table 4).**

| Cut | Chunks | Prover, summed | Proof | Peak memory | Verdict of M8 |
|---|---|---|---|---|---|
| By blocks | 12 | 1,039 s | 202 MB | 60 GB per chunk | the default |
| By columns | 199 | 1,560 s | 536 MB | 26 GB per task; 2 minutes on 25 tasks | "on nodes of less than 64 GB or for wide parallelism" |
| None (single sweep) | 1 | 1,689 s | 186 MB | 544 GB | "not used" |

The column cut matters for scale. A block chunk would need about 230 GB at N = 2048
(estimate), so beyond N = 1024 the column cut is the only way to run on ordinary
nodes, up to the N ≤ 4096 bound of M9. It costs about 400 lines, including its tests.

*Verdict:* the single sweep is a dead end; remove it. The column cut is meaningful
only if you intend to claim or run N > 1024, or small-node deployment. Otherwise it is
recorded in the tag with its numbers, and `final.md`'s one sentence on it cites them.

**D6. Ensembles (M10a).** TabPFN v2 by default predicts with an ensemble of 8
members. Each member is a forward pass on a differently prepared copy of the data,
and their class probabilities are averaged (`quantization_experiments/docs/
cost_model.md`, C5). The code proves a restricted version:

- a member permutes the feature groups and the classes of the raw training rows;
- its preprocessing proof shows that its `com_X` and `com_S` are those of the
  permuted rows of the one trusted `com_R`;
- its one-time phase and its queries run against the shared `com_W`;
- the verifier sums the members' logits.

What the code adds beyond "K independent proofs" is that binding: a dishonest prover
cannot present members built from different training data.

Two caveats limit what it shows:

- the 99.96% fidelity was measured with one estimator;
- the members average logits, not probabilities, and do not reproduce TabPFN's
  per-member preprocessing.

*Verdict:* a meaningful statement extension, but not one `final.md` claims, and only
a partial model of TabPFN's ensembling. Keep it if the paper is to say "TabPFN as
deployed, with ensembling"; otherwise remove it. Without it, K members can still be
proven as K independent instances, without the cross-member binding.

**D7. Queries from model inputs (M5, superseded at M9).** At M5 a query's public
input was the model input `x`, already preprocessed (standardised, encoded). This
assumes the verifier ran the preprocessing, which needs the training set's statistics
(means, scales, target codes): data the training set's owner holds.

M9 made the query start from the raw row. The statistics are committed as `com_S`,
proven to come from `com_R` by the preprocessing proof, and the graph derives `x`
inside the proof, for 1–2% more proof. `final.md` states the raw-row statement;
`m9.md` calls the CLI's non-raw path, and `--raw` without the prep proof, benchmark
shortcuts.

*Verdict:* a weaker, superseded statement. Remove. The cost is that Table 1 of
`final.md` was measured on it, and the tests on v2 exports move to the v2p exports.

**D8. The v1 semantics (M0–M1).** v1 is the first integer semantics:

- the attention divides inside the softmax;
- scores have 4 fractional bits;
- 99.92% fidelity.

v2 defers the division and the rescales (plan, Section 3.8): 99.96% fidelity and far
cheaper to prove. Only v2 is proven: `arith.rs:88` refuses v1. v1 survives in the
loader and the model so that M1's v1 traces keep passing.

*Verdict:* history. Remove. Keep the `Formats` fields in the digest as checked
constants, so that `com_W` does not change.

**D9. The model's checks (M0–M1).** The proof shows that the logits are those of the
*Rust* integer model. The fidelity, 99.96%, was measured on the *Python* integer
simulation. What ties the two together is:

- `check-model` running the Rust model on the exported runs and comparing *every
  operation's output* with the Python trace, bit for bit;
- `check-export`, a loader sanity check;
- the width table, which reports how wide every site gets and drove the choice of
  clamps and limbs;
- the one-shot `forward`/`predict`.

All of this is how M1 was accepted.

The proof tests already compare the cache and the logits with the export on the runs
they prove, which keeps the tie at the outputs. The per-operation trace mostly helps
in locating a disagreement.

*Verdict:* meaningful evidence, but evidence you already have. Keep one test, the
Rust model against the export's cache and logits on every run, and drop the rest. The
per-operation comparison stays in the tag, should the semantics ever change.

**D10. Measurement tooling (M2–M8).**
- The `bench` subcommand: microbenchmarks of each sumcheck driver and LogUp at 2²⁰ to
  2²⁶, which sized the drivers before the model existed.
- `--cache-openings`: an M8 question.
- The CSV outputs that fed the summarise scripts.
- The 2²⁰ and 2²⁶ ignored tests, and the WHIR parameter experiments
  (`security_cost`, `tables_cost`, the Johnson/capacity choice), which decided
  `whir.md`'s parameters.

*Verdict:* tooling of decisions already taken; remove. The exception is
`security_budget`: it computes the union-bound bits that `final.md` states (96.0
bits for a query and so on). It is the source of a claim of the paper, so it becomes
an example.

**D11. Cost attribution (M4).** Every node, constraint and site carries a category
and a site name. The prover times each and counts:

- sumcheck terms;
- committed entries;
- lookups;
- limbs.

This produces the per-category tables of `m8.md` (Table 6) and the constants of the
cost model in the CSV shape of `qtab/cost.py` (plan, Section 3.9). It reaches 44
call sites and every node of the graph.

*Verdict:* research instrumentation whose questions are answered: the openings are
about half of the prover and the range checks a fifth. Keep per-phase timers, which
is what the reports print. For future profiling, e.g. of the end phase that `m11.md`
leaves, a sampling profiler on the binary gives more than the sheet did.

**D12. The hiding commitment and hidden weights without `--zk` (M10a).** M10a added:

- a hiding WHIR (`--pcs whir-zk`);
- hidden weights (`--hidden`): `com_W` hiding, the declared widths bound in the
  digest, and a setup proof that each parameter fits its width.

`m10.md` itself says that without M11's masks neither hides anything a claim reaches:
every claim and sumcheck message is sent in the clear and is a function of the
witness, weights included. Since M11, `--zk` uses the hiding commitment and makes the
proofs zero-knowledge. So the M10a combinations, hiding WHIR or hidden weights
without `--zk`, cost the hiding commitment's half megabyte per opening and buy no
privacy.

*Verdict:* an intermediate step. Make the hiding commitment the commitment of `--zk`,
and let `--hidden` require `--zk`. The soundness side of hidden weights (widths, the
setup proof, re-derived bounds) stays in full.

**D13. `limb_bits` and `Settings`.** Range checks split wide values into limbs of
`limb_bits` bits. 20 bits was measured fastest everywhere: by 15 to 40% in a chunk
against 16 and 12 (`m8.md`, Table 5). `Settings` bundles `limb_bits` with the policy
(D2) and the grouping (D3).

*Verdict:* settled. Make 20 a constant and delete `Settings`, with the caveat of D1
about the tests.

**D14. One verifier.** M11 masks a proof by sending every message under a one-time
pad, and the verifier plays the plain verifier on symbolic forms of the pads,
recording each check as a relation proven at the end. `m11.md` says it directly:
"each kernel has its masked verifier beside its plain one, which follows the plain
checks line by line".

So every check of the protocol is written twice, about 1,000 lines. Option (b) keeps
only the form-based verifier and evaluates its relations at once when the pads are
zero. Then there is one verifier to read and to trust.

*Verdict:* structure, and the largest single simplification. It is soundness-critical,
hence last.

**D15. Scripts, results and milestone notes.** These are the measurement drivers and
outputs of M2 to M11 (SLURM scripts, printouts, CSVs), and the notes that narrate each
milestone. The notes are the record behind `final.md`'s numbers and must stay
reachable, but they are not code.

*Verdict:* archive under a tag. Keep `final.md` and the design notes on `main`, and
point the citations at the tag.

## 4. Phase 0: the safety net

1. Tag `22cf78c` as `m11-final`.
2. Extend `examples/fingerprint.rs` to print one digest per proof kind on one thread:
   - the setup views proof;
   - the preprocessing proof of cmc at N = 128;
   - a raw query and a batch of 2;
   - block 3;
   - under `--zk` with a fixed key: a query, a block, and a query with hidden weights.

   Masked proofs are made deterministic by the one seam through which every fresh
   randomness of a prover passes, `pcs::hiding::os_seed`. Under the `test-hooks`
   feature only, the example sets a label (`fingerprint_label`) and `os_seed`
   returns BLAKE2s(label, count). The example also covers the knobs Table 2a keeps:
   - the reduced quotients;
   - `limb_bits` = 16;
   - a column chunk;
   - the trivial commitment;
   - hidden weights without `--zk`.

   It uses a fresh key and ledger directory under `target/fingerprint/` on each run,
   and hashes `Proof.zk` with the rest of the proof. Run it with
   `cargo run --release --example fingerprint --features test-hooks`.
3. Record the digests in `examples/fingerprint.txt`, which is committed: a Class B
   commit re-baselines it in the same commit. Record the list of tests and the
   wall-clock time of `cargo test` in the report of the phase.
4. CI: add `cargo clippy --all-targets --features test-hooks -- -D warnings`. Until
   now the `ZKTFM_ZK=1` code paths and the masked fingerprint were never built in
   CI.

## 5. Phase 1: dead and test-only code (Class A)

These need no decision: nothing outside tests uses them, or nothing uses them at all.

**`poly`, `sumcheck`:**
- `Tensor::lift` (tensor.rs:313);
- `Transcript::observe_bases` (transcript.rs:36);
- `MatmulShape::output` (matmul.rs:150);
- the re-export of `Projection` (poly.rs:32);
- `FractionProver`'s `var` argument, always 0 (rounds.rs:316, fraction.rs:188);
- reduce multi-axis `Tensor::restrict` to the one axis matmul binds (tensor.rs:137–180);
- move into test modules: `instance_rounds`/`contract_rounds`, `TripleProver::sum`,
  `FractionProver::sum`, `zerocheck::combine`, `ProductTree::with_leaf` and
  `FractionTree::with_leaf`.

**The relabeling API of M2** (layout.rs:170–176, 309–392; tensor.rs:204–276):
- `reshape`, `split_axis`, `merge_axes`, `rename_axis`, `transpose_copy`,
  `check_relabel`. The graph relabels on its own; only `same_real_positions` and
  `permuted` are used.
- It goes with `tests/sumcheck.rs`, which chains the drivers by hand "as M4 will" and
  is superseded by the GKR tests. About 470 lines with that file.

**`logup`, `pcs`:**
- `RangeCheck::lookups` (range.rs:173);
- `Stacks::physical_point` (pcs.rs:124);
- `Stacks::add_claim`, which merges into `add_claim_on`;
- `type Unused` (size.rs:200);
- `InstanceProof::is_empty`, which always returns `false`;
- `LogupProof::len`/`is_empty`;
- make `Pcs::recomputable` non-`Option`;
- gate the tamper closure of `prove_leaves` (instance.rs:588) behind `cfg(test)`.

**`gkr`, `zk`:**
- `Graph::table_columns`;
- the re-export of `CSV_HEADER`;
- `GkrError::Witness`, after D1;
- `ZKTFM_ZK_CHECK` and `finish::check_book` (gkr/zk.rs:578, finish.rs:934), an
  undocumented debug aid;
- `Masked::used`;
- `Sym::is_constant`;
- the `masked::prove`/`verify` wrappers;
- make the internals of `finish.rs` private (`SLACK_ROWS`, `splits`, `pad_count` and
  so on);
- gate `Witness::mutated` behind `test-hooks`.

**`tabpfn`, `model`:**
- `tabpfn::proof_size` (tabpfn.rs:760);
- `advice::merge`;
- inline `prove_witnesses`;
- the second comparison of the logits with the export (tabpfn.rs:460, after
  advice.rs:449);
- `DigestSink`;
- make the single-use `pub` items private;
- move behind `test-hooks` the four test entry points that bypass checks:
  `ComW::assume_consistent`, `commit_params_as_given`, `Commitments::placeholder` and
  `Offline::recommit`.

**Stale text:**
- the `main.rs` header ("At M7");
- `results/p2_cost.csv`, which is not in this repo (main.rs:112,159,236;
  cost.rs:7; graph.rs:19);
- "until M8", "as before M8", "left to M4" and the like (group.rs:23, range.rs:36,
  instance.rs:28, matmul.rs:20, batch.rs:4, fraction.rs:2, trivial.rs:6, pcs.rs:3);
- the misplaced doc line at instance.rs:243.

The phase saves about 900 lines.

## 6. Phase 2: removals decided in Section 3

The order is chosen so that each removal frees the next:

1. **D10, measurement tooling.**
   - Remove the `bench` subcommand, `benches/` and `criterion`, `--cache-openings`,
     the `--csv` outputs, the 2²⁰ and 2²⁶ ignored tests, `m8_full_cuts_under_whir`,
     and the WHIR experiment tests with `WhirParams.assumption`.
   - Move `security_budget` and the helpers it alone uses (`security`, `stack_vars`,
     `with_security`) to `examples/security.rs`. It still covers the whole-phase
     bound, since the single sweep stays (D5).
   - This frees `Restricted`'s public fields and `rename_axis` for Phase 3.
2. **D9, model tooling.**
   - Remove `check-export`, `check-model` and the width table; `CheckSink`,
     `TraceError`, `ModelError::Trace` and `CheckError::Trace`, since `record` can no
     longer fail; the trace fields of `Run`; and the one-shot `forward`/`predict`.
   - Keep one test that runs the integer model on every exported run, v1 and v2 (D8
     keeps v1), and compares the cache and the logits with the export.
   - `SiteStats` stays until step 8.1, because the toy calibrates from it.
3. **D6, ensembles.**
   - Remove `tabpfn/ensemble.rs`, `tests/ensemble.rs`, and the member parts of
     `prep.rs`: `Schema` order, relabel and member, the raw-tensor permutation, the
     permutation and relabelling in `prep_graph`, and `verify_member`.
   - Remove `Prep.meta.order/relabel` from the loader if the exports allow it.
   - Class A: a non-member's bytes never included the member fields.
4. **D3, groupings, and D4, `Narrow::Scaled`.**
   - Remove `Grouping`, the key and name logic of `group.rs`, `LookupShape.chunk` and
     `in_chunk`, and the grouped API (`logup::{prove, verify, multiplicities}` and
     `LogupProof`).
   - Rewrite `tests/logup.rs::prove_and_check` as a loop over `instance::prove`.
   - `Settings` keeps the policy and `limb_bits`; `--grouping` goes from the CLI.
   - Remove `Narrow` itself, and `scale(k)` becomes 1.
   - Class B: `LookupShape::describe` binds `#{chunk}`. Re-baseline the fingerprint
     once, at the end of this step.
5. **D11, cost attribution, the lighter form.**
   - Keep the prover's time per node type (open, range, commit, multiplicity and
     limbs, batch, table, lookup, the rest), i.e. `m8.md`, Table 6, so that later
     optimisation can still see where the time goes.
   - Remove the per-site attribution: the `site` fields, `Builder::scope` if nothing
     else needs it, and the per-site sheet.
   - Remove the structural `qtab` counts (`graph.counts` and the `Cost{}` fields of
     `Builder`) and the CSV shape of `qtab/cost.py`.
   - Class A. Saves about 100 lines instead of about 500.

Kept, so not in this phase: the commit policy with its cut set (D2), the three cuts
(D5), queries from model inputs (D7), v1 (D8), the M10a modes (D12) and `limb_bits`
(D13). Phase 3 refactors them like the rest.

This phase saves about 3,200 lines.

## 7. Phase 3: refactors (Class A)

Bottom-up, one module per commit or two.

### 7.1 Concrete fields

Drop the `<F, EF>` generics and the `TranscriptField`/`ExtensionField` bounds:

- in `sumcheck`, `logup` and `gkr`, and in the `Pcs` trait;
- remove the 40 turbofish `::<F, EF, _>` sites;
- keep `Transcript` as a trait only if the masked transcript needs it.

There is one instantiation today. Saves about 150 lines, and every signature becomes
readable.

### 7.2 `sumcheck`

- `Claim<V>` with `point: Vec<EF>` and `value: V`, so that `SClaim = Claim<Sym>`. The
  shapes' `check` and `claims` then serve both verifiers (zk/sym.rs:179; hadamard.rs,
  tree.rs, fraction.rs, batch.rs, matmul.rs:408–457).
- One `verify_rounds` for the four cubic verifiers. One masked round loop for
  `engine::verify_masked_rounds` and `rounds::verify_masked`.
- `lagrange3` becomes `zk::masked::lagrange(3, ·)`. `reduce_sum` and
  `reduce_sum_masked` become one function.
- Smaller items:
  - one helper for the proof lengths;
  - merge the `Pair` arms of `TripleProver`;
  - merge the shared part of matmul's two verifiers;
  - store the axis index in `ProductTree`;
  - remove the `Reduced` aliases in `sumcheck` and `logup`.
- Merge the `Pair`/`Triple` provers of `zk/masked.rs:66–170` with `rounds`.

Saves about 350.

### 7.3 `logup`, `pcs`

- `TrivialPcs { masked: bool }` replaces `MaskedTrivial` (trivial.rs:292–395). The
  global `masks_on()` switch, which `ZkWhirPcs::new` also reads (hiding.rs:118),
  becomes a field set by `tests/common`. The `test-hooks` feature then holds only the
  forging provers, the test entry points of Phase 1, and the fingerprint's seed
  (Phase 0), so it stays.
- WHIR and hiding WHIR share the following, through a generic `StackOpening<W>` or a
  `StackScheme`:
  - the constructor and the Merkle setup;
  - `observe`;
  - `commitment_bytes`/`opening_bytes`;
  - deriving the members;
  - turning a stack into a tensor;
  - the opening structs and their `Debug`.

  The hiding opening's `observe_commitment` and its `evals == [value]` check stay.
- The `Pcs` trait: one `commit(members, role, tag: Option<&str>)` replaces `commit`,
  `commit_tagged` and `masked_commit`. Merge `Plan::new`/`with_min`/`with_tail`.
- Move `Stacks`/`StackSlot`/`Role` (pcs.rs:69–249, M11 machinery) next to their
  users. Move the ledger file I/O of `take_opening` into its own type.
- Keep `size.rs`. Replacing it with `bincode::serialized_size` would save 210 lines
  but add a dependency for a byte count.

Saves about 300.

### 7.4 `gkr`

- One `bind_and_commit` helper for the statement setup, which is the same in
  proof.rs:739–814 and zk.rs:394–459 (`diff` shows only the types differ). Use
  `commit_statement` on both paths.
- `Claims`/`SClaims` become generic over the claim type. One helper for "every
  committed tensor was reached" and the routing of kept claims (proof.rs:1396–1459,
  zk.rs:310–348). One helper for the `Com`/`Hidden` list in zk.rs (prover and
  verifier).
- The plain openings treat the advice as the last group (proof.rs:894–940).
- One `prove(pcs, graph, &[witness], known, public)` and one `verify`, instead of the
  `prove`/`prove_with`/`prove_batch`/`prove_bound` and `verify`/`verify_batch`
  ladders.
- `Proof` becomes an enum `Plain { steps, openings } | Masked(..)`, which removes the
  check at zk.rs:622–631. The masked prover stops building a `Vec<Step>` only to
  discard it.
- Split `prove_bound`, `prove_part` and `verify_part` (about 220 lines each) into one
  function per edge kind plus the constraint loop. Make the `sources` loop over
  statements (proof.rs:809, 1363; zk.rs:454, 618) say that it validates every
  statement.
- Tests: parameterize `three_consumers` and `rescaled_layer` over the PCS instead of
  copying them in zk.rs.

Saves about 350.

### 7.5 `zk`

- `EndForge` defined once, with `Default` meaning honest and no `cfg` (finish.rs:545–600).
- One `observe_claim` shared by `Masked` and `zk::observe_claim`.
- Split `finish::run` (225 lines) into its four phases: the products, the split
  stacks, the pads' stack and the last masks.

Saves about 60.

### 7.6 `tabpfn`

- **One prover and one verifier.** One `prove(…, stats: Option<&com_S>, rows)`, one
  `prove_witnesses` and one `verify` replace the ten entry points of
  tabpfn.rs:347–758. `stats` is `None` for a query from model inputs, which D7 keeps.
  One `QueryGraph::build` replaces `graph`/`graph_from`/`build_from`.
- **`Settings` passed whole.** Pass `&Settings` instead of unpacking it into
  `(policy.clone(), limb_bits, grouping)` before every builder call (tabpfn.rs:255,
  offline.rs:236).
- **Small helpers instead of copies:**
  - `QueryDims::of_run`, which removes two `train_dims` and four inline copies;
  - one `n_target`;
  - one cache layout;
  - one column selection;
  - one helper for "`Committed` and its digest" for `com_KV`/`com_X`/`com_S`/`com_R`;
  - one com_W digest check (four copies);
  - one `Report` instead of `ProveReport`/`ChunkReport`/`PrepReport`;
  - one public-values helper.
- **Query and chunk share the model's code:**
  - one advice function for the feature attention and one for the item tail, with the
    token axes as a parameter (advice.rs:509–675 against chunk_advice.rs:232–423);
  - one item tail in the graph (query.rs:221 against chunk.rs:598);
  - a `lin(site, x, tok)` helper for the 14 calls of `Arith::linear` with the same
    flags.
- **The setup:**
  - fewer `Commitments` accessors (`groups`/`known` and the like) and constructors;
  - one `ComW::verified` with `widths: Option`;
  - the hidden layout named instead of index arithmetic (`whole: usize`,
    `commitments.get(1)`);
  - `ViewsProof` as an enum, with the partition check written once;
  - one `Trusted` verifier state instead of five structs.
- Split `row_witness` (295 lines) and `prep_graph` (269) along the scopes they already
  mark.

Saves about 650.

### 7.7 `main.rs`

- Clap `#[command(flatten)]` for the shared flags and `ValueEnum` for the PCS and the
  cut. This removes `parse_policy` and the destructuring in `main` (`parse_grouping`
  went in Phase 2).
- One `load(dir, run, hidden)` and one `report(...)`.
- `ViewsProof::size` moves into the library.
- One "verifier's params without weights" function, shared with `tests/common`. There
  are three copies today, including the exact copy at `tests/hidden.rs:498`.

After Phase 2 this leaves about 500 lines.

### 7.8 `tests/`

Shared fixtures in `tests/common`:

- `load(dir, run)` (5 copies);
- `rejected_at` (4);
- `refused_at_opening` (8);
- `forged_query` (2);
- `query_setup` (11);
- `assert_same_state` (12);
- a table-driven `check_mutations(graph, given, cases, verdict)` for the mutation
  loops of gkr, tabpfn, offline and prep.

One test helper for `ext`/`point`, which is redefined in 9 in-file test modules.

Saves about 300.

## 8. Phase 4: structural changes

### 8.1 The toy rebuilt through the real graph (D1)

A small synthetic `Params` is generated in code:

- one block;
- small widths;
- calibrated like the toy's `params()`, which can be kept as about 220 lines of test
  support.

It is proven through `tabpfn::QueryGraph` and the block chunk. This keeps fast
end-to-end tests that need no export, under plain `cargo test` and in CI, including:

- `padded_advice_is_rejected`;
- `small_toy_under_whir`;
- the hidden-weight tests of `tests/hidden.rs`;
- the tests of the commit policies (`commit_policies`, `every_class_can_be_cut`),
  which D2 keeps;
- the mutation test under limbs of 12 bits, so that the fast tests still exercise
  range checks of several limbs. D13 keeps `limb_bits`, so this needs no special
  test hook.

It deletes the second arithmetisation (toy.rs:477–945). `SiteStats` and the rest of
D9 can go after this step. `prove-toy` goes with it; its policy and limb measurements
can be made with `prove-online` and `prove-offline`, which keep `--policy` and
`--limb-bits`.

### 8.2 One verifier (D14, option b)

This step is done last, because it is soundness-critical and touches every
subprotocol. The verifier of each driver and of the GKR walk becomes the form-based
one of `zk` (`walk`, `walk_part`, `verify_masked`). In a plain proof:

- every pad is zero;
- every relation recorded in the book is checked at once, as a value;
- the opening claims go to `pcs.verify` in the same order as now.

This deletes the plain `verify` of every driver, the `verify` of `logup::instance`,
`verify_lookups`/`verify_part` (proof.rs:1464–1739), and `Step`.

The plain proof becomes a flat message stream, like the masked one. The prover can
keep p3-sumcheck's packing for the round polynomials. Only the transcript adapters of
the verifier change. That is Class B for every plain proof.

The work goes in this order:

1. Do the drivers one at a time, each with its existing soundness tests.
2. Then the LogUp instance.
3. Then the walk.
4. Re-run the mutation tests of `tabpfn`, `offline` and `prep` under both modes.
5. Measure a query at N = 1024 against Table 1 of `final.md` before committing. No
   more than +5% of prover or verifier is acceptable.

This saves about 1,000 lines, and halves what has to be understood about
verification.

## 9. Phase 5: repository and documents

- **D15.** Tag, then remove `scripts/` and `results/` from `main`, and move
  `plan.md` and `m8.md` to `m11.md` to `docs/history/`.
- **The citations.** Update those in `final.md` (for example `scripts/m10/submit.sh`
  at final.md:177), `gkr.md`, `tabpfn.md` and `semantics.md`, to point at the tag.
- **The README.** It lists about 50 commands, most of which go. It should list:
  - the four subcommands left: `commit-params`, `prove-prep`, `prove-offline` and
    `prove-online`;
  - their options: `--zk`, `--hidden`, `--batch` and `--raw`;
  - the knobs kept for optimisation: `--policy`, `--cut`, `--limb-bits` and
    `--pcs whir-zk`.
- **Module headers.** Shorten each to a pointer into its `docs/*.md` note. Several
  restate the note at length (instance.rs:1–33, range.rs:1–28, whir.rs:1–34,
  hiding.rs:1–45, finish.rs:1–24). Remove the milestone tags.

## 10. Invariants every step must keep

These come from the six reads. Any step that touches them is Class B or is wrong.

1. **The digest of com_W** (`setup.rs:113` `digest_of`, `params_label`, `metadata`):
   - the length-prefixed fields;
   - the hidden `weight_bits` substitution (356–359);
   - the `width` lines (376–381);
   - the `Formats` fields (327–338);
   - `masked_scheme`/`with_scheme`.
2. **The statement binding** (proof.rs:546–573), in this order:
   - the graph digest;
   - `pcs.describe`;
   - the number of groups, then for each group its members' digest and its
     commitment;
   - the number of statements, then the values and output digests of each;
   - then the advice commitment.
3. **The digests of a query** (tabpfn.rs:528): com_W, then com_KV, then com_S,
   observed before any challenge on both sides.
4. **The order of a walk:**
   - every LogUp instance of every witness first;
   - the multiplicity shares when k > 1, their sum checked before they are observed;
   - then, per witness, the zero-checks and products in constraint order, then the
     output points, then the reverse sweep;
   - batching only when a node has more than one claim;
   - committed non-derived nodes keep their claims unbatched;
   - masks are evaluated, not batched;
   - matmul group values are sent before their sumchecks.
5. **Each driver's transcript:**
   - `observe_claim` binds the value in plain mode, but not under `--zk`;
   - matmul and batch carry their final values, while hadamard, zerocheck, tree and
     fraction send them;
   - zerocheck samples ρ first;
   - fraction: claims, λ, rounds, 4 values, μ;
   - tree: claim, rounds, 2 values, μ;
   - batch: claims, then one λ per claim;
   - the plain rounds go through p3's adapters, which absorb a domain separator from
     the shape;
   - the round messages are `[h(0), h(∞)]` in the zk engine and `[h(0), h(2), h(3)]`
     in the cubic drivers.
6. **The openings:**
   - groups in order, advice last, claims in order;
   - the hiding opening observes its root inside the opening and checks
     `evals == [value]`;
   - the trivial commitment checks zero padding explicitly (trivial.rs:412–418), the
     counterpart of WHIR committing only the real positions.
7. **The verifier's refusals:**
   - `Claims::add` refuses passed nodes and wrong arities;
   - `check_empty`;
   - "steps left" and `zk.done()`;
   - the reached-commitment check;
   - in `sources`: a commitment made twice, a mismatched layout or zero-padding, and
     public values that are nonzero off their real positions;
   - every length check.
8. **The zero-knowledge part:**
   - the counting walk gives the same count and book as the reading walk
     (gkr/zk.rs:536, 480, 651);
   - the plan walk runs on its own transcript, and `t.fork()` comes after the advice
     commitment;
   - pads come before masks in the hidden member, which is appended last;
   - `plan`'s bounds and capacity check;
   - `run`'s three verifier checks, `rec.done()` and the count of openings;
   - `sample_masks` zeroes the coefficients past d;
   - the `n == 0` case of `verify_hidden`.
9. **The one-time phase:**
   - `statement_digest` binds the cut and the boundaries;
   - each chunk observes the statement, then its label;
   - the prover's `known` list (offline.rs:390) is in the order of the verifier's
     groups (544–558);
   - prep commits com_R, then com_X, then com_S;
   - the range checks of com_X (chunk.rs:242);
   - `bind_cache` zeroes the other columns of the last block (chunk.rs:502).
10. **Hidden weights:**
    - `Arith::new` refuses widths whose rescales could reach the field (arith.rs:121);
    - `embed_checked` keeps the embedding's range check;
    - the tables of com_W are checked by recomputation, outside the views proof.

## 11. Expected result

**Table 3: estimated lines after each phase, under the decisions of Table 2a.**

| | Now | After 1 | After 2 | After 3 | After 4 |
|---|---|---|---|---|---|
| `src/` (including test modules) | 31,832 | ~31,300 | ~28,800 | ~26,800 | ~24,800 |
| `tests/` | 5,788 | ~5,300 | ~4,600 | ~4,300 | ~4,100 |
| **Total** | **37,620** | **~36,600** | **~33,400** | **~31,100** | **~28,900** |

That is about 8,700 lines fewer (23%), plus 1,500 script lines and 4.6 MB off `main`.
What stays against the recommendations of Table 2 accounts for about 1,600 lines:
- the optimisation knobs (D2, D5, D13);
- the statements kept (D7, D8, D12);
- the per-node-type timing of D11.

Step 8.2 is the largest single refactor and the riskiest one.

Not recommended:

- splitting the crate into several crates, which adds plumbing without removing lines;
- unifying the round encodings of the zk engine and the cubic drivers, which is bound
  in the transcript for little gain;
- merging matmul's `None` and `Some(groups)` branches, which would send the group
  values and so change the protocol;
- removing the trivial commitment, which almost every soundness test runs on, and
  whose explicit zero check is tested.
