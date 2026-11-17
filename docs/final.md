# Proofs of TabPFN v2 inference: the costs of both phases

This note is the write-up of milestones M5 to M11 of `docs/plan.md`. It states what
the proofs show, gathers the prover times, memories, proof sizes and verifier times of
the one-time phase and of a query against N and F, and positions them against zkLLM
and zkGPT, with the caveats of `zkllm.md` and `zkgpt_report.md` of
`../quantization_experiments/docs`. Every number is taken from the note named beside
it, and an estimate is marked as such. Under `--zk` (M11, `m11.md`) the proofs are
honest-verifier zero-knowledge: every message is sent under a one-time pad and the
relations of the messages are proven at the end, with each stack of each commitment
opened once and published commitments laid out for a budget of openings; the
default proofs are those of M10a. The hiding WHIR and the masked proofs were removed
from the code after commit `43091b9`, and hidden weights after commit `7637fce`: what
this note says of `--zk`, of the hiding commitment and of hidden weights describes the
code up to those commits.

*Removed files.* `m11.md`, `scripts/m10`, `scripts/m11`, `results/m10` and
`results/m11` were removed from `main` after `aca4a28`, with the code they describe;
they remain at the tag `m11-final`.

## What is proven

The model is the integer TabPFN v2 of `semantics.md`, deferred semantics v2, which
agrees with the float model on 99.96% of the test predictions of the 216 evaluation
runs (`field_choice.md`). A proof shows the integer function exactly, with the clamps
of the linear layers and of the attention outputs proven (`clamps.md`) and without the
clamps of the scores, the residual additions and the embedding's addition (Section
3.8, item 3, of the plan), which never clip on the 216 runs. The measurements of this
note predate the proven clamps, whose cost `clamps.md` gives. The statement has two phases, a setup and a preprocessing:

1. *The setup*, once per checkpoint, commits to the parameters as `com_W`, under a
   digest which binds the metadata the graphs are built from (`tabpfn.md`), with a
   views proof which relates its two views (`whir.md`). Under hidden weights (M10a)
   the digest also binds a declared width per tensor, and a setup proof shows every
   parameter within it (`m10.md`);
2. *The one-time phase*, once per training set, proves the preprocessing of the raw
   training rows into the model inputs and the statistics (M9, `m9.md`), then
   `KV = PhaseA(W, X)`, cut into chunks of one block each (M6, `offline.md`). It
   outputs the digest of the cache `com_KV`;
3. *A query*, once per test row or per batch of rows, proves the logits of the raw
   row from `com_W`, `com_KV` and the statistics `com_S`. The predicted class is the
   argmax of the logits, which the verifier computes.

The proof system is a tensor GKR over Goldilocks with sumchecks for the relations,
LogUp-GKR for the lookups and range checks, and WHIR as the polynomial commitment
(`gkr.md`, `logup.md`, `whir.md`). The union bound of a whole proof is of 96.0 bits
for a query, 91.9 to 92.3 bits for a block chunk and 88.5 bits for the whole one-time
phase at the defaults of 100 bits per WHIR term and per LogUp instance (91.6 to 92.0
and 88.3 bits under the rates of `speed.md`, Section 5, the default since). At 110 bits
for both, which `m8.md` recommends and which we did not make the default, it is of
103.7, 99.8 to 100.2 and 96.4 bits, for openings 10% larger (`m8.md`, Tables 12 and
13).

## A query

**Table 1: a query, row 0, on a Rorqual CPU node at 16 threads, the range of three
runs (`m8.md`, Tables 1 and 14). The rows at N = 128 and 1024 are of the code of M8;
those at N = 256 and 512 of the code of M7, which was a quarter to a third slower and
had proofs twice as large.**

| F | N | Prover (s) | Verifier (s) | Proof (MB) | Peak (GB) |
|---|---|---|---|---|---|
| 9 (cmc) | 128 | 3.42 to 3.46 | 0.44 to 0.46 | 1.81 | 2.9 |
| | 1024 | 4.80 to 5.01 | 0.46 | 1.95 | 3.5 |
| 30 (PhishingWebsites) | 128 | 3.67 to 4.09 | 0.37 to 0.38 | 1.81 | 3.0 |
| | 256 | 6.78 to 7.53 (M7) | 1.15 to 1.18 (M7) | 4.54 (M7) | 3.8 |
| | 512 | 7.17 to 7.90 (M7) | 1.16 to 1.19 (M7) | 4.65 (M7) | 4.2 to 4.3 |
| | 1024 | 6.38 to 6.69 | 0.39 | 1.97 | 4.8 |

A query grows slowly with N and F. From N = 128 to 1024 at F = 30 the prover grows by
2.7 s, the proof by 0.16 MB and the memory by 1.8 GB, and the verifier does not grow:
the cache is opened once, and its 24 claims are batched. Several rows of one training
set batch into one proof. At N = 1024 and F = 30 a batch of 8 costs 3.84 to 4.18 s,
1.05 MB and 0.29 s per query, at 14.5 GB, and a batch of 16 3.52 to 4.05 s and
0.99 MB per query at 26 GB (`m8.md`, Table 14). A query from its raw row (M9) costs
1.1 to 1.7% more proof and one more opening, with no prover cost we could measure
(`m9.md`, Table 4).

The hiding commitment of M10a adds about half a megabyte per opening and 0.07 to
0.08 s of verifier, and no measurable prover: a query at N = 1024 and F = 30 is of
3.54 MB under it on the laptop, against 1.97 MB, and of 4.16 MB with hidden weights,
which add the opening of the tables (`m10.md`, Table 1). The masked proofs of M11 add
0.1 to 0.2 MB to a query and 0.57 MB to block 3 at N = 128, and +6 to +38% of prover
on the laptop, the inner products of their end (`m11.md`, Table 1): a masked query at
N = 1024 and F = 30 is of 3.7 MB, 4.4 MB with hidden weights, at 95.7 bits. A published
commitment serves 64 masked proofs by default, after which the one-time phase is
remade (`m11.md`, Table 3).

## The one-time phase

**Table 2: the whole one-time phase cut by blocks on a node at 64 threads, one run
each, the code of M7 (`m8.md`, Table 4). The prover is the sum over the 12 chunks.**

| F | N | Wall-clock | Prover (s) | Verifier (s) | Proof (MB) | Peak (GB) |
|---|---|---|---|---|---|---|
| 9 (cmc) | 128 | 4.8 min | 267 | 5.1 | 31.5 | 4.6 |
| | 1024 | 11.3 min | 595 | 8.2 | 95.4 | 27.8 |
| 30 (PhishingWebsites) | 128 | 5.5 min | 306 | 5.8 | 42.1 | 6.9 |
| | 256 | 9.8 min | 551 | 6.7 | 55.3 | 11.4 |
| | 512 | 15.4 min | 836 | 9.7 | 90.7 | 23.3 |
| | 1024 | 20.3 min | 1,039 | 12.1 | 202.4 | 60.3 |

The phase grows with the N² attention pairs of each column and block. At N = 1024 and
F = 30 it is of 1.1 · 10⁹ pairs, and a pair costs about 0.9 µs of prover summed over
the chunks. Its 12 chunks are independent and of 70 to 116 s each, so that as 12
processes, e.g. on two nodes, the phase would take about 2.5 minutes of wall-clock
time (estimate, `m8.md`). The largest chunk needs 58 GB at N = 1024 and F = 30, and
would need about 230 GB at N = 2048 (estimate, four times the pairs); the cut by
columns keeps every task under 26 GB at N = 1024, for a proof of 536 MB. With the code
of M8 a block chunk at N = 1024 and F = 30 takes 80.1 to 81.6 s, 0.82 s to verify and
17.95 MB (`m8.md`, Table 14), i.e. as under M7 but for a proof 5% smaller and a
verifier a quarter faster. The preprocessing proof of M9 adds 0.66 s, 25 ms to verify,
0.6 MB and 0.7 GB at N = 1024 on the laptop (`m9.md`, Table 5), a hundredth of a block
chunk. The phase is bounded at N = 4096 by the widths of the preprocessing (`m9.md`).

The hiding commitment adds six openings of about half a megabyte to a block chunk, so
that block 3 at N = 128 grows from 1.8 to 4.2 MB on the laptop, its verifier from 0.11
to 0.23 s (`m10.md`, Table 1), and the whole phase at N = 1024 and F = 30 would grow by
about 35 MB on its 202 MB (estimate, 12 chunks of five to six openings). The setup of
hidden weights costs about 10 s and 11 MB once per checkpoint and is accepted in
0.63 s (`m10.md`, Table 3).

## Against zkLLM and zkGPT

Neither paper proves the model or the workload we prove, and the three systems run on
different machines with different fields and commitments. We give the figures side by
side and say what each comparison is worth.

**Table 3: zkLLM and zkGPT against our query and one-time phase.**

| System | Workload | Machine | Prover | Proof | Verifier | Zero-knowledge |
|---|---|---|---|---|---|---|
| zkLLM | OPT-125M, 2048 tokens | 12 cores and one A100, BLS12-381, Hyrax | 73.9 s | 141 kB | 0.342 s | for the weights, semi-honest verifier |
| zkLLM | OPT-13B, 2048 tokens | the same | 713 s | 160 kB | 3.71 s | the same |
| zkGPT | GPT-2, 32 tokens | 32 threads of a Xeon 6126, BN254, Hyrax | 21.8 s | 101 kB | 0.35 s | claimed by the paper's title, for the model's parameters; its argument not read in `zkgpt_report.md` |
| ours, a query | TabPFN v2, N = 1024, F = 30 | one Rorqual node, 16 threads, Goldilocks, WHIR | 6.4 to 6.7 s | 1.97 MB | 0.39 s | none |
| ours, a masked query | the same | the laptop, 8 threads, hiding WHIR | 15.7 s | 3.74 MB | 0.24 s | honest-verifier, for the training set but for the schema of its preprocessing, which reveals each feature's standard deviation to within a factor of 2, for the cache and, under `--hidden`, the weights; 64 proofs per published commitment |
| ours, a batch of 8 | the same, per query | one Rorqual node | 3.8 to 4.2 s | 1.05 MB | 0.29 s | none |
| ours, one-time phase | N = 1024, F = 30, cut by blocks | 64 threads, the code of M7 | 1,039 s summed, 20.3 min | 202 MB | 12.1 s | none; masked chunks not measured at this scale |

*Per attention pair.* The comparison which means most is the cost of an attention
pair, which dominates both our phase A and zkLLM's long prompts. Our one-time phase
proves 1.1 · 10⁹ pairs at about 0.9 µs each on 64 CPU threads. zkLLM proves OPT-125M at
2048 tokens, 6.0 · 10⁸ pairs over 12 layers if the attention is full, in 73.9 s on a
GPU, i.e. 0.12 µs per pair, or about 1.5 µs if its attention instance is one head
rather than twelve (`zkllm.md`, Section 4, item 1, unsure). As such, a GPU prover is
an order of magnitude ahead of ours per pair under the first reading and behind it
under the second, on hardware we cannot compare. zkGPT proves 32 tokens, i.e. about
7.6 · 10⁴ causal pairs over its 12 blocks and 12 heads, and its time goes to the matrix
products of its 768-wide layers and to its lookups, not to the attention
(`zkgpt_report.md`, Section 1). Per pair it does not compare.

*A query.* Our query is the one workload of the three which is a single row against a
committed context, the cache of the training set. Its prover, 6.4 to 6.7 s, is a
third of zkGPT's 21.8 s for GPT-2 at 32 tokens, a model of 1.2 · 10⁸ parameters
against our 1.3 · 10⁷ committed entries of `com_W`. zkLLM proves no workload of this
shape, its smallest proof being of a whole prompt. Our verifier, 0.29 to 0.46 s, is
of the order of both papers'. Our proofs are 10 to 20 times larger. Hyrax proofs grow
with the logarithm of the committed size, while ours carry WHIR's spot checks and
their Merkle paths; neither needs a trusted setup. We have no GPU prover.

*The caveats.* Four differences of statement come before any number. First, zkLLM
proves the softmax up to a tolerance on its row sums, about 10⁻² in L₁ on the output,
while we prove the exact integer function, which is what makes our committed cache
the one value every verifier expects (`zkllm.md`, Section 3). Second, zkLLM's proofs
are zero-knowledge for the weights, against a semi-honest verifier, zkGPT presents
itself as a zero-knowledge framework, and ours are honest-verifier zero-knowledge under
`--zk` only, at the cost of `m11.md`, Table 1. Third, zkLLM's public artifact computes no proof of
evaluation, so that its times may contain no opening cost (`zkllm.md`, Section 4,
item 2, unsure), while our openings are about half of a query's prover on a node.
Fourth, zkGPT's figure of 15.8 s for zkLLM is zkGPT's own run at its own length, not a
number of the zkLLM paper (`zkgpt_report.md`). Our fidelity is the agreement of the
argmax with the float model, 99.96%, and theirs a perplexity, which do not compare.

## What remains

We have proven TabPFN v2 inference in two phases from raw rows, with a query in
under 7 s and 2 MB on a node and the one-time phase in 20 minutes of one process at
N = 1024 and F = 30. The proofs are sound at 88.5 to 96 bits by the union bound at
the defaults. Under `--zk` they are honest-verifier zero-knowledge (`m11.md`), a query
at about 0.2 MB more than under the hiding commitment and, on the laptop, 6 to 38%
more prover, the inner products of the end, which a packed implementation would cut,
at 87.8 to 95.8 bits, and for 64 proofs per published commitment by default.
The schema of the preprocessing still reveals the order of magnitude of each
feature's standard deviation, and the measurements of the hiding commitment and of
the masked proofs at the scale of a node ran on a node of Fir (`m11.md`, Table 6).
