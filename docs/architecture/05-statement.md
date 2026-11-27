# Part 5. The statement

This part says what is proven: the phases of a proof, what each proof shows, what the
verifier holds, checks and returns, and how the digests chain the phases into one
statement. It assumes Parts 1 to 4 for the function being proven: the model and its two
phases (Part 1, Section 1.6), its integer semantics (Part 3) and the preprocessing of
its inputs (Part 4). Of the cryptography it needs only the notion of a polynomial
commitment, here WHIR (Part 8), and of a digest, a hash of commitments and sizes. It
plays the role of DeepProve's Sections 3.1 and 4 (the certification of an inference and
the system architecture of its Figure 2). We write `W` for the integer parameters of
Part 3, `X` for the model inputs of the training rows (Part 4), `KV` for the cache of
phase A and `x` for the model inputs of a test row.

## 1.1 Three phases

The integer models of Part 3 are proven in three phases, which correspond to who
changes how often. A checkpoint is fixed once; a training set is fixed for many
queries; a query is one test row. As such, the statement splits as follows
(`docs/plan.md`, Section 2; `docs/final.md`, "What is proven"):

1. *The setup*, once per checkpoint, commits the parameters as `com_W` (TabPFN v2) or
   `com_Wg` and `com_Wf` (TACO), with a digest which binds the metadata the graphs are
   built from, and a views proof which relates the two views of each commitment
   (Part 8, Section 8.8). There is no proof of the parameters themselves: the weights
   are public, and a verifier which trusts the checkpoint recomputes the digest;
2. *The one-time phase*, once per training set, proves the preprocessing of the raw
   training rows into the model inputs and the statistics, then phase A, the cache of
   the training rows: `KV = PhaseA(W, X)`. It is cut into *chunks*, pieces of the
   computation proven apart and chained by committed intermediate tensors (Part 9).
   It outputs the digest of `com_KV` and the statistics `com_S`;
3. *A query*, once per test row or per batch of rows, proves the logits of the row from
   `com_W`, `com_KV` and `com_S`: `logits = PhaseB(W, KV, x)` (Part 10). The predicted
   class is the argmax of the logits, which the verifier computes.

DeepProve has two phases, a pre-processing which parses, quantizes and commits the
model, and a proving phase per input (its Section 4). Our setup is its pre-processing.
Our split of the proving phase into a one-time phase and queries has no counterpart in
DeepProve, which proves a whole sequence at once and argues against proving a KV cache
inside the SNARK (Section 1.1, "Quadratic blowup"). For a tabular model the cache is a
function of the training set alone, independent of the queries, so that we commit it
once and prove it once.

```text
              checkpoint (float)           raw training rows R          raw test row r
                    │ quantize, export            │ committed by the data owner  │ public
                    ▼                             ▼                              │
   SETUP      com_W  (whole + parts,         com_R (digest binds N, G, schema)  │
              digest of metadata,                 │                              │
              views proof)                        │                              │
                    │                    ONE-TIME PHASE                          │
                    │            ┌────────────────┴─────────────┐               │
                    │            │ preprocessing proof (M9)     │               │
                    │            │   com_R ─► com_X, com_S      │               │
                    ├───────────►│ phase A, chunked (M6)        │               │
                    │            │   com_X ─► com_KV            │               │
                    │            └────────────────┬─────────────┘               │
                    │                     d(com_KV), d(com_S)                   │
                    │                              │                             │
                    └──────────────────────► QUERY: logits = PhaseB(W, KV, prep(r; S))
                                                    verifier: argmax(logits)
```

## 1.2 What each proof shows

*The preprocessing proof* (M9, Part 4, Section 4.6). Given `com_R` with the digest the
verifier trusts, which binds `N`, `G` and the schema (the number of classes and every
feature's exponent), the proof shows that `com_X` and `com_S` are the fixed-point
preprocessing of the raw rows, entry by entry: the model inputs of every training row
and the statistics `(m, μ, D', T)` of every slot. It also proves the two preconditions of
the semantics: every real feature is non-constant on the training rows, and the labels
are the class codes with every class present. On acceptance the verifier holds `com_X`
and `com_S` with their digests.

*Phase A* (M6, Part 9). Given `com_W` and `com_X` with their trusted digests, the proof
shows that `com_KV` commits `PhaseA(W, X)`: the head-0 keys and values of the item
attention of every block for every training row, the last block on the target column
only and its other columns zero. It is cut into chunks, each with its own proof, and the
chunks are chained by committed boundaries under one statement digest. On acceptance the
verifier returns the digest of `com_KV`.

*A query* (M5, M9, Part 10). Given `com_W`, `com_KV` and, for a raw row, `com_S`, all
with trusted digests, the public row and the public logits, the proof shows
`logits = PhaseB(W, KV, x)`, with `x` the model inputs given publicly or derived in the
proof from the raw row and `com_S`.

*TACO* (T2, T3). The setup commits `com_Wg` (compressor and MLP) and `com_Wf`
(predictor) under one checkpoint digest which binds `r` and `N_max`. The one-time phase
of one shard proves the preprocessing of the shard, phase A of the compressor
(`com_KVg_0`), its `K` test rows (`com_Z_0`), and the MLP with phase A of the predictor
(`com_KV`), under one statement digest (Part 9, Section 9.5). A query is a query of
TabPFN v2 against `com_Wf` and a cache of `K_tot` keys.

In every case the statement is of the integer function exactly. The clamps of the linear
layers and of the attention outputs are proven, so that the function is the model's at
these sites for every accepted input. The scores, the residual sums, the sum of the
column embeddings and the LayerNorm outputs are unclamped in the proven function. The
model clamps them to widths which are the worst case of their operands, so that its
clamp never binds and the function is the model's at these sites too, for every
accepted input (Part 7, Section 7.5). The widths are derived from the clamps of the
linear layers when the parameters are loaded, and the digest of `com_W` binds them.

## 1.3 What is public, committed and digested

Table 5.1 lists every object of the statement with its status. A *commitment* is a WHIR
commitment to a group of tensors (Part 8). A *digest* is BLAKE2s-256 over a label and
the commitments with their members (name, layout, zero-padded flag), each field prefixed
by its length (`digest_of`, `src/tabpfn/setup.rs:162`). A verifier holds digests it
trusts and recomputes each from the commitments it is given and the sizes it trusts,
refusing a mismatch.

**Table 5.1: the objects of the statement.**

| Object | Status | Contents | Digest binds | Code |
|---|---|---|---|---|
| Parameter file metadata | public | architecture, formats, LayerNorm constants, table sizes and shifts, layer shifts, widths and clamps, site clamps | in `com_W`'s label | `src/tabpfn/setup.rs:335` |
| `com_W` | commitment, two views | pre-shifted weights, biases, column embeddings, value columns of `exp` and `gelu` | configuration, hash, scheme, metadata, every commitment | `src/tabpfn/setup.rs:569` |
| `com_Wg`, `com_Wf` | as `com_W` | TACO's compressor and MLP; predictor | checkpoint name and SHA-256, `r`, `N_max`, both digests | `src/tabpfn/taco.rs:54` |
| `com_R` | commitment by the data owner | raw values, codes, labels | `N`, `G`, schema | `src/tabpfn/prep.rs:625` |
| `com_X` | commitment | model inputs of the training rows | `N`, `G` through the layouts | `src/tabpfn/offline.rs:73` |
| `com_S` | commitment | `m`, `μ`, `D'`, `T` per slot | `N`, `G`, schema | `src/tabpfn/prep.rs:633` |
| `com_KV` | commitment | `(kv, block, column, key, dim)` | `N`, `C` | `src/tabpfn/setup.rs:532` |
| boundaries | commitments, one per boundary or per column | streams, `x1`, `q`, `k`, `v`, `y` of a cut | names, layouts, commitments | `src/tabpfn/offline.rs:815` |
| `com_KVg_0`, `com_Z_0` | commitments (TACO) | compressor cache, its test rows' output | sizes | `src/tabpfn/taco_offline.rs:300-305` |
| advice of a proof | commitment inside the proof | remainders, quotients, maxima, exponentials, selects, clamp parts, LayerNorm witnesses, limbs, multiplicities | bound in the proof's transcript | `src/gkr/proof.rs:809-845` |
| query row | public | model inputs, or raw values and codes | in the proof's transcript | `src/tabpfn.rs:128` |
| logits | public output | 10 integers at 12 fractional bits | in the proof's transcript | `src/tabpfn.rs:219` |
| selections, one-hots | public | column-embedding selection, target column | in the proof's transcript | `src/tabpfn.rs:194` |

We observe that the verifier never receives a tensor larger than a row: the parameters,
the inputs, the cache and the advice are committed, the tables are committed or
evaluated in closed form, and the masks and placements are closed forms.

## 1.4 The digests and how the phases chain

The phases are separate proofs, chained by digests. Each digest is a function of
commitments and public sizes, so that a verifier can recompute it, and each proof's
transcript observes the digests it depends on before any challenge.

1. `d(com_W)` binds the label `com_W <config> <hash>`, the scheme with its parameters,
   the metadata and every commitment of both views (`com_w_digest`,
   `src/tabpfn/setup.rs:458`). For TACO, the checkpoint digest binds the name and SHA-256
   of the checkpoint, `r`, `N_max`, `d(com_Wg)` and `d(com_Wf)` (`checkpoint_digest`,
   `src/tabpfn/taco.rs:54`);
2. the preprocessing proof's transcript is `zktfm-prep` then
   `H("zktfm preprocessing" ‖ d(com_R) ‖ d(com_X) ‖ d(com_S))`
   (`src/tabpfn/prep.rs:1524-1536`);
3. the statement digest of phase A is
   `H("zktfm offline" ‖ d(com_W) ‖ d(com_X) ‖ d(com_KV) ‖ cut ‖ d(boundaries))`
   (`src/tabpfn/offline.rs:459-474`), and each chunk's transcript is `zktfm-offline`, the
   statement digest and the chunk's label (`src/tabpfn/offline.rs:477-482`). For TACO it
   binds the checkpoint digest, `d(com_R)`, the sizes, the rate, the digests of
   `com_X_0`, `com_S_0`, `com_KVg_0`, `com_Z_0` and `com_KV`, and both cuts with their
   boundaries (`src/tabpfn/taco_offline.rs:326-350`);
4. a query's transcript is `zktfm-query`, then `d(com_W)`, `d(com_KV)` and, for a raw
   row, `d(com_S)` (`src/tabpfn.rs:557-568`, `src/main.rs:655`).

Each proof then binds its own graph on its transcript: the digest of the graph's
description (every node, constraint, LogUp instance and output, with the commit policy
and the limb width), the scheme, every commitment with its members, the public values
and the outputs (`bind_statement`, `src/gkr/proof.rs:482-522`). As such, the settings of
the prover are part of the statement: a verifier must be given the prover's
`--policy` and `--limb-bits`, and a proof under other settings is rejected
(`docs/speed.md`, Section 7).

*How a verifier of queries comes to trust its commitments.* It holds `com_W` as a
`ComW`, committed by itself from the checkpoint or verified with its views proof
(`src/tabpfn/setup.rs:633-679`). It holds `d(com_KV)` as returned by `offline::verify` or
`taco_offline::verify`, and `com_S` with its digest and schema as returned by the
preprocessing verifier (`docs/m9.md`, "The statement"). It pairs them itself: both come
from verifiers of the same `com_X`, and neither digest binds the other. For TabPFN v2
the two verifiers are separate commands (`prove-prep`, `verify-offline`); for TACO the
one-time verifier returns both (`OneTimeAccepted`, `src/tabpfn/taco_offline.rs:1300`).

*What is outside the statement.* The selection, order and ordinal recoding of the columns
which the library does first, and the encoding of a float cell on its integer grid
(Part 4, Section 4.1); the quantization of the checkpoint, which the verifier trusts as
the checkpoint; and the order of the training rows, which the statement binds as
committed (relevant to TACO, Part 9). The proofs are not
zero-knowledge: the hiding WHIR, the masked proofs and the hidden weights were removed
from the code (`1ae1beb`, `0ed2d12`).

In the next part, we describe the graph of tensor operations which a proof of any of
these statements reduces to.
