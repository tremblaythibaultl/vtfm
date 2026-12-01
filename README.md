# vtfm

Verifiable inference for tabular foundation models.

A tabular foundation model such as TabPFN v2 classifies a test row by reading a whole
training set in context, with no training step. This repository is a prover and a
verifier for that computation. Given commitments to the weights and to the training
set, the prover shows that the logits it returns for a test row are the ones the model
computes. We support TabPFN v2 and TACO, both quantized to integers, and we prove the
integer model exactly: there is no tolerance between what is run and what is proven.

This is a research prototype and the proofs are not zero-knowledge.

## How it works

Most of the cost of these models is the attention between training rows, which is
quadratic in the number of rows N but does not depend on the test row. So we prove
that part once per training set and commit to the key/value cache it produces. A query
is then a small proof against the cache. There are three steps:

1. the setup commits to the weights, once per checkpoint;
2. the one-time phase proves the preprocessing of a training set and its cache. This
   is the heavy part. It is cut into chunks, which separate processes can prove on
   separate machines;
3. a query proves the logits of one test row, or of a batch of them.

The proof system is a GKR over tensor operations, in the line of zkLLM, zkGPT and
DeepProve: sumchecks for the matrix products, LogUp-GKR for lookups and range checks,
and WHIR for the commitments, over Goldilocks with
[Plonky3](https://github.com/Plonky3/Plonky3). [`docs/architecture.md`](docs/architecture.md)
goes through all of it, starting from what a transformer is, and
[`docs/clamps.md`](docs/clamps.md) has the argument that every input the verifier
accepts can be proven.

## Performance

TACO on PhishingWebsites, on nodes with two EPYC 9654 (192 cores):

| | N = 1024 | N = 8192 |
|---|---|---|
| One-time phase | 94 s on 1 node | about 12 min on 6 nodes |
| One-time proofs | 44 MB | 330 MB |
| Query, prover (16 threads) | 1.6 s | 1.6 s |
| Query, proof | 1.5 MB | 1.6 MB |
| Query, verifier | under 0.2 s | under 0.2 s |

A query barely depends on N because TACO compresses the training set before the query
reads it, to 1% of its rows here. The one-time proofs verify in about a second on 32
threads. [`docs/bench.md`](docs/bench.md) has the full tables, including TabPFN v2 and
the memory per chunk. It was measured two commits ago, so its numbers are slightly out
of date.

## Running it

You need stable Rust.

    cargo build --release
    cargo test

One caveat: the prover does not read a PyTorch checkpoint. It reads exports, which are
`safetensors` files holding the integer weights, a training set, some test rows and
the values the integer model takes on them. Our Python quantization code writes them,
and that code is not in this repository. Without exports, `cargo test` still runs and
skips the tests which need them.

The exports are looked up in `../quantization_experiments/exports`, in the
subdirectories `v2` (TabPFN v2), `v2p` (TabPFN v2 with raw rows) and `taco_cuda`
(TACO). Set `VTFM_EXPORT_DIR` to move the root, or `VTFM_EXPORT_DIR_V2`, `_V2P` and
`_TACO` for each one.

With exports in place, each phase is a subcommand. Each one proves, verifies its own
proof and prints the timings and the proof size:

    cargo run --release -- commit-params                           # setup
    cargo run --release -- prove-prep --run cmc_s0_N128            # one-time: preprocessing
    cargo run --release -- prove-offline --run cmc_s0_N128         # one-time: the cache
    cargo run --release -- prove-online --run cmc_s0_N128 --row 0  # a query
    cargo run --release -- prove-online --run cmc_s0_N128 --batch 8

Add `--taco` for TACO, and see `--help` for the rest. For a large training set the
one-time phase is meant to run as several processes: prepare the statement once, prove
the chunks wherever there is memory, then verify them together. The verifier prints
the digest of the cache, which the queries take (`vtfm` is `target/release/vtfm`):

    vtfm prove-offline --taco --run $RUN --prepare st
    vtfm prove-offline --taco --run $RUN --prepared st --chunk 0,1 --no-verify --out proofs
    vtfm verify-offline --taco --run $RUN --proofs proofs
    vtfm prove-online --taco --run $RUN --trust-com-kv <digest>

The full test suite proves every kind of statement and checks that tampered witnesses
are rejected. It takes about 25 minutes and 9 GB of memory:

    cargo test --release -- --ignored

## Code

- `src/model`: the integer model and the reader of the exports
- `src/poly`, `src/sumcheck`: multilinear polynomials and the sumcheck protocols
- `src/logup`: lookups and range checks
- `src/pcs`: the commitments (WHIR, and a trivial one for testing)
- `src/gkr`: the prover and verifier for a graph of tensor operations
- `src/tabpfn`: the model expressed as such graphs, for the three steps above
- `scripts`: the SLURM jobs behind `docs/bench.md`

## License

MIT or Apache 2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE).
