# The prover on a GPU: a negative result

This note records an attempt, on 2026-11-12, to prove the chunks of the one-time phase
on an NVIDIA H100 rather than on CPU nodes, and why we dropped it. The question was
whether a chunk on one GPU and its share of a GPU node's cores proves about as fast as
on a CPU node, since the phase is spread over CPU nodes for their memory while their
cores idle (`speed.md`, Table 18). It does not, and the code was not kept. Section 1
says what was ported, Section 2 what was measured and Section 3 what it would take.

## 1. What was ported

The port reused the GPU backend of FlashProve (`../FlashProve`), which proves over the
same field: its Goldilocks arithmetic and its sums of products reduced once, in CUDA.
FlashProve's transform did not carry over, since it is built around a root of unity
whose 64th root is 8 while our codewords are Plonky3's evaluations on the subgroup of
`two_adic_generator`, and neither did its cubic extension, ours being quadratic. We
wrote the transform, the quadratic extension and BLAKE2s-256 on its base field.

Behind a feature `cuda`, the GPU took the Reed-Solomon encoding and the Merkle trees of
WHIR, the fraction trees of LogUp-GKR with the sumchecks of their layers, and the
batching sumcheck of the claims on a stack. The rest stayed on the CPU. Every result
was the CPU's bit for bit: the kernels matched their CPU counterparts in a test suite,
the digests of `examples/fingerprint.txt` were reproduced with the GPU on, and a chunk
proven with and without the GPU gave the same file at N = 512 and N = 1024.

## 2. Measurements

Every run is block 3 of PhishingWebsites at N = 1024 under the defaults of
`prove-offline`, on Nibi: a CPU node (Intel Xeon 6972P, job 27010694) and one GPU's
share of a GPU node, 1 H100 of 80 GB and 14 cores of an Intel Xeon Platinum 8570 (job
27037234). Rorqual was down that day.

**Table 1: block 3 at N = 1024, the same proof bytes in every row.**

| Where | Prover (s) | Process (s) | System time (s) | Peak (GB) |
|---|---|---|---|---|
| CPU node, 32 threads | 38.9, 33.5 | 50.3, 44.8 | 66.8 | 41.7 |
| CPU node, 14 threads | 39.3, 37.4 | 53.2, 51.3 | 31.6 | 41.7 |
| GPU node, 14 cores, GPU off | 60.6 | 79.0 | 89.5 | 41.7 |
| GPU node, 14 cores, GPU on | 106.5 | 125.9 | 192.3 | 41.5 |

We observe three things. First, the prover does not scale past about 14 threads: on a
CPU node 32 threads are no faster than 14. Second, the share of a GPU node's cores is
1.6 times slower than as many cores of a CPU node, so that whatever stays on the CPU
loses there. Third, the GPU made the chunk slower still. Part of that is our port:
each round of a sumcheck cost about 1 ms of synchronisation with the device, and the
threads contended for it (the system time doubles). But the steps we moved were not the bulk
of the prover to begin with.

**Table 2: the steps alone on the GPU node, 14 threads (`gpu_bench`, job 27037234),
without the copy of the message, which both pay; the GPU's times include the
transfers.**

| Step | CPU (ms) | GPU (ms) |
|---|---|---|
| encoding of a stack of 2^24, rate 1/2 | 24 | 100 |
| Merkle tree of that codeword | 30 | with the encoding |
| fraction tree of 2^22 leaves | 37.7 | 12.6 |
| sumcheck of its lowest layer, 21 rounds | 35.7 | 55.0 |

More precisely, the encoding and the tree of a stack are of 54 ms on the CPU, while
moving its message to the device and its codeword and digests back is of about 47 ms
at the 10 to 15 GB/s we measured. A commitment of a block chunk is of about 0.7 s per
stack on these cores, so that the encoding and the hashing are less than a tenth of
it. The rest, and most of the prover, is memory-bound work on the host: assembling the
stacks, laying them out for Plonky3, filling the leaves of the lookups, and the
allocations of all three. As such, offloading the arithmetic leaves the cost where it
is and adds the transfers.

## 3. What a faster GPU prover would take

A GPU wins when the witness lives on it, from its completion to its commitment, as in
FlashProve: the completion of the graph, every kind of sumcheck, LogUp and the inside
of WHIR in CUDA, with Plonky3 kept for the transcript only. That is a port of most of
`gkr`, `logup`, `sumcheck` and `pcs::whir`. A block chunk at N = 2048 peaks at 105 to
125 GB and does not fit in 80 GB, but a column chunk is of about 11 GB there
(`speed.md`, Section 8), so that such a port would go with the cut by columns. We did
not start it.

Table 1 also bears on packing chunks onto CPU nodes. A chunk alone proves as fast on
14 threads as on 32, and at N = 1024 it peaks at 42 GB, so that twelve would fit in
the 768 GB of a node. Whether they prove as fast together is another matter: during
the audit of 2026-11-11 on Rorqual, the phase at N = 2048 as 4 processes per node took
214 s against 119 s as 2 per node, i.e. the shared sockets, not the memory, bounded
the packing there. We did not measure it at N = 1024 or on Nibi.
