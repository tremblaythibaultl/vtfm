# Part 6. The computation graph and the tensor GKR

This part describes how zktfm turns one proof into a graph of tensor operations and
how it reduces a claim on the outputs to openings of commitments. It assumes the
statement of Part 5 and the integer operations of Parts 2 and 3, and the standard
cryptographic tools: multilinear extensions, the sumcheck protocol, GKR-style layered
reductions and Fiat-Shamir. It plays the role of
Sections 4.2 and 4.3 of DeepProve, "Witness commitment" and "Operator proving", and of
its Appendix A.2 and B.1 (batched sumcheck, matrix product). We first fix the field and
the polynomials, then give the graph, the sumcheck drivers which reduce its edges, and
the walk of the prover and of the verifier. The relations of the model built on top of
this graph are in Part 7 for the non-linearities and in the present part for the
linear layers and the attention products.

## 6.1 The field and the polynomials

*The field.* The witness lives in Goldilocks, `p = 2^64 − 2^32 + 1`, and every
challenge in its quadratic extension `K = F_p[X]/(X² − 7)` (`src/poly.rs:38-40`). An
integer `z` is embedded as `z mod p`, a negative value becoming `p − |z|`
(`src/poly/tensor.rs:13`), and `unembed` inverts it on the signed range
(`src/poly/tensor.rs:22`). A relation checked modulo `p` holds over the integers
provided none of its terms wraps (Part 2, Section 2.1); Part 7, Section 7.8, and
`src/tabpfn/bounds.rs:31` fix that bound at 63 bits. As in DeepProve (Section 4.1,
"Integer to Fields"), the integers are mapped to the field only for the proof; the
model itself runs on `i64`.

The extension is not a detail. A sumcheck round of degree `d` errs with probability
`d / |K|`, and with `|K| = p² ≥ 2^127.99` a round of degree 3 is of 126.4 bits
(`docs/whir.md`, "Parameters and security"). Over the base field alone, a LogUp
instance of `10^9` leaves would err with probability about `2^-33`.

*Tensors as multilinear polynomials.* A tensor is a layout and a dense vector of
evaluations. The layout lists named axes in significance order, each with a real size
`s` and the log `ℓ` of its padded size `2^ℓ ≥ s` (`src/poly/layout.rs:40`,
`src/poly/layout.rs:160`). A tensor with axes `(a, b, c)` is the multilinear
polynomial `T̃` in the bits of `a`, then `b`, then `c`, most significant bit first
(`src/poly.rs`, module documentation). We write, for `x, r` of `n` coordinates,

    eq(r, x) = Π_{i=1..n} (r_i x_i + (1 − r_i)(1 − x_i)),     T̃(r) = Σ_{x ∈ {0,1}^n} eq(r, x) · T(x).

The restriction of a tensor to a point on a contiguous range of its variables is the
one kernel every driver uses: `out(h, l) = Σ_x eq(point, x) · T(h, x, l)`, one
extension-by-base multiply-add per entry (`src/poly/eq.rs:70`).

*Masks.* The mask of an axis of real size `s` over `ℓ` variables is the multilinear
extension of the indicator of `[0, s)`. The verifier evaluates it in `O(ℓ)` field
operations from the bits of `s` (`src/poly/layout.rs:73`, `src/poly/layout.rs:237`).
More precisely, a position `x < 2^ℓ` is real when there is a bit `b` at which `s` has a
1 and `x` a 0, with `x` equal to `s` above `b`. These events are disjoint, so that

    mask_s(r) = Σ_{b : s_b = 1} (1 − r_b) · Π_{b' > b} eq1(s_{b'}, r_{b'}),

with `eq1(u, v) = uv + (1 − u)(1 − v)` and the bits below `b` free, i.e. absent from
the product. The mask of several axes is the product of
their masks. The indicator of an index `j` of an axis, `Π_b eq1(j_b, r_b)`, is
evaluated the same way (`src/poly/layout.rs:258`).

*Relabelings.* A reshape, a head split (`lane` of 192 lanes, padded to 256, into
`(head, dim)` = `(6, 32)`, padded to `(8, 32)`), a transpose, the slice of a tensor at
an index of an axis and an axis of size one move no data in the proof. They are the
same polynomial under other variables, some of them fixed to 0 or 1, and a claim on
the output is the claim on the input at the mapped point (`src/gkr/graph.rs:76`,
`src/gkr/proof.rs:281`). A relabeling is valid when the real positions of both layouts
coincide, which the layouts check without a table (`src/poly/layout.rs:312`): an axis
of real size `s = s' · 2^j`, `s'` odd, has `j` free low bits, a block on which the
index must be below `s'`, and zero bits above. As such, `6` splits into `(3, 2)` but
not into `(2, 3)`.

*Narrow values.* The prover holds the values of a node as signed integers of 1, 2 or
4 bytes, the narrowest which holds every entry, or as field elements when one entry
does not fit 4 bytes (`src/poly/values.rs:219`). An entry is widened to the field
where a step reads it (`src/poly/values.rs:20`, the trait `Evals`). This changes no
field element and no proof; Part 11 gives its effect on memory.

## 6.2 The graph

A statement is a graph whose nodes are tensors (`src/gkr/graph.rs:133`). A node is of
one of seven kinds (`src/gkr/graph.rs:84`):

1. `Input`, committed outside the proof (`com_X`, `com_KV`, a boundary, `com_S`) or
   public and held by the verifier;
2. `Param`, committed outside the proof under `com_W`, including the committed value
   columns of the large tables;
3. `Advice`, committed in the proof;
4. `Limb { of, check, k }`, limb `k` of the range check of `of`, committed in the
   proof and derived by the prover;
5. `Multiplicity { instance }`, the multiplicities of a LogUp instance, committed in
   the proof and derived by the prover;
6. `Mask`, the mask of a layout, public, which the verifier evaluates in closed form;
7. `Derived { edge, committed }`, defined by one edge from earlier nodes, and
   committed when the commit policy says so.

A derived node is defined by one of five edges (`src/gkr/graph.rs:50`):

1. `Linear`, `Σ_k c_k · mask(F_k) · at(A_k) · T_k + Σ_c c'_c · mask(F'_c)`. Each term
   `T_k` lives on a sub-layout of the output and is repeated over the other axes,
   possibly multiplied by the mask of some of them (`factor`), or placed at an index of
   axes it does not have (`at`, `src/gkr/graph.rs:41`). A residual addition, a bias
   repeated over the tokens, the difference between a broadcast maximum and the
   scores, a quotient reduced through, the stacking of heads and the placement of a
   block's keys in the cache are all of this form. A product of multilinear
   polynomials in disjoint variables is multilinear, so that a claim on the output
   reduces to one claim per term with no sumcheck;
2. `Hadamard`, `C(x) = A(x) · B(x_S)` with `B` on a sub-layout of `A`'s, which is not
   multilinear in the shared variables and is reduced by a sumcheck of degree 3;
3. `Matmul`, Thaler's product with an instance axis, the instances grouped by powers
   of two (Section 6.4);
4. `Sum` over one axis, reduced at no cost (Section 6.4);
5. `Relabel`, the relabelings above.

`docs/gkr.md` lists four edges; the fifth, `Relabel`, was added afterwards and the
note was not updated.

The constraints are the relations the committed tensors must satisfy
(`src/gkr/graph.rs:144`): a `ZeroCheck`, `Σ_j c_j T_j = 0` at every padded position of
one layout, and a `ProductZero`, the product over one axis vanishes everywhere. The
lookup sites are kept beside them (`src/gkr/graph.rs:165`) and grouped into LogUp
instances when the graph is finished (Part 7). A constraint and a site have a name,
e.g. `block3.item.div` or `block3.norm1.var:range.limb1`, which a rejection carries.

*The builder.* `Builder` appends nodes in topological order (`src/gkr/graph.rs:385`).
Its helpers build the patterns of the arithmetisation: `rescale` commits a remainder
and range-checks it, and commits the quotient under the zero-check
`acc − 2^s q − r = 0` or reduces it through as `(acc − r) / 2^s`
(`src/gkr/graph.rs:956`); `range_check` splits a value in limbs, one lookup per limb
and one zero-check of the recomposition (`src/gkr/graph.rs:898`); `committed_table`
commits the value columns of a large table with the parameters
(`src/gkr/graph.rs:810`). `finish` groups the sites into instances, adds one
multiplicity node per instance, and refuses a committed node which nothing reads,
since such a node would be advice no relation binds (`src/gkr/graph.rs:1002`).

*The commit policy.* Every node has a tensor class, and the policy says per class
whether a derived node is committed or reduced through (`src/gkr/graph.rs:178`). Three
fields matter. `quotients` decides whether the quotient of a rescale is advice (the
default for a query) or the linear expression `(acc − r) / 2^s` (the default of the
one-time phase, `--policy reduced`). `cut` is a set of classes whose derived nodes are
committed: their claims are batched and opened, and their definition is still proven
once by reducing the same batched claim through the edge. `wide_exp` selects the
softmax sites whose exponential is looked up in one wide table (Part 7,
`src/gkr/graph.rs:193`). `Graph::describe` writes one line per node, constraint,
instance and output, with the policy and the limb width (`src/gkr/graph.rs:296`), and
its digest is bound first in every transcript, so that a verifier never takes the
shape of a statement from the proof.

*The padding.* The relations read the padded positions, e.g. the sum over the lanes
of a LayerNorm or the contraction of a product, while the lookups read the real
positions only. A committed tensor which no edge defines (an input, a parameter, an
advice, a limb, a multiplicity) must therefore be zero off its real positions
(`src/gkr/graph.rs:127`, `Kind::zero_padded`). Otherwise a value there is free advice.
`docs/gkr.md` ("What wiring Section 5 showed") gives the forgery: queries and keys of
one token set to `2^8` on a padded lane, with remainders `−2^(8+s)` and recomposing
limbs, satisfy every rescale and move a real score by `2^16`. The trivial commitment
checks the zeros at the opening, and WHIR commits the real positions only (Part 8).
A derived node which is range-checked must be zero off its real positions too, since
its recomposition holds at every position. A term repeated over an axis therefore
carries the mask of that axis, e.g. the bias of a linear layer is
`mask_tokens ⊗ B` and the gap `S − 1 − ρ` of a division carries the mask of the
lanes (`src/gkr/graph.rs:892-897`).

## 6.3 Claims and the claim manager

A claim is a named tensor, a point in `K^n` and a value (`src/sumcheck.rs:40`). The
claim manager keeps a list of pending claims per node (`src/gkr/proof.rs:220`). Since a
node's consumers come after it in node order, the backward sweep reaches a node once
all its claims are known. The manager refuses a claim on a node the sweep has already
passed, which would never be discharged, and both sides check at the end that no
claim is left (`src/gkr/proof.rs:269`). The verifier further checks that every
committed tensor of the graph is opened at least once (`src/gkr/proof.rs:1465-1484`):
a commitment which no claim reaches binds nothing.

When a node has several claims `T̃(r_j) = v_j`, they are batched into one by the
`batch` driver (`src/sumcheck/batch.rs:141`). The verifier draws `λ_j` after the
claims, and the prover shows

    Σ_j λ_j v_j = Σ_x (Σ_j λ_j eq(r_j, x)) · T(x),

a sumcheck of degree 2 which ends in one claim `T̃(ρ)`. This is DeepProve's "Aggregate
claims" of Figure 2, applied per tensor. A committed tensor which no edge defines is
an exception: its claims are kept unbatched, since its opening batches them anyway
(`src/gkr/proof.rs:1170-1175`).

## 6.4 The sumcheck drivers

Each driver has a prover, a verifier and a shape which both sides build from the
layouts, never from a proof (`src/sumcheck.rs`, module documentation). Two engines run
the rounds. The quadratic engine is the SIMD-packed product polynomial of
`p3-sumcheck`, which sums `evals · weights` and sends two values per round
(`src/sumcheck/engine.rs:94`, `src/sumcheck/engine.rs:112`). The prover runs it from
the true sum of its tables rather than from the claim, so that a wrong claim reaches
the verifier and is rejected there. The degree-3 rounds are two round provers of ours
on the generic-degree driver of `p3-sumcheck`, which bind the first variable each round
and send `h(0)`, `h(2)`, `h(3)`, the verifier recovering `h(1)` from the running sum
(`src/sumcheck/rounds.rs:129`, the triple product `eq · a · b`;
`src/sumcheck/rounds.rs:227`, the fraction layer). Their tables start in the base field
and move to the extension at the first fold.

*Matrix product* (`src/sumcheck/matmul.rs`). For `C(i, t, m) = Σ_k A(i, t, k) · B(i, k, m)`
and a claim `C̃(r_i, r_t, r_m) = v`,

    v = Σ_{i, k} eq(r_i, i) · Ã(i, r_t, k) · B̃(i, k, r_m).

The prover restricts `A` on its free axis at `r_t` and `B` on its free axis at `r_m`,
one multiply-add per entry of `A` and of `B` (`src/sumcheck/matmul.rs:231`), which is
Thaler's cost: the size of the operands and not the number of multiplications. It then
sums `eq · A' · B'` over the instance variables with the triple prover, degree 3, and
over the contraction variables with the quadratic engine, degree 2, since `eq` is a
constant once the instance variables are bound (`src/sumcheck/matmul.rs:271`). The
verifier divides the running sum by `eq(r_i, ρ_i)` before the quadratic rounds and
receives the two claims `Ã(ρ_i, r_t, ρ_k)` and `B̃(ρ_i, ρ_k, r_m)`. An operand names its
instance, free and contraction axes in any position (`src/sumcheck/matmul.rs:37`), so
that `X · Wᵀ` restricts both operands on a leading or middle axis. An operand without
an instance axis is broadcast over the instances: this is how the six query heads of
a test row share the head-0 keys of the cache. This is DeepProve's Protocol 3 and its
batched variant Protocol 4, with `a = 1`, `b = 0`; the bias is a separate linear edge.

*Instance groups.* A product whose instance count is not a power of two is split into
groups of powers of two, the binary decomposition of the count from the largest group,
so that 96 instances are 64 and 32 (`src/gkr/proof.rs:300`). The instance axis leads
both operands, so that a group is a contiguous slice. A claim on the output decomposes
as `C̃(r_i, r) = Σ_j eq(p_j, r_i^top) · C̃_j(r_i^low, r)` over the groups, `p_j` the top
bits of the group's first instance. The prover sends every `C̃_j`, the verifier checks
the combination, and each group runs its own product
(`src/gkr/proof.rs:1242-1281`, `src/gkr/proof.rs:1705-1747`). As such, the padded
instances enter no sumcheck, and the dominant term, the N² pairs of the item
attention, carries no padding waste on its instance axis.

*Zero-check* (`src/sumcheck/zerocheck.rs:91`). For public scalars `c_j` and tensors
`T_j` of one layout, the relation is `Σ_j c_j T_j(x) = 0` at every padded `x`. The
verifier samples `ρ` and the prover shows

    0 = Σ_x eq(ρ, x) · Σ_j c_j T_j(x),

a sumcheck of degree 2 whose last round the verifier checks against
`eq(ρ, r) · Σ_j c_j T̃_j(r)`. It returns one claim per `T_j` at `r`. The rescales, the
divisions, the recompositions of limbs, the LayerNorm relations and the boundary
equalities are zero-checks.

*Element-wise product* (`src/sumcheck/hadamard.rs:95`). For `C(x) = A(x) · B(x_S)`, a
claim `C̃(r) = v` is `v = Σ_x eq(r, x) · Ã(x) · B̃(x_S)`, a sumcheck of degree 3 which
returns `Ã(ρ)` and `B̃(ρ_S)`. It serves the squares and the products of the LayerNorm,
the bias at the target column, the selector of the clamps and the select of the
exponential.

*Sum over an axis* (`src/sumcheck/tree.rs:29`). A multilinear polynomial satisfies
`T̃(0, y) + T̃(1, y) = 2 · T̃(½, y)` in each variable. As such, the sum over `ℓ`
variables is `2^ℓ · T̃(…, ½, …, ½, …)`, and a claim `S̃(r) = v` on the row sums is the
claim `T̃(r, ½^ℓ) = v / 2^ℓ` on the summand, with no message and no prover work. This
replaces the sum tree of the plan; DeepProve's "Phase 2" of the RMSNorm runs a
sumcheck for the same purpose.

*Vanishing product* (`src/sumcheck/tree.rs:291`). The product over one axis is a chain
of layers `P'(x) = P(0, x) · P(1, x)` over the first variable of the axis, each a
sumcheck `Σ_x eq(r, x) · P(0, x) · P(1, x)` of degree 3. Its two output values at
`(0, ρ)` and `(1, ρ)` are merged by linearity in the first variable into one claim at
`(μ, ρ)` for a fresh `μ`. The axis may be in the middle of the tensor. For the softmax
maximum the root is the zero tensor, so the verifier samples a point on the remaining
axes and starts from the claim `0` (`src/gkr/proof.rs:1574-1588`). This is the "grand
product" GKR of DeepProve's argmax (Protocol 9, step 5), used here to show that the
committed maximum is one of the scores.

*Fraction layer* (`src/sumcheck/fraction.rs:228`). The circuit of LogUp-GKR: from
pairs `(p, q)` over `(b, x)` the next layer is `p'(x) = p(0, x) q(1, x) + p(1, x) q(0, x)`
and `q'(x) = q(0, x) q(1, x)`. The claims `p̃'(r)` and `q̃'(r)` are batched by `λ` into
one sumcheck of degree 3,

    p̃'(r) + λ q̃'(r) = Σ_x eq(r, x) · [p(0,x) q(1,x) + p(1,x) q(0,x) + λ q(0,x) q(1,x)],

whose four values at `(0, ρ)` and `(1, ρ)` are merged by a challenge `μ` into claims on
`p` and `q` at `(μ, ρ)`. Part 7 builds the trees.

## 6.5 The walk

The prover and the verifier walk the graph in the same order, fixed by the graph alone
(`src/gkr/proof.rs:1-21`, `prove_values` at `src/gkr/proof.rs:721`, `verify_batch` at
`src/gkr/proof.rs:1368`). It works as follows:

1. *Bind the statement* (`src/gkr/proof.rs:482`): the digest of `Graph::describe`, the
   description of the commitment scheme with its parameters, every commitment made
   outside the proof with the digest of its members (name, layout, zero-padded flag),
   then, per witness, the digest of every public value and of every output. The
   prover then commits to all the advice of the proof in one commitment, in node
   order (`commit_lean`, `src/gkr/proof.rs:827`), and binds it;
2. *Prove the constraints*: first the LogUp instances, each of which grinds and samples
   its own `α` and `β` (Part 7, `src/gkr/proof.rs:987`), then the zero-checks and the
   vanishing products in their order (`src/gkr/proof.rs:1098-1153`);
3. *Put a claim on each output* at a fresh random point, which the verifier evaluates
   from the public output itself (`src/gkr/proof.rs:1156-1160`);
4. *Sweep the nodes* from the last to the first (`src/gkr/proof.rs:1164-1302`). A claim
   on a mask is checked by the verifier in closed form; the claims on a committed node
   which no edge defines are kept for the opening; the claims on a derived node are
   batched and reduced through its edge, and also kept when the node is committed;
5. *Open* every kept claim on every commitment it reaches, all together, by
   `Pcs::open_batch` (`src/gkr/proof.rs:930`). A claim on a public value is evaluated
   by the verifier (`src/gkr/proof.rs:1422-1430`).

The order of the constraints among themselves is free, since every commitment is
bound in step 1 before any challenge. The lookups come first, so that a tensor which a
lookup binds is rejected at that lookup.

```text
                 statement digest, chunk label (Part 9)
                              │
   bind: graph digest ─ scheme ─ com_W ─ com_X/com_KV/... ─ public values ─ outputs
                              │
                      commit advice (one group)
                              │
      ┌───────────────────────┴────────────────────────┐
      │ LogUp instances (grind, α, β, fraction trees)   │──► claims on looked-up columns,
      │ zero-checks, vanishing products                 │    multiplicities, table columns
      └───────────────────────┬────────────────────────┘
                              │ + claims on the outputs at random points
                              ▼
      sweep nodes N−1 … 0:  batch claims ─► reduce through the edge
                            (linear | hadamard | matmul | sum | relabel)
                              │
                              ▼
      kept claims on Input/Param/Advice/Limb/Multiplicity ─► one batched WHIR opening
```

The prover never checks a relation. It evaluates the derived tensors from whatever
advice it holds (`src/gkr/witness.rs:341`), and a value which breaks a relation
reaches the verifier, which is what the soundness tests rely on. `complete` derives
the honest limbs and multiplicities from the given advice and fails on a value outside
its range or a tuple outside its table (`src/gkr/witness.rs:505`). `complete_values`
returns the values of every node, so that `prove_evaluated` does not evaluate the
graph a second time (`src/gkr/witness.rs:495`, `src/gkr/proof.rs:683`).

*Several witnesses in one proof.* `prove_batch` proves several witnesses of one graph,
e.g. a batch of test rows (`src/gkr/proof.rs:619`). The commitments they share are
bound once, then the statement of each; their advice is one commitment; each LogUp
instance is proven once over the sites of every witness against the sum of their
multiplicities, whose claim the prover splits into one share per witness, which the
verifier adds up (`src/gkr/proof.rs:1027-1039`, `src/gkr/proof.rs:1511-1529`); their
zero-checks and sweeps follow each other; and each commitment is opened once at the
claims of all of them.

*The cost sheet.* Every step adds its counts and its time to the row of its cost
category, its site and its node type, in the columns of `qtab.cost`
(`src/gkr/cost.rs:35`, `src/gkr/cost.rs:76`). This is how the notes attribute a
prover's time to the attention, the LayerNorm or the commitments.

## 6.6 How the linear layers and the attention use the graph

A linear layer `clamp(⌊(x · Wᵀ + B) / 2^s⌋)` is built by `Arith::linear`
(`src/tabpfn/arith.rs:241`):

1. a `Matmul` edge of the tokens `x` against the parameter `W` of `com_W`, the training
   rows as the instance axis and the columns as the free axis in the one-time phase
   (`src/tabpfn/chunk.rs:261`), the columns alone in a query
   (`src/tabpfn/query.rs:62`);
2. a `Linear` edge for the bias, repeated over the real tokens (`Bias::Tokens`), or a
   `Hadamard` with a public one-hot to add it at the target column only (`Bias::Row`);
3. a rescale by the layer's shift `s`, the remainder range-checked to `s` bits, the
   quotient committed or reduced through (`src/gkr/graph.rs:956`);
4. the proven clamp of the quotient to the calibrated width of the site (Part 7,
   `src/tabpfn/arith.rs:188`).

The attention of v2 is built by `Arith::attention` (`src/tabpfn/arith.rs:474`): the
scores are a batched `Matmul` of the queries `(inst, rows, dim)` against the keys
`(inst, keys, dim)` with no rescale; the softmax is Part 7; the weighted sum is a
second `Matmul` of the raw exponentials `(inst, rows, keys)` against the values
`(inst, keys, dim)`; and the division per output is a zero-check (Part 7). The heads
are the instance axis of the feature attention, the columns that of the item
attention. In a query, the item attention takes the six query heads as its free axis
and the columns as its instances, so that the head-0 keys of the cache need no
instance axis of their own (`src/tabpfn/query.rs:195-204`).

The embedding reads the column embeddings of `com_W` through a public selection of
its first `G` rows, a `Matmul` against a public tensor (`src/tabpfn/query.rs:283-297`).
The cache is read by relabelings: the block's keys are the slice of `com_KV` at
`(kv, block) = (0, i)` (`src/tabpfn/query.rs:173-194`).

In the next part, we describe the non-linear relations which these products feed:
the softmax, the division, the LayerNorm, GELU and the clamps.
