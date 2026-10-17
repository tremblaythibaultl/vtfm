//! The sumcheck drivers chained as the graph prover of M4 will chain them, on
//! model-shaped tensors: a linear layer with its rescale, and an attention block
//! with its head split, scores, softmax selection product, row sums and weighted
//! sum. Every claim a driver returns is checked by a naive evaluation of the tensor
//! it names. The large cases are `#[ignore]` and run with
//! `cargo test --release -- --ignored`.

use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use zktfm::model::IntTensor;
use zktfm::poly::{EF, F, Layout, Tensor, embed};
use zktfm::sumcheck::matmul::{self, MatmulShape, Operand};
use zktfm::sumcheck::tree::{self, ProductShape, ProductTree, reduce_sum};
use zktfm::sumcheck::zerocheck::{self, ZeroCheckShape};
use zktfm::sumcheck::{Claim, batch, new_transcript};

fn ext(rng: &mut SmallRng) -> EF {
    EF::from_basis_coefficients_fn(|_| rng.random::<F>())
}

fn point(rng: &mut SmallRng, n: usize) -> Vec<EF> {
    (0..n).map(|_| ext(rng)).collect()
}

fn int(rng: &mut SmallRng, shape: &[usize], bound: i64) -> IntTensor {
    let n = shape.iter().product();
    IntTensor::new(
        shape.to_vec(),
        (0..n).map(|_| rng.random_range(-bound..bound)).collect(),
    )
}

/// `(T, n) · (m, n)ᵀ` on integers.
fn x_wt(x: &IntTensor, w: &IntTensor) -> IntTensor {
    let (t, n, m) = (x.shape[0], x.shape[1], w.shape[0]);
    let mut out = vec![0i64; t * m];
    for i in 0..t {
        for j in 0..m {
            out[i * m + j] = (0..n).map(|k| x.get(&[i, k]) * w.get(&[j, k])).sum();
        }
    }
    IntTensor::new(vec![t, m], out)
}

/// A linear layer `acc = X · Wᵀ` rescaled to `q` with remainder `r`: a claim on `q`
/// from a consumer, batched with a second one, reduced through the zero-check to
/// claims on `acc`, `q` and `r`, and the claim on `acc` through the matrix product
/// to claims on `X` and `W`.
#[test]
fn linear_layer_with_rescale() {
    let mut rng = SmallRng::seed_from_u64(101);
    let (t, n, m, s) = (5, 12, 6, 10u32);
    let x_int = int(&mut rng, &[t, n], 1 << 12);
    let w_int = int(&mut rng, &[m, n], 1 << 8);
    let acc_int = x_wt(&x_int, &w_int);
    let q_int = IntTensor::new(vec![t, m], acc_int.data.iter().map(|&a| a >> s).collect());
    let r_int = IntTensor::new(
        vec![t, m],
        acc_int.data.iter().map(|&a| a & ((1 << s) - 1)).collect(),
    );
    let x = Tensor::<F>::from_int(&["token", "in"], &x_int).unwrap();
    let w = Tensor::<F>::from_int(&["out", "in"], &w_int).unwrap();
    let acc = Tensor::<F>::from_int(&["token", "out"], &acc_int).unwrap();
    let q = Tensor::<F>::from_int(&["token", "out"], &q_int).unwrap();
    let r = Tensor::<F>::from_int(&["token", "out"], &r_int).unwrap();

    // Two consumers of q, batched into one claim.
    let claims: Vec<Claim<EF>> = (0..2)
        .map(|_| {
            let p = point(&mut rng, q.num_variables());
            Claim::new("q", p.clone(), q.eval_naive(&p))
        })
        .collect();
    let mut tp = new_transcript(b"layer");
    let mut tv = new_transcript(b"layer");
    let (bp, q_claim) = batch::prove(&q, "q", &claims, &mut tp).unwrap();
    assert_eq!(
        batch::verify(q.num_variables(), "q", &claims, &bp, &mut tv).unwrap(),
        q_claim
    );
    assert_eq!(q_claim.value, q.eval_naive(&q_claim.point));

    // The rescale relation, which also yields a claim on q at another point.
    let zc = ZeroCheckShape::new(
        acc.layout(),
        &[
            ("acc", F::ONE),
            ("q", -F::from_u64(1 << s)),
            ("r", F::NEG_ONE),
        ],
    )
    .unwrap();
    let (zp, zc_claims) = zerocheck::prove::<F, EF, _>(&zc, &[&acc, &q, &r], &mut tp).unwrap();
    assert_eq!(zerocheck::verify(&zc, &zp, &mut tv).unwrap(), zc_claims);
    for (c, tensor) in zc_claims.iter().zip([&acc, &q, &r]) {
        assert_eq!(c.value, tensor.eval_naive(&c.point));
    }

    // The claim on acc through Thaler's product.
    let shape = MatmulShape::new(
        x.layout(),
        Operand::new("X", None, "token", "in"),
        w.layout(),
        Operand::new("W", None, "out", "in"),
        acc.layout(),
    )
    .unwrap();
    let (mp, [xc, wc]) = matmul::prove(&shape, &x, &w, &zc_claims[0], &mut tp).unwrap();
    assert_eq!(
        matmul::verify(&shape, &zc_claims[0], &mp, &mut tv).unwrap(),
        [xc.clone(), wc.clone()]
    );
    assert_eq!(xc.value, x.eval_naive(&xc.point));
    assert_eq!(wc.value, w.eval_naive(&wc.point));
    // The two transcripts are in the same state.
    let mut a = tp;
    let mut b = tv;
    assert_eq!(
        zktfm::sumcheck::Transcript::<F, EF>::sample_ext(&mut a),
        zktfm::sumcheck::Transcript::<F, EF>::sample_ext(&mut b)
    );
}

/// An attention block on H = 3 heads of D = 4 lanes, S = 6 keys and T = 5 queries:
/// the head split of Q as a relabeling and a transpose, the batched scores, the
/// product which selects the maximum, the row sums by the half point and the
/// weighted sum, with every claim checked naively.
#[test]
fn attention_block() {
    let mut rng = SmallRng::seed_from_u64(102);
    let (h, d, s, t) = (3usize, 4usize, 6usize, 5usize);
    let q_flat = int(&mut rng, &[t, h * d], 1 << 6);
    let k_int = int(&mut rng, &[h, s, d], 1 << 6);
    let v_int = int(&mut rng, &[h, s, d], 1 << 6);
    // Scores per head, (h, t, s).
    let mut scores = vec![0i64; h * t * s];
    for i in 0..h {
        for a in 0..t {
            for b in 0..s {
                scores[(i * t + a) * s + b] = (0..d)
                    .map(|l| q_flat.get(&[a, i * d + l]) * k_int.get(&[i, b, l]))
                    .sum();
            }
        }
    }
    let scores_int = IntTensor::new(vec![h, t, s], scores.clone());
    // The maximum of each row and the leaves d_i + 1 − mask_i of the selection product.
    let s_pad = s.next_power_of_two();
    let mut leaves = vec![0i64; h * t * s];
    let mut sums = vec![0i64; h * t];
    let mut e = vec![0i64; h * t * s];
    for row in 0..h * t {
        let m = *scores[row * s..(row + 1) * s].iter().max().unwrap();
        for b in 0..s {
            leaves[row * s + b] = m - scores[row * s + b];
            // A stand-in for the exponential: 2^(10) − (m − score), nonnegative.
            e[row * s + b] = (1 << 10) - (m - scores[row * s + b]).min(1 << 10);
            sums[row] += e[row * s + b];
        }
    }
    let leaves_f: Vec<F> = leaves.iter().map(|&z| embed(z)).collect();
    let leaf_layout = Layout::new(&[("head", h), ("query", t), ("key", s)]).unwrap();
    let mut leaves_t = Tensor::from_values(leaf_layout.clone(), &leaves_f).unwrap();
    // Padded keys of a real row are 1, the plan's `d_i + 1 − mask_i`.
    for i in 0..h {
        for a in 0..t {
            for b in s..s_pad {
                let idx = leaf_layout.flat_index(&[i, a, b]);
                leaves_t.evals_mut()[idx] = F::ONE;
            }
        }
    }
    let e_int = IntTensor::new(vec![h, t, s], e.clone());
    let sums_int = IntTensor::new(vec![h, t], sums);
    // The weighted sum O(h, t, d) = Σ_s e(h, t, s) V(h, s, d).
    let mut o = vec![0i64; h * t * d];
    for i in 0..h {
        for a in 0..t {
            for l in 0..d {
                o[(i * t + a) * d + l] = (0..s)
                    .map(|b| e_int.get(&[i, a, b]) * v_int.get(&[i, b, l]))
                    .sum();
            }
        }
    }
    let o_int = IntTensor::new(vec![h, t, d], o);

    let q = Tensor::<F>::from_int(&["query", "e"], &q_flat)
        .unwrap()
        .split_axis("e", ("head", h), ("lane", d))
        .unwrap()
        .transpose_copy(&["head", "query", "lane"])
        .unwrap();
    let k = Tensor::<F>::from_int(&["head", "key", "lane"], &k_int).unwrap();
    let v = Tensor::<F>::from_int(&["head", "key", "lane"], &v_int).unwrap();
    let scores_t = Tensor::<F>::from_int(&["head", "query", "key"], &scores_int).unwrap();
    let e_t = Tensor::<F>::from_int(&["head", "query", "key"], &e_int).unwrap();
    let sums_t = Tensor::<F>::from_int(&["head", "query"], &sums_int).unwrap();
    let o_t = Tensor::<F>::from_int(&["head", "query", "lane"], &o_int).unwrap();
    let mut tp = new_transcript(b"attention");
    let mut tv = new_transcript(b"attention");

    // The weighted sum: a claim on O to claims on e and V.
    let pv = MatmulShape::new(
        e_t.layout(),
        Operand::new("e", Some("head"), "query", "key"),
        v.layout(),
        Operand::new("V", Some("head"), "lane", "key"),
        o_t.layout(),
    )
    .unwrap();
    let p = point(&mut rng, o_t.num_variables());
    let o_claim = Claim::new("O", p.clone(), o_t.eval_naive(&p));
    let (proof, [ec, vc]) = matmul::prove(&pv, &e_t, &v, &o_claim, &mut tp).unwrap();
    assert_eq!(
        matmul::verify(&pv, &o_claim, &proof, &mut tv).unwrap(),
        [ec.clone(), vc.clone()]
    );
    assert_eq!(ec.value, e_t.eval_naive(&ec.point));
    assert_eq!(vc.value, v.eval_naive(&vc.point));

    // The row sums: a claim on S reduces to a claim on e at the half point.
    let p = point(&mut rng, sums_t.num_variables());
    let s_claim = Claim::new("S", p.clone(), sums_t.eval_naive(&p));
    let e_claim = reduce_sum(e_t.layout(), "key", "e", &s_claim).unwrap();
    assert_eq!(e_claim.value, e_t.eval_naive(&e_claim.point));

    // The selection product: the root is zero on every row.
    let tree = ProductTree::new(&leaves_t, "key").unwrap();
    let root = tree.root();
    assert!(root.evals().iter().all(|z| z.is_zero()));
    let ps = ProductShape::new(&leaf_layout, "key", "d", "zero").unwrap();
    let p = point(&mut rng, root.num_variables());
    let root_claim = Claim::new("zero", p, EF::ZERO);
    let (proof, leaf) = tree::prove(&ps, &tree, &root_claim, &mut tp).unwrap();
    assert_eq!(
        tree::verify(&ps, &root_claim, &proof, &mut tv).unwrap(),
        leaf
    );
    assert_eq!(leaf.value, leaves_t.eval_naive(&leaf.point));
    // The leaves are linear in the maximum and the scores: the claim on d at the
    // real keys is a claim on the scores, which goes through the scores product.
    let p = point(&mut rng, scores_t.num_variables());
    let sc = Claim::new("scores", p.clone(), scores_t.eval_naive(&p));
    let qk = MatmulShape::new(
        q.layout(),
        Operand::new("Q", Some("head"), "query", "lane"),
        k.layout(),
        Operand::new("K", Some("head"), "key", "lane"),
        scores_t.layout(),
    )
    .unwrap();
    let (proof, [qc, kc]) = matmul::prove(&qk, &q, &k, &sc, &mut tp).unwrap();
    assert_eq!(
        matmul::verify(&qk, &sc, &proof, &mut tv).unwrap(),
        [qc.clone(), kc.clone()]
    );
    assert_eq!(qc.value, q.eval_naive(&qc.point));
    assert_eq!(kc.value, k.eval_naive(&kc.point));
    // The claim on the transposed Q is a claim on the flat activation with the
    // variables permuted: (head, query, lane) to (query, head, lane).
    let flat = Tensor::<F>::from_int(&["query", "e"], &q_flat).unwrap();
    let hp = &qc.point;
    let permuted: Vec<EF> = [&hp[2..5], &hp[0..2], &hp[5..7]].concat();
    assert_eq!(qc.value, flat.eval_naive(&permuted));
}

/// The zero-check and the batched product at 2^20 terms, the smallest benchmark size.
#[test]
#[ignore = "2^20 terms; run with --release -- --ignored"]
fn million_terms() {
    let mut rng = SmallRng::seed_from_u64(103);
    let n = 20;
    let layout = Layout::new(&[("x", 1 << n)]).unwrap();
    let q: Vec<F> = (0..1 << n)
        .map(|_| embed(rng.random_range(-(1i64 << 20)..1 << 20)))
        .collect();
    let r: Vec<F> = (0..1 << n)
        .map(|_| embed(rng.random_range(0..1i64 << 12)))
        .collect();
    let acc: Vec<F> = q
        .iter()
        .zip(&r)
        .map(|(&q, &r)| q * F::from_u64(1 << 12) + r)
        .collect();
    let to = |v: Vec<F>| Tensor::new(layout.clone(), v).unwrap();
    let (acc, q, r) = (to(acc), to(q), to(r));
    let zc = ZeroCheckShape::new(
        &layout,
        &[
            ("acc", F::ONE),
            ("q", -F::from_u64(1 << 12)),
            ("r", F::NEG_ONE),
        ],
    )
    .unwrap();
    let mut tp = new_transcript(b"big");
    let mut tv = new_transcript(b"big");
    let (proof, claims) = zerocheck::prove::<F, EF, _>(&zc, &[&acc, &q, &r], &mut tp).unwrap();
    assert_eq!(zerocheck::verify(&zc, &proof, &mut tv).unwrap(), claims);
    assert_eq!(claims[1].value, q.eval(&claims[1].point));

    // 8 instances of (256 × 256) times (256 × 256)ᵀ: 2^20 entries touched.
    let a_int = int(&mut rng, &[8, 256, 256], 1 << 20);
    let b_int = int(&mut rng, &[8, 256, 256], 1 << 20);
    let a = Tensor::<F>::from_int(&["head", "t", "k"], &a_int).unwrap();
    let b = Tensor::<F>::from_int(&["head", "m", "k"], &b_int).unwrap();
    let out = Layout::new(&[("head", 8), ("t", 256), ("m", 256)]).unwrap();
    let shape = MatmulShape::new(
        a.layout(),
        Operand::new("A", Some("head"), "t", "k"),
        b.layout(),
        Operand::new("B", Some("head"), "m", "k"),
        &out,
    )
    .unwrap();
    let p = point(&mut rng, out.num_variables());
    let restricted =
        matmul::restrict(&shape, &a, &b, &Claim::new("C", p.clone(), EF::ZERO)).unwrap();
    let claim = Claim::new("C", p, restricted.sum());
    let (proof, claims) = matmul::prove_restricted(&shape, restricted, &claim, &mut tp).unwrap();
    assert_eq!(
        matmul::verify(&shape, &claim, &proof, &mut tv).unwrap(),
        claims
    );
    assert_eq!(claims[0].value, a.eval(&claims[0].point));
    assert_eq!(claims[1].value, b.eval(&claims[1].point));
}
