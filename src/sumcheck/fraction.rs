//! The degree-three layer of a fraction tree (plan, Section 3.2), the circuit of
//! LogUp-GKR (`logup`). From pairs `(p, q)` over variables `(b, x)`, the
//! next layer is `p'(x) = p(0,x) q(1,x) + p(1,x) q(0,x)` and `q'(x) = q(0,x) q(1,x)`,
//! so that `p'/q'` summed over `x` is `Σ p/q` summed over `(b, x)`; the root of a
//! tree of `n` layers is the fraction `Σ_i p_i / q_i`. Claims `p'(r)` and `q'(r)`
//! are batched by a challenge `λ` into one sumcheck of degree three,
//! `Σ_x eq(r, x) · [p(0,x) q(1,x) + p(1,x) q(0,x) + λ q(0,x) q(1,x)]`, whose four
//! output claims at `(0, ρ)` and `(1, ρ)` are merged, by linearity in the first
//! variable, into claims on `p` and `q` at `(μ, ρ)` for a challenge `μ`.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field};
use p3_sumcheck::generic_degree::GenericDegreeProof;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::rounds::{self, DEGREE, FractionProver, insert_at};
use super::{Claim, Reduced, Result, SumcheckError, Transcript, log2};
use crate::poly::{EF, F, eq_eval, eq_table};
use crate::zk::{Masks, SClaim};

/// The layers of a fraction tree, from the leaves (layer 0, `n` variables) to the
/// root (layer `n`, one pair). Each layer sums out the first variable of the one below.
pub struct FractionTree<EF> {
    p: Vec<Vec<EF>>,
    q: Vec<Vec<EF>>,
}

impl<EF: Field> FractionTree<EF> {
    pub fn new(p: Vec<EF>, q: Vec<EF>) -> Self {
        assert_eq!(p.len(), q.len());
        let n = log2(p.len());
        let mut tree = Self {
            p: vec![p],
            q: vec![q],
        };
        for j in 0..n {
            let (p, q) = (&tree.p[j], &tree.q[j]);
            let half = p.len() / 2;
            let (p0, p1) = p.split_at(half);
            let (q0, q1) = q.split_at(half);
            let next_p: Vec<EF> = (0..half)
                .into_par_iter()
                .map(|i| p0[i] * q1[i] + p1[i] * q0[i])
                .collect();
            let next_q: Vec<EF> = (0..half).into_par_iter().map(|i| q0[i] * q1[i]).collect();
            tree.p.push(next_p);
            tree.q.push(next_q);
        }
        tree
    }

    /// Number of layers above the leaves.
    pub fn depth(&self) -> usize {
        self.p.len() - 1
    }

    /// The root pair `(p, q)` with `p / q = Σ_i p_i / q_i`.
    pub fn root(&self) -> (EF, EF) {
        let n = self.depth();
        (self.p[n][0], self.q[n][0])
    }

    pub fn layer(&self, j: usize) -> (&[EF], &[EF]) {
        (&self.p[j], &self.q[j])
    }
}

/// The names of the leaf tensors and the depth of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FractionShape {
    depth: usize,
    p_name: String,
    q_name: String,
}

impl FractionShape {
    pub fn new(depth: usize, p_name: &str, q_name: &str) -> Self {
        Self {
            depth,
            p_name: p_name.to_string(),
            q_name: q_name.to_string(),
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    /// The names of the pair at layer `j`: the leaves' names at 0, `name@j` above.
    pub fn names(&self, j: usize) -> (String, String) {
        if j == 0 {
            (self.p_name.clone(), self.q_name.clone())
        } else {
            (
                format!("{}@{j}", self.p_name),
                format!("{}@{j}", self.q_name),
            )
        }
    }

    /// The claims on the root, named like the other layers.
    pub fn root_claims<EF>(&self, p: EF, q: EF) -> [Claim<EF>; 2] {
        let (pn, qn) = self.names(self.depth);
        [Claim::new(&pn, vec![], p), Claim::new(&qn, vec![], q)]
    }

    fn check(&self, j: usize, claims: &[Claim<impl Clone>; 2]) -> Result<()> {
        if j == 0 || j > self.depth {
            return Err(SumcheckError::Shape(format!(
                "layer {j} of a tree of depth {}",
                self.depth
            )));
        }
        let (pn, qn) = self.names(j);
        for (c, name) in claims.iter().zip([pn, qn]) {
            if c.tensor != name {
                return Err(SumcheckError::Claim(format!(
                    "a claim on {} where layer {j} is {name}",
                    c.tensor
                )));
            }
            if c.point.len() != self.depth - j {
                return Err(SumcheckError::Claim(format!(
                    "a point of {} coordinates on layer {j} of {} variables",
                    c.point.len(),
                    self.depth - j
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FractionLayerProof<F, EF> {
    sumcheck: GenericDegreeProof<F, EF>,
    values: [EF; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FractionProof<F, EF> {
    layers: Vec<FractionLayerProof<F, EF>>,
}

impl<F, EF> FractionProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.sumcheck.round_polys.iter().map(Vec::len).sum::<usize>() + 4)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Claims on layer `j` reduced to claims on layer `j − 1`.
pub fn prove_layer<F, EF, T>(
    shape: &FractionShape,
    tree: &FractionTree<EF>,
    j: usize,
    claims: &[Claim<EF>; 2],
    t: &mut T,
) -> Reduced<FractionLayerProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(j, claims)?;
    t.observe_claim(&claims[0]);
    t.observe_claim(&claims[1]);
    let lambda = t.sample_ext();
    let (p, q) = tree.layer(j - 1);
    let r = &claims[0].point;
    let mut prover = FractionProver::new(eq_table(r), p, q, lambda);
    let claimed = claims[0].value + lambda * claims[1].value;
    let (sumcheck, rho) = rounds::generic(&mut prover, t, shape.depth - j, claimed);
    let (_, values) = prover.finish();
    t.send_exts(&values);
    let mu = t.sample_ext();
    let below = merged_claims(shape, j - 1, rho.as_slice(), &values, mu);
    Ok((FractionLayerProof { sumcheck, values }, below))
}

fn merged_claims<EF: Field>(
    shape: &FractionShape,
    below: usize,
    rho: &[EF],
    values: &[EF; 4],
    mu: EF,
) -> [Claim<EF>; 2] {
    let [p0, p1, q0, q1] = *values;
    let point = insert_at(rho, 0, mu);
    let (pn, qn) = shape.names(below);
    [
        Claim::new(&pn, point.clone(), p0 + mu * (p1 - p0)),
        Claim::new(&qn, point, q0 + mu * (q1 - q0)),
    ]
}

pub fn verify_layer<F, EF, T>(
    shape: &FractionShape,
    j: usize,
    claims: &[Claim<EF>; 2],
    proof: &FractionLayerProof<F, EF>,
    t: &mut T,
) -> Result<[Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(j, claims)?;
    t.observe_claim(&claims[0]);
    t.observe_claim(&claims[1]);
    let lambda = t.sample_ext();
    if proof.sumcheck.claimed_sum != claims[0].value + lambda * claims[1].value {
        return Err(SumcheckError::Claim(
            "the proof starts from another value than the batched claims".into(),
        ));
    }
    let (rho, final_sum) = proof
        .sumcheck
        .verify(t, shape.depth - j, DEGREE, 0)
        .map_err(|e| SumcheckError::Rejected(e.to_string()))?;
    let [p0, p1, q0, q1] = proof.values;
    let expected =
        eq_eval(&claims[0].point, rho.as_slice()) * (p0 * q1 + p1 * q0 + lambda * q0 * q1);
    if final_sum != expected {
        return Err(SumcheckError::Rejected(format!(
            "layer {j}: the final sum is not the layer relation at the challenges"
        )));
    }
    t.observe_exts(&proof.values);
    let mu = t.sample_ext();
    Ok(merged_claims(
        shape,
        j - 1,
        rho.as_slice(),
        &proof.values,
        mu,
    ))
}

/// From the root claims down to claims on the leaves.
pub fn prove<F, EF, T>(
    shape: &FractionShape,
    tree: &FractionTree<EF>,
    root: &[Claim<EF>; 2],
    t: &mut T,
) -> Reduced<FractionProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if tree.depth() != shape.depth {
        return Err(SumcheckError::Shape(format!(
            "a tree of depth {} for a shape of depth {}",
            tree.depth(),
            shape.depth
        )));
    }
    let mut claims = root.clone();
    let mut layers = Vec::with_capacity(shape.depth);
    for j in (1..=shape.depth).rev() {
        let (proof, below) = prove_layer(shape, tree, j, &claims, t)?;
        layers.push(proof);
        claims = below;
    }
    Ok((FractionProof { layers }, claims))
}

pub fn verify<F, EF, T>(
    shape: &FractionShape,
    root: &[Claim<EF>; 2],
    proof: &FractionProof<F, EF>,
    t: &mut T,
) -> Result<[Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if proof.layers.len() != shape.depth {
        return Err(SumcheckError::Rejected(format!(
            "{} layers for a tree of depth {}",
            proof.layers.len(),
            shape.depth
        )));
    }
    let mut claims = root.clone();
    for (j, layer) in (1..=shape.depth).rev().zip(&proof.layers) {
        claims = verify_layer(shape, j, &claims, layer, t)?;
    }
    Ok(claims)
}

/// `verify` on a masked proof (M11): from the claims on the root, whose values are
/// forms, to the claims on the leaves.
pub fn verify_masked<T>(
    shape: &FractionShape,
    root: &[SClaim; 2],
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<[SClaim; 2]>
where
    T: Transcript<F, EF>,
{
    let mut claims = root.clone();
    for j in (1..=shape.depth).rev() {
        let (pn, qn) = shape.names(j);
        for (c, name) in claims.iter().zip([&pn, &qn]) {
            if &c.tensor != name || c.point.len() != shape.depth - j {
                return Err(SumcheckError::Claim(format!(
                    "a claim on {} where layer {j} is {name}",
                    c.tensor
                )));
            }
        }
        crate::zk::observe_claim(t, &claims[0]);
        crate::zk::observe_claim(t, &claims[1]);
        let lambda: EF = t.sample_ext();
        let claimed = &claims[0].value + &claims[1].value.scale(lambda);
        let (rho, final_sum) = rounds::verify_masked(zk, shape.depth - j, claimed, t)?;
        let v = zk.read(t, 4).map_err(SumcheckError::Rejected)?;
        let eq = eq_eval(&claims[0].point, &rho);
        zk.book.equal_products(
            &final_sum,
            &[
                (eq, &v[0], &v[3]),
                (eq, &v[1], &v[2]),
                (eq * lambda, &v[2], &v[3]),
            ],
        );
        let mu: EF = t.sample_ext();
        let point = insert_at(&rho, 0, mu);
        let (pb, qb) = shape.names(j - 1);
        claims = [
            SClaim::new(&pb, point.clone(), &v[0] + &(&v[1] - &v[0]).scale(mu)),
            SClaim::new(&qb, point, &v[2] + &(&v[3] - &v[2]).scale(mu)),
        ];
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, Layout, Tensor};
    use crate::sumcheck::new_transcript;

    impl FractionTree<EF> {
        /// The leaves mutated, for the soundness tests: the layers are recomputed.
        fn with_leaf(&self, index: usize, p: EF, q: EF) -> Self {
            let mut leaves_p = self.p[0].clone();
            let mut leaves_q = self.q[0].clone();
            leaves_p[index] = p;
            leaves_q[index] = q;
            Self::new(leaves_p, leaves_q)
        }
    }

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    /// A tree of five layers from a root claim to the leaves: the root is the naive
    /// `Σ p_i / q_i`, the leaf claims pass the naive evaluation, and a mutated leaf,
    /// a mutated root and a mutated proof value are rejected.
    #[test]
    fn full_tree() {
        let mut rng = SmallRng::seed_from_u64(31);
        let n = 5;
        let p: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let q: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let tree = FractionTree::new(p.clone(), q.clone());
        let (rp, rq) = tree.root();
        let naive: EF = p.iter().zip(&q).map(|(&a, &b)| a * b.inverse()).sum();
        assert_eq!(rp * rq.inverse(), naive);

        let shape = FractionShape::new(n, "p", "q");
        let root = shape.root_claims(rp, rq);
        let mut tp = new_transcript(b"fr");
        let (proof, leaves) = prove::<F, EF, _>(&shape, &tree, &root, &mut tp).unwrap();
        let mut tv = new_transcript(b"fr");
        assert_eq!(verify(&shape, &root, &proof, &mut tv).unwrap(), leaves);
        let layout = Layout::new(&[("x", 1 << n)]).unwrap();
        let pt = Tensor::new(layout.clone(), p.clone()).unwrap();
        let qt = Tensor::new(layout, q.clone()).unwrap();
        assert_eq!(leaves[0].tensor, "p");
        assert_eq!(leaves[0].point, leaves[1].point);
        assert_eq!(leaves[0].value, pt.eval_naive(&leaves[0].point));
        assert_eq!(leaves[1].value, qt.eval_naive(&leaves[1].point));
        assert_eq!(proof.len(), 3 * (1 + 2 + 3 + 4) + 4 * 5);

        let bad = tree.with_leaf(9, p[9] + EF::ONE, q[9]);
        let mut tp = new_transcript(b"fr");
        let (proof, _) = prove::<F, EF, _>(&shape, &bad, &root, &mut tp).unwrap();
        let mut tv = new_transcript(b"fr");
        assert!(matches!(
            verify(&shape, &root, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));

        let wrong = shape.root_claims(rp + EF::ONE, rq);
        let mut tp = new_transcript(b"fr");
        let (proof, _) = prove::<F, EF, _>(&shape, &tree, &wrong, &mut tp).unwrap();
        let mut tv = new_transcript(b"fr");
        assert!(matches!(
            verify(&shape, &wrong, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));

        let mut tp = new_transcript(b"fr");
        let (mut proof, _) = prove::<F, EF, _>(&shape, &tree, &root, &mut tp).unwrap();
        proof.layers[2].values[3] += EF::ONE;
        let mut tv = new_transcript(b"fr");
        assert!(verify(&shape, &root, &proof, &mut tv).is_err());
        // The wrong names on a claim.
        let mut tv = new_transcript(b"fr");
        let misnamed = [root[1].clone(), root[0].clone()];
        assert!(matches!(
            verify(&shape, &misnamed, &proof, &mut tv),
            Err(SumcheckError::Claim(_))
        ));
    }

    /// A tree of one layer, and a tree of none.
    #[test]
    fn small_trees() {
        let p = vec![EF::from_u64(3), EF::from_u64(5)];
        let q = vec![EF::from_u64(7), EF::from_u64(11)];
        let tree = FractionTree::new(p.clone(), q.clone());
        assert_eq!(
            tree.root(),
            (EF::from_u64(3 * 11 + 5 * 7), EF::from_u64(77))
        );
        let shape = FractionShape::new(1, "p", "q");
        let root = shape.root_claims(tree.root().0, tree.root().1);
        let mut tp = new_transcript(b"fr");
        let (proof, leaves) = prove::<F, EF, _>(&shape, &tree, &root, &mut tp).unwrap();
        let mut tv = new_transcript(b"fr");
        assert_eq!(verify(&shape, &root, &proof, &mut tv).unwrap(), leaves);
        let mu = leaves[0].point[0];
        assert_eq!(leaves[0].value, p[0] + mu * (p[1] - p[0]));
        let flat = FractionTree::new(vec![EF::ONE], vec![EF::TWO]);
        assert_eq!(flat.depth(), 0);
        assert_eq!(flat.root(), (EF::ONE, EF::TWO));
    }
}
