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
use p3_sumcheck::generic_degree::{GenericDegreeProof, RoundProver};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::rounds::{DEGREE, FractionProver, insert_at};
use super::{Claim, Reduced, Result, SumcheckError, Transcript, log2};
use crate::poly::{eq_eval, eq_table};

/// Leaves read through a function rather than held: `at(i)` is the pair
/// `(p_i, q_i)`. A tree built `above` its leaves holds its layers from the first up,
/// and the reduction reads the leaves through `at` until its last sumcheck folds
/// them, so that the leaves are never held in the extension.
pub trait Leaves<EF>: Sync {
    fn len(&self) -> usize;
    fn at(&self, i: usize) -> (EF, EF);

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Leaves held as tables.
pub struct Held<'a, EF>(pub &'a [EF], pub &'a [EF]);

impl<EF: Field> Leaves<EF> for Held<'_, EF> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn at(&self, i: usize) -> (EF, EF) {
        (self.0[i], self.1[i])
    }
}

/// The layers of a fraction tree, from the leaves (layer 0, `n` variables) to the
/// root (layer `n`, one pair). Each layer sums out the first variable of the one below.
/// A tree built `above` its leaves holds its layers from `base = 1`.
pub struct FractionTree<EF> {
    base: usize,
    p: Vec<Vec<EF>>,
    q: Vec<Vec<EF>>,
}

impl<EF: Field> FractionTree<EF> {
    pub fn new(p: Vec<EF>, q: Vec<EF>) -> Self {
        assert_eq!(p.len(), q.len());
        let n = log2(p.len());
        let mut tree = Self {
            base: 0,
            p: vec![p],
            q: vec![q],
        };
        tree.grow(n);
        tree
    }

    /// The tree without its leaves: its first layer is made from `at` directly.
    pub fn above(leaves: &(impl Leaves<EF> + ?Sized)) -> Self {
        let n = log2(leaves.len());
        if n == 0 {
            let (p, q) = leaves.at(0);
            return Self::new(vec![p], vec![q]);
        }
        let half = leaves.len() / 2;
        let (p, q): (Vec<EF>, Vec<EF>) = (0..half)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|i| {
                let ((p0, q0), (p1, q1)) = (leaves.at(i), leaves.at(i + half));
                (p0 * q1 + p1 * q0, q0 * q1)
            })
            .unzip();
        let mut tree = Self {
            base: 1,
            p: vec![p],
            q: vec![q],
        };
        tree.grow(n - 1);
        tree
    }

    /// The `n` layers above the last one held.
    fn grow(&mut self, n: usize) {
        for _ in 0..n {
            let (p, q) = (self.p.last().unwrap(), self.q.last().unwrap());
            let half = p.len() / 2;
            let (p0, p1) = p.split_at(half);
            let (q0, q1) = q.split_at(half);
            let next_p: Vec<EF> = (0..half)
                .into_par_iter()
                .map(|i| p0[i] * q1[i] + p1[i] * q0[i])
                .collect();
            let next_q: Vec<EF> = (0..half).into_par_iter().map(|i| q0[i] * q1[i]).collect();
            self.p.push(next_p);
            self.q.push(next_q);
        }
    }

    /// Number of layers above the leaves.
    pub fn depth(&self) -> usize {
        self.base + self.p.len() - 1
    }

    /// The root pair `(p, q)` with `p / q = Σ_i p_i / q_i`.
    pub fn root(&self) -> (EF, EF) {
        (
            *self.p.last().unwrap().first().unwrap(),
            *self.q.last().unwrap().first().unwrap(),
        )
    }

    /// Layer `j`, or `None` for the leaves of a tree built above them or a layer
    /// already dropped.
    pub fn layer(&self, j: usize) -> Option<(&[EF], &[EF])> {
        let k = j.checked_sub(self.base)?;
        Some((self.p.get(k)?, self.q.get(k)?))
    }

    /// Drops layer `j` and those above it.
    fn truncate(&mut self, j: usize) {
        let k = j.saturating_sub(self.base);
        self.p.truncate(k);
        self.q.truncate(k);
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

/// Claims on layer `j` reduced to claims on layer `j − 1`, held by `tree` or, for
/// the leaves of a tree built above them, read through `leaves`.
pub fn prove_layer<F, EF, T>(
    shape: &FractionShape,
    tree: &FractionTree<EF>,
    leaves: Option<&dyn Leaves<EF>>,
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
    let r = &claims[0].point;
    let mut prover = match (tree.layer(j - 1), leaves) {
        (Some((p, q)), _) => FractionProver::new(eq_table(r), p, q, lambda),
        (None, Some(leaves)) if j == 1 => FractionProver::lazy(eq_table(r), leaves, lambda),
        _ => {
            return Err(SumcheckError::Shape(format!(
                "layer {} of the tree is not held",
                j - 1
            )));
        }
    };
    let claimed = claims[0].value + lambda * claims[1].value;
    let (sumcheck, rho) = prover.prove::<F, T>(t, shape.depth - j, DEGREE, 0, claimed);
    let (_, values) = prover.finish();
    t.observe_exts(&values);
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
    check_depth(shape, tree)?;
    let mut claims = root.clone();
    let mut layers = Vec::with_capacity(shape.depth);
    for j in (1..=shape.depth).rev() {
        let (proof, below) = prove_layer(shape, tree, None, j, &claims, t)?;
        layers.push(proof);
        claims = below;
    }
    Ok((FractionProof { layers }, claims))
}

/// As `prove`, the layers dropped as the reduction passes them and the leaves of a
/// tree built `above` them read through `leaves`: the same proof, at the memory of
/// the layers from the first up.
pub fn prove_lean<F, EF, T>(
    shape: &FractionShape,
    mut tree: FractionTree<EF>,
    leaves: &dyn Leaves<EF>,
    root: &[Claim<EF>; 2],
    t: &mut T,
) -> Reduced<FractionProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check_depth(shape, &tree)?;
    let mut claims = root.clone();
    let mut layers = Vec::with_capacity(shape.depth);
    for j in (1..=shape.depth).rev() {
        let (proof, below) = prove_layer(shape, &tree, Some(leaves), j, &claims, t)?;
        tree.truncate(j - 1);
        layers.push(proof);
        claims = below;
    }
    Ok((FractionProof { layers }, claims))
}

fn check_depth<EF: Field>(shape: &FractionShape, tree: &FractionTree<EF>) -> Result<()> {
    if tree.depth() != shape.depth {
        return Err(SumcheckError::Shape(format!(
            "a tree of depth {} for a shape of depth {}",
            tree.depth(),
            shape.depth
        )));
    }
    Ok(())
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
            let (lp, lq) = self.layer(0).unwrap();
            let (mut leaves_p, mut leaves_q) = (lp.to_vec(), lq.to_vec());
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

    /// A tree built above its leaves has the root of the full tree, and its lean
    /// reduction is the same proof, at every depth from none to five.
    #[test]
    fn lean_is_the_same_proof() {
        let mut rng = SmallRng::seed_from_u64(7);
        for n in 0..=5 {
            let p: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
            let q: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
            let full = FractionTree::new(p.clone(), q.clone());
            let leaves = Held(&p, &q);
            let lean = FractionTree::above(&leaves);
            assert_eq!(lean.depth(), n);
            assert_eq!(lean.root(), full.root());
            let shape = FractionShape::new(n, "p", "q");
            let root = shape.root_claims(full.root().0, full.root().1);
            let mut ta = new_transcript(b"fr");
            let a = prove::<F, EF, _>(&shape, &full, &root, &mut ta).unwrap();
            let mut tb = new_transcript(b"fr");
            let b = prove_lean::<F, EF, _>(&shape, lean, &leaves, &root, &mut tb).unwrap();
            assert_eq!(
                serde_json::to_string(&a.0).unwrap(),
                serde_json::to_string(&b.0).unwrap()
            );
            assert_eq!(a.1, b.1);
        }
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
