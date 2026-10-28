//! The sum and the product over one axis of a tensor (plan, Section 5: the softmax
//! row sum and the product which selects the maximum).
//!
//! The sum needs no sumcheck. The sum of a multilinear polynomial over `ℓ` of its
//! variables is `2^ℓ` times its value at `½` on those variables, since
//! `T(0) + T(1) = 2 T(½)` on each. A claim `S(r)` on the row sums is therefore the
//! claim `T(r, ½, …, ½) = S(r) / 2^ℓ` on the summand, with no prover work; this
//! replaces the sum tree of the plan.
//!
//! The product is a chain of layers `P'(x) = P(0, x) · P(1, x)` over the first
//! variable of the axis, each a sumcheck of degree three,
//! `Σ_x eq(r, x) · P(0, x) · P(1, x)`, whose two output claims at `(0, ρ)` and
//! `(1, ρ)` are merged by a challenge `μ` into one claim at `(μ, ρ)`. The root is
//! the product over the axis, a tensor over the other axes, which the consumer
//! knows (zero for the softmax maximum).

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PrimeCharacteristicRing};
use p3_sumcheck::generic_degree::GenericDegreeProof;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::rounds::{self, DEGREE, Pair, TripleProver, fix_var_bit, insert_at};
use super::{Claim, Reduced, Result, SumcheckError, Transcript};
use crate::poly::{EF, F, Layout, Tensor, eq_eval, eq_table};
use crate::zk::{Masks, SClaim};

/// A claim on the sum over `axis` of a tensor of layout `layout`, reduced to a
/// claim on the summand `name` at `(r, ½, …, ½)`.
pub fn reduce_sum<EF: Field>(
    layout: &Layout,
    axis: &str,
    name: &str,
    claim: &Claim<EF>,
) -> Result<Claim<EF>> {
    let i = layout.index_of(axis)?;
    let vars = layout.vars(i);
    if claim.point.len() + vars.len() != layout.num_variables() {
        return Err(SumcheckError::Claim(format!(
            "a point of {} coordinates on a sum over {axis} of {}",
            claim.point.len(),
            layout.describe()
        )));
    }
    let half = EF::ONE.halve();
    let mut point = claim.point.clone();
    point.splice(
        vars.start..vars.start,
        std::iter::repeat_n(half, vars.len()),
    );
    let mut value = claim.value;
    for _ in 0..vars.len() {
        value = value.halve();
    }
    Ok(Claim::new(name, point, value))
}

/// `reduce_sum` of a claim whose value is a form (M11).
pub fn reduce_sum_masked(
    layout: &Layout,
    axis: &str,
    name: &str,
    claim: &SClaim,
) -> Result<SClaim> {
    let i = layout.index_of(axis)?;
    let vars = layout.vars(i);
    if claim.point.len() + vars.len() != layout.num_variables() {
        return Err(SumcheckError::Claim(format!(
            "a point of {} coordinates on a sum over {axis} of {}",
            claim.point.len(),
            layout.describe()
        )));
    }
    let half = EF::ONE.halve();
    let mut point = claim.point.clone();
    point.splice(
        vars.start..vars.start,
        std::iter::repeat_n(half, vars.len()),
    );
    let mut scale = EF::ONE;
    for _ in 0..vars.len() {
        scale = scale.halve();
    }
    Ok(SClaim::new(name, point, claim.value.scale(scale)))
}

/// The layers of a product tree over one axis: layer 0 is the leaves, layer `j` has
/// the axis reduced by `j` variables, and the last layer is the product.
pub struct ProductTree<A> {
    layers: Vec<Vec<A>>,
    layout: Layout,
    split: usize,
}

impl<A: Field> ProductTree<A> {
    pub fn new(leaves: &Tensor<A>, axis: &str) -> Result<Self> {
        let i = leaves.layout().index_of(axis)?;
        let vars = leaves.layout().vars(i);
        let split = vars.start;
        let n = leaves.num_variables();
        let mut layers = vec![leaves.evals().to_vec()];
        for j in 0..vars.len() {
            let p = &layers[j];
            let p0 = fix_var_bit(p, n - j, split, 0);
            let p1 = fix_var_bit(p, n - j, split, 1);
            let next: Vec<A> = p0
                .par_iter()
                .zip(p1.par_iter())
                .map(|(&a, &b)| a * b)
                .collect();
            layers.push(next);
        }
        Ok(Self {
            layers,
            layout: leaves.layout().clone(),
            split,
        })
    }

    /// Number of layers above the leaves, the log size of the axis.
    pub fn depth(&self) -> usize {
        self.layers.len() - 1
    }

    pub fn layer(&self, j: usize) -> &[A] {
        &self.layers[j]
    }

    /// The products, a tensor over the other axes.
    pub fn root(&self) -> Tensor<A> {
        let axis = self.layout.axes()[self.axis_index()].name.clone();
        let layout = self.layout.without(&[&axis]).expect("the axis exists");
        Tensor::new(layout, self.layers[self.depth()].clone()).expect("the root fills the layout")
    }

    fn axis_index(&self) -> usize {
        (0..self.layout.ndim())
            .find(|&i| self.layout.vars(i).start == self.split && self.layout.axes()[i].log > 0)
            .expect("the axis exists")
    }
}

/// The leaves' layout and axis, and the names of the leaves and of the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductShape {
    layout: Layout,
    axis: usize,
    name: String,
    root_name: String,
}

impl ProductShape {
    pub fn new(layout: &Layout, axis: &str, name: &str, root_name: &str) -> Result<Self> {
        Ok(Self {
            layout: layout.clone(),
            axis: layout.index_of(axis)?,
            name: name.to_string(),
            root_name: root_name.to_string(),
        })
    }

    pub fn depth(&self) -> usize {
        self.layout.axes()[self.axis].log
    }

    /// The variable each layer splits: the first of the axis.
    pub fn split(&self) -> usize {
        self.layout.vars(self.axis).start
    }

    /// The name of layer `j`: the leaves', the root's, or `name@j` between.
    pub fn name(&self, j: usize) -> String {
        if j == 0 {
            self.name.clone()
        } else if j == self.depth() {
            self.root_name.clone()
        } else {
            format!("{}@{j}", self.name)
        }
    }

    fn check(&self, j: usize, claim: &Claim<impl Clone>) -> Result<()> {
        if j == 0 || j > self.depth() {
            return Err(SumcheckError::Shape(format!(
                "layer {j} of a tree of depth {}",
                self.depth()
            )));
        }
        if claim.tensor != self.name(j) {
            return Err(SumcheckError::Claim(format!(
                "a claim on {} where layer {j} is {}",
                claim.tensor,
                self.name(j)
            )));
        }
        let vars = self.layout.num_variables() - j;
        if claim.point.len() != vars {
            return Err(SumcheckError::Claim(format!(
                "a point of {} coordinates on layer {j} of {vars} variables",
                claim.point.len()
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProductLayerProof<F, EF> {
    sumcheck: GenericDegreeProof<F, EF>,
    values: [EF; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProductProof<F, EF> {
    layers: Vec<ProductLayerProof<F, EF>>,
}

impl<F, EF> ProductProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.sumcheck.round_polys.iter().map(Vec::len).sum::<usize>() + 2)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

fn merged_claim<EF: Field>(
    shape: &ProductShape,
    below: usize,
    rho: &[EF],
    values: &[EF; 2],
    mu: EF,
) -> Claim<EF> {
    let [v0, v1] = *values;
    Claim::new(
        &shape.name(below),
        insert_at(rho, shape.split(), mu),
        v0 + mu * (v1 - v0),
    )
}

/// A claim on layer `j` reduced to a claim on layer `j − 1`.
pub fn prove_layer<F, EF, T>(
    shape: &ProductShape,
    tree: &ProductTree<F>,
    j: usize,
    claim: &Claim<EF>,
    t: &mut T,
) -> Reduced<ProductLayerProof<F, EF>, Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(j, claim)?;
    t.observe_claim(claim);
    let n = shape.layout.num_variables() - j;
    let below = tree.layer(j - 1);
    let split = shape.split();
    let pair = Pair::Base(
        fix_var_bit(below, n + 1, split, 0),
        fix_var_bit(below, n + 1, split, 1),
    );
    let mut prover = TripleProver::<F, EF>::new(eq_table(&claim.point), pair);
    let (sumcheck, rho) = rounds::generic(&mut prover, t, n, claim.value);
    let (_, a, b) = prover.finish();
    let values = [a[0], b[0]];
    t.send_exts(&values);
    let mu = t.sample_ext();
    let claim = merged_claim(shape, j - 1, rho.as_slice(), &values, mu);
    Ok((ProductLayerProof { sumcheck, values }, claim))
}

pub fn verify_layer<F, EF, T>(
    shape: &ProductShape,
    j: usize,
    claim: &Claim<EF>,
    proof: &ProductLayerProof<F, EF>,
    t: &mut T,
) -> Result<Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(j, claim)?;
    t.observe_claim(claim);
    if proof.sumcheck.claimed_sum != claim.value {
        return Err(SumcheckError::Claim(
            "the proof starts from another value than the claim".into(),
        ));
    }
    let n = shape.layout.num_variables() - j;
    let (rho, final_sum) = proof
        .sumcheck
        .verify(t, n, DEGREE, 0)
        .map_err(|e| SumcheckError::Rejected(e.to_string()))?;
    let [v0, v1] = proof.values;
    if final_sum != eq_eval(&claim.point, rho.as_slice()) * v0 * v1 {
        return Err(SumcheckError::Rejected(format!(
            "layer {j}: the final sum is not eq times the two halves"
        )));
    }
    t.observe_exts(&proof.values);
    let mu = t.sample_ext();
    Ok(merged_claim(
        shape,
        j - 1,
        rho.as_slice(),
        &proof.values,
        mu,
    ))
}

/// `verify_layer` on a masked proof (M11).
fn verify_layer_masked<T>(
    shape: &ProductShape,
    j: usize,
    claim: &SClaim,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<SClaim>
where
    T: Transcript<F, EF>,
{
    let vars = shape.layout.num_variables() - j;
    if j == 0 || j > shape.depth() || claim.tensor != shape.name(j) || claim.point.len() != vars {
        return Err(SumcheckError::Claim(format!(
            "a claim on {} where layer {j} is {}",
            claim.tensor,
            shape.name(j)
        )));
    }
    crate::zk::observe_claim(t, claim);
    let (rho, final_sum) = rounds::verify_masked(zk, vars, claim.value.clone(), t)?;
    let v = zk.read(t, 2).map_err(SumcheckError::Rejected)?;
    let eq = eq_eval(&claim.point, &rho);
    zk.book.equal_products(&final_sum, &[(eq, &v[0], &v[1])]);
    let mu: EF = t.sample_ext();
    Ok(SClaim::new(
        &shape.name(j - 1),
        insert_at(&rho, shape.split(), mu),
        &v[0] + &(&v[1] - &v[0]).scale(mu),
    ))
}

/// `verify` on a masked proof (M11): from a claim on the root to one on the leaves.
pub fn verify_masked<T>(
    shape: &ProductShape,
    root: &SClaim,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<SClaim>
where
    T: Transcript<F, EF>,
{
    let mut claim = root.clone();
    for j in (1..=shape.depth()).rev() {
        claim = verify_layer_masked(shape, j, &claim, zk, t)?;
    }
    Ok(claim)
}

/// From a claim on the root down to a claim on the leaves.
pub fn prove<F, EF, T>(
    shape: &ProductShape,
    tree: &ProductTree<F>,
    root: &Claim<EF>,
    t: &mut T,
) -> Reduced<ProductProof<F, EF>, Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if tree.depth() != shape.depth() || tree.layout != shape.layout {
        return Err(SumcheckError::Shape(
            "the tree does not fit the shape".into(),
        ));
    }
    let mut claim = root.clone();
    let mut layers = Vec::with_capacity(shape.depth());
    for j in (1..=shape.depth()).rev() {
        let (proof, below) = prove_layer(shape, tree, j, &claim, t)?;
        layers.push(proof);
        claim = below;
    }
    Ok((ProductProof { layers }, claim))
}

pub fn verify<F, EF, T>(
    shape: &ProductShape,
    root: &Claim<EF>,
    proof: &ProductProof<F, EF>,
    t: &mut T,
) -> Result<Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if proof.layers.len() != shape.depth() {
        return Err(SumcheckError::Rejected(format!(
            "{} layers for a tree of depth {}",
            proof.layers.len(),
            shape.depth()
        )));
    }
    let mut claim = root.clone();
    for (j, layer) in (1..=shape.depth()).rev().zip(&proof.layers) {
        claim = verify_layer(shape, j, &claim, layer, t)?;
    }
    Ok(claim)
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, embed};
    use crate::sumcheck::new_transcript;

    impl<A: Field> ProductTree<A> {
        /// The leaves mutated at a padded flat index, for the soundness tests.
        fn with_leaf(&self, index: usize, value: A) -> Self {
            let mut leaves = self.layers[0].clone();
            leaves[index] = value;
            let axis = self.layout.axes()[self.axis_index()].name.clone();
            let tensor = Tensor::new(self.layout.clone(), leaves).unwrap();
            Self::new(&tensor, &axis).unwrap()
        }
    }

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    /// The row sums of a (3, 5) tensor: the claim on the sums reduces to a claim on
    /// the summand which the naive evaluation confirms.
    #[test]
    fn sum_by_the_half_point() {
        let mut rng = SmallRng::seed_from_u64(41);
        let layout = Layout::new(&[("row", 3), ("key", 5)]).unwrap();
        let values: Vec<i64> = (0..15).map(|_| rng.random_range(-100..100)).collect();
        let f: Vec<F> = values.iter().map(|&z| embed(z)).collect();
        let t = Tensor::from_values(layout.clone(), &f).unwrap();
        let sums: Vec<F> = (0..3)
            .map(|r| embed(values[5 * r..5 * r + 5].iter().sum()))
            .collect();
        let s = Tensor::from_values(Layout::new(&[("row", 3)]).unwrap(), &sums).unwrap();
        let r: Vec<EF> = (0..2).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("S", r.clone(), s.eval_naive(&r));
        let reduced = reduce_sum(&layout, "key", "e", &claim).unwrap();
        assert_eq!(reduced.tensor, "e");
        assert_eq!(reduced.point.len(), 5);
        assert_eq!(reduced.point[2..], [EF::ONE.halve(); 3]);
        assert_eq!(reduced.value, t.eval_naive(&reduced.point));
        // A sum over a middle axis, and a wrong point length.
        let layout3 = Layout::new(&[("a", 2), ("b", 3), ("c", 2)]).unwrap();
        let reduced = reduce_sum(&layout3, "b", "x", &claim).unwrap();
        assert_eq!(reduced.point[1..3], [EF::ONE.halve(); 2]);
        assert!(reduce_sum(&layout3, "c", "x", &claim).is_err());
    }

    /// The product tree over the keys of a (3, 6) tensor, including a row whose
    /// product is zero because one leaf is zero: completeness, the naive check of
    /// the leaf claim, and the rejections.
    #[test]
    fn full_product_tree() {
        let mut rng = SmallRng::seed_from_u64(42);
        let layout = Layout::new(&[("row", 3), ("key", 6)]).unwrap();
        let mut values: Vec<i64> = (1..=18).map(|_| rng.random_range(1..50)).collect();
        values[8] = 0;
        let f: Vec<F> = values.iter().map(|&z| embed(z)).collect();
        // Padded leaves are 1, as the softmax's `d_i + 1 − mask_i`.
        let mut leaves = Tensor::from_values(layout.clone(), &f).unwrap();
        for r in 0..3 {
            for k in 6..8 {
                leaves.evals_mut()[r * 8 + k] = F::ONE;
            }
        }
        let tree = ProductTree::new(&leaves, "key").unwrap();
        assert_eq!(tree.depth(), 3);
        let root = tree.root();
        assert_eq!(root.layout(), &Layout::new(&[("row", 3)]).unwrap());
        let products: Vec<F> = (0..3)
            .map(|r| embed(values[6 * r..6 * r + 6].iter().product()))
            .collect();
        assert_eq!(root.values(), products);
        assert_eq!(products[1], F::ZERO);

        let shape = ProductShape::new(&layout, "key", "d", "prod").unwrap();
        let r: Vec<EF> = (0..2).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("prod", r.clone(), root.eval_naive(&r));
        let mut tp = new_transcript(b"pt");
        let (proof, leaf) = prove::<F, EF, _>(&shape, &tree, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"pt");
        assert_eq!(verify(&shape, &claim, &proof, &mut tv).unwrap(), leaf);
        assert_eq!(leaf.tensor, "d");
        assert_eq!(leaf.point.len(), 5);
        assert_eq!(leaf.value, leaves.eval_naive(&leaf.point));
        assert_eq!(proof.len(), 3 * (2 + 3 + 4) + 2 * 3);

        // A leaf changed on a row with a nonzero product: the honest root claim
        // no longer holds and a layer rejects.
        let bad = tree.with_leaf(1, F::TWO);
        let mut tp = new_transcript(b"pt");
        let (proof, _) = prove::<F, EF, _>(&shape, &bad, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"pt");
        assert!(matches!(
            verify(&shape, &claim, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));
        // A leaf changed on the zero row: the product stays zero, so every layer
        // is consistent and the change shows only where the leaf claim is opened.
        let bad = tree.with_leaf(8, F::TWO);
        let mut tp = new_transcript(b"pt");
        let (proof, _) = prove::<F, EF, _>(&shape, &bad, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"pt");
        let leaf = verify(&shape, &claim, &proof, &mut tv).unwrap();
        assert_ne!(leaf.value, leaves.eval_naive(&leaf.point));

        let wrong = Claim::new("prod", r, claim.value + EF::ONE);
        let mut tp = new_transcript(b"pt");
        let (proof, _) = prove::<F, EF, _>(&shape, &tree, &wrong, &mut tp).unwrap();
        let mut tv = new_transcript(b"pt");
        assert!(matches!(
            verify(&shape, &wrong, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));
        let mut tv = new_transcript(b"pt");
        assert!(matches!(
            verify(&shape, &claim, &proof, &mut tv),
            Err(SumcheckError::Claim(_))
        ));
    }

    /// The tree over a middle axis of a three-axis tensor.
    #[test]
    fn product_over_middle_axis() {
        let mut rng = SmallRng::seed_from_u64(43);
        let layout = Layout::new(&[("a", 2), ("b", 4), ("c", 3)]).unwrap();
        let f: Vec<F> = (0..24).map(|_| rng.random()).collect();
        let leaves = Tensor::from_values(layout.clone(), &f).unwrap();
        let tree = ProductTree::new(&leaves, "b").unwrap();
        let root = tree.root();
        assert_eq!(root.layout(), &Layout::new(&[("a", 2), ("c", 3)]).unwrap());
        assert_eq!(
            root.get(&[1, 2]),
            (0..4).map(|b| leaves.get(&[1, b, 2])).product()
        );
        let shape = ProductShape::new(&layout, "b", "x", "px").unwrap();
        let r: Vec<EF> = (0..3).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("px", r.clone(), root.eval_naive(&r));
        let mut tp = new_transcript(b"pt");
        let (proof, leaf) = prove::<F, EF, _>(&shape, &tree, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"pt");
        assert_eq!(verify(&shape, &claim, &proof, &mut tv).unwrap(), leaf);
        assert_eq!(leaf.point.len(), 5);
        assert_eq!(leaf.value, leaves.eval_naive(&leaf.point));
    }
}
