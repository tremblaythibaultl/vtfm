//! The element-wise product of two tensors (plan, Section 3.2): `C(x) = A(x) · B(x_S)`,
//! where `B` lives on a subset `S` of the axes of `A` and is repeated over the
//! others, e.g. a public mask over the key axis of the attention pairs or the
//! per-token reciprocal square root of a LayerNorm against its lanes. The product of
//! two multilinear polynomials in shared variables is not multilinear, so a claim
//! `C(r) = v` is the sum `Σ_x eq(r, x) · A(x) · B(x_S)`, a sumcheck of degree three
//! on the triple round prover, which returns the claims `A(ρ)` and `B(ρ_S)`.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field};
use p3_sumcheck::generic_degree::GenericDegreeProof;
use serde::{Deserialize, Serialize};

use super::rounds::{self, DEGREE, Pair, TripleProver};
use super::{Claim, Reduced, Result, SumcheckError, Transcript};
use crate::poly::{EF, F, Layout, Tensor, eq_eval, eq_table};
use crate::zk::{Masks, SClaim};

/// The layouts of the product and of its second factor, and the three names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HadamardShape {
    layout: Layout,
    b_layout: Layout,
    name: String,
    a_name: String,
    b_name: String,
}

impl HadamardShape {
    pub fn new(layout: &Layout, b_layout: &Layout, name: &str, a: &str, b: &str) -> Result<Self> {
        layout.projection(b_layout)?;
        Ok(Self {
            layout: layout.clone(),
            b_layout: b_layout.clone(),
            name: name.to_string(),
            a_name: a.to_string(),
            b_name: b.to_string(),
        })
    }

    pub fn rounds(&self) -> usize {
        self.layout.num_variables()
    }

    fn check<EF>(&self, claim: &Claim<EF>) -> Result<()> {
        if claim.tensor != self.name {
            return Err(SumcheckError::Claim(format!(
                "a claim on {} where the product is {}",
                claim.tensor, self.name
            )));
        }
        if claim.point.len() != self.rounds() {
            return Err(SumcheckError::Claim(format!(
                "a point of {} coordinates on {} of {} variables",
                claim.point.len(),
                self.name,
                self.rounds()
            )));
        }
        Ok(())
    }

    fn claims<EF: Field>(&self, rho: &[EF], values: &[EF; 2]) -> Result<[Claim<EF>; 2]> {
        let rho_b = self.layout.sub_point(&self.b_layout, rho)?;
        Ok([
            Claim::new(&self.a_name, rho.to_vec(), values[0]),
            Claim::new(&self.b_name, rho_b, values[1]),
        ])
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HadamardProof<F, EF> {
    sumcheck: GenericDegreeProof<F, EF>,
    values: [EF; 2],
}

impl<F, EF> HadamardProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        self.sumcheck
            .round_polys
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            + 2
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

pub fn prove<F, EF, T>(
    shape: &HadamardShape,
    a: &Tensor<F>,
    b: &Tensor<F>,
    claim: &Claim<EF>,
    t: &mut T,
) -> Reduced<HadamardProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(claim)?;
    if a.layout() != &shape.layout || b.layout() != &shape.b_layout {
        return Err(SumcheckError::Shape(format!(
            "{} of {} times {} of {}, the shape says {} and {}",
            shape.a_name,
            a.layout().describe(),
            shape.b_name,
            b.layout().describe(),
            shape.layout.describe(),
            shape.b_layout.describe()
        )));
    }
    t.observe_claim(claim);
    let b = b.broadcast(&shape.layout)?;
    let pair = Pair::Base(a.evals().to_vec(), b.into_evals());
    let mut prover = TripleProver::<F, EF>::new(eq_table(&claim.point), pair);
    let (sumcheck, rho) = rounds::generic(&mut prover, t, shape.rounds(), claim.value);
    let (_, a_tab, b_tab) = prover.finish();
    let values = [a_tab[0], b_tab[0]];
    t.send_exts(&values);
    let claims = shape.claims(rho.as_slice(), &values)?;
    Ok((HadamardProof { sumcheck, values }, claims))
}

pub fn verify<F, EF, T>(
    shape: &HadamardShape,
    claim: &Claim<EF>,
    proof: &HadamardProof<F, EF>,
    t: &mut T,
) -> Result<[Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    shape.check(claim)?;
    t.observe_claim(claim);
    if proof.sumcheck.claimed_sum != claim.value {
        return Err(SumcheckError::Claim(
            "the proof starts from another value than the claim".into(),
        ));
    }
    let (rho, final_sum) = proof
        .sumcheck
        .verify(t, shape.rounds(), DEGREE, 0)
        .map_err(|e| SumcheckError::Rejected(e.to_string()))?;
    let [a, b] = proof.values;
    if final_sum != eq_eval(&claim.point, rho.as_slice()) * a * b {
        return Err(SumcheckError::Rejected(format!(
            "{}: the final sum is not eq times the two factors",
            shape.name
        )));
    }
    t.observe_exts(&proof.values);
    shape.claims(rho.as_slice(), &proof.values)
}

/// `verify` on a masked proof (M11).
pub fn verify_masked<T>(
    shape: &HadamardShape,
    claim: &SClaim,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<[SClaim; 2]>
where
    T: Transcript<F, EF>,
{
    if claim.tensor != shape.name || claim.point.len() != shape.rounds() {
        return Err(SumcheckError::Claim(format!(
            "a claim on {} of {} coordinates where the product is {}",
            claim.tensor,
            claim.point.len(),
            shape.name
        )));
    }
    crate::zk::observe_claim(t, claim);
    let (rho, final_sum) = rounds::verify_masked(zk, shape.rounds(), claim.value.clone(), t)?;
    let v = zk.read(t, 2).map_err(SumcheckError::Rejected)?;
    let eq = eq_eval(&claim.point, &rho);
    zk.book.equal_products(&final_sum, &[(eq, &v[0], &v[1])]);
    let rho_b = shape.layout.sub_point(&shape.b_layout, &rho)?;
    let [a, b]: [_; 2] = v.try_into().expect("two values");
    Ok([
        SClaim::new(&shape.a_name, rho, a),
        SClaim::new(&shape.b_name, rho_b, b),
    ])
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::model::IntTensor;
    use crate::poly::{EF, F};
    use crate::sumcheck::new_transcript;

    fn point(rng: &mut SmallRng, n: usize) -> Vec<EF> {
        (0..n)
            .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<F>()))
            .collect()
    }

    /// A (3, 5, 6) tensor times a (3, 6) one repeated over the middle axis, and the
    /// square of a tensor: completeness, the naive check of both claims, and the
    /// rejection of a mutated factor and of a mutated proof value.
    #[test]
    fn product_with_broadcast() {
        let mut rng = SmallRng::seed_from_u64(41);
        let a_int = IntTensor::new(
            vec![3, 5, 6],
            (0..90).map(|_| rng.random_range(-1000..1000)).collect(),
        );
        let b_int = IntTensor::new(
            vec![3, 6],
            (0..18).map(|_| rng.random_range(-1000..1000)).collect(),
        );
        let a = Tensor::<F>::from_int(&["g", "t", "e"], &a_int).unwrap();
        let b = Tensor::<F>::from_int(&["g", "e"], &b_int).unwrap();
        let bb = b.broadcast(a.layout()).unwrap();
        let c_evals: Vec<F> = a
            .evals()
            .iter()
            .zip(bb.evals())
            .map(|(&x, &y)| x * y)
            .collect();
        let c = Tensor::new(a.layout().clone(), c_evals).unwrap();
        let shape = HadamardShape::new(a.layout(), b.layout(), "c", "a", "b").unwrap();
        let p = point(&mut rng, c.num_variables());
        let claim = Claim::new("c", p.clone(), c.eval_naive(&p));
        let mut tp = new_transcript(b"hadamard");
        let (proof, [ca, cb]) = prove(&shape, &a, &b, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"hadamard");
        assert_eq!(
            verify(&shape, &claim, &proof, &mut tv).unwrap(),
            [ca.clone(), cb.clone()]
        );
        assert_eq!(ca.value, a.eval_naive(&ca.point));
        assert_eq!(cb.value, b.eval_naive(&cb.point));

        // A factor changed in one entry: the claim on c no longer holds.
        let mut bad = b.clone();
        bad.evals_mut()[3] += F::ONE;
        let mut tp = new_transcript(b"hadamard");
        let (proof, _) = prove(&shape, &a, &bad, &claim, &mut tp).unwrap();
        assert!(verify(&shape, &claim, &proof, &mut new_transcript(b"hadamard")).is_err());
        let mut tp = new_transcript(b"hadamard");
        let (mut proof, _) = prove(&shape, &a, &b, &claim, &mut tp).unwrap();
        proof.values[1] += EF::ONE;
        assert!(verify(&shape, &claim, &proof, &mut new_transcript(b"hadamard")).is_err());

        // The square: both claims on the same tensor at the same point.
        let sq = HadamardShape::new(a.layout(), a.layout(), "a2", "a", "a").unwrap();
        let a2_evals: Vec<F> = a.evals().iter().map(|&x| x * x).collect();
        let a2 = Tensor::new(a.layout().clone(), a2_evals).unwrap();
        let claim = Claim::new("a2", p.clone(), a2.eval_naive(&p));
        let mut tp = new_transcript(b"square");
        let (proof, [c0, c1]) = prove(&sq, &a, &a, &claim, &mut tp).unwrap();
        assert_eq!(c0, c1);
        assert_eq!(c0.value, a.eval_naive(&c0.point));
        verify(&sq, &claim, &proof, &mut new_transcript(b"square")).unwrap();
    }
}
