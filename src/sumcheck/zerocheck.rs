//! The zero-check of a linear relation (plan, Section 5): for public scalar
//! coefficients `c_j` and tensors `T_j` of one layout, `Σ_j c_j T_j(x) = 0` at
//! every padded position, e.g. `acc − 2^s q − r = 0`. The verifier samples `ρ` and
//! the prover shows `Σ_x eq(ρ, x) · Σ_j c_j T_j(x) = 0`, a sumcheck of degree two
//! on the quadratic engine, whose last round the verifier checks against
//! `eq(ρ, r) · Σ_j c_j T_j(r)`. The reduction returns one claim per `T_j` at `r`,
//! which the graph prover batches with the other claims on each tensor.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PrimeCharacteristicRing};
use p3_sumcheck::SumcheckData;
use serde::{Deserialize, Serialize};

use super::engine::{self, Table};
use super::{Claim, Reduced, Result, SumcheckError, Transcript};
use crate::poly::{EF, F, Layout, Tensor, eq_eval};
use crate::zk::{Masks, SClaim, Sym, sym};

/// The relation: the common layout and the named terms with their coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroCheckShape<F> {
    layout: Layout,
    terms: Vec<(String, F)>,
}

impl<F: Field> ZeroCheckShape<F> {
    pub fn new(layout: &Layout, terms: &[(&str, F)]) -> Result<Self> {
        if terms.is_empty() {
            return Err(SumcheckError::Shape("a relation with no term".into()));
        }
        Ok(Self {
            layout: layout.clone(),
            terms: terms.iter().map(|&(n, c)| (n.to_string(), c)).collect(),
        })
    }

    pub fn rounds(&self) -> usize {
        self.layout.num_variables()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZeroCheckProof<F, EF> {
    rounds: SumcheckData<F, EF>,
    values: Vec<EF>,
}

impl<F, EF> ZeroCheckProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        engine::quadratic_proof_len(self.rounds.num_rounds()) + self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The tensors against the relation: as many as the terms, of its layout.
pub fn check_tensors<F: Field>(shape: &ZeroCheckShape<F>, tensors: &[&Tensor<F>]) -> Result<()> {
    if tensors.len() != shape.terms.len() {
        return Err(SumcheckError::Shape(format!(
            "{} tensors for {} terms",
            tensors.len(),
            shape.terms.len()
        )));
    }
    for (t, (name, _)) in tensors.iter().zip(&shape.terms) {
        if t.layout() != &shape.layout {
            return Err(SumcheckError::Shape(format!(
                "{name} has layout {}, the relation {}",
                t.layout().describe(),
                shape.layout.describe()
            )));
        }
    }
    Ok(())
}

/// `Σ_j c_j T_j` at a padded position.
fn combination<F: Field>(shape: &ZeroCheckShape<F>, tensors: &[&Tensor<F>], x: usize) -> F {
    tensors
        .iter()
        .zip(&shape.terms)
        .map(|(t, &(_, c))| t.evals()[x] * c)
        .sum()
}

pub fn prove<F, EF, T>(
    shape: &ZeroCheckShape<F>,
    tensors: &[&Tensor<F>],
    t: &mut T,
) -> Reduced<ZeroCheckProof<F, EF>, Vec<Claim<EF>>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check_tensors(shape, tensors)?;
    let rho = t.sample_exts(shape.rounds());
    // The combination goes straight into the packed table of the engine.
    let evals = Table::<F, EF>::lift_with(shape.layout.len(), |x| combination(shape, tensors, x));
    let (rounds, r, _) = engine::sumcheck(evals, Table::eq(&rho, EF::ONE), t);
    let values: Vec<EF> = tensors.iter().map(|x| x.eval(&r)).collect();
    t.send_exts(&values);
    let claims = shape
        .terms
        .iter()
        .zip(&values)
        .map(|((name, _), &v)| Claim::new(name, r.clone(), v))
        .collect();
    Ok((ZeroCheckProof { rounds, values }, claims))
}

pub fn verify<F, EF, T>(
    shape: &ZeroCheckShape<F>,
    proof: &ZeroCheckProof<F, EF>,
    t: &mut T,
) -> Result<Vec<Claim<EF>>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if proof.values.len() != shape.terms.len() {
        return Err(SumcheckError::Rejected(format!(
            "{} values for {} terms",
            proof.values.len(),
            shape.terms.len()
        )));
    }
    let rho = t.sample_exts(shape.rounds());
    let (r, final_sum) = engine::verify_rounds(&proof.rounds, shape.rounds(), EF::ZERO, t)?;
    t.observe_exts(&proof.values);
    let combination: EF = shape
        .terms
        .iter()
        .zip(&proof.values)
        .map(|((_, c), &v)| v * *c)
        .sum();
    if final_sum != eq_eval(&rho, &r) * combination {
        return Err(SumcheckError::Rejected(
            "the final sum is not eq(ρ, r) times the relation at r".into(),
        ));
    }
    Ok(shape
        .terms
        .iter()
        .zip(&proof.values)
        .map(|((name, _), &v)| Claim::new(name, r.clone(), v))
        .collect())
}

/// `verify` on a masked proof (M11): the final sum's relation goes to the book, and
/// the claims carry the forms of the values.
pub fn verify_masked<T>(
    shape: &ZeroCheckShape<F>,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<Vec<SClaim>>
where
    T: Transcript<F, EF>,
{
    let rho = t.sample_exts(shape.rounds());
    let (r, final_sum) =
        engine::verify_masked_rounds(zk, shape.rounds(), Sym::constant(EF::ZERO), t)?;
    let values = zk
        .read(t, shape.terms.len())
        .map_err(SumcheckError::Rejected)?;
    let combination = sym::combine(
        shape
            .terms
            .iter()
            .zip(&values)
            .map(|((_, c), v)| (v, EF::from(*c))),
    );
    zk.book
        .equal(&final_sum, &combination.scale(eq_eval(&rho, &r)));
    Ok(shape
        .terms
        .iter()
        .zip(values)
        .map(|((name, _), v)| SClaim::new(name, r.clone(), v))
        .collect())
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    use rayon::prelude::*;

    use super::*;
    use crate::poly::{EF, F, embed};
    use crate::sumcheck::new_transcript;

    /// `Σ_j c_j T_j` over the padded positions, for the tests.
    fn combine<F: Field>(shape: &ZeroCheckShape<F>, tensors: &[&Tensor<F>]) -> Result<Vec<F>> {
        check_tensors(shape, tensors)?;
        Ok((0..shape.layout.len())
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|x| combination(shape, tensors, x))
            .collect())
    }

    /// `acc = 2^s q + r` on a padded (5, 6) tensor: completeness, the naive check of
    /// the three claims, and the rejection of a mutated remainder and of a mutated
    /// proof value.
    #[test]
    fn rescale_relation() {
        let mut rng = SmallRng::seed_from_u64(21);
        let s = 12u32;
        let layout = Layout::new(&[("token", 5), ("out", 6)]).unwrap();
        let q: Vec<i64> = (0..30).map(|_| rng.random_range(-5000..5000)).collect();
        let r: Vec<i64> = (0..30).map(|_| rng.random_range(0..1 << s)).collect();
        let acc: Vec<i64> = q.iter().zip(&r).map(|(&q, &r)| (q << s) + r).collect();
        let to = |v: &[i64]| {
            let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
            Tensor::from_values(layout.clone(), &f).unwrap()
        };
        let (acc, q, r) = (to(&acc), to(&q), to(&r));
        let shape = ZeroCheckShape::new(
            &layout,
            &[
                ("acc", F::ONE),
                ("q", -F::from_u64(1 << s)),
                ("r", F::NEG_ONE),
            ],
        )
        .unwrap();
        let mut tp = new_transcript(b"zc");
        let (proof, claims) = prove::<F, EF, _>(&shape, &[&acc, &q, &r], &mut tp).unwrap();
        let mut tv = new_transcript(b"zc");
        assert_eq!(verify(&shape, &proof, &mut tv).unwrap(), claims);
        assert_eq!(claims.len(), 3);
        for (c, t) in claims.iter().zip([&acc, &q, &r]) {
            assert_eq!(c.point, claims[0].point);
            assert_eq!(c.value, t.eval_naive(&c.point));
        }
        assert_eq!(proof.len(), 2 * 6 + 3);

        let mut bad = r.clone();
        bad.evals_mut()[17] += F::ONE;
        let mut tp = new_transcript(b"zc");
        let (proof, _) = prove::<F, EF, _>(&shape, &[&acc, &q, &bad], &mut tp).unwrap();
        let mut tv = new_transcript(b"zc");
        assert!(matches!(
            verify(&shape, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));

        let mut tp = new_transcript(b"zc");
        let (mut proof, _) = prove::<F, EF, _>(&shape, &[&acc, &q, &r], &mut tp).unwrap();
        proof.values[1] += EF::ONE;
        let mut tv = new_transcript(b"zc");
        assert!(verify(&shape, &proof, &mut tv).is_err());
    }

    /// A relation on a tensor too small to pack, and a relation of one term.
    #[test]
    fn tiny_relations() {
        let layout = Layout::new(&[("x", 2)]).unwrap();
        let a = Tensor::from_values(layout.clone(), &[F::ONE, F::TWO]).unwrap();
        let b = Tensor::from_values(layout.clone(), &[F::TWO, F::from_u64(4)]).unwrap();
        let shape = ZeroCheckShape::new(&layout, &[("a", F::TWO), ("b", F::NEG_ONE)]).unwrap();
        let mut tp = new_transcript(b"zc");
        let (proof, claims) = prove::<F, EF, _>(&shape, &[&a, &b], &mut tp).unwrap();
        let mut tv = new_transcript(b"zc");
        assert_eq!(verify(&shape, &proof, &mut tv).unwrap(), claims);
        let zero = Tensor::zeros(Layout::new(&[("x", 7)]).unwrap());
        let shape = ZeroCheckShape::new(zero.layout(), &[("z", F::ONE)]).unwrap();
        let mut tp = new_transcript(b"zc");
        let (proof, _) = prove::<F, EF, _>(&shape, &[&zero], &mut tp).unwrap();
        let mut tv = new_transcript(b"zc");
        assert!(verify(&shape, &proof, &mut tv).is_ok());
        assert!(ZeroCheckShape::new(&layout, &[("a", F::ONE)]).is_ok());
        assert!(combine(&shape, &[&a]).is_err());
        assert_eq!(combine(&shape, &[&zero]).unwrap(), zero.evals());
    }
}
