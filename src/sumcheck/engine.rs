//! The quadratic engine of `p3-sumcheck` behind two calls: the SIMD-packed pair of
//! an evaluation table and a weight table, and the rounds over it on our transcript.
//! The prover runs the rounds from the true sum of its tables, so that a wrong
//! claim is caught by the verifier and not by the prover's own invariants.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PackedValue};
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::SumcheckData;
use p3_sumcheck::product_polynomial::ProductPolynomial;
use p3_sumcheck::strategy::{Basis, VariableOrder};
use p3_sumcheck::transcript::{ProverTranscript, SumcheckShape};
use rayon::prelude::*;

use super::{Result, SumcheckError, Transcript, log2};

/// A table in the layout the engine wants: packed when it has at least one lane group.
pub enum Table<F: Field, EF: ExtensionField<F>> {
    Packed(Poly<EF::ExtensionPacking>),
    Scalar(Poly<EF>),
}

fn lanes<F: Field>() -> usize {
    log2(F::Packing::WIDTH)
}

impl<F: Field, EF: ExtensionField<F>> Table<F, EF> {
    /// Base-field evaluations lifted into the extension.
    pub fn lift(evals: &[F]) -> Self {
        Self::lift_with(evals.len(), |x| evals[x])
    }

    /// `2^n` base-field evaluations given by index, lifted into the extension
    /// without the base-field table in between.
    pub fn lift_with(len: usize, f: impl Fn(usize) -> F + Sync) -> Self {
        let n = log2(len);
        if n >= lanes::<F>() {
            let width = F::Packing::WIDTH;
            let packed: Vec<EF::ExtensionPacking> = (0..len / width)
                .into_par_iter()
                .with_min_len(1 << 10)
                .map(|c| {
                    let lanes = F::Packing::from_fn(|lane| f(c * width + lane));
                    EF::ExtensionPacking::from(lanes)
                })
                .collect();
            Table::Packed(Poly::new(packed))
        } else {
            Table::Scalar(Poly::new((0..len).map(|x| EF::from(f(x))).collect()))
        }
    }

    /// Extension-field evaluations, packed when large enough.
    pub fn ext(evals: Vec<EF>) -> Self {
        let n = log2(evals.len());
        if n >= lanes::<F>() {
            Table::Packed(Poly::new(evals).pack::<F, EF>())
        } else {
            Table::Scalar(Poly::new(evals))
        }
    }

    /// `scale · eq(point, ·)` over the hypercube.
    pub fn eq(point: &[EF], scale: EF) -> Self {
        if point.len() >= lanes::<F>() {
            Table::Packed(Poly::new_packed_from_point::<F, EF>(point, scale))
        } else {
            Table::Scalar(Poly::new_from_point(point, scale))
        }
    }

    /// `self += other`, two tables of the same size and layout.
    pub fn add_assign(&mut self, other: &Self) {
        match (self, other) {
            (Table::Packed(a), Table::Packed(b)) => a
                .as_mut_slice()
                .par_iter_mut()
                .zip(b.as_slice().par_iter())
                .for_each(|(x, &y)| *x += y),
            (Table::Scalar(a), Table::Scalar(b)) => a
                .as_mut_slice()
                .iter_mut()
                .zip(b.as_slice())
                .for_each(|(x, &y)| *x += y),
            _ => panic!("tables of different layouts"),
        }
    }

    pub fn num_variables(&self) -> usize {
        match self {
            Table::Packed(p) => p.num_variables() + lanes::<F>(),
            Table::Scalar(p) => p.num_variables(),
        }
    }
}

/// The pair `(evals, weights)` whose products the rounds sum, binding the first
/// variable first.
pub fn product<F: Field, EF: ExtensionField<F>>(
    evals: Table<F, EF>,
    weights: Table<F, EF>,
) -> ProductPolynomial<F, EF> {
    assert_eq!(evals.num_variables(), weights.num_variables());
    match (evals, weights) {
        (Table::Packed(e), Table::Packed(w)) => {
            ProductPolynomial::new_packed(VariableOrder::Prefix, e, w)
        }
        (Table::Scalar(e), Table::Scalar(w)) => {
            ProductPolynomial::new_unpacked(VariableOrder::Prefix, e, w)
        }
        _ => unreachable!("one size, one layout"),
    }
}

/// The rounds of the prover over every variable of the pair: the messages, the
/// challenges, and the pair folded to its two final values `(evals(ρ), weights(ρ))`.
pub fn prove_rounds<F, EF, T>(
    mut poly: ProductPolynomial<F, EF>,
    t: &mut T,
) -> (SumcheckData<F, EF>, Vec<EF>, (EF, EF))
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let n = poly.num_variables();
    let mut sum = poly.dot_product();
    let mut data = SumcheckData::default();
    let mut rho = Vec::with_capacity(n);
    {
        let mut pt =
            ProverTranscript::<T, F, EF>::new(t, SumcheckShape::new(n, 0, Basis::Evaluation));
        for _ in 0..n {
            rho.push(poly.round(&mut data, &mut pt, &mut sum));
        }
        pt.finish();
    }
    let finals = (poly.evals().as_slice()[0], poly.weights().as_slice()[0]);
    (data, rho, finals)
}

/// The rounds of the verifier: the challenges and the running sum reduced to the
/// value the pair must take at them.
pub fn verify_rounds<F, EF, T>(
    data: &SumcheckData<F, EF>,
    rounds: usize,
    claimed_sum: EF,
    t: &mut T,
) -> Result<(Vec<EF>, EF)>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let mut sum = claimed_sum;
    let rho = data
        .verify_rounds(t, &mut sum, rounds, 0, Basis::Evaluation)
        .map_err(|e| SumcheckError::Rejected(e.to_string()))?;
    Ok((rho.as_slice().to_vec(), sum))
}

/// Number of extension elements a quadratic proof of `rounds` rounds carries.
pub fn quadratic_proof_len(rounds: usize) -> usize {
    2 * rounds
}
