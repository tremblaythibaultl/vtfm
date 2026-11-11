//! Several claims on one tensor at different points reduced to one claim (plan,
//! Section 5, claim batching): for challenges `λ_j`, `Σ_j λ_j T(r_j)` is the sum
//! over the hypercube of `(Σ_j λ_j eq(r_j, x)) · T(x)`, a sumcheck of degree two on
//! the quadratic engine. The graph prover (`gkr`) owns the bookkeeping of which
//! claims to batch; this is the reduction it calls.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field};
use p3_sumcheck::SumcheckData;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::engine::{self, Table};
use super::{Claim, Reduced, Result, SumcheckError, Transcript};
use crate::poly::{EF, F, Tensor, eq_eval, eq_table};
use crate::zk::{Masks, SClaim, sym};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchProof<F, EF> {
    rounds: SumcheckData<F, EF>,
    value: EF,
}

impl<F: Default, EF: Field> BatchProof<F, EF> {
    /// The batch of no claim, for an opening at one point (M11).
    pub fn none() -> Self {
        Self {
            rounds: SumcheckData::default(),
            value: EF::ZERO,
        }
    }
}

impl<F, EF> BatchProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        engine::quadratic_proof_len(self.rounds.num_rounds()) + 1
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

fn check<EF>(name: &str, num_variables: usize, claims: &[Claim<EF>]) -> Result<()> {
    if claims.is_empty() {
        return Err(SumcheckError::Shape("no claim to batch".into()));
    }
    for c in claims {
        if c.tensor != name {
            return Err(SumcheckError::Claim(format!(
                "a claim on {} batched into {name}",
                c.tensor
            )));
        }
        if c.point.len() != num_variables {
            return Err(SumcheckError::Claim(format!(
                "a point of {} coordinates on {name} of {num_variables} variables",
                c.point.len()
            )));
        }
    }
    Ok(())
}

fn sample_lambdas<F: Field, EF: ExtensionField<F>, T: Transcript<F, EF>>(
    claims: &[Claim<EF>],
    t: &mut T,
) -> Vec<EF> {
    for c in claims {
        t.observe_claim(c);
    }
    t.sample_exts(claims.len())
}

/// The leading coordinates of a point which are 0 or 1.
fn boolean_prefix<EF: Field>(point: &[EF]) -> usize {
    point
        .iter()
        .take_while(|&&r| r == EF::ZERO || r == EF::ONE)
        .count()
}

/// `Σ_j λ_j eq(r_j, x)` over the hypercube. When every point has Boolean leading
/// coordinates, as the claims on the slices of one tensor do, e.g. the cache read
/// block by block, `eq(r_j, x)` vanishes outside the slice `x_top = r_j^top` and is
/// `eq(r_j^rest, x_rest)` on it, so that each claim fills its slice only.
fn weights<F: Field, EF: ExtensionField<F>>(
    n: usize,
    claims: &[Claim<EF>],
    lambdas: &[EF],
) -> Table<F, EF> {
    let prefixes: Vec<usize> = claims.iter().map(|c| boolean_prefix(&c.point)).collect();
    if prefixes.contains(&0) {
        let mut weights = Table::<F, EF>::eq(&claims[0].point, lambdas[0]);
        for (c, &l) in claims.iter().zip(lambdas).skip(1) {
            weights.add_assign(&Table::eq(&c.point, l));
        }
        return weights;
    }
    let mut w = EF::zero_vec(1 << n);
    // The slice of every claim, `(start, length, claim)`. Aligned slices are nested
    // or disjoint, so that, the widest first at each start, they fall into runs of
    // slices within one widest slice; the runs are disjoint and filled side by side.
    let mut spans: Vec<(usize, usize, usize)> = claims
        .iter()
        .zip(&prefixes)
        .enumerate()
        .map(|(j, (c, &k))| {
            let slice = c.point[..k]
                .iter()
                .fold(0usize, |acc, &b| (acc << 1) | usize::from(b == EF::ONE));
            let len = 1usize << (n - k);
            (slice * len, len, j)
        })
        .collect();
    spans.sort_by_key(|&(start, len, j)| (start, std::cmp::Reverse(len), j));
    let mut runs: Vec<(&mut [EF], usize, Vec<usize>)> = Vec::new();
    let (mut rest, mut at) = (&mut w[..], 0usize);
    let mut i = 0;
    while i < spans.len() {
        let (start, len, _) = spans[i];
        let mut members = Vec::new();
        while i < spans.len() && spans[i].0 < start + len {
            members.push(i);
            i += 1;
        }
        let (_, tail) = rest.split_at_mut(start - at);
        let (run, tail) = tail.split_at_mut(len);
        runs.push((run, start, members));
        (rest, at) = (tail, start + len);
    }
    runs.into_par_iter().for_each(|(run, origin, members)| {
        for m in members {
            let (start, len, j) = spans[m];
            let (l, k) = (lambdas[j], prefixes[j]);
            let eq = eq_table(&claims[j].point[k..]);
            let out = &mut run[start - origin..start - origin + len];
            if len >= 1 << 14 {
                out.par_iter_mut()
                    .zip(eq.par_iter())
                    .with_min_len(1 << 12)
                    .for_each(|(x, &e)| *x += l * e);
            } else {
                out.iter_mut().zip(&eq).for_each(|(x, &e)| *x += l * e);
            }
        }
    });
    Table::ext(w)
}

pub fn prove<F, EF, T>(
    tensor: &Tensor<F>,
    name: &str,
    claims: &[Claim<EF>],
    t: &mut T,
) -> Reduced<BatchProof<F, EF>, Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check(name, tensor.num_variables(), claims)?;
    let lambdas = sample_lambdas(claims, t);
    let weights = weights::<F, EF>(tensor.num_variables(), claims, &lambdas);
    let (rounds, r, (value, _)) = engine::sumcheck(Table::lift(tensor.evals()), weights, t);
    t.carry_exts(&[value]);
    Ok((BatchProof { rounds, value }, Claim::new(name, r, value)))
}

pub fn verify<F, EF, T>(
    num_variables: usize,
    name: &str,
    claims: &[Claim<EF>],
    proof: &BatchProof<F, EF>,
    t: &mut T,
) -> Result<Claim<EF>>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check(name, num_variables, claims)?;
    let lambdas = sample_lambdas(claims, t);
    let sum: EF = claims.iter().zip(&lambdas).map(|(c, &l)| l * c.value).sum();
    let (r, final_sum) = engine::verify_rounds(&proof.rounds, num_variables, sum, t)?;
    let weight: EF = claims
        .iter()
        .zip(&lambdas)
        .map(|(c, &l)| l * eq_eval(&c.point, &r))
        .sum();
    if final_sum != weight * proof.value {
        return Err(SumcheckError::Rejected(
            "the final sum is not the batched weight times the value".into(),
        ));
    }
    Ok(Claim::new(name, r, proof.value))
}

/// `verify` on a masked proof (M11).
pub fn verify_masked<T>(
    num_variables: usize,
    name: &str,
    claims: &[SClaim],
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<SClaim>
where
    T: Transcript<F, EF>,
{
    if claims.is_empty() {
        return Err(SumcheckError::Shape("no claim to batch".into()));
    }
    for c in claims {
        if c.tensor != name || c.point.len() != num_variables {
            return Err(SumcheckError::Claim(format!(
                "a claim on {} of {} coordinates batched into {name} of {num_variables} variables",
                c.tensor,
                c.point.len()
            )));
        }
        crate::zk::observe_claim(t, c);
    }
    let lambdas = t.sample_exts(claims.len());
    let sum = sym::combine(claims.iter().zip(&lambdas).map(|(c, &l)| (&c.value, l)));
    let (r, final_sum) = engine::verify_masked_rounds(zk, num_variables, sum, t)?;
    let value = zk.read(t, 1).map_err(SumcheckError::Rejected)?.remove(0);
    let weight: EF = claims
        .iter()
        .zip(&lambdas)
        .map(|(c, &l)| l * eq_eval(&c.point, &r))
        .sum();
    zk.book.equal(&final_sum, &value.scale(weight));
    Ok(SClaim::new(name, r, value))
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, Layout};
    use crate::sumcheck::new_transcript;

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    /// Three claims on a (5, 6) tensor batched into one, which the naive evaluation
    /// confirms; a mutated value, a mutated claim and a wrong name are rejected.
    #[test]
    fn three_consumers() {
        let mut rng = SmallRng::seed_from_u64(51);
        let layout = Layout::new(&[("t", 5), ("e", 6)]).unwrap();
        let f: Vec<F> = (0..30).map(|_| rng.random()).collect();
        let tensor = Tensor::from_values(layout, &f).unwrap();
        let claims: Vec<Claim<EF>> = (0..3)
            .map(|_| {
                let p: Vec<EF> = (0..6).map(|_| ext(&mut rng)).collect();
                Claim::new("x", p.clone(), tensor.eval_naive(&p))
            })
            .collect();
        let mut tp = new_transcript(b"b");
        let (proof, claim) = prove(&tensor, "x", &claims, &mut tp).unwrap();
        let mut tv = new_transcript(b"b");
        assert_eq!(verify(6, "x", &claims, &proof, &mut tv).unwrap(), claim);
        assert_eq!(claim.value, tensor.eval_naive(&claim.point));
        assert_eq!(proof.len(), 2 * 6 + 1);

        let mut bad = tensor.clone();
        bad.evals_mut()[13] += F::ONE;
        let mut tp = new_transcript(b"b");
        let (proof, _) = prove(&bad, "x", &claims, &mut tp).unwrap();
        let mut tv = new_transcript(b"b");
        assert!(matches!(
            verify(6, "x", &claims, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));

        let mut wrong = claims.clone();
        wrong[1].value += EF::ONE;
        let mut tp = new_transcript(b"b");
        let (proof, _) = prove(&tensor, "x", &wrong, &mut tp).unwrap();
        let mut tv = new_transcript(b"b");
        assert!(verify(6, "x", &wrong, &proof, &mut tv).is_err());
        let mut tv = new_transcript(b"b");
        assert!(matches!(
            verify(6, "y", &claims, &proof, &mut tv),
            Err(SumcheckError::Claim(_))
        ));
        // One claim alone, on a tensor too small to pack.
        let small =
            Tensor::from_values(Layout::new(&[("a", 2)]).unwrap(), &[F::ONE, F::TWO]).unwrap();
        let c = Claim::new("s", vec![ext(&mut rng)], EF::ZERO);
        let c = Claim::new("s", c.point.clone(), small.eval_naive(&c.point));
        let mut tp = new_transcript(b"b");
        let (proof, out) = prove(&small, "s", std::slice::from_ref(&c), &mut tp).unwrap();
        let mut tv = new_transcript(b"b");
        assert_eq!(
            verify(1, "s", std::slice::from_ref(&c), &proof, &mut tv).unwrap(),
            out
        );
    }

    /// Claims at points with Boolean leading coordinates, the claims on slices of one
    /// tensor, fill their slices only; the weights are those of the dense sum and the
    /// batch verifies, also when two claims share a slice.
    #[test]
    fn slices() {
        let mut rng = SmallRng::seed_from_u64(53);
        let n = 9;
        let layout = Layout::new(&[("b", 4), ("x", 128)]).unwrap();
        let f: Vec<F> = (0..1 << n).map(|_| rng.random()).collect();
        let tensor = Tensor::from_values(layout, &f).unwrap();
        let claims: Vec<Claim<EF>> = [[0u8, 1], [1, 1], [0, 1], [1, 0]]
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let mut p: Vec<EF> = b.iter().map(|&x| EF::from_u64(x as u64)).collect();
                // The last claim is Boolean on its first coordinate only.
                if j == 3 {
                    p[1] = ext(&mut rng);
                }
                p.extend((0..n - 2).map(|_| ext(&mut rng)));
                Claim::new("x", p.clone(), tensor.eval_naive(&p))
            })
            .collect();
        let lambdas: Vec<EF> = (0..4).map(|_| ext(&mut rng)).collect();
        let dense = |claims: &[Claim<EF>]| -> Vec<EF> {
            let mut w = vec![EF::ZERO; 1 << n];
            for (c, &l) in claims.iter().zip(&lambdas) {
                for (x, e) in eq_table(&c.point).into_iter().enumerate() {
                    w[x] += l * e;
                }
            }
            w
        };
        let fast = match weights::<F, EF>(n, &claims, &lambdas) {
            Table::Packed(p) => p.unpack::<F, EF>().as_slice().to_vec(),
            Table::Scalar(p) => p.as_slice().to_vec(),
        };
        assert_eq!(fast, dense(&claims));
        let mut tp = new_transcript(b"b");
        let (proof, claim) = prove(&tensor, "x", &claims, &mut tp).unwrap();
        let mut tv = new_transcript(b"b");
        assert_eq!(verify(n, "x", &claims, &proof, &mut tv).unwrap(), claim);
        assert_eq!(claim.value, tensor.eval_naive(&claim.point));
    }
}
