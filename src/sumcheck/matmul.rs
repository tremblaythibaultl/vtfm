//! Thaler's matrix product, batched over instances (plan, Sections 3.2 and 5).
//!
//! For `C(i, t, m) = Σ_k A(i, t, k) · B(i, k, m)`, a claim `C(r_i, r_t, r_m) = v`
//! equals `Σ_{i,k} eq(r_i, i) · A(i, r_t, k) · B(i, k, r_m)`. The prover restricts
//! `A` on its free axis and `B` on its free axis, base-field tensors against
//! extension points at a cost of one multiply-add per entry of `A` and of `B`,
//! which is the Thaler cost the plan credits to the linear layers. It then sums
//! `eq · A' · B'` over the instance variables, degree three per round, with our
//! round prover, and over the contraction variables, degree two, with the quadratic
//! engine, since `eq` is a constant once the instance variables are bound. The
//! verifier evaluates `eq(r_i, ρ_i)` itself and receives `A(ρ_i, r_t, ρ_k)` and
//! `B(ρ_i, ρ_k, r_m)`, the two claims the reduction returns.
//!
//! Each operand names its instance axis (optional on `B`, which the test rows'
//! query heads share: the head-0 keys), its free axis and its contraction axis, in
//! any position: `X · Wᵀ` restricts both operands on a leading or middle axis and
//! `P · V` restricts `V` on its trailing axis. After the restriction the instance
//! axis must precede the contraction axis in both operands. The output has axes
//! (instance, free of `A`, free of `B`), under the caller's names. An instance count
//! which is not a power of two is padded with zero instances, which the sum
//! ignores; the grouping by powers of two of the plan is left to M4.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PrimeCharacteristicRing};
use p3_sumcheck::SumcheckData;
use p3_sumcheck::generic_degree::GenericDegreeProof;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::engine::{self, Table};
use super::rounds::{self, DEGREE, Pair, TripleProver};
use super::{Claim, Reduced, Result, SumcheckError, Transcript};
use crate::poly::{EF, F, Layout, Tensor, eq_eval, eq_table};
use crate::zk::{Masks, SClaim};

/// One operand: the tensor's name and the roles of its axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operand {
    pub name: String,
    pub instance: Option<String>,
    pub free: String,
    pub contract: String,
}

impl Operand {
    pub fn new(name: &str, instance: Option<&str>, free: &str, contract: &str) -> Self {
        Self {
            name: name.to_string(),
            instance: instance.map(str::to_string),
            free: free.to_string(),
            contract: contract.to_string(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    A,
    B,
}

/// The shape of a product, from which both sides derive the rounds and the points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulShape {
    a: Layout,
    a_op: Operand,
    b: Layout,
    b_op: Operand,
    output: Layout,
    log_instance: usize,
    log_contract: usize,
}

impl MatmulShape {
    pub fn new(
        a: &Layout,
        a_op: Operand,
        b: &Layout,
        b_op: Operand,
        output: &Layout,
    ) -> Result<Self> {
        let axis =
            |l: &Layout, name: &str| l.axis(name).map(|x| x.log).map_err(SumcheckError::from);
        let a_free = axis(a, &a_op.free)?;
        let a_contract = axis(a, &a_op.contract)?;
        let b_free = axis(b, &b_op.free)?;
        let b_contract = axis(b, &b_op.contract)?;
        if a_contract != b_contract {
            return Err(SumcheckError::Shape(format!(
                "contraction axes of {} and {} variables",
                a_contract, b_contract
            )));
        }
        let a_instance = a_op.instance.as_deref().map(|n| axis(a, n)).transpose()?;
        let b_instance = b_op.instance.as_deref().map(|n| axis(b, n)).transpose()?;
        let log_instance = match (a_instance, b_instance) {
            (Some(x), Some(y)) if x == y => x,
            (Some(x), None) => x,
            (None, None) => 0,
            (Some(x), Some(y)) => {
                return Err(SumcheckError::Shape(format!(
                    "instance axes of {x} and {y} variables"
                )));
            }
            (None, Some(_)) => {
                return Err(SumcheckError::Shape(
                    "an instance axis on B alone is not supported".into(),
                ));
            }
        };
        for (l, op) in [(a, &a_op), (b, &b_op)] {
            if let Some(inst) = &op.instance
                && l.index_of(inst)? > l.index_of(&op.contract)?
            {
                return Err(SumcheckError::Shape(format!(
                    "{}: the instance axis {inst} must precede the contraction axis {}",
                    op.name, op.contract
                )));
            }
        }
        let expected: Vec<usize> = a_instance.into_iter().chain([a_free, b_free]).collect();
        let got: Vec<usize> = output.axes().iter().map(|x| x.log).collect();
        if expected != got {
            return Err(SumcheckError::Shape(format!(
                "output {} has variables {got:?}, the product gives {expected:?}",
                output.describe()
            )));
        }
        Ok(Self {
            a: a.clone(),
            a_op,
            b: b.clone(),
            b_op,
            output: output.clone(),
            log_instance,
            log_contract: a_contract,
        })
    }

    /// Rounds of degree three, over the instance variables.
    pub fn instance_rounds(&self) -> usize {
        self.log_instance
    }

    /// Rounds of degree two, over the contraction variables.
    pub fn contract_rounds(&self) -> usize {
        self.log_contract
    }

    pub fn output(&self) -> &Layout {
        &self.output
    }

    /// `(r_i, r_t, r_m)` from a point of the output.
    fn split<'p, EF>(&self, point: &'p [EF]) -> Result<(&'p [EF], &'p [EF], &'p [EF])> {
        if point.len() != self.output.num_variables() {
            return Err(SumcheckError::Claim(format!(
                "a point of {} coordinates on an output of {} variables",
                point.len(),
                self.output.num_variables()
            )));
        }
        let (r_i, rest) = point.split_at(self.log_instance);
        let (r_t, r_m) = rest.split_at(self.a.axis(&self.a_op.free)?.log);
        Ok((r_i, r_t, r_m))
    }

    /// The point of an operand's claim, in its axis order.
    fn operand_point<EF: Copy>(
        &self,
        side: Side,
        rho_i: &[EF],
        free: &[EF],
        rho_k: &[EF],
    ) -> Vec<EF> {
        let (layout, op) = match side {
            Side::A => (&self.a, &self.a_op),
            Side::B => (&self.b, &self.b_op),
        };
        let mut point = Vec::with_capacity(layout.num_variables());
        for axis in layout.axes() {
            if Some(axis.name.as_str()) == op.instance.as_deref() {
                point.extend_from_slice(rho_i);
            } else if axis.name == op.free {
                point.extend_from_slice(free);
            } else {
                point.extend_from_slice(rho_k);
            }
        }
        point
    }

    fn check_operand<A: Field>(&self, side: Side, tensor: &Tensor<A>) -> Result<()> {
        let (layout, op) = match side {
            Side::A => (&self.a, &self.a_op),
            Side::B => (&self.b, &self.b_op),
        };
        if tensor.layout() != layout {
            return Err(SumcheckError::Shape(format!(
                "{} has layout {}, the shape says {}",
                op.name,
                tensor.layout().describe(),
                layout.describe()
            )));
        }
        Ok(())
    }
}

/// The operands restricted on their free axes: the tables of the sumcheck over
/// `(instance, contraction)`, and the parts of the claim's point.
pub struct Restricted<EF> {
    pub a: Vec<EF>,
    pub b: Vec<EF>,
    pub r_i: Vec<EF>,
    pub r_t: Vec<EF>,
    pub r_m: Vec<EF>,
}

impl<EF: Field> Restricted<EF> {
    /// `Σ_{i,k} eq(r_i, i) · a(i, k) · b(i, k)`, the value an honest claim has.
    pub fn sum(&self) -> EF {
        let eq = eq_table(&self.r_i);
        let shift = super::log2(self.a.len()) - self.r_i.len();
        self.a
            .par_iter()
            .zip(self.b.par_iter())
            .enumerate()
            .map(|(x, (&a, &b))| eq[x >> shift] * (a * b))
            .sum()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatmulProof<F, EF> {
    instance: GenericDegreeProof<F, EF>,
    contract: SumcheckData<F, EF>,
    a_value: EF,
    b_value: EF,
}

impl<F, EF> MatmulProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        self.instance
            .round_polys
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            + engine::quadratic_proof_len(self.contract.num_rounds())
            + 2
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The restriction step: `A(·, r_t, ·)` and `B(·, ·, r_m)`, the Thaler cost.
pub fn restrict<F, EF>(
    shape: &MatmulShape,
    a: &Tensor<F>,
    b: &Tensor<F>,
    claim: &Claim<EF>,
) -> Result<Restricted<EF>>
where
    F: Field,
    EF: ExtensionField<F>,
{
    shape.check_operand(Side::A, a)?;
    shape.check_operand(Side::B, b)?;
    let (r_i, r_t, r_m) = shape.split(&claim.point)?;
    let a_r = a.restrict(&[(shape.a_op.free.as_str(), r_t)])?;
    let b_r = b.restrict(&[(shape.b_op.free.as_str(), r_m)])?;
    let li = shape.log_instance;
    let lk = shape.log_contract;
    let b_evals = if shape.b_op.instance.is_some() || li == 0 {
        b_r.into_evals()
    } else {
        // The shared operand, broadcast over the instances.
        let row = b_r.into_evals();
        (0..1 << li)
            .into_par_iter()
            .flat_map_iter(|_| row.iter().copied())
            .collect()
    };
    let a_evals = a_r.into_evals();
    assert_eq!(a_evals.len(), 1 << (li + lk));
    assert_eq!(b_evals.len(), 1 << (li + lk));
    Ok(Restricted {
        a: a_evals,
        b: b_evals,
        r_i: r_i.to_vec(),
        r_t: r_t.to_vec(),
        r_m: r_m.to_vec(),
    })
}

/// The sumcheck step on restricted operands.
pub fn prove_restricted<F, EF, T>(
    shape: &MatmulShape,
    restricted: Restricted<EF>,
    claim: &Claim<EF>,
    t: &mut T,
) -> Reduced<MatmulProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let Restricted {
        a,
        b,
        r_i,
        r_t,
        r_m,
    } = restricted;
    t.observe_claim(claim);
    // Degree three over the instance variables, with the equality table over them.
    let mut prover = TripleProver::<F, EF>::new(eq_table(&r_i), Pair::Ext(a, b));
    let (instance, rho_i) = rounds::generic(&mut prover, t, shape.log_instance, claim.value);
    let (_, a_tab, b_tab) = prover.finish();
    // Degree two over the contraction variables, the quadratic engine.
    let (contract, rho_k, (a_value, b_value)) =
        engine::sumcheck(Table::<F, EF>::ext(a_tab), Table::ext(b_tab), t);
    t.carry_exts(&[a_value, b_value]);
    let rho_i = rho_i.as_slice().to_vec();
    let claims = [
        Claim::new(
            &shape.a_op.name,
            shape.operand_point(Side::A, &rho_i, &r_t, &rho_k),
            a_value,
        ),
        Claim::new(
            &shape.b_op.name,
            shape.operand_point(Side::B, &rho_i, &r_m, &rho_k),
            b_value,
        ),
    ];
    Ok((
        MatmulProof {
            instance,
            contract,
            a_value,
            b_value,
        },
        claims,
    ))
}

/// The restriction and the sumcheck: a claim on the output reduced to one claim on
/// each operand.
pub fn prove<F, EF, T>(
    shape: &MatmulShape,
    a: &Tensor<F>,
    b: &Tensor<F>,
    claim: &Claim<EF>,
    t: &mut T,
) -> Reduced<MatmulProof<F, EF>, [Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let restricted = restrict(shape, a, b, claim)?;
    prove_restricted(shape, restricted, claim, t)
}

pub fn verify<F, EF, T>(
    shape: &MatmulShape,
    claim: &Claim<EF>,
    proof: &MatmulProof<F, EF>,
    t: &mut T,
) -> Result<[Claim<EF>; 2]>
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let (r_i, r_t, r_m) = shape.split(&claim.point)?;
    t.observe_claim(claim);
    if proof.instance.claimed_sum != claim.value {
        return Err(SumcheckError::Claim(
            "the proof starts from another value than the claim".into(),
        ));
    }
    let (rho_i, after_instance) = proof
        .instance
        .verify(t, shape.log_instance, DEGREE, 0)
        .map_err(|e| SumcheckError::Rejected(e.to_string()))?;
    let rho_i = rho_i.as_slice().to_vec();
    // The sum over the contraction variables is the running value over eq(r_i, ρ_i).
    let eq = eq_eval(r_i, &rho_i);
    let eq_inv = eq
        .try_inverse()
        .ok_or_else(|| SumcheckError::Rejected("eq(r_i, ρ_i) = 0".into()))?;
    let (rho_k, final_sum) = engine::verify_rounds(
        &proof.contract,
        shape.log_contract,
        after_instance * eq_inv,
        t,
    )?;
    if final_sum != proof.a_value * proof.b_value {
        return Err(SumcheckError::Rejected(
            "the final sum is not the product of the operand values".into(),
        ));
    }
    Ok([
        Claim::new(
            &shape.a_op.name,
            shape.operand_point(Side::A, &rho_i, r_t, &rho_k),
            proof.a_value,
        ),
        Claim::new(
            &shape.b_op.name,
            shape.operand_point(Side::B, &rho_i, r_m, &rho_k),
            proof.b_value,
        ),
    ])
}

/// `verify` on a masked proof (M11).
pub fn verify_masked<T>(
    shape: &MatmulShape,
    claim: &SClaim,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<[SClaim; 2]>
where
    T: Transcript<F, EF>,
{
    let (r_i, r_t, r_m) = shape.split(&claim.point)?;
    crate::zk::observe_claim(t, claim);
    let (rho_i, after_instance) =
        rounds::verify_masked(zk, shape.log_instance, claim.value.clone(), t)?;
    let eq = eq_eval(r_i, &rho_i);
    let eq_inv = eq
        .try_inverse()
        .ok_or_else(|| SumcheckError::Rejected("eq(r_i, ρ_i) = 0".into()))?;
    let (rho_k, final_sum) =
        engine::verify_masked_rounds(zk, shape.log_contract, after_instance.scale(eq_inv), t)?;
    let v = zk.read(t, 2).map_err(SumcheckError::Rejected)?;
    zk.book
        .equal_products(&final_sum, &[(EF::ONE, &v[0], &v[1])]);
    let [a, b]: [_; 2] = v.try_into().expect("two values");
    Ok([
        SClaim::new(
            &shape.a_op.name,
            shape.operand_point(Side::A, &rho_i, r_t, &rho_k),
            a,
        ),
        SClaim::new(
            &shape.b_op.name,
            shape.operand_point(Side::B, &rho_i, r_m, &rho_k),
            b,
        ),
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

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    fn int(rng: &mut SmallRng, shape: &[usize]) -> IntTensor {
        let n = shape.iter().product();
        IntTensor::new(
            shape.to_vec(),
            (0..n).map(|_| rng.random_range(-1000..1000)).collect(),
        )
    }

    /// `C(i, t, m) = Σ_k A(i, t, k) · B(i, k, m)` on integers, or with `B(k, m)` shared.
    fn product(a: &IntTensor, b: &IntTensor, b_shared: bool) -> IntTensor {
        let (ni, nt, nk) = (a.shape[0], a.shape[1], a.shape[2]);
        let nm = b.last_dim();
        let mut c = vec![0i64; ni * nt * nm];
        for i in 0..ni {
            for t in 0..nt {
                for m in 0..nm {
                    let mut acc = 0;
                    for k in 0..nk {
                        let bv = if b_shared {
                            b.get(&[k, m])
                        } else {
                            b.get(&[i, k, m])
                        };
                        acc += a.get(&[i, t, k]) * bv;
                    }
                    c[(i * nt + t) * nm + m] = acc;
                }
            }
        }
        IntTensor::new(vec![ni, nt, nm], c)
    }

    /// The batched product in the `P · V` orientation, with sizes which are not
    /// powers of two: completeness, the naive check of the reduced claims, and the
    /// rejections of a mutated witness and of a mutated claim.
    #[test]
    fn batched_p_v() {
        let mut rng = SmallRng::seed_from_u64(11);
        let (ni, nt, nk, nm) = (6, 5, 12, 3);
        let a_int = int(&mut rng, &[ni, nt, nk]);
        let b_int = int(&mut rng, &[ni, nk, nm]);
        let c_int = product(&a_int, &b_int, false);
        let a = Tensor::<F>::from_int(&["head", "query", "key"], &a_int).unwrap();
        let b = Tensor::<F>::from_int(&["head", "key", "lane"], &b_int).unwrap();
        let c = Tensor::<F>::from_int(&["head", "query", "lane"], &c_int).unwrap();
        let shape = MatmulShape::new(
            a.layout(),
            Operand::new("P", Some("head"), "query", "key"),
            b.layout(),
            Operand::new("V", Some("head"), "lane", "key"),
            c.layout(),
        )
        .unwrap();
        assert_eq!((shape.instance_rounds(), shape.contract_rounds()), (3, 4));
        let point: Vec<EF> = (0..c.num_variables()).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("O", point.clone(), c.eval_naive(&point));

        let mut tp = new_transcript(b"test");
        let (proof, claims) = prove(&shape, &a, &b, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"test");
        let verified = verify(&shape, &claim, &proof, &mut tv).unwrap();
        assert_eq!(claims, verified);
        assert_eq!(claims[0].tensor, "P");
        assert_eq!(claims[0].value, a.eval_naive(&claims[0].point));
        assert_eq!(claims[1].value, b.eval_naive(&claims[1].point));
        // The points agree on the instance and contraction coordinates.
        assert_eq!(claims[0].point[0..3], claims[1].point[0..3]);
        assert_eq!(claims[0].point[6..10], claims[1].point[3..7]);
        assert_eq!(claims[0].point[3..6], point[3..6]);
        assert_eq!(claims[1].point[7..9], point[6..8]);
        assert_eq!(proof.len(), 3 * 3 + 2 * 4 + 2);

        // One entry of A changed: the honest claim no longer holds.
        let mut bad = a.clone();
        bad.evals_mut()[7] += F::ONE;
        let mut tp = new_transcript(b"test");
        let (proof, _) = prove(&shape, &bad, &b, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"test");
        assert!(matches!(
            verify(&shape, &claim, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));

        // The claimed value changed.
        let wrong = Claim::new("O", point, claim.value + EF::ONE);
        let mut tp = new_transcript(b"test");
        let (proof, _) = prove(&shape, &a, &b, &wrong, &mut tp).unwrap();
        let mut tv = new_transcript(b"test");
        assert!(matches!(
            verify(&shape, &wrong, &proof, &mut tv),
            Err(SumcheckError::Rejected(_))
        ));
        // And a proof of the wrong claim presented for the right one.
        let mut tv = new_transcript(b"test");
        assert!(matches!(
            verify(&shape, &claim, &proof, &mut tv),
            Err(SumcheckError::Claim(_))
        ));
    }

    /// `X · Wᵀ` with the shared operand: six query heads read the head-0 keys.
    #[test]
    fn shared_operand_x_wt() {
        let mut rng = SmallRng::seed_from_u64(12);
        let (ni, nt, nk, nm) = (6, 4, 8, 9);
        let q_int = int(&mut rng, &[ni, nt, nk]);
        let k_int = int(&mut rng, &[nm, nk]);
        // C(i, t, m) = Σ_k Q(i, t, k) K(m, k).
        let kt = IntTensor::new(
            vec![nk, nm],
            (0..nk * nm).map(|x| k_int.get(&[x % nm, x / nm])).collect(),
        );
        let c_int = product(&q_int, &kt, true);
        let q = Tensor::<F>::from_int(&["head", "query", "lane"], &q_int).unwrap();
        let k = Tensor::<F>::from_int(&["key", "lane"], &k_int).unwrap();
        let c = Tensor::<F>::from_int(&["head", "query", "key"], &c_int).unwrap();
        let shape = MatmulShape::new(
            q.layout(),
            Operand::new("Q", Some("head"), "query", "lane"),
            k.layout(),
            Operand::new("K", None, "key", "lane"),
            c.layout(),
        )
        .unwrap();
        let point: Vec<EF> = (0..c.num_variables()).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("S", point.clone(), c.eval_naive(&point));
        let mut tp = new_transcript(b"t");
        let (proof, claims) = prove(&shape, &q, &k, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"t");
        assert_eq!(verify(&shape, &claim, &proof, &mut tv).unwrap(), claims);
        assert_eq!(claims[0].value, q.eval_naive(&claims[0].point));
        assert_eq!(claims[1].value, k.eval_naive(&claims[1].point));
        assert_eq!(claims[1].point.len(), 4 + 3);
        let mut bad = k.clone();
        bad.evals_mut()[3] -= F::ONE;
        let mut tp = new_transcript(b"t");
        let (proof, _) = prove(&shape, &q, &bad, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"t");
        assert!(verify(&shape, &claim, &proof, &mut tv).is_err());
    }

    /// No instance axis: a linear layer `X · Wᵀ`, degree two throughout.
    #[test]
    fn unbatched_linear_layer() {
        let mut rng = SmallRng::seed_from_u64(13);
        let (nt, nk, nm) = (5, 20, 7);
        let x_int = int(&mut rng, &[1, nt, nk]);
        let w_int = int(&mut rng, &[nm, nk]);
        let wt = IntTensor::new(
            vec![nk, nm],
            (0..nk * nm).map(|v| w_int.get(&[v % nm, v / nm])).collect(),
        );
        let acc_int = product(&x_int, &wt, true).reshape(vec![nt, nm]);
        let x = Tensor::<F>::from_int(&["token", "in"], &x_int.reshape(vec![nt, nk])).unwrap();
        let w = Tensor::<F>::from_int(&["out", "in"], &w_int).unwrap();
        let acc = Tensor::<F>::from_int(&["token", "out"], &acc_int).unwrap();
        let shape = MatmulShape::new(
            x.layout(),
            Operand::new("X", None, "token", "in"),
            w.layout(),
            Operand::new("W", None, "out", "in"),
            acc.layout(),
        )
        .unwrap();
        assert_eq!(shape.instance_rounds(), 0);
        let point: Vec<EF> = (0..acc.num_variables()).map(|_| ext(&mut rng)).collect();
        let claim = Claim::new("acc", point.clone(), acc.eval_naive(&point));
        let mut tp = new_transcript(b"t");
        let (proof, claims) = prove(&shape, &x, &w, &claim, &mut tp).unwrap();
        let mut tv = new_transcript(b"t");
        assert_eq!(verify(&shape, &claim, &proof, &mut tv).unwrap(), claims);
        assert_eq!(claims[0].value, x.eval_naive(&claims[0].point));
        assert_eq!(claims[1].value, w.eval_naive(&claims[1].point));
        assert_eq!(proof.len(), 2 * 5 + 2);
        let wrong = Claim::new("acc", point, claim.value - EF::ONE);
        let mut tp = new_transcript(b"t");
        let (proof, _) = prove(&shape, &x, &w, &wrong, &mut tp).unwrap();
        let mut tv = new_transcript(b"t");
        assert!(verify(&shape, &wrong, &proof, &mut tv).is_err());
    }

    #[test]
    fn shape_errors() {
        let a = Layout::new(&[("i", 4), ("t", 4), ("k", 8)]).unwrap();
        let b = Layout::new(&[("i", 4), ("k", 8), ("m", 2)]).unwrap();
        let c = Layout::new(&[("i", 4), ("t", 4), ("m", 2)]).unwrap();
        let op = |i, f, k| Operand::new("x", i, f, k);
        assert!(
            MatmulShape::new(&a, op(Some("i"), "t", "k"), &b, op(Some("i"), "m", "k"), &c).is_ok()
        );
        // A wrong output, a wrong contraction, an instance axis on B alone, and the
        // instance axis after the contraction axis.
        let bad = Layout::new(&[("i", 4), ("t", 4), ("m", 4)]).unwrap();
        assert!(
            MatmulShape::new(
                &a,
                op(Some("i"), "t", "k"),
                &b,
                op(Some("i"), "m", "k"),
                &bad
            )
            .is_err()
        );
        assert!(
            MatmulShape::new(&a, op(Some("i"), "k", "t"), &b, op(Some("i"), "m", "k"), &c).is_err()
        );
        assert!(MatmulShape::new(&a, op(None, "t", "k"), &b, op(Some("i"), "m", "k"), &c).is_err());
        let ki = Layout::new(&[("k", 8), ("i", 4), ("m", 2)]).unwrap();
        assert!(
            MatmulShape::new(
                &a,
                op(Some("i"), "t", "k"),
                &ki,
                op(Some("i"), "m", "k"),
                &c
            )
            .is_err()
        );
    }
}
