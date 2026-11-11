//! The degree-three round provers of the generic-degree driver of `p3-sumcheck`:
//! the triple product `eq · a · b` with the equality table over a prefix of the
//! variables, and the fraction layer `eq · (p0 q1 + p1 q0 + λ q0 q1)`. Both bind the
//! first variable at each round and send `h(0), h(2), h(3)`, the verifier
//! recovering `h(1)` from the running sum. The tables start in the base field where
//! the witness allows and move to the extension at the first fold.

use p3_challenger::fs::TranscriptField;
use p3_field::{Algebra, ExtensionField, Field};
use p3_multilinear_util::point::Point;
use p3_sumcheck::generic_degree::{GenericDegreeProof, RoundProver};
use rayon::prelude::*;

use super::{Transcript, log2};

/// Per-variable degree of these round polynomials.
pub const DEGREE: usize = 3;

/// The rounds of a degree-three round prover from `claimed`: `p3-sumcheck`'s driver
/// on the plain transcript; on a masked one (M11), ours, which sends `h(0), h(2),
/// h(3)` of each round through `send_exts`, binds neither the claimed sum, which the
/// verifier holds as a form of the pads, nor anything else, and leaves the record
/// empty.
pub fn generic<F, EF, T, P>(
    prover: &mut P,
    t: &mut T,
    rounds: usize,
    claimed: EF,
) -> (GenericDegreeProof<F, EF>, Point<EF>)
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
    P: RoundProver<EF>,
{
    if !t.zk() {
        return prover.prove::<F, T>(t, rounds, DEGREE, 0, claimed);
    }
    let mut rho = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let h = prover.round_poly();
        t.send_exts(&h);
        let r = t.sample_ext();
        prover.fold(r);
        rho.push(r);
    }
    let record = GenericDegreeProof {
        claimed_sum: EF::ZERO,
        round_polys: Vec::new(),
        pow_witnesses: Vec::new(),
    };
    (record, Point::new(rho))
}

/// Entries below which a parallel loop is not split further.
const MIN_LEN: usize = 1 << 10;

/// `out(x') = (1 − r) · t(0, x') + r · t(1, x')`, the table with its first variable bound.
pub fn fold_first_var<A, EF>(table: &[A], r: EF) -> Vec<EF>
where
    A: Field,
    EF: Field + Algebra<A>,
{
    let half = table.len() / 2;
    let (lo, hi) = table.split_at(half);
    lo.par_iter()
        .zip(hi.par_iter())
        .with_min_len(MIN_LEN)
        .map(|(&a0, &a1)| r * (a1 - a0) + a0)
        .collect()
}

/// `fold_first_var` in place, keeping the first half of the allocation.
pub fn fold_first_var_in_place<EF: Field>(table: &mut Vec<EF>, r: EF) {
    let half = table.len() / 2;
    let (lo, hi) = table.split_at_mut(half);
    lo.par_iter_mut()
        .zip(hi.par_iter())
        .with_min_len(MIN_LEN)
        .for_each(|(a0, &a1)| *a0 += r * (a1 - *a0));
    table.truncate(half);
}

/// The table over `n − 1` variables with variable `var` fixed to `bit`.
pub fn fix_var_bit<A: Copy + Send + Sync>(table: &[A], n: usize, var: usize, bit: usize) -> Vec<A> {
    assert_eq!(table.len(), 1 << n);
    assert!(var < n && bit < 2);
    let lo_bits = n - 1 - var;
    let lo = 1usize << lo_bits;
    let mut out = vec![table[0]; table.len() / 2];
    out.par_chunks_mut(lo).enumerate().for_each(|(hi, chunk)| {
        let src = (hi << (lo_bits + 1)) | (bit << lo_bits);
        chunk.copy_from_slice(&table[src..src + lo]);
    });
    out
}

/// The point with `value` inserted at position `var`.
pub fn insert_at<EF: Copy>(point: &[EF], var: usize, value: EF) -> Vec<EF> {
    let mut out = Vec::with_capacity(point.len() + 1);
    out.extend_from_slice(&point[..var]);
    out.push(value);
    out.extend_from_slice(&point[var..]);
    out
}

/// The three values `t(0), t(2), t(3)` of the line through `t(0) = a0`, `t(1) = a1`.
#[inline]
fn line<A: Field>(a0: A, a1: A) -> [A; 3] {
    let d = a1 - a0;
    let a2 = a1 + d;
    [a0, a2, a2 + d]
}

#[inline]
fn add3<EF: Field>(x: [EF; 3], y: [EF; 3]) -> [EF; 3] {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}

/// `h(X) = Σ_{x'} eq(X, x'_top) · a(X, x') · b(X, x')` at `X = 0, 2, 3`, with `eq`
/// over the first `eq_vars` variables of the tables, or a scalar when `eq_vars = 0`.
fn triple_round<A, EF>(eq: &[EF], eq_vars: usize, a: &[A], b: &[A]) -> [EF; 3]
where
    A: Field,
    EF: Field + Algebra<A>,
{
    let n = log2(a.len());
    let half = a.len() / 2;
    let shift = n - eq_vars;
    let eq_half = eq.len() / 2;
    (0..half)
        .into_par_iter()
        .with_min_len(MIN_LEN)
        .fold(
            || [EF::ZERO; 3],
            |acc, i| {
                let av = line(a[i], a[i + half]);
                let bv = line(b[i], b[i + half]);
                let ev = if eq_vars == 0 {
                    [eq[0]; 3]
                } else {
                    let j = i >> shift;
                    line(eq[j], eq[j + eq_half])
                };
                add3(
                    acc,
                    [
                        ev[0] * (av[0] * bv[0]),
                        ev[1] * (av[1] * bv[1]),
                        ev[2] * (av[2] * bv[2]),
                    ],
                )
            },
        )
        .reduce(|| [EF::ZERO; 3], add3)
}

/// The weights of `h(0), h(1), h(2), h(3)` in `h(r)`, the Lagrange basis on
/// `0, 1, 2, 3`.
pub fn lagrange3<EF: Field>(r: EF) -> [EF; 4] {
    let one = EF::ONE;
    let (two, three) = (one.double(), one.double() + one);
    let (r1, r2, r3) = (r - one, r - two, r - three);
    let sixth = (two * three).inverse();
    let half = two.inverse();
    [
        -(r1 * r2 * r3) * sixth,
        r * r2 * r3 * half,
        -(r * r1 * r3) * half,
        r * r1 * r2 * sixth,
    ]
}

/// The verifier's rounds of a degree-three prover under masks (M11): the running
/// sum as a form of the pads, from `h(0), h(2), h(3)` and `h(1) = S − h(0)`.
pub fn verify_masked<T>(
    zk: &mut crate::zk::Masks<'_>,
    rounds: usize,
    claimed: crate::zk::Sym,
    t: &mut T,
) -> super::Result<(Vec<crate::poly::EF>, crate::zk::Sym)>
where
    T: Transcript<crate::poly::F, crate::poly::EF>,
{
    use crate::poly::EF;
    let mut sum = claimed;
    let mut rho = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let m = zk.read(t, DEGREE).map_err(super::SumcheckError::Rejected)?;
        let r: EF = t.sample_ext();
        let [l0, l1, l2, l3] = lagrange3(r);
        sum = sum.scale(l1) + m[0].scale(l0 - l1) + m[1].scale(l2) + m[2].scale(l3);
        rho.push(r);
    }
    Ok((rho, sum))
}

/// Two tables of the same size, in the base field until the first fold.
pub enum Pair<F, EF> {
    Base(Vec<F>, Vec<F>),
    Ext(Vec<EF>, Vec<EF>),
}

/// Prover of `Σ_x eq(r, x_top) · a(x) · b(x)`, degree three in the variables of
/// `eq` and two in the others.
pub struct TripleProver<F, EF> {
    n: usize,
    eq_vars: usize,
    eq: Vec<EF>,
    pair: Pair<F, EF>,
}

impl<F: Field, EF: ExtensionField<F>> TripleProver<F, EF> {
    /// `eq` has `2^eq_vars` entries, the tables `2^n` with `eq_vars ≤ n`.
    pub fn new(eq: Vec<EF>, pair: Pair<F, EF>) -> Self {
        let n = match &pair {
            Pair::Base(a, b) => {
                assert_eq!(a.len(), b.len());
                log2(a.len())
            }
            Pair::Ext(a, b) => {
                assert_eq!(a.len(), b.len());
                log2(a.len())
            }
        };
        let eq_vars = log2(eq.len());
        assert!(eq_vars <= n);
        Self {
            n,
            eq_vars,
            eq,
            pair,
        }
    }

    pub fn num_variables(&self) -> usize {
        self.n
    }

    /// After the rounds over the variables of `eq`: its value at the challenges,
    /// and the two tables over the remaining variables.
    pub fn finish(self) -> (EF, Vec<EF>, Vec<EF>) {
        assert_eq!(self.eq_vars, 0, "rounds over the equality variables remain");
        let (a, b) = match self.pair {
            Pair::Ext(a, b) => (a, b),
            Pair::Base(a, b) => (
                a.into_iter().map(EF::from).collect(),
                b.into_iter().map(EF::from).collect(),
            ),
        };
        (self.eq[0], a, b)
    }
}

impl<F: Field, EF: ExtensionField<F>> RoundProver<EF> for TripleProver<F, EF> {
    fn fold(&mut self, r: EF) {
        assert!(self.n > 0);
        self.pair = match std::mem::replace(&mut self.pair, Pair::Ext(vec![], vec![])) {
            Pair::Base(a, b) => Pair::Ext(fold_first_var(&a, r), fold_first_var(&b, r)),
            Pair::Ext(mut a, mut b) => {
                fold_first_var_in_place(&mut a, r);
                fold_first_var_in_place(&mut b, r);
                Pair::Ext(a, b)
            }
        };
        if self.eq_vars > 0 {
            fold_first_var_in_place(&mut self.eq, r);
            self.eq_vars -= 1;
        }
        self.n -= 1;
    }

    fn round_poly(&self) -> Vec<EF> {
        let h = match &self.pair {
            Pair::Base(a, b) => triple_round(&self.eq, self.eq_vars, a, b),
            Pair::Ext(a, b) => triple_round(&self.eq, self.eq_vars, a, b),
        };
        h.to_vec()
    }
}

/// The four halves `p0, p1, q0, q1` of a layer: the layer itself until the first
/// fold, which writes the folded halves without a copy of the layer first.
enum Halves<'a, EF> {
    Layer([&'a [EF]; 4]),
    Folded([Vec<EF>; 4]),
}

impl<EF> Halves<'_, EF> {
    fn slices(&self) -> [&[EF]; 4] {
        match self {
            Halves::Layer(h) => *h,
            Halves::Folded(h) => [&h[0], &h[1], &h[2], &h[3]],
        }
    }
}

/// Prover of `Σ_x eq(r, x) · (p0 q1 + p1 q0 + λ q0 q1)(x)` for the halves of a
/// fraction-tree layer, degree three.
pub struct FractionProver<'a, EF> {
    n: usize,
    eq: Vec<EF>,
    halves: Halves<'a, EF>,
    lambda: EF,
}

impl<'a, EF: Field> FractionProver<'a, EF> {
    /// `p` and `q` have `n + 1` variables; the layer sums out the first.
    pub fn new(eq: Vec<EF>, p: &'a [EF], q: &'a [EF], lambda: EF) -> Self {
        let n = log2(p.len()) - 1;
        assert_eq!(eq.len(), 1 << n);
        assert_eq!(q.len(), p.len());
        let (p0, p1) = p.split_at(1 << n);
        let (q0, q1) = q.split_at(1 << n);
        Self {
            n,
            eq,
            halves: Halves::Layer([p0, p1, q0, q1]),
            lambda,
        }
    }

    pub fn num_variables(&self) -> usize {
        self.n
    }

    /// After every round: `eq(r, ρ)` and the four values at `ρ`.
    pub fn finish(self) -> (EF, [EF; 4]) {
        assert_eq!(self.n, 0);
        let [p0, p1, q0, q1] = self.halves.slices();
        (self.eq[0], [p0[0], p1[0], q0[0], q1[0]])
    }
}

impl<EF: Field> RoundProver<EF> for FractionProver<'_, EF> {
    fn fold(&mut self, r: EF) {
        assert!(self.n > 0);
        fold_first_var_in_place(&mut self.eq, r);
        match &mut self.halves {
            Halves::Layer(h) => {
                self.halves = Halves::Folded(h.map(|t| fold_first_var(t, r)));
            }
            Halves::Folded(h) => {
                for t in h {
                    fold_first_var_in_place(t, r);
                }
            }
        }
        self.n -= 1;
    }

    fn round_poly(&self) -> Vec<EF> {
        let half = self.eq.len() / 2;
        let l = self.lambda;
        let (eq, [p0, p1, q0, q1]) = (&self.eq, self.halves.slices());
        let h = (0..half)
            .into_par_iter()
            .with_min_len(MIN_LEN)
            .fold(
                || [EF::ZERO; 3],
                |acc, i| {
                    let e = line(eq[i], eq[i + half]);
                    let p0 = line(p0[i], p0[i + half]);
                    let p1 = line(p1[i], p1[i + half]);
                    let q0 = line(q0[i], q0[i + half]);
                    let q1 = line(q1[i], q1[i + half]);
                    let mut v = [EF::ZERO; 3];
                    for k in 0..3 {
                        v[k] = e[k] * (p0[k] * q1[k] + p1[k] * q0[k] + l * q0[k] * q1[k]);
                    }
                    add3(acc, v)
                },
            )
            .reduce(|| [EF::ZERO; 3], add3);
        h.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use p3_sumcheck::generic_degree::RoundPolyInterpolator;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, eq_table};

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    impl TripleProver<F, EF> {
        /// The sum over the hypercube, what an honest claim equals.
        fn sum(&self) -> EF {
            let shift = self.n - self.eq_vars;
            let eq = &self.eq;
            match &self.pair {
                Pair::Base(a, b) => a
                    .par_iter()
                    .zip(b.par_iter())
                    .enumerate()
                    .map(|(i, (&x, &y))| eq[i >> shift] * (x * y))
                    .sum(),
                Pair::Ext(a, b) => a
                    .par_iter()
                    .zip(b.par_iter())
                    .enumerate()
                    .map(|(i, (&x, &y))| eq[i >> shift] * (x * y))
                    .sum(),
            }
        }
    }

    impl FractionProver<'_, EF> {
        /// The sum over the hypercube, what an honest claim equals.
        fn sum(&self) -> EF {
            let l = self.lambda;
            let [p0, p1, q0, q1] = self.halves.slices();
            (0..self.eq.len())
                .into_par_iter()
                .map(|i| self.eq[i] * (p0[i] * q1[i] + p1[i] * q0[i] + l * q0[i] * q1[i]))
                .sum()
        }
    }

    #[test]
    fn fix_and_fold() {
        let t: Vec<F> = (0..8).map(F::from_u64).collect();
        assert_eq!(
            fix_var_bit(&t, 3, 0, 1),
            (4..8).map(F::from_u64).collect::<Vec<_>>()
        );
        assert_eq!(fix_var_bit(&t, 3, 1, 0), [0, 1, 4, 5].map(F::from_u64));
        assert_eq!(fix_var_bit(&t, 3, 2, 1), [1, 3, 5, 7].map(F::from_u64));
        let r = EF::from_u64(5);
        let f = fold_first_var(&t, r);
        assert_eq!(f[2], r * (t[6] - t[2]) + t[2]);
        let mut g: Vec<EF> = t.iter().map(|&v| EF::from(v)).collect();
        fold_first_var_in_place(&mut g, r);
        assert_eq!(f, g);
        assert_eq!(insert_at(&[1, 2, 3], 1, 9), vec![1, 9, 2, 3]);
        assert_eq!(insert_at(&[1, 2, 3], 3, 9), vec![1, 2, 3, 9]);
    }

    /// Each round polynomial sums to the running claim at 0 and 1, interpolates to
    /// the next claim, and the last claim is the product of the final values.
    #[test]
    fn triple_rounds_are_consistent() {
        let mut rng = SmallRng::seed_from_u64(1);
        let n = 5;
        for eq_vars in [0, 2, 5] {
            let r: Vec<EF> = (0..eq_vars).map(|_| ext(&mut rng)).collect();
            let a: Vec<F> = (0..1 << n).map(|_| rng.random()).collect();
            let b: Vec<F> = (0..1 << n).map(|_| rng.random()).collect();
            let mut p = TripleProver::<F, EF>::new(eq_table(&r), Pair::Base(a, b));
            let mut claim = p.sum();
            let interp = RoundPolyInterpolator::new(DEGREE);
            let mut rho = vec![];
            for _ in 0..n {
                let h = p.round_poly();
                let r = ext(&mut rng);
                claim = interp.eval(&h, claim, r);
                p.fold(r);
                assert_eq!(p.sum(), claim);
                rho.push(r);
            }
            let (c, a, b) = p.finish();
            assert_eq!(c, crate::poly::eq_eval(&r, &rho[..eq_vars]));
            assert_eq!(claim, c * a[0] * b[0]);
        }
    }

    #[test]
    fn fraction_rounds_are_consistent() {
        let mut rng = SmallRng::seed_from_u64(3);
        let n = 4;
        let r: Vec<EF> = (0..n).map(|_| ext(&mut rng)).collect();
        let p: Vec<EF> = (0..2 << n).map(|_| ext(&mut rng)).collect();
        let q: Vec<EF> = (0..2 << n).map(|_| ext(&mut rng)).collect();
        let lambda = ext(&mut rng);
        let mut prover = FractionProver::new(eq_table(&r), &p, &q, lambda);
        let mut claim = prover.sum();
        let interp = RoundPolyInterpolator::new(DEGREE);
        let mut rho = vec![];
        for _ in 0..n {
            let h = prover.round_poly();
            let x = ext(&mut rng);
            claim = interp.eval(&h, claim, x);
            prover.fold(x);
            assert_eq!(prover.sum(), claim);
            rho.push(x);
        }
        let (c, [p0, p1, q0, q1]) = prover.finish();
        assert_eq!(claim, c * (p0 * q1 + p1 * q0 + lambda * q0 * q1));
    }
}
