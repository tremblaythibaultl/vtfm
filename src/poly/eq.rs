//! Equality polynomials and the fold of a table over a range of its variables, the
//! kernel of every restriction.

use std::ops::Range;

use p3_field::{Algebra, Field};
use rayon::prelude::*;

/// `eq(a, b) = Π_i (a_i b_i + (1 − a_i)(1 − b_i))`.
pub fn eq_eval<A, EF>(a: &[A], b: &[EF]) -> EF
where
    A: Field,
    EF: Field + Algebra<A>,
{
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (y.double() * x) - y - x + EF::ONE)
        .product()
}

/// Variables of the low factor of a large equality table, built sequentially.
const EQ_LOW_VARS: usize = 12;

/// The table `eq(point, x)` over every `x` of the hypercube, `x` read with the
/// first coordinate most significant.
pub fn eq_table<EF: Field>(point: &[EF]) -> Vec<EF> {
    let n = point.len();
    if n <= EQ_LOW_VARS {
        return eq_table_serial(point);
    }
    // eq(point, (h, l)) = eq(high, h) · eq(low, l): one table of each, tensored in parallel.
    let (high, low) = point.split_at(n - EQ_LOW_VARS);
    let high_table = eq_table(high);
    let low_table = eq_table_serial(low);
    let mut out = EF::zero_vec(1 << n);
    out.par_chunks_mut(1 << EQ_LOW_VARS)
        .zip(high_table.par_iter())
        .for_each(|(chunk, &h)| {
            for (o, &l) in chunk.iter_mut().zip(&low_table) {
                *o = h * l;
            }
        });
    out
}

fn eq_table_serial<EF: Field>(point: &[EF]) -> Vec<EF> {
    let mut table = vec![EF::ONE];
    for &r in point {
        let mut next = EF::zero_vec(table.len() * 2);
        for (i, &t) in table.iter().enumerate() {
            let hi = t * r;
            next[2 * i] = t - hi;
            next[2 * i + 1] = hi;
        }
        table = next;
    }
    table
}

/// Most variables an equality table of one pass may have; a longer range is
/// restricted in passes, the most significant variables first.
const PASS_VARS: usize = 16;

/// Entries of the output a task of the parallel fold owns.
const BLOCK: usize = 256;

/// The table over `n` variables with the variables `vars` (a contiguous range,
/// most significant first) fixed to `point`: `out(h, l) = Σ_x eq(point, x) · evals(h, x, l)`.
pub fn restrict_vars<A, EF>(evals: &[A], n: usize, vars: Range<usize>, point: &[EF]) -> Vec<EF>
where
    A: Field,
    EF: Field + Algebra<A>,
{
    restrict_vars_by(evals, |v| v, n, vars, point)
}

/// `restrict_vars` on entries of any type, each lifted to the field by `lift` where
/// the fold reads it, e.g. narrow integers: the first pass reads them, the passes
/// after it the extension.
pub fn restrict_vars_by<S, A, EF>(
    evals: &[S],
    lift: impl Fn(S) -> A + Sync + Copy,
    n: usize,
    vars: Range<usize>,
    point: &[EF],
) -> Vec<EF>
where
    S: Copy + Sync,
    A: Field,
    EF: Field + Algebra<A>,
{
    assert_eq!(evals.len(), 1 << n, "a table of {n} variables");
    assert_eq!(point.len(), vars.len());
    assert!(vars.end <= n);
    let ell = vars.len();
    if ell > PASS_VARS {
        let first = restrict_vars_by(
            evals,
            lift,
            n,
            vars.start..vars.start + PASS_VARS,
            &point[..PASS_VARS],
        );
        return restrict_vars(
            &first,
            n - PASS_VARS,
            vars.start..vars.end - PASS_VARS,
            &point[PASS_VARS..],
        );
    }
    let eq = eq_table(point);
    let lo_bits = n - vars.end;
    let lo = 1usize << lo_bits;
    let hi = 1usize << vars.start;
    let mut out = EF::zero_vec(hi * lo);
    let block = lo.min(BLOCK);
    out.par_chunks_mut(block)
        .enumerate()
        .for_each(|(c, chunk)| {
            let first = c * block;
            let h = first / lo;
            let l0 = first % lo;
            let len = chunk.len();
            for (x, &e) in eq.iter().enumerate() {
                let src = (h << (ell + lo_bits)) | (x << lo_bits) | l0;
                for (o, &v) in chunk.iter_mut().zip(&evals[src..src + len]) {
                    *o += e * lift(v);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use p3_goldilocks::Goldilocks;

    use super::*;

    type F = Goldilocks;
    type EF = BinomialExtensionField<F, 2>;

    fn pt(n: usize, seed: u64) -> Vec<EF> {
        (0..n)
            .map(|i| {
                EF::from_basis_coefficients_fn(|j| F::from_u64(seed * 31 + 7 * i as u64 + j as u64))
            })
            .collect()
    }

    #[test]
    fn eq_table_and_eval_agree() {
        for n in [0, 1, 3, 13, 14] {
            let p = pt(n, 3);
            let table = eq_table(&p);
            assert_eq!(table.len(), 1 << n);
            assert_eq!(table.iter().copied().sum::<EF>(), EF::ONE);
            for x in [0usize, 1, (1 << n) - 1, (1 << n) / 3]
                .into_iter()
                .filter(|&x| x < 1 << n)
            {
                let vertex: Vec<F> = (0..n)
                    .map(|b| F::from_bool((x >> (n - 1 - b)) & 1 == 1))
                    .collect();
                assert_eq!(eq_eval(&vertex, &p), table[x]);
            }
        }
        let a = pt(4, 1);
        let b = pt(4, 2);
        assert_eq!(eq_eval(&a, &b), eq_eval(&b, &a));
    }

    #[test]
    fn restrict_vars_against_eq_table() {
        // A table of 20 variables restricted on its middle 18 takes two passes.
        let n = 20;
        let evals: Vec<F> = (0..1u64 << n).map(|i| F::from_u64(i * i + 1)).collect();
        let p = pt(18, 4);
        let out = restrict_vars(&evals, n, 1..19, &p);
        assert_eq!(out.len(), 4);
        let eq = eq_table(&p);
        for h in 0..2 {
            for l in 0..2 {
                let expected: EF = eq
                    .iter()
                    .enumerate()
                    .map(|(x, &e)| e * evals[(h << 19) | (x << 1) | l])
                    .sum();
                assert_eq!(out[h * 2 + l], expected);
            }
        }
    }
}
