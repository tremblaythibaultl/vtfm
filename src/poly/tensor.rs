//! A tensor as a dense multilinear polynomial over its padded axes: the embedding
//! of the integers, the restriction to a point on one axis, the evaluation and the
//! broadcast. The variable order is the one of the module documentation.

use p3_field::{Algebra, Field, PrimeField64};
use rayon::prelude::*;

use super::eq::{eq_table, restrict_vars};
use super::layout::{Layout, PolyError, Result};
use crate::model::IntTensor;

/// `z mod p`: a negative integer becomes `p − |z|`.
pub fn embed<F: PrimeField64>(z: i64) -> F {
    if z >= 0 {
        F::from_u64(z as u64)
    } else {
        -F::from_u64(z.unsigned_abs())
    }
}

/// The inverse of `embed` on the signed range `(−p/2, p/2)`.
pub fn unembed<F: PrimeField64>(f: F) -> Result<i64> {
    let v = f.as_canonical_u64();
    let half = F::ORDER_U64 / 2;
    if v <= half {
        i64::try_from(v).map_err(|_| PolyError::Range(v))
    } else {
        i64::try_from(F::ORDER_U64 - v)
            .map(|m| -m)
            .map_err(|_| PolyError::Range(v))
    }
}

/// The real values of an unpadded tensor, in C order, in the padded row-major order
/// of a layout, `zero` on the padding.
pub fn pad_values<T: Copy + Send + Sync>(layout: &Layout, values: &[T], zero: T) -> Result<Vec<T>> {
    pad_with(layout, values, zero, |v| v)
}

/// `pad_values` with every real value mapped by `f`, e.g. narrowed.
pub fn pad_with<S: Copy + Sync, T: Copy + Send + Sync>(
    layout: &Layout,
    values: &[S],
    zero: T,
    f: impl Fn(S) -> T + Sync,
) -> Result<Vec<T>> {
    let real: usize = layout.real_sizes().iter().product();
    if values.len() != real {
        return Err(PolyError::Length(values.len(), real));
    }
    let mut out = vec![zero; layout.len()];
    if real == 0 {
        return Ok(out);
    }
    let sizes = layout.real_sizes();
    let padded = layout.padded_sizes();
    // The last axis is contiguous in both orders: a padded row at a time, in
    // parallel, the row of real values it holds if its leading indices are real.
    let ndim = sizes.len();
    let inner = *sizes.last().unwrap_or(&1);
    let inner_padded = *padded.last().unwrap_or(&1);
    out.par_chunks_mut(inner_padded)
        .with_min_len((1 << 12) / inner_padded.max(1) + 1)
        .enumerate()
        .for_each(|(row, dst)| {
            let (mut rest, mut o, mut scale) = (row, 0usize, 1usize);
            for d in (0..ndim.saturating_sub(1)).rev() {
                let i = rest % padded[d];
                rest /= padded[d];
                if i >= sizes[d] {
                    return;
                }
                o += i * scale;
                scale *= sizes[d];
            }
            for (x, &v) in dst.iter_mut().zip(&values[o * inner..(o + 1) * inner]) {
                *x = f(v);
            }
        });
    Ok(out)
}

/// A layout and the evaluations of the polynomial over its padded positions, in
/// the padded row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor<A> {
    layout: Layout,
    evals: Vec<A>,
}

impl<A: Field> Tensor<A> {
    pub fn new(layout: Layout, evals: Vec<A>) -> Result<Self> {
        if evals.len() != layout.len() {
            return Err(PolyError::Length(evals.len(), layout.len()));
        }
        Ok(Self { layout, evals })
    }

    pub fn zeros(layout: Layout) -> Self {
        let evals = A::zero_vec(layout.len());
        Self { layout, evals }
    }

    /// The real values of an unpadded tensor, in C order, padded with zeros.
    pub fn from_values(layout: Layout, values: &[A]) -> Result<Self> {
        let evals = pad_values(&layout, values, A::ZERO)?;
        Ok(Self { layout, evals })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn evals(&self) -> &[A] {
        &self.evals
    }

    pub fn evals_mut(&mut self) -> &mut [A] {
        &mut self.evals
    }

    pub fn into_evals(self) -> Vec<A> {
        self.evals
    }

    pub fn num_variables(&self) -> usize {
        self.layout.num_variables()
    }

    /// Value at a padded multi-index.
    pub fn get(&self, index: &[usize]) -> A {
        self.evals[self.layout.flat_index(index)]
    }

    /// The real values in C order, the inverse of `from_values`.
    pub fn values(&self) -> Vec<A> {
        let sizes = self.layout.real_sizes();
        let real: usize = sizes.iter().product();
        let mut out = Vec::with_capacity(real);
        let mut index = vec![0usize; sizes.len()];
        for _ in 0..real {
            out.push(self.get(&index));
            for d in (0..sizes.len()).rev() {
                index[d] += 1;
                if index[d] < sizes[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        out
    }

    /// The polynomial with the named axis fixed to the given point, over the
    /// remaining axes in their order. The axis may be leading, trailing or in the
    /// middle; a middle axis is a strided fold. Cost: one multiply-add per entry.
    pub fn restrict<EF>(&self, name: &str, point: &[EF]) -> Result<Tensor<EF>>
    where
        EF: Field + Algebra<A>,
    {
        let i = self.layout.index_of(name)?;
        let vars = self.layout.vars(i);
        if point.len() != vars.len() {
            return Err(PolyError::Shape(format!(
                "axis {} has {} variables, point has {}",
                name,
                vars.len(),
                point.len()
            )));
        }
        let evals = restrict_vars(&self.evals, self.layout.num_variables(), vars, point);
        Tensor::new(self.layout.without(&[name])?, evals)
    }

    /// The evaluation at a point of all the variables, most significant first.
    pub fn eval<EF>(&self, point: &[EF]) -> EF
    where
        EF: Field + Algebra<A>,
    {
        let n = self.num_variables();
        assert_eq!(point.len(), n);
        // Two passes keep the equality tables at the square root of the size.
        let top = n / 2;
        let partial = restrict_vars(&self.evals, n, 0..top, &point[..top]);
        restrict_vars(&partial, n - top, 0..n - top, &point[top..])[0]
    }

    /// `Σ_x eq(point, x) · T(x)` over the padded hypercube, the definition, for tests.
    pub fn eval_naive<EF>(&self, point: &[EF]) -> EF
    where
        EF: Field + Algebra<A>,
    {
        let eq = eq_table(point);
        eq.iter().zip(&self.evals).map(|(&e, &v)| e * v).sum()
    }

    /// This tensor repeated over the other axes of a layout which contains its own.
    pub fn broadcast(&self, to: &Layout) -> Result<Self> {
        if to == &self.layout {
            return Ok(self.clone());
        }
        let proj = to.projection(&self.layout)?;
        let evals = (0..to.len())
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|x| self.evals[proj.apply(x)])
            .collect();
        Tensor::new(to.clone(), evals)
    }
}

impl<F: PrimeField64> Tensor<F> {
    /// An integer tensor embedded and padded under the named axes, in C order.
    pub fn from_int(names: &[&str], t: &IntTensor) -> Result<Self> {
        if names.len() != t.ndim() {
            return Err(PolyError::Shape(format!(
                "{} names for a tensor of shape {:?}",
                names.len(),
                t.shape
            )));
        }
        let axes: Vec<(&str, usize)> = names.iter().copied().zip(t.shape.iter().copied()).collect();
        let layout = Layout::new(&axes)?;
        let values: Vec<F> = t.data.par_iter().map(|&z| embed(z)).collect();
        Self::from_values(layout, &values)
    }

    /// A flat vector of integers, embedded and padded, under one axis.
    pub fn from_i64(name: &str, values: &[i64]) -> Result<Self> {
        let layout = Layout::new(&[(name, values.len())])?;
        let values: Vec<F> = values.par_iter().map(|&z| embed(z)).collect();
        Self::from_values(layout, &values)
    }

    /// The real values as signed integers, the inverse of `from_int`.
    pub fn to_int(&self) -> Result<IntTensor> {
        let data = self
            .values()
            .into_iter()
            .map(unembed)
            .collect::<Result<Vec<i64>>>()?;
        Ok(IntTensor::new(self.layout.real_sizes(), data))
    }
}

#[cfg(test)]
mod tests {
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use p3_goldilocks::Goldilocks;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    type F = Goldilocks;
    type EF = BinomialExtensionField<F, 2>;

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    fn point(rng: &mut SmallRng, n: usize) -> Vec<EF> {
        (0..n).map(|_| ext(rng)).collect()
    }

    #[test]
    fn embedding_round_trips() {
        for z in [
            0,
            1,
            -1,
            1 << 40,
            -(1 << 40),
            i64::MAX / 4,
            i64::MIN / 4,
            (1 << 62) - 1,
        ] {
            assert_eq!(unembed::<F>(embed(z)).unwrap(), z);
        }
        assert_eq!(embed::<F>(-1), F::NEG_ONE);
        assert_eq!(embed::<F>(-7) + F::from_u64(7), F::ZERO);
    }

    #[test]
    fn padding_and_values() {
        let t = IntTensor::new(vec![3, 5], (0..15).map(|v| v - 7).collect());
        let p = Tensor::<F>::from_int(&["a", "b"], &t).unwrap();
        assert_eq!(p.layout().padded_sizes(), vec![4, 8]);
        assert_eq!(p.get(&[2, 4]), embed(7));
        assert_eq!(p.get(&[2, 5]), F::ZERO);
        assert_eq!(p.get(&[3, 0]), F::ZERO);
        assert_eq!(p.to_int().unwrap(), t);
        let v = Tensor::<F>::from_i64("x", &[1, 2, 3]).unwrap();
        assert_eq!(v.evals(), &[F::ONE, F::TWO, F::from_u64(3), F::ZERO]);
    }

    /// Restriction on leading, trailing and middle axes, and the full evaluation,
    /// against the definition on a random tensor with a non-power-of-two size.
    #[test]
    fn restriction_matches_naive_evaluation() {
        let mut rng = SmallRng::seed_from_u64(2);
        let layout = Layout::new(&[("a", 3), ("b", 5), ("c", 2)]).unwrap();
        let values: Vec<F> = (0..30).map(|_| rng.random()).collect();
        let t = Tensor::from_values(layout, &values).unwrap();
        let n = t.num_variables();
        assert_eq!(n, 2 + 3 + 1);
        let full = point(&mut rng, n);
        assert_eq!(t.eval(&full), t.eval_naive(&full));

        // Each axis, then the restricted tensor evaluated at the rest of the point.
        for (name, range) in [("a", 0..2), ("b", 2..5), ("c", 5..6)] {
            let r = t.restrict(name, &full[range.clone()]).unwrap();
            assert_eq!(r.layout().ndim(), 2);
            let rest: Vec<EF> = full
                .iter()
                .enumerate()
                .filter(|(i, _)| !range.contains(i))
                .map(|(_, &v)| v)
                .collect();
            assert_eq!(r.eval_naive(&rest), t.eval_naive(&full), "axis {name}");
            // A restricted tensor restricted again on a middle or trailing axis.
            let other = r.layout().axes()[0].name.clone();
            let ov = r.layout().vars(0);
            let rr = r.restrict(&other, &rest[ov.clone()]).unwrap();
            let rest2: Vec<EF> = rest[ov.end..].to_vec();
            assert_eq!(rr.eval_naive(&rest2), t.eval_naive(&full));
        }
        // A wrong point length and an unknown axis are errors.
        assert!(t.restrict("a", &full[0..1]).is_err());
        assert!(t.restrict("z", &full[0..1]).is_err());
    }

    /// A restriction of an extension-field tensor, as the prover's working tables need.
    #[test]
    fn restriction_of_extension_tensor() {
        let mut rng = SmallRng::seed_from_u64(5);
        let layout = Layout::new(&[("a", 4), ("b", 8)]).unwrap();
        let values: Vec<EF> = (0..32).map(|_| ext(&mut rng)).collect();
        let t = Tensor::new(layout, values).unwrap();
        let p = point(&mut rng, 5);
        let r = t.restrict("b", &p[2..5]).unwrap();
        assert_eq!(r.eval_naive(&p[0..2]), t.eval_naive(&p));
        assert_eq!(t.eval(&p), t.eval_naive(&p));
    }

    /// A tensor over some of the axes of a layout, broadcast over the others, is the
    /// polynomial in the variables of its axes: its value at a point is its value at
    /// the coordinates of those axes.
    #[test]
    fn broadcast_is_a_polynomial_in_fewer_variables() {
        let mut rng = SmallRng::seed_from_u64(10);
        let full = Layout::new(&[("g", 3), ("t", 5), ("e", 6)]).unwrap();
        let sub = Layout::new(&[("g", 3), ("e", 6)]).unwrap();
        let t = IntTensor::new(
            vec![3, 6],
            (0..18).map(|_| rng.random_range(-100..100)).collect(),
        );
        let small = Tensor::<F>::from_int(&["g", "e"], &t).unwrap();
        let big = small.broadcast(&full).unwrap();
        assert_eq!(big.get(&[2, 7, 4]), small.get(&[2, 4]));
        let q = point(&mut rng, full.num_variables());
        let qs = full.sub_point(&sub, &q).unwrap();
        assert_eq!(big.eval_naive(&q), small.eval_naive(&qs));
        assert!(full.contains(&sub));
        assert!(!full.contains(&Layout::new(&[("e", 6), ("g", 3)]).unwrap()));
        assert!(!full.contains(&Layout::new(&[("g", 4)]).unwrap()));
        assert!(small.broadcast(&Layout::new(&[("g", 3)]).unwrap()).is_err());
    }
}
