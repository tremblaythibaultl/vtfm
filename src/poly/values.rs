//! The values of a node, narrow: the entries of a tensor of the base field as signed
//! integers of 1, 2 or 4 bytes, the narrowest which holds every one of them, or as
//! field elements when one does not fit 4 bytes (`docs/memory.md`, Section 4). The
//! width is that of the values themselves, measured when they are made, and an entry
//! is widened to the field where a step reads it (`Evals`), so that the field
//! elements, and the proofs, are those of a tensor of `F`.

use p3_field::integers::QuotientMap;
use p3_field::{Algebra, Field, PrimeCharacteristicRing, PrimeField64};
use rayon::prelude::*;

use super::F;
use super::eq::{restrict_vars, restrict_vars_by};
use super::layout::{Layout, PolyError, Result};
use super::tensor::{Tensor, embed, pad_with, unembed};
use crate::model::IntTensor;

/// Read access to the evaluations of a tensor of the base field, whatever they are
/// stored as: a `Tensor`, or the narrow `Values` of a node.
pub trait Evals<A: Field>: Sync {
    fn layout(&self) -> &Layout;

    /// The entry at a padded flat index.
    fn at(&self, x: usize) -> A;

    /// The entries `start..start + out.len()`, written to `out`.
    fn copy_to(&self, start: usize, out: &mut [A]);

    /// Every entry, as field elements.
    fn to_vec(&self) -> Vec<A>;

    /// The evaluation at a point of all the variables, as `Tensor::eval`.
    fn eval<EF: Field + Algebra<A>>(&self, point: &[EF]) -> EF;

    /// The polynomial with the named axis fixed to a point, as `Tensor::restrict`.
    fn restrict<EF: Field + Algebra<A>>(&self, name: &str, point: &[EF]) -> Result<Tensor<EF>>;

    fn num_variables(&self) -> usize {
        self.layout().num_variables()
    }
}

impl<A: Field> Evals<A> for Tensor<A> {
    fn layout(&self) -> &Layout {
        Tensor::layout(self)
    }

    #[inline]
    fn at(&self, x: usize) -> A {
        self.evals()[x]
    }

    fn copy_to(&self, start: usize, out: &mut [A]) {
        out.copy_from_slice(&self.evals()[start..start + out.len()]);
    }

    fn to_vec(&self) -> Vec<A> {
        self.evals().to_vec()
    }

    fn eval<EF: Field + Algebra<A>>(&self, point: &[EF]) -> EF {
        Tensor::eval(self, point)
    }

    fn restrict<EF: Field + Algebra<A>>(&self, name: &str, point: &[EF]) -> Result<Tensor<EF>> {
        Tensor::restrict(self, name, point)
    }
}

/// What a claim carries of the tensor it is on: its layout and its entries as field
/// elements, for any `Evals` (an object, which `Evals` is not).
pub trait Widen<A>: Sync + std::fmt::Debug {
    fn layout_of(&self) -> &Layout;
    fn widened(&self) -> Vec<A>;
}

impl<A: Field, T: Evals<A> + std::fmt::Debug> Widen<A> for T {
    fn layout_of(&self) -> &Layout {
        self.layout()
    }

    fn widened(&self) -> Vec<A> {
        self.to_vec()
    }
}

/// A stored entry: a signed integer or a field element, lifted to the field.
pub trait Entry: Copy + Send + Sync + 'static {
    fn lift(self) -> F;
}

impl Entry for i8 {
    #[inline(always)]
    fn lift(self) -> F {
        F::from_int(i64::from(self))
    }
}

impl Entry for i16 {
    #[inline(always)]
    fn lift(self) -> F {
        F::from_int(i64::from(self))
    }
}

impl Entry for i32 {
    #[inline(always)]
    fn lift(self) -> F {
        F::from_int(i64::from(self))
    }
}

impl Entry for F {
    #[inline(always)]
    fn lift(self) -> F {
        self
    }
}

/// The entries of a tensor, at one width.
#[derive(Clone, Debug)]
pub enum Entries {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    Wide(Vec<F>),
}

/// `$body` on the entries as a slice `$v` of their own type, each width compiled
/// apart, so that a loop over them reads them as they are stored.
macro_rules! each {
    ($entries:expr, $v:ident => $body:expr) => {
        match $entries {
            Entries::I8($v) => $body,
            Entries::I16($v) => $body,
            Entries::I32($v) => $body,
            Entries::Wide($v) => $body,
        }
    };
}

impl Entries {
    pub fn len(&self) -> usize {
        each!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes per entry.
    pub fn width(&self) -> usize {
        match self {
            Entries::I8(_) => 1,
            Entries::I16(_) => 2,
            Entries::I32(_) => 4,
            Entries::Wide(_) => 8,
        }
    }
}

/// The signed integer of a field element on `(−p/2, p/2)`, when it fits 4 bytes.
#[inline(always)]
fn small(v: F) -> Option<i32> {
    let c = v.as_canonical_u64();
    if c <= i32::MAX as u64 {
        Some(c as i32)
    } else {
        let m = F::ORDER_U64 - c;
        (m <= 1 << 31).then(|| (-(m as i64)) as i32)
    }
}

/// The narrowest width of the integers of `[lo, hi]`.
fn width_of(lo: i64, hi: i64) -> usize {
    let fits = |bits: u32| lo >= -(1i64 << (bits - 1)) && hi < 1i64 << (bits - 1);
    if fits(8) {
        1
    } else if fits(16) {
        2
    } else if fits(32) {
        4
    } else {
        8
    }
}

/// The narrowest width of some integers, 8 bytes for those beyond 4.
fn width_of_ints(ints: &[i64]) -> usize {
    let (lo, hi) = ints
        .par_chunks(CHUNK)
        .map(|c| {
            c.iter()
                .fold((0i64, 0i64), |(lo, hi), &z| (lo.min(z), hi.max(z)))
        })
        .reduce(|| (0, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    width_of(lo, hi)
}

/// Entries of the parallel tasks which make values.
const CHUNK: usize = 1 << 12;

/// The range `[lo, hi]` of the signed integers of some entries, `None` when one does
/// not fit 4 bytes.
type Range32 = Option<(i32, i32)>;

fn join(a: (i32, i32), b: (i32, i32)) -> (i32, i32) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// Field elements of 4-byte integers at the narrowest width of `[lo, hi]`.
fn narrowed(values: &[F], lo: i32, hi: i32) -> Entries {
    let cast = |v: F| small(v).expect("a value of the measured range");
    match width_of(i64::from(lo), i64::from(hi)) {
        1 => Entries::I8(values.par_iter().map(|&v| cast(v) as i8).collect()),
        2 => Entries::I16(values.par_iter().map(|&v| cast(v) as i16).collect()),
        _ => Entries::I32(values.par_iter().map(|&v| cast(v)).collect()),
    }
}

/// The values of a node: a layout and its entries over the padded positions, in the
/// padded row-major order of `Tensor`.
#[derive(Clone, Debug)]
pub struct Values {
    layout: Layout,
    entries: Entries,
}

impl Values {
    pub fn new(layout: Layout, entries: Entries) -> Result<Self> {
        if entries.len() != layout.len() {
            return Err(PolyError::Length(entries.len(), layout.len()));
        }
        Ok(Self { layout, entries })
    }

    /// The field elements of a tensor as they are, 8 bytes per entry.
    pub fn wide(t: Tensor<F>) -> Self {
        let layout = t.layout().clone();
        Self {
            layout,
            entries: Entries::Wide(t.into_evals()),
        }
    }

    /// The field elements of a tensor at the narrowest width which holds them.
    pub fn narrow(t: Tensor<F>) -> Self {
        let range: Range32 = t
            .evals()
            .par_chunks(CHUNK)
            .map(|c| {
                c.iter()
                    .try_fold((0, 0), |r, &v| small(v).map(|z| join(r, (z, z))))
            })
            .try_reduce(|| (0, 0), |a, b| Some(join(a, b)));
        match range {
            Some((lo, hi)) => Self {
                entries: narrowed(t.evals(), lo, hi),
                layout: t.layout().clone(),
            },
            None => Self::wide(t),
        }
    }

    /// The values of a layout made chunk by chunk, at the narrowest width: `fill(start,
    /// out)` writes the entries `start..start + out.len()` as field elements, and
    /// `unit`, which divides the layout's size, divides every chunk. The entries are
    /// made into 4-byte integers and narrowed; when one does not fit, they are made
    /// again as field elements.
    pub fn build(layout: Layout, unit: usize, fill: impl Fn(usize, &mut [F]) + Sync) -> Self {
        let len = layout.len();
        let chunk = (CHUNK / unit.max(1)).max(1) * unit.max(1);
        let mut ints = vec![0i32; len];
        let range: Range32 = ints
            .par_chunks_mut(chunk)
            .enumerate()
            .map_init(Vec::new, |buf: &mut Vec<F>, (c, out)| {
                buf.clear();
                buf.resize(out.len(), F::ZERO);
                fill(c * chunk, buf);
                let mut r = (0, 0);
                for (o, &v) in out.iter_mut().zip(buf.iter()) {
                    let z = small(v)?;
                    *o = z;
                    r = join(r, (z, z));
                }
                Some(r)
            })
            .try_reduce(|| (0, 0), |a, b| Some(join(a, b)));
        let entries = match range {
            Some((lo, hi)) => match width_of(i64::from(lo), i64::from(hi)) {
                1 => Entries::I8(ints.par_iter().map(|&z| z as i8).collect()),
                2 => Entries::I16(ints.par_iter().map(|&z| z as i16).collect()),
                _ => Entries::I32(ints),
            },
            None => {
                drop(ints);
                let mut wide = F::zero_vec(len);
                wide.par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(c, out)| fill(c * chunk, out));
                Entries::Wide(wide)
            }
        };
        Self { layout, entries }
    }

    /// Signed integers in the padded order of a layout, at the narrowest width.
    pub fn from_ints(layout: Layout, ints: &[i64]) -> Result<Self> {
        if ints.len() != layout.len() {
            return Err(PolyError::Length(ints.len(), layout.len()));
        }
        let entries = match width_of_ints(ints) {
            1 => Entries::I8(ints.par_iter().map(|&z| z as i8).collect()),
            2 => Entries::I16(ints.par_iter().map(|&z| z as i16).collect()),
            4 => Entries::I32(ints.par_iter().map(|&z| z as i32).collect()),
            _ => Entries::Wide(ints.par_iter().map(|&z| embed(z)).collect()),
        };
        Ok(Self { layout, entries })
    }

    /// An integer tensor padded under the named axes, as `Tensor::from_int`, at the
    /// narrowest width.
    pub fn from_int(names: &[&str], t: &IntTensor) -> Result<Self> {
        Self::from_int_shaped(names, &t.shape, &t.data)
    }

    /// The integers `data` of the C-order shape `shape`, padded under the named axes,
    /// at the narrowest width; the padding is made at that width.
    pub fn from_int_shaped(names: &[&str], shape: &[usize], data: &[i64]) -> Result<Self> {
        if names.len() != shape.len() {
            return Err(PolyError::Shape(format!(
                "{} names for a tensor of shape {shape:?}",
                names.len(),
            )));
        }
        let axes: Vec<(&str, usize)> = names.iter().copied().zip(shape.iter().copied()).collect();
        let layout = Layout::new(&axes)?;
        let entries = match width_of_ints(data) {
            1 => Entries::I8(pad_with(&layout, data, 0, |z| z as i8)?),
            2 => Entries::I16(pad_with(&layout, data, 0, |z| z as i16)?),
            4 => Entries::I32(pad_with(&layout, data, 0, |z| z as i32)?),
            _ => Entries::Wide(pad_with(&layout, data, F::ZERO, embed)?),
        };
        Ok(Self { layout, entries })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn entries(&self) -> &Entries {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes per entry.
    pub fn width(&self) -> usize {
        self.entries.width()
    }

    /// The bytes of the entries.
    pub fn bytes(&self) -> usize {
        self.len() * self.width()
    }

    /// The same entries under another layout of the same size.
    pub fn with_layout(self, layout: Layout) -> Result<Self> {
        Self::new(layout, self.entries)
    }

    /// The entries `start..start + layout.len()` under `layout`, at their width.
    pub fn slice(&self, start: usize, layout: Layout) -> Result<Self> {
        let len = layout.len();
        if start + len > self.len() {
            return Err(PolyError::Length(start + len, self.len()));
        }
        let entries = match &self.entries {
            Entries::I8(v) => Entries::I8(v[start..start + len].to_vec()),
            Entries::I16(v) => Entries::I16(v[start..start + len].to_vec()),
            Entries::I32(v) => Entries::I32(v[start..start + len].to_vec()),
            Entries::Wide(v) => Entries::Wide(v[start..start + len].to_vec()),
        };
        Ok(Self { layout, entries })
    }

    /// The entries as field elements.
    pub fn to_tensor(&self) -> Tensor<F> {
        let layout = self.layout.clone();
        Tensor::new(layout, self.to_vec()).expect("the entries fill the layout")
    }

    pub fn into_tensor(self) -> Tensor<F> {
        match self.entries {
            Entries::Wide(v) => Tensor::new(self.layout, v).expect("the entries fill the layout"),
            _ => self.to_tensor(),
        }
    }

    /// The real values as signed integers, as `Tensor::to_int`.
    pub fn to_int(&self) -> Result<IntTensor> {
        self.to_tensor().to_int()
    }

    /// The entry at a padded flat index set to `v`, the entries widened first when
    /// `v` does not fit their width: a forging prover's change, for the tests.
    pub fn set(&mut self, x: usize, v: F) {
        let fits = small(v)
            .map(i64::from)
            .map(|z| width_of(z, z) <= self.width());
        match (&mut self.entries, fits) {
            (Entries::I8(e), Some(true)) => e[x] = small(v).unwrap() as i8,
            (Entries::I16(e), Some(true)) => e[x] = small(v).unwrap() as i16,
            (Entries::I32(e), Some(true)) => e[x] = small(v).unwrap(),
            (Entries::Wide(e), _) => e[x] = v,
            _ => {
                self.entries = Entries::Wide(self.to_vec());
                self.set(x, v);
            }
        }
    }

    /// The entry at a padded flat index as a signed integer.
    pub fn int_at(&self, x: usize) -> Result<i64> {
        match &self.entries {
            Entries::I8(v) => Ok(i64::from(v[x])),
            Entries::I16(v) => Ok(i64::from(v[x])),
            Entries::I32(v) => Ok(i64::from(v[x])),
            Entries::Wide(v) => unembed(v[x]),
        }
    }
}

impl From<Tensor<F>> for Values {
    fn from(t: Tensor<F>) -> Self {
        Self::narrow(t)
    }
}

/// The same field elements under the same layout, whatever their widths.
impl PartialEq for Values {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout
            && (0..self.len())
                .into_par_iter()
                .all(|x| self.at(x) == other.at(x))
    }
}

impl Eq for Values {}

impl Evals<F> for Values {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    #[inline]
    fn at(&self, x: usize) -> F {
        each!(&self.entries, v => v[x].lift())
    }

    fn copy_to(&self, start: usize, out: &mut [F]) {
        let end = start + out.len();
        each!(&self.entries, v => {
            for (o, &e) in out.iter_mut().zip(&v[start..end]) {
                *o = e.lift();
            }
        })
    }

    fn to_vec(&self) -> Vec<F> {
        each!(&self.entries, v => v.par_iter().with_min_len(CHUNK).map(|&e| e.lift()).collect())
    }

    fn eval<EF: Field + Algebra<F>>(&self, point: &[EF]) -> EF {
        let n = self.layout.num_variables();
        assert_eq!(point.len(), n);
        // As `Tensor::eval`: the first pass reads the entries, the second its output.
        let top = n / 2;
        let partial: Vec<EF> = each!(&self.entries, v => {
            restrict_vars_by(v, Entry::lift, n, 0..top, &point[..top])
        });
        restrict_vars(&partial, n - top, 0..n - top, &point[top..])[0]
    }

    fn restrict<EF: Field + Algebra<F>>(&self, name: &str, point: &[EF]) -> Result<Tensor<EF>> {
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
        let n = self.layout.num_variables();
        let evals: Vec<EF> = each!(&self.entries, v => {
            restrict_vars_by(v, Entry::lift, n, vars.clone(), point)
        });
        Tensor::new(self.layout.without(&[name])?, evals)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::BasedVectorSpace;

    use super::*;
    use crate::poly::EF;

    fn point(n: usize) -> Vec<EF> {
        (0..n)
            .map(|i| EF::from_basis_coefficients_fn(|j| F::from_u64(7 * i as u64 + j as u64 + 3)))
            .collect()
    }

    #[test]
    fn widths_hold_their_values() {
        let layout = Layout::new(&[("a", 5), ("b", 6)]).unwrap();
        for (bound, width) in [
            (100i64, 1),
            (-129, 2),
            (40_000, 4),
            (-(1 << 31), 4),
            (1 << 31, 8),
        ] {
            let ints: Vec<i64> = (0..30)
                .map(|i| if i == 7 { bound } else { i - 15 })
                .collect();
            let t = Tensor::<F>::from_int(&["a", "b"], &IntTensor::new(vec![5, 6], ints.clone()))
                .unwrap();
            let v = Values::from_int(&["a", "b"], &IntTensor::new(vec![5, 6], ints)).unwrap();
            assert_eq!(v.width(), width);
            assert_eq!(v.to_tensor(), t);
            assert_eq!(Values::narrow(t.clone()).width(), width);
            assert_eq!(v.layout(), &layout);
            let built = Values::build(layout.clone(), 8, |s, out| t.copy_to(s, out));
            assert_eq!(built.width(), width);
            assert_eq!(built.to_tensor(), t);
            let p = point(t.num_variables());
            assert_eq!(Evals::eval(&v, &p), t.eval(&p));
            let q = point(3);
            assert_eq!(
                Evals::restrict(&v, "a", &q).unwrap(),
                t.restrict("a", &q).unwrap()
            );
            for x in 0..t.layout().len() {
                assert_eq!(v.at(x), t.evals()[x]);
                assert_eq!(v.int_at(x).unwrap(), unembed(t.evals()[x]).unwrap());
            }
        }
    }

    #[test]
    fn a_wide_value_stays_wide() {
        let layout = Layout::new(&[("a", 4)]).unwrap();
        let evals = vec![F::ONE, F::from_u64(1 << 40), F::NEG_ONE, F::ZERO];
        let t = Tensor::new(layout, evals).unwrap();
        let v = Values::narrow(t.clone());
        assert_eq!(v.width(), 8);
        assert_eq!(v.to_tensor(), t);
        assert_eq!(small(F::NEG_ONE), Some(-1));
        assert_eq!(small(-F::from_u64(1 << 31)), Some(i32::MIN));
        assert_eq!(small(-F::from_u64((1 << 31) + 1)), None);
        assert_eq!(small(F::from_u64(1 << 31)), None);
    }
}
