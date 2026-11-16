//! Named axes with a real size and a padded size, the masks of the padding and the
//! relabelings which move no data (plan, Sections 3.4 and 6, item 1).
//!
//! An axis of real size `size` is padded to `2^log` positions, and the real positions
//! are `[0, size)`. Its mask is the multilinear extension of the indicator of
//! `[0, size)`, which the verifier evaluates in `log` field operations from the bits
//! of `size`, never from a table. Two layouts describe the same real positions when
//! their canonical forms agree, which is what the graph's `reshape` checks before it
//! relabels the variables of a tensor.

use std::ops::Range;

use p3_field::Field;
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PolyError {
    #[error("no axis {0}")]
    NoAxis(String),
    #[error("axis {0} given twice")]
    DuplicateAxis(String),
    #[error("{0}")]
    Shape(String),
    #[error("{0} values do not fill a layout of {1}")]
    Length(usize, usize),
    #[error("the value {0} is outside the signed range of the field")]
    Range(u64),
}

pub type Result<T> = std::result::Result<T, PolyError>;

/// Smallest `log` with `2^log ≥ size`; 0 for a size of 0 or 1.
pub fn log2_ceil(size: usize) -> usize {
    size.next_power_of_two().trailing_zeros() as usize
}

/// One axis: its name, its real size and the log of its padded size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Axis {
    pub name: String,
    pub size: usize,
    pub log: usize,
}

impl Axis {
    pub fn new(name: &str, size: usize) -> Self {
        Self::padded(name, size, log2_ceil(size))
    }

    /// An axis padded beyond the next power of two.
    pub fn padded(name: &str, size: usize, log: usize) -> Self {
        assert!(size <= 1 << log, "axis {name}: {size} > 2^{log}");
        Self {
            name: name.to_string(),
            size,
            log,
        }
    }

    pub fn padded_size(&self) -> usize {
        1 << self.log
    }

    pub fn is_full(&self) -> bool {
        self.size == self.padded_size()
    }

    /// The mask of this axis at a point of its `log` coordinates, most significant
    /// first: `Σ_{b : size_b = 1} (Π_{c < b} eq(size_c, r_c)) · (1 − r_b)` over the
    /// bits `b` of `size`, since a position is real when it agrees with `size` above
    /// some bit where `size` has a 1 and it has a 0.
    pub fn mask_eval<EF: Field>(&self, point: &[EF]) -> EF {
        assert_eq!(point.len(), self.log, "axis {}", self.name);
        if self.is_full() {
            return EF::ONE;
        }
        let mut acc = EF::ZERO;
        let mut prefix = EF::ONE;
        for (b, &r) in point.iter().enumerate() {
            let bit = (self.size >> (self.log - 1 - b)) & 1 == 1;
            if bit {
                acc += prefix * (EF::ONE - r);
                prefix *= r;
            } else {
                prefix *= EF::ONE - r;
            }
        }
        acc
    }

    /// The dense mask of this axis, of which `Layout::mask_table` is the product.
    pub fn mask_table<F: Field>(&self) -> Vec<F> {
        (0..self.padded_size())
            .map(|x| F::from_bool(x < self.size))
            .collect()
    }

    /// The tags of the variables of this axis, most significant first.
    fn canonical(&self) -> Vec<VarTag> {
        if self.is_full() {
            return vec![VarTag::Free; self.log];
        }
        if self.size == 0 {
            return vec![VarTag::Empty; self.log];
        }
        let trailing = self.size.trailing_zeros() as usize;
        let odd = self.size >> trailing;
        // `x < odd · 2^trailing` is `x >> trailing < odd`; an odd size above 1 is a
        // block of its bit length which no split of its variables expresses, and a
        // size of 1 is every variable zero.
        let block = if odd == 1 {
            0
        } else {
            usize::BITS as usize - odd.leading_zeros() as usize
        };
        let zeros = self.log - trailing - block;
        let mut tags = vec![VarTag::Zero; zeros];
        tags.extend(std::iter::repeat_n(
            VarTag::Block { odd, len: block },
            block,
        ));
        tags.extend(std::iter::repeat_n(VarTag::Free, trailing));
        tags
    }
}

/// What a variable contributes to the set of real positions: nothing, the
/// constraint of being 0, or its place in an odd-size block `x < odd` which no
/// split of its variables can express.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarTag {
    Free,
    Zero,
    Empty,
    Block { odd: usize, len: usize },
}

/// The map from a flat index of a layout to the flat index of a sub-layout: the bit
/// fields of the sub-layout's axes, least significant bit and width, concatenated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    fields: Vec<(usize, usize)>,
}

impl Projection {
    #[inline]
    pub fn apply(&self, index: usize) -> usize {
        let mut out = 0;
        for &(lsb, width) in &self.fields {
            out = (out << width) | ((index >> lsb) & ((1 << width) - 1));
        }
        out
    }
}

/// The axes of a tensor in significance order: the first axis holds the most
/// significant variables of the polynomial and varies slowest in memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    axes: Vec<Axis>,
}

impl Layout {
    /// Axes padded to the next power of two.
    pub fn new(axes: &[(&str, usize)]) -> Result<Self> {
        Self::from_axes(axes.iter().map(|&(n, s)| Axis::new(n, s)).collect())
    }

    pub fn from_axes(axes: Vec<Axis>) -> Result<Self> {
        for (i, a) in axes.iter().enumerate() {
            if axes[..i].iter().any(|b| b.name == a.name) {
                return Err(PolyError::DuplicateAxis(a.name.clone()));
            }
        }
        Ok(Self { axes })
    }

    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }

    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    pub fn num_variables(&self) -> usize {
        self.axes.iter().map(|a| a.log).sum()
    }

    /// Number of padded entries, `2^num_variables`.
    pub fn len(&self) -> usize {
        1 << self.num_variables()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn index_of(&self, name: &str) -> Result<usize> {
        self.axes
            .iter()
            .position(|a| a.name == name)
            .ok_or_else(|| PolyError::NoAxis(name.to_string()))
    }

    pub fn axis(&self, name: &str) -> Result<&Axis> {
        Ok(&self.axes[self.index_of(name)?])
    }

    /// The variable positions of an axis, most significant first.
    pub fn vars(&self, axis: usize) -> Range<usize> {
        let start: usize = self.axes[..axis].iter().map(|a| a.log).sum();
        start..start + self.axes[axis].log
    }

    pub fn real_sizes(&self) -> Vec<usize> {
        self.axes.iter().map(|a| a.size).collect()
    }

    pub fn padded_sizes(&self) -> Vec<usize> {
        self.axes.iter().map(|a| a.padded_size()).collect()
    }

    /// Flat index of a multi-index in the padded row-major layout.
    pub fn flat_index(&self, index: &[usize]) -> usize {
        assert_eq!(index.len(), self.ndim());
        let mut flat = 0;
        for (&i, a) in index.iter().zip(&self.axes) {
            assert!(i < a.padded_size(), "index {i} on axis {}", a.name);
            flat = (flat << a.log) | i;
        }
        flat
    }

    /// The product of the masks of every axis at a point of all the variables.
    pub fn mask_eval<EF: Field>(&self, point: &[EF]) -> EF {
        assert_eq!(point.len(), self.num_variables());
        self.axes
            .iter()
            .enumerate()
            .map(|(i, a)| a.mask_eval(&point[self.vars(i)]))
            .product()
    }

    /// The mask of the named axes only, the others being free.
    pub fn mask_eval_axes<EF: Field>(&self, axes: &[&str], point: &[EF]) -> Result<EF> {
        let mut acc = EF::ONE;
        for name in axes {
            let i = self.index_of(name)?;
            acc *= self.axes[i].mask_eval(&point[self.vars(i)]);
        }
        Ok(acc)
    }

    /// The indicator of an index on each of the named axes, the others being free:
    /// `Π eq(j, r)` over the bits of each index, most significant first.
    pub fn index_eval_axes<EF: Field>(&self, at: &[(&str, usize)], point: &[EF]) -> Result<EF> {
        let mut acc = EF::ONE;
        for &(name, j) in at {
            let i = self.index_of(name)?;
            let a = &self.axes[i];
            if j >= a.padded_size() {
                return Err(PolyError::Shape(format!("index {j} on axis {name}")));
            }
            for (b, &r) in point[self.vars(i)].iter().enumerate() {
                acc *= if (j >> (a.log - 1 - b)) & 1 == 1 {
                    r
                } else {
                    EF::ONE - r
                };
            }
        }
        Ok(acc)
    }

    /// The dense mask over every padded position: the prover's tables of a mask and
    /// the commitment's check of the padding, the verifier using `mask_eval`.
    pub fn mask_table<F: Field>(&self) -> Vec<F> {
        let real = self.real_fn();
        (0..self.len())
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|x| F::from_bool(real(x)))
            .collect()
    }

    /// Whether a padded position is real, the mask without its table.
    pub fn real_fn(&self) -> impl Fn(usize) -> bool + Send + Sync + Clone + use<> {
        // Per axis, the least significant bit of its index in the flat index, the
        // mask of its width and its real size: a position is real when the index of
        // every axis is.
        let n = self.num_variables();
        let fields: Vec<(usize, usize, usize)> = (0..self.axes.len())
            .map(|i| {
                let vars = self.vars(i);
                (n - vars.end, (1 << vars.len()) - 1, self.axes[i].size)
            })
            .collect();
        move |x| {
            fields
                .iter()
                .all(|&(lsb, mask, size)| (x >> lsb) & mask < size)
        }
    }

    fn canonical(&self) -> Vec<VarTag> {
        self.axes.iter().flat_map(|a| a.canonical()).collect()
    }

    /// Whether two layouts of the same variables have the same real positions.
    pub fn same_real_positions(&self, other: &Layout) -> bool {
        self.num_variables() == other.num_variables() && self.canonical() == other.canonical()
    }

    pub fn rename_axis(&self, name: &str, new_name: &str) -> Result<Self> {
        let i = self.index_of(name)?;
        let mut axes = self.axes.clone();
        axes[i].name = new_name.to_string();
        Self::from_axes(axes)
    }

    /// The layout without the named axes, as a restriction leaves it.
    pub fn without(&self, names: &[&str]) -> Result<Self> {
        for n in names {
            self.index_of(n)?;
        }
        Self::from_axes(
            self.axes
                .iter()
                .filter(|a| !names.contains(&a.name.as_str()))
                .cloned()
                .collect(),
        )
    }

    /// The axes in another order; the data must then move.
    pub fn permuted(&self, order: &[&str]) -> Result<Self> {
        if order.len() != self.ndim() {
            return Err(PolyError::Shape(format!(
                "permutation of {} axes given {} names",
                self.ndim(),
                order.len()
            )));
        }
        let axes: Vec<Axis> = order
            .iter()
            .map(|n| self.axis(n).cloned())
            .collect::<Result<_>>()?;
        Self::from_axes(axes)
    }

    /// Whether `sub` is this layout on some of its axes: the same axes, in the same
    /// order, each of the same size. A tensor of layout `sub` broadcast over the other
    /// axes is then a polynomial in a subset of the variables.
    pub fn contains(&self, sub: &Layout) -> bool {
        let mut i = 0;
        for a in &sub.axes {
            match self.axes[i..].iter().position(|b| b == a) {
                Some(j) => i += j + 1,
                None => return false,
            }
        }
        true
    }

    /// The projection onto the axes of `sub`, which this layout contains.
    pub fn projection(&self, sub: &Layout) -> Result<Projection> {
        if !self.contains(sub) {
            return Err(PolyError::Shape(format!(
                "{} is not a sub-layout of {}",
                sub.describe(),
                self.describe()
            )));
        }
        let fields = sub
            .axes
            .iter()
            .map(|a| {
                let i = self.index_of(&a.name).unwrap();
                let vars = self.vars(i);
                (self.num_variables() - vars.end, a.log)
            })
            .collect();
        Ok(Projection { fields })
    }

    /// The coordinates of the axes of `sub` in a point of this layout.
    pub fn sub_point<EF: Copy>(&self, sub: &Layout, point: &[EF]) -> Result<Vec<EF>> {
        if point.len() != self.num_variables() {
            return Err(PolyError::Shape(format!(
                "a point of {} coordinates on {} of {} variables",
                point.len(),
                self.describe(),
                self.num_variables()
            )));
        }
        if !self.contains(sub) {
            return Err(PolyError::Shape(format!(
                "{} is not a sub-layout of {}",
                sub.describe(),
                self.describe()
            )));
        }
        let mut out = Vec::with_capacity(sub.num_variables());
        for a in &sub.axes {
            out.extend_from_slice(&point[self.vars(self.index_of(&a.name)?)]);
        }
        Ok(out)
    }

    /// `name(size/2^log)` per axis, for messages.
    pub fn describe(&self) -> String {
        self.axes
            .iter()
            .map(|a| format!("{}({}/{})", a.name, a.size, a.padded_size()))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;
    use p3_goldilocks::Goldilocks;

    use super::*;

    type F = Goldilocks;

    /// The closed form of a mask equals its dense table at every vertex and, on a
    /// random point, the sum of the table against the equality polynomial.
    #[test]
    fn mask_closed_form_matches_table() {
        for (size, log) in [
            (1, 0),
            (1, 1),
            (3, 2),
            (5, 3),
            (6, 3),
            (8, 3),
            (40, 6),
            (192, 8),
            (0, 2),
        ] {
            let axis = Axis::padded("a", size, log);
            let table = axis.mask_table::<F>();
            for (x, &m) in table.iter().enumerate() {
                let vertex: Vec<F> = (0..log)
                    .map(|b| F::from_bool((x >> (log - 1 - b)) & 1 == 1))
                    .collect();
                assert_eq!(axis.mask_eval(&vertex), m, "size {size} at {x}");
            }
            // At a point off the cube: the multilinear extension of the table.
            let point: Vec<F> = (0..log).map(|b| F::from_u64(7 * b as u64 + 3)).collect();
            let mut expected = F::ZERO;
            for (x, &m) in table.iter().enumerate() {
                let mut eq = F::ONE;
                for (b, &r) in point.iter().enumerate() {
                    let bit = (x >> (log - 1 - b)) & 1 == 1;
                    eq *= if bit { r } else { F::ONE - r };
                }
                expected += eq * m;
            }
            assert_eq!(axis.mask_eval(&point), expected, "size {size}");
        }
    }

    #[test]
    fn layout_variables_and_indices() {
        let l = Layout::new(&[("i", 6), ("t", 40), ("k", 32)]).unwrap();
        assert_eq!(l.num_variables(), 3 + 6 + 5);
        assert_eq!(l.vars(1), 3..9);
        assert_eq!(l.flat_index(&[1, 2, 3]), (1 << 11) + (2 << 5) + 3);
        assert_eq!(
            l.mask_table::<F>().iter().filter(|m| m.is_one()).count(),
            6 * 40 * 32
        );
        let p: Vec<F> = (0..14).map(|b| F::from_u64(b as u64 + 2)).collect();
        assert_eq!(
            l.mask_eval(&p),
            l.axes()[0].mask_eval(&p[0..3]) * l.axes()[1].mask_eval(&p[3..9])
        );
        assert_eq!(l.mask_eval_axes(&["k"], &p).unwrap(), F::ONE);
        assert_eq!(l.index_of("zz"), Err(PolyError::NoAxis("zz".into())));
    }

    #[test]
    fn relabelings() {
        // The head split of E = 192 padded to 256 into 6 heads of 32 lanes.
        let e = Layout::new(&[("t", 40), ("e", 192)]).unwrap();
        let split = Layout::new(&[("t", 40), ("head", 6), ("lane", 32)]).unwrap();
        assert!(e.same_real_positions(&split));
        // 40 = 5 · 8: the split (5, 8) keeps the real positions, the split (10, 4) too,
        // but a split of 6 lanes into (2, 3) does not.
        let t = |a: usize, b: usize| Layout::new(&[("a", a), ("b", b), ("e", 192)]).unwrap();
        assert!(e.same_real_positions(&t(5, 8)));
        assert!(e.same_real_positions(&t(10, 4)));
        assert!(!e.same_real_positions(&t(3, 16)));
        let six = Layout::new(&[("x", 6)]).unwrap();
        assert!(!six.same_real_positions(&Layout::new(&[("a", 2), ("b", 3)]).unwrap()));
        assert!(six.same_real_positions(&Layout::new(&[("a", 3), ("b", 2)]).unwrap()));
        // Padding beyond the next power of two is a leading zero variable.
        let wide = Layout::from_axes(vec![Axis::padded("x", 6, 4)]).unwrap();
        let z = |first: bool| {
            let (z, x) = (Axis::padded("z", 1, 1), Axis::padded("x", 6, 3));
            Layout::from_axes(if first { vec![z, x] } else { vec![x, z] }).unwrap()
        };
        assert!(wide.same_real_positions(&z(true)));
        assert!(!wide.same_real_positions(&z(false)));
        assert!(!wide.same_real_positions(&Layout::new(&[("z", 1), ("x", 6)]).unwrap()));
        assert_eq!(
            e.without(&["e"]).unwrap(),
            Layout::new(&[("t", 40)]).unwrap()
        );
        assert_eq!(e.permuted(&["e", "t"]).unwrap().axes()[0].name, "e");
    }
}
