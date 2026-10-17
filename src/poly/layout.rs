//! Named axes with a real size and a padded size, the masks of the padding and the
//! relabelings which move no data (plan, Sections 3.4 and 6, item 1).
//!
//! An axis of real size `size` is padded to `2^log` positions, and the real positions
//! are `[0, size)`. Its mask is the multilinear extension of the indicator of
//! `[0, size)`, which the verifier evaluates in `log` field operations from the bits
//! of `size`, never from a table. Two layouts describe the same real positions when
//! their canonical forms agree, which is what `reshape` checks before it relabels
//! the variables of a tensor.

use std::ops::Range;

use p3_field::Field;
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

    /// Axes with an explicit padded log size.
    pub fn padded(axes: &[(&str, usize, usize)]) -> Result<Self> {
        Self::from_axes(
            axes.iter()
                .map(|&(n, s, l)| Axis::padded(n, s, l))
                .collect(),
        )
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
        let tables: Vec<Vec<F>> = self.axes.iter().map(|a| a.mask_table()).collect();
        let mut out = vec![F::ONE];
        for t in &tables {
            out = out
                .iter()
                .flat_map(|&o| t.iter().map(move |&m| o * m))
                .collect();
        }
        out
    }

    fn canonical(&self) -> Vec<VarTag> {
        self.axes.iter().flat_map(|a| a.canonical()).collect()
    }

    /// Whether two layouts of the same variables have the same real positions.
    pub fn same_real_positions(&self, other: &Layout) -> bool {
        self.num_variables() == other.num_variables() && self.canonical() == other.canonical()
    }

    /// The same variables under new axes, when the real positions agree.
    pub fn reshape(&self, axes: &[(&str, usize)]) -> Result<Self> {
        let new = Self::new(axes)?;
        self.check_relabel(new)
    }

    /// Like `reshape` with explicit padded log sizes.
    pub fn reshape_padded(&self, axes: &[(&str, usize, usize)]) -> Result<Self> {
        let new = Self::padded(axes)?;
        self.check_relabel(new)
    }

    fn check_relabel(&self, new: Self) -> Result<Self> {
        if new.num_variables() != self.num_variables() {
            return Err(PolyError::Shape(format!(
                "reshape of {} variables to {}",
                self.num_variables(),
                new.num_variables()
            )));
        }
        if !self.same_real_positions(&new) {
            return Err(PolyError::Shape(format!(
                "reshape {:?} to {:?} changes the real positions",
                self.describe(),
                new.describe()
            )));
        }
        Ok(new)
    }

    /// One axis split into two, the first taking its most significant variables:
    /// the head split of 256 lanes into (8 heads, 32 lanes).
    pub fn split_axis(
        &self,
        name: &str,
        outer: (&str, usize),
        inner: (&str, usize),
    ) -> Result<Self> {
        let i = self.index_of(name)?;
        let (outer, inner) = (Axis::new(outer.0, outer.1), Axis::new(inner.0, inner.1));
        if outer.log + inner.log != self.axes[i].log {
            return Err(PolyError::Shape(format!(
                "split of {name} ({} variables) into {} and {} variables",
                self.axes[i].log, outer.log, inner.log
            )));
        }
        let mut axes = self.axes.clone();
        axes.splice(i..=i, [outer, inner]);
        self.check_relabel(Self::from_axes(axes)?)
    }

    /// Two adjacent axes merged into one, the inverse of `split_axis`.
    pub fn merge_axes(&self, outer: &str, inner: &str, name: &str) -> Result<Self> {
        let i = self.index_of(outer)?;
        if self.index_of(inner)? != i + 1 {
            return Err(PolyError::Shape(format!(
                "{outer} and {inner} are not adjacent"
            )));
        }
        let (o, n) = (&self.axes[i], &self.axes[i + 1]);
        let size = if n.is_full() {
            o.size << n.log
        } else if o.size == 1 {
            n.size
        } else {
            return Err(PolyError::Shape(format!(
                "merge of {outer} ({} of {}) and {inner} ({} of {}) is not a rectangle",
                o.size,
                o.padded_size(),
                n.size,
                n.padded_size()
            )));
        };
        let merged = Axis::padded(name, size, o.log + n.log);
        let mut axes = self.axes.clone();
        axes.splice(i..=i + 1, [merged]);
        self.check_relabel(Self::from_axes(axes)?)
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

    /// The axes in another order; the data must then move, see `Tensor::transpose_copy`.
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
        let split = e.split_axis("e", ("head", 6), ("lane", 32)).unwrap();
        assert_eq!(split.axes()[1], Axis::new("head", 6));
        assert_eq!(split.axes()[2], Axis::new("lane", 32));
        assert_eq!(split.merge_axes("head", "lane", "e").unwrap(), e);
        assert_eq!(
            e.reshape(&[("t", 40), ("head", 6), ("lane", 32)]).unwrap(),
            split
        );
        // 40 = 5 · 8: the split (5, 8) keeps the real positions, the split (10, 4) too,
        // but a split of 6 lanes into (2, 3) does not.
        assert!(e.split_axis("t", ("a", 5), ("b", 8)).is_ok());
        assert!(e.split_axis("t", ("a", 10), ("b", 4)).is_ok());
        assert!(e.split_axis("t", ("a", 3), ("b", 16)).is_err());
        let six = Layout::new(&[("x", 6)]).unwrap();
        assert!(six.split_axis("x", ("a", 2), ("b", 3)).is_err());
        assert!(six.split_axis("x", ("a", 3), ("b", 2)).is_ok());
        // Padding beyond the next power of two is a leading zero variable.
        let wide = Layout::padded(&[("x", 6, 4)]).unwrap();
        assert_eq!(
            wide.reshape_padded(&[("z", 1, 1), ("x", 6, 3)]).unwrap(),
            Layout::padded(&[("z", 1, 1), ("x", 6, 3)]).unwrap()
        );
        assert!(wide.reshape_padded(&[("x", 6, 3), ("z", 1, 1)]).is_err());
        assert!(wide.reshape(&[("z", 1), ("x", 6)]).is_err());
        assert_eq!(
            e.without(&["e"]).unwrap(),
            Layout::new(&[("t", 40)]).unwrap()
        );
        assert_eq!(e.permuted(&["e", "t"]).unwrap().axes()[0].name, "e");
    }
}
