//! The lookup tables (plan, Sections 3.2 and 5): a table is a set of rows
//! `(j + offset, T_1[j], …, T_k[j])` for `j` in `[0, size)`, an index column which
//! the verifier evaluates in closed form and `k` value columns which are public
//! tensors, committed with the parameters. The range table `[0, 2^b)` and the small
//! tables `[0, n)` have no value column; the pair tables (the exponentials, GELU)
//! have one, and the powers of two of the LayerNorm several.
//!
//! A table of `size` rows is stored over `m = ⌈log2 size⌉` variables, and its padded
//! rows repeat the last row, index included. As such, every row of the padded
//! table is a row of the table, and a multiplicity which a prover puts on a padded
//! row looks up nothing which is not in the table; padding with zeros would add the
//! row `(j, 0, …, 0)` for every padded `j`, i.e. values outside the table. The
//! index column is then `min(j, size − 1) + offset`, whose multilinear extension the
//! verifier evaluates in `O(m)` field operations from the bits of `size`, as the
//! masks of `poly`.

use p3_field::{Algebra, Field, PrimeField64};
use rayon::prelude::*;

use super::{LogupError, Result};
use crate::poly::{Axis, Layout, Tensor, embed, log2_ceil, restrict_vars, unembed};

/// The last component of the name of the multiplicities, `<instance>/mult`, which no
/// value column may take, since a claim on it is named `<table>/<column>`.
pub const MULT: &str = "mult";

/// The public description of a table: what the verifier needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableShape {
    name: String,
    size: usize,
    offset: i64,
    columns: Vec<String>,
}

impl TableShape {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Real rows.
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn num_variables(&self) -> usize {
        log2_ceil(self.size)
    }

    pub fn padded_size(&self) -> usize {
        1 << self.num_variables()
    }

    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// Entries of a row: the index and the value columns.
    pub fn width(&self) -> usize {
        1 + self.columns.len()
    }

    /// The names of the value columns, as the claims on them name them: `table/column`.
    pub fn column_names(&self) -> Vec<String> {
        self.columns
            .iter()
            .map(|c| format!("{}/{c}", self.name))
            .collect()
    }

    /// The multilinear extension of the index column `min(j, size − 1) + offset` at a
    /// point of `m` coordinates, most significant first. With `w_b = 2^(m − 1 − b)`,
    /// the real part is `Σ_{x < size} eq(r, x) · x`, a sum over the bits `k` where
    /// `size` has a 1 of the event that `x` agrees with `size` above `k` and has a 0
    /// at `k`: its weight is the mask's, `Π_{c < k} eq(size_c, r_c) · (1 − r_k)`, and
    /// on it `x` is `Σ_{c < k} w_c size_c + Σ_{c > k} w_c r_c` in expectation. The
    /// padded rows add `(size − 1) · (1 − mask(r))`.
    pub fn index_eval<EF: Field>(&self, point: &[EF]) -> EF {
        let m = self.num_variables();
        assert_eq!(point.len(), m, "table {}", self.name);
        let weight = |b: usize| EF::from_u64(1 << (m - 1 - b));
        let mut suffix = vec![EF::ZERO; m + 1];
        for b in (0..m).rev() {
            suffix[b] = suffix[b + 1] + weight(b) * point[b];
        }
        let value = if self.size == 1 << m {
            suffix[0]
        } else {
            let mut acc = EF::ZERO;
            let mut prefix = EF::ONE;
            let mut high = EF::ZERO;
            for (b, &r) in point.iter().enumerate() {
                if (self.size >> (m - 1 - b)) & 1 == 1 {
                    acc += prefix * (EF::ONE - r) * (high + suffix[b + 1]);
                    prefix *= r;
                    high += weight(b);
                } else {
                    prefix *= EF::ONE - r;
                }
            }
            let mask = Axis::new("row", self.size).mask_eval(point);
            acc + EF::from_u64(self.size as u64 - 1) * (EF::ONE - mask)
        };
        if self.offset >= 0 {
            value + EF::from_u64(self.offset as u64)
        } else {
            value - EF::from_u64(self.offset.unsigned_abs())
        }
    }

    /// The dense index column over the padded rows.
    pub fn index_table<F: PrimeField64>(&self) -> Vec<F> {
        (0..self.padded_size())
            .into_par_iter()
            .map(|j| embed(j.min(self.size - 1) as i64 + self.offset))
            .collect()
    }

    /// One line which binds the table in a transcript.
    pub fn describe(&self) -> String {
        format!(
            "{}[{}{:+}]({})",
            self.name,
            self.size,
            self.offset,
            self.columns.join(",")
        )
    }
}

/// A table with its value columns over the padded rows.
#[derive(Clone, Debug)]
pub struct Table<F> {
    shape: TableShape,
    columns: Vec<Vec<F>>,
}

impl<F: Field> Table<F> {
    pub fn shape(&self) -> &TableShape {
        &self.shape
    }

    /// Value column `c` over the padded rows.
    pub fn column(&self, c: usize) -> &[F] {
        &self.columns[c]
    }

    /// Value column `c` as a tensor over one full axis `row`, the tensor the claims
    /// on it are about, for the tests.
    pub fn column_tensor(&self, c: usize) -> Tensor<F> {
        let layout = Layout::new(&[("row", self.shape.padded_size())]).unwrap();
        Tensor::new(layout, self.columns[c].clone()).unwrap()
    }

    /// Value column `c` at a point of the row variables, without a copy: two passes,
    /// as `Tensor::eval`.
    pub fn column_eval<EF: Field + Algebra<F>>(&self, c: usize, point: &[EF]) -> EF {
        let n = self.shape.num_variables();
        assert_eq!(point.len(), n, "table {}", self.shape.name);
        let top = n / 2;
        let partial = restrict_vars(&self.columns[c], n, 0..top, &point[..top]);
        restrict_vars(&partial, n - top, 0..n - top, &point[top..])[0]
    }
}

impl<F: PrimeField64> Table<F> {
    /// The rows `(j + offset, columns[0][j], …)` for `j < size`, the columns being
    /// named and of `size` integers each.
    pub fn new(name: &str, size: usize, offset: i64, columns: &[(&str, &[i64])]) -> Result<Self> {
        if size == 0 {
            return Err(LogupError::Shape(format!("table {name} has no row")));
        }
        if let Some(&(col, _)) = columns.iter().find(|&&(c, _)| c == MULT) {
            return Err(LogupError::Shape(format!(
                "column {col} of {name}: the name of the multiplicities is reserved"
            )));
        }
        let padded = 1usize << log2_ceil(size);
        let mut values = Vec::with_capacity(columns.len());
        for &(col, data) in columns {
            if data.len() != size {
                return Err(LogupError::Shape(format!(
                    "column {col} of {name} has {} values for {size} rows",
                    data.len()
                )));
            }
            values.push(
                (0..padded)
                    .into_par_iter()
                    .map(|j| embed(data[j.min(size - 1)]))
                    .collect(),
            );
        }
        Ok(Self {
            shape: TableShape {
                name: name.to_string(),
                size,
                offset,
                columns: columns.iter().map(|&(c, _)| c.to_string()).collect(),
            },
            columns: values,
        })
    }

    /// The range table `[0, 2^bits)`, named `range<bits>`.
    pub fn range(bits: u32) -> Self {
        Self::interval(&format!("range{bits}"), 1 << bits)
    }

    /// The signed range table `[−2^(bits − 1), 2^(bits − 1))`, named `srange<bits>`:
    /// a range of index offset `−2^(bits − 1)`.
    pub fn signed_range(bits: u32) -> Self {
        Self::new(
            &format!("srange{bits}"),
            1 << bits,
            -(1i64 << (bits - 1)),
            &[],
        )
        .expect("a table of one row at least")
    }

    /// The small table `[0, size)`, e.g. the LayerNorm remainders `[0, 192)`.
    pub fn interval(name: &str, size: usize) -> Self {
        Self::new(name, size, 0, &[]).expect("a table of one row at least")
    }

    /// The real row a tuple `(index, values…)` of field elements equals, if any.
    pub fn row_of(&self, tuple: &[F]) -> Option<usize> {
        debug_assert_eq!(tuple.len(), self.shape.width());
        let j = unembed(tuple[0]).ok()?.checked_sub(self.shape.offset)?;
        if j < 0 || j as usize >= self.shape.size {
            return None;
        }
        let j = j as usize;
        self.columns
            .iter()
            .zip(&tuple[1..])
            .all(|(col, &v)| col[j] == v)
            .then_some(j)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F};

    /// The closed form of the index column against the dense table, at every vertex
    /// and at a random point, for sizes with and without padding and with offsets.
    #[test]
    fn index_closed_form() {
        let mut rng = SmallRng::seed_from_u64(5);
        for (size, offset) in [
            (1, 0),
            (2, 0),
            (5, 0),
            (8, -4),
            (13, 7),
            (64, -26),
            (192, 0),
        ] {
            let table = Table::<F>::new("t", size, offset, &[]).unwrap();
            let shape = table.shape();
            let m = shape.num_variables();
            let dense = shape.index_table::<F>();
            let tensor =
                Tensor::new(Layout::new(&[("row", 1 << m)]).unwrap(), dense.clone()).unwrap();
            for (j, &d) in dense.iter().enumerate() {
                let vertex: Vec<EF> = (0..m)
                    .map(|b| EF::from_bool((j >> (m - 1 - b)) & 1 == 1))
                    .collect();
                assert_eq!(shape.index_eval(&vertex), EF::from(d), "{size} {j}");
            }
            let r: Vec<EF> = (0..m)
                .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<F>()))
                .collect();
            assert_eq!(shape.index_eval(&r), tensor.eval_naive(&r), "{size}");
            let values: Vec<i64> = (0..size as i64).map(|j| 3 * j - 5).collect();
            let with = Table::<F>::new("t", size, offset, &[("v", &values)]).unwrap();
            assert_eq!(
                with.column_eval(0, &r),
                with.column_tensor(0).eval_naive(&r)
            );
        }
    }

    /// Padded rows repeat the last row, and `row_of` finds real rows only.
    #[test]
    fn rows_and_padding() {
        let values = [10i64, 20, 30, 40, 50];
        let table = Table::<F>::new("pair", 5, -2, &[("out", &values)]).unwrap();
        assert_eq!(table.column(0).len(), 8);
        assert_eq!(table.column(0)[7], F::from_u64(50));
        assert_eq!(table.shape().index_table::<F>()[6], F::from_u64(2));
        assert_eq!(table.row_of(&[-F::ONE, F::from_u64(20)]), Some(1));
        assert_eq!(table.row_of(&[-F::ONE, F::from_u64(30)]), None);
        assert_eq!(table.row_of(&[F::from_u64(3), F::from_u64(50)]), None);
        assert_eq!(table.row_of(&[-F::from_u64(3), F::from_u64(10)]), None);
        let range = Table::<F>::range(4);
        assert_eq!(range.shape().name(), "range4");
        assert_eq!(range.row_of(&[F::from_u64(15)]), Some(15));
        assert_eq!(range.row_of(&[F::from_u64(16)]), None);
        assert_eq!(range.row_of(&[-F::ONE]), None);
        assert!(Table::<F>::new("bad", 3, 0, &[("v", &[1, 2])]).is_err());
        assert!(Table::<F>::new("bad", 2, 0, &[("mult", &[1, 2])]).is_err());
        let signed = Table::<F>::signed_range(4);
        assert_eq!(signed.shape().name(), "srange4");
        assert_eq!(signed.row_of(&[-F::from_u64(8)]), Some(0));
        assert_eq!(signed.row_of(&[F::from_u64(7)]), Some(15));
        assert_eq!(signed.row_of(&[F::from_u64(8)]), None);
    }
}
