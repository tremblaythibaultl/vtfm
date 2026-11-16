//! The fixed-point preprocessing in the statement (plan, Section 7, M9): the model
//! inputs derived from the raw rows and the statistics of the training rows, as
//! `qtab.intprep` specifies them.
//!
//! *The raw rows.* Feature `f` of a row is an integer `r` on its own grid,
//! `round(x · 2^e_f)` for the exponents `e_f` of the schema of the training set, of at
//! most `RAW_BITS` signed bits, with an indicator code `ι` in `{0, −2, 2, 4}` (finite,
//! NaN, +inf, −inf) and `r = 0` when `ι ≠ 0`. The features are grouped in pairs,
//! `(group, slot)`, and the last slot is padding when the schema has an odd number of
//! features. The schema is public, and so is the raw row of a query.
//!
//! *The statistics*, per slot: the imputation value `m = round(Σ φ r / Σ φ)` over the
//! finite cells, the mean `μ = round(Σ x' / N)` of the imputed cells `x'`, and the
//! divisor `D' = ⌊2^h · sqrt(Q / ((N − 1) κ))⌋` for the sum of squares
//! `Q = Σ (x' − μ)²` and `κ = 2 / u`, `u` the features of the group, 1 at the padding
//! slot; and the target code of the test rows, `T = ⌈Σ y / N⌉`. They are one tensor
//! `(stat, group, slot)` under `com_S`, `T` at the slot `(0, 0)` of its row.
//!
//! *The model inputs.* A cell's value is `clamp(⌊(d · 2^(13+h) + D') / (2D')⌋)` for
//! `d = x' − μ`, clamped to the input site, and its indicator `ι · 2^12`; the targets
//! are `(y · 2^12, 0)` for a training row and `(T · 2^12, −2^13)` for a test row.
//!
//! *The proofs.* The preprocessing proof of the one-time phase reads the raw training
//! rows and labels under `com_R`, whose digest binds the schema, and pins every entry
//! of `com_X`, the model inputs of M6, and of `com_S`: the finite flags by a lookup of
//! the codes, the imputation value and the mean by their divisions with remainders,
//! the deviations range-checked so that their squares do not wrap, the sum of squares
//! shown nonzero at every feature, which is the precondition of the statement (the
//! library drops the features constant on the training rows), the divisor by two
//! inequalities, each cell's value by its division and a range check to the input
//! site, since the honest values of the training rows never clip, and the targets
//! and the test target code from the labels. A query reads `com_S` and derives its
//! model inputs from its public raw row: the division and the clamp of each value,
//! the indicators and the target column from public values and the test target code.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::hash::ByteHash;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_symmetric::CryptographicHasher;

use super::chunk::{com_x_layouts, n_target};
use super::query::QueryDims;
use super::setup::{Commitments, digest_of, members};
use super::{Result, Settings, TabpfnError};
use crate::gkr::graph::{pow2, term, term_at, term_masked};
use crate::gkr::{self, Builder, Committed, CostSheet, Graph, Id, Public, Witness};
use crate::logup::Table;
use crate::model::export::Prep;
use crate::model::{IntTensor, Params, Run};
use crate::pcs::Pcs;
use crate::poly::{EF, F, Layout, Tensor, embed};
use crate::sumcheck::{ProofTranscript, Transcript};

/// The raw values have at most this many signed bits.
const RAW_BITS: u32 = 40;
/// `h`: the divisor carries `h` bits more than the standard deviation on the raw grid.
const DIV_SHIFT: u32 = 5;
/// The training rows the widths below hold for. Up to `GRID_ROWS` rows the schema
/// puts the deviations at up to `2^19 sqrt(N)` and the divisor near `2^24`; above,
/// `qtab.intprep` makes the grid one bit coarser (`sigma_bits`), so that the
/// deviations are of up to `2^18 sqrt(N)` and the divisor near `2^23`, which the same
/// checks hold up to `MAX_ROWS` with a divisor of one bit less (`divisor_bits`).
pub const MAX_ROWS: usize = 8192;
/// The training rows above which the grid of the raw rows is one bit coarser.
pub const GRID_ROWS: usize = 4096;
/// The deviations of the training rows, signed, so that `N` squares of them sum to at
/// most `2^63 < p`; the schema puts them at about 24 bits.
const DEV_BITS: u32 = 26;
const SQUARES_BITS: u32 = 50;
/// The divisor `D' < 2^25` up to `GRID_ROWS` rows and `D' < 2^24` above, so that
/// `(D + 1)² (N − 1) κ < 2^63`.
const DIVISOR_BITS: u32 = 25;

/// The bits of the divisor of a training set of `n` rows.
fn divisor_bits(n: usize) -> u32 {
    if n <= GRID_ROWS {
        DIVISOR_BITS
    } else {
        DIVISOR_BITS - 1
    }
}
/// The remainder of a cell's division, in `[0, 2D')`.
const REM_BITS: u32 = 26;
/// The two gaps of the divisor's inequalities, each below `(2D + 1)(N − 1) κ`.
const GAP_BITS: u32 = 40;
/// What a clamp takes off a value of a query, which the division bounds by
/// `2^RAW_BITS · 2^(13+h) / 2` over a divisor of at least `2^(h+17)` on the schema.
const EXCESS_BITS: u32 = 36;
/// The test target code, a class code below 16.
const LABEL_BITS: u32 = 4;

// No relation of the preprocessing proof wraps past p for N ≤ MAX_ROWS: the sum of the
// squares of the deviations, each at most `2^(2·DEV_BITS − 2)`, and the two sides of
// the divisor's inequalities, `κ ≤ 2`, up to GRID_ROWS rows and above.
const _: () = assert!((MAX_ROWS as u128) << (2 * DEV_BITS - 2) <= 1 << 63);
const _: () = assert!(((GRID_ROWS as u128 - 1) * 2) << (2 * DIVISOR_BITS) < 1 << 63);
const _: () = assert!(((MAX_ROWS as u128 - 1) * 2) << (2 * (DIVISOR_BITS - 1)) < 1 << 63);
const _: () = assert!((1u128 << SQUARES_BITS) << (2 * DIV_SHIFT) < 1 << 63);
/// The rows of the statistics tensor.
const IMPUTE: usize = 0;
const MEAN: usize = 1;
const DIVISOR: usize = 2;
pub(super) const TARGET: usize = 3;
const STATS: usize = 4;
const SLOTS: usize = 2;

pub const NAN_CODE: i64 = -2;

/// The public format of the raw rows of a training set: the exponent of each
/// feature's grid, and the number of classes `K`, whose codes `0 .. K − 1` are the
/// labels, every class present. A member of an ensemble (M10a) has the schema of its
/// training set with an order of the groups and a relabelling of the classes: its raw
/// rows are those of the training set with group `order[j]` at position `j`, and the
/// label of class `c` is `relabel[c]`. Both are empty for the training set itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    pub exponents: Vec<i64>,
    pub classes: usize,
    pub order: Vec<usize>,
    pub relabel: Vec<usize>,
}

impl Schema {
    pub fn of_run(params: &Params, run: &Run) -> Result<Self> {
        let p = prep_of(run)?;
        if p.meta.raw_bits != RAW_BITS || p.meta.div_shift != DIV_SHIFT {
            return Err(TabpfnError::Statement(format!(
                "a preprocessing of {} raw bits and divisor shift {}",
                p.meta.raw_bits, p.meta.div_shift
            )));
        }
        if params.arch.features_per_group != SLOTS {
            return Err(TabpfnError::Statement(format!(
                "{} features per group, not {SLOTS}",
                params.arch.features_per_group
            )));
        }
        let schema = Self {
            exponents: p.meta.exponents.clone(),
            classes: run.dims.n_classes,
            order: Vec::new(),
            relabel: Vec::new(),
        };
        schema.check(params)?;
        if p.meta.order.is_empty() && p.meta.relabel.is_empty() {
            return Ok(schema);
        }
        schema.member(&p.meta.order, &p.meta.relabel)
    }

    /// The schema of a member of an ensemble of this training set: the groups in
    /// `order`, the class `c` relabelled to `relabel[c]`.
    pub fn member(&self, order: &[usize], relabel: &[usize]) -> Result<Self> {
        if self.is_member() {
            return Err(TabpfnError::Statement(
                "a member of a member's schema".into(),
            ));
        }
        let is_perm = |p: &[usize], n: usize| {
            let mut seen = vec![false; n];
            p.len() == n
                && p.iter()
                    .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
        };
        if !is_perm(order, self.groups()) || !is_perm(relabel, self.classes) {
            return Err(TabpfnError::Statement(format!(
                "a member of {} groups and {} classes for {} and {}",
                order.len(),
                relabel.len(),
                self.groups(),
                self.classes
            )));
        }
        Ok(Self {
            order: order.to_vec(),
            relabel: relabel.to_vec(),
            ..self.clone()
        })
    }

    /// Whether this is the schema of a member of an ensemble.
    pub fn is_member(&self) -> bool {
        !self.order.is_empty() || !self.relabel.is_empty()
    }

    /// The training set's schema of a member's.
    pub fn base(&self) -> Self {
        Self {
            order: Vec::new(),
            relabel: Vec::new(),
            ..self.clone()
        }
    }

    /// The training set's group at position `j`.
    fn source(&self, j: usize) -> usize {
        self.order.get(j).copied().unwrap_or(j)
    }

    /// The classes are those of the head's logits, at least one.
    pub fn check(&self, params: &Params) -> Result<()> {
        if self.classes == 0 || self.classes > params.arch.n_out || self.classes > 1 << LABEL_BITS {
            return Err(TabpfnError::Statement(format!(
                "{} classes for {} logits",
                self.classes, params.arch.n_out
            )));
        }
        Ok(())
    }

    pub fn features(&self) -> usize {
        self.exponents.len()
    }

    pub fn groups(&self) -> usize {
        self.features().div_ceil(SLOTS)
    }

    /// `(G, 2)`: 1 at the slot of a feature, 0 at the padding slot, the groups in
    /// the member's order.
    pub fn real(&self) -> IntTensor {
        let g = self.groups();
        let data = (0..g * SLOTS)
            .map(|k| i64::from(self.source(k / SLOTS) * SLOTS + k % SLOTS < self.features()))
            .collect();
        IntTensor::new(vec![g, SLOTS], data)
    }

    /// `(G, 2)`: `κ = 2 / u`, the square of the scale of a group of `u` features.
    fn kappa(&self) -> IntTensor {
        let real = self.real();
        let data = (0..real.len())
            .map(|k| {
                let g = k / SLOTS;
                let used = real.data[g * SLOTS] + real.data[g * SLOTS + 1];
                SLOTS as i64 / used.max(1)
            })
            .collect();
        IntTensor::new(real.shape.clone(), data)
    }

    /// The bytes a digest binds: the number of classes, the number of features and
    /// each exponent, and for a member its order and its relabelling.
    fn bytes(&self) -> Vec<u8> {
        let mut out = (self.classes as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&(self.exponents.len() as u64).to_le_bytes());
        for e in &self.exponents {
            out.extend_from_slice(&e.to_le_bytes());
        }
        if self.is_member() {
            out.extend_from_slice(b"member");
            for list in [&self.order, &self.relabel] {
                out.extend_from_slice(&(list.len() as u64).to_le_bytes());
                for &i in list {
                    out.extend_from_slice(&(i as u64).to_le_bytes());
                }
            }
        }
        out
    }
}

/// The raw rows of a run, which a run exported without them lacks.
pub fn prep_of(run: &Run) -> Result<&Prep> {
    run.prep
        .as_ref()
        .ok_or_else(|| TabpfnError::Statement(format!("{} carries no raw rows", run.name)))
}

/// `(rows, G, 2)` raw values and indicator codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawRows {
    pub values: IntTensor,
    pub codes: IntTensor,
}

impl RawRows {
    pub fn train(run: &Run) -> Result<Self> {
        let p = prep_of(run)?;
        Ok(Self {
            values: p.train_values.clone(),
            codes: p.train_codes.clone(),
        })
    }

    /// Test row `row` of a run, `(G, 2)` each.
    pub fn test_row(run: &Run, row: usize) -> Result<Self> {
        let p = prep_of(run)?;
        if row >= run.dims.M {
            return Err(TabpfnError::Statement(format!(
                "row {row} of {} test rows",
                run.dims.M
            )));
        }
        Ok(Self {
            values: p.test_values.select(0, row),
            codes: p.test_codes.select(0, row),
        })
    }

    fn rows(&self) -> usize {
        self.values.shape[0]
    }

    /// The checks a verifier makes of a public raw row of the schema: the codes, the
    /// values zero where they are not finite and at the padding slot, and their width.
    pub fn check(&self, schema: &Schema) -> Result<()> {
        let g = schema.groups();
        if self.values.shape != [g, SLOTS] || self.codes.shape != [g, SLOTS] {
            return Err(TabpfnError::Statement(format!(
                "a raw row of {:?} for {g} groups",
                self.values.shape
            )));
        }
        let real = schema.real();
        let bound = 1i64 << (RAW_BITS - 1);
        for k in 0..g * SLOTS {
            let (v, c) = (self.values.data[k], self.codes.data[k]);
            if ![0, NAN_CODE, 2, 4].contains(&c) {
                return Err(TabpfnError::Statement(format!("the indicator code {c}")));
            }
            if (c != 0 || real.data[k] == 0) && v != 0 {
                return Err(TabpfnError::Statement(format!(
                    "the raw value {v} at a slot of code {c} or of padding"
                )));
            }
            if real.data[k] == 0 && c != 0 {
                return Err(TabpfnError::Statement("a code at the padding slot".into()));
            }
            if !(-bound..bound).contains(&v) {
                return Err(TabpfnError::Statement(format!(
                    "the raw value {v} is outside {RAW_BITS} bits"
                )));
            }
        }
        Ok(())
    }
}

/// `round(num / den)`, ties up, for `den > 0`.
fn round_div(num: i128, den: i128) -> i128 {
    (2 * num + den).div_euclid(2 * den)
}

fn isqrt(v: i128) -> i128 {
    let mut r = (v as f64).sqrt() as i128;
    while r * r > v {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= v {
        r += 1;
    }
    r
}

/// The statistics of the training rows, per slot `(G, 2)`, and the test target code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stats {
    pub impute: IntTensor,
    pub mean: IntTensor,
    pub squares: IntTensor,
    /// `D'`, 1 at the padding slot.
    pub divisor: IntTensor,
    pub test_target: i64,
}

impl Stats {
    /// The statistics of the raw training rows and their labels, as `qtab.intprep`
    /// fits them, with its preconditions: every feature has a finite cell and is not
    /// constant on the training rows, and the labels are class codes, all present.
    pub fn fit(raw: &RawRows, labels: &IntTensor, schema: &Schema) -> Result<Self> {
        let n = raw.rows();
        let g = schema.groups();
        if !(2..=MAX_ROWS).contains(&n) || raw.values.shape != [n, g, SLOTS] || labels.shape != [n]
        {
            return Err(TabpfnError::Statement(format!(
                "raw rows of {:?} and labels of {:?}",
                raw.values.shape, labels.shape
            )));
        }
        let (real, kappa) = (schema.real(), schema.kappa());
        let mut out = Self {
            impute: IntTensor::new(vec![g, SLOTS], vec![0; g * SLOTS]),
            mean: IntTensor::new(vec![g, SLOTS], vec![0; g * SLOTS]),
            squares: IntTensor::new(vec![g, SLOTS], vec![0; g * SLOTS]),
            divisor: IntTensor::new(vec![g, SLOTS], vec![1; g * SLOTS]),
            test_target: 0,
        };
        for k in 0..g * SLOTS {
            let cell = |i: usize| {
                (
                    raw.values.data[i * g * SLOTS + k],
                    raw.codes.data[i * g * SLOTS + k],
                )
            };
            let (mut sum, mut count) = (0i128, 0i128);
            for i in 0..n {
                let (v, c) = cell(i);
                if c == 0 || real.data[k] == 0 {
                    sum += i128::from(v) * i128::from(real.data[k]);
                    count += 1;
                }
            }
            if count == 0 {
                return Err(TabpfnError::Witness(format!(
                    "slot {k} has no finite training cell"
                )));
            }
            let m = round_div(sum, count);
            let imputed: Vec<i128> = (0..n)
                .map(|i| {
                    let (v, c) = cell(i);
                    if real.data[k] == 0 {
                        0
                    } else if c == 0 {
                        i128::from(v)
                    } else {
                        m
                    }
                })
                .collect();
            let mu = round_div(imputed.iter().sum(), n as i128);
            let q: i128 = imputed.iter().map(|&v| (v - mu) * (v - mu)).sum();
            out.impute.data[k] = m as i64;
            out.mean.data[k] = mu as i64;
            out.squares.data[k] = i64::try_from(q)
                .map_err(|_| TabpfnError::Witness(format!("the squares of slot {k}")))?;
            if real.data[k] == 1 {
                if q == 0 {
                    return Err(TabpfnError::Witness(format!(
                        "feature {k} is constant on the training rows"
                    )));
                }
                let den = (n as i128 - 1) * i128::from(kappa.data[k]);
                out.divisor.data[k] = isqrt((q << (2 * DIV_SHIFT)) / den) as i64;
            }
        }
        let k = schema.classes as i64;
        if labels.data.iter().any(|&y| !(0..k).contains(&y))
            || (0..k).any(|c| !labels.data.contains(&c))
        {
            return Err(TabpfnError::Witness(
                "the labels are not the class codes 0 .. K − 1, all present".into(),
            ));
        }
        let total: i64 = labels.data.iter().sum();
        out.test_target = (total + n as i64 - 1).div_euclid(n as i64);
        Ok(out)
    }

    /// The statistics a run exported.
    pub fn of_run(run: &Run) -> Result<Self> {
        let p = prep_of(run)?;
        Ok(Self {
            impute: p.impute.clone(),
            mean: p.mean.clone(),
            squares: p.squares.clone(),
            divisor: p.divisor.clone(),
            test_target: p.test_target,
        })
    }

    /// The tensor under `com_S`, `(stat, group, slot)`, without the sums of squares,
    /// which the queries do not read.
    pub fn tensor(&self) -> Result<Tensor<F>> {
        let g = self.impute.shape[0];
        let mut data = vec![0i64; STATS * g * SLOTS];
        for (row, t) in [
            (IMPUTE, &self.impute),
            (MEAN, &self.mean),
            (DIVISOR, &self.divisor),
        ] {
            data[row * g * SLOTS..(row + 1) * g * SLOTS].copy_from_slice(&t.data);
        }
        data[TARGET * g * SLOTS] = self.test_target;
        Ok(Tensor::<F>::from_int(
            &["stat", "group", "slot"],
            &IntTensor::new(vec![STATS, g, SLOTS], data),
        )?)
    }
}

/// What the division and the clamp of each cell of some rows give: the imputed
/// deviations, the quotients, the remainders and the clamped values.
pub struct Cells {
    pub dev: IntTensor,
    pub quotient: IntTensor,
    pub rem: IntTensor,
    pub value: IntTensor,
}

/// The cells of the rows `raw` under the statistics, the values clamped to
/// `input_bits` signed bits.
pub fn cells(stats: &Stats, raw: &RawRows, input_bits: u32) -> Result<Cells> {
    let shape = raw.values.shape.clone();
    let per_row = stats.impute.len();
    let bound = 1i128 << (input_bits - 1);
    let mut out = Cells {
        dev: IntTensor::new(shape.clone(), vec![0; raw.values.len()]),
        quotient: IntTensor::new(shape.clone(), vec![0; raw.values.len()]),
        rem: IntTensor::new(shape.clone(), vec![0; raw.values.len()]),
        value: IntTensor::new(shape, vec![0; raw.values.len()]),
    };
    for x in 0..raw.values.len() {
        let k = x % per_row;
        let finite = raw.codes.data[x] == 0;
        let imputed = if finite {
            raw.values.data[x]
        } else {
            stats.impute.data[k]
        };
        let d = i128::from(imputed) - i128::from(stats.mean.data[k]);
        let den = 2 * i128::from(stats.divisor.data[k]);
        let num = (d << (13 + DIV_SHIFT)) + i128::from(stats.divisor.data[k]);
        let q = num.div_euclid(den);
        let fit = |v: i128, what: &str| {
            i64::try_from(v).map_err(|_| TabpfnError::Witness(format!("{what} of cell {x}")))
        };
        out.dev.data[x] = fit(d, "the deviation")?;
        out.quotient.data[x] = fit(q, "the quotient")?;
        out.rem.data[x] = fit(num - q * den, "the remainder")?;
        out.value.data[x] = fit(q.clamp(-bound, bound - 1), "the value")?;
    }
    Ok(out)
}

/// `(rows, G, 4)`: the model inputs of the rows, two values and two indicators per
/// group, as the model reads them.
pub fn features(stats: &Stats, raw: &RawRows, input_bits: u32, frac: u32) -> Result<IntTensor> {
    let c = cells(stats, raw, input_bits)?;
    let cells = raw.values.len() / SLOTS;
    let mut data = Vec::with_capacity(4 * cells);
    for k in 0..cells {
        data.extend_from_slice(&c.value.data[k * SLOTS..(k + 1) * SLOTS]);
        data.extend(
            raw.codes.data[k * SLOTS..(k + 1) * SLOTS]
                .iter()
                .map(|v| v << frac),
        );
    }
    let mut shape = raw.values.shape.clone();
    *shape.last_mut().unwrap() = 2 * SLOTS;
    Ok(IntTensor::new(shape, data))
}

/// The model inputs and statistics a run exported must be those its raw rows give:
/// the statistics refitted, the features and targets of every row derived. Returns
/// the statistics.
pub fn check_run(params: &Params, run: &Run) -> Result<Stats> {
    let schema = Schema::of_run(params, run)?;
    let p = prep_of(run)?;
    let stats = Stats::fit(&RawRows::train(run)?, &p.labels, &schema)?;
    if stats != Stats::of_run(run)? {
        return Err(TabpfnError::Witness(
            "the statistics differ from the export".into(),
        ));
    }
    let (bits, frac) = input_format(params)?;
    if features(&stats, &RawRows::train(run)?, bits, frac)? != run.train_features {
        return Err(TabpfnError::Witness(
            "the model features differ from the export".into(),
        ));
    }
    let train_targets: Vec<i64> = p.labels.data.iter().flat_map(|&y| [y << frac, 0]).collect();
    if run.train_targets.data != train_targets {
        return Err(TabpfnError::Witness(
            "the model targets differ from the export".into(),
        ));
    }
    check_queries(params, run, &stats)?;
    Ok(stats)
}

/// The model inputs of a run's test rows must be those its raw test rows give under
/// the statistics: the features derived, and the targets `(T, NaN)` of the statistics'
/// target `T`. A query of TACO (T2) is checked by this alone, against the statistics
/// of `com_Sq`, whose target is not the one its training rows fit.
pub fn check_queries(params: &Params, run: &Run, stats: &Stats) -> Result<()> {
    let p = prep_of(run)?;
    let (bits, frac) = input_format(params)?;
    let test = RawRows {
        values: p.test_values.clone(),
        codes: p.test_codes.clone(),
    };
    if features(stats, &test, bits, frac)? != run.test_features {
        return Err(TabpfnError::Witness(
            "the model features differ from the export".into(),
        ));
    }
    let test_targets: Vec<i64> = (0..run.dims.M)
        .flat_map(|_| [stats.test_target << frac, NAN_CODE << frac])
        .collect();
    if run.test_targets.data != test_targets {
        return Err(TabpfnError::Witness(
            "the model targets differ from the export".into(),
        ));
    }
    Ok(())
}

/// The clamp of the features' input site and the fractional bits of the grid.
pub fn input_format(params: &Params) -> Result<(u32, u32)> {
    let bits = *params
        .clamp_bits
        .get("input.features:input")
        .ok_or_else(|| TabpfnError::Statement("no clamp width for input.features:input".into()))?;
    Ok((bits, params.formats.stream_frac_bits))
}

// -------------------------------------------------------------------------------------
// commitments
// -------------------------------------------------------------------------------------

/// The layouts of `com_R`: the raw training rows and their labels.
fn com_r_layouts(dims: QueryDims) -> Result<BTreeMap<String, Layout>> {
    let rows = Layout::new(&[("row", dims.n), ("group", dims.g), ("slot", SLOTS)])?;
    Ok([
        ("raw.values".to_string(), rows.clone()),
        ("raw.codes".to_string(), rows),
        ("raw.labels".to_string(), Layout::new(&[("row", dims.n)])?),
    ]
    .into())
}

/// The layout of `com_S`.
pub(super) fn com_s_layouts(dims: QueryDims) -> Result<BTreeMap<String, Layout>> {
    Ok([(
        "stats".to_string(),
        Layout::new(&[("stat", STATS), ("group", dims.g), ("slot", SLOTS)])?,
    )]
    .into())
}

fn label(what: &str, schema: &Schema, dims: QueryDims) -> String {
    let hex: String = schema.bytes().iter().map(|b| format!("{b:02x}")).collect();
    format!("{what} N={} G={} schema={hex}", dims.n, dims.g)
}

fn check_dims(schema: &Schema, dims: QueryDims) -> Result<()> {
    if schema.groups() != dims.g {
        return Err(TabpfnError::Statement(format!(
            "a schema of {} features for {} groups",
            schema.features(),
            dims.g
        )));
    }
    Ok(())
}

/// The digest of a commitment of `com_R` or `com_S` from its commitment, the sizes
/// and the schema, which it binds.
fn digest<C: serde::Serialize + Clone>(
    what: &str,
    layouts: BTreeMap<String, Layout>,
    schema: &Schema,
    dims: QueryDims,
    commitment: &C,
) -> Result<[u8; 32]> {
    check_dims(schema, dims)?;
    digest_of(
        &label(what, schema, dims),
        &[Committed {
            commitment: commitment.clone(),
            members: members(&layouts),
        }],
    )
}

pub fn com_r_digest<C: serde::Serialize + Clone>(
    schema: &Schema,
    dims: QueryDims,
    commitment: &C,
) -> Result<[u8; 32]> {
    digest("com_R", com_r_layouts(dims)?, schema, dims, commitment)
}

pub fn com_s_digest<C: serde::Serialize + Clone>(
    schema: &Schema,
    dims: QueryDims,
    commitment: &C,
) -> Result<[u8; 32]> {
    digest("com_S", com_s_layouts(dims)?, schema, dims, commitment)
}

/// `com_S` as a verifier holds it.
pub fn com_s_committed<C: Clone>(dims: QueryDims, commitment: &C) -> Result<Committed<C>> {
    Ok(Committed {
        commitment: commitment.clone(),
        members: members(&com_s_layouts(dims)?),
    })
}

fn train_dims(run: &Run) -> QueryDims {
    QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    }
}

fn commit_with<P: Pcs<F, EF>>(
    pcs: &P,
    what: &str,
    schema: &Schema,
    dims: QueryDims,
    tensors: &BTreeMap<String, Tensor<F>>,
) -> Result<Commitments<P>> {
    check_dims(schema, dims)?;
    Commitments::of(pcs, &label(what, schema, dims), tensors)
}

/// The raw training rows and labels of a run, by name: for a member of an ensemble,
/// those of its training set, under `com_R`.
pub fn raw_tensors(run: &Run) -> Result<BTreeMap<String, Tensor<F>>> {
    let p = prep_of(run)?;
    let axes = ["row", "group", "slot"];
    let (mut values, mut codes, mut labels) = (
        p.train_values.clone(),
        p.train_codes.clone(),
        p.labels.clone(),
    );
    if !p.meta.order.is_empty() {
        let (n, g, w) = (values.shape[0], values.shape[1], values.shape[2]);
        for (src, dst) in [(&p.train_values, &mut values), (&p.train_codes, &mut codes)] {
            for i in 0..n {
                for (j, &b) in p.meta.order.iter().enumerate() {
                    let (from, to) = ((i * g + j) * w, (i * g + b) * w);
                    dst.data[to..to + w].copy_from_slice(&src.data[from..from + w]);
                }
            }
        }
    }
    if !p.meta.relabel.is_empty() {
        for y in labels.data.iter_mut() {
            let c = p
                .meta
                .relabel
                .iter()
                .position(|&l| l as i64 == *y)
                .ok_or_else(|| {
                    TabpfnError::Statement(format!("the member label {y} relabels no class"))
                })?;
            *y = c as i64;
        }
    }
    Ok([
        (
            "raw.values".to_string(),
            Tensor::<F>::from_int(&axes, &values)?,
        ),
        (
            "raw.codes".to_string(),
            Tensor::<F>::from_int(&axes, &codes)?,
        ),
        (
            "raw.labels".to_string(),
            Tensor::<F>::from_int(&["row"], &labels)?,
        ),
    ]
    .into())
}

/// `com_R`: the raw training rows and their labels, which the data owner commits and
/// a verifier of the one-time phase trusts by its digest.
pub fn commit_raw<P: Pcs<F, EF>>(pcs: &P, params: &Params, run: &Run) -> Result<Commitments<P>> {
    let schema = Schema::of_run(params, run)?;
    commit_with(pcs, "com_R", &schema, train_dims(run), &raw_tensors(run)?)
}

/// `com_S`: the statistics, which the prover of the one-time phase commits.
pub fn commit_stats<P: Pcs<F, EF>>(
    pcs: &P,
    schema: &Schema,
    dims: QueryDims,
    stats: &Stats,
) -> Result<Commitments<P>> {
    commit_with(
        pcs,
        "com_S",
        schema,
        dims,
        &[("stats".to_string(), stats.tensor()?)].into(),
    )
}

// -------------------------------------------------------------------------------------
// the graphs
// -------------------------------------------------------------------------------------

/// The indicator codes halved, `[−1, 2]`, and the finite flag of each.
fn indicator_table() -> Result<Table<F>> {
    Ok(Table::new(
        "indicator",
        4,
        -1,
        &[("finite", &[0, 1, 0, 0])],
    )?)
}

/// Bits of the values below `bound`.
fn bits_below(bound: usize) -> u32 {
    usize::BITS - (bound.max(2) - 1).leading_zeros()
}

/// `num = 2 D' q + ρ` with `ρ` and `2D' − 1 − ρ` range-checked, for the quotient `q`
/// and the divisor `D'` repeated over the axes `rep` of `num`'s layout.
fn division(b: &mut Builder, name: &str, num: Id, q: Id, divisor: Id, rep: &[&str]) -> Result<()> {
    let layout = b.layout_of(num).clone();
    let all: Vec<String> = layout.axes().iter().map(|a| a.name.clone()).collect();
    let qd = b.hadamard(&format!("{name}.qd"), q, divisor, "activation")?;
    let rem = b.advice(&format!("{name}.rem"), &layout)?;
    b.zero_check(name, &[(num, F::ONE), (qd, -F::TWO), (rem, F::NEG_ONE)])?;
    b.range_check(rem, REM_BITS, false)?;
    let gap = b.linear(
        &format!("{name}.gap"),
        &layout,
        vec![term_masked(divisor, F::TWO, rep), term(rem, F::NEG_ONE)],
        vec![(F::NEG_ONE, all)],
        "activation",
    )?;
    b.range_check(gap, REM_BITS, false)?;
    Ok(())
}

/// A remainder `ρ` of a division by `den`, a tensor or a constant `scale ·
/// mask`: `ρ` and `den − 1 − ρ` range-checked to `bits`.
fn remainder(
    b: &mut Builder,
    name: &str,
    rem: Id,
    den: Option<(Id, F)>,
    constant: F,
    bits: u32,
) -> Result<()> {
    let layout = b.layout_of(rem).clone();
    let all: Vec<String> = layout.axes().iter().map(|a| a.name.clone()).collect();
    b.range_check(rem, bits, false)?;
    let mut terms = vec![term(rem, F::NEG_ONE)];
    if let Some((d, k)) = den {
        terms.push(term(d, k));
    }
    let gap = b.linear(
        &format!("{name}.gap"),
        &layout,
        terms,
        vec![(constant - F::ONE, all)],
        "activation",
    )?;
    b.range_check(gap, bits, false)?;
    Ok(())
}

/// The model inputs of a query from its public raw row and `com_S`: the features
/// `(column, feature)` on the `G` feature columns and the targets `(column, target)`
/// on the target column, which the embedding of M5 reads.
pub(super) fn query_inputs(b: &mut Builder, params: &Params, dims: QueryDims) -> Result<(Id, Id)> {
    let (g, c) = (dims.g, dims.columns());
    let n_target = n_target(params)?;
    let (input_bits, frac) = input_format(params)?;
    if n_target != SLOTS || params.arch.features_per_group != SLOTS {
        return Err(TabpfnError::Statement(
            "two targets and two features per group".into(),
        ));
    }
    let cells = Layout::new(&[("group", g), ("slot", SLOTS)])?;
    let all: Vec<String> = vec!["group".into(), "slot".into()];
    b.scope("proof: input", "input");
    let raw = b.input("in.raw", &cells)?;
    let missing = b.input("in.missing", &cells)?;
    let indicators = b.input(
        "in.features",
        &Layout::new(&[("column", c), ("feature", 2 * SLOTS)])?,
    )?;
    let targets = b.input(
        "in.targets",
        &Layout::new(&[("column", c), ("target", SLOTS)])?,
    )?;
    let stats = b.input("stats", &com_s_layouts(dims)?["stats"])?;
    b.scope("preprocessing", "prep");
    let m = b.select("prep.impute", stats, &[("stat", IMPUTE)], "relabel")?;
    let mu = b.select("prep.mean", stats, &[("stat", MEAN)], "relabel")?;
    let dv = b.select("prep.divisor", stats, &[("stat", DIVISOR)], "relabel")?;
    let t = b.select(
        "prep.target",
        stats,
        &[("stat", TARGET), ("group", 0)],
        "relabel",
    )?;
    let imputed = b.hadamard("prep.imputed", missing, m, "activation")?;
    let dev = b.combine(
        "prep.dev",
        &[(raw, F::ONE), (imputed, F::ONE), (mu, F::NEG_ONE)],
        "activation",
    )?;
    let num = b.combine(
        "prep.num",
        &[(dev, pow2(13 + DIV_SHIFT)), (dv, F::ONE)],
        "activation",
    )?;
    let q = b.advice("prep.q", &cells)?;
    division(b, "prep.div", num, q, dv, &[])?;
    // The clamp: `q = x + over − under`, each part nonnegative, `over` zero unless
    // `x` is the top of the range and `under` zero unless it is the bottom.
    let x = b.advice("prep.x", &cells)?;
    let over = b.advice("prep.over", &cells)?;
    let under = b.advice("prep.under", &cells)?;
    b.zero_check(
        "prep.clamp",
        &[
            (q, F::ONE),
            (x, F::NEG_ONE),
            (over, F::NEG_ONE),
            (under, F::ONE),
        ],
    )?;
    b.range_check(x, input_bits, true)?;
    b.range_check(over, EXCESS_BITS, false)?;
    b.range_check(under, EXCESS_BITS, false)?;
    let top = pow2(input_bits - 1);
    let to_top = b.linear(
        "prep.to_top",
        &cells,
        vec![term(x, F::NEG_ONE)],
        vec![(top - F::ONE, all.clone())],
        "activation",
    )?;
    let to_bottom = b.linear(
        "prep.to_bottom",
        &cells,
        vec![term(x, F::ONE)],
        vec![(top, all)],
        "activation",
    )?;
    let po = b.hadamard("prep.over.top", over, to_top, "activation")?;
    b.zero_check("prep.over", &[(po, F::ONE)])?;
    let pu = b.hadamard("prep.under.bottom", under, to_bottom, "activation")?;
    b.zero_check("prep.under", &[(pu, F::ONE)])?;
    // The values of group `k` at the slots of feature kind 0 of column `k`, and the
    // public indicators at kind 1.
    let placed = Layout::new(&[("column", c), ("kind", 2), ("slot", SLOTS)])?;
    let mut terms = Vec::with_capacity(g);
    for k in 0..g {
        let s = b.select(&format!("prep.x.g{k}"), x, &[("group", k)], "relabel")?;
        terms.push(term_at(s, F::ONE, &[("column", k), ("kind", 0)]));
    }
    let values = b.linear("prep.values", &placed, terms, vec![], "activation")?;
    let feature = Layout::new(&[("column", c), ("feature", 2 * SLOTS)])?;
    let values = b.reshape("prep.values.f", values, &feature, "relabel")?;
    let features = b.combine(
        "prep.features",
        &[(values, F::ONE), (indicators, F::ONE)],
        "activation",
    )?;
    let t = b.reshape(
        "prep.target.t",
        t,
        &Layout::new(&[("target", SLOTS)])?,
        "relabel",
    )?;
    let tgt = b.linear(
        "prep.targets",
        &Layout::new(&[("column", c), ("target", SLOTS)])?,
        vec![
            term_at(t, pow2(frac), &[("column", c - 1)]),
            term(targets, F::ONE),
        ],
        vec![],
        "activation",
    )?;
    Ok((features, tgt))
}

/// The public input tensors of a query's raw row: the values, the flags of the cells
/// which are not finite, the indicators at the features' columns and the target
/// column's indicator.
pub fn query_public(
    params: &Params,
    dims: QueryDims,
    raw: &RawRows,
) -> Result<BTreeMap<String, Tensor<F>>> {
    let (g, c) = (dims.g, dims.columns());
    let frac = params.formats.stream_frac_bits;
    let missing = IntTensor::new(
        raw.codes.shape.clone(),
        raw.codes.data.iter().map(|&k| i64::from(k != 0)).collect(),
    );
    let mut ind = vec![0i64; c * 2 * SLOTS];
    for k in 0..g {
        for s in 0..SLOTS {
            ind[k * 2 * SLOTS + SLOTS + s] = raw.codes.data[k * SLOTS + s] << frac;
        }
    }
    let mut tgt = vec![0i64; c * SLOTS];
    tgt[(c - 1) * SLOTS + 1] = NAN_CODE << frac;
    let cells = ["group", "slot"];
    Ok([
        (
            "in.raw".to_string(),
            Tensor::<F>::from_int(&cells, &raw.values)?,
        ),
        (
            "in.missing".to_string(),
            Tensor::<F>::from_int(&cells, &missing)?,
        ),
        (
            "in.features".to_string(),
            Tensor::<F>::from_int(
                &["column", "feature"],
                &IntTensor::new(vec![c, 2 * SLOTS], ind),
            )?,
        ),
        (
            "in.targets".to_string(),
            Tensor::<F>::from_int(&["column", "target"], &IntTensor::new(vec![c, SLOTS], tgt))?,
        ),
    ]
    .into())
}

/// The advice of a query's preprocessing: the quotient, the remainder and the clamp of
/// each cell, which must give the model features the run exported.
pub fn query_advice(
    params: &Params,
    stats: &Stats,
    raw: &RawRows,
    exported: &IntTensor,
) -> Result<Witness> {
    let (bits, frac) = input_format(params)?;
    let c = cells(stats, raw, bits)?;
    let mut shape = raw.values.shape.clone();
    shape.insert(0, 1);
    if features(
        stats,
        &RawRows {
            values: raw.values.clone().reshape(shape.clone()),
            codes: raw.codes.clone().reshape(shape),
        },
        bits,
        frac,
    )?
    .data
        != exported.data
    {
        return Err(TabpfnError::Witness(
            "the preprocessing of the raw row differs from the exported features".into(),
        ));
    }
    let axes = ["group", "slot"];
    let over = IntTensor::new(
        c.value.shape.clone(),
        c.quotient
            .data
            .iter()
            .zip(&c.value.data)
            .map(|(&q, &x)| (q - x).max(0))
            .collect(),
    );
    let under = IntTensor::new(
        c.value.shape.clone(),
        c.quotient
            .data
            .iter()
            .zip(&c.value.data)
            .map(|(&q, &x)| (x - q).max(0))
            .collect(),
    );
    let mut w = Witness::default();
    for (name, t) in [
        ("prep.q", &c.quotient),
        ("prep.div.rem", &c.rem),
        ("prep.x", &c.value),
        ("prep.over", &over),
        ("prep.under", &under),
    ] {
        w.insert(name, Tensor::<F>::from_int(&axes, t)?);
    }
    Ok(w)
}

/// The graph of the preprocessing proof of the one-time phase for `N` training rows
/// of `G` groups, `2 ≤ N ≤ MAX_ROWS`, and the `K` classes of the schema.
pub fn prep_graph(
    params: &Params,
    dims: QueryDims,
    schema: &Schema,
    settings: &Settings,
) -> Result<Graph> {
    let (n, g, k) = (dims.n, dims.g, schema.classes);
    let (input_bits, frac) = input_format(params)?;
    if n_target(params)? != SLOTS || params.arch.features_per_group != SLOTS {
        return Err(TabpfnError::Statement(format!(
            "a preprocessing of {dims:?}"
        )));
    }
    if !(2..=MAX_ROWS).contains(&n) {
        return Err(TabpfnError::Statement(format!(
            "{n} training rows, outside the 2 to {MAX_ROWS} the widths of the preprocessing hold for"
        )));
    }
    check_dims(schema, dims)?;
    schema.check(params)?;
    let nf = F::from_u64(n as u64);
    let mut b = Builder::new(settings.policy.clone(), settings.limb_bits);
    let rows = Layout::new(&[("row", n), ("group", g), ("slot", SLOTS)])?;
    let cells = Layout::new(&[("group", g), ("slot", SLOTS)])?;
    let all_cells: Vec<String> = vec!["group".into(), "slot".into()];
    b.scope("proof: input", "input");
    let raw_layouts = com_r_layouts(dims)?;
    let values = b.input("raw.values", &raw_layouts["raw.values"])?;
    let codes = b.input("raw.codes", &raw_layouts["raw.codes"])?;
    let labels = b.input("raw.labels", &raw_layouts["raw.labels"])?;
    let x_layouts = com_x_layouts(params, dims)?;
    let feats = b.input("in.features", &x_layouts["in.features"])?;
    let targs = b.input("in.targets", &x_layouts["in.targets"])?;
    let stats = b.input("stats", &com_s_layouts(dims)?["stats"])?;
    let real = b.input("in.real", &cells)?;
    let kappa = b.input("in.kappa", &cells)?;
    let class_codes = b.input("in.classes", &Layout::new(&[("class", k)])?)?;
    b.table(indicator_table()?)?;
    // A member of an ensemble reads the training set's rows in its order of the
    // groups, a public wiring of the rows under com_R.
    let (values, codes) = if schema.order.is_empty() {
        (values, codes)
    } else {
        b.scope("preprocessing", "prep.member");
        let mut permute = |name: &str, x: Id| -> Result<Id> {
            let terms = schema
                .order
                .iter()
                .enumerate()
                .map(|(j, &src)| {
                    let t = b.select(&format!("{name}.g{j}"), x, &[("group", src)], "relabel")?;
                    Ok(term_at(t, F::ONE, &[("group", j)]))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(b.linear(name, &rows, terms, vec![], "activation")?)
        };
        (
            permute("prep.member.values", values)?,
            permute("prep.member.codes", codes)?,
        )
    };

    b.scope("preprocessing", "prep.stats");
    // The padding slot is zero, whatever com_R holds there.
    let rv = b.hadamard("prep.raw", values, real, "activation")?;
    let rc = b.hadamard("prep.codes", codes, real, "activation")?;
    let phi = b.advice("prep.finite", &rows)?;
    b.lookup(
        "prep.finite",
        "indicator",
        &[(rc, F::TWO.inverse()), (phi, F::ONE)],
    )?;
    let fr = b.hadamard("prep.finite.raw", phi, rv, "activation")?;
    let count = b.sum("prep.count", phi, "row", "activation")?;
    let sum = b.sum("prep.sum", fr, "row", "activation")?;
    let m = b.select("prep.impute", stats, &[("stat", IMPUTE)], "relabel")?;
    let mu = b.select("prep.mean", stats, &[("stat", MEAN)], "relabel")?;
    let dv = b.select("prep.divisor", stats, &[("stat", DIVISOR)], "relabel")?;
    let t3 = b.select("prep.target", stats, &[("stat", TARGET)], "relabel")?;
    // The statistics are of the widths the relations below assume.
    b.range_check(m, RAW_BITS + 1, true)?;
    b.range_check(mu, RAW_BITS + 1, true)?;
    // `2 Σ φ r + n = 2 n m + ρ`, `ρ ∈ [0, 2n)`, `n` the finite cells.
    let mn = b.hadamard("prep.impute.n", m, count, "activation")?;
    let rm = b.advice("prep.impute.rem", &cells)?;
    b.zero_check(
        "prep.impute",
        &[
            (sum, F::TWO),
            (count, F::ONE),
            (mn, -F::TWO),
            (rm, F::NEG_ONE),
        ],
    )?;
    let twice_n = bits_below(2 * n);
    remainder(
        &mut b,
        "prep.impute.rem",
        rm,
        Some((count, F::TWO)),
        F::ZERO,
        twice_n,
    )?;
    // The imputed cells and `2 Σ x' + N = 2 N μ + ρ`.
    let pm = b.hadamard("prep.imputed.finite", phi, m, "activation")?;
    let xi = b.linear(
        "prep.imputed",
        &rows,
        vec![
            term(fr, F::ONE),
            term_masked(m, F::ONE, &["row"]),
            term(pm, F::NEG_ONE),
        ],
        vec![],
        "activation",
    )?;
    let total = b.sum("prep.total", xi, "row", "activation")?;
    let rmu = b.advice("prep.mean.rem", &cells)?;
    let mask = b.mask(&cells)?;
    b.zero_check(
        "prep.mean",
        &[
            (total, F::TWO),
            (mask, nf),
            (mu, -(nf + nf)),
            (rmu, F::NEG_ONE),
        ],
    )?;
    remainder(&mut b, "prep.mean.rem", rmu, None, nf + nf, twice_n)?;
    // The deviations, their squares and the precondition `Q ≠ 0` at every feature.
    let dev = b.linear(
        "prep.dev",
        &rows,
        vec![term(xi, F::ONE), term_masked(mu, F::NEG_ONE, &["row"])],
        vec![],
        "activation",
    )?;
    b.range_check(dev, DEV_BITS, true)?;
    let d2 = b.hadamard("prep.dev.sq", dev, dev, "activation")?;
    let q = b.sum("prep.squares", d2, "row", "activation")?;
    b.range_check(q, SQUARES_BITS, false)?;
    let inv = b.advice("prep.squares.inv", &cells)?;
    let qi = b.hadamard("prep.squares.qi", q, inv, "activation")?;
    b.zero_check("prep.nonconstant", &[(qi, F::ONE), (real, F::NEG_ONE)])?;
    // `D = D' + real − 1` and `D² (N − 1) κ ≤ 4^h Q < (D + 1)² (N − 1) κ`.
    let d = b.linear(
        "prep.divisor.d",
        &cells,
        vec![term(dv, F::ONE), term(real, F::ONE)],
        vec![(F::NEG_ONE, all_cells.clone())],
        "activation",
    )?;
    b.range_check(d, divisor_bits(n), false)?;
    let dd = b.hadamard("prep.divisor.sq", d, d, "activation")?;
    let ddk = b.hadamard("prep.divisor.sqk", dd, kappa, "activation")?;
    let dk = b.hadamard("prep.divisor.k", d, kappa, "activation")?;
    let n1 = F::from_u64(n as u64 - 1);
    let four_h = pow2(2 * DIV_SHIFT);
    let lo = b.linear(
        "prep.divisor.lo",
        &cells,
        vec![term(q, four_h), term(ddk, -n1)],
        vec![],
        "activation",
    )?;
    b.range_check(lo, GAP_BITS, false)?;
    let hi = b.linear(
        "prep.divisor.hi",
        &cells,
        vec![
            term(ddk, n1),
            term(dk, n1 + n1),
            term(kappa, n1),
            term(q, -four_h),
        ],
        vec![(F::NEG_ONE, all_cells)],
        "activation",
    )?;
    b.range_check(hi, GAP_BITS, false)?;

    b.scope("preprocessing", "prep.cells");
    // Each cell's value, the slot of feature kind 0 of com_X, by its division; the
    // honest values of the training rows do not clip, so the clamp is a range check.
    let split = Layout::new(&[("row", n), ("group", g), ("kind", 2), ("slot", SLOTS)])?;
    let split = b.reshape("prep.inputs", feats, &split, "relabel")?;
    let v = b.select("prep.inputs.value", split, &[("kind", 0)], "relabel")?;
    let iv = b.select("prep.inputs.indicator", split, &[("kind", 1)], "relabel")?;
    let num = b.linear(
        "prep.num",
        &rows,
        vec![
            term(dev, pow2(13 + DIV_SHIFT)),
            term_masked(dv, F::ONE, &["row"]),
        ],
        vec![],
        "activation",
    )?;
    division(&mut b, "prep.div", num, v, dv, &["row"])?;
    b.range_check(v, input_bits, true)?;
    b.zero_check("prep.indicators", &[(iv, F::ONE), (rc, -pow2(frac))])?;

    b.scope("preprocessing", "prep.targets");
    let t0 = b.select("prep.inputs.label", targs, &[("target", 0)], "relabel")?;
    let t1 = b.select(
        "prep.inputs.label_indicator",
        targs,
        &[("target", 1)],
        "relabel",
    )?;
    // The labels are the class codes, every class present: the one-hot of each
    // label, a bit per class summing to one, whose index is the label, and the count
    // of each class shown nonzero.
    let classes = Layout::new(&[("row", n), ("class", k)])?;
    let onehot = b.advice("prep.class", &classes)?;
    let oo = b.hadamard("prep.class.sq", onehot, onehot, "activation")?;
    b.zero_check("prep.class.bit", &[(oo, F::ONE), (onehot, F::NEG_ONE)])?;
    let ones = b.sum("prep.class.ones", onehot, "class", "activation")?;
    let row_mask = b.mask(&Layout::new(&[("row", n)])?)?;
    b.zero_check("prep.class.one", &[(ones, F::ONE), (row_mask, F::NEG_ONE)])?;
    let coded = b.hadamard("prep.class.coded", onehot, class_codes, "activation")?;
    let code = b.sum("prep.class.code", coded, "class", "activation")?;
    b.zero_check("prep.class.label", &[(code, F::ONE), (labels, F::NEG_ONE)])?;
    // A member's labels are the indices of the one-hot of its labels, whose
    // relabelling back by `in.classes` is the training set's label above.
    let labels = if schema.relabel.is_empty() {
        labels
    } else {
        let member_codes = b.input("in.member_classes", &Layout::new(&[("class", k)])?)?;
        let coded = b.hadamard("prep.member.coded", onehot, member_codes, "activation")?;
        b.sum("prep.member.labels", coded, "class", "activation")?
    };
    b.zero_check("prep.labels", &[(t0, F::ONE), (labels, -pow2(frac))])?;
    b.zero_check("prep.labels.indicator", &[(t1, F::ONE)])?;
    let count = b.sum("prep.class.count", onehot, "row", "activation")?;
    let count_inv = b.advice("prep.class.inv", &Layout::new(&[("class", k)])?)?;
    let ci = b.hadamard("prep.class.ci", count, count_inv, "activation")?;
    let class_mask = b.mask(&Layout::new(&[("class", k)])?)?;
    b.zero_check(
        "prep.class.present",
        &[(ci, F::ONE), (class_mask, F::NEG_ONE)],
    )?;
    // `N T = Σ y + ρ`, `ρ ∈ [0, N)`, at the slot (0, 0), and the rest of its row zero.
    let tg = b.select("prep.target.g0", t3, &[("group", 0)], "relabel")?;
    b.range_check(tg, LABEL_BITS, false)?;
    let slots = Layout::new(&[("slot", SLOTS)])?;
    let ys = b.linear(
        "prep.labels.slot",
        &Layout::new(&[("row", n), ("slot", SLOTS)])?,
        vec![term_at(labels, F::ONE, &[("slot", 0)])],
        vec![],
        "activation",
    )?;
    let ysum = b.sum("prep.labels.sum", ys, "row", "activation")?;
    let rt = b.advice("prep.target.rem", &slots)?;
    b.zero_check(
        "prep.target",
        &[(tg, nf), (ysum, F::NEG_ONE), (rt, F::NEG_ONE)],
    )?;
    remainder(&mut b, "prep.target.rem", rt, None, nf, bits_below(n))?;
    let rest = b.linear(
        "prep.target.rest",
        &cells,
        vec![term(t3, F::ONE), term_at(tg, F::NEG_ONE, &[("group", 0)])],
        vec![],
        "activation",
    )?;
    b.zero_check("prep.target.zero", &[(rest, F::ONE)])?;
    Ok(b.finish(settings.grouping)?)
}

/// The public inputs of the preprocessing proof, which the verifier builds from the
/// schema: the slots of a feature and the squares of the group scales.
fn prep_public(schema: &Schema) -> Result<BTreeMap<String, Tensor<F>>> {
    let axes = ["group", "slot"];
    let k = schema.classes;
    let codes = |f: &dyn Fn(usize) -> usize| -> Result<Tensor<F>> {
        Ok(Tensor::<F>::from_int(
            &["class"],
            &IntTensor::new(vec![k], (0..k).map(|c| f(c) as i64).collect()),
        )?)
    };
    let mut out: BTreeMap<String, Tensor<F>> = BTreeMap::new();
    if schema.relabel.is_empty() {
        out.insert("in.classes".to_string(), codes(&|c| c)?);
    } else {
        // The training set's class of each member label, against which the one-hot of
        // the member's labels is checked, and the member's codes.
        let inverse = |c: usize| schema.relabel.iter().position(|&l| l == c).unwrap_or(0);
        out.insert("in.classes".to_string(), codes(&inverse)?);
        out.insert("in.member_classes".to_string(), codes(&|c| c)?);
    }
    out.extend([
        (
            "in.real".to_string(),
            Tensor::<F>::from_int(&axes, &schema.real())?,
        ),
        (
            "in.kappa".to_string(),
            Tensor::<F>::from_int(&axes, &schema.kappa())?,
        ),
    ]);
    Ok(out)
}

/// The advice of the preprocessing proof of a run: the finite flags, the remainders
/// of the divisions and the inverses of the sums of squares.
fn prep_witness(params: &Params, run: &Run, stats: &Stats) -> Result<Witness> {
    let schema = Schema::of_run(params, run)?;
    let p = prep_of(run)?;
    let raw = RawRows::train(run)?;
    let (bits, _) = input_format(params)?;
    let (n, g) = (run.dims.N, run.dims.G);
    let real = schema.real();
    let cells_of =
        |f: &dyn Fn(usize) -> i64| IntTensor::new(vec![g, SLOTS], (0..g * SLOTS).map(f).collect());
    let finite = IntTensor::new(
        raw.codes.shape.clone(),
        raw.codes
            .data
            .iter()
            .enumerate()
            .map(|(x, &k)| i64::from(k == 0 || real.data[x % (g * SLOTS)] == 0))
            .collect(),
    );
    let count = |k: usize| (0..n).map(|i| finite.data[i * g * SLOTS + k]).sum::<i64>();
    let sum = |k: usize| -> i64 {
        (0..n)
            .map(|i| {
                finite.data[i * g * SLOTS + k] * raw.values.data[i * g * SLOTS + k] * real.data[k]
            })
            .sum()
    };
    let impute_rem = cells_of(&|k| 2 * sum(k) + count(k) - 2 * count(k) * stats.impute.data[k]);
    let c = cells(stats, &raw, bits)?;
    let total = |k: usize| {
        (0..n).map(|i| c.dev.data[i * g * SLOTS + k]).sum::<i64>() + n as i64 * stats.mean.data[k]
    };
    let mean_rem = cells_of(&|k| 2 * total(k) + n as i64 - 2 * n as i64 * stats.mean.data[k]);
    let total_y: i64 = p.labels.data.iter().sum();
    let target_rem = IntTensor::new(vec![SLOTS], vec![n as i64 * stats.test_target - total_y, 0]);
    let axes = ["group", "slot"];
    let mut w = Witness::default();
    w.insert(
        "prep.finite",
        Tensor::<F>::from_int(&["row", "group", "slot"], &finite)?,
    );
    w.insert(
        "prep.impute.rem",
        Tensor::<F>::from_int(&axes, &impute_rem)?,
    );
    w.insert("prep.mean.rem", Tensor::<F>::from_int(&axes, &mean_rem)?);
    w.insert(
        "prep.div.rem",
        Tensor::<F>::from_int(&["row", "group", "slot"], &c.rem)?,
    );
    w.insert(
        "prep.target.rem",
        Tensor::<F>::from_int(&["slot"], &target_rem)?,
    );
    let inv: Vec<F> = stats
        .squares
        .data
        .iter()
        .zip(&real.data)
        .map(|(&q, &r)| {
            if r == 1 {
                embed::<F>(q).inverse()
            } else {
                F::ZERO
            }
        })
        .collect();
    let lay = Layout::new(&[("group", g), ("slot", SLOTS)])?;
    let mut padded = vec![F::ZERO; lay.len()];
    for (k, v) in inv.into_iter().enumerate() {
        padded[lay.flat_index(&[k / SLOTS, k % SLOTS])] = v;
    }
    w.insert("prep.squares.inv", Tensor::new(lay, padded)?);
    // The one-hot of each label and the inverse of each class's count. A label which
    // is no class code has no one-hot, and a class without rows no inverse, which the
    // proof then rejects; `Stats::fit` refuses such labels before a proof.
    let k = schema.classes;
    let mut onehot = vec![0i64; n * k];
    let mut counts = vec![0u64; k];
    for (i, &y) in p.labels.data.iter().enumerate() {
        if let Some(y) = usize::try_from(y).ok().filter(|&y| y < k) {
            onehot[i * k + y] = 1;
            counts[y] += 1;
        }
    }
    w.insert(
        "prep.class",
        Tensor::<F>::from_int(&["row", "class"], &IntTensor::new(vec![n, k], onehot))?,
    );
    let lay = Layout::new(&[("class", k)])?;
    let mut inv = vec![F::ZERO; lay.len()];
    for (c, &m) in counts.iter().enumerate() {
        inv[c] = F::from_u64(m).try_inverse().unwrap_or(F::ZERO);
    }
    w.insert("prep.class.inv", Tensor::new(lay, inv)?);
    if c.quotient != c.value {
        return Err(TabpfnError::Witness("a training cell clips".into()));
    }
    Ok(w)
}

// -------------------------------------------------------------------------------------
// the preprocessing proof
// -------------------------------------------------------------------------------------

/// What the verifier of the preprocessing holds: `com_R` with the digest it trusts,
/// the sizes of the training set and its schema.
#[derive(Clone, Debug)]
pub struct TrustedRaw<C> {
    pub com_r: C,
    pub com_r_digest: [u8; 32],
    pub dims: QueryDims,
    pub schema: Schema,
}

impl<C: Clone> TrustedRaw<C> {
    pub fn of<P: Pcs<F, EF, Commitment = C>>(
        com_r: &Commitments<P>,
        dims: QueryDims,
        schema: Schema,
    ) -> Self {
        Self {
            com_r: com_r.commitment().clone(),
            com_r_digest: com_r.digest,
            dims,
            schema,
        }
    }
}

/// `com_S` as a verifier of queries trusts it, with the schema it binds.
#[derive(Clone, Debug)]
pub struct TrustedStats<C> {
    pub com_s: C,
    pub digest: [u8; 32],
    pub schema: Schema,
}

impl<C: Clone> TrustedStats<C> {
    pub fn of<P: Pcs<F, EF, Commitment = C>>(com_s: &Commitments<P>, schema: Schema) -> Self {
        Self {
            com_s: com_s.commitment().clone(),
            digest: com_s.digest,
            schema,
        }
    }
}

/// The proof of the preprocessing: the prover's commitments to the model inputs and
/// the statistics, and the proof of the graph.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PrepProof<C, O> {
    pub com_x: C,
    pub com_s: C,
    pub proof: gkr::Proof<C, O>,
}

pub type PrepProofOf<P> = PrepProof<<P as Pcs<F, EF>>::Commitment, <P as Pcs<F, EF>>::Opening>;

/// What the verifier of the preprocessing outputs: `com_X`, which the verifier of the
/// one-time phase then trusts, and `com_S`, which the verifier of queries trusts.
#[derive(Clone, Debug)]
pub struct Accepted<C> {
    pub com_x: C,
    pub com_x_digest: [u8; 32],
    pub stats: TrustedStats<C>,
}

impl<C: Clone> Accepted<C> {
    /// What a verifier of queries trusts once it has also accepted phase A against
    /// `com_X`: `com_W`, the `com_KV` whose digest the verifier of phase A returned,
    /// and this `com_S`. The pairing is the verifier's: `com_S` comes from this proof
    /// and `com_KV` from the proof of phase A of the same `com_X`.
    pub fn trusted_queries(
        &self,
        com_w: super::ComW<C>,
        com_kv: C,
        com_kv_digest: [u8; 32],
    ) -> (super::Trusted<C>, TrustedStats<C>) {
        (
            super::Trusted {
                com_w,
                com_kv,
                com_kv_digest,
            },
            self.stats.clone(),
        )
    }
}

fn statement_digest(com_r: &[u8; 32], com_x: &[u8; 32], com_s: &[u8; 32]) -> [u8; 32] {
    let mut bytes = b"zktfm preprocessing".to_vec();
    for d in [com_r, com_x, com_s] {
        bytes.extend_from_slice(d);
    }
    ByteHash.hash_iter_slices([&bytes[..]])
}

fn transcript<P: Pcs<F, EF>>(pcs: &P, statement: &[u8; 32]) -> ProofTranscript {
    let mut t = pcs.transcript(b"zktfm-prep");
    Transcript::<F, EF>::observe_label(&mut t, statement);
    t
}

/// What proving the preprocessing took, apart from the proof.
#[derive(Clone, Debug)]
pub struct PrepReport {
    pub graph: Duration,
    /// The statistics fitted and checked against the export, and the advice.
    pub advice: Duration,
    /// The limbs and the multiplicities.
    pub complete: Duration,
    pub commit: Duration,
    pub prove: Duration,
    pub sheet: CostSheet,
    pub committed_entries: usize,
    pub nodes: usize,
}

/// The prover's commitments of the preprocessing: `com_X` and `com_S`.
pub struct PrepCommitments<P: Pcs<F, EF>> {
    pub com_x: Commitments<P>,
    pub com_s: Commitments<P>,
    pub stats: Stats,
}

impl<P: Pcs<F, EF>> PrepCommitments<P> {
    /// The statistics fitted and committed, and the model inputs committed.
    pub fn new(pcs: &P, params: &Params, run: &Run) -> Result<Self> {
        let schema = Schema::of_run(params, run)?;
        let stats = Stats::fit(&RawRows::train(run)?, &prep_of(run)?.labels, &schema)?;
        Self::with_stats(pcs, params, run, stats)
    }

    /// The statistics given committed, and the model inputs committed.
    pub fn with_stats(pcs: &P, params: &Params, run: &Run, stats: Stats) -> Result<Self> {
        let schema = Schema::of_run(params, run)?;
        Ok(Self {
            com_x: super::offline::commit_inputs(pcs, run)?,
            com_s: commit_stats(pcs, &schema, train_dims(run), &stats)?,
            stats,
        })
    }
}

/// The proof of a complete witness of the preprocessing graph.
pub fn prove_witness<P: Pcs<F, EF>>(
    pcs: &P,
    com_r: &Commitments<P>,
    com: &PrepCommitments<P>,
    graph: &Graph,
    witness: &Witness,
) -> Result<(PrepProofOf<P>, CostSheet)> {
    let statement = statement_digest(&com_r.digest, &com.com_x.digest, &com.com_s.digest);
    let mut t = transcript(pcs, &statement);
    let known: Vec<&gkr::Known<P>> = com_r
        .known()
        .into_iter()
        .chain(com.com_x.known())
        .chain(com.com_s.known())
        .collect();
    let public: Vec<&str> = ["in.real", "in.kappa", "in.classes", "in.member_classes"]
        .into_iter()
        .filter(|n| graph.id(n).is_some())
        .collect();
    let (proof, sheet) = gkr::prove_with(graph, pcs, witness, &known, &public, &mut t)?;
    Ok((
        PrepProof {
            com_x: com.com_x.commitment().clone(),
            com_s: com.com_s.commitment().clone(),
            proof,
        },
        sheet,
    ))
}

/// The witness of the preprocessing graph of a run before its limbs and
/// multiplicities, for its statistics `stats`: the advice, the inputs of the three
/// commitments, and the public inputs.
pub fn given_witness(graph: &Graph, params: &Params, run: &Run, stats: &Stats) -> Result<Witness> {
    let schema = Schema::of_run(params, run)?;
    let mut given = prep_witness(params, run, stats)?;
    let mut setup = raw_tensors(run)?;
    setup.extend(super::chunk_advice::input_tensors(run)?);
    setup.insert("stats".to_string(), stats.tensor()?);
    setup.extend(prep_public(&schema)?);
    super::advice::fill_committed(graph, &mut given, setup)?;
    Ok(given)
}

/// The proof that the model inputs under `com_X` and the statistics under `com_S`
/// are those of the raw rows under `com_R`.
pub fn prove<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_r: &Commitments<P>,
    run: &Run,
    settings: &Settings,
) -> Result<(PrepProofOf<P>, PrepCommitments<P>, PrepReport)> {
    let start = Instant::now();
    let dims = train_dims(run);
    let graph = prep_graph(params, dims, &Schema::of_run(params, run)?, settings)?;
    let graph_time = start.elapsed();
    let start = Instant::now();
    let stats = check_run(params, run)?;
    let advice = start.elapsed();
    let start = Instant::now();
    let com = PrepCommitments::with_stats(pcs, params, run, stats)?;
    let commit = start.elapsed();
    let start = Instant::now();
    let given = given_witness(&graph, params, run, &com.stats)?;
    let advice = advice + start.elapsed();
    let start = Instant::now();
    let mut sheet = CostSheet::default();
    let witness = gkr::complete(&graph, &given, &mut sheet)?;
    let complete_time = start.elapsed();
    let start = Instant::now();
    let (proof, prover_sheet) = prove_witness(pcs, com_r, &com, &graph, &witness)?;
    let prove_time = start.elapsed();
    sheet.merge(&prover_sheet);
    let committed_entries = graph
        .nodes
        .iter()
        .filter(|n| n.kind.is_advice())
        .map(|n| n.layout.len())
        .sum();
    Ok((
        proof,
        com,
        PrepReport {
            graph: graph_time,
            advice,
            complete: complete_time,
            commit,
            prove: prove_time,
            sheet,
            committed_entries,
            nodes: graph.nodes.len(),
        },
    ))
}

/// Accept the proof of the preprocessing against the trusted `com_R`, and return what
/// the verifiers of the one-time phase and of the queries trust from then on.
pub fn verify<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    trusted: &TrustedRaw<P::Commitment>,
    settings: &Settings,
    proof: &PrepProofOf<P>,
) -> Result<Accepted<P::Commitment>> {
    verify_as(pcs, params, trusted, &trusted.schema, settings, proof)
}

/// Accept the preprocessing proof of a member of an ensemble of the trusted training
/// set (M10a): the member's model inputs and statistics are those of the trusted raw
/// rows under `com_R`, its groups in the order `order` and its classes relabelled by
/// `relabel`. Returns `com_X` and `com_S` of the member, whose digest binds both.
pub fn verify_member<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    trusted: &TrustedRaw<P::Commitment>,
    (order, relabel): (&[usize], &[usize]),
    settings: &Settings,
    proof: &PrepProofOf<P>,
) -> Result<Accepted<P::Commitment>> {
    let schema = trusted.schema.member(order, relabel)?;
    verify_as(pcs, params, trusted, &schema, settings, proof)
}

fn verify_as<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    trusted: &TrustedRaw<P::Commitment>,
    schema: &Schema,
    settings: &Settings,
    proof: &PrepProofOf<P>,
) -> Result<Accepted<P::Commitment>> {
    let dims = trusted.dims;
    if trusted.schema.is_member() || schema.base() != trusted.schema {
        return Err(TabpfnError::Statement(
            "a schema which is not of the trusted training set".into(),
        ));
    }
    if com_r_digest(&trusted.schema, dims, &trusted.com_r)? != trusted.com_r_digest {
        return Err(TabpfnError::Statement(
            "com_R, the sizes and the schema are not the trusted ones".into(),
        ));
    }
    let com_x_digest = super::offline::com_x_digest(params, dims, &proof.com_x)?;
    let com_s_digest = com_s_digest(schema, dims, &proof.com_s)?;
    let graph = prep_graph(params, dims, schema, settings)?;
    let groups = vec![
        Committed {
            commitment: trusted.com_r.clone(),
            members: members(&com_r_layouts(dims)?),
        },
        super::offline::com_x_committed(params, dims, &proof.com_x)?,
        com_s_committed(dims, &proof.com_s)?,
    ];
    let mut values = BTreeMap::new();
    for (name, t) in prep_public(schema)? {
        let n = graph.node(&name)?;
        values.insert(name, Tensor::new(n.layout.clone(), t.evals().to_vec())?);
    }
    let public = Public {
        groups,
        values,
        outputs: BTreeMap::new(),
    };
    let mut t = transcript(
        pcs,
        &statement_digest(&trusted.com_r_digest, &com_x_digest, &com_s_digest),
    );
    gkr::verify(&graph, pcs, &public, &proof.proof, &mut t)?;
    Ok(Accepted {
        com_x: proof.com_x.clone(),
        com_x_digest,
        stats: TrustedStats {
            com_s: proof.com_s.clone(),
            digest: com_s_digest,
            schema: schema.clone(),
        },
    })
}

/// The proof of a preprocessing proof's graph under a commitment scheme.
pub fn proof_size<P: Pcs<F, EF>>(pcs: &P, proof: &PrepProofOf<P>) -> gkr::ProofSize {
    let mut s = proof.proof.size(pcs);
    s.commitments += pcs.commitment_bytes(&proof.com_x) + pcs.commitment_bytes(&proof.com_s);
    s
}
