//! The per-node cost attribution of the graph prover (plan, Section 3.9): every
//! operation adds its counts and its wall-clock time to the row of its cost
//! category, its site and its node type.
//!
//! The columns `mults_wa` to `range_limbs` are those of `qtab.cost.summarize`, with
//! its meanings, so that the rows of a category summed over their sites and node
//! types compare with the row of that category in `results/p2_cost.csv`:
//!
//! - `mults_wa`, `mults_aa`: the multiplications of a matrix product,
//!   `instances · a · n · b` on the real sizes, weight by activation when an operand
//!   is a parameter;
//! - `matmul_sumcheck`: `instances · min(a · n · b, a · n + n · b + a · b)`;
//! - `mults_elementwise`: the real positions of an element-wise product of two
//!   witness tensors and the real leaves of a vanishing product; a product by a public
//!   mask is not counted;
//! - `lookups`: the real lookups into the exponential, GELU and powers-of-two tables;
//! - `range_checks`, `range_limbs`: the real values range-checked, and their real
//!   lookups, one per limb; a remainder looked up in `[0, E)` is a range check of one
//!   limb, as `qtab.cost` counts the remainders of the LayerNorm divisions.
//!
//! The other columns are this prover's and have no counterpart in `qtab.cost`:
//! `sumcheck_terms`, the hypercube points of every sumcheck's first table, a tree
//! counted layer by layer; `restricted_entries`, the entries the restrictions of the
//! matrix products read; `committed_entries`, the padded entries committed, which is
//! not the `committed` of `qtab.cost.summarize`; and `seconds`, wall-clock time.
//! Rows of three categories which `qtab.cost` does not have hold the work of the
//! proof itself: `proof: input` (the claims on the model input), `proof: tables`
//! (the table side of the lookups and the multiplicities) and `proof: witness` (the
//! evaluation of the derived tensors and the advice which the prover derives).

use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cost {
    pub mults_wa: u64,
    pub mults_aa: u64,
    pub matmul_sumcheck: u64,
    pub mults_elementwise: u64,
    pub lookups: u64,
    pub range_checks: u64,
    pub range_limbs: u64,
    pub sumcheck_terms: u64,
    pub restricted_entries: u64,
    pub committed_entries: u64,
    pub seconds: f64,
}

impl Cost {
    fn add(&mut self, other: &Cost) {
        self.mults_wa += other.mults_wa;
        self.mults_aa += other.mults_aa;
        self.matmul_sumcheck += other.matmul_sumcheck;
        self.mults_elementwise += other.mults_elementwise;
        self.lookups += other.lookups;
        self.range_checks += other.range_checks;
        self.range_limbs += other.range_limbs;
        self.sumcheck_terms += other.sumcheck_terms;
        self.restricted_entries += other.restricted_entries;
        self.committed_entries += other.committed_entries;
        self.seconds += other.seconds;
    }

    pub fn time(seconds: f64) -> Self {
        Self {
            seconds,
            ..Self::default()
        }
    }
}

/// Rows keyed by `(category, name, kind)`: the cost category of `qtab.cost`, the
/// site, and the node type (`matmul`, `hadamard`, `linear`, `sum`, `zerocheck`,
/// `product`, `lookup`, `range`, `table`, `batch`, `commit`, `open`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CostSheet {
    rows: BTreeMap<(String, String, String), Cost>,
}

pub const CSV_HEADER: &str = "category,name,kind,mults_wa,mults_aa,matmul_sumcheck,mults_elementwise,lookups,range_checks,range_limbs,sumcheck_terms,restricted_entries,committed_entries,seconds";

impl CostSheet {
    pub fn add(&mut self, category: &str, name: &str, kind: &str, cost: &Cost) {
        self.rows
            .entry((category.to_string(), name.to_string(), kind.to_string()))
            .or_default()
            .add(cost);
    }

    pub fn merge(&mut self, other: &CostSheet) {
        for ((c, n, k), cost) in &other.rows {
            self.add(c, n, k, cost);
        }
    }

    pub fn total(&self) -> Cost {
        let mut t = Cost::default();
        self.rows.values().for_each(|c| t.add(c));
        t
    }

    /// The rows summed per key projection, e.g. per node type or per category.
    pub fn by(&self, key: impl Fn(&(String, String, String)) -> String) -> BTreeMap<String, Cost> {
        let mut out: BTreeMap<String, Cost> = BTreeMap::new();
        for (k, c) in &self.rows {
            out.entry(key(k)).or_default().add(c);
        }
        out
    }

    pub fn by_kind(&self) -> BTreeMap<String, Cost> {
        self.by(|k| k.2.clone())
    }

    pub fn by_category(&self) -> BTreeMap<String, Cost> {
        self.by(|k| k.0.clone())
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(CSV_HEADER);
        out.push('\n');
        for ((c, n, k), x) in &self.rows {
            let _ = writeln!(
                out,
                "{c},{n},{k},{},{},{},{},{},{},{},{},{},{},{:.6}",
                x.mults_wa,
                x.mults_aa,
                x.matmul_sumcheck,
                x.mults_elementwise,
                x.lookups,
                x.range_checks,
                x.range_limbs,
                x.sumcheck_terms,
                x.restricted_entries,
                x.committed_entries,
                x.seconds
            );
        }
        out
    }
}
