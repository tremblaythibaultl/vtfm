//! The graph of a query (plan, Sections 2, 5 and 7, M5): phase B of one test row of
//! the v2 model against the cache of a training set, every operation of Section 5 as
//! amended at M3 and M4, on the patterns of `gkr::toy`.
//!
//! The tensors of a row are over its `C` columns, the `G` feature groups and the
//! target, with `lane` the `E = 192` lanes of the stream (padded to 256), `hidden`
//! the 768 of the MLP (padded to 1024), and `head` and `dim` the 6 heads of 32 lanes
//! a head split makes of `lane`. The embedding computes the features' tokens and the
//! target's token on all `C` columns, from public inputs which are zero off their
//! column, adds the target's bias at its column only, through a public one-hot, and
//! reads the column embeddings of `com_W` through a public selection of the first
//! `G` rows. The feature attention of a block is batched over the heads, the queries
//! and keys being transposed from `(column, head, dim)` to `(head, column, dim)`. The
//! item attention reads the block's head-0 keys and values, slices of the cache at
//! an index of `kv` and `block`, and is batched over the columns, the six query
//! heads being the free axis of the queries, so that the shared operand of the plan
//! needs no instance axis of its own. The last block keeps the target column only,
//! as a column axis of size 1, and the head reads that token. A head split, a
//! transpose, a slice and an axis of size 1 are relabelings of variables, which cost
//! nothing in the proof.
//!
//! As in the toy, the proven function has no clamp at the sites whose output no
//! range check bounds: the residual additions, the embedding's addition of the column
//! embeddings, the scores, and the linear layers which a GELU lookup follows, whose
//! quotient the lookup bounds to the table's 20 bits. It agrees with v2 wherever
//! those clamps do not clip, which they never do on the exported runs (`model.md`).

use p3_field::PrimeCharacteristicRing;

use super::arith::{Arith, Bias, Heads, Tokens};
use super::{Result, TabpfnError};
use crate::gkr::{CommitPolicy, Graph, Id};
use crate::logup::Grouping;
use crate::model::Params;
use crate::poly::F;
use crate::sumcheck::matmul::Operand;

/// What the graph of a query depends on besides the parameters' metadata: the sizes
/// of the training set and of the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryDims {
    /// Training rows, i.e. cached keys per column.
    pub n: usize,
    /// Feature groups; the row has `C = G + 1` columns.
    pub g: usize,
}

impl QueryDims {
    pub fn columns(&self) -> usize {
        self.g + 1
    }
}

pub struct QueryGraph<'a> {
    a: Arith<'a>,
    dims: QueryDims,
    /// Whether the row's model inputs are derived from its raw row (M9).
    raw: bool,
}

/// The tokens of a query: the columns, renamed or not.
const COLUMNS: Tokens<'static> = Tokens {
    inst: None,
    free: "column",
    out: "column",
};

impl<'a> QueryGraph<'a> {
    /// `(column, lane)` to `(column, head, dim)`, and on to `(head, column, dim)`.
    fn heads(&mut self, name: &str, x: Id, column: &str, transpose: bool) -> Result<Id> {
        let h = self.a.split_heads(name, x)?;
        if !transpose {
            return Ok(h);
        }
        Ok(self
            .a
            .b
            .transpose(&format!("{name}.t"), h, &["head", column, "dim"], "relabel")?)
    }

    /// The feature attention of block `i`, its residual and the first LayerNorm. In
    /// the last block the target column is the only query and the result has one
    /// column.
    fn feature_block(&mut self, i: usize, x: Id, last: bool) -> Result<Id> {
        let site = format!("block{i}.feature");
        let arch = self.a.params.arch.clone();
        let c = self.dims.columns();
        let x_q = if last {
            let t = self.a.b.select(
                &format!("{site}.target"),
                x,
                &[("column", c - 1)],
                "relabel",
            )?;
            let one = Arith::layout(&[("column", 1), ("lane", arch.E)])?;
            self.a
                .b
                .reshape(&format!("{site}.target.column"), t, &one, "relabel")?
        } else {
            x
        };
        let kcol = Tokens::on("column", "kcol");
        let q = self.a.linear(
            &format!("{site}.q"),
            x_q,
            COLUMNS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let k = self.a.linear(
            &format!("{site}.k"),
            x,
            kcol,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let v = self.a.linear(
            &format!("{site}.v"),
            x,
            kcol,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let qt = self.heads(&format!("{site}.q"), q, "column", true)?;
        let kt = self.heads(&format!("{site}.k"), k, "kcol", true)?;
        let vt = self.heads(&format!("{site}.v"), v, "kcol", true)?;
        let y = self.a.attention(
            &site,
            &site,
            (qt, kt, vt),
            Heads {
                inst: "head",
                rows: "column",
                keys: "kcol",
            },
        )?;
        let yt = self.a.b.transpose(
            &format!("{site}.y.t"),
            y,
            &["column", "head", "dim"],
            "relabel",
        )?;
        let ym = self.a.merge_heads(&format!("{site}.y.merged"), yt)?;
        let out = self.a.linear(
            &format!("{site}.out"),
            ym,
            COLUMNS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        self.a
            .b
            .scope("residual additions", &format!("{site}.residual"));
        let sum = self.a.b.combine(
            &format!("{site}.residual"),
            &[(x_q, F::ONE), (out, F::ONE)],
            "stream",
        )?;
        self.a
            .layernorm(&format!("block{i}.norm1"), sum, &format!("{site}.residual"))
    }

    /// The item attention of block `i` against the cache, the second residual and
    /// LayerNorm, the MLP and the third residual and LayerNorm.
    fn item_block(&mut self, i: usize, x: Id, cache: Id, last: bool) -> Result<Id> {
        let site = format!("block{i}");
        let item = format!("{site}.item.test");
        let arch = self.a.params.arch.clone();
        let (n, c) = (self.dims.n, self.dims.columns());
        let q = self.a.linear(
            &format!("{site}.item.q"),
            x,
            COLUMNS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let qh = self.heads(&format!("{site}.item.q"), q, "column", false)?;
        // The head-0 keys and values of the block, slices of the cache.
        let mut kv = Vec::with_capacity(2);
        for (j, part) in ["keys", "values"].iter().enumerate() {
            let name = format!("{site}.cache.{part}");
            let t = if last {
                let s = self.a.b.select(
                    &name,
                    cache,
                    &[("kv", j), ("block", i), ("column", c - 1)],
                    "relabel",
                )?;
                let one = Arith::layout(&[("column", 1), ("key", n), ("dim", arch.D)])?;
                self.a
                    .b
                    .reshape(&format!("{name}.column"), s, &one, "relabel")?
            } else {
                self.a
                    .b
                    .select(&name, cache, &[("kv", j), ("block", i)], "relabel")?
            };
            kv.push(t);
        }
        let y = self.a.attention(
            &item,
            &item,
            (qh, kv[0], kv[1]),
            Heads {
                inst: "column",
                rows: "head",
                keys: "key",
            },
        )?;
        let ym = self.a.merge_heads(&format!("{item}.y.merged"), y)?;
        let out = self.a.linear(
            &format!("{site}.item.out"),
            ym,
            COLUMNS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        self.a
            .b
            .scope("residual additions", &format!("{site}.item.residual"));
        let sum = self.a.b.combine(
            &format!("{site}.item.residual"),
            &[(x, F::ONE), (out, F::ONE)],
            "stream",
        )?;
        let x2 = self.a.layernorm(
            &format!("{site}.norm2"),
            sum,
            &format!("{site}.item.residual"),
        )?;
        self.a.mlp(&site, x2, COLUMNS)
    }

    /// The embedding of the row on its `C` columns.
    fn embed(&mut self) -> Result<Id> {
        let arch = self.a.params.arch.clone();
        let c = self.dims.columns();
        let fpg = 2 * arch.features_per_group;
        let n_target = self
            .a
            .params
            .layers
            .get("embed.target")
            .ok_or_else(|| TabpfnError::Statement("no layer embed.target".into()))?
            .weight
            .shape[1];
        let (features, targets) = if self.raw {
            super::prep::query_inputs(&mut self.a.b, self.a.params, self.dims)?
        } else {
            let b = &mut self.a.b;
            b.scope("proof: input", "input");
            let features = b.input(
                "in.features",
                &Arith::layout(&[("column", c), ("feature", fpg)])?,
            )?;
            let targets = b.input(
                "in.targets",
                &Arith::layout(&[("column", c), ("target", n_target)])?,
            )?;
            (features, targets)
        };
        let b = &mut self.a.b;
        b.scope("proof: input", "input");
        let onehot = b.input("in.target_row", &Arith::layout(&[("column", c)])?)?;
        let select = b.input(
            "in.columns",
            &Arith::layout(&[("column", c), ("group", arch.max_groups)])?,
        )?;
        let xf = self.a.linear(
            "embed.features",
            features,
            COLUMNS,
            "feature",
            "lane",
            Bias::None,
            true,
        )?;
        let xt = self.a.linear(
            "embed.target",
            targets,
            COLUMNS,
            "target",
            "lane",
            Bias::Row(onehot),
            true,
        )?;
        let b = &mut self.a.b;
        b.scope("linear layers", "embed.column");
        let columns = b.param(
            "embed.columns",
            &Arith::layout(&[("group", arch.max_groups), ("lane", arch.E)])?,
        )?;
        let lx = Arith::layout(&[("column", c), ("lane", arch.E)])?;
        let ce = b.matmul(
            "embed.column",
            (select, Operand::new("in.columns", None, "column", "group")),
            (
                columns,
                Operand::new("embed.columns", None, "lane", "group"),
            ),
            &lx,
            "activation",
        )?;
        b.scope("residual additions", "embed.column");
        let embed = b.combine(
            "embed",
            &[(xf, F::ONE), (xt, F::ONE), (ce, F::ONE)],
            "stream",
        )?;
        self.a.embed_checked(embed)
    }

    /// The graph of a query under a commit policy, in limbs of `limb_bits` bits.
    pub fn build(
        params: &'a Params,
        dims: QueryDims,
        policy: CommitPolicy,
        limb_bits: u32,
        grouping: Grouping,
    ) -> Result<Graph> {
        Self::build_from(params, dims, false, policy, limb_bits, grouping)
    }

    /// The graph of a query whose model inputs are derived from its public raw row and
    /// the statistics under `com_S`, or are public themselves.
    pub fn build_from(
        params: &'a Params,
        dims: QueryDims,
        raw: bool,
        policy: CommitPolicy,
        limb_bits: u32,
        grouping: Grouping,
    ) -> Result<Graph> {
        let arch = &params.arch;
        if dims.g == 0 || dims.g > arch.max_groups {
            return Err(TabpfnError::Statement(format!("dimensions {dims:?}")));
        }
        let mut q = Self {
            a: Arith::new(params, policy, limb_bits, (true, true))?,
            dims,
            raw,
        };
        let c = dims.columns();
        let mut x = q.embed()?;
        q.a.b.scope("proof: input", "cache");
        let cache = q.a.b.input(
            "cache",
            &Arith::layout(&[
                ("kv", 2),
                ("block", arch.L),
                ("column", c),
                ("key", dims.n),
                ("dim", arch.D),
            ])?,
        )?;
        for i in 0..arch.L {
            let last = i + 1 == arch.L;
            x = q.feature_block(i, x, last)?;
            x = q.item_block(i, x, cache, last)?;
        }
        let u =
            q.a.linear("head.in", x, COLUMNS, "lane", "hidden", Bias::Tokens, false)?;
        q.a.b.scope("GELU", "head");
        let lu = q.a.b.layout_of(u).clone();
        let g = q.a.b.advice("head.gelu", &lu)?;
        q.a.b
            .lookup("head.gelu", "gelu", &[(u, F::ONE), (g, F::ONE)])?;
        let logits = q.a.linear(
            "head.out",
            g,
            COLUMNS,
            "hidden",
            "logit",
            Bias::Tokens,
            true,
        )?;
        q.a.b.output(logits);
        Ok(q.a.b.finish(grouping)?)
    }
}
