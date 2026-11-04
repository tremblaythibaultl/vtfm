//! The graphs of phase A (plan, Sections 2, 3.6 and 7, M6): the training rows through
//! the twelve blocks of v2 to the cache, every operation of Section 5 as in a query,
//! cut into chunks which are proven apart.
//!
//! The tensors of the training rows are over `(row, column, lane)`, the `N` rows and
//! the `C = G + 1` columns of each. A linear layer takes the rows as the instance axis
//! of its product and the columns as its free axis, so that its weights are one
//! operand which every row shares. The embedding reads the committed inputs of
//! `com_X`, the features `(row, group, feature)` and the targets `(row, target)` as the
//! model has them, range-checks them to the clamps of the input sites, and places the
//! token of each group and the target's at their columns. The feature attention of a
//! block is one attention per head, batched over the rows, between the columns of a
//! row; the item attention is one attention per head, batched over the columns,
//! between the rows. The outputs of the heads are placed back at their heads, which a
//! linear edge does at no cost, and the output projection reads them merged. The
//! cache is a committed input, `com_KV`, whose slice at `(kv, block)` the head-0 keys
//! and values of the block must equal, a zero-check per slice; the last block keeps
//! the target column only, which the cache holds at the column `C − 1`, and the other
//! columns of that block must be zero.
//!
//! A chunk is the part of phase A one proof covers, and the cut set of the plan says
//! which: the whole phase, one block, or within a block the part up to the queries,
//! keys and values of the item attention, the item attention of one column, and the
//! rest of the block. A tensor which one chunk produces and another reads is a
//! boundary: an input of both, committed once outside the proofs, which the producer
//! shows equal to what it computes, by a zero-check, and the consumer reads. The
//! boundaries are the residual stream between blocks, and within a block the output of
//! its first LayerNorm, the queries, keys and values of each column, and the attention
//! output of each column, the latter four in the layout of the attention of one
//! column, `(head, row or key, dim)`, which batches it over the heads.

use std::collections::BTreeMap;

use p3_field::PrimeCharacteristicRing;
use serde::{Deserialize, Serialize};

use super::arith::{Arith, Bias, Heads, Tokens};
use super::query::QueryDims;
use super::{Result, TabpfnError};
use crate::gkr::graph::{term_at, term_masked};
use crate::gkr::{CommitPolicy, Graph, Id, Term};
use crate::logup::Grouping;
use crate::model::Params;
use crate::poly::{F, Layout};
use crate::sumcheck::matmul::Operand;

/// How phase A is cut into proofs (plan, Section 3.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cut {
    /// One proof, the empty cut set.
    None,
    /// One proof per block, the residual stream committed between blocks.
    Block,
    /// Within a block, the queries, keys and values of the item attention committed
    /// too, so that the attention of each column is a proof of its own.
    Column,
}

impl Cut {
    pub fn name(&self) -> &'static str {
        match self {
            Cut::None => "none",
            Cut::Block => "block",
            Cut::Column => "column",
        }
    }
}

/// What one proof of phase A covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Chunk {
    /// The whole phase.
    All,
    /// Block `i`, with the embedding in block 0.
    Block(usize),
    /// Block `i` up to the queries, keys and values of its item attention, with the
    /// embedding in block 0.
    Pre(usize),
    /// The item attention of column `c` of block `i`.
    Column(usize, usize),
    /// Block `i` from the attention outputs of its item attention on.
    Post(usize),
}

impl Chunk {
    /// The label which binds the chunk in its transcript.
    pub fn label(&self) -> String {
        match self {
            Chunk::All => "all".into(),
            Chunk::Block(i) => format!("block {i}"),
            Chunk::Pre(i) => format!("pre {i}"),
            Chunk::Column(i, c) => format!("column {i} {c}"),
            Chunk::Post(i) => format!("post {i}"),
        }
    }
}

/// The chunks of a cut, in the order of the phase.
pub fn plan(params: &Params, dims: QueryDims, cut: Cut) -> Vec<Chunk> {
    let blocks = params.arch.L;
    match cut {
        Cut::None => vec![Chunk::All],
        Cut::Block => (0..blocks).map(Chunk::Block).collect(),
        Cut::Column => {
            let mut out = Vec::new();
            for i in 0..blocks - 1 {
                out.push(Chunk::Pre(i));
                out.extend((0..dims.columns()).map(|c| Chunk::Column(i, c)));
                out.push(Chunk::Post(i));
            }
            out.push(Chunk::Block(blocks - 1));
            out
        }
    }
}

/// The boundary entering block `i`: the residual stream.
pub fn stream_name(i: usize) -> String {
    format!("stream{i}")
}

/// The boundaries within block `i` under the cut by columns.
fn x1_name(i: usize) -> String {
    format!("block{i}.x1")
}

fn column_name(i: usize, part: &str, c: usize) -> String {
    format!("block{i}.item.{part}.c{c}")
}

/// The layouts of the boundaries of a cut, by name.
pub fn boundary_layouts(
    params: &Params,
    dims: QueryDims,
    cut: Cut,
) -> Result<BTreeMap<String, Layout>> {
    let a = &params.arch;
    let (n, c) = (dims.n, dims.columns());
    let stream = Arith::layout(&[("row", n), ("column", c), ("lane", a.E)])?;
    let mut out = BTreeMap::new();
    if cut == Cut::None {
        return Ok(out);
    }
    for i in 1..a.L {
        out.insert(stream_name(i), stream.clone());
    }
    if cut == Cut::Column {
        let rows = Arith::layout(&[("head", a.H), ("row", n), ("dim", a.D)])?;
        let keys = Arith::layout(&[("head", a.H), ("key", n), ("dim", a.D)])?;
        for i in 0..a.L - 1 {
            out.insert(x1_name(i), stream.clone());
            for col in 0..c {
                out.insert(column_name(i, "q", col), rows.clone());
                out.insert(column_name(i, "k", col), keys.clone());
                out.insert(column_name(i, "v", col), keys.clone());
                out.insert(column_name(i, "y", col), rows.clone());
            }
        }
    }
    Ok(out)
}

/// The layouts of `com_X`: the features and the targets of the training rows as the
/// model reads them.
pub fn com_x_layouts(params: &Params, dims: QueryDims) -> Result<BTreeMap<String, Layout>> {
    let fpg = 2 * params.arch.features_per_group;
    let n_target = n_target(params)?;
    Ok([
        (
            "in.features".to_string(),
            Arith::layout(&[("row", dims.n), ("group", dims.g), ("feature", fpg)])?,
        ),
        (
            "in.targets".to_string(),
            Arith::layout(&[("row", dims.n), ("target", n_target)])?,
        ),
    ]
    .into())
}

pub(super) fn n_target(params: &Params) -> Result<usize> {
    Ok(params
        .layers
        .get("embed.target")
        .ok_or_else(|| TabpfnError::Statement("no layer embed.target".into()))?
        .weight
        .shape[1])
}

/// The tokens of the training rows: the rows as the instance axis, the columns.
const ROWS: Tokens<'static> = Tokens {
    inst: Some("row"),
    free: "column",
    out: "column",
};

pub struct ChunkGraph<'a> {
    a: Arith<'a>,
    dims: QueryDims,
}

impl<'a> ChunkGraph<'a> {
    fn stream_layout(&self, columns: usize) -> Result<Layout> {
        Arith::layout(&[
            ("row", self.dims.n),
            ("column", columns),
            ("lane", self.a.params.arch.E),
        ])
    }

    /// An input committed outside the proof, under its own name.
    fn boundary(&mut self, name: &str, layout: &Layout) -> Result<Id> {
        self.a.b.scope("proof: boundaries", name);
        Ok(self.a.b.input(name, layout)?)
    }

    /// The zero-check that `x` is the boundary `name`, which the chunk produces.
    fn produce(&mut self, name: &str, x: Id) -> Result<()> {
        let layout = self.a.b.layout_of(x).clone();
        let id = self.boundary(name, &layout)?;
        self.a
            .b
            .zero_check(name, &[(x, F::ONE), (id, F::NEG_ONE)])?;
        Ok(())
    }

    /// The embedding of the training rows on their `C` columns, from `com_X`.
    fn embed(&mut self) -> Result<Id> {
        let arch = self.a.params.arch.clone();
        let (g, c) = (self.dims.g, self.dims.columns());
        let inputs = com_x_layouts(self.a.params, self.dims)?;
        let b = &mut self.a.b;
        b.scope("proof: input", "input");
        let features = b.input("in.features", &inputs["in.features"])?;
        let targets = b.input("in.targets", &inputs["in.targets"])?;
        let select = b.input(
            "in.columns",
            &Arith::layout(&[("column", c), ("group", arch.max_groups)])?,
        )?;
        // The model clamps its inputs, which the inputs of com_X are not known to be
        // within: an input outside its clamp would be another function, and one of 40
        // bits would wrap past p.
        for (id, key) in [
            (features, "input.features:input"),
            (targets, "input.targets:input"),
        ] {
            let bits = self.a.clamp(key)?;
            self.a.b.range_check(id, bits, true)?;
        }
        let xf = self.a.linear(
            "embed.features",
            features,
            Tokens::batched("row", "group", "group"),
            "feature",
            "lane",
            Bias::None,
            true,
        )?;
        let xt = self.a.linear(
            "embed.target",
            targets,
            Tokens::on("row", "row"),
            "target",
            "lane",
            Bias::Tokens,
            true,
        )?;
        let b = &mut self.a.b;
        b.scope("linear layers", "embed.column");
        let columns = b.param(
            "embed.columns",
            &Arith::layout(&[("group", arch.max_groups), ("lane", arch.E)])?,
        )?;
        let lc = Arith::layout(&[("column", c), ("lane", arch.E)])?;
        let ce = b.matmul(
            "embed.column",
            (select, Operand::new("in.columns", None, "column", "group")),
            (
                columns,
                Operand::new("embed.columns", None, "lane", "group"),
            ),
            &lc,
            "activation",
        )?;
        b.scope("residual additions", "embed.column");
        let mut terms: Vec<Term> = Vec::with_capacity(g + 2);
        for k in 0..g {
            let t = b.select(
                &format!("embed.features.g{k}"),
                xf,
                &[("group", k)],
                "relabel",
            )?;
            terms.push(term_at(t, F::ONE, &[("column", k)]));
        }
        terms.push(term_at(xt, F::ONE, &[("column", c - 1)]));
        terms.push(term_masked(ce, F::ONE, &["row"]));
        let lx = self.stream_layout(c)?;
        let embed = self.a.b.linear("embed", &lx, terms, vec![], "stream")?;
        self.a.embed_checked(embed)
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
            let one = self.stream_layout(1)?;
            self.a
                .b
                .reshape(&format!("{site}.target.column"), t, &one, "relabel")?
        } else {
            x
        };
        let kcol = Tokens::batched("row", "column", "kcol");
        let q = self.a.linear(
            &format!("{site}.q"),
            x_q,
            ROWS,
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
        let qs = self.a.split_heads(&format!("{site}.q"), q)?;
        let ks = self.a.split_heads(&format!("{site}.k"), k)?;
        let vs = self.a.split_heads(&format!("{site}.v"), v)?;
        let queries = self.a.b.layout_of(q).axis("column")?.size;
        let mut heads = Vec::with_capacity(arch.H);
        for h in 0..arch.H {
            let at = [("head", h)];
            let qh = self
                .a
                .b
                .select(&format!("{site}.q.h{h}"), qs, &at, "relabel")?;
            let kh = self
                .a
                .b
                .select(&format!("{site}.k.h{h}"), ks, &at, "relabel")?;
            let vh = self
                .a
                .b
                .select(&format!("{site}.v.h{h}"), vs, &at, "relabel")?;
            heads.push(self.a.attention(
                &format!("{site}.h{h}"),
                &site,
                (qh, kh, vh),
                Heads {
                    inst: "row",
                    rows: "column",
                    keys: "kcol",
                },
            )?);
        }
        let ly = Arith::layout(&[
            ("row", self.dims.n),
            ("column", queries),
            ("head", arch.H),
            ("dim", arch.D),
        ])?;
        let y = self.place_heads(&format!("{site}.y"), &ly, &heads)?;
        let ym = self.a.merge_heads(&format!("{site}.y.merged"), y)?;
        let out = self.a.linear(
            &format!("{site}.out"),
            ym,
            ROWS,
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

    /// The outputs of the heads `(.., dim)` placed at their head of `layout`.
    fn place_heads(&mut self, name: &str, layout: &Layout, heads: &[Id]) -> Result<Id> {
        self.a.b.scope("attention products", name);
        let terms = heads
            .iter()
            .enumerate()
            .map(|(h, &y)| term_at(y, F::ONE, &[("head", h)]))
            .collect();
        Ok(self.a.b.linear(name, layout, terms, vec![], "activation")?)
    }

    /// The keys or values of the item attention of block `i`, `(key, column, head,
    /// dim)`, from the quotient `(row, column, lane)` of their linear layer.
    fn keyed(&mut self, name: &str, t: Id) -> Result<Id> {
        let arch = &self.a.params.arch;
        let columns = self.a.b.layout_of(t).axis("column")?.size;
        let layout = Arith::layout(&[
            ("key", self.dims.n),
            ("column", columns),
            ("head", arch.H),
            ("dim", arch.D),
        ])?;
        Ok(self
            .a
            .b
            .reshape(&format!("{name}.heads"), t, &layout, "relabel")?)
    }

    /// The queries, keys and values of the item attention of block `i`, the keys and
    /// values split into `(key, column, head, dim)` and bound to the cache, and the
    /// queries `(row, column, head, dim)`, none in the last block.
    fn item_qkv(
        &mut self,
        i: usize,
        x1: Id,
        cache: Id,
        last: bool,
    ) -> Result<(Option<Id>, Id, Id)> {
        let site = format!("block{i}.item");
        let q = if last {
            None
        } else {
            let q = self.a.linear(
                &format!("{site}.q"),
                x1,
                ROWS,
                "lane",
                "lane",
                Bias::None,
                true,
            )?;
            Some(self.a.split_heads(&format!("{site}.q"), q)?)
        };
        let k = self.a.linear(
            &format!("{site}.k"),
            x1,
            ROWS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let v = self.a.linear(
            &format!("{site}.v"),
            x1,
            ROWS,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let ks = self.keyed(&format!("{site}.k"), k)?;
        let vs = self.keyed(&format!("{site}.v"), v)?;
        self.bind_cache(i, ks, vs, cache, last)?;
        Ok((q, ks, vs))
    }

    /// The zero-checks that the head-0 keys and values of block `i` are the cache's
    /// slices at `(kv, block) = (0 or 1, i)`; in the last block, that the target
    /// column's are at the column `C − 1` and the other columns are zero.
    fn bind_cache(&mut self, i: usize, ks: Id, vs: Id, cache: Id, last: bool) -> Result<()> {
        let arch = self.a.params.arch.clone();
        let (n, c) = (self.dims.n, self.dims.columns());
        for (j, part, t) in [(0, "keys", ks), (1, "values", vs)] {
            let name = format!("block{i}.cache.{part}");
            self.a.b.scope("proof: input", &name);
            let slice = self.a.b.select(
                &format!("{name}.slice"),
                cache,
                &[("kv", j), ("block", i)],
                "relabel",
            )?;
            let ours = if last {
                let t0 = self.a.b.select(
                    &format!("{name}.head0"),
                    t,
                    &[("column", 0), ("head", 0)],
                    "relabel",
                )?;
                let layout = Arith::layout(&[("column", c), ("key", n), ("dim", arch.D)])?;
                self.a.b.linear(
                    &format!("{name}.placed"),
                    &layout,
                    vec![term_at(t0, F::ONE, &[("column", c - 1)])],
                    vec![],
                    "activation",
                )?
            } else {
                let t0 = self
                    .a
                    .b
                    .select(&format!("{name}.head0"), t, &[("head", 0)], "relabel")?;
                self.a.b.transpose(
                    &format!("{name}.ours"),
                    t0,
                    &["column", "key", "dim"],
                    "relabel",
                )?
            };
            self.a
                .b
                .zero_check(&name, &[(ours, F::ONE), (slice, F::NEG_ONE)])?;
        }
        Ok(())
    }

    /// The item attention of block `i` on every column, one attention per head
    /// batched over the columns; the result `(row, column, lane)`.
    fn item_attention(&mut self, i: usize, qs: Id, ks: Id, vs: Id) -> Result<Id> {
        let site = format!("block{i}.item.train");
        let arch = self.a.params.arch.clone();
        let (n, c) = (self.dims.n, self.dims.columns());
        let b = &mut self.a.b;
        let qt = b.transpose(
            &format!("block{i}.item.q.t"),
            qs,
            &["column", "head", "row", "dim"],
            "relabel",
        )?;
        let kt = b.transpose(
            &format!("block{i}.item.k.t"),
            ks,
            &["column", "head", "key", "dim"],
            "relabel",
        )?;
        let vt = b.transpose(
            &format!("block{i}.item.v.t"),
            vs,
            &["column", "head", "key", "dim"],
            "relabel",
        )?;
        let mut heads = Vec::with_capacity(arch.H);
        for h in 0..arch.H {
            let at = [("head", h)];
            let b = &mut self.a.b;
            let qh = b.select(&format!("block{i}.item.q.h{h}"), qt, &at, "relabel")?;
            let kh = b.select(&format!("block{i}.item.k.h{h}"), kt, &at, "relabel")?;
            let vh = b.select(&format!("block{i}.item.v.h{h}"), vt, &at, "relabel")?;
            heads.push(self.a.attention(
                &format!("{site}.h{h}"),
                &site,
                (qh, kh, vh),
                Heads {
                    inst: "column",
                    rows: "row",
                    keys: "key",
                },
            )?);
        }
        let ly = Arith::layout(&[("column", c), ("row", n), ("head", arch.H), ("dim", arch.D)])?;
        let y = self.place_heads(&format!("{site}.y"), &ly, &heads)?;
        self.merged_rows(i, y)
    }

    /// The attention outputs over `column`, `row`, `head` and `dim` as the stream's
    /// `(row, column, lane)`.
    fn merged_rows(&mut self, i: usize, y: Id) -> Result<Id> {
        let yt = self.a.b.transpose(
            &format!("block{i}.item.y.t"),
            y,
            &["row", "column", "head", "dim"],
            "relabel",
        )?;
        self.a.merge_heads(&format!("block{i}.item.y.merged"), yt)
    }

    /// The rest of block `i` from the item attention's output `(row, column, lane)`:
    /// the output projection, the second residual and LayerNorm, and the MLP.
    fn item_post(&mut self, i: usize, x1: Id, ym: Id) -> Result<Id> {
        let site = format!("block{i}");
        let out = self.a.linear(
            &format!("{site}.item.out"),
            ym,
            ROWS,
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
            &[(x1, F::ONE), (out, F::ONE)],
            "stream",
        )?;
        let x2 = self.a.layernorm(
            &format!("{site}.norm2"),
            sum,
            &format!("{site}.item.residual"),
        )?;
        self.a.mlp(&site, x2, ROWS)
    }

    fn cache(&mut self) -> Result<Id> {
        let arch = &self.a.params.arch;
        let layout = Arith::layout(&[
            ("kv", 2),
            ("block", arch.L),
            ("column", self.dims.columns()),
            ("key", self.dims.n),
            ("dim", arch.D),
        ])?;
        self.a.b.scope("proof: input", "cache");
        Ok(self.a.b.input("cache", &layout)?)
    }

    /// The stream entering block `i`: the embedding in block 0, a boundary after.
    fn stream_in(&mut self, i: usize) -> Result<Id> {
        if i == 0 {
            return self.embed();
        }
        let layout = self.stream_layout(self.dims.columns())?;
        self.boundary(&stream_name(i), &layout)
    }

    /// Block `i` whole, from the stream `x`; the stream after it, none in the last.
    fn block(&mut self, i: usize, x: Id, cache: Id) -> Result<Option<Id>> {
        let last = i + 1 == self.a.params.arch.L;
        let x1 = self.feature_block(i, x, last)?;
        let (q, ks, vs) = self.item_qkv(i, x1, cache, last)?;
        let Some(qs) = q else {
            return Ok(None);
        };
        let ym = self.item_attention(i, qs, ks, vs)?;
        Ok(Some(self.item_post(i, x1, ym)?))
    }

    /// The part of block `i` up to the item attention: the first LayerNorm's output
    /// and the queries, keys and values of every column, `(head, row or key, dim)`,
    /// produced as boundaries.
    fn pre(&mut self, i: usize, x: Id, cache: Id) -> Result<()> {
        let x1 = self.feature_block(i, x, false)?;
        self.produce(&x1_name(i), x1)?;
        let (q, ks, vs) = self.item_qkv(i, x1, cache, false)?;
        let qs = q.expect("not the last block");
        let b = &mut self.a.b;
        let order = |t: &'static str| ["column", "head", t, "dim"];
        let qt = b.transpose(&format!("block{i}.item.q.t"), qs, &order("row"), "relabel")?;
        let kt = b.transpose(&format!("block{i}.item.k.t"), ks, &order("key"), "relabel")?;
        let vt = b.transpose(&format!("block{i}.item.v.t"), vs, &order("key"), "relabel")?;
        for col in 0..self.dims.columns() {
            for (part, t) in [("q", qt), ("k", kt), ("v", vt)] {
                let name = column_name(i, part, col);
                let s =
                    self.a
                        .b
                        .select(&format!("{name}.ours"), t, &[("column", col)], "relabel")?;
                self.produce(&name, s)?;
            }
        }
        Ok(())
    }

    /// The item attention of column `c` of block `i`, batched over the heads, from
    /// its queries, keys and values to its output, all boundaries.
    fn column(&mut self, i: usize, c: usize) -> Result<()> {
        let arch = self.a.params.arch.clone();
        let n = self.dims.n;
        let rows = Arith::layout(&[("head", arch.H), ("row", n), ("dim", arch.D)])?;
        let keys = Arith::layout(&[("head", arch.H), ("key", n), ("dim", arch.D)])?;
        let q = self.boundary(&column_name(i, "q", c), &rows)?;
        let k = self.boundary(&column_name(i, "k", c), &keys)?;
        let v = self.boundary(&column_name(i, "v", c), &keys)?;
        let site = format!("block{i}.item.train");
        let y = self.a.attention(
            &format!("{site}.c{c}"),
            &site,
            (q, k, v),
            Heads {
                inst: "head",
                rows: "row",
                keys: "key",
            },
        )?;
        self.produce(&column_name(i, "y", c), y)
    }

    /// The rest of block `i` from the attention outputs of its columns, placed at
    /// their columns, to the stream after the block.
    fn post(&mut self, i: usize) -> Result<Id> {
        let arch = self.a.params.arch.clone();
        let (n, c) = (self.dims.n, self.dims.columns());
        let x1 = self.boundary(&x1_name(i), &self.stream_layout(c)?)?;
        let rows = Arith::layout(&[("head", arch.H), ("row", n), ("dim", arch.D)])?;
        let mut terms = Vec::with_capacity(c);
        for col in 0..c {
            let y = self.boundary(&column_name(i, "y", col), &rows)?;
            terms.push(term_at(y, F::ONE, &[("column", col)]));
        }
        let name = format!("block{i}.item.train.y");
        self.a.b.scope("attention products", &name);
        let ly = Arith::layout(&[("column", c), ("head", arch.H), ("row", n), ("dim", arch.D)])?;
        let y = self.a.b.linear(&name, &ly, terms, vec![], "activation")?;
        let ym = self.merged_rows(i, y)?;
        self.item_post(i, x1, ym)
    }

    /// The graph of a chunk of phase A on `N` training rows of `G` groups, under a
    /// commit policy, in limbs of `limb_bits` bits.
    pub fn build(
        params: &'a Params,
        dims: QueryDims,
        chunk: Chunk,
        policy: CommitPolicy,
        limb_bits: u32,
        grouping: Grouping,
    ) -> Result<Graph> {
        let arch = &params.arch;
        let blocks = arch.L;
        if dims.g == 0 || dims.g > arch.max_groups || dims.n == 0 {
            return Err(TabpfnError::Statement(format!("dimensions {dims:?}")));
        }
        // The tables the chunk reads: the exponential in an attention, GELU in an MLP.
        let tables = match chunk {
            Chunk::All => (true, true),
            Chunk::Block(i) => (true, i + 1 < blocks),
            Chunk::Pre(_) | Chunk::Column(..) => (true, false),
            Chunk::Post(_) => (false, true),
        };
        let mut g = Self {
            a: Arith::new(params, policy, limb_bits, tables)?,
            dims,
        };
        let block_of = |i: usize| {
            if i < blocks {
                Ok(i)
            } else {
                Err(TabpfnError::Statement(format!(
                    "{chunk:?} of {blocks} blocks"
                )))
            }
        };
        match chunk {
            Chunk::All => {
                let cache = g.cache()?;
                let mut x = g.embed()?;
                for i in 0..blocks {
                    match g.block(i, x, cache)? {
                        Some(next) => x = next,
                        None => break,
                    }
                }
            }
            Chunk::Block(i) => {
                let i = block_of(i)?;
                let cache = g.cache()?;
                let x = g.stream_in(i)?;
                if let Some(next) = g.block(i, x, cache)? {
                    g.produce(&stream_name(i + 1), next)?;
                }
            }
            Chunk::Pre(i) => {
                let i = block_of(i + 1).map(|_| i)?;
                let cache = g.cache()?;
                let x = g.stream_in(i)?;
                g.pre(i, x, cache)?;
            }
            Chunk::Column(i, c) => {
                let i = block_of(i + 1).map(|_| i)?;
                if c >= dims.columns() {
                    return Err(TabpfnError::Statement(format!(
                        "column {c} of {}",
                        dims.columns()
                    )));
                }
                g.column(i, c)?;
            }
            Chunk::Post(i) => {
                let i = block_of(i + 1).map(|_| i)?;
                let next = g.post(i)?;
                g.produce(&stream_name(i + 1), next)?;
            }
        }
        Ok(g.a.b.finish(grouping)?)
    }
}
