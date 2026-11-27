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
//!
//! The same graphs prove the one-time phase of TACO (`taco.md`, Decisions 4, 8 and 9;
//! `t3.md`), by the network a graph is of (`Net`). Phase A of the compressor differs
//! from TabPFN v2's in its last block, which runs its feature attention on every
//! column and binds the keys and values of every column to its cache, `com_KVg_j`.
//! The compressor's K test rows are one chunk of their own (`Chunk::Rows`), with two
//! row axes: the stream of the K rows, whose item attention reads the n keys of
//! `com_KVg_j` on every column of every block, as a query of TabPFN v2 reads the keys
//! of `com_KV`, and whose output after the last block is `com_Z_j`. Their features
//! are the shard's last K rows of `com_X_j`, selected at public positions, and their
//! target is that of `com_S_j`. Phase A of the predictor reads no embedding: the
//! stream entering its block 0 is the MLP of `com_Wg` on each cell of `com_Z`, which
//! the chunk holding block 0 proves.

use std::collections::BTreeMap;

use p3_field::PrimeCharacteristicRing;
use serde::{Deserialize, Serialize};

use super::arith::{Arith, Bias, Heads, Tokens};
use super::query::QueryDims;
use super::{Result, TabpfnError};
use crate::gkr::graph::{pow2, term_at, term_masked};
use crate::gkr::{CommitPolicy, Graph, Id, Term};
use crate::logup::Grouping;
use crate::model::Params;
use crate::poly::{F, Layout};
use crate::sumcheck::matmul::Operand;

/// The network a graph of the one-time phase is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Net {
    /// TabPFN v2: phase A from `com_X`, its last block on the target column.
    V2,
    /// The compressor g of TACO on one shard: phase A from `com_X_j`, its last block
    /// on every column (Decision 8 of `taco.md`), and its K test rows
    /// (`Chunk::Rows`, Decision 4).
    Compressor,
    /// The predictor f of TACO: phase A from the context, the MLP of `com_Wg` on
    /// `com_Z`, with no embedding (Decision 9); its last block on the target column.
    Predictor,
}

impl Net {
    /// Whether the last block keeps the target column only.
    pub fn keeps_target(self) -> bool {
        self != Net::Compressor
    }

    pub fn name(self) -> &'static str {
        match self {
            Net::V2 => "v2",
            Net::Compressor => "g",
            Net::Predictor => "f",
        }
    }
}

/// The input of the predictor's first chunk: `com_Z`, `(row, column, lane)`.
pub const Z: &str = "z";

/// The public target of the compressor's test rows besides `com_S`'s T: `(0, −2^13)`.
pub const TEST_TARGET: &str = "in.test_target";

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
    /// The compressor's K test rows against the cache of its shard, every block on
    /// every column, stopped before the head (Decision 4 of `taco.md`); K is in the
    /// label.
    Rows(usize),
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
            Chunk::Rows(k) => format!("rows {k}"),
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

/// The commitment of the statement a boundary is a member of, by name. Under the cut
/// by columns, the queries, the keys, the values and the attention output of a column
/// are one commitment, `block<i>.item.c<c>`, which the chunk before the item attention
/// of block `i`, the column's chunk and the chunk after open (`docs/scale.md`, Section
/// 7): one stack of the four, whose rows an opening pays once. Every other boundary is
/// a commitment of its own, under its name.
pub fn boundary_group(name: &str) -> String {
    let column = name.strip_prefix("block").and_then(|rest| {
        let (i, tail) = rest.split_once(".item.")?;
        let (part, c) = tail.split_once(".c")?;
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        (digits(i) && digits(c) && ["q", "k", "v", "y"].contains(&part))
            .then(|| format!("block{i}.item.c{c}"))
    });
    column.unwrap_or_else(|| name.to_string())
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
    net: Net,
    /// The rows of the stream: the N training rows, or the K test rows of
    /// `Chunk::Rows`, whose keys are the N rows of the cache.
    rows: usize,
    /// The parameters of the MLP of the predictor's context, `params_g`.
    mlp: Option<&'a Params>,
}

impl<'a> ChunkGraph<'a> {
    fn stream_layout(&self, columns: usize) -> Result<Layout> {
        Arith::layout(&[
            ("row", self.rows),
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
        let c = self.dims.columns();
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
        self.embed_from(features, targets, select)
    }

    /// The embedding of the rows of the features `(row, group, feature)` and the
    /// targets `(row, target)`, through the public selection `select` of the column
    /// embeddings.
    fn embed_from(&mut self, features: Id, targets: Id, select: Id) -> Result<Id> {
        let arch = self.a.params.arch.clone();
        let (g, c) = (self.dims.g, self.dims.columns());
        let xf = self.a.linear(
            "embed.features",
            features,
            Tokens::batched("row", "group", "group"),
            "feature",
            "lane",
            Bias::None,
        )?;
        let xt = self.a.linear(
            "embed.target",
            targets,
            Tokens::on("row", "row"),
            "target",
            "lane",
            Bias::Tokens,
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
        Ok(self.a.b.linear("embed", &lx, terms, vec![], "stream")?)
    }

    /// The feature attention of block `i`, its residual and the first LayerNorm. In
    /// the last block of TabPFN v2 and of the predictor the target column is the only
    /// query and the result has one column; the compressor's keeps every column.
    fn feature_block(&mut self, i: usize, x: Id, last: bool) -> Result<Id> {
        let last = last && self.net.keeps_target();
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
        let q = self
            .a
            .linear(&format!("{site}.q"), x_q, ROWS, "lane", "lane", Bias::None)?;
        let k = self
            .a
            .linear(&format!("{site}.k"), x, kcol, "lane", "lane", Bias::None)?;
        let v = self
            .a
            .linear(&format!("{site}.v"), x, kcol, "lane", "lane", Bias::None)?;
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
            ("row", self.rows),
            ("column", queries),
            ("head", arch.H),
            ("dim", arch.D),
        ])?;
        let y = self.place_heads(&format!("{site}.y"), &ly, &heads)?;
        let ym = self.a.merge_heads(&format!("{site}.y.merged"), y)?;
        let out = self
            .a
            .linear(&format!("{site}.out"), ym, ROWS, "lane", "lane", Bias::None)?;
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
            let q = self
                .a
                .linear(&format!("{site}.q"), x1, ROWS, "lane", "lane", Bias::None)?;
            Some(self.a.split_heads(&format!("{site}.q"), q)?)
        };
        let k = self
            .a
            .linear(&format!("{site}.k"), x1, ROWS, "lane", "lane", Bias::None)?;
        let v = self
            .a
            .linear(&format!("{site}.v"), x1, ROWS, "lane", "lane", Bias::None)?;
        let ks = self.keyed(&format!("{site}.k"), k)?;
        let vs = self.keyed(&format!("{site}.v"), v)?;
        self.bind_cache(i, ks, vs, cache, last)?;
        Ok((q, ks, vs))
    }

    /// The zero-checks that the head-0 keys and values of block `i` are the cache's
    /// slices at `(kv, block) = (0 or 1, i)`; in the last block of TabPFN v2 and of
    /// the predictor, that the target column's are at the column `C − 1` and the
    /// other columns are zero. The compressor's last block binds every column.
    fn bind_cache(&mut self, i: usize, ks: Id, vs: Id, cache: Id, last: bool) -> Result<()> {
        let last = last && self.net.keeps_target();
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
        let (n, c) = (self.rows, self.dims.columns());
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

    /// The stream entering block `i`: in block 0 the embedding, or the predictor's
    /// context; a boundary after.
    fn stream_in(&mut self, i: usize) -> Result<Id> {
        if i == 0 {
            return match self.net {
                Net::Predictor => self.context(),
                _ => self.embed(),
            };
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

    /// The stream of the predictor's context rows entering its block 0 (Decision 9
    /// of `taco.md`): the residual MLP of `com_Wg`, `z + W₂ GELU(W₁ z + b₁) + b₂`, on
    /// each cell of `com_Z`, with its residual sum clamped as the model clamps it
    /// (`t0.md`, Decision 10). Its weights are read from `com_Wg` and its GELU table is
    /// the predictor's, which equals the compressor's (`build_net`).
    fn context(&mut self) -> Result<Id> {
        let mlp = self
            .mlp
            .ok_or_else(|| TabpfnError::Statement("the predictor without its MLP".into()))?;
        let layout = self.stream_layout(self.dims.columns())?;
        self.a.b.scope("proof: input", Z);
        let z = self.a.b.input(Z, &layout)?;
        let f = std::mem::replace(&mut self.a.params, mlp);
        let out = self.mlp_on(z);
        self.a.params = f;
        out
    }

    fn mlp_on(&mut self, z: Id) -> Result<Id> {
        use crate::model::taco_export::{MLP_IN, MLP_OUT, MLP_RESIDUAL, MLP_SITE};
        let u = self
            .a
            .linear(MLP_IN, z, ROWS, "lane", "hidden", Bias::Tokens)?;
        self.a.b.scope("GELU", MLP_SITE);
        let lu = self.a.b.layout_of(u).clone();
        let gelu = format!("{MLP_SITE}.gelu");
        let g = self.a.b.advice(&gelu, &lu)?;
        self.a
            .b
            .lookup(&gelu, "gelu", &[(u, F::ONE), (g, F::ONE)])?;
        let o = self
            .a
            .linear(MLP_OUT, g, ROWS, "hidden", "lane", Bias::Tokens)?;
        self.a.b.scope("residual additions", MLP_RESIDUAL);
        let sum = self
            .a
            .b
            .combine(MLP_RESIDUAL, &[(z, F::ONE), (o, F::ONE)], "stream")?;
        let bits = self.a.clamp(&format!("{MLP_RESIDUAL}:add"))?;
        self.a.saturate(MLP_RESIDUAL, sum, bits)
    }

    /// The model inputs of the compressor's K test rows (`t0.md`, The export): the
    /// features of the shard's last K rows, slices of `com_X_j` at the public
    /// positions `N − K .. N`, and the target `(2^f T, −2^13)` from the T of
    /// `com_S_j`, range-checked to the clamps of the input sites as in phase A.
    fn test_inputs(&mut self, k: usize) -> Result<(Id, Id)> {
        let (n, g) = (self.dims.n, self.dims.g);
        let fpg = 2 * self.a.params.arch.features_per_group;
        let n_target = n_target(self.a.params)?;
        let inputs = com_x_layouts(self.a.params, self.dims)?;
        let (_, frac) = super::prep::input_format(self.a.params)?;
        let stats = super::prep::com_s_layouts(self.dims)?;
        let b = &mut self.a.b;
        b.scope("proof: input", "input");
        let train = b.input("in.features", &inputs["in.features"])?;
        let stats = b.input("stats", &stats["stats"])?;
        let target = b.input(TEST_TARGET, &Arith::layout(&[("target", n_target)])?)?;
        let mut terms = Vec::with_capacity(k);
        for r in 0..k {
            let s = b.select(
                &format!("rows.features.r{r}"),
                train,
                &[("row", n - k + r)],
                "relabel",
            )?;
            terms.push(term_at(s, F::ONE, &[("row", r)]));
        }
        let lf = Arith::layout(&[("row", k), ("group", g), ("feature", fpg)])?;
        let features = b.linear("rows.features", &lf, terms, vec![], "activation")?;
        let t = b.select(
            "rows.target",
            stats,
            &[("stat", super::prep::TARGET), ("group", 0)],
            "relabel",
        )?;
        let t = b.reshape(
            "rows.target.t",
            t,
            &Arith::layout(&[("target", n_target)])?,
            "relabel",
        )?;
        let lt = Arith::layout(&[("row", k), ("target", n_target)])?;
        let targets = b.linear(
            "rows.targets",
            &lt,
            vec![
                term_masked(t, pow2(frac), &["row"]),
                term_masked(target, F::ONE, &["row"]),
            ],
            vec![],
            "activation",
        )?;
        for (id, key) in [
            (features, "input.features:input"),
            (targets, "input.targets:input"),
        ] {
            let bits = self.a.clamp(key)?;
            self.a.b.range_check(id, bits, true)?;
        }
        Ok((features, targets))
    }

    /// The item attention of the test rows of block `i` against the cache, one
    /// attention per head batched over the columns: the K queries of a column against
    /// the head-0 keys and values of its N rows, the slices of the cache at
    /// `(kv, block)`, which the six heads share as in a query; the result
    /// `(row, column, lane)`.
    fn test_item(&mut self, i: usize, x1: Id, cache: Id) -> Result<Id> {
        let site = format!("block{i}.item.test");
        let arch = self.a.params.arch.clone();
        let (k, c) = (self.rows, self.dims.columns());
        let q = self.a.linear(
            &format!("block{i}.item.q"),
            x1,
            ROWS,
            "lane",
            "lane",
            Bias::None,
        )?;
        let qs = self.a.split_heads(&format!("block{i}.item.q"), q)?;
        let b = &mut self.a.b;
        let qt = b.transpose(
            &format!("block{i}.item.q.t"),
            qs,
            &["column", "head", "row", "dim"],
            "relabel",
        )?;
        let keys = b.select(
            &format!("{site}.keys"),
            cache,
            &[("kv", 0), ("block", i)],
            "relabel",
        )?;
        let values = b.select(
            &format!("{site}.values"),
            cache,
            &[("kv", 1), ("block", i)],
            "relabel",
        )?;
        let mut heads = Vec::with_capacity(arch.H);
        for h in 0..arch.H {
            let qh = self.a.b.select(
                &format!("block{i}.item.q.h{h}"),
                qt,
                &[("head", h)],
                "relabel",
            )?;
            heads.push(self.a.attention(
                &format!("{site}.h{h}"),
                &site,
                (qh, keys, values),
                Heads {
                    inst: "column",
                    rows: "row",
                    keys: "key",
                },
            )?);
        }
        let ly = Arith::layout(&[("column", c), ("row", k), ("head", arch.H), ("dim", arch.D)])?;
        let y = self.place_heads(&format!("{site}.y"), &ly, &heads)?;
        self.merged_rows(i, y)
    }

    /// The compressor's K test rows (Decision 4 of `taco.md`): their embedding, then
    /// every block on every column, the item attention against the cache, to the
    /// stream after the last block, `com_Z_j`, which the chunk produces.
    fn test_rows(&mut self, k: usize) -> Result<()> {
        let cache = self.cache()?;
        let (features, targets) = self.test_inputs(k)?;
        let arch = self.a.params.arch.clone();
        let c = self.dims.columns();
        let select = self.a.b.input(
            "in.columns",
            &Arith::layout(&[("column", c), ("group", arch.max_groups)])?,
        )?;
        let mut x = self.embed_from(features, targets, select)?;
        for i in 0..arch.L {
            let x1 = self.feature_block(i, x, false)?;
            let ym = self.test_item(i, x1, cache)?;
            x = self.item_post(i, x1, ym)?;
        }
        self.produce(Z, x)
    }

    /// The graph of a chunk of phase A of TabPFN v2 on `N` training rows of `G`
    /// groups, under a commit policy, in limbs of `limb_bits` bits.
    pub fn build(
        params: &'a Params,
        dims: QueryDims,
        chunk: Chunk,
        policy: CommitPolicy,
        limb_bits: u32,
        grouping: Grouping,
    ) -> Result<Graph> {
        Self::build_net(
            params,
            None,
            Net::V2,
            dims,
            chunk,
            policy,
            limb_bits,
            grouping,
        )
    }

    /// The graph of a chunk of the network `net` on `N` rows of `G` groups: the
    /// training rows of TabPFN v2 or of the compressor's shard, or the predictor's
    /// `K_tot` context rows, whose MLP is of `mlp`, `params_g`. `Chunk::Rows` is the
    /// compressor's alone.
    #[allow(clippy::too_many_arguments)]
    pub fn build_net(
        params: &'a Params,
        mlp: Option<&'a Params>,
        net: Net,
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
        let rows = match (net, chunk) {
            (Net::Compressor, Chunk::Rows(k)) if (1..=dims.n).contains(&k) => k,
            (_, Chunk::Rows(k)) => {
                return Err(TabpfnError::Statement(format!(
                    "{k} test rows of the {} network on {} rows",
                    net.name(),
                    dims.n
                )));
            }
            _ => dims.n,
        };
        match (net, mlp) {
            // The MLP reads GELU from the predictor's table, which must be the
            // compressor's (`t1.md`).
            (Net::Predictor, Some(g))
                if g.gelu != params.gelu
                    || g.tables.gelu.bound != params.tables.gelu.bound
                    || g.tables.gelu.size != params.tables.gelu.size =>
            {
                return Err(TabpfnError::Statement(
                    "the MLP's GELU table is not the predictor's".into(),
                ));
            }
            (Net::Predictor, Some(_)) => {}
            (Net::Predictor, None) => {
                return Err(TabpfnError::Statement(
                    "the predictor without its MLP".into(),
                ));
            }
            (_, Some(_)) => {
                return Err(TabpfnError::Statement(format!(
                    "an MLP for the {} network",
                    net.name()
                )));
            }
            _ => {}
        }
        // The tables the chunk reads: the exponential in an attention, GELU in an MLP,
        // the predictor's MLP included.
        let context = net == Net::Predictor && matches!(chunk, Chunk::Pre(0));
        let tables = match chunk {
            Chunk::All | Chunk::Rows(_) => (true, true),
            Chunk::Block(i) => (true, i + 1 < blocks),
            Chunk::Pre(_) | Chunk::Column(..) => (true, context),
            Chunk::Post(_) => (false, true),
        };
        // Block 0 of the predictor reads the context, of the width of the proven
        // clamp of the MLP: the widths of the predictor must hold that worst case too.
        if let (Net::Predictor, Some(g)) = (net, mlp) {
            let key = format!("{}:add", crate::model::taco_export::MLP_RESIDUAL);
            let context = *g
                .clamp_bits
                .get(&key)
                .ok_or_else(|| TabpfnError::Statement(format!("no clamp width for {key}")))?;
            super::bounds::worst_case(params, Some(context))?;
        }
        let mut g = Self {
            a: Arith::new(params, policy, limb_bits, tables)?,
            dims,
            net,
            rows,
            mlp,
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
                let mut x = g.stream_in(0)?;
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
            Chunk::Rows(k) => g.test_rows(k)?,
        }
        Ok(g.a.b.finish(grouping)?)
    }
}
