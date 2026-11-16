//! What the prover of a chunk holds, from its graph alone: the bytes of every node's
//! values at 8 bytes per entry, by kind and by category, the committed entries and
//! the largest nodes. No witness is computed.
//!
//!     cargo run --release --example memory -- <N> <G> [block|pre|column|post] [i] [c]
//!
//! With `ZKTFM_WIDTHS=<run>`, e.g. `PhishingWebsites_s0_N256`, the chunk's witness of
//! that run is completed and every node's values are measured: the bytes they would
//! take at the narrowest of 1, 2, 4 or 8 bytes per entry holding every value, signed,
//! and the bytes the prover holds them in (`poly::Values`), whose widths are signed
//! ranges: `[−128, 127]` is one byte there, two here.

use std::collections::BTreeMap;

use zktfm::gkr::{CostSheet, Kind};
use zktfm::model::Params;
use zktfm::model::export::Run;
use zktfm::model::export::export_dir_v2;
use zktfm::pcs::TrivialPcs;
use zktfm::poly::{Evals, unembed};
use zktfm::tabpfn::chunk::{Chunk, Cut};
use zktfm::tabpfn::chunk_advice::chunk_witness;
use zktfm::tabpfn::commit_params;
use zktfm::tabpfn::offline::chunk_graph;
use zktfm::tabpfn::offline::{Offline, commit_inputs};
use zktfm::tabpfn::{QueryDims, Settings};

fn gb(entries: usize) -> f64 {
    entries as f64 * 8.0 / 1e9
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).map_or(2048, |s| s.parse().unwrap());
    let g: usize = a.get(2).map_or(15, |s| s.parse().unwrap());
    let what = a.get(3).map_or("block", |s| s.as_str());
    let i: usize = a.get(4).map_or(3, |s| s.parse().unwrap());
    let c: usize = a.get(5).map_or(5, |s| s.parse().unwrap());
    let params = Params::load(&export_dir_v2().join("params.safetensors")).unwrap();
    let (cut, chunk) = match what {
        "block" => (Cut::Block, Chunk::Block(i)),
        "pre" => (Cut::Column, Chunk::Pre(i)),
        "column" => (Cut::Column, Chunk::Column(i, c)),
        "post" => (Cut::Column, Chunk::Post(i)),
        _ => panic!("block, pre, column or post"),
    };
    let settings = Settings::one_time();
    let graph = chunk_graph(&params, QueryDims { n, g }, cut, chunk, &settings).unwrap();
    let mut by_kind: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut by_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut nodes: Vec<(usize, String, &str, String)> = Vec::new();
    let mut total = 0;
    let mut advice = 0;
    for node in &graph.nodes {
        let len = node.layout.len();
        let kind = match &node.kind {
            Kind::Input => "input",
            Kind::Param => "param",
            Kind::Advice => "advice",
            Kind::Limb { .. } => "limb",
            Kind::Multiplicity { .. } => "multiplicity",
            Kind::Mask => "mask",
            Kind::Derived {
                committed: true, ..
            } => "derived (committed)",
            Kind::Derived { .. } => "derived",
        };
        total += len;
        if node.kind.is_advice() {
            advice += len;
        }
        let e = by_kind.entry(kind).or_default();
        e.0 += 1;
        e.1 += len;
        let e = by_cat.entry(node.category.clone()).or_default();
        e.0 += 1;
        e.1 += len;
        nodes.push((len, node.name.clone(), kind, node.layout.describe()));
    }
    println!(
        "N={n} G={g} {chunk:?}: {} nodes, values {:.2} GB, committed in the proof {:.2} GB ({} entries)",
        graph.nodes.len(),
        gb(total),
        gb(advice),
        advice
    );
    println!("by kind:");
    for (k, (count, len)) in &by_kind {
        println!("  {k:<22} {count:>5} nodes {:>8.2} GB", gb(*len));
    }
    println!("by category:");
    let mut cats: Vec<_> = by_cat.into_iter().collect();
    cats.sort_by_key(|(_, (_, l))| std::cmp::Reverse(*l));
    for (k, (count, len)) in cats.iter().take(20) {
        println!("  {k:<40} {count:>5} nodes {:>8.2} GB", gb(*len));
    }
    nodes.sort_by_key(|n| std::cmp::Reverse(n.0));
    println!("largest nodes:");
    for (len, name, kind, layout) in nodes.iter().take(40) {
        println!("  {:>8.3} GB {kind:<20} {name:<50} {layout}", gb(*len));
    }
    if let Ok(name) = std::env::var("ZKTFM_WIDTHS") {
        widths(&params, &name, cut, chunk, &settings);
    }
}

/// The bytes per entry of every node's values on a run, at the narrowest width.
fn widths(params: &Params, name: &str, cut: Cut, chunk: Chunk, settings: &Settings) {
    let run = Run::load(&export_dir_v2().join(format!("run_{name}.safetensors"))).unwrap();
    let pcs = TrivialPcs;
    let com_w = commit_params(&pcs, params).unwrap();
    let com_x = commit_inputs(&pcs, &run).unwrap();
    let off = Offline::new(&pcs, params, &com_w, &com_x, &run, cut).unwrap();
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let graph = chunk_graph(params, dims, cut, chunk, settings).unwrap();
    let given = chunk_witness(
        &graph,
        params,
        &run,
        chunk,
        &off.tensors,
        &off.cache,
        &settings.policy,
    )
    .unwrap();
    let values = zktfm::gkr::complete_values(&graph, given, &mut CostSheet::default()).unwrap();
    let mut by_width: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut by_kind: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let (mut full, mut narrow, mut held) = (0usize, 0usize, 0usize);
    for (node, v) in graph.nodes.iter().zip(&values) {
        held += v.bytes();
        let mut max = 0u64;
        let mut wide = false;
        for x in v.to_vec() {
            match unembed(x) {
                Ok(z) => max = max.max(z.unsigned_abs()),
                Err(_) => wide = true,
            }
        }
        let w = if wide || max >= 1 << 31 {
            8
        } else if max >= 1 << 15 {
            4
        } else if max >= 1 << 7 {
            2
        } else {
            1
        };
        let len = v.len();
        full += 8 * len;
        narrow += w * len;
        let e = by_width.entry(w).or_default();
        e.0 += 1;
        e.1 += len;
        let kind = format!(
            "{} {w} B",
            match &node.kind {
                Kind::Derived {
                    committed: true, ..
                } => "derived (committed)",
                Kind::Derived { .. } => "derived",
                Kind::Advice => "advice",
                Kind::Limb { .. } => "limb",
                Kind::Multiplicity { .. } => "multiplicity",
                _ => "other",
            }
        );
        let e = by_kind.entry(kind).or_default();
        e.0 += 1;
        e.1 += len;
        if node.name.contains(".item.train.h0.") {
            println!(
                "  {:<44} {w} B, |x| <= {max}{}",
                node.name,
                if wide { " (wide)" } else { "" }
            );
        }
    }
    println!(
        "{name}: values {:.3} GB at 8 bytes, {:.3} GB at the narrowest width ({:.2}x)",
        full as f64 / 1e9,
        narrow as f64 / 1e9,
        full as f64 / narrow as f64
    );
    println!(
        "{name}: values held in {:.3} GB ({:.2}x)",
        held as f64 / 1e9,
        full as f64 / held as f64
    );
    for (w, (count, len)) in &by_width {
        println!(
            "  {w} B: {count:>4} nodes, {:>6.1}% of the entries",
            100.0 * *len as f64 / (full / 8) as f64
        );
    }
    for (k, (count, len)) in &by_kind {
        println!(
            "  {k:<26} {count:>4} nodes, {:>6.1}% of the entries",
            100.0 * *len as f64 / (full / 8) as f64
        );
    }
}
