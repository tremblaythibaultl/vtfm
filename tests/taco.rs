//! Integer TACO against the exports of `export_taco.py`: the model of T1, bit for bit,
//! and the setup and the queries of T2 (`docs/t1.md`, `docs/t2.md`).
//!
//! The exports are found through `$ZKTFM_EXPORT_DIR_TACO`, else the `taco_cuda`
//! subdirectory of the export directory, the model with the column embeddings TACO
//! draws on CUDA. As the tests of the v2 exports do, a test
//! skips when they are absent, and fails when the variable names a directory without
//! them. The parameters, the small case's bit-exactness, the model inputs from the
//! raw rows, the checkpoint digest, the relations of the small case's query and the
//! counts of invariant O2 run under `cargo test`; the other runs, the proofs and the
//! mutations are `#[ignore]` and run with `cargo test --release --test taco --
//! --ignored`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use zktfm::gkr::{CostSheet, GkrError, Graph, Kind, Witness, complete, evaluate};
use zktfm::model::export::{TacoPart, export_dir_taco, export_dir_v2, run_files};
use zktfm::model::taco_export::{Defaults, keep_count};
use zktfm::model::{
    Cache, IntTensor, NullSink, Ops, Params, Run, TacoParams, TacoRun, check_taco_run, phase_b,
};
use zktfm::pcs::{Pcs, TrivialPcs};
use zktfm::poly::{EF, Evals, F, unembed};
use zktfm::sumcheck::{Transcript, new_transcript};
use zktfm::tabpfn::prep::{self, Stats, TrustedStats};
use zktfm::tabpfn::taco::{
    self, Checkpoint, QueryStats, TrustedCheckpoint, TrustedQueryStats, check_inputs,
    checkpoint_digest, commit_checkpoint, commit_query_stats, query_run,
};
use zktfm::tabpfn::{
    self, ComW, Commitments, Query, QueryDims, Settings, TabpfnError, Trusted, cache_tensor,
    com_w_digest, commit_cache, row_witness,
};

mod common;
use common::{first_real, forge, holds, worst_case_holds};

const SMALL_CASE: &str = "small_jm1_N40";
/// The runs of `exports/taco_cuda` (`t0.md`, The export): the small case, cmc and
/// PhishingWebsites at N = 128 and 1024, and PhishingWebsites at N = 4096 in one shard
/// and in four.
const RUNS: [&str; 7] = [
    "small_jm1_N40",
    "cmc_s0_N128_r1_m4096",
    "cmc_s0_N1024_r1_m4096",
    "PhishingWebsites_s0_N128_r1_m4096",
    "PhishingWebsites_s0_N1024_r1_m4096",
    "PhishingWebsites_s0_N4096_r1_m4096",
    "PhishingWebsites_s0_N4096_r1_m1024",
];

fn exports() -> Option<PathBuf> {
    let dir = export_dir_taco();
    if dir.join("params_g.safetensors").exists() {
        return Some(dir);
    }
    assert!(
        std::env::var_os("ZKTFM_EXPORT_DIR_TACO").is_none(),
        "ZKTFM_EXPORT_DIR_TACO is set but holds no params_g.safetensors"
    );
    eprintln!("no TACO export at {}, skipping", dir.display());
    None
}

/// The two parameter files: the compressor's formats of `taco-qk10`, and the
/// predictor's file read by the loader of TabPFN v2 as it is; both carry their part
/// of the one checkpoint.
#[test]
fn parameters_load() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let (g, f) = (&params.g, &params.f);
    assert_eq!(g.config_name, "taco-qk10");
    assert_eq!(f.config_name, "zktfm-v2");
    assert_eq!(params.defaults.n_max, 4096);
    assert_eq!(params.mlp_hidden, 384);
    // The compressor: 122 linear sites without the head, and the MLP's two.
    assert_eq!(g.layers.len(), 2 + 12 * 10 + 2);
    assert_eq!(f.layers.len(), 2 + 12 * 10 + 2);
    assert_eq!(g.formats.qk_frac_bits, Some(10));
    assert_eq!(g.formats.score_frac_bits, 20);
    assert_eq!(g.tables.exp_body.shift, 11);
    assert_eq!(g.exp_head, vec![0]);
    assert_eq!(f.formats.qk_frac_bits, Some(8));
    assert_eq!(f.tables.exp_body.shift, 7);
    assert_eq!(f.exp_head.len(), (1 << 16) + 1);
    assert_eq!(g.gelu, f.gelu);
    for (site, layer) in &g.layers {
        let query_or_key = site.ends_with(".q") || site.ends_with(".k");
        assert_eq!(
            layer.out_frac_bits,
            if query_or_key { 10 } else { 12 },
            "{site}"
        );
    }
    let (tg, tf) = (g.taco.as_ref().unwrap(), f.taco.as_ref().unwrap());
    assert_eq!((tg.part.as_str(), tf.part.as_str()), ("g", "f"));
    assert_eq!(tg.checkpoint, "TabPFN-TACO-classifier.ckpt");
    assert_eq!(
        (&tg.checkpoint, &tg.checkpoint_sha256),
        (&tf.checkpoint, &tf.checkpoint_sha256)
    );
    // The v2 loader reads the predictor's file unchanged, part included, and refuses
    // the compressor's.
    let f_alone = Params::load(&dir.join("params_f.safetensors")).unwrap();
    assert_eq!(f_alone.config_hash, f.config_hash);
    assert_eq!(f_alone.layers.len(), f.layers.len());
    assert_eq!(f_alone.taco, f.taco);
    assert!(Params::load(&dir.join("params_g.safetensors")).is_err());
}

fn check(params: &TacoParams, name: &str, path: &Path) {
    let start = Instant::now();
    let run = TacoRun::load(path).unwrap();
    let load = start.elapsed();
    let out = check_taco_run(params, &run).unwrap_or_else(|e| panic!("{name}: {e}"));
    check_inputs(params, &run).unwrap_or_else(|e| panic!("{name}: {e}"));
    let d = &run.dims;
    let t = &out.times;
    eprintln!(
        "{name}: bit-exact. N = {}, shards {:?}, K_tot = {}, M = {}, C = {}; load {:.2?}, \
         compressor phase A {:.2?}, compressor rows {:.2?}, MLP {:.2?}, predictor phase A {:.2?}, \
         queries {:.2?}, total {:.2?}; clipped {:?}",
        d.N,
        run.shards
            .iter()
            .map(|s| (s.meta.n, s.meta.K))
            .collect::<Vec<_>>(),
        d.K_tot,
        d.M,
        d.C,
        load,
        t.compressor_a,
        t.compressor_rows,
        t.mlp,
        t.predictor_a,
        t.queries,
        t.total(),
        out.clips,
    );
}

/// The small case: jm1 at N = 40, three shards of 16, 16 and 8 rows keeping 2, 2
/// and 1, a context of 5 rows.
#[test]
fn small_case_is_bit_identical() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let path = dir.join(format!("run_{SMALL_CASE}.safetensors"));
    let run = TacoRun::load(&path).unwrap();
    assert_eq!(run.shards.len(), 3);
    assert_eq!(
        run.shards.iter().map(|s| s.meta.K).collect::<Vec<_>>(),
        [2, 2, 1]
    );
    assert_eq!(run.dims.K_tot, 5);
    assert_eq!(run.query_prep().test_values.shape, [8, run.dims.G, 2]);
    assert_eq!(run.query_prep().test_target, 0);
    assert_eq!(run.shards[0].prep.test_target, 1);
    check(&params, SMALL_CASE, &path);
}

/// Every run of the export but the small case. The directory holds the runs of
/// `RUNS` at least; on the cluster it also holds the runs of the benchmarks at
/// N = 2048 and 8192 (`bench.md`, Section 2), which are checked as the others.
#[test]
#[ignore = "the runs take minutes; run with --release -- --ignored"]
fn every_run_is_bit_identical() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let runs = run_files(&dir).unwrap();
    let names: BTreeSet<&str> = runs.iter().map(|(n, _)| n.as_str()).collect();
    let missing: Vec<&str> = RUNS.into_iter().filter(|r| !names.contains(r)).collect();
    assert!(missing.is_empty(), "no {missing:?} in {}", dir.display());
    for (name, path) in runs.iter().filter(|(n, _)| n != SMALL_CASE) {
        check(&params, name, path);
    }
}

/// Every model input of the small case follows from its raw rows: each shard's
/// statistics refitted, its training features and targets, and the query rows under
/// the statistics of shard 0 with the target 0. A mean of shard 0, its target, a
/// training feature of shard 1 or a label changed by one breaks the check, and so
/// does a raw query cell moved by one unit of the model input.
///
/// A raw query cell moved by one raw unit leaves the model input as it is, and the
/// check accepts it, rightly: the raw grid is finer than the input grid, one input
/// unit of the first cell being `2 D' / 2^18 ≈ 72` raw units (`prep::cells`).
#[test]
fn model_inputs_follow_from_raw_rows() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let run = TacoRun::load(&dir.join(format!("run_{SMALL_CASE}.safetensors"))).unwrap();
    let q = check_inputs(&params, &run).unwrap();
    let p0 = &run.shards[0].prep;
    assert_eq!(q.stats.mean, p0.mean);
    assert_eq!(q.stats.test_target, 0);
    assert_eq!(p0.test_target, 1, "shard 0's own target, ⌈Σy/n⌉");
    assert_eq!(q.schema.exponents, run.shards[0].meta.exponents);
    assert_eq!(run.test_codes.data[0], 0, "a finite first cell");
    let mut finer = run.clone();
    finer.test_values.data[0] += 1;
    assert_eq!(check_inputs(&params, &finer).unwrap().stats, q.stats);
    type Change = fn(&mut TacoRun);
    let changes: [(&str, Change); 5] = [
        ("raw/test/values[0], one input unit", |r| {
            let d = r.shards[0].prep.divisor.data[0];
            r.test_values.data[0] += (2 * d + (1 << 18) - 1) >> 18;
        }),
        ("shard/0/prep/mean[0]", |r| {
            r.shards[0].prep.mean.data[0] += 1
        }),
        ("shard/0/prep/test_target", |r| {
            r.shards[0].prep.test_target = 0
        }),
        ("shard/1/input/train/features[0]", |r| {
            r.shards[1].train_features.data[0] += 1
        }),
        ("shard/2/raw/train/labels[0]", |r| {
            let y = &mut r.shards[2].prep.labels.data[0];
            *y = 1 - *y;
        }),
    ];
    for (what, change) in changes {
        let mut bad = run.clone();
        change(&mut bad);
        let result = check_inputs(&params, &bad);
        assert!(result.is_err(), "{what} changed and accepted");
        eprintln!("{what}: {}", result.unwrap_err());
    }
}

/// `com_W` of the predictor binds its part and the checkpoint, which its
/// configuration hash does not: the predictor's file is that of TabPFN v2 in its
/// configuration name and hash. The checkpoint digest binds r, `N_max` and both parts,
/// and a verifier of queries takes `com_Wf` of it alone.
#[test]
fn checkpoint_digest_binds() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let f = &params.f;
    assert_eq!(f.config_hash, "bde30721bc");
    let scheme = Pcs::<F, EF>::describe(&TrivialPcs);
    let groups =
        zktfm::tabpfn::setup::com_w_groups(&zktfm::tabpfn::setup::com_w_layouts(f).unwrap()).len();
    let commitments = vec![[7u8; 32]; groups];
    let digest = |p: &Params| com_w_digest(&scheme, p, &commitments).unwrap();
    let mut v2_label = f.clone();
    v2_label.taco = None;
    assert_ne!(digest(f), digest(&v2_label));
    let mut other = f.clone();
    other.taco.as_mut().unwrap().checkpoint_sha256 = "0".repeat(64);
    assert_ne!(digest(f), digest(&other));
    let mut other = f.clone();
    other.taco.as_mut().unwrap().part = "g".into();
    assert_ne!(digest(f), digest(&other));

    let part = f.taco.clone().unwrap();
    let rate = params.defaults.clone();
    let (dg, df) = ([1u8; 32], [2u8; 32]);
    let base = checkpoint_digest(&part, &rate, &dg, &df);
    let moved = [
        checkpoint_digest(
            &part,
            &Defaults {
                r: 4.0,
                ..rate.clone()
            },
            &dg,
            &df,
        ),
        checkpoint_digest(
            &part,
            &Defaults {
                n_max: 1024,
                ..rate.clone()
            },
            &dg,
            &df,
        ),
        checkpoint_digest(&part, &rate, &df, &dg),
        checkpoint_digest(
            &TacoPart {
                checkpoint: "other.ckpt".into(),
                ..part.clone()
            },
            &rate,
            &dg,
            &df,
        ),
    ];
    assert!(moved.iter().all(|d| *d != base));

    let trusted = TrustedCheckpoint {
        digest: base,
        rate: rate.clone(),
        com_wg_digest: dg,
        com_wf_digest: df,
    };
    let com_w = |d: [u8; 32]| ComW::assume_consistent(Vec::<[u8; 32]>::new(), d);
    trusted.check_com_wf(f, &com_w(df)).unwrap();
    // com_Wg, or another digest, in place of com_Wf.
    assert!(trusted.check_com_wf(f, &com_w(dg)).is_err());
    // The compressor's file, or the predictor's under the label of TabPFN v2.
    assert!(trusted.check_com_wf(&params.g, &com_w(df)).is_err());
    assert!(trusted.check_com_wf(&v2_label, &com_w(df)).is_err());
    // A checkpoint at another rate.
    let other = TrustedCheckpoint {
        rate: Defaults {
            r: 4.0,
            ..rate.clone()
        },
        ..trusted.clone()
    };
    assert!(other.check_com_wf(f, &com_w(df)).is_err());
}

// -------------------------------------------------------------------------------------
// queries
// -------------------------------------------------------------------------------------

/// A run of the export as the run of its queries.
struct Queries {
    params: TacoParams,
    run: TacoRun,
    q: QueryStats,
    view: Run,
}

fn queries(dir: &Path, name: &str) -> Queries {
    let params = TacoParams::load(dir).unwrap();
    let run = TacoRun::load(&dir.join(format!("run_{name}.safetensors"))).unwrap();
    run.check_against(&params).unwrap();
    let q = check_inputs(&params, &run).unwrap();
    let view = query_run(&run, &q).unwrap();
    Queries {
        params,
        run,
        q,
        view,
    }
}

/// The relations of the query of the small case without its proof, from its raw row
/// against the statistics of `com_Sq`: the advice satisfies every relation, checked
/// directly, and the logits are the export's. A changed exponential breaks its
/// lookup. The graph from the model inputs is the same past the preprocessing, and
/// its proofs are `small_case_queries`'.
#[test]
fn small_case_query_relations() {
    let Some(dir) = exports() else { return };
    let t = queries(&dir, SMALL_CASE);
    let f = &t.params.f;
    let settings = Settings::default();
    let query = Query::raw_of_run(f, &t.view, 0).unwrap();
    assert_eq!(query.dims, QueryDims { n: 5, g: 11 });
    let graph = tabpfn::graph_from(f, query.dims, true, &settings).unwrap();
    let (given, logits) = row_witness(&graph, f, &t.view, 0, &settings.policy).unwrap();
    assert_eq!(logits.data, query.logits.data);
    assert_eq!(logits.data[..], t.run.logits.data[..f.arch.n_out]);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let name = "block0.item.test.e";
    let bad = given
        .mutated(name, first_real(&graph, name), F::ONE)
        .unwrap();
    assert!(complete(&graph, &bad, &mut CostSheet::default()).is_err());
}

/// The counts of a query graph which invariant O2 compares (`taco.md`, Section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    pairs: u64,
    lookups: u64,
    range_checks: u64,
    limbs: u64,
    products: u64,
    matmul_terms: u64,
    committed: u64,
    openings: u64,
}

impl Counts {
    fn of(graph: &Graph) -> Self {
        let c = graph.counts.total();
        let pairs = graph
            .sites
            .iter()
            .filter(|s| s.shape.table() == "exp")
            .map(|s| s.shape.layout().real_sizes().iter().product::<usize>() as u64)
            .sum();
        let committed = graph
            .nodes
            .iter()
            .filter(|n| n.kind.is_advice())
            .map(|n| n.layout.len() as u64)
            .sum();
        // The advice, and each commitment of the statement the graph reads: com_W,
        // com_KV and, from a raw row, com_S.
        let reads = |p: &dyn Fn(&zktfm::gkr::Node) -> bool| u64::from(graph.nodes.iter().any(p));
        let openings = 1
            + reads(&|n| matches!(n.kind, Kind::Param))
            + reads(&|n| n.name == "cache")
            + reads(&|n| n.name == "stats");
        Self {
            pairs,
            lookups: c.lookups,
            range_checks: c.range_checks,
            limbs: c.range_limbs,
            products: c.mults_elementwise,
            matmul_terms: c.mults_wa + c.mults_aa + c.matmul_sumcheck,
            committed,
            openings,
        }
    }

    fn fields(&self) -> [(&'static str, u64); 8] {
        [
            ("pairs", self.pairs),
            ("lookups", self.lookups),
            ("range checks", self.range_checks),
            ("limbs", self.limbs),
            ("products", self.products),
            ("matmul terms", self.matmul_terms),
            ("committed", self.committed),
            ("openings", self.openings),
        ]
    }

    /// Each count as a fraction of `other`'s.
    fn ratios(&self, other: &Self) -> String {
        let parts: Vec<String> = self
            .fields()
            .iter()
            .zip(other.fields())
            .map(|((n, a), (_, b))| format!("{n} {:.3}", *a as f64 / b as f64))
            .collect();
        parts.join(", ")
    }

    /// The counts which differ from `other`'s, by how much.
    fn differences(&self, other: &Self) -> String {
        let parts: Vec<String> = self
            .fields()
            .iter()
            .zip(other.fields())
            .filter(|((_, a), (_, b))| a != b)
            .map(|((n, a), (_, b))| format!("{n} {:+}", *a as i64 - b as i64))
            .collect();
        if parts.is_empty() {
            "the same counts".into()
        } else {
            parts.join(", ")
        }
    }

    fn at_most(&self, other: &Self) -> bool {
        let a = [
            self.lookups,
            self.range_checks,
            self.limbs,
            self.products,
            self.matmul_terms,
            self.committed,
            self.openings,
        ];
        let b = [
            other.lookups,
            other.range_checks,
            other.limbs,
            other.products,
            other.matmul_terms,
            other.committed,
            other.openings,
        ];
        a.iter().zip(&b).all(|(x, y)| x <= y) && self.pairs < other.pairs
    }
}

/// `K_tot` of N rows at the rate r and the largest shard `N_max`.
fn k_tot(n: usize, r: f64, n_max: usize) -> usize {
    (0..n.div_ceil(n_max))
        .map(|j| keep_count(((j + 1) * n_max).min(n) - j * n_max, r))
        .sum()
}

/// The kinds of linear site of the architecture of TabPFN v2 and of TACO's predictor:
/// the suffix of the site, its output and input sizes (`E` = 192, `X` = 768, 10
/// logits, 2 features per group), whether it has a bias, the fractional bits of its
/// output, its clamp, and its shift in TabPFN v2 at its narrowest over the blocks and in
/// the predictor at its widest (the files of `exports/v2` and `exports/taco_cuda`). The
/// clamps are TabPFN v2's widest, which O3 caps the predictor's query sites at.
/// `(suffix, out, in, bias, out_frac_bits, clamp, v2 shift, predictor shift)`.
type SiteKind = (&'static str, usize, usize, bool, u32, u32, u32, u32);

const KINDS: [SiteKind; 14] = [
    ("embed.features", 192, 4, false, 12, 20, 19, 17),
    ("embed.target", 192, 2, true, 12, 17, 21, 19),
    ("feature.q", 192, 192, false, 8, 15, 21, 21),
    ("feature.k", 192, 192, false, 8, 15, 21, 21),
    ("feature.v", 192, 192, false, 12, 18, 17, 17),
    ("feature.out", 192, 192, false, 12, 19, 18, 21),
    ("item.q", 192, 192, false, 8, 18, 21, 21),
    ("item.k", 192, 192, false, 8, 16, 21, 22),
    ("item.v", 192, 192, false, 12, 18, 17, 18),
    ("item.out", 192, 192, false, 12, 18, 17, 21),
    ("mlp.in", 768, 192, false, 12, 19, 17, 18),
    ("mlp.out", 192, 768, false, 12, 22, 17, 20),
    ("head.in", 768, 192, true, 12, 18, 19, 18),
    ("head.out", 10, 768, true, 12, 20, 14, 17),
];

/// The clamps of the other sites, TabPFN v2's widest, by the suffix of their key.
const SITE_CLAMPS: [(&str, u32); 16] = [
    ("feature.residual:add", 20),
    ("feature:attend", 18),
    ("feature:scores", 29),
    ("item.residual:add", 19),
    ("item.test:attend", 18),
    ("item.test:scores", 33),
    ("item.train:attend", 18),
    ("item.train:scores", 33),
    ("mlp.residual:add", 22),
    ("norm1:layernorm", 18),
    ("norm2:layernorm", 18),
    ("norm3:layernorm", 18),
    ("embed.column:add", 20),
    ("input.features:input", 19),
    ("input.targets:input", 17),
    ("input.column_embeddings:input", 15),
];

/// Synthetic parameters of the architecture, zero weights and tables of the right
/// sizes, under the formats of `zktfm-v2`: the graph of a query reads the metadata and
/// the sizes alone. `taco` takes the predictor's widest shifts, else TabPFN v2's
/// narrowest, so that the comparison of O2 is the least favourable to TACO.
fn synthetic(taco: bool) -> Params {
    use zktfm::model::export::{Arch, Formats, Layer, LayerNorm, TableMeta, Tables};
    let arch = Arch {
        E: 192,
        H: 6,
        D: 32,
        L: 12,
        X: 768,
        n_out: 10,
        features_per_group: 2,
        max_groups: 16,
    };
    let mut layers = std::collections::BTreeMap::new();
    let mut clamp_bits = std::collections::BTreeMap::new();
    let blocks: Vec<String> = (0..arch.L).map(|i| format!("block{i}.")).collect();
    for (kind, out, inp, bias, frac, clamp, v2_shift, f_shift) in KINDS {
        let prefixes: Vec<&str> = if kind.starts_with("embed") || kind.starts_with("head") {
            vec![""]
        } else {
            blocks.iter().map(String::as_str).collect()
        };
        for prefix in prefixes {
            let site = format!("{prefix}{kind}");
            layers.insert(
                site.clone(),
                Layer {
                    weight: IntTensor::new(vec![out, inp], vec![0; out * inp]),
                    bias: bias.then(|| IntTensor::new(vec![out], vec![0; out])),
                    shift: if taco { f_shift } else { v2_shift },
                    weight_bits: 16,
                    clamp_bits: clamp,
                    out_frac_bits: frac,
                },
            );
            clamp_bits.insert(format!("{site}:linear"), clamp);
        }
    }
    for (key, bits) in SITE_CLAMPS {
        if key.starts_with("embed") || key.starts_with("input") {
            clamp_bits.insert(key.to_string(), bits);
        } else {
            for b in &blocks {
                clamp_bits.insert(format!("{b}{key}"), bits);
            }
        }
    }
    let table = |size: usize, shift: u32, bound: Option<i64>| TableMeta { size, bound, shift };
    let exp: Vec<i64> = (0..=1usize << 16).map(|j| ((1 << 16) - j) as i64).collect();
    let mut params = Params {
        config_name: "zktfm-v2".into(),
        config_hash: "synthetic".into(),
        config: serde_json::json!({}),
        checkpoint: String::new(),
        checkpoint_sha256: String::new(),
        formats: Formats {
            stream_frac_bits: 12,
            score_frac_bits: 16,
            attn_out_frac_bits: 12,
            exp_out_frac_bits: 16,
            prob_frac_bits: 16,
            score_shift: 0,
            attend_shift: 16,
            rounding: "floor".into(),
            qk_frac_bits: Some(8),
            deferred_division: true,
        },
        layernorm: LayerNorm {
            width: arch.E,
            eps_int: 168,
            mantissa_bits: 24,
            rsqrt_bits: 31,
            rsqrt: "exact".into(),
        },
        tables: Tables {
            exp_body: table(1 << 16, 7, None),
            exp_head: table(1 << 16, 0, None),
            gelu: table(1 << 20, 0, Some(1 << 19)),
        },
        column_embeddings: IntTensor::new(
            vec![arch.max_groups, arch.E],
            vec![1 << 13; arch.max_groups * arch.E],
        ),
        exp_body: exp.clone(),
        exp_head: exp,
        gelu: vec![0; 1 << 20],
        layers,
        clamp_bits,
        taco: taco.then(|| TacoPart {
            part: "f".into(),
            checkpoint: "synthetic".into(),
            checkpoint_sha256: String::new(),
        }),
        arch,
    };
    // The scores, the sums and the LayerNorm outputs at the worst case of their
    // operands, as a loaded file has them.
    zktfm::model::widths::apply(&mut params, None).unwrap();
    params
}

/// The sites without a proven clamp of both networks of the export hold the worst
/// case of their operands (`common::worst_case_holds`): the compressor's from its
/// embedding, the predictor's from its embedding in a query and from the context,
/// of the width of the MLP's proven clamp, in the one-time phase. The predictor's
/// widths as TabPFN v2 alone derives them hold the context of this export too, and a
/// chunk of the predictor refuses a context wider than its first sum allows.
#[test]
fn widths_hold_every_accepted_input() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let context = params.g.clamp_bits["z_to_pred.residual:add"];
    eprintln!("{}", worst_case_holds("compressor", &params.g, None));
    eprintln!(
        "{}",
        worst_case_holds("predictor", &params.f, Some(context))
    );
    for p in [&params.g, &params.f] {
        zktfm::tabpfn::bounds::bounds(p).unwrap();
    }
    zktfm::tabpfn::bounds::worst_case(&params.f, Some(context)).unwrap();
    let err = zktfm::tabpfn::bounds::worst_case(&params.f, Some(30)).unwrap_err();
    assert!(matches!(err, TabpfnError::Statement(m) if m.contains("block0.feature.residual")));
}

/// Invariant O2 on synthetic parameters (`taco.md`, Section 3): at N ∈ {128, 1024,
/// 4096} and G of cmc and PhishingWebsites, the graph of a TACO query at `K_tot` keys
/// has at most the lookups, range checks, limbs, element-wise products, matrix-product
/// terms, committed entries and openings of the graph of today's query at N keys, and
/// strictly fewer pairs, from model inputs and from a raw row. `K_tot` is the largest
/// of r = 1% and 4% and `N_max` = 1024 and 4096, the graph's counts growing with its
/// keys. The shifts are the least favourable to TACO (`synthetic`). At equal N, the
/// pairs are the same and the predictor's wider shifts may cost limbs, which O3
/// accepts; the test reports that comparison. Counts only, no export, no witness.
#[test]
fn o2_counts() {
    let (f, v2) = (synthetic(true), synthetic(false));
    let settings = Settings::default();
    let start = Instant::now();
    for g in [5, 15] {
        for n in [128, 1024, 4096] {
            let k = [(1.0, 4096), (1.0, 1024), (4.0, 4096), (4.0, 1024)]
                .into_iter()
                .map(|(r, m)| k_tot(n, r, m))
                .max()
                .unwrap();
            for raw in [false, true] {
                let count = |p: &Params, n: usize| {
                    Counts::of(&tabpfn::graph_from(p, QueryDims { n, g }, raw, &settings).unwrap())
                };
                let (taco, today, equal) = (count(&f, k), count(&v2, n), count(&f, n));
                assert!(
                    taco.at_most(&today),
                    "G = {g}, N = {n}, K_tot = {k}, raw {raw}: {taco:?} against {today:?}"
                );
                assert_eq!(equal.pairs, today.pairs);
                if !raw {
                    eprintln!(
                        "G = {g}, N = {n}: K_tot = {k}, {}; at N keys, TACO against v2: {}",
                        taco.ratios(&today),
                        equal.differences(&today)
                    );
                }
            }
        }
    }
    eprintln!("O2 counts in {:.2?}", start.elapsed());
}

/// O2 on the exported files, the predictor's against TabPFN v2's, at N = 1024 and
/// G = 15, `K_tot` = 41 against N keys, and at equal N for information. Skipped when
/// the exports are absent.
#[test]
fn o2_counts_of_the_exports() {
    let Some(dir) = exports() else { return };
    let v2_path = export_dir_v2().join("params.safetensors");
    if !v2_path.exists() {
        eprintln!("no v2 parameters at {}, skipping", v2_path.display());
        return;
    }
    let f = TacoParams::load(&dir).unwrap().f;
    let v2 = Params::load(&v2_path).unwrap();
    let settings = Settings::default();
    for raw in [false, true] {
        let count = |p: &Params, n: usize| {
            Counts::of(&tabpfn::graph_from(p, QueryDims { n, g: 15 }, raw, &settings).unwrap())
        };
        let (taco, today, equal) = (count(&f, 41), count(&v2, 1024), count(&f, 1024));
        assert!(
            taco.at_most(&today),
            "raw {raw}: {taco:?} against {today:?}"
        );
        eprintln!(
            "exports, raw {raw}: {}; at N keys: {}",
            taco.ratios(&today),
            equal.differences(&today)
        );
    }
}

/// The setup of a TACO run under the trivial commitment: the checkpoint at the run's
/// rate, the predictor's cache and `com_Sq`.
struct Setup {
    checkpoint: Checkpoint<TrivialPcs>,
    com_kv: Commitments<TrivialPcs>,
    com_sq: Commitments<TrivialPcs>,
}

fn setup(t: &Queries) -> Setup {
    let pcs = TrivialPcs;
    let rate = Defaults {
        r: t.run.dims.r,
        n_max: t.run.dims.N_max,
    };
    let checkpoint = commit_checkpoint(&pcs, &t.params, &rate).unwrap();
    let cache = cache_tensor(&t.view.cache_keys, &t.view.cache_values, t.view.dims.C).unwrap();
    Setup {
        checkpoint,
        com_kv: commit_cache(&pcs, cache).unwrap(),
        com_sq: commit_query_stats(&pcs, &t.view, &t.q).unwrap(),
    }
}

impl Setup {
    fn trusted(&self) -> Trusted<<TrivialPcs as Pcs<F, EF>>::Commitment> {
        Trusted::of(&self.checkpoint.com_wf, &self.com_kv).unwrap()
    }

    /// `com_Sq` as the verifier of queries derives it from `com_S_0`, shard 0's
    /// statistics with its own target at its sizes.
    fn stats(&self, t: &Queries) -> TrustedQueryStats<<TrivialPcs as Pcs<F, EF>>::Commitment> {
        let pcs = TrivialPcs;
        let (shard, stats) = shard0_stats(t);
        let com_s0 = prep::commit_stats(&pcs, &t.q.schema, shard, &stats).unwrap();
        let com_s0 = TrustedStats::of(&com_s0, t.q.schema.clone());
        let derived =
            TrustedQueryStats::derive(&pcs, &com_s0, shard, t.run.dims.K_tot, &stats).unwrap();
        assert_eq!(derived.stats().digest, self.com_sq.digest());
        derived
    }
}

/// Prove rows of a run from their model inputs or their raw rows, against `com_Wf`,
/// the exported cache and `com_Sq`, and verify them as a verifier of queries which
/// trusts the checkpoint; the logits are the export's, and the cost sheet counts one
/// exponential lookup per pair.
fn prove_rows(t: &Queries, s: &Setup, rows: &[usize], raw: bool) {
    let pcs = TrivialPcs;
    let f = &t.params.f;
    let settings = Settings::default();
    let start = Instant::now();
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, proof, report) = taco::prove_queries(
        &pcs,
        f,
        &s.checkpoint.com_wf,
        &s.com_kv,
        raw.then_some(&s.com_sq),
        &t.view,
        rows,
        &settings,
        &mut tp,
    )
    .unwrap();
    let n_out = f.arch.n_out;
    for (q, &row) in queries.iter().zip(rows) {
        assert_eq!(
            q.logits.data[..],
            t.run.logits.data[row * n_out..(row + 1) * n_out]
        );
        assert_eq!(q.dims.n, t.run.dims.K_tot);
    }
    let mut tv = new_transcript(b"zktfm-query");
    let stats = s.stats(t);
    let verdict = taco::verify_queries(
        &pcs,
        f,
        &TrustedCheckpoint::of(&s.checkpoint),
        &s.trusted(),
        raw.then_some(&stats),
        &queries,
        &settings,
        &proof,
        &mut tv,
    );
    verdict.unwrap_or_else(|e| panic!("{} rows {rows:?} raw {raw}: {e}", t.run.name));
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );
    let a = &f.arch;
    let (n, c) = (t.run.dims.K_tot, t.run.dims.C);
    let pairs = (a.L - 1) * a.H * (c * c + c * n) + a.H * (c + n);
    let graph = tabpfn::graph_from(f, queries[0].dims, raw, &settings).unwrap();
    assert_eq!(Counts::of(&graph).pairs as usize, pairs, "{}", t.run.name);
    eprintln!(
        "{} rows {rows:?}{}: K_tot = {n}, C = {c}, {pairs} pairs per row, prover {:.2?}, total {:.2?}",
        t.run.name,
        if raw { " from the raw rows" } else { "" },
        report.prove,
        start.elapsed()
    );
}

/// The queries of the small case, one row and a batch of two, from the model inputs
/// and from the raw rows.
#[test]
#[ignore]
fn small_case_queries() {
    let Some(dir) = exports() else { return };
    let t = queries(&dir, SMALL_CASE);
    let s = setup(&t);
    for raw in [false, true] {
        prove_rows(&t, &s, &[0], raw);
        prove_rows(&t, &s, &[1, 7], raw);
    }
}

/// The queries of every run of the export, the first and the last row of each, from
/// the model inputs and from the raw rows.
#[test]
#[ignore]
fn every_run_queries() {
    let Some(dir) = exports() else { return };
    for name in RUNS {
        let t = queries(&dir, name);
        let s = setup(&t);
        let last = t.run.dims.M - 1;
        for raw in [false, true] {
            prove_rows(&t, &s, &[0], raw);
            prove_rows(&t, &s, &[last], raw);
        }
    }
}

// -------------------------------------------------------------------------------------
// soundness
// -------------------------------------------------------------------------------------

/// Refused at `relation`.
/// Whether a proof is rejected at a relation, or at one of several separated by
/// ` | ` when the change breaks more than one and the first instance the verifier
/// reaches is a matter of the order of its tables.
fn rejected_at(result: &Result<(), TabpfnError>, relation: &str) -> bool {
    matches!(result, Err(TabpfnError::Gkr(GkrError::Rejected(m)))
        if relation.split(" | ").any(|r| m.starts_with(r)))
}

/// The forger's own statement: its logits are those its witness implies.
fn forged_query(graph: &Graph, query: &Query, witness: &Witness) -> Query {
    let values = evaluate(graph, &witness.values, false, &mut CostSheet::default()).unwrap();
    let out = &values[graph.outputs[0]];
    let logits: Vec<i64> = out
        .to_tensor()
        .values()
        .into_iter()
        .map(|v| unembed(v).unwrap())
        .collect();
    Query {
        logits: IntTensor::new(vec![logits.len()], logits),
        ..query.clone()
    }
}

/// The verdict on a proof of a complete witness of a query of the small case, against
/// `com_Wf`, the exported cache and, from a raw row, `com_Sq`.
fn verdict(
    t: &Queries,
    s: &Setup,
    graph: &Graph,
    query: &Query,
    witness: &Witness,
) -> Result<(), TabpfnError> {
    let pcs = TrivialPcs;
    let f = &t.params.f;
    let settings = Settings::default();
    let com_wf = &s.checkpoint.com_wf;
    let mut tp = new_transcript(b"zktfm-query");
    let mut tv = new_transcript(b"zktfm-query");
    let stats = s.stats(t);
    let proof = if query.raw.is_some() {
        tabpfn::prove_raw_witnesses(
            &pcs,
            com_wf,
            &s.com_kv,
            &s.com_sq,
            graph,
            &[witness],
            &mut tp,
        )?
        .0
    } else {
        tabpfn::prove_witness(&pcs, com_wf, &s.com_kv, graph, witness, &mut tp)?.0
    };
    taco::verify_queries(
        &pcs,
        f,
        &TrustedCheckpoint::of(&s.checkpoint),
        &s.trusted(),
        query.raw.is_some().then_some(&stats),
        std::slice::from_ref(query),
        &settings,
        &proof,
        &mut tv,
    )
}

/// The quotients of a linear layer which a GELU reads, in the predictor of a query.
const GELU_INPUTS: [&str; 2] = ["block0.mlp.in", "head.in"];

/// The classes of advice of a query from its model inputs and the relation which
/// rejects a change of one, those of `mutations_are_rejected` in `tests/tabpfn.rs`
/// (`tabpfn.md`, Acceptance).
const CLASSES: [(&str, &str); 45] = [
    ("embed.features", "zero-check embed.features:rescale"),
    ("embed.target.rem", "zero-check embed.target:rescale"),
    ("block0.feature.q", "lookup exp"),
    (
        "block0.feature.v.rem",
        "zero-check block0.feature.v:rescale",
    ),
    ("block0.feature.max", "lookup exp"),
    ("block0.feature.e", "lookup exp"),
    ("block0.feature.exp.rem", "lookup exp"),
    // σ = 1 on a pair within the table breaks the lookup of (ι, e, σ) and makes
    // σ · (h − 2^16) negative, which its range check rejects.
    ("block0.feature.beyond", "lookup exp | lookup range"),
    ("block0.feature.y", "zero-check block0.feature.div"),
    ("block0.feature.div.rem", "zero-check block0.feature.div"),
    ("block0.norm1.mean", "zero-check block0.norm1.mean"),
    ("block0.norm1.mean.rem", "zero-check block0.norm1.mean"),
    ("block0.norm1.var", "zero-check block0.norm1.var"),
    ("block0.norm1.var.rem", "zero-check block0.norm1.var"),
    ("block0.norm1.exp", "lookup lnpow"),
    ("block0.norm1.pow.a", "lookup lnpow"),
    ("block0.norm1.pow.c", "lookup lnpow"),
    ("block0.norm1.pow.f", "lookup lnpow"),
    ("block0.norm1.mantissa", "zero-check block0.norm1.mantissa"),
    // One more than a remainder at the top of [0, 2^c) is rejected by the range check
    // of 2^c − 1 − ρ, of the 20 bits of `S_MAX`.
    ("block0.norm1.mantissa.rem", "lookup range20"),
    ("block0.norm1.rsqrt", "lookup range"),
    ("block0.norm1", "zero-check block0.norm1:rescale"),
    ("block0.norm1.rem", "zero-check block0.norm1:rescale"),
    ("block0.item.q", "lookup exp"),
    ("block0.item.test.max", "lookup exp"),
    ("block0.item.test.e", "lookup exp"),
    ("block0.item.test.exp.rem", "lookup exp"),
    ("block0.item.test.beyond", "lookup exp | lookup range"),
    ("block0.item.test.y", "zero-check block0.item.test.div"),
    (
        "block0.item.test.div.rem",
        "zero-check block0.item.test.div",
    ),
    ("block0.mlp.in.rem", "zero-check block0.mlp.in:rescale"),
    ("block0.mlp.gelu", "lookup gelu"),
    ("block0.mlp.out.rem", "zero-check block0.mlp.out:rescale"),
    ("block11.feature.max", "lookup exp"),
    ("block11.item.test.e", "lookup exp"),
    ("block11.norm3", "zero-check block11.norm3:rescale"),
    ("head.gelu", "lookup gelu"),
    ("head.out", "zero-check head.out:rescale"),
    ("block0.feature.k", "lookup exp"),
    (
        "block0.feature.out",
        "zero-check block0.feature.out:rescale",
    ),
    ("block0.item.out", "zero-check block0.item.out:rescale"),
    // The quotients which enter a GELU, `block0.mlp.in` and `head.in`, are mutated at
    // positions chosen in the witness (`GELU_INPUTS`): which relation rejects depends on
    // the value.
    ("head.in.rem", "zero-check head.in:rescale"),
    ("head.out.rem", "zero-check head.out:rescale"),
    // The attention output of block 4, the site O3 clamps (`t0.md`, Table 7).
    ("block4.item.test.y", "zero-check block4.item.test.div"),
    (
        "block4.item.test.div.rem",
        "zero-check block4.item.test.div",
    ),
];

/// The selectors of the proven clamp of the attention output of block 4.
const CLIP: [&str; 2] = ["block4.item.test.y.clip.hi", "block4.item.test.y.clip.lo"];

/// One mutation per class of advice of the query graph of the small case, from its
/// model inputs and from its raw row, the limbs and multiplicities forged from it so
/// that only the relations which bind the changed tensor fail, rejected at the
/// relation expected; with the classes of the review of M5, the select of a pair
/// beyond the table set to 0, a limb, a multiplicity, and the classes of the raw
/// row's preprocessing of M9.
#[test]
#[ignore]
fn mutations_are_rejected() {
    let Some(dir) = exports() else { return };
    let t = queries(&dir, SMALL_CASE);
    let s = setup(&t);
    let f = &t.params.f;
    let settings = Settings::default();
    let mut failures = Vec::new();
    let mut count = 0;
    for raw in [false, true] {
        let query = if raw {
            Query::raw_of_run(f, &t.view, 0).unwrap()
        } else {
            Query::of_run(f, &t.view, 0).unwrap()
        };
        let graph = tabpfn::graph_from(f, query.dims, raw, &settings).unwrap();
        let (given, _) = row_witness(&graph, f, &t.view, 0, &settings.policy).unwrap();
        let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        assert_eq!(forge(&graph, &given).values, honest.values);
        verdict(&t, &s, &graph, &query, &honest).unwrap();
        let mut mutate = |name: &str, at: usize, delta: F, relation: &str| {
            let bad = forge(&graph, &given.mutated(name, at, delta).unwrap());
            let q = forged_query(&graph, &query, &bad);
            let result = verdict(&t, &s, &graph, &q, &bad);
            count += 1;
            if !rejected_at(&result, relation) {
                failures.push(format!(
                    "raw {raw}, {name} at {at} by {delta}: expected {relation}, got {result:?}"
                ));
            }
        };
        for (name, relation) in CLASSES {
            mutate(name, first_real(&graph, name), F::ONE, relation);
        }
        // A quotient q which enters a GELU, raised by one. Where GELU(q + 1) is not
        // GELU(q), the pair (q + 1, GELU(q)) is no row of the table and the lookup
        // rejects. Where GELU is flat at q, the lookup holds and the rescale of the
        // linear layer rejects. Both positions are found in the witness, so that the
        // test does not rest on the values of one export: the first quotient of
        // `block0.mlp.in` sat where GELU steps in the exports of the CPU draws and
        // where it is flat in those of the CUDA draws. A site must have a position
        // where GELU steps; a flat one is mutated where there is one.
        let bound = f.tables.gelu.bound.unwrap();
        let gelu = |x: i64| usize::try_from(x + bound).ok().and_then(|i| f.gelu.get(i));
        for site in GELU_INPUTS {
            let values = given.values[site].to_vec();
            let mask = graph.node(site).unwrap().layout.mask_table::<F>();
            let flat = |x: usize| {
                let q = unembed(values[x]).unwrap();
                gelu(q).zip(gelu(q + 1)).map(|(a, b)| a == b)
            };
            let real = || (0..values.len()).filter(|&x| !mask[x].is_zero());
            let step = real()
                .find(|&x| flat(x) == Some(false))
                .unwrap_or_else(|| panic!("no quotient of {site} where GELU steps"));
            mutate(site, step, F::ONE, "lookup gelu");
            if let Some(level) = real().find(|&x| flat(x) == Some(true)) {
                mutate(site, level, F::ONE, &format!("zero-check {site}:rescale"));
            }
        }
        // The select of a pair beyond the table set to 0: the index is then past the
        // table, which the lookup of the exponential rejects.
        let name = "block0.item.test.beyond";
        let sigma = given.values[name].to_vec();
        let mask = graph.node(name).unwrap().layout.mask_table::<F>();
        if let Some(beyond) = (0..sigma.len()).find(|&x| !mask[x].is_zero() && sigma[x] == F::ONE) {
            mutate(name, beyond, F::NEG_ONE, "lookup exp");
        } else {
            eprintln!("raw {raw}: no item pair of block 0 beyond the table");
        }
        if raw {
            for (name, relation) in [
                ("prep.q", "zero-check prep.div"),
                ("prep.div.rem", "zero-check prep.div"),
                ("prep.x", "zero-check prep.clamp"),
                ("prep.over", "zero-check prep.clamp"),
                ("prep.under", "zero-check prep.clamp"),
            ] {
                mutate(name, first_real(&graph, name), F::ONE, relation);
            }
        }
        // A limb, changed below the top of its range, fails its recomposition only,
        // and a multiplicity its instance.
        let forged = forge(&graph, &given);
        let limb = graph
            .nodes
            .iter()
            .find(|n| matches!(n.kind, Kind::Limb { .. }))
            .unwrap();
        let Kind::Limb { of, check, k } = limb.kind else {
            unreachable!()
        };
        let top = (1u64 << check.width(k)) - 1;
        let mask = limb.layout.mask_table::<F>();
        let index = (0..mask.len())
            .find(|&x| {
                !mask[x].is_zero() && forged.values[&limb.name].at(x).as_canonical_u64() < top
            })
            .unwrap();
        let bad = forge(&graph, &forged.mutated(&limb.name, index, F::ONE).unwrap());
        let result = verdict(&t, &s, &graph, &query, &bad);
        let relation = format!("zero-check {}:recompose", graph.nodes[of].name);
        count += 1;
        if !rejected_at(&result, &relation) {
            failures.push(format!(
                "raw {raw}, {}: expected {relation}, got {result:?}",
                limb.name
            ));
        }
        let mult = graph
            .nodes
            .iter()
            .find(|n| matches!(n.kind, Kind::Multiplicity { .. }) && n.name.starts_with("exp"))
            .unwrap();
        let bad = forged.mutated(&mult.name, 0, F::ONE).unwrap();
        let result = verdict(&t, &s, &graph, &query, &bad);
        count += 1;
        if !rejected_at(&result, "lookup exp") {
            failures.push(format!(
                "raw {raw}, {}: expected lookup exp, got {result:?}",
                mult.name
            ));
        }
    }
    // The clamp of O3 at work: on a row of the small case whose attention output of
    // block 4 clips, a set selector unset, and an unset one set, are rejected at the
    // lookup of the clamp's table.
    let graph = tabpfn::graph(f, QueryDims { n: 5, g: 11 }, &settings).unwrap();
    let clipped = (0..t.run.dims.M).find_map(|row| {
        let (given, _) = row_witness(&graph, f, &t.view, row, &settings.policy).unwrap();
        let at = CLIP.iter().find_map(|n| {
            let at = given.values[*n].to_vec().iter().position(|v| v.is_one())?;
            Some((*n, at))
        })?;
        Some((row, given, at))
    });
    let (row, given, (set, at)) = clipped.expect("a row whose attention of block 4 clips");
    let query = Query::of_run(f, &t.view, row).unwrap();
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    verdict(&t, &s, &graph, &query, &honest).unwrap();
    let unset = CLIP.into_iter().find(|n| *n != set).unwrap();
    let off = first_real(&graph, unset);
    assert!(given.values[unset].at(off).is_zero());
    for (name, at, delta) in [(set, at, F::NEG_ONE), (unset, off, F::ONE)] {
        let bad = forge(&graph, &given.mutated(name, at, delta).unwrap());
        let q = forged_query(&graph, &query, &bad);
        let result = verdict(&t, &s, &graph, &q, &bad);
        count += 1;
        if !rejected_at(&result, "lookup clip") {
            failures.push(format!(
                "row {row}, {name} at {at} by {delta}: expected lookup clip, got {result:?}"
            ));
        }
    }
    eprintln!(
        "{count} mutations, the clamp of block 4 on row {row}; {} not rejected as expected",
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The logits the model gives row 0 of a run of queries.
fn model_logits(f: &Params, run: &Run, row: usize) -> IntTensor {
    let mut sink = NullSink;
    let mut ops = Ops::new(f, &mut sink).unwrap();
    let cache = Cache {
        keys: run.cache_keys.clone(),
        values: run.cache_values.clone(),
    };
    let x = run.test_features.slice(0, row, row + 1);
    let y = run.test_targets.slice(0, row, row + 1);
    phase_b(&mut ops, &cache, &x, &y).unwrap()
}

/// What binds a query of TACO besides its advice: its statistics, its weights and its
/// cache.
///
/// The statistics of a raw query are `com_Sq`'s, at the sizes of the queries
/// (N = `K_tot`). Three provers which commit to other statistics are rejected by a
/// verifier which trusts `com_Sq`:
/// 1. a `com_Sq` with shard 0's own target ⌈Σy/n⌉ = 1 in place of 0, i.e. the
///    statistics which `TacoRun::query_prep` gave before T2, the model run with that
///    target. The commitment differs from `com_Sq`'s, and so does the proof's;
/// 2. the true `com_S_0`, shard 0's statistics with that target at shard 0's sizes
///    (N = 16), with the same witness;
/// 3. `com_Sq`'s own statistics committed at shard 0's sizes: the same tensor, so the
///    same commitment under the trivial scheme, and another digest, with the honest
///    witness. This is the case which fails if the transcript stops observing the
///    digest of `com_S` (`observe_digests`): the commitment alone, which the graph
///    prover observes, is the trusted one. The statement it proves is true, so the
///    observation is no condition of soundness here; it binds a proof to the sizes and
///    the schema of the statistics it was made under, as the digests of `com_W` and
///    `com_KV` do.
///
/// The same witness of case 1 proven against `com_Sq` is rejected at the opening of
/// the statistics. The weights are `com_Wf`'s: TabPFN v2's checkpoint, or `com_Wg`, in
/// its place is refused. The cache is the predictor's: one key changed is rejected at
/// the opening of `com_KV`.
#[test]
#[ignore]
fn stats_weights_and_cache_are_bound() {
    let Some(dir) = exports() else { return };
    let t = queries(&dir, SMALL_CASE);
    let s = setup(&t);
    let pcs = TrivialPcs;
    let f = &t.params.f;
    let settings = Settings::default();
    let n_out = f.arch.n_out;
    let row = 0;
    let n0 = t.run.shards[0].meta.n;
    let shard0 = QueryDims {
        n: n0,
        g: t.run.dims.G,
    };
    let trusted_stats = s.stats(&t);
    let refused_by_com_sq =
        |com_s: &Commitments<TrivialPcs>, graph: &Graph, query: &Query, w: &Witness| {
            let mut tp = new_transcript(b"zktfm-query");
            let (proof, _) = tabpfn::prove_raw_witnesses(
                &pcs,
                &s.checkpoint.com_wf,
                &s.com_kv,
                com_s,
                graph,
                &[w],
                &mut tp,
            )
            .unwrap();
            let mut tv = new_transcript(b"zktfm-query");
            taco::verify_queries(
                &pcs,
                f,
                &TrustedCheckpoint::of(&s.checkpoint),
                &s.trusted(),
                Some(&trusted_stats),
                std::slice::from_ref(query),
                &settings,
                &proof,
                &mut tv,
            )
        };

    // The witness of a query under shard 0's own target, 1, in place of the query's, 0.
    let mut target1 = t.q.clone();
    target1.stats = Stats {
        test_target: t.run.shards[0].prep.test_target,
        ..target1.stats
    };
    assert_eq!(target1.stats.test_target, 1);
    let mut other = query_run(&t.run, &target1).unwrap();
    for row in other.test_targets.data.chunks_mut(2) {
        row[0] = 1 << f.formats.stream_frac_bits;
    }
    let logits = model_logits(f, &other, row);
    assert_ne!(logits.data[..], t.run.logits.data[..n_out]);
    other.logits.data[..n_out].copy_from_slice(&logits.data);
    let query = Query::raw_of_run(f, &other, row).unwrap();
    let graph = tabpfn::graph_from(f, query.dims, true, &settings).unwrap();
    let (given, _) = row_witness(&graph, f, &other, row, &settings.policy).unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();

    // 1. A com_Sq of target 1.
    let com_sq1: Commitments<TrivialPcs> = commit_query_stats(&pcs, &other, &target1).unwrap();
    assert_ne!(com_sq1.commitment(), s.com_sq.commitment());
    let refused = refused_by_com_sq(&com_sq1, &graph, &query, &w);
    eprintln!("1. a com_Sq of target 1: {refused:?}");
    assert!(matches!(
        &refused,
        Err(TabpfnError::Gkr(GkrError::Rejected(_)))
    ));
    // It verifies against itself as the trusted statistics: the target is what tells
    // the two commitments apart.
    let mut tp = new_transcript(b"zktfm-query");
    let (proof, _) = tabpfn::prove_raw_witnesses(
        &pcs,
        &s.checkpoint.com_wf,
        &s.com_kv,
        &com_sq1,
        &graph,
        &[&w],
        &mut tp,
    )
    .unwrap();
    let mut tv = new_transcript(b"zktfm-query");
    taco::verify_queries(
        &pcs,
        f,
        &TrustedCheckpoint::of(&s.checkpoint),
        &s.trusted(),
        Some(&TrustedQueryStats::unchecked(TrustedStats::of(
            &com_sq1,
            target1.schema.clone(),
        ))),
        std::slice::from_ref(&query),
        &settings,
        &proof,
        &mut tv,
    )
    .unwrap();

    // 2. The true com_S_0: shard 0's statistics, target 1, at shard 0's sizes.
    let com_s0: Commitments<TrivialPcs> =
        prep::commit_stats(&pcs, &target1.schema, shard0, &target1.stats).unwrap();
    let refused = refused_by_com_sq(&com_s0, &graph, &query, &w);
    eprintln!("2. com_S_0: {refused:?}");
    assert!(matches!(
        &refused,
        Err(TabpfnError::Gkr(GkrError::Rejected(_)))
    ));

    // 3. com_Sq's statistics at shard 0's sizes, with the honest witness: the same
    // commitment, another digest.
    let com_sq_at_n0: Commitments<TrivialPcs> =
        prep::commit_stats(&pcs, &t.q.schema, shard0, &t.q.stats).unwrap();
    assert_eq!(com_sq_at_n0.commitment(), s.com_sq.commitment());
    assert_ne!(com_sq_at_n0.digest(), s.com_sq.digest());
    let honest_query = Query::raw_of_run(f, &t.view, row).unwrap();
    let (given, _) = row_witness(&graph, f, &t.view, row, &settings.policy).unwrap();
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    assert!(refused_by_com_sq(&s.com_sq, &graph, &honest_query, &honest).is_ok());
    let refused = refused_by_com_sq(&com_sq_at_n0, &graph, &honest_query, &honest);
    eprintln!("3. com_Sq's commitment under shard 0's sizes: {refused:?}");
    assert!(matches!(
        &refused,
        Err(TabpfnError::Gkr(GkrError::Rejected(_)))
    ));

    // The witness of target 1 against com_Sq, at the opening of the statistics.
    let result = verdict(&t, &s, &graph, &query, &w);
    eprintln!("the witness of target 1 against com_Sq: {result:?}");
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().starts_with("rejected: stats")),
        "{result:?}"
    );

    // Weights other than com_Wf's: TabPFN v2's checkpoint under the same configuration
    // hash, and com_Wg.
    let checkpoint = TrustedCheckpoint::of(&s.checkpoint);
    let v2_path = export_dir_v2().join("params.safetensors");
    if v2_path.exists() {
        let v2 = Params::load(&v2_path).unwrap();
        assert_eq!(v2.config_hash, f.config_hash);
        let com_w = zktfm::tabpfn::commit_params(&pcs, &v2).unwrap();
        assert!(checkpoint.check_com_wf(&v2, &ComW::of(&com_w)).is_err());
        assert!(checkpoint.check_com_wf(f, &ComW::of(&com_w)).is_err());
    }
    assert!(
        checkpoint
            .check_com_wf(f, &ComW::of(&s.checkpoint.com_wg))
            .is_err()
    );

    // A key of the predictor's cache in block 3.
    let mut other = t.view.clone();
    other.cache_keys[3].data[5] += 1 << 6;
    let logits = model_logits(f, &other, row);
    other.logits.data[..n_out].copy_from_slice(&logits.data);
    let query = Query::of_run(f, &other, row).unwrap();
    let graph = tabpfn::graph(f, query.dims, &settings).unwrap();
    let (given, _) = row_witness(&graph, f, &other, row, &settings.policy).unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let result = verdict(&t, &s, &graph, &query, &w);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().starts_with("rejected: cache")),
        "{result:?}"
    );
}

/// Shard 0's sizes and the statistics `com_S_0` commits to: those of the queries with
/// the M9 test target.
fn shard0_stats(t: &Queries) -> (QueryDims, Stats) {
    let shard = QueryDims {
        n: t.run.shards[0].meta.n,
        g: t.run.dims.G,
    };
    let stats = Stats {
        test_target: t.run.shards[0].prep.test_target,
        ..t.q.stats.clone()
    };
    (shard, stats)
}

/// The verifier of queries derives `com_Sq` from the accepted `com_S_0` and the
/// statistics in the clear, under the trivial commitment and WHIR: the honest
/// statistics give the prover's `com_Sq`, and forged ones, a `com_S_0` of other
/// statistics, the statistics of the queries themselves (target 0) and other sizes are
/// refused.
#[test]
fn query_stats_derive_from_com_s0() {
    let Some(dir) = exports() else { return };
    let t = queries(&dir, SMALL_CASE);
    fn check<P: Pcs<F, EF>>(pcs: &P, t: &Queries)
    where
        P::Commitment: PartialEq,
    {
        let (shard, stats) = shard0_stats(t);
        let k = t.run.dims.K_tot;
        let schema = &t.q.schema;
        let com_s0 = prep::commit_stats(pcs, schema, shard, &stats).unwrap();
        let trusted = TrustedStats::of(&com_s0, schema.clone());
        let derived = TrustedQueryStats::derive(pcs, &trusted, shard, k, &stats).unwrap();
        let prover = commit_query_stats(pcs, &t.view, &t.q).unwrap();
        assert_eq!(derived.stats().digest, prover.digest());
        assert!(derived.stats().com_s == *prover.commitment());

        let refused = |stats: &Stats, shard: QueryDims, trusted: &TrustedStats<P::Commitment>| {
            matches!(
                TrustedQueryStats::derive(pcs, trusted, shard, k, stats),
                Err(TabpfnError::Statement(_))
            )
        };
        // 1. A mean moved by one unit.
        let mut forged = stats.clone();
        forged.mean.data[0] += 1;
        assert!(refused(&forged, shard, &trusted));
        // 2. A divisor doubled.
        let mut forged = stats.clone();
        forged.divisor.data[0] *= 2;
        assert!(refused(&forged, shard, &trusted));
        // 3. An imputed value moved.
        let mut forged = stats.clone();
        forged.impute.data[0] += 1;
        assert!(refused(&forged, shard, &trusted));
        // 4. The statistics of the queries, target 0, in place of com_S_0's.
        assert!(refused(&t.q.stats, shard, &trusted));
        // 5. The honest statistics at other sizes.
        let other = QueryDims {
            n: shard.n + 1,
            ..shard
        };
        assert!(refused(&stats, other, &trusted));
        // 6. A com_S_0 of other statistics, which the honest ones do not open.
        let mut moved = stats.clone();
        moved.mean.data[0] += 1;
        let com_other = prep::commit_stats(pcs, schema, shard, &moved).unwrap();
        assert!(refused(
            &stats,
            shard,
            &TrustedStats::of(&com_other, schema.clone())
        ));
    }
    check(&TrivialPcs, &t);
    check(&zktfm::pcs::WhirPcs::default(), &t);
}
