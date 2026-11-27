//! The online phase of milestone M5 (`docs/tabpfn.md`): the proof of a query, one
//! test row of an exported v2 run, against the committed parameters and the
//! committed cache of its training set. The small case is proven in `cargo test`;
//! the six evaluation runs, the mutation of every class of advice and the binding of
//! the cache and the parameters are `#[ignore]` and run with
//! `cargo test --release --test tabpfn -- --ignored`.

use std::collections::BTreeMap;
use std::path::Path;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use zktfm::gkr::{CostSheet, GkrError, Graph, Kind, Witness, complete, evaluate};
use zktfm::logup::Grouping;
use zktfm::model::export::export_dir_v2;
use zktfm::model::{Cache, IntTensor, NullSink, Ops, Params, Run, phase_b};
use zktfm::pcs::{TrivialPcs, WhirPcs};
use zktfm::poly::{EF, Evals, F, unembed};
use zktfm::sumcheck::{Transcript, new_transcript};
use zktfm::tabpfn::bounds::{FIELD_BITS, bounds};
use zktfm::tabpfn::setup::{CLIP_BITS, VARIANCE_BITS};
use zktfm::tabpfn::{
    self, Commitments, Query, QueryDims, QueryGraph, Settings, TabpfnError, Trusted, cache_tensor,
    com_w_digest, commit_cache, commit_params, row_witness,
};

mod common;
use common::{first_real, forge, holds, worst_case_holds};

const SMALL: &str = "small_segment_N40";
const RUNS: [&str; 6] = [
    "phoneme_s0_N128",
    "cmc_s0_N128",
    "PhishingWebsites_s0_N128",
    "cmc_s0_N1024",
    "pendigits_s0_N1024",
    "PhishingWebsites_s0_N1024",
];

fn load(run: &str) -> Option<(Params, Run)> {
    let dir = export_dir_v2();
    let params_path = dir.join("params.safetensors");
    let run_path = dir.join(format!("run_{run}.safetensors"));
    if !Path::new(&params_path).exists() || !Path::new(&run_path).exists() {
        eprintln!("skipping: no v2 export of {run} in {}", dir.display());
        return None;
    }
    let params = Params::load(&params_path).unwrap();
    let run = Run::load(&run_path).unwrap();
    run.check_against(&params).unwrap();
    Some((params, run))
}

struct Setup {
    com_w: Commitments<TrivialPcs>,
    com_kv: Commitments<TrivialPcs>,
}

fn setup(params: &Params, run: &Run) -> Setup {
    let pcs = TrivialPcs;
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    Setup {
        com_w: commit_params(&pcs, params).unwrap(),
        com_kv: commit_cache(&pcs, cache).unwrap(),
    }
}

/// The verifier's verdict on a proof of `witness` for `query`, the prover holding the
/// setup's commitments; the transcripts end in the same state on acceptance.
fn run_query(
    params: &Params,
    s: &Setup,
    graph: &Graph,
    settings: &Settings,
    query: &Query,
    witness: &Witness,
) -> Result<(), TabpfnError> {
    let pcs = TrivialPcs;
    let mut tp = new_transcript(b"zktfm-query");
    let (proof, _) = tabpfn::prove_witness(&pcs, &s.com_w, &s.com_kv, graph, witness, &mut tp)?;
    let mut tv = new_transcript(b"zktfm-query");
    let trusted = Trusted::of(&s.com_w, &s.com_kv)?;
    tabpfn::verify(&pcs, params, &trusted, query, settings, &proof, &mut tv)?;
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );
    Ok(())
}

/// Prove and verify row `row` of a run through `tabpfn::prove`, and check the
/// statement's logits against the export.
fn prove_row(params: &Params, run: &Run, s: &Setup, row: usize, settings: &Settings) {
    let pcs = TrivialPcs;
    let mut tp = new_transcript(b"zktfm-query");
    let (query, proof, report) = tabpfn::prove(
        &pcs, params, &s.com_w, &s.com_kv, run, row, settings, &mut tp,
    )
    .unwrap();
    let n_out = params.arch.n_out;
    assert_eq!(
        query.logits.data[..],
        run.logits.data[row * n_out..(row + 1) * n_out]
    );
    let mut tv = new_transcript(b"zktfm-query");
    let trusted = Trusted::of(&s.com_w, &s.com_kv).unwrap();
    tabpfn::verify(&pcs, params, &trusted, &query, settings, &proof, &mut tv)
        .unwrap_or_else(|e| panic!("{} row {row}: {e}", run.name));
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );
    // One exponential lookup per attention pair, one GELU lookup per hidden value,
    // one powers-of-two lookup per token of a LayerNorm and one selector lookup per
    // value of a proven clamp.
    let a = &params.arch;
    let (n, c) = (run.dims.N, run.dims.C);
    let pairs = (a.L - 1) * a.H * (c * c + c * n) + a.H * (c + n);
    let tokens = (a.L - 1) * c + 1;
    let gelu = tokens * a.X + a.X;
    let ln = 3 * tokens;
    let graph = tabpfn::graph(params, query.dims, settings).unwrap();
    let clamps: usize = graph
        .nodes
        .iter()
        .filter(|n| n.name.ends_with(".clip.u"))
        .map(|n| n.layout.real_sizes().iter().product::<usize>())
        .sum();
    let total = report.sheet.total();
    assert_eq!(
        total.lookups as usize,
        pairs + gelu + ln + clamps,
        "{}",
        run.name
    );
}

/// Row 0 of a run with every other model input at `1/k` of the edge of the input
/// clamp, which the verifier accepts, and its logits from the model; with the sites
/// whose clamp the model applies, and how many values each changes, and the largest
/// magnitude the model saw at each site before its clamp.
fn clipping_run(
    params: &Params,
    run: &Run,
    k: i64,
) -> (Run, Vec<(String, usize)>, BTreeMap<String, i64>) {
    let bits = params.clamp_bits["input.features:input"];
    let edge = ((1i64 << (bits - 1)) - 1) / k;
    let mut run = run.clone();
    let per_row = run.test_features.len() / run.dims.M;
    for v in run.test_features.data[..per_row].iter_mut().step_by(2) {
        *v = edge;
    }
    let cache = Cache {
        keys: run.cache_keys.clone(),
        values: run.cache_values.clone(),
    };
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink).unwrap();
    let logits = phase_b(
        &mut ops,
        &cache,
        &run.test_features.slice(0, 0, 1),
        &run.test_targets.slice(0, 0, 1),
    )
    .unwrap();
    let clipped = ops
        .stats
        .iter()
        .filter(|(_, s)| s.clips > 0)
        .map(|(key, s)| (key.clone(), s.clips))
        .collect();
    let widest = ops
        .stats
        .iter()
        .map(|(key, s)| (key.clone(), s.max_abs))
        .collect();
    let n_out = params.arch.n_out;
    run.logits.data[..n_out].copy_from_slice(&logits.data);
    (run, clipped, widest)
}

/// Whether a site has no proven clamp: a score, a sum or a LayerNorm output.
fn unproven(key: &str) -> bool {
    [":scores", ":add", ":layernorm"]
        .iter()
        .any(|op| key.ends_with(op))
}

/// The widths which calibration gave at two sites of block 0, and which the worst
/// case replaces (`model::widths`): the file of the export declares 29 bits for the
/// scores of the feature attention, and 36 bits bounded the variance of a LayerNorm.
const CALIBRATED_SCORES: u32 = 29;
const CALIBRATED_VARIANCE: u32 = 36;

/// Rows which the verifier accepts and on which values leave their calibrated
/// widths: row 0 of the small case with every other input at 16, 32 and 64 standard
/// deviations, i.e. at a quarter, a half and the whole of the edge of the input clamp
/// (`docs/clamps.md`, Table 1). Each has a witness, the model's, on which every
/// relation holds, and its logits are the model's.
///
/// At 16 standard deviations the model clamps the output projection of block 0's
/// feature attention, which the graph proves (`Arith::saturate`). From 32 on, the
/// scores of that attention exceed the 29 bits which the export calibrated, and the
/// row had no witness while the check of that site was sized by calibration. The
/// widths of the scores, the sums and the LayerNorm outputs are now the worst case of
/// their operands, which no input reaches, so that the model clamps nothing there.
/// A selector moved off the honest clamp, set or unset, breaks a check.
#[test]
fn clipping_row_relations() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let settings = Settings::default();
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let scores = "block0.feature:scores";
    let variance = |given: &Witness| -> u64 {
        graph
            .nodes
            .iter()
            .filter(|n| n.name.ends_with(".var") && n.name.contains(".norm"))
            .flat_map(|n| given.values[&n.name].to_vec())
            .map(|v| v.as_canonical_u64())
            .max()
            .unwrap()
    };
    for (k, beyond_scores) in [(4, false), (2, true), (1, true)] {
        let (edge, clipped, widest) = clipping_run(&params, &run, k);
        assert!(!clipped.is_empty(), "1/{k} of the edge clips nothing");
        assert!(
            clipped.iter().all(|(key, _)| !unproven(key)),
            "1/{k} of the edge: {clipped:?}"
        );
        assert_eq!(
            widest[scores] >= 1 << (CALIBRATED_SCORES - 1),
            beyond_scores,
            "1/{k} of the edge: scores of up to {}",
            widest[scores]
        );
        let query = Query::of_run(&params, &edge, 0).unwrap();
        let (given, logits) = row_witness(&graph, &params, &edge, 0, &settings.policy).unwrap();
        assert_eq!(logits.data, query.logits.data);
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        holds(&graph, &w).unwrap();
        let v = variance(&given);
        eprintln!(
            "1/{k} of the edge: clamped {clipped:?}, scores of {} bits, variance of {} bits",
            64 - widest[scores].leading_zeros() + 1,
            64 - v.leading_zeros()
        );
    }

    let (run, clipped, _) = clipping_run(&params, &run, 4);
    let keys: Vec<&str> = clipped.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["block0.feature.out:linear"]);
    let query = Query::of_run(&params, &run, 0).unwrap();
    let (given, logits) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    assert_eq!(logits.data, query.logits.data);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let (name, unset) = ("block0.feature.out.clip.hi", "block0.feature.q.clip.hi");
    let lo = "block0.feature.out.clip.lo";
    let set = [name, lo]
        .into_iter()
        .find_map(|n| {
            let at = given.values[n].to_vec().iter().position(|v| v.is_one())?;
            Some((n, at))
        })
        .expect("a selector of block0.feature.out is set");
    let at = first_real(&graph, unset);
    assert!(given.values[unset].at(at).is_zero());
    for (n, at, delta) in [(set.0, set.1, F::NEG_ONE), (unset, at, F::ONE)] {
        let bad = given.mutated(n, at, delta).unwrap();
        let rejected = complete(&graph, &bad, &mut CostSheet::default())
            .map_or(true, |w| holds(&graph, &w).is_err());
        assert!(rejected, "{n} moved by {delta} at {at}");
    }
}

/// The sites without a proven clamp, the scores, the sums and the LayerNorm outputs
/// and variances, hold the worst case of their operands (`common::worst_case_holds`),
/// so that every input the verifier accepts has a witness there. A width of the file,
/// which calibration gave, is refused when the graph is built.
#[test]
fn widths_hold_every_accepted_input() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    eprintln!("{}", worst_case_holds("TabPFN v2", &params, None));
    bounds(&params).unwrap();
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let s = Settings::default();
    for (key, bits) in [
        ("block0.feature:scores", CALIBRATED_SCORES),
        ("block0.mlp.residual:add", 22),
        ("block3.norm2:layernorm", 16),
        ("block3.norm2:layernorm", 18),
    ] {
        let mut calibrated = params.clone();
        calibrated.clamp_bits.insert(key.to_string(), bits);
        assert!(
            matches!(
                QueryGraph::build(&calibrated, dims, s.policy.clone(), s.limb_bits, s.grouping),
                Err(TabpfnError::Statement(m)) if m.contains("worst case")
            ),
            "{key} at {bits} bits"
        );
    }
}

/// The proven clamps reach every input the verifier accepts: on the worst input of
/// each linear layer, every row of weights against the bound of the layer's input,
/// and on the worst average of the values of each attention, the quotient is within
/// `2^(CLIP_BITS − 1)` times the range of its clamp. A layer reads a LayerNorm
/// output, below `√E · 2^f + 1 < 2^16` whatever its input, an attention output or a
/// GELU of the clamp of its site, a model input within the input clamp, or the
/// stream after the embedding, of at most its three clamped terms.
#[test]
fn clamps_reach_every_accepted_input() {
    let Some((params, _)) = load(SMALL) else {
        return;
    };
    let reach = 1i128 << (CLIP_BITS - 1);
    let clamp = |k: &str| params.clamp_bits[k];
    let range = |bits: u32| 1i128 << (bits - 1);
    let a = &params.arch;
    let layernorm = (a.E as f64).sqrt() * f64::from(1u32 << params.formats.stream_frac_bits) + 1.0;
    assert!(layernorm < 65536.0);
    let embed = range(clamp("embed.features:linear"))
        + range(clamp("embed.target:linear"))
        + params
            .column_embeddings
            .data
            .iter()
            .map(|v| i128::from(v.unsigned_abs()))
            .max()
            .unwrap();
    let attend = |blk: &str, part: &str| {
        let keys: Vec<String> = match part {
            "feature" => vec![format!("{blk}.feature:attend")],
            _ => vec![
                format!("{blk}.item.train:attend"),
                format!("{blk}.item.test:attend"),
            ],
        };
        keys.iter().map(|k| clamp(k)).max().unwrap()
    };
    for (site, layer) in &params.layers {
        let blk = site.split('.').next().unwrap();
        let input = match site.as_str() {
            "embed.features" => range(clamp("input.features:input")),
            "embed.target" => range(clamp("input.targets:input")),
            "head.out" => range(params.layers["head.in"].clamp_bits),
            s if s.starts_with("block0.feature.") && !s.ends_with(".out") => embed,
            s if s.ends_with("feature.out") => range(attend(blk, "feature")),
            s if s.ends_with("item.out") => range(attend(blk, "item")),
            s if s.ends_with("mlp.out") => {
                range(params.layers[&format!("{blk}.mlp.in")].clamp_bits)
            }
            _ => 1 << 16,
        };
        let n_in = layer.weight.shape[1];
        let worst = (0..layer.weight.shape[0])
            .map(|o| {
                let row: i128 = layer.weight.data[o * n_in..(o + 1) * n_in]
                    .iter()
                    .map(|w| i128::from(w.unsigned_abs()))
                    .sum();
                let bias = layer
                    .bias
                    .as_ref()
                    .map_or(0, |b| i128::from(b.data[o].unsigned_abs()));
                row * input + bias
            })
            .max()
            .unwrap();
        let q = (worst >> layer.shift) + 1;
        assert!(
            q < reach * range(layer.clamp_bits),
            "{site}: a quotient of {q} beyond the reach of its clamp"
        );
    }
    for blk in (0..a.L).map(|i| format!("block{i}")) {
        for (part, values) in [("feature", ".feature.v"), ("item", ".item.v")] {
            let v = range(params.layers[&format!("{blk}{values}")].clamp_bits);
            assert!(v < reach * range(attend(&blk, part)), "{blk} {part}");
        }
    }
}

/// A LayerNorm whose variance is beyond the 36 bits which bounded it under
/// calibration. No row of the small case reaches it through the exported weights,
/// whose variances stay below 2^35 with every input at the edge of its clamp, so the
/// output projection of block 0's MLP is made 64 times louder: its quotients are then
/// clamped at 22 bits on most lanes, by the proven clamp, and the third LayerNorm of
/// the block reads a sum whose variance is of more than 40 bits. The row has a
/// witness on which every relation holds, its logits are the model's, and the
/// variance, its exponent and their remainders are bound.
#[test]
fn wide_variance_relations() {
    let Some((params, mut run)) = load(SMALL) else {
        return;
    };
    let mut loud = params.clone();
    for w in &mut loud.layers.get_mut("block0.mlp.out").unwrap().weight.data {
        *w *= 64;
    }
    let logits = model_logits(&loud, &run, 0);
    run.logits.data[..logits.len()].copy_from_slice(&logits.data);
    let settings = Settings::default();
    let query = Query::of_run(&loud, &run, 0).unwrap();
    let graph = tabpfn::graph(&loud, query.dims, &settings).unwrap();
    let (given, logits) = row_witness(&graph, &loud, &run, 0, &settings.policy).unwrap();
    assert_eq!(logits.data, query.logits.data);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let site = "block0.norm3";
    let var = given.values[&format!("{site}.var")].to_vec();
    let (at, widest) = var
        .iter()
        .map(|v| v.as_canonical_u64())
        .enumerate()
        .max_by_key(|&(_, v)| v)
        .unwrap();
    eprintln!("{site}: a variance of {} bits", 64 - widest.leading_zeros());
    assert!((1 << 40..1 << VARIANCE_BITS).contains(&widest));
    assert!(widest >= 1 << CALIBRATED_VARIANCE);
    for part in ["var", "var.rem", "exp", "mantissa", "mantissa.rem", "rsqrt"] {
        let name = format!("{site}.{part}");
        for delta in [F::ONE, F::NEG_ONE] {
            let bad = given.mutated(&name, at, delta).unwrap();
            let rejected = complete(&graph, &bad, &mut CostSheet::default())
                .map_or(true, |w| holds(&graph, &w).is_err());
            assert!(rejected, "{name} moved by {delta} at {at}");
        }
    }
}

/// The proofs of the rows of `clipping_row_relations` at a quarter of the edge of the
/// input clamp, where a proven clamp clips, and at the edge itself, 64 standard
/// deviations, where the scores and a variance leave their calibrated widths, verify.
#[test]
#[ignore]
fn clipping_row_query() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    for k in [4, 1] {
        let (run, clipped, _) = clipping_run(&params, &run, k);
        assert!(!clipped.is_empty());
        let s = setup(&params, &run);
        prove_row(&params, &run, &s, 0, &Settings::default());
    }
}

/// The query of the small case without its proof: the row's advice satisfies every
/// relation of the graph, checked directly, its logits are the export's, and a
/// changed exponential breaks its lookup. The proofs of the relations are those of the
/// toy of M4 in the same suite.
#[test]
fn small_case_query_relations() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let settings = Settings::default();
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let (given, logits) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    assert_eq!(logits.data, query.logits.data);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let name = "block0.item.test.e";
    let bad = given
        .mutated(name, first_real(&graph, name), F::ONE)
        .unwrap();
    assert!(complete(&graph, &bad, &mut CostSheet::default()).is_err());
}

/// The bounds of the exported checkpoint, from the widths of its parameters: every
/// rescale is below the field, and the embedding's addition has no range check in the
/// graph of a query. Wider column embeddings widen the bound of the stream after the
/// addition; a weight too wide for the field is refused when the graph is built.
#[test]
fn bounds_from_the_widths_of_the_checkpoint() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let b = bounds(&params).unwrap();
    let widest = b.linear.values().max().unwrap();
    eprintln!("widest rescale 2^{widest}, embedding 2^{}", b.embed);
    assert!(*widest < FIELD_BITS);
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let s = Settings::default();
    let build = |p: &Params| QueryGraph::build(p, dims, s.policy.clone(), s.limb_bits, s.grouping);
    let checked = build(&params)
        .unwrap()
        .sites
        .iter()
        .filter(|site| site.range && site.name.starts_with("embed:"))
        .count();
    assert_eq!(checked, 0);
    // A column embedding beyond the clamp of its input site, which the model would
    // clamp and the graph would not, is refused.
    let mut wide = params.clone();
    wide.column_embeddings.data[0] = 1 << 22;
    assert!(b.embed < 26);
    assert!(matches!(
        bounds(&wide),
        Err(TabpfnError::Statement(m)) if m.contains("column embeddings")
    ));
    eprintln!("widest LayerNorm relation 2^{}", b.layernorm);
    assert!(b.layernorm < FIELD_BITS);
    let mut too_wide = params.clone();
    too_wide
        .layers
        .get_mut("block0.mlp.out")
        .unwrap()
        .weight
        .data[0] = 1 << 38;
    assert!(bounds(&too_wide).is_err());
    assert!(matches!(
        build(&too_wide),
        Err(TabpfnError::Statement(m)) if m.contains("not below the field")
    ));
}

/// The query of the small case: the graph's statement holds the exported logits,
/// the proof verifies and the transcripts end in the same state.
#[test]
#[ignore]
fn small_case_query() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    prove_row(&params, &run, &s, 0, &Settings::default());
    // The digest of com_W follows from its commitments and the parameter file's
    // metadata, and moves with a calibrated clamp or a shift, which the graph reads.
    let commitments = s.com_w.commitments();
    let scheme = zktfm::pcs::Pcs::<F, EF>::describe(&TrivialPcs);
    let digest = |p: &Params| com_w_digest(&scheme, p, &commitments).unwrap();
    assert_eq!(digest(&params), s.com_w.digest());
    let mut other = params.clone();
    *other.clamp_bits.get_mut("block0.item.test:scores").unwrap() += 1;
    assert_ne!(digest(&other), s.com_w.digest());
    let mut other = params.clone();
    other.layers.get_mut("block0.mlp.in").unwrap().shift += 1;
    assert_ne!(digest(&other), s.com_w.digest());
}

/// A query of each of the six evaluation runs, the first and the last test row.
#[test]
#[ignore]
fn evaluation_runs() {
    for name in RUNS {
        let Some((params, run)) = load(name) else {
            continue;
        };
        let s = setup(&params, &run);
        for row in [0, run.dims.M - 1] {
            prove_row(&params, &run, &s, row, &Settings::default());
        }
    }
}

/// The quotients reduced through, a cut class, limbs of 16 bits and the other
/// groupings verify on the small case.
#[test]
#[ignore]
fn settings_verify() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    for settings in [
        Settings {
            policy: zktfm::gkr::CommitPolicy::reduced_quotients(),
            ..Settings::default()
        },
        Settings {
            policy: zktfm::gkr::CommitPolicy::default().with_cut("stream"),
            ..Settings::default()
        },
        Settings {
            limb_bits: 16,
            ..Settings::default()
        },
        Settings {
            grouping: Grouping::PerSite,
            ..Settings::default()
        },
        Settings {
            policy: zktfm::gkr::CommitPolicy::default().with_wide_exp(26, 64),
            ..Settings::default()
        },
    ] {
        prove_row(&params, &run, &s, 1, &settings);
    }
}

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

/// One mutation per class of advice of the query graph, the limbs and multiplicities
/// forged from it so that only the relations which bind the changed tensor fail,
/// rejected at the relation expected.
#[test]
#[ignore]
fn mutations_are_rejected() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    let settings = Settings::default();
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let (given, _) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    assert_eq!(forge(&graph, &given).values, honest.values);
    run_query(&params, &s, &graph, &settings, &query, &honest).unwrap();
    let expected = [
        // The stream's consumers are accumulators of committed quotients: the change
        // breaks its own rescale first.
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
        // The first token's remainder is at the top of its 12 bits, c = 12: one more
        // leaves [0, 2^c), which the range check of 2^c − 1 − ρ, of the 20 bits of
        // `S_MAX`, rejects.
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
        // The classes of the review of M5. A key moves the scores of every query:
        // the index of a pair leaves the table, and the part of a pair beyond the
        // table leaves the range check of its two limbs.
        ("block0.feature.k", "lookup exp | lookup range"),
        (
            "block0.feature.out",
            "zero-check block0.feature.out:rescale",
        ),
        ("block0.item.out", "zero-check block0.item.out:rescale"),
        ("block0.mlp.in", "lookup gelu"),
        ("head.in", "lookup gelu"),
        ("head.in.rem", "zero-check head.in:rescale"),
        ("head.out.rem", "zero-check head.out:rescale"),
    ];
    let mut failures = Vec::new();
    for (name, relation) in expected {
        let bad = forge(
            &graph,
            &given
                .mutated(name, first_real(&graph, name), F::ONE)
                .unwrap(),
        );
        let q = forged_query(&graph, &query, &bad);
        let result = run_query(&params, &s, &graph, &settings, &q, &bad);
        if !rejected_at(&result, relation) {
            failures.push(format!("{name}: expected {relation}, got {result:?}"));
        }
    }
    // The select of a pair beyond the table set to 0: the index is then past the
    // table, which the lookup of the exponential rejects.
    let name = "block0.item.test.beyond";
    let sigma = given.values[name].to_vec();
    let mask = graph.node(name).unwrap().layout.mask_table::<F>();
    let beyond = (0..sigma.len())
        .find(|&x| !mask[x].is_zero() && sigma[x] == F::ONE)
        .unwrap();
    let bad = forge(&graph, &given.mutated(name, beyond, F::NEG_ONE).unwrap());
    let q = forged_query(&graph, &query, &bad);
    let result = run_query(&params, &s, &graph, &settings, &q, &bad);
    if !rejected_at(&result, "lookup exp") {
        failures.push(format!(
            "{name} 1 to 0: expected lookup exp, got {result:?}"
        ));
    }
    // A limb, changed below the top of its range, fails its recomposition only, and
    // a multiplicity its instance.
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
        .find(|&x| !mask[x].is_zero() && forged.values[&limb.name].at(x).as_canonical_u64() < top)
        .unwrap();
    let bad = forge(&graph, &forged.mutated(&limb.name, index, F::ONE).unwrap());
    let result = run_query(&params, &s, &graph, &settings, &query, &bad);
    let relation = format!("zero-check {}:recompose", graph.nodes[of].name);
    if !rejected_at(&result, &relation) {
        failures.push(format!(
            "{}: expected {relation}, got {result:?}",
            limb.name
        ));
    }
    let mult = graph
        .nodes
        .iter()
        .find(|n| matches!(n.kind, Kind::Multiplicity { .. }) && n.name.starts_with("exp"))
        .unwrap();
    let bad = forged.mutated(&mult.name, 0, F::ONE).unwrap();
    let result = run_query(&params, &s, &graph, &settings, &query, &bad);
    if !rejected_at(&result, "lookup exp") {
        failures.push(format!(
            "{}: expected lookup exp, got {result:?}",
            mult.name
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The softmax under the wide table of the exponential (`CommitPolicy::wide_exp`): a
/// site has no select, and a change of its maximum, of an exponential or of a
/// remainder is rejected by the lookup of `(index, e)`, as is the exponential of a
/// pair beyond the table set to a non-zero value and that of a pair within it set to
/// zero. The sites are those whose indices, of the worst case of their scores, have
/// at most the 26 bits of a wide table; the feature attention of block 0, whose
/// indices have 27, keeps its select.
#[test]
#[ignore]
fn wide_exponential_mutations_are_rejected() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    let settings = Settings {
        policy: zktfm::gkr::CommitPolicy::default().with_wide_exp(26, 64),
        ..Settings::default()
    };
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let (given, _) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    run_query(&params, &s, &graph, &settings, &query, &honest).unwrap();
    for site in ["block3.feature", "block0.item.test", "block11.item.test"] {
        assert!(graph.id(&format!("{site}.beyond")).is_none(), "{site}");
    }
    assert!(graph.id("block0.feature.beyond").is_some());
    let mut failures = Vec::new();
    let mut check = |name: &str, bad: Witness| {
        let q = forged_query(&graph, &query, &bad);
        let result = run_query(&params, &s, &graph, &settings, &q, &bad);
        if !rejected_at(&result, "lookup expw") {
            failures.push(format!("{name}: expected lookup expw, got {result:?}"));
        }
    };
    for name in [
        "block3.feature.q",
        "block3.feature.k",
        "block3.feature.max",
        "block3.feature.e",
        "block3.feature.exp.rem",
        "block0.item.q",
        "block0.item.test.max",
        "block0.item.test.e",
        "block0.item.test.exp.rem",
        "block11.feature.max",
        "block11.item.test.e",
    ] {
        let at = first_real(&graph, name);
        check(
            name,
            forge(&graph, &given.mutated(name, at, F::ONE).unwrap()),
        );
    }
    // A pair beyond the table given the exponential of index 0, and a pair within it
    // given 0.
    let name = "block0.item.test.e";
    let e = given.values[name].to_vec();
    let mask = graph.node(name).unwrap().layout.mask_table::<F>();
    let real = |x: &usize| !mask[*x].is_zero();
    let top = F::from_u64(params.exp_body[0] as u64);
    if let Some(beyond) = (0..e.len()).filter(real).find(|&x| e[x].is_zero()) {
        check(
            "a pair beyond the table",
            forge(&graph, &given.mutated(name, beyond, top).unwrap()),
        );
    }
    let within = (0..e.len())
        .filter(real)
        .find(|&x| !e[x].is_zero())
        .unwrap();
    check(
        "a pair within the table",
        forge(&graph, &given.mutated(name, within, -e[within]).unwrap()),
    );
    // A multiplicity of the wide table.
    let mult = graph
        .nodes
        .iter()
        .find(|n| matches!(n.kind, Kind::Multiplicity { .. }) && n.name.starts_with("expw"))
        .unwrap();
    let forged = forge(&graph, &given);
    let bad = forged.mutated(&mult.name, 0, F::ONE).unwrap();
    let result = run_query(&params, &s, &graph, &settings, &query, &bad);
    if !rejected_at(&result, "lookup expw") {
        failures.push(format!(
            "{}: expected lookup expw, got {result:?}",
            mult.name
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The logits a model with these parameters and this cache gives the row.
fn model_logits(params: &Params, run: &Run, row: usize) -> IntTensor {
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink).unwrap();
    let cache = Cache {
        keys: run.cache_keys.clone(),
        values: run.cache_values.clone(),
    };
    let x = run.test_features.slice(0, row, row + 1);
    let t = run.test_targets.slice(0, row, row + 1);
    phase_b(&mut ops, &cache, &x, &t).unwrap()
}

/// A prover which runs the model on another cache, or on other parameters, and
/// satisfies every relation with the outputs these give, is rejected at the opening
/// of the cache against `com_KV`, or of the changed weight against `com_W`.
#[test]
#[ignore]
fn cache_and_parameters_are_bound() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    let settings = Settings::default();
    let row = 0;
    let dims = Query::of_run(&params, &run, row).unwrap().dims;
    let graph = tabpfn::graph(&params, dims, &settings).unwrap();
    let n_out = params.arch.n_out;

    // A key of a training row of block 3, read by the item attention.
    let mut other = run.clone();
    other.cache_keys[3].data[5] += 1 << 6;
    let logits = model_logits(&params, &other, row);
    other.logits.data[row * n_out..(row + 1) * n_out].copy_from_slice(&logits.data);
    let (given, _) = row_witness(&graph, &params, &other, row, &settings.policy).unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let query = Query::of_run(&params, &other, row).unwrap();
    let result = run_query(&params, &s, &graph, &settings, &query, &w);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().starts_with("rejected: cache")),
        "{result:?}"
    );
    // The same proof against the commitment to its own cache verifies: com_KV is what
    // binds the training set.
    let own = setup(&params, &other);
    let mixed = Setup {
        com_w: s.com_w,
        com_kv: own.com_kv,
    };
    run_query(&params, &mixed, &graph, &settings, &query, &w).unwrap();

    // A weight of the item output projection of block 3.
    let mut changed = params.clone();
    changed
        .layers
        .get_mut("block3.item.out")
        .unwrap()
        .weight
        .data[7] += 1 << 4;
    let mut other = run.clone();
    let logits = model_logits(&changed, &other, row);
    other.logits.data[row * n_out..(row + 1) * n_out].copy_from_slice(&logits.data);
    let (given, _) = row_witness(&graph, &changed, &other, row, &settings.policy).unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let query = Query::of_run(&changed, &other, row).unwrap();
    let honest = setup(&params, &run);
    let result = run_query(&params, &honest, &graph, &settings, &query, &w);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().starts_with("rejected: block3.item.out.w")),
        "{result:?}"
    );
}

/// A forgery the lookups cannot see: the maximum of one row of the feature attention
/// raised by one and every exponential remainder of the row with it, so that the
/// index, the exponentials and the logits are unchanged and every lookup holds. The
/// maximum is then no score of the row, and the vanishing product rejects it.
#[test]
#[ignore]
fn vanishing_product_binds_the_maximum() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let s = setup(&params, &run);
    let settings = Settings::default();
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let (given, _) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    let (max, rem) = ("block0.feature.max", "block0.feature.exp.rem");
    let rows = graph.node(max).unwrap().layout.clone();
    let pairs = graph.node(rem).unwrap().layout.clone();
    let keys = query.dims.columns();
    let real = rows.real_sizes();
    let rho = given.values[rem].to_vec();
    let (h, i) = (0..real[0])
        .flat_map(|h| (0..real[1]).map(move |i| (h, i)))
        .find(|&(h, i)| {
            (0..keys).all(|j| rho[pairs.flat_index(&[h, i, j])].as_canonical_u64() < 127)
        })
        .expect("a row whose remainders all have room");
    let mut bad = given
        .mutated(max, rows.flat_index(&[h, i]), F::ONE)
        .unwrap();
    for j in 0..keys {
        bad = bad
            .mutated(rem, pairs.flat_index(&[h, i, j]), F::ONE)
            .unwrap();
    }
    let bad = forge(&graph, &bad);
    let q = forged_query(&graph, &query, &bad);
    assert_eq!(q.logits, query.logits);
    let result = run_query(&params, &s, &graph, &settings, &q, &bad);
    assert!(
        rejected_at(&result, "product block0.feature.max"),
        "{result:?}"
    );
}

/// The statement binds the public inputs, the logits, the parameter file and the
/// training set. An honest proof is rejected with other features, other targets or
/// other logits, a public input outside its clamp is refused, and a wrong digest of
/// `com_KV` is rejected. A prover which runs another parameter file, one shift
/// changed and every tensor the same, so that the commitments of `com_W` are byte for
/// byte the trusted ones, is rejected on the digest, which binds the metadata.
#[test]
#[ignore]
fn statement_binding() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let s = setup(&params, &run);
    let settings = Settings::default();
    let row = 0;
    let mut tp = new_transcript(b"zktfm-query");
    let (query, proof, _) = tabpfn::prove(
        &pcs, &params, &s.com_w, &s.com_kv, &run, row, &settings, &mut tp,
    )
    .unwrap();
    let trusted = Trusted::of(&s.com_w, &s.com_kv).unwrap();
    let verdict = |q: &Query, t: &Trusted<_>, p: &Params| {
        let mut tv = new_transcript(b"zktfm-query");
        tabpfn::verify(&pcs, p, t, q, &settings, &proof, &mut tv)
    };
    verdict(&query, &trusted, &params).unwrap();
    let mut other = query.clone();
    other.features.data[3] += 1;
    assert!(verdict(&other, &trusted, &params).is_err());
    let mut other = query.clone();
    other.targets.data[0] += 1;
    assert!(verdict(&other, &trusted, &params).is_err());
    let mut other = query.clone();
    other.logits.data[1] += 1;
    assert!(verdict(&other, &trusted, &params).is_err());
    let mut other = query.clone();
    other.features.data[0] = 1 << 40;
    let refused = verdict(&other, &trusted, &params);
    assert!(
        matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("outside")),
        "{refused:?}"
    );
    let mut wrong = trusted.clone();
    wrong.com_kv_digest[0] ^= 1;
    let refused = verdict(&query, &wrong, &params);
    assert!(
        matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("com_KV")),
        "{refused:?}"
    );
    let mut other = query.clone();
    other.dims.n += 1;
    assert!(matches!(
        verdict(&other, &trusted, &params),
        Err(TabpfnError::Statement(_))
    ));

    // The forgery of the review: head.out shifted by one more bit, the logits halved.
    let mut changed = params.clone();
    changed.layers.get_mut("head.out").unwrap().shift += 1;
    let com_w = commit_params(&pcs, &changed).unwrap();
    assert_eq!(com_w.commitments(), s.com_w.commitments());
    assert_ne!(com_w.digest(), s.com_w.digest());
    let mut forged_run = run.clone();
    let n_out = params.arch.n_out;
    let logits = model_logits(&changed, &run, row);
    forged_run.logits.data[row * n_out..(row + 1) * n_out].copy_from_slice(&logits.data);
    let mut tp = new_transcript(b"zktfm-query");
    let (forged_query, forged, _) = tabpfn::prove(
        &pcs,
        &changed,
        &com_w,
        &s.com_kv,
        &forged_run,
        row,
        &settings,
        &mut tp,
    )
    .unwrap();
    let verdict = |t: &Trusted<_>| {
        let mut tv = new_transcript(b"zktfm-query");
        tabpfn::verify(
            &pcs,
            &changed,
            t,
            &forged_query,
            &settings,
            &forged,
            &mut tv,
        )
    };
    let refused = verdict(&trusted);
    assert!(
        matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("checkpoint")),
        "{refused:?}"
    );
    // A verifier which trusted the other checkpoint would accept: the digest is what
    // tells the two statements apart.
    verdict(&Trusted::of(&com_w, &s.com_kv).unwrap()).unwrap();
}

/// The queries of the small case and of a run at N = 128 under WHIR: the proof
/// verifies with the logits of the export, and is rejected when the opening of
/// `com_W`, the parameters, carries a changed value of a box, when it is replayed
/// from the proof of another row, and when the verifier holds another `com_KV`.
#[test]
#[ignore]
fn queries_under_whir() {
    let pcs = WhirPcs::default();
    for name in [SMALL, "cmc_s0_N128"] {
        let Some((params, run)) = load(name) else {
            continue;
        };
        let settings = Settings::default();
        let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
        let com_w = commit_params(&pcs, &params).unwrap();
        let com_kv = commit_cache(&pcs, cache).unwrap();
        let trusted = Trusted::of(&com_w, &com_kv).unwrap();
        let prove_at = |row: usize| {
            tabpfn::prove(
                &pcs,
                &params,
                &com_w,
                &com_kv,
                &run,
                row,
                &settings,
                &mut new_transcript(b"zktfm-query"),
            )
            .unwrap()
        };
        let (query, proof, _) = prove_at(0);
        let n_out = params.arch.n_out;
        assert_eq!(query.logits.data[..], run.logits.data[..n_out]);
        let verdict = |p: &zktfm::gkr::ProofOf<WhirPcs>, t: &Trusted<_>| {
            tabpfn::verify(
                &pcs,
                &params,
                t,
                &query,
                &settings,
                p,
                &mut new_transcript(b"zktfm-query"),
            )
        };
        verdict(&proof, &trusted).unwrap_or_else(|e| panic!("{name}: {e}"));
        let size = proof.size(&pcs);
        eprintln!(
            "{name}: {} openings, messages {} B, openings {} B",
            proof.openings.len(),
            size.messages,
            size.openings
        );
        // The first stacks of the opening are those of com_W, the parameters: a value
        // of a box is refused by the sum, a grinding witness of a WHIR proof by WHIR
        // alone.
        let mut bad = proof.clone();
        bad.openings[0].stacks[0][0].values[0] += EF::ONE;
        assert!(verdict(&bad, &trusted).is_err());
        let mut bad = proof.clone();
        bad.openings[0].proofs[0].whir_mut().final_pow_witness += F::ONE;
        assert!(matches!(
            verdict(&bad, &trusted),
            Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().contains("WHIR")
        ));
        let (_, other, _) = prove_at(1);
        let mut bad = proof.clone();
        bad.openings[0] = other.openings[0].clone();
        assert!(matches!(
            verdict(&bad, &trusted),
            Err(TabpfnError::Gkr(GkrError::Pcs(_)))
        ));
        // Another cache under the same sizes.
        let mut shifted = run.clone();
        shifted.cache_values[0].data[0] += 1;
        let cache = cache_tensor(&shifted.cache_keys, &shifted.cache_values, run.dims.C).unwrap();
        let other_kv = commit_cache(&pcs, cache).unwrap();
        let wrong = Trusted::of(&com_w, &other_kv).unwrap();
        assert!(verdict(&proof, &wrong).is_err());
    }
}

/// The forgery through the padding on the query of the small case: the queries of
/// the feature attention of block 0 get 2^8 on the first padded lane of column 0,
/// their remainder −2^(8 + s) there and limbs which recompose, so that every relation
/// holds. The trivial commitment refuses it at its check of the zeros, and WHIR, which
/// commits the real positions only, at the sum of the boxes of the queries' claim.
#[test]
#[ignore]
fn padded_lane_under_whir() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let settings = Settings::default();
    let query = Query::of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let (given, _) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    let site = "block0.feature.q";
    let layout = graph.node(site).unwrap().layout.clone();
    let lane = layout.index_of("lane").unwrap();
    let mut index = vec![0; layout.ndim()];
    index[lane] = layout.axes()[lane].size;
    let at = layout.flat_index(&index);
    let shift = params.layers[site].shift;
    let bad = given
        .mutated(site, at, F::from_u64(1 << 8))
        .unwrap()
        .mutated(&format!("{site}.rem"), at, -F::from_u64(1 << (8 + shift)))
        .unwrap();
    let bad = forge(&graph, &bad);
    holds(&graph, &bad).unwrap();
    let s = setup(&params, &run);
    let result = run_query(&params, &s, &graph, &settings, &query, &bad);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().contains("padded position")),
        "{result:?}"
    );
    let pcs = WhirPcs::default();
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_kv = commit_cache(&pcs, cache).unwrap();
    let (proof, _) = tabpfn::prove_witness(
        &pcs,
        &com_w,
        &com_kv,
        &graph,
        &bad,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let result = tabpfn::verify(
        &pcs,
        &params,
        &trusted,
        &query,
        &settings,
        &proof,
        &mut new_transcript(b"zktfm-query"),
    );
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().contains("not the committed")),
        "{result:?}"
    );
}

/// Two rows of the small case in one proof under WHIR (M8): accepted with the logits
/// of the export, `com_W` and `com_KV` opened once for both; refused with the rows
/// in the other order, with the logits of one changed, and as the proof of one row.
#[test]
#[ignore]
fn batched_queries() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = WhirPcs::default();
    let settings = Settings::default();
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_kv = commit_cache(&pcs, cache).unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let (queries, proof, _) = tabpfn::prove_rows(
        &pcs,
        &params,
        &com_w,
        &com_kv,
        &run,
        &[0, 1],
        &settings,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    // One opening of com_W, com_KV and the advice of both rows.
    assert_eq!(proof.openings.len(), 1);
    assert_eq!(proof.openings[0].stacks.len(), 3);
    let verdict = |qs: &[Query]| {
        tabpfn::verify_rows(
            &pcs,
            &params,
            &trusted,
            qs,
            &settings,
            &proof,
            &mut new_transcript(b"zktfm-query"),
        )
    };
    verdict(&queries).unwrap();
    assert!(verdict(&[queries[1].clone(), queries[0].clone()]).is_err());
    let mut changed = queries.clone();
    changed[1].logits.data[0] += 1;
    assert!(verdict(&changed).is_err());
    assert!(verdict(&queries[..1]).is_err());
}

/// The union bound of whole proofs (M8, `docs/m8.md`): for a query alone and in
/// batches, each block chunk and the whole one-time phase at N = 1024, the error of
/// every WHIR proof, one per size of tree over the commitments a proof opens, as
/// `p3-whir` composes it, with the combination of the stacks of a proof of several,
/// `2^(nv + 1) / p^2`, and of
/// every LogUp instance at its challenge α, `2 · leaves / p^2` divided by its grinding,
/// at 100 and 110 bits per WHIR term and per LogUp instance. Graphs and layouts only,
/// no proof; it prints the bits.
#[test]
#[ignore]
fn security_budget() {
    use std::collections::BTreeMap;
    use zktfm::gkr::Kind;
    use zktfm::pcs::{Member, WhirParams};
    use zktfm::tabpfn::chunk::{self, Cut};
    use zktfm::tabpfn::setup::com_w_groups;
    use zktfm::tabpfn::{QueryDims, cache_layout, com_w_layouts, offline};

    let Some((params, _)) = load(SMALL) else {
        return;
    };
    let p2 = 2.0 * (0xFFFF_FFFF_0000_0001u64 as f64).log2();
    let settings = Settings::default();
    let pcs_at = |bits: usize| {
        WhirPcs::new(WhirParams {
            security_level: bits,
            ..WhirParams::default()
        })
    };
    let pcs = [pcs_at(100), pcs_at(110)];
    let mut whir_bits: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(), BTreeMap::new()];
    // The errors of one proof: the stacks of its groups, then its LogUp instances.
    let mut errors = |graph: &Graph, groups: &[Vec<Member>], k: usize| {
        let mut advice: Vec<Member> = Vec::new();
        for _ in 0..k {
            for n in graph.nodes.iter().filter(|n| n.kind.is_advice()) {
                advice.push(Member::new(n.layout.clone(), n.kind.zero_padded()));
            }
        }
        let mut all: Vec<Vec<Member>> = groups.to_vec();
        all.push(advice);
        let stacks = pcs[0].class_vars(&all).unwrap();
        let mut out = [[0f64; 2]; 2];
        for (w, pcs) in pcs.iter().enumerate() {
            for &(nv, k) in &stacks {
                let bits = *whir_bits[w]
                    .entry(nv)
                    .or_insert_with(|| pcs.security(nv, 1).unwrap().0);
                let combination = if k > 1 {
                    ((nv + 1) as f64 - p2).exp2()
                } else {
                    0.0
                };
                out[w][0] += (-bits).exp2() + combination;
            }
        }
        let mut pows = [Vec::new(), Vec::new()];
        for (l, level) in [100, 110].into_iter().enumerate() {
            for inst in graph.logup.instances() {
                let joint = inst.repeated(k).with_security(level);
                let pow = joint.pow_bits();
                pows[l].push(pow);
                out[l][1] += (-(p2 - (2.0 * joint.leaves() as f64).log2() + pow as f64)).exp2();
            }
        }
        (stacks.len(), graph.logup.instances().len(), out, pows)
    };
    let bits = |e: f64| -e.log2();
    // Sumcheck rounds of degree 3 at most, 2^18 of them per proof at most (the
    // messages of the largest chunk are 1.4 · 10^5 elements): below 2^-108.
    let rounds = 2f64.powi(18) * 3.0 / p2.exp2();
    let report = |name: &str, s: usize, i: usize, e: [[f64; 2]; 2], pows: &[Vec<usize>; 2]| {
        let total = |w: usize, l: usize| bits(e[w][0] + e[l][1] + rounds);
        eprintln!(
            "{name}: {s} WHIR proofs, {i} instances; WHIR alone {:.1} / {:.1} bits, LogUp alone {:.1} / {:.1}; \
             union at (100, 100) {:.1}, (110, 100) {:.1}, (110, 110) {:.1}; \
             grinding bits at 100: max {}, sum {}; at 110: max {}, sum {}",
            bits(e[0][0]),
            bits(e[1][0]),
            bits(e[0][1]),
            bits(e[1][1]),
            total(0, 0),
            total(1, 0),
            total(1, 1),
            pows[0].iter().max().unwrap(),
            pows[0].iter().sum::<usize>(),
            pows[1].iter().max().unwrap(),
            pows[1].iter().sum::<usize>(),
        );
    };
    let member = |l: &zktfm::poly::Layout| Member::new(l.clone(), true);
    let groups_of = |m: &BTreeMap<String, zktfm::poly::Layout>| -> Vec<Member> {
        m.values().map(member).collect()
    };
    let com_w = com_w_groups(&com_w_layouts(&params).unwrap());
    for (name, g) in [("cmc", 5), ("PhishingWebsites", 15)] {
        let dims = QueryDims { n: 1024, g };
        let cache = vec![member(&cache_layout(&params, 1024, g + 1).unwrap())];
        let graph = tabpfn::graph(&params, dims, &settings).unwrap();
        for k in [1, 4, 16] {
            let (s, i, e, pows) = errors(&graph, &[groups_of(&com_w[0]), cache.clone()], k);
            report(&format!("{name} N = 1024, {k} queries"), s, i, e, &pows);
        }
        for cut in [Cut::Block, Cut::Column, Cut::None] {
            let boundaries = chunk::boundary_layouts(&params, dims, cut).unwrap();
            let com_x = chunk::com_x_layouts(&params, dims).unwrap();
            let mut all = [[0f64; 2]; 2];
            let (mut stacks, mut insts) = (0, 0);
            let mut pows_all = [Vec::new(), Vec::new()];
            for c in chunk::plan(&params, dims, cut) {
                let graph = offline::chunk_graph(&params, dims, cut, c, &settings).unwrap();
                let reads = |m: &BTreeMap<String, zktfm::poly::Layout>| {
                    m.keys().any(|n| graph.id(n).is_some())
                };
                let mut groups: Vec<Vec<Member>> = com_w[1..]
                    .iter()
                    .filter(|g| reads(g))
                    .map(groups_of)
                    .collect();
                groups.push(cache.clone());
                if reads(&com_x) {
                    groups.push(groups_of(&com_x));
                }
                // The commitments of the boundaries the chunk reads, every member of
                // each (`boundary_group`).
                let read: std::collections::BTreeSet<String> = boundaries
                    .keys()
                    .filter(|b| {
                        graph.id(b).is_some()
                            && matches!(graph.nodes[graph.id(b).unwrap()].kind, Kind::Input)
                    })
                    .map(|b| chunk::boundary_group(b))
                    .collect();
                let mut by_group: BTreeMap<String, Vec<Member>> = BTreeMap::new();
                for (b, l) in &boundaries {
                    let key = chunk::boundary_group(b);
                    if read.contains(&key) {
                        by_group.entry(key).or_default().push(member(l));
                    }
                }
                groups.extend(by_group.into_values());
                let (s, i, e, pows) = errors(&graph, &groups, 1);
                if cut == Cut::Block {
                    report(&format!("{name} N = 1024, {}", c.label()), s, i, e, &pows);
                }
                stacks += s;
                insts += i;
                for (w, row) in e.iter().enumerate() {
                    for l in 0..2 {
                        all[w][l] += row[l];
                    }
                }
                for w in 0..2 {
                    pows_all[w].extend(pows[w].iter());
                }
            }
            let n = chunk::plan(&params, dims, cut).len() as f64;
            let mut e = all;
            // The rounds of every chunk.
            for row in &mut e {
                row[1] += (n - 1.0) * rounds;
            }
            report(
                &format!("{name} N = 1024, phase A {cut:?}"),
                stacks,
                insts,
                e,
                &pows_all,
            );
        }
    }
}
