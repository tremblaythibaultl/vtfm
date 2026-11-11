//! The fingerprint of the proofs of the crate, one BLAKE2s digest per proof kind, so
//! that two versions of the crate can be compared; `examples/fingerprint.txt` holds
//! the baseline. The example builds rayon's global pool, which p3's parallelism
//! shares, with one thread, whatever `RAYON_NUM_THREADS` says. Every proof is
//! verified before its digest is printed.
//!
//! Under `WhirPcs`, on cmc at N = 128: the views proof of `com_W`, a query (row 0), a
//! batch of rows 0 and 1 in one proof, and block 3 of the cut by blocks, on the v2
//! exports; the preprocessing proof and a query from the raw row 0, on the v2p
//! exports; then, on the v2 exports, the modes kept for later: block 3 under the
//! reduced quotients, a query with limbs of 16 bits, column 0 of block 3 under the cut
//! by columns, and a query under `TrivialPcs`.

use std::fmt::Debug;

use p3_symmetric::CryptographicHasher;
use serde::Serialize;
use zktfm::gkr;
use zktfm::gkr::CommitPolicy;
use zktfm::hash::ByteHash;
use zktfm::model::Params;
use zktfm::model::export::{Run, export_dir_v2, export_dir_v2p};
use zktfm::pcs::{Pcs, TrivialPcs, WhirPcs};
use zktfm::poly::{EF, F};
use zktfm::sumcheck::new_transcript;
use zktfm::tabpfn::chunk::{Chunk, Cut};
use zktfm::tabpfn::chunk_advice::train_dims;
use zktfm::tabpfn::offline::{self, Offline, TrustedTraining};
use zktfm::tabpfn::{
    self, ComW, Commitments, QueryDims, Settings, Trusted, ViewsProof, cache_tensor, commit_cache,
    commit_params, prep, prove_views,
};

fn hex(text: &str) -> String {
    let d: [u8; 32] = ByteHash.hash_iter_slices([text.as_bytes()]);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn json<T: Serialize + ?Sized>(x: &T) -> String {
    serde_json::to_string(x).unwrap()
}

/// Everything a proof of the graph carries: the advice, the steps and the openings.
fn proof_text<C: Debug + Serialize, O: Serialize>(p: &gkr::Proof<C, O>) -> String {
    format!("{:?}{:?}{}", p.advice, p.steps, json(&p.openings))
}

/// The values and the openings of a views proof. The text ends with `null`, the JSON
/// of a field the proof had until commit 43091b9, so that the digest of the baseline
/// stands.
fn views_text<O: Serialize>(v: &ViewsProof<O>) -> String {
    format!("{:?}{}null", v.values, json(&v.openings))
}

/// The views proof of `com_W` that `commit-params` makes, accepted.
fn views<P: Pcs<F, EF>>(pcs: &P, params: &Params, com_w: &Commitments<P>) -> String {
    let v = prove_views(pcs, params, com_w).unwrap();
    ComW::verified(pcs, params, com_w.commitments(), com_w.digest(), &v).unwrap();
    hex(&views_text(&v))
}

/// The proof of test rows `rows` in one proof, accepted.
fn query<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    (com_w, com_kv): (&Commitments<P>, &Commitments<P>),
    run: &Run,
    rows: &[usize],
    settings: &Settings,
) -> String {
    let mut t = new_transcript(b"fingerprint query");
    let (queries, proof, _) =
        tabpfn::prove_rows(pcs, params, com_w, com_kv, run, rows, settings, &mut t).unwrap();
    let trusted = Trusted::of(com_w, com_kv).unwrap();
    let mut t = new_transcript(b"fingerprint query");
    tabpfn::verify_rows(pcs, params, &trusted, &queries, settings, &proof, &mut t).unwrap();
    hex(&proof_text(&proof))
}

/// One chunk of phase A under a cut, accepted against the statement of the cut.
fn block<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    run: &Run,
    (cut, chunk): (Cut, Chunk),
    settings: &Settings,
) -> String {
    let com_x = offline::commit_inputs(pcs, run).unwrap();
    let off = Offline::new(pcs, params, com_w, &com_x, run, cut).unwrap();
    let (proof, _) =
        offline::prove_chunk(pcs, params, com_w, &com_x, &off, run, chunk, settings).unwrap();
    let trusted = TrustedTraining::of(com_w, &com_x, train_dims(run));
    let statement = offline::Statement::new(
        pcs,
        params,
        &trusted,
        cut,
        off.com_kv.commitment(),
        &off.boundaries.by_name(),
    )
    .unwrap();
    statement
        .verify_chunk(pcs, params, settings, chunk, &proof)
        .unwrap();
    hex(&proof_text(&proof))
}

/// The preprocessing proof of a run (M9), as `prove-prep` makes it: `com_X` and
/// `com_S` and the proof of the graph.
fn prep_proof<P: Pcs<F, EF>>(pcs: &P, params: &Params, run: &Run) -> String {
    let settings = Settings::default();
    let com_r = prep::commit_raw(pcs, params, run).unwrap();
    let (proof, com, _) = prep::prove(pcs, params, &com_r, run, &settings).unwrap();
    let schema = prep::Schema::of_run(params, run).unwrap();
    let trusted = prep::TrustedRaw::of(&com_r, dims(run), schema);
    let accepted = prep::verify(pcs, params, &trusted, &settings, &proof).unwrap();
    assert_eq!(accepted.com_x_digest, com.com_x.digest());
    hex(&format!(
        "{}{}{}",
        json(&proof.com_x),
        json(&proof.com_s),
        proof_text(&proof.proof)
    ))
}

/// A query from raw row 0 (M9), against `com_S` committed from the export's
/// statistics, as `prove-online --raw` does.
fn raw_query<P: Pcs<F, EF>>(pcs: &P, params: &Params, run: &Run) -> String {
    let settings = Settings::default();
    let com_w = commit_params(pcs, params).unwrap();
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_kv = commit_cache(pcs, cache).unwrap();
    let schema = prep::Schema::of_run(params, run).unwrap();
    let stats = prep::Stats::of_run(run).unwrap();
    let com_s = prep::commit_stats(pcs, &schema, dims(run), &stats).unwrap();
    let mut t = new_transcript(b"fingerprint query");
    let (queries, proof, _) = tabpfn::prove_raw_rows(
        pcs,
        params,
        &com_w,
        &com_kv,
        &com_s,
        run,
        &[0],
        &settings,
        &mut t,
    )
    .unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let s = prep::TrustedStats::of(&com_s, schema);
    let mut t = new_transcript(b"fingerprint query");
    tabpfn::verify_raw_rows(
        pcs, params, &trusted, &s, &queries, &settings, &proof, &mut t,
    )
    .unwrap();
    hex(&proof_text(&proof))
}

fn dims(run: &Run) -> QueryDims {
    QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    }
}

fn load(dir: &std::path::Path) -> (Params, Run) {
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    let run = Run::load(&dir.join("run_cmc_s0_N128.safetensors")).unwrap();
    run.check_against(&params).unwrap();
    (params, run)
}

/// Block 3 of the cut by blocks.
const BLOCK_3: (Cut, Chunk) = (Cut::Block, Chunk::Block(3));

fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    let pcs = WhirPcs::default();
    let (params, run) = load(&export_dir_v2());
    let settings = Settings::default();
    let com_w = commit_params(&pcs, &params).unwrap();
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_kv = commit_cache(&pcs, cache.clone()).unwrap();
    println!("views: {}", views(&pcs, &params, &com_w));
    println!(
        "query: {}",
        query(&pcs, &params, (&com_w, &com_kv), &run, &[0], &settings)
    );
    println!(
        "batch of 2: {}",
        query(&pcs, &params, (&com_w, &com_kv), &run, &[0, 1], &settings)
    );
    println!(
        "block 3: {}",
        block(&pcs, &params, &com_w, &run, BLOCK_3, &settings)
    );
    let (params_p, run_p) = load(&export_dir_v2p());
    println!("prep: {}", prep_proof(&pcs, &params_p, &run_p));
    println!("raw query: {}", raw_query(&pcs, &params_p, &run_p));

    // The modes kept for later, on the v2 exports.
    let reduced = Settings {
        policy: CommitPolicy::reduced_quotients(),
        ..Settings::default()
    };
    println!(
        "block 3, reduced quotients: {}",
        block(&pcs, &params, &com_w, &run, BLOCK_3, &reduced)
    );
    let limbs = Settings {
        limb_bits: 16,
        ..Settings::default()
    };
    println!(
        "query, limbs of 16: {}",
        query(&pcs, &params, (&com_w, &com_kv), &run, &[0], &limbs)
    );
    // The defaults of the binary, `prove-online` and `prove-offline`, and the wide
    // table of the exponential at every site, which the sizes of this run would
    // otherwise leave out.
    println!(
        "query, the defaults of prove-online: {}",
        query(
            &pcs,
            &params,
            (&com_w, &com_kv),
            &run,
            &[0],
            &Settings::query()
        )
    );
    println!(
        "block 3, the defaults of prove-offline: {}",
        block(&pcs, &params, &com_w, &run, BLOCK_3, &Settings::one_time())
    );
    let wide = Settings {
        policy: CommitPolicy::reduced_quotients().with_wide_exp(26, 64),
        ..Settings::one_time()
    };
    println!(
        "block 3, wide tables at every site: {}",
        block(&pcs, &params, &com_w, &run, BLOCK_3, &wide)
    );
    let column = (Cut::Column, Chunk::Column(3, 0));
    println!(
        "column 3 0: {}",
        block(&pcs, &params, &com_w, &run, column, &settings)
    );
    let com_w = commit_params(&TrivialPcs, &params).unwrap();
    let com_kv = commit_cache(&TrivialPcs, cache).unwrap();
    println!(
        "trivial query: {}",
        query(
            &TrivialPcs,
            &params,
            (&com_w, &com_kv),
            &run,
            &[0],
            &settings
        )
    );
}
