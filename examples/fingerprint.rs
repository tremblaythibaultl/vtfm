//! The fingerprint of default proofs: a query and block 3 of the cut by blocks of
//! cmc at N = 128 under WHIR, the Keccak digest of each proof's steps, commitments
//! and openings, so that two versions of the crate can be compared on one thread
//! (`RAYON_NUM_THREADS=1`).

use p3_keccak::Keccak256Hash;
use p3_symmetric::CryptographicHasher;
use zktfm::model::Params;
use zktfm::model::export::{Run, export_dir_v2};
use zktfm::pcs::WhirPcs;
use zktfm::sumcheck::new_transcript;
use zktfm::tabpfn::chunk::{Chunk, Cut};
use zktfm::tabpfn::offline::{self, Offline};
use zktfm::tabpfn::{self, Settings, cache_tensor, commit_cache, commit_params};

fn fingerprint<C: std::fmt::Debug, O: serde::Serialize>(p: &zktfm::gkr::Proof<C, O>) -> String {
    let text = format!(
        "{:?}{:?}{}",
        p.advice,
        p.steps,
        serde_json::to_string(&p.openings).unwrap()
    );
    let d: [u8; 32] = Keccak256Hash.hash_iter_slices([text.as_bytes()]);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let dir = export_dir_v2();
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    let run = Run::load(&dir.join("run_cmc_s0_N128.safetensors")).unwrap();
    let pcs = WhirPcs::default();
    let settings = Settings::default();
    let com_w = commit_params(&pcs, &params).unwrap();
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_kv = commit_cache(&pcs, cache).unwrap();
    let mut t = new_transcript(b"fingerprint query");
    let (_, proof, _) =
        tabpfn::prove(&pcs, &params, &com_w, &com_kv, &run, 0, &settings, &mut t).unwrap();
    println!("query: {}", fingerprint(&proof));
    let com_x = offline::commit_inputs(&pcs, &run).unwrap();
    let off = Offline::new(&pcs, &params, &com_w, &com_x, &run, Cut::Block).unwrap();
    let (proof, _) = offline::prove_chunk(
        &pcs,
        &params,
        &com_w,
        &com_x,
        &off,
        &run,
        Chunk::Block(3),
        &settings,
    )
    .unwrap();
    println!("block 3: {}", fingerprint(&proof));
}
