//! The exports of `export_zktfm.py` load and are self-consistent. Skipped when absent.

use zktfm::model::export::export_dir_v2;
use zktfm::model::{Params, Run};

/// The v2 exports: the architecture of TabPFN v2, the queries and keys at 8
/// fractional bits, no score rescale, the attention table of
/// 2^16 entries indexed by the input shifted right by 7, the deferred division, and
/// the cache keys in the query/key format.
#[test]
fn params_and_small_run_load_v2() {
    let dir = export_dir_v2();
    if !dir.join("params.safetensors").exists() {
        assert!(
            std::env::var_os("ZKTFM_EXPORT_DIR_V2").is_none(),
            "ZKTFM_EXPORT_DIR_V2 is set but holds no params.safetensors"
        );
        // CI has no exports (300 MB); the digest itself is unit-tested in `tensor.rs`.
        eprintln!("no v2 export at {}, skipping", dir.display());
        return;
    }
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    assert_eq!(params.config_name, "zktfm-v2");
    assert_eq!(params.layers.len(), 2 + 12 * 10 + 2);
    assert_eq!(
        (
            params.arch.E,
            params.arch.H,
            params.arch.D,
            params.arch.L,
            params.arch.X
        ),
        (192, 6, 32, 12, 768)
    );
    assert_eq!(params.column_embeddings.shape, [16, 192]);
    assert!(
        params
            .layers
            .values()
            .all(|l| l.weight_bits <= 24 && l.shift >= 12)
    );
    assert_eq!(params.layernorm.eps_int, 168);
    assert_eq!(params.formats.stream_frac_bits, 12);
    assert_eq!(params.formats.score_frac_bits, 16);
    assert_eq!(params.formats.score_shift, 0);
    assert_eq!(params.formats.qk_frac_bits, Some(8));
    assert!(params.formats.deferred_division);
    assert_eq!(params.exp_body.len(), (1 << 16) + 1);
    assert_eq!(params.tables.exp_body.shift, 7);
    assert_eq!(params.tables.exp_head.shift, 0);
    assert_eq!(params.exp_head.len(), (1 << 16) + 1);
    assert_eq!(params.gelu.len(), 1 << 20);
    assert_eq!(params.exp_body[0], 1 << 16);
    assert_eq!(*params.exp_body.last().unwrap(), 0);
    for (site, layer) in &params.layers {
        let query_or_key = site.ends_with(".q") || site.ends_with(".k");
        assert_eq!(
            layer.out_frac_bits,
            if query_or_key { 8 } else { 12 },
            "{site}"
        );
    }
    let run = Run::load(&dir.join("run_small_segment_N40.safetensors")).unwrap();
    run.check_against(&params).unwrap();
    assert_eq!(run.config_hash, params.config_hash);
    assert_eq!(run.proba.shape, [8, 7]);
    assert_eq!(run.trace_b.last().unwrap().0, "output:softmax");
    assert!(run.proba.data.iter().all(|&p| (0..=1 << 16).contains(&p)));
    assert_eq!(
        (run.dims.N, run.dims.M, run.dims.G, run.dims.C),
        (40, 8, 9, 10)
    );
    assert_eq!(run.cache_size(), 2 * 32 * 40 * (11 * 10 + 1));
    assert!(run.trace_a.len() > 500 && run.trace_b.len() > 500);
    assert_eq!(
        run.column_embeddings.data[..],
        params.column_embeddings.data[..run.dims.G * 192]
    );
    let checked = run.check_trace_digests().unwrap();
    assert_eq!(checked, run.trace_a.len() + run.trace_b.len());
    // The cache keys are at 8 fractional bits: 4 bits narrower than the values.
    assert!(run.cache_keys.iter().all(|k| k.signed_bits() <= 17));
    assert!(run.cache_values.iter().all(|v| v.signed_bits() <= 20));
    // The traced `:softmax` of the attention holds the exponentials, whose maximum
    // per row is 2^16, and `:attend` the deferred quotient.
    let softmax = run
        .trace_tensors
        .iter()
        .find(|(k, _)| k.ends_with("block0.item.train:softmax"))
        .map(|(_, t)| t)
        .expect("a traced attention softmax");
    assert_eq!(softmax.data.iter().max(), Some(&(1 << 16)));
}
