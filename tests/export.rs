//! The exports of `export_zktfm.py` load and are self-consistent. Skipped when absent.

use zktfm::model::export::default_export_dir;
use zktfm::model::{Params, Run};

#[test]
fn params_and_small_run_load() {
    let dir = default_export_dir();
    if !dir.join("params.safetensors").exists() {
        // CI has no exports (300 MB); the digest itself is unit-tested in `tensor.rs`.
        assert!(
            std::env::var_os("ZKTFM_EXPORT_DIR").is_none(),
            "ZKTFM_EXPORT_DIR is set but holds no params.safetensors"
        );
        eprintln!("no export at {}, skipping", dir.display());
        return;
    }
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    assert_eq!(params.config_name, "zktfm-v1");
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
    assert_eq!(params.exp_body.len(), (1 << 12) + 1);
    assert_eq!(params.exp_head.len(), (1 << 16) + 1);
    assert_eq!(params.gelu.len(), 1 << 20);
    assert_eq!(params.exp_body[0], 1 << 16);
    assert_eq!(*params.exp_body.last().unwrap(), 0);
    assert_eq!(params.column_embeddings.shape, [16, 192]);
    assert!(
        params
            .layers
            .values()
            .all(|l| l.weight_bits <= 24 && l.shift >= 12)
    );
    assert_eq!(params.formats.stream_frac_bits, 12);
    assert_eq!(params.formats.score_frac_bits, 4);
    assert_eq!(params.layernorm.eps_int, 168);

    let run = Run::load(&dir.join("run_small_segment_N40.safetensors")).unwrap();
    run.check_against(&params).unwrap();
    assert_eq!(run.proba.shape, [8, 7]);
    assert_eq!(run.trace_b.last().unwrap().0, "output:softmax");
    assert!(run.proba.data.iter().all(|&p| (0..=1 << 16).contains(&p)));
    assert_eq!(
        (run.dims.N, run.dims.M, run.dims.G, run.dims.C),
        (40, 8, 9, 10)
    );
    assert_eq!(run.cache_size(), 2 * 32 * 40 * (11 * 10 + 1));
    assert!(run.trace_a.len() > 500 && run.trace_b.len() > 500);
    let checked = run.check_trace_digests().unwrap();
    assert_eq!(checked, run.trace_a.len() + run.trace_b.len());
    assert!(run.cache_keys.iter().all(|k| k.signed_bits() <= 20));
    assert_eq!(
        run.column_embeddings.data[..],
        params.column_embeddings.data[..run.dims.G * 192]
    );
}
