//! The integer model against the exported traces. Skipped when the exports are
//! absent. The small case runs under `cargo test`; the evaluation runs are
//! `#[ignore]` and run with `cargo test --release -- --ignored`.

use std::path::{Path, PathBuf};

use zktfm::model::export::{default_export_dir, run_files};
use zktfm::model::{Params, Run, check_one_shot, check_rows, check_run};

const SMALL_CASE: &str = "small_segment_N40";

fn exports() -> Option<PathBuf> {
    let dir = default_export_dir();
    if dir.join("params.safetensors").exists() {
        return Some(dir);
    }
    assert!(
        std::env::var_os("ZKTFM_EXPORT_DIR").is_none(),
        "ZKTFM_EXPORT_DIR is set but holds no params.safetensors"
    );
    eprintln!("no export at {}, skipping", dir.display());
    None
}

fn load_run(dir: &Path, name: &str) -> Run {
    Run::load(&dir.join(format!("run_{name}.safetensors"))).unwrap()
}

#[test]
fn small_case_is_bit_identical() {
    let Some(dir) = exports() else { return };
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    let run = load_run(&dir, SMALL_CASE);
    assert!(
        !run.trace_tensors.is_empty(),
        "the small case carries the full trace"
    );
    let check = check_run(&params, &run).unwrap();
    // The plan's range checks assume that the clamps change nothing.
    assert_eq!(check.clips(), 0, "the clamp changed a value");

    // Phase A then phase B is the one-shot pass.
    check_one_shot(&params, &run, &check.logits).unwrap();

    // Each test row alone is its row of the batch.
    let rows: Vec<usize> = (0..run.dims.M).collect();
    check_rows(&params, &run, &check.cache, &check.logits, &rows).unwrap();
}

#[test]
#[ignore = "the evaluation runs take minutes; run with --release -- --ignored"]
fn evaluation_runs_are_bit_identical() {
    let Some(dir) = exports() else { return };
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    let runs: Vec<(String, PathBuf)> = run_files(&dir)
        .unwrap()
        .into_iter()
        .filter(|(name, _)| name != SMALL_CASE)
        .collect();
    assert!(!runs.is_empty(), "no evaluation run in {}", dir.display());
    for (name, path) in &runs {
        let run = Run::load(path).unwrap();
        let start = std::time::Instant::now();
        let check = check_run(&params, &run).unwrap();
        assert_eq!(check.clips(), 0, "{name}: the clamp changed a value");
        eprintln!("{name}: ok in {:.1?}", start.elapsed());
    }
}
