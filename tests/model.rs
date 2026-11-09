//! The integer model against the exported traces. Skipped when the exports are
//! absent. The small case runs under `cargo test`; the evaluation runs are
//! `#[ignore]` and run with `cargo test --release -- --ignored`.

use std::path::{Path, PathBuf};

use zktfm::model::export::{default_export_dir, export_dir_v2, run_files};
use zktfm::model::{Params, Run, check_one_shot, check_rows, check_run};

const SMALL_CASE: &str = "small_segment_N40";

fn exports_at(dir: PathBuf, env: &str) -> Option<PathBuf> {
    if dir.join("params.safetensors").exists() {
        return Some(dir);
    }
    assert!(
        std::env::var_os(env).is_none(),
        "{env} is set but holds no params.safetensors"
    );
    eprintln!("no export at {}, skipping", dir.display());
    None
}

fn exports() -> Option<PathBuf> {
    exports_at(default_export_dir(), "ZKTFM_EXPORT_DIR")
}

fn exports_v2() -> Option<PathBuf> {
    exports_at(export_dir_v2(), "ZKTFM_EXPORT_DIR_V2")
}

fn load_run(dir: &Path, name: &str) -> Run {
    Run::load(&dir.join(format!("run_{name}.safetensors"))).unwrap()
}

/// The small case of one export directory: both phases against the trace, no clip,
/// the one-shot pass and every test row alone.
fn check_small_case(dir: &Path, config_name: &str) {
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    assert_eq!(params.config_name, config_name);
    let run = load_run(dir, SMALL_CASE);
    assert!(
        !run.trace_tensors.is_empty(),
        "the small case carries the full trace"
    );
    let check = check_run(&params, &run).unwrap();
    // The plan's range checks assume that the clamps change nothing.
    assert_eq!(check.clips(), 0, "the clamp changed a value");

    // Phase A then phase B is the one-shot pass.
    check_one_shot(&params, &run, &check.logits).unwrap();

    // The first and the last test row alone are their rows of the batch: each row
    // takes the same path, and every row of the batch is checked above.
    let rows = [0, run.dims.M - 1];
    check_rows(&params, &run, &check.cache, &check.logits, &rows).unwrap();
}

#[test]
fn small_case_is_bit_identical() {
    let Some(dir) = exports() else { return };
    check_small_case(&dir, "zktfm-v1");
}

#[test]
fn small_case_v2_is_bit_identical() {
    let Some(dir) = exports_v2() else { return };
    check_small_case(&dir, "zktfm-v2");
}

/// Every evaluation run of one export directory, both phases against the trace.
fn check_evaluation_runs(dir: &Path, config_name: &str) {
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    assert_eq!(params.config_name, config_name);
    let runs: Vec<(String, PathBuf)> = run_files(dir)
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

#[test]
#[ignore = "the evaluation runs take minutes; run with --release -- --ignored"]
fn evaluation_runs_are_bit_identical() {
    let Some(dir) = exports() else { return };
    check_evaluation_runs(&dir, "zktfm-v1");
}

#[test]
#[ignore = "the evaluation runs take minutes; run with --release -- --ignored"]
fn evaluation_runs_v2_are_bit_identical() {
    let Some(dir) = exports_v2() else { return };
    check_evaluation_runs(&dir, "zktfm-v2");
}
