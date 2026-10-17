//! The checks of the integer model against an exported run, which `tests/model.rs`
//! and the subcommand `check-model` share: both phases against the trace of the run,
//! then the cache, the logits and the probabilities against the exported ones; the
//! one-shot pass against the two phases; and a test row alone against its row of the
//! batch.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use thiserror::Error;

use super::export::{ExportError, Params, Run};
use super::forward::{Cache, forward, phase_a, phase_b, predict};
use super::ops::{ModelError, Ops, SiteStats};
use super::tensor::IntTensor;
use super::trace::{CheckSink, NullSink, TraceError};

#[derive(Debug, Error)]
pub enum CheckError {
    #[error(transparent)]
    Export(#[from] ExportError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Trace(#[from] Box<TraceError>),
    #[error("{0} differ from the export")]
    Differs(&'static str),
    #[error("cache size {got} is not 2 · D · N · ((L − 1) · C + 1) = {expected}")]
    CacheSize { got: usize, expected: usize },
    #[error("test row {0} alone differs from its row of the batch")]
    Row(usize),
}

pub type Result<T> = std::result::Result<T, CheckError>;

/// One phase: its traced operations, all equal to the export, and its times.
#[derive(Clone, Debug)]
pub struct PhaseReport {
    pub ops: usize,
    pub time: Duration,
    /// The part of `time` spent hashing the traced tensors.
    pub digests: Duration,
}

/// Both phases of a run, checked.
#[derive(Debug)]
pub struct RunCheck {
    pub cache: Cache,
    pub logits: IntTensor,
    pub phase_a: PhaseReport,
    pub phase_b: PhaseReport,
    /// The statistics of every site over both phases.
    pub stats: BTreeMap<String, SiteStats>,
}

impl RunCheck {
    /// Number of values which the clamp changed, over both phases.
    pub fn clips(&self) -> usize {
        self.stats.values().map(|s| s.clips).sum()
    }
}

fn merge(into: &mut BTreeMap<String, SiteStats>, from: &BTreeMap<String, SiteStats>) {
    for (key, stat) in from {
        into.entry(key.clone()).or_default().merge(stat);
    }
}

/// Phase A, then phase B and the output softmax, each operation against the trace of
/// the run; then the cache and its size, the logits and the probabilities against the
/// exported ones.
pub fn check_run(params: &Params, run: &Run) -> Result<RunCheck> {
    run.check_against(params)?;
    let d = &run.dims;
    let mut stats = BTreeMap::new();

    let start = Instant::now();
    let mut sink = CheckSink::new("a", &run.trace_a, &run.trace_tensors);
    let mut ops = Ops::new(params, &mut sink)?;
    let cache = phase_a(&mut ops, &run.train_features, &run.train_targets)?;
    merge(&mut stats, &ops.stats);
    let digests = sink.digest_time();
    let ops_a = sink.finish()?;
    let phase_a = PhaseReport {
        ops: ops_a,
        time: start.elapsed(),
        digests,
    };
    if cache.keys != run.cache_keys || cache.values != run.cache_values {
        return Err(CheckError::Differs("cache"));
    }
    let expected = Cache::expected_size(d.N, d.C, d.L, params.arch.D);
    if cache.size() != expected {
        return Err(CheckError::CacheSize {
            got: cache.size(),
            expected,
        });
    }

    let start = Instant::now();
    let mut sink = CheckSink::new("b", &run.trace_b, &run.trace_tensors);
    let mut ops = Ops::new(params, &mut sink)?;
    let logits = phase_b(&mut ops, &cache, &run.test_features, &run.test_targets)?;
    let proba = predict(&mut ops, &logits, d.n_classes)?;
    merge(&mut stats, &ops.stats);
    let digests = sink.digest_time();
    let ops_b = sink.finish()?;
    let phase_b = PhaseReport {
        ops: ops_b,
        time: start.elapsed(),
        digests,
    };
    if logits != run.logits {
        return Err(CheckError::Differs("logits"));
    }
    if proba != run.proba {
        return Err(CheckError::Differs("probabilities"));
    }
    Ok(RunCheck {
        cache,
        logits,
        phase_a,
        phase_b,
        stats,
    })
}

/// The one-shot pass of `qtab.reference` on the training and the test rows together
/// gives `logits`, the logits of phase A followed by phase B. Returns its time; it
/// runs without a trace.
pub fn check_one_shot(params: &Params, run: &Run, logits: &IntTensor) -> Result<Duration> {
    let start = Instant::now();
    let features = IntTensor::concat(0, &[&run.train_features, &run.test_features]);
    let targets = IntTensor::concat(0, &[&run.train_targets, &run.test_targets]);
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink)?;
    let one_shot = forward(&mut ops, &features, &targets, run.dims.N)?;
    if one_shot != *logits {
        return Err(CheckError::Differs("one-shot logits"));
    }
    Ok(start.elapsed())
}

/// Each of the test rows `rows`, alone through phase B over `cache`, gives its row
/// of `logits`.
pub fn check_rows(
    params: &Params,
    run: &Run,
    cache: &Cache,
    logits: &IntTensor,
    rows: &[usize],
) -> Result<()> {
    let mut sink = NullSink;
    for &m in rows {
        let mut ops = Ops::new(params, &mut sink)?;
        let alone = phase_b(
            &mut ops,
            cache,
            &run.test_features.slice(0, m, m + 1),
            &run.test_targets.slice(0, m, m + 1),
        )?;
        if alone != logits.slice(0, m, m + 1) {
            return Err(CheckError::Row(m));
        }
    }
    Ok(())
}
