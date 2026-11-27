//! Integer TabPFN v2: the v2 semantics, the parameter and witness files, phases A and B,
//! the one-shot pass and the trace.
//!
//! `export` reads the files written by `quantization_experiments/scripts/export_zktfm.py`;
//! `ops` is the integer primitives on `i64` with checked arithmetic, the calibrated
//! clamps and the per-site statistics; `forward` is the forward pass on those
//! primitives, under the site names of the Python; `trace` streams the output of every
//! operation to a digest or to a comparison with the exported trace; `check` is the
//! checks of a run against its export, which the tests and `check-model` share.
//! `taco_export` and `taco` are the files and the forward pass of TACO (T1): the
//! compressor, the MLP and the predictor from a stream, on the same primitives.
//! `widths` derives the widths of the sites whose clamp no proof contains, the scores,
//! the sums and the LayerNorm outputs, as the worst case of their operands.
//! Nothing here computes in floating point: the tables are inputs.

pub mod check;
pub mod export;
pub mod forward;
pub mod ops;
pub mod taco;
pub mod taco_export;
pub mod tensor;
pub mod trace;
pub mod widths;

pub use check::{CheckError, RunCheck, check_one_shot, check_rows, check_run};
pub use export::{Params, Run};
pub use forward::{
    Cache, attend_column, embed, feature_block, forward, item_residual_and_mlp, phase_a,
    phase_a_block, phase_b, predict,
};
pub use ops::{LayerNormStats, ModelError, Ops, SiteStats, layernorm_stats};
pub use taco::{TacoError, TacoOutput, check_taco_run, taco_forward};
pub use taco_export::{TacoParams, TacoRun};
pub use tensor::IntTensor;
pub use trace::{CheckSink, NullSink, TraceError, TraceSink};
