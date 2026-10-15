//! Integer TabPFN v2: the v1 semantics, the parameter and witness files, phases A and B
//! and the trace.
//!
//! At milestone M0 this module reads the files written by
//! `quantization_experiments/scripts/export_zktfm.py` and checks them. The integer
//! forward pass is milestone M1. Nothing here computes in floating point.

pub mod export;
pub mod tensor;

pub use export::{Params, Run};
pub use tensor::IntTensor;
