//! The trace: the integer output of every operation, keyed by site, as the Python
//! `QuantOps(trace=...)` records it. The sinks stream, since the traced tensors of a
//! run at N = 1024 add up to tens of gigabytes: a tensor is digested or compared on
//! the spot and then dropped.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use super::export::TraceEntry;
use super::tensor::IntTensor;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TraceError {
    #[error(
        "trace {phase}[{index}]: got {key} {shape:?}, expected {expected_key} {expected_shape:?}"
    )]
    Key {
        phase: String,
        index: usize,
        key: String,
        shape: Vec<usize>,
        expected_key: String,
        expected_shape: Vec<usize>,
    },
    #[error("trace {phase}[{index}] {key}: digest mismatch{detail}")]
    Digest {
        phase: String,
        index: usize,
        key: String,
        /// `, first difference at flat index i: got x, expected y` when the run stores the tensor.
        detail: String,
    },
    #[error("trace {phase}: {got} operations, expected {expected}")]
    Count {
        phase: String,
        got: usize,
        expected: usize,
    },
}

/// A trace error, boxed since it names keys, shapes and values.
pub type TraceResult<T> = std::result::Result<T, Box<TraceError>>;

/// Receives every traced operation in order.
pub trait TraceSink {
    fn record(&mut self, key: &str, tensor: &IntTensor) -> TraceResult<()>;
}

/// Drops everything.
pub struct NullSink;

impl TraceSink for NullSink {
    fn record(&mut self, _key: &str, _tensor: &IntTensor) -> TraceResult<()> {
        Ok(())
    }
}

/// Keeps the key, the shape and the digest of every operation, as the export does.
#[derive(Default)]
pub struct DigestSink {
    pub entries: Vec<TraceEntry>,
}

impl TraceSink for DigestSink {
    fn record(&mut self, key: &str, tensor: &IntTensor) -> TraceResult<()> {
        self.entries.push(TraceEntry(
            key.to_string(),
            tensor.shape.clone(),
            tensor.digest(),
        ));
        Ok(())
    }
}

/// Compares every operation with the expected trace of one phase and fails at the
/// first difference. When the run stores the traced tensors, the error names the
/// first differing value.
pub struct CheckSink<'a> {
    phase: &'a str,
    expected: &'a [TraceEntry],
    stored: &'a BTreeMap<String, IntTensor>,
    index: usize,
    digest_time: Duration,
}

impl<'a> CheckSink<'a> {
    pub fn new(
        phase: &'a str,
        expected: &'a [TraceEntry],
        stored: &'a BTreeMap<String, IntTensor>,
    ) -> Self {
        Self {
            phase,
            expected,
            stored,
            index: 0,
            digest_time: Duration::ZERO,
        }
    }

    /// Time spent hashing the traced tensors.
    pub fn digest_time(&self) -> Duration {
        self.digest_time
    }

    /// Every expected operation must have been traced.
    pub fn finish(self) -> TraceResult<usize> {
        if self.index != self.expected.len() {
            return Err(Box::new(TraceError::Count {
                phase: self.phase.to_string(),
                got: self.index,
                expected: self.expected.len(),
            }));
        }
        Ok(self.index)
    }
}

impl TraceSink for CheckSink<'_> {
    fn record(&mut self, key: &str, tensor: &IntTensor) -> TraceResult<()> {
        let index = self.index;
        let Some(entry) = self.expected.get(index) else {
            return Err(Box::new(TraceError::Count {
                phase: self.phase.to_string(),
                got: index + 1,
                expected: self.expected.len(),
            }));
        };
        if entry.0 != key || entry.1 != tensor.shape {
            return Err(Box::new(TraceError::Key {
                phase: self.phase.to_string(),
                index,
                key: key.to_string(),
                shape: tensor.shape.clone(),
                expected_key: entry.0.clone(),
                expected_shape: entry.1.clone(),
            }));
        }
        let start = Instant::now();
        let digest = tensor.digest();
        self.digest_time += start.elapsed();
        if entry.2 != digest {
            let stored_key = format!("trace_{}/{index:05}/{key}", self.phase);
            let detail = match self.stored.get(&stored_key) {
                Some(expected) => expected
                    .data
                    .iter()
                    .zip(&tensor.data)
                    .position(|(e, g)| e != g)
                    .map(|i| {
                        format!(
                            ", first difference at flat index {i}: got {}, expected {}",
                            tensor.data[i], expected.data[i]
                        )
                    })
                    .unwrap_or_else(|| ", stored tensor is equal (digest bug?)".into()),
                None => String::new(),
            };
            return Err(Box::new(TraceError::Digest {
                phase: self.phase.to_string(),
                index,
                key: key.to_string(),
                detail,
            }));
        }
        self.index += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_sink_reports_the_first_difference() {
        let t = IntTensor::new(vec![2], vec![3, 4]);
        let expected = vec![TraceEntry("a:op".into(), vec![2], t.digest())];
        let mut stored = BTreeMap::new();
        stored.insert("trace_x/00000/a:op".to_string(), t.clone());

        let mut sink = CheckSink::new("x", &expected, &stored);
        sink.record("a:op", &t).unwrap();
        assert_eq!(sink.finish().unwrap(), 1);

        let mut sink = CheckSink::new("x", &expected, &stored);
        let wrong = IntTensor::new(vec![2], vec![3, 5]);
        let err = sink.record("a:op", &wrong).unwrap_err().to_string();
        assert!(err.contains("flat index 1: got 5, expected 4"), "{err}");

        let mut sink = CheckSink::new("x", &expected, &stored);
        assert!(sink.record("b:op", &t).is_err());
        let sink = CheckSink::new("x", &expected, &stored);
        assert!(sink.finish().is_err());
    }
}
