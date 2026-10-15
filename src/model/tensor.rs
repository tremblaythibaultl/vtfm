//! Integer tensors in row-major order, as the export stores them.

use sha2::{Digest, Sha256};

/// A tensor of `i64` values in C order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntTensor {
    pub shape: Vec<usize>,
    pub data: Vec<i64>,
}

impl IntTensor {
    pub fn new(shape: Vec<usize>, data: Vec<i64>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape {shape:?} does not match {} values",
            data.len()
        );
        Self { shape, data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Value at a multi-index, row-major.
    pub fn get(&self, index: &[usize]) -> i64 {
        assert_eq!(index.len(), self.shape.len());
        let mut flat = 0;
        for (i, &n) in index.iter().zip(&self.shape) {
            assert!(*i < n);
            flat = flat * n + i;
        }
        self.data[flat]
    }

    pub fn max_abs(&self) -> i64 {
        self.data.iter().map(|v| v.abs()).max().unwrap_or(0)
    }

    /// Bits of a signed integer of this magnitude, sign included.
    pub fn signed_bits(&self) -> u32 {
        64 - self.max_abs().leading_zeros() + 1
    }

    /// SHA-256 of the little-endian bytes of the values, as `export_zktfm.py` computes it.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        for v in &self.data {
            hasher.update(v.to_le_bytes());
        }
        hex(&hasher.finalize())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::IntTensor;

    /// The digest of `export_zktfm.py`: SHA-256 of the little-endian int64 bytes.
    #[test]
    fn digest_matches_python() {
        let t = IntTensor::new(vec![2, 2], vec![1, -1, 1 << 40, 0]);
        assert_eq!(
            t.digest(),
            "fd052c3daf0593ab77fa4f55c6ef96790f13586f0c68e0e40ee329c54efeabbb"
        );
        assert_eq!(t.signed_bits(), 42);
        assert_eq!(t.get(&[1, 0]), 1 << 40);
    }
}
