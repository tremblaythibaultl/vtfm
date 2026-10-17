//! Integer tensors in row-major order, as the export stores them, and the few
//! shape operations the forward pass needs: slices, selections, concatenations and
//! the head split. None of them does arithmetic.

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

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Length of the last axis.
    pub fn last_dim(&self) -> usize {
        *self.shape.last().expect("a tensor with at least one axis")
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
        signed_bits(self.max_abs())
    }

    /// SHA-256 of the little-endian bytes of the values, as `export_zktfm.py` computes it.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 8 * 4096];
        for chunk in self.data.chunks(4096) {
            for (bytes, v) in buffer.chunks_exact_mut(8).zip(chunk) {
                bytes.copy_from_slice(&v.to_le_bytes());
            }
            hasher.update(&buffer[..8 * chunk.len()]);
        }
        hex(&hasher.finalize())
    }

    /// The same values with another shape of the same size.
    pub fn reshape(mut self, shape: Vec<usize>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), self.data.len());
        self.shape = shape;
        self
    }

    /// `self[.., start..end, ..]` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Self {
        let (outer, len, inner) = self.split_at_axis(axis);
        assert!(start <= end && end <= len, "slice {start}..{end} of {len}");
        let mut data = Vec::with_capacity(outer * (end - start) * inner);
        for o in 0..outer {
            let base = (o * len + start) * inner;
            data.extend_from_slice(&self.data[base..base + (end - start) * inner]);
        }
        let mut shape = self.shape.clone();
        shape[axis] = end - start;
        Self::new(shape, data)
    }

    /// `self[.., index, ..]` along `axis`, which disappears.
    pub fn select(&self, axis: usize, index: usize) -> Self {
        let mut out = self.slice(axis, index, index + 1);
        out.shape.remove(axis);
        out
    }

    /// Concatenation of tensors which agree on every axis but `axis`.
    pub fn concat(axis: usize, parts: &[&Self]) -> Self {
        let first = parts.first().expect("at least one tensor");
        let mut shape = first.shape.clone();
        shape[axis] = parts.iter().map(|p| p.shape[axis]).sum();
        for p in parts {
            assert_eq!(p.ndim(), first.ndim());
            for (ax, (&a, &b)) in p.shape.iter().zip(&first.shape).enumerate() {
                assert!(
                    ax == axis || a == b,
                    "concat shapes {:?} {:?}",
                    p.shape,
                    first.shape
                );
            }
        }
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let mut data = Vec::with_capacity(shape.iter().product());
        for o in 0..outer {
            for p in parts {
                let len = p.shape[axis] * inner;
                data.extend_from_slice(&p.data[o * len..(o + 1) * len]);
            }
        }
        Self::new(shape, data)
    }

    /// Tensors of the same shape stacked along a new `axis`.
    pub fn stack(axis: usize, parts: &[Self]) -> Self {
        let unsqueezed: Vec<Self> = parts
            .iter()
            .map(|p| {
                let mut shape = p.shape.clone();
                shape.insert(axis, 1);
                p.clone().reshape(shape)
            })
            .collect();
        let refs: Vec<&Self> = unsqueezed.iter().collect();
        Self::concat(axis, &refs)
    }

    /// `(.., S, H · D)` to `(.., H, S, D)`: head `h` is the lanes `[h · D, (h + 1) · D)`.
    pub fn heads(&self, n_heads: usize) -> Self {
        let n = self.ndim();
        assert!(n >= 2);
        let (s, hd) = (self.shape[n - 2], self.shape[n - 1]);
        assert_eq!(hd % n_heads, 0);
        let d = hd / n_heads;
        let outer: usize = self.shape[..n - 2].iter().product();
        let mut data = vec![0; self.data.len()];
        for o in 0..outer {
            for h in 0..n_heads {
                for i in 0..s {
                    let src = (o * s + i) * hd + h * d;
                    let dst = ((o * n_heads + h) * s + i) * d;
                    data[dst..dst + d].copy_from_slice(&self.data[src..src + d]);
                }
            }
        }
        let mut shape = self.shape[..n - 2].to_vec();
        shape.extend([n_heads, s, d]);
        Self::new(shape, data)
    }

    /// `(.., H, S, D)` to `(.., S, H · D)`, the inverse of `heads`.
    pub fn merge_heads(&self) -> Self {
        let n = self.ndim();
        assert!(n >= 3);
        let (h_n, s, d) = (self.shape[n - 3], self.shape[n - 2], self.shape[n - 1]);
        let outer: usize = self.shape[..n - 3].iter().product();
        let mut data = vec![0; self.data.len()];
        for o in 0..outer {
            for h in 0..h_n {
                for i in 0..s {
                    let src = ((o * h_n + h) * s + i) * d;
                    let dst = (o * s + i) * (h_n * d) + h * d;
                    data[dst..dst + d].copy_from_slice(&self.data[src..src + d]);
                }
            }
        }
        let mut shape = self.shape[..n - 3].to_vec();
        shape.extend([s, h_n * d]);
        Self::new(shape, data)
    }

    fn split_at_axis(&self, axis: usize) -> (usize, usize, usize) {
        assert!(axis < self.ndim(), "axis {axis} of {:?}", self.shape);
        let outer = self.shape[..axis].iter().product();
        let inner = self.shape[axis + 1..].iter().product();
        (outer, self.shape[axis], inner)
    }
}

/// Bits of a signed integer of magnitude `max_abs`, sign included.
pub fn signed_bits(max_abs: i64) -> u32 {
    64 - max_abs.leading_zeros() + 1
}

/// Bits of a non-negative integer, without a sign: the convention of `qtab.evaluate`
/// for max − score, the softmax row sum and the LayerNorm sum of squares.
pub fn unsigned_bits(value: i64) -> u32 {
    debug_assert!(value >= 0);
    64 - value.leading_zeros()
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
        // The chunked digest agrees with the one-shot digest beyond one buffer.
        let long = IntTensor::new(vec![10_000], (0..10_000).collect());
        let bytes: Vec<u8> = long.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        use sha2::Digest;
        let direct = super::hex(&sha2::Sha256::digest(&bytes));
        assert_eq!(long.digest(), direct);
    }

    #[test]
    fn shapes() {
        let t = IntTensor::new(vec![2, 3, 2], (0..12).collect());
        assert_eq!(t.slice(1, 2, 3).data, vec![4, 5, 10, 11]);
        assert_eq!(t.select(1, 2).shape, vec![2, 2]);
        assert_eq!(t.select(0, 1).data, (6..12).collect::<Vec<_>>());
        let c = IntTensor::concat(1, &[&t, &t.slice(1, 0, 1)]);
        assert_eq!(c.shape, vec![2, 4, 2]);
        assert_eq!(c.data[6..8], [0, 1]);
        let s = IntTensor::stack(1, &[t.select(1, 0), t.select(1, 1)]);
        assert_eq!(s, t.slice(1, 0, 2));
        // Heads: (S, H · D) with S = 2, H = 2, D = 3.
        let x = IntTensor::new(vec![2, 6], (0..12).collect());
        let h = x.heads(2);
        assert_eq!(h.shape, vec![2, 2, 3]);
        assert_eq!(h.data, vec![0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]);
        assert_eq!(h.merge_heads(), x);
    }
}
