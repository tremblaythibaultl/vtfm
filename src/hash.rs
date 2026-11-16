//! The hash of the crate: BLAKE2s-256 (`speed.md`, Section 4), for the Merkle trees of
//! WHIR and of the trivial commitment, for the Fiat-Shamir transcript, and for the
//! digests of the statements. The proofs are never recursed into, so that a hash of
//! the field buys nothing, and `blake2s_simd` hashes eight messages at once on AVX2.
//! `WhirParams::describe` names it, so that the label of `com_W` and every statement
//! bind it.
//!
//! A Merkle digest of WHIR is four Goldilocks elements, so that the commitments, the
//! openings and the transcript's observation of a root are vectors of the field: the
//! 32 bytes of the hash read as four little-endian words, each reduced modulo p, which
//! loses less than 2^-31 of a bit per word. A leaf and a node are told apart by the
//! personalisation of their parameters, `leaf` and `node`, so that the two never share
//! a function and a leaf of 16 elements is two blocks of BLAKE2s; every other use of
//! the hash (`ByteHash`) is the plain BLAKE2s-256. The leaf of a tree of several
//! stacks (`pcs::whir`) is a chain over the stacks of the rows at one position, under
//! a third personalisation, `chain`: `d_i = H(d_{i-1} || row_i)` from `d_0 = 0`, so
//! that the stacks are hashed one at a time and only the 32 bytes of `d` are kept per
//! position.

use std::sync::LazyLock;

use blake2s_simd::Params;
use blake2s_simd::many::{HashManyJob, hash_many};
use p3_field::{PackedValue, PrimeCharacteristicRing, PrimeField64};
use p3_symmetric::{CryptographicHasher, PseudoCompressionFunction};

use crate::poly::F;

/// The name of the hash, which the statements bind (`WhirParams::describe`).
pub const NAME: &str = "blake2s-256";

fn params(personal: &[u8]) -> Params {
    let mut p = Params::new();
    p.hash_length(32).personal(personal);
    p
}

static LEAF: LazyLock<Params> = LazyLock::new(|| params(b"leaf"));
static NODE: LazyLock<Params> = LazyLock::new(|| params(b"node"));
static CHAIN: LazyLock<Params> = LazyLock::new(|| params(b"chain"));

/// The digests of `messages`, of equal lengths, back to back, under `params`, through
/// the lanes of `blake2s_simd`.
fn many(params: &Params, messages: &[u8], out: &mut [[u8; 32]]) {
    let len = messages.len() / out.len();
    for (ins, outs) in messages
        .chunks(MAX_LANES * len)
        .zip(out.chunks_mut(MAX_LANES))
    {
        let n = outs.len();
        let mut jobs: [HashManyJob; MAX_LANES] = std::array::from_fn(|i| {
            let i = i % n;
            HashManyJob::new(params, &ins[i * len..(i + 1) * len])
        });
        hash_many(jobs[..n].iter_mut());
        for (o, j) in outs.iter_mut().zip(&jobs) {
            *o = *j.to_hash().as_array();
        }
    }
}

/// BLAKE2s-256 of bytes: the hash of the transcript, of the statements' digests and
/// of the trivial commitment's tree.
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteHash;

impl CryptographicHasher<u8, [u8; 32]> for ByteHash {
    fn hash_iter<I>(&self, input: I) -> [u8; 32]
    where
        I: IntoIterator<Item = u8>,
    {
        *Params::new()
            .hash(&input.into_iter().collect::<Vec<u8>>())
            .as_array()
    }

    fn hash_iter_slices<'a, I>(&self, input: I) -> [u8; 32]
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut state = Params::new().to_state();
        for part in input {
            state.update(part);
        }
        *state.finalize().as_array()
    }
}

/// A digest as four field elements.
fn to_field(bytes: &[u8; 32]) -> [F; 4] {
    std::array::from_fn(|i| {
        F::from_u64(u64::from_le_bytes(
            bytes[8 * i..8 * i + 8].try_into().expect("8 bytes"),
        ))
    })
}

fn bytes_of(x: F) -> [u8; 8] {
    x.as_canonical_u64().to_le_bytes()
}

/// The hash of `messages` under `params`, all of `len` bytes, back to back, one per
/// lane of `T`: the lanes of a packed digest, or a scalar one.
fn lanes<T: PackedValue<Value = F>>(params: &Params, messages: &[u8], len: usize) -> [T; 4] {
    let mut out = [[0u8; 32]; MAX_LANES];
    let out = &mut out[..T::WIDTH];
    debug_assert_eq!(messages.len(), len * T::WIDTH);
    many(params, messages, out);
    let digests: Vec<[F; 4]> = out.iter().map(to_field).collect();
    std::array::from_fn(|i| T::from_fn(|lane| digests[lane][i]))
}

/// The widest packing of Goldilocks, AVX-512's.
const MAX_LANES: usize = 16;

thread_local! {
    /// The columns of the packed rows being hashed, and their messages.
    static SCRATCH: std::cell::RefCell<(Vec<F>, Vec<u8>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// The hash of a Merkle leaf, a row of field elements: of one row (`T = F`), or of
/// one row per lane of a packed `T`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LeafHash;

impl<T: PackedValue<Value = F>> CryptographicHasher<T, [T; 4]> for LeafHash {
    fn hash_iter<I>(&self, input: I) -> [T; 4]
    where
        I: IntoIterator<Item = T>,
    {
        SCRATCH.with_borrow_mut(|(values, messages)| {
            // The values row-major per column: lane `l` of column `j` at `j * W + l`.
            values.clear();
            for c in input {
                values.extend_from_slice(c.as_slice());
            }
            let w = T::WIDTH;
            let columns = values.len() / w;
            let len = 8 * columns;
            messages.clear();
            messages.resize(len * w, 0);
            for (lane, m) in messages.chunks_exact_mut(len).enumerate() {
                for j in 0..columns {
                    m[8 * j..8 + 8 * j].copy_from_slice(&bytes_of(values[j * w + lane]));
                }
            }
            lanes(&LEAF, messages, len)
        })
    }

    fn hash_iter_slices<'a, I>(&self, input: I) -> [T; 4]
    where
        I: IntoIterator<Item = &'a [T]>,
        T: 'a,
    {
        self.hash_iter(input.into_iter().flatten().copied())
    }
}

/// One link of the chain of a tree's leaf: `H(digest || row)` under `chain`.
pub fn chain_one(digest: &[F; 4], row: &[F]) -> [F; 4] {
    let mut state = CHAIN.to_state();
    for &x in digest.iter().chain(row) {
        state.update(&bytes_of(x));
    }
    to_field(state.finalize().as_array())
}

/// The links of the chains of every position at once: `digests[j]` becomes
/// `H(digests[j] || rows[j])`, for `rows` of `width` elements back to back, through the
/// lanes of `blake2s_simd` and the threads of rayon.
pub fn chain_rows(digests: &mut [[F; 4]], rows: &[F], width: usize) {
    use rayon::prelude::*;
    assert_eq!(rows.len(), digests.len() * width);
    let len = 8 * (4 + width);
    digests
        .par_chunks_mut(MAX_LANES)
        .zip(rows.par_chunks(MAX_LANES * width))
        .for_each(|(ds, rs)| {
            let mut messages = vec![0u8; len * ds.len()];
            for ((m, d), r) in messages
                .chunks_exact_mut(len)
                .zip(ds.iter())
                .zip(rs.chunks(width))
            {
                for (j, &x) in d.iter().chain(r).enumerate() {
                    m[8 * j..8 + 8 * j].copy_from_slice(&bytes_of(x));
                }
            }
            let mut out = [[0u8; 32]; MAX_LANES];
            many(&CHAIN, &messages, &mut out[..ds.len()]);
            for (d, o) in ds.iter_mut().zip(&out) {
                *d = to_field(o);
            }
        });
}

/// The compression of two Merkle digests into their parent's, of one pair or of one
/// pair per lane of a packed `T`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NodeHash;

const NODE_LEN: usize = 64;

impl<T: PackedValue<Value = F>> PseudoCompressionFunction<[T; 4], 2> for NodeHash {
    fn compress(&self, input: [[T; 4]; 2]) -> [T; 4] {
        let mut messages = [0u8; NODE_LEN * MAX_LANES];
        let messages = &mut messages[..NODE_LEN * T::WIDTH];
        for (lane, m) in messages.chunks_exact_mut(NODE_LEN).enumerate() {
            for (j, x) in input.iter().flatten().enumerate() {
                m[8 * j..8 + 8 * j].copy_from_slice(&bytes_of(x.as_slice()[lane]));
            }
        }
        lanes(&NODE, messages, NODE_LEN)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::Field;

    use super::*;

    type Packed = <F as Field>::Packing;

    /// The packed hashes agree lane by lane with the scalar ones, which the verifier
    /// runs, and a leaf, a node and the plain hash of the same bytes differ.
    #[test]
    fn packed_matches_scalar() {
        let rows: Vec<Vec<F>> = (0..Packed::WIDTH)
            .map(|l| {
                (0..19)
                    .map(|j| F::from_u64((l * 1000 + j) as u64))
                    .collect()
            })
            .collect();
        let columns: Vec<Packed> = (0..19).map(|j| Packed::from_fn(|l| rows[l][j])).collect();
        let packed: [Packed; 4] = LeafHash.hash_iter(columns.iter().copied());
        let scalar: Vec<[F; 4]> = rows.iter().map(|r| LeafHash.hash_slice(r)).collect();
        for (l, s) in scalar.iter().enumerate() {
            assert_eq!(packed.map(|p| p.as_slice()[l]), *s);
        }
        let pairs: [[Packed; 4]; 2] = [packed, packed.map(|p| p.square())];
        let parents = NodeHash.compress(pairs);
        for l in 0..Packed::WIDTH {
            let children = pairs.map(|d| d.map(|x| x.as_slice()[l]));
            assert_eq!(
                parents.map(|p| p.as_slice()[l]),
                NodeHash.compress(children)
            );
        }
        assert_ne!(scalar[0], scalar[1]);
        let values: Vec<F> = (0..8).map(|j| F::from_u64(j + 1)).collect();
        let pair = [
            std::array::from_fn(|i| values[i]),
            std::array::from_fn(|i| values[i + 4]),
        ];
        let leaf = LeafHash.hash_slice(&values);
        assert_ne!(leaf, NodeHash.compress(pair));
        let bytes: Vec<u8> = values.iter().flat_map(|&x| bytes_of(x)).collect();
        assert_ne!(leaf, to_field(&ByteHash.hash_slice(&bytes)));
    }

    /// The chain of many positions agrees with the chain of one, and differs from the
    /// leaf of the same row.
    #[test]
    fn chain_rows_matches_one() {
        let width = 16;
        let n = 37;
        let rows: Vec<F> = (0..n * width)
            .map(|j| F::from_u64(j as u64 * 7 + 3))
            .collect();
        let mut digests = vec![[F::ZERO; 4]; n];
        chain_rows(&mut digests, &rows, width);
        chain_rows(&mut digests, &rows, width);
        for (j, d) in digests.iter().enumerate() {
            let row = &rows[j * width..(j + 1) * width];
            assert_eq!(*d, chain_one(&chain_one(&[F::ZERO; 4], row), row));
        }
        assert_ne!(
            chain_one(&[F::ZERO; 4], &rows[..width]),
            LeafHash.hash_slice(&rows[..width])
        );
    }

    /// The plain hash is BLAKE2s-256, by a vector of RFC 7693, in one piece or many.
    #[test]
    fn blake2s_of_abc() {
        let want = "508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982";
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(ByteHash.hash_slice(b"abc")), want);
        assert_eq!(hex(ByteHash.hash_iter_slices([&b"a"[..], b"bc"])), want);
        assert_eq!(hex(ByteHash.hash_iter(b"abc".iter().copied())), want);
    }
}
