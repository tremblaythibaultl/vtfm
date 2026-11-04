//! The hash of a proof: Poseidon2 over Goldilocks, the default, or Keccak-256, for the
//! Merkle trees of WHIR and for the Fiat-Shamir transcript alike (`speed.md`). The
//! proofs are never recursed into, so that an algebraic hash buys nothing, while
//! Keccak-256 runs eight messages at once on AVX-512 through `p3-keccak`.
//!
//! The choice is a parameter of the commitment (`WhirParams::hash`), which its
//! `describe` and hence the label of `com_W` and every statement bind, and from which
//! the provers and verifiers seed their transcripts (`Pcs::transcript`). Both hashes
//! give a Merkle digest of four Goldilocks elements, so that the commitments, the
//! openings and the transcript's observation of a root keep their types: under
//! Keccak-256, a digest is the 32 bytes of the hash read as four little-endian words,
//! each reduced modulo p, which loses less than 2^-31 of a bit per word. A leaf is
//! hashed with a leading byte 0 and a node with a leading byte 1, so that the two
//! never share an input.

use p3_field::{PackedValue, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::{Poseidon2Goldilocks, default_goldilocks_poseidon2_8};
use p3_keccak::Keccak256Hash;
use p3_symmetric::{
    CryptographicHasher, PaddingFreeSponge, PseudoCompressionFunction, TruncatedPermutation,
};

use crate::poly::F;

type Perm = Poseidon2Goldilocks<8>;
type PoseidonLeaf = PaddingFreeSponge<Perm, 8, 4, 4>;
type PoseidonNode = TruncatedPermutation<Perm, 2, 4, 8>;

/// The hash of the Merkle trees and of the transcript.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProofHash {
    #[default]
    Poseidon2,
    Keccak,
}

impl ProofHash {
    pub fn name(self) -> &'static str {
        match self {
            ProofHash::Poseidon2 => "poseidon2",
            ProofHash::Keccak => "keccak",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "poseidon2" => Some(ProofHash::Poseidon2),
            "keccak" => Some(ProofHash::Keccak),
            _ => None,
        }
    }

    /// The hash of the Merkle leaves and the compression of its nodes.
    pub fn merkle(self) -> (LeafHash, NodeHash) {
        match self {
            ProofHash::Poseidon2 => {
                let perm = default_goldilocks_poseidon2_8();
                (
                    LeafHash::Poseidon2(PoseidonLeaf::new(perm.clone())),
                    NodeHash::Poseidon2(PoseidonNode::new(perm)),
                )
            }
            ProofHash::Keccak => (LeafHash::Keccak, NodeHash::Keccak),
        }
    }
}

/// The hash of `WhirParams::default()` and of `new_transcript`: Poseidon2, or, under
/// the feature `test-hooks` only, which the binary is built without, the hash
/// `ZKTFM_HASH` names, read once, so that the test suite runs under Keccak-256
/// (`ZKTFM_HASH=keccak`); the binary's `--hash` is the option of a run.
pub fn default_hash() -> ProofHash {
    #[cfg(feature = "test-hooks")]
    {
        static HASH: std::sync::OnceLock<ProofHash> = std::sync::OnceLock::new();
        *HASH.get_or_init(|| match std::env::var("ZKTFM_HASH") {
            Ok(name) => ProofHash::parse(&name).expect("ZKTFM_HASH: poseidon2 or keccak"),
            Err(_) => ProofHash::Poseidon2,
        })
    }
    #[cfg(not(feature = "test-hooks"))]
    ProofHash::Poseidon2
}

const LEAF: u8 = 0;
const NODE: u8 = 1;

/// A Keccak-256 digest as four field elements.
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

/// Keccak-256 of `messages`, all of `len` bytes, back to back, one per lane of `T`:
/// the lanes of a packed digest, or a scalar one.
fn keccak_lanes<T: PackedValue<Value = F>>(messages: &[u8], len: usize) -> [T; 4] {
    let mut out = [[0u8; 32]; MAX_LANES];
    let out = &mut out[..T::WIDTH];
    debug_assert_eq!(messages.len(), len * T::WIDTH);
    Keccak256Hash.hash_many(messages, out);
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
#[derive(Clone)]
pub enum LeafHash {
    Poseidon2(PoseidonLeaf),
    Keccak,
}

impl std::fmt::Debug for LeafHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LeafHash::Poseidon2(_) => write!(f, "LeafHash::Poseidon2"),
            LeafHash::Keccak => write!(f, "LeafHash::Keccak"),
        }
    }
}

impl<T> CryptographicHasher<T, [T; 4]> for LeafHash
where
    T: PackedValue<Value = F>,
    PoseidonLeaf: CryptographicHasher<T, [T; 4]>,
{
    fn hash_iter<I>(&self, input: I) -> [T; 4]
    where
        I: IntoIterator<Item = T>,
    {
        match self {
            LeafHash::Poseidon2(h) => h.hash_iter(input),
            LeafHash::Keccak => SCRATCH.with_borrow_mut(|(values, messages)| {
                // The values row-major per column: lane `l` of column `j` at `j * W + l`.
                values.clear();
                for c in input {
                    values.extend_from_slice(c.as_slice());
                }
                let w = T::WIDTH;
                let columns = values.len() / w;
                let len = 1 + 8 * columns;
                messages.clear();
                messages.resize(len * w, 0);
                for (lane, m) in messages.chunks_exact_mut(len).enumerate() {
                    m[0] = LEAF;
                    for j in 0..columns {
                        m[1 + 8 * j..9 + 8 * j].copy_from_slice(&bytes_of(values[j * w + lane]));
                    }
                }
                keccak_lanes(messages, len)
            }),
        }
    }

    fn hash_iter_slices<'a, I>(&self, input: I) -> [T; 4]
    where
        I: IntoIterator<Item = &'a [T]>,
        T: 'a,
    {
        match self {
            LeafHash::Poseidon2(h) => h.hash_iter_slices(input),
            LeafHash::Keccak => self.hash_iter(input.into_iter().flatten().copied()),
        }
    }
}

/// The compression of two Merkle digests into their parent's, of one pair or of one
/// pair per lane of a packed `T`.
#[derive(Clone)]
pub enum NodeHash {
    Poseidon2(PoseidonNode),
    Keccak,
}

const NODE_LEN: usize = 1 + 64;

impl std::fmt::Debug for NodeHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NodeHash::Poseidon2(_) => write!(f, "NodeHash::Poseidon2"),
            NodeHash::Keccak => write!(f, "NodeHash::Keccak"),
        }
    }
}

impl<T> PseudoCompressionFunction<[T; 4], 2> for NodeHash
where
    T: PackedValue<Value = F>,
    PoseidonNode: PseudoCompressionFunction<[T; 4], 2>,
{
    fn compress(&self, input: [[T; 4]; 2]) -> [T; 4] {
        match self {
            NodeHash::Poseidon2(c) => c.compress(input),
            NodeHash::Keccak => {
                let mut messages = [0u8; NODE_LEN * MAX_LANES];
                let messages = &mut messages[..NODE_LEN * T::WIDTH];
                for (lane, m) in messages.chunks_exact_mut(NODE_LEN).enumerate() {
                    m[0] = NODE;
                    for (j, x) in input.iter().flatten().enumerate() {
                        m[1 + 8 * j..9 + 8 * j].copy_from_slice(&bytes_of(x.as_slice()[lane]));
                    }
                }
                keccak_lanes(messages, NODE_LEN)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use p3_field::Field;

    use super::*;

    type Packed = <F as Field>::Packing;

    /// The packed hashes agree lane by lane with the scalar ones, which the verifier
    /// runs, under both hashes.
    #[test]
    fn packed_matches_scalar() {
        for hash in [ProofHash::Poseidon2, ProofHash::Keccak] {
            let (leaf, node) = hash.merkle();
            let rows: Vec<Vec<F>> = (0..Packed::WIDTH)
                .map(|l| {
                    (0..19)
                        .map(|j| F::from_u64((l * 1000 + j) as u64))
                        .collect()
                })
                .collect();
            let columns: Vec<Packed> = (0..19).map(|j| Packed::from_fn(|l| rows[l][j])).collect();
            let packed: [Packed; 4] = leaf.hash_iter(columns.iter().copied());
            let scalar: Vec<[F; 4]> = rows.iter().map(|r| leaf.hash_slice(r)).collect();
            for (l, s) in scalar.iter().enumerate() {
                assert_eq!(packed.map(|p| p.as_slice()[l]), *s);
            }
            let pairs: [[Packed; 4]; 2] = [packed, packed.map(|p| p.square())];
            let parents = node.compress(pairs);
            for l in 0..Packed::WIDTH {
                let children = pairs.map(|d| d.map(|x| x.as_slice()[l]));
                assert_eq!(parents.map(|p| p.as_slice()[l]), node.compress(children));
            }
            assert_ne!(scalar[0], scalar[1]);
        }
        // The two hashes differ.
        let row = [F::ONE, F::TWO];
        assert_ne!(
            ProofHash::Poseidon2.merkle().0.hash_slice(&row),
            ProofHash::Keccak.merkle().0.hash_slice(&row)
        );
    }
}
