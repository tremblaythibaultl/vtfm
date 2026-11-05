//! Keccak-256 against BLAKE2 on the work WHIR and the transcript give a hash
//! (`speed.md`). Every candidate gives a 32-byte digest, read as four Goldilocks
//! elements as in `zktfm::hash`. One line per measurement:
//!
//! - `leaf`, `node`: one thread, the hash of rows of 16 elements (128 bytes) and the
//!   compression of two digests (64 bytes), in ns per message, through the packed
//!   hashes of the trees (lanes of `Packing::WIDTH` rows);
//! - `merkle`: a Merkle commitment of 2^20 rows of 16 and of 32 field elements, the
//!   width of WHIR's first and later oracles, on rayon's pool (`RAYON_NUM_THREADS`),
//!   in ns per row;
//! - `transcript`: one thread, a round of a sumcheck (three extension elements
//!   observed, one sampled), in ns; and the grinding of 16 bits on the pool, in ms.
//!
//! The candidates: the crate's own hash, `zktfm::hash` (`crate`, BLAKE2s-256);
//! Keccak-256 through `p3-keccak`'s batch of lanes (`keccak`), and through its
//! `hash_iter` for the transcript; BLAKE2b-256 and BLAKE2s-256 of the `blake2` crate,
//! one message at a time; and those of `blake2b_simd` and `blake2s_simd`, through
//! their batch of lanes (`many::hash_many`, 4 lanes of BLAKE2b and 8 of BLAKE2s on
//! AVX2). A leaf or node is told apart by a leading byte (`byte`), or, for BLAKE2
//! only, by the personalisation of its parameter block (`personal`), as in
//! `zktfm::hash`, which keeps a leaf of 128 bytes to one block of BLAKE2b and two of
//! BLAKE2s.
//!
//!     RAYON_NUM_THREADS=32 cargo run --release --example hashes

use std::hint::black_box;
use std::time::Instant;

use blake2::Digest;
use p3_challenger::{FieldChallenger, HashChallenger, SerializingChallenger64};
use p3_commit::Mmcs;
use p3_field::{Field, PackedValue, PrimeCharacteristicRing, PrimeField64};
use p3_keccak::Keccak256Hash;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CryptographicHasher, PseudoCompressionFunction};
use zktfm::hash::{ByteHash, LeafHash, NAME, NodeHash};
use zktfm::poly::{EF, F};
use zktfm::sumcheck::grind::grind_smallest;

type Packed = <F as Field>::Packing;

/// The median time of `reps` runs of `f`, in seconds.
fn median(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64()
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[reps / 2]
}

/// The BLAKE2 candidates, each a hash of bytes to 32 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `blake2::Blake2b<U32>`, one message at a time.
    B2b,
    /// `blake2::Blake2s256`, one message at a time.
    B2s,
    /// `blake2b_simd`, its batch of lanes.
    B2bSimd,
    /// `blake2s_simd`, its batch of lanes.
    B2sSimd,
}

/// A BLAKE2 hash of bytes under a personalisation (empty: none).
#[derive(Clone)]
struct Blake2 {
    kind: Kind,
    b: blake2b_simd::Params,
    s: blake2s_simd::Params,
}

impl Blake2 {
    fn new(kind: Kind, personal: &[u8]) -> Self {
        assert!(personal.is_empty() || matches!(kind, Kind::B2bSimd | Kind::B2sSimd));
        let mut b = blake2b_simd::Params::new();
        b.hash_length(32).personal(personal);
        let mut s = blake2s_simd::Params::new();
        s.hash_length(32).personal(personal);
        Blake2 { kind, b, s }
    }

    fn one(&self, m: &[u8]) -> [u8; 32] {
        match self.kind {
            Kind::B2b => blake2::Blake2b::<blake2::digest::consts::U32>::digest(m).into(),
            Kind::B2s => blake2::Blake2s256::digest(m).into(),
            Kind::B2bSimd => *self.b.hash(m).as_bytes().first_chunk().unwrap(),
            Kind::B2sSimd => *self.s.hash(m).as_array(),
        }
    }
}

/// Up to `MAX` jobs of a batch of lanes, on the stack.
macro_rules! many {
    ($krate:ident, $params:expr, $input:expr, $out:expr) => {{
        const MAX: usize = 16;
        let len = $input.len() / $out.len();
        for (ins, outs) in $input.chunks(MAX * len).zip($out.chunks_mut(MAX)) {
            let n = outs.len();
            let mut jobs: [_; MAX] = std::array::from_fn(|i| {
                $krate::many::HashManyJob::new($params, &ins[(i % n) * len..(i % n + 1) * len])
            });
            $krate::many::hash_many(jobs[..n].iter_mut());
            for (o, j) in outs.iter_mut().zip(&jobs) {
                o.copy_from_slice(&j.to_hash().as_bytes()[..32]);
            }
        }
    }};
}

impl CryptographicHasher<u8, [u8; 32]> for Blake2 {
    fn hash_iter<I>(&self, input: I) -> [u8; 32]
    where
        I: IntoIterator<Item = u8>,
    {
        self.one(&input.into_iter().collect::<Vec<u8>>())
    }

    fn hash_iter_slices<'a, I>(&self, input: I) -> [u8; 32]
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        self.one(&input.into_iter().flatten().copied().collect::<Vec<u8>>())
    }

    fn hash_many(&self, input: &[u8], out: &mut [[u8; 32]]) {
        let len = input.len() / out.len();
        match self.kind {
            Kind::B2b | Kind::B2s => {
                for (m, o) in input.chunks_exact(len).zip(out) {
                    *o = self.one(m);
                }
            }
            Kind::B2bSimd => many!(blake2b_simd, &self.b, input, out),
            Kind::B2sSimd => many!(blake2s_simd, &self.s, input, out),
        }
    }
}

/// A candidate for the trees: the hash of a leaf and of a node, and whether each
/// message starts with its domain byte (0 for a leaf, 1 for a node).
#[derive(Clone)]
struct Bytes<H> {
    h: H,
    tag: Option<u8>,
}

const LEAF: u8 = 0;
const NODE: u8 = 1;

fn to_field(bytes: &[u8; 32]) -> [F; 4] {
    std::array::from_fn(|i| {
        F::from_u64(u64::from_le_bytes(
            bytes[8 * i..8 * i + 8].try_into().unwrap(),
        ))
    })
}

thread_local! {
    /// The columns of the packed rows being hashed, and their messages, as in
    /// `zktfm::hash`.
    static SCRATCH: std::cell::RefCell<(Vec<F>, Vec<u8>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl<H: CryptographicHasher<u8, [u8; 32]>> Bytes<H> {
    /// The digests of `values`, the lane `l` of column `j` at `j * W + l`, one
    /// message per lane of `T`.
    fn lanes<T: PackedValue<Value = F>>(&self, values: &[F], messages: &mut Vec<u8>) -> [T; 4] {
        let w = T::WIDTH;
        let columns = values.len() / w;
        let pre = self.tag.is_some() as usize;
        let len = pre + 8 * columns;
        messages.clear();
        messages.resize(len * w, 0);
        for (lane, m) in messages.chunks_exact_mut(len).enumerate() {
            if let Some(t) = self.tag {
                m[0] = t;
            }
            for j in 0..columns {
                m[pre + 8 * j..pre + 8 * j + 8]
                    .copy_from_slice(&values[j * w + lane].as_canonical_u64().to_le_bytes());
            }
        }
        let mut out = [[0u8; 32]; 16];
        let out = &mut out[..w];
        self.h.hash_many(messages, out);
        std::array::from_fn(|i| T::from_fn(|lane| to_field(&out[lane])[i]))
    }
}

impl<T, H> CryptographicHasher<T, [T; 4]> for Bytes<H>
where
    T: PackedValue<Value = F>,
    H: CryptographicHasher<u8, [u8; 32]>,
{
    fn hash_iter<I>(&self, input: I) -> [T; 4]
    where
        I: IntoIterator<Item = T>,
    {
        SCRATCH.with_borrow_mut(|(values, messages)| {
            values.clear();
            for c in input {
                values.extend_from_slice(c.as_slice());
            }
            self.lanes::<T>(values, messages)
        })
    }
}

impl<T, H> PseudoCompressionFunction<[T; 4], 2> for Bytes<H>
where
    T: PackedValue<Value = F>,
    H: CryptographicHasher<u8, [u8; 32]>,
{
    fn compress(&self, input: [[T; 4]; 2]) -> [T; 4] {
        let w = T::WIDTH;
        let mut values = [F::ZERO; 8 * 16];
        for (j, x) in input.iter().flatten().enumerate() {
            values[j * w..(j + 1) * w].copy_from_slice(x.as_slice());
        }
        SCRATCH.with_borrow_mut(|(_, messages)| self.lanes::<T>(&values[..8 * w], messages))
    }
}

/// A candidate: its name, its leaf and node hashes and its transcript's hash.
struct Candidate<H> {
    name: String,
    leaf: Bytes<H>,
    node: Bytes<H>,
    plain: H,
}

fn candidates() -> (Candidate<Keccak256Hash>, Vec<Candidate<Blake2>>) {
    let keccak = Candidate {
        name: "keccak, byte".into(),
        leaf: Bytes {
            h: Keccak256Hash,
            tag: Some(LEAF),
        },
        node: Bytes {
            h: Keccak256Hash,
            tag: Some(NODE),
        },
        plain: Keccak256Hash,
    };
    let mut blake = Vec::new();
    for (kind, name) in [
        (Kind::B2b, "blake2b (blake2)"),
        (Kind::B2s, "blake2s (blake2)"),
        (Kind::B2bSimd, "blake2b_simd"),
        (Kind::B2sSimd, "blake2s_simd"),
    ] {
        blake.push(Candidate {
            name: format!("{name}, byte"),
            leaf: Bytes {
                h: Blake2::new(kind, b""),
                tag: Some(LEAF),
            },
            node: Bytes {
                h: Blake2::new(kind, b""),
                tag: Some(NODE),
            },
            plain: Blake2::new(kind, b""),
        });
        if matches!(kind, Kind::B2bSimd | Kind::B2sSimd) {
            blake.push(Candidate {
                name: format!("{name}, personal"),
                leaf: Bytes {
                    h: Blake2::new(kind, b"leaf"),
                    tag: None,
                },
                node: Bytes {
                    h: Blake2::new(kind, b"node"),
                    tag: None,
                },
                plain: Blake2::new(kind, b""),
            });
        }
    }
    (keccak, blake)
}

/// The leaf and node of one candidate, one thread.
fn primitives<L, N>(name: &str, leaf: &L, node: &N)
where
    L: CryptographicHasher<Packed, [Packed; 4]>,
    N: PseudoCompressionFunction<[Packed; 4], 2>,
{
    let reps = 20_000;
    let w = Packed::WIDTH;
    let columns: Vec<Packed> = (0..16)
        .map(|j| Packed::from_fn(|l| F::from_u64((j * 31 + l) as u64)))
        .collect();
    let t = median(5, || {
        for _ in 0..reps {
            let d: [Packed; 4] = leaf.hash_iter(black_box(&columns).iter().copied());
            let _ = black_box(d);
        }
    });
    println!(
        "leaf,{name},1 thread,128 bytes,{:.1} ns per message ({w} lanes)",
        1e9 * t / (reps * w) as f64
    );
    let pair: [[Packed; 4]; 2] = [
        std::array::from_fn(|i| columns[i]),
        std::array::from_fn(|i| columns[i + 4]),
    ];
    let t = median(5, || {
        for _ in 0..reps {
            let _ = black_box(node.compress(black_box(pair)));
        }
    });
    println!(
        "node,{name},1 thread,64 bytes,{:.1} ns per message ({w} lanes)",
        1e9 * t / (reps * w) as f64
    );
}

fn merkle<L, N>(name: &str, leaf: L, node: N, threads: usize)
where
    L: CryptographicHasher<F, [F; 4]> + CryptographicHasher<Packed, [Packed; 4]> + Sync + Clone,
    N: PseudoCompressionFunction<[F; 4], 2>
        + PseudoCompressionFunction<[Packed; 4], 2>
        + Sync
        + Clone,
{
    let rows = 1 << 20;
    let tree = MerkleTreeMmcs::<Packed, Packed, L, N, 2, 4>::new(leaf, node, 0);
    for width in [16, 32] {
        let values: Vec<F> = (0..rows * width)
            .map(|i| F::from_u64(i as u64 * 7 + 1))
            .collect();
        let m = RowMajorMatrix::new(values, width);
        let t = median(5, || {
            black_box(tree.commit(vec![m.as_view()]).0);
        });
        println!(
            "merkle,{name},{threads} threads,rows of {width},{:.1} ns per row",
            1e9 * t / rows as f64
        );
    }
}

fn transcript<H>(name: &str, h: H, threads: usize)
where
    H: CryptographicHasher<u8, [u8; 32]> + Clone + Send + Sync,
{
    let reps = 100_000;
    let xs: Vec<EF> = (0..3).map(|i| EF::from_u64(i + 5)).collect();
    let mut t = SerializingChallenger64::<F, _>::new(HashChallenger::<u8, H, 32>::new(
        b"bench".to_vec(),
        h,
    ));
    let time = median(5, || {
        for _ in 0..reps {
            t.observe_algebra_slice(black_box(&xs));
            let _: EF = black_box(t.sample_algebra_element());
        }
    });
    println!(
        "transcript,{name},1 thread,round,{:.1} ns per round",
        1e9 * time / reps as f64
    );
    let grinds = 20;
    let time = median(3, || {
        for i in 0..grinds {
            let mut u = t.clone();
            u.observe_algebra_element(EF::from_u64(i));
            let _ = black_box(grind_smallest(&mut u, 16));
        }
    });
    println!(
        "grind,{name},{threads} threads,16 bits,{:.2} ms per grind",
        1e3 * time / grinds as f64
    );
}

/// The candidates agree with their references on one message, and the packed hashes
/// with the scalar ones lane by lane.
fn check(keccak: &Candidate<Keccak256Hash>, blake: &[Candidate<Blake2>]) {
    let m = [7u8; 129];
    for c in blake {
        let want: [u8; 32] = match c.plain.kind {
            Kind::B2b | Kind::B2bSimd => *blake2b_simd::Params::new()
                .hash_length(32)
                .hash(&m)
                .as_bytes()
                .first_chunk()
                .unwrap(),
            Kind::B2s | Kind::B2sSimd => blake2::Blake2s256::digest(m).into(),
        };
        assert_eq!(c.plain.one(&m), want, "{}", c.name);
        let mut out = [[0u8; 32]; 9];
        c.plain.hash_many(&[7u8; 129 * 9], &mut out);
        assert!(out.iter().all(|o| *o == want), "{}", c.name);
    }
    let row: Vec<F> = (0..16).map(|j| F::from_u64(j * 3 + 1)).collect();
    let theirs: [F; 4] = LeafHash.hash_slice(&row);
    let ours: Vec<[F; 4]> = std::iter::once(keccak.leaf.hash_slice(&row))
        .chain(blake.iter().map(|c| c.leaf.hash_slice(&row)))
        .collect();
    assert!(ours.contains(&theirs), "the crate's hash is a candidate");
    let columns: Vec<Packed> = (0..16)
        .map(|j| Packed::from_fn(|l| F::from_u64((j * 31 + l) as u64)))
        .collect();
    for c in blake {
        let packed: [Packed; 4] = c.leaf.hash_iter(columns.iter().copied());
        for l in 0..Packed::WIDTH {
            let r: Vec<F> = columns.iter().map(|x| x.as_slice()[l]).collect();
            let s: [F; 4] = c.leaf.hash_slice(&r);
            assert_eq!(packed.map(|p| p.as_slice()[l]), s, "{}", c.name);
        }
    }
}

fn main() {
    let threads = rayon::current_num_threads();
    let (keccak, blake) = candidates();
    check(&keccak, &blake);
    println!(
        "# {threads} threads, {} lanes of Goldilocks, blake2b_simd degree {}, blake2s_simd degree {}",
        Packed::WIDTH,
        blake2b_simd::many::degree(),
        blake2s_simd::many::degree()
    );
    let (leaf, node) = (LeafHash, NodeHash);
    let ours = format!("crate, {NAME}");
    primitives(&ours, &leaf, &node);
    primitives(&keccak.name, &keccak.leaf, &keccak.node);
    for c in &blake {
        primitives(&c.name, &c.leaf, &c.node);
    }
    transcript(&ours, ByteHash, threads);
    transcript("keccak, p3 hash_iter", Keccak256Hash, threads);
    for c in &blake {
        if c.name.ends_with("byte") {
            transcript(c.name.trim_end_matches(", byte"), c.plain.clone(), threads);
        }
    }
    merkle(&ours, leaf, node, threads);
    merkle(
        &keccak.name,
        keccak.leaf.clone(),
        keccak.node.clone(),
        threads,
    );
    for c in &blake {
        merkle(&c.name, c.leaf.clone(), c.node.clone(), threads);
    }
}
