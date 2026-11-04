//! The hashes of `speed.md` side by side: Poseidon2 over Goldilocks, Keccak-256 and
//! BLAKE3, on the work WHIR and the transcript give them. One line per measurement:
//!
//! - `merkle`: a Merkle commitment of 2^20 rows of 16 and of 32 field elements, the
//!   width of WHIR's first and later oracles, under the hashes of `zktfm::hash` and
//!   rayon's pool (`RAYON_NUM_THREADS`), in ns per row;
//! - `leaf`, `node`: one thread, the hash of rows of 16 elements (128 bytes) and the
//!   compression of two digests (64 bytes), in ns per message: Poseidon2 on packed
//!   rows, Keccak-256 through `p3-keccak`'s batch of lanes, and BLAKE3 one message at
//!   a time (`blake3::hash`) and through its own batch of lanes
//!   (`blake3::platform::Platform::hash_many`, which the crate marks unstable);
//! - `transcript`: one thread, a round of a sumcheck (three extension elements
//!   observed, one sampled), in ns; and the grinding of 16 bits on the pool, in ms.
//!
//!     RAYON_NUM_THREADS=32 cargo run --release --example hashes

use std::hint::black_box;
use std::time::Instant;

use p3_challenger::GrindingChallenger;
use p3_commit::Mmcs;
use p3_field::{Field, PackedValue, PrimeCharacteristicRing};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CryptographicHasher, PseudoCompressionFunction};
use zktfm::hash::{LeafHash, NodeHash, ProofHash};
use zktfm::poly::{EF, F};
use zktfm::sumcheck::{Transcript, transcript_under};

type Packed = <F as Field>::Packing;
type Tree = MerkleTreeMmcs<Packed, Packed, LeafHash, NodeHash, 2, 4>;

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

fn merkle(threads: usize) {
    let rows = 1 << 20;
    for width in [16, 32] {
        let values: Vec<F> = (0..rows * width)
            .map(|i| F::from_u64(i as u64 * 7 + 1))
            .collect();
        for hash in [ProofHash::Poseidon2, ProofHash::Keccak] {
            let (leaf, node) = hash.merkle();
            let tree = Tree::new(leaf, node, 0);
            let m = RowMajorMatrix::new(values.clone(), width);
            let t = median(5, || {
                black_box(tree.commit(vec![m.as_view()]).0);
            });
            println!(
                "merkle,{},{threads} threads,rows of {width},{:.1} ns per row",
                hash.name(),
                1e9 * t / rows as f64
            );
        }
    }
}

/// BLAKE3 of `inputs`, each of `N` bytes, a multiple of 64 and at most 1024, i.e.
/// one chunk, as the root: the crate's batch of lanes, checked against `blake3::hash`.
fn blake3_many<const N: usize>(inputs: &[&[u8; N]], out: &mut [u8]) {
    const IV: [u32; 8] = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
        0x5BE0CD19,
    ];
    const CHUNK_START: u8 = 1;
    const CHUNK_END: u8 = 2;
    const ROOT: u8 = 8;
    blake3::platform::Platform::detect().hash_many(
        inputs,
        &IV,
        0,
        blake3::IncrementCounter::No,
        0,
        CHUNK_START,
        CHUNK_END | ROOT,
        out,
    );
}

fn per_message<const N: usize>(name: &str, kind: &str, reps: usize) {
    let lanes = 16;
    let messages: Vec<[u8; N]> = (0..lanes).map(|l| [l as u8 + 3; N]).collect();
    let refs: Vec<&[u8; N]> = messages.iter().collect();
    let mut out = vec![0u8; 32 * lanes];
    blake3_many(&refs, &mut out);
    assert_eq!(&out[..32], blake3::hash(&messages[0]).as_bytes());
    let t = median(5, || {
        for _ in 0..reps {
            blake3_many(black_box(&refs), &mut out);
        }
    });
    println!(
        "{kind},blake3 batch ({:?}),1 thread,{name},{:.1} ns per message",
        blake3::platform::Platform::detect(),
        1e9 * t / (reps * lanes) as f64
    );
    let t = median(5, || {
        for _ in 0..reps {
            for m in &messages {
                black_box(blake3::hash(black_box(m)));
            }
        }
    });
    println!(
        "{kind},blake3 one by one,1 thread,{name},{:.1} ns per message",
        1e9 * t / (reps * lanes) as f64
    );
}

fn primitives() {
    let reps = 20_000;
    let w = Packed::WIDTH;
    let columns: Vec<Packed> = (0..16)
        .map(|j| Packed::from_fn(|l| F::from_u64((j * 31 + l) as u64)))
        .collect();
    for hash in [ProofHash::Poseidon2, ProofHash::Keccak] {
        let (leaf, node) = hash.merkle();
        let t = median(5, || {
            for _ in 0..reps {
                let d: [Packed; 4] = leaf.hash_iter(black_box(&columns).iter().copied());
                let _ = black_box(d);
            }
        });
        println!(
            "leaf,{},1 thread,128 bytes,{:.1} ns per message ({w} lanes)",
            hash.name(),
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
            "node,{},1 thread,64 bytes,{:.1} ns per message ({w} lanes)",
            hash.name(),
            1e9 * t / (reps * w) as f64
        );
    }
    per_message::<128>("128 bytes", "leaf", reps);
    per_message::<64>("64 bytes", "node", reps);
}

fn transcript(threads: usize) {
    let reps = 100_000;
    let xs: Vec<EF> = (0..3).map(|i| EF::from_u64(i + 5)).collect();
    for hash in [ProofHash::Poseidon2, ProofHash::Keccak] {
        let mut t = transcript_under(hash, b"bench");
        let time = median(5, || {
            for _ in 0..reps {
                Transcript::<F, EF>::observe_exts(&mut t, black_box(&xs));
                let _ = black_box(Transcript::<F, EF>::sample_ext(&mut t));
            }
        });
        println!(
            "transcript,{},1 thread,round,{:.1} ns per round",
            hash.name(),
            1e9 * time / reps as f64
        );
        let grinds = 20;
        let time = median(3, || {
            for i in 0..grinds {
                let mut u = t.clone();
                Transcript::<F, EF>::observe_base(&mut u, F::from_u64(i));
                let _ = black_box(u.grind(16));
            }
        });
        println!(
            "grind,{},{threads} threads,16 bits,{:.2} ms per grind",
            hash.name(),
            1e3 * time / grinds as f64
        );
    }
}

fn main() {
    let threads = rayon::current_num_threads();
    primitives();
    transcript(threads);
    merkle(threads);
}
