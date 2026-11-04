//! The Fiat-Shamir transcript: our trait over a Plonky3 challenger, and its
//! instantiation, a duplex sponge over Poseidon2 on Goldilocks or, under
//! `ProofHash::Keccak`, a hash chain over Keccak-256 (`crate::hash`). The drivers observe
//! base and extension elements and sample extension challenges through the trait
//! only; the Plonky3 sumcheck transcripts borrow the same sponge for their rounds,
//! so that one sequence of challenges runs through a whole proof.
//!
//! A prover's message goes through `send_exts`, which binds it, or `carry_exts`, for
//! the values the proof carries and a later step binds (the claims a consumer
//! observes). Both are the plain observation, or nothing, on the sponge; the masked
//! transcript of `zk` (M11) overrides them to send each message under its pad, and
//! `zk` tells a driver to play its rounds through them rather than through
//! `p3-sumcheck`'s transcripts, which observe the plain values.

use p3_challenger::{
    CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, DuplexChallenger, FieldChallenger,
    GrindingChallenger, HashChallenger, ResamplingError, SerializingChallenger64,
};
use p3_field::{ExtensionField, Field};
use p3_goldilocks::{Goldilocks, Poseidon2Goldilocks, default_goldilocks_poseidon2_16};
use p3_keccak::Keccak256Hash;
use p3_symmetric::MerkleCap;

use super::Claim;
use super::grind::grind_smallest;
use crate::hash::ProofHash;

/// What a driver asks of the transcript. Any Plonky3 field challenger with
/// base-field grinding witnesses, uniform bits and the Merkle caps of WHIR's
/// commitments implements it, so that WHIR runs on the transcript of the proof.
pub trait Transcript<F: Field, EF: ExtensionField<F>>:
    FieldChallenger<F>
    + GrindingChallenger<Witness = F>
    + CanSampleUniformBits<F>
    + CanObserve<MerkleCap<F, [F; 4]>>
{
    fn observe_base(&mut self, x: F) {
        self.observe(x);
    }

    fn observe_ext(&mut self, x: EF) {
        self.observe_algebra_element(x);
    }

    fn observe_exts(&mut self, xs: &[EF]) {
        self.observe_algebra_slice(xs);
    }

    fn sample_ext(&mut self) -> EF {
        self.sample_algebra_element()
    }

    fn sample_exts(&mut self, n: usize) -> Vec<EF> {
        (0..n).map(|_| self.sample_ext()).collect()
    }

    /// Bind a claim: the name, the point and the value.
    fn observe_claim(&mut self, claim: &Claim<EF>) {
        self.observe_label(claim.tensor.as_bytes());
        self.observe_exts(&claim.point);
        self.observe_ext(claim.value);
    }

    /// Bind a byte string, length first.
    fn observe_label(&mut self, label: &[u8]) {
        self.observe_base(F::from_u64(label.len() as u64));
        for &b in label {
            self.observe_base(F::from_u64(b as u64));
        }
    }

    /// The prover sends messages and binds them: the plain observation.
    fn send_exts(&mut self, xs: &[EF]) {
        self.observe_exts(xs);
    }

    /// The prover sends messages which a later step binds, e.g. the values of a
    /// reduction's claims, which their consumer observes: nothing on the sponge.
    fn carry_exts(&mut self, xs: &[EF]) {
        let _ = xs;
    }

    /// Whether the messages are masked (M11): a driver then plays its rounds through
    /// `send_exts`, and the proof is the messages as sent.
    fn zk(&self) -> bool {
        false
    }

    /// A copy of the transcript in its present state, for a prover which replays its
    /// own proof (M11), or `None`.
    fn fork(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

impl<EF: ExtensionField<Goldilocks>> Transcript<Goldilocks, EF> for ProofTranscript {
    fn fork(&self) -> Option<Self> {
        Some(self.clone())
    }
}

/// A duplex sponge of width 16 and rate 8 over Poseidon2 on Goldilocks.
pub type PoseidonChallenger = DuplexChallenger<Goldilocks, Poseidon2Goldilocks<16>, 16, 8>;

/// A hash chain over Keccak-256, each field element observed as its 8 canonical
/// little-endian bytes.
pub type KeccakChallenger =
    SerializingChallenger64<Goldilocks, HashChallenger<u8, Keccak256Hash, 32>>;

/// The transcript of a proof, under the hash of its commitment (`Pcs::transcript`).
#[derive(Clone)]
pub enum ProofTranscript {
    Poseidon2(PoseidonChallenger),
    Keccak(KeccakChallenger),
}

/// The same call on whichever challenger the transcript holds.
macro_rules! either {
    ($self:expr, $c:ident => $e:expr) => {
        match $self {
            ProofTranscript::Poseidon2($c) => $e,
            ProofTranscript::Keccak($c) => $e,
        }
    };
}

impl CanObserve<Goldilocks> for ProofTranscript {
    fn observe(&mut self, value: Goldilocks) {
        either!(self, c => c.observe(value))
    }

    fn observe_slice(&mut self, values: &[Goldilocks]) {
        either!(self, c => c.observe_slice(values))
    }
}

impl CanObserve<MerkleCap<Goldilocks, [Goldilocks; 4]>> for ProofTranscript {
    fn observe(&mut self, cap: MerkleCap<Goldilocks, [Goldilocks; 4]>) {
        match self {
            ProofTranscript::Poseidon2(c) => c.observe(cap),
            ProofTranscript::Keccak(c) => {
                for digest in cap.roots() {
                    c.observe_slice(digest);
                }
            }
        }
    }
}

impl CanSample<Goldilocks> for ProofTranscript {
    fn sample(&mut self) -> Goldilocks {
        either!(self, c => c.sample())
    }
}

impl CanSampleBits<usize> for ProofTranscript {
    fn sample_bits(&mut self, bits: usize) -> usize {
        either!(self, c => c.sample_bits(bits))
    }
}

impl CanSampleUniformBits<Goldilocks> for ProofTranscript {
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        either!(self, c => c.sample_uniform_bits::<RESAMPLE>(bits))
    }
}

impl FieldChallenger<Goldilocks> for ProofTranscript {}

impl GrindingChallenger for ProofTranscript {
    type Witness = Goldilocks;

    /// The smallest valid witness (`grind_smallest`), so that a proof does not
    /// depend on the threads.
    fn grind(&mut self, bits: usize) -> Goldilocks {
        either!(self, c => grind_smallest(c, bits))
    }

    fn check_witness(&mut self, bits: usize, witness: Goldilocks) -> bool {
        either!(self, c => c.check_witness(bits, witness))
    }
}

/// A fresh transcript under the default hash, Poseidon2 (`hash::default_hash`), seeded
/// with a label, e.g. the name of the protocol.
pub fn new_transcript(label: &[u8]) -> ProofTranscript {
    transcript_under(crate::hash::default_hash(), label)
}

/// A fresh transcript under `hash` seeded with a label.
pub fn transcript_under(hash: ProofHash, label: &[u8]) -> ProofTranscript {
    let mut t = match hash {
        ProofHash::Poseidon2 => {
            ProofTranscript::Poseidon2(DuplexChallenger::new(default_goldilocks_poseidon2_16()))
        }
        ProofHash::Keccak => {
            ProofTranscript::Keccak(SerializingChallenger64::from_hasher(vec![], Keccak256Hash))
        }
    };
    Transcript::<Goldilocks, Goldilocks>::observe_label(&mut t, label);
    t
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};

    use super::*;
    use crate::poly::{EF, F};

    /// Two transcripts fed the same observations sample the same challenges, and a
    /// different observation changes every later challenge.
    #[test]
    fn same_observations_same_challenges() {
        let claim = Claim::new("x", vec![EF::from_u64(3), EF::from_u64(5)], EF::from_u64(7));
        for hash in [ProofHash::Poseidon2, ProofHash::Keccak] {
            let run = |label: &[u8], extra: u64| -> Vec<EF> {
                let mut t = transcript_under(hash, label);
                Transcript::<F, EF>::observe_claim(&mut t, &claim);
                Transcript::<F, EF>::observe_base(&mut t, F::from_u64(extra));
                let a = Transcript::<F, EF>::sample_ext(&mut t);
                Transcript::<F, EF>::observe_ext(&mut t, a);
                let mut v = Transcript::<F, EF>::sample_exts(&mut t, 3);
                v.push(a);
                v
            };
            assert_eq!(run(b"zktfm", 1), run(b"zktfm", 1));
            assert_ne!(run(b"zktfm", 1), run(b"zktfm", 2));
            assert_ne!(run(b"zktfm", 1), run(b"other", 1));
            let s = run(b"zktfm", 1);
            assert_ne!(s[0], s[1]);
            // A challenge is a genuine extension element.
            assert!(
                s.iter()
                    .any(|x| !BasedVectorSpace::<F>::as_basis_coefficients_slice(x)[1].is_zero())
            );
        }
        let first = |hash| Transcript::<F, EF>::sample_ext(&mut transcript_under(hash, b"zktfm"));
        assert_ne!(first(ProofHash::Poseidon2), first(ProofHash::Keccak));
    }
}
