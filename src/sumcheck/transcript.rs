//! The Fiat-Shamir transcript: our trait over a Plonky3 challenger, and its
//! instantiation, a hash chain over BLAKE2s-256, the hash of the Merkle trees too
//! (`crate::hash`). The drivers observe base and extension elements and sample
//! extension challenges through the trait only; the Plonky3 sumcheck transcripts
//! borrow the same chain for their rounds, so that one sequence of challenges runs
//! through a whole proof.
//!
//! A prover's message goes through `send_exts`, which binds it, or `carry_exts`, for
//! the values the proof carries and a later step binds (the claims a consumer
//! observes). Both are the plain observation, or nothing, on the chain; the masked
//! transcript of `zk` (M11) overrides them to send each message under its pad, and
//! `zk` tells a driver to play its rounds through them rather than through
//! `p3-sumcheck`'s transcripts, which observe the plain values.

use p3_challenger::{
    CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, FieldChallenger,
    GrindingChallenger, HashChallenger, ResamplingError, SerializingChallenger64,
};
use p3_field::{ExtensionField, Field};
use p3_goldilocks::Goldilocks;
use p3_symmetric::MerkleCap;

use super::Claim;
use super::grind::grind_smallest;
use crate::hash::ByteHash;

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

/// A hash chain over the hash of the proof (`crate::hash`), each field element
/// observed as its 8 canonical little-endian bytes.
pub type HashChain = SerializingChallenger64<Goldilocks, HashChallenger<u8, ByteHash, 32>>;

/// The transcript of a proof: the chain, which observes a Merkle cap as its digests
/// and grinds for the smallest witness.
#[derive(Clone)]
pub struct ProofTranscript(HashChain);

impl CanObserve<Goldilocks> for ProofTranscript {
    fn observe(&mut self, value: Goldilocks) {
        self.0.observe(value)
    }

    fn observe_slice(&mut self, values: &[Goldilocks]) {
        self.0.observe_slice(values)
    }
}

impl CanObserve<MerkleCap<Goldilocks, [Goldilocks; 4]>> for ProofTranscript {
    fn observe(&mut self, cap: MerkleCap<Goldilocks, [Goldilocks; 4]>) {
        for digest in cap.roots() {
            self.0.observe_slice(digest);
        }
    }
}

impl CanSample<Goldilocks> for ProofTranscript {
    fn sample(&mut self) -> Goldilocks {
        self.0.sample()
    }
}

impl CanSampleBits<usize> for ProofTranscript {
    fn sample_bits(&mut self, bits: usize) -> usize {
        self.0.sample_bits(bits)
    }
}

impl CanSampleUniformBits<Goldilocks> for ProofTranscript {
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        self.0.sample_uniform_bits::<RESAMPLE>(bits)
    }
}

impl FieldChallenger<Goldilocks> for ProofTranscript {}

impl GrindingChallenger for ProofTranscript {
    type Witness = Goldilocks;

    /// The smallest valid witness (`grind_smallest`), so that a proof does not
    /// depend on the threads.
    fn grind(&mut self, bits: usize) -> Goldilocks {
        grind_smallest(&mut self.0, bits)
    }

    fn check_witness(&mut self, bits: usize, witness: Goldilocks) -> bool {
        self.0.check_witness(bits, witness)
    }
}

/// A fresh transcript seeded with a label, e.g. the name of the protocol.
pub fn new_transcript(label: &[u8]) -> ProofTranscript {
    let mut t = ProofTranscript(SerializingChallenger64::from_hasher(vec![], ByteHash));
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
        let run = |label: &[u8], extra: u64| -> Vec<EF> {
            let mut t = new_transcript(label);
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
}
