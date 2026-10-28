//! The prover's transcript under masking: the sponge of the proof, the pads of the
//! messages in the order they are sent, and the messages as sent. A message `m` is
//! sent as `m + p` for the next pad `p` and bound as sent; the claims a driver
//! observes are bound by their tensor and their point only, their value being a
//! message already bound, or a function of messages, which the verifier holds as an
//! affine form of the pads and not as a value. The grinding witnesses are public and
//! kept apart.

use p3_challenger::{
    CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, FieldChallenger,
    GrindingChallenger, ResamplingError,
};
use p3_symmetric::MerkleCap;

use crate::poly::{EF, F};
use crate::sumcheck::{Claim, Transcript};

/// A transcript which sends every message under a pad.
pub struct Masked<'a, T> {
    inner: &'a mut T,
    pads: &'a [EF],
    /// The messages as sent, in order.
    pub sent: Vec<EF>,
    /// The grinding witnesses, in order.
    pub pows: Vec<F>,
}

impl<'a, T: Transcript<F, EF>> Masked<'a, T> {
    pub fn new(inner: &'a mut T, pads: &'a [EF]) -> Self {
        Self {
            inner,
            pads,
            sent: Vec::new(),
            pows: Vec::new(),
        }
    }

    /// The pads used so far.
    pub fn used(&self) -> usize {
        self.sent.len()
    }
}

impl<T: Transcript<F, EF>> CanObserve<F> for Masked<'_, T> {
    fn observe(&mut self, value: F) {
        self.inner.observe(value);
    }
}

impl<T: Transcript<F, EF>> CanObserve<MerkleCap<F, [F; 4]>> for Masked<'_, T> {
    fn observe(&mut self, value: MerkleCap<F, [F; 4]>) {
        self.inner.observe(value);
    }
}

impl<T: Transcript<F, EF>> CanSample<F> for Masked<'_, T> {
    fn sample(&mut self) -> F {
        self.inner.sample()
    }
}

impl<T: Transcript<F, EF>> CanSampleBits<usize> for Masked<'_, T> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        self.inner.sample_bits(bits)
    }
}

impl<T: Transcript<F, EF>> CanSampleUniformBits<F> for Masked<'_, T> {
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        self.inner.sample_uniform_bits::<RESAMPLE>(bits)
    }
}

impl<T: Transcript<F, EF>> FieldChallenger<F> for Masked<'_, T> {}

impl<T: Transcript<F, EF>> GrindingChallenger for Masked<'_, T> {
    type Witness = F;

    fn grind(&mut self, bits: usize) -> F {
        let w = self.inner.grind(bits);
        self.pows.push(w);
        w
    }
}

impl<T: Transcript<F, EF>> Transcript<F, EF> for Masked<'_, T> {
    fn send_exts(&mut self, xs: &[EF]) {
        for &x in xs {
            let pad = *self
                .pads
                .get(self.sent.len())
                .expect("a pad for every message the plan counted");
            let y = x + pad;
            self.inner.observe_ext(y);
            self.sent.push(y);
        }
    }

    fn carry_exts(&mut self, xs: &[EF]) {
        self.send_exts(xs);
    }

    fn observe_claim(&mut self, claim: &Claim<EF>) {
        self.observe_label(claim.tensor.as_bytes());
        self.observe_exts(&claim.point);
    }

    fn zk(&self) -> bool {
        true
    }
}
