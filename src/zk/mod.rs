//! Zero-knowledge (M11): the proofs of the graph prover with every message sent
//! under a one-time pad, and the proof, at the end, that the messages under their
//! pads satisfy the relations the plain verifier checks.
//!
//! The prover commits to the pads with its advice, before any challenge, and sends
//! every message `m` of the plain proof as `m + p` for the next pad `p`
//! (`transcript`). The verifier reads each message as the affine form `y − p` of its
//! pad and plays the plain verifier on forms (`sym`): the comparisons it would make
//! become relations of a book, linear in the pads, with the products of two pads
//! which the products of two messages at the end of a sumcheck leave, and the values
//! of the claims on the commitments, which the openings would check. The book is
//! proven by `finish`: the products by one sumcheck, the linear relations by one
//! inner product with each stack of each commitment, every sumcheck masked by masks
//! of a commitment of its own, and each stack opened at one point. The messages are
//! uniform whatever the witness, and what the end reveals is masked by the masks and
//! the tails of randomness of the stacks (`m11.md`).
//!
//! The verifier's walk also plans the proof: played on no messages, it counts the
//! pads the prover commits to (`Masks::counting`).

pub mod finish;
pub mod masked;
pub mod sym;
pub mod transcript;

use p3_field::PrimeCharacteristicRing;

use crate::poly::{EF, F};
use crate::sumcheck::Transcript;
pub use sym::{Book, On, OpenClaim, Relation, SClaim, Sym, Var};
pub use transcript::Masked;

/// The verifier's reading of the messages under masks, and the book of their
/// relations; or, with no messages, the count of the pads a proof uses.
pub struct Masks<'p> {
    pub book: Book,
    sent: Option<&'p [EF]>,
    next: usize,
    pows: Option<&'p [F]>,
    next_pow: usize,
}

impl<'p> Masks<'p> {
    /// The reading of a proof's messages and grinding witnesses.
    pub fn reading(sent: &'p [EF], pows: &'p [F]) -> Self {
        Self {
            book: Book::default(),
            sent: Some(sent),
            next: 0,
            pows: Some(pows),
            next_pow: 0,
        }
    }

    /// The count of the messages of a proof which is not made yet: every message is
    /// zero and every check holds.
    pub fn counting() -> Self {
        Self {
            book: Book::default(),
            sent: None,
            next: 0,
            pows: None,
            next_pow: 0,
        }
    }

    pub fn is_counting(&self) -> bool {
        self.sent.is_none()
    }

    /// The next `n` messages, bound as sent, as the forms of their pads.
    pub fn read<T: Transcript<F, EF>>(&mut self, t: &mut T, n: usize) -> Result<Vec<Sym>, String> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let y = match self.sent {
                Some(sent) => *sent
                    .get(self.next)
                    .ok_or_else(|| "the proof ends before its messages".to_string())?,
                None => EF::ZERO,
            };
            t.observe_ext(y);
            out.push(Sym::message(y, self.next));
            self.next += 1;
        }
        Ok(out)
    }

    /// The next grinding witness.
    pub fn pow(&mut self) -> Result<F, String> {
        let w = match self.pows {
            Some(pows) => *pows
                .get(self.next_pow)
                .ok_or_else(|| "the proof ends before its grinding witnesses".to_string())?,
            None => F::ZERO,
        };
        self.next_pow += 1;
        Ok(w)
    }

    /// The messages read.
    pub fn messages(&self) -> usize {
        self.next
    }

    /// Whether every message and witness of the proof is read.
    pub fn done(&self) -> bool {
        self.sent.is_none_or(|s| s.len() == self.next)
            && self.pows.is_none_or(|p| p.len() == self.next_pow)
    }
}

/// Uniform elements of the extension, from the operating system: the pads of a
/// proof.
pub fn random_exts(n: usize) -> Vec<EF> {
    use chacha20::ChaCha20Rng;
    use chacha20::rand_core::SeedableRng;
    use p3_field::BasedVectorSpace;
    let mut rng = ChaCha20Rng::from_seed(crate::pcs::hiding::os_seed());
    (0..n)
        .map(|_| {
            let a = crate::pcs::hiding::uniform(&mut rng);
            let b = crate::pcs::hiding::uniform(&mut rng);
            EF::from_basis_coefficients_slice(&[a, b]).expect("two coordinates")
        })
        .collect()
}

/// `claim` bound as a masked transcript binds it: its tensor and its point.
pub fn observe_claim<T: Transcript<F, EF>>(t: &mut T, claim: &SClaim) {
    t.observe_label(claim.tensor.as_bytes());
    t.observe_exts(&claim.point);
}
