//! The trivial commitment (plan, Section 3.5): a Merkle root under Keccak-256 over
//! the values of a tensor, eight base-field elements per leaf, opened by sending
//! every value. The verifier rebuilds the root from the values, checks that the
//! padded positions hold zeros when it is asked to and evaluates the polynomial at
//! the claim's point itself. It is sound, the opening is of the size of the tensor, and it costs the
//! prover one hash per eight values, so that the milestones up to M7 measure the
//! sumchecks and the lookups alone.

use p3_field::{ExtensionField, PrimeField64};
use p3_keccak::Keccak256Hash;
use p3_symmetric::CryptographicHasher;
use rayon::prelude::*;

use super::{Pcs, PcsError, Result};
use crate::poly::{Layout, Tensor};
use crate::sumcheck::{Claim, Transcript};

/// Values per leaf.
const LEAF: usize = 8;

/// A Keccak-256 digest.
pub type Digest = [u8; 32];

/// The trivial commitment over a prime field of 64 bits.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrivialPcs;

/// The leaves hash with a prefix 0 and the inner nodes with a prefix 1, so that a
/// leaf is never read as a node.
fn root<F: PrimeField64>(values: &[F]) -> Digest {
    let hasher = Keccak256Hash;
    let mut level: Vec<Digest> = values
        .par_chunks(LEAF)
        .map(|chunk| {
            let mut bytes = Vec::with_capacity(1 + 8 * LEAF);
            bytes.push(0u8);
            for v in chunk {
                bytes.extend_from_slice(&v.as_canonical_u64().to_le_bytes());
            }
            hasher.hash_iter_slices([bytes.as_slice()])
        })
        .collect();
    while level.len() > 1 {
        level = level
            .par_chunks(2)
            .map(|pair| match pair {
                [l, r] => hasher.hash_iter_slices([&[1u8][..], l, r]),
                [l] => hasher.hash_iter_slices([&[1u8][..], l]),
                _ => unreachable!(),
            })
            .collect();
    }
    level[0]
}

impl<F: PrimeField64, EF: ExtensionField<F>> Pcs<F, EF> for TrivialPcs {
    type Commitment = Digest;
    type ProverData = ();
    type Opening = Vec<F>;

    fn commit(&self, tensor: &Tensor<F>) -> (Digest, ()) {
        (root(tensor.evals()), ())
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Digest, t: &mut T) {
        t.observe_label(commitment);
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        _data: &(),
        tensor: &Tensor<F>,
        _claim: &Claim<EF>,
        _t: &mut T,
    ) -> Vec<F> {
        tensor.evals().to_vec()
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        layout: &Layout,
        zero_padded: bool,
        commitment: &Digest,
        claim: &Claim<EF>,
        opening: &Vec<F>,
        _t: &mut T,
    ) -> Result<()> {
        let tensor = Tensor::new(layout.clone(), opening.clone())
            .map_err(|e| PcsError::Rejected(format!("{}: {e}", claim.tensor)))?;
        if &root(opening) != commitment {
            return Err(PcsError::Rejected(format!(
                "{}: the values do not hash to the commitment",
                claim.tensor
            )));
        }
        if zero_padded {
            let mask = layout.mask_table::<F>();
            if let Some(x) =
                (0..opening.len()).find(|&x| mask[x].is_zero() && !opening[x].is_zero())
            {
                return Err(PcsError::Rejected(format!(
                    "{}: a nonzero value at the padded position {x}",
                    claim.tensor
                )));
            }
        }
        if tensor.eval(&claim.point) != claim.value {
            return Err(PcsError::Rejected(format!(
                "{}: the claim is not the committed polynomial at its point",
                claim.tensor
            )));
        }
        Ok(())
    }

    fn commitment_bytes(&self, _commitment: &Digest) -> usize {
        32
    }

    fn opening_bytes(&self, opening: &Vec<F>) -> usize {
        8 * opening.len()
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, embed};
    use crate::sumcheck::new_transcript;

    /// Commit, open and verify a padded (5, 6) tensor; reject a wrong value, a
    /// value changed in the opening, a nonzero padded value which the commitment
    /// binds when the tensor must be zero there, and a wrong layout.
    #[test]
    fn open_and_reject() {
        let mut rng = SmallRng::seed_from_u64(51);
        let layout = Layout::new(&[("t", 5), ("e", 6)]).unwrap();
        let values: Vec<F> = (0..30)
            .map(|_| embed(rng.random_range(-999..999)))
            .collect();
        let tensor = Tensor::from_values(layout.clone(), &values).unwrap();
        let pcs = TrivialPcs;
        let (c, data) = Pcs::<F, EF>::commit(&pcs, &tensor);
        let point: Vec<EF> = (0..tensor.num_variables())
            .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<F>()))
            .collect();
        let claim = Claim::new("x", point.clone(), tensor.eval(&point));
        let mut t = new_transcript(b"pcs");
        let opening = pcs.open(&data, &tensor, &claim, &mut t);
        pcs.verify(&layout, true, &c, &claim, &opening, &mut t)
            .unwrap();

        let wrong = Claim::new("x", point.clone(), claim.value + EF::ONE);
        assert!(
            pcs.verify(&layout, true, &c, &wrong, &opening, &mut t)
                .is_err()
        );
        let mut changed = opening.clone();
        changed[3] += F::ONE;
        assert!(
            pcs.verify(&layout, true, &c, &claim, &changed, &mut t)
                .is_err()
        );
        // A padded position (token 0, lane 7) set, with a commitment to that.
        let mut padded = tensor.clone();
        padded.evals_mut()[7] = F::ONE;
        let (c2, _) = Pcs::<F, EF>::commit(&pcs, &padded);
        let claim2 = Claim::new("x", point.clone(), padded.eval(&point));
        assert!(
            pcs.verify(
                &layout,
                true,
                &c2,
                &claim2,
                &padded.evals().to_vec(),
                &mut t
            )
            .is_err()
        );
        // The same opening is accepted when the tensor need not be zero there.
        pcs.verify(
            &layout,
            false,
            &c2,
            &claim2,
            &padded.evals().to_vec(),
            &mut t,
        )
        .unwrap();
        let other = Layout::new(&[("t", 4), ("e", 8)]).unwrap();
        assert!(
            pcs.verify(&other, true, &c, &claim, &opening, &mut t)
                .is_err()
        );
    }
}
