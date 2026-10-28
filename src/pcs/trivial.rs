//! The trivial commitment (plan, Section 3.5): a Merkle root under Keccak-256 over
//! the values of each tensor of a group, eight base-field elements per leaf, opened
//! by sending every value of a claimed tensor. The verifier rebuilds the root from the values, checks that the
//! padded positions hold zeros when it is asked to and evaluates the polynomial at
//! the claim's point itself. It is sound, the opening is of the size of the tensor, and it costs the
//! prover one hash per eight values, so that the milestones up to M7 measure the
//! sumchecks and the lookups alone.

use p3_field::{ExtensionField, PrimeField64};
use p3_keccak::Keccak256Hash;
use p3_symmetric::CryptographicHasher;
use rayon::prelude::*;

use super::{Member, Opened, Pcs, PcsError, Result, Role, StackSlot, Stacks};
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

/// Whether the commitments of the test suite are masked (M11): `ZKTFM_ZK=1`, read
/// once, under the feature `test-hooks` only, which the binary is built without. The
/// trivial commitment and `ZkWhirPcs::new` follow it, so that the tests of M5 to M10a
/// run on masked proofs; the binary's `--zk` is the flag of a run.
pub fn masks_on() -> bool {
    #[cfg(feature = "test-hooks")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("ZKTFM_ZK").is_ok_and(|v| v == "1"))
    }
    #[cfg(not(feature = "test-hooks"))]
    false
}

/// The tables of a masked trivial commitment: the members, a table of one entry
/// padded to two, so that every stack has a variable.
fn masked_tables_of<F: PrimeField64>(members: &[(&Tensor<F>, bool)]) -> Vec<Vec<F>> {
    members
        .iter()
        .map(|(t, _)| {
            let mut v = t.evals().to_vec();
            if v.len() == 1 {
                v.push(F::ZERO);
            }
            v
        })
        .collect()
}

/// One stack per member, its padded table.
fn masked_stacks_of(members: &[Member]) -> Stacks {
    Stacks {
        parts: members
            .iter()
            .map(|m| m.layout.num_variables().max(1))
            .collect(),
        slots: members
            .iter()
            .enumerate()
            .map(|(j, m)| {
                let n = m.layout.num_variables();
                StackSlot {
                    member: j,
                    part: j,
                    offset: 0,
                    arity: n,
                    fixed: Vec::new(),
                    free: (0..n).collect(),
                }
            })
            .collect(),
        rotate: 0,
    }
}

/// A stack's values against its root, its zeros and the claimed value at a point.
fn verify_masked_stack<F: PrimeField64, EF: ExtensionField<F>>(
    commitment: &[Digest],
    members: &[Member],
    part: usize,
    point: &[EF],
    value: EF,
    opening: &[Vec<F>],
) -> Result<()> {
    let (Some(m), Some(c), [values]) = (members.get(part), commitment.get(part), opening) else {
        return Err(PcsError::Rejected("an opening of no stack".into()));
    };
    let n = m.layout.len();
    if values.len() != n.max(2) || values[n..].iter().any(|x| !x.is_zero()) {
        return Err(PcsError::Rejected("a stack of another size".into()));
    }
    check_values(&m.layout, m.zero_padded, c, "a stack", &values[..n])?;
    let table = Tensor::new(
        Layout::new(&[("stack", values.len())]).map_err(|e| PcsError::Rejected(e.to_string()))?,
        values.clone(),
    )
    .map_err(|e| PcsError::Rejected(e.to_string()))?;
    if table.eval(point) != value {
        return Err(PcsError::Rejected(
            "the stack's value is not the claimed one".into(),
        ));
    }
    Ok(())
}

impl<F: PrimeField64, EF: ExtensionField<F>> Pcs<F, EF> for TrivialPcs {
    /// The root of every member.
    type Commitment = Vec<Digest>;
    /// The tables, under masks.
    type ProverData = Option<Vec<Vec<F>>>;
    /// The values of every member with a claim, in the order of their first claim.
    type Opening = Vec<Vec<F>>;

    fn name(&self) -> &'static str {
        "trivial"
    }

    fn describe(&self) -> String {
        if masks_on() {
            "trivial, masked proofs".into()
        } else {
            "trivial".into()
        }
    }

    fn recomputable(&self) -> Option<Self> {
        Some(TrivialPcs)
    }

    fn commit(&self, members: &[(&Tensor<F>, bool)]) -> Result<(Vec<Digest>, Option<Vec<Vec<F>>>)> {
        Ok((
            members.iter().map(|(t, _)| root(t.evals())).collect(),
            masks_on().then(|| masked_tables_of(members)),
        ))
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Vec<Digest>, t: &mut T) {
        t.observe_base(F::from_u64(commitment.len() as u64));
        for c in commitment {
            t.observe_label(c);
        }
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        _data: &Option<Vec<Vec<F>>>,
        _members: &[Member],
        claims: &[Opened<'_, F, EF>],
        _t: &mut T,
    ) -> Result<Vec<Vec<F>>> {
        let mut sent: Vec<usize> = Vec::new();
        let mut out = Vec::new();
        for c in claims {
            if !sent.contains(&c.member) {
                sent.push(c.member);
                out.push(c.tensor.evals().to_vec());
            }
        }
        Ok(out)
    }
    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &Vec<Digest>,
        claims: &[(usize, &Claim<EF>)],
        opening: &Vec<Vec<F>>,
        _t: &mut T,
    ) -> Result<()> {
        let mut sent: Vec<usize> = Vec::new();
        for &(j, _) in claims {
            if !sent.contains(&j) {
                sent.push(j);
            }
        }
        if commitment.len() != members.len() || opening.len() != sent.len() {
            return Err(PcsError::Rejected(format!(
                "{} roots for {} members, {} openings for {} claimed members",
                commitment.len(),
                members.len(),
                opening.len(),
                sent.len()
            )));
        }
        for &(j, claim) in claims {
            let m = members
                .get(j)
                .ok_or_else(|| PcsError::Rejected(format!("{}: no member {j}", claim.tensor)))?;
            let values = &opening[sent.iter().position(|&k| k == j).unwrap()];
            verify_one(&m.layout, m.zero_padded, &commitment[j], claim, values)?;
        }
        Ok(())
    }

    fn commitment_bytes(&self, commitment: &Vec<Digest>) -> usize {
        32 * commitment.len()
    }

    fn opening_bytes(&self, opening: &Vec<Vec<F>>) -> usize {
        8 * opening.iter().map(Vec::len).sum::<usize>()
    }

    fn masked(&self) -> bool {
        masks_on()
    }

    fn masked_commit(
        &self,
        members: &[(&Tensor<F>, bool)],
        _role: Role,
        _tag: Option<&str>,
    ) -> Result<(Vec<Digest>, Option<Vec<Vec<F>>>)> {
        Ok((
            members.iter().map(|(t, _)| root(t.evals())).collect(),
            Some(masked_tables_of(members)),
        ))
    }

    fn masked_stacks(&self, members: &[Member], _role: Role) -> Result<Stacks> {
        Ok(masked_stacks_of(members))
    }

    fn masked_tables<'a>(&self, data: &'a Option<Vec<Vec<F>>>) -> Result<Vec<&'a [F]>> {
        let tables = data
            .as_ref()
            .ok_or_else(|| PcsError::Commit("a commitment made without masks".into()))?;
        Ok(tables.iter().map(|t| &t[..]).collect())
    }

    fn masked_open<T: Transcript<F, EF>>(
        &self,
        data: &Option<Vec<Vec<F>>>,
        part: usize,
        _point: &[EF],
        _t: &mut T,
    ) -> Result<Vec<Vec<F>>> {
        let tables = data
            .as_ref()
            .ok_or_else(|| PcsError::Commit("a commitment made without masks".into()))?;
        Ok(vec![tables[part].clone()])
    }

    fn masked_verify<T: Transcript<F, EF>>(
        &self,
        commitment: &Vec<Digest>,
        members: &[Member],
        _role: Role,
        part: usize,
        point: &[EF],
        value: EF,
        opening: &Vec<Vec<F>>,
        _t: &mut T,
    ) -> Result<()> {
        verify_masked_stack(commitment, members, part, point, value, opening)
    }
}

/// The trivial commitment under masks whatever the switch, for the tests of the
/// masked proofs (M11): one stack per member, its padded table, opened at a point
/// by sending the table. It hides nothing, and binds as the trivial commitment does.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskedTrivial;

impl<F: PrimeField64, EF: ExtensionField<F>> Pcs<F, EF> for MaskedTrivial {
    type Commitment = Vec<Digest>;
    type ProverData = Option<Vec<Vec<F>>>;
    type Opening = Vec<Vec<F>>;

    fn name(&self) -> &'static str {
        "trivial-masked"
    }

    fn recomputable(&self) -> Option<Self> {
        Some(MaskedTrivial)
    }

    fn commit(&self, members: &[(&Tensor<F>, bool)]) -> Result<(Vec<Digest>, Option<Vec<Vec<F>>>)> {
        Pcs::<F, EF>::masked_commit(self, members, Role::Fresh, None)
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Vec<Digest>, t: &mut T) {
        Pcs::<F, EF>::observe(&TrivialPcs, commitment, t)
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Option<Vec<Vec<F>>>,
        members: &[Member],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<Vec<Vec<F>>> {
        TrivialPcs.open(data, members, claims, t)
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &Vec<Digest>,
        claims: &[(usize, &Claim<EF>)],
        opening: &Vec<Vec<F>>,
        t: &mut T,
    ) -> Result<()> {
        TrivialPcs.verify(members, commitment, claims, opening, t)
    }

    fn commitment_bytes(&self, commitment: &Vec<Digest>) -> usize {
        32 * commitment.len()
    }

    fn opening_bytes(&self, opening: &Vec<Vec<F>>) -> usize {
        8 * opening.iter().map(Vec::len).sum::<usize>()
    }

    fn masked(&self) -> bool {
        true
    }

    fn masked_commit(
        &self,
        members: &[(&Tensor<F>, bool)],
        _role: Role,
        _tag: Option<&str>,
    ) -> Result<(Vec<Digest>, Option<Vec<Vec<F>>>)> {
        Ok((
            members.iter().map(|(t, _)| root(t.evals())).collect(),
            Some(masked_tables_of(members)),
        ))
    }

    fn masked_stacks(&self, members: &[Member], _role: Role) -> Result<Stacks> {
        Ok(masked_stacks_of(members))
    }

    fn masked_tables<'a>(&self, data: &'a Option<Vec<Vec<F>>>) -> Result<Vec<&'a [F]>> {
        Pcs::<F, EF>::masked_tables(&TrivialPcs, data)
    }

    fn masked_open<T: Transcript<F, EF>>(
        &self,
        data: &Option<Vec<Vec<F>>>,
        part: usize,
        point: &[EF],
        t: &mut T,
    ) -> Result<Vec<Vec<F>>> {
        TrivialPcs.masked_open(data, part, point, t)
    }

    fn masked_verify<T: Transcript<F, EF>>(
        &self,
        commitment: &Vec<Digest>,
        members: &[Member],
        _role: Role,
        part: usize,
        point: &[EF],
        value: EF,
        opening: &Vec<Vec<F>>,
        _t: &mut T,
    ) -> Result<()> {
        verify_masked_stack(commitment, members, part, point, value, opening)
    }
}

/// The values of one member against its root and its zeros: the member.
fn check_values<F: PrimeField64>(
    layout: &Layout,
    zero_padded: bool,
    commitment: &Digest,
    name: &str,
    opening: &[F],
) -> Result<Tensor<F>> {
    let tensor = Tensor::new(layout.clone(), opening.to_vec())
        .map_err(|e| PcsError::Rejected(format!("{name}: {e}")))?;
    if &root(opening) != commitment {
        return Err(PcsError::Rejected(format!(
            "{name}: the values do not hash to the commitment"
        )));
    }
    if zero_padded {
        let mask = layout.mask_table::<F>();
        if let Some(x) = (0..opening.len()).find(|&x| mask[x].is_zero() && !opening[x].is_zero()) {
            return Err(PcsError::Rejected(format!(
                "{name}: a nonzero value at the padded position {x}"
            )));
        }
    }
    Ok(tensor)
}

/// The values of one member against its root, its zeros and the claim.
fn verify_one<F: PrimeField64, EF: ExtensionField<F>>(
    layout: &Layout,
    zero_padded: bool,
    commitment: &Digest,
    claim: &Claim<EF>,
    opening: &[F],
) -> Result<()> {
    let tensor = check_values(layout, zero_padded, commitment, &claim.tensor, opening)?;
    if tensor.eval(&claim.point) != claim.value {
        return Err(PcsError::Rejected(format!(
            "{}: the claim is not the committed polynomial at its point",
            claim.tensor
        )));
    }
    Ok(())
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
        let members = [Member::new(layout.clone(), true)];
        let (c, data) = Pcs::<F, EF>::commit(&pcs, &[(&tensor, true)]).unwrap();
        let point: Vec<EF> = (0..tensor.num_variables())
            .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<F>()))
            .collect();
        let claim = Claim::new("x", point.clone(), tensor.eval(&point));
        let mut t = new_transcript(b"pcs");
        let opened = [Opened {
            member: 0,
            claim: &claim,
            tensor: &tensor,
        }];
        let opening = pcs.open(&data, &members, &opened, &mut t).unwrap();
        pcs.verify(&members, &c, &[(0, &claim)], &opening, &mut t)
            .unwrap();

        let wrong = Claim::new("x", point.clone(), claim.value + EF::ONE);
        assert!(
            pcs.verify(&members, &c, &[(0, &wrong)], &opening, &mut t)
                .is_err()
        );
        let mut changed = opening.clone();
        changed[0][3] += F::ONE;
        assert!(
            pcs.verify(&members, &c, &[(0, &claim)], &changed, &mut t)
                .is_err()
        );
        // A padded position (token 0, lane 7) set, with a commitment to that.
        let mut padded = tensor.clone();
        padded.evals_mut()[7] = F::ONE;
        let (c2, _) = Pcs::<F, EF>::commit(&pcs, &[(&padded, true)]).unwrap();
        let claim2 = Claim::new("x", point.clone(), padded.eval(&point));
        let values2 = vec![padded.evals().to_vec()];
        assert!(
            pcs.verify(&members, &c2, &[(0, &claim2)], &values2, &mut t)
                .is_err()
        );
        // The same opening is accepted when the tensor need not be zero there.
        let loose = [Member::new(layout.clone(), false)];
        pcs.verify(&loose, &c2, &[(0, &claim2)], &values2, &mut t)
            .unwrap();
        let other = [Member::new(
            Layout::new(&[("t", 4), ("e", 8)]).unwrap(),
            true,
        )];
        assert!(
            pcs.verify(&other, &c, &[(0, &claim)], &opening, &mut t)
                .is_err()
        );
    }
}
