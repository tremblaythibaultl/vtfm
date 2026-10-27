//! The hiding WHIR commitment (M10a): the adapter of `whir` with each stack committed
//! and opened by `p3-whir`'s `HidingWhirPcs`, the honest-verifier zero-knowledge WHIR
//! of eprint 2026/391, in place of the plain WHIR.
//!
//! The stacks, the boxes and the batching of the claims of a stack into one are those
//! of `whir`; only the commitment of a stack and its opening at the batched claim
//! differ. The root of a stack is that of a randomised encoding, so that the root
//! and the opening reveal nothing of the stack beyond the batched claim's value.
//!
//! This alone is not zero-knowledge. The values of the boxes, the batching sumcheck
//! of each stack and every message of the proof which uses the commitment, i.e. the
//! claims and the sumchecks of the graph, are sent in the clear, and each is a
//! function of the committed tensors. Masking them is milestone M11. Nor does the
//! hiding hold beyond one opening of a commitment: `p3-whir` sizes the randomness of
//! an encoding for the spot checks of one opening, and `com_W` and `com_KV` are
//! opened once per proof over the same encoding (`m10.md`, the hand-over to M11).
//!
//! A commitment made with a domain tag (`commit_tagged`) draws its randomness from a
//! secret key, the tag, the index and the values of the stack, so that a commitment
//! made in one process is remade in another: `com_W`, `com_KV`, `com_X`, `com_S` and
//! `com_R` are published once and recommitted by every prover which opens them. Two
//! stacks under different tags never share their randomness, nor do two stacks of
//! different values; one stack under one tag and one key is one commitment. A
//! commitment without a tag, the advice of a proof, draws fresh randomness from the
//! operating system. The seed drives a ChaCha20 generator, from which `p3-whir`
//! seeds its own; both are fixed by the versions of `Cargo.lock`, which a published
//! commitment needs to be remade. `HidingWhirPcs` consumes its prover data when it
//! opens, so that a stack opened a second time is recommitted from its seed first.
//! The randomness of an opening is fresh, from the operating system.

use std::sync::{Arc, Mutex};

use chacha20::ChaCha20Rng;
use chacha20::rand_core::SeedableRng;
use p3_commit::MultilinearPcs;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::default_goldilocks_poseidon2_8;
use p3_keccak::Keccak256Hash;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_symmetric::CryptographicHasher;
use p3_whir::{HidingWhirPcs, HidingWhirProverData, ZkParameters, ZkWhirConfig, ZkWhirProof};

use super::whir::{Dft, Mmcs, Plan, WhirCommitment, open_stacks, verify_stacks};
use super::{Member, Opened, Pcs, PcsError, Result, WhirParams};
use crate::poly::{EF, F, Layout, Tensor};
use crate::sumcheck::batch::BatchProof;
use crate::sumcheck::{Claim, PoseidonTranscript, Transcript};

/// The smallest stack the hiding WHIR configures at the parameters of
/// `WhirParams::default()`: at `2^12` and below, the randomness of an oracle, one
/// row per spot check, does not fit in the spare rows of its codeword.
pub const MIN_HIDING_STACK: usize = 13;

type Inner<T> = HidingWhirPcs<EF, F, Dft, Mmcs, T, ChaCha20Rng>;

/// The hiding WHIR commitment over Goldilocks.
#[derive(Clone)]
pub struct ZkWhirPcs {
    pub params: WhirParams,
    pub zk: ZkParameters,
    /// The prover's secret, from which the randomness of every commitment is drawn.
    /// A verifier needs none.
    key: [u8; 32],
    mmcs: Mmcs,
    dft: Dft,
}

impl std::fmt::Debug for ZkWhirPcs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZkWhirPcs({})", self.describe())
    }
}

impl ZkWhirPcs {
    /// The commitment under the secret `key`.
    pub fn new(params: WhirParams, key: [u8; 32]) -> Self {
        let perm = default_goldilocks_poseidon2_8();
        Self {
            params,
            zk: ZkParameters {
                ell_zk: 4,
                mask_log_inv_rate: 1,
            },
            key,
            mmcs: Mmcs::new(
                p3_symmetric::PaddingFreeSponge::new(perm.clone()),
                p3_symmetric::TruncatedPermutation::new(perm),
                0,
            ),
            dft: Dft::default(),
        }
    }

    /// The default parameters under a fresh key from the operating system.
    pub fn fresh() -> Self {
        Self::new(WhirParams::default(), os_seed())
    }

    /// The commitment under the public key of zeros, whose commitments anyone can
    /// remake: for public tensors which a verifier recomputes, e.g. the tables under
    /// hidden weights. It hides nothing.
    pub fn public(params: WhirParams) -> Self {
        Self::new(params, [0; 32])
    }

    /// The same parameters under the public key.
    pub fn as_public(&self) -> Self {
        Self::public(self.params.clone())
    }

    fn config<T: Transcript<F, EF>>(&self, nv: usize) -> Result<ZkWhirConfig<EF, F, T>> {
        ZkWhirConfig::new(nv, self.params.protocol(), self.zk.clone())
            .map_err(|e| PcsError::Commit(format!("hiding WHIR at 2^{nv}: {e}")))
    }

    fn inner<T: Transcript<F, EF>>(&self, nv: usize, seed: [u8; 32]) -> Result<Inner<T>> {
        Ok(HidingWhirPcs::new(
            self.config::<T>(nv)?,
            self.dft.clone(),
            self.mmcs.clone(),
            ChaCha20Rng::from_seed(seed),
        ))
    }

    /// The seed of the randomness of stack `part` of a commitment under `tag`: the
    /// key, the tag, the index and the values of the stack, hashed, each field
    /// prefixed by its length.
    fn seed(&self, tag: &str, part: usize, stack: &[F]) -> [u8; 32] {
        let head = [
            &self.key[..],
            &(tag.len() as u64).to_le_bytes(),
            tag.as_bytes(),
            &(part as u64).to_le_bytes(),
        ]
        .concat();
        let body: Vec<u8> = stack
            .iter()
            .flat_map(|x| x.as_canonical_u64().to_le_bytes())
            .collect();
        Keccak256Hash.hash_iter_slices([&head[..], &body[..]])
    }

    fn commit_stack(
        &self,
        stack: &[F],
        seed: [u8; 32],
    ) -> Result<(p3_symmetric::MerkleCap<F, [F; 4]>, Data)> {
        let nv = stack.len().trailing_zeros() as usize;
        let pcs = self.inner::<PoseidonTranscript>(nv, seed)?;
        // The graph binds the root with `observe`; this transcript is discarded.
        let mut unused = crate::sumcheck::new_transcript(b"hiding whir commit");
        MultilinearPcs::<EF, PoseidonTranscript>::commit(
            &pcs,
            Poly::new(stack.to_vec()),
            &mut unused,
        )
        .map_err(|e| PcsError::Commit(format!("{e:?}")))
    }

    /// The variables of each stack of a commitment to `members`, of at least
    /// `2^MIN_HIDING_STACK` entries, which the opening of every stack with a claim makes
    /// one hiding WHIR proof of.
    pub fn stack_vars(&self, members: &[Member]) -> Result<Vec<usize>> {
        Ok(Plan::with_min(members, &self.params, MIN_HIDING_STACK)?
            .parts
            .iter()
            .map(|(_, nv)| *nv)
            .collect())
    }
}

impl ZkWhirPcs {
    /// The stacks of `members` committed, each from the seed of `tag`, or from fresh
    /// randomness without one.
    fn commit_seeded(
        &self,
        members: &[(&Tensor<F>, bool)],
        tag: Option<&str>,
    ) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        let ms: Vec<Member> = members
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let tensors: Vec<&Tensor<F>> = members.iter().map(|(t, _)| *t).collect();
        let plan = Plan::with_min(&ms, &self.params, MIN_HIDING_STACK)?;
        let mut roots = Vec::with_capacity(plan.parts.len());
        let mut parts = Vec::with_capacity(plan.parts.len());
        for (part, &(_, nv)) in plan.parts.iter().enumerate() {
            let stack = plan.stack(part, &tensors);
            let seed = match tag {
                Some(tag) => self.seed(tag, part, &stack),
                None => os_seed(),
            };
            let (root, data) = self.commit_stack(&stack, seed)?;
            roots.push(root.clone());
            let layout =
                Layout::new(&[("stack", 1 << nv)]).map_err(|e| PcsError::Commit(e.to_string()))?;
            let stack = Tensor::new(layout, stack).map_err(|e| PcsError::Commit(e.to_string()))?;
            parts.push(ZkStack {
                stack,
                root,
                seed,
                data: Mutex::new(Some(data)),
            });
        }
        Ok((roots, Arc::new(ZkWhirData { parts })))
    }

    /// The security of one hiding opening on a stack of `2^num_variables`, in bits:
    /// the union of the plain round structure the pipeline inherits, as `p3-whir`
    /// bounds it for one claim (`WhirPcs::security`), and of the two coordinates of
    /// its masked base case, the query round with its grinding over the source and
    /// the `2 n + 2` mask oracles, and the shared combination round. Returns the
    /// union and the three terms. `p3-whir` reports the base case as a diagnostic
    /// and certifies neither the compiled PCS nor the hiding reductions before it.
    pub fn security(&self, num_variables: usize) -> Result<(f64, [f64; 3])> {
        let plain = super::WhirPcs::new(self.params.clone())
            .security(num_variables, 1)?
            .0;
        let report = self
            .config::<PoseidonTranscript>(num_variables)?
            .hiding_base_case_security_report();
        let bits = |b: Option<f64>, what: &str| {
            b.ok_or_else(|| {
                PcsError::Commit(format!("hiding WHIR at 2^{num_variables}: no {what} bound"))
            })
        };
        let query = bits(report.query_round.with_pow.bits, "query")?;
        let gamma = bits(report.gamma_round.combined.bits, "combination")?;
        let union = -((-plain).exp2() + (-query).exp2() + (-gamma).exp2()).log2();
        Ok((union, [plain, query, gamma]))
    }
}

/// 32 bytes from the operating system.
pub fn os_seed() -> [u8; 32] {
    use std::io::Read;
    let mut seed = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut seed))
        .expect("the operating system's randomness");
    seed
}

type Data = HidingWhirProverData<F, EF, Mmcs>;

/// What the prover keeps of a stack: its values, its seed, and `p3-whir`'s data
/// until an opening consumes it.
pub struct ZkStack {
    stack: Tensor<F>,
    root: p3_symmetric::MerkleCap<F, [F; 4]>,
    seed: [u8; 32],
    data: Mutex<Option<Data>>,
}

/// What the prover keeps: the stacks.
pub struct ZkWhirData {
    parts: Vec<ZkStack>,
}

/// The opening of the claims on a group in one stack: the value of every box of
/// every claim, their batching into one claim on the stack, and the hiding WHIR proof
/// of that one, whose `evals` is its value.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ZkStackOpening {
    pub values: Vec<EF>,
    pub batch: BatchProof<F, EF>,
    pub whir: ZkWhirProof<F, EF, Mmcs>,
}

/// The openings of the stacks with a claim, in order.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct ZkWhirOpening(pub Vec<ZkStackOpening>);

impl std::fmt::Debug for ZkWhirOpening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZkWhirOpening({} stacks)", self.0.len())
    }
}

impl Pcs<F, EF> for ZkWhirPcs {
    type Commitment = WhirCommitment;
    type ProverData = Arc<ZkWhirData>;
    type Opening = ZkWhirOpening;

    fn name(&self) -> &'static str {
        "whir-zk"
    }

    fn describe(&self) -> String {
        format!(
            "hiding {}, masks of {} coefficients at rate 2^-{}",
            self.params.describe(),
            self.zk.ell_zk,
            self.zk.mask_log_inv_rate
        )
    }

    fn recomputable(&self) -> Option<Self> {
        Some(self.as_public())
    }

    /// A commitment of fresh randomness, which no other process remakes: the advice
    /// of a proof.
    fn commit(&self, members: &[(&Tensor<F>, bool)]) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        self.commit_seeded(members, None)
    }

    fn commit_tagged(
        &self,
        tag: &str,
        members: &[(&Tensor<F>, bool)],
    ) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        self.commit_seeded(members, Some(tag))
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &WhirCommitment, t: &mut T) {
        t.observe_base(F::from_u64(commitment.len() as u64));
        for c in commitment {
            p3_sumcheck::layout::observe_commitment::<F, _, _>(t, c.clone());
        }
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Arc<ZkWhirData>,
        members: &[Member],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<ZkWhirOpening> {
        let plan = Plan::with_min(members, &self.params, MIN_HIDING_STACK)?;
        let stacks: Vec<&Tensor<F>> = data.parts.iter().map(|p| &p.stack).collect();
        let opened = open_stacks(&plan, &stacks, claims, t, |part, nv, claim, t| {
            let stack = &data.parts[part];
            let taken = stack.data.lock().expect("a stack's data").take();
            let prover_data = match taken {
                Some(d) => d,
                None => self.commit_stack(stack.stack.evals(), stack.seed)?.1,
            };
            // The opening's randomness is fresh; the seed fixes the commitment only.
            let pcs = self.inner::<T>(nv, os_seed())?;
            // `HidingWhirPcs::verify` binds the root before the claim; the prover
            // binds it here, where its opening starts.
            pcs.observe_commitment(&stack.root, t);
            pcs.open(prover_data, vec![Point::new(claim.point.clone())], t)
                .map_err(|e| PcsError::Commit(format!("hiding WHIR: {e:?}")))
        })?;
        Ok(ZkWhirOpening(
            opened
                .into_iter()
                .map(|(values, batch, whir)| ZkStackOpening {
                    values,
                    batch,
                    whir,
                })
                .collect(),
        ))
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &WhirCommitment,
        claims: &[(usize, &Claim<EF>)],
        opening: &ZkWhirOpening,
        t: &mut T,
    ) -> Result<()> {
        let plan = Plan::with_min(members, &self.params, MIN_HIDING_STACK)?;
        let stacks: Vec<(&[EF], &BatchProof<F, EF>)> = opening
            .0
            .iter()
            .map(|o| (&o.values[..], &o.batch))
            .collect();
        verify_stacks(
            &plan,
            members,
            commitment,
            claims,
            &stacks,
            t,
            |k, part, nv, claim, t| {
                let proof = &opening.0[k].whir;
                if proof.evals != [claim.value] {
                    return Err(PcsError::Rejected(
                        "hiding WHIR: the stack's value is not the batched claim".into(),
                    ));
                }
                // No randomness is drawn by a verifier.
                self.inner::<T>(nv, [0; 32])?
                    .verify(
                        &commitment[part],
                        proof,
                        t,
                        vec![Point::new(claim.point.clone())],
                    )
                    .map_err(|e| PcsError::Rejected(format!("hiding WHIR: {e:?}")))
            },
        )
    }

    fn commitment_bytes(&self, commitment: &WhirCommitment) -> usize {
        32 * commitment.len()
    }

    fn opening_bytes(&self, opening: &ZkWhirOpening) -> usize {
        super::size::encoded_len(opening)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, Field};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::sumcheck::new_transcript;

    fn rand_ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    fn tensor(rng: &mut SmallRng, axes: &[(&str, usize)]) -> Tensor<F> {
        let layout = Layout::new(axes).unwrap();
        let mask = layout.mask_table::<F>();
        let values = mask
            .iter()
            .map(|m| {
                if m.is_zero() {
                    F::ZERO
                } else {
                    rng.random::<F>()
                }
            })
            .collect();
        Tensor::new(layout, values).unwrap()
    }

    /// Commit, open twice and verify; the second opening recommits the stack from its
    /// seed. A tagged commitment is a function of the key, the tag and the tensors. A wrong value, a changed value of the hiding proof
    /// and the proof on another transcript are refused.
    #[test]
    fn hiding_open_and_reject() {
        let mut rng = SmallRng::seed_from_u64(21);
        let tensors = [
            tensor(&mut rng, &[("t", 40), ("e", 96)]),
            tensor(&mut rng, &[("k", 700)]),
        ];
        let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|t| (t, true)).collect();
        let members: Vec<Member> = tensors
            .iter()
            .map(|t| Member::new(t.layout().clone(), true))
            .collect();
        let pcs = ZkWhirPcs::new(WhirParams::default(), [5; 32]);
        let (c, data) = pcs.commit_tagged("t", &refs).unwrap();
        // One key, one tag, one commitment; another key, another tag or no tag, which
        // draws fresh randomness, another.
        assert_eq!(c, pcs.commit_tagged("t", &refs).unwrap().0);
        assert_ne!(c, pcs.commit_tagged("u", &refs).unwrap().0);
        assert_ne!(c, pcs.commit(&refs).unwrap().0);
        assert_ne!(pcs.commit(&refs).unwrap().0, pcs.commit(&refs).unwrap().0);
        assert_ne!(
            c,
            ZkWhirPcs::new(WhirParams::default(), [6; 32])
                .commit_tagged("t", &refs)
                .unwrap()
                .0
        );
        assert_ne!(c, plain_root(&refs));
        let claims: Vec<(usize, Claim<EF>)> = [0usize, 1, 0]
            .iter()
            .map(|&j| {
                let p: Vec<EF> = (0..tensors[j].num_variables())
                    .map(|_| rand_ext(&mut rng))
                    .collect();
                let v = tensors[j].eval(&p);
                (j, Claim::new(&format!("m{j}"), p, v))
            })
            .collect();
        let opened: Vec<Opened<'_, F, EF>> = claims
            .iter()
            .map(|(j, cl)| Opened {
                member: *j,
                claim: cl,
                tensor: &tensors[*j],
            })
            .collect();
        let start = |label: &[u8]| {
            let mut t = new_transcript(label);
            Pcs::<F, EF>::observe(&pcs, &c, &mut t);
            t
        };
        let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
        let verdict = |claims: &[(usize, &Claim<EF>)], o: &ZkWhirOpening, label: &[u8]| {
            pcs.verify(&members, &c, claims, o, &mut start(label))
        };
        let first = pcs
            .open(&data, &members, &opened, &mut start(b"h"))
            .unwrap();
        let second = pcs
            .open(&data, &members, &opened, &mut start(b"h"))
            .unwrap();
        verdict(&refs_c, &first, b"h").unwrap();
        verdict(&refs_c, &second, b"h").unwrap();
        // A wrong value.
        let wrong = Claim::new("m1", claims[1].1.point.clone(), claims[1].1.value + EF::ONE);
        let mut bad = refs_c.clone();
        bad[1] = (1, &wrong);
        assert!(verdict(&bad, &first, b"h").is_err());
        // The batched value of the hiding proof changed.
        let mut changed = first.clone();
        changed.0[0].whir.evals[0] += EF::ONE;
        assert!(verdict(&refs_c, &changed, b"h").is_err());
        // Another transcript.
        assert!(verdict(&refs_c, &first, b"other").is_err());
    }

    fn plain_root(refs: &[(&Tensor<F>, bool)]) -> WhirCommitment {
        super::super::WhirPcs::default().commit(refs).unwrap().0
    }
}

#[cfg(test)]
mod security {
    use super::*;

    /// The hiding opening's security at the sizes we commit: the plain round structure
    /// it inherits, and the query and combination rounds of its masked base case.
    #[test]
    fn hiding_security_at_sizes() {
        let pcs = ZkWhirPcs::new(WhirParams::default(), [1; 32]);
        for nv in [13, 16, 20, 22, 24] {
            let (union, [plain, query, gamma]) = pcs.security(nv).unwrap();
            println!(
                "2^{nv}: union {union:.2} bits, plain rounds {plain:.2}, base-case query {query:.2}, combination {gamma:.2}"
            );
            assert!(union > 95.0, "2^{nv}: {union}");
        }
    }
}
