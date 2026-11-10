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
//! function of the committed tensors; the masked proofs of M11 (`with_masks`, `--zk`)
//! mask them. Nor does the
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
//!
//! Under masks (M11, `with_masks`), a commitment is laid out for its role in a
//! masked proof (`Role`), every stack with a tail of randomness after its boxes, which
//! no claim reaches and every value the proof reveals of the stack includes: the
//! stack at the point it is opened. A proof's own commitments, its advice and pads,
//! have a small tail; the masks of its sumchecks a tail of half their stack, which the
//! first round of their batching mixes into every value it sends; and a published
//! commitment, which every proof that uses it opens once, a tail sized for
//! `openings` proofs, in its rotated layout: the leading variables of the physical
//! stack, the columns of the encoding, are the trailing variables of the logical one,
//! so that the tail is the top rows of every column, next to the rows of randomness
//! `p3-whir` puts after them. The values of a column at the spot checks of
//! `openings` openings are then those of a polynomial whose top coefficients, of
//! consecutive degrees, are uniform and outnumber the checks, which leaves them
//! uniform whatever the message (`m11.md`).

use std::sync::{Arc, Mutex};

use crate::hash::ByteHash;
use chacha20::ChaCha20Rng;
use chacha20::rand_core::SeedableRng;
use p3_commit::MultilinearPcs;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_symmetric::CryptographicHasher;
use p3_whir::{HidingWhirPcs, HidingWhirProverData, ZkParameters, ZkWhirConfig, ZkWhirProof};

use super::whir::{Dft, Mmcs, Plan, WhirCommitment, open_stacks, verify_stacks};
use super::{Member, Opened, Pcs, PcsError, Result, Role, Stacks, WhirParams};
use crate::poly::{EF, F, Layout, Tensor};
use crate::sumcheck::batch::BatchProof;
use crate::sumcheck::{Claim, ProofTranscript, Transcript};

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
    /// The masked proofs (M11): the proofs a published commitment's tail is sized
    /// for. `None` is the hiding commitment of M10a.
    pub masks: Option<usize>,
    /// The file which counts the openings of the published stacks across processes
    /// (`with_ledger`); without it, each prover's data counts its own.
    pub ledger: Option<std::path::PathBuf>,
}

/// The tail of a proof's own stacks, enough for its one opening's value.
const FRESH_TAIL: usize = 1 << 8;

/// The proofs a published commitment is laid out for by default under masks.
pub const DEFAULT_OPENINGS: usize = 64;

/// The degree of the extension over the field of the stacks: the entries of the
/// field one opened value of a stack reveals.
const EXT_DEGREE: usize = 2;

impl std::fmt::Debug for ZkWhirPcs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZkWhirPcs({})", self.describe())
    }
}

impl ZkWhirPcs {
    /// The commitment under the secret `key`.
    pub fn new(params: WhirParams, key: [u8; 32]) -> Self {
        Self {
            mmcs: params.mmcs(),
            params,
            zk: ZkParameters {
                ell_zk: 4,
                mask_log_inv_rate: 1,
            },
            key,
            masks: super::trivial::masks_on().then_some(DEFAULT_OPENINGS),
            ledger: None,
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
        let mut out = Self::public(self.params.clone());
        out.masks = self.masks;
        out
    }

    /// The hiding commitment of M10a, whatever the switch of the test suite.
    pub fn without_masks(mut self) -> Self {
        self.masks = None;
        self
    }

    /// The masked proofs of M11, with published commitments for `openings` proofs.
    pub fn with_masks(mut self, openings: usize) -> Self {
        self.masks = Some(openings.max(1));
        self
    }

    /// The openings of the published stacks counted in the file `path`, which every
    /// prover under the key shares, so that no stack is opened more than `openings`
    /// times across processes. The file holds a hash of each stack's seed and its
    /// count; two provers which run at once may both take the last opening.
    pub fn with_ledger(mut self, path: std::path::PathBuf) -> Self {
        self.ledger = Some(path);
        self
    }

    /// Takes one opening of a published stack, refused past its limit: in the
    /// ledger, or in the stack's own count without one.
    fn take_opening(&self, stack: &ZkStack, part: usize) -> Result<()> {
        let Some(limit) = stack.limit else {
            return Ok(());
        };
        let spent = |n: usize| {
            PcsError::Commit(format!(
                "stack {part} of a published commitment already opened {n} times, the \
                 openings its tail is laid out for: remake the published commitments"
            ))
        };
        let Some(path) = &self.ledger else {
            let n = stack
                .opened
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return if n >= limit { Err(spent(n)) } else { Ok(()) };
        };
        let io = |e: std::io::Error| PcsError::Commit(format!("{}: {e}", path.display()));
        let mut counts: std::collections::BTreeMap<String, usize> = match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| PcsError::Commit(format!("{}: {e}", path.display())))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
            Err(e) => return Err(io(e)),
        };
        let id: String = ByteHash
            .hash_iter_slices([&b"zktfm openings"[..], &stack.seed])
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let n = counts.entry(id).or_default();
        if *n >= limit {
            return Err(spent(*n));
        }
        *n += 1;
        let bytes = serde_json::to_vec_pretty(&counts).expect("counts");
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes).map_err(io)?;
        std::fs::rename(&tmp, path).map_err(io)
    }

    /// The spot checks of one opening on the first oracle of a stack of `2^nv`, the
    /// rows of randomness `p3-whir` gives every column for them.
    pub fn first_randomness(&self, nv: usize) -> Result<usize> {
        type Cache = std::collections::BTreeMap<(String, usize), usize>;
        static CACHE: Mutex<Cache> = Mutex::new(Cache::new());
        let key = (self.describe(), nv);
        if let Some(&t) = CACHE.lock().expect("the cache").get(&key) {
            return Ok(t);
        }
        let t = self.config::<ProofTranscript>(nv)?.oracle_randomness()[0];
        CACHE.lock().expect("the cache").insert(key, t);
        Ok(t)
    }

    /// The plan of a masked commitment of `role`, and the rotation of its stacks.
    fn masked_plan(&self, members: &[Member], role: Role) -> Result<(Plan, usize)> {
        let openings = self
            .masks
            .ok_or_else(|| PcsError::Commit("a masked commitment without masks".into()))?;
        match role {
            Role::Fresh => Ok((
                Plan::with_tail(members, &self.params, MIN_HIDING_STACK, FRESH_TAIL)?,
                0,
            )),
            Role::Masks => {
                // A tail as large as the boxes: the second half of the stack.
                let cells: usize = members.iter().map(|m| m.layout.len()).sum();
                Ok((
                    Plan::with_tail(members, &self.params, MIN_HIDING_STACK, cells)?,
                    0,
                ))
            }
            Role::Published => {
                // The rows of a column the spot checks of `openings` openings reveal,
                // beyond the randomness of one, plus one for a row the boxes share,
                // plus the rows of the values the openings reveal, each an extension
                // element: `EXT_DEGREE` entries of the stack's field (`m11.md`).
                let k = self.params.folding;
                let values = (EXT_DEGREE * openings).div_ceil(1 << k);
                let mut t0 = self.first_randomness(self.params.max_stack)?;
                loop {
                    let tail = ((openings - 1) * t0 + 1 + values) << k;
                    let plan = Plan::with_tail(members, &self.params, MIN_HIDING_STACK, tail)?;
                    let need = plan
                        .parts
                        .iter()
                        .map(|&(_, nv)| self.first_randomness(nv))
                        .collect::<Result<Vec<_>>>()?
                        .into_iter()
                        .max()
                        .unwrap_or(t0);
                    if need <= t0 {
                        return Ok((plan, k));
                    }
                    t0 = need;
                }
            }
        }
    }

    /// A masked commitment: each stack's boxes, its tail of randomness, drawn from
    /// the seed of `tag` or from the operating system, in the layout of `role`.
    fn commit_masked(
        &self,
        members: &[(&Tensor<F>, bool)],
        role: Role,
        tag: Option<&str>,
    ) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        let ms: Vec<Member> = members
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let tensors: Vec<&Tensor<F>> = members.iter().map(|(t, _)| *t).collect();
        let (plan, rotate) = self.masked_plan(&ms, role)?;
        let stacks = plan.stacks(rotate);
        let limit = match role {
            Role::Published => self.masks,
            _ => None,
        };
        let mut roots = Vec::with_capacity(plan.parts.len());
        let mut parts = Vec::with_capacity(plan.parts.len());
        for (part, &(_, nv)) in plan.parts.iter().enumerate() {
            let mut logical = plan.stack(part, &tensors);
            let used = plan.used(part);
            let seed = match tag {
                Some(tag) => self.seed(tag, part, &logical[..used]),
                None => os_seed(),
            };
            let mut rng = ChaCha20Rng::from_seed(ByteHash.hash_iter_slices([&seed[..], b"tail"]));
            for x in &mut logical[used..] {
                *x = uniform(&mut rng);
            }
            let mut physical = vec![F::ZERO; logical.len()];
            for (x, &v) in logical.iter().enumerate() {
                physical[stacks.physical(nv, x)] = v;
            }
            let (root, data) = self.commit_stack(&physical, seed)?;
            roots.push(root.clone());
            let layout =
                Layout::new(&[("stack", 1 << nv)]).map_err(|e| PcsError::Commit(e.to_string()))?;
            let stack =
                Tensor::new(layout, physical).map_err(|e| PcsError::Commit(e.to_string()))?;
            parts.push(ZkStack {
                stack,
                root,
                seed,
                data: Mutex::new(Some(data)),
                limit,
                opened: Default::default(),
            });
        }
        Ok((roots, Arc::new(ZkWhirData { parts })))
    }

    fn config<T: Transcript<F, EF>>(&self, nv: usize) -> Result<ZkWhirConfig<EF, F, T>> {
        ZkWhirConfig::new(nv, self.params.protocol(), self.zk.clone())
            .map_err(|e| PcsError::Commit(format!("hiding WHIR at 2^{nv}: {e}")))
    }

    fn inner<T: Transcript<F, EF>>(&self, nv: usize, seed: [u8; 32]) -> Result<Inner<T>> {
        Ok(HidingWhirPcs::new(
            self.config::<T>(nv)?,
            self.dft.clone(),
            self.mmcs,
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
        ByteHash.hash_iter_slices([&head[..], &body[..]])
    }

    fn commit_stack(
        &self,
        stack: &[F],
        seed: [u8; 32],
    ) -> Result<(p3_symmetric::MerkleCap<F, [F; 4]>, Data)> {
        let nv = stack.len().trailing_zeros() as usize;
        let pcs = self.inner::<ProofTranscript>(nv, seed)?;
        // The graph binds the root with `observe`; this transcript is discarded.
        let mut unused = self.transcript(b"hiding whir commit");
        MultilinearPcs::<EF, ProofTranscript>::commit(&pcs, Poly::new(stack.to_vec()), &mut unused)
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
                limit: None,
                opened: Default::default(),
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
            .config::<ProofTranscript>(num_variables)?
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

/// A uniform element of the field, by rejection.
pub fn uniform(rng: &mut impl chacha20::rand_core::Rng) -> F {
    loop {
        let v = rng.next_u64();
        if v < F::ORDER_U64 {
            return F::from_u64(v);
        }
    }
}

/// Under `test-hooks` only, for `examples/fingerprint.rs`: while a label is set, `os_seed`
/// is BLAKE2s(label, count), the count restarting whenever the label is set.
#[cfg(feature = "test-hooks")]
static FINGERPRINT: Mutex<Option<(String, u64)>> = Mutex::new(None);

/// Sets the label of `os_seed`'s stream, or with `None` gives it back to the OS.
#[cfg(feature = "test-hooks")]
pub fn fingerprint_label(label: Option<&str>) {
    *FINGERPRINT.lock().expect("the fingerprint's label") = label.map(|l| (l.to_string(), 0));
}

/// 32 bytes from the operating system.
pub fn os_seed() -> [u8; 32] {
    #[cfg(feature = "test-hooks")]
    {
        let mut at = FINGERPRINT.lock().expect("the fingerprint's label");
        if let Some((label, count)) = at.as_mut() {
            *count += 1;
            return ByteHash.hash_iter_slices([label.as_bytes(), &count.to_le_bytes()]);
        }
    }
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
    /// The openings a published stack's tail is laid out for (M11), and the count of
    /// this prover's.
    limit: Option<usize>,
    opened: std::sync::atomic::AtomicUsize,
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
        let masked = match self.masks {
            Some(q) => format!(", masked proofs, published commitments for {q} openings"),
            None => String::new(),
        };
        format!(
            "hiding {}, masks of {} coefficients at rate 2^-{}{masked}",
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
        match self.masks {
            Some(_) => self.commit_masked(members, Role::Fresh, None),
            None => self.commit_seeded(members, None),
        }
    }

    fn commit_tagged(
        &self,
        tag: &str,
        members: &[(&Tensor<F>, bool)],
    ) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        match self.masks {
            Some(_) => self.commit_masked(members, Role::Published, Some(tag)),
            None => self.commit_seeded(members, Some(tag)),
        }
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

    fn masked(&self) -> bool {
        self.masks.is_some()
    }

    fn masked_commit(
        &self,
        members: &[(&Tensor<F>, bool)],
        role: Role,
        tag: Option<&str>,
    ) -> Result<(WhirCommitment, Arc<ZkWhirData>)> {
        self.commit_masked(members, role, tag)
    }

    fn masked_stacks(&self, members: &[Member], role: Role) -> Result<Stacks> {
        let (plan, rotate) = self.masked_plan(members, role)?;
        Ok(plan.stacks(rotate))
    }

    fn masked_tables<'a>(&self, data: &'a Arc<ZkWhirData>) -> Result<Vec<&'a [F]>> {
        Ok(data.parts.iter().map(|p| p.stack.evals()).collect())
    }

    fn masked_open<T: Transcript<F, EF>>(
        &self,
        data: &Arc<ZkWhirData>,
        part: usize,
        point: &[EF],
        t: &mut T,
    ) -> Result<ZkWhirOpening> {
        let stack = data
            .parts
            .get(part)
            .ok_or_else(|| PcsError::Commit(format!("no stack {part}")))?;
        let nv = stack.stack.num_variables();
        self.take_opening(stack, part)?;
        let taken = stack.data.lock().expect("a stack's data").take();
        let prover_data = match taken {
            Some(d) => d,
            None => self.commit_stack(stack.stack.evals(), stack.seed)?.1,
        };
        let pcs = self.inner::<T>(nv, os_seed())?;
        pcs.observe_commitment(&stack.root, t);
        let whir = pcs
            .open(prover_data, vec![Point::new(point.to_vec())], t)
            .map_err(|e| PcsError::Commit(format!("hiding WHIR: {e:?}")))?;
        Ok(ZkWhirOpening(vec![ZkStackOpening {
            values: Vec::new(),
            batch: BatchProof::none(),
            whir,
        }]))
    }

    fn masked_verify<T: Transcript<F, EF>>(
        &self,
        commitment: &WhirCommitment,
        members: &[Member],
        role: Role,
        part: usize,
        point: &[EF],
        value: EF,
        opening: &ZkWhirOpening,
        t: &mut T,
    ) -> Result<()> {
        let stacks = self.masked_stacks(members, role)?;
        let (Some(&nv), Some(root), [o]) =
            (stacks.parts.get(part), commitment.get(part), &opening.0[..])
        else {
            return Err(PcsError::Rejected("an opening of no stack".into()));
        };
        if commitment.len() != stacks.parts.len() || point.len() != nv || !o.values.is_empty() {
            return Err(PcsError::Rejected("an opening of another layout".into()));
        }
        if o.whir.evals != [value] {
            return Err(PcsError::Rejected(
                "hiding WHIR: the stack's value is not the claimed one".into(),
            ));
        }
        self.inner::<T>(nv, [0; 32])?
            .verify(root, &o.whir, t, vec![Point::new(point.to_vec())])
            .map_err(|e| PcsError::Rejected(format!("hiding WHIR: {e:?}")))
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{BasedVectorSpace, Field};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::sumcheck::new_transcript;

    /// WHIR at a lower target and grinding, so that an opening is cheap in a debug
    /// build; the refusals do not depend on them. `hiding_security_at_sizes` checks
    /// the default parameters.
    fn light() -> WhirParams {
        WhirParams {
            security_level: 40,
            pow_bits: 4,
            ..WhirParams::default()
        }
    }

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
        let pcs = ZkWhirPcs::new(light(), [5; 32]).without_masks();
        let (c, data) = pcs.commit_tagged("t", &refs).unwrap();
        // One key, one tag, one commitment; another key, another tag or no tag, which
        // draws fresh randomness, another.
        assert_eq!(c, pcs.commit_tagged("t", &refs).unwrap().0);
        assert_ne!(c, pcs.commit_tagged("u", &refs).unwrap().0);
        assert_ne!(c, pcs.commit(&refs).unwrap().0);
        assert_ne!(pcs.commit(&refs).unwrap().0, pcs.commit(&refs).unwrap().0);
        assert_ne!(
            c,
            ZkWhirPcs::new(light(), [6; 32])
                .without_masks()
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

#[cfg(test)]
mod masked_layouts {
    use p3_field::{BasedVectorSpace, Field};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::eq_table;

    /// WHIR at a lower target and grinding: the counting of the openings does not
    /// depend on them, and each opening is then cheap in a debug build.
    fn light() -> WhirParams {
        WhirParams {
            security_level: 40,
            pow_bits: 4,
            ..WhirParams::default()
        }
    }

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    /// The weights of a claim on the stacks, as the prover adds them and as the
    /// verifier evaluates them, agree, in every role; and a claim's weights against
    /// the committed stack are the claim's value.
    #[test]
    fn claim_weights_agree() {
        let mut rng = SmallRng::seed_from_u64(9);
        let tensors: Vec<Tensor<F>> = [
            vec![("t", 3usize), ("e", 5)],
            vec![("k", 700)],
            vec![("a", 1)],
        ]
        .iter()
        .map(|axes| {
            let layout = Layout::new(axes).unwrap();
            let mask = layout.mask_table::<F>();
            let v = mask
                .iter()
                .map(|m| if m.is_zero() { F::ZERO } else { rng.random() })
                .collect();
            Tensor::new(layout, v).unwrap()
        })
        .collect();
        let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|t| (t, true)).collect();
        let members: Vec<Member> = tensors
            .iter()
            .map(|t| Member::new(t.layout().clone(), true))
            .collect();
        let pcs = ZkWhirPcs::new(WhirParams::default(), [2; 32]).with_masks(3);
        for (role, tag) in [
            (Role::Published, Some("p")),
            (Role::Fresh, None),
            (Role::Masks, None),
        ] {
            let (_, data) = pcs.masked_commit(&refs, role, tag).unwrap();
            let stacks = pcs.masked_stacks(&members, role).unwrap();
            let tables = pcs.masked_tables(&data).unwrap();
            for (m, t) in tensors.iter().enumerate() {
                let point: Vec<EF> = (0..t.num_variables()).map(|_| ext(&mut rng)).collect();
                let mut w: Vec<Vec<EF>> = stacks
                    .parts
                    .iter()
                    .map(|&nv| vec![EF::ZERO; 1 << nv])
                    .collect();
                for (p, w) in w.iter_mut().enumerate() {
                    stacks.add_claim_on(w, p, m, &point, EF::ONE);
                }
                let value: EF = w
                    .iter()
                    .zip(&tables)
                    .map(|(w, s)| w.iter().zip(*s).map(|(&a, &b)| a * EF::from(b)).sum::<EF>())
                    .sum();
                assert_eq!(value, t.eval(&point), "{role:?}, member {m}");
                for (p, &nv) in stacks.parts.iter().enumerate() {
                    let gamma: Vec<EF> = (0..nv).map(|_| ext(&mut rng)).collect();
                    let eq = eq_table(&gamma);
                    let direct: EF = w[p].iter().zip(&eq).map(|(&a, &b)| a * b).sum();
                    assert_eq!(
                        direct,
                        stacks.claim_at(p, m, &point, &gamma),
                        "{role:?}, member {m}, stack {p}"
                    );
                }
            }
        }
    }

    /// A published stack refuses the opening past the openings its tail is laid out
    /// for: in its prover's own count, and across provers in a ledger.
    #[test]
    fn published_openings_are_counted() {
        let mut rng = SmallRng::seed_from_u64(10);
        let layout = Layout::new(&[("k", 300)]).unwrap();
        let t = Tensor::new(layout, (0..512).map(|_| rng.random()).collect()).unwrap();
        let refs = [(&t, false)];
        let open = |pcs: &ZkWhirPcs, data: &Arc<ZkWhirData>| {
            let nv = data.parts[0].stack.num_variables();
            let point: Vec<EF> = (0..nv)
                .map(|_| ext(&mut SmallRng::seed_from_u64(1)))
                .collect();
            pcs.masked_open(
                data,
                0,
                &point,
                &mut crate::sumcheck::new_transcript(b"open"),
            )
            .map(|_| ())
        };
        let pcs = ZkWhirPcs::new(light(), [5; 32]).with_masks(2);
        let (_, data) = pcs
            .masked_commit(&refs, Role::Published, Some("p"))
            .unwrap();
        open(&pcs, &data).unwrap();
        open(&pcs, &data).unwrap();
        assert!(open(&pcs, &data).is_err());
        // A proof's own stacks are opened once and not counted.
        let (_, fresh) = pcs.masked_commit(&refs, Role::Fresh, None).unwrap();
        for _ in 0..3 {
            open(&pcs, &fresh).unwrap();
        }
        let ledger = std::env::temp_dir().join(format!("zktfm-ledger-{}", std::process::id()));
        let _ = std::fs::remove_file(&ledger);
        let pcs = pcs.with_ledger(ledger.clone());
        for _ in 0..2 {
            let (_, data) = pcs
                .masked_commit(&refs, Role::Published, Some("p"))
                .unwrap();
            open(&pcs, &data).unwrap();
        }
        let (_, data) = pcs
            .masked_commit(&refs, Role::Published, Some("p"))
            .unwrap();
        assert!(open(&pcs, &data).is_err());
        // Another tag is another stack.
        let (_, data) = pcs
            .masked_commit(&refs, Role::Published, Some("q"))
            .unwrap();
        open(&pcs, &data).unwrap();
        std::fs::remove_file(&ledger).unwrap();
    }
}
