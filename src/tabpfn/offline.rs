//! The statement, the prover and the verifier of the offline phase (plan, Sections 2
//! and 3.6): `KV = PhaseA(W, X)` for the parameters under `com_W`, the training rows
//! under `com_X` and the cache under `com_KV`, which the queries of M5 read.
//!
//! The verifier holds `com_W` and `com_X` with the digests it trusts, of the
//! checkpoint and of the training set, the latter binding N and G through the layouts
//! of the inputs. The prover runs phase A once, commits the cache under the layout of
//! `com_KV` and the boundaries of the cut, and proves each chunk of the cut on its own,
//! in its own transcript. A chunk's transcript starts with the digest of the whole
//! statement, i.e. of `com_W`, `com_X`, `com_KV`, the cut and the commitment to every
//! boundary, and with the label of the chunk, so that the chunks are proven apart and
//! in any order, on as many machines, and none of them can be moved to another
//! statement or another place. The verifier recomputes every digest, builds the graph
//! of each chunk of the cut, gives each its commitments from the statement, the
//! boundaries included, and accepts when every chunk of the cut verifies, once and in
//! its place. Two chunks then read one commitment of each boundary they share, and
//! every boundary is the value its producer computes, so that the chunks prove the
//! phase whole: the cache under `com_KV` is the image of the inputs under `com_X`.
//! On acceptance the verifier returns the digest of `com_KV`, which a verifier of
//! queries then trusts.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::hash::ByteHash;
use p3_symmetric::CryptographicHasher;

use super::chunk::{Chunk, ChunkGraph, Cut, boundary_layouts, com_x_layouts, plan};
use super::chunk_advice::{
    chunk_witness, column_selection, input_tensors, phase_a_pass, train_dims,
};
use super::query::QueryDims;
use super::setup::{
    ComW, Commitments, cache_tensor, com_kv_committed, com_kv_digest, com_w_committed,
    com_w_digest, com_w_parts, digest_of, members,
};
use super::{Result, Settings, TabpfnError};
use crate::gkr::{
    self, Committed, CostSheet, Graph, Kind, Proof, ProofOf, ProofSize, Public, Witness,
};
use crate::model::{Params, Run};
use crate::pcs::{Member, Pcs};
use crate::poly::{EF, F, Layout, Tensor};
use crate::sumcheck::{ProofTranscript, Transcript};

/// The public inputs of a chunk, which the verifier holds.
pub(super) const PUBLIC: [&str; 2] = ["in.columns", super::chunk::TEST_TARGET];

/// `com_X`: the features and the targets of the training rows of a run.
pub fn commit_inputs<P: Pcs<F, EF>>(pcs: &P, run: &Run) -> Result<Commitments<P>> {
    Commitments::of(pcs, "com_X", &input_tensors(run)?)
}

/// `com_X` as the verifier holds it: its commitment and the members the sizes of the
/// training set give.
pub fn com_x_committed<C: Clone>(
    params: &Params,
    dims: QueryDims,
    commitment: &C,
) -> Result<Committed<C>> {
    Ok(Committed {
        commitment: commitment.clone(),
        members: members(&com_x_layouts(params, dims)?),
    })
}

/// The digest of `com_X` from its commitment and the sizes of the training set,
/// which a verifier compares with the digest it trusts.
pub fn com_x_digest<C: serde::Serialize + Clone>(
    scheme: &str,
    params: &Params,
    dims: QueryDims,
    commitment: &C,
) -> Result<[u8; 32]> {
    digest_of(
        &super::setup::with_scheme("com_X", scheme),
        &[com_x_committed(params, dims, commitment)?],
    )
}

/// The boundaries of a cut as the verifier holds them, one commitment each, in name
/// order.
pub(super) fn boundary_groups<C: Clone>(
    layouts: &BTreeMap<String, Layout>,
    commitments: &BTreeMap<String, C>,
) -> Result<Vec<Committed<C>>> {
    if layouts.keys().ne(commitments.keys()) {
        return Err(TabpfnError::Statement(
            "the commitments and their layouts name different tensors".into(),
        ));
    }
    Ok(layouts
        .iter()
        .zip(commitments.values())
        .map(|((n, l), c)| Committed {
            commitment: c.clone(),
            members: vec![(n.clone(), Member::new(l.clone(), true))],
        })
        .collect())
}

/// What the prover of a cut holds after the pass of phase A: the cache and the
/// boundaries, committed.
pub struct Offline<P: Pcs<F, EF>> {
    pub cut: Cut,
    pub dims: QueryDims,
    pub cache: Tensor<F>,
    pub com_kv: Commitments<P>,
    pub boundaries: Commitments<P>,
    /// The values of the boundaries, which the chunks read.
    pub tensors: BTreeMap<String, Tensor<F>>,
    /// The digest of the statement, which begins every chunk's transcript.
    pub statement: [u8; 32],
    /// Whether the run carried a cache, which the pass's equals.
    pub cache_checked: bool,
    pub pass: Duration,
    pub commit: Duration,
}

impl<P: Pcs<F, EF>> Offline<P> {
    /// Phase A over the training rows, the cache and the boundaries committed.
    pub fn new(
        pcs: &P,
        params: &Params,
        com_w: &Commitments<P>,
        com_x: &Commitments<P>,
        run: &Run,
        cut: Cut,
    ) -> Result<Self> {
        let start = Instant::now();
        let dims = train_dims(run);
        let pass = phase_a_pass(params, run, cut)?;
        let cache = cache_tensor(&pass.cache.keys, &pass.cache.values, dims.columns())?;
        let pass_time = start.elapsed();
        let start = Instant::now();
        let com_kv = super::setup::commit_cache(pcs, cache.clone())?;
        crate::profile!("setup com_kv s={:.6}", start.elapsed().as_secs_f64());
        let b0 = Instant::now();
        let boundaries = Commitments::apart(pcs, "boundaries", &pass.boundaries)?;
        crate::profile!(
            "setup boundaries count={} entries={} s={:.6}",
            pass.boundaries.len(),
            pass.boundaries
                .values()
                .map(|t| t.layout().len())
                .sum::<usize>(),
            b0.elapsed().as_secs_f64()
        );
        let statement = statement_digest(
            &com_w.digest,
            &com_x.digest,
            &com_kv.digest,
            cut,
            &boundaries.digest,
        );
        Ok(Self {
            cut,
            dims,
            cache,
            com_kv,
            boundaries,
            tensors: pass.boundaries,
            statement,
            cache_checked: pass.exported,
            pass: pass_time,
            commit: start.elapsed(),
        })
    }

    /// For the tests only: commit again to the cache and the boundaries as they now
    /// are, without the pass which derives them, and bind the statement to them: what
    /// a prover which changed them would publish.
    #[doc(hidden)]
    pub fn recommit(
        &mut self,
        pcs: &P,
        com_w: &Commitments<P>,
        com_x: &Commitments<P>,
    ) -> Result<()> {
        self.com_kv = super::setup::commit_cache(pcs, self.cache.clone())?;
        self.boundaries = Commitments::apart(pcs, "boundaries", &self.tensors)?;
        self.statement = statement_digest(
            &com_w.digest,
            &com_x.digest,
            &self.com_kv.digest,
            self.cut,
            &self.boundaries.digest,
        );
        Ok(())
    }

    /// The commitments the verifier is given.
    fn proof_of(&self, chunks: Vec<(Chunk, ProofOf<P>)>) -> OfflineProofOf<P> {
        OfflineProof {
            cut: self.cut,
            com_kv: self.com_kv.commitment().clone(),
            boundaries: self.boundaries.by_name(),
            chunks,
        }
    }

    pub fn hex_statement(&self) -> String {
        self.statement.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Drop the values of the boundaries which none of `chunks` reads.
    pub fn keep_for(&mut self, graphs: &[&Graph]) {
        self.tensors
            .retain(|name, _| graphs.iter().any(|g| g.id(name).is_some()));
    }
}

/// The digest of the statement: `com_W`, `com_X`, `com_KV`, the cut and the
/// boundaries, each of fixed length but the cut's name, which is prefixed by its own.
fn statement_digest(
    com_w: &[u8; 32],
    com_x: &[u8; 32],
    com_kv: &[u8; 32],
    cut: Cut,
    boundaries: &[u8; 32],
) -> [u8; 32] {
    let mut bytes = b"zktfm offline".to_vec();
    for d in [com_w, com_x, com_kv] {
        bytes.extend_from_slice(d);
    }
    bytes.extend_from_slice(&(cut.name().len() as u64).to_le_bytes());
    bytes.extend_from_slice(cut.name().as_bytes());
    bytes.extend_from_slice(boundaries);
    ByteHash.hash_iter_slices([&bytes[..]])
}

/// A chunk's transcript: the statement, then the chunk.
fn transcript<P: Pcs<F, EF>>(pcs: &P, statement: &[u8; 32], chunk: Chunk) -> ProofTranscript {
    let mut t = pcs.transcript(b"zktfm-offline");
    Transcript::<F, EF>::observe_label(&mut t, statement);
    Transcript::<F, EF>::observe_label(&mut t, chunk.label().as_bytes());
    t
}

/// The graph of a chunk under the settings; the boundaries it reads have the
/// layouts of the cut.
pub fn chunk_graph(
    params: &Params,
    dims: QueryDims,
    cut: Cut,
    chunk: Chunk,
    settings: &Settings,
) -> Result<Graph> {
    let graph = ChunkGraph::build(
        params,
        dims,
        chunk,
        settings.policy.clone(),
        settings.limb_bits,
        settings.grouping,
    )?;
    let layouts = boundary_layouts(params, dims, cut)?;
    for n in &graph.nodes {
        if let Some(l) = layouts.get(&n.name)
            && (!matches!(n.kind, Kind::Input) || &n.layout != l)
        {
            return Err(TabpfnError::Statement(format!(
                "the boundary {} of {} for {}",
                n.name,
                n.layout.describe(),
                l.describe()
            )));
        }
    }
    Ok(graph)
}

/// What the verifier of phase A holds: `com_W` and `com_X` with the digests it trusts,
/// and the sizes of the training set.
#[derive(Clone, Debug)]
pub struct TrustedTraining<C> {
    pub com_w: ComW<C>,
    pub com_x: C,
    pub com_x_digest: [u8; 32],
    pub dims: QueryDims,
}

impl<C: Clone + serde::Serialize> TrustedTraining<C> {
    pub fn of<P: Pcs<F, EF, Commitment = C>>(
        com_w: &Commitments<P>,
        com_x: &Commitments<P>,
        dims: QueryDims,
    ) -> Self {
        Self {
            com_w: ComW::of(com_w),
            com_x: com_x.commitment().clone(),
            com_x_digest: com_x.digest,
            dims,
        }
    }
}

/// The proof of phase A under a cut: the commitments of the prover, to the cache and
/// to the boundaries, and one proof per chunk, in the order of the cut.
#[derive(Clone, Debug)]
pub struct OfflineProof<C, O> {
    pub cut: Cut,
    pub com_kv: C,
    pub boundaries: BTreeMap<String, C>,
    pub chunks: Vec<(Chunk, Proof<C, O>)>,
}

pub type OfflineProofOf<P> =
    OfflineProof<<P as Pcs<F, EF>>::Commitment, <P as Pcs<F, EF>>::Opening>;

impl<C, O> OfflineProof<C, O> {
    pub fn size<P: Pcs<F, EF, Commitment = C, Opening = O>>(&self, pcs: &P) -> ProofSize {
        let mut out = ProofSize {
            commitments: self
                .boundaries
                .values()
                .chain([&self.com_kv])
                .map(|c| pcs.commitment_bytes(c))
                .sum(),
            ..ProofSize::default()
        };
        for (_, p) in &self.chunks {
            let s = p.size(pcs);
            out.messages += s.messages;
            out.commitments += s.commitments;
            out.openings += s.openings;
        }
        out
    }
}

/// What proving a chunk took, apart from the proof.
#[derive(Clone, Debug)]
pub struct ChunkReport {
    pub chunk: Chunk,
    pub graph: Duration,
    /// The model's pass on the chunk and the advice beside it.
    pub advice: Duration,
    /// The limbs and the multiplicities.
    pub complete: Duration,
    pub prove: Duration,
    pub sheet: CostSheet,
    pub committed_entries: usize,
    /// The attention pairs of the chunk, i.e. its lookups of the exponential.
    pub pairs: usize,
    pub nodes: usize,
    /// The zero-checks and vanishing products, the lookup sites and their instances.
    pub constraints: usize,
    pub sites: usize,
    pub instances: usize,
}

/// The attention pairs of a graph: its real lookups into the exponential.
pub fn pairs(graph: &Graph) -> usize {
    graph
        .sites
        .iter()
        .filter(|s| s.shape.table() == "exp")
        .map(|s| s.shape.layout().real_sizes().iter().product::<usize>())
        .sum()
}

/// The witness of a chunk, completed, and the times it took.
#[allow(clippy::too_many_arguments)]
fn chunk_complete<P: Pcs<F, EF>>(
    graph: &Graph,
    params: &Params,
    off: &Offline<P>,
    run: &Run,
    chunk: Chunk,
    settings: &Settings,
    sheet: &mut CostSheet,
) -> Result<(Witness, Duration, Duration)> {
    let start = Instant::now();
    let given = chunk_witness(
        graph,
        params,
        run,
        chunk,
        &off.tensors,
        &off.cache,
        &settings.policy,
    )?;
    let advice = start.elapsed();
    let start = Instant::now();
    let witness = gkr::complete(graph, &given, sheet)?;
    Ok((witness, advice, start.elapsed()))
}

/// The proof of a complete witness of a chunk.
pub fn prove_witness<P: Pcs<F, EF>>(
    pcs: &P,
    com_w: &Commitments<P>,
    com_x: &Commitments<P>,
    off: &Offline<P>,
    graph: &Graph,
    chunk: Chunk,
    witness: &Witness,
) -> Result<(ProofOf<P>, CostSheet)> {
    let mut t = transcript(pcs, &off.statement, chunk);
    // The commitments in the verifier's order: those of com_W the chunk reads,
    // com_X, com_KV and the boundaries the chunk reads, in name order.
    let known: Vec<&gkr::Known<P>> = com_w_parts(&com_w.groups)
        .iter()
        .filter(|k| super::reads(graph, &k.committed))
        .chain(com_x.known())
        .chain(off.com_kv.known())
        .chain(
            off.boundaries
                .known()
                .into_iter()
                .filter(|k| k.committed.names().any(|n| graph.id(n).is_some())),
        )
        .collect();
    let values: Vec<&str> = PUBLIC
        .iter()
        .copied()
        .filter(|n| graph.id(n).is_some())
        .collect();
    Ok(gkr::prove_with(
        graph, pcs, witness, &known, &values, &mut t,
    )?)
}

/// The proof of one chunk of the cut.
#[allow(clippy::too_many_arguments)]
pub fn prove_chunk<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_x: &Commitments<P>,
    off: &Offline<P>,
    run: &Run,
    chunk: Chunk,
    settings: &Settings,
) -> Result<(ProofOf<P>, ChunkReport)> {
    let start = Instant::now();
    let graph = chunk_graph(params, off.dims, off.cut, chunk, settings)?;
    let graph_time = start.elapsed();
    let mut sheet = CostSheet::default();
    let (witness, advice, complete) =
        chunk_complete(&graph, params, off, run, chunk, settings, &mut sheet)?;
    let start = Instant::now();
    let (proof, prover_sheet) = prove_witness(pcs, com_w, com_x, off, &graph, chunk, &witness)?;
    let prove = start.elapsed();
    sheet.merge(&prover_sheet);
    let committed_entries = graph
        .nodes
        .iter()
        .filter(|n| n.kind.is_advice())
        .map(|n| n.layout.len())
        .sum();
    Ok((
        proof,
        ChunkReport {
            chunk,
            graph: graph_time,
            advice,
            complete,
            prove,
            sheet,
            committed_entries,
            pairs: pairs(&graph),
            nodes: graph.nodes.len(),
            constraints: graph.constraints.len(),
            sites: graph.sites.len(),
            instances: graph.logup.instances().len(),
        },
    ))
}

/// The proof of phase A under a cut, every chunk in turn.
pub fn prove<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_x: &Commitments<P>,
    run: &Run,
    cut: Cut,
    settings: &Settings,
) -> Result<(OfflineProofOf<P>, Offline<P>, Vec<ChunkReport>)> {
    let off = Offline::new(pcs, params, com_w, com_x, run, cut)?;
    let mut chunks = Vec::new();
    let mut reports = Vec::new();
    for chunk in plan(params, off.dims, cut) {
        let (proof, report) = prove_chunk(pcs, params, com_w, com_x, &off, run, chunk, settings)?;
        chunks.push((chunk, proof));
        reports.push(report);
    }
    Ok((off.proof_of(chunks), off, reports))
}

/// The statement a verifier accepts proofs against, from what it trusts and what the
/// prover committed: the digests are recomputed and must be the trusted ones, and
/// the boundaries must be those of the cut.
pub struct Statement<'t, C> {
    trusted: &'t TrustedTraining<C>,
    cut: Cut,
    com_kv: C,
    boundaries: BTreeMap<String, C>,
    digest: [u8; 32],
    /// The digest of `com_KV`, which a verifier of queries trusts on acceptance.
    pub com_kv_digest: [u8; 32],
}

impl<'t, C: Clone + serde::Serialize> Statement<'t, C> {
    pub fn new<P: Pcs<F, EF, Commitment = C>>(
        pcs: &P,
        params: &Params,
        trusted: &'t TrustedTraining<C>,
        cut: Cut,
        com_kv: &C,
        boundaries: &BTreeMap<String, C>,
    ) -> Result<Self> {
        let dims = trusted.dims;
        if com_w_digest(&pcs.describe(), params, trusted.com_w.commitments())?
            != trusted.com_w.digest()
        {
            return Err(TabpfnError::Statement(
                "the parameter file and com_W are not those of the trusted checkpoint".into(),
            ));
        }
        let scheme = super::setup::masked_scheme(pcs);
        if com_x_digest(&scheme, params, dims, &trusted.com_x)? != trusted.com_x_digest {
            return Err(TabpfnError::Statement(
                "com_X and the sizes of the training set are not the trusted ones".into(),
            ));
        }
        let com_kv_digest = com_kv_digest(&scheme, params, dims.n, dims.columns(), com_kv)?;
        let layouts: BTreeMap<String, Layout> = boundary_layouts(params, dims, cut)?;
        let boundaries_digest = digest_of(
            &super::setup::with_scheme("boundaries", &scheme),
            &boundary_groups(&layouts, boundaries)?,
        )?;
        Ok(Self {
            trusted,
            cut,
            com_kv: com_kv.clone(),
            boundaries: boundaries.clone(),
            digest: statement_digest(
                &trusted.com_w.digest(),
                &trusted.com_x_digest,
                &com_kv_digest,
                cut,
                &boundaries_digest,
            ),
            com_kv_digest,
        })
    }

    /// The verifier's view of a chunk's graph: `com_W`, `com_X`, the cache, the
    /// boundaries the chunk reads, and the public selection of the column
    /// embeddings, which it holds and evaluates itself.
    fn public(&self, params: &Params, graph: &Graph) -> Result<Public<C>> {
        let dims = self.trusted.dims;
        let layouts = boundary_layouts(params, dims, self.cut)?;
        let read: Vec<Committed<C>> = boundary_groups(&layouts, &self.boundaries)?
            .into_iter()
            .filter(|g| g.names().any(|n| graph.id(n).is_some()))
            .collect();
        let mut groups: Vec<Committed<C>> =
            com_w_parts(&com_w_committed(params, self.trusted.com_w.commitments())?)
                .iter()
                .filter(|g| super::reads(graph, g))
                .cloned()
                .collect();
        groups.extend([
            com_x_committed(params, dims, &self.trusted.com_x)?,
            com_kv_committed(params, dims.n, dims.columns(), &self.com_kv)?,
        ]);
        groups.extend(read);
        let mut values = BTreeMap::new();
        if let Ok(n) = graph.node("in.columns") {
            let t = column_selection(params, dims)?;
            values.insert(
                n.name.clone(),
                Tensor::new(n.layout.clone(), t.evals().to_vec())?,
            );
        }
        Ok(Public {
            groups,
            values,
            outputs: BTreeMap::new(),
        })
    }

    /// Accept the proof of one chunk of the cut.
    pub fn verify_chunk<P: Pcs<F, EF, Commitment = C>>(
        &self,
        pcs: &P,
        params: &Params,
        settings: &Settings,
        chunk: Chunk,
        proof: &ProofOf<P>,
    ) -> Result<()> {
        if !plan(params, self.trusted.dims, self.cut).contains(&chunk) {
            return Err(TabpfnError::Statement(format!(
                "{chunk:?} is no chunk of the cut by {}",
                self.cut.name()
            )));
        }
        let graph = chunk_graph(params, self.trusted.dims, self.cut, chunk, settings)?;
        let public = self.public(params, &graph)?;
        let mut t = transcript(pcs, &self.digest, chunk);
        gkr::verify(&graph, pcs, &public, proof, &mut t)?;
        Ok(())
    }
}

/// Accept a proof of phase A against the trusted `com_W` and `com_X`: every chunk of
/// the cut once, in its order. The cut is the proof's, which must be `expected` when
/// one is given; any cut proves the same statement, but a verifier may insist on one.
/// Returns the digest of `com_KV`.
pub fn verify<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    trusted: &TrustedTraining<P::Commitment>,
    settings: &Settings,
    expected: Option<Cut>,
    proof: &OfflineProofOf<P>,
) -> Result<[u8; 32]> {
    if let Some(cut) = expected
        && cut != proof.cut
    {
        return Err(TabpfnError::Statement(format!(
            "a proof cut by {}, where the cut by {} is expected",
            proof.cut.name(),
            cut.name()
        )));
    }
    let statement = Statement::new(
        pcs,
        params,
        trusted,
        proof.cut,
        &proof.com_kv,
        &proof.boundaries,
    )?;
    let chunks = plan(params, trusted.dims, proof.cut);
    let given: Vec<Chunk> = proof.chunks.iter().map(|(c, _)| *c).collect();
    if given != chunks {
        return Err(TabpfnError::Statement(format!(
            "{} chunks given for the {} of the cut by {}",
            given.len(),
            chunks.len(),
            proof.cut.name()
        )));
    }
    for (chunk, p) in &proof.chunks {
        statement.verify_chunk(pcs, params, settings, *chunk, p)?;
    }
    Ok(statement.com_kv_digest)
}
