//! Several stacks in one Merkle tree, opened by one WHIR proof (`docs/whir.md`, "Trees
//! of stacks").
//!
//! The stacks of a tree have the same size. Each is encoded as WHIR encodes a stack,
//! a matrix of `2^folding` columns, and the leaf at a row is the chain over the stacks
//! of their rows there (`hash::chain_rows`), so that the commitment hashes the stacks
//! one at a time and keeps 32 bytes per row. An opening reduces the claims on each
//! stack to one by the `batch` driver, as for a tree of one stack, then moves the
//! claims of the stacks to one point by a sumcheck (`unify`), draws a coefficient per
//! stack and runs WHIR on the combination of the stacks at that point. The first
//! oracle WHIR reads is then the combination of the stacks' codewords, which the
//! verifier computes at every queried row from the rows of every stack the tree's
//! leaf authenticates; every later round is WHIR's own. The prover encodes each
//! stack again when it answers the queries, one stack at a time.

use p3_commit::{Encoder, ExtensionMmcs, Mmcs as _};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_matrix::Dimensions;
use p3_matrix::dense::{DenseMatrix, RowMajorMatrix, RowMajorMatrixView, RowMajorMatrixViewMut};
use p3_matrix::extension::FlatMatrixView;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::SumcheckData;
use p3_sumcheck::constraints::statement::{EqStatement, SelectStatement};
use p3_sumcheck::constraints::{Constraint, Statements};
use p3_sumcheck::product_polynomial::ProductPolynomial;
use p3_sumcheck::strategy::{Basis, SumcheckProver, VariableOrder};
use p3_sumcheck::verify_final_sumcheck_rounds;
use p3_whir::transcript::{WhirProverTranscript, WhirVerifierTranscript};
use p3_whir::{
    QueryOpenings, SharedProofOpening, WhirConfig, WhirDomain, WhirProof, WhirQueryPoint,
    WhirRoundProof, WhirShape,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{Dft, Mmcs};
use crate::pcs::{PcsError, Result};
use crate::poly::{EF, F, eq_eval, restrict_vars};
use crate::sumcheck::{Claim, Transcript};

type ExtMmcs = ExtensionMmcs<F, EF, Mmcs>;
type ExtData = <Mmcs as p3_commit::Mmcs<F>>::ProverData<FlatMatrixView<F, EF, DenseMatrix<EF>>>;
type MultiProof = <Mmcs as p3_commit::Mmcs<F>>::MultiProof;
/// The Merkle tree over the leaves of a tree of stacks.
pub(super) type LeafTree = <Mmcs as p3_commit::Mmcs<F>>::ProverData<RowMajorMatrix<F>>;
/// The rows of the stacks of a tree at the queried positions, each row the rows of
/// every stack back to back, and the proof of their leaves.
pub(super) type TreeRows = SharedProofOpening<F, MultiProof>;

/// The codeword of a stack as WHIR's commitment encodes it (`commit_base` of
/// `p3-sumcheck` in the prefix order): the stack transposed into rows of
/// `2^folding`, the first variables of the stack along a row, each column encoded at
/// the rate `2^-log_inv_rate`. Row `j` is what a query at `j` opens.
pub(super) fn encode(
    dft: &Dft,
    stack: &[F],
    folding: usize,
    log_inv_rate: usize,
) -> RowMajorMatrix<F> {
    let width = 1 << folding;
    let height = stack.len() / width;
    let mut values = F::zero_vec((height << log_inv_rate) * width);
    RowMajorMatrixView::new(stack, height).transpose_into(&mut RowMajorMatrixViewMut::new(
        &mut values[..stack.len()],
        width,
    ));
    dft.encode_batch_padded(RowMajorMatrix::new(values, width), log_inv_rate)
}

/// The leaves of a tree, one chain per row, which take the stacks' codewords one at
/// a time.
pub(super) struct Leaves(Vec<[F; 4]>);

impl Leaves {
    pub(super) fn new(rows: usize) -> Self {
        Self(vec![[F::ZERO; 4]; rows])
    }

    pub(super) fn absorb(&mut self, codeword: &RowMajorMatrix<F>) {
        crate::hash::chain_rows(&mut self.0, &codeword.values, codeword.width);
    }

    /// The root and the tree over the leaves.
    pub(super) fn commit(self, mmcs: &Mmcs) -> (super::Root, LeafTree) {
        let flat: Vec<F> = self.0.into_iter().flatten().collect();
        mmcs.commit_matrix(RowMajorMatrix::new(flat, 4))
    }
}

/// The verifier's leaf of a row of every stack of a tree.
fn leaf(row: &[F], row_width: usize) -> [F; 4] {
    row.chunks(row_width)
        .fold([F::ZERO; 4], |d, r| crate::hash::chain_one(&d, r))
}

/// The sumcheck which moves the claims `f_i(r_i) = v_i` on the stacks of a tree to
/// one point `ρ`: for coefficients `μ_i`, `Σ_i μ_i v_i = Σ_x Σ_i μ_i eq(r_i, x) f_i(x)`,
/// of degree two per variable, one message `[H(0), H(2)]` per variable, then the
/// values `f_i(ρ)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unify {
    pub rounds: Vec<[EF; 2]>,
    pub values: Vec<EF>,
}

/// `eq(r, t)` of one coordinate.
fn eq1(r: EF, t: EF) -> EF {
    r * t + (EF::ONE - r) * (EF::ONE - t)
}

/// The quadratic through `(0, h0)`, `(1, h1)`, `(2, h2)` at `x`.
fn quadratic(h0: EF, h1: EF, h2: EF, x: EF) -> EF {
    let half = F::TWO.inverse();
    let (x1, x2) = (x - EF::ONE, x - EF::TWO);
    h0 * x1 * x2 * half - h1 * x * x2 + h2 * x * x1 * half
}

/// The table of a stack over its first `h` variables with the others at the batched
/// point's: what the first half of `unify` reads, made while the batch holds the stack.
pub(super) fn first_half(stack: &[F], point: &[EF]) -> Vec<EF> {
    let n = point.len();
    let h = n / 2;
    restrict_vars(stack, n, h..n, &point[h..])
}

/// The prover of `unify`, on the claims `claims` with the tables of `first_half`, and
/// `second_half(i, ρ_A)` the table of the `i`-th stack over its last variables with
/// its first ones at `ρ_A`, which reads the stack again. The point `ρ` and the values.
pub(super) fn unify_prove<T: Transcript<F, EF>>(
    claims: &[Claim<EF>],
    halves: Vec<Vec<EF>>,
    mut second_half: impl FnMut(usize, &[EF]) -> Result<Vec<EF>>,
    t: &mut T,
) -> Result<(Unify, Vec<EF>)> {
    let n = claims[0].point.len();
    let h = n / 2;
    let mu = t.sample_exts(claims.len());
    let mut sum: EF = claims.iter().zip(&mu).map(|(c, &m)| m * c.value).sum();
    let mut tables = halves;
    let mut weights = vec![EF::ONE; claims.len()];
    let mut rho: Vec<EF> = Vec::with_capacity(n);
    let mut rounds = Vec::with_capacity(n);
    for j in 0..n {
        if j == h {
            tables = (0..claims.len())
                .map(|i| second_half(i, &rho))
                .collect::<Result<_>>()?;
        }
        let end = if j < h { h } else { n };
        // Each stack's table over the variables `j..end`, its first at 0 and 1 and the
        // others at the stack's point.
        let mut msg = [EF::ZERO; 3];
        for (i, c) in claims.iter().enumerate() {
            let table = &tables[i];
            let half = table.len() / 2;
            let rest = &c.point[j + 1..end];
            let (l0, l1) = if rest.is_empty() {
                (table[0], table[1])
            } else {
                let eq = crate::poly::eq_table(rest);
                let dot = |s: &[EF]| s.iter().zip(&eq).map(|(&a, &b)| a * b).sum::<EF>();
                (dot(&table[..half]), dot(&table[half..]))
            };
            for (k, m) in msg.iter_mut().enumerate() {
                let x = EF::from_u64(k as u64);
                *m += mu[i] * weights[i] * eq1(c.point[j], x) * (l0 + x * (l1 - l0));
            }
        }
        debug_assert_eq!(msg[0] + msg[1], sum);
        let round = [msg[0], msg[2]];
        t.observe_exts(&round);
        let r = t.sample_ext();
        sum = quadratic(msg[0], msg[1], msg[2], r);
        for (i, c) in claims.iter().enumerate() {
            let table = &mut tables[i];
            let half = table.len() / 2;
            let (lo, hi) = table.split_at(half);
            *table = lo.iter().zip(hi).map(|(&a, &b)| a + r * (b - a)).collect();
            weights[i] *= eq1(c.point[j], r);
        }
        rho.push(r);
        rounds.push(round);
    }
    let values: Vec<EF> = tables.iter().map(|t| t[0]).collect();
    debug_assert_eq!(
        sum,
        (0..claims.len())
            .map(|i| mu[i] * weights[i] * values[i])
            .sum::<EF>()
    );
    t.observe_exts(&values);
    Ok((Unify { rounds, values }, rho))
}

/// The verifier of `unify`: the point `ρ`, at which the stacks take `proof.values`.
pub(super) fn unify_verify<T: Transcript<F, EF>>(
    claims: &[Claim<EF>],
    proof: &Unify,
    t: &mut T,
) -> Result<Vec<EF>> {
    let n = claims[0].point.len();
    if proof.rounds.len() != n || proof.values.len() != claims.len() {
        return Err(PcsError::Rejected(
            "the move of a tree's claims to one point is not of its shape".into(),
        ));
    }
    let mu = t.sample_exts(claims.len());
    let mut sum: EF = claims.iter().zip(&mu).map(|(c, &m)| m * c.value).sum();
    let mut rho = Vec::with_capacity(n);
    for round in &proof.rounds {
        t.observe_exts(round);
        let r = t.sample_ext();
        sum = quadratic(round[0], sum - round[0], round[1], r);
        rho.push(r);
    }
    let want: EF = claims
        .iter()
        .zip(&mu)
        .zip(&proof.values)
        .map(|((c, &m), &v)| m * eq_eval(&c.point, &rho) * v)
        .sum();
    if want != sum {
        return Err(PcsError::Rejected(
            "the move of a tree's claims to one point: the final sum is not the values'".into(),
        ));
    }
    t.observe_exts(&proof.values);
    Ok(rho)
}

/// The shape of a WHIR run on a tree of `stacks` stacks: WHIR's for one claim, its
/// committed row `stacks` rows wide, which the run's domain separator binds.
fn shape<T: Transcript<F, EF>>(config: &WhirConfig<EF, F, T>, stacks: usize) -> WhirShape {
    let mut shape = WhirShape::new(config, 1);
    shape.commitment_row_width = stacks << config.round_folding_factor(0);
    shape
}

/// The commitment of a folded round, as WHIR's `commit_extension` in the prefix
/// order.
fn commit_extension(
    dft: &Dft,
    mmcs: &ExtMmcs,
    poly: &Poly<EF>,
    folding: usize,
    log_inv_rate: usize,
) -> (super::Root, ExtData) {
    let n = poly.num_variables();
    let width = 1 << folding;
    let height = (1 << log_inv_rate) * (1 << (n - folding));
    let mut values = EF::zero_vec(height * width);
    RowMajorMatrixView::new(poly.as_slice(), 1 << (n - folding)).transpose_into(
        &mut RowMajorMatrixViewMut::new(&mut values[..1 << n], width),
    );
    let encoded =
        dft.encode_extension_batch_padded(RowMajorMatrix::new(values, width), log_inv_rate);
    mmcs.commit_matrix(encoded)
}

/// The statement of the queries of a round at their folded values.
fn select(
    dft: &Dft,
    num_variables: usize,
    log_folded: usize,
    round_vars: usize,
    indices: &[usize],
    folds: Vec<EF>,
) -> SelectStatement<F, EF> {
    let mut statement = SelectStatement::initialize(num_variables);
    for (&index, eval) in indices.iter().zip(folds) {
        match WhirDomain::<F, EF>::query_point(dft, log_folded, round_vars, index) {
            WhirQueryPoint::Univariate(var) => statement.add_constraint(var, eval),
            WhirQueryPoint::Multilinear(point) => statement.add_point_constraint(point, eval),
        }
    }
    statement
}

/// WHIR's prover on the combination `g` of the stacks of a tree of `stacks` stacks,
/// at the claim `g(point) = value`, as `p3-whir`'s `prove` with one claim, except that
/// the first oracle's queries are answered by `open_tree(indices, folding point)`:
/// the rows of every stack and their folded combination at each index.
#[allow(clippy::too_many_arguments)]
pub(super) fn whir_prove<T: Transcript<F, EF>>(
    config: &WhirConfig<EF, F, T>,
    dft: &Dft,
    mmcs: &Mmcs,
    stacks: usize,
    g: Vec<EF>,
    point: &[EF],
    value: EF,
    mut open_tree: impl FnMut(&[usize], &Point<EF>) -> Result<(TreeRows, Vec<EF>)>,
    t: &mut T,
) -> Result<WhirProof<F, EF, Mmcs>> {
    if config.commitment_ood_samples() != 0 {
        return Err(PcsError::Commit(
            "a tree of stacks under a regime of samples out of the domain".into(),
        ));
    }
    let nv = config.num_variables();
    let ext = ExtMmcs::new(*mmcs);
    let mut transcript = WhirProverTranscript::<T, F, EF>::new(t, shape(config, stacks));
    let mut eq = EqStatement::initialize(nv);
    eq.add_evaluated_constraint(Point::new(point.to_vec()), value);
    let (weights, sum) =
        Constraint::<F, EF>::new(EF::ONE, nv, vec![Statements::Eq(eq)]).combine_new();
    let poly = ProductPolynomial::new_unpacked(VariableOrder::Prefix, Poly::new(g), weights);
    let mut initial_sumcheck = SumcheckData::default();
    let (mut prover, mut folding) = transcript.delegate_initial_fold(|ch| {
        let mut prover = SumcheckProver::new(poly, sum);
        let r = prover.compute_sumcheck_polynomials(
            &mut initial_sumcheck,
            ch,
            config.round_folding_factor(0),
            config.starting_folding_pow_bits(),
            None,
        );
        (prover, r)
    });
    let mut previous: Option<ExtData> = None;
    let mut rounds = Vec::with_capacity(config.n_rounds());
    for round in 0..config.n_rounds() {
        let params = &config.round_parameters()[round];
        let num_variables = nv - config.total_folded_through(round);
        let next = config.round_folding_factor(round + 1);
        let (root, data) = commit_extension(dft, &ext, &prover.evals(), next, params.log_inv_rate);
        transcript.commitment(root.clone());
        let mut ood = EqStatement::initialize(num_variables);
        let mut ood_answers = Vec::with_capacity(params.ood_samples);
        for _ in 0..params.ood_samples {
            let p = Point::expand_from_univariate(transcript.ood_point(), num_variables);
            let eval = prover.eval(&p);
            transcript.ood_answer(eval);
            ood_answers.push(eval);
            ood.add_evaluated_constraint(p, eval);
        }
        let pow_witness = transcript.query_pow(round);
        let indices = transcript.query_indices(round);
        let (openings, folds) =
            match open_round(&ext, previous.as_ref(), &indices, &folding, &mut open_tree) {
                Ok(o) => o,
                Err(e) => return Err(abandon(transcript, e)),
            };
        let stir = select(
            dft,
            num_variables,
            params.log_folded_domain_size,
            params.num_variables,
            &indices,
            folds,
        );
        let constraint = Constraint::new_with_existing_claim(
            transcript.round_batching(),
            num_variables,
            vec![Statements::Eq(ood), Statements::Select(stir)],
        );
        let mut sumcheck = SumcheckData::default();
        folding = transcript.delegate_round_fold(|ch| {
            prover.compute_sumcheck_polynomials(
                &mut sumcheck,
                ch,
                next,
                params.folding_pow_bits,
                Some(constraint),
            )
        });
        previous = Some(data);
        rounds.push(WhirRoundProof {
            commitment: Some(root),
            ood_answers,
            pow_witness,
            openings,
            sumcheck,
        });
    }
    let final_poly = prover.evals();
    transcript.final_poly(final_poly.as_slice());
    let final_pow_witness = transcript.query_pow(config.n_rounds());
    let indices = transcript.query_indices(config.n_rounds());
    let (final_openings, _) =
        match open_round(&ext, previous.as_ref(), &indices, &folding, &mut open_tree) {
            Ok(o) => o,
            Err(e) => return Err(abandon(transcript, e)),
        };
    let final_sumcheck = transcript.delegate_final_fold(|ch| {
        let mut data = SumcheckData::default();
        let _ = prover.compute_sumcheck_polynomials(
            &mut data,
            ch,
            config.final_sumcheck_rounds(),
            config.final_folding_pow_bits(),
            None,
        );
        data
    });
    transcript.finish();
    Ok(WhirProof {
        initial_ood_answers: Vec::new(),
        initial_sumcheck,
        rounds,
        final_poly: Some(final_poly),
        final_pow_witness,
        final_openings,
        final_sumcheck,
    })
}

/// The error of a run the prover gives up, whose transcript the error discards: the
/// driver is dropped without the check that every step was played, which would panic.
fn abandon<T>(transcript: WhirProverTranscript<'_, T, F, EF>, e: PcsError) -> PcsError {
    std::mem::forget(transcript);
    e
}

/// The queries of a round on the previous oracle: the tree's when there is none.
fn open_round(
    ext: &ExtMmcs,
    previous: Option<&ExtData>,
    indices: &[usize],
    folding: &Point<EF>,
    open_tree: &mut impl FnMut(&[usize], &Point<EF>) -> Result<(TreeRows, Vec<EF>)>,
) -> Result<(QueryOpenings<F, EF, MultiProof>, Vec<EF>)> {
    match previous {
        None => {
            let (rows, folds) = open_tree(indices, folding)?;
            Ok((QueryOpenings::Base(rows), folds))
        }
        Some(data) => {
            let (values, proof) = ext.open_multi_batch(indices, data);
            let rows: Vec<Vec<EF>> = values.into_iter().map(|mut m| m.swap_remove(0)).collect();
            let folds = rows
                .iter()
                .map(|r| Poly::new(r.clone()).eval_ext::<F>(folding))
                .collect();
            Ok((
                QueryOpenings::Extension(SharedProofOpening { rows, proof }),
                folds,
            ))
        }
    }
}

/// The rows of every stack of a tree at `indices`, from the stacks' codewords in
/// order (`codeword(k)`), the proof of their leaves from `tree`, and their combination
/// by `coefficients` (the stack and its coefficient, for the stacks with a claim)
/// folded at `folding`.
pub(super) fn tree_rows(
    mmcs: &Mmcs,
    tree: &LeafTree,
    rows: Vec<Vec<F>>,
    indices: &[usize],
    row_width: usize,
    coefficients: &[(usize, EF)],
    folding: &Point<EF>,
) -> (TreeRows, Vec<EF>) {
    let (_, proof) = mmcs.open_multi_batch(indices, tree);
    let folds = rows
        .par_iter()
        .map(|row| fold_row(row, row_width, coefficients, folding))
        .collect();
    (SharedProofOpening { rows, proof }, folds)
}

/// `Σ_k c_k · fold(row_k)` of the rows of a tree at one index.
fn fold_row(row: &[F], row_width: usize, coefficients: &[(usize, EF)], folding: &Point<EF>) -> EF {
    coefficients
        .iter()
        .map(|&(k, c)| {
            c * Poly::new(row[k * row_width..(k + 1) * row_width].to_vec()).eval_base(folding)
        })
        .sum()
}

/// WHIR's verifier on a tree of `stacks` stacks under `root`, at the claim
/// `Σ_k c_k f_k(point) = value` of the combination by `coefficients`: `p3-whir`'s
/// `verify` with one claim, except that the first oracle's answers are the rows of
/// every stack, which the leaves of the tree authenticate and the coefficients
/// combine.
#[allow(clippy::too_many_arguments)]
pub(super) fn whir_verify<T: Transcript<F, EF>>(
    config: &WhirConfig<EF, F, T>,
    dft: &Dft,
    mmcs: &Mmcs,
    root: &super::Root,
    stacks: usize,
    coefficients: &[(usize, EF)],
    point: &[EF],
    value: EF,
    proof: &WhirProof<F, EF, Mmcs>,
    t: &mut T,
) -> Result<()> {
    let reject = |m: String| PcsError::Rejected(format!("WHIR: {m}"));
    let n_rounds = config.n_rounds();
    if proof.rounds.len() != n_rounds {
        return Err(reject(format!(
            "{} rounds for {n_rounds}",
            proof.rounds.len()
        )));
    }
    if !proof.initial_ood_answers.is_empty() || config.commitment_ood_samples() != 0 {
        return Err(reject(
            "samples out of the domain on a tree of stacks".into(),
        ));
    }
    for (round, r) in proof.rounds.iter().enumerate() {
        if config.round_parameters()[round].pow_bits == 0 && r.pow_witness != F::ZERO {
            return Err(reject(format!(
                "a non-canonical grinding witness at round {round}"
            )));
        }
    }
    if config.final_round_config().pow_bits == 0 && proof.final_pow_witness != F::ZERO {
        return Err(reject("a non-canonical final grinding witness".into()));
    }
    if config.final_sumcheck_rounds() == 0 && proof.final_sumcheck.is_some() {
        return Err(reject("an unexpected final sumcheck".into()));
    }
    let mut transcript = WhirVerifierTranscript::<T, F, EF>::new(t, shape(config, stacks));
    let result = replay(
        config,
        dft,
        mmcs,
        root,
        stacks,
        coefficients,
        point,
        value,
        proof,
        &mut transcript,
    );
    match result {
        Ok(()) => {
            transcript.finish();
            Ok(())
        }
        Err(e) => {
            transcript.abort();
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn replay<T: Transcript<F, EF>>(
    config: &WhirConfig<EF, F, T>,
    dft: &Dft,
    mmcs: &Mmcs,
    root: &super::Root,
    stacks: usize,
    coefficients: &[(usize, EF)],
    point: &[EF],
    value: EF,
    proof: &WhirProof<F, EF, Mmcs>,
    transcript: &mut WhirVerifierTranscript<'_, T, F, EF>,
) -> Result<()> {
    let reject = |m: String| PcsError::Rejected(format!("WHIR: {m}"));
    let nv = config.num_variables();
    let ext = ExtMmcs::new(*mmcs);
    let mut constraints = Vec::new();
    let mut randomness = Vec::new();
    let mut eq = EqStatement::initialize(nv);
    eq.add_evaluated_constraint(Point::new(point.to_vec()), value);
    let initial = Constraint::<F, EF>::new(EF::ONE, nv, vec![Statements::Eq(eq)]);
    let mut claimed = EF::ZERO;
    initial.combine_evals(&mut claimed);
    let folding = transcript.delegate_initial_fold(|ch| {
        proof.initial_sumcheck.verify_rounds(
            ch,
            &mut claimed,
            config.round_folding_factor(0),
            config.starting_folding_pow_bits(),
            Basis::Evaluation,
        )
    });
    constraints.push(initial);
    randomness.push(folding.map_err(|e| reject(format!("{e:?}")))?);
    let mut previous: Option<&super::Root> = None;
    for round in 0..config.n_rounds() {
        let params = &config.round_parameters()[round];
        let r = &proof.rounds[round];
        let num_variables = nv - config.total_folded_through(round);
        let commitment = r
            .commitment
            .as_ref()
            .ok_or_else(|| reject(format!("no commitment at round {round}")))?;
        transcript.commitment(commitment.clone());
        if r.ood_answers.len() != params.ood_samples {
            return Err(reject(format!(
                "{} samples out of the domain",
                r.ood_answers.len()
            )));
        }
        let mut ood = EqStatement::initialize(num_variables);
        for &answer in &r.ood_answers {
            let p = Point::expand_from_univariate(transcript.ood_point(), num_variables);
            transcript.ood_answer(answer);
            ood.add_evaluated_constraint(p, answer);
        }
        transcript
            .query_pow(round, r.pow_witness)
            .map_err(|e| reject(format!("{e:?}")))?;
        let indices = transcript.query_indices(round);
        let folds = check_round(
            mmcs,
            &ext,
            root,
            previous,
            stacks,
            coefficients,
            params.domain_size >> params.folding_factor,
            1 << params.folding_factor,
            &indices,
            &r.openings,
            randomness.last().expect("the initial folding"),
        )?;
        let stir = select(
            dft,
            num_variables,
            params.log_folded_domain_size,
            params.num_variables,
            &indices,
            folds,
        );
        let constraint = Constraint::new_with_existing_claim(
            transcript.round_batching(),
            num_variables,
            vec![Statements::Eq(ood), Statements::Select(stir)],
        );
        constraint.combine_evals(&mut claimed);
        constraints.push(constraint);
        let folding = transcript
            .delegate_round_fold(|ch| {
                r.sumcheck.verify_rounds(
                    ch,
                    &mut claimed,
                    config.round_folding_factor(round + 1),
                    params.folding_pow_bits,
                    Basis::Evaluation,
                )
            })
            .map_err(|e| reject(format!("{e:?}")))?;
        randomness.push(folding);
        previous = Some(commitment);
    }
    let final_poly = proof
        .final_poly
        .as_ref()
        .ok_or_else(|| reject("no final polynomial".into()))?;
    transcript
        .final_poly(final_poly.as_slice())
        .map_err(|e| reject(format!("{e:?}")))?;
    let last = config.final_round_config();
    transcript
        .query_pow(config.n_rounds(), proof.final_pow_witness)
        .map_err(|e| reject(format!("{e:?}")))?;
    let indices = transcript.query_indices(config.n_rounds());
    let folds = check_round(
        mmcs,
        &ext,
        root,
        previous,
        stacks,
        coefficients,
        last.domain_size >> last.folding_factor,
        1 << last.folding_factor,
        &indices,
        &proof.final_openings,
        randomness.last().expect("the initial folding"),
    )?;
    let stir = select(
        dft,
        last.num_variables,
        last.log_folded_domain_size,
        last.num_variables,
        &indices,
        folds,
    );
    if !stir.verify(final_poly) {
        return Err(reject(
            "the final polynomial is not the queries' folds".into(),
        ));
    }
    let closing = transcript
        .delegate_final_fold(|ch| {
            verify_final_sumcheck_rounds(
                proof.final_sumcheck.as_ref(),
                ch,
                &mut claimed,
                config.final_sumcheck_rounds(),
                config.final_folding_pow_bits(),
                Basis::Evaluation,
            )
        })
        .transpose()
        .map_err(|e| reject(format!("{e:?}")))?
        .unwrap_or_else(|| Point::new(Vec::new()));
    randomness.push(closing.clone());
    let all = Point::new(
        randomness
            .into_iter()
            .flat_map(IntoIterator::into_iter)
            .collect(),
    );
    let weight = VariableOrder::Prefix.eval_constraints_poly(&constraints, &all);
    if claimed != weight * final_poly.eval_ext::<F>(&closing) {
        return Err(reject(
            "the final sum is not the weight times the polynomial".into(),
        ));
    }
    Ok(())
}

/// The folds of a round's queries on the previous oracle, the tree when there is none,
/// after their proof.
#[allow(clippy::too_many_arguments)]
fn check_round(
    mmcs: &Mmcs,
    ext: &ExtMmcs,
    root: &super::Root,
    previous: Option<&super::Root>,
    stacks: usize,
    coefficients: &[(usize, EF)],
    height: usize,
    width: usize,
    indices: &[usize],
    openings: &QueryOpenings<F, EF, MultiProof>,
    folding: &Point<EF>,
) -> Result<Vec<EF>> {
    let reject = |m: &str| PcsError::Rejected(format!("WHIR: {m}"));
    match (previous, openings) {
        (None, QueryOpenings::Base(o)) => {
            if o.rows.len() != indices.len() || o.rows.iter().any(|r| r.len() != stacks * width) {
                return Err(reject(
                    "the rows of the tree are not one per query and stack",
                ));
            }
            let leaves: Vec<Vec<[F; 4]>> =
                o.rows.par_iter().map(|r| vec![leaf(r, width)]).collect();
            mmcs.verify_multi_batch(
                root,
                &[Dimensions { height, width: 4 }],
                indices,
                &leaves,
                &o.proof,
            )
            .map_err(|_| reject("the rows of the stacks are not the tree's leaves"))?;
            Ok(o.rows
                .par_iter()
                .map(|r| fold_row(r, width, coefficients, folding))
                .collect())
        }
        (Some(root), QueryOpenings::Extension(o)) => {
            if o.rows.len() != indices.len() {
                return Err(reject("the rows of a round are not one per query"));
            }
            let rows: Vec<Vec<&[EF]>> = o.rows.iter().map(|r| vec![r.as_slice()]).collect();
            ext.verify_multi_batch(
                root,
                &[Dimensions { height, width }],
                indices,
                &rows,
                &o.proof,
            )
            .map_err(|_| reject("the rows of a round are not its commitment's"))?;
            Ok(o.rows
                .iter()
                .map(|r| Poly::new(r.clone()).eval_ext::<F>(folding))
                .collect())
        }
        _ => Err(reject("the openings of a round are not of its oracle")),
    }
}
