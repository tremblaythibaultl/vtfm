//! Ensembling (M10a; plan, M10): the ensemble of `K` members which differ by
//! permutations is `K` caches and `K` query proofs.
//!
//! A member permutes the feature groups and the classes of a training set exported
//! with its raw rows (M9). Its training rows are the raw rows of the training set with
//! the groups in its order and the labels relabelled by its class permutation. Its
//! preprocessing proof starts from the training set's `com_R` and shows that its model
//! inputs `com_X` and its statistics `com_S`, the test target code among them, are
//! those of the permuted rows (`prep::verify_member`): the order is a public wiring of
//! the rows and the relabelling a public map of the labels' one-hot, both bound by the
//! digest of `com_S`. Its cache is phase A of its model inputs, which its own one-time
//! phase proves against the shared `com_W`, and its query is the test row's raw row
//! in its order, proven against its `com_KV` and its `com_S`. The column embeddings are
//! those of a group's position, as in TabPFN's feature shuffling, so that the members
//! compute different functions.
//!
//! The verifier of an ensemble holds `com_W`, the trusted `com_R` of the training
//! set, the members and the test row's raw row. For each member it verifies the
//! preprocessing proof from `com_R`, the one-time phase against the shared `com_W`
//! and the member's `com_X`, and the query against the `com_KV` and the `com_S` these
//! return, and checks that the query's raw row is the test row in the member's order.
//! It combines the logits, the sum over the members of each one's logit of the class
//! it relabels the class to: `K` times their mean, i.e. the members are averaged
//! before the softmax, while TabPFN averages their probabilities by default. The
//! argmax of the sum is the ensemble's prediction.

use super::chunk::Cut;
use super::offline::{self, OfflineProof, TrustedTraining};
use super::prep::{self, PrepProof, RawRows, Schema, Stats, TrustedRaw};
use super::setup::Commitments;
use super::{ComW, Query, Result, Settings, TabpfnError};
use crate::gkr;
use crate::model::{Cache, IntTensor, NullSink, Ops, Params, Run, phase_a, phase_b};
use crate::pcs::Pcs;
use crate::poly::{EF, F};
use crate::sumcheck::new_transcript;

/// One member: the group at each position, and the class each class is relabelled to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    /// `groups[j]` is the run's group at position `j`.
    pub groups: Vec<usize>,
    /// `classes[c]` is the label of class `c` in the member.
    pub classes: Vec<usize>,
}

impl Member {
    pub fn identity(groups: usize, classes: usize) -> Self {
        Self {
            groups: (0..groups).collect(),
            classes: (0..classes).collect(),
        }
    }

    /// The member of the rotations by `shift` of the groups and of the classes.
    pub fn rotation(groups: usize, classes: usize, shift: usize) -> Self {
        Self {
            groups: (0..groups).map(|j| (j + shift) % groups).collect(),
            classes: (0..classes).map(|c| (c + shift) % classes).collect(),
        }
    }

    fn check(&self, groups: usize, classes: usize) -> Result<()> {
        let is_perm = |p: &[usize], n: usize| {
            let mut seen = vec![false; n];
            p.len() == n
                && p.iter()
                    .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
        };
        if !is_perm(&self.groups, groups) || !is_perm(&self.classes, classes) {
            return Err(TabpfnError::Statement(format!(
                "a member of {} groups and {} classes for {groups} and {classes}",
                self.groups.len(),
                self.classes.len()
            )));
        }
        Ok(())
    }

    /// Rows `(R, G, w)` with their groups in the member's order.
    fn permute_groups(&self, rows: &IntTensor) -> IntTensor {
        let (r, g, w) = (rows.shape[0], rows.shape[1], rows.shape[2]);
        let mut data = Vec::with_capacity(rows.data.len());
        for i in 0..r {
            for &src in &self.groups {
                let at = (i * g + src) * w;
                data.extend_from_slice(&rows.data[at..at + w]);
            }
        }
        IntTensor::new(vec![r, g, w], data)
    }

    /// A raw row `(G, 2)` in the member's order.
    fn permute_row(&self, row: &IntTensor) -> IntTensor {
        let rows = IntTensor::new(vec![1, row.shape[0], row.shape[1]], row.data.clone());
        let out = self.permute_groups(&rows);
        IntTensor::new(row.shape.clone(), out.data)
    }
}

/// The run of a member of an ensemble of a run with its raw rows: its raw rows,
/// labels and statistics, its model inputs and targets from them by the fixed-point
/// preprocessing, and its cache and logits by the integer model.
pub fn member_run(params: &Params, run: &Run, member: &Member) -> Result<Run> {
    let base = Schema::of_run(params, run)?;
    if base.is_member() {
        return Err(TabpfnError::Statement("a member of a member".into()));
    }
    member.check(run.dims.G, run.dims.n_classes)?;
    let schema = base.member(&member.groups, &member.classes)?;
    let p = prep::prep_of(run)?;
    let mut q = p.clone();
    q.meta.order = member.groups.clone();
    q.meta.relabel = member.classes.clone();
    q.train_values = member.permute_groups(&p.train_values);
    q.train_codes = member.permute_groups(&p.train_codes);
    q.test_values = member.permute_groups(&p.test_values);
    q.test_codes = member.permute_groups(&p.test_codes);
    for y in q.labels.data.iter_mut() {
        *y = member.classes[usize::try_from(*y)
            .map_err(|_| TabpfnError::Statement(format!("the label {y} is no class")))?]
            as i64;
    }
    let train = RawRows {
        values: q.train_values.clone(),
        codes: q.train_codes.clone(),
    };
    let test = RawRows {
        values: q.test_values.clone(),
        codes: q.test_codes.clone(),
    };
    let stats = Stats::fit(&train, &q.labels, &schema)?;
    q.impute = stats.impute.clone();
    q.mean = stats.mean.clone();
    q.squares = stats.squares.clone();
    q.divisor = stats.divisor.clone();
    q.test_target = stats.test_target;
    let (bits, frac) = prep::input_format(params)?;
    let train_features = prep::features(&stats, &train, bits, frac)?;
    let test_features = prep::features(&stats, &test, bits, frac)?;
    let n = run.dims.N;
    let train_targets = IntTensor::new(
        vec![n, 2],
        q.labels.data.iter().flat_map(|&y| [y << frac, 0]).collect(),
    );
    let test_targets = IntTensor::new(
        vec![run.dims.M, 2],
        (0..run.dims.M)
            .flat_map(|_| [stats.test_target << frac, prep::NAN_CODE << frac])
            .collect(),
    );
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink)?;
    let cache = phase_a(&mut ops, &train_features, &train_targets)?;
    let logits = phase_b(&mut ops, &cache, &test_features, &test_targets)?;
    let Cache { keys, values } = cache;
    Ok(Run {
        name: format!("{}_member", run.name),
        train_features,
        train_targets,
        test_features,
        test_targets,
        logits,
        cache_keys: keys,
        cache_values: values,
        trace_a: Vec::new(),
        trace_b: Vec::new(),
        trace_tensors: Default::default(),
        prep: Some(q),
        ..run.clone()
    })
}

/// The proofs of one member: its preprocessing from `com_R`, its one-time phase and
/// its query.
#[derive(Clone, Debug)]
pub struct MemberProof<C, O> {
    pub prep: PrepProof<C, O>,
    pub offline: OfflineProof<C, O>,
    pub query: gkr::Proof<C, O>,
}

pub type MemberProofOf<P> = MemberProof<<P as Pcs<F, EF>>::Commitment, <P as Pcs<F, EF>>::Opening>;

/// The proofs of a member for test row `row` of a run, against `com_W` and the run's
/// `com_R`: the member's query, its raw row in the member's order, and its proofs.
#[allow(clippy::too_many_arguments)]
pub fn prove_member<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_r: &Commitments<P>,
    run: &Run,
    member: &Member,
    cut: Cut,
    row: usize,
    settings: &Settings,
) -> Result<(Query, MemberProofOf<P>)> {
    let r = member_run(params, run, member)?;
    let (prep, com, _) = prep::prove(pcs, params, com_r, &r, settings)?;
    let (offline, off, _) = offline::prove(pcs, params, com_w, &com.com_x, &r, cut, settings)?;
    let (mut queries, query, _) = super::prove_raw_rows(
        pcs,
        params,
        com_w,
        &off.com_kv,
        &com.com_s,
        &r,
        &[row],
        settings,
        &mut new_transcript(b"zktfm-query"),
    )?;
    Ok((
        queries.remove(0),
        MemberProof {
            prep,
            offline,
            query,
        },
    ))
}

/// A member's query is the test row's raw row in the member's order, and nothing else.
fn member_query(base: &RawRows, member: &Member, query: &Query) -> Result<()> {
    let raw = query.raw.as_ref().ok_or_else(|| {
        TabpfnError::Statement("an ensemble of queries from their raw rows".into())
    })?;
    if raw.values != member.permute_row(&base.values)
        || raw.codes != member.permute_row(&base.codes)
    {
        return Err(TabpfnError::Statement(
            "a member's query is not the test row in the member's order".into(),
        ));
    }
    Ok(())
}

/// The ensemble's logits from its members' queries: for each class of the run, the
/// sum over the members of the logit of the class it is relabelled to.
pub fn combine(members: &[Member], queries: &[Query]) -> Vec<i64> {
    let k = members.first().map_or(0, |m| m.classes.len());
    (0..k)
        .map(|c| {
            members
                .iter()
                .zip(queries)
                .map(|(m, q)| q.logits.data[m.classes[c]])
                .sum()
        })
        .collect()
}

/// Accept the proofs of an ensemble of the test row `base` of the training set under
/// the trusted `com_R`, against `com_W`: for each member, its preprocessing from
/// `com_R` in its order and relabelling, its one-time phase cut by `cut` against
/// `com_W` and the member's `com_X`, and its query, the test row in its order, against
/// the `com_KV` and the `com_S` these return. Returns the combined logits.
#[allow(clippy::too_many_arguments)]
pub fn verify<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &ComW<P::Commitment>,
    trusted: &TrustedRaw<P::Commitment>,
    members: &[Member],
    cut: Cut,
    settings: &Settings,
    base: &RawRows,
    queries: &[Query],
    proofs: &[MemberProofOf<P>],
) -> Result<Vec<i64>> {
    let k = members.len();
    if k == 0 || queries.len() != k || proofs.len() != k {
        return Err(TabpfnError::Statement(format!(
            "{k} members, {} queries and {} proofs",
            queries.len(),
            proofs.len()
        )));
    }
    base.check(&trusted.schema)?;
    for ((m, q), p) in members.iter().zip(queries).zip(proofs) {
        m.check(trusted.schema.groups(), trusted.schema.classes)?;
        let accepted = prep::verify_member(
            pcs,
            params,
            trusted,
            (&m.groups, &m.classes),
            settings,
            &p.prep,
        )?;
        let training = TrustedTraining {
            com_w: com_w.clone(),
            com_x: accepted.com_x.clone(),
            com_x_digest: accepted.com_x_digest,
            dims: trusted.dims,
        };
        let com_kv_digest =
            offline::verify(pcs, params, &training, settings, Some(cut), &p.offline)?;
        let (t, stats) =
            accepted.trusted_queries(com_w.clone(), p.offline.com_kv.clone(), com_kv_digest);
        member_query(base, m, q)?;
        if q.dims != trusted.dims {
            return Err(TabpfnError::Statement(
                "a member's query is of another training set".into(),
            ));
        }
        super::verify_raw_rows(
            pcs,
            params,
            &t,
            &stats,
            std::slice::from_ref(q),
            settings,
            &p.query,
            &mut new_transcript(b"zktfm-query"),
        )?;
    }
    Ok(combine(members, queries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tabpfn::QueryDims;

    fn raw(values: Vec<i64>) -> RawRows {
        RawRows {
            values: IntTensor::new(vec![3, 2], values),
            codes: IntTensor::new(vec![3, 2], vec![0; 6]),
        }
    }

    fn query(r: RawRows, logits: Vec<i64>) -> Query {
        Query {
            dims: QueryDims { n: 4, g: 3 },
            features: IntTensor::new(vec![0], vec![]),
            targets: IntTensor::new(vec![0], vec![]),
            logits: IntTensor::new(vec![logits.len()], logits),
            raw: Some(r),
        }
    }

    /// A member's groups and classes are permutations; its query is the test row's
    /// raw row in its order and nothing else, never a query of model inputs; the
    /// combination sums the logit of each class's relabelling.
    #[test]
    fn members_and_their_combination() {
        let m = Member::rotation(3, 2, 1);
        assert_eq!(
            (m.groups.clone(), m.classes.clone()),
            (vec![1, 2, 0], vec![1, 0])
        );
        assert!(m.check(3, 2).is_ok());
        assert!(
            Member {
                groups: vec![0, 0, 1],
                classes: vec![0, 1]
            }
            .check(3, 2)
            .is_err()
        );
        let base = raw(vec![1, 2, 3, 4, 5, 6]);
        let ok = query(raw(vec![3, 4, 5, 6, 1, 2]), vec![7, 9]);
        assert!(member_query(&base, &m, &ok).is_ok());
        assert!(member_query(&base, &m, &query(base.clone(), vec![7, 9])).is_err());
        let mut model = ok.clone();
        model.raw = None;
        assert!(member_query(&base, &m, &model).is_err());
        let id = Member::identity(3, 2);
        let same = query(base.clone(), vec![10, 20]);
        assert_eq!(combine(&[id, m], &[same, ok]), vec![10 + 9, 20 + 7]);
    }
}
