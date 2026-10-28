//! What the soundness tests of the graph prover share: a forging prover, which
//! derives the limbs and multiplicities of changed advice so that only the relations
//! the change breaks fail.

#![allow(dead_code)]

use p3_field::{Field, PrimeCharacteristicRing};
use std::sync::Mutex;
use zktfm::gkr::{Constraint, CostSheet, Graph, Kind, Witness, evaluate};

use zktfm::model::Params;
use zktfm::pcs::Pcs;
use zktfm::poly::{EF, F, Tensor, embed, unembed};
use zktfm::tabpfn::offline::TrustedTraining;
use zktfm::tabpfn::{ComW, Commitments, QueryDims, TabpfnError, Trusted, prove_views};

/// Whether the proofs of the tests are masked (M11): `ZKTFM_ZK=1`. A masked verifier
/// refuses a forged proof at the end, where its relations are batched, and cannot
/// name the relation the forgery breaks: under masks the tests ask for a refusal.
pub fn masked() -> bool {
    assert!(
        zktfm::pcs::trivial::masks_on() || std::env::var("ZKTFM_ZK").map_or(true, |v| v != "1"),
        "ZKTFM_ZK=1 needs the tests built with --features test-hooks"
    );
    zktfm::pcs::trivial::masks_on()
}

/// Whether the tests of an export run under hidden weights (M10a): `ZKTFM_HIDDEN=1`.
pub fn hidden() -> bool {
    std::env::var("ZKTFM_HIDDEN").is_ok_and(|v| v == "1")
}

/// The statement the tests of an export prove: the export's, or under
/// `ZKTFM_HIDDEN=1` the export's under hidden weights at the widths of its checkpoint,
/// at least `$ZKTFM_WIDTH_FLOOR` (M10a), so that the soundness tests of M5 to M9 run on
/// the hidden layout of `com_W`, its digest and its bounds; a floor of 21 or more
/// restores the range check of the embedding's addition.
pub fn statement(params: Params) -> Params {
    if !hidden() {
        return params;
    }
    let floor = std::env::var("ZKTFM_WIDTH_FLOOR")
        .ok()
        .map(|v| v.parse().expect("ZKTFM_WIDTH_FLOOR is a number of bits"))
        .unwrap_or(0);
    zktfm::tabpfn::hidden::declare(&params, floor)
}

/// The parameter file a verifier holds: under hidden weights, without its weights.
pub fn verifier(params: &Params) -> Params {
    if params.hidden.is_some() {
        zktfm::tabpfn::hidden::without_weights(params)
    } else {
        params.clone()
    }
}

/// `com_W` as a verifier trusts it: from its maker for public weights; under hidden
/// weights, from its digest, its views proof and its setup proof, accepted by a
/// verifier without the weights, once per digest.
pub fn com_w<P: Pcs<F, EF>>(pcs: &P, params: &Params, com_w: &Commitments<P>) -> ComW<P::Commitment>
where
    P::Commitment: PartialEq,
{
    if params.hidden.is_none() {
        return ComW::of(com_w);
    }
    static ACCEPTED: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());
    let digest = com_w.digest();
    if !ACCEPTED.lock().unwrap().contains(&digest) {
        let views = prove_views(pcs, params, com_w).unwrap();
        let widths = zktfm::tabpfn::hidden::prove_widths(pcs, params, com_w).unwrap();
        ComW::verified_hidden(
            pcs,
            &verifier(params),
            com_w.commitments(),
            digest,
            &views,
            &widths,
        )
        .unwrap();
        ACCEPTED.lock().unwrap().push(digest);
    }
    ComW::assume_consistent(com_w.commitments(), digest)
}

/// What a verifier of queries trusts of the setup, `com_W` by `com_w`.
pub fn trusted<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    w: &Commitments<P>,
    com_kv: &Commitments<P>,
) -> Result<Trusted<P::Commitment>, TabpfnError>
where
    P::Commitment: PartialEq,
{
    let t = Trusted::of(w, com_kv)?;
    Ok(Trusted {
        com_w: com_w(pcs, params, w),
        ..t
    })
}

/// What a verifier of phase A trusts of the setup, `com_W` by `com_w`.
pub fn training<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    w: &Commitments<P>,
    com_x: &Commitments<P>,
    dims: QueryDims,
) -> TrustedTraining<P::Commitment>
where
    P::Commitment: PartialEq,
{
    TrustedTraining {
        com_w: com_w(pcs, params, w),
        ..TrustedTraining::of(w, com_x, dims)
    }
}

/// What a forging prover commits to for given advice: the limbs it is not given and
/// the multiplicities derived from that advice, as `complete` derives them, where they
/// exist. A value
/// outside its range gets limbs which recompose to it, the top one taking what the
/// others leave, and a value off the padding gets it all in its first limb; a tuple
/// outside its table is left out of the multiplicities. Every relation but the one
/// the advice breaks then holds.
pub fn forge(graph: &Graph, given: &Witness) -> Witness {
    let mut probe = given.clone();
    for n in &graph.nodes {
        if matches!(n.kind, Kind::Limb { .. } | Kind::Multiplicity { .. })
            && !given.values.contains_key(&n.name)
        {
            probe.insert(&n.name, Tensor::zeros(n.layout.clone()));
        }
    }
    let values = evaluate(graph, &probe.values, false, &mut CostSheet::default()).unwrap();
    let mut out = given.clone();
    for n in &graph.nodes {
        let Kind::Limb { of, check, k } = &n.kind else {
            continue;
        };
        if given.values.contains_key(&n.name) {
            continue;
        }
        let value = &values[*of];
        let mask = value.layout().mask_table::<F>();
        let w = graph.limb_bits;
        let bias = if check.is_signed() {
            1i64 << (check.bits() - 1)
        } else {
            0
        };
        let top = check.limbs() - 1;
        let evals: Vec<F> = value
            .evals()
            .iter()
            .zip(&mask)
            .map(|(&v, m)| {
                if m.is_zero() {
                    return if *k == 0 { v } else { F::ZERO };
                }
                let low = |j: usize| -> F {
                    match unembed(v) {
                        Ok(z) => {
                            embed::<F>(((z + bias) >> (w * j as u32)) & ((1 << check.width(j)) - 1))
                        }
                        Err(_) => F::ZERO,
                    }
                };
                if *k < top {
                    low(*k)
                } else {
                    let rest: F = (0..top)
                        .map(|j| low(j) * F::from_u64(1 << (w * j as u32)))
                        .sum();
                    (v + embed::<F>(bias) - rest) * F::from_u64(1 << (w * top as u32)).inverse()
                }
            })
            .collect();
        out.insert(&n.name, Tensor::new(n.layout.clone(), evals).unwrap());
    }
    let limbs = evaluate(
        graph,
        &{
            let mut p = out.clone();
            for n in &graph.nodes {
                if matches!(n.kind, Kind::Multiplicity { .. }) {
                    p.insert(&n.name, Tensor::zeros(n.layout.clone()));
                }
            }
            p.values
        },
        false,
        &mut CostSheet::default(),
    )
    .unwrap();
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let table = graph.table(inst.table().name()).unwrap();
        let mut counts = vec![0u64; inst.table().padded_size()];
        for &m in graph.logup.members(i) {
            let site = &graph.sites[m];
            let mask = site.shape.layout().mask_table::<F>();
            for x in (0..mask.len()).filter(|&x| !mask[x].is_zero()) {
                let tuple: Vec<F> = site
                    .columns
                    .iter()
                    .zip(site.shape.columns())
                    .map(|(&c, (_, scale))| limbs[c].evals()[x] * *scale)
                    .collect();
                if let Some(j) = table.row_of(&tuple) {
                    counts[j] += 1;
                }
            }
        }
        let name = inst.multiplicity_name();
        let layout = graph.node(&name).unwrap().layout.clone();
        out.insert(
            &name,
            Tensor::new(layout, counts.into_iter().map(F::from_u64).collect()).unwrap(),
        );
    }
    out
}

/// The first real entry of a committed tensor.
pub fn first_real(graph: &Graph, name: &str) -> usize {
    let mask = graph.node(name).unwrap().layout.mask_table::<F>();
    (0..mask.len()).find(|&x| !mask[x].is_zero()).unwrap()
}

/// Whether every zero-check and vanishing product of a graph holds at every position
/// of a complete witness, checked directly rather than by the sumchecks: with
/// `complete`, which fails on a value outside its range or a tuple outside its table,
/// it checks every relation of the graph, in a time a debug build affords.
pub fn holds(graph: &Graph, witness: &Witness) -> Result<(), String> {
    let values = evaluate(graph, &witness.values, false, &mut CostSheet::default())
        .map_err(|e| e.to_string())?;
    for c in &graph.constraints {
        match c {
            Constraint::ZeroCheck {
                name,
                layout,
                terms,
                ..
            } => {
                for x in 0..layout.len() {
                    let v: F = terms.iter().map(|&(t, k)| values[t].evals()[x] * k).sum();
                    if !v.is_zero() {
                        return Err(format!("zero-check {name} at {x}"));
                    }
                }
            }
            Constraint::ProductZero {
                name, leaves, axis, ..
            } => {
                let l = &graph.nodes[*leaves].layout;
                let vars = l.vars(l.index_of(axis).unwrap());
                let (low, width) = (l.num_variables() - vars.end, vars.len());
                let mut products = vec![F::ONE; l.len() >> width];
                for (x, &v) in values[*leaves].evals().iter().enumerate() {
                    let key = ((x >> (low + width)) << low) | (x & ((1 << low) - 1));
                    products[key] *= v;
                }
                if let Some(k) = products.iter().position(|p| !p.is_zero()) {
                    return Err(format!("product {name} at {k}"));
                }
            }
        }
    }
    Ok(())
}
