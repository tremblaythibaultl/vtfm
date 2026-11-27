//! What the soundness tests of the graph prover share: a forging prover, which
//! derives the limbs and multiplicities of changed advice so that only the relations
//! the change breaks fail.

#![allow(dead_code)]

use p3_field::{Field, PrimeCharacteristicRing};
use zktfm::gkr::{Constraint, CostSheet, Graph, Kind, Witness, evaluate};
use zktfm::model::{IntTensor, NullSink, Ops, Params};
use zktfm::poly::{Evals, F, Tensor, embed, unembed};
use zktfm::tabpfn::setup::{S_MAX, S_MIN, VARIANCE_BITS};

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
            .to_vec()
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
                    .map(|(&c, (_, scale))| limbs[c].at(x) * *scale)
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
                    let v: F = terms.iter().map(|&(t, k)| values[t].at(x) * k).sum();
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
                for (x, &v) in values[*leaves].to_vec().iter().enumerate() {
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

/// The sites without a proven clamp hold the worst case of their operands, by a route
/// other than `model::widths`: the ends of every range are computed here from the
/// clamps of the linear layers and from the column embeddings themselves.
///
/// - *Sums.* The embedding's sum and each residual sum, from the two ends of each of
///   its terms, are within the width of their site. The stream of block 0 is the
///   embedding's, or the stream of `entering` bits which enters in its place.
/// - *Scores.* `D` products of a query and a key are within the width of their site,
///   and the difference of the largest and the least is below `2^(width − 1)`, which
///   sizes the wide table of a softmax and its range check.
/// - *LayerNorm.* The variance of the widest input of each LayerNorm is below
///   `2^VARIANCE_BITS`, its even exponent within `[S_MIN, S_MAX]`, and its outputs,
///   below `√E · 2^f + 1`, are within the width of their site. The model is then run
///   on the extreme tokens of the widest sum: it clamps no output, and none exceeds
///   the bound.
///
/// Returns the widths of the sums, the scores and the LayerNorm outputs, least and
/// widest.
pub fn worst_case_holds(what: &str, params: &Params, entering: Option<u32>) -> String {
    let clamp = |k: &str| params.clamp_bits[k];
    let lo = |bits: u32| -(1i128 << (bits - 1));
    let hi = |bits: u32| (1i128 << (bits - 1)) - 1;
    let within = |key: &str, min: i128, max: i128| {
        let b = clamp(key);
        assert!(
            lo(b) <= min && max <= hi(b),
            "{what} {key}: [{min}, {max}] is not within {b} bits"
        );
    };
    let (a, ln) = (&params.arch, &params.layernorm);
    let (f, k) = (params.formats.stream_frac_bits, ln.mantissa_bits as i32);
    let bound =
        ((a.E as f64).sqrt() * f64::from(1u32 << f) * (1.0 + 2f64.powi(1 - k))).floor() as i128 + 1;
    let columns = &params.column_embeddings.data;
    let (c_min, c_max) = (
        i128::from(*columns.iter().min().unwrap()),
        i128::from(*columns.iter().max().unwrap()),
    );
    let (ef, et) = (clamp("embed.features:linear"), clamp("embed.target:linear"));
    within("embed.column:add", lo(ef) + c_min, hi(ef) + c_max);
    let mut stream = ((lo(ef) + c_min).min(lo(et)), (hi(ef) + c_max).max(hi(et)));
    if let Some(b) = entering {
        stream = (stream.0.min(lo(b)), stream.1.max(hi(b)));
    }
    let mut widest: (i128, String) = (0, String::new());
    for i in 0..a.L {
        let blk = format!("block{i}");
        let out_of = |norm: &str| {
            let b = clamp(&format!("{norm}:layernorm"));
            (lo(b), hi(b))
        };
        let x0 = if i == 0 {
            stream
        } else {
            out_of(&format!("block{}.norm3", i - 1))
        };
        for (sum, norm, x, out) in [
            ("feature.residual", "norm1", x0, "feature.out"),
            (
                "item.residual",
                "norm2",
                out_of(&format!("{blk}.norm1")),
                "item.out",
            ),
            (
                "mlp.residual",
                "norm3",
                out_of(&format!("{blk}.norm2")),
                "mlp.out",
            ),
        ] {
            let key = format!("{blk}.{sum}:add");
            let o = clamp(&format!("{blk}.{out}:linear"));
            let (min, max) = (x.0 + lo(o), x.1 + hi(o));
            within(&key, min, max);
            let m = max.max(-min);
            let variance = m * m + i128::from(ln.eps_int);
            assert!(
                variance < 1 << VARIANCE_BITS,
                "{what} {key}: a variance of up to {variance}"
            );
            let bits = 128 - variance.leading_zeros() as i32;
            let s = bits - k + ((bits - k) & 1);
            assert!((S_MIN..=S_MAX).contains(&s), "{what} {key}: exponent {s}");
            within(&format!("{blk}.{norm}:layernorm"), -bound, bound);
            if m > widest.0 {
                widest = (m, format!("{blk}.{norm}"));
            }
        }
        let d = a.D as i128;
        for (site, q, key) in [
            ("feature", "feature.q", "feature.k"),
            ("item.train", "item.q", "item.k"),
            ("item.test", "item.q", "item.k"),
        ] {
            let (bq, bk) = (
                clamp(&format!("{blk}.{q}:linear")),
                clamp(&format!("{blk}.{key}:linear")),
            );
            let most = d * lo(bq) * lo(bk);
            let least = d * (lo(bq) * hi(bk)).min(hi(bq) * lo(bk));
            let scores = format!("{blk}.{site}:scores");
            within(&scores, least, most);
            let w = clamp(&scores);
            assert!(
                most - least < 1 << (w - 1),
                "{what} {scores}: a difference of {} in {} bits",
                most - least,
                w - 1
            );
        }
    }
    // The model on the extreme tokens of the widest sum.
    let (m, site) = widest;
    let m = m as i64;
    let e = a.E;
    let token = |f: &dyn Fn(usize) -> i64| -> Vec<i64> { (0..e).map(f).collect() };
    let tokens = [
        token(&|_| 0),
        token(&|_| m),
        token(&|l| if l == 0 { m } else { 0 }),
        token(&|l| if l == 0 { -m } else { 0 }),
        token(&|l| if l == 0 { -m } else { m }),
        token(&|l| if l == 0 { m } else { -m }),
        token(&|l| if l % 2 == 0 { m } else { -m }),
        token(&|l| if l < e / 2 { m } else { -m }),
        token(&|l| match l {
            0 => m,
            1 => -m,
            _ => 0,
        }),
        token(&|l| if l == 0 { m } else { m - 1 }),
        token(&|l| (l as i64 * 2 * m) / (e as i64 - 1) - m),
    ];
    let x = IntTensor::new(vec![tokens.len(), e], tokens.concat());
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink).unwrap();
    ops.layernorm(&site, &x).unwrap();
    let stat = &ops.stats[&format!("{site}:layernorm")];
    assert_eq!(stat.clips, 0, "{what} {site}: the model clamps an output");
    assert!(
        i128::from(stat.max_abs) <= bound,
        "{what} {site}: an output of {}",
        stat.max_abs
    );
    assert!(stat.extra["variance_max"] < 1 << VARIANCE_BITS);
    let span = |op: &str| {
        let bits: Vec<u32> = params
            .clamp_bits
            .iter()
            .filter(|(key, _)| key.ends_with(op) && !key.starts_with("z_to_pred"))
            .map(|(_, &b)| b)
            .collect();
        format!(
            "{} to {}",
            bits.iter().min().unwrap(),
            bits.iter().max().unwrap()
        )
    };
    format!(
        "{what}: sums {} bits, scores {}, LayerNorm outputs {}; widest LayerNorm input 2^{:.2} at {site}, model output of up to {}, variance of up to 2^{:.2}",
        span(":add"),
        span(":scores"),
        span(":layernorm"),
        (m as f64).log2(),
        stat.max_abs,
        (stat.extra["variance_max"] as f64).log2()
    )
}
