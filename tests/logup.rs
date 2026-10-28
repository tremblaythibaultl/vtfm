//! LogUp-GKR on the lookups of the model: the limbs of a rescale remainder with
//! their recomposition, the 7-bit remainder of the v2 exponential, the three
//! groupings of the sites of a proof, and the tables of the v2 export. Every claim
//! the reduction returns is checked by an evaluation of the tensor it names. The
//! lookups of 2^26 values are `#[ignore]` and run with
//! `cargo test --release --test logup -- --ignored`.

use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use zktfm::logup::{
    self, Grouping, InstanceClaims, LogupError, LogupShape, LookupShape, Narrow, RangeCheck, Table,
};
use zktfm::model::Params;
use zktfm::model::export::export_dir_v2;
use zktfm::poly::{EF, F, Layout, Tensor, embed};
use zktfm::sumcheck::zerocheck::{self, ZeroCheckShape};
use zktfm::sumcheck::{Transcript, new_transcript};

/// One site per limb, `site.limb<k>`, looking up the named limb tensors of a
/// common layout; one limb is the value itself.
fn limb_lookups(
    check: &RangeCheck,
    site: &str,
    layout: &Layout,
    limbs: &[&str],
) -> Vec<LookupShape<F>> {
    assert_eq!(limbs.len(), check.limbs());
    let site = |k: usize| match check.limbs() {
        1 => site.to_string(),
        _ => format!("{site}.limb{k}"),
    };
    (0..limbs.len())
        .map(|k| {
            LookupShape::new(
                &site(k),
                &check.table_name(k),
                layout,
                &[(limbs[k], check.scale(k))],
            )
        })
        .collect()
}

fn tensor(layout: &Layout, values: &[i64]) -> Tensor<F> {
    let f: Vec<F> = values.iter().map(|&z| embed(z)).collect();
    Tensor::from_values(layout.clone(), &f).unwrap()
}

/// The shape of a proof, its length and its claims.
type Checked = (LogupShape<F>, usize, Vec<InstanceClaims<EF>>);

/// Group, count, prove and verify; check that the two transcripts end in the same
/// state and every claim against the tensor it names, naively or by `eval`.
fn prove_and_check(
    tables: &[&Table<F>],
    lookups: &[LookupShape<F>],
    columns: &[Vec<&Tensor<F>>],
    grouping: Grouping,
    naive: bool,
) -> Result<Checked, LogupError> {
    let shapes: Vec<_> = tables.iter().map(|t| t.shape()).collect();
    let shape = LogupShape::new(&shapes, lookups, grouping)?;
    let mult = logup::multiplicities(&shape, tables, columns)?;
    let mut tp = new_transcript(b"logup-test");
    let (proof, claims) = logup::prove::<F, EF, _>(&shape, tables, columns, &mult, &mut tp)?;
    let mut tv = new_transcript(b"logup-test");
    let verified = logup::verify(&shape, &proof, &mut tv)?;
    assert_eq!(verified, claims);
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );
    let eval = |t: &Tensor<F>, p: &[EF]| if naive { t.eval_naive(p) } else { t.eval(p) };
    for (i, (inst, c)) in shape.instances().iter().zip(&claims).enumerate() {
        for (&j, site) in shape.members(i).iter().zip(&c.lookups) {
            for (t, claim) in columns[j].iter().zip(site) {
                assert_eq!(claim.value, eval(t, &claim.point), "{}", claim.tensor);
            }
        }
        let rows = Layout::new(&[("row", inst.table().padded_size())]).unwrap();
        let m = Tensor::new(rows, mult[i].clone()).unwrap();
        assert_eq!(c.multiplicity.value, eval(&m, &c.multiplicity.point));
        let table = tables
            .iter()
            .find(|t| t.shape().name() == inst.table().name())
            .unwrap();
        for (k, claim) in c.table.iter().enumerate() {
            assert_eq!(claim.value, eval(&table.column_tensor(k), &claim.point));
        }
    }
    Ok((shape, proof.len(), claims))
}

/// A forging prover: the multiplicities of the honest columns, its best choice since
/// no multiplicity fits a tuple outside the table, with the proof built on the forged
/// columns. The verifier's answer.
fn forge(
    tables: &[&Table<F>],
    lookups: &[LookupShape<F>],
    honest: &[Vec<&Tensor<F>>],
    forged: &[Vec<&Tensor<F>>],
) -> Result<(), LogupError> {
    let shapes: Vec<_> = tables.iter().map(|t| t.shape()).collect();
    let shape = LogupShape::new(&shapes, lookups, Grouping::PerTable)?;
    let mult = logup::multiplicities(&shape, tables, honest)?;
    assert!(matches!(
        logup::multiplicities(&shape, tables, forged),
        Err(LogupError::Outside(_))
    ));
    let mut tp = new_transcript(b"forge");
    let (proof, _) = logup::prove::<F, EF, _>(&shape, tables, forged, &mult, &mut tp)?;
    logup::verify(&shape, &proof, &mut new_transcript(b"forge")).map(|_| ())
}

/// The remainder of a rescale by 2^21 on a (5, 6) output, split in a limb of 20
/// bits and one of 1 bit, each looked up in the range table of its width, and the
/// recomposition `r = l0 + 2^20 l1` proven by the zero-check on the same
/// transcript; a remainder of 2^21 has no limbs, and a top limb of 2 and the top limb
/// `(2^20 − 1) · 2^(−19) mod p`, which a scaled lookup would accept with
/// `r = 3 · 2^20 − 3`, are rejected by the verifier.
#[test]
fn remainder_in_limbs() {
    let mut rng = SmallRng::seed_from_u64(31);
    let layout = Layout::new(&[("token", 5), ("out", 6)]).unwrap();
    let check = RangeCheck::of(21);
    assert_eq!(check.limbs(), 2);
    let r: Vec<i64> = (0..30).map(|_| rng.random_range(0..1 << 21)).collect();
    let limbs = check.split(&r).unwrap();
    let r_t = tensor(&layout, &r);
    let l0 = tensor(&layout, &limbs[0]);
    let l1 = tensor(&layout, &limbs[1]);
    let tables = [Table::range(20), Table::range(1)];
    let tables: Vec<&Table<F>> = tables.iter().collect();
    let lookups = limb_lookups(&check, "rescale", &layout, &["l0", "l1"]);
    assert_eq!(lookups[1].table(), "range1");
    let columns = vec![vec![&l0], vec![&l1]];
    let (shape, _, _) =
        prove_and_check(&tables, &lookups, &columns, Grouping::PerTable, true).unwrap();
    assert_eq!(shape.instances().len(), 2);

    let terms = check.recomposition::<F>("r", &["l0", "l1"], "mask");
    let terms: Vec<(&str, F)> = terms.iter().map(|(n, c)| (n.as_str(), *c)).collect();
    let zc = ZeroCheckShape::new(&layout, &terms).unwrap();
    let mut tp = new_transcript(b"recompose");
    let (proof, claims) = zerocheck::prove::<F, EF, _>(&zc, &[&r_t, &l0, &l1], &mut tp).unwrap();
    let mut tv = new_transcript(b"recompose");
    assert_eq!(zerocheck::verify(&zc, &proof, &mut tv).unwrap(), claims);
    for (c, t) in claims.iter().zip([&r_t, &l0, &l1]) {
        assert_eq!(c.value, t.eval_naive(&c.point));
    }

    assert!(check.split(&[1 << 21]).is_err());
    let mut bad = limbs[1].clone();
    bad[7] = 2;
    let bad = tensor(&layout, &bad);
    let honest = vec![vec![&l0], vec![&l1]];
    assert!(matches!(
        forge(&tables, &lookups, &honest, &[vec![&l0], vec![&bad]]),
        Err(LogupError::Rejected(_))
    ));
    let mut scaled = l1.clone();
    scaled.evals_mut()[0] = F::from_u64((1 << 20) - 1) * F::from_u64(1 << 19).inverse();
    assert!(matches!(
        forge(&tables, &lookups, &honest, &[vec![&l0], vec![&scaled]]),
        Err(LogupError::Rejected(_))
    ));
}

/// A signed value of 13 bits looked up directly in `[−2^12, 2^12)`, and one of 30
/// bits in limbs of `v + 2^29`, whose recomposition carries the public mask; the
/// claim on the mask is the verifier's closed form.
#[test]
fn signed_values() {
    let mut rng = SmallRng::seed_from_u64(36);
    let layout = Layout::new(&[("token", 7), ("out", 3)]).unwrap();
    let q: Vec<i64> = (0..21).map(|_| rng.random_range(-4096..4096)).collect();
    let q_t = tensor(&layout, &q);
    let narrow = RangeCheck::of(13).signed();
    let srange = Table::signed_range(13);
    let lookups = limb_lookups(&narrow, "q", &layout, &["q"]);
    assert_eq!(lookups[0].table(), "srange13");
    prove_and_check(
        &[&srange],
        &lookups,
        &[vec![&q_t]],
        Grouping::PerTable,
        true,
    )
    .unwrap();
    let mut over = q_t.clone();
    over.evals_mut()[0] = embed(4096);
    assert!(matches!(
        forge(&[&srange], &lookups, &[vec![&q_t]], &[vec![&over]]),
        Err(LogupError::Rejected(_))
    ));

    let wide = RangeCheck::of(30).signed();
    let v: Vec<i64> = (0..21)
        .map(|_| rng.random_range(-(1 << 29)..1 << 29))
        .collect();
    let limbs = wide.split(&v).unwrap();
    let v_t = tensor(&layout, &v);
    let l0 = tensor(&layout, &limbs[0]);
    let l1 = tensor(&layout, &limbs[1]);
    let mask = Tensor::new(layout.clone(), layout.mask_table::<F>()).unwrap();
    let tables = [Table::range(20), Table::range(10)];
    let tables: Vec<&Table<F>> = tables.iter().collect();
    let lookups = limb_lookups(&wide, "acc", &layout, &["l0", "l1"]);
    prove_and_check(
        &tables,
        &lookups,
        &[vec![&l0], vec![&l1]],
        Grouping::PerTable,
        true,
    )
    .unwrap();
    let terms = wide.recomposition::<F>("v", &["l0", "l1"], "mask");
    let terms: Vec<(&str, F)> = terms.iter().map(|(n, c)| (n.as_str(), *c)).collect();
    let zc = ZeroCheckShape::new(&layout, &terms).unwrap();
    let mut tp = new_transcript(b"signed");
    let (proof, claims) =
        zerocheck::prove::<F, EF, _>(&zc, &[&v_t, &mask, &l0, &l1], &mut tp).unwrap();
    assert_eq!(
        zerocheck::verify(&zc, &proof, &mut new_transcript(b"signed")).unwrap(),
        claims
    );
    assert_eq!(claims[1].tensor, "mask");
    assert_eq!(claims[1].value, layout.mask_eval(&claims[1].point));
    for (c, t) in claims.iter().zip([&v_t, &mask, &l0, &l1]) {
        assert_eq!(c.value, t.eval_naive(&c.point));
    }
}

/// The 7-bit remainder of the v2 exponential, one lookup of `ρ · 2^13` into the
/// range table of 2^20 on the 6 × 10 pairs of an attention map, and its
/// rejections: ρ = 128 is outside, and ρ = 2^(−13) mod p, which the scaled lookup
/// accepts since `ρ · 2^13 = 1`, is rejected by the table of 7 bits. Both are
/// proven by a forging prover and rejected by the verifier.
#[test]
fn exponential_remainder() {
    let mut rng = SmallRng::seed_from_u64(32);
    let layout = Layout::new(&[("query", 6), ("key", 10)]).unwrap();
    let scaled = RangeCheck::new(7, 20, Narrow::Scaled);
    assert_eq!(scaled.scale::<F>(0), F::from_u64(1 << 13));
    let rho: Vec<i64> = (0..60).map(|_| rng.random_range(0..128)).collect();
    let rho_t = tensor(&layout, &rho);
    let range20 = Table::range(20);
    let lookups = limb_lookups(&scaled, "item.softmax.rho", &layout, &["rho"]);
    let (_, len, claims) = prove_and_check(
        &[&range20],
        &lookups,
        &[vec![&rho_t]],
        Grouping::PerTable,
        true,
    )
    .unwrap();
    assert_eq!(claims[0].lookups[0][0].tensor, "rho");
    assert!(len > 0);

    let mut over = rho.clone();
    over[11] = 128;
    let over = tensor(&layout, &over);
    assert!(matches!(
        prove_and_check(
            &[&range20],
            &lookups,
            &[vec![&over]],
            Grouping::PerTable,
            true
        ),
        Err(LogupError::Outside(_))
    ));
    assert!(matches!(
        forge(&[&range20], &lookups, &[vec![&rho_t]], &[vec![&over]]),
        Err(LogupError::Rejected(_))
    ));

    let mut inverse = rho_t.clone();
    inverse.evals_mut()[5] = F::from_u64(1 << 13).inverse();
    assert!(
        prove_and_check(
            &[&range20],
            &lookups,
            &[vec![&inverse]],
            Grouping::PerTable,
            true
        )
        .is_ok()
    );
    let own = RangeCheck::of(7);
    let range7 = Table::range(7);
    let lookups = limb_lookups(&own, "item.softmax.rho", &layout, &["rho"]);
    assert!(
        prove_and_check(
            &[&range7],
            &lookups,
            &[vec![&rho_t]],
            Grouping::PerTable,
            true
        )
        .is_ok()
    );
    assert!(matches!(
        forge(&[&range7], &lookups, &[vec![&rho_t]], &[vec![&inverse]]),
        Err(LogupError::Rejected(_))
    ));
}

/// Nine sites on three tables in three chunks, proven under the three groupings:
/// one instance per table pays each table once, one per site pays the range table
/// six times.
#[test]
fn groupings() {
    let mut rng = SmallRng::seed_from_u64(33);
    let range = Table::range(12);
    let small = Table::interval("ln.remainder", 192);
    let values: Vec<i64> = (0..40)
        .map(|_| rng.random_range(-1 << 15..1 << 15))
        .collect();
    let pair = Table::new("gelu", 40, -20, &[("y", &values)]).unwrap();
    let tables = [&range, &small, &pair];
    let mut lookups = Vec::new();
    let mut data = Vec::new();
    for (i, n) in [37usize, 100, 5, 64, 77, 3].into_iter().enumerate() {
        let layout = Layout::new(&[("x", n)]).unwrap();
        let v: Vec<i64> = (0..n).map(|_| rng.random_range(0..1 << 12)).collect();
        let name = format!("q{i}");
        lookups
            .push(LookupShape::new(&name, "range12", &layout, &[(&name, F::ONE)]).in_chunk(i / 2));
        data.push(vec![tensor(&layout, &v)]);
    }
    for (i, n) in [(0usize, 24usize), (2, 7)] {
        let layout = Layout::new(&[("token", n)]).unwrap();
        let v: Vec<i64> = (0..n).map(|_| rng.random_range(0..192)).collect();
        let name = format!("r{i}");
        lookups
            .push(LookupShape::new(&name, "ln.remainder", &layout, &[(&name, F::ONE)]).in_chunk(i));
        data.push(vec![tensor(&layout, &v)]);
    }
    let layout = Layout::new(&[("token", 3), ("lane", 11)]).unwrap();
    let idx: Vec<usize> = (0..33).map(|_| rng.random_range(0..40)).collect();
    let x: Vec<i64> = idx.iter().map(|&j| j as i64 - 20).collect();
    let y: Vec<i64> = idx.iter().map(|&j| values[j]).collect();
    lookups.push(
        LookupShape::new("mlp.gelu", "gelu", &layout, &[("x", F::ONE), ("y", F::ONE)]).in_chunk(1),
    );
    data.push(vec![tensor(&layout, &x), tensor(&layout, &y)]);
    let columns: Vec<Vec<&Tensor<F>>> = data.iter().map(|d| d.iter().collect()).collect();

    let mut rows = Vec::new();
    for (grouping, instances) in [
        (Grouping::PerTable, 3),
        (Grouping::PerChunk, 3 + 2 + 1),
        (Grouping::PerSite, 6 + 2 + 1),
    ] {
        let (shape, _, _) = prove_and_check(&tables, &lookups, &columns, grouping, true).unwrap();
        assert_eq!(shape.instances().len(), instances, "{grouping:?}");
        assert_eq!(
            shape.num_lookups(),
            37 + 100 + 5 + 64 + 77 + 3 + 24 + 7 + 33
        );
        rows.push(shape.num_table_rows());
    }
    assert_eq!(
        rows,
        [
            4096 + 256 + 64,
            3 * 4096 + 2 * 256 + 64,
            6 * 4096 + 2 * 256 + 64
        ]
    );
    // A site naming a table which is not given.
    let orphan = LookupShape::new(
        "o",
        "exp",
        &Layout::new(&[("x", 2)]).unwrap(),
        &[("o", F::ONE)],
    );
    let shapes = [range.shape()];
    assert!(LogupShape::new(&shapes, &[orphan], Grouping::PerTable).is_err());
}

/// The tables of the v2 export, the attention exponential of 2^16 + 1 entries
/// indexed by the high bits of `max − score`, the head exponential and GELU of
/// 2^20 entries at offset −2^19, with lookups drawn from their domains, the
/// trailing 0 of the exponential included; and the powers of two of the LayerNorm
/// (plan, Section 5): `2^a`, `2^c` and `2^((s_max − s)/2)` with `a = max(−s, 0)`,
/// `c = max(s, 0)` and `s_max = 12`, for the even exponents `s` of `[−16, 12]`. The
/// table is indexed by `s / 2`, i.e. `s` is looked up with the public scale `1/2`,
/// which also proves `s` even: an odd `s` is `s · 2^(−1) mod p`, far outside the
/// index range `[−8, 6]`.
#[test]
fn exported_tables() {
    let dir = export_dir_v2();
    if !dir.join("params.safetensors").exists() {
        assert!(
            std::env::var_os("ZKTFM_EXPORT_DIR_V2").is_none(),
            "ZKTFM_EXPORT_DIR_V2 is set but holds no params.safetensors"
        );
        eprintln!("no v2 export at {}, skipping", dir.display());
        return;
    }
    let params = Params::load(&dir.join("params.safetensors")).unwrap();
    let mut rng = SmallRng::seed_from_u64(34);
    let exp_body = &params.exp_body;
    let exp = Table::new("exp_body", exp_body.len(), 0, &[("e", exp_body)]).unwrap();
    let exp_head = Table::new(
        "exp_head",
        params.exp_head.len(),
        0,
        &[("e", &params.exp_head)],
    )
    .unwrap();
    let bound = params.tables.gelu.bound.unwrap();
    let gelu = Table::new("gelu", params.gelu.len(), -bound, &[("y", &params.gelu)]).unwrap();
    assert_eq!(exp.shape().num_variables(), 17);
    assert_eq!(gelu.shape().num_variables(), 20);
    let exponents: Vec<i64> = (-8..=6).map(|k| 2 * k).collect();
    let pow_a: Vec<i64> = exponents.iter().map(|&s| 1 << (-s).max(0)).collect();
    let pow_c: Vec<i64> = exponents.iter().map(|&s| 1 << s.max(0)).collect();
    let pow_h: Vec<i64> = exponents.iter().map(|&s| 1 << ((12 - s) / 2)).collect();
    let powers = Table::new(
        "ln.powers",
        15,
        -8,
        &[("pow_a", &pow_a), ("pow_c", &pow_c), ("pow_h", &pow_h)],
    )
    .unwrap();
    let half = F::TWO.inverse();

    let layout = Layout::new(&[("query", 12), ("key", 100)]).unwrap();
    let mut h: Vec<i64> = (0..1200).map(|_| rng.random_range(0..=1 << 16)).collect();
    h[..50].fill(1 << 16);
    let e: Vec<i64> = h.iter().map(|&h| exp_body[h as usize]).collect();
    let hh: Vec<i64> = (0..1200).map(|_| rng.random_range(0..1 << 16)).collect();
    let he: Vec<i64> = hh.iter().map(|&h| params.exp_head[h as usize]).collect();
    let g_layout = Layout::new(&[("token", 30), ("lane", 70)]).unwrap();
    let x: Vec<i64> = (0..2100).map(|_| rng.random_range(-bound..bound)).collect();
    let y: Vec<i64> = x
        .iter()
        .map(|&x| params.gelu[(x + bound) as usize])
        .collect();
    let p_layout = Layout::new(&[("token", 9)]).unwrap();
    let mut s: Vec<i64> = (0..9).map(|_| 2 * rng.random_range(-8..=6)).collect();
    s[0] = -16;
    s[1] = 12;
    let row = |col: &[i64]| -> Vec<i64> { s.iter().map(|&s| col[(s / 2 + 8) as usize]).collect() };
    let data = [
        vec![tensor(&layout, &h), tensor(&layout, &e)],
        vec![tensor(&layout, &hh), tensor(&layout, &he)],
        vec![tensor(&g_layout, &x), tensor(&g_layout, &y)],
        vec![
            tensor(&p_layout, &s),
            tensor(&p_layout, &row(&pow_a)),
            tensor(&p_layout, &row(&pow_c)),
            tensor(&p_layout, &row(&pow_h)),
        ],
    ];
    let lookups = [
        LookupShape::new(
            "item.softmax",
            "exp_body",
            &layout,
            &[("h", F::ONE), ("e", F::ONE)],
        ),
        LookupShape::new(
            "output.softmax",
            "exp_head",
            &layout,
            &[("hh", F::ONE), ("he", F::ONE)],
        ),
        LookupShape::new(
            "mlp.gelu",
            "gelu",
            &g_layout,
            &[("x", F::ONE), ("y", F::ONE)],
        ),
        LookupShape::new(
            "ln.exponent",
            "ln.powers",
            &p_layout,
            &[("s", half), ("a", F::ONE), ("c", F::ONE), ("h", F::ONE)],
        ),
    ];
    let columns: Vec<Vec<&Tensor<F>>> = data.iter().map(|d| d.iter().collect()).collect();
    let tables = [&exp, &exp_head, &gelu, &powers];
    let (shape, _, claims) =
        prove_and_check(&tables, &lookups, &columns, Grouping::PerTable, false).unwrap();
    assert_eq!(shape.instances().len(), 4);
    assert_eq!(claims[3].table.len(), 3);
    assert_eq!(claims[3].table[2].tensor, "ln.powers/pow_h");

    // An exponential index past the trailing 0, i.e. a difference beyond the table,
    // and an odd exponent with the powers of the even one below it.
    let mut past = h.clone();
    past[0] = (1 << 16) + 1;
    let past = tensor(&layout, &past);
    let mut forged = columns.clone();
    forged[0][0] = &past;
    assert!(matches!(
        forge(&tables, &lookups, &columns, &forged),
        Err(LogupError::Rejected(_))
    ));
    let mut odd = data[3][0].clone();
    odd.evals_mut()[2] += F::ONE;
    let mut forged = columns.clone();
    forged[3][0] = &odd;
    assert!(matches!(
        forge(&tables, &lookups, &columns, &forged),
        Err(LogupError::Rejected(_))
    ));
}

/// Time one lookup of 2^26 values, for the acceptance of M3.
fn big(label: &str, table: &Table<F>, columns: &[Tensor<F>], scales: &[F]) {
    let layout = columns[0].layout().clone();
    let names: Vec<String> = (0..columns.len()).map(|i| format!("{label}{i}")).collect();
    let cols: Vec<(&str, F)> = names
        .iter()
        .map(|n| n.as_str())
        .zip(scales.iter().copied())
        .collect();
    let lookups = [LookupShape::new(
        label,
        table.shape().name(),
        &layout,
        &cols,
    )];
    let start = Instant::now();
    let refs: Vec<&Tensor<F>> = columns.iter().collect();
    let (shape, len, _) =
        prove_and_check(&[table], &lookups, &[refs], Grouping::PerTable, false).unwrap();
    eprintln!(
        "{label}: 2^{} lookups into {} rows, proof of {len} elements, {:.1} s with the checks",
        shape.num_lookups().trailing_zeros(),
        table.shape().size(),
        start.elapsed().as_secs_f64()
    );
}

/// A lookup of 2^26 values into the range table of 2^20, of 2^26 pairs into a
/// pair table of 2^20 entries and of 2^26 values into the table [0, 192).
#[test]
#[ignore]
fn lookups_of_2_26() {
    let mut rng = SmallRng::seed_from_u64(35);
    let n = 1usize << 26;
    let layout = Layout::new(&[("x", n)]).unwrap();
    let random = |rng: &mut SmallRng, bound: u64| -> Tensor<F> {
        let v: Vec<F> = (0..n)
            .map(|_| F::from_u64(rng.random_range(0..bound)))
            .collect();
        Tensor::new(layout.clone(), v).unwrap()
    };
    big(
        "range",
        &Table::range(20),
        &[random(&mut rng, 1 << 20)],
        &[F::ONE],
    );

    let values: Vec<i64> = (0..1 << 20).map(|_| rng.random_range(0..1 << 16)).collect();
    let pair = Table::new("pair", 1 << 20, 0, &[("out", &values)]).unwrap();
    let index = random(&mut rng, 1 << 20);
    let out: Vec<F> = index
        .evals()
        .iter()
        .map(|i| F::from_u64(values[i.as_canonical_u64() as usize] as u64))
        .collect();
    let out = Tensor::new(layout.clone(), out).unwrap();
    big("pair", &pair, &[index, out], &[F::ONE, F::ONE]);

    big(
        "small",
        &Table::interval("small", 192),
        &[random(&mut rng, 192)],
        &[F::ONE],
    );
}
