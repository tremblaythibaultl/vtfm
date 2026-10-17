//! Range checks by lookup (plan, Sections 3.2 and 3.9): a value of `b` bits is
//! split in limbs of `limb_bits` bits, least significant first, each limb being
//! advice and looked up in a range table, and the recomposition
//! `v = Σ_k 2^(limb_bits · k) · limb_k` is a linear relation which the caller proves
//! with the zero-check of `sumcheck`. A value of at most `limb_bits` bits is its own
//! limb, needs no advice and no recomposition, and is looked up directly. A signed
//! value of `b` bits (`RangeCheck::signed`) is checked as `v + 2^(b − 1)` in
//! `[0, 2^b)`. With one limb it is looked up directly in the signed range table
//! `[−2^(b − 1), 2^(b − 1))`, a range table of index offset `−2^(b − 1)`. With
//! several, the limbs are those of `v + 2^(b − 1)` and the constant enters the
//! recomposition as a term on the public mask of the layout,
//! `v + 2^(b − 1) · mask − Σ_k 2^(limb_bits · k) · limb_k = 0`, the mask being 0 on
//! the padded positions, where `v` and the limbs are 0.
//!
//! A limb of `w < limb_bits` bits, the top limb of a wider value or a narrow value,
//! is looked up one of two ways. The default is one lookup into the table
//! `[0, 2^w)` of its own width, whose table-side cost is `2^w` per proof. The
//! alternative of the plan, one lookup of `v · 2^(limb_bits − w)` into the range
//! table, proves only that `v · 2^(limb_bits − w) mod p` lies in `[0, 2^limb_bits)`,
//! which `v = 2^(−(limb_bits − w)) mod p` satisfies. As such, the scaled lookup is
//! sound only when another relation shows `v` to be an integer of magnitude below
//! `p / 2^limb_bits`, e.g. the 7-bit remainder `ρ = d − 2⁷ h` of the v2
//! exponential (plan, Section 5), where `d` is a difference of scores of at most 40
//! bits and `h` is bounded by the exponential lookup or by the range check of
//! `σ (h − 2¹⁶)`, so that `|ρ| < 2⁴²` and `ρ · 2¹³ ∈ [0, 2²⁰)` is the integer
//! statement `0 ≤ ρ < 2⁷`. The top limb of a wider value is free advice, which no
//! relation bounds, so a scaled check of several limbs, or of a signed value, is
//! refused.

use p3_field::Field;

use super::instance::LookupShape;
use super::{LogupError, Result};
use crate::poly::Layout;

/// The limb width of the range table until M8 decides it (plan, Table 1c).
pub const DEFAULT_LIMB_BITS: u32 = 20;

/// How a limb narrower than the range table is looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Narrow {
    /// One lookup into `[0, 2^w)`, the table of its own width.
    #[default]
    OwnTable,
    /// One lookup of `v · 2^(limb_bits − w)` into `[0, 2^limb_bits)`, sound only
    /// when `v` is otherwise known to be an integer of magnitude below
    /// `p / 2^limb_bits`; a check of one unsigned limb only.
    Scaled,
}

/// The limbs, tables and scales of the range check of `bits` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeCheck {
    bits: u32,
    limb_bits: u32,
    narrow: Narrow,
    signed: bool,
}

impl RangeCheck {
    pub fn new(bits: u32, limb_bits: u32, narrow: Narrow) -> Self {
        assert!((1..=62).contains(&bits), "a range of {bits} bits");
        assert!((1..=32).contains(&limb_bits), "limbs of {limb_bits} bits");
        assert!(
            narrow == Narrow::OwnTable || bits <= limb_bits,
            "a scaled check of {bits} bits in limbs of {limb_bits}: its top limb is unbounded"
        );
        Self {
            bits,
            limb_bits,
            narrow,
            signed: false,
        }
    }

    /// The check of `bits` bits with the default limbs and narrow limbs.
    pub fn of(bits: u32) -> Self {
        Self::new(bits, DEFAULT_LIMB_BITS, Narrow::default())
    }

    /// The same check on signed values, `[−2^(bits − 1), 2^(bits − 1))`.
    pub fn signed(self) -> Self {
        assert!(
            self.narrow == Narrow::OwnTable,
            "a scaled check of signed values"
        );
        Self {
            signed: true,
            ..self
        }
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn is_signed(&self) -> bool {
        self.signed
    }

    pub fn limbs(&self) -> usize {
        self.bits.div_ceil(self.limb_bits) as usize
    }

    /// Width of limb `k`: `limb_bits` except for the top limb.
    pub fn width(&self, k: usize) -> u32 {
        assert!(k < self.limbs());
        if k + 1 < self.limbs() {
            self.limb_bits
        } else {
            self.bits - self.limb_bits * k as u32
        }
    }

    /// The bits of the range table limb `k` is looked up in.
    pub fn table_bits(&self, k: usize) -> u32 {
        match self.narrow {
            Narrow::OwnTable => self.width(k),
            Narrow::Scaled => self.limb_bits,
        }
    }

    /// The name of the table limb `k` is looked up in: `range<bits>`, or
    /// `srange<bits>` for a signed value of one limb (`Table::signed_range`).
    pub fn table_name(&self, k: usize) -> String {
        if self.signed && self.limbs() == 1 {
            format!("srange{}", self.bits)
        } else {
            format!("range{}", self.table_bits(k))
        }
    }

    /// The public scale of limb `k` in its lookup.
    pub fn scale<F: Field>(&self, k: usize) -> F {
        F::from_u64(1 << (self.table_bits(k) - self.width(k)))
    }

    /// `2^(bits − 1)` for a signed check, 0 otherwise.
    fn bias(&self) -> i64 {
        if self.signed { 1 << (self.bits - 1) } else { 0 }
    }

    /// The limbs of values in the range, least significant first: those of `v`, or
    /// of `v + 2^(bits − 1)` for a signed value of several limbs. One limb is the
    /// value itself, signed or not.
    pub fn split(&self, values: &[i64]) -> Result<Vec<Vec<i64>>> {
        let bias = self.bias();
        let outside = |v: i64| {
            v.checked_add(bias)
                .is_none_or(|u| u < 0 || u >> self.bits != 0)
        };
        if let Some(v) = values.iter().find(|&&v| outside(v)) {
            return Err(LogupError::Outside(format!(
                "{v} is not in [{}, 2^{} − {bias})",
                -bias, self.bits
            )));
        }
        if self.limbs() == 1 {
            return Ok(vec![values.to_vec()]);
        }
        Ok((0..self.limbs())
            .map(|k| {
                let shift = self.limb_bits * k as u32;
                let mask = (1i64 << self.width(k)) - 1;
                values
                    .iter()
                    .map(|&v| ((v + bias) >> shift) & mask)
                    .collect()
            })
            .collect())
    }

    /// One site per limb, `site.limb<k>`, looking up the named limb tensors of a
    /// common layout; one limb is the value itself.
    pub fn lookups<F: Field>(
        &self,
        site: &str,
        layout: &Layout,
        limbs: &[&str],
    ) -> Vec<LookupShape<F>> {
        assert_eq!(limbs.len(), self.limbs());
        limbs
            .iter()
            .enumerate()
            .map(|(k, &name)| {
                let site = if self.limbs() == 1 {
                    site.to_string()
                } else {
                    format!("{site}.limb{k}")
                };
                LookupShape::new(&site, &self.table_name(k), layout, &[(name, self.scale(k))])
            })
            .collect()
    }

    /// The terms of `v + 2^(bits − 1) · mask − Σ_k 2^(limb_bits · k) limb_k = 0`, for
    /// a `ZeroCheckShape`. `mask` names the public mask of the layout, a term of a
    /// signed check only, whose claim the verifier evaluates itself.
    pub fn recomposition<F: Field>(
        &self,
        value: &str,
        limbs: &[&str],
        mask: &str,
    ) -> Vec<(String, F)> {
        assert_eq!(limbs.len(), self.limbs());
        let mut terms = vec![(value.to_string(), F::ONE)];
        if self.signed {
            terms.push((mask.to_string(), F::from_u64(self.bias() as u64)));
        }
        for (k, &name) in limbs.iter().enumerate() {
            terms.push((
                name.to_string(),
                -F::from_u64(1 << (self.limb_bits * k as u32)),
            ));
        }
        terms
    }
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::poly::F;

    #[test]
    fn limbs_and_scales() {
        let r = RangeCheck::of(7);
        assert_eq!((r.limbs(), r.width(0), r.table_bits(0)), (1, 7, 7));
        assert_eq!(r.scale::<F>(0), F::ONE);
        let r = RangeCheck::new(7, 20, Narrow::Scaled);
        assert_eq!(
            (r.table_bits(0), r.scale::<F>(0)),
            (20, F::from_u64(1 << 13))
        );
        let r = RangeCheck::of(46);
        assert_eq!(r.limbs(), 3);
        assert_eq!([r.width(0), r.width(1), r.width(2)], [20, 20, 6]);
        let v = [0i64, 1, (1 << 46) - 1, 0x2a_bcdef_12345];
        let limbs = r.split(&v).unwrap();
        for (i, &v) in v.iter().enumerate() {
            assert_eq!(limbs[0][i] + (limbs[1][i] << 20) + (limbs[2][i] << 40), v);
            assert!(limbs[2][i] < 1 << 6);
        }
        assert!(r.split(&[1 << 46]).is_err());
        assert!(r.split(&[-1]).is_err());
        let terms = r.recomposition::<F>("v", &["l0", "l1", "l2"], "mask");
        assert_eq!(terms.len(), 4);
        assert_eq!(terms[2], ("l1".to_string(), -F::from_u64(1 << 20)));
        let layout = Layout::new(&[("x", 5)]).unwrap();
        let sites = r.lookups::<F>("acc", &layout, &["l0", "l1", "l2"]);
        assert_eq!(sites[2].site(), "acc.limb2");
        assert_eq!(sites[2].table(), "range6");
        assert_eq!(
            RangeCheck::of(20).lookups::<F>("q", &layout, &["q"])[0].site(),
            "q"
        );
        // Signed: one limb is the value in srange<b>, several are those of v + 2^(b − 1).
        let s = RangeCheck::of(13).signed();
        assert_eq!(s.split(&[-4096, 4095]).unwrap(), vec![vec![-4096, 4095]]);
        assert!(s.split(&[4096]).is_err() && s.split(&[-4097]).is_err());
        assert_eq!(s.table_name(0), "srange13");
        let s = RangeCheck::of(30).signed();
        assert_eq!(s.table_name(1), "range10");
        let limbs = s.split(&[-(1 << 29), -1, (1 << 29) - 1]).unwrap();
        assert_eq!(
            limbs,
            vec![vec![0, (1 << 20) - 1, (1 << 20) - 1], vec![0, 511, 1023]]
        );
        let terms = s.recomposition::<F>("v", &["l0", "l1"], "mask");
        assert_eq!(terms[1], ("mask".to_string(), F::from_u64(1 << 29)));
    }

    /// A scaled check whose top limb is free advice, or of signed values, is refused.
    #[test]
    #[should_panic(expected = "top limb is unbounded")]
    fn scaled_limbs_are_refused() {
        RangeCheck::new(21, 20, Narrow::Scaled);
    }

    #[test]
    #[should_panic(expected = "scaled check of signed values")]
    fn scaled_signed_is_refused() {
        RangeCheck::new(7, 20, Narrow::Scaled).signed();
    }
}
