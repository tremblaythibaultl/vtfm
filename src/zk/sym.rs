//! The verifier's values under masking: affine forms over the pads of the messages
//! and the values of the claims on the commitments, and the book of the relations
//! they must satisfy. A message `m` sent as `y = m + p` is the form `y − p`; a value
//! the plain verifier derives from messages, a running sum, a merged claim, is the
//! same combination of their forms; and where the plain verifier compares two
//! values, the book records that their difference is zero. A product of two
//! messages, at the end of a sumcheck, leaves a product of two pads, which the book
//! keeps apart; the claims on committed tensors, at the openings, leave the values of
//! the tensors at points, which it keeps as claims. Nothing is checked here: the
//! relations of the book are proven at the end of the proof (`finish`).

use std::ops::{Add, Mul, Neg, Sub};

use p3_field::PrimeCharacteristicRing;

use crate::poly::EF;

/// A variable of a form: the pad of message `i`, or the value of claim `j` of the
/// book on a committed tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Var {
    Pad(usize),
    Open(usize),
}

/// The affine form `c + Σ a_i · x_i`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sym {
    pub c: EF,
    pub terms: Vec<(Var, EF)>,
}

impl Sym {
    pub fn constant(c: EF) -> Self {
        Self {
            c,
            terms: Vec::new(),
        }
    }

    /// Message `i` as sent, `y`: the form `y − p_i`.
    pub fn message(sent: EF, i: usize) -> Self {
        Self {
            c: sent,
            terms: vec![(Var::Pad(i), EF::NEG_ONE)],
        }
    }

    /// The value of claim `j` on a committed tensor.
    pub fn open(j: usize) -> Self {
        Self {
            c: EF::ZERO,
            terms: vec![(Var::Open(j), EF::ONE)],
        }
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn scale(&self, k: EF) -> Self {
        Self {
            c: self.c * k,
            terms: self.terms.iter().map(|&(v, a)| (v, a * k)).collect(),
        }
    }

    /// The form with its terms on one variable merged and the zero ones dropped.
    pub fn compact(mut self) -> Self {
        self.terms.sort_by_key(|t| t.0);
        let mut out: Vec<(Var, EF)> = Vec::with_capacity(self.terms.len());
        for (v, a) in self.terms {
            match out.last_mut() {
                Some((w, b)) if *w == v => *b += a,
                _ => out.push((v, a)),
            }
        }
        out.retain(|t| t.1 != EF::ZERO);
        Self {
            c: self.c,
            terms: out,
        }
    }

    /// The value of the form under an assignment of its variables.
    pub fn eval(&self, pad: impl Fn(usize) -> EF, open: impl Fn(usize) -> EF) -> EF {
        self.c
            + self
                .terms
                .iter()
                .map(|&(v, a)| {
                    a * match v {
                        Var::Pad(i) => pad(i),
                        Var::Open(j) => open(j),
                    }
                })
                .sum::<EF>()
    }
}

impl Add<&Sym> for &Sym {
    type Output = Sym;
    fn add(self, o: &Sym) -> Sym {
        let mut terms = self.terms.clone();
        terms.extend_from_slice(&o.terms);
        Sym {
            c: self.c + o.c,
            terms,
        }
    }
}

impl Add<Sym> for Sym {
    type Output = Sym;
    fn add(mut self, o: Sym) -> Sym {
        self.c += o.c;
        self.terms.extend(o.terms);
        self
    }
}

impl Add<EF> for Sym {
    type Output = Sym;
    fn add(mut self, k: EF) -> Sym {
        self.c += k;
        self
    }
}

impl Sub<&Sym> for &Sym {
    type Output = Sym;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn sub(self, o: &Sym) -> Sym {
        self + &o.scale(EF::NEG_ONE)
    }
}

impl Sub<Sym> for Sym {
    type Output = Sym;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn sub(self, o: Sym) -> Sym {
        self + o.scale(EF::NEG_ONE)
    }
}

impl Mul<EF> for &Sym {
    type Output = Sym;
    fn mul(self, k: EF) -> Sym {
        self.scale(k)
    }
}

impl Mul<EF> for Sym {
    type Output = Sym;
    fn mul(self, k: EF) -> Sym {
        self.scale(k)
    }
}

impl Neg for Sym {
    type Output = Sym;
    fn neg(self) -> Sym {
        self.scale(EF::NEG_ONE)
    }
}

/// `Σ_k w_k · x_k` for forms `x_k` and public weights.
pub fn combine<'a>(xs: impl IntoIterator<Item = (&'a Sym, EF)>) -> Sym {
    let mut out = Sym::default();
    for (x, w) in xs {
        out.c += x.c * w;
        out.terms.extend(x.terms.iter().map(|&(v, a)| (v, a * w)));
    }
    out
}

/// A claim whose value is a form: `tensor(point) = value`.
#[derive(Clone, Debug)]
pub struct SClaim {
    pub tensor: String,
    pub point: Vec<EF>,
    pub value: Sym,
}

impl SClaim {
    pub fn new(tensor: &str, point: Vec<EF>, value: Sym) -> Self {
        Self {
            tensor: tensor.to_string(),
            point,
            value,
        }
    }
}

/// A relation `lin + Σ w · p_i · p_j = 0`, with `lin` a form and the products of
/// pads `(i, j, w)`.
#[derive(Clone, Debug, Default)]
pub struct Relation {
    pub lin: Sym,
    pub quad: Vec<(usize, usize, EF)>,
}

/// What a claim of the book is on: member `j` of the commitment `g` of the
/// statement, or member `j` of the advice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    Group(usize, usize),
    Advice(usize),
}

/// A claim of the book: a committed tensor at a point, whose value is a variable.
#[derive(Clone, Debug)]
pub struct OpenClaim {
    pub on: On,
    pub point: Vec<EF>,
}

/// The relations a masked proof must satisfy, and the claims on committed tensors
/// they use.
#[derive(Clone, Debug, Default)]
pub struct Book {
    pub relations: Vec<Relation>,
    pub opens: Vec<OpenClaim>,
}

impl Book {
    /// `a = b`.
    pub fn equal(&mut self, a: &Sym, b: &Sym) {
        self.relations.push(Relation {
            lin: a - b,
            quad: Vec::new(),
        });
    }

    /// `a = 0`.
    pub fn zero(&mut self, a: Sym) {
        self.relations.push(Relation {
            lin: a,
            quad: Vec::new(),
        });
    }

    /// `lhs = Σ_k w_k · a_k · b_k`, for forms `a_k` and `b_k` whose variables are
    /// pads.
    pub fn equal_products(&mut self, lhs: &Sym, products: &[(EF, &Sym, &Sym)]) {
        let mut lin = lhs.clone();
        let mut quad = Vec::new();
        for &(w, a, b) in products {
            // a · b = a_c b + b_c a − a_c b_c + (a − a_c)(b − b_c).
            lin = lin - b.scale(w * a.c) - a.scale(w * b.c) + w * a.c * b.c;
            for &(va, x) in &a.terms {
                for &(vb, y) in &b.terms {
                    let (Var::Pad(i), Var::Pad(j)) = (va, vb) else {
                        panic!("a product of a claim's value under masks");
                    };
                    quad.push((i, j, -(w * x * y)));
                }
            }
        }
        self.relations.push(Relation { lin, quad });
    }

    /// A claim on a committed tensor, whose value is the returned form.
    pub fn open(&mut self, on: On, point: Vec<EF>) -> Sym {
        self.opens.push(OpenClaim { on, point });
        Sym::open(self.opens.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;

    use super::*;

    /// A relation recorded from forms holds at the values which made the messages.
    #[test]
    fn products_of_messages() {
        let e = EF::from_u64;
        // m0 = 3, m1 = 5 under pads 7 and 11.
        let (p0, p1) = (e(7), e(11));
        let a = Sym::message(e(3) + p0, 0);
        let b = Sym::message(e(5) + p1, 1);
        let lhs = Sym::constant(e(2 * 15 + 4));
        let mut book = Book::default();
        // 2 · 3 · 5 + 4 = 34, with the 4 as 4 · 1 · 1.
        let one = Sym::constant(EF::ONE);
        book.equal_products(&lhs, &[(e(2), &a, &b), (e(4), &one, &one)]);
        let r = &book.relations[0];
        let pad = |i: usize| [p0, p1][i];
        let value = r.lin.eval(pad, |_| EF::ZERO)
            + r.quad
                .iter()
                .map(|&(i, j, w)| w * pad(i) * pad(j))
                .sum::<EF>();
        assert_eq!(value, EF::ZERO);
        assert_eq!(a.eval(pad, |_| EF::ZERO), e(3));
    }
}
