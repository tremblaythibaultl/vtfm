//! The masked sumchecks which end a masked proof (`finish`): Libra's masking of a
//! sumcheck by a sum of univariate polynomials, as `p3-sumcheck` masks WHIR's own
//! (eprint 2026/391, Construction 6.3), on our rounds.
//!
//! For a sum `Σ_x f(x) = S` over `n` variables of degree `d` per variable, the
//! prover holds masks `s_1, …, s_n` of degree `d`, committed before, and sends
//! `G = Σ_x g(x)` for `g(x) = Σ_l s_l(x_l)`; the verifier draws `ε` and the rounds
//! prove `Σ_x (ε f + g)(x) = ε S + G`. Round `j` sends
//!
//! ```text
//!     h_j(X) = ε f_j(X) + 2^{n−j} (Σ_{l<j} s_l(γ_l) + s_j(X)) + 2^{n−j−1} Σ_{l>j} (s_l(0) + s_l(1))
//! ```
//!
//! at `X = 0, 2, …, d`, the verifier deriving `h_j(1)` from the running sum, except
//! at the first round, which sends `h_1(1)` too: its sum `ε S + G`, when `S` is a
//! form of the pads, is a relation rather than a check. After the last round the
//! running sum is `ε f(γ) + Σ_l s_l(γ_l)`; the prover sends the values `f(γ)` is
//! made of, and the residual `Σ_l s_l(γ_l)` is a claim on the masks.
//!
//! When `S` is not public, `G` is not sent either (`hidden`): `ε S + G` would reveal
//! `S`. The masks are then committed with the pads, and `G`, a linear form of them,
//! enters the relation of the first round as the pads do.
//!
//! Each `s_l` has `d + 1` uniform coefficients, as many as `h_l` has, so that the
//! rounds are uniform up to their sums, whatever `f`.

use p3_field::{Field, PrimeCharacteristicRing};
use rayon::prelude::*;

use crate::poly::{EF, F};
use crate::sumcheck::Transcript;

/// The coefficients of the mask of one round, lowest first, of degree three at most.
pub type Mask = [EF; 4];

/// `s(x)`.
pub fn mask_eval(s: &Mask, x: EF) -> EF {
    ((s[3] * x + s[2]) * x + s[1]) * x + s[0]
}

/// The weights of `h(0), …, h(d)` in `h(r)`, the Lagrange basis on `0, …, d`.
pub fn lagrange(d: usize, r: EF) -> Vec<EF> {
    let node = |k: usize| EF::from_u64(k as u64);
    (0..=d)
        .map(|k| {
            let (mut num, mut den) = (EF::ONE, EF::ONE);
            for m in (0..=d).filter(|&m| m != k) {
                num *= r - node(m);
                den *= node(k) - node(m);
            }
            num * den.inverse()
        })
        .collect()
}

/// A plain sum the masked rounds run on: the values of its round polynomial at
/// `0, …, d`, and its tables folded by a challenge.
pub trait Plain {
    fn degree(&self) -> usize;
    fn evals(&self) -> Vec<EF>;
    fn fold(&mut self, r: EF);
}

fn fold(table: &mut Vec<EF>, r: EF) {
    crate::sumcheck::rounds::fold_first_var_in_place(table, r);
}

/// `Σ_x u(x) · v(x)`, of degree two, the first table the weights.
pub struct Pair {
    pub u: Vec<EF>,
    pub v: Vec<EF>,
}

impl Pair {
    pub fn new(u: Vec<EF>, v: &[F]) -> Self {
        Self {
            u,
            v: v.par_iter().map(|&x| EF::from(x)).collect(),
        }
    }
}

impl Plain for Pair {
    fn degree(&self) -> usize {
        2
    }

    fn evals(&self) -> Vec<EF> {
        let half = self.u.len() / 2;
        let (u, v) = (&self.u, &self.v);
        let [a, b, c] = (0..half)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|i| {
                let (u0, u1, v0, v1) = (u[i], u[i + half], v[i], v[i + half]);
                let (u2, v2) = (u1.double() - u0, v1.double() - v0);
                [u0 * v0, u1 * v1, u2 * v2]
            })
            .reduce(
                || [EF::ZERO; 3],
                |x, y| [x[0] + y[0], x[1] + y[1], x[2] + y[2]],
            );
        vec![a, b, c]
    }

    fn fold(&mut self, r: EF) {
        fold(&mut self.u, r);
        fold(&mut self.v, r);
    }
}

/// `Σ_x w(x) · x(x) · y(x)`, of degree three, the first table the weights.
pub struct Triple {
    pub w: Vec<EF>,
    pub x: Vec<EF>,
    pub y: Vec<EF>,
}

impl Plain for Triple {
    fn degree(&self) -> usize {
        3
    }

    fn evals(&self) -> Vec<EF> {
        let half = self.w.len() / 2;
        let (w, x, y) = (&self.w, &self.x, &self.y);
        let line = |a0: EF, a1: EF| {
            let d = a1 - a0;
            [a0, a1, a1 + d, a1 + d.double()]
        };
        let out = (0..half)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|i| {
                let (lw, lx, ly) = (
                    line(w[i], w[i + half]),
                    line(x[i], x[i + half]),
                    line(y[i], y[i + half]),
                );
                [
                    lw[0] * lx[0] * ly[0],
                    lw[1] * lx[1] * ly[1],
                    lw[2] * lx[2] * ly[2],
                    lw[3] * lx[3] * ly[3],
                ]
            })
            .reduce(
                || [EF::ZERO; 4],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
            );
        out.to_vec()
    }

    fn fold(&mut self, r: EF) {
        fold(&mut self.w, r);
        fold(&mut self.x, r);
        fold(&mut self.y, r);
    }
}

/// The messages of the end of a masked proof, sent in the clear and bound as sent.
#[derive(Clone, Debug, Default)]
pub struct Sent {
    pub messages: Vec<EF>,
}

impl Sent {
    pub fn send<T: Transcript<F, EF>>(&mut self, t: &mut T, xs: &[EF]) {
        t.observe_exts(xs);
        self.messages.extend_from_slice(xs);
    }
}

/// The verifier's reading of `Sent`.
pub struct Received<'p> {
    messages: &'p [EF],
    next: usize,
}

impl<'p> Received<'p> {
    pub fn new(messages: &'p [EF]) -> Self {
        Self { messages, next: 0 }
    }

    pub fn read<T: Transcript<F, EF>>(&mut self, t: &mut T, n: usize) -> Result<Vec<EF>, String> {
        let xs = self
            .messages
            .get(self.next..self.next + n)
            .ok_or_else(|| "the end of the proof ends before its messages".to_string())?
            .to_vec();
        self.next += n;
        t.observe_exts(&xs);
        Ok(xs)
    }

    pub fn done(&self) -> bool {
        self.next == self.messages.len()
    }
}

/// `2^k` in the field.
fn pow2(k: usize) -> EF {
    EF::from_u64(1u64 << k)
}

/// The masked rounds of `plain` from `claimed`, under `masks`, one per round: sends
/// `G`, draws `ε`, sends the rounds, and returns what the verifier derives from
/// them, `plain` folded at the challenges.
pub fn prove<T: Transcript<F, EF>>(
    plain: &mut impl Plain,
    masks: &[Mask],
    claimed: EF,
    sent: &mut Sent,
    t: &mut T,
) -> Rounds {
    prove_shifted(plain, masks, claimed, false, EF::ZERO, sent, t)
}

/// `prove`, with `G` sent only when not `hidden`, by a prover whose first round
/// sums `shift` off its true sum, for the soundness tests.
pub fn prove_shifted<T: Transcript<F, EF>>(
    plain: &mut impl Plain,
    masks: &[Mask],
    claimed: EF,
    hidden: bool,
    shift: EF,
    sent: &mut Sent,
    t: &mut T,
) -> Rounds {
    let n = masks.len();
    let d = plain.degree();
    let ends: Vec<EF> = masks
        .iter()
        .map(|s| mask_eval(s, EF::ZERO) + mask_eval(s, EF::ONE))
        .collect();
    let total: EF = ends.iter().copied().sum();
    let g = if n == 0 {
        EF::ZERO
    } else {
        pow2(n - 1) * total
    };
    if !hidden {
        sent.send(t, &[g + shift]);
    }
    let eps: EF = t.sample_ext();
    let mut past = EF::ZERO;
    let mut later = total;
    let mut sum = eps * claimed + g;
    let mut first = (sum, g);
    let mut rho = Vec::with_capacity(n);
    for (j, s) in masks.iter().enumerate() {
        later -= ends[j];
        let rest = n - j - 1;
        let scale = pow2(rest);
        let later_part = if rest == 0 {
            EF::ZERO
        } else {
            pow2(rest - 1) * later
        };
        let p = plain.evals();
        let mut h: Vec<EF> = (0..=d)
            .map(|k| {
                let x = EF::from_u64(k as u64);
                eps * p[k] + scale * (past + mask_eval(s, x)) + later_part
            })
            .collect();
        if j == 0 {
            if hidden {
                h[0] += shift;
            }
            first = (h[0] + h[1], if hidden { EF::ZERO } else { g + shift });
            sent.send(t, &h);
        } else {
            let reduced: Vec<EF> = std::iter::once(h[0])
                .chain(h[2..].iter().copied())
                .collect();
            sent.send(t, &reduced);
        }
        let r: EF = t.sample_ext();
        let l = lagrange(d, r);
        sum = h.iter().zip(&l).map(|(&a, &b)| a * b).sum();
        past += mask_eval(s, r);
        plain.fold(r);
        rho.push(r);
    }
    Rounds {
        rho,
        eps,
        last: sum,
        first,
    }
}

/// The verifier of `prove` for `n` rounds of degree `d`: the challenges, `ε`, the
/// running sum after the last round, `ε f(γ) + Σ_l s_l(γ_l)`, and the first round's
/// sum and `G`, which `ε S + G` must equal.
pub struct Rounds {
    pub rho: Vec<EF>,
    pub eps: EF,
    pub last: EF,
    /// `h_1(0) + h_1(1)` and `G`.
    pub first: (EF, EF),
}

pub fn verify<T: Transcript<F, EF>>(
    n: usize,
    d: usize,
    received: &mut Received<'_>,
    t: &mut T,
) -> Result<Rounds, String> {
    verify_hidden(n, d, false, received, t)
}

/// `verify`, with `G` read only when not `hidden`; when hidden, `first.1` is zero
/// and `G` the caller's form of the masks.
pub fn verify_hidden<T: Transcript<F, EF>>(
    n: usize,
    d: usize,
    hidden: bool,
    received: &mut Received<'_>,
    t: &mut T,
) -> Result<Rounds, String> {
    let g = if hidden {
        EF::ZERO
    } else {
        received.read(t, 1)?[0]
    };
    let eps: EF = t.sample_ext();
    let mut rho = Vec::with_capacity(n);
    let mut sum = EF::ZERO;
    let mut first = (g, g);
    for j in 0..n {
        let h: Vec<EF> = if j == 0 {
            let h = received.read(t, d + 1)?;
            first = (h[0] + h[1], g);
            h
        } else {
            let m = received.read(t, d)?;
            let mut h = Vec::with_capacity(d + 1);
            h.push(m[0]);
            h.push(sum - m[0]);
            h.extend_from_slice(&m[1..]);
            h
        };
        let r: EF = t.sample_ext();
        let l = lagrange(d, r);
        sum = h.iter().zip(&l).map(|(&a, &b)| a * b).sum();
        rho.push(r);
    }
    if n == 0 {
        sum = g;
        first = (g, g);
    }
    Ok(Rounds {
        rho,
        eps,
        last: sum,
        first,
    })
}

/// The residual's claim on the masks: the coefficient of each mask entry in
/// `Σ_l s_l(γ_l)`, as `(round, power, weight)`.
pub fn residual_weights(rho: &[EF]) -> Vec<(usize, usize, EF)> {
    let mut out = Vec::with_capacity(4 * rho.len());
    for (l, &g) in rho.iter().enumerate() {
        let mut p = EF::ONE;
        for c in 0..4 {
            out.push((l, c, p));
            p *= g;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use p3_field::BasedVectorSpace;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::sumcheck::new_transcript;

    fn ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    /// The masked rounds of a pair and of a triple: the verifier's last sum is
    /// `ε f(γ)` plus the residual of the masks, and its first sum `ε S + G`.
    #[test]
    #[allow(clippy::type_complexity)]
    fn masked_rounds_are_consistent() {
        let mut rng = SmallRng::seed_from_u64(5);
        let n = 6;
        let u: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let v: Vec<F> = (0..1 << n).map(|_| rng.random()).collect();
        let w: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let x: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let y: Vec<EF> = (0..1 << n).map(|_| ext(&mut rng)).collect();
        let masks: Vec<Mask> = (0..n)
            .map(|_| [ext(&mut rng), ext(&mut rng), ext(&mut rng), ext(&mut rng)])
            .collect();
        for degree in [2, 3] {
            let mut masks = masks.clone();
            if degree == 2 {
                masks.iter_mut().for_each(|m| m[3] = EF::ZERO);
            }
            let (claimed, finals): (EF, Box<dyn Fn(&[EF]) -> EF>) = if degree == 2 {
                let s = u.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                let (u, v) = (u.clone(), v.clone());
                (
                    s,
                    Box::new(move |r: &[EF]| {
                        let p = Pair::new(u.clone(), &v);
                        let mut p = p;
                        for &x in r {
                            p.fold(x);
                        }
                        p.u[0] * p.v[0]
                    }),
                )
            } else {
                let s = (0..1 << n).map(|i| w[i] * x[i] * y[i]).sum();
                let (w, x, y) = (w.clone(), x.clone(), y.clone());
                (
                    s,
                    Box::new(move |r: &[EF]| {
                        let mut p = Triple {
                            w: w.clone(),
                            x: x.clone(),
                            y: y.clone(),
                        };
                        for &c in r {
                            p.fold(c);
                        }
                        p.w[0] * p.x[0] * p.y[0]
                    }),
                )
            };
            let mut sent = Sent::default();
            let mut tp = new_transcript(b"masked");
            let rho = if degree == 2 {
                prove(
                    &mut Pair::new(u.clone(), &v),
                    &masks,
                    claimed,
                    &mut sent,
                    &mut tp,
                )
                .rho
            } else {
                let mut p = Triple {
                    w: w.clone(),
                    x: x.clone(),
                    y: y.clone(),
                };
                prove(&mut p, &masks, claimed, &mut sent, &mut tp).rho
            };
            let mut tv = new_transcript(b"masked");
            let mut rec = Received::new(&sent.messages);
            let out = verify(n, degree, &mut rec, &mut tv).unwrap();
            assert!(rec.done());
            assert_eq!(out.rho, rho);
            assert_eq!(out.first.0, out.eps * claimed + out.first.1);
            let residual: EF = masks.iter().zip(&rho).map(|(s, &r)| mask_eval(s, r)).sum();
            assert_eq!(out.last, out.eps * finals(&rho) + residual);
        }
    }

    #[test]
    fn lagrange_interpolates() {
        let r = EF::from_u64(11);
        let poly = |x: EF| x * x * x - EF::from_u64(4) * x + EF::from_u64(9);
        for d in [2, 3] {
            let l = lagrange(d, r);
            let p = |x: EF| if d == 2 { x * x + x + EF::ONE } else { poly(x) };
            let v: EF = (0..=d).map(|k| l[k] * p(EF::from_u64(k as u64))).sum();
            assert_eq!(v, p(r));
        }
    }
}
