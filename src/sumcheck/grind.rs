//! Grinding which does not depend on the number of threads. The searches of
//! `p3-challenger` return whichever valid witness a thread meets first
//! (`find_map_any`), and the witness is observed, so that two runs of a prover on
//! more than one thread make different proofs. `grind_smallest` returns the smallest
//! valid witness instead, which is a function of the transcript alone, and
//! `Canonical` is a challenger which grinds so and forwards everything else to the
//! challenger it wraps. The verifier checks a witness as before: the protocol is
//! unchanged, and so is any proof made on one thread, where the search of
//! `p3-challenger` meets the candidates in order.

use p3_challenger::{
    CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, FieldChallenger,
    GrindingChallenger, ResamplingError,
};
use p3_field::{Algebra, BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField64};
use rayon::prelude::*;

/// The candidates each thread of the pool tries per block.
const PER_THREAD: u64 = 1 << 12;

/// The smallest witness `w`, as a canonical integer, for which
/// `c.check_witness(bits, w)` holds, observed into `c` as `GrindingChallenger::grind`
/// does; zero, with `c` untouched, for `bits == 0`. The candidates are searched in
/// blocks, in order, each block in parallel, and the search stops at the first block
/// with a valid witness and takes the smallest one in it.
pub fn grind_smallest<C>(c: &mut C, bits: usize) -> C::Witness
where
    C: GrindingChallenger + Clone + Sync,
    C::Witness: PrimeField64,
{
    if bits == 0 {
        return C::Witness::ZERO;
    }
    let order = C::Witness::ORDER_U64;
    assert!(
        bits < 64 && (1u64 << bits) < order,
        "{bits} bits of grinding"
    );
    let block = PER_THREAD * rayon::current_num_threads() as u64;
    let base: &C = c;
    let passes = |w: u64| base.clone().check_witness(bits, C::Witness::from_u64(w));
    let mut start = 0;
    let w = loop {
        assert!(start < order, "no witness of {bits} bits");
        let end = order.min(start.saturating_add(block));
        if let Some(w) = (start..end).into_par_iter().find_first(|&w| passes(w)) {
            break C::Witness::from_u64(w);
        }
        start = end;
    };
    assert!(c.check_witness(bits, w));
    w
}

/// A challenger whose grinding returns the smallest valid witness
/// (`grind_smallest`); everything else is the wrapped challenger's.
#[derive(Clone, Debug)]
pub struct Canonical<C>(pub C);

impl<C> GrindingChallenger for Canonical<C>
where
    C: GrindingChallenger + Clone + Sync,
    C::Witness: PrimeField64,
{
    type Witness = C::Witness;

    fn grind(&mut self, bits: usize) -> C::Witness {
        grind_smallest(&mut self.0, bits)
    }

    fn check_witness(&mut self, bits: usize, witness: C::Witness) -> bool {
        self.0.check_witness(bits, witness)
    }
}

impl<T, C: CanObserve<T>> CanObserve<T> for Canonical<C> {
    fn observe(&mut self, value: T) {
        self.0.observe(value);
    }

    fn observe_slice(&mut self, values: &[T])
    where
        T: Clone,
    {
        self.0.observe_slice(values);
    }
}

impl<T, C: CanSample<T>> CanSample<T> for Canonical<C> {
    fn sample(&mut self) -> T {
        self.0.sample()
    }

    fn sample_into_slice(&mut self, values: &mut [T]) {
        self.0.sample_into_slice(values);
    }

    fn sample_array<const N: usize>(&mut self) -> [T; N] {
        self.0.sample_array()
    }

    fn sample_vec(&mut self, n: usize) -> Vec<T> {
        self.0.sample_vec(n)
    }
}

impl<T, C: CanSampleBits<T>> CanSampleBits<T> for Canonical<C> {
    fn sample_bits(&mut self, bits: usize) -> T {
        self.0.sample_bits(bits)
    }
}

impl<F, C: CanSampleUniformBits<F>> CanSampleUniformBits<F> for Canonical<C> {
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        self.0.sample_uniform_bits::<RESAMPLE>(bits)
    }
}

impl<F: Field, C: FieldChallenger<F>> FieldChallenger<F> for Canonical<C> {
    fn observe_algebra_element<A: BasedVectorSpace<F>>(&mut self, alg_elem: A) {
        self.0.observe_algebra_element(alg_elem);
    }

    fn observe_algebra_slice<A: BasedVectorSpace<F> + Clone>(&mut self, alg_elems: &[A]) {
        self.0.observe_algebra_slice(alg_elems);
    }

    fn sample_algebra_element<A: BasedVectorSpace<F>>(&mut self) -> A {
        self.0.sample_algebra_element()
    }

    fn observe_base_as_algebra_element<EF>(&mut self, val: F)
    where
        EF: Algebra<F> + BasedVectorSpace<F>,
    {
        self.0.observe_base_as_algebra_element::<EF>(val);
    }
}

#[cfg(test)]
mod tests {
    use p3_challenger::{DuplexChallenger, HashChallenger, SerializingChallenger64};
    use p3_goldilocks::{Goldilocks, default_goldilocks_poseidon2_16};
    use p3_keccak::Keccak256Hash;

    use super::*;

    /// The smallest valid witness, by a scan in order on one thread.
    fn scan<C>(c: &C, bits: usize) -> u64
    where
        C: GrindingChallenger + Clone,
        C::Witness: PrimeField64,
    {
        (0..)
            .find(|&w| c.clone().check_witness(bits, C::Witness::from_u64(w)))
            .unwrap()
    }

    /// On every pool, the witness is the smallest one, and the challenger ends as
    /// after checking it. On one thread, it is the witness of `p3-challenger`'s own
    /// search, so that the proofs made on one thread are unchanged.
    fn smallest_on_every_pool<C>(make: impl Fn(u64) -> C + Sync)
    where
        C: GrindingChallenger + CanSample<Goldilocks> + Clone + Send + Sync,
        C::Witness: PrimeField64,
    {
        for seed in 0..4 {
            let bits = 6 + seed as usize;
            let want = scan(&make(seed), bits);
            let mut after = make(seed);
            assert!(after.check_witness(bits, C::Witness::from_u64(want)));
            let next = after.sample();
            for threads in [1, 2, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                if threads == 1 {
                    let w = pool.install(|| make(seed).grind(bits));
                    assert_eq!(w.as_canonical_u64(), want, "p3's search");
                }
                let mut c = Canonical(make(seed));
                let w = pool.install(|| c.grind(bits));
                assert_eq!(w.as_canonical_u64(), want, "{threads} threads");
                assert_eq!(c.sample(), next);
            }
        }
        let mut c = Canonical(make(0));
        assert_eq!(c.grind(0), C::Witness::ZERO);
    }

    #[test]
    fn smallest_witness_under_poseidon2() {
        smallest_on_every_pool(|seed| {
            let mut c =
                DuplexChallenger::<Goldilocks, _, 16, 8>::new(default_goldilocks_poseidon2_16());
            // A partly filled rate, as before most grinds of a proof.
            for i in 0..=seed {
                c.observe(Goldilocks::from_u64(i));
            }
            c
        });
    }

    #[test]
    fn smallest_witness_under_keccak() {
        smallest_on_every_pool(|seed| {
            let inner = HashChallenger::<u8, _, 32>::new(vec![seed as u8], Keccak256Hash);
            let mut c = SerializingChallenger64::<Goldilocks, _>::new(inner);
            c.observe(Goldilocks::from_u64(seed));
            c
        });
    }
}
