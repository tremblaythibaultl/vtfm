//! Throughput of Goldilocks products and sums on this machine, the unit of every cost below.

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use p3_field::PrimeCharacteristicRing;
use p3_goldilocks::Goldilocks;

fn bench(c: &mut Criterion) {
    let n = 1 << 20;
    let a: Vec<Goldilocks> = (0..n)
        .map(|i| Goldilocks::new(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1)))
        .collect();
    let b: Vec<Goldilocks> = (0..n)
        .map(|i| Goldilocks::new(0xC2B2_AE3D_27D4_EB4Fu64.wrapping_mul(i as u64 + 7)))
        .collect();
    c.bench_function("goldilocks inner product 2^20", |bench| {
        bench.iter(|| {
            black_box(
                a.iter()
                    .zip(&b)
                    .fold(Goldilocks::ZERO, |acc, (x, y)| acc + *x * *y),
            )
        })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
