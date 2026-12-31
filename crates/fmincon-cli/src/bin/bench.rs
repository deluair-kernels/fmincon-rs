use fmincon_core::kkt;
use std::{hint::black_box, time::Instant};
fn main() {
    measure::<17>();
    measure::<65>();
}
fn measure<const N: usize>() {
    let mut src = vec![0.; N * N];
    for i in 0..N - 1 {
        for j in 0..N - 1 {
            src[i * N + j] = 1. / (1 + i.abs_diff(j)) as f64;
        }
        src[i * N + N - 1] = 1.;
        src[(N - 1) * N + i] = 1.;
    }
    let mut a = src.clone();
    let mut rhs = [0.; N];
    for _ in 0..10 {
        let start = Instant::now();
        for _ in 0..2000 {
            a.copy_from_slice(black_box(&src));
            rhs.fill(0.);
            rhs[N - 1] = 1.;
            assert!(kkt(&mut a, &mut rhs));
            black_box(&rhs);
        }
        println!("{}", start.elapsed().as_secs_f64() / 2000.);
    }
    println!("{rhs:?}");
}
