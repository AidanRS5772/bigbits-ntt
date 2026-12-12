//! The product on the pool's 30-bit primes against the one it replaces, on three 63-bit primes
//! (`bigbits-ntt-old`: this repository at the commit BigBits pins), and one transform of each.
//! The 60-bit tier's product is timed beside them: it is what runs past the pool's reach.
//!
//! A product here is what the crate does of one: a convolution a prime on cached tables (the
//! process's here, the thread's on the 63-bit side), then the CRT to three limbs a coefficient.
//! Summing those limbs a limb apart is the caller's and the same for both. One thread
//! (`Tuning::preset(1)`).
//!
//!     cargo bench --bench ntt                 # everything
//!     cargo bench --bench ntt -- product      # the products alone
//!
//! The 30-bit side is timed in the build's vector form (on x86-64, `-C target-feature=+avx2` or
//! `+avx512f` fixes one; a generic build takes the widest the CPU has) and, for the transform, a
//! lane at a time as well.
use bigbits_ntt as new;
use bigbits_ntt_old as old;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::thread::LocalKey;
use std::time::Duration;

// One thread: this target's preset for a pool of one, which splits nothing.
const SERIAL: new::Tuning = new::Tuning::preset(1);

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen()).collect()
}

// One pool prime's convolution, by its place in the pool.
struct Convolve<'a> {
    a: &'a [u64],
    b: &'a [u64],
    res: &'a mut [u32],
    second: &'a mut [u32],
}

impl new::dev::NTTPrimeFn for Convolve<'_> {
    type Out = ();
    fn call<P: new::dev::NTTPrime32>(self) {
        let tw = new::dev::dyn_ntt_table32::<P>(self.res.len());
        new::dev::ntt_convolution32::<P>(self.a, self.b, self.res, &tw, self.second, &SERIAL);
    }
}

struct NewProduct {
    sizes: new::dev::NttSizes,
    res: Vec<Vec<u32>>,
    second: Vec<u32>,
    limbs: [Vec<u64>; 3],
}

impl NewProduct {
    fn new(la: usize, lb: usize) -> Self {
        let len = la + lb - 1;
        let sizes = new::dev::ntt_sizes32(len, la.min(lb)).expect("past the pool's reach");
        let max = *sizes.sizes().iter().max().unwrap();
        NewProduct {
            sizes,
            res: sizes.sizes().iter().map(|&n| vec![0; n]).collect(),
            second: vec![0; max],
            limbs: [vec![0; len], vec![0; len], vec![0; len]],
        }
    }

    fn run(&mut self, a: &[u64], b: &[u64]) {
        for (&idx, res) in self.sizes.primes().iter().zip(&mut self.res) {
            let second = &mut self.second[..res.len()];
            new::dev::with_ntt_prime(idx, Convolve { a, b, res, second });
        }
        let res: Vec<&[u32]> = self.res.iter().map(|r| &r[..]).collect();
        let [lo, mid, hi] = &mut self.limbs;
        new::dev::CRT32.scaled(&self.sizes).crt(&res, lo, mid, hi, &SERIAL);
    }
}

struct OldProduct {
    len: usize,
    sizes: [usize; 3],
    res: [Vec<u64>; 3],
    second: Vec<u64>,
    scratch: Vec<u64>,
}

fn old_convolve<P: old::NTTPrime>(
    cache: &'static LocalKey<old::DynNTTCache<P>>,
    a: &[u64],
    b: &[u64],
    res: &mut [u64],
    second: &mut [u64],
    scratch: &mut [u64],
) {
    let tw = old::dyn_ntt_table(cache, res.len());
    old::ntt_convolution::<P>(a, b, res, &tw, second, scratch, old::Gates::SERIAL);
}

impl OldProduct {
    fn new(la: usize, lb: usize) -> Self {
        let len = la + lb - 1;
        let sizes = old::ntt_sizes(len);
        let max = *sizes.iter().max().unwrap();
        let scratch = sizes
            .iter()
            .map(|&n| old::ntt_convolution_scratch_len(n, old::Gates::SERIAL))
            .max()
            .unwrap();
        OldProduct {
            len,
            sizes,
            res: sizes.map(|n| vec![0; n]),
            second: vec![0; max],
            scratch: vec![0; scratch],
        }
    }

    fn run(&mut self, a: &[u64], b: &[u64]) {
        let [n1, n2, n3] = self.sizes;
        let [r1, r2, r3] = &mut self.res;
        let (second, scratch) = (&mut self.second, &mut self.scratch);
        old_convolve(&old::DYN_NTT_CACHE_P1, a, b, r1, &mut second[..n1], scratch);
        old_convolve(&old::DYN_NTT_CACHE_P2, a, b, r2, &mut second[..n2], scratch);
        old_convolve(&old::DYN_NTT_CACHE_P3, a, b, r3, &mut second[..n3], scratch);
        let crt = old::CRT.scaled(n1, n2, n3);
        for ((r1, r2), r3) in r1[..self.len].iter_mut().zip(&mut r2[..self.len]).zip(&mut r3[..self.len]) {
            crt.crt(r1, r2, r3);
        }
    }
}

// The same product on the 60-bit tier: three primes at one size, on the process's tables.
struct WideProduct {
    size: usize,
    res: [Vec<u64>; 3],
    second: Vec<u64>,
    limbs: [Vec<u64>; 3],
}

impl WideProduct {
    fn new(la: usize, lb: usize) -> Self {
        let len = la + lb - 1;
        let size = new::dev::ntt_size64(len, la.min(lb)).unwrap();
        WideProduct {
            size,
            res: [vec![0; size], vec![0; size], vec![0; size]],
            second: vec![0; size],
            limbs: [vec![0; len], vec![0; len], vec![0; len]],
        }
    }

    fn run(&mut self, a: &[u64], b: &[u64]) {
        let (n, gates) = (self.size, &SERIAL);
        let [r1, r2, r3] = &mut self.res;
        new::dev::ntt_convolution64::<new::dev::Q1>(a, b, r1, &new::dev::dyn_ntt_table64(n), &mut self.second, gates);
        new::dev::ntt_convolution64::<new::dev::Q2>(a, b, r2, &new::dev::dyn_ntt_table64(n), &mut self.second, gates);
        new::dev::ntt_convolution64::<new::dev::Q3>(a, b, r3, &new::dev::dyn_ntt_table64(n), &mut self.second, gates);
        let [lo, mid, hi] = &mut self.limbs;
        new::dev::CRT64.scaled(n).crt([&r1[..], &r2[..], &r3[..]], lo, mid, hi);
    }
}

fn lanes_name(lanes: usize) -> &'static str {
    match lanes {
        16 => "AVX-512",
        8 => "AVX2",
        4 if cfg!(target_arch = "aarch64") => "NEON",
        4 => "WebAssembly SIMD",
        _ => "one lane",
    }
}

// The build's vector width, or one lane where it has none: the form is the build's, chosen at
// compile time (build with `-C target-feature=+avx2` or `+avx512f` to time those on x86-64; a
// generic x86-64 build takes the widest the CPU has).
fn widths() -> Vec<usize> {
    vec![new::dev::ntt_lanes()]
}

fn tune(group: &mut criterion::BenchmarkGroup<criterion::measurement::WallTime>, points: usize) {
    if points >= 1 << 20 {
        group.sample_size(10).measurement_time(Duration::from_secs(8));
    } else if points >= 1 << 16 {
        group.sample_size(20).measurement_time(Duration::from_secs(4));
    } else {
        group.sample_size(50).measurement_time(Duration::from_secs(2));
    }
    group.warm_up_time(Duration::from_millis(500));
}

// Balanced products of `limbs` limbs an operand: powers of two, where every stage is the core's,
// two lengths whose transforms take the radix-3 and radix-5 stages, and one that takes the 60-bit
// tier's radix-7 stage (7 2^12 limbs).
fn products(c: &mut Criterion) {
    let widths = widths();
    println!("30-bit kernels run on: {}", lanes_name(widths[0]));
    let mut group = c.benchmark_group("product");
    let shapes = [1 << 11, 1 << 13, 1 << 15, 7 << 12, 3 << 14, 15 << 12, 1 << 17, 1 << 19, 1 << 21];
    for limbs_each in shapes {
        let (a, b) = (limbs(limbs_each, 1), limbs(limbs_each, 2));
        tune(&mut group, 2 * limbs_each);
        group.throughput(Throughput::Elements(limbs_each as u64));

        let mut old = OldProduct::new(limbs_each, limbs_each);
        group.bench_with_input(BenchmarkId::new("63-bit x3", limbs_each), &limbs_each, |bench, _| {
            bench.iter(|| old.run(black_box(&a), black_box(&b)))
        });
        drop(old);

        let mut new = NewProduct::new(limbs_each, limbs_each);
        for &lanes in &widths {
            let name = format!("30-bit x{}, {}", new.sizes.primes().len(), lanes_name(lanes));
            group.bench_with_input(BenchmarkId::new(name, limbs_each), &limbs_each, |bench, _| {
                bench.iter(|| new.run(black_box(&a), black_box(&b)))
            });
        }
        drop(new);

        let mut wide = WideProduct::new(limbs_each, limbs_each);
        group.bench_with_input(BenchmarkId::new("60-bit x3", limbs_each), &limbs_each, |bench, _| {
            bench.iter(|| wide.run(black_box(&a), black_box(&b)))
        });
    }
    group.finish();
}

// One forward transform of n points: the old scalar Montgomery one mod a 63-bit prime, and the
// new one a lane at a time and in this machine's lanes.
fn transforms(c: &mut Criterion) {
    let widths = widths();
    let mut group = c.benchmark_group("forward transform");
    for points in [1usize << 12, 1 << 16, 3 << 14, 15 << 12, 1 << 20, 1 << 22] {
        tune(&mut group, points);
        group.throughput(Throughput::Elements(points as u64));

        {
            let mut buf: Vec<u64> = limbs(points, 3).iter().map(|&l| l % <old::P1 as old::NTTPrime>::P).collect();
            let mut scratch = vec![0u64; old::ntt_scratch_len(points, old::Gates::SERIAL)];
            let tw = old::dyn_ntt_table(&old::DYN_NTT_CACHE_P1, points);
            group.bench_with_input(BenchmarkId::new("63-bit", points), &points, |bench, _| {
                bench.iter(|| {
                    // SAFETY: Montgomery<P> is a u64 by another name, and these are under P.
                    let buf: &mut [old::Montgomery<old::P1>] = unsafe { std::mem::transmute(&mut buf[..]) };
                    let scratch: &mut [old::Montgomery<old::P1>] = unsafe { std::mem::transmute(&mut scratch[..]) };
                    old::ntt::<old::P1, old::NTTForward>(black_box(buf), 1, &tw, scratch, old::Gates::SERIAL)
                })
            });
        }

        let p = <new::dev::P1 as new::dev::NTTPrime32>::P as u64;
        let mut buf: Vec<u32> = limbs(points, 3).iter().map(|&l| (l % p) as u32).collect();
        let tw = new::dev::dyn_ntt_table32::<new::dev::P1>(points);
        group.bench_with_input(BenchmarkId::new("30-bit, one lane", points), &points, |bench, _| {
            bench.iter(|| new::dev::ntt_one_lane::<new::dev::P1, new::dev::NTTForward>(black_box(&mut buf), &tw, &SERIAL))
        });
        for &lanes in &widths {
            let name = format!("30-bit, {}", lanes_name(lanes));
            group.bench_with_input(BenchmarkId::new(name, points), &points, |bench, _| {
                bench.iter(|| new::dev::transform32::<new::dev::P1, new::dev::NTTForward>(black_box(&mut buf), &tw, &SERIAL))
            });
        }
    }
    group.finish();
}

// Unbalanced carried `Product`s (`l >> s`): 1D overlap-add chunking against a single direct NTT.
fn unbalanced_products(c: &mut Criterion) {
    let mut group = c.benchmark_group("unbalanced product");
    let direct_t = SERIAL.with_chunk_from(None);
    let shapes = [
        (1usize << 14, 1usize << 10),
        (1 << 16, 1 << 12),
        (1 << 18, 1 << 14),
        (1 << 20, 1 << 14),
        (1 << 20, 1 << 16),
    ];
    for (l, s) in shapes {
        let (a, b) = (limbs(l, 1), limbs(s, 2));
        tune(&mut group, l + s);
        group.throughput(Throughput::Elements((l + s) as u64));
        let label = format!("{l}x{s}");

        let direct = new::Product::new(l, s, &direct_t).unwrap();
        let (mut out, mut scratch) = (vec![0u64; l + s], vec![0u64; direct.scratch_len()]);
        group.bench_with_input(BenchmarkId::new("direct", &label), &(l, s), |bench, _| {
            bench.iter(|| direct.mul(black_box(&a), black_box(&b), &mut out, &mut scratch))
        });

        let chunked = new::Product::new(l, s, &SERIAL).unwrap();
        let mut scratch = vec![0u64; chunked.scratch_len()];
        group.bench_with_input(BenchmarkId::new("chunked", &label), &(l, s), |bench, _| {
            bench.iter(|| chunked.mul(black_box(&a), black_box(&b), &mut out, &mut scratch))
        });
    }
    group.finish();
}

criterion_group!(benches, products, unbalanced_products, transforms);
criterion_main!(benches);
