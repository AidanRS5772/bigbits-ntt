//! Timings, not tests, all ignored by `cargo test`:
//! `cargo test --release profile_ -- --ignored --nocapture --test-threads=1`.
use super::convolution::{load32, pointwise32};
use super::crt::assemble;
use super::field::{by_arch, Lanes, Off};
use super::size::NTT_MAX_TWOS32;
use super::tests::lanes_in_use;
use super::transform::{
    core_2, double_layer, leaf, leaf_log, narrow_tail, single_layer, stage_stretch, Shared,
};
use super::{convolution::*, crt::*, field::*, size::*, transform::*, twiddles::*, *};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::sync::LazyLock;
use std::time::Instant;

pub(crate) fn env_or<T: std::str::FromStr>(name: &str, or: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}

fn env_list(name: &str, or: &[usize]) -> Vec<usize> {
    std::env::var(name).map_or(or.to_vec(), |list| list.split(',').map(|m| m.trim().parse().unwrap()).collect())
}

fn round(run: &mut impl FnMut(), first: bool, reps: &mut usize, nanos: f64) -> f64 {
    if first {
        *reps = calibrate(run, nanos);
    }
    let start = Instant::now();
    for _ in 0..*reps {
        run();
    }
    start.elapsed().as_nanos() as f64 / *reps as f64
}

fn calibrate(f: &mut impl FnMut(), nanos: f64) -> usize {
    f();
    let mut reps = 1usize;
    loop {
        let start = Instant::now();
        for _ in 0..reps {
            f();
        }
        let took = start.elapsed().as_nanos() as f64;
        if took >= nanos || reps >= 1 << 22 {
            return reps;
        }
        reps = ((reps as f64 * 1.2 * nanos / took.max(1.0)) as usize).clamp(2 * reps, 1 << 22);
    }
}

// The least time of a call in ns: samples of 2 ms until 40 are in or 0.3 s has gone (at least 5).
fn best(mut f: impl FnMut()) -> f64 {
    let reps = calibrate(&mut f, 2e6);
    let (mut least, mut samples) = (f64::INFINITY, 0);
    let start = Instant::now();
    while samples < 5 || (samples < 40 && start.elapsed().as_millis() < 300) {
        let sample = Instant::now();
        for _ in 0..reps {
            f();
        }
        least = least.min(sample.elapsed().as_nanos() as f64 / reps as f64);
        samples += 1;
    }
    least
}

// A fixed piece of arithmetic, to show how fast the machine runs now.
fn control() {
    let mut x = 0x9e37_79b9u32;
    let t = best(|| {
        for i in 0..4096u32 {
            x = mod_mul32(x | 1, i | 1, P1::P).wrapping_add(i);
        }
        black_box(x);
    });
    println!("\ncontrol {t:.1}");
}

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen()).collect()
}

fn narrow_points(n: usize) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(n as u64);
    (0..n).map(|_| rng.gen_range(0..2 * P1::P)).collect()
}

fn each_width(mut f: impl FnMut(&str)) {
    let mut seen = Vec::new();
    for cap in [usize::MAX, 8, 4, 1] {
        if std::env::var_os("NTT_PROFILE_WIDEST").is_some() && !seen.is_empty() {
            break;
        }
        cap_lanes(cap);
        if !seen.contains(&ntt_lanes()) {
            seen.push(ntt_lanes());
            f(lanes_in_use());
        }
    }
    cap_lanes(usize::MAX);
}

#[inline(always)]
unsafe fn single_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], h: usize) {
    single_layer::<V, P, D>(buf.as_mut_ptr(), buf.len(), h, (w.as_ptr(), wp.as_ptr()))
}
#[inline(always)]
unsafe fn double_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], q: usize) {
    double_layer::<V, P, D>(buf.as_mut_ptr(), buf.len(), q, (w.as_ptr(), wp.as_ptr()))
}
#[inline(always)]
unsafe fn tail_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32]) {
    let top = if V::N == 1 { 1 } else { V::N / 2 };
    narrow_tail::<V, P, D>(buf.as_mut_ptr(), buf.len(), top, (w.as_ptr(), wp.as_ptr()))
}
#[inline(always)]
unsafe fn leaves_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], len: usize) {
    let mut at = 0;
    while at < buf.len() {
        leaf::<V, P, D>(buf.as_mut_ptr().add(at), len, (w.as_ptr(), wp.as_ptr()));
        at += len;
    }
}
by_arch!(fn single<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], h: usize) => single_on);
by_arch!(fn double<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], q: usize) => double_on);
by_arch!(fn tail<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32]) => tail_on);
by_arch!(fn leaves<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], len: usize) => leaves_on);

// A product's phases on one prime, ns a point.
#[test]
#[ignore]
fn profile_phases() {
    control();
    let sizes = [
        1usize << 6, 1 << 8, 1 << 10, 3 << 10, 1 << 12, 5 << 10, 9 << 10, 15 << 10, 1 << 14, 1 << 16,
        3 << 16, 15 << 14, 1 << 18, 1 << 20, 15 << 18, 1 << 22,
    ];
    each_width(|name| {
        println!("\n== phases, {name}: ns a point (P1); the last columns ns a limb of one operand");
        println!("{:>9} {:>6} {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>6} | {:>8} {:>6} {:>7}",
            "points", "load", "forward", "pointw.", "backward", "sum", "whole", "square", "table", "crt x5", "/limb", "crt %");
        for n in sizes {
            let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
            let tw = dyn_ntt_table32::<P1>(n);
            let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
            let per = |t: f64| t / n as f64;
            let t_load = per(best(|| load32::<P1>(black_box(&a), &mut res, usize::MAX, 1)));
            load32::<P1>(&b, &mut second, usize::MAX, 1);
            let t_fwd = per(best(|| transform32::<P1, NTTForward>(black_box(&mut res), &tw, &SERIAL)));
            transform32::<P1, NTTForward>(&mut second, &tw, &SERIAL);
            let t_pw = per(best(|| pointwise32::<P1, Off>(black_box(&mut res), Some(&second), usize::MAX, 1)));
            let t_bwd = per(best(|| transform32::<P1, NTTBackward>(black_box(&mut res), &tw, &SERIAL)));
            let t_whole = per(best(|| ntt_convolution32::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, &SERIAL)));
            let t_sqr = per(best(|| ntt_sqr_convolution32::<P1>(black_box(&a), &mut res, &tw, &SERIAL)));
            let mut table = vec![0u64; n];
            let t_table = per(best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); }));

            let crt = crt_at(n, 5);
            let res5: Vec<&[u32]> = (0..5).map(|_| &res[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            let t_crt = per(best(|| crt.crt(black_box(&res5), &mut lo, &mut mid, &mut hi, &SERIAL)));

            let sum = 2.0 * t_load + 2.0 * t_fwd + t_pw + t_bwd;
            let limb = 2.0 * (5.0 * t_whole + t_crt);
            println!("{n:>9} {t_load:>6.2} {t_fwd:>8.2} {t_pw:>8.2} {t_bwd:>8.2} {sum:>8.2} | {t_whole:>8.2} {t_sqr:>8.2} {t_table:>6.2} | {t_crt:>8.2} {limb:>6.1} {:>6.1}%",
                100.0 * t_crt / (5.0 * t_whole + t_crt));
        }
    });
    control();
}

// The core's layers one kind at a time, ns a butterfly, in cache (2^12) and out (2^22).
#[test]
#[ignore]
fn profile_layers() {
    control();
    fn kinds<D: NTTDir>(n: usize, dir: &str) {
        let tw = dyn_ntt_table32::<P1>(n);
        let (w, wp) = tw.core();
        let mut buf = narrow_points(n);
        let fly = |t: f64, layers: f64| t / (layers * n as f64 / 2.0);
        print!("{dir:>9} 2^{:<2}", n.trailing_zeros());
        let lanes = ntt_lanes().max(2);
        let mut h = n / 2;
        print!("  single h={h}: {:.3}", fly(best(|| single::<P1, D>(black_box(&mut buf), w, wp, h)), 1.0));
        for q in [n / 4, n / 16, n / 64, 4 * lanes, lanes] {
            if q >= lanes && 4 * q <= n {
                print!("  double q={q}: {:.3}", fly(best(|| double::<P1, D>(black_box(&mut buf), w, wp, q)), 2.0));
            }
        }
        print!("  single h={lanes}: {:.3}", fly(best(|| single::<P1, D>(black_box(&mut buf), w, wp, lanes)), 1.0));
        h = (ntt_lanes() / 2).max(1);
        let under = (h.trailing_zeros() + 1) as f64;
        print!("  narrow tail h<={h}: {:.3}", fly(best(|| tail::<P1, D>(black_box(&mut buf), w, wp)), under));
        let whole = best(|| core_2::<P1, D>(black_box(&mut buf), w, wp, Knobs32::of(&SERIAL)));
        println!("  | whole core: {:.3} a butterfly, {:.2} a point", fly(whole, n.trailing_zeros() as f64), whole / n as f64);
    }
    fn stages<D: NTTDir>(dir: &str) {
        for (radix, n) in [(3usize, 3usize << 10), (3, 3 << 20), (5, 5 << 10), (5, 5 << 19)] {
            let tw = dyn_ntt_table32::<P1>(n);
            let (w, wp) = tw.stage(radix, n);
            let mut buf = narrow_points(n);
            let t = best(|| stage_stretch::<P1, D>(Shared(black_box(&mut buf).as_mut_ptr()), n, radix, w, wp, 0, n / radix, Knobs32::of(&SERIAL)));
            println!("{dir:>9} radix-{radix} stage of {n:>8} points: {:.3} ns a point", t / n as f64);
        }
    }
    each_width(|name| {
        println!("\n== layers, {name}: ns a butterfly");
        for n in [1usize << 12, 1 << 22] {
            kinds::<NTTForward>(n, "forward");
            kinds::<NTTBackward>(n, "backward");
        }
        stages::<NTTForward>("forward");
        stages::<NTTBackward>("backward");
    });
    control();
}

#[test]
#[ignore]
fn profile_memory() {
    control();
    each_width(|name| {
        println!("\n== forward core by size, {name}");
        println!("{:>6} {:>10} {:>12} {:>12} {:>8} {:>14}", "points", "ns/point", "ns/pt/layer", "leaves/pt", "passes", "ns/pt a pass");
        for log in (6..=22).step_by(2).chain([13, 15, 21]) {
            let n = 1usize << log;
            let tw = dyn_ntt_table32::<P1>(n);
            let (w, wp) = tw.core();
            let mut buf = narrow_points(n);
            let whole = best(|| core_2::<P1, NTTForward>(black_box(&mut buf), w, wp, Knobs32::of(&SERIAL))) / n as f64;
            let leaf_log = leaf_log(log, SERIAL.leaf_log());
            let in_cache = best(|| leaves::<P1, NTTForward>(black_box(&mut buf), w, wp, 1 << leaf_log)) / n as f64;
            let passes = (log - leaf_log) / 2;
            let a_pass = if passes > 0 { (whole - in_cache) / passes as f64 } else { 0.0 };
            println!("  2^{log:<2} {whole:>10.3} {:>12.4} {in_cache:>12.3} {passes:>8} {a_pass:>14.3}", whole / log as f64);
        }
    });
    control();
}

#[test]
#[ignore]
fn profile_tables() {
    control();
    println!("\n== tables (P1), {}", lanes_in_use());
    println!("{:>9} {:>12} {:>14} {:>10} {:>16}", "points", "build ns/pt", "convolve ns/pt", "build %", "cached fetch ns");
    for n in [1usize << 6, 15 << 4, 1 << 8, 15 << 6, 1 << 10, 1 << 12, 15 << 10, 1 << 16, 15 << 14, 1 << 20] {
        let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
        let mut table = vec![0u64; n];
        let build = best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); }) / n as f64;
        let tw = SliceNTTTwidles::<P1>::build(&mut table);
        let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
        let conv = best(|| ntt_convolution32::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, &SERIAL)) / n as f64;
        let fetch = best(|| { black_box(dyn_ntt_table32::<P1>(black_box(n))); });
        println!("{n:>9} {build:>12.3} {conv:>14.3} {:>9.1}% {fetch:>16.1}", 100.0 * build / (build + conv));
    }
    // The 60-bit tier's lent tables: a table a block, so sizes of one block and of many.
    println!("\n== tables (Q1), {}", lanes_in_use());
    println!("{:>9} {:>12} {:>14} {:>10} {:>16}", "points", "build ns/pt", "convolve ns/pt", "build %", "cached fetch ns");
    for n in [1usize << 10, 1 << 12, 15 << 10, 1 << 16, 7 << 14, 15 << 14, 135 << 11, 1 << 20] {
        let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
        let mut table = vec![0u64; 2 * n];
        let build = best(|| { black_box(SliceNTTTwidles64::<Q1>::build(black_box(&mut table))); }) / n as f64;
        let tw = SliceNTTTwidles64::<Q1>::build(&mut table);
        let (mut res, mut second) = (vec![0u64; n], vec![0u64; n]);
        let conv = best(|| ntt_convolution64::<Q1>(black_box(&a), &b, &mut res, &tw, &mut second, &SERIAL)) / n as f64;
        let fetch = best(|| { black_box(dyn_ntt_table64::<Q1>(black_box(n))); });
        println!("{n:>9} {build:>12.3} {conv:>14.3} {:>9.1}% {fetch:>16.1}", 100.0 * build / (build + conv));
    }
    control();
}

#[test]
#[ignore]
fn profile_crt() {
    control();
    each_width(|name| {
        println!("\n== CRT, {name}: ns a coefficient");
        for n in [1usize << 10, 1 << 16, 1 << 21] {
            let res = residues(n, 6);
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            let mut line = format!("{n:>9} coefficients:");
            for cnt in [5usize, 6] {
                let crt = crt_at(n, cnt);
                let refs: Vec<&[u32]> = res[..cnt].iter().map(|r| &r[..]).collect();
                let whole = best(|| crt.crt(black_box(&refs), &mut lo, &mut mid, &mut hi, &SERIAL)) / n as f64;
                line += &format!("  {cnt} primes {whole:.2}");
                if cnt == 5 {
                    let digits: Vec<[u32; 5]> = (0..n).map(|t| [0, 1, 2, 3, 4].map(|j| res[j][t] % NTT_POOL[j])).collect();
                    let limbs = best(|| {
                        for (t, x) in black_box(&digits).iter().enumerate() {
                            [lo[t], mid[t], hi[t]] = assemble::<5>(&crt, *x);
                        }
                    }) / n as f64;
                    line += &format!(" (digits {:.2}, limbs {limbs:.2})", whole - limbs);
                }
            }
            println!("{line}");
        }
    });
    control();
}

#[test]
#[ignore]
fn profile_small() {
    control();
    each_width(|name| {
        println!("\n== small convolutions, {name}");
        println!("{:>7} {:>12} {:>12} {:>14} {:>14} {:>12}", "points", "whole ns", "ns/point", "fwd (slice)", "fwd (cached)", "table build");
        for n in [8usize, 15, 16, 30, 32, 48, 60, 64, 120, 128, 240, 256, 480, 512, 720, 960, 1024] {
            if super::field::size_parts(n).is_none() {
                continue;
            }
            let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
            let mut table = vec![0u64; n];
            let build = best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); });
            let tw = SliceNTTTwidles::<P1>::build(&mut table);
            let cached = dyn_ntt_table32::<P1>(n);
            let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
            let whole = best(|| ntt_convolution32::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, &SERIAL));
            let fwd = best(|| transform32::<P1, NTTForward>(black_box(&mut res), &tw, &SERIAL));
            let fwd_cached = best(|| transform32::<P1, NTTForward>(black_box(&mut res), &cached, &SERIAL));
            println!("{n:>7} {whole:>12.1} {:>12.2} {fwd:>14.1} {fwd_cached:>14.1} {build:>12.1}", whole / n as f64);
        }
    });
    control();
}

#[test]
#[ignore]
fn profile_threads() {
    control();
    println!("\n== threads ({} in the pool), {}", rayon::current_num_threads(), lanes_in_use());
    for n in [1usize << 14, 15 << 12, 1 << 18, 15 << 16, 1 << 22] {
        let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
        let tw = dyn_ntt_table32::<P1>(n);
        let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
        let serial = best(|| ntt_convolution32::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, &SERIAL));
        let gated = best(|| ntt_convolution32::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, &OPEN));

        let mut bufs = five_bufs(n);
        let five_serial = best(|| {
            for (res, second) in bufs.iter_mut() {
                ntt_convolution32::<P1>(black_box(&a), &b, res, &tw, second, &SERIAL);
            }
        });
        let five_wide = best(|| {
            rayon::scope(|s| {
                for (res, second) in bufs.iter_mut() {
                    let (a, b, tw) = (&a, &b, &tw);
                    s.spawn(move |_| ntt_convolution32::<P1>(a, b, res, tw, second, &SERIAL));
                }
            })
        });
        println!("{n:>9} points: one convolution {:.3} ms, with every gate open {:.3} ms ({:.2}x) | five in turn {:.3} ms, side by side {:.3} ms ({:.2}x)",
            serial / 1e6, gated / 1e6, serial / gated, five_serial / 1e6, five_wide / 1e6, five_serial / five_wide);
    }
    control();
}

struct Share<'a> {
    a: &'a [u64],
    b: &'a [u64],
    res: &'a mut [u32],
    second: &'a mut [u32],
    table: Option<&'a mut [u64]>,
}

impl NTTPrimeFn for Share<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let n = self.res.len();
        match self.table {
            Some(table) => {
                let tw = SliceNTTTwidles::<P>::build(&mut table[..n]);
                ntt_convolution32::<P>(self.a, self.b, self.res, &tw, &mut self.second[..n], &SERIAL)
            }
            None => {
                let tw = dyn_ntt_table32::<P>(n);
                ntt_convolution32::<P>(self.a, self.b, self.res, &tw, &mut self.second[..n], &SERIAL)
            }
        }
    }
}

fn product_time(l: usize, fresh_tables: bool) -> (f64, NttSizes) {
    let (a, b) = (limbs(l, 1), limbs(l, 2));
    let len = 2 * l - 1;
    let sizes = ntt_sizes32(len, l).unwrap();
    let max = *sizes.sizes().iter().max().unwrap();
    let mut res: Vec<Vec<u32>> = sizes.sizes().iter().map(|&n| vec![0u32; n]).collect();
    let mut second = vec![0u32; max];
    let mut table = vec![0u64; if fresh_tables { max } else { 0 }];
    let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
    let crt = CRT32.scaled(&sizes);
    let t = best(|| {
        for (&idx, res) in sizes.primes().iter().zip(res.iter_mut()) {
            let table = fresh_tables.then_some(&mut table[..]);
            with_ntt_prime(idx, Share { a: black_box(&a), b: &b, res, second: &mut second, table });
        }
        let mut refs: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
        for (slot, res) in refs.iter_mut().zip(&res) {
            *slot = res;
        }
        crt.crt(&refs[..sizes.cnt], &mut lo, &mut mid, &mut hi, &SERIAL);
    });
    (t, sizes)
}

#[test]
#[ignore]
fn profile_sweep() {
    control();
    println!("\n== products by operand length, {}: one thread", lanes_in_use());
    for (kind, fresh, from, to) in [("static", true, 3, 10), ("cached", false, 10, 20)] {
        for step in 0..=8 * (to - from) {
            let l = 2f64.powf(from as f64 + step as f64 / 8.0).round() as usize;
            let (t, sizes) = product_time(l, fresh);
            let work: usize = sizes.sizes().iter().sum();
            println!("sweep {kind} {l:>8} limbs {:>9.2} ns/limb  {:>12.1} ns  {} primes, {:.3} of the product's length a prime, sizes {:?}",
                t / l as f64, t, sizes.cnt, work as f64 / (sizes.cnt * (2 * l - 1)) as f64, sizes.sizes());
        }
    }
    control();
}

#[test]
#[ignore]
fn profile_cache() {
    control();
    println!("\n== cold tables on the pool ({} threads), {}", rayon::current_num_threads(), lanes_in_use());
    for n in [5usize << 16, 1 << 19, 15 << 15] {
        let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
        let mut bufs = five_bufs(n);
        let mut product = || {
            let start = Instant::now();
            five_wide(&a, &b, &mut bufs);
            start.elapsed().as_nanos() as f64 / 1e6
        };
        let first: Vec<f64> = (0..12).map(|_| product()).collect();
        let settled = (0..12).map(|_| product()).fold(f64::INFINITY, f64::min);
        let line: Vec<String> = first.iter().map(|t| format!("{t:.2}")).collect();
        println!("cache {n:>8} points: first twelve products, ms: {}  | settled {settled:.2} ms | the twelve cost {:.2}x twelve settled",
            line.join(" "), first.iter().sum::<f64>() / (12.0 * settled));
    }
    control();
}

// Profiles run under the one-thread preset, and for the pool every call on it (or NTT_GATES=preset),
// then NTT_TUNE's fields: `name=number`, or `name=never` for a field that can be off.
fn tuned(mut tuning: Tuning) -> Tuning {
    for field in std::env::var("NTT_TUNE").unwrap_or_default().split(',').filter(|field| !field.is_empty()) {
        let (name, value) = field.split_once('=').unwrap_or_else(|| panic!("NTT_TUNE: {field:?} is not name=value"));
        let value = match value {
            "never" => None,
            number => Some(number.parse().unwrap_or_else(|_| panic!("NTT_TUNE: {value:?} is not a number or `never`"))),
        };
        tuning = tuning.with_any_named(name, value).unwrap_or_else(|| panic!("NTT_TUNE: {name:?} names no field of a tuning that takes {value:?}"));
    }
    tuning
}
static SERIAL: LazyLock<Tuning> = LazyLock::new(|| tuned(Tuning::preset(1)));
static OPEN: LazyLock<Tuning> = LazyLock::new(|| {
    if std::env::var("NTT_GATES").is_ok_and(|gates| gates == "preset") {
        return tuned(Tuning::preset(rayon::current_num_threads()));
    }
    tuned(Tuning::preset(1).with_pool_from(Some(0)).with_pool_from64(Some(0)).with_split_from(Some(1 << 14))).pooled()
});

fn five_bufs(n: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..5).map(|_| (vec![0u32; n], vec![0u32; n])).collect()
}

fn five_wide(a: &[u64], b: &[u64], bufs: &mut [(Vec<u32>, Vec<u32>)]) {
    rayon::scope(|s| {
        for (idx, (res, second)) in bufs.iter_mut().enumerate() {
            s.spawn(move |_| with_ntt_prime(idx, Share { a, b, res, second, table: None }));
        }
    })
}

fn residues(n: usize, cnt: usize) -> Vec<Vec<u32>> {
    (0..cnt).map(|j| narrow_points(n + j)[..n].to_vec()).collect()
}

fn crt_at(n: usize, cnt: usize) -> ScaledCrt32 {
    CRT32.scaled(&NttSizes { cnt, primes: [0, 1, 2, 3, 4, 5], sizes: [n; 6] })
}

// One figure for timing two builds in turn (`scripts/ab.py`): NTT_ONE names it, NTT_N sizes it.
#[test]
#[ignore]
fn profile_one() {
    let kind = std::env::var("NTT_ONE").unwrap_or_default();
    let n: usize = env_or("NTT_N", 4096);
    // NTT_LANES_CAP times a narrower form (1: a lane at a time).
    if let Some(cap) = std::env::var("NTT_LANES_CAP").ok().and_then(|cap| cap.parse().ok()) {
        cap_lanes(cap);
    }
    let gates = if std::env::var("NTT_GATED").is_ok() { &OPEN } else { &SERIAL };
    if let Some(t) = match kind.as_str() {
        "pool_sqr_carried" | "wide_sqr_carried" => Some({
            let a = limbs(n, 1);
            let tuning = if kind.starts_with("pool") { gates.with_wide(None) } else { gates.with_wide(Some(0)) };
            let product = Product::new(n, n, &tuning).unwrap();
            let mut scratch = vec![0u64; product.sqr_scratch_len()];
            let mut out = vec![0u64; 2 * n];
            best(|| {
                product.sqr(black_box(&a), &mut out, &mut scratch);
            })
        }),
        "unbalanced_carried" | "unbalanced_carried_gated" => Some({
            let m: usize = env_or("NTT_M", (n / 16).max(1));
            let (a, b) = (limbs(n, 1), limbs(m, 2));
            let tuning = if kind.ends_with("_gated") { *OPEN } else { *SERIAL };
            let product = Product::new(n, m, &tuning).unwrap();
            let mut scratch = vec![0u64; product.scratch_len()];
            let mut out = vec![0u64; n + m];
            best(|| {
                product.mul(black_box(&a), &b, &mut out, &mut scratch);
            })
        }),
        "lent_product" | "lent_product64" => Some({
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let tuning = if kind == "lent_product64" { gates.with_wide(Some(0)) } else { gates.with_wide(None) };
            let mut tables = vec![0u64; Product::table_len(n, n, &tuning).unwrap()];
            let scratch_len = Product::new_in(n, n, &mut tables, &tuning).unwrap().scratch_len();
            let mut scratch = vec![0u64; scratch_len];
            let mut out = vec![0u64; 2 * n];
            best(|| {
                let product = Product::new_in(n, n, black_box(&mut tables), &tuning).unwrap();
                product.mul(black_box(&a), &b, &mut out, &mut scratch);
            })
        }),
        #[cfg(feature = "wgpu")]
        "cold_device_product" => Some({
            assert!(super::gpu::adapter().is_some(), "no device to time");
            let tuning = SERIAL.with_device_from(Some(0));
            // Warm adapter, device, and pipelines at a small size first so the timed call measures
            // cold 30-bit twiddle setup and execution at `n`.
            let (wa, wb) = (limbs(64, 1), limbs(64, 2));
            let warm = Product::new(64, 64, &tuning).unwrap();
            let (mut wout, mut wscratch) = (vec![0u64; 128], vec![0u64; warm.scratch_len()]);
            let before_warm = super::gpu::PRODUCTS.get();
            warm.mul(&wa, &wb, &mut wout, &mut wscratch);
            assert!(super::gpu::PRODUCTS.get() > before_warm, "cold_device_product warmup declined on device");
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let mut out = vec![1u64; 2 * n];
            let mut scratch = vec![1u64; Product::new(n, n, &tuning).unwrap().scratch_len()];
            let before = super::gpu::PRODUCTS.get();
            let start = Instant::now();
            let product = Product::new(n, n, &tuning).unwrap();
            product.mul(black_box(&a), &b, &mut out, &mut scratch);
            let took = start.elapsed().as_nanos() as f64;
            black_box(&out);
            assert!(n == 0 || super::gpu::PRODUCTS.get() > before, "cold_device_product declined on device");
            took
        }),
        #[cfg(feature = "wgpu")]
        "device_unbalanced" => Some({
            assert!(super::gpu::adapter().is_some(), "no device to time");
            let m: usize = env_or("NTT_M", (n / 16).max(1));
            let (a, b) = (limbs(n, 1), limbs(m, 2));
            let tuning = SERIAL.with_device_from(Some(0));
            let product = Product::new(n, m, &tuning).unwrap();
            let (mut out, mut scratch) = (vec![0u64; n + m], vec![0u64; product.scratch_len()]);
            let before = super::gpu::PRODUCTS.get();
            let took = best(|| {
                product.mul(black_box(&a), &b, &mut out, &mut scratch);
            });
            assert!(n == 0 || m == 0 || super::gpu::PRODUCTS.get() > before, "device_unbalanced declined on device");
            took
        }),
        _ => None,
    } {
        println!("\none {kind} {n} {t:.3}");
        return;
    }
    let (a, b) = (limbs((n / 2).max(1), 1), limbs((n / 2).max(1), 2));
    let (a, b) = (&a[..], &b[..]);
    let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
    let mut table = vec![0u64; n];
    let t = match kind.as_str() {
        "forward64" | "backward64" | "reduced64" | "ntt_forward64" | "ntt_backward64" => {
            let tw = dyn_ntt_table64::<Q1>(n);
            let mut buf: Vec<u64> = limbs(n, 3).iter().map(|&l| l % Q1::P).collect();
            match kind.as_str() {
                "forward64" => best(|| transform64::<Q1, NTTForward>(black_box(&mut buf), &tw, gates, 16)),
                "backward64" => best(|| transform64::<Q1, NTTBackward>(black_box(&mut buf), &tw, gates, 16)),
                "ntt_forward64" => best(|| ntt64::<Q1, NTTForward>(black_box(&mut buf), &tw, gates)),
                "ntt_backward64" => best(|| ntt64::<Q1, NTTBackward>(black_box(&mut buf), &tw, gates)),
                _ => best(|| ntt64_reduced::<Q1, NTTForward>(black_box(&mut buf), &tw)),
            }
        }
        "convolution64" | "gated64" => {
            let tw = dyn_ntt_table64::<Q1>(n);
            let (mut res, mut second) = (vec![0u64; n], vec![0u64; n]);
            let gates = if kind == "gated64" { &OPEN } else { &SERIAL };
            best(|| ntt_convolution64::<Q1>(black_box(a), b, &mut res, &tw, &mut second, gates))
        }
        "product64" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let len = 2 * n - 1;
            let size = ntt_size64(len, n).unwrap();
            let tw = (dyn_ntt_table64::<Q1>(size), dyn_ntt_table64::<Q2>(size), dyn_ntt_table64::<Q3>(size));
            let mut res = [vec![0u64; size], vec![0u64; size], vec![0u64; size]];
            let mut second = vec![0u64; size];
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            let crt = CRT64.scaled(size);
            best(|| {
                ntt_convolution64::<Q1>(black_box(&a), &b, &mut res[0], &tw.0, &mut second, &SERIAL);
                ntt_convolution64::<Q2>(black_box(&a), &b, &mut res[1], &tw.1, &mut second, &SERIAL);
                ntt_convolution64::<Q3>(black_box(&a), &b, &mut res[2], &tw.2, &mut second, &SERIAL);
                crt.crt([&res[0], &res[1], &res[2]], &mut lo, &mut mid, &mut hi);
            })
        }
        "crt64" => {
            let crt = CRT64.scaled(ntt_size64(n, 1).unwrap());
            let res: Vec<Vec<u64>> = (0..3).map(|j| limbs(n, 5 + j).iter().map(|&l| l % (4 * NTT_PRIMES64[j as usize])).collect()).collect();
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            best(|| crt.crt([black_box(&res[0]), &res[1], &res[2]], &mut lo, &mut mid, &mut hi))
        }
        "tables64" => {
            let mut table = vec![[0u64; 2]; n];
            best(|| super::twiddles::fill_core64::<Q1>((0, 15), 0, black_box(&mut table)))
        }
        "pool_product" | "pool_product_gated" | "ntt_product" | "ntt_product_gated" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let len = 2 * n - 1;
            let tuning = if kind.ends_with("_gated") { *OPEN } else { *SERIAL };
            let tuning = if kind.starts_with("pool") { tuning.with_wide(None) } else { tuning };
            let mut scratch = vec![0u64; ntt_product_scratch_len(n, n, &tuning).unwrap()];
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            best(|| ntt_product(black_box(&a), Some(&b), &mut lo, &mut mid, &mut hi, &mut scratch, &tuning).unwrap())
        }
        "spectrum_forward" | "spectrum_term" | "spectrum_plain" | "spectrum_forward64" | "spectrum_term64" | "spectrum_plain64" => {
            let tuning = if std::env::var("NTT_GATED").is_ok() { *OPEN } else { *SERIAL };
            let plan = if kind.ends_with("64") { SpectrumPlan::cpu64(n, Bound::Signed(170), &tuning) } else { SpectrumPlan::cpu32(n, Bound::Signed(170), &tuning) }.unwrap();
            let w = plan.spectrum_len();
            let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
            let (mut xs, mut ys, mut sums) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            if kind.starts_with("spectrum_forward") {
                best(|| {
                    black_box(plan.forward(black_box(&a), &mut xs));
                })
            } else {
                let (x, y) = (plan.forward(&a, &mut xs), plan.forward(&b, &mut ys));
                let mut sum = plan.zeroed(&mut sums);
                sum.mul_add(&x, &y);
                let shift = if kind.starts_with("spectrum_term") { 64 * 7 + 3 } else { 0 };
                best(|| sum.mul_add_shifted(black_box(&x), &y, shift, Sign::Plus))
            }
        }
        // GPU spectra, each call waited for.
        #[cfg(feature = "wgpu")]
        "device_spectrum_forward" | "device_spectrum_term" | "device_spectrum_plain" | "device_spectrum_forward64" | "device_spectrum_term64" | "device_spectrum_plain64" => {
            assert!(super::gpu::adapter().is_some(), "no device to time");
            let plan = if kind.ends_with("64") { SpectrumPlan::gpu64(n, Bound::Signed(170), &SERIAL) } else { SpectrumPlan::gpu32(n, Bound::Signed(170), &SERIAL) }.unwrap();
            let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
            let (mut xs, mut ys, mut sums) = (plan.device_storage().unwrap(), plan.device_storage().unwrap(), plan.device_storage().unwrap());
            if kind.starts_with("device_spectrum_forward") {
                best(|| {
                    black_box(plan.forward(black_box(&a), &mut xs));
                    super::gpu::wait();
                })
            } else {
                let (x, y) = (plan.forward(&a, &mut xs), plan.forward(&b, &mut ys));
                let mut sum = plan.zeroed(&mut sums);
                sum.mul_add(&x, &y);
                let shift = if kind.starts_with("device_spectrum_term") { 64 * 7 + 3 } else { 0 };
                best(|| {
                    sum.mul_add_shifted(black_box(&x), &y, shift, Sign::Plus);
                    super::gpu::wait();
                })
            }
        }
        // A batch as BigBits runs one: three operands forward, six shifted signed terms, n coefficients
        // back.
        "spectrum_batch" | "spectrum_batch64" | "device_spectrum_batch" | "device_spectrum_batch64"
        | "spectrum_batch_fused" | "spectrum_batch_fused64" | "device_spectrum_batch_fused" | "device_spectrum_batch_fused64" => {
            let (device, wide, fused) = (kind.starts_with("device"), kind.ends_with("64"), kind.contains("_fused"));
            let (bound, tuning) = (Bound::Signed(170), if std::env::var("NTT_GATED").is_ok() { *OPEN } else { *SERIAL });
            let plan = match (device, wide) {
                (false, false) => SpectrumPlan::cpu32(n, bound, &tuning),
                (false, true) => SpectrumPlan::cpu64(n, bound, &tuning),
                (true, false) => SpectrumPlan::gpu32(n, bound, &tuning),
                (true, true) => SpectrumPlan::gpu64(n, bound, &tuning),
            }
            .unwrap();
            let x: Vec<Vec<u64>> = (0..3).map(|i| limbs(n / 3, i as u64 + 1)).collect();
            let terms = [(0, 1, 0), (1, 2, 64 * 5 + 1), (2, 0, 64 * 9 + 7), (0, 0, 64 * 3), (1, 1, 13), (2, 2, 64)];
            let mut out = [vec![0u64; n], vec![0u64; n], vec![0u64; n]];
            if device {
                return_device_batch(&plan, &x, &terms, fused, &mut out)
            } else {
                let w = plan.spectrum_len();
                let mut store = vec![0u64; 4 * w];
                best(|| {
                    let mut parts = store.chunks_exact_mut(w);
                    let mut next = || parts.next().unwrap();
                    let spectra = [plan.forward(&x[0], next()), plan.forward(&x[1], next()), plan.forward(&x[2], next())];
                    batch_terms(&plan, spectra, plan.zeroed(next()), &terms, fused, &mut out);
                })
            }
        }
        "pool_carried" | "pool_carried_gated" | "wide_carried" | "wide_carried_gated" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let tuning = if kind.ends_with("_gated") { *OPEN } else { *SERIAL };
            let tuning = if kind.starts_with("pool") { tuning.with_wide(None) } else { tuning.with_wide(Some(0)) };
            let product = Product::new(n, n, &tuning).unwrap();
            let mut scratch = vec![0u64; product.scratch_len()];
            let mut out = vec![0u64; 2 * n];
            best(|| {
                product.mul(black_box(&a), &b, &mut out, &mut scratch);
            })
        }
        // `ntt_product` then a caller's own carry pass, which `Product` saves.
        "pool_then_carry" | "pool_then_carry_gated" | "wide_then_carry" | "wide_then_carry_gated" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let len = 2 * n - 1;
            let tuning = if kind.ends_with("_gated") { *OPEN } else { *SERIAL };
            let tuning = if kind.starts_with("pool") { tuning.with_wide(None) } else { tuning.with_wide(Some(0)) };
            let mut scratch = vec![0u64; ntt_product_scratch_len(n, n, &tuning).unwrap()];
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            let mut out = vec![0u64; 2 * n];
            best(|| {
                ntt_product(black_box(&a), Some(&b), &mut lo, &mut mid, &mut hi, &mut scratch, &tuning).unwrap();
                let (mut next, mut after) = (0u64, 0u64);
                for k in 0..len {
                    let (limb, carry) = next.overflowing_add(lo[k]);
                    out[k] = limb;
                    let owed = after as u128 + mid[k] as u128 + carry as u128;
                    (next, after) = (owed as u64, hi[k] + (owed >> 64) as u64);
                }
                out[len] = next;
                black_box(after);
            })
        }
        #[cfg(feature = "wgpu")]
        "device_product" | "device_product64" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let len = 2 * n - 1;
            let tuning = SERIAL.with_device_from(Some(0));
            let tuning = if kind == "device_product64" { tuning.with_device_wide(Some(0)) } else { tuning };
            assert!(super::gpu::adapter().is_some(), "no device to time");
            let mut scratch = vec![0u64; ntt_product_scratch_len(n, n, &tuning).unwrap()];
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            best(|| ntt_product(black_box(&a), Some(&b), &mut lo, &mut mid, &mut hi, &mut scratch, &tuning).unwrap())
        }
        #[cfg(feature = "wgpu")]
        "device_carried" | "device_carried64" => {
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let tuning = SERIAL.with_device_from(Some(0));
            let tuning = if kind == "device_carried64" { tuning.with_device_wide(Some(0)) } else { tuning };
            assert!(super::gpu::adapter().is_some(), "no device to time");
            let product = Product::new(n, n, &tuning).unwrap();
            let (mut out, mut scratch) = (vec![0u64; 2 * n], vec![0u64; product.scratch_len()]);
            best(|| {
                product.mul(black_box(&a), &b, &mut out, &mut scratch);
            })
        }
        "wide_product" | "wide_product_gated" => {
            use super::convolution::{product_on, Out, Plan};
            let (a, b) = (limbs(n, 1), limbs(n, 2));
            let len = 2 * n - 1;
            let plan = Plan::Wide(ntt_size64(len, n).unwrap());
            let mut scratch = vec![0u64; 6 * ntt_size64(len, n).unwrap()];
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            let gates = if kind == "wide_product_gated" { &OPEN } else { &SERIAL };
            best(|| product_on(&plan, black_box(&a), Some(&b), Out::Split([&mut lo, &mut mid, &mut hi]), &mut scratch, gates))
        }
        // The 63-bit crate this replaced.
        #[cfg(not(target_arch = "wasm32"))]
        "old_forward" | "old_convolution" => {
            use bigbits_ntt_old as old;
            let tw = old::dyn_ntt_table(&old::DYN_NTT_CACHE_P1, n);
            let mut buf: Vec<u64> = limbs(n, 3).iter().map(|&l| l % <old::P1 as old::NTTPrime>::P).collect();
            let mut second = vec![0u64; n];
            let mut scratch = vec![0u64; old::ntt_convolution_scratch_len(n, old::Gates::SERIAL)];
            if kind == "old_forward" {
                best(|| {
                    // SAFETY: a Montgomery is its word.
                    let buf: &mut [old::Montgomery<old::P1>] = unsafe { std::mem::transmute(&mut buf[..]) };
                    let scratch: &mut [old::Montgomery<old::P1>] = unsafe { std::mem::transmute(&mut scratch[..]) };
                    old::ntt::<old::P1, old::NTTForward>(black_box(buf), 1, &tw, scratch, old::Gates::SERIAL)
                })
            } else {
                best(|| old::ntt_convolution::<old::P1>(black_box(a), b, &mut buf, &tw, &mut second, &mut scratch, old::Gates::SERIAL))
            }
        }
        "forward" => {
            let tw = dyn_ntt_table32::<P1>(n);
            res.copy_from_slice(&narrow_points(n));
            best(|| transform32::<P1, NTTForward>(black_box(&mut res), &tw, gates))
        }
        "backward" => {
            let tw = dyn_ntt_table32::<P1>(n);
            res.copy_from_slice(&narrow_points(n));
            best(|| transform32::<P1, NTTBackward>(black_box(&mut res), &tw, gates))
        }
        "order" | "order_back" => {
            if kind == "order" {
                best(|| ntt_natural_order(black_box(&mut res), gates))
            } else {
                best(|| ntt_transform_order(black_box(&mut res), gates))
            }
        }
        "spectrum" => {
            res.copy_from_slice(&narrow_points(n));
            best(|| {
                let read = NttSpectrum::new(black_box(&res));
                black_box((0..n).fold(0u32, |sum, k| sum ^ read[k]));
            })
        }
        "order64" | "order_back64" => {
            let mut buf = vec![0u64; n];
            if kind == "order64" {
                best(|| ntt_natural_order(black_box(&mut buf), gates))
            } else {
                best(|| ntt_transform_order(black_box(&mut buf), gates))
            }
        }
        "ntt_forward" | "ntt_backward" => {
            let tw = dyn_ntt_table32::<P1>(n);
            res.iter_mut().zip(narrow_points(n)).for_each(|(r, x)| *r = x % P1::P);
            if kind == "ntt_forward" {
                best(|| ntt32::<P1, NTTForward>(black_box(&mut res), &tw, gates))
            } else {
                best(|| ntt32::<P1, NTTBackward>(black_box(&mut res), &tw, gates))
            }
        }
        "convolution" => {
            let tw = dyn_ntt_table32::<P1>(n);
            best(|| ntt_convolution32::<P1>(black_box(a), b, &mut res, &tw, &mut second, &SERIAL))
        }
        "gated" => {
            let tw = dyn_ntt_table32::<P1>(n);
            best(|| ntt_convolution32::<P1>(black_box(a), b, &mut res, &tw, &mut second, &OPEN))
        }
        "slice_forward" => {
            let tw = SliceNTTTwidles::<P1>::build(&mut table);
            res.copy_from_slice(&narrow_points(n));
            best(|| transform32::<P1, NTTForward>(black_box(&mut res), &tw, &SERIAL))
        }
        "build" => best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); }),
        "static_convolution" => best(|| {
            let tw = SliceNTTTwidles::<P1>::build(black_box(&mut table));
            ntt_convolution32::<P1>(a, b, &mut res, &tw, &mut second, &SERIAL)
        }),
        "crt5" | "crt6" => {
            let cnt = if kind == "crt5" { 5 } else { 6 };
            let crt = crt_at(n, cnt);
            let residues = residues(n, cnt);
            let refs: Vec<&[u32]> = residues.iter().map(|r| &r[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            best(|| crt.crt(black_box(&refs), &mut lo, &mut mid, &mut hi, &SERIAL))
        }
        "crt5_carry" | "crt6_carry" => {
            let cnt = if kind == "crt5_carry" { 5 } else { 6 };
            let crt = crt_at(n, cnt);
            let residues = residues(n, cnt);
            let refs: Vec<&[u32]> = residues.iter().map(|r| &r[..]).collect();
            let mut out = vec![0u64; n];
            best(|| {
                let mut carry = Carry::default();
                crt.crt_into(black_box(&refs), n, [&mut out, &mut [], &mut []], &mut carry, &SERIAL);
                black_box(carry.tail());
            })
        }
        "crt64_carry" => {
            let crt = CRT64.scaled(ntt_size64(n, 1).unwrap());
            let res: Vec<Vec<u64>> = (0..3).map(|j| limbs(n, 5 + j).iter().map(|&l| l % (4 * NTT_PRIMES64[j as usize])).collect()).collect();
            let mut out = vec![0u64; n];
            best(|| {
                let mut carry = Carry::default();
                crt.crt_into([black_box(&res[0]), &res[1], &res[2]], n, [&mut out, &mut [], &mut []], &mut carry);
                black_box(carry.tail());
            })
        }
        "product" => product_time(n, false).0,
        "static_product" => product_time(n, true).0,
        "five_wide" => {
            let mut bufs = five_bufs(n);
            best(|| five_wide(a, b, &mut bufs))
        }
        "cold_five_wide" => {
            let mut bufs = five_bufs(n);
            let start = Instant::now();
            for _ in 0..4 {
                five_wide(a, b, &mut bufs);
            }
            start.elapsed().as_nanos() as f64 / 4.0
        }
        "setup" => best(|| {
            let sizes = ntt_sizes32(black_box(2 * n - 1), n).unwrap();
            black_box(CRT32.scaled(&sizes));
        }),
        other => panic!("NTT_ONE={other:?} names no figure"),
    };
    println!("\none {kind} {n} {t:.3}");
}

// A convolution's cost a point at every size, printed as `NTT_COSTS`: the least of many rounds.
#[test]
#[ignore]
fn profile_costs() {
    let rounds: usize = env_or("NTT_ROUNDS", 16);
    const TWOS: usize = 23;
    let timed = |i: usize, k: usize| (2..=1 << 22).contains(&(NTT_ODD_PARTS[i] << k));
    let (a, b) = (limbs(1 << 21, 1), limbs(1 << 21, 2));
    let (mut res, mut second) = (vec![0u32; 1 << 22], vec![0u32; 1 << 22]);
    let mut least = [[f64::INFINITY; TWOS]; NTT_ODD_PARTS.len()];
    let mut reps = [[0usize; TWOS]; NTT_ODD_PARTS.len()];
    for round in 0..rounds {
        for (i, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
            for k in (0..TWOS).filter(|&k| timed(i, k)) {
                let n = odd << k;
                let (a, b) = (&a[..(n / 2).max(1)], &b[..(n / 2).max(1)]);
                let (res, second) = (&mut res[..n], &mut second[..n]);
                // P1 has every odd part but 27, which P8 has.
                let time = if odd == 27 { cost_round::<P8> } else { cost_round::<P1> };
                least[i][k] = least[i][k].min(time(a, b, res, second, round == 0, &mut reps[i][k]) / n as f64);
            }
        }
    }
    let unit = least[0][10] / 1024.0;
    println!("\n== a convolution's cost a point by size, {} (1024 = a point of 2^10)", lanes_in_use());
    for (i, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
        let mut row: Vec<f64> = (0..TWOS).filter(|&k| timed(i, k)).map(|k| least[i][k] / unit).collect();
        if odd == 1 {
            row.insert(0, row[0]);
        }
        while row.len() <= NTT_MAX_TWOS32 {
            let n = row.len();
            row.push(row[n - 1] + (row[n - 1] - row[n - 5]) / 4.0);
        }
        let row: Vec<String> = row.iter().map(|c| format!("{c:.0}")).collect();
        println!("costs     [{}], // {odd} 2^k", row.join(", "));
    }
}

fn cost_round<P: NTTPrime32>(a: &[u64], b: &[u64], res: &mut [u32], second: &mut [u32], first: bool, reps: &mut usize) -> f64 {
    let tw = dyn_ntt_table32::<P>(res.len());
    let mut run = || ntt_convolution32::<P>(black_box(a), b, res, &tw, second, &SERIAL);
    round(&mut run, first, reps, 1e6)
}

// 60-bit products at each size of an octave and each above it (`NTT_FITS`, `NTT_STOPS`).
#[test]
#[ignore]
fn profile_sizes64() {
    use super::convolution::{product_on, Out, Plan};
    let (from, to, rounds) = (env_or("NTT_FROM", 6usize), env_or("NTT_TO", 18usize), env_or("NTT_ROUNDS", 9usize));
    let octave = env_list("NTT_OCTAVE", &[8, 9, 10, 12, 14, 15, 16]);
    let (fits_only, stops) = (env_list("NTT_FITS", &octave), env_list("NTT_STOPS", &[]));
    control();
    println!("\n== the 60-bit tier's products by size ({} threads in the pool), {} lanes", rayon::current_num_threads(), ntt_lanes64());
    for k in from..=to {
        let top = octave.iter().max().unwrap() << k;
        let (a, b) = (limbs(top / 2, 1), limbs(top / 2, 2));
        let mut scratch = vec![0u64; 6 * top];
        let (mut lo, mut mid, mut hi) = (vec![0u64; top], vec![0u64; top], vec![0u64; top]);
        for (i, &fits) in octave.iter().enumerate().filter(|(_, fits)| fits_only.contains(fits)) {
            let l = (fits << k) / 2;
            let len = 2 * l - 1;
            let end = octave[i + 1..].iter().position(|m| stops.contains(m)).map_or(octave.len(), |j| i + j + 2);
            let at = &octave[i..end];
            for (name, gates) in [("one thread", &SERIAL), ("gates open", &OPEN)] {
                let (mut least, mut reps) = (vec![f64::INFINITY; at.len()], vec![0usize; at.len()]);
                for round in 0..rounds {
                    for (j, &m) in at.iter().enumerate() {
                        let plan = Plan::Wide(m << k);
                        let mut run = || {
                            let limbs = [&mut lo[..len], &mut mid[..len], &mut hi[..len]];
                            product_on(&plan, black_box(&a[..l]), Some(&b[..l]), Out::Split(limbs), &mut scratch, gates)
                        };
                        least[j] = least[j].min(self::round(&mut run, round == 0, &mut reps[j], 2e6));
                    }
                }
                let row: Vec<String> =
                    at.iter().zip(&least).map(|(m, t)| format!("{m:>2}: {:>7.2} ({:.3})", t / l as f64, t / least[0])).collect();
                println!("sizes64 {fits:>2} 2^{k:<2} {l:>9} limbs, {name}, ns a limb at each multiple of 2^{k}: {}", row.join("  "));
            }
        }
    }
    control();
}

// The 60-bit network piece by piece, ns a point, by buffer length, on one thread and the pool.
#[test]
#[ignore]
fn profile_passes64() {
    use super::convolution::{load64, pointwise64};
    use super::transform::{probe_leaves64, probe_pass64};
    let logs = env_list("NTT_LOGS", &[12, 16, 20, 23]);
    control();
    println!("\n== the 60-bit tier's pieces, ns a point: one thread | {} threads", rayon::current_num_threads());
    for lg in logs {
        let n = 1usize << lg;
        let grain = (n / 64).max(1 << 12);
        let tw = dyn_ntt_table64::<Q1>(n);
        let roots = tw.core(0);
        let mut x: Vec<u64> = limbs(n, 3).iter().map(|&l| l % (2 * Q1::P)).collect();
        let report = |name: &str, serial: f64, pool: f64| {
            println!("passes64 2^{lg:<2} {name:<22} {:>7.3} | {:>7.3}  ({:.2}x)", serial / n as f64, pool / n as f64, serial / pool);
        };
        for kind in [
            "top8_fwd", "pass4_fwd_unit", "pass2_fwd", "pass4_fwd", "pass4_fwd_fold", "top8_bwd", "pass4_bwd_unit",
            "pass2_bwd", "pass4_bwd", "stage3_fwd_unit", "stage3_fwd", "stage3_bwd", "stage3_bwd_unit", "stage5_fwd_unit", "stage5_fwd", "stage5_bwd", "stage5_bwd_unit",
            "stage7_fwd_unit", "stage7_fwd", "stage7_bwd", "stage9_fwd_unit", "stage9_fwd", "stage9_bwd_unit", "stage9_bwd", "reduced",
        ] {
            let radix = match kind.get(..6) {
                Some("stage3") => 3,
                Some("stage5") => 5,
                Some("stage7") => 7,
                Some("stage9") => 9,
                _ => 1,
            };
            let x = &mut x[..n / radix * radix];
            let serial = best(|| probe_pass64::<Q1>(kind, black_box(x), roots, usize::MAX, &SERIAL));
            let pool = best(|| probe_pass64::<Q1>(kind, black_box(x), roots, grain, &SERIAL));
            report(kind, serial, pool);
        }
        for (name, len, inv) in [("leaves_fwd", 1 << 12, false), ("leaves_bwd", 1 << 12, true), ("leaves_fwd 2^10", 1 << 10, false)] {
            for (which, own) in [("own roots", true), ("cached roots", false)] {
                let serial = best(|| probe_leaves64::<Q1>(black_box(&mut x), roots, len, inv, own, false));
                let pool = best(|| probe_leaves64::<Q1>(black_box(&mut x), roots, len, inv, own, true));
                report(&format!("{name}, {which}"), serial, pool);
            }
        }
        let src = limbs(n, 1);
        for (name, takes) in [("load, under 4p", 4), ("load, under 2p", 2)] {
            let serial = best(|| load64::<Q1>(black_box(&src), &mut x, takes, usize::MAX, 1));
            let pool = best(|| load64::<Q1>(black_box(&src), &mut x, takes, grain, usize::MAX));
            report(name, serial, pool);
        }
        let b: Vec<u64> = limbs(n, 2).iter().map(|&l| l % (2 * Q1::P)).collect();
        let serial = best(|| pointwise64::<Q1>(black_box(&mut x), Some(&b), usize::MAX, 1));
        let pool = best(|| pointwise64::<Q1>(black_box(&mut x), Some(&b), grain, usize::MAX));
        report("pointwise", serial, pool);
        let serial = best(|| black_box(&mut x).fill(0));
        report("zero fill", serial, f64::NAN);
        let serial = best(|| black_box(&mut x).copy_from_slice(&b));
        report("copy", serial, f64::NAN);
    }
    control();
}

fn batch_terms(plan: &SpectrumPlan, spectra: [Spectrum; 3], mut sum: Spectrum, terms: &[(usize, usize, u64)], fused: bool, [lo, mid, hi]: &mut [Vec<u64>; 3]) {
    if fused {
        let list: Vec<_> = terms.iter().map(|&(a, b, shift)| (&spectra[a], &spectra[b], shift, Sign::Minus)).collect();
        sum.mul_add_terms(&list);
    } else {
        for &(a, b, shift) in terms {
            sum.mul_add_shifted(&spectra[a], &spectra[b], shift, Sign::Minus);
        }
    }
    plan.invert(sum, lo, mid, hi).unwrap();
}

#[cfg(feature = "wgpu")]
fn return_device_batch(plan: &SpectrumPlan, x: &[Vec<u64>], terms: &[(usize, usize, u64)], fused: bool, out: &mut [Vec<u64>; 3]) -> f64 {
    let mut stores: Vec<DeviceStorage> = (0..4).map(|_| plan.device_storage().unwrap()).collect();
    best(|| {
        let [s0, s1, s2, s3] = &mut stores[..] else { unreachable!() };
        let spectra = [plan.forward(&x[0], &mut *s0), plan.forward(&x[1], &mut *s1), plan.forward(&x[2], &mut *s2)];
        batch_terms(plan, spectra, plan.zeroed(&mut *s3), terms, fused, out);
    })
}

#[cfg(not(feature = "wgpu"))]
fn return_device_batch(_: &SpectrumPlan, _: &[Vec<u64>], _: &[(usize, usize, u64)], _: bool, _: &mut [Vec<u64>; 3]) -> f64 {
    unreachable!("a GPU plan without the `wgpu` feature")
}
