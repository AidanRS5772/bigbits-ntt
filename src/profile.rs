//! Timings, not tests: where a product's time goes, phase by phase and layer by layer, in the
//! lanes this machine has and a lane at a time. Every one is ignored by `cargo test`:
//!
//!     cargo test --release profile_ -- --ignored --nocapture --test-threads=1
//!     cargo test --release profile_phases -- --ignored --nocapture          # one of them
//!
//! (On WebAssembly, with the runner and flags in CLAUDE.md.) A figure is the least of many
//! samples, so another process's noise mostly falls away, but not its use of the caches.
use super::convolution::{load, pointwise};
use super::crt::assemble;
use super::field::{by_arch, Lanes};
use super::size::NTT_MAX_TWOS;
use super::tests::lanes_in_use;
use super::transform::{
    core_2, double_layer, leaf, leaf_log, narrow_tail, single_layer, stage_stretch, Shared,
};
use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::time::Instant;

// How many calls of `f` a sample takes to pass `nanos`, found on warm code: a first call's
// time is its compiling under a WebAssembly engine and its page faults anywhere, and samples
// sized by it are a few microseconds long, which a clock that counts in microseconds cannot
// time.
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

// The least time of a call of `f`, in nanoseconds: enough calls a sample to pass two
// milliseconds, and samples until 40 are in or 0.3 s has gone (5 at the least).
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

// How fast this machine is running just now: a fixed piece of arithmetic no change to the crate
// touches, in nanoseconds. Printed at each profile's start and end, so that runs taken while
// something else has the processor can be told from runs that had it, and scaled.
fn control() {
    let mut x = 0x9e37_79b9u32;
    let t = best(|| {
        for i in 0..4096u32 {
            x = mod_mul(x | 1, i | 1, P1::P).wrapping_add(i);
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

// Each form this machine has, widest first, then a lane at a time.
fn each_width(mut f: impl FnMut(&str)) {
    let mut seen = Vec::new();
    for cap in [usize::MAX, 8, 4, 1] {
        // NTT_PROFILE_WIDEST=1 times the widest form alone.
        if std::env::var_os("NTT_PROFILE_WIDEST").is_some() && !seen.is_empty() {
            break;
        }
        set_ntt_lanes_cap(cap);
        if !seen.contains(&ntt_lanes()) {
            seen.push(ntt_lanes());
            f(lanes_in_use());
        }
    }
    set_ntt_lanes_cap(usize::MAX);
}

// Probes: one piece of the core in the machine's lanes, over the whole buffer.
#[inline(always)]
unsafe fn single_on<V: Lanes, P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], h: usize) {
    single_layer::<V, P, D>(buf.as_mut_ptr(), buf.len(), h, (w.as_ptr(), wp.as_ptr()))
}
#[inline(always)]
unsafe fn double_on<V: Lanes, P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], q: usize) {
    double_layer::<V, P, D>(buf.as_mut_ptr(), buf.len(), q, (w.as_ptr(), wp.as_ptr()))
}
// Every layer narrower than a vector, in the one pass the core gives them (the layer of two
// points alone, a lane at a time).
#[inline(always)]
unsafe fn tail_on<V: Lanes, P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32]) {
    let top = if V::N == 1 { 1 } else { V::N / 2 };
    narrow_tail::<V, P, D>(buf.as_mut_ptr(), buf.len(), top, (w.as_ptr(), wp.as_ptr()))
}
// Every block of `len` points to its end: the part of a transform that runs in the cache.
#[inline(always)]
unsafe fn leaves_on<V: Lanes, P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], len: usize) {
    let mut at = 0;
    while at < buf.len() {
        leaf::<V, P, D>(buf.as_mut_ptr().add(at), len, (w.as_ptr(), wp.as_ptr()));
        at += len;
    }
}
by_arch!(fn single<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], h: usize) => single_on);
by_arch!(fn double<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], q: usize) => double_on);
by_arch!(fn tail<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32]) => tail_on);
by_arch!(fn leaves<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], len: usize) => leaves_on);

// A product's phases on one prime, in nanoseconds a point, and what five primes and the CRT
// come to a limb of an operand (two points a limb).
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
            let tw = dyn_ntt_table::<P1>(n);
            let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
            let per = |t: f64| t / n as f64;
            let t_load = per(best(|| load::<P1>(black_box(&a), &mut res, usize::MAX)));
            load::<P1>(&b, &mut second, usize::MAX);
            let t_fwd = per(best(|| ntt::<P1, NTTForward>(black_box(&mut res), &tw, Gates::SERIAL)));
            ntt::<P1, NTTForward>(&mut second, &tw, Gates::SERIAL);
            let t_pw = per(best(|| pointwise::<P1>(black_box(&mut res), Some(&second), usize::MAX)));
            let t_bwd = per(best(|| ntt::<P1, NTTBackward>(black_box(&mut res), &tw, Gates::SERIAL)));
            let t_whole = per(best(|| ntt_convolution::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, Gates::SERIAL)));
            let t_sqr = per(best(|| ntt_sqr_convolution::<P1>(black_box(&a), &mut res, &tw, Gates::SERIAL)));
            let mut table = vec![0u64; n];
            let t_table = per(best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); }));

            let crt = crt_at(n, 5);
            let res5: Vec<&[u32]> = (0..5).map(|_| &res[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            let t_crt = per(best(|| crt.crt(black_box(&res5), &mut lo, &mut mid, &mut hi)));

            let sum = 2.0 * t_load + 2.0 * t_fwd + t_pw + t_bwd;
            let limb = 2.0 * (5.0 * t_whole + t_crt);
            println!("{n:>9} {t_load:>6.2} {t_fwd:>8.2} {t_pw:>8.2} {t_bwd:>8.2} {sum:>8.2} | {t_whole:>8.2} {t_sqr:>8.2} {t_table:>6.2} | {t_crt:>8.2} {limb:>6.1} {:>6.1}%",
                100.0 * t_crt / (5.0 * t_whole + t_crt));
        }
    });
    control();
}

// The core's layers one kind at a time, in nanoseconds a butterfly: in the first-level cache
// (2^12 points) and out of every cache (2^22), forward and backward.
#[test]
#[ignore]
fn profile_layers() {
    control();
    fn kinds<D: NTTDir>(n: usize, dir: &str) {
        let tw = dyn_ntt_table::<P1>(n);
        let (w, wp) = tw.core();
        let mut buf = narrow_points(n);
        let fly = |t: f64, layers: f64| t / (layers * n as f64 / 2.0);
        print!("{dir:>9} 2^{:<2}", n.trailing_zeros());
        let lanes = ntt_lanes().max(2);
        let mut h = n / 2;
        // The widest layer alone, then pairs down, the last wide layer alone, the narrow ones.
        print!("  single h={h}: {:.3}", fly(best(|| single::<P1, D>(black_box(&mut buf), w, wp, h)), 1.0));
        for q in [n / 4, n / 16, n / 64, 4 * lanes, lanes] {
            if q >= lanes && 4 * q <= n {
                print!("  double q={q}: {:.3}", fly(best(|| double::<P1, D>(black_box(&mut buf), w, wp, q)), 2.0));
            }
        }
        print!("  single h={lanes}: {:.3}", fly(best(|| single::<P1, D>(black_box(&mut buf), w, wp, lanes)), 1.0));
        // The layers under a vector, together: half-sizes lanes / 2 down to 1.
        h = (ntt_lanes() / 2).max(1);
        let under = (h.trailing_zeros() + 1) as f64;
        print!("  narrow tail h<={h}: {:.3}", fly(best(|| tail::<P1, D>(black_box(&mut buf), w, wp)), under));
        let whole = best(|| core_2::<P1, D>(black_box(&mut buf), w, wp));
        println!("  | whole core: {:.3} a butterfly, {:.2} a point", fly(whole, n.trailing_zeros() as f64), whole / n as f64);
    }
    fn stages<D: NTTDir>(dir: &str) {
        for (radix, n) in [(3usize, 3usize << 10), (3, 3 << 20), (5, 5 << 10), (5, 5 << 19)] {
            let tw = dyn_ntt_table::<P1>(n);
            let (w, wp) = tw.stage(radix, n);
            let mut buf = narrow_points(n);
            let t = best(|| stage_stretch::<P1, D>(Shared(black_box(&mut buf).as_mut_ptr()), n, radix, w, wp, 0, n / radix));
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

// The forward core by size: nanoseconds a point and a layer, how much of it is the leaves (the
// part done in the cache) and how much the passes above them, a pass.
#[test]
#[ignore]
fn profile_memory() {
    control();
    each_width(|name| {
        println!("\n== forward core by size, {name}");
        println!("{:>6} {:>10} {:>12} {:>12} {:>8} {:>14}", "points", "ns/point", "ns/pt/layer", "leaves/pt", "passes", "ns/pt a pass");
        for log in (6..=22).step_by(2).chain([13, 15, 21]) {
            let n = 1usize << log;
            let tw = dyn_ntt_table::<P1>(n);
            let (w, wp) = tw.core();
            let mut buf = narrow_points(n);
            let whole = best(|| core_2::<P1, NTTForward>(black_box(&mut buf), w, wp)) / n as f64;
            let leaf_log = leaf_log(log);
            let in_cache = best(|| leaves::<P1, NTTForward>(black_box(&mut buf), w, wp, 1 << leaf_log)) / n as f64;
            let passes = (log - leaf_log) / 2;
            let a_pass = if passes > 0 { (whole - in_cache) / passes as f64 } else { 0.0 };
            println!("  2^{log:<2} {whole:>10.3} {:>12.4} {in_cache:>12.3} {passes:>8} {a_pass:>14.3}", whole / log as f64);
        }
    });
    control();
}

// The tables: building them (the static path's, once a convolution a prime) against the
// convolution they are built for, and fetching them from the process's cache.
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
        let conv = best(|| ntt_convolution::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, Gates::SERIAL)) / n as f64;
        let fetch = best(|| { black_box(dyn_ntt_table::<P1>(black_box(n))); });
        println!("{n:>9} {build:>12.3} {conv:>14.3} {:>9.1}% {fetch:>16.1}", 100.0 * build / (build + conv));
    }
    control();
}

// The CRT: its digits (lane work) and the limbs made of them (scalar), a coefficient.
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
                let whole = best(|| crt.crt(black_box(&refs), &mut lo, &mut mid, &mut hi)) / n as f64;
                line += &format!("  {cnt} primes {whole:.2}");
                if cnt == 5 {
                    // The limbs alone, from digits already worked out; the digits are the rest.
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

// Small transforms, where what is not a butterfly shows: a convolution on tables built for it
// and on the cache's, in nanoseconds a point, and the two transforms' share.
#[test]
#[ignore]
fn profile_small() {
    control();
    each_width(|name| {
        println!("\n== small convolutions, {name}");
        println!("{:>7} {:>12} {:>12} {:>14} {:>14} {:>12}", "points", "whole ns", "ns/point", "fwd (slice)", "fwd (cached)", "table build");
        for n in [8usize, 15, 16, 30, 32, 48, 60, 64, 120, 128, 240, 256, 480, 512, 720, 960, 1024] {
            // Only P1's sizes.
            if super::field::size_parts(n).is_none() {
                continue;
            }
            let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
            let mut table = vec![0u64; n];
            let build = best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); });
            let tw = SliceNTTTwidles::<P1>::build(&mut table);
            let cached = dyn_ntt_table::<P1>(n);
            let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
            let whole = best(|| ntt_convolution::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, Gates::SERIAL));
            let fwd = best(|| ntt::<P1, NTTForward>(black_box(&mut res), &tw, Gates::SERIAL));
            let fwd_cached = best(|| ntt::<P1, NTTForward>(black_box(&mut res), &cached, Gates::SERIAL));
            println!("{n:>7} {whole:>12.1} {:>12.2} {fwd:>14.1} {fwd_cached:>14.1} {build:>12.1}", whole / n as f64);
        }
    });
    control();
}

// What the pool does for a convolution: its two forward transforms side by side, the blocks
// under a radix stage side by side, and five primes' convolutions side by side (the caller's
// split), each against one thread.
#[test]
#[ignore]
fn profile_threads() {
    control();
    println!("\n== threads ({} in the pool), {}", rayon::current_num_threads(), lanes_in_use());
    for n in [1usize << 14, 15 << 12, 1 << 18, 15 << 16, 1 << 22] {
        let (a, b) = (limbs(n / 2, 1), limbs(n / 2, 2));
        let tw = dyn_ntt_table::<P1>(n);
        let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
        let serial = best(|| ntt_convolution::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, Gates::SERIAL));
        let gated = best(|| ntt_convolution::<P1>(black_box(&a), &b, &mut res, &tw, &mut second, OPEN_GATES));

        let mut bufs = five_bufs(n);
        let five_serial = best(|| {
            for (res, second) in bufs.iter_mut() {
                ntt_convolution::<P1>(black_box(&a), &b, res, &tw, second, Gates::SERIAL);
            }
        });
        let five_wide = best(|| {
            rayon::scope(|s| {
                for (res, second) in bufs.iter_mut() {
                    let (a, b, tw) = (&a, &b, &tw);
                    s.spawn(move |_| ntt_convolution::<P1>(a, b, res, tw, second, Gates::SERIAL));
                }
            })
        });
        println!("{n:>9} points: one convolution {:.3} ms, with every gate open {:.3} ms ({:.2}x) | five in turn {:.3} ms, side by side {:.3} ms ({:.2}x)",
            serial / 1e6, gated / 1e6, serial / gated, five_serial / 1e6, five_wide / 1e6, five_serial / five_wide);
    }
    control();
}

// One prime's share of a product, by the prime's place in the pool: on the cache's tables, or
// on tables built for the call as the static path builds them.
struct Share<'a> {
    a: &'a [u64],
    b: &'a [u64],
    res: &'a mut [u32],
    second: &'a mut [u32],
    table: Option<&'a mut [u64]>,
}

impl NTTPrimeFn for Share<'_> {
    type Out = ();
    fn call<P: NTTPrime>(self) {
        let n = self.res.len();
        match self.table {
            Some(table) => {
                let tw = SliceNTTTwidles::<P>::build(&mut table[..n]);
                ntt_convolution::<P>(self.a, self.b, self.res, &tw, &mut self.second[..n], Gates::SERIAL)
            }
            None => {
                let tw = dyn_ntt_table::<P>(n);
                ntt_convolution::<P>(self.a, self.b, self.res, &tw, &mut self.second[..n], Gates::SERIAL)
            }
        }
    }
}

// A whole product of two operands of `l` limbs on one thread, as a caller runs it: the sizes
// `ntt_sizes` picks, a convolution a prime, the CRT. In nanoseconds.
fn product_time(l: usize, fresh_tables: bool) -> (f64, NttSizes) {
    let (a, b) = (limbs(l, 1), limbs(l, 2));
    let len = 2 * l - 1;
    let sizes = ntt_sizes(len, l).unwrap();
    let max = *sizes.sizes().iter().max().unwrap();
    let mut res: Vec<Vec<u32>> = sizes.sizes().iter().map(|&n| vec![0u32; n]).collect();
    let mut second = vec![0u32; max];
    let mut table = vec![0u64; if fresh_tables { max } else { 0 }];
    let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
    let crt = CRT.scaled(&sizes);
    let t = best(|| {
        for (&idx, res) in sizes.primes().iter().zip(res.iter_mut()) {
            let table = fresh_tables.then_some(&mut table[..]);
            with_ntt_prime(idx, Share { a: black_box(&a), b: &b, res, second: &mut second, table });
        }
        let mut refs: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
        for (slot, res) in refs.iter_mut().zip(&res) {
            *slot = res;
        }
        crt.crt(&refs[..sizes.cnt], &mut lo, &mut mid, &mut hi);
    });
    (t, sizes)
}

// Whole products by operand length, eight lengths an octave: on cached tables from 2^10 limbs
// to 2^20, and on tables built for each call (the static path) from 8 limbs to 2^10.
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

// Tables fetched where a caller fetches them: inside each prime's task on the pool. The first
// products at a size no thread has seen, one after another, then the settled time.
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

// Every gate open, the core's (where there is one) at a block worth a task.
const OPEN_GATES: Gates = Gates { par: 0, par_radix3: 0, par_radix5: 0, par_core: 1 << 14 };

// A result and a second buffer of n points for each of five primes.
fn five_bufs(n: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..5).map(|_| (vec![0u32; n], vec![0u32; n])).collect()
}

// Five primes' convolutions side by side on the pool, each fetching its tables in its task.
fn five_wide(a: &[u64], b: &[u64], bufs: &mut [(Vec<u32>, Vec<u32>)]) {
    rayon::scope(|s| {
        for (idx, (res, second)) in bufs.iter_mut().enumerate() {
            s.spawn(move |_| with_ntt_prime(idx, Share { a, b, res, second, table: None }));
        }
    })
}

// n narrow residues for each of `cnt` primes, no two primes' the same.
fn residues(n: usize, cnt: usize) -> Vec<Vec<u32>> {
    (0..cnt).map(|j| narrow_points(n + j)[..n].to_vec()).collect()
}

// The CRT of `cnt` primes whose transforms were all of n points.
fn crt_at(n: usize, cnt: usize) -> ScaledCrt {
    CRT.scaled(&NttSizes { cnt, primes: [0, 1, 2, 3, 4, 5], sizes: [n; 6] })
}

// One figure, for timing two builds of the crate in turn on the same machine at the same time
// (so that whatever else the machine is doing falls out of their ratio): NTT_ONE names it and
// NTT_N is its size, in points (limbs an operand for the products).
#[test]
#[ignore]
fn profile_one() {
    let kind = std::env::var("NTT_ONE").unwrap_or_default();
    let n: usize = std::env::var("NTT_N").ok().and_then(|n| n.parse().ok()).unwrap_or(4096);
    let (a, b) = (limbs((n / 2).max(1), 1), limbs((n / 2).max(1), 2));
    let (a, b) = (&a[..], &b[..]);
    let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
    let mut table = vec![0u64; n];
    let t = match kind.as_str() {
        "forward" => {
            let tw = dyn_ntt_table::<P1>(n);
            res.copy_from_slice(&narrow_points(n));
            best(|| ntt::<P1, NTTForward>(black_box(&mut res), &tw, Gates::SERIAL))
        }
        "backward" => {
            let tw = dyn_ntt_table::<P1>(n);
            res.copy_from_slice(&narrow_points(n));
            best(|| ntt::<P1, NTTBackward>(black_box(&mut res), &tw, Gates::SERIAL))
        }
        "convolution" => {
            let tw = dyn_ntt_table::<P1>(n);
            best(|| ntt_convolution::<P1>(black_box(a), b, &mut res, &tw, &mut second, Gates::SERIAL))
        }
        "gated" => {
            let tw = dyn_ntt_table::<P1>(n);
            best(|| ntt_convolution::<P1>(black_box(a), b, &mut res, &tw, &mut second, OPEN_GATES))
        }
        "slice_forward" => {
            let tw = SliceNTTTwidles::<P1>::build(&mut table);
            res.copy_from_slice(&narrow_points(n));
            best(|| ntt::<P1, NTTForward>(black_box(&mut res), &tw, Gates::SERIAL))
        }
        "build" => best(|| { black_box(SliceNTTTwidles::<P1>::build(black_box(&mut table))); }),
        "static_convolution" => best(|| {
            let tw = SliceNTTTwidles::<P1>::build(black_box(&mut table));
            ntt_convolution::<P1>(a, b, &mut res, &tw, &mut second, Gates::SERIAL)
        }),
        "crt5" | "crt6" => {
            let cnt = if kind == "crt5" { 5 } else { 6 };
            let crt = crt_at(n, cnt);
            let residues = residues(n, cnt);
            let refs: Vec<&[u32]> = residues.iter().map(|r| &r[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            best(|| crt.crt(black_box(&refs), &mut lo, &mut mid, &mut hi))
        }
        "product" => product_time(n, false).0,
        "static_product" => product_time(n, true).0,
        "five_wide" => {
            let mut bufs = five_bufs(n);
            best(|| five_wide(a, b, &mut bufs))
        }
        "cold_five_wide" => {
            // The same at a size nothing has built tables for: the first four products, the
            // tables' building among them, a product.
            let mut bufs = five_bufs(n);
            let start = Instant::now();
            for _ in 0..4 {
                five_wide(a, b, &mut bufs);
            }
            start.elapsed().as_nanos() as f64 / 4.0
        }
        // What a product of n limbs an operand does before its first transform.
        "setup" => best(|| {
            let sizes = ntt_sizes(black_box(2 * n - 1), n).unwrap();
            black_box(CRT.scaled(&sizes));
        }),
        other => panic!("NTT_ONE={other:?} names no figure"),
    };
    println!("\none {kind} {n} {t:.3}");
}

// What a convolution costs at every size, a point, for `size.rs` to choose sizes by: printed as
// the table it keeps (`NTT_COSTS`), in units of a 2^10-point convolution's cost a point over
// 1024. Every size is timed in each of many rounds and its least time kept, so that whatever
// else the machine is doing touches all sizes alike or is dropped.
#[test]
#[ignore]
fn profile_costs() {
    let rounds: usize = std::env::var("NTT_ROUNDS").ok().and_then(|r| r.parse().ok()).unwrap_or(16);
    // Every size from 2 points to 2^22 is timed.
    const TWOS: usize = 23;
    let timed = |i: usize, k: usize| (2..=1 << 22).contains(&(NTT_ODD_PARTS[i] << k));
    // One pair of operands and one pair of buffers, made once: a size's are their fronts. Made
    // for each size and round, a large size's timed call would also be the first to touch its
    // pages in every round but the first.
    let (a, b) = (limbs(1 << 21, 1), limbs(1 << 21, 2));
    let (mut res, mut second) = (vec![0u32; 1 << 22], vec![0u32; 1 << 22]);
    let mut least = [[f64::INFINITY; TWOS]; NTT_ODD_PARTS.len()];
    let mut reps = [[0usize; TWOS]; NTT_ODD_PARTS.len()];
    for round in 0..rounds {
        for (i, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
            for k in (0..TWOS).filter(|&k| timed(i, k)) {
                let n = odd << k;
                let (a, b) = (&a[..(n / 2).max(1)], &b[..(n / 2).max(1)]);
                let tw = dyn_ntt_table::<P1>(n);
                let (res, second) = (&mut res[..n], &mut second[..n]);
                let mut run = || ntt_convolution::<P1>(black_box(a), b, res, &tw, second, Gates::SERIAL);
                if round == 0 {
                    reps[i][k] = calibrate(&mut run, 1e6);
                }
                let start = Instant::now();
                for _ in 0..reps[i][k] {
                    run();
                }
                least[i][k] = least[i][k].min(start.elapsed().as_nanos() as f64 / (reps[i][k] * n) as f64);
            }
        }
    }
    let unit = least[0][10] / 1024.0;
    println!("\n== a convolution's cost a point by size, {} (1024 = a point of 2^10)", lanes_in_use());
    for (i, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
        // The sizes timed, then on at the slope of the last four of them; one point has none.
        let mut row: Vec<f64> = (0..TWOS).filter(|&k| timed(i, k)).map(|k| least[i][k] / unit).collect();
        if odd == 1 {
            row.insert(0, row[0]);
        }
        while row.len() <= NTT_MAX_TWOS {
            let n = row.len();
            row.push(row[n - 1] + (row[n - 1] - row[n - 5]) / 4.0);
        }
        let row: Vec<String> = row.iter().map(|c| format!("{c:.0}")).collect();
        println!("costs     [{}], // {odd} 2^k", row.join(", "));
    }
}
