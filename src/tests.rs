//! The field, the tables, the transforms against the sums they stand for, each prime's
//! convolutions against the cyclic sum, the CRT and the size search on their own, and whole
//! products against schoolbook.
use super::convolution::{
    load, load_head, load_stretch_on, load_top, load_top_head, load_top_stretch_on, pointwise,
    pointwise_stretch_on,
};
use super::field::{factor_as, size_parts, Lanes, Lazy, Modulus, Reduce, Rounded};
use super::size::{all_sizes, POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};
use super::transform::{ntt_radix, pool_grain, stage_on, stage_stretch, stretches, Shared, LEAF_LOG, STAGE};
use super::twiddles::{factors_on, stages, NTTDir, CORE_FRONT};
use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// `$f::<P>(args)` for every prime of the pool.
macro_rules! each_prime {
    ($f:ident) => {
        each_prime!($f, (), ())
    };
    ($f:ident, $ty:ty, $args:expr) => {{
        struct Visit($ty);
        impl NTTPrimeFn for Visit {
            type Out = ();
            fn call<P: NTTPrime>(self) {
                $f::<P>(self.0)
            }
        }
        for idx in 0..NTT_POOL_CNT {
            with_ntt_prime(idx, Visit($args));
        }
    }};
}

#[test]
fn test_montgomery_helpers_mod_17() {
    // 2^32 is 1 mod 17, so a reduction there is the plain remainder.
    let p = 17u32;
    let p_inv = neg_inv_mod_2_32(p);
    assert_eq!(p.wrapping_mul(p_inv), u32::MAX);

    for t in [0u64, 1, 16, 17, 18, 255, 256, u32::MAX as u64, (17 << 32) - 1] {
        assert_eq!(reduce_mont(t, p, p_inv) as u64, t % p as u64);
    }

    for a in 0..p {
        for b in 0..p {
            assert_eq!(mul_reduce_mont(a, b, p, p_inv), (a * b) % p, "mul_reduce_mont({a}, {b})");
        }
    }

    assert_eq!(add_mod(5, 7, p), 12);
    assert_eq!(add_mod(10, 9, p), 2);
    assert_eq!(sub_mod(12, 5, p), 7);
    assert_eq!(sub_mod(5, 12, p), 10);
    assert_eq!(neg_mod(0, p), 0);
    assert_eq!(neg_mod(5, p), 12);
}

#[test]
fn test_ntt_const_arithmetic_helpers() {
    assert_eq!(exp_cnt(360), [3, 2, 1]);

    for &(a, b, p) in &[
        (123_456_789, 987_654_321, P1::P),
        (P2::P - 2, P2::P - 3, P2::P),
    ] {
        let expected = ((a as u64) * (b as u64) % (p as u64)) as u32;
        assert_eq!(mod_mul(a, b, p), expected, "mod_mul({a}, {b}, {p})");
    }
    assert_eq!(mod_pow(3, 0, P1::P), 1);
    assert_eq!(mod_pow(3, 20, P1::P), (3u64.pow(20) % P1::P as u64) as u32);
    assert_eq!(mod_pow(7, P3::P as u64 - 1, P3::P), 1);
}

#[test]
fn test_montgomery_public_arithmetic_paths() {
    let two = Montgomery::<P1>::to(2);
    let three = Montgomery::<P1>::to(3);

    assert!(two.clone() == two);
    assert_eq!((two + three).from(), 5);
    assert_eq!((three - two).from(), 1);
    assert_eq!((-three).from(), P1::P - 3);
    assert_eq!(two.pow(10).from(), 1024);
    assert_eq!(Montgomery::<P1>::fuse_mul_to(7, 9).from(), 63);
    // A whole limb goes in by its halves.
    assert_eq!(Montgomery::<P1>::to(u64::MAX).from() as u64, u64::MAX % P1::P as u64);

    let mut acc = two;
    acc += three;
    assert_eq!(acc.from(), 5);
    acc -= two;
    assert_eq!(acc.from(), 3);

    let mut res = vec![0u32; 4];
    acc_convolution::<P1, _>(&[2, 3], &[4, 5], &mut res, |a, b| {
        Montgomery::fuse_mul_to(a, b)
    });
    let mont: &[Montgomery<P1>] = unsafe { std::mem::transmute(&res[..]) };
    let got: Vec<u32> = mont.iter().map(|&m| m.from()).collect();
    assert_eq!(&got[..3], &[8, 22, 15]);
}

// Miller-Rabin on the bases that decide every 32-bit number.
fn is_prime(n: u32) -> bool {
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    [2u32, 7, 61].iter().all(|&a| {
        let mut x = mod_pow(a, d as u64, n);
        if x == 1 || x == n - 1 {
            return true;
        }
        (1..s).any(|_| {
            x = mod_mul(x, x, n);
            x == n - 1
        })
    })
}

// A pool prime is a prime between 2^29 and 2^30, its generator's powers are primitive roots of
// every size it has, and its butterflies' constants are the roots they are meant to be.
fn prime_is_sound<P: NTTPrime>(_: ()) {
    let p = P::P;
    assert!(is_prime(p), "{p} is not prime");
    assert!(p > 1 << 29 && p < 1 << 30);
    assert_eq!(NTT_POOL[P::IDX], p);
    assert_eq!(p.wrapping_mul(P::P_INV), u32::MAX);
    assert_eq!((p as u64 - 1) % P::MAX_SIZE, 0);

    let g = Montgomery::<P>::G;
    for (radix, exp) in NTT_RADIX.iter().zip(P::EXP) {
        if exp > 0 {
            // Its order holds every power of the radix in P - 1.
            assert!(g.pow((p as u64 - 1) / *radix as u64) != Montgomery::<P>::ONE);
        }
    }
    assert_eq!(g.pow(p as u64 - 1).from(), 1);

    let pow = |w: u32, e: u64| mod_pow(w, e, p);
    if P::EXP[1] > 0 {
        let g3 = Montgomery::<P>::W3;
        assert!(g3.w != 1 && pow(g3.w, 3) == 1);
        assert_eq!(g3.wp, factor(g3.w, p));
    }
    if P::EXP[2] > 0 {
        let g5 = Montgomery::<P>::G5.from();
        assert!(g5 != 1 && pow(g5, 5) == 1);
        let [al, be, ga, de] = Montgomery::<P>::W5.map(|k| k.w);
        assert_eq!(add_mod(al, ga, p), g5);
        assert_eq!(sub_mod(al, ga, p), pow(g5, 4));
        assert_eq!(add_mod(be, de, p), pow(g5, 2));
        assert_eq!(sub_mod(be, de, p), pow(g5, 3));
    }
}

#[test]
fn test_pool_primes_are_sound() {
    each_prime!(prime_is_sound);
    for i in 0..NTT_POOL_CNT {
        for j in 0..i {
            assert_ne!(NTT_POOL[i], NTT_POOL[j]);
        }
    }
}

// Lanes worth trying: the ends of each range the lazy forms name, and anything.
fn lane(rng: &mut StdRng, p: u32, bound: u32) -> u32 {
    match rng.gen_range(0..8) {
        0 => 0,
        1 => bound - 1,
        2 => (p - 1).min(bound - 1),
        3 => p.min(bound - 1),
        _ => rng.gen_range(0..bound),
    }
}

// Shoup's multiply for any lane, a limb's residue and the lazy Montgomery product: each is the
// value it stands for and inside its range.
fn lazy_forms_hold<P: NTTPrime>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let m = Modulus::<u32>::new::<P>();
    let r_inv = mod_pow(P::R, p as u64 - 2, p);
    for _ in 0..20_000 {
        let w = lane(&mut rng, p, p);
        let x = match rng.gen_range(0..4) {
            0 => u32::MAX,
            1 => lane(&mut rng, p, 4 * p),
            _ => rng.gen(),
        };
        let got = mul_shoup(x, w, shoup_pre(w, p), p);
        assert!(got < 2 * p, "mul_shoup({x}, {w}) leaves {got}");
        assert_eq!(got % p, mod_mul(x % p, w, p), "mul_shoup({x}, {w})");

        let limb: u64 = match rng.gen_range(0..4) {
            0 => u64::MAX,
            1 => rng.gen::<u32>() as u64,
            _ => rng.gen(),
        };
        let got = limb_residue::<P>(limb);
        assert!(got < 2 * p);
        assert_eq!(got as u64 % p as u64, limb % p as u64, "limb_residue({limb})");

        let (a, b) = (lane(&mut rng, p, 2 * p), lane(&mut rng, p, 2 * p));
        let got = Lazy::pointwise::<u32>(a, b, P::P_INV.wrapping_neg(), &m);
        assert!(got > 0 && got < 2 * p, "the lazy pointwise product of {a} and {b} leaves {got}");
        assert_eq!(got % p, mod_mul(mod_mul(a % p, b % p, p), r_inv, p), "the lazy pointwise product of {a} and {b}");
    }
}

// A policy's products and butterflies a lane at a time: each the value it stands for, inside
// the range it promises, from operands at the ends of the ranges it takes. Both policies on
// every target, whichever one the target runs.
fn policy_holds<R: Reduce, P: NTTPrime>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let m = Modulus::<u32>::new::<P>();
    let times = |x: u32, w: u32| mod_mul(x % p, w, p);
    let r_inv = mod_pow(P::R, p as u64 - 2, p);
    for _ in 0..20_000 {
        let w = lane(&mut rng, p, p);
        let f = factor_as(R::ROUNDED, w, p);
        let (a, b) = (lane(&mut rng, p, 2 * p), lane(&mut rng, p, 2 * p));
        let (x, y) = (lane(&mut rng, p, 4 * p), lane(&mut rng, p, 4 * p));

        let got = R::pointwise(a, b, P::P_INV.wrapping_neg(), &m);
        assert!(got < 4 * p, "pointwise({a}, {b}) leaves {got}");
        assert_eq!(got % p, mod_mul(mod_mul(a % p, b % p, p), r_inv, p), "pointwise({a}, {b})");

        let got = R::mul_diff(a, b, w, f, &m);
        assert!(got < 2 * p, "mul_diff({a}, {b}, {w}) leaves {got}");
        assert_eq!(got % p, times(sub_mod(a % p, b % p, p), w), "mul_diff({a}, {b}, {w})");
        let got = R::mul_sum(a, b, w, f, &m);
        assert!(got < 2 * p, "mul_sum({a}, {b}, {w}) leaves {got}");
        assert_eq!(got % p, times(add_mod(a % p, b % p, p), w), "mul_sum({a}, {b}, {w})");
        let got = R::mul_wide(x, w, f, &m);
        assert!(got < 2 * p, "mul_wide({x}, {w}) leaves {got}");
        assert_eq!(got % p, times(x, w), "mul_wide({x}, {w})");

        // The CRT's step: a narrow sum less a digit (anything under 2^31) times a constant.
        let digit = lane(&mut rng, p, 1 << 31);
        let got = R::sub_mul(a, digit, w, f, &m);
        assert!(got < 4 * p, "sub_mul({a}, {digit}, {w}) leaves {got}");
        assert_eq!(got % p, sub_mod(a % p, times(digit, w), p), "sub_mul({a}, {digit}, {w})");

        let (s, t) = R::gs(a, b, w, f, &m);
        assert!(s < 2 * p && t < 2 * p, "gs({a}, {b}, {w}) leaves ({s}, {t})");
        assert_eq!(s % p, add_mod(a % p, b % p, p));
        assert_eq!(t % p, times(sub_mod(a % p, b % p, p), w));
        let (s, t) = R::ct(x, y, w, f, &m);
        assert!(s < 4 * p && t < 4 * p, "ct({x}, {y}, {w}) leaves ({s}, {t})");
        assert_eq!(s % p, add_mod(x % p, times(y, w), p), "ct({x}, {y}, {w})");
        assert_eq!(t % p, sub_mod(x % p, times(y, w), p), "ct({x}, {y}, {w})");

        // The rounded multiply on its own: signed, inside (-p, p), for any lane read as signed.
        let d: u32 = rng.gen();
        let got = mul_rounded(d, w, rounded_pre(w, p), p) as i32 as i64;
        assert!(got.abs() < p as i64, "mul_rounded({d}, {w}) leaves {got}");
        assert_eq!(got.rem_euclid(p as i64), (d as i32 as i64 * w as i64).rem_euclid(p as i64));
    }
}

#[test]
fn test_lazy_forms_hold_their_values_and_ranges() {
    each_prime!(lazy_forms_hold, u64, 0x1a2f);
    fn both<P: NTTPrime>(seed: u64) {
        policy_holds::<Lazy, P>(seed);
        policy_holds::<Rounded, P>(seed);
    }
    each_prime!(both, u64, 0x90f1);
}

// Every size P has up to `max` points: 1, 3, 5, 9 or 15 times a power of two, as P - 1 allows.
fn sizes_of<P: NTTPrime>(max: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    for odd in NTT_ODD_PARTS {
        if !odd_part_fits(odd, P::EXP) {
            continue;
        }
        for k in 0..=P::EXP[0] {
            if odd << k > max {
                break;
            }
            sizes.push(odd << k);
        }
    }
    sizes.sort_unstable();
    sizes
}

// Where the forward transform leaves each frequency: a stage of radix r puts the frequencies
// that are i mod r in its block i, in the order of the transform under it.
fn spectrum_order(n: usize) -> Vec<usize> {
    if n == 1 {
        return vec![0];
    }
    let r = ntt_radix(n);
    let sub = spectrum_order(n / r);
    (0..r)
        .flat_map(|i| sub.iter().map(move |&q| i + r * q))
        .collect()
}

// Both transforms against the sum they stand for, sum of x[j] w^(j k), at every size P has to
// 600 points: forward from order into the spectrum's order, backward from that order back.
// The values run to the top of each direction's range, where a missing correction would wrap,
// and every step's bound is asserted in a debug build.
fn transforms_match<P: NTTPrime>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    for n in sizes_of::<P>(600) {
        let w = Montgomery::<P>::G.pow((p as u64 - 1) / n as u64).from();
        let mut pw = vec![1u32; n];
        for i in 1..n {
            pw[i] = mod_mul(pw[i - 1], w, p);
        }
        let dft = |x: &[u32]| -> Vec<u32> {
            (0..n)
                .map(|k| {
                    x.iter().enumerate().fold(0, |acc, (j, &x)| {
                        add_mod(acc, mod_mul(x % p, pw[j * k % n], p), p)
                    })
                })
                .collect()
        };
        let order = spectrum_order(n);
        let mut table = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);

        for case in 0..3 {
            let top = |bound: u32, rng: &mut StdRng| match case {
                0 => bound - 1,
                _ => lane(rng, p, bound),
            };

            let x: Vec<u32> = (0..n).map(|_| top(2 * p, &mut rng)).collect();
            let want = dft(&x);
            let mut got = x.clone();
            ntt::<P, NTTForward>(&mut got, &tw, Gates::SERIAL);
            for (at, &k) in order.iter().enumerate() {
                assert!(got[at] < 2 * p, "forward at {n} points leaves {} at {at}", got[at]);
                assert_eq!(got[at] % p, want[k], "forward at {n} points, frequency {k}");
            }

            let x: Vec<u32> = (0..n).map(|_| top(4 * p, &mut rng)).collect();
            let want = dft(&x);
            let mut got: Vec<u32> = order.iter().map(|&k| x[k]).collect();
            ntt::<P, NTTBackward>(&mut got, &tw, Gates::SERIAL);
            for j in 0..n {
                assert!(got[j] < 4 * p, "backward at {n} points leaves {} at {j}", got[j]);
                assert_eq!(got[j] % p, want[j], "backward at {n} points, point {j}");
            }
        }
    }
}

#[test]
fn test_transforms_match_the_sums() {
    each_prime!(transforms_match, u64, 0xd1f);
}

// A vector form of the lanes' arithmetic against a lane on its own, at the lanes' ends and at
// random. With `rounding`, the rounding high multiply too, on the forms that have it.
fn lanes_agree_with<V: Lanes>(name: &str, rounding: bool) {
    let mut rng = StdRng::seed_from_u64(0x1a9e5);
    let lane = |rng: &mut StdRng| match rng.gen_range(0..8) {
        0 => 0,
        1 => u32::MAX,
        2 => 1 << 31,
        3 => (1 << 31) - 1,
        _ => rng.gen(),
    };
    for _ in 0..5_000 {
        let a: Vec<u32> = (0..V::N).map(|_| lane(&mut rng)).collect();
        let b: Vec<u32> = (0..V::N).map(|_| lane(&mut rng)).collect();
        let (va, vb) = unsafe { (V::load(a.as_ptr()), V::load(b.as_ptr())) };
        let check = |got: V, want: fn(u32, u32) -> u32, op: &str| {
            let mut out = vec![0u32; V::N];
            unsafe { got.store(out.as_mut_ptr()) };
            for i in 0..V::N {
                assert_eq!(out[i], want(a[i], b[i]), "{name} {op}({}, {}), lane {i}", a[i], b[i]);
            }
        };
        check(va, |a, _| a, "load");
        check(va.vadd(vb), u32::wrapping_add, "vadd");
        check(va.vsub(vb), u32::wrapping_sub, "vsub");
        check(va.vmin(vb), Ord::min, "vmin");
        check(va.mul_lo(vb), u32::wrapping_mul, "mul_lo");
        check(va.mul_hi(vb), |a, b| ((a as u64 * b as u64) >> 32) as u32, "mul_hi");
        if rounding {
            let doubled = |a: u32, b: u32| ((a as i32 as i64 * b as i32 as i64) >> 31).min(i32::MAX as i64) as u32;
            check(va.mul_hi_dbl(vb), doubled, "mul_hi_dbl");
            check(va.half_sub(vb), |a, b| ((a as i32 as i64 - b as i32 as i64) >> 1) as u32, "half_sub");
            // The second operand a factor, which is under 2^31.
            let b: Vec<u32> = b.iter().map(|&b| b >> 1).collect();
            let vb = unsafe { V::load(b.as_ptr()) };
            let mut out = vec![0u32; V::N];
            unsafe { va.mul_hi_rd(vb).store(out.as_mut_ptr()) };
            for i in 0..V::N {
                let want = ((a[i] as i32 as i64 * b[i] as i64 + (1 << 30)) >> 31) as u32;
                assert_eq!(out[i], want, "{name} mul_hi_rd({}, {}), lane {i}", a[i], b[i]);
            }
        }

        let limbs: Vec<u64> = (0..V::N).map(|i| (b[i] as u64) << 32 | a[i] as u64).collect();
        let (lo, hi) = unsafe { V::load_limbs(limbs.as_ptr()) };
        check(lo, |a, _| a, "load_limbs' low halves");
        check(hi, |_, b| b, "load_limbs' high halves");
        let mut turned = vec![0u32; V::N];
        unsafe { va.reverse().store(turned.as_mut_ptr()) };
        assert!(turned.iter().rev().eq(a.iter()), "{name} reverse");

        let mut splat = vec![0u32; V::N];
        unsafe { V::splat(a[0]).store(splat.as_mut_ptr()) };
        assert!(splat.iter().all(|&s| s == a[0]), "{name} splat");
        let max = *a.iter().max().unwrap();
        assert!(!va.all_lt(max), "{name} all_lt");
        assert_eq!(va.all_lt(max.wrapping_add(1)), max != u32::MAX, "{name} all_lt");
    }
}

// A vector form's shuffles for the narrow layers: `split` leaves each block's first half in one
// vector and its second half in the other, lane for lane, and `join` puts them back.
fn narrow_shuffles_agree<V: Lanes>(name: &str) {
    for h in [1usize, 2, 4, 8].into_iter().filter(|&h| h < V::N) {
        let points: Vec<u32> = (0..2 * V::N as u32).collect();
        let (a, b) = unsafe { (V::load(points.as_ptr()), V::load(points.as_ptr().add(V::N))) };
        let (x, y) = match h {
            1 => V::split::<1>(a, b),
            2 => V::split::<2>(a, b),
            4 => V::split::<4>(a, b),
            _ => V::split::<8>(a, b),
        };
        let (mut first, mut second) = (vec![0u32; V::N], vec![0u32; V::N]);
        unsafe { (x.store(first.as_mut_ptr()), y.store(second.as_mut_ptr())) };
        let mut seen = first.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), V::N, "{name} split::<{h}> repeats a point");
        for (&f, &s) in first.iter().zip(&second) {
            assert!((f as usize) % (2 * h) < h, "{name} split::<{h}> takes point {f} for a first half");
            assert_eq!(s as usize, f as usize + h, "{name} split::<{h}> pairs {f} with {s}");
        }
        let (a, b) = match h {
            1 => V::join::<1>(x, y),
            2 => V::join::<2>(x, y),
            4 => V::join::<4>(x, y),
            _ => V::join::<8>(x, y),
        };
        let mut back = vec![0u32; 2 * V::N];
        unsafe { (a.store(back.as_mut_ptr()), b.store(back.as_mut_ptr().add(V::N))) };
        assert_eq!(back, points, "{name} join::<{h}>");
    }
}

// The lanes `by_arch!` picks on this machine.
pub(super) fn lanes_in_use() -> &'static str {
    match ntt_lanes() {
        16 => "AVX-512",
        8 => "AVX2",
        4 if cfg!(target_arch = "aarch64") => "NEON",
        4 => "WebAssembly SIMD",
        _ => "one lane",
    }
}

// The tables the one-permute shuffles go by, against what a split and a join are: for every
// width there is and every half-size under it.
#[test]
fn test_shuffle_tables() {
    fn check<const N: usize>() {
        for h in [1usize, 2, 4, 8].into_iter().filter(|&h| h < N) {
            let [first, second] = super::field::split_lanes::<N>(h);
            let mut seen = vec![false; 2 * N];
            for (&f, &s) in first.iter().zip(&second) {
                assert!((f as usize) % (2 * h) < h && s as usize == f as usize + h);
                assert!(!seen[f as usize] && !seen[s as usize]);
                (seen[f as usize], seen[s as usize]) = (true, true);
            }
            assert!(seen.iter().all(|&s| s) && first.windows(2).all(|w| w[0] < w[1]));
            // A join after a split puts every point back: point i of the two vectors comes from
            // the lane its table names, which the split filled from point i.
            let halves: Vec<u32> = first.iter().chain(&second).copied().collect();
            let [a, b] = super::field::join_lanes::<N>(h);
            for (point, &from) in a.iter().chain(&b).enumerate() {
                assert_eq!(halves[from as usize] as usize, point, "{N} lanes, half-size {h}");
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
}

#[test]
fn test_vector_lanes_agree_with_one() {
    lanes_agree_with::<u32>("u32", true);
    narrow_shuffles_agree::<u32>("u32");
    #[cfg(target_arch = "aarch64")]
    {
        lanes_agree_with::<super::field::Neon>("NEON", true);
        narrow_shuffles_agree::<super::field::Neon>("NEON");
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            lanes_agree_with::<super::field::Avx2>("AVX2", false);
            narrow_shuffles_agree::<super::field::Avx2>("AVX2");
        } else {
            // Run with the feature (under Rosetta, ROSETTA_ADVERTISE_AVX=1) to check these.
            println!("AVX2 lanes NOT checked: this CPU reports no AVX2");
        }
        if std::is_x86_feature_detected!("avx512f") {
            lanes_agree_with::<super::field::Avx512>("AVX-512", false);
            narrow_shuffles_agree::<super::field::Avx512>("AVX-512");
        } else {
            println!("AVX-512 lanes NOT checked: this CPU reports no AVX-512F");
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        lanes_agree_with::<super::field::Wasm>("WebAssembly SIMD", false);
        narrow_shuffles_agree::<super::field::Wasm>("WebAssembly SIMD");
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    println!("WebAssembly SIMD lanes NOT checked: built without simd128");
    println!("kernels run on: {}", lanes_in_use());
}

// An operand's load a lane at a time: its head, then the other limbs by the one-lane kernel.
fn load_one_lane<P: NTTPrime>(src: &[u64], dst: &mut [u32]) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: as `load` has it.
        unsafe {
            let last = Shared(dst.as_mut_ptr().add(dst.len() - 1));
            load_stretch_on::<u32, P>(rest, last, 0, rest.len());
        }
    }
}

// The load fused with the widest layer, a lane at a time.
fn load_top_one_lane<P: NTTPrime>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32]) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    // SAFETY: as `load_top` has it.
    unsafe { load_top_stretch_on::<u32, P>(rest, dst, h, w, wp, 0, rest.len()) };
}

// A radix stage's butterflies over `x` in stretches of `grain`, against the stage whole a lane
// at a time.
fn stage_stretches_agree<P: NTTPrime, D: NTTDir>(x: &[u32], radix: usize, w: &[u32], wp: &[u32], grain: usize) {
    let n = x.len();
    let (mut got, mut want) = (x.to_vec(), x.to_vec());
    let at = Shared(got.as_mut_ptr());
    stretches(n / radix, grain, &|from, to| stage_stretch::<P, D>(at, n, radix, w, wp, from, to));
    // SAFETY: the stage's tables, for a transform of this length.
    unsafe { stage_on::<u32, P, D>(&mut want, radix, w, wp) };
    assert!(got == want, "radix-{radix} stage of {n} points in stretches of {grain} on {}", lanes_in_use());
}

// The kernels as this machine runs them against the same kernels a lane at a time: the same
// steps on the same values, so every point agrees to the bit, lazy excess and all. Sizes past
// those the sums above reach, each odd part, both directions, values to the top of each range.
// Each pass the pool takes in stretches is run whole and cut, at a grain that cuts it here:
// the grains a product meets start at sizes too large to run on every prime.
fn kernels_agree<P: NTTPrime>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let mut sizes = sizes_of::<P>(1 << 14);
    sizes.retain(|&n| n <= 64 || (n >= 1 << 11 && n <= 1 << 13) || n == 1 << 14);
    for n in sizes {
        let mut table = vec![0u64; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        for case in 0..2 {
            let mut fill = |bound: u32| -> Vec<u32> {
                (0..n).map(|_| if case == 0 { bound - 1 } else { lane(&mut rng, p, bound) }).collect()
            };
            let x = fill(2 * p);
            let (mut got, mut want) = (x.clone(), x.clone());
            ntt::<P, NTTForward>(&mut got, &tw, Gates::SERIAL);
            ntt_one_lane::<P, NTTForward>(&mut want, &tw);
            assert!(got == want, "forward at {n} points on {}", lanes_in_use());

            // The pointwise product and square.
            let y = fill(2 * p);
            let grain = 32 + n / 7;
            for b in [Some(&y[..]), None] {
                let (mut want, mut whole, mut cut) = (got.clone(), got.clone(), got.clone());
                // SAFETY: the n points of `want`, and of `y` where there is one.
                unsafe { pointwise_stretch_on::<u32, P>(Shared(want.as_mut_ptr()), b, 0, n) };
                pointwise::<P>(&mut whole, b, usize::MAX);
                pointwise::<P>(&mut cut, b, grain);
                assert!(want == whole && want == cut, "pointwise product of {n} points on {}", lanes_in_use());
            }

            let wide = fill(4 * p);
            let (mut got, mut want) = (wide.clone(), wide.clone());
            ntt::<P, NTTBackward>(&mut got, &tw, Gates::SERIAL);
            ntt_one_lane::<P, NTTBackward>(&mut want, &tw);
            assert!(got == want, "backward at {n} points on {}", lanes_in_use());

            // The outermost radix stage's butterflies, both ways.
            let radix = ntt_radix(n);
            if radix != 2 {
                let (w, wp) = tw.stage(radix, n);
                let grain = 32 + n / radix / 5;
                stage_stretches_agree::<P, NTTForward>(&x, radix, w, wp, grain);
                stage_stretches_agree::<P, NTTBackward>(&wide, radix, w, wp, grain);
            }

            // An operand's load, at lengths that leave every remainder of a vector.
            let limbs: Vec<u64> = (0..n - case * (n % 13)).map(|_| rng.gen()).collect();
            let (mut got, mut want, mut cut) = (vec![1u32; n], vec![2u32; n], vec![3u32; n]);
            load::<P>(&limbs, &mut got, usize::MAX);
            load_one_lane::<P>(&limbs, &mut want);
            load::<P>(&limbs, &mut cut, grain);
            assert!(got == want && cut == want, "load of {} limbs at {n} points on {}", limbs.len(), lanes_in_use());

            // The load fused with the widest layer, at an operand that reaches the half and
            // at ones short of it by every remainder of a vector.
            if n.is_power_of_two() && n >= 4 {
                let (w, wp) = tw.core();
                let len = n / 2 + 1 - case * (n % 13).min(n / 2);
                let limbs: Vec<u64> = (0..len).map(|_| rng.gen()).collect();
                let limbs = &limbs[..];
                load_top::<P>(limbs, &mut got, w, wp, usize::MAX);
                load_top_one_lane::<P>(limbs, &mut want, w, wp);
                load_top::<P>(limbs, &mut cut, w, wp, grain);
                assert!(got == want && cut == want, "fused load of {} limbs at {n} points on {}", limbs.len(), lanes_in_use());
                // And it is the load and that layer: the transform under it finishes the same.
                let mut whole = vec![3u32; n];
                load::<P>(limbs, &mut whole, usize::MAX);
                ntt::<P, NTTForward>(&mut whole, &tw, Gates::SERIAL);
                let (lower, upper) = got.split_at_mut(n / 2);
                ntt::<P, NTTForward>(lower, &tw, Gates::SERIAL);
                ntt::<P, NTTForward>(upper, &tw, Gates::SERIAL);
                assert!(got.iter().zip(&whole).all(|(&g, &w)| g % p == w % p && g < 2 * p), "fused load at {n} points");
            }
        }
    }
}

#[test]
fn test_kernels_agree_with_one_lane() {
    each_prime!(kernels_agree, u64, 0x51d);
    // And every narrower form the machine has, which the widest otherwise keeps from running
    // (AVX2 on a CPU with AVX-512). The cap is the whole process's, and harmless to the other
    // tests: every form gives the same values.
    let mut seen = vec![ntt_lanes()];
    for cap in [8, 4, 1] {
        set_ntt_lanes_cap(cap);
        if !seen.contains(&ntt_lanes()) {
            seen.push(ntt_lanes());
            kernels_agree::<P1>(0x51d ^ cap as u64);
            kernels_agree::<P3>(0x51d ^ cap as u64);
        }
    }
    set_ntt_lanes_cap(usize::MAX);
}

// Both convolutions mod P against the cyclic sum worked out in u64, at every size P has to
// 2,000 points. A convolution leaves a coefficient times its size over 2^32. Operands of up to
// 48 limbs keep the reference short; to 96 points they wrap. The limbs run past P.
fn convolutions_match<P: NTTPrime>((gates, seed): (Gates, u64)) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P as u64;
    for n in sizes_of::<P>(2000) {
        let len = n.min(48);
        let limb = |rng: &mut StdRng| match rng.gen_range(0..8) {
            0 => 0,
            1 => u64::MAX,
            2 => p - 1,
            _ => rng.gen(),
        };
        let a: Vec<u64> = (0..rng.gen_range(1..=len)).map(|_| limb(&mut rng)).collect();
        let b: Vec<u64> = (0..len).map(|_| limb(&mut rng)).collect();

        // Scratch comes filled, as a caller's pooled or stack scratch does.
        let mut table = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0x5ca7_c4ed; n];
        let mut second = vec![0x5ca7_c4ed; n];

        ntt_convolution::<P>(&a, &b, &mut res, &tw, &mut second, gates);
        assert_eq!(read::<P>(&res), cyclic::<P>(&a, &b, n), "product at {n} points, {gates:?}");

        ntt_sqr_convolution::<P>(&b, &mut res, &tw, gates);
        assert_eq!(read::<P>(&res), cyclic::<P>(&b, &b, n), "square at {n} points, {gates:?}");

        // The process's cached tables are the same tables.
        let tw = dyn_ntt_table::<P>(n);
        ntt_convolution::<P>(&b, &a, &mut res, &tw, &mut second, gates);
        assert_eq!(read::<P>(&res), cyclic::<P>(&a, &b, n), "product at {n} points on the cache");

        // And with every point of the result in play.
        dense_convolution_matches::<P>(n, &tw, &mut rng, Gates::SERIAL);
    }
}

// The cyclic convolution of a and b at n points mod P, each coefficient times n: what a
// convolution leaves, as `read` gives it. b's zero limbs are passed over.
fn cyclic<P: NTTPrime>(a: &[u64], b: &[u64], n: usize) -> Vec<u64> {
    let p = P::P as u64;
    let mut want = vec![0u64; n];
    for (j, &y) in b.iter().enumerate().filter(|(_, &y)| y != 0) {
        for (i, &x) in a.iter().enumerate() {
            let at = &mut want[(i + j) % n];
            *at = (*at + (x % p) * (y % p)) % p;
        }
    }
    for c in want.iter_mut() {
        *c = *c * n as u64 % p;
    }
    want
}

// Every gate open: each step that can split on the pool does.
const SPLIT: Gates = Gates { par: 0, par_radix3: 0, par_radix5: 0, par_core: 0 };

// A convolution's coefficients times its size, mod P, from what it leaves: a point times 2^32
// is that, and the points are anywhere in [0, 4p).
fn read<P: NTTPrime>(res: &[u32]) -> Vec<u64> {
    assert!(res.iter().all(|&r| r < 4 * P::P));
    res.iter().map(|&r| Montgomery::<P>::to(r as u64).val() as u64).collect()
}

#[test]
fn test_convolutions_match_the_cyclic_sum() {
    // With no split, and with every step that can split doing so.
    for gates in [Gates::SERIAL, SPLIT] {
        each_prime!(convolutions_match, (Gates, u64), (gates, 0x9a7e));
    }
}

// A cyclic convolution with every point of its result in play, at a reference cost of a few
// passes: one operand fills the transform and the other is a few limbs far apart, so the result
// is that many turned copies of the first, summed. Where a result is mostly zeros a butterfly
// left out goes unseen (its points were zero going in), which this leaves no room for.
fn dense_convolution_matches<P: NTTPrime>(
    n: usize,
    tw: &impl NTTTwidles<P>,
    rng: &mut StdRng,
    gates: Gates,
) {
    dense_convolution_of::<P>(n, (n, n), &[0, n / 3, n / 2 + 1, n - 1], tw, rng, gates);
}

// The same on operands of half the points (n / 2 and n / 2 + 1 limbs), the shape whose load is
// one pass with the widest layer. Nothing wraps, and three copies still reach every point.
fn half_convolution_matches<P: NTTPrime>(
    n: usize,
    tw: &impl NTTTwidles<P>,
    rng: &mut StdRng,
    gates: Gates,
) {
    dense_convolution_of::<P>(n, (n / 2, n / 2 + 1), &[0, n / 3, n / 2], tw, rng, gates);
}

// One operand of `long` random limbs, the other `short` limbs that are zero but at `taps`.
fn dense_convolution_of<P: NTTPrime>(
    n: usize,
    (long, short): (usize, usize),
    taps: &[usize],
    tw: &impl NTTTwidles<P>,
    rng: &mut StdRng,
    gates: Gates,
) {
    let a: Vec<u64> = (0..long).map(|_| rng.gen()).collect();
    let mut b = vec![0u64; short];
    for &at in &taps[..taps.len().min(n)] {
        b[at % n] = rng.gen();
    }
    let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
    ntt_convolution::<P>(&a, &b, &mut res, tw, &mut second, gates);
    assert!(read::<P>(&res) == cyclic::<P>(&a, &b, n), "dense product of {long} by {short} limbs at {n} points, {gates:?}");
}

// That at sizes past a leaf of the core (2^12 points), where the core goes depth first: one and
// two levels of it over leaves of both sizes, alone and under the radix-3 and radix-5 stages.
// A pass at the wrong place, in the wrong order or short of its end is wrong at every point.
fn large_convolutions_match<P: NTTPrime>(max: usize) {
    let mut rng = StdRng::seed_from_u64(0x1a26e ^ P::P as u64);
    let mut sizes = sizes_of::<P>(max);
    sizes.retain(|&n| n > 1 << LEAF_LOG && (n.is_power_of_two() || n.trailing_zeros() == LEAF_LOG + 1));
    for n in sizes {
        let tw = dyn_ntt_table::<P>(n);
        dense_convolution_matches::<P>(n, &tw, &mut rng, Gates::SERIAL);
        // And by the load that is one pass with the widest layer, whose halves go on alone.
        if n.is_power_of_two() {
            half_convolution_matches::<P>(n, &tw, &mut rng, Gates::SERIAL);
        }
    }
}

#[test]
fn test_large_convolutions_match_the_cyclic_sum() {
    // Every prime to two sizes past a leaf, and two of them on to two levels.
    each_prime!(large_convolutions_match, usize, 1 << 14);
    large_convolutions_match::<P1>(1 << 17);
    large_convolutions_match::<P3>(1 << 15);
    // With every gate open: the core's quarters and its passes' stretches on the pool. A
    // stage's butterflies are cut into stretches from legs of 2^14 points (radix 5 at 15 2^13,
    // both radixes at 15 2^14), the loads and the pointwise product from 2^18 points. A size
    // short of those takes the same pass whole, and shows nothing of the stretches.
    assert!(STAGE.grain((15 << 13) / 5, true, 0) != usize::MAX, "15 2^13 points no longer cut a radix-5 stage");
    assert!(STAGE.grain((15 << 14) / 15, true, 0) != usize::MAX, "15 2^14 points no longer cut a radix-3 stage");
    assert!(pool_grain(1 << 18, SPLIT.par_core) != usize::MAX, "2^18 points no longer cut a load");
    let mut rng = StdRng::seed_from_u64(0x9a7e5);
    for n in [1usize << 13, 1 << 16, 1 << 17, 15 << 13, 15 << 14, 1 << 18] {
        dense_convolution_matches::<P1>(n, &dyn_ntt_table::<P1>(n), &mut rng, SPLIT);
    }
    // The fused load in stretches, and its halves side by side.
    for n in [1usize << 13, 1 << 18] {
        half_convolution_matches::<P1>(n, &dyn_ntt_table::<P1>(n), &mut rng, SPLIT);
    }
}

// A table's second words under policy R against the division they stand for: in the machine's
// lanes, and a word at a time as the lanes' tails and the forms without lanes for it make
// them. At the ends of a residue's range and at random, and at lengths that leave every
// remainder of a vector.
fn factors_match<R: Reduce, P: NTTPrime>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    for len in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 1000] {
        let w: Vec<u32> = (0..len).map(|_| lane(&mut rng, p, p)).collect();
        let (mut lanes, mut one) = (vec![0x5ca7_c4edu32; len], vec![0x5ca7_c4edu32; len]);
        super::twiddles::factors::<R, P>(&w, &mut lanes);
        // SAFETY: the two slices are of one length.
        unsafe { factors_on::<u32, R, P>(&w, &mut one) };
        for i in 0..len {
            let want = factor_as(R::ROUNDED, w[i], p);
            assert_eq!((lanes[i], one[i]), (want, want), "second word of {} mod {p}", w[i]);
        }
    }
}

// Both policies' on every target, whichever one the target runs.
fn lane_factors_match<P: NTTPrime>(seed: u64) {
    factors_match::<Lazy, P>(seed);
    factors_match::<Rounded, P>(seed);
}

// A built table against what it is a table of: each stage's legs are the powers of the stage's
// root, each layer of the core the powers of its root, every factor the one its power has, and
// the roots fit together (a stage's root to its radix is the root of the stage under it).
fn tables_hold_powers<P: NTTPrime>(_: ()) {
    let p = P::P;
    // To two layers past the core's constant front, which are worked out.
    for n in sizes_of::<P>(4 * CORE_FRONT) {
        let mut table = vec![0x5ca7_c4ed_5ca7_c4edu64; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let root = |len: usize| Montgomery::<P>::G.pow((p as u64 - 1) / len as u64).from();
        let (outer, core) = stages(n);
        for (radix, len) in outer.into_iter().filter(|&(radix, _)| radix != 0) {
            let (w, wp) = tw.stage(radix, len);
            let m = len / radix;
            for leg in 1..radix {
                for j in [0, 1, m / 2, m - 1].into_iter().filter(|&j| j < m) {
                    let at = (leg - 1) * m + j;
                    assert_eq!(w[at], mod_pow(root(len), (leg * j) as u64, p), "{n}: radix {radix}, leg {leg}, {j}");
                    assert_eq!(wp[at], factor(w[at], p));
                }
            }
        }
        let (w, wp) = tw.core();
        let mut h = 1;
        while 2 * h <= core {
            for j in 0..h {
                assert_eq!(w[h + j], mod_pow(root(2 * h), j as u64, p), "{n}: layer {h}, power {j}");
                assert_eq!(wp[h + j], factor(w[h + j], p));
            }
            h *= 2;
        }
    }
}

#[test]
fn test_tables_hold_the_powers_of_their_roots() {
    each_prime!(lane_factors_match, u64, 0xfac7);
    each_prime!(tables_hold_powers);
}

// The cache's tables against tables built for the one size, asked for in an order that grows
// the core under handles already given out.
fn cached_tables_match<P: NTTPrime>(_: ()) {
    let mut sizes = sizes_of::<P>(1 << 11);
    // Large, small, then the rest: the core grows twice, with handles still held.
    sizes.rotate_right(3);
    let mut held = Vec::new();
    for n in sizes {
        let mut table = vec![0u64; n];
        let slice = SliceNTTTwidles::<P>::build(&mut table);
        let cached = dyn_ntt_table::<P>(n);
        let (outer, core) = stages(n);
        let (sw, swp) = slice.core();
        let (cw, cwp) = cached.core();
        assert_eq!(&cw[..core], &sw[..core], "core at {n} points");
        assert_eq!(&cwp[..core], &swp[..core], "core at {n} points");
        for (radix, len) in outer.into_iter().filter(|&(radix, _)| radix != 0) {
            assert_eq!(cached.stage(radix, len), slice.stage(radix, len), "radix {radix} at {len}");
        }
        held.push((n, cached));
    }
    // A handle given out before the core grew still reads the layers it was given for.
    for (n, cached) in held {
        let mut table = vec![0u64; n];
        let slice = SliceNTTTwidles::<P>::build(&mut table);
        let core = 1usize << n.trailing_zeros();
        assert_eq!(&cached.core().0[..core], &slice.core().0[..core]);
    }
}

#[test]
fn test_cached_tables_match_built_ones() {
    each_prime!(cached_tables_match);
}

// 192-bit helpers for the references: low limb first.
fn mul_add_192(v: [u64; 3], m: u64, a: u64) -> [u64; 3] {
    let mut out = [0u64; 3];
    let mut carry = a as u128;
    for (o, &l) in out.iter_mut().zip(&v) {
        let t = l as u128 * m as u128 + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    assert_eq!(carry, 0);
    out
}

// The CRT's three limbs against the number they stand for. A coefficient is chosen by its Garner
// digits, each at 0, 1, its prime's two largest and at random, so it runs from 0 to the primes'
// product less one. Its remainders go in as convolutions of several sizes leave them (times
// the size, over 2^32, anywhere in [0, 4p)). Five and six primes, in several orders.
#[test]
fn test_ntt_crt_returns_the_coefficient() {
    let mut rng = StdRng::seed_from_u64(0xc27);
    let digit = |rng: &mut StdRng, p: u32| match rng.gen_range(0..6) {
        0 => 0,
        1 => 1,
        2 => p - 1,
        3 => p - 2,
        _ => rng.gen_range(0..p),
    };
    let choices: [&[usize]; 4] = [
        &[0, 1, 2, 3, 4],
        &[7, 6, 5, 4, 3],
        &[0, 1, 2, 3, 4, 5],
        &[5, 3, 7, 0, 2, 6],
    ];
    let size_sets = [
        [1, 1, 1, 1, 1, 1],
        [8, 9, 10, 12, 15, 16],
        [1 << 20, 3 << 19, 5 << 18, 9 << 17, 15 << 16, 1 << 21],
        [15 << 8, 1 << 22, 9 << 6, 5, 3 << 12, 1 << 4],
    ];
    for round in 0..20_000 {
        let primes = choices[round % choices.len()];
        let cnt = primes.len();
        let mut sizes = NttSizes { cnt, primes: [0; NTT_MAX_PRIMES], sizes: [0; NTT_MAX_PRIMES] };
        sizes.primes[..cnt].copy_from_slice(primes);
        sizes.sizes = size_sets[round / choices.len() % size_sets.len()];
        let crt = CRT.scaled(&sizes);
        assert_eq!(crt.cnt(), cnt);

        // c by Horner from the top digit down.
        let x: Vec<u32> = primes.iter().map(|&i| digit(&mut rng, NTT_POOL[i])).collect();
        let mut want = [0u64; 3];
        for j in (0..cnt).rev() {
            want = mul_add_192(want, NTT_POOL[primes[j]] as u64, x[j] as u64);
        }

        let r: Vec<u32> = (0..cnt)
            .map(|j| {
                let p = NTT_POOL[primes[j]];
                let n = (sizes.sizes[j] % p as usize) as u32;
                let r_inv = mod_pow(((1u64 << 32) % p as u64) as u32, p as u64 - 2, p);
                let rem = want.iter().rev().fold(0u128, |r, &l| ((r << 64) | l as u128) % p as u128) as u32;
                let carried = mod_mul(mod_mul(rem, n, p), r_inv, p);
                carried + p * rng.gen_range(0..4)
            })
            .collect();
        assert_eq!(crt.limbs(&r), want, "digits {x:?} on primes {primes:?}, sizes {sizes:?}");
        // Both ways from the digits to the limbs: the one with 128-bit products and the one
        // without, whichever this machine takes.
        if let Ok(x) = <[u32; 5]>::try_from(&x[..]) {
            assert_eq!(super::crt::assemble_wide(&crt, x), want);
            assert_eq!(super::crt::assemble_words(&crt, x), want);
        } else {
            let x = <[u32; 6]>::try_from(&x[..]).unwrap();
            assert_eq!(super::crt::assemble_wide(&crt, x), want);
            assert_eq!(super::crt::assemble_words(&crt, x), want);
        }
        // And the bulk form, at lengths that end a block anywhere and leave any remainder of a
        // vector: the same coefficient in every place.
        if round % 997 == 0 {
            let len = [1usize, 5, 255, 256, 257, 300, 777][round / 997 % 7];
            let res: Vec<Vec<u32>> = r.iter().map(|&r| vec![r; len]).collect();
            let refs: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
            crt.crt(&refs, &mut lo, &mut mid, &mut hi);
            assert!((0..len).all(|t| [lo[t], mid[t], hi[t]] == want), "bulk CRT of {len} coefficients");
        }
    }
}

// Whether prime P has a transform of n points: 1, 3, 5, 9 or 15 times a power of two that
// divides P - 1 with it.
fn is_size_of<P: NTTPrime>(n: usize) -> bool {
    size_parts(n).is_some_and(|(part, twos)| odd_part_fits(NTT_ODD_PARTS[part], P::EXP) && twos <= P::EXP[0])
}

// Whether the product of these primes of the pool holds a coefficient of `terms` products of
// two limbs: by the 192-bit reference, not by `NttSizes::modulus`, which this checks.
fn pool_holds(primes: &[usize], terms: usize) -> bool {
    let product = primes.iter().fold([1, 0, 0], |m, &idx| mul_add_192(m, NTT_POOL[idx] as u64, 0));
    product[2] as u128 >= terms as u128
}

// A prime's size for a target is one of its sizes, reaches the target, and costs no more than
// any other of its sizes that does.
fn size_is_cheapest<P: NTTPrime>(_: ()) {
    for n in (1usize..200).chain([255, 256, 257, 1000, 4097, 15000, 70_000, 1 << 20, (1 << 20) + 1]) {
        let size = find_ntt_size::<P>(n);
        assert!(size >= n && is_size_of::<P>(size), "{n} coefficients get {size} points");
        for other in sizes_of::<P>(4 * n + 64).into_iter().filter(|&other| other >= n) {
            assert!(ntt_cost(size) <= ntt_cost(other), "{n} coefficients: {size} points, but {other} cost less");
        }
    }
}

#[test]
fn test_ntt_sizes() {
    each_prime!(size_is_cheapest);
    // 45 and 25 are not sizes, though P3 - 1 holds both, nor is 27, which P8 - 1 holds. P2 - 1
    // has one 3, so no size of nine, and P7 - 1 no 5.
    assert!(!is_size_of::<P3>(45) && !is_size_of::<P3>(25) && !is_size_of::<P8>(27));
    assert!(!is_size_of::<P2>(9) && !is_size_of::<P7>(5) && is_size_of::<P1>(15 << 24));
    assert_eq!(find_ntt_size::<P1>(1), 1);

    for n in [1usize, 2, 3, 5, 25, 26, 27, 35, 513, 70_000, 1 << 20] {
        for terms in [1, n.div_ceil(2), n] {
            let sizes = ntt_sizes(n, terms).unwrap();
            assert!(sizes.cnt >= NTT_MIN_PRIMES && sizes.cnt <= NTT_MAX_PRIMES);
            for (i, (&idx, &size)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
                assert!(size >= n, "ntt_sizes({n}) gives {size}");
                assert_eq!(Some(size), size_within_pool(idx, n));
                assert!(!sizes.primes()[..i].contains(&idx));
                // Cheapest first.
                assert!(i == 0 || ntt_cost(sizes.sizes()[i - 1]) <= ntt_cost(size));
            }
            // The primes' product holds a coefficient of that many terms.
            assert!(sizes.modulus()[2] as u128 >= terms as u128);
            assert_eq!(find_max_ntt_size(n, terms), *sizes.sizes().iter().max().unwrap());
        }
    }
    // Five primes while they hold the coefficient, six past that, none past the pool's reach.
    assert_eq!(ntt_sizes(1 << 10, 1 << 9).unwrap().cnt, 5);
    assert_eq!(ntt_sizes(1 << 23, 1 << 22).unwrap().cnt, 6);
    assert!(ntt_sizes(1 << 27, 1).is_none());

    // The choice costs the least of every five and six of the pool's primes that hold the
    // coefficient, five on a tie: past each size from a million points up, where the cheapest
    // five stop holding it, at a balanced product's terms and fewer.
    for from in all_sizes().into_iter().filter(|&s| s >= 1 << 20 && s < NTT_MAX_LEN) {
        let n = from + 1;
        let each: Vec<Option<usize>> = (0..NTT_POOL_CNT).map(|idx| size_within_pool(idx, n)).collect();
        for terms in [n / 2, n / 3, n / 4, 3 * n / 8] {
            let got = ntt_sizes(n, terms).unwrap();
            let total = |primes: &[usize]| primes.iter().map(|&idx| ntt_cost(each[idx].unwrap())).sum::<u64>();
            let mut least: Option<(u64, u32)> = None;
            for mask in 0u32..1 << NTT_POOL_CNT {
                let primes: Vec<usize> = (0..NTT_POOL_CNT).filter(|&idx| mask >> idx & 1 == 1).collect();
                if !(5..=6).contains(&primes.len()) || primes.iter().any(|&idx| each[idx].is_none()) {
                    continue;
                }
                let cost = (total(&primes), primes.len() as u32);
                if pool_holds(&primes, terms) && least.is_none_or(|l| cost < l) {
                    least = Some(cost);
                }
            }
            assert_eq!(Some((total(got.primes()), got.cnt as u32)), least, "{n} coefficients of {terms} terms");
        }
    }
}

// The size of the pool's prime idx for n coefficients, where it has one.
fn size_within_pool(idx: usize, n: usize) -> Option<usize> {
    with_ntt_prime(idx, SizeOf(n))
}

// What the pool is for (`examples/pool_search.rs` chose it by this): every product to
// `NTT_MAX_LEN` coefficients has five primes, or six where the cheapest five do not hold it,
// each within `POOL_COST_BOUND` of the cheapest size there is, and `ntt_sizes` chooses primes
// that cost no more together. A prime's size changes only past a size, so the worst case is
// one coefficient past each, with the terms of the longest balanced product before the next.
#[test]
fn test_the_pool_covers_every_length() {
    let sizes = all_sizes();
    // The least any size at or above n costs, whichever prime has it or none.
    let ideal = |n: usize| sizes.iter().filter(|&&s| s >= n).map(|&s| ntt_cost(s)).min().unwrap();
    let (over, under) = POOL_COST_BOUND;
    let mut six = 0;
    for n in std::iter::once(1).chain(sizes.iter().map(|&s| s + 1)) {
        if n > NTT_MAX_LEN {
            continue;
        }
        let end = sizes.iter().copied().find(|&s| s >= n).unwrap().min(NTT_MAX_LEN);
        // Each prime's size for n, and the primes that have one by what it costs, the larger
        // first among equals.
        let each: Vec<Option<usize>> = (0..NTT_POOL_CNT).map(|idx| size_within_pool(idx, n)).collect();
        let cost = |idx: usize| ntt_cost(each[idx].unwrap());
        let mut cheapest: Vec<usize> = (0..NTT_POOL_CNT).filter(|&idx| each[idx].is_some()).collect();
        cheapest.sort_by_key(|&idx| (cost(idx), std::cmp::Reverse(NTT_POOL[idx])));
        let total = |primes: &[usize]| primes.iter().map(|&idx| cost(idx)).sum::<u64>();
        for terms in [1, n.div_ceil(4), n.div_ceil(2), (end + 1) / 2] {
            let plain = if pool_holds(&cheapest[..5], terms) { &cheapest[..5] } else { &cheapest[..6] };
            assert!(pool_holds(plain, terms), "{n} coefficients of {terms} terms");
            for &idx in plain {
                assert!(under * cost(idx) <= over * ideal(n), "prime {idx} runs {n} coefficients at {:?} points", each[idx]);
            }
            let got = ntt_sizes(n, terms).unwrap_or_else(|| panic!("no primes for {n} coefficients"));
            assert!(pool_holds(got.primes(), terms) && total(got.primes()) <= total(plain));
            for (&idx, &size) in got.primes().iter().zip(got.sizes()) {
                assert!(size >= n && Some(size) == each[idx]);
            }
            // The whole interval takes the same primes: its last length too.
            assert_eq!(ntt_sizes(end, terms), Some(got));
        }
        six += (ntt_sizes(n, (end + 1) / 2).unwrap().cnt == 6) as usize;
    }
    // As the search printed for this pool (the figures are beside the cost table).
    assert_eq!(six, POOL_SIX_PRIME_LENGTHS);
}

// A prime's size for a number of coefficients, where it has one that large.
struct SizeOf(usize);

impl NTTPrimeFn for SizeOf {
    type Out = Option<usize>;
    fn call<P: NTTPrime>(self) -> Option<usize> {
        (P::MAX_SIZE >= self.0 as u64).then(|| find_ntt_size::<P>(self.0))
    }
}

// One prime's convolution of a whole product, by the prime's place in the pool.
struct Residues<'a> {
    a: &'a [u64],
    b: Option<&'a [u64]>,
    n: usize,
    gates: Gates,
}

impl NTTPrimeFn for Residues<'_> {
    type Out = Vec<u32>;
    fn call<P: NTTPrime>(self) -> Vec<u32> {
        let mut table = vec![0u64; self.n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0u32; self.n];
        match self.b {
            Some(b) => {
                let mut second = vec![0u32; self.n];
                ntt_convolution::<P>(self.a, b, &mut res, &tw, &mut second, self.gates);
            }
            None => ntt_sqr_convolution::<P>(self.a, &mut res, &tw, self.gates),
        }
        res
    }
}

// a b (a squared with no b) as limbs, by the whole path a caller takes: sizes, a convolution a
// prime, the CRT, and the coefficients' limbs summed a limb apart.
fn ntt_product(a: &[u64], b: Option<&[u64]>, gates: Gates) -> Vec<u64> {
    let other = b.unwrap_or(a);
    let len = a.len() + other.len() - 1;
    let sizes = ntt_sizes(len, a.len().min(other.len())).unwrap();
    let res: Vec<Vec<u32>> = sizes
        .primes()
        .iter()
        .zip(sizes.sizes())
        .map(|(&idx, &n)| with_ntt_prime(idx, Residues { a, b, n, gates }))
        .collect();
    let res: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT.scaled(&sizes).crt(&res, &mut lo, &mut mid, &mut hi);

    let mut out = vec![0u64; len + 2];
    let mut carry = 0u128;
    for k in 0..len + 2 {
        let at = |limbs: &[u64], back: usize| k.checked_sub(back).and_then(|i| limbs.get(i)).copied();
        carry += at(&lo, 0).unwrap_or(0) as u128;
        carry += at(&mid, 1).unwrap_or(0) as u128;
        carry += at(&hi, 2).unwrap_or(0) as u128;
        out[k] = carry as u64;
        carry >>= 64;
    }
    assert_eq!(carry, 0);
    out
}

fn schoolbook(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len() + 1];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = x as u128 * y as u128 + out[i + j] as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

// Whole products and squares against schoolbook: balanced and lopsided shapes whose lengths
// land on every odd part, limbs at their ends (all ones makes the largest coefficients).
#[test]
fn test_products_match_schoolbook() {
    let mut rng = StdRng::seed_from_u64(0x9c0d);
    let shapes = [
        (1, 1), (1, 2), (2, 2), (3, 2), (4, 4), (5, 5), (7, 3), (8, 8), (13, 12), (23, 23),
        (33, 32), (40, 9), (64, 64), (65, 64), (100, 28), (129, 127), (150, 91), (300, 1), (333, 300),
        (500, 461), (513, 512), (600, 40),
    ];
    for (round, &(la, lb)) in shapes.iter().enumerate() {
        let limb = |rng: &mut StdRng| match rng.gen_range(0..6) {
            0 => 0,
            1 => u64::MAX,
            _ => rng.gen(),
        };
        let ones = round % 4 == 3;
        let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let gates = if round % 2 == 0 { Gates::SERIAL } else { SPLIT };
        assert_eq!(ntt_product(&a, Some(&b), gates), schoolbook(&a, &b), "{la} by {lb} limbs");
        assert_eq!(ntt_product(&a, None, gates), schoolbook(&a, &a), "{la} limbs squared");
    }
}

// The product of l and m limbs of ones, l at least m:
// (2^(64 l) - 1) (2^(64 m) - 1) = 2^(64 (l + m)) - 2^(64 l) - 2^(64 m) + 1.
fn ones_product(l: usize, m: usize) -> Vec<u64> {
    debug_assert!(l >= m);
    let mut want = vec![u64::MAX; l + m + 1];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want[l + m] = 0;
    want
}

// Products of all-ones operands, which have the largest coefficients there are, at the edge of
// what five primes carry (a few million points, every kind of stage). Between two sizes a
// product's primes change only as its shorter operand passes what five hold, the top limb of
// their product. Two edges: the longest square on five primes and the one a limb longer, and
// a product whose shorter operand is exactly what the cheapest five hold, and a limb more.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_all_ones_products_at_the_six_prime_switch() {
    let mut sizes = all_sizes();
    sizes.retain(|&n| n <= NTT_MAX_LEN);

    // l limbs squared are 2 l - 1 coefficients of up to l terms. Within a stretch between two
    // sizes more terms never take fewer primes, so the last l on five is found by halving.
    let cnt = |l: usize| ntt_sizes(2 * l - 1, l).unwrap().cnt;
    let mut edge = None;
    for pair in sizes.windows(2) {
        let (mut five, mut six) = (pair[0] / 2 + 1, pair[1].div_ceil(2));
        if five >= six || cnt(five) != 5 || cnt(six) != 6 {
            continue;
        }
        while six - five > 1 {
            let mid = five + (six - five) / 2;
            if cnt(mid) == 5 { five = mid } else { six = mid }
        }
        edge = Some(five);
    }
    let l = edge.expect("no square parts five primes from six");
    for l in [l, l + 1] {
        let ones = vec![u64::MAX; l];
        let want = ones_product(l, l);
        assert!(ntt_product(&ones, None, Gates::SERIAL) == want, "{l} limbs of ones, squared");
        assert!(ntt_product(&ones, Some(&ones), Gates::SERIAL) == want, "{l} limbs of ones, twice");
    }

    // The first stretch (from, to] whose cheapest five hold fewer terms than a product that
    // long can have: a product of `to` coefficients, the shorter operand at that edge. A limb
    // past it the primes are others.
    let (to, five) = sizes
        .windows(2)
        .map(|pair| (pair[1], ntt_sizes(pair[0] + 1, 1).unwrap()))
        .find(|&(to, five)| 2 * five.modulus()[2] as usize + 1 <= to)
        .expect("five primes hold every product");
    let hold = five.modulus()[2] as usize;
    assert_eq!(ntt_sizes(to, hold), Some(five));
    assert_ne!(ntt_sizes(to, hold + 1), Some(five));
    for short in [hold, hold + 1] {
        let long = to + 1 - short;
        let (a, b) = (vec![u64::MAX; long], vec![u64::MAX; short]);
        assert!(ntt_product(&a, Some(&b), Gates::SERIAL) == ones_product(long, short), "{long} by {short} limbs of ones");
    }
}
