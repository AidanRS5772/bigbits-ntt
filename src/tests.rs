//! Ground truth: the field, the tables, transforms against their sums, convolutions against the
//! cyclic sum, the CRT, the size choice, and whole products against schoolbook.
use super::convolution::{
    load32, load_head, load_stretch_on, load_top, load_top_head, load_top_stretch_on, pointwise32,
    pointwise_stretch_on,
};
use super::field::{factor_as, size_parts, typed, Lanes, Lazy, Modulus, Reduce, Rounded};
use super::size::{all_sizes, all_sizes64, pow2_192, POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};
use super::transform::{fills64, ntt_radix, pool_grain, stage_on, stage_stretch, stretches, Knobs32, Shared};
use super::twiddles::{factors_on, stages, NTTDir};
use super::spectrum::plan_primes;
use super::{convolution::*, crt::*, field::*, size::*, transform::*, twiddles::*, *};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

macro_rules! each_prime32 {
    ($f:ident) => {
        each_prime32!($f, (), ())
    };
    ($f:ident, $ty:ty, $args:expr) => {{
        struct Visit($ty);
        impl NTTPrimeFn for Visit {
            type Out = ();
            fn call<P: NTTPrime32>(self) {
                $f::<P>(self.0)
            }
        }
        for idx in 0..NTT_POOL_CNT {
            with_ntt_prime(idx, Visit($args));
        }
    }};
}

macro_rules! each_prime64 {
    ($f:ident, $args:expr) => {{
        $f::<Q1>($args);
        $f::<Q2>($args);
        $f::<Q3>($args);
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
}

#[test]
fn test_ntt_const_arithmetic_helpers() {
    assert_eq!(exp_cnt(360), [3, 2, 1]);

    for &(a, b, p) in &[
        (123_456_789, 987_654_321, P1::P),
        (P2::P - 2, P2::P - 3, P2::P),
    ] {
        let expected = ((a as u64) * (b as u64) % (p as u64)) as u32;
        assert_eq!(mod_mul32(a, b, p), expected, "mod_mul32({a}, {b}, {p})");
    }
    assert_eq!(mod_pow32(3, 0, P1::P), 1);
    assert_eq!(mod_pow32(3, 20, P1::P), (3u64.pow(20) % P1::P as u64) as u32);
    assert_eq!(mod_pow32(7, P3::P as u64 - 1, P3::P), 1);
}

#[test]
fn test_montgomery_public_arithmetic_paths() {
    let two = Montgomery::<P1>::to(2);
    let three = Montgomery::<P1>::to(3);

    #[allow(clippy::clone_on_copy)] // `Clone` itself is what is checked
    let cloned = two.clone();
    assert!(cloned == two && two != three);
    assert_eq!(two.pow(10).from(), 1024);
    assert_eq!(three.pow(P1::P as u64 - 1).from(), 1);
    assert_eq!(Montgomery::<P1>::to(u64::MAX).from() as u64, u64::MAX % P1::P as u64);
}

// A pool prime is in (2^29, 2^30), its generator's powers are primitive roots of its sizes, and its
// butterflies' constants are the right roots.
fn prime_is_sound<P: NTTPrime32>(_: ()) {
    let p = P::P;
    assert!(is_prime64(p as u64), "{p} is not prime");
    assert!(p > 1 << 29 && p < 1 << 30);
    assert_eq!(NTT_POOL[P::IDX], p);
    assert_eq!(p.wrapping_mul(P::P_INV), u32::MAX);
    assert_eq!((p as u64 - 1) % P::MAX_SIZE, 0);

    let g = Montgomery::<P>::G;
    for (radix, exp) in NTT_RADIX.iter().zip(P::EXP) {
        if exp > 0 {
            assert!(g.pow((p as u64 - 1) / *radix as u64) != Montgomery::<P>::ONE);
        }
    }
    assert_eq!(g.pow(p as u64 - 1).from(), 1);

    let pow = |w: u32, e: u64| mod_pow32(w, e, p);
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
    each_prime32!(prime_is_sound);
    for (i, &p) in NTT_POOL.iter().enumerate() {
        for &q in &NTT_POOL[..i] {
            assert_ne!(p, q);
        }
    }
}

// The ends of each lazy range, or anything.
fn lane(rng: &mut StdRng, p: u32, bound: u32) -> u32 {
    match rng.gen_range(0..8) {
        0 => 0,
        1 => bound - 1,
        2 => (p - 1).min(bound - 1),
        3 => p.min(bound - 1),
        _ => rng.gen_range(0..bound),
    }
}

fn lazy_forms_hold<P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let m = Modulus::<u32>::new::<P>();
    let r_inv = mod_pow32(P::R, p as u64 - 2, p);
    for _ in 0..20_000 {
        let w = lane(&mut rng, p, p);
        let x = match rng.gen_range(0..4) {
            0 => u32::MAX,
            1 => lane(&mut rng, p, 4 * p),
            _ => rng.gen(),
        };
        let got = mul_shoup(x, w, shoup_pre(w, p), p);
        assert!(got < 2 * p, "mul_shoup({x}, {w}) leaves {got}");
        assert_eq!(got % p, mod_mul32(x % p, w, p), "mul_shoup({x}, {w})");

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
        assert_eq!(got % p, mod_mul32(mod_mul32(a % p, b % p, p), r_inv, p), "the lazy pointwise product of {a} and {b}");
    }
}

// A policy's products and butterflies a lane at a time, from operands at their ranges' ends; both
// policies on every target.
fn policy_holds<R: Reduce, P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let m = Modulus::<u32>::new::<P>();
    let times = |x: u32, w: u32| mod_mul32(x % p, w, p);
    let r_inv = mod_pow32(P::R, p as u64 - 2, p);
    for _ in 0..20_000 {
        let w = lane(&mut rng, p, p);
        let f = factor_as(R::ROUNDED, w, p);
        let (a, b) = (lane(&mut rng, p, 2 * p), lane(&mut rng, p, 2 * p));
        let (x, y) = (lane(&mut rng, p, 4 * p), lane(&mut rng, p, 4 * p));

        let got = R::pointwise(a, b, P::P_INV.wrapping_neg(), &m);
        assert!(got < 4 * p, "pointwise({a}, {b}) leaves {got}");
        assert_eq!(got % p, mod_mul32(mod_mul32(a % p, b % p, p), r_inv, p), "pointwise({a}, {b})");

        let got = R::mul_diff(a, b, w, f, &m);
        assert!(got < 2 * p, "mul_diff({a}, {b}, {w}) leaves {got}");
        assert_eq!(got % p, times(sub_mod(a % p, b % p, p), w), "mul_diff({a}, {b}, {w})");
        let got = R::mul_sum(a, b, w, f, &m);
        assert!(got < 2 * p, "mul_sum({a}, {b}, {w}) leaves {got}");
        assert_eq!(got % p, times(add_mod(a % p, b % p, p), w), "mul_sum({a}, {b}, {w})");
        let got = R::mul_wide(x, w, f, &m);
        assert!(got < 2 * p, "mul_wide({x}, {w}) leaves {got}");
        assert_eq!(got % p, times(x, w), "mul_wide({x}, {w})");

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

        let d: u32 = rng.gen();
        let got = mul_rounded(d, w, rounded_pre(w, p), p) as i32 as i64;
        assert!(got.abs() < p as i64, "mul_rounded({d}, {w}) leaves {got}");
        assert_eq!(got.rem_euclid(p as i64), (d as i32 as i64 * w as i64).rem_euclid(p as i64));
    }
}

#[test]
fn test_lazy_forms_hold_their_values_and_ranges() {
    each_prime32!(lazy_forms_hold, u64, 0x1a2f);
    fn both<P: NTTPrime32>(seed: u64) {
        policy_holds::<Lazy, P>(seed);
        policy_holds::<Rounded, P>(seed);
    }
    each_prime32!(both, u64, 0x90f1);
}

fn sizes32<P: NTTPrime32>(max: usize) -> Vec<usize> {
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

// Where forward leaves each frequency: a radix-r stage puts i mod r in block i.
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

// Both transforms against their sums at every size to 600 points, values to the top of each range.
fn transforms_match<P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    for n in sizes32::<P>(600) {
        let w = Montgomery::<P>::G.pow((p as u64 - 1) / n as u64).from();
        let dft = |x: &[u32]| sums32::<P>(x, w);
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
            transform32::<P, NTTForward>(&mut got, &tw, &SERIAL);
            for (at, &k) in order.iter().enumerate() {
                assert!(got[at] < 2 * p, "forward at {n} points leaves {} at {at}", got[at]);
                assert_eq!(got[at] % p, want[k], "forward at {n} points, frequency {k}");
            }

            let x: Vec<u32> = (0..n).map(|_| top(4 * p, &mut rng)).collect();
            let want = dft(&x);
            let mut got: Vec<u32> = order.iter().map(|&k| x[k]).collect();
            transform32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            for j in 0..n {
                assert!(got[j] < 4 * p, "backward at {n} points leaves {} at {j}", got[j]);
                assert_eq!(got[j] % p, want[j], "backward at {n} points, point {j}");
            }
        }
    }
}

fn sums32<P: NTTPrime32>(x: &[u32], w: u32) -> Vec<u32> {
    let (n, p) = (x.len(), P::P);
    let mut pw = vec![1u32; n];
    for i in 1..n {
        pw[i] = mod_mul32(pw[i - 1], w, p);
    }
    (0..n).map(|k| x.iter().enumerate().fold(0, |acc, (j, &x)| add_mod(acc, mod_mul32(x % p, pw[j * k % n], p), p))).collect()
}

// `ntt32` at every size to 600 points: forward against the sums (both orders), backward after forward,
// backward of any spectrum.
fn caller_transforms_match<P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    for n in sizes32::<P>(600) {
        let w = ntt_root32::<P>(n);
        assert!(w == Montgomery::<P>::G.pow((p as u64 - 1) / n as u64).from());
        let (w_inv, n_inv) = (mod_pow32(w, n as u64 - 1, p), mod_pow32(n as u32, p as u64 - 2, p));
        let order = spectrum_order(n);
        let tw = dyn_ntt_table32::<P>(n);
        for case in 0..3 {
            let x: Vec<u32> = (0..n).map(|_| if case == 0 { p - 1 } else { rng.gen_range(0..p) }).collect();
            let want = sums32::<P>(&x, w);
            let mut got = x.clone();
            ntt32::<P, NTTForward>(&mut got, &tw, &SERIAL);
            assert!((0..n).all(|slot| got[slot] == want[order[slot]]), "forward at {n} points");
            let read = NttSpectrum::new(&got);
            assert!((0..n).all(|k| read[k] == want[k]), "forward at {n} points, read by frequency");
            let mut natural = got.clone();
            ntt_natural_order(&mut natural, &SERIAL);
            assert!(natural == want, "forward at {n} points, in the frequencies' order");
            ntt_transform_order(&mut natural, &SERIAL);
            assert!(natural == got, "the spectrum of {n} points, back in a transform's order");
            ntt32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            assert!(got == x, "backward after forward at {n} points");

            let want: Vec<u32> = sums32::<P>(&x, w_inv).iter().map(|&sum| mod_mul32(sum, n_inv, p)).collect();
            let mut got = x.clone();
            ntt_transform_order(&mut got, &SERIAL);
            ntt32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            assert!(got == want, "backward at {n} points");
        }
    }
}

// `reorder` both ways and `NttSpectrum` against `spectrum_order`, at sizes reaching each path.
#[test]
fn test_points_go_to_their_frequencies() {
    let large = [
        1usize << 12, 1 << 13, 1 << 14, 1 << 15, 1 << 18, 3 << 10, 5 << 9, 9 << 8, 15 << 7, 15 << 8, 3 << 14, 15 << 11,
        3 << 17, 5 << 16, 15 << 14, 9 << 17, 7 << 10, 21 << 7, 21 << 8, 25 << 7, 25 << 8, 27 << 7, 27 << 8, 45 << 6,
        45 << 7, 135 << 4, 135 << 5, 135 << 13,
    ];
    for n in sizes64(2000).into_iter().chain(large) {
        let order = spectrum_order(n);
        assert!((0..n).all(|slot| frequency(n, slot) == order[slot]), "the frequencies' slots at {n} points");
        let slots: Vec<u32> = (0..n as u32).collect();
        let mut want = vec![0u32; n];
        (0..n).for_each(|slot| want[order[slot]] = slot as u32);
        for budget in [1usize, 2, 3, usize::MAX] {
            let mut got = slots.clone();
            reorder(&mut got, false, budget, &SERIAL);
            assert!(got == want, "{n} points in order, budget {budget}");
            reorder(&mut got, true, budget, &SERIAL);
            assert!(got == slots, "{n} points back in a transform's order, budget {budget}");
        }
        let read = NttSpectrum::new(&slots);
        assert!((0..n).all(|slot| read.slot(order[slot]) == slot && read[order[slot]] == slot as u32), "{n} points read by frequency");
        let mut got: Vec<u64> = (0..n as u64).collect();
        reorder(&mut got, false, 1, &SERIAL);
        assert!(got.iter().zip(&want).all(|(&g, &w)| g == w as u64), "{n} words in order");
        reorder(&mut got, true, 1, &SERIAL);
        assert!(got.iter().enumerate().all(|(slot, &g)| g == slot as u64), "{n} words back in a transform's order");
    }
}

#[test]
fn test_transforms_match_the_sums() {
    each_prime32!(transforms_match, u64, 0xd1f);
    each_prime32!(caller_transforms_match, u64, 0xca11);
}

// `ntt32`/`ntt64` and both orders on the pool, at sizes whose passes are cut (asserted).
#[test]
fn test_split_caller_transforms_match() {
    let mut rng = StdRng::seed_from_u64(0xca12);
    for n in [1usize << 18, 3 << 17, 5 << 16] {
        assert!(SPLIT.cut_last.grain(n, core_splits(n, &SPLIT)) < n / 4 && pool_grain(n, &SPLIT) != usize::MAX, "{n} points are not cut");
        let order = spectrum_order(n);

        let p = P1::P;
        let tw = dyn_ntt_table32::<P1>(n);
        let n_inv = mod_pow32(n as u32, p as u64 - 2, p);
        let x: Vec<u32> = (0..n).map(|_| rng.gen_range(0..p)).collect();
        let (mut forward, mut lazy) = (x.clone(), x.clone());
        transform32::<P1, NTTForward>(&mut forward, &tw, &SERIAL);
        transform32::<P1, NTTBackward>(&mut lazy, &tw, &SERIAL);
        forward.iter_mut().for_each(|sum| *sum %= p);
        let backward: Vec<u32> = (0..n).map(|j| mod_mul32(lazy[(n - j) % n] % p, n_inv, p)).collect();
        for gates in [&SERIAL, &SPLIT] {
            let (mut got, mut inverse) = (x.clone(), x.clone());
            ntt32::<P1, NTTForward>(&mut got, &tw, gates);
            ntt32::<P1, NTTBackward>(&mut inverse, &tw, gates);
            assert!(got == forward && inverse == backward, "a caller's transforms of {n} points, {gates:?}");
            ntt_natural_order(&mut got, gates);
            assert!((0..n).all(|slot| got[order[slot]] == forward[slot]), "{n} points in the frequencies' order, {gates:?}");
            ntt_transform_order(&mut got, gates);
            assert!(got == forward, "{n} points back in a transform's order, {gates:?}");
        }

        let p = Q1::P;
        let tw = dyn_ntt_table64::<Q1>(n);
        let n_inv = mod_pow64(n as u64, p - 2, p);
        let x: Vec<u64> = (0..n).map(|_| word(&mut rng, p)).collect();
        let (mut forward, mut plain) = (x.clone(), x.clone());
        ntt64_reduced::<Q1, NTTForward>(&mut forward, &tw);
        ntt64_reduced::<Q1, NTTBackward>(&mut plain, &tw);
        let backward: Vec<u64> = (0..n).map(|j| mod_mul64(plain[(n - j) % n], n_inv, p)).collect();
        for gates in [&SERIAL, &SPLIT] {
            let (mut got, mut inverse) = (x.clone(), x.clone());
            ntt64::<Q1, NTTForward>(&mut got, &tw, gates);
            ntt64::<Q1, NTTBackward>(&mut inverse, &tw, gates);
            assert!(got == forward && inverse == backward, "a caller's 60-bit transforms of {n} points, {gates:?}");
            ntt_natural_order(&mut got, gates);
            assert!((0..n).all(|slot| got[order[slot]] == forward[slot]), "{n} words in the frequencies' order, {gates:?}");
        }
    }
}

// A 60-bit lane form against a word, at the ends and at random.
fn lanes64_agree_with<V: Lanes64>(name: &str) {
    let mut rng = StdRng::seed_from_u64(0x64a9e5);
    let lane = |rng: &mut StdRng| match rng.gen_range(0..12) {
        0 => 0,
        1 => u64::MAX,
        2 => 1 << 63,
        3 => (1 << 63) - 1,
        4 => u32::MAX as u64,
        5 => 1 << 32,
        6 => u64::MAX << 32,
        7 => rng.gen::<u32>() as u64,
        _ => rng.gen(),
    };
    let lanes = |v: V| {
        let mut out = [0u64; MAX_LANES64];
        unsafe { v.store(out.as_mut_ptr()) };
        out[..V::N].to_vec()
    };
    let high = |a: u64, b: u64| ((a as u128 * b as u128) >> 64) as u64;
    for _ in 0..5_000 {
        let a: Vec<u64> = (0..V::N).map(|_| lane(&mut rng)).collect();
        let b: Vec<u64> = (0..V::N).map(|_| lane(&mut rng)).collect();
        let (va, vb) = unsafe { (V::load(a.as_ptr()), V::load(b.as_ptr())) };
        let each = |f: &dyn Fn(u64, u64) -> u64| a.iter().zip(&b).map(|(&a, &b)| f(a, b)).collect::<Vec<_>>();
        assert!(lanes(va) == a && lanes(V::splat(a[0])) == vec![a[0]; V::N], "{name}: load, store, splat");
        assert!(lanes(va.vadd(vb)) == each(&u64::wrapping_add), "{name}: vadd of {a:?}, {b:?}");
        assert!(lanes(va.vsub(vb)) == each(&u64::wrapping_sub), "{name}: vsub of {a:?}, {b:?}");
        assert!(lanes(va.mul_lo(vb)) == each(&u64::wrapping_mul), "{name}: mul_lo of {a:?}, {b:?}");
        assert!(lanes(va.vxor(vb)) == each(&core::ops::BitXor::bitxor), "{name}: vxor of {a:?}, {b:?}");
        assert!(lanes(va.mul_hi(vb)) == each(&high), "{name}: mul_hi of {a:?}, {b:?}");
        for p in NTT_PRIMES64 {
            let vp = V::splat(p);
            assert!(lanes(va.mul_lo_p(vp)) == a.iter().map(|&x| x.wrapping_mul(p)).collect::<Vec<_>>(), "{name}: mul_lo_p of {a:?} by {p}");
            assert!(lanes(va.mul_hi_p(vp)) == a.iter().map(|&x| high(x, p)).collect::<Vec<_>>(), "{name}: mul_hi_p of {a:?} by {p}");
            assert!(lanes(vb.sub_mul_lo_p(va, vp)) == b.iter().zip(&a).map(|(&y, &x)| y.wrapping_sub(x.wrapping_mul(p))).collect::<Vec<_>>(), "{name}: sub_mul_lo_p");
            assert!(lanes(vb.sub_mul_hi_p(va, vp)) == b.iter().zip(&a).map(|(&y, &x)| y.wrapping_sub(high(x, p))).collect::<Vec<_>>(), "{name}: sub_mul_hi_p");
        }
        let mixed_p: Vec<u64> = (0..V::N).map(|j| NTT_PRIMES64[j % 3]).collect();
        let vmp = unsafe { V::load(mixed_p.as_ptr()) };
        assert!(lanes(va.mul_lo_p(vmp)) == a.iter().zip(&mixed_p).map(|(&x, &p)| x.wrapping_mul(p)).collect::<Vec<_>>(), "{name}: mul_lo_p mixed");
        assert!(lanes(va.mul_hi_p(vmp)) == a.iter().zip(&mixed_p).map(|(&x, &p)| high(x, p)).collect::<Vec<_>>(), "{name}: mul_hi_p mixed");
        assert!(lanes(vb.sub_mul_lo_p(va, vmp)) == b.iter().zip(&a).zip(&mixed_p).map(|((&y, &x), &p)| y.wrapping_sub(x.wrapping_mul(p))).collect::<Vec<_>>(), "{name}: sub_mul_lo_p mixed");
        assert!(lanes(vb.sub_mul_hi_p(va, vmp)) == b.iter().zip(&a).zip(&mixed_p).map(|((&y, &x), &p)| y.wrapping_sub(high(x, p))).collect::<Vec<_>>(), "{name}: sub_mul_hi_p mixed");
        assert!(each(&mul_hi_halves) == each(&high), "the high word from halves, of {a:?}, {b:?}");
        assert!(va.top() == *a.iter().max().unwrap(), "{name}: top of {a:?}");
        assert!(lanes(va.reverse()).iter().rev().eq(a.iter()), "{name}: reverse");

        let kp: Vec<u64> = (0..V::N).map(|_| [1, 2, 1 << 63, rng.gen_range(1..=1 << 63)][rng.gen_range(0..4)]).collect();
        let x: Vec<u64> = kp.iter().map(|&kp| [0, kp - 1, kp, kp - 1 + kp, word(&mut rng, kp) + word(&mut rng, kp)][rng.gen_range(0..5)]).collect();
        let (vx, vkp) = unsafe { (V::load(x.as_ptr()), V::load(kp.as_ptr())) };
        let want: Vec<u64> = x.iter().zip(&kp).map(|(&x, &kp)| if x < kp { x } else { x - kp }).collect();
        assert!(lanes(vx.under(vkp)) == want, "{name}: under of {x:?} by {kp:?}");
        for p in NTT_PRIMES64 {
            let p16 = 16 * p;
            let want_any: Vec<u64> = a.iter().map(|&v| if v < p16 { v } else { v - p16 }).collect();
            assert!(lanes(va.under_any(V::splat(p16))) == want_any, "{name}: under_any of {a:?} by 16*{p}");
        }
        let any_kp: Vec<u64> = (0..V::N).map(|_| [0, 1, 1 << 63, (1 << 63) + 1, u64::MAX, rng.gen()][rng.gen_range(0..6)]).collect();
        let vany_kp = unsafe { V::load(any_kp.as_ptr()) };
        let want_any: Vec<u64> = a.iter().zip(&any_kp).map(|(&v, &k)| if v < k { v } else { v - k }).collect();
        assert!(lanes(va.under_any(vany_kp)) == want_any, "{name}: under_any of {a:?} by {any_kp:?}");

        let (p, w) = (Q3::P, rng.gen_range(0..Q3::P));
        let pair = [w, shoup64(w, p)];
        let want: Vec<u64> = a.iter().map(|&a| mul_shoup64(a, pair, p)).collect();
        assert!(lanes(shoup_on(va, splat2(pair), V::splat(p))) == want, "{name}: shoup_on of {a:?} by {w}");

        let words: Vec<u64> = (0..4 * V::N).map(|_| rng.gen()).collect();
        let (two, four) = unsafe { (V::load2(words.as_ptr()), V::load4(words.as_ptr())) };
        for k in 0..4 {
            let every = |step: usize| words[k..].iter().step_by(step).take(V::N).copied().collect::<Vec<_>>();
            assert!(k >= 2 || lanes(two[k]) == every(2), "{name}: load2, vector {k}");
            assert!(lanes(four[k]) == every(4), "{name}: load4, vector {k}");
        }
        let mut back = vec![0u64; 4 * V::N];
        unsafe { V::store4(four, back.as_mut_ptr()) };
        assert!(back == words, "{name}: store4 after load4");
        let x: Vec<u64> = (0..V::N).map(|_| word(&mut rng, 16 * p)).collect();
        let y: Vec<u64> = (0..V::N).map(|_| word(&mut rng, 16 * p)).collect();
        let (vx, vy) = unsafe { (V::load(x.as_ptr()), V::load(y.as_ptr())) };
        let narrow = |y: u64| Lanes64::settled::<Q3>(y);
        assert!(y.iter().all(|&y| narrow(y) < 2 * p && narrow(y) % p == y % p), "a word settled, of {y:?}");
        let want: Vec<u64> = x.iter().zip(&y).map(|(&x, &y)| mont_mul_lazy64(x, narrow(y), p, Q3::P_INV)).collect();
        assert!(lanes(point_on::<V, Q3>(vx, vy)) == want, "{name}: point_on of {x:?}, {y:?}");
    }
}

// A vector form against one lane, at the ends and at random (with `rounding`, the rounding high
// multiply too).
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
        check(va.shr1(), |a, _| a >> 1, "shr1");
        if rounding {
            let doubled = |a: u32, b: u32| ((a as i32 as i64 * b as i32 as i64) >> 31).min(i32::MAX as i64) as u32;
            check(va.mul_hi_dbl(vb), doubled, "mul_hi_dbl");
            check(va.half_sub(vb), |a, b| ((a as i32 as i64 - b as i32 as i64) >> 1) as u32, "half_sub");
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

pub(super) fn lanes_in_use() -> &'static str {
    match ntt_lanes() {
        16 => "AVX-512",
        8 => "AVX2",
        4 if cfg!(all(target_arch = "aarch64", target_feature = "neon")) => "NEON",
        4 => "WebAssembly SIMD",
        _ => "one lane",
    }
}

// The one-permute shuffle tables against a split and a join, for every width and half-size.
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

    // AVX-512's 64-bit permute tables, followed as the permute follows them.
    let pick = |a: [u64; 8], by: &[i64; 8], b: [u64; 8]| by.map(|w| if w < 8 { a[w as usize] } else { b[w as usize - 8] });
    let t = &super::field::PICK64;
    let words: [u64; 32] = std::array::from_fn(|w| w as u64);
    let v: [[u64; 8]; 4] = std::array::from_fn(|k| std::array::from_fn(|j| words[8 * k + j]));
    let two = [pick(v[0], &t.evens, v[1]), pick(v[0], &t.odds, v[1])];
    let (e01, o01) = (pick(v[0], &t.fours_low, v[1]), pick(v[0], &t.fours_high, v[1]));
    let (e23, o23) = (pick(v[2], &t.fours_low, v[3]), pick(v[2], &t.fours_high, v[3]));
    let four = [pick(e01, &t.low_halves, e23), pick(e01, &t.high_halves, e23), pick(o01, &t.low_halves, o23), pick(o01, &t.high_halves, o23)];
    for k in 0..4 {
        assert!(k >= 2 || two[k] == std::array::from_fn(|j| (2 * j + k) as u64), "AVX-512's load2, vector {k}");
        assert!(four[k] == std::array::from_fn(|j| (4 * j + k) as u64), "AVX-512's load4, vector {k}");
    }
    let [a, b, c, d] = four;
    let (ab_low, ab_high) = (pick(a, &t.turn_low, b), pick(a, &t.turn_high, b));
    let (cd_low, cd_high) = (pick(c, &t.turn_low, d), pick(c, &t.turn_high, d));
    let back = [pick(ab_low, &t.pairs_low, cd_low), pick(ab_low, &t.pairs_high, cd_low), pick(ab_high, &t.pairs_low, cd_high), pick(ab_high, &t.pairs_high, cd_high)];
    assert!(back == v, "AVX-512's store4 after its load4");
    assert!(pick(v[0], &t.reversed, v[0]) == std::array::from_fn(|j| v[0][7 - j]), "AVX-512's reverse");
}

#[test]
fn test_vector_lanes_agree_with_one() {
    lanes_agree_with::<u32>("u32", true);
    narrow_shuffles_agree::<u32>("u32");
    lanes64_agree_with::<u64>("u64");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        lanes_agree_with::<super::field::Neon>("NEON", true);
        narrow_shuffles_agree::<super::field::Neon>("NEON");
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            lanes_agree_with::<super::field::Avx2>("AVX2", false);
            narrow_shuffles_agree::<super::field::Avx2>("AVX2");
            lanes64_agree_with::<super::field::Avx2x64>("AVX2, 64-bit lanes");
        } else {
            // Run under Rosetta with ROSETTA_ADVERTISE_AVX=1 to check these.
            println!("AVX2 lanes NOT checked: this CPU reports no AVX2");
        }
        if std::is_x86_feature_detected!("avx512f") {
            lanes_agree_with::<super::field::Avx512>("AVX-512", false);
            narrow_shuffles_agree::<super::field::Avx512>("AVX-512");
        } else {
            println!("AVX-512 lanes NOT checked: this CPU reports no AVX-512F");
        }
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq") {
            lanes64_agree_with::<super::field::Avx512x64>("AVX-512, 64-bit lanes");
        } else {
            println!("AVX-512's 64-bit lanes NOT checked: this CPU reports no AVX-512F with DQ");
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        lanes_agree_with::<super::field::Wasm>("WebAssembly SIMD", false);
        narrow_shuffles_agree::<super::field::Wasm>("WebAssembly SIMD");
        lanes64_agree_with::<super::field::Wasm64>("WebAssembly SIMD, 64-bit lanes");
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    println!("WebAssembly SIMD lanes NOT checked: built without simd128");
    println!("kernels run on: {}", lanes_in_use());
}

// What the crate finds asking the CPU by `core` alone (`field::cpu`) against what `std` finds: the
// same answer for each of the three, which is what the AVX2 and AVX-512 wrappers are sound by. A build
// with AVX2 compiled in asks nothing.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[test]
fn test_the_cpu_is_asked_as_std_asks() {
    let found = cpu::found();
    assert!(found != 0 && cpu::found() == found, "the CPU asked twice: {found:#x}, then {:#x}", cpu::found());
    let asked = [
        ("AVX2", cpu::AVX2, std::is_x86_feature_detected!("avx2")),
        ("AVX-512F", cpu::AVX512F, std::is_x86_feature_detected!("avx512f")),
        ("AVX-512DQ", cpu::AVX512DQ, std::is_x86_feature_detected!("avx512dq")),
    ];
    for (name, bit, std_has) in asked {
        assert!((found & bit != 0) == std_has, "{name}: the crate found {}, std {std_has}", found & bit != 0);
        println!("{name}: {}", if std_has { "found, as std finds it" } else { "not found, as std finds none" });
    }
}

fn load_one_lane<P: NTTPrime32>(src: &[u64], dst: &mut [u32]) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: as `load` has it.
        unsafe {
            let last = Shared(dst.as_mut_ptr().add(dst.len() - 1));
            load_stretch_on::<u32, P>(rest, last, 0, rest.len());
        }
    }
}

fn load_top_one_lane<P: NTTPrime32>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32]) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    // SAFETY: as `load_top` has it.
    unsafe { load_top_stretch_on::<u32, P>(rest, dst, h, w, wp, 0, rest.len()) };
}

fn stage_stretches_agree<P: NTTPrime32, D: NTTDir>(x: &[u32], radix: usize, w: &[u32], wp: &[u32], grain: usize) {
    let n = x.len();
    let (mut got, mut want) = (x.to_vec(), x.to_vec());
    let at = Shared(got.as_mut_ptr());
    stretches(n / radix, grain, usize::MAX, &|from, to| stage_stretch::<P, D>(at, n, radix, w, wp, from, to, Knobs32::of(&SERIAL)));
    // SAFETY: the stage's tables for this length.
    unsafe { stage_on::<u32, P, D>(&mut want, radix, w, wp, Knobs32::of(&SERIAL)) };
    assert!(got == want, "radix-{radix} stage of {n} points in stretches of {grain} on {}", lanes_in_use());
}

// The kernels in this machine's lanes against one lane, to the bit; pooled passes whole and cut fine.
fn kernels_agree<P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    let mut sizes = sizes32::<P>(27 << 13);
    sizes.retain(|&n| n <= 64 || (1 << 11..=1 << 13).contains(&n) || n == 1 << 14 || n == 27 << 13);
    for n in sizes {
        let mut table = vec![0u64; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        for case in 0..2 {
            let mut fill = |bound: u32| -> Vec<u32> {
                (0..n).map(|_| if case == 0 { bound - 1 } else { lane(&mut rng, p, bound) }).collect()
            };
            let x = fill(2 * p);
            let (mut got, mut want) = (x.clone(), x.clone());
            transform32::<P, NTTForward>(&mut got, &tw, &SERIAL);
            ntt_one_lane::<P, NTTForward>(&mut want, &tw, &SERIAL);
            assert!(got == want, "forward at {n} points on {}", lanes_in_use());

            let y = fill(2 * p);
            let grain = 32 + n / 7;
            for (b, narrow) in [(Some(&y[..]), false), (None, false), (Some(&y[..]), true), (None, true)] {
                let (mut want, mut whole, mut cut) = (got.clone(), got.clone(), got.clone());
                typed!(N = narrow => {
                    // SAFETY: n points of `want`, and of `y`.
                    unsafe { pointwise_stretch_on::<u32, P, N>(Shared(want.as_mut_ptr()), b, 0, n) };
                    pointwise32::<P, N>(&mut whole, b, usize::MAX, 1);
                    pointwise32::<P, N>(&mut cut, b, grain, usize::MAX);
                });
                assert!(want == whole && want == cut, "pointwise product of {n} points (narrow: {narrow}) on {}", lanes_in_use());
            }

            let wide = fill(4 * p);
            let (mut got, mut want) = (wide.clone(), wide.clone());
            transform32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            ntt_one_lane::<P, NTTBackward>(&mut want, &tw, &SERIAL);
            assert!(got == want, "backward at {n} points on {}", lanes_in_use());

            let residues: Vec<u32> = x.iter().map(|&x| x % p).collect();
            let (mut got, mut lazy) = (residues.clone(), residues.clone());
            ntt32::<P, NTTForward>(&mut got, &tw, &SERIAL);
            ntt_one_lane::<P, NTTForward>(&mut lazy, &tw, &SERIAL);
            assert!(got.iter().zip(&lazy).all(|(&g, &l)| g == l % p), "a caller's forward at {n} points on {}", lanes_in_use());
            let (mut got, mut lazy) = (residues.clone(), residues);
            ntt32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            ntt_one_lane::<P, NTTBackward>(&mut lazy, &tw, &SERIAL);
            let n_inv = mod_pow32(n as u32, p as u64 - 2, p);
            let turned = |j: usize| mod_mul32(lazy[(n - j) % n] % p, n_inv, p);
            assert!((0..n).all(|j| got[j] == turned(j)), "a caller's backward at {n} points on {}", lanes_in_use());

            let radix = ntt_radix(n);
            if radix != 2 {
                let (w, wp) = tw.stage(radix, n);
                let grain = 32 + n / radix / 5;
                stage_stretches_agree::<P, NTTForward>(&x, radix, w, wp, grain);
                stage_stretches_agree::<P, NTTBackward>(&wide, radix, w, wp, grain);
            }

            let limbs: Vec<u64> = (0..n - case * (n % 13)).map(|_| rng.gen()).collect();
            let (mut got, mut want, mut cut) = (vec![1u32; n], vec![2u32; n], vec![3u32; n]);
            load32::<P>(&limbs, &mut got, usize::MAX, 1);
            load_one_lane::<P>(&limbs, &mut want);
            load32::<P>(&limbs, &mut cut, grain, usize::MAX);
            assert!(got == want && cut == want, "load of {} limbs at {n} points on {}", limbs.len(), lanes_in_use());

            if n.is_power_of_two() && n >= 4 {
                let (w, wp) = tw.core();
                let len = n / 2 + 1 - case * (n % 13).min(n / 2);
                let limbs: Vec<u64> = (0..len).map(|_| rng.gen()).collect();
                let limbs = &limbs[..];
                load_top::<P>(limbs, &mut got, w, wp, usize::MAX, 1);
                load_top_one_lane::<P>(limbs, &mut want, w, wp);
                load_top::<P>(limbs, &mut cut, w, wp, grain, usize::MAX);
                assert!(got == want && cut == want, "fused load of {} limbs at {n} points on {}", limbs.len(), lanes_in_use());
                let mut whole = vec![3u32; n];
                load32::<P>(limbs, &mut whole, usize::MAX, 1);
                transform32::<P, NTTForward>(&mut whole, &tw, &SERIAL);
                let (lower, upper) = got.split_at_mut(n / 2);
                transform32::<P, NTTForward>(lower, &tw, &SERIAL);
                transform32::<P, NTTForward>(upper, &tw, &SERIAL);
                assert!(got.iter().zip(&whole).all(|(&g, &w)| g % p == w % p && g < 2 * p), "fused load at {n} points");
            }
        }
    }
}

// The words a spectrum's arithmetic leaves on either tier, at lengths that are not whole vectors.
fn spectra_leave(seed: u64, pool: bool, t: &Tuning) -> Vec<Vec<u64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for len in [3usize, 17, 100, 333, 1000, 5000] {
        let t = t.with_twist_run(16);
        let plan = if pool { SpectrumPlan::cpu32(len, Bound::Signed(170), &t) } else { SpectrumPlan::cpu64(len, Bound::Signed(170), &t) }.unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![0u64; 5 * w];
        let mut parts = store.chunks_exact_mut(w);
        let operand = |rng: &mut StdRng, storage| plan.forward(&(0..len / 3 + 1).map(|_| rng.gen()).collect::<Vec<u64>>(), storage);
        let (x, y, z) = (operand(&mut rng, parts.next().unwrap()), operand(&mut rng, parts.next().unwrap()), operand(&mut rng, parts.next().unwrap()));
        out.push(x.words().to_vec());
        let mut acc = plan.zeroed(parts.next().unwrap());
        acc.mul_add_shifted(&x, &y, 64 * (len as u64 / 4) + 7, Sign::Minus);
        out.push(acc.words().to_vec());
        acc.mul_add(&y, &z);
        acc.mul_add_shifted(&z, &z, 33, Sign::Plus);
        acc.mul_add_shifted(&x, &z, 64 + 1, Sign::Minus);
        out.push(acc.words().to_vec());
        acc.mul_assign(&y);
        out.push(acc.words().to_vec());
        acc.square();
        out.push(acc.words().to_vec());
        let mut other = plan.zeroed(parts.next().unwrap());
        other.mul_add_shifted(&x, &x, 64 * 2, Sign::Plus);
        out.push(other.words().to_vec());
        // Fused `mul_add_terms`: fresh & non-fresh, plain/scaled/twisted, shared operands,
        // squares, split 5..=8 sub-batches, and wide (`forward()`) + multi-batch transition.
        let mut fused = vec![0u64; w];
        let mut f = plan.zeroed(&mut fused);
        // Fresh 2-term plain (`Fused2Kernel64<On>` `under(4p)` + `Shared2XX`).
        f.mul_add_terms(&[(&x, &y, 0, Sign::Minus), (&x, &z, 0, Sign::Minus)]);
        out.push(f.words().to_vec());
        // Non-fresh 3-term twisted/plain (`Cycle3`).
        f.mul_add_terms(&[
            (&x, &y, 0, Sign::Plus),
            (&y, &z, 64 * (len as u64 / 4) + 7, Sign::Minus),
            (&z, &x, 64 + 1, Sign::Plus),
        ]);
        out.push(f.words().to_vec());
        // Non-fresh 3-term squares (`Squares<3>`).
        f.mul_add_terms(&[
            (&x, &x, 64 * 2, Sign::Minus),
            (&y, &y, 13, Sign::Plus),
            (&z, &z, 64, Sign::Minus),
        ]);
        out.push(f.words().to_vec());
        // Non-fresh 4-term plain/scaled (`Distinct<4>`).
        f.mul_add_terms(&[(&x, &y, 0, Sign::Minus), (&x, &z, 19, Sign::Plus), (&y, &z, 0, Sign::Minus), (&z, &y, 7, Sign::Plus)]);
        out.push(f.words().to_vec());
        // Non-fresh 2-term twisted+plain (`Shared2YX`).
        f.mul_add_terms(&[(&x, &y, 0, Sign::Plus), (&y, &z, 64 * 3, Sign::Minus)]);
        out.push(f.words().to_vec());
        // Fresh 5-term plain/scaled (`dispatch_plain_sub` split 3+2 + `Star3` + `Squares<2>`).
        let mut f2 = plan.zeroed(&mut fused);
        f2.mul_add_terms(&[
            (&x, &y, 0, Sign::Plus),
            (&x, &z, 0, Sign::Minus),
            (&y, &z, 0, Sign::Plus),
            (&x, &x, 11, Sign::Minus),
            (&z, &z, 17, Sign::Plus),
        ]);
        out.push(f2.words().to_vec());
        // Non-fresh 6-term mixed (`dispatch_mixed_sub` split 4+2 + `Squares<4>`).
        f2.mul_add_terms(&[
            (&x, &x, 64, Sign::Minus),
            (&y, &y, 64 * 2 + 5, Sign::Minus),
            (&z, &z, 9, Sign::Minus),
            (&x, &x, 0, Sign::Minus),
            (&y, &z, 0, Sign::Plus),
            (&x, &y, 13, Sign::Minus),
        ]);
        out.push(f2.words().to_vec());
        // Wide (`forward()`) followed by 9 terms (batch 1 wide fallback -> batch 2 fused).
        let mut f3 = plan.forward(&(0..len / 3 + 1).map(|_| rng.gen()).collect::<Vec<u64>>(), &mut fused);
        f3.mul_add_terms(&[
            (&x, &y, 0, Sign::Minus),
            (&y, &z, 7, Sign::Plus),
            (&z, &x, 0, Sign::Minus),
            (&x, &x, 0, Sign::Plus),
            (&y, &y, 13, Sign::Minus),
            (&z, &z, 0, Sign::Plus),
            (&x, &z, 3, Sign::Minus),
            (&y, &x, 0, Sign::Plus),
            (&z, &y, 5, Sign::Minus),
        ]);
        out.push(f3.words().to_vec());
    }
    out
}

#[test]
fn test_kernels_agree_with_one_lane() {
    // The forms are the build's, so the test cap (`cap_lanes`) runs the narrower ones; every form gives
    // the same values.
    let widest = spectra_leave(0x5ba, true, &SERIAL);
    cap_lanes(1);
    let one = spectra_leave(0x5ba, true, &SERIAL);
    cap_lanes(usize::MAX);
    assert!(widest == one, "a spectrum's words in {} lanes against one", ntt_lanes());
    each_prime32!(kernels_agree, u64, 0x51d);
    let mut seen = vec![ntt_lanes()];
    for cap in [8, 4, 1] {
        cap_lanes(cap);
        if !seen.contains(&ntt_lanes()) {
            seen.push(ntt_lanes());
            kernels_agree::<P1>(0x51d ^ cap as u64);
            kernels_agree::<P3>(0x51d ^ cap as u64);
        }
    }
    cap_lanes(usize::MAX);
    // The 60-bit kernels capped to one lane are the reference.
    cap_lanes(1);
    let (one, mut seen) = (kernels64_leave(0x64d), vec![1]);
    for cap in [4, 8, 16] {
        cap_lanes(cap);
        let has = ntt_lanes64();
        if !seen.contains(&has) {
            seen.push(has);
            assert!(kernels64_leave(0x64d) == one, "the 60-bit tier's kernels in {has} lanes against one");
        }
    }
    cap_lanes(usize::MAX);
    if seen.len() == 1 {
        println!("the 60-bit tier's vector kernels NOT checked: this machine runs it a word at a time");
    }
}

fn kernels64_leave(seed: u64) -> Vec<Vec<u64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let (p, mut out) = (Q2::P, Vec::new());
    let (serial, split) = (SERIAL, SPLIT);
    let large = [1usize << 13, 1 << 14, 3 << 13, 5 << 12, 7 << 12, 9 << 12, 15 << 12].map(|n| (n, &serial));
    let split = [(1usize << 16, &split), (15 << 14, &split)];
    for (n, gates) in sizes64(300).into_iter().map(|n| (n, &serial)).chain(large).chain(split) {
        let tw = dyn_ntt_table64::<Q2>(n);
        for (bound, inverse) in [(16, false), (4, true)] {
            let mut x: Vec<u64> = (0..n).map(|_| word(&mut rng, bound * p)).collect();
            if inverse {
                transform64::<Q2, NTTBackward>(&mut x, &tw, gates, 16);
            } else {
                transform64::<Q2, NTTForward>(&mut x, &tw, gates, 16);
            }
            out.push(x);
        }
        let mut x: Vec<u64> = (0..n).map(|_| word(&mut rng, p)).collect();
        ntt64::<Q2, NTTForward>(&mut x, &tw, gates);
        out.push(x.clone());
        x.reverse();
        ntt64::<Q2, NTTBackward>(&mut x, &tw, gates);
        out.push(x);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..n).map(|_| rng.gen()).collect(), (0..n - n / 3).map(|_| rng.gen()).collect());
        let (mut res, mut second) = (vec![0u64; n], vec![0u64; n]);
        ntt_convolution64::<Q2>(&a, &b, &mut res, &tw, &mut second, gates);
        out.push(res.clone());
        ntt_sqr_convolution64::<Q2>(&a, &mut res, &tw, gates);
        out.push(res);
    }
    out.extend(spectra_leave(seed ^ 0x5b, false, &serial));
    out
}

// Both convolutions against the cyclic sum at every size to 2,000 points.
fn convolutions_match<P: NTTPrime32>((gates, seed): (&'static Tuning, u64)) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P as u64;
    for n in sizes32::<P>(2000) {
        let len = n.min(48);
        let limb = |rng: &mut StdRng| match rng.gen_range(0..8) {
            0 => 0,
            1 => u64::MAX,
            2 => p - 1,
            _ => rng.gen(),
        };
        let a: Vec<u64> = (0..rng.gen_range(1..=len)).map(|_| limb(&mut rng)).collect();
        let b: Vec<u64> = (0..len).map(|_| limb(&mut rng)).collect();

        // Scratch comes dirty.
        let mut table = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0x5ca7_c4ed; n];
        let mut second = vec![0x5ca7_c4ed; n];

        ntt_convolution32::<P>(&a, &b, &mut res, &tw, &mut second, gates);
        assert_eq!(read32::<P>(&res), cyclic(&a, &b, n, P::P as u64), "product at {n} points, {gates:?}");

        ntt_sqr_convolution32::<P>(&b, &mut res, &tw, gates);
        assert_eq!(read32::<P>(&res), cyclic(&b, &b, n, P::P as u64), "square at {n} points, {gates:?}");

        let tw = dyn_ntt_table32::<P>(n);
        ntt_convolution32::<P>(&b, &a, &mut res, &tw, &mut second, gates);
        assert_eq!(read32::<P>(&res), cyclic(&a, &b, n, P::P as u64), "product at {n} points on the cache");

        dense_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
    }
}

// The cyclic convolution mod p, times n, as `read32`/`read64` give a convolution's result.
fn cyclic(a: &[u64], b: &[u64], n: usize, p: u64) -> Vec<u64> {
    let mut want = vec![0u64; n];
    for (j, &y) in b.iter().enumerate().filter(|(_, &y)| y != 0) {
        for (i, &x) in a.iter().enumerate() {
            let at = &mut want[(i + j) % n];
            *at = (*at + mod_mul64(x % p, y % p, p)) % p;
        }
    }
    want.iter().map(|&c| mod_mul64(c, n as u64 % p, p)).collect()
}

// The tests' own tunings: `SERIAL` never uses the pool; `ON_POOL` splits everything; `SPLIT` is that as
// code under a public call sees it.
pub(crate) const SERIAL: Tuning = Tuning::FLOOR
    .with_leaf_log(12)
    .with_load_top_from(Some(512))
    .with_prefetch_from(Some(1 << 18))
    .with_prefetch_ahead(256)
    .with_crt_block(256)
    .with_tile_ahead(4)
    .with_tile_ask_from(Some(8 << 20))
    .with_line(128)
    .with_leaf64(1 << 12)
    .with_tile64(1 << 9)
    .with_top8_min(Some(1 << 11))
    .with_cut_light(Cut { least: 1 << 15, count: 8 })
    .with_cut_stage(Cut { least: 1 << 12, count: 4 })
    .with_cut_core(Cut { least: 1 << 12, count: 1 })
    .with_cut_crt(Cut { least: 1 << 12, count: 4 })
    .with_cut_last(Cut { least: 1 << 15, count: 8 })
    .with_chunk_ratio(5)
    .with_chunk_max(1 << 19)
    .with_chunk_max64(1 << 18)
    .with_chunk_min_short(256);
pub(crate) const ON_POOL: Tuning = SERIAL.with_pool_from(Some(0)).with_pool_from64(Some(0)).with_split_from(Some(0));

// What a buffer the crate must fill, or must not read, holds before a call.
const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;
pub(crate) const SPLIT: Tuning = ON_POOL.pooled();
// `SPLIT` with stages cut from 256 points.
const FINE: Tuning = SPLIT.with_cut_stage(Cut { least: 1 << 8, count: 4 });

// A convolution's coefficients times its size mod P: a point times 2^32.
fn read32<P: NTTPrime32>(res: &[u32]) -> Vec<u64> {
    assert!(res.iter().all(|&r| r < 4 * P::P));
    res.iter().map(|&r| Montgomery::<P>::to(r as u64).val() as u64).collect()
}

#[test]
fn test_convolutions_match_the_cyclic_sum() {
    for gates in [&SERIAL, &SPLIT] {
        each_prime32!(convolutions_match, (&'static Tuning, u64), (gates, 0x9a7e));
    }
}

// Every result point in play: a mostly-zero result would hide a skipped butterfly.
fn dense_convolution_matches<P: NTTPrime32>(n: usize, tw: &impl NTTTwidles32<P>, rng: &mut StdRng, gates: &Tuning) {
    dense_convolution_of::<P>(n, (n, n), &[0, n / 3, n / 2 + 1, n - 1], tw, rng, gates);
}

// Operands of half the points: the load fused with the widest layer.
fn half_convolution_matches<P: NTTPrime32>(n: usize, tw: &impl NTTTwidles32<P>, rng: &mut StdRng, gates: &Tuning) {
    dense_convolution_of::<P>(n, (n / 2, n / 2 + 1), &[0, n / 3, n / 2], tw, rng, gates);
}

fn dense_convolution_of<P: NTTPrime32>(
    n: usize,
    (long, short): (usize, usize),
    taps: &[usize],
    tw: &impl NTTTwidles32<P>,
    rng: &mut StdRng,
    gates: &Tuning,
) {
    let a: Vec<u64> = (0..long).map(|_| rng.gen()).collect();
    let mut b = vec![0u64; short];
    for &at in &taps[..taps.len().min(n)] {
        b[at % n] = rng.gen();
    }
    let (mut res, mut second) = (vec![0u32; n], vec![0u32; n]);
    ntt_convolution32::<P>(&a, &b, &mut res, tw, &mut second, gates);
    assert!(read32::<P>(&res) == cyclic(&a, &b, n, P::P as u64), "dense product of {long} by {short} limbs at {n} points, {gates:?}");
}

// Past a leaf (2^12 points), where the core goes depth first.
fn large_convolutions_match<P: NTTPrime32>(max: usize) {
    let mut rng = StdRng::seed_from_u64(0x1a26e ^ P::P as u64);
    let mut sizes = sizes32::<P>(max);
    sizes.retain(|&n| n > 1 << SERIAL.leaf_log && (n.is_power_of_two() || n.trailing_zeros() == SERIAL.leaf_log + 1));
    for n in sizes {
        let tw = dyn_ntt_table32::<P>(n);
        dense_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
        if n.is_power_of_two() {
            half_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
        }
    }
}

#[test]
fn test_large_convolutions_match_the_cyclic_sum() {
    each_prime32!(large_convolutions_match, usize, 1 << 14);
    large_convolutions_match::<P1>(1 << 17);
    large_convolutions_match::<P3>(1 << 15);
    // With every gate open: sizes that reach the pool's cut passes (asserted).
    assert!(SPLIT.cut_stage.grain((15 << 13) / 5, true) != usize::MAX, "15 2^13 points no longer cut a radix-5 stage");
    assert!(SPLIT.cut_stage.grain((15 << 14) / 15, true) != usize::MAX, "15 2^14 points no longer cut a radix-3 stage");
    assert!(pool_grain(1 << 18, &SPLIT) != usize::MAX, "2^18 points no longer cut a load");
    let mut rng = StdRng::seed_from_u64(0x9a7e5);
    for n in [1usize << 13, 1 << 16, 1 << 17, 15 << 13, 15 << 14, 1 << 18] {
        dense_convolution_matches::<P1>(n, &dyn_ntt_table32::<P1>(n), &mut rng, &SPLIT);
    }
    assert!(SPLIT.cut_stage.grain(1 << 14, true) != usize::MAX, "27 2^14 points no longer cut their third radix-3 stage");
    for (n, gates) in [(27usize << 13, &SERIAL), (27 << 14, &SPLIT)] {
        dense_convolution_matches::<P8>(n, &dyn_ntt_table32::<P8>(n), &mut rng, gates);
    }
    for n in [1usize << 13, 1 << 18] {
        half_convolution_matches::<P1>(n, &dyn_ntt_table32::<P1>(n), &mut rng, &SPLIT);
    }
}

// A table's second words against division, in lanes and a word at a time.
fn factors_match<R: Reduce, P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    for len in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 1000] {
        let w: Vec<u32> = (0..len).map(|_| lane(&mut rng, p, p)).collect();
        let (mut lanes, mut one) = (vec![0x5ca7_c4edu32; len], vec![0x5ca7_c4edu32; len]);
        super::twiddles::factors::<R, P>(&w, &mut lanes);
        // SAFETY: equal lengths.
        unsafe { factors_on::<u32, R, P>(&w, &mut one) };
        for i in 0..len {
            let want = factor_as(R::ROUNDED, w[i], p);
            assert_eq!((lanes[i], one[i]), (want, want), "second word of {} mod {p}", w[i]);
        }
    }
}

fn lane_factors_match<P: NTTPrime32>(seed: u64) {
    factors_match::<Lazy, P>(seed);
    factors_match::<Rounded, P>(seed);
}

// A built table holds the powers it should, and the roots fit together.
fn tables_hold_powers<P: NTTPrime32>(_: ()) {
    let p = P::P;
    for n in sizes32::<P>(1 << 12) {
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
                    assert_eq!(w[at], mod_pow32(root(len), (leg * j) as u64, p), "{n}: radix {radix}, leg {leg}, {j}");
                    assert_eq!(wp[at], factor(w[at], p));
                }
            }
        }
        let (w, wp) = tw.core();
        let mut h = 1;
        while 2 * h <= core {
            for j in 0..h {
                assert_eq!(w[h + j], mod_pow32(root(2 * h), j as u64, p), "{n}: layer {h}, power {j}");
                assert_eq!(wp[h + j], factor(w[h + j], p));
            }
            h *= 2;
        }
    }
}

#[test]
fn test_tables_hold_the_powers_of_their_roots() {
    each_prime32!(lane_factors_match, u64, 0xfac7);
    each_prime32!(tables_hold_powers);
}

// The cache's tables against built ones, asked for in an order that grows the core under held handles.
fn cached_tables_match<P: NTTPrime32>(_: ()) {
    let mut sizes = sizes32::<P>(1 << 11);
    sizes.rotate_right(3);
    let mut held = Vec::new();
    for n in sizes {
        let mut table = vec![0u64; n];
        let slice = SliceNTTTwidles::<P>::build(&mut table);
        let cached = dyn_ntt_table32::<P>(n);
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
    for (n, cached) in held {
        let mut table = vec![0u64; n];
        let slice = SliceNTTTwidles::<P>::build(&mut table);
        let core = 1usize << n.trailing_zeros();
        assert_eq!(&cached.core().0[..core], &slice.core().0[..core]);
    }
}

#[test]
fn test_cached_tables_match_built_ones() {
    each_prime32!(cached_tables_match);
}

// A 60-bit prime's tables built in lent memory are the cache's word for word, a block's table after
// another's, and a transform on them leaves the same words however the network is regrouped.
fn cached_tables64_match<Q: NTTPrime64>(seed: u64) {
    const SHORT_LEAF: Tuning = SERIAL.with_leaf64(1 << 6);
    const TRIP: Tuning = SPLIT.with_leaf64(1 << 6).with_trip(Some(16));
    const TRIP9: Tuning = SPLIT.with_trip9(Some(9));
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    // Not in order: the cache's table of a kind is longer than a size's as often as it is grown for it.
    let mut sizes = sizes64(1 << 13);
    sizes.rotate_right(7);
    assert!(NTT_ODD_PARTS64.iter().all(|&odd| sizes.iter().any(|&n| n >> n.trailing_zeros() == odd && n >= odd << 5)), "a size of every odd part");
    for n in sizes {
        let mut words = vec![DIRTY; 2 * n];
        let lent = SliceNTTTwidles64::<Q>::build(&mut words);
        let cached = dyn_ntt_table64::<Q>(n);
        let core = 1usize << n.trailing_zeros();
        for block in 0..n / core {
            assert!(lent.core(block) == &cached.core(block)[..core], "block {block}'s table at {n} points");
        }
        for t in [SERIAL, SHORT_LEAF, SPLIT, FINE, TRIP, TRIP9] {
            for backward in [false, true] {
                let x: Vec<u64> = (0..n).map(|_| word(&mut rng, if backward { 4 } else { 16 } * Q::P)).collect();
                let (mut got, mut want) = (x.clone(), x);
                if backward {
                    transform64::<Q, NTTBackward>(&mut got, &lent, &t, 16);
                    transform64::<Q, NTTBackward>(&mut want, &cached, &t, 16);
                } else {
                    transform64::<Q, NTTForward>(&mut got, &lent, &t, 16);
                    transform64::<Q, NTTForward>(&mut want, &cached, &t, 16);
                }
                assert!(got == want, "{n} points, backward {backward}, on lent tables, {t:?}");
            }
        }
    }
}

#[test]
fn test_cached_tables64_match_built_ones() {
    each_prime64!(cached_tables64_match, 0x1e64);
}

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

// The CRT against its number: coefficients from Garner digits at the ends and at random, five and six
// primes in several orders.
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
        let deg = (round / 7 % 3) as u32;
        let crt = CRT32.scaled_by(&sizes, deg);

        let x: Vec<u32> = primes.iter().map(|&i| digit(&mut rng, NTT_POOL[i])).collect();
        let mut want = [0u64; 3];
        for j in (0..cnt).rev() {
            want = mul_add_192(want, NTT_POOL[primes[j]] as u64, x[j] as u64);
        }

        let r: Vec<u32> = (0..cnt)
            .map(|j| {
                let p = NTT_POOL[primes[j]];
                let n = (sizes.sizes[j] % p as usize) as u32;
                let r_inv = mod_pow32(((1u64 << 32) % p as u64) as u32, p as u64 - 2, p);
                let rem = want.iter().rev().fold(0u128, |r, &l| ((r << 64) | l as u128) % p as u128) as u32;
                let carried = mod_mul32(mod_mul32(rem, n, p), mod_pow32(r_inv, deg as u64, p), p);
                carried + p * rng.gen_range(0..4)
            })
            .collect();
        assert_eq!(crt.limbs(&r), want, "digits {x:?} on primes {primes:?}, sizes {sizes:?}, degree {deg}");
        if let Ok(x) = <[u32; 5]>::try_from(&x[..]) {
            assert_eq!(super::crt::assemble_wide(&crt, x), want);
            assert_eq!(super::crt::assemble_words(&crt, x), want);
        } else {
            let x = <[u32; 6]>::try_from(&x[..]).unwrap();
            assert_eq!(super::crt::assemble_wide(&crt, x), want);
            assert_eq!(super::crt::assemble_words(&crt, x), want);
        }
        if round % 997 == 0 {
            let len = [1usize, 5, 255, 256, 257, 300, 777][round / 997 % 7];
            let res: Vec<Vec<u32>> = r.iter().map(|&r| vec![r; len]).collect();
            let refs: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();
            let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
            crt.crt(&refs, &mut lo, &mut mid, &mut hi, &SERIAL);
            assert!((0..len).all(|t| [lo[t], mid[t], hi[t]] == want), "bulk CRT of {len} coefficients");
        }
    }
}

fn is_size_of<P: NTTPrime32>(n: usize) -> bool {
    size_parts(n).is_some_and(|(part, twos)| odd_part_fits(NTT_ODD_PARTS[part], P::EXP) && twos <= P::EXP[0])
}

// By the 192-bit reference, not `NttSizes::modulus`.
fn pool_holds(primes: &[usize], terms: usize) -> bool {
    let product = primes.iter().fold([1, 0, 0], |m, &idx| mul_add_192(m, NTT_POOL[idx] as u64, 0));
    product[2] as u128 >= terms as u128
}

fn size_is_cheapest<P: NTTPrime32>(_: ()) {
    for n in (1usize..200).chain([255, 256, 257, 1000, 4097, 15000, 70_000, 1 << 20, (1 << 20) + 1]) {
        let size = find_ntt_size::<P>(n).unwrap();
        assert!(size >= n && is_size_of::<P>(size), "{n} coefficients get {size} points");
        for other in sizes32::<P>(4 * n + 64).into_iter().filter(|&other| other >= n) {
            assert!(ntt_cost(size) <= ntt_cost(other), "{n} coefficients: {size} points, but {other} cost less");
        }
    }
}

#[test]
fn test_ntt_sizes() {
    each_prime32!(size_is_cheapest);
    assert!(!is_size_of::<P3>(45) && !is_size_of::<P3>(25) && is_size_of::<P8>(27 << 21) && !is_size_of::<P7>(27));
    assert!(!is_size_of::<P2>(9) && !is_size_of::<P7>(5) && is_size_of::<P1>(15 << 24));
    assert!(!is_size_of::<P2>(7) && !is_size_of::<P7>(7 << 10) && size_parts64(7 << 10).is_some());
    assert!((0..=20).all(|k| ![find_ntt_size::<P2>((7 << k) - 1), find_ntt_size::<P7>(7 << k)].contains(&Ok(7 << k))));
    assert_eq!(find_ntt_size::<P1>(1), Ok(1));

    for n in [1usize, 2, 3, 5, 25, 26, 27, 35, 513, 70_000, 1 << 20] {
        for terms in [1, n.div_ceil(2), n] {
            let sizes = ntt_sizes32(n, terms).unwrap();
            assert!(sizes.cnt >= NTT_MIN_PRIMES && sizes.cnt <= NTT_MAX_PRIMES);
            for (i, (&idx, &size)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
                assert!(size >= n, "ntt_sizes32({n}) gives {size}");
                assert_eq!(Some(size), size_within_pool(idx, n));
                assert!(!sizes.primes()[..i].contains(&idx));
                assert!(i == 0 || ntt_cost(sizes.sizes()[i - 1]) <= ntt_cost(size));
            }
            assert!(sizes.modulus()[2] as u128 >= terms as u128);
        }
    }
    assert_eq!(ntt_sizes32(1 << 10, 1 << 9).unwrap().cnt, 5);
    assert_eq!(ntt_sizes32(1 << 23, 1 << 22).unwrap().cnt, 6);
    // A balanced product reaches 9 2^21 coefficients, one of few terms 15 2^21.
    assert!(ntt_sizes32(9 << 21, 9 << 20).is_ok());
    let past = (9 << 21) + 1;
    assert_eq!(ntt_sizes32(past, past / 2), Err(NttTooLarge { coefficients: past, terms: past / 2 }));
    assert!(ntt_sizes32(15 << 21, 3).is_ok());
    assert_eq!(ntt_sizes32((15 << 21) + 1, 3), Err(NttTooLarge { coefficients: (15 << 21) + 1, terms: 3 }));
    assert!(ntt_sizes32(1 << 27, 1).is_err());
    assert!(find_ntt_size::<P6>(27 << 19).is_ok() && find_ntt_size::<P6>((27 << 19) + 1).is_err());

    // The choice costs the least of every five and six primes that hold the coefficient, by brute
    // force.
    for from in all_sizes().into_iter().filter(|s| (1 << 20..NTT_MAX_LEN).contains(s)) {
        let n = from + 1;
        let each: Vec<Option<usize>> = (0..NTT_POOL_CNT).map(|idx| size_within_pool(idx, n)).collect();
        for terms in [n / 2, n / 3, n / 4, 3 * n / 8] {
            let got = ntt_sizes32(n, terms).unwrap();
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

// Whether a 192-bit product holds a bound, by its bit length rather than `Bound::need`.
fn reference_holds(product: [u64; 3], bound: Bound) -> bool {
    let top = (0..3).rev().find(|&i| product[i] != 0);
    let bits = top.map_or(0, |i| 64 * i as u64 + 64 - product[i].leading_zeros() as u64);
    match bound {
        Bound::Terms(terms) => product[2] >= terms,
        Bound::Bits(b) => bits > b as u64,
        Bound::Signed(b) => bits > b as u64 + 1,
    }
}

#[test]
fn test_bounds_need_what_they_allow() {
    let mut rng = StdRng::seed_from_u64(0xb0d);
    for round in 0..100_000 {
        let bits = rng.gen_range(0..=192u32);
        let mut product = [0u64; 3];
        for (i, limb) in product.iter_mut().enumerate() {
            let lo = 64 * i as u32;
            *limb = match bits {
                b if b <= lo => 0,
                b if b >= lo + 64 => u64::MAX,
                b => (1u64 << (b - lo)) - 1,
            };
        }
        match round % 3 {
            0 => {}
            1 if bits < 192 => product = pow2_192(bits).unwrap(),
            _ => product = product.map(|limb| limb & rng.gen::<u64>()),
        }
        let (b, width) = (rng.gen_range(0..200u32), rng.gen_range(1..64));
        let bound = match round % 4 {
            0 => Bound::Terms(rng.gen_range(0..1u64 << width)),
            1 => Bound::Terms(product[2].wrapping_add(rng.gen_range(0..3)).wrapping_sub(1)),
            2 => Bound::Bits(b),
            _ => Bound::Signed(b),
        };
        assert_eq!(bound.held_by(product), reference_holds(product, bound), "{bound:?} by {product:x?}");
    }
    assert!(!Bound::Bits(192).held_by([u64::MAX; 3]) && !Bound::Signed(191).held_by([u64::MAX; 3]));
    assert!(Bound::Bits(191).held_by([0, 0, 1 << 63]) && Bound::Terms(0).held_by([1, 0, 0]));
    assert!(!Bound::Signed(u32::MAX).held_by([u64::MAX; 3]));
}

fn edge_limb(rng: &mut StdRng) -> u64 {
    match rng.gen_range(0..6) {
        0 => 0,
        1 => u64::MAX,
        _ => rng.gen(),
    }
}

// A cyclic convolution's primes all have the size and hold the bound, five where five do; otherwise
// `TooLarge` or `NotASize`.
#[test]
fn test_cyclic_convolutions_take_primes_that_share_their_size() {
    let has = |idx: usize, n: usize| {
        size_parts(n).is_some_and(|(part, twos)| twos <= NTT_POOL_EXP[idx][0] && odd_part_fits(NTT_ODD_PARTS[part], NTT_POOL_EXP[idx]))
    };
    let product = |primes: &[usize]| primes.iter().fold([1, 0, 0], |m, &idx| mul_add_192(m, NTT_POOL[idx] as u64, 0));
    let some_hold = |primes: &[usize], cnt: usize, bound: Bound| {
        (0u32..1 << primes.len()).any(|mask| {
            let set: Vec<usize> = (0..primes.len()).filter(|&i| mask >> i & 1 == 1).map(|i| primes[i]).collect();
            set.len() == cnt && reference_holds(product(&set), bound)
        })
    };
    let pool: Vec<usize> = (0..NTT_POOL_CNT).collect();
    let sizes = all_sizes().into_iter().chain([0, 7, 11, 21 << 4, 25, 45 << 3, 7 << 20]);
    for n in sizes {
        let have: Vec<usize> = (0..NTT_POOL_CNT).filter(|&idx| has(idx, n)).collect();
        let bounds = [Bound::Terms(n as u64), Bound::Terms(1), Bound::Bits(145), Bound::Bits(150), Bound::Signed(170), Bound::Bits(179), Bound::Bits(200)];
        for bound in bounds {
            let (five, six) = (some_hold(&have, 5, bound), some_hold(&have, 6, bound));
            match cyclic32(n, bound) {
                Ok(got) => {
                    assert!(got.primes().iter().all(|idx| have.contains(idx)) && got.sizes().iter().all(|&size| size == n));
                    assert!(reference_holds(product(got.primes()), bound), "{n} points under {bound:?}: {got:?}");
                    assert_eq!(got.cnt, if five { 5 } else { 6 }, "{n} points under {bound:?}");
                    assert!(five || six);
                }
                Err(NttError::NotASize { n: m }) => {
                    assert!(m == n && !five && !six && some_hold(&pool, 6, bound), "{n} points under {bound:?}");
                }
                Err(NttError::TooLarge { coefficients, bound: b }) => {
                    assert!(coefficients == n && b == bound && !some_hold(&pool, 6, bound), "{n} points under {bound:?}");
                }
                Err(err) => panic!("{n} points under {bound:?}: {err}"),
            }
        }
    }
    assert!(matches!(cyclic32(27 << 4, Bound::Terms(1)), Err(NttError::NotASize { .. })));
    assert_eq!(cyclic32(5 << 10, Bound::Terms(1)).unwrap().cnt, 5);
    assert!(matches!(cyclic32(15 << 18, Bound::Terms(15 << 18)), Err(NttError::NotASize { .. })));
    assert_eq!(cyclic32(1 << 20, Bound::Terms(1 << 20)).unwrap().cnt, 5);
    assert_eq!(cyclic32(1 << 20, Bound::Bits(150)).unwrap().cnt, 6);

    let all = all_sizes();
    let mut mins: Vec<usize> = (0..300).collect();
    mins.extend(all.iter().flat_map(|&s| [s.saturating_sub(1), s, s + 1]).filter(|&s| s <= 1 << 23));
    for min in mins {
        let want = all.iter().copied().find(|&n| n >= min && cyclic32(n, Bound::Terms(n as u64)).is_ok());
        assert_eq!(least_cyclic32(min).ok(), want, "the least cyclic size from {min}");
    }
    assert!(matches!(least_cyclic32(1 << 28), Err(NttError::TooLarge { .. })));

    let all64 = all_sizes64();
    #[cfg(target_pointer_width = "64")]
    let past: &[usize] = &[135 << 41, 135 << 42, 1 << 41, 1 << 42];
    #[cfg(not(target_pointer_width = "64"))]
    let past: &[usize] = &[1 << 31, 3 << 30];
    for n in all64.iter().copied().chain([0, 11, 13 << 5]).chain(past.iter().copied()) {
        let size = n <= MAX_SIZE64 && size_parts64(n).is_some_and(|(_, twos)| twos <= 41);
        assert_eq!(cyclic64(n, Bound::Terms(n as u64)).is_ok(), size, "{n} points");
        if size {
            assert!(matches!(cyclic64(n, Bound::Bits(179)), Err(NttError::TooLarge { .. })));
            assert!(cyclic64(n, Bound::Signed(177)).is_ok());
        }
    }
    for min in (0..300).chain(all64.iter().flat_map(|&s| [s - 1, s, s + 1])).chain([1 << 30, usize::MAX / 2]) {
        let want = ntt_size64(min.max(1), 1).ok();
        assert_eq!(least_cyclic64(min).ok(), want, "the least 60-bit cyclic size from {min}");
    }
}

fn size_within_pool(idx: usize, n: usize) -> Option<usize> {
    with_ntt_prime(idx, SizeOf(n))
}

// The pool's guarantee: every product to `NTT_MAX_LEN` has five (or six) primes within
// `POOL_COST_BOUND` of the cheapest size.
#[test]
fn test_the_pool_covers_every_length() {
    let sizes = all_sizes();
    let ideal = |n: usize| sizes.iter().filter(|&&s| s >= n).map(|&s| ntt_cost(s)).min().unwrap();
    let (over, under) = POOL_COST_BOUND;
    let mut six = 0;
    for n in std::iter::once(1).chain(sizes.iter().map(|&s| s + 1)) {
        if n > NTT_MAX_LEN {
            continue;
        }
        let end = sizes.iter().copied().find(|&s| s >= n).unwrap().min(NTT_MAX_LEN);
        let each: Vec<Option<usize>> = (0..NTT_POOL_CNT).map(|idx| size_within_pool(idx, n)).collect();
        let cost = |idx: usize| ntt_cost(each[idx].unwrap());
        let mut cheapest: Vec<usize> = (0..NTT_POOL_CNT).filter(|&idx| each[idx].is_some()).collect();
        cheapest.sort_by_key(|&idx| (cost(idx), std::cmp::Reverse(NTT_POOL[idx])));
        let total = |primes: &[usize]| primes.iter().map(|&idx| cost(idx)).sum::<u64>();
        for terms in [1, n.div_ceil(4), n.div_ceil(2), end.div_ceil(2)] {
            let plain = if pool_holds(&cheapest[..5], terms) { &cheapest[..5] } else { &cheapest[..6] };
            assert!(pool_holds(plain, terms), "{n} coefficients of {terms} terms");
            for &idx in plain {
                assert!(under * cost(idx) <= over * ideal(n), "prime {idx} runs {n} coefficients at {:?} points", each[idx]);
            }
            let got = ntt_sizes32(n, terms).unwrap_or_else(|_| panic!("no primes for {n} coefficients"));
            assert!(pool_holds(got.primes(), terms) && total(got.primes()) <= total(plain));
            for (&idx, &size) in got.primes().iter().zip(got.sizes()) {
                assert!(size >= n && Some(size) == each[idx]);
            }
            assert_eq!(ntt_sizes32(end, terms), Ok(got));
        }
        six += (ntt_sizes32(n, end.div_ceil(2)).unwrap().cnt == 6) as usize;
    }
    assert_eq!(six, POOL_SIX_PRIME_LENGTHS);
}

struct SizeOf(usize);

impl NTTPrimeFn for SizeOf {
    type Out = Option<usize>;
    fn call<P: NTTPrime32>(self) -> Option<usize> {
        (P::MAX_SIZE >= self.0 as u64).then(|| find_ntt_size::<P>(self.0).unwrap())
    }
}

struct Residues<'a> {
    a: &'a [u64],
    b: Option<&'a [u64]>,
    n: usize,
    gates: &'a Tuning,
}

impl NTTPrimeFn for Residues<'_> {
    type Out = Vec<u32>;
    fn call<P: NTTPrime32>(self) -> Vec<u32> {
        let mut table = vec![0u64; self.n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0u32; self.n];
        match self.b {
            Some(b) => {
                let mut second = vec![0u32; self.n];
                ntt_convolution32::<P>(self.a, b, &mut res, &tw, &mut second, self.gates);
            }
            None => ntt_sqr_convolution32::<P>(self.a, &mut res, &tw, self.gates),
        }
        res
    }
}

// a b through the whole path: sizes, a convolution a prime, the CRT, the carry.
fn ntt_product32(a: &[u64], b: Option<&[u64]>, gates: &Tuning) -> Vec<u64> {
    let other = b.unwrap_or(a);
    let len = a.len() + other.len() - 1;
    let sizes = ntt_sizes32(len, a.len().min(other.len())).unwrap();
    let res: Vec<Vec<u32>> = sizes
        .primes()
        .iter()
        .zip(sizes.sizes())
        .map(|(&idx, &n)| with_ntt_prime(idx, Residues { a, b, n, gates }))
        .collect();
    let res: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT32.scaled(&sizes).crt(&res, &mut lo, &mut mid, &mut hi, &SERIAL);
    carried(&lo, &mid, &hi)
}

fn carried(lo: &[u64], mid: &[u64], hi: &[u64]) -> Vec<u64> {
    let len = lo.len();
    let mut out = vec![0u64; len + 2];
    let mut carry = 0u128;
    for (k, limb) in out.iter_mut().enumerate() {
        let at = |limbs: &[u64], back: usize| k.checked_sub(back).and_then(|i| limbs.get(i)).copied();
        carry += at(lo, 0).unwrap_or(0) as u128;
        carry += at(mid, 1).unwrap_or(0) as u128;
        carry += at(hi, 2).unwrap_or(0) as u128;
        *limb = carry as u64;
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

// Shapes whose lengths land on every odd part.
const PRODUCT_SHAPES: [(usize, usize); 22] = [
    (1, 1), (1, 2), (2, 2), (3, 2), (4, 4), (5, 5), (7, 3), (8, 8), (13, 12), (23, 23),
    (33, 32), (40, 9), (64, 64), (65, 64), (100, 28), (129, 127), (150, 91), (300, 1), (333, 300),
    (500, 461), (513, 512), (600, 40),
];

#[test]
fn test_products_match_schoolbook() {
    let mut rng = StdRng::seed_from_u64(0x9c0d);
    for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
        let limb = edge_limb;
        let ones = round % 4 == 3;
        let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let gates = if round % 2 == 0 { &SERIAL } else { &SPLIT };
        assert_eq!(ntt_product32(&a, Some(&b), gates), schoolbook(&a, &b), "{la} by {lb} limbs");
        assert_eq!(ntt_product32(&a, None, gates), schoolbook(&a, &a), "{la} limbs squared");
    }
}

// `Product` against schoolbook on both tiers, with dirty limbs and scratch, in every length of `out`:
// the least, whose top limb is returned, and longer ones, which hold it with zeros after.
#[test]
fn test_products_carry_into_their_limbs() {
    let mut rng = StdRng::seed_from_u64(0x9ca7);
    let limb = edge_limb;
    // The limbs and what was returned, in `out_len` limbs and `spare` more.
    let run = |a: &[u64], b: Option<&[u64]>, spare: usize, t: &Tuning| {
        let lb = b.map_or(a.len(), |b| b.len());
        let product = Product::new(a.len(), lb, t).unwrap();
        assert_eq!(product.out_len(), a.len() + lb - 1);
        let mut out = vec![0xdead_beef_dead_beef; product.out_len() + spare];
        let mut scratch = vec![0x5ca7_c4ed_5ca7_c4ed; product.scratch_len()];
        let top = match b {
            Some(b) => product.mul(a, b, &mut out, &mut scratch),
            None => product.sqr(a, &mut out, &mut scratch),
        };
        (out, top)
    };
    let check = |a: &[u64], b: Option<&[u64]>, t: &Tuning| {
        let mut want = schoolbook(a, b.unwrap_or(a));
        let len = want.len() - 2;
        assert_eq!(want[len + 1], 0);
        want.resize(len + 5, 0);
        let (limbs, top) = run(a, b, 0, t);
        assert!(limbs == want[..len] && top == want[len], "{} by {:?} limbs in the least, {t:?}", a.len(), b.map(<[u64]>::len));
        for spare in [1, 2, 5] {
            let (limbs, top) = run(a, b, spare, t);
            assert!(limbs == want[..len + spare] && top == 0, "{} by {:?} limbs in {spare} more, {t:?}", a.len(), b.map(<[u64]>::len));
        }
        want[len]
    };
    let mut tops = 0;
    for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
        let ones = round % 4 == 3;
        let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        for t in [SERIAL, ON_POOL, SERIAL.with_wide(Some(0)), ON_POOL.with_wide(Some(0))] {
            tops += (check(&a, Some(&b), &t) != 0) as usize + (check(&a, None, &t) != 0) as usize;
        }
    }
    assert!(tops >= PRODUCT_SHAPES.len(), "only {tops} products had a top limb to return");
    for (la, lb) in [(0, 0), (0, 5), (3, 0)] {
        let product = Product::new(la, lb, &SERIAL).unwrap();
        let mut out = vec![7u64; la + lb];
        let top = product.mul(&vec![1; la], &vec![1; lb], &mut out, &mut []);
        assert!(product.scratch_len() == 0 && product.out_len() == 0 && top == 0 && out.iter().all(|&l| l == 0), "{la} by {lb} limbs");
        assert_eq!(product.mul(&vec![1; la], &vec![1; lb], &mut [], &mut []), 0);
    }
    assert!(matches!(Product::new(usize::MAX / 2, usize::MAX / 2, &SERIAL), Err(NttError::TooLarge { .. })));
}

// Limbs shorter than a product's least are refused, in release too.
#[test]
#[should_panic(expected = "a product of at least 12 limbs was given 11 to write")]
fn test_a_product_refuses_limbs_under_its_least() {
    let product = Product::new(9, 4, &SERIAL).unwrap();
    product.mul(&[1; 9], &[1; 4], &mut [0; 11], &mut vec![0; product.scratch_len()]);
}

// A plan multiplies operands of every length its transforms hold, whatever lengths it was made for, on
// the process's tables and on lent ones, on both tiers: its own lengths, shorter ones, an empty
// operand, and longer ones up to the last coefficient its least transform holds, where the next is
// refused. Against schoolbook, random limbs and all ones, in the least limbs and in more.
#[test]
fn test_a_plan_takes_every_length_it_holds() {
    let mut rng = StdRng::seed_from_u64(0x7a4e5);
    let (mut past, mut squares) = (0, 0);
    for (round, &(la, lb)) in [(1usize, 1usize), (40, 9), (129, 127), (333, 300), (500, 461), (600, 40), (1100, 1000)].iter().enumerate() {
        for t in [SERIAL, ON_POOL, SERIAL.with_wide(Some(0)), ON_POOL.with_wide(Some(0))] {
            // The coefficients its least transform holds.
            let n = match plan(la, lb, &t).unwrap() {
                Plan::Pool(sizes) => *sizes.sizes().iter().min().unwrap(),
                Plan::Wide(n) => n,
            };
            assert!(n >= la + lb - 1);
            past += (n > la + lb - 1) as usize;
            let mut tables = vec![DIRTY; Product::table_len(la, lb, &t).unwrap()];
            let cached = Product::new(la, lb, &t).unwrap();
            let lent = Product::new_in(la, lb, &mut tables, &t).unwrap();
            let mut scratch = vec![DIRTY; cached.scratch_len()];
            assert_eq!(lent.scratch_len(), cached.scratch_len());

            let own = [(la, lb), (lb, la), (la, 1), (1, lb), (la - la / 3, lb - lb / 2), (rng.gen_range(1..=la), rng.gen_range(1..=lb))];
            // The last coefficient it holds, cut three ways.
            let edge = [(n, 1), (1, n), (n - n / 2, n / 2 + 1), (n - n / 3, n / 3 + 1)];
            for (at, &(x, y)) in own.iter().chain(&edge).enumerate() {
                let ones = (round + at) % 3 == 2;
                let a: Vec<u64> = (0..x).map(|_| if ones { u64::MAX } else { edge_limb(&mut rng) }).collect();
                let b: Vec<u64> = (0..y).map(|_| if ones { u64::MAX } else { edge_limb(&mut rng) }).collect();
                let (want, want_sq) = (schoolbook(&a, &b), schoolbook(&a, &a));
                for (product, tables) in [(&cached, "the process's"), (&lent, "lent")] {
                    let what = format!("{x} by {y} limbs on a plan made for {la} by {lb}, {tables} tables, {t:?}");
                    assert!(product.takes(x, y), "{what}");
                    let mut limbs = vec![DIRTY; x + y - 1];
                    let top = product.mul(&a, &b, &mut limbs, &mut scratch);
                    assert!(limbs == want[..x + y - 1] && top == want[x + y - 1], "{what}, in the least limbs");
                    let mut limbs = vec![DIRTY; x + y + 2];
                    let top = product.mul(&a, &b, &mut limbs, &mut scratch);
                    assert!(limbs[..x + y] == want[..x + y] && limbs[x + y..] == [0, 0] && top == 0, "{what}, in two limbs more");
                    // The square, where the plan holds it.
                    assert_eq!(product.takes(x, x), 2 * x - 1 <= n, "{x} limbs squared: {what}");
                    if product.takes(x, x) {
                        let mut limbs = vec![DIRTY; 2 * x - 1];
                        let top = product.sqr(&a, &mut limbs, &mut scratch);
                        assert!(limbs == want_sq[..2 * x - 1] && top == want_sq[2 * x - 1], "{x} limbs squared: {what}");
                        squares += (x != la || la != lb) as usize;
                    }
                }
            }
            for product in [&cached, &lent] {
                // An empty operand's product is zero, in every limb lent.
                for (x, y) in [(0, lb), (la, 0), (0, 0), (0, n + 9)] {
                    let mut limbs = [DIRTY; 3];
                    assert!(product.takes(x, y) && product.mul(&vec![5; x], &vec![5; y], &mut limbs, &mut scratch) == 0 && limbs == [0; 3]);
                    assert_eq!(product.mul(&vec![5; x], &vec![5; y], &mut [], &mut scratch), 0);
                }
                // A coefficient past its least transform is not taken, however the operands share it.
                for (x, y) in [(n + 1, 1), (1, n + 1), (n - n / 2, n / 2 + 2), (n + 1, n + 1), (usize::MAX, 1), (usize::MAX, usize::MAX)] {
                    assert!(!product.takes(x, y), "{x} by {y} limbs taken by a plan of {n} points made for {la} by {lb}, {t:?}");
                }
                // Neither operand longer than its own is always taken.
                for _ in 0..50 {
                    let (x, y) = (rng.gen_range(0..=la), rng.gen_range(0..=lb));
                    assert!(product.takes(x, y) && product.takes(y, x), "{x} by {y} limbs on a plan made for {la} by {lb}, {t:?}");
                }
            }
        }
    }
    assert!(past >= 12 && squares >= 12, "only {past} plans held more than they were made for, and {squares} squares ran on another's plan");

    // The shorter operand is taken to the products of two limbs the plan's primes hold in a coefficient
    // and no further, whatever lengths the plan was made for: five primes made for a shorter operand
    // of one limb (`test_all_ones_products_at_the_six_prime_switch` multiplies at this edge).
    let (to, five, hold) = five_primes_short_of_their_length();
    let t = SERIAL.with_wide(None);
    assert_eq!(plan(to, 1, &t), Ok(Plan::Pool(five)));
    let made = Product::new(to, 1, &t).unwrap();
    assert!(made.takes(to, 1) && made.takes(to + 1 - hold, hold) && made.takes(hold, to + 1 - hold), "five primes that hold {hold} terms, at {to} points");
    assert!(!made.takes(to - hold, hold + 1) && !made.takes(to / 2, to / 2) && !made.takes(to + 2 - hold, hold), "five primes that hold {hold} terms, at {to} points");
    // The 60-bit primes hold every length they reach.
    let wide = Product::new(to, 1, &SERIAL.with_wide(Some(0))).unwrap();
    assert!(wide.takes(to - hold, hold + 1) && wide.takes(to / 2, to / 2));
    // An empty plan takes only an empty operand.
    let none = Product::new(0, 7, &SERIAL).unwrap();
    assert!(none.takes(0, 7) && none.takes(9, 0) && !none.takes(1, 1));
}

// Lengths a plan's transforms do not hold are refused, in release too.
#[test]
#[should_panic(expected = "a product made for 9 and 4 limbs does not take operands of 300 and 400")]
fn test_a_product_refuses_lengths_past_its_transforms() {
    let product = Product::new(9, 4, &SERIAL).unwrap();
    product.mul(&[1; 300], &[1; 400], &mut [0; 700], &mut vec![0; product.scratch_len()]);
}

#[test]
#[should_panic(expected = "a product made for 9 and 4 limbs does not take a square of 300")]
fn test_a_product_refuses_a_square_past_its_transforms() {
    let product = Product::new(9, 4, &SERIAL).unwrap();
    product.sqr(&[1; 300], &mut [0; 600], &mut vec![0; product.scratch_len()]);
}

// A linear convolution writes `len` coefficients: one more is refused, though its transforms hold it.
#[test]
#[should_panic(expected = "does not take sequences of 10 and 5")]
fn test_a_linear_convolution_refuses_coefficients_past_its_own() {
    let conv = Convolution::cpu64(Shape::Linear { a: 9, b: 5 }, &SERIAL).unwrap();
    let Plan::Wide(n) = plan(9, 5, &SERIAL.with_wide(Some(0))).unwrap() else { panic!("a 60-bit plan") };
    assert!(conv.len() == 13 && n >= 14, "a transform of {n} points for 13 coefficients");
    let (mut lo, mut mid, mut hi) = ([0; 13], [0; 13], [0; 13]);
    let _ = conv.mul(&[1; 10], &[1; 5], &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()]);
}

// Schoolbook coefficients as 192-bit sums: linear, or mod z^n - 1.
fn coefficient_sums(x: &[u64], y: &[u64], cyclic: Option<usize>) -> Vec<[u64; 3]> {
    let len = cyclic.unwrap_or((x.len() + y.len()).saturating_sub(1));
    let mut c = vec![[0u64; 3]; len];
    for (i, &xi) in x.iter().enumerate() {
        for (j, &yj) in y.iter().enumerate() {
            let k = cyclic.map_or(i + j, |n| (i + j) % n);
            let xy = xi as u128 * yj as u128;
            let (low, over) = (c[k][0] as u128 | (c[k][1] as u128) << 64).overflowing_add(xy);
            (c[k][0], c[k][1], c[k][2]) = (low as u64, (low >> 64) as u64, c[k][2] + over as u64);
        }
    }
    c
}

fn convolved(conv: &Convolution, x: &[u64], y: Option<&[u64]>) -> Vec<[u64; 3]> {
    let len = conv.len();
    let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
    let need = if y.is_none() { conv.sqr_scratch_len() } else { conv.scratch_len() };
    let mut scratch = vec![0x5ca7_c4ed_5ca7_c4edu64; need];
    match y {
        Some(y) => conv.mul(x, y, &mut lo, &mut mid, &mut hi, &mut scratch).unwrap(),
        None => conv.sqr(x, &mut lo, &mut mid, &mut hi, &mut scratch).unwrap(),
    }
    (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect()
}

// Linear and cyclic convolutions on both tiers against their sums, on lent and cached tables; then what
// a strict plan refuses.
#[test]
fn test_convolutions_are_their_sums() {
    let mut rng = StdRng::seed_from_u64(0xc0e7);
    let limb = edge_limb;
    for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
        let x: Vec<u64> = (0..la).map(|_| limb(&mut rng)).collect();
        let y: Vec<u64> = (0..lb).map(|_| limb(&mut rng)).collect();
        let t = if round % 2 == 0 { SERIAL } else { ON_POOL };
        let shape = Shape::Linear { a: la, b: lb };
        let square = Shape::Linear { a: la, b: la };
        let want = coefficient_sums(&x, &y, None);
        let want_sq = coefficient_sums(&x, &x, None);
        for conv in [Convolution::cpu32(shape, &t).unwrap(), Convolution::cpu64(shape, &t).unwrap()] {
            assert_eq!(convolved(&conv, &x, Some(&y)), want, "{la} by {lb} points, {conv:?}");
        }
        for conv in [Convolution::cpu32(square, &t).unwrap(), Convolution::cpu64(square, &t).unwrap()] {
            assert_eq!(convolved(&conv, &x, None), want_sq, "{la} points squared, {conv:?}");
        }
        // Lent tables, in memory that is not zero.
        let mut tables = vec![DIRTY; Convolution::table_len32(shape).unwrap()];
        let lent = Convolution::cpu32_in(shape, &mut tables, &t).unwrap();
        assert_eq!(convolved(&lent, &x, Some(&y)), want, "{la} by {lb} points on lent tables");
        let mut tables = vec![DIRTY; Convolution::table_len64(shape).unwrap()];
        let lent = Convolution::cpu64_in(shape, &mut tables, &t).unwrap();
        assert_eq!(convolved(&lent, &x, Some(&y)), want, "{la} by {lb} points on lent 60-bit tables");
        let mut tables = vec![DIRTY; Convolution::table_len64(square).unwrap()];
        let lent = Convolution::cpu64_in(square, &mut tables, &t).unwrap();
        assert_eq!(convolved(&lent, &x, None), want_sq, "{la} points squared on lent 60-bit tables");

        // A linear plan takes every pair of lengths whose coefficients are within its own: shorter
        // sequences, one longer than the shape's beside a shorter one, an empty one, a square. Every
        // coefficient past theirs is zero.
        let mut tables = vec![DIRTY; Convolution::table_len32(shape).unwrap()];
        let lent = Convolution::cpu32_in(shape, &mut tables, &t).unwrap();
        for conv in [Convolution::cpu32(shape, &t).unwrap(), Convolution::cpu64(shape, &t).unwrap(), lent] {
            let len = conv.len();
            for (lx, ly) in [(la - la / 3, lb - lb / 2), (len, 1), (1, len), (len - len / 2, len / 2 + 1), (0, lb), (la, 0)] {
                let x: Vec<u64> = (0..lx).map(|_| limb(&mut rng)).collect();
                let y: Vec<u64> = (0..ly).map(|_| limb(&mut rng)).collect();
                let mut want = coefficient_sums(&x, &y, None);
                want.resize(len, [0; 3]);
                assert!(conv.takes(lx, ly) && convolved(&conv, &x, Some(&y)) == want, "{lx} by {ly} points on a plan of {la} by {lb}, {conv:?}");
                if lx > 0 && 2 * lx - 1 <= len {
                    let mut want = coefficient_sums(&x, &x, None);
                    want.resize(len, [0; 3]);
                    assert!(conv.takes(lx, lx) && convolved(&conv, &x, None) == want, "{lx} points squared on a plan of {la} by {lb}, {conv:?}");
                }
            }
            for (lx, ly) in [(len + 1, 1), (1, len + 1), (len - len / 2, len / 2 + 2), (usize::MAX, usize::MAX)] {
                assert!(!conv.takes(lx, ly), "{lx} by {ly} points taken by a plan of {la} by {lb}, {conv:?}");
            }
        }
    }
    let none = Convolution::cpu32(Shape::Linear { a: 0, b: 5 }, &SERIAL).unwrap();
    assert!(none.takes(0, 5) && none.takes(3, 0) && !none.takes(1, 1));

    let cyclic32: Vec<usize> = all_sizes().into_iter().filter(|&n| n <= 3000 && cyclic32(n, Bound::Terms(n as u64)).is_ok()).collect();
    let cyclic64: Vec<usize> = all_sizes64().into_iter().filter(|&n| n <= 3000).collect();
    for (pool, sizes) in [(true, cyclic32), (false, cyclic64)] {
        for (round, &n) in sizes.iter().enumerate() {
            let t = if round % 2 == 0 { SERIAL } else { ON_POOL };
            let (la, lb) = if round % 3 == 0 { (n, n) } else { (rng.gen_range(0..=n), rng.gen_range(1..=n)) };
            let x: Vec<u64> = (0..la).map(|_| limb(&mut rng)).collect();
            let y: Vec<u64> = (0..lb).map(|_| limb(&mut rng)).collect();
            let shape = Shape::Cyclic { n };
            let conv = if pool { Convolution::cpu32(shape, &t) } else { Convolution::cpu64(shape, &t) }.unwrap();
            assert_eq!(convolved(&conv, &x, Some(&y)), coefficient_sums(&x, &y, Some(n)), "{la} by {lb} points mod z^{n} - 1, {conv:?}");
            assert_eq!(convolved(&conv, &x, None), coefficient_sums(&x, &x, Some(n)), "{la} points squared mod z^{n} - 1");
            let mut tables = vec![DIRTY; if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap()];
            let expected_scratch = if pool {
                if t == ON_POOL { tables.len() } else { (tables.len() + n).div_ceil(2) }
            } else if t == ON_POOL {
                6 * n
            } else {
                4 * n
            };
            assert_eq!(conv.scratch_len(), expected_scratch, "the scratch of {n} points a prime, pool={pool}, {t:?}");
            assert_eq!(conv.sqr_scratch_len(), if pool { tables.len().div_ceil(2) } else { 3 * n });
            if !pool {
                assert_eq!(tables.len(), 6 * n, "the tables of {n} points a prime");
            }
            let lent = if pool { Convolution::cpu32_in(shape, &mut tables, &t) } else { Convolution::cpu64_in(shape, &mut tables, &t) }.unwrap();
            assert_eq!(convolved(&lent, &x, Some(&y)), convolved(&conv, &x, Some(&y)), "mod z^{n} - 1 on lent tables, {lent:?}");
            assert_eq!(convolved(&lent, &x, None), convolved(&conv, &x, None), "squared mod z^{n} - 1 on lent tables, {lent:?}");
        }
    }

    let empty = Convolution::cpu32(Shape::Linear { a: 0, b: 7 }, &SERIAL).unwrap();
    assert!(empty.is_empty() && empty.scratch_len() == 0 && convolved(&empty, &[], Some(&[1; 7])).is_empty());
    let zeros = Convolution::cpu64(Shape::Cyclic { n: 8 }, &SERIAL).unwrap();
    assert_eq!(convolved(&zeros, &[], Some(&[])), vec![[0; 3]; 8]);

    let not_a_size = |r: Result<Convolution, NttError>| matches!(r, Err(NttError::NotASize { .. }));
    assert!(not_a_size(Convolution::cpu32(Shape::Cyclic { n: 27 << 4 }, &SERIAL)));
    assert!(not_a_size(Convolution::cpu32(Shape::Cyclic { n: 7 << 4 }, &SERIAL)));
    assert!(not_a_size(Convolution::cpu64(Shape::Cyclic { n: 11 }, &SERIAL)));
    assert!(not_a_size(Convolution::cpu64(Shape::Cyclic { n: 0 }, &SERIAL)));
    let past = Shape::Linear { a: 5 << 21, b: 5 << 21 };
    assert!(ntt_sizes32((10 << 21) - 1, 5 << 21).is_err());
    assert!(matches!(Convolution::cpu32(past, &SERIAL), Err(NttError::TooLarge { coefficients, .. }) if coefficients == (10 << 21) - 1));
    assert!(Convolution::cpu64(past, &SERIAL).is_ok());
    assert!(matches!(Convolution::cpu64(Shape::Linear { a: usize::MAX / 2, b: usize::MAX / 2 }, &SERIAL), Err(NttError::TooLarge { .. })));
    #[cfg(not(feature = "wgpu"))]
    {
        assert!(matches!(Convolution::gpu32(Shape::Cyclic { n: 8 }, &SERIAL), Err(NttError::NoDevice)));
        assert!(matches!(Convolution::gpu64(Shape::Cyclic { n: 8 }, &SERIAL), Err(NttError::NoDevice)));
    }
}

// A batch term: x[a] x[b] shifted by `shift` bits, added or subtracted.
#[derive(Clone, Copy, Debug)]
struct BatchTerm {
    a: usize,
    b: usize,
    shift: u64,
    minus: bool,
}

// A batch's sums by schoolbook, as 256-bit two's complement.
fn batch_sums(x: &[Vec<u64>], terms: &[BatchTerm], len: usize) -> Vec<[u64; 4]> {
    let mut c = vec![[0u64; 4]; len];
    for term in terms {
        let (d, rho) = ((term.shift / 64) as usize, (term.shift % 64) as u32);
        for (i, &xi) in x[term.a].iter().enumerate() {
            for (j, &yj) in x[term.b].iter().enumerate() {
                let k = i + j + d;
                if k >= len {
                    continue;
                }
                let xy = xi as u128 * yj as u128;
                let value = [(xy << rho) as u64, ((xy << rho) >> 64) as u64, if rho == 0 { 0 } else { (xy >> (128 - rho)) as u64 }, 0];
                let mut carry = false;
                for limb in 0..4 {
                    let (v, c1) = if term.minus { c[k][limb].overflowing_sub(value[limb]) } else { c[k][limb].overflowing_add(value[limb]) };
                    let (v, c2) = if term.minus { v.overflowing_sub(carry as u64) } else { v.overflowing_add(carry as u64) };
                    (c[k][limb], carry) = (v, c1 | c2);
                }
            }
        }
    }
    c
}

// A batch on a spectrum plan, each output's coefficients as 192-bit words.
fn run_batch(plan: &SpectrumPlan, x: &[Vec<u64>], outputs: &[Vec<BatchTerm>], len: usize) -> Vec<Vec<[u64; 3]>> {
    run_batch_as(plan, x, outputs, len, false)
}

// The same, each output's terms in one `mul_add_terms` where `fused`.
fn run_batch_as(plan: &SpectrumPlan, x: &[Vec<u64>], outputs: &[Vec<BatchTerm>], len: usize, fused: bool) -> Vec<Vec<[u64; 3]>> {
    #[cfg(feature = "wgpu")]
    if plan.on_gpu() {
        let mut stores: Vec<DeviceStorage> = x.iter().map(|_| plan.device_storage().unwrap()).collect();
        let spectra: Vec<Spectrum> = stores.iter_mut().zip(x).map(|(storage, x)| plan.forward(x, storage)).collect();
        return outputs
            .iter()
            .map(|terms| {
                let mut acc = plan.device_storage().unwrap();
                batch_output(plan, &spectra, terms, plan.zeroed(&mut acc), len, fused)
            })
            .collect();
    }
    let words = plan.spectrum_len();
    let mut store = vec![0x5ca7_c4ed_5ca7_c4edu64; words * x.len()];
    let spectra: Vec<Spectrum> = store.chunks_exact_mut(words).zip(x).map(|(storage, x)| plan.forward(x, storage)).collect();
    outputs
        .iter()
        .map(|terms| {
            let mut acc = vec![7u64; words];
            batch_output(plan, &spectra, terms, plan.zeroed(&mut acc), len, fused)
        })
        .collect()
}

fn batch_output(plan: &SpectrumPlan, spectra: &[Spectrum], terms: &[BatchTerm], mut sum: Spectrum, len: usize, fused: bool) -> Vec<[u64; 3]> {
    let sign = |term: &BatchTerm| if term.minus { Sign::Minus } else { Sign::Plus };
    if fused {
        let list: Vec<_> = terms.iter().map(|term| (&spectra[term.a], &spectra[term.b], term.shift, sign(term))).collect();
        sum.mul_add_terms(&list);
    } else {
        for term in terms {
            sum.mul_add_shifted(&spectra[term.a], &spectra[term.b], term.shift, sign(term));
        }
    }
    let (mut lo, mut mid, mut hi) = (vec![9u64; len], vec![9u64; len], vec![9u64; len]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
    (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect()
}

// Batches of signed, shifted, scaled terms on both tiers against a signed schoolbook, at sizes of every
// odd part.
#[test]
fn test_spectra_sum_shifted_signed_terms() {
    let mut rng = StdRng::seed_from_u64(0x5bec);
    let lens: Vec<usize> = [1usize, 2, 5, 12, 30, 47, 64, 100, 200, 300].into_iter().chain([7 << 4, 21 << 3, 25 << 3, 27 << 3, 45 << 2, 135, 9 << 5]).collect();
    for (round, &len) in lens.iter().enumerate() {
        let t = [SERIAL, ON_POOL, SERIAL.with_twist_run(1024), ON_POOL.with_twist_run(16)][round % 4];
        let small = round % 2 == 1;
        let top_scale = if small { 63 } else { 40 };
        let inputs = 2 + round % 3;
        let cap = (len / 2).max(1);
        let x: Vec<Vec<u64>> = (0..inputs)
            .map(|_| {
                let l = rng.gen_range(1..=cap);
                (0..l).map(|_| if small { rng.gen::<u64>() >> 24 } else { rng.gen() }).collect()
            })
            .collect();
        let outputs: Vec<Vec<BatchTerm>> = (0..3)
            .map(|_| {
                (0..1 + rng.gen_range(0..4))
                    .filter_map(|_| {
                        let (a, b) = (rng.gen_range(0..inputs), rng.gen_range(0..inputs));
                        let reach = x[a].len() + x[b].len() - 1;
                        let room = len.checked_sub(reach)?;
                        let d = rng.gen_range(0..=room) as u64;
                        let rho = [0, top_scale, rng.gen_range(0..=top_scale)][rng.gen_range(0..3)];
                        Some(BatchTerm { a, b, shift: 64 * d + rho, minus: rng.gen() })
                    })
                    .collect()
            })
            .collect();
        let want: Vec<Vec<[u64; 3]>> = outputs.iter().map(|terms| batch_sums(&x, terms, len).iter().map(|c| [c[0], c[1], c[2]]).collect()).collect();
        let bound = Bound::Signed(176);
        for plan in [SpectrumPlan::cpu32(len, bound, &t).unwrap(), SpectrumPlan::cpu64(len, bound, &t).unwrap()] {
            assert!(run_batch(&plan, &x, &outputs, len) == want, "a batch at {len} points on {:?}, {outputs:?}", plan_primes(&plan));
            assert!(run_batch_as(&plan, &x, &outputs, len, true) == want, "a fused batch at {len} points on {:?}, {outputs:?}", plan_primes(&plan));
        }
        let mut tables = vec![DIRTY; SpectrumPlan::table_len32(len, bound).unwrap()];
        let lent = SpectrumPlan::cpu32_in(len, bound, &mut tables, &t).unwrap();
        assert!(run_batch(&lent, &x, &outputs, len) == want, "a batch at {len} points on lent tables");
        assert!(run_batch_as(&lent, &x, &outputs, len, true) == want, "a fused batch at {len} points on lent tables");
        let mut tables = vec![DIRTY; SpectrumPlan::table_len64(len, bound).unwrap()];
        let lent = SpectrumPlan::cpu64_in(len, bound, &mut tables, &t).unwrap();
        assert!(run_batch(&lent, &x, &outputs, len) == want, "a batch at {len} points on lent 60-bit tables");
        assert!(run_batch_as(&lent, &x, &outputs, len, true) == want, "a fused batch at {len} points on lent 60-bit tables");
    }
}

// `mul_add_terms` leaves the very words the same terms leave one `mul_add_shifted` at a time: into a
// fresh sum and into one with terms already in it, operands shared and not, empty operands skipped,
// on both tiers, serial and across the pool.
#[test]
fn test_spectra_fuse_terms_into_the_same_words() {
    let mut rng = StdRng::seed_from_u64(0xf05e);
    for (round, len) in [12usize, 100, 135, 300, 9 << 5, 5000].into_iter().enumerate() {
        let t = [SERIAL, ON_POOL, SERIAL.with_twist_run(16), ON_POOL.with_twist_run(1024)][round % 4];
        let bound = Bound::Signed(176);
        let x: Vec<Vec<u64>> = (0..4).map(|i| if i == 3 { Vec::new() } else { (0..len / 4).map(|_| rng.gen::<u64>() >> 8).collect() }).collect();
        let pick = |rng: &mut StdRng| -> (usize, usize, u64, Sign) {
            let (a, b) = (rng.gen_range(0..4), rng.gen_range(0..3));
            let shift = 64 * rng.gen_range(0..=len / 4) as u64 + [0, 13, 40][rng.gen_range(0..3)];
            (a, b, shift, if rng.gen() { Sign::Minus } else { Sign::Plus })
        };
        let lead: Vec<_> = (0..rng.gen_range(0..2)).map(|_| pick(&mut rng)).collect();
        // Include a leading empty operand and, on larger rounds, more than `TERMS_BATCH` (8) active terms.
        let count = if round >= 4 { 11 } else { 1 + round % 6 };
        let terms: Vec<_> = [(3, 0, 0, Sign::Plus)].into_iter().chain((0..count).map(|_| pick(&mut rng))).chain([(3, 1, 0, Sign::Minus)]).collect();
        for plan in [SpectrumPlan::cpu32(len, bound, &t).unwrap(), SpectrumPlan::cpu64(len, bound, &t).unwrap()] {
            let w = plan.spectrum_len();
            let mut store = vec![0u64; 4 * w];
            let spectra: Vec<Spectrum> = store.chunks_exact_mut(w).zip(&x).map(|(s, x)| plan.forward(x, s)).collect();
            let (mut one, mut fused) = (vec![7u64; w], vec![7u64; w]);
            let (mut a, mut b) = (plan.zeroed(&mut one), plan.zeroed(&mut fused));
            for &(i, j, shift, sign) in &lead {
                a.mul_add_shifted(&spectra[i], &spectra[j], shift, sign);
                b.mul_add_shifted(&spectra[i], &spectra[j], shift, sign);
            }
            for &(i, j, shift, sign) in &terms {
                a.mul_add_shifted(&spectra[i], &spectra[j], shift, sign);
            }
            let list: Vec<_> = terms.iter().map(|&(i, j, shift, sign)| (&spectra[i], &spectra[j], shift, sign)).collect();
            b.mul_add_terms(&list);
            b.mul_add_terms(&[]);
            assert!(a.words() == b.words(), "fused terms at {len} points on {:?}, {lead:?} then {terms:?}", plan_primes(&plan));
            let (mut l1, mut m1, mut h1) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            let (mut l2, mut m2, mut h2) = (vec![1u64; len], vec![1u64; len], vec![1u64; len]);
            plan.invert(a, &mut l1, &mut m1, &mut h1).unwrap();
            plan.invert(b, &mut l2, &mut m2, &mut h2).unwrap();
            assert!((l1, m1, h1) == (l2, m2, h2), "fused terms' coefficients at {len} points");
        }
    }
}

// OPT-14: exhaustive edge cases for 60-bit `Fused{2,3,4}Kernel64` — every count 1..=10 (including
// 5..=8 splits in `on_plain` and `on_twisted`), every operand deduplication graph (`Squares<2/3/4>`,
// `Shared2XX`, `Shared2YX`, swapped `Shared2XY`, `Cycle3` & `Star3` across permutations, `Distinct`),
// mixed `Twisted`+`Scaled`+`Plain`, `fresh` / non-`fresh` / `wide` (`forward()`), boundary residues
// (all `Sign::Minus` with `0`/`1`/`u64::MAX`/`Q::P - 1`), and odd non-vector-aligned lengths.
#[test]
fn test_opt14_fused64_edge_cases_and_boundaries() {
    let mut rng = StdRng::seed_from_u64(0x0b14_6464);
    let bound = Bound::Signed(176);
    for (round, &len) in [1usize, 2, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135, 300].iter().enumerate() {
        let t = [SERIAL.with_twist_run(16), ON_POOL.with_twist_run(16), SERIAL.with_twist_run(1024)][round % 3];
        let plan = SpectrumPlan::cpu64(len, bound, &t).unwrap();
        let w = plan.spectrum_len();
        let cap = (len / 3).max(1);
        let mk = |vals: &[u64]| -> Vec<u64> { (0..cap).map(|i| vals[i % vals.len()]).collect() };
        let inputs = [
            mk(&[0, u64::MAX, 1, Q1::P - 1]),
            mk(&[u64::MAX, Q3::P - 1, 0, Q2::P - 1]),
            mk(&[1, 0, Q1::P, u64::MAX - 1]),
            (0..cap).map(|_| rng.gen::<u64>() >> 16).collect(),
        ];
        let mut store = vec![0u64; 4 * w];
        let spectra: Vec<Spectrum> = store.chunks_exact_mut(w).zip(&inputs).map(|(s, x)| plan.forward(x, s)).collect();
        let max_d = len.saturating_sub(2 * cap - 1) as u64;
        let check = |init_fwd: bool, lead: &[(usize, usize, u64, Sign)], batch: &[(usize, usize, u64, Sign)], tag: &str| {
            let (mut one, mut fused) = (vec![0xdead_beefu64; w], vec![0xbeef_deadu64; w]);
            let (mut a, mut b) = if init_fwd {
                (plan.forward(&inputs[0], &mut one), plan.forward(&inputs[0], &mut fused))
            } else {
                (plan.zeroed(&mut one), plan.zeroed(&mut fused))
            };
            for &(i, j, sh, sg) in lead {
                a.mul_add_shifted(&spectra[i], &spectra[j], sh, sg);
                b.mul_add_shifted(&spectra[i], &spectra[j], sh, sg);
            }
            for &(i, j, sh, sg) in batch {
                a.mul_add_shifted(&spectra[i], &spectra[j], sh, sg);
            }
            let list: Vec<_> = batch.iter().map(|&(i, j, sh, sg)| (&spectra[i], &spectra[j], sh, sg)).collect();
            b.mul_add_terms(&list);
            assert_eq!(a.words(), b.words(), "OPT-14 words mismatch ({tag}) at len={len}");
            let (mut l1, mut m1, mut h1) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            let (mut l2, mut m2, mut h2) = (vec![1u64; len], vec![1u64; len], vec![1u64; len]);
            plan.invert(a, &mut l1, &mut m1, &mut h1).unwrap();
            plan.invert(b, &mut l2, &mut m2, &mut h2).unwrap();
            assert_eq!((l1, m1, h1), (l2, m2, h2), "OPT-14 invert mismatch ({tag}) at len={len}");
        };

        type TermSpec = (usize, usize, u64, Sign);
        let sh1 = 64 * (max_d / 2) + 7;
        let sh2 = 64 * max_d + 19;
        // 2-term: fresh `under(4p)` & non-fresh; Squares<2>, Shared2XX, Shared2YX, swapped Shared2XY, Distinct<2>.
        let two_cases: &[(&str, &[TermSpec])] = &[
            ("sq2_minus", &[(0, 0, 0, Sign::Minus), (1, 1, 0, Sign::Minus)]),
            ("xx_plain_minus", &[(0, 1, 0, Sign::Minus), (0, 2, 0, Sign::Minus)]),
            ("yx_scaled", &[(0, 1, 5, Sign::Plus), (1, 2, 11, Sign::Minus)]),
            ("xy_swap_twisted", &[(0, 1, sh1, Sign::Minus), (2, 0, sh2, Sign::Minus)]),
            ("distinct2_mixed", &[(0, 1, sh1, Sign::Plus), (2, 3, 13, Sign::Minus)]),
        ];
        for &(tag, batch) in two_cases {
            check(false, &[], batch, tag);
            check(false, &[(0, 1, 0, Sign::Minus)], batch, tag);
            check(true, &[], batch, tag);
        }
        // 3-term: Cycle3 & Star3 in non-canonical orders (testing `align_shared3`), Squares<3>, mixed kinds.
        let three_cases: &[(&str, &[TermSpec])] = &[
            ("cycle3_perm", &[(2, 0, 0, Sign::Minus), (0, 1, 0, Sign::Minus), (1, 2, 0, Sign::Minus)]),
            ("star3_perm", &[(1, 2, 7, Sign::Minus), (0, 2, 11, Sign::Minus), (0, 1, 13, Sign::Minus)]),
            ("sq3_mixed", &[(0, 0, sh1, Sign::Minus), (1, 1, 9, Sign::Minus), (2, 2, 0, Sign::Minus)]),
            ("tw2_plain1", &[(0, 1, 0, Sign::Plus), (1, 2, sh1, Sign::Minus), (2, 0, sh2, Sign::Minus)]),
        ];
        for &(tag, batch) in three_cases {
            check(false, &[], batch, tag);
            check(false, &[(1, 1, 0, Sign::Minus)], batch, tag);
        }
        // 4-term: all 4 `Sign::Minus` into non-fresh `acc` (pushes `sum` toward `16p - 1`!), Squares<4> & mixed.
        let four_all_minus = [
            (0, 1, 0, Sign::Minus),
            (1, 2, 7, Sign::Minus),
            (2, 3, sh1, Sign::Minus),
            (3, 0, sh2, Sign::Minus),
        ];
        let four_sq_minus = [
            (0, 0, 0, Sign::Minus),
            (1, 1, 0, Sign::Minus),
            (2, 2, 0, Sign::Minus),
            (3, 3, 0, Sign::Minus),
        ];
        for &(tag, batch) in &[("four_all_minus", &four_all_minus[..]), ("four_sq_minus", &four_sq_minus[..])] {
            check(false, &[], batch, tag);
            check(false, &[(0, 0, 0, Sign::Minus), (1, 1, 0, Sign::Minus)], batch, tag);
            check(true, &[], batch, tag);
        }
        // Counts 5, 6, 7, 8, 9, 10 (exercising split sub-batches in both `on_plain` and `on_twisted`
        // plus multi-batch `wide = true -> false` transition).
        let ten_plain: Vec<(usize, usize, u64, Sign)> = (0..10)
            .map(|k| (k % 4, (k + 1) % 4, if k % 3 == 0 { 0 } else { (k as u64 * 5) % 40 + 1 }, if k % 2 == 0 { Sign::Minus } else { Sign::Plus }))
            .collect();
        let ten_mixed: Vec<(usize, usize, u64, Sign)> = (0..10)
            .map(|k| (k % 4, (k + 2) % 4, if k == 1 { sh1 } else if k == 4 { sh2 } else if k % 2 == 0 { 0 } else { 13 }, Sign::Minus))
            .collect();
        for count in [5usize, 6, 7, 8, 9, 10] {
            check(false, &[], &ten_plain[..count], "plain_split_fresh");
            check(false, &[(0, 1, 0, Sign::Minus)], &ten_plain[..count], "plain_split_nonfresh");
            check(true, &[], &ten_plain[..count], "plain_split_wide");
            check(false, &[], &ten_mixed[..count], "mixed_split_fresh");
            check(false, &[(0, 1, 0, Sign::Minus)], &ten_mixed[..count], "mixed_split_nonfresh");
            check(true, &[], &ten_mixed[..count], "mixed_split_wide");
        }
    }
}

// Products of products, terms at another factor count, empty operands, the middle product's band, and
// what the band rule refuses.
#[test]
fn test_spectra_carry_their_factors_and_bands() {
    let mut rng = StdRng::seed_from_u64(0x5bed);
    let limbs = |rng: &mut StdRng, l: usize| -> Vec<u64> { (0..l).map(|_| rng.gen::<u64>() >> 8).collect() };
    for pool in [true, false] {
        let (x, y, z, u, v) = (limbs(&mut rng, 5), limbs(&mut rng, 4), limbs(&mut rng, 3), limbs(&mut rng, 6), limbs(&mut rng, 6));
        let len = 16;
        let plan = if pool { SpectrumPlan::cpu32(len, Bound::Bits(176), &ON_POOL) } else { SpectrumPlan::cpu64(len, Bound::Bits(176), &SERIAL) }.unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![0u64; 6 * w];
        let mut parts = store.chunks_exact_mut(w);
        let mut sp = |src: &[u64]| plan.forward(src, parts.next().unwrap());
        let (sx, sy, sz, su, sv) = (sp(&x), sp(&y), sp(&z), sp(&u), sp(&v));
        let mut acc = plan.zeroed(parts.next().unwrap());
        acc.mul_add(&sx, &sy);
        acc.mul_assign(&sz);
        acc.mul_add(&su, &sv);
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        plan.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
        let xy = coefficient_sums(&x, &y, None);
        let xy_low: Vec<u64> = xy.iter().map(|c| c[0]).collect();
        assert!(xy.iter().all(|c| c[1] < 1 << 63 && c[2] == 0));
        let mut want = vec![[0u64; 3]; len];
        let add = |want: &mut Vec<[u64; 3]>, k: usize, value: u128| {
            let (low, over) = (want[k][0] as u128 | (want[k][1] as u128) << 64).overflowing_add(value);
            want[k] = [low as u64, (low >> 64) as u64, want[k][2] + over as u64];
        };
        for (i, c) in xy.iter().enumerate() {
            let c = c[0] as u128 | (c[1] as u128) << 64;
            for (j, &zj) in z.iter().enumerate() {
                let (lo_part, hi_part) = ((c as u64) as u128 * zj as u128, (c >> 64) * zj as u128);
                add(&mut want, i + j, lo_part);
                let shifted = hi_part << 64;
                add(&mut want, i + j, shifted);
                want[i + j][2] += (hi_part >> 64) as u64;
            }
        }
        let _ = xy_low;
        for (k, c) in coefficient_sums(&u, &v, None).iter().enumerate() {
            add(&mut want, k, c[0] as u128 | (c[1] as u128) << 64);
            want[k][2] += c[2];
        }
        let got: Vec<[u64; 3]> = (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect();
        assert_eq!(got, want, "(x y) z + u v, pool {pool}");
    }

    // The middle product: x of 2s - 1 limbs by y of s, at 2s + 1 points, read from s - 3.
    for s in [4usize, 7, 33, 100, 257] {
        let (x, y) = (limbs(&mut rng, 2 * s - 1), limbs(&mut rng, s));
        let full = coefficient_sums(&x, &y, None);
        for pool in [true, false] {
            let plan = if pool { SpectrumPlan::cpu32(2 * s + 1, Bound::Terms(s as u64), &SERIAL) } else { SpectrumPlan::cpu64(2 * s + 1, Bound::Terms(s as u64), &SERIAL) }.unwrap();
            let w = plan.spectrum_len();
            let (mut a, mut b, mut c) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let (sx, sy) = (plan.forward(&x, &mut a), plan.forward(&y, &mut b));
            let mut sum = plan.zeroed(&mut c);
            sum.mul_add(&sx, &sy);
            let (from, len) = (s - 3, s + 2);
            let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
            plan.invert_band(sum, from, &mut lo, &mut mid, &mut hi).unwrap();
            let got: Vec<[u64; 3]> = (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect();
            assert_eq!(got, full[from..from + len], "the middle band of {} by {s} limbs, pool {pool}", 2 * s - 1);
        }
    }

    let plan = SpectrumPlan::cpu64(8, Bound::Terms(8), &SERIAL).unwrap();
    let w = plan.spectrum_len();
    let (mut a, mut b, mut c) = (vec![1u64; w], vec![1u64; w], vec![1u64; w]);
    let (empty, one) = (plan.forward(&[], &mut a), plan.forward(&[3], &mut b));
    let mut sum = plan.zeroed(&mut c);
    sum.mul_add(&empty, &one);
    let (mut lo, mut mid, mut hi) = ([5u64; 8], [5u64; 8], [5u64; 8]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
    assert!(lo == [0; 8] && mid == [0; 8] && hi == [0; 8]);
    assert!(SpectrumPlan::cpu64(8, Bound::Signed(177), &SERIAL).is_ok() && SpectrumPlan::cpu32(8, Bound::Signed(177), &SERIAL).is_ok());
    assert!(matches!(SpectrumPlan::cpu64(8, Bound::Signed(178), &SERIAL), Err(NttError::TooLarge { .. })));
}

// Batches past 2^18 points on the pool, where every pass is cut and a shifted term's runs cross
// stretches.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_spectra_split_across_the_pool() {
    let mut rng = StdRng::seed_from_u64(0x5bee);
    for len in [(1usize << 18) + 77, 15 << 14, 27 << 13, 7 << 16] {
        let x: Vec<Vec<u64>> = (0..3).map(|_| (0..rng.gen_range(len / 5..len / 2)).map(|_| rng.gen::<u64>() >> 24).collect()).collect();
        let mut terms = Vec::new();
        for (a, b) in [(0, 1), (1, 1), (2, 0), (0, 2)] {
            let room = len - (x[a].len() + x[b].len() - 1);
            terms.push(BatchTerm { a, b, shift: 64 * rng.gen_range(0..=room) as u64 + rng.gen_range(0..=40), minus: rng.gen() });
        }
        let mut want = vec![[0u64; 4]; len];
        for term in &terms {
            let shape = Shape::Linear { a: x[term.a].len(), b: x[term.b].len() };
            let conv = Convolution::cpu64(shape, &ON_POOL).unwrap();
            let (d, rho) = ((term.shift / 64) as usize, (term.shift % 64) as u32);
            for (k, c) in convolved(&conv, &x[term.a], Some(&x[term.b])).into_iter().enumerate() {
                let c = c[0] as u128 | (c[1] as u128) << 64;
                let value = [(c << rho) as u64, ((c << rho) >> 64) as u64, if rho == 0 { 0 } else { (c >> (128 - rho)) as u64 }, 0];
                let mut carry = false;
                for limb in 0..4 {
                    let at = &mut want[k + d][limb];
                    let (v, c1) = if term.minus { at.overflowing_sub(value[limb]) } else { at.overflowing_add(value[limb]) };
                    let (v, c2) = if term.minus { v.overflowing_sub(carry as u64) } else { v.overflowing_add(carry as u64) };
                    (*at, carry) = (v, c1 | c2);
                }
            }
        }
        let want: Vec<[u64; 3]> = want.iter().map(|c| [c[0], c[1], c[2]]).collect();
        assert!(want.iter().filter(|c| **c != [0; 3]).count() > len / 4 && terms.iter().any(|term| term.shift >= 64));
        let bound = Bound::Signed(176);
        for t in [ON_POOL, ON_POOL.with_twist_run(16)] {
            for plan in [SpectrumPlan::cpu32(len, bound, &t).unwrap(), SpectrumPlan::cpu64(len, bound, &t).unwrap()] {
                let got = run_batch(&plan, &x, &[terms.clone()], len);
                assert!(got[0] == want, "a batch at {len} points on the pool, {:?}, {terms:?}", plan_primes(&plan));
            }
        }
    }
}

#[test]
#[should_panic(expected = "a term reaches")]
fn test_a_band_past_the_rule_is_refused() {
    let plan = SpectrumPlan::cpu64(10, Bound::Terms(10), &SERIAL).unwrap();
    let w = plan.spectrum_len();
    let (mut a, mut c) = (vec![0u64; w], vec![0u64; w]);
    let x = plan.forward(&[1; 8], &mut a);
    let mut sum = plan.zeroed(&mut c);
    sum.mul_add(&x, &x);
    let (mut lo, mut mid, mut hi) = ([0u64; 4], [0u64; 4], [0u64; 4]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
}

#[test]
#[should_panic(expected = "spectra of different plans")]
fn test_spectra_of_two_plans_do_not_mix() {
    let (one, other) = (SpectrumPlan::cpu64(10, Bound::Terms(10), &SERIAL).unwrap(), SpectrumPlan::cpu64(40, Bound::Terms(10), &SERIAL).unwrap());
    let (mut a, mut b, mut c) = (vec![0u64; one.spectrum_len()], vec![0u64; other.spectrum_len()], vec![0u64; one.spectrum_len()]);
    let (x, y) = (one.forward(&[1], &mut a), other.forward(&[1], &mut b));
    one.zeroed(&mut c).mul_add(&x, &y);
}

// The pool's six-prime convolutions against the 60-bit tier, all ones.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_six_prime_convolutions_match_the_60_bit_tier() {
    let l = (17..=22).map(|k| (1usize << k) + 1).find(|&l| ntt_sizes32(2 * l - 1, l).unwrap().cnt == 6).unwrap();
    let shape = Shape::Linear { a: l, b: l };
    let ones = vec![u64::MAX; l];
    let conv32 = Convolution::cpu32(shape, &ON_POOL).unwrap();
    let conv64 = Convolution::cpu64(shape, &ON_POOL).unwrap();
    assert!(convolved(&conv32, &ones, Some(&ones)) == convolved(&conv64, &ones, Some(&ones)), "six primes against the 60-bit tier");
    let mut tables = vec![0u64; Convolution::table_len32(shape).unwrap()];
    let lent = Convolution::cpu32_in(shape, &mut tables, &ON_POOL).unwrap();
    assert!(convolved(&lent, &ones, None) == convolved(&conv64, &ones, None), "a six-prime square on lent tables");
    let mut tables = vec![DIRTY; Convolution::table_len64(shape).unwrap()];
    let lent = Convolution::cpu64_in(shape, &mut tables, &ON_POOL).unwrap();
    assert!(convolved(&lent, &ones, None) == convolved(&conv64, &ones, None), "the 60-bit square on lent tables, on the pool");
}

// The carry through every later stretch of the CRT: all-ones products, one coefficient a stretch.
#[test]
fn test_products_carry_across_stretches() {
    let one_a_stretch = ON_POOL.with_cut_crt(Cut { least: 1, count: 1 });
    for t in [one_a_stretch, one_a_stretch.with_wide(Some(0)), ON_POOL.with_cut_crt(Cut { least: 3, count: 2 })] {
        for k in [1usize, 2, 3, 7, 64, 301] {
            let a = vec![u64::MAX; k];
            let mut b = vec![0u64; k + 1];
            (b[0], b[k]) = (1, 1);
            let product = Product::new(k, k + 1, &t).unwrap();
            let mut out = vec![5u64; product.out_len()];
            let top = product.mul(&a, &b, &mut out, &mut vec![0u64; product.scratch_len()]);
            assert!(out.len() == 2 * k && out.iter().all(|&l| l == u64::MAX) && top == 0, "(2^(64 {k}) - 1)(2^(64 {k}) + 1), {t:?}");
            // The square's top limb is returned: all ones (but the last bit of one limb's).
            let square = Product::new(k, k, &t).unwrap();
            let mut out = vec![5u64; square.out_len()];
            let top = square.sqr(&a, &mut out, &mut vec![0u64; square.scratch_len()]);
            assert!(top >= u64::MAX - 1 && out == ones_product(k, k)[..2 * k - 1] && top == ones_product(k, k)[2 * k - 1], "{k} limbs of ones squared, {t:?}");
            let mut whole = vec![5u64; 2 * k + 1];
            assert!(square.sqr(&a, &mut whole, &mut vec![0u64; square.scratch_len()]) == 0 && whole == ones_product(k, k), "{k} limbs of ones squared, whole, {t:?}");
        }
    }
}

// A length the pool's five cheapest primes take without holding every product of it: the length,
// the primes at their sizes, and the products of two limbs they hold in a coefficient.
fn five_primes_short_of_their_length() -> (usize, NttSizes, usize) {
    let mut sizes = all_sizes();
    sizes.retain(|&n| n <= NTT_MAX_LEN);
    let (to, five) = sizes
        .windows(2)
        .map(|pair| {
            let five = ntt_sizes32(pair[0] + 1, 1).unwrap();
            (five.sizes().iter().copied().min().unwrap(), five)
        })
        .find(|&(to, five)| (2 * five.modulus()[2] as usize) < to)
        .expect("five primes hold every product");
    (to, five, five.modulus()[2] as usize)
}

// (2^(64 l) - 1) (2^(64 m) - 1).
fn ones_product(l: usize, m: usize) -> Vec<u64> {
    debug_assert!(l >= m);
    let mut want = vec![u64::MAX; l + m + 1];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want[l + m] = 0;
    want
}

// All-ones products at the switch from five primes to six.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_all_ones_products_at_the_six_prime_switch() {
    let mut sizes = all_sizes();
    sizes.retain(|&n| n <= NTT_MAX_LEN);

    let cnt = |l: usize| ntt_sizes32(2 * l - 1, l).unwrap().cnt;
    let mut edge = None;
    for pair in sizes.windows(2) {
        let (mut five, mut six) = (pair[0] / 2 + 1, pair[1].div_ceil(2));
        if five >= six || cnt(five) != 5 {
            continue;
        }
        if cnt(six) != 6 {
            if cnt(six + 1) == 6 {
                edge = Some(six);
            }
            continue;
        }
        while six - five > 1 {
            let mid = five + (six - five) / 2;
            if cnt(mid) == 5 { five = mid } else { six = mid }
        }
        edge = Some(five);
    }
    let l = edge.expect("no square parts five primes from six");
    #[cfg(feature = "wgpu")]
    let on_device = device::here("all-ones products at the switch from five primes to six");
    for l in [l, l + 1] {
        let ones = vec![u64::MAX; l];
        let want = ones_product(l, l);
        assert!(ntt_product32(&ones, None, &SERIAL) == want, "{l} limbs of ones, squared");
        assert!(ntt_product32(&ones, Some(&ones), &SERIAL) == want, "{l} limbs of ones, twice");
        #[cfg(feature = "wgpu")]
        if on_device {
            assert!(device::device_limbs(&ones, None, &device::DEVICE) == want, "{l} limbs of ones, squared on the device");
            assert!(device::device_limbs(&ones, Some(&ones), &device::DEVICE) == want, "{l} limbs of ones, twice on the device");
        }
    }

    let (to, five, hold) = five_primes_short_of_their_length();
    assert_eq!(ntt_sizes32(to, hold), Ok(five));
    assert_ne!(ntt_sizes32(to, hold + 1), Ok(five));
    // A plan of those five primes made for a shorter operand of one limb, on the longest it takes
    // (`test_a_plan_takes_every_length_it_holds` has that it takes none longer): all ones.
    let made = Product::new(to, 1, &SERIAL.with_wide(None)).unwrap();
    assert!(made.takes(to + 1 - hold, hold));
    let mut limbs = vec![DIRTY; to + 2];
    made.mul(&vec![u64::MAX; to + 1 - hold], &vec![u64::MAX; hold], &mut limbs, &mut vec![DIRTY; made.scratch_len()]);
    assert!(limbs == ones_product(to + 1 - hold, hold), "{} by {hold} limbs of ones on a plan made for {to} by 1", to + 1 - hold);
    for short in [hold, hold + 1] {
        let long = to + 1 - short;
        let (a, b) = (vec![u64::MAX; long], vec![u64::MAX; short]);
        assert!(ntt_product32(&a, Some(&b), &SERIAL) == ones_product(long, short), "{long} by {short} limbs of ones");
        #[cfg(feature = "wgpu")]
        if on_device {
            assert!(device::device_limbs(&a, Some(&b), &device::DEVICE) == ones_product(long, short), "{long} by {short} limbs of ones on the device");
        }
    }
}

// The 60-bit tier.

// Miller-Rabin on the first twelve primes: exact for 64-bit numbers.
fn is_prime64(n: u64) -> bool {
    let bases = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 || bases.iter().any(|&b| n.is_multiple_of(b)) {
        return bases.contains(&n);
    }
    let twos = (n - 1).trailing_zeros();
    bases.iter().all(|&b| {
        let mut x = mod_pow64(b, (n - 1) >> twos, n);
        (x == 1 || x == n - 1) || (1..twos).any(|_| {
            x = mod_mul64(x, x, n);
            x == n - 1
        })
    })
}

fn sizes64(max: usize) -> Vec<usize> {
    all_sizes64().into_iter().filter(|&n| n <= max).collect()
}

fn word(rng: &mut StdRng, bound: u64) -> u64 {
    match rng.gen_range(0..6) {
        0 => 0,
        1 => bound - 1,
        _ => rng.gen_range(0..bound),
    }
}

fn prime64_is_sound<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    assert!(is_prime64(p));
    assert_eq!(NTT_PRIMES64[Q::IDX], p);
    assert_eq!(p.wrapping_mul(Q::P_INV), 1);
    assert_eq!(Q::R as u128, (1u128 << 64) % p as u128);

    // A root has the order asked for: one to it, not one to it over a prime.
    for den in [1u64, 2, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135, 1 << 20, 9 << 30, 1 << 41, 7 << 41, 135 << 41, 4725 << 41] {
        let w = root64::<Q>(1, den);
        assert_eq!(mod_pow64(w, den, p), 1);
        for q in [2, 3, 5, 7] {
            assert!(den % q != 0 || mod_pow64(w, den / q, p) != 1, "a {den}th root of order under {den}");
        }
    }
    let pair = |w: u64| [w, (((w as u128) << 64) / p as u128) as u64];
    for (table, den) in [(&Q::W135[..], 135u64), (&Q::W25[..], 25), (&Q::W21[..], 21)] {
        assert!(table.iter().enumerate().all(|(i, &w)| w == pair(root64::<Q>(i as u64, den))), "the {den}th roots");
    }
    let dens = NTT_ODD_PARTS64.iter().flat_map(|&odd| (1..=odd).filter(move |den| odd % den == 0));
    for den in dens {
        for num in 0..2 * den {
            assert_eq!(unit_root64::<Q>(num, den), pair(root64::<Q>(num as u64, den as u64)), "w_{den}^{num}");
        }
    }

    // The quotient step keeps the residue and leaves under 65/64 p.
    assert_eq!(Q::M52, ((1u128 << 72) / p as u128) as u64);
    let edges = (0..=u64::MAX / p).flat_map(|k| [k * p, k * p + 1, (k * p).saturating_sub(1), (k * p).saturating_add(p / 2)]);
    let random: Vec<u64> = (0..20_000).map(|_| rng.gen()).collect();
    for x in edges.chain([u64::MAX, u64::MAX - 1, (1 << 52) - 1, 1 << 52]).chain(random) {
        let r = quotient_step64(x, Q::M52, p);
        assert!(r % p == x % p && r < p + p / 64, "quotient_step64({x}) leaves {r}");
        let (under, settled) = (x % (16 * p), Lanes64::settled::<Q>(x % (16 * p)));
        assert!(settled < 2 * p && settled % p == under % p, "{under} settled leaves {settled}");
    }

    for _ in 0..20_000 {
        let a = match rng.gen_range(0..4) {
            0 => u64::MAX,
            1 => word(&mut rng, 16 * p),
            _ => rng.gen(),
        };
        let b = word(&mut rng, p);
        let lazy = mont_mul_lazy64(a, b, p, Q::P_INV);
        assert!(lazy > 0 && lazy < 2 * p, "mont_mul_lazy64({a}, {b}) leaves {lazy}");
        assert_eq!(mod_mul64(lazy % p, Q::R, p), mod_mul64(a % p, b, p), "mont_mul_lazy64({a}, {b})");
        assert_eq!(mont_mul64(a, b, p, Q::P_INV), lazy % p);

        assert_eq!(shoup_of64::<Q>(b), pair(b), "the second word of {b}");
        let got = mul_shoup64(a, pair(b), p);
        assert!(got < 2 * p, "mul_shoup64({a}, {b}) leaves {got}");
        assert_eq!(got % p, mod_mul64(a % p, b, p), "mul_shoup64({a}, {b})");
    }
}

#[test]
fn test_primes64_are_sound() {
    each_prime64!(prime64_is_sound, 0x64a);
    let product = NTT_PRIMES64.iter().fold([1, 0, 0], |m, &p| mul_add_192(m, p, 0));
    assert_eq!(NTT_MAX_TERMS64, product[2]);
    const { assert!(NTT_MAX_TERMS64 > 1 << 50) };
}

// Both transforms against their sums at every size to 320 points.
fn transforms64_match<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    for n in sizes64(320) {
        let w = root64::<Q>(1, n as u64);
        assert!(w == ntt_root64::<Q>(n));
        let (w_inv, n_inv) = (mod_pow64(w, n as u64 - 1, p), mod_pow64(n as u64, p - 2, p));
        let order = spectrum_order(n);
        let tw = dyn_ntt_table64::<Q>(n);
        for case in 0..2 {
            let x: Vec<u64> = (0..n).map(|_| if case == 0 { p - 1 } else { word(&mut rng, p) }).collect();
            let want = sums64::<Q>(&x, w);

            let mut got = x.clone();
            ntt64_reduced::<Q, NTTForward>(&mut got, &tw);
            let in_order: Vec<u64> = order.iter().map(|&k| want[k]).collect();
            assert!(got == in_order, "forward at {n} points");

            let mut got: Vec<u64> = order.iter().map(|&k| x[k]).collect();
            ntt64_reduced::<Q, NTTBackward>(&mut got, &tw);
            assert!(got == want, "backward at {n} points");

            let mut got = x.clone();
            ntt64::<Q, NTTForward>(&mut got, &tw, &SERIAL);
            assert!(got == in_order, "a caller's forward at {n} points");
            let read = NttSpectrum::new(&got);
            assert!((0..n).all(|k| read[k] == want[k]), "a caller's forward at {n} points, read by frequency");
            let mut natural = got.clone();
            ntt_natural_order(&mut natural, &SERIAL);
            assert!(natural == want, "a caller's forward at {n} points, in the frequencies' order");
            ntt64::<Q, NTTBackward>(&mut got, &tw, &SERIAL);
            assert!(got == x, "a caller's backward after forward at {n} points");
            let want: Vec<u64> = sums64::<Q>(&x, w_inv).iter().map(|&sum| mod_mul64(sum, n_inv, p)).collect();
            let mut got = x.clone();
            ntt_transform_order(&mut got, &SERIAL);
            ntt64::<Q, NTTBackward>(&mut got, &tw, &SERIAL);
            assert!(got == want, "a caller's backward at {n} points");
        }
    }
}

fn sums64<Q: NTTPrime64>(x: &[u64], w: u64) -> Vec<u64> {
    let (n, p) = (x.len(), Q::P);
    let mut pw = vec![1u64; n];
    for i in 1..n {
        pw[i] = mod_mul64(pw[i - 1], w, p);
    }
    (0..n).map(|k| x.iter().enumerate().fold(0, |acc, (j, &x)| (acc + mod_mul64(x, pw[j * k % n], p)) % p)).collect()
}

// The lazy transforms against the plain ones from the top of each input range, to 600 points and past a
// leaf.
fn lazy64_matches_reduced<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    let large = [1usize << 13, 1 << 14, 3 << 13, 3 << 14, 5 << 12, 5 << 13, 7 << 12, 7 << 13, 9 << 12, 9 << 13, 15 << 12, 15 << 13];
    // Composites past a leaf of 64 points: past the usual leaf they are too slow in a debug build.
    const SHORT_LEAF: Tuning = SERIAL.with_leaf64(1 << 6);
    let short = [21usize << 7, 21 << 8, 25 << 7, 25 << 8, 27 << 7, 27 << 8, 45 << 7, 45 << 8, 135 << 7, 135 << 8];
    let sizes = sizes64(600).into_iter().chain(large).map(|n| (n, &SERIAL)).chain(short.map(|n| (n, &SHORT_LEAF)));
    for (n, gates) in sizes {
        let tw = dyn_ntt_table64::<Q>(n);
        for case in 0..2 {
            let loaded = loaded_under(n);
            for (inverse, takes, leaves) in [(false, 16, 16), (false, loaded, 16), (true, 4, 16)] {
                let x: Vec<u64> = (0..n).map(|_| if case == 0 { takes * p - 1 } else { word(&mut rng, takes * p) }).collect();
                let (mut got, mut want): (Vec<u64>, Vec<u64>) = (x.clone(), x.iter().map(|&x| x % p).collect());
                if inverse {
                    transform64::<Q, NTTBackward>(&mut got, &tw, gates, 16);
                    ntt64_reduced::<Q, NTTBackward>(&mut want, &tw);
                } else {
                    transform64::<Q, NTTForward>(&mut got, &tw, gates, takes);
                    ntt64_reduced::<Q, NTTForward>(&mut want, &tw);
                }
                assert!(got.iter().all(|&g| g < leaves * p), "at {n} points, backward {inverse}: past {leaves}p");
                assert!(got.iter().zip(&want).all(|(&g, &w)| g % p == w), "at {n} points, backward {inverse}");
            }
        }
    }
}

#[test]
fn test_transforms64_match_the_sums() {
    each_prime64!(transforms64_match, 0x64b);
    each_prime64!(lazy64_matches_reduced, 0x64f);
}

// The network as the device runs it (`steps64`), a level at a time on the CPU's butterflies, against
// `transform64` word for word.
fn steps64_are_the_network<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    let large = [1usize << 13, 1 << 14, 3 << 12, 5 << 12, 7 << 11, 9 << 11, 15 << 10, 21 << 9, 25 << 9, 27 << 9, 45 << 8, 135 << 7];
    for n in sizes64(2000).into_iter().chain(large) {
        let tw = dyn_ntt_table64::<Q>(n);
        for gates in [SERIAL, SERIAL.with_top8_min(Some(8)), SERIAL.with_top8_min(None)] {
            // 8p is no operand's range, but it parts the folds 16p, 4p and 2p agree on.
            for (inverse, takes) in [(false, 16), (false, 8), (false, loaded_under(n)), (true, 4)] {
                let x: Vec<u64> = (0..n).map(|_| word(&mut rng, takes * p)).collect();
                let (mut got, mut want) = (x.clone(), x);
                let steps = steps64(n, takes, inverse, &gates);
                if inverse {
                    transform64::<Q, NTTBackward>(&mut want, &tw, &gates, 16);
                    run_steps64::<Q, NTTBackward>(&mut got, &tw, &steps, &gates);
                } else {
                    transform64::<Q, NTTForward>(&mut want, &tw, &gates, takes);
                    run_steps64::<Q, NTTForward>(&mut got, &tw, &steps, &gates);
                }
                assert!(got == want, "at {n} points, backward {inverse}, from {takes}p, top8 from {:?}: {steps:?}", gates.top8_min());
            }
        }
    }
}

#[test]
fn test_steps64_are_the_network() {
    each_prime64!(steps64_are_the_network, 0x5e64);
}

// With every gate open, at sizes asserted to reach each split path.
#[test]
fn test_split_transforms64_match() {
    const TRIP: Tuning = SPLIT.with_trip(Some(1 << 12));
    let trips = [4u32, 6].map(|layers| [TRIP.with_trip_layers(layers), SPLIT.with_trip(Some(16)).with_trip_layers(layers)]).concat();
    assert!(trips.iter().map(|t| t.trip_layers()).max() == Some(6));
    assert!([1usize << 16, (1 << 17) / 8, (3 << 14) / 3, (15 << 14) / 15, (7 << 14) / 7].iter().all(|&block| reaches(TRIP.trip(), block) && core_splits(block, &TRIP)));
    assert!(TRIP.cut_core.grain((1 << 18) / 16, true) < (1 << 18) / 16);
    assert!(SPLIT.cut_core.grain((1 << 17) / 8, true) < (1 << 17) / 8 && SPLIT.cut_core.grain((1 << 16) / 4, true) < (1 << 16) / 4);
    assert!(SPLIT.cut_core.grain((3 << 15) / 6, true) < (3 << 15) / 6);
    assert!(SPLIT.cut_stage.grain((3 << 14) / 3, true) != usize::MAX && SPLIT.cut_stage.grain((15 << 14) / 15, true) != usize::MAX);
    assert!(SPLIT.cut_stage.grain((7 << 14) / 7, true) != usize::MAX && SPLIT.splits(7 << 14));
    let mut rng = StdRng::seed_from_u64(0x650);
    let p = Q1::P;
    for n in [1usize << 15, 1 << 16, 1 << 17, 3 << 14, 3 << 15, 5 << 14, 7 << 14, 15 << 14, 1 << 18] {
        let tw = dyn_ntt_table64::<Q1>(n);
        let x: Vec<u64> = (0..n).map(|_| word(&mut rng, 16 * p)).collect();
        let (mut got, mut want): (Vec<u64>, Vec<u64>) = (x.clone(), x.iter().map(|&x| x % p).collect());
        transform64::<Q1, NTTForward>(&mut got, &tw, &SPLIT, 16);
        ntt64_reduced::<Q1, NTTForward>(&mut want, &tw);
        assert!(got.iter().zip(&want).all(|(&g, &w)| g < 16 * p && g % p == w), "forward at {n} points, every gate open");
        for t in &trips {
            let mut tripped = x.clone();
            transform64::<Q1, NTTForward>(&mut tripped, &tw, t, 16);
            assert!(tripped == got, "forward at {n} points, {} layers a trip from {:?}", t.trip_layers(), t.trip());
        }

        let x: Vec<u64> = (0..n).map(|_| word(&mut rng, 4 * p)).collect();
        let (mut got, mut want): (Vec<u64>, Vec<u64>) = (x.clone(), x.iter().map(|&x| x % p).collect());
        transform64::<Q1, NTTBackward>(&mut got, &tw, &SPLIT, 16);
        ntt64_reduced::<Q1, NTTBackward>(&mut want, &tw);
        assert!(got.iter().zip(&want).all(|(&g, &w)| g < 16 * p && g % p == w), "backward at {n} points, every gate open");
        for t in &trips {
            let mut tripped = x.clone();
            transform64::<Q1, NTTBackward>(&mut tripped, &tw, t, 16);
            assert!(tripped == got, "backward at {n} points, {} layers a trip from {:?}", t.trip_layers(), t.trip());
        }
    }
    for n in [21usize << 12, 25 << 12, 27 << 11, 45 << 11, 135 << 10] {
        let core = 1 << n.trailing_zeros();
        assert!(FINE.cut_stage.grain(core, true) < core && core_splits(core, &FINE), "{n} points no longer cut fine");
        let tw = dyn_ntt_table64::<Q1>(n);
        for inverse in [false, true] {
            let x: Vec<u64> = (0..n).map(|_| word(&mut rng, if inverse { 4 } else { 16 } * p)).collect();
            let (mut got, mut want): (Vec<u64>, Vec<u64>) = (x.clone(), x.iter().map(|&x| x % p).collect());
            if inverse {
                transform64::<Q1, NTTBackward>(&mut got, &tw, &FINE, 16);
                ntt64_reduced::<Q1, NTTBackward>(&mut want, &tw);
            } else {
                transform64::<Q1, NTTForward>(&mut got, &tw, &FINE, 16);
                ntt64_reduced::<Q1, NTTForward>(&mut want, &tw);
            }
            assert!(got.iter().zip(&want).all(|(&g, &w)| g < 16 * p && g % p == w), "at {n} points, backward {inverse}, cut fine");
        }
    }
}

// Two radix-3 stages in one trip leave the words of a trip each.
#[test]
fn test_radix9_trips_leave_the_same_words() {
    let mut rng = StdRng::seed_from_u64(0x99);
    let p = Q3::P;
    for n in [9usize, 18, 9 << 6, 9 << 13, 27, 27 << 5, 27 << 12, 45, 45 << 4, 45 << 11, 135, 135 << 3, 135 << 9] {
        let tw = dyn_ntt_table64::<Q3>(n);
        for plain in [SERIAL, FINE] {
            let tripped = plain.with_trip9(Some(9));
            for (inverse, takes) in [(false, 16), (false, loaded_under(n)), (true, 4)] {
                let x: Vec<u64> = (0..n).map(|_| word(&mut rng, takes * p)).collect();
                let (mut want, mut got) = (x.clone(), x);
                if inverse {
                    transform64::<Q3, NTTBackward>(&mut want, &tw, &plain, 16);
                    transform64::<Q3, NTTBackward>(&mut got, &tw, &tripped, 16);
                } else {
                    transform64::<Q3, NTTForward>(&mut want, &tw, &plain, takes);
                    transform64::<Q3, NTTForward>(&mut got, &tw, &tripped, takes);
                }
                assert!(got == want, "{n} points, backward {inverse}, from {takes}p, {plain:?}: one trip for two stages");
            }
        }
    }
}

// A point times 2^64, points anywhere in [0, 16p).
fn read64<Q: NTTPrime64>(res: &[u64]) -> Vec<u64> {
    assert!(res.iter().all(|&r| r < 16 * Q::P));
    res.iter().map(|&r| mod_mul64(r % Q::P, Q::R, Q::P)).collect()
}

// Both convolutions against the cyclic sum at every size to 2,000 points.
fn convolutions64_match<Q: NTTPrime64>((gates, seed): (&'static Tuning, u64)) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    for n in sizes64(2000) {
        let len = n.min(48);
        let limb = |rng: &mut StdRng| match rng.gen_range(0..8) {
            0 => 0,
            1 => u64::MAX,
            2 => Q::P - 1,
            _ => rng.gen(),
        };
        let a: Vec<u64> = (0..rng.gen_range(1..=len)).map(|_| limb(&mut rng)).collect();
        let b: Vec<u64> = (0..len).map(|_| limb(&mut rng)).collect();
        let tw = dyn_ntt_table64::<Q>(n);
        let (mut res, mut second) = (vec![0x5ca7_c4ed_5ca7_c4edu64; n], vec![0x5ca7_c4ed_5ca7_c4edu64; n]);

        ntt_convolution64::<Q>(&a, &b, &mut res, &tw, &mut second, gates);
        assert!(read64::<Q>(&res) == cyclic(&a, &b, n, Q::P), "product at {n} points, {gates:?}");
        ntt_sqr_convolution64::<Q>(&b, &mut res, &tw, gates);
        assert!(read64::<Q>(&res) == cyclic(&b, &b, n, Q::P), "square at {n} points, {gates:?}");

        let a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        let mut b = vec![0u64; n];
        for at in [0, n / 3, n / 2 + 1, n - 1] {
            b[at % n] = rng.gen();
        }
        ntt_convolution64::<Q>(&a, &b, &mut res, &tw, &mut second, gates);
        assert!(read64::<Q>(&res) == cyclic(&a, &b, n, Q::P), "dense product at {n} points, {gates:?}");
    }
}

// Leaves making their own roots (`leaf_roots64`) leave the whole table's words.
#[test]
fn test_leaf_roots64_leave_the_same_words() {
    let mut rng = StdRng::seed_from_u64(0x1eaf);
    let mut sizes = vec![1usize << 12, 1 << 13, 3 << 12, 5 << 11, 7 << 11, 9 << 10, 15 << 10, 21 << 9, 25 << 9, 27 << 9, 45 << 8, 135 << 7];
    if !cfg!(debug_assertions) {
        sizes.extend([1 << 16, 1 << 17, 1 << 18, 3 << 16, 7 << 15, 135 << 11]);
    }
    let tunings = [SERIAL.with_leaf64(256), SERIAL.with_leaf64(4096), SPLIT.with_leaf64(1024), SPLIT.with_leaf64(256).with_trip(Some(256)), SPLIT.with_leaf64(4096).with_trip(Some(1 << 12)).with_trip_layers(6), SPLIT.with_leaf64(1 << 30).with_trip(Some(16)).with_trip_layers(6)];
    let p = Q2::P;
    for &n in &sizes {
        let full = dyn_ntt_table64::<Q2>(n);
        for t in &tunings {
            let short = short_ntt_table64::<Q2>(n, t.leaf64());
            assert!(short.core(0).len() < 1 << n.trailing_zeros(), "{n} points' table under {t:?} is whole");
            for (inverse, takes) in [(false, 16), (true, 4)] {
                let x: Vec<u64> = (0..n).map(|_| word(&mut rng, takes * p)).collect();
                let (mut got, mut want) = (x.clone(), x);
                if inverse {
                    transform64::<Q2, NTTBackward>(&mut want, &full, t, 16);
                    transform64::<Q2, NTTBackward>(&mut got, &short, t, 16);
                } else {
                    transform64::<Q2, NTTForward>(&mut want, &full, t, takes);
                    transform64::<Q2, NTTForward>(&mut got, &short, t, takes);
                }
                assert!(got == want, "{n} points, backward {inverse}, leaves' own roots under {t:?}: the words differ");
            }
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..n / 2 + 3).map(|_| rng.gen()).collect(), (0..n / 3).map(|_| rng.gen()).collect());
            let (mut want, mut got, mut second) = (vec![7u64; n], vec![7u64; n], vec![7u64; n]);
            ntt_convolution64::<Q2>(&a, &b, &mut want, &full, &mut second, t);
            ntt_convolution64::<Q2>(&a, &b, &mut got, &short, &mut second, t);
            assert!(got == want, "{n} points' convolution, leaves' own roots under {t:?}: the words differ");
        }
    }
}

#[test]
fn test_convolutions64_match_the_cyclic_sum() {
    for gates in [&SERIAL, &SPLIT] {
        each_prime64!(convolutions64_match, (gates, 0x64c));
    }
    assert!(pool_grain(1 << 18, &SPLIT) != usize::MAX, "2^18 points no longer cut a load");
    let mut rng = StdRng::seed_from_u64(0x651);
    // With every gate open the first pass loads tile by tile: every kind of first pass, operands
    // filling it or ending in either half.
    let filled = [1usize << 18, 1 << 19, 3 << 17, 5 << 16, 7 << 16, 9 << 15];
    for n in filled {
        assert!(fills64(n, &SPLIT) && !fills64(n, &SERIAL) && !fills64(n / 8, &SPLIT), "{n} points no longer fill as they go");
    }
    const TRIP9: Tuning = SPLIT.with_trip9(Some(9));
    let sizes = [(1usize << 14, &SERIAL), (15 << 12, &SERIAL), (15 << 13, &SPLIT), (7 << 13, &SERIAL)]
        .into_iter()
        .chain(filled.map(|n| (n, &SPLIT)))
        .chain([(9 << 15, &TRIP9), (27 << 14, &TRIP9)]);
    for (round, (n, gates)) in sizes.enumerate() {
        let (la, lb) = [(n, n), (n / 2 + 5, n / 2), (n / 3, n), (n - 7, 3 * n / 4)][round % 4];
        let a: Vec<u64> = (0..la).map(|_| rng.gen()).collect();
        let mut b = vec![0u64; lb];
        for at in [0, lb / 3, lb / 2 + 1, lb - 1] {
            b[at] = rng.gen();
        }
        // Dirty buffers: the load must overwrite them.
        let (mut res, mut second): (Vec<u64>, Vec<u64>) = ((0..n).map(|_| rng.gen()).collect(), (0..n).map(|_| rng.gen()).collect());
        ntt_convolution64::<Q2>(&a, &b, &mut res, &dyn_ntt_table64::<Q2>(n), &mut second, gates);
        assert!(read64::<Q2>(&res) == cyclic(&a, &b, n, Q2::P), "dense product at {n} points, {gates:?}");
    }
}

// The CRT against its number, residues anywhere in a word.
#[test]
fn test_crt64_returns_the_coefficient() {
    let mut rng = StdRng::seed_from_u64(0x64d);
    let p = NTT_PRIMES64;
    for round in 0..20_000 {
        let n = [1usize, 15, 9 << 7, 1 << 20, 5 << 18, 3 << 12, 7 << 10, 21 << 9, 25 << 10, 27 << 9, 45 << 7, 135 << 8][round % 12];
        let deg = (round / 13 % 3) as u32;
        let crt = CRT64.scaled_by(n, deg);
        let x: Vec<u64> = p.iter().map(|&p| word(&mut rng, p)).collect();
        let want = (0..3).rev().fold([0u64; 3], |c, j| mul_add_192(c, p[j], x[j]));
        let r: Vec<u64> = (0..3)
            .map(|j| {
                let rem = want.iter().rev().fold(0u128, |r, &l| ((r << 64) | l as u128) % p[j] as u128) as u64;
                let r_inv = mod_pow64(((1u128 << 64) % p[j] as u128) as u64, p[j] - 2, p[j]);
                let carried = mod_mul64(mod_mul64(rem, n as u64 % p[j], p[j]), mod_pow64(r_inv, deg as u64, p[j]), p[j]);
                carried + p[j] * rng.gen_range(0..(u64::MAX - carried) / p[j] + 1)
            })
            .collect();
        assert_eq!(crt.limbs([r[0], r[1], r[2]]), want, "digits {x:?} at {n} points, degree {deg}");
    }
    let crt = CRT64.scaled(3 << 12);
    for len in [0usize, 1, 7, 8, 37, 64, 259] {
        let res: Vec<Vec<u64>> = (0..3).map(|_| (0..len).map(|_| word(&mut rng, u64::MAX)).collect()).collect();
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        crt.crt([&res[0], &res[1], &res[2]], &mut lo, &mut mid, &mut hi);
        for t in 0..len {
            assert_eq!([lo[t], mid[t], hi[t]], crt.limbs([res[0][t], res[1][t], res[2][t]]), "coefficient {t} of {len}");
        }
    }
}

fn residues64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, n: usize, gates: &Tuning) -> Vec<u64> {
    let tw = dyn_ntt_table64::<Q>(n);
    let mut res = vec![0u64; n];
    match b {
        Some(b) => ntt_convolution64::<Q>(a, b, &mut res, &tw, &mut vec![0u64; n], gates),
        None => ntt_sqr_convolution64::<Q>(a, &mut res, &tw, gates),
    }
    res
}

fn ntt_product64(a: &[u64], b: Option<&[u64]>, gates: &Tuning) -> Vec<u64> {
    let other = b.unwrap_or(a);
    let len = a.len() + other.len() - 1;
    let n = ntt_size64(len, a.len().min(other.len())).unwrap();
    let res = [residues64::<Q1>(a, b, n, gates), residues64::<Q2>(a, b, n, gates), residues64::<Q3>(a, b, n, gates)];
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT64.scaled(n).crt([&res[0], &res[1], &res[2]], &mut lo, &mut mid, &mut hi);
    carried(&lo, &mid, &hi)
}

// 60-bit products against schoolbook and the tier below.
#[test]
fn test_products64_match_schoolbook_and_the_tier_below() {
    let mut rng = StdRng::seed_from_u64(0x64e);
    let limbs = |rng: &mut StdRng, len: usize, ones: bool| -> Vec<u64> {
        (0..len).map(|_| if ones || rng.gen_range(0..6) == 0 { u64::MAX } else { rng.gen() }).collect()
    };
    for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
        let (a, b) = (limbs(&mut rng, la, round % 4 == 3), limbs(&mut rng, lb, round % 4 == 3));
        let gates = if round % 2 == 0 { &SERIAL } else { &SPLIT };
        let got = ntt_product64(&a, Some(&b), gates);
        assert_eq!(got, schoolbook(&a, &b), "{la} by {lb} limbs");
        assert_eq!(got, ntt_product32(&a, Some(&b), gates), "{la} by {lb} limbs, against the tier below");
        assert_eq!(ntt_product64(&a, None, gates), schoolbook(&a, &a), "{la} limbs squared");
    }
    let lens = [4096usize, 6144, 5120, 4608, 3840, 16384, 8192, 8192, 3584, 14336, 4320, 5376, 5760, 6400, 6912];
    for (round, len) in lens.into_iter().enumerate() {
        let la = len / 2 + round;
        let (a, b) = (limbs(&mut rng, la, round == 3), limbs(&mut rng, len + 1 - la, round == 3));
        assert_eq!(ntt_size64(a.len() + b.len() - 1, b.len()), Ok(len));
        let gates = if round % 2 == 0 { &SERIAL } else { &SPLIT };
        assert!(ntt_product64(&a, Some(&b), gates) == ntt_product32(&a, Some(&b), gates), "{} by {} limbs", a.len(), b.len());
    }
}

#[test]
fn test_ntt_size64() {
    for n in (1usize..200).chain([255, 256, 257, 1000, 4097, 15000, 70_000, 1 << 20, (1 << 20) + 1]) {
        let size = ntt_size64(n, n.div_ceil(2)).unwrap();
        assert!(size >= n && all_sizes64().contains(&size), "{n} coefficients get {size} points");
        assert!(all_sizes64().into_iter().all(|other| other < n || other >= size));
    }
    assert_eq!(ntt_size64(1, 1), Ok(1));
    assert_eq!(ntt_size64(usize::MAX, 1), Err(NttTooLarge { coefficients: usize::MAX, terms: 1 }));
    #[cfg(target_pointer_width = "64")]
    assert!(ntt_size64(64, NTT_MAX_TERMS64 as usize).is_ok() && ntt_size64(64, NTT_MAX_TERMS64 as usize + 1).is_err());
}

#[test]
fn test_ntt_product_matches_schoolbook_on_either_tier() {
    use super::convolution::{plan, Plan};
    let mut rng = StdRng::seed_from_u64(0x9c0e);
    let shapes = [(1, 1), (2, 1), (3, 4), (8, 8), (13, 12), (40, 9), (65, 64), (150, 91), (300, 1), (333, 300), (513, 512)];
    for (round, &(la, lb)) in shapes.iter().enumerate() {
        let ones = round % 4 == 3;
        let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { rng.gen() }).collect();
        let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { rng.gen() }).collect();
        let gates = if round % 2 == 0 { &SERIAL } else { &SPLIT };
        for other in [Some(&b[..]), None] {
            let len = la + other.map_or(la, |b| b.len()) - 1;
            let want = schoolbook(&a, other.unwrap_or(&a));
            let wide = Plan::Wide(ntt_size64(len, la).unwrap());
            for on in [None, Some(&wide)] {
                assert_eq!(product_limbs(&a, other, on, gates), want, "{la} by {} limbs, 60-bit tier {}", len + 1 - la, on.is_some());
            }
        }
    }
    // CRT cut into stretches against each tier's whole CRT.
    let (a, b): (Vec<u64>, Vec<u64>) = ((0..9000).map(|_| rng.gen()).collect(), (0..8000).map(|_| rng.gen()).collect());
    let len = a.len() + b.len() - 1;
    assert!(SPLIT.cut_crt.grain(len, true) != usize::MAX, "{len} coefficients no longer cut a CRT");
    let want = ntt_product32(&a, Some(&b), &SERIAL);
    assert!(want == ntt_product64(&a, Some(&b), &SERIAL));
    let wide = Plan::Wide(ntt_size64(len, b.len()).unwrap());
    for on in [None, Some(&wide)] {
        assert!(product_limbs(&a, Some(&b), on, &SPLIT) == want, "a product of {len} coefficients on the pool, 60-bit tier {}", on.is_some());
    }

    // The pool to its reach (9 2^21 coefficients), the 60-bit tier past it, then the error.
    let reach = 9usize << 20;
    assert!(matches!(plan(reach, reach + 1, &SERIAL), Ok(Plan::Pool(..))));
    assert!(matches!(plan(reach + 1, reach + 1, &SERIAL), Ok(Plan::Wide(n)) if n == 5 << 22));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &SERIAL), Ok(4 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL), Ok(6 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL.with_turn64(Some(5 << 22))), Ok(4 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL.with_turn64(Some((5 << 22) + 1))), Ok(6 * (5 << 22)));
    let s6 = ntt_sizes32(6, 3).unwrap();
    let max6 = s6.sizes().iter().copied().max().unwrap();
    assert_eq!(ntt_product_scratch_len(3, 4, &SERIAL), Ok((s6.points() + max6).div_ceil(2)));
    assert_eq!(ntt_product_scratch_len(3, 4, &ON_POOL), Ok(s6.points()));
    #[cfg(target_pointer_width = "64")]
    assert_eq!(ntt_product_scratch_len(1 << 60, 1 << 60, &SERIAL), Err(NttTooLarge { coefficients: (1 << 61) - 1, terms: 1 << 60 }));
}

// Pooled 30-bit and every 60-bit product's scratch holds a 60-bit product out of core on the
// device (`>= 4 * n`), while serial 30-bit (`OPT-03` Part 1, Decision Gate #4 Option 4A) shares
// one second buffer and may drop below `4 * n` (where `gpu::product64` skips `Mode64::Out` and
// falls back cleanly to CPU when VRAM overflows).
#[test]
fn test_every_products_scratch_holds_the_device_out_of_core() {
    let lengths = (1..=4096).chain(all_sizes64().into_iter().filter(|&s| s <= 1 << 24).flat_map(|s| [s, s + 1]));
    let mut shorter_serial = 0usize;
    for len in lengths {
        let (la, lb) = (len.div_ceil(2), len / 2 + 1);
        let n = ntt_size64(len, lb).unwrap();
        for t in [ON_POOL, SERIAL.with_wide(Some(0))] {
            let have = ntt_product_scratch_len(la, lb, &t).unwrap();
            assert!(have >= 4 * n, "a product of {len} coefficients asks {have} words, out of core on the device takes {}", 4 * n);
        }
        let serial = ntt_product_scratch_len(la, lb, &SERIAL).unwrap();
        assert!(serial <= ntt_product_scratch_len(la, lb, &ON_POOL).unwrap());
        shorter_serial += (serial < 4 * n) as usize;
    }
    assert!(shorter_serial > 0, "expected serial 30-bit scratch to shrink below 4*n at some lengths");
}

// A product's limbs through the crate's call, in exactly the scratch asked for, outputs and scratch
// dirty.
fn product_limbs(a: &[u64], b: Option<&[u64]>, on: Option<&Plan>, t: &Tuning) -> Vec<u64> {
    let lb = b.unwrap_or(a).len();
    let len = a.len() + lb - 1;
    let need = match (on, b.is_none()) {
        (Some(plan), true) => plan.sqr_scratch_len(),
        (Some(plan), false) => plan.scratch_len(t),
        (None, true) => plan(a.len(), lb, t).unwrap().sqr_scratch_len(),
        (None, false) => ntt_product_scratch_len(a.len(), lb, t).unwrap(),
    };
    let mut scratch = vec![0x5ca7_c4ed_5ca7_c4edu64; need];
    let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
    match on {
        Some(plan) => product_on(plan, a, b, Out::Split([&mut lo, &mut mid, &mut hi]), &mut scratch, t),
        None => ntt_product(a, b, &mut lo, &mut mid, &mut hi, &mut scratch, t).unwrap(),
    }
    carried(&lo, &mid, &hi)
}

// A product's limbs on a plan with its tables lent, in exactly the tables, limbs and scratch asked
// for, all dirty: the limbs, then the top one it returned.
fn lent_product_limbs(a: &[u64], b: Option<&[u64]>, t: &Tuning) -> Vec<u64> {
    let lb = b.unwrap_or(a).len();
    let mut tables = vec![DIRTY; Product::table_len(a.len(), lb, t).unwrap()];
    let product = Product::new_in(a.len(), lb, &mut tables, t).unwrap();
    let need = if b.is_none() { product.sqr_scratch_len() } else { product.scratch_len() };
    let (mut limbs, mut scratch) = (vec![7u64; product.out_len()], vec![DIRTY; need]);
    let top = match b {
        Some(b) => product.mul(a, b, &mut limbs, &mut scratch),
        None => product.sqr(a, &mut limbs, &mut scratch),
    };
    limbs.push(top);
    limbs
}

// How often this thread has taken tables from the process's caches.
fn fetches() -> usize {
    CACHE_FETCHES.with(|fetches| fetches.get())
}

// A plan on lent tables takes nothing from the process's caches, at every level and on both tiers, and
// makes what it should; a plan on the caches does fetch. Under `SERIAL` every call runs on this thread,
// whose fetches are the ones counted.
#[test]
fn test_plans_on_lent_tables_leave_the_caches_alone() {
    let mut rng = StdRng::seed_from_u64(0x1e47);
    let wide = SERIAL.with_wide(Some(0));
    // The 60-bit tier's tables are whole whatever `leaf_roots64`, and the words the same.
    let lean = wide.with_leaf_roots64(Some(0));
    // Among them a size of every odd part of the 60-bit tier (a + b - 1 points).
    let shapes = [(1usize, 1usize), (3, 2), (40, 9), (64, 64), (7 << 4, 1), (100, 29), (21 << 3, 1), (300, 205), (25 << 3, 1), (27 << 3, 1), (45 << 3, 1), (135 << 2, 1), (700, 300)];
    for (la, lb) in shapes {
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| edge_limb(&mut rng)).collect(), (0..lb).map(|_| edge_limb(&mut rng)).collect());
        // The schoolbook's limbs and a carry out, which is none.
        let (want, want_sq) = (schoolbook(&a, &b), schoolbook(&a, &a));
        assert!(matches!(plan(la, lb, &SERIAL), Ok(Plan::Pool(..))) && matches!(plan(la, lb, &lean), Ok(Plan::Wide(..))));
        for t in [SERIAL, wide, lean] {
            let before = fetches();
            assert!(lent_product_limbs(&a, Some(&b), &t) == want[..la + lb], "{la} by {lb} limbs on lent tables, {t:?}");
            assert!(lent_product_limbs(&a, None, &t) == want_sq[..2 * la], "{la} limbs squared on lent tables, {t:?}");
            assert!(fetches() == before, "a product on lent tables took the caches', {t:?}");
            assert!(product_limbs(&a, Some(&b), None, &t) == want && fetches() > before, "a product on the caches' tables, {t:?}");
        }

        let shape = Shape::Linear { a: la, b: lb };
        let sums = coefficient_sums(&a, &b, None);
        for pool in [true, false] {
            let mut tables = vec![DIRTY; if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap()];
            let before = fetches();
            let lent = if pool { Convolution::cpu32_in(shape, &mut tables, &lean) } else { Convolution::cpu64_in(shape, &mut tables, &lean) }.unwrap();
            assert!(convolved(&lent, &a, Some(&b)) == sums && fetches() == before, "{la} by {lb} points on lent tables, {lent:?}");
        }

        // Spectra: a forward transform each, a plain and a shifted term, a product of spectra and the
        // way back.
        let len = la + lb;
        let bound = Bound::Signed(170);
        let x = [a.clone(), b.clone()];
        let outputs = [
            vec![BatchTerm { a: 0, b: 1, shift: 0, minus: false }, BatchTerm { a: 1, b: 1, shift: 64 * (len - (2 * lb - 1)) as u64 + 9, minus: true }],
            vec![BatchTerm { a: 1, b: 0, shift: 37, minus: true }],
        ];
        for pool in [true, false] {
            let cached = if pool { SpectrumPlan::cpu32(len, bound, &lean) } else { SpectrumPlan::cpu64(len, bound, &lean) }.unwrap();
            let before = fetches();
            let want = run_batch(&cached, &x, &outputs, len);
            assert!(fetches() > before, "spectra on the caches' tables");
            let mut tables = vec![DIRTY; if pool { SpectrumPlan::table_len32(len, bound) } else { SpectrumPlan::table_len64(len, bound) }.unwrap()];
            let before = fetches();
            let lent = if pool { SpectrumPlan::cpu32_in(len, bound, &mut tables, &lean) } else { SpectrumPlan::cpu64_in(len, bound, &mut tables, &lean) }.unwrap();
            assert!(run_batch(&lent, &x, &outputs, len) == want && fetches() == before, "spectra of {len} coefficients on lent tables, {lent:?}");
        }
    }

    // An empty product takes no tables.
    assert_eq!(Product::table_len(0, 9, &SERIAL).unwrap(), 0);
    assert_eq!(lent_product_limbs(&[], Some(&[1; 9]), &SERIAL), [0]);
    assert_eq!(Convolution::table_len64(Shape::Linear { a: 9, b: 0 }).unwrap(), 0);

    // Tables a word short are refused when the plan is made; longer ones are taken. Seen where a panic
    // unwinds: on WebAssembly it ends the process (the harness leaves `should_panic` tests out there too).
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };
    let (la, lb) = (40usize, 9usize);
    let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
    let (shape, bound) = (Shape::Linear { a: la, b: lb }, Bound::Signed(170));
    for t in [SERIAL, wide] {
        let need = Product::table_len(la, lb, &t).unwrap();
        let mut tables = vec![DIRTY; need + 1];
        refused("a product's tables a word short", &mut || drop(Product::new_in(la, lb, &mut tables[..need - 1], &t)));
        let product = Product::new_in(la, lb, &mut tables, &t).unwrap();
        let mut limbs = vec![7u64; la + lb];
        product.mul(&a, &b, &mut limbs, &mut vec![DIRTY; product.scratch_len() + 1]);
        assert!(limbs == schoolbook(&a, &b)[..la + lb], "a product on tables a word long, {t:?}");
    }
    fn convolution_in(pool: bool, shape: Shape, tables: &mut [u64]) -> Result<Convolution<'_>, NttError> {
        if pool { Convolution::cpu32_in(shape, tables, &SERIAL) } else { Convolution::cpu64_in(shape, tables, &SERIAL) }
    }
    fn spectra_in(pool: bool, len: usize, bound: Bound, tables: &mut [u64]) -> Result<SpectrumPlan<'_>, NttError> {
        if pool { SpectrumPlan::cpu32_in(len, bound, tables, &SERIAL) } else { SpectrumPlan::cpu64_in(len, bound, tables, &SERIAL) }
    }
    for pool in [true, false] {
        let need = if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap();
        let mut tables = vec![DIRTY; need + 1];
        refused("a convolution's tables a word short", &mut || drop(convolution_in(pool, shape, &mut tables[..need - 1])));
        assert!(convolved(&convolution_in(pool, shape, &mut tables).unwrap(), &a, Some(&b)) == coefficient_sums(&a, &b, None), "a convolution on tables a word long");
        let need = if pool { SpectrumPlan::table_len32(la, bound) } else { SpectrumPlan::table_len64(la, bound) }.unwrap();
        let mut tables = vec![DIRTY; need + 1];
        refused("a spectrum plan's tables a word short", &mut || drop(spectra_in(pool, la, bound, &mut tables[..need - 1])));
        assert!(spectra_in(pool, la, bound, &mut tables).is_ok());
    }
}

// A plan's lent tables are the same words built a prime after another and side by side on the pool,
// each prime's and each block's in its own place, and through a plan the build goes where its work
// puts it.
#[test]
fn test_lent_tables_are_built_across_the_pool() {
    // Blocks cut apart from 64 roots: every composite size here has its blocks' tables side by side.
    const BLOCKS: Tuning = SPLIT.with_cut_light(Cut { least: 64, count: 2 });
    const { assert!(SPLIT.on_pool() && BLOCKS.on_pool() && !SERIAL.on_pool() && !ON_POOL.on_pool()) };
    // The pool's primes: plans of five and of six, at sizes of every odd part.
    let (mut fives, mut sixes) = (0, 0);
    for n in [1usize, 2, 7, 64, 100, 3 << 6, 5 << 6, 9 << 6, 15 << 6, 27 << 6, 3000, 1 << 13, 15 << 10, 27 << 9] {
        for bound in [Bound::Terms(n as u64), Bound::Signed(177)] {
            let sizes = sizes32_holding(n, bound).unwrap();
            (fives, sixes) = (fives + (sizes.cnt == 5) as usize, sixes + (sizes.cnt == 6) as usize);
            let (mut turn, mut split) = (vec![DIRTY; sizes.points()], vec![!DIRTY; sizes.points()]);
            let _ = (lend32(&sizes, &mut turn, &SERIAL), lend32(&sizes, &mut split, &SPLIT));
            assert!(turn == split, "the tables of {n} coefficients under {bound:?}, {sizes:?}");
        }
    }
    assert!(fives > 0 && sixes > 0, "{fives} plans of five primes, {sixes} of six");
    // The 60-bit primes: every size to 2^13 points, the composite ones with their blocks cut apart.
    let mut cut = 0;
    for n in sizes64(1 << 13) {
        let (mut turn, mut split, mut blocks) = (vec![DIRTY; 6 * n], vec![!DIRTY; 6 * n], vec![7; 6 * n]);
        let _ = (lend64(n, &mut turn, &SERIAL), lend64(n, &mut split, &SPLIT), lend64(n, &mut blocks, &BLOCKS));
        assert!(turn == split && turn == blocks, "the 60-bit tables of {n} points");
        cut += (!n.is_power_of_two() && BLOCKS.cut_light.grain(n, true) < n) as usize;
    }
    assert!(cut > 50, "{cut} sizes with their blocks cut apart");

    // Each join is reached. From one of the pool's threads, where the first of each kind is this
    // thread's own; while it waits in one it may run another test's, so a count that must move is
    // only held to have moved, and one that must not is read where nothing waits.
    let joins = || TABLE_JOINS.with(|joins| joins.get());
    rayon::scope(|_| {
        let sizes = sizes32_holding(3000, Bound::Terms(3000)).unwrap();
        let (one_block, three) = (1usize << 11, 3usize << 10);
        let mut tables = vec![DIRTY; sizes.points().max(6 * three)];
        let at = joins();
        let _ = lend32(&sizes, &mut tables, &SERIAL);
        let _ = lend64(three, &mut tables, &SERIAL);
        // Under `SPLIT` these are under a light pass's grain: the primes side by side and no more.
        assert!(SPLIT.cut_light.grain(three, true) == usize::MAX && BLOCKS.cut_light.grain(one_block, true) == 64);
        assert!(joins() == at, "tables built in turn joined: {:?} from {at:?}", joins());
        let _ = lend32(&sizes, &mut tables, &SPLIT);
        assert!(joins()[0] > at[0], "a pool's primes were not built side by side");
        let at = joins();
        let _ = lend64(three, &mut tables, &SPLIT);
        assert!(joins()[0] > at[0], "the 60-bit primes were not built side by side");
        let at = joins();
        let _ = lend64(one_block, &mut tables, &BLOCKS);
        assert!(joins()[2] > at[2], "a block's table was not built in two");
        let at = joins();
        let _ = lend64(three, &mut tables, &BLOCKS);
        assert!(joins()[1] > at[1] && joins()[2] > at[2], "a prime's blocks were not built side by side");
    });

    // Through a plan: a root counts for a part of a transform's point against the tier's floor.
    let (la, lb) = (700usize, 300usize);
    let shape = Shape::Linear { a: la, b: lb };
    let (pool, wide) = (plan(la, lb, &SERIAL).unwrap(), plan(la, lb, &SERIAL.with_wide(Some(0))).unwrap());
    let (Plan::Pool(sizes), Plan::Wide(n)) = (pool, wide) else { panic!("a plan of each tier") };
    let t = SERIAL.with_pool_from(Some(100)).with_pool_from64(Some(50));
    assert_eq!((pool.table_work(&t), wide.table_work(&t)), ((sizes.points() / 5, Some(100)), (3 * n / 4, Some(50))));
    assert!(pool.table_work(&SERIAL).1.is_none() && wide.table_work(&SERIAL).1.is_none(), "a table built on the pool with no floor");
    for (pool, floor) in [(true, sizes.points() / 5), (false, 3 * n / 4)] {
        let words = if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap();
        let built = |t: &Tuning| {
            let mut tables = vec![DIRTY; words];
            let _ = if pool { Convolution::cpu32_in(shape, &mut tables, t) } else { Convolution::cpu64_in(shape, &mut tables, t) }.unwrap();
            tables
        };
        let want = built(&SERIAL);
        // Just under its floor, on it, and from one of the pool's own threads.
        let (under, on) = (ON_POOL.with_pool_from(Some(floor + 1)).with_pool_from64(Some(floor + 1)), ON_POOL.with_pool_from(Some(floor)).with_pool_from64(Some(floor)));
        for t in [ON_POOL, under, on] {
            assert!(built(&t) == want && rayon::scope(|_| built(&t)) == want, "tables built under a floor of {:?}, pool {pool}", t.pool_from());
        }
        // And the build is the pool's from its floor, not under it.
        rayon::scope(|_| {
            let at = joins();
            assert!(built(&under) == want && built(&SERIAL) == want && joins() == at, "a build under its floor joined, pool {pool}");
            assert!(
                built(&on) == want && (rayon::current_num_threads() <= 1 || joins()[0] > at[0]),
                "a build on its floor stayed in turn, pool {pool}"
            );
        });
    }
}

// Every plan's tables, scratch and spectra are within the lines its constants give: at each size, either
// side of it, and at none, under every kind of bound and on and off the pool. The pool's extra is the
// least its slope takes, and the 60-bit tier's lines end where they say. A public slope counts a limb
// of each of two operands (`SLOPE * L / 2 + EXTRA` words, the slope even), where the lines the build
// proves count a point of L.
#[test]
fn test_plans_are_within_their_linear_bounds() {
    assert_eq!(least_extra32(POINTS32.0), POINTS32.1, "this target's `POINTS32.1` is not the least its slope takes");
    assert!(least_extra32(POINTS32.0 - 1) > 1 << 16, "this target's plans are under a lower slope than `POINTS32.0`");
    assert_eq!(least_turn_extra32(TURN_POINTS32.0), TURN_POINTS32.1, "this target's `TURN_POINTS32.1` is not the least its slope takes");
    assert!(least_turn_extra32(TURN_POINTS32.0 - 1) > 1 << 16, "this target's serial 30-bit plans are under a lower slope than `TURN_POINTS32.0`");
    let a_point = |words: usize, (slope, extra): (usize, usize), l: usize| words as u64 <= slope as u64 * l as u64 + extra as u64;
    let within = |words: usize, (slope, extra): (usize, usize), l: usize| words as u64 <= slope as u64 / 2 * l as u64 + extra as u64;
    let bounds = [Bound::Terms(1), Bound::Terms(1 << 17), Bound::Terms(1 << 40), Bound::Bits(145), Bound::Signed(150), Bound::Signed(170), Bound::Signed(177)];
    let lengths: Vec<usize> = [0, 1].into_iter().chain(all_sizes().into_iter().chain(all_sizes64()).flat_map(|s| [s - 1, s, s + 1])).collect();
    let (table32, scratch32) = ((Convolution::TABLE_SLOPE32, Convolution::TABLE_EXTRA32), (Convolution::SCRATCH_SLOPE32, Convolution::SCRATCH_EXTRA32));
    let turn32 = (Convolution::SCRATCH_TURN_SLOPE32, Convolution::SCRATCH_TURN_EXTRA32);
    let (table64, scratch64) = ((Convolution::TABLE_SLOPE64, Convolution::TABLE_EXTRA64), (Convolution::SCRATCH_SLOPE64, Convolution::SCRATCH_EXTRA64));
    let turn64 = (Convolution::SCRATCH_TURN_SLOPE64, Convolution::SCRATCH_TURN_EXTRA64);
    let (spectrum32, spectrum64) = ((SpectrumPlan::SPECTRUM_SLOPE32, SpectrumPlan::SPECTRUM_EXTRA32), (SpectrumPlan::SPECTRUM_SLOPE64, SpectrumPlan::SPECTRUM_EXTRA64));
    let doubled = (2 * POINTS32.0, POINTS32.1);
    assert_eq!((table32, scratch32, (SpectrumPlan::TABLE_SLOPE32, SpectrumPlan::TABLE_EXTRA32)), (doubled, doubled, doubled));
    assert_eq!(turn32, (2 * TURN_POINTS32.0, TURN_POINTS32.1));
    assert_eq!(spectrum32, (2 * POINTS32.0.div_ceil(2), POINTS32.1.div_ceil(2)));
    assert_eq!((table64, scratch64, (SpectrumPlan::TABLE_SLOPE64, SpectrumPlan::TABLE_EXTRA64), turn64, spectrum64), ((14, 6), (14, 6), (14, 6), (10, 4), (8, 3)));
    let (product_tables, product_scratch) = ((Product::TABLE_SLOPE, Product::TABLE_EXTRA), (Product::SCRATCH_SLOPE, Product::SCRATCH_EXTRA));
    let product_turn = (Product::SCRATCH_TURN_SLOPE, Product::SCRATCH_TURN_EXTRA);
    assert!(product_tables.0 >= table32.0.max(table64.0) && product_tables.1 >= table32.1.max(table64.1) && product_scratch == product_tables);
    assert_eq!(product_turn, (turn32.0.max(turn64.0), turn32.1.max(turn64.1)));
    let slopes = [table32.0, scratch32.0, turn32.0, table64.0, scratch64.0, turn64.0, spectrum32.0, spectrum64.0, product_tables.0, product_turn.0];
    assert!(slopes.iter().all(|slope| slope % 2 == 0), "a slope is a whole number of words a limb of L: {slopes:?}");
    // What is reached: plans of five and of six primes, pooled scratch past the turn line on both
    // tiers, and plans on the lines.
    let (mut fives, mut sixes, mut apart32, mut apart64, mut on_the_line, mut on_turn_line) = (0, 0, 0, 0, 0, 0);
    let in_turn = ON_POOL.with_turn64(Some(0));
    for &n in &lengths {
        for bound in bounds {
            if let Some(sizes) = sizes32_holding(n, bound) {
                assert!(a_point(sizes.points(), POINTS32, n), "{n} coefficients under {bound:?} on {sizes:?}");
                let max_n = sizes.sizes().iter().copied().max().unwrap_or(0);
                let turn_words = (sizes.points() + max_n).div_ceil(2);
                assert!(a_point(turn_words, TURN_POINTS32, n), "{n} coefficients serial scratch under {bound:?} on {sizes:?}");
                (fives, sixes) = (fives + (sizes.cnt == 5) as usize, sixes + (sizes.cnt == 6) as usize);
                on_the_line += (sizes.points() == POINTS32.0 * n + POINTS32.1) as usize;
                on_turn_line += (turn_words == TURN_POINTS32.0 * n + TURN_POINTS32.1) as usize;
                let plan = SpectrumPlan::cpu32(n, bound, &ON_POOL).unwrap();
                let (tbl, sp) = SpectrumPlan::lens32(n, bound).unwrap();
                assert_eq!((tbl, sp), (SpectrumPlan::table_len32(n, bound).unwrap(), SpectrumPlan::spectrum_len32(n, bound).unwrap()));
                assert!(tbl == sizes.points() && sp == plan.spectrum_len() && within(sp, spectrum32, n), "spectra of {n} coefficients under {bound:?}");
                assert!(tbl <= SpectrumPlan::max_table_len32(n) && sp <= SpectrumPlan::max_spectrum_len32(n), "max_*_len32 at {n}");
            }
            if let Ok(plan) = SpectrumPlan::cpu64(n, bound, &ON_POOL) {
                let (tables, sp) = SpectrumPlan::lens64(n, bound).unwrap();
                assert_eq!((tables, sp), (SpectrumPlan::table_len64(n, bound).unwrap(), SpectrumPlan::spectrum_len64(n, bound).unwrap()));
                assert!(sp == plan.spectrum_len() && tables == 2 * sp && within(tables, table64, n) && within(sp, spectrum64, n), "60-bit spectra of {n} coefficients");
                assert!(tables <= SpectrumPlan::max_table_len64(n) && sp <= SpectrumPlan::max_spectrum_len64(n), "max_*_len64 at {n}");
            }
        }
        // Convolutions and products of n coefficients: L = a + b = n + 1, or n points mod z^n - 1.
        let shapes = [Shape::Linear { a: 1, b: n }, Shape::Linear { a: n / 2 + 1, b: n - n / 2 }, Shape::Cyclic { n }];
        for shape in shapes.into_iter().filter(|_| n > 0) {
            let l = match shape {
                Shape::Linear { a, b } => a + b,
                Shape::Cyclic { n } => n,
            };
            for t in [SERIAL, ON_POOL, in_turn] {
                if let Ok(conv) = Convolution::cpu32(shape, &t) {
                    assert!(within(Convolution::table_len32(shape).unwrap(), table32, l) && within(conv.scratch_len(), scratch32, l), "{shape:?} on the pool's primes");
                    assert!(conv.sqr_scratch_len() <= conv.scratch_len() && within(conv.sqr_scratch_len(), spectrum32, l), "{shape:?} 30-bit sqr scratch");
                    let turned = t == SERIAL;
                    assert!(!turned || within(conv.scratch_len(), turn32, l), "{shape:?} 30-bit with its primes in turn, {t:?}");
                    apart32 += (!turned && !within(conv.scratch_len(), turn32, l)) as usize;
                }
                if let Ok(conv) = Convolution::cpu64(shape, &t) {
                    assert!(within(Convolution::table_len64(shape).unwrap(), table64, l) && within(conv.scratch_len(), scratch64, l), "{shape:?} on the 60-bit primes");
                    assert!(conv.sqr_scratch_len() <= conv.scratch_len() && within(conv.sqr_scratch_len(), spectrum64, l), "{shape:?} 60-bit sqr scratch");
                    let turned = t == SERIAL || t == in_turn;
                    assert!(!turned || within(conv.scratch_len(), turn64, l), "{shape:?} with its primes in turn, {t:?}");
                    apart64 += (!turned && !within(conv.scratch_len(), turn64, l)) as usize;
                }
                if let Shape::Linear { a, b } = shape {
                    for t in [t, t.with_wide(Some(0))] {
                        if let Ok(product) = Product::new(a, b, &t) {
                            let (tables, scratch) = Product::lens(a, b, &t).unwrap();
                            assert_eq!((tables, scratch), (Product::table_len(a, b, &t).unwrap(), Product::scratch_len_for(a, b, &t).unwrap()));
                            assert_eq!(scratch, product.scratch_len());
                            assert!(product.sqr_scratch_len() <= product.scratch_len());
                            assert!(within(tables, product_tables, l) && within(scratch, product_scratch, l), "a product of {a} by {b} limbs, {t:?}");
                            if t.pool_from().is_none() && t.pool_from64().is_none() {
                                assert!(within(scratch, product_turn, l), "a serial product of {a} by {b} limbs, {t:?}");
                            }
                            let sqr_line = (spectrum32.0.max(spectrum64.0), spectrum32.1.max(spectrum64.1));
                            assert!(within(product.sqr_scratch_len(), sqr_line, l), "a product sqr of {a} by {b} limbs, {t:?}");
                        }
                    }
                }
            }
        }
    }
    assert!(
        fives > 1000 && sixes > 1000 && apart32 > 100 && apart64 > 100 && on_the_line > 0 && on_turn_line > 0,
        "{fives} plans of five primes, {sixes} of six, {apart32}/{apart64} apart, {on_the_line}/{on_turn_line} on the line"
    );
    // Unbalanced chunked products (both 30-bit and 60-bit, serial and pooled, tight and default
    // `chunk_max`) also stay strictly within `TABLE_SLOPE` and `SCRATCH_SLOPE` — and within
    // `SCRATCH_TURN_SLOPE` whenever serial (Hazard #4C).
    let mut chunked_seen = 0usize;
    let mut chunked_serial_seen = 0usize;
    let chunk_tunings = [
        SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1),
        SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2),
        ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1),
        SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_wide(Some(0)),
        SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_wide(Some(0)),
        ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_wide(Some(0)),
        ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(64).with_chunk_max64(64),
    ];
    let sqr_line = (spectrum32.0.max(spectrum64.0), spectrum32.1.max(spectrum64.1));
    for s in [1usize, 7, 17, 33, 64, 65, 129, 256, 257, 513, 1024, 1025, 4096, 4097, 16384] {
        for ratio in [2usize, 3, 5, 8, 16, 64] {
            let l = s * ratio;
            let total = l + s;
            for t in &chunk_tunings {
                if let Ok(product) = Product::new(l, s, t) {
                    let is_serial = t.pool_from().is_none() && t.pool_from64().is_none();
                    if let Some(ProductMode::Chunked { inner, chunk_len, short_cap, .. }) = product.mode() {
                        chunked_seen += 1;
                        chunked_serial_seen += is_serial as usize;
                        if s <= chunk_len {
                            assert!(short_cap <= chunk_len, "expected short_cap <= chunk_len when s <= chunk_len for ({l}, {s})");
                            assert_eq!(product.sqr_scratch_len(), inner.sqr_scratch_len(), "chunked sqr_scratch_len not halved for ({l}, {s})");
                            assert!(within(product.sqr_scratch_len(), sqr_line, total), "chunked sqr_scratch_len past spectrum line for ({l}, {s})");
                        }
                    }
                    let (tables, scratch) = Product::lens(l, s, t).unwrap();
                    assert_eq!((tables, scratch), (Product::table_len(l, s, t).unwrap(), Product::scratch_len_for(l, s, t).unwrap()));
                    assert_eq!(scratch, product.scratch_len());
                    assert!(product.sqr_scratch_len() <= product.scratch_len());
                    assert!(within(tables, product_tables, total) && within(scratch, product_scratch, total), "chunked product {l} by {s}, {t:?}");
                    if is_serial {
                        assert!(within(scratch, product_turn, total), "serial chunked product {l} by {s} exceeded SCRATCH_TURN_SLOPE, {t:?}");
                    }
                }
            }
        }
    }
    // Regression: serial 30-bit tier-preserving `Chunked` plans with `s <= chunk_len` and smooth
    // slack (e.g. `(13_000_000, 6_500_000)`) must cap `short_cap <= chunk_len`, halve
    // `sqr_scratch_len()` to `inner.sqr_scratch_len()`, and stay inside the spectrum line.
    for (l, s) in [(13_000_000usize, 6_500_000usize), (14_000_000, 7_000_000), (15_000_000, 7_500_000)] {
        let t = SERIAL.with_wide(None);
        let prod = Product::new(l, s, &t).unwrap();
        let total = l + s;
        assert!(within(prod.scratch_len(), product_turn, total), "serial ({l}, {s}) exceeded SCRATCH_TURN_SLOPE");
        if let Some(ProductMode::Chunked { inner, chunk_len, short_cap, .. }) = prod.mode() {
            assert!(s <= chunk_len && short_cap <= chunk_len, "({l}, {s}): chunk_len={chunk_len}, short_cap={short_cap}");
            assert_eq!(prod.sqr_scratch_len(), inner.sqr_scratch_len());
            assert!(within(prod.sqr_scratch_len(), sqr_line, total), "({l}, {s}) sqr_scratch_len exceeded spectrum line");
        }
    }
    assert!(
        chunked_seen > 50 && chunked_serial_seen > 20,
        "expected >50 chunked (>20 serial) plans checked against linear bounds, saw {chunked_seen}/{chunked_serial_seen}"
    );
    // The 60-bit tier's lines hold to their reach and not past it.
    #[cfg(target_pointer_width = "64")]
    {
        let reach = POINTS64_REACH as usize;
        assert!(within(SpectrumPlan::table_len64(reach, bounds[0]).unwrap(), table64, reach));
        assert!(!within(SpectrumPlan::table_len64(reach + 1, bounds[0]).unwrap(), table64, reach + 1));
    }
}

// Everything a caller can ask, as residues and limbs: what no tuning may change.
fn works(t: &Tuning, seed: u64) -> Vec<Vec<u64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for n in [2usize, 4, 8, 16, 64, 96, 80, 2048, 3 << 10, 5 << 9, 15 << 8, 4096] {
        let tw = dyn_ntt_table32::<P2>(n);
        let x: Vec<u32> = (0..n).map(|_| rng.gen_range(0..P2::P)).collect();
        let mut y = x.clone();
        ntt32::<P2, NTTForward>(&mut y, &tw, t);
        let mut natural = y.clone();
        ntt_natural_order(&mut natural, t);
        out.push(natural.iter().map(|&v| v as u64).collect());
        ntt_transform_order(&mut natural, t);
        assert!(natural == y, "a spectrum of {n} points there and back, {t:?}");
        ntt32::<P2, NTTBackward>(&mut y, &tw, t);
        assert!(y == x, "backward after forward at {n} points, {t:?}");
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..(n / 2 + 3).min(n)).map(|_| rng.gen()).collect(), (0..(n / 3).max(1)).map(|_| rng.gen()).collect());
        let (mut res, mut second) = (vec![7u32; n], vec![7u32; n]);
        ntt_convolution32::<P2>(&a, &b, &mut res, &tw, &mut second, t);
        out.push(read32::<P2>(&res));
        ntt_sqr_convolution32::<P2>(&a, &mut res, &tw, t);
        out.push(read32::<P2>(&res));
    }
    for n in [2usize, 4, 8, 16, 32, 64, 2048, 4096, 8192, 3 << 10, 5 << 9, 7 << 9, 9 << 8, 15 << 8, 21 << 8, 25 << 8, 27 << 8, 45 << 7, 135 << 5] {
        let tw = dyn_ntt_table64::<Q2>(n);
        let x: Vec<u64> = (0..n).map(|_| word(&mut rng, Q2::P)).collect();
        let mut y = x.clone();
        ntt64::<Q2, NTTForward>(&mut y, &tw, t);
        out.push(y.clone());
        ntt64::<Q2, NTTBackward>(&mut y, &tw, t);
        assert!(y == x, "backward after forward at {n} words, {t:?}");
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..(n / 2 + 3).min(n)).map(|_| rng.gen()).collect(), (0..(n / 3).max(1)).map(|_| rng.gen()).collect());
        let (mut res, mut second) = (vec![7u64; n], vec![7u64; n]);
        ntt_convolution64::<Q2>(&a, &b, &mut res, &tw, &mut second, t);
        out.push(read64::<Q2>(&res));
        ntt_sqr_convolution64::<Q2>(&a, &mut res, &tw, t);
        out.push(read64::<Q2>(&res));
    }
    for (la, lb) in [(1usize, 1usize), (40, 9), (513, 512), (700, 300), (1500, 256)] {
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
        for other in [Some(&b[..]), None] {
            out.push(product_limbs(&a, other, None, t));
        }
        let (tbl_need, scr_need) = Product::lens(la, lb, t).unwrap();
        assert_eq!((tbl_need, scr_need), (Product::table_len(la, lb, t).unwrap(), Product::scratch_len_for(la, lb, t).unwrap()));
        let product = Product::new(la, lb, t).unwrap();
        assert_eq!(product.scratch_len(), scr_need);
        let mut limbs = vec![7u64; product.out_len()];
        let top = product.mul(&a, &b, &mut limbs, &mut vec![0u64; scr_need]);
        limbs.push(top);
        // The same plan on shorter operands, and a square using `sqr_scratch_len`.
        let (sa, sb) = (la - la / 4, lb - lb / 3);
        let mut short = vec![7u64; sa + sb];
        product.mul(&a[..sa], &b[..sb], &mut short, &mut vec![0u64; product.scratch_len()]);
        assert!(short == schoolbook(&a[..sa], &b[..sb])[..sa + sb], "{sa} by {sb} limbs on a plan made for {la} by {lb}, {t:?}");
        out.push(short);
        let s = sa.min(sb);
        let mut sq = vec![7u64; 2 * s];
        product.sqr(&a[..s], &mut sq, &mut vec![0u64; product.sqr_scratch_len()]);
        assert!(sq == schoolbook(&a[..s], &a[..s])[..2 * s], "{s} limbs squared on a plan made for {la} by {lb}, {t:?}");
        out.push(sq);
        // On lent tables, on the tier the tuning picks and on the 60-bit one.
        for t in [*t, t.with_wide(Some(0))] {
            assert!(lent_product_limbs(&a, Some(&b), &t) == limbs, "{la} by {lb} limbs on lent tables, {t:?}");
        }
        out.push(limbs);
    }
    for shape in [Shape::Linear { a: 300, b: 77 }, Shape::Cyclic { n: 3 << 8 }, Shape::Cyclic { n: 1 << 11 }] {
        let (la, lb) = match shape {
            Shape::Linear { a, b } => (a, b),
            Shape::Cyclic { n } => (n, n - n / 3),
        };
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
        for conv in [Convolution::cpu32(shape, t).unwrap(), Convolution::cpu64(shape, t).unwrap()] {
            out.push(convolved(&conv, &a, Some(&b)).concat());
            // The same plan on shorter sequences, and a square using `sqr_scratch_len`.
            out.push(convolved(&conv, &a[..la - la / 4], Some(&b[..lb / 2])).concat());
            let s = la.min(lb);
            let (mut lo, mut mid, mut hi) = (vec![DIRTY; conv.len()], vec![DIRTY; conv.len()], vec![DIRTY; conv.len()]);
            conv.sqr(&b[..s], &mut lo, &mut mid, &mut hi, &mut vec![DIRTY; conv.sqr_scratch_len()]).unwrap();
            out.push(lo);
        }
        let (mut tables32, mut tables64) = (vec![DIRTY; Convolution::table_len32(shape).unwrap()], vec![DIRTY; Convolution::table_len64(shape).unwrap()]);
        for conv in [Convolution::cpu32_in(shape, &mut tables32, t).unwrap(), Convolution::cpu64_in(shape, &mut tables64, t).unwrap()] {
            out.push(convolved(&conv, &a, Some(&b)).concat());
        }
    }
    let len = 3000;
    let bound = Bound::Signed(170);
    let (mut tables32, mut tables64) = (vec![DIRTY; SpectrumPlan::table_len32(len, bound).unwrap()], vec![DIRTY; SpectrumPlan::table_len64(len, bound).unwrap()]);
    let mut plans = vec![
        SpectrumPlan::cpu(len, bound, t).unwrap(),
        SpectrumPlan::cpu32(len, bound, t).unwrap(),
        SpectrumPlan::cpu64(len, bound, t).unwrap(),
    ];
    plans.extend([SpectrumPlan::cpu32_in(len, bound, &mut tables32, t).unwrap(), SpectrumPlan::cpu64_in(len, bound, &mut tables64, t).unwrap()]);
    if cfg!(feature = "wgpu") {
        plans.extend([SpectrumPlan::gpu32(len, bound, t), SpectrumPlan::gpu64(len, bound, t)].into_iter().flatten());
    }
    for plan in plans {
        let x: Vec<Vec<u64>> = (0..3).map(|i| (0..[900, 1000, 1100][i]).map(|_| rng.gen()).collect()).collect();
        let terms = vec![
            BatchTerm { a: 0, b: 1, shift: 64 * 100 + 5, minus: false },
            BatchTerm { a: 2, b: 2, shift: 64 * 7, minus: true },
            BatchTerm { a: 1, b: 0, shift: 31, minus: true },
        ];
        // Also cover unshifted-only batches (`on_plain`) and > TWISTS_BATCH64 shifted batches via `scope`.
        let plain_terms = vec![
            BatchTerm { a: 0, b: 1, shift: 0, minus: false },
            BatchTerm { a: 1, b: 2, shift: 5, minus: true },
            BatchTerm { a: 2, b: 0, shift: 17, minus: false },
        ];
        out.push(run_batch(&plan, &x, std::slice::from_ref(&terms), len)[0].concat());
        out.push(plan.scope(4, |scoped| run_batch_as(scoped, &x, &[terms, plain_terms], len, true)).into_iter().flatten().flatten().collect());
    }
    out
}

fn field_parts(name: &str) -> Vec<String> {
    if SERIAL.any_named(name).is_some() { vec![name.to_string()] } else { vec![format!("{name}.least"), format!("{name}.count")] }
}

// A field set by name to a number, the greatest one standing for `None` where the field takes it.
fn set_named(t: Tuning, name: &str, value: usize) -> Tuning {
    let never = if value == usize::MAX { t.with_any_named(name, None) } else { None };
    never.unwrap_or_else(|| t.with_any_named(name, Some(value)).unwrap())
}

// Every value a setter leaves gives the same results: each field at its ends and outside them, on and
// off the pool, and random tunings.
#[test]
fn test_any_tuning_gives_the_same_results() {
    const M: usize = usize::MAX;
    let ends: &[(&str, &[usize])] = &[
        ("pool_from", &[0, 100, 5000, M]),
        ("pool_from64", &[0, 100, 5000, M]),
        ("split_from", &[0, 100, 1000, M]),
        ("wide", &[0, 1, 600, 1500, M]),
        ("chunk_from", &[0, 64, 1 << 14, M]),
        ("chunk_ratio", &[0, 2, 5, 64, M]),
        ("chunk_max", &[0, 64, 256, 1 << 19, M]),
        ("chunk_max64", &[0, 64, 256, 1 << 18, M]),
        ("chunk_min_short", &[0, 1, 64, 256, M]),
        ("trip", &[0, 16, 256, 4096, M]),
        ("trip_layers", &[0, 4, 6, 8, M]),
        ("trip9", &[0, 9, 81, 4096, M]),
        ("turn64", &[0, 4096, M]),
        ("leaf_roots64", &[0, 4096, M]),
        ("cut_light.least", &[0, 16, 1 << 20]),
        ("cut_light.count", &[0, 1, 64]),
        ("cut_stage.least", &[0, 16, 1 << 20]),
        ("cut_stage.count", &[0, 1, 64]),
        ("cut_core.least", &[0, 16, 1 << 20]),
        ("cut_core.count", &[0, 1, 64]),
        ("cut_crt.least", &[0, 16, 1 << 20]),
        ("cut_crt.count", &[0, 1, 64]),
        ("cut_last.least", &[0, 16, 1 << 20]),
        ("cut_last.count", &[0, 1, 64]),
        ("leaf_log", &[0, 6, 9, 30, M]),
        ("load_top_from", &[0, 2, 64, M]),
        ("prefetch_from", &[0, 5, M]),
        ("prefetch_ahead", &[0, 1 << 20, M]),
        ("crt_block", &[0, 64, 128, 512, 1024, M]),
        ("twist_run", &[0, 16, 64, 1024, M]),
        ("tile_ahead", &[0, 64, M]),
        ("tile_ask_from", &[0, M]),
        ("line", &[0, 8, 4096, M]),
        ("leaf64", &[0, 4, 16, 64, 1 << 20, M]),
        ("tile64", &[0, 1, 3, 1 << 20]),
        ("top8_min", &[0, 8, 1 << 13, M]),
        ("device_from", &[0, 1, 600, M]),
        ("device_layers", &[0, 1, 2, 3, 4, M]),
        ("device_group", &[0, 1, 64, 256, M]),
        ("device_columns", &[0, 1, 32, 256, M]),
        ("device_int64", &[0, 1, M]),
        ("device_wide", &[0, 1, 600, M]),
        ("device_layers64", &[0, 2, 3, 4, M]),
        ("device_group64", &[0, 1, 64, 256, 1024, M]),
        ("device_columns64", &[0, 1, 16, 256, M]),
        ("device_native64", &[0, 1, M]),
        ("device_trip64", &[0, 7, 27, 135, M]),
        ("device_chunk64", &[0, 16, 1 << 12, M]),
        ("device_batch64", &[0, 1, 64, M]),
        ("device_memory64", &[0, 1 << 20, M]),
    ];
    // Values that matter only together.
    let pairs: &[(&str, &[usize])] = &[
        ("prefetch_from", &[0]),
        ("tile_ask_from", &[0]),
        ("cut_light.least", &[16]),
        ("cut_core.least", &[1]),
        ("trip", &[16]),
        ("trip_layers", &[6]),
        ("trip9", &[9]),
        ("wide", &[0]),
    ];
    let want = works(&SERIAL, 0x7a11);
    let check = |t: Tuning| assert!(works(&t, 0x7a11) == want, "a tuning changed a result: {t:?}");
    check(ON_POOL);
    check(SPLIT);
    rayon::scope(|_| {
        check(ON_POOL);
        for from in [Some(300), Some(5000), Some(M), None] {
            check(ON_POOL.with_split_from(from));
        }
        check(ON_POOL.with_pool_from(Some(6000)).with_pool_from64(Some(6000)));
    });
    // A debug build takes each end on one of the two; release on both.
    let mut round = 0;
    for ((name, values), paired) in ends.iter().map(|end| (end, false)).chain(pairs.iter().map(|pair| (pair, true))) {
        for &value in *values {
            for (which, base) in [SERIAL, ON_POOL].into_iter().enumerate() {
                round += 1;
                if cfg!(debug_assertions) && round % 2 != which {
                    continue;
                }
                let mut t = set_named(base, name, value);
                if name.starts_with("device_") && *name != "device_from" {
                    t = t.with_device_from(Some(0));
                }
                if name.ends_with("64") {
                    t = t.with_device_wide(Some(0));
                }
                if name.starts_with("chunk_") && *name != "chunk_from" {
                    t = t.with_chunk_from(Some(0));
                }
                if ["turn64", "leaf_roots64", "chunk_max64"].contains(name) {
                    t = t.with_wide(Some(0));
                }
                if paired {
                    t = t.with_prefetch_ahead(1 << 20).with_tile_ahead(64).with_cut_light(Cut { least: 16, count: 1 }).with_cut_core(Cut { least: 16, count: 1 });
                    t = t.with_cut_stage(Cut { least: 16, count: 1 }).with_cut_last(Cut { least: 16, count: 1 }).with_trip(Some(16));
                }
                check(t);
            }
        }
    }
    // NTT_FUZZ asks for more random tunings (seed NTT_SEED).
    let mut rng = StdRng::seed_from_u64(super::profile::env_or("NTT_SEED", 0x7a12));
    for _ in 0..super::profile::env_or("NTT_FUZZ", if cfg!(debug_assertions) { 16 } else { 96 }) {
        let mut t = if rng.gen() { SERIAL } else { ON_POOL };
        for name in Tuning::ALL_NAMES {
            for name in field_parts(name) {
                // `None` only where the field takes it; the greatest number everywhere.
                let value = match rng.gen_range(0..7) {
                    0 => Some(0),
                    1 => Some(M),
                    2 => Some(rng.gen_range(0..64)),
                    3 => Some(1usize << rng.gen_range(0..24)),
                    4 => None,
                    _ => continue,
                };
                t = t.with_any_named(&name, value).unwrap_or(t);
            }
        }
        if rng.gen() {
            check(t);
        } else {
            rayon::scope(|_| check(t));
        }
    }
}

// A call runs where its work puts it: under `pool_from` in place, over it on the pool.
#[test]
fn test_a_call_is_placed_by_its_work() {
    let t = SERIAL.with_pool_from(Some(100)).with_split_from(Some(7));
    let pooled = t.pooled();
    assert!(!t.on_pool() && !t.splits(usize::MAX - 1) && pooled.on_pool() && pooled.splits(7) && !pooled.splits(6));
    assert!(pooled.pooled() == pooled && pooled != t && [pooled.pool_from(), pooled.split_from()] == [Some(100), Some(7)]);
    let whole = SERIAL.with_pool_from(Some(0)).pooled();
    assert!(!ON_POOL.on_pool() && !ON_POOL.splits(usize::MAX - 1) && SPLIT.on_pool() && SPLIT.splits(0) && whole.on_pool() && !whole.splits(usize::MAX - 1));
    let here = std::thread::current().id();
    let stayed = |got: &Tuning| *got == t && std::thread::current().id() == here;
    assert!(placed(t.pool_from, 99, &t, stayed));
    // A pool of one thread has nothing to take (on WebAssembly this thread is rayon's only worker).
    let pool = rayon::current_num_threads();
    if pool > 1 {
        let want_100 = t.with_budget(super::pool_budget_for(t.pool_from, 100, pool));
        assert!(placed(t.pool_from, 100, &t, |got| *got == want_100 && got.on_pool() && rayon::current_thread_index().is_some()));
        // Reaching `pool / 2` times the floor authorizes full-pool work-stealing (`pooled`).
        assert!(placed(t.pool_from, 100 * pool, &t, |got| *got == pooled && rayon::current_thread_index().is_some()));
        // `Some(0)` always authorizes the full pool.
        assert!(placed(Some(0), 1, &t, |got| *got == pooled && rayon::current_thread_index().is_some()));
        rayon::scope(|_| {
            let here = std::thread::current().id();
            assert!(placed(t.pool_from, 99, &t, |got| *got == t));
            assert!(placed(t.pool_from, 100, &t, |got| *got == want_100 && std::thread::current().id() == here));
            assert!(placed(t.pool_from, 100 * pool, &t, |got| *got == pooled && std::thread::current().id() == here));
        });
    }
    let mut rng = StdRng::seed_from_u64(0x91ace);
    let (a, b): (Vec<u64>, Vec<u64>) = ((0..1 << 9).map(|_| rng.gen()).collect(), (0..1 << 9).map(|_| rng.gen()).collect());
    let tw = dyn_ntt_table32::<P1>(1 << 10);
    let run = |t: &Tuning| {
        let (mut res, mut second) = (vec![0u32; 1 << 10], vec![0u32; 1 << 10]);
        ntt_convolution32::<P1>(&a, &b, &mut res, &tw, &mut second, t);
        read32::<P1>(&res)
    };
    let want = run(&SERIAL);
    let (under, over) = (ON_POOL.with_pool_from(Some(3073)), ON_POOL.with_pool_from(Some(3072)));
    assert!(run(&under) == want && run(&over) == want && run(&SPLIT) == want && rayon::scope(|_| run(&over)) == want);

    let t = SERIAL.with_pool_from(Some(100)).with_pool_from64(Some(50)).with_split_from(Some(7));
    assert!(placed(t.pool_from64, 49, &t, |got| *got == t) && placed(t.pool_from, 99, &t, |got| *got == t));
    if pool > 1 {
        let want_50 = t.with_budget(super::pool_budget_for(t.pool_from64, 50, pool));
        assert!(placed(t.pool_from64, 50, &t, |got| *got == want_50 && got.on_pool() && rayon::current_thread_index().is_some()));
        assert!(placed(t.pool_from, 50, &t, |got| *got == t && rayon::current_thread_index().is_none()));
    }
    let tw = dyn_ntt_table64::<Q1>(1 << 10);
    let run = |t: &Tuning| {
        let (mut res, mut second) = (vec![0u64; 1 << 10], vec![0u64; 1 << 10]);
        ntt_convolution64::<Q1>(&a, &b, &mut res, &tw, &mut second, t);
        read64::<Q1>(&res)
    };
    let want = run(&SERIAL);
    let (under, over) = (ON_POOL.with_pool_from64(Some(3073)), ON_POOL.with_pool_from64(Some(3072)));
    assert!(run(&under) == want && run(&over) == want && rayon::scope(|_| run(&over)) == want);
    assert!(run(&ON_POOL.with_pool_from(None)) == want && run(&ON_POOL.with_pool_from64(None)) == want);

    // The plans' calls go by the same floors, each counting its own work.
    let x: Vec<u64> = (0..300).map(|_| rng.gen()).collect();
    let batch = |plan: &SpectrumPlan| -> Vec<[u64; 3]> {
        let terms = vec![BatchTerm { a: 0, b: 0, shift: 64 * 3 + 9, minus: true }, BatchTerm { a: 0, b: 0, shift: 0, minus: false }];
        run_batch(plan, std::slice::from_ref(&x), &[terms], 1024)[0].clone()
    };
    for pool in [true, false] {
        let make = |t: &Tuning| if pool { SpectrumPlan::cpu32(1024, Bound::Signed(170), t) } else { SpectrumPlan::cpu64(1024, Bound::Signed(170), t) }.unwrap();
        let want = batch(&make(&SERIAL));
        for floor in [usize::MAX, 1 << 13, 3000, 1100, 600, 300, 0] {
            let t = ON_POOL.with_pool_from(Some(floor)).with_pool_from64(Some(floor));
            assert!(batch(&make(&t)) == want, "a batch at a floor of {floor}, pool {pool}");
            assert!(rayon::scope(|_| batch(&make(&t))) == want, "a batch at a floor of {floor} from a pool's thread");
        }
    }
}

// Presets, field names, ranges, and how a tuning prints.
#[test]
fn test_presets_names_and_ranges() {
    let rows = super::preset::PRESETS;
    for threads in [0usize, 1, 2, 3, 4, 7, 8, 64, usize::MAX] {
        let want = rows.iter().rev().find(|(least, _)| *least <= threads.max(1)).unwrap().1;
        assert!(Tuning::preset(threads) == want, "the preset for {threads} threads");
    }
    let one = Tuning::preset(1);
    assert_eq!(Tuning::preset(0), one);
    assert_eq!(Tuning::preset_for_pool(), Tuning::preset(rayon::current_num_threads()));
    assert_eq!(Tuning::min_preset_pool_from(), rows[1..].iter().filter_map(|(_, row)| row.pool_from()).min());
    assert_eq!(Tuning::min_preset_pool_from64(), rows[1..].iter().filter_map(|(_, row)| row.pool_from64()).min());
    assert!(one.pool_from().is_none() && one.pool_from64().is_none() && one.device_from().is_none() && rows.iter().all(|(_, row)| !row.on_pool()));

    for name in Tuning::ALL_NAMES {
        for part in field_parts(name) {
            let had = one.any_named(&part).unwrap_or_else(|| panic!("{part} names no field"));
            let set = one.with_any_named(&part, had).unwrap();
            assert!(set == one, "{part} set to what it held");
            let moved = one.with_any_named(&part, Some(1 << 10)).unwrap();
            assert!(Tuning::ALL_NAMES.iter().all(|other| part.starts_with(other) || moved.any_named(other) == one.any_named(other)), "{part} moved another field");
            // A caller names the public fields alone.
            let public = Tuning::NAMES.contains(name);
            assert!(one.named(&part).is_some() == public && one.with_named(&part, had).is_some() == public, "{part} by name");
        }
    }
    assert!(Tuning::NAMES.len() == 16 && Tuning::ALL_NAMES.len() == 45 && Tuning::NAMES.iter().all(|name| Tuning::ALL_NAMES.contains(name)));
    assert!(one.with_named("leaf", Some(1)).is_none() && one.with_named("pool_from.least", Some(1)).is_none() && one.named("cut_light").is_none());
    assert!(one.with_named("leaf64", Some(1)).is_none() && one.with_any_named("leaf64", Some(1)).is_some());
    // A field that can be off takes `None` by name, and gives it; a plain number refuses it.
    let takes_none = |names: &[&str]| -> Vec<String> { names.iter().flat_map(|name| field_parts(name)).filter(|part| one.with_any_named(part, None).is_some()).collect() };
    assert_eq!(
        takes_none(Tuning::NAMES),
        ["pool_from", "pool_from64", "split_from", "wide", "chunk_from", "trip", "turn64", "load_top_from", "leaf_roots64", "device_from", "device_wide", "device_memory64"]
    );
    assert_eq!(takes_none(Tuning::ALL_NAMES)[12..], ["trip9", "prefetch_from", "tile_ask_from", "top8_min", "device_chunk64", "device_batch64"]);
    for part in takes_none(Tuning::ALL_NAMES) {
        let never = one.with_any_named(&part, None).unwrap();
        assert!(never.any_named(&part) == Some(None) && never.with_any_named(&part, Some(usize::MAX)).unwrap() != never, "{part} at never");
    }
    assert!(one.named("pool_from") == Some(None) && one.named("line") == Some(Some(one.line())) && one.named("lines").is_none());

    assert_eq!([one.with_leaf64(0).leaf64(), one.with_leaf64(5000).leaf64(), one.with_leaf64(usize::MAX).leaf64()], [4, 4096, 1 << (usize::BITS - 2)]);
    assert_eq!([one.with_crt_block(0).crt_block(), one.with_crt_block(300).crt_block(), one.with_crt_block(usize::MAX).crt_block()], [64, 256, 1024]);
    assert_eq!([one.with_leaf_log(0).leaf_log(), one.with_leaf_log(99).leaf_log()], [6, 30]);
    assert_eq!([one.with_trip(Some(0)).trip(), one.with_top8_min(Some(0)).top8_min(), one.with_trip9(Some(0)).trip9(), one.with_load_top_from(Some(0)).load_top_from()], [Some(Tuning::TRIP_MIN), Some(8), Some(9), Some(Tuning::LOAD_TOP_FROM_MIN)]);
    assert_eq!([one.with_device_chunk64(Some(0)).device_chunk64(), one.with_device_batch64(Some(0)).device_batch64(), one.with_trip(None).trip(), one.with_device_batch64(None).device_batch64()], [Some(16), Some(1), None, None]);
    assert!(reaches(Some(0), 0) && reaches(Some(7), 7) && !reaches(Some(8), 7) && !reaches(None, usize::MAX));
    assert_eq!([capped(9, None), capped(9, Some(4)), capped(3, Some(4)), capped(0, Some(0))], [9, 4, 3, 0]);
    assert_eq!([one.with_line(0).line(), one.with_line(usize::MAX).line(), one.with_tile_ahead(1000).tile_ahead(), one.with_prefetch_ahead(usize::MAX).prefetch_ahead(), one.with_tile64(0).tile64()], [Tuning::LINE_RANGE.0, Tuning::LINE_RANGE.1, 64, 1 << 20, 1]);
    assert_eq!([one.with_device_group(0).device_group(), one.with_device_group(u32::MAX).device_group()], [Tuning::DEVICE_GROUP_RANGE.0, Tuning::DEVICE_GROUP_RANGE.1]);
    assert_eq!(one.with_cut_core(Cut { least: 0, count: 0 }).cut_core(), Cut { least: Tuning::CUT_MIN, count: Tuning::CUT_MIN });
    assert_eq!(one.with_cut_light(Cut { least: 0, count: 0 }).cut_light(), Cut { least: Tuning::CUT_MIN, count: Tuning::CUT_MIN });
    assert_eq!([one.with_chunk_ratio(0).chunk_ratio(), one.with_chunk_ratio(1000).chunk_ratio()], [2, 64]);
    assert_eq!([one.with_chunk_max(0).chunk_max(), one.with_chunk_max64(0).chunk_max64(), one.with_chunk_min_short(0).chunk_min_short()], [64, 64, 1]);
    assert_eq!([one.with_chunk_from(None).chunk_from(), one.with_chunk_from(Some(0)).chunk_from()], [None, Some(0)]);

    // A tuning prints as the preset whose row it comes from and the public calls that change it; the
    // crate's own tunings, from no row, list the crate's numbers that differ.
    assert_eq!(format!("{one:?}"), "Tuning::preset(1)");
    for &(threads, row) in rows {
        assert_eq!(format!("{row:?}"), format!("Tuning::preset({threads})"));
    }
    let (widest, row) = rows[rows.len() - 1];
    assert_eq!(format!("{:?}", row.with_pool_from(Some(7))), format!("Tuning::preset({widest}).with_pool_from(Some(7))"));
    let made = one.with_pool_from(Some(7)).with_cut_core(Cut { least: 99, count: 2 }).with_leaf64(64);
    assert_eq!(format!("{made:?}"), "Tuning::preset(1).with_pool_from(Some(7)) cut_core=Cut { least: 99, count: 2 } leaf64=64");
}

// The tier boundary is `wide`.
#[test]
fn test_the_tier_boundary_is_the_tunings() {
    let (la, lb) = (300usize, 200usize);
    let (len, size) = (la + lb - 1, ntt_size64(la + lb - 1, lb).unwrap());
    assert!(matches!(plan(la, lb, &SERIAL), Ok(Plan::Pool(..))));
    assert!(matches!(plan(la, lb, &SERIAL.with_wide(Some(len + 1))), Ok(Plan::Pool(..))));
    assert!(matches!(plan(la, lb, &SERIAL.with_wide(Some(len))), Ok(Plan::Wide(n)) if n == size));
    assert_eq!(ntt_product_scratch_len(la, lb, &SERIAL.with_wide(Some(0))), Ok(4 * size));
    assert_eq!(ntt_product_scratch_len(la, lb, &ON_POOL.with_wide(Some(0))), Ok(6 * size));
    let s = ntt_sizes32(len, lb).unwrap();
    let max_s = s.sizes().iter().copied().max().unwrap();
    assert_eq!(ntt_product_scratch_len(la, lb, &SERIAL), Ok((s.points() + max_s).div_ceil(2)));
    assert_eq!(ntt_product_scratch_len(la, lb, &ON_POOL), Ok(s.points()));

    let mut rng = StdRng::seed_from_u64(0x71e2);
    for (la, lb) in [(1usize, 1usize), (13, 12), (150, 91), (513, 512)] {
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
        for other in [Some(&b[..]), None] {
            let want = schoolbook(&a, other.unwrap_or(&a));
            let len = la + other.map_or(la, |b| b.len()) - 1;
            for wide in [0, len, len + 1, usize::MAX] {
                for base in [SERIAL, SPLIT] {
                    let t = base.with_wide(Some(wide));
                    assert!(product_limbs(&a, other, None, &t) == want, "{la} by {} limbs with the boundary at {wide}", len + 1 - la);
                }
            }
        }
    }
}

// The 30-bit tier on a GPU: arithmetic word for word; transforms and convolutions word for word where
// the CPU's policy is Shoup's (x86-64), by residue and range where it is the rounded multiply
// (AArch64).
#[cfg(feature = "wgpu")]
mod device {
    use super::*;
    use crate::gpu;

    pub(super) const DEVICE: Tuning = SERIAL.with_device_from(Some(0)).with_device_layers(4).with_device_group(256).with_device_columns(32).with_device_int64(1);

    pub(super) fn here(test: &str) -> bool {
        match gpu::adapter() {
            Some(name) => {
                println!("{test} on {name}");
                true
            }
            None => {
                println!("{test}: the device NOT checked: no adapter");
                false
            }
        }
    }

    fn ok<T>(got: Result<T, gpu::Declined>, what: &str) -> T {
        got.unwrap_or_else(|why| panic!("{what}: the device declined: {}", why.reason))
    }

    fn agree(got: &[u32], want: &[u32], p: u32, bound: u32, what: &str) {
        assert!(got.len() == want.len());
        if <Red as Reduce>::ROUNDED {
            assert!(got.iter().all(|&g| g < bound), "{what}: a word at or past {bound}");
            assert!(got.iter().zip(want).all(|(&g, &w)| g % p == w % p), "{what}: the residues differ");
        } else {
            assert!(got == want, "{what}: the words differ");
        }
    }

    fn word32(rng: &mut StdRng, p: u32, bound: u64) -> u32 {
        let p = p as u64;
        let ends = [0, bound - 1, p - 1, p, 2 * p - 1, 2 * p, 4 * p - 1];
        match rng.gen_range(0..10) {
            k @ 0..=6 if ends[k] < bound => ends[k] as u32,
            _ => rng.gen_range(0..bound) as u32,
        }
    }

    // Each function of the device's arithmetic (`probe`) against the field's, word for word.
    fn arithmetic_holds<P: NTTPrime32>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
        let (p, m) = (P::P, Modulus::<u32>::new::<P>());
        let pinv = P::P_INV.wrapping_neg();
        let (any, narrow, wide) = (1u64 << 32, 2 * p as u64, 4 * p as u64);
        type Op<'a> = (u32, u64, Box<dyn Fn(u32, u32, u32, u32) -> [u32; 2] + 'a>);
        let ops: Vec<Op> = vec![
            (0, any, Box::new(|a, b, _, _| {
                let t = a as u64 * b as u64;
                [t as u32, (t >> 32) as u32]
            })),
            (1, any, Box::new(|a, _, w, wp| [mul_shoup(a, w, wp, p), 0])),
            (2, wide, Box::new(|a, _, _, _| [Lazy::fold::<u32>(a, &m), 0])),
            (3, any, Box::new(|a, _, _, _| [Lazy::narrow::<u32>(a, &m), 0])),
            (4, narrow, Box::new(|a, b, w, wp| {
                let (x, y) = Lazy::gs::<u32>(a, b, w, wp, &m);
                [x, y]
            })),
            (5, wide, Box::new(|a, b, w, wp| {
                let (x, y) = Lazy::ct::<u32>(a, b, w, wp, &m);
                [x, y]
            })),
            (6, narrow, Box::new(|a, b, _, _| [Lazy::pointwise::<u32>(a, b, pinv, &m), 0])),
            (7, any, Box::new(|a, b, _, _| [limb_residue::<P>(a as u64 | (b as u64) << 32), 0])),
            (8, narrow, Box::new(|a, b, _, _| {
                let (x, y) = crate::transform::dif2_unit::<u32>(a, b, &m);
                [x, y]
            })),
            (9, wide, Box::new(|a, b, _, _| {
                let (x, y) = crate::transform::dit2_unit::<u32>(a, b, &m);
                [x, y]
            })),
        ];
        for wide in [false, true] {
            for (op, bound, want) in &ops {
                let mut cases = Vec::new();
                for _ in 0..4096 {
                    let w = word32(&mut rng, p, p as u64);
                    cases.extend([word32(&mut rng, p, *bound), word32(&mut rng, p, *bound), w, shoup_pre(w, p)]);
                }
                let got = ok(gpu::probe::<P>(*op, &cases, wide), "the probe");
                for (case, got) in cases.chunks(4).zip(got.chunks(2)) {
                    let want = want(case[0], case[1], case[2], case[3]);
                    assert!(got == want, "operation {op} of the probe on {case:?} mod {p}, wide {wide}: {got:?}, not {want:?}");
                }
            }
        }
    }

    #[test]
    fn test_device_arithmetic_matches_the_field() {
        if here("the device's arithmetic") {
            each_prime32!(arithmetic_holds, u64, 0xa71);
        }
    }

    // Both transforms against `transform32` at every size to `max` and at `more`, under each of
    // `tunings`.
    fn transforms_agree<P: NTTPrime32>((max, more, tunings, seed): (usize, &'static [usize], &'static [Tuning], u64)) {
        let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
        let p = P::P;
        let mut sizes = sizes32::<P>(max);
        sizes.extend(more.iter().filter(|&&n| is_size_of::<P>(n)));
        for n in sizes {
            let tw = dyn_ntt_table32::<P>(n);
            for t in tunings {
                let l = t.device_layers;
                for case in 0..2 {
                    let mut fill = |bound: u32| -> Vec<u32> { (0..n).map(|_| if case == 0 { bound - 1 } else { lane(&mut rng, p, bound) }).collect() };
                    let (narrow, wide) = (fill(2 * p), fill(4 * p));
                    let (mut got, mut want) = (narrow.clone(), narrow);
                    ok(gpu::transform::<P, NTTForward>(&mut got, t), "a forward transform");
                    transform32::<P, NTTForward>(&mut want, &tw, &SERIAL);
                    agree(&got, &want, p, 2 * p, &format!("forward at {n} points mod {p}, {l} layers in registers, {t:?}"));
                    let (mut got, mut want) = (wide.clone(), wide);
                    ok(gpu::transform::<P, NTTBackward>(&mut got, t), "a backward transform");
                    transform32::<P, NTTBackward>(&mut want, &tw, &SERIAL);
                    agree(&got, &want, p, 4 * p, &format!("backward at {n} points mod {p}, {l} layers in registers, {t:?}"));
                }
            }
        }
    }

    #[test]
    fn test_device_transforms_match() {
        if !here("the device's transforms") {
            return;
        }
        let more: &'static [usize] = if cfg!(debug_assertions) { &[1 << 14, 9 << 12, 15 << 12, 27 << 11] } else { &[1 << 14, 1 << 16, 9 << 14, 15 << 12, 27 << 13, 1 << 20] };
        let shapes = |n: usize, t: &Tuning| gpu::core_passes(n, t).unwrap().0;
        let reached = |sizes: &[usize], t: &Tuning, strided: bool| sizes.iter().any(|&n| shapes(n, t).iter().any(|pass| pass.2 == Some(strided)));
        assert!(reached(more, &DEVICE, true) && reached(more, &DEVICE, false), "the sizes reach no tile pass of a kind");
        assert!(more.iter().any(|&n| shapes(n, &DEVICE).iter().any(|pass| pass.2.is_some() && pass.0 > 8)), "no tile pass of three exchanges");
        if !gpu::core_passes(1, &DEVICE).unwrap().1 {
            println!("the device has no 64-bit integers: their products NOT checked");
        }
        each_prime32!(transforms_agree, (usize, &'static [usize], &'static [Tuning], u64), (2000, more, &[DEVICE], 0x9d));
        const OTHERS: &[Tuning] = &[
            DEVICE.with_device_layers(1),
            DEVICE.with_device_layers(2),
            DEVICE.with_device_layers(3),
            DEVICE.with_device_columns(1),
            DEVICE.with_device_columns(256),
            DEVICE.with_device_group(64),
            DEVICE.with_device_int64(0),
        ];
        let p1 = sizes32::<P1>(1 << 13);
        assert!(OTHERS[..3].iter().all(|t| reached(&p1, t, true) && reached(&p1, t, false)), "P1's sizes reach no tile pass of a kind");
        transforms_agree::<P1>((1 << 13, &[1 << 14, 1 << 16], OTHERS, 0x9e));
    }

    // Both convolutions against the cyclic sum and the CPU's words.
    fn convolutions_agree<P: NTTPrime32>((more, seed): (&'static [usize], u64)) {
        let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
        let p = P::P;
        // The CPU's without its fused load, which leaves other lazy words.
        let cpu = SERIAL.with_load_top_from(None);
        let limb = |rng: &mut StdRng| match rng.gen_range(0..8) {
            0 => 0,
            1 => u64::MAX,
            2 => p as u64 - 1,
            _ => rng.gen(),
        };
        let check = |a: &[u64], b: Option<&[u64]>, n: usize| {
            let tw = dyn_ntt_table32::<P>(n);
            let (mut got, mut want, mut second) = (vec![7u32; n], vec![7u32; n], vec![7u32; n]);
            ok(gpu::convolution::<P>(a, b, &mut got, &DEVICE), "a convolution");
            let what = format!("{} by {} limbs at {n} points mod {p}", a.len(), b.map_or(0, |b| b.len()));
            assert!(read32::<P>(&got) == cyclic(a, b.unwrap_or(a), n, p as u64), "{what}: not the cyclic sum");
            match b {
                Some(b) => ntt_convolution32::<P>(a, b, &mut want, &tw, &mut second, &cpu),
                None => ntt_sqr_convolution32::<P>(a, &mut want, &tw, &cpu),
            }
            agree(&got, &want, p, 4 * p, &what);
        };
        for n in sizes32::<P>(2000) {
            let len = n.min(48);
            let a: Vec<u64> = (0..rng.gen_range(1..=len)).map(|_| limb(&mut rng)).collect();
            let b: Vec<u64> = (0..len).map(|_| limb(&mut rng)).collect();
            check(&a, Some(&b), n);
            check(&b, None, n);
        }
        for &n in more.iter().filter(|&&n| is_size_of::<P>(n)) {
            let a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
            let mut b = vec![0u64; n / 2 + 1];
            for at in [0, n / 3, n / 2] {
                b[at] = rng.gen();
            }
            check(&a, Some(&b), n);
            // Limbs scattered so the cyclic sum stays linear.
            let mut c = vec![0u64; n / 2 + 1];
            for _ in 0..32 {
                let at = rng.gen_range(0..c.len());
                c[at] = rng.gen();
            }
            check(&c, None, n);
        }
    }

    #[test]
    fn test_device_convolutions_match() {
        if !here("the device's convolutions") {
            return;
        }
        let more: &'static [usize] = if cfg!(debug_assertions) { &[1 << 12, 3 << 12, 5 << 11, 1 << 14] } else { &[1 << 14, 1 << 16, 9 << 14, 15 << 12, 27 << 13, 1 << 18] };
        // The sizes reach the fused product and a strided pass that loads.
        let passes = |n: usize| gpu::core_passes(n, &DEVICE).unwrap().0;
        let fused = |n: usize| passes(n).last().is_some_and(|pass| pass.1 == 0 && pass.2 == Some(false));
        assert!(more.iter().any(|&n| fused(n)), "the sizes reach no fused pass");
        assert!(more.iter().any(|&n| n.is_power_of_two() && passes(n)[0].2 == Some(true)), "the sizes reach no strided pass that loads");
        each_prime32!(convolutions_agree, (&'static [usize], u64), (more, 0x9f));
    }

    pub(super) fn device_limbs(a: &[u64], b: Option<&[u64]>, t: &Tuning) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let len = a.len() + lb - 1;
        let sizes = ntt_sizes32(len, a.len().min(lb)).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
        ok(gpu::product(&sizes, a, b, Out::Split([&mut lo, &mut mid, &mut hi]), t), "a product");
        carried(&lo, &mid, &hi)
    }

    #[test]
    fn test_device_products_match_schoolbook() {
        if !here("the device's products") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x9c0e);
        for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
            let limb = edge_limb;
            let ones = round % 4 == 3;
            let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let t = DEVICE.with_device_layers(1 + round as u32 % 4).with_device_group([256, 64, 1][round % 3]);
            assert!(device_limbs(&a, Some(&b), &t) == schoolbook(&a, &b), "{la} by {lb} limbs, {t:?}");
            assert!(device_limbs(&a, None, &t) == schoolbook(&a, &a), "{la} limbs squared, {t:?}");
            assert!(product_limbs(&a, Some(&b), None, &t) == schoolbook(&a, &b), "{la} by {lb} limbs through ntt_product");
            // A plan with its tables lent goes to the device as any other.
            let ran = gpu::PRODUCTS.get();
            assert!(lent_product_limbs(&a, Some(&b), &t) == schoolbook(&a, &b)[..la + lb], "{la} by {lb} limbs on a plan with lent tables");
            assert!(gpu::PRODUCTS.get() == ran + 1, "a product on a plan with lent tables did not reach the device");
            // A plan takes shorter operands than it was made for to the device too.
            shorter_on_the_device(&a, &b, &t);
        }
        let lens: &[usize] = if cfg!(debug_assertions) { &[1 << 11, 3000] } else { &[1 << 14, 3 << 14, 5 << 14, 100_000, 1 << 18] };
        for &l in lens {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 7).map(|_| rng.gen()).collect());
            assert!(device_limbs(&a, Some(&b), &DEVICE) == product_limbs(&a, Some(&b), None, &SERIAL), "{l} by {} limbs", b.len());
            assert!(device_limbs(&a, None, &DEVICE) == product_limbs(&a, None, None, &SERIAL), "{l} limbs squared");
        }
    }

    // A plan made for a and b on shorter operands and on the shorter one squared: on the device, and
    // schoolbook's limbs.
    fn shorter_on_the_device(a: &[u64], b: &[u64], t: &Tuning) {
        let product = Product::new(a.len(), b.len(), t).unwrap();
        let mut scratch = vec![DIRTY; product.scratch_len()];
        let (a, b) = (&a[..a.len() - a.len() / 3], &b[..b.len() - b.len() / 2]);
        let short = if a.len() < b.len() { a } else { b };
        let ran = gpu::PRODUCTS.get();
        let mut limbs = vec![DIRTY; a.len() + b.len() - 1];
        let top = product.mul(a, b, &mut limbs, &mut scratch);
        limbs.push(top);
        assert!(limbs == schoolbook(a, b)[..limbs.len()], "{} by {} limbs on a longer plan, {t:?}", a.len(), b.len());
        let mut limbs = vec![DIRTY; 2 * short.len()];
        product.sqr(short, &mut limbs, &mut scratch);
        assert!(limbs == schoolbook(short, short)[..limbs.len()], "{} limbs squared on a longer plan, {t:?}", short.len());
        assert!(gpu::PRODUCTS.get() == ran + 2, "a shorter product on a longer plan did not reach the device, {t:?}");
    }

    // A declined product runs on the CPU, into the same outputs.
    #[test]
    fn test_a_declined_product_runs_on_the_cpu() {
        let mut rng = StdRng::seed_from_u64(0xdec1);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..300).map(|_| rng.gen()).collect(), (0..200).map(|_| rng.gen()).collect());
        gpu::DECLINE.set(true);
        let got = [product_limbs(&a, Some(&b), None, &DEVICE), product_limbs(&a, None, None, &DEVICE)];
        // On a plan with lent tables the CPU runs it on those: nothing from the caches.
        let (fetched, ran) = (fetches(), gpu::PRODUCTS.get());
        let lent = [lent_product_limbs(&a, Some(&b), &DEVICE), lent_product_limbs(&a, None, &DEVICE)];
        let stayed = fetches() == fetched && gpu::PRODUCTS.get() == ran;
        gpu::DECLINE.set(false);
        assert!(got == [schoolbook(&a, &b), schoolbook(&a, &a)], "a declined product");
        assert!(lent == [&schoolbook(&a, &b)[..500], &schoolbook(&a, &a)[..600]] && stayed, "a declined product on lent tables");
    }

    // OPT-09: device-generated 30-bit core and outer stage twiddle tables (`roots_kernel32`)
    // match the CPU's word for word under `Lazy` across all 8 primes, both `mul32` forms, and
    // power-of-two + composite odd-radix sizes, without populating the CPU twiddle cache.
    #[test]
    fn test_device_tables32_match_the_cpu() {
        if !here("test_device_tables32_match_the_cpu") {
            return;
        }
        struct CheckTables<'a> {
            sizes: &'a [usize],
            tunings: &'a [Tuning],
        }
        impl NTTPrimeFn for CheckTables<'_> {
            type Out = ();
            fn call<P: NTTPrime32>(self) {
                for &n in self.sizes {
                    if !crate::twiddles::valid_size32::<P>(n) {
                        continue;
                    }
                    let mut buf = vec![0u64; n];
                    let cpu = SliceNTTTwidles::<P>::build(&mut buf);
                    let (outer, core) = crate::twiddles::stages(n);
                    let want_words = |w: &[u32]| -> Vec<u32> {
                        let mut wp = vec![0u32; w.len()];
                        crate::twiddles::factors::<Lazy, P>(w, &mut wp);
                        w.iter().copied().chain(wp).collect()
                    };
                    let want_core = (core >= 2).then(|| want_words(&cpu.core().0[..core]));
                    let want_stages: Vec<((usize, usize), Vec<u32>)> = outer
                        .into_iter()
                        .filter(|&(radix, _)| radix != 0)
                        .map(|(radix, len)| ((radix, len), want_words(cpu.stage(radix, len).0)))
                        .collect();
                    for t in self.tunings {
                        let (got_core, got_stages) = ok(gpu::table32::<P>(n, t), "30-bit device table");
                        assert_eq!(got_core, want_core, "core table mismatch mod {} at n={n}, {t:?}", P::P);
                        assert_eq!(got_stages, want_stages, "stage tables mismatch mod {} at n={n}, {t:?}", P::P);
                    }
                }
            }
        }
        let sizes = [1usize, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 27, 30, 45, 128, 135, 3 << 10, 5 << 10, 9 << 8, 15 << 8, 27 << 8, 1 << 16];
        let tunings = [DEVICE, DEVICE.with_device_int64(0)];
        for idx in 0..NTT_POOL_CNT {
            with_ntt_prime(idx, CheckTables { sizes: &sizes, tunings: &tunings });
        }
        let big = if cfg!(debug_assertions) { &[1usize << 17, 15 << 13][..] } else { &[1usize << 18, 15 << 14, 1 << 20][..] };
        with_ntt_prime(0, CheckTables { sizes: big, tunings: &[DEVICE] });
        // Force 2D grid dispatch (y > 1) in `roots_kernel32` via `device_group = 1`.
        with_ntt_prime(0, CheckTables { sizes: &[15 << 8, 1 << 17], tunings: &[DEVICE.with_device_group(1)] });

        // Running a GPU 30-bit product does not fetch from the CPU twiddle cache, handles pure-odd
        // (`core == 1`) and incrementally growing/shrinking cores across repeated calls in one process,
        // and rolls back `state.tables` cleanly if `Gpu::scoped` fails after `ensure_tables32`.
        let mut rng = StdRng::seed_from_u64(0x0932);
        gpu::release_buffers();
        let rollback_sizes = crate::size::ntt_sizes32(3000, 1500).unwrap();
        let (mutated, restored) = ok(gpu::tables32_rollback_check(&rollback_sizes, &DEVICE), "tables32 rollback from empty");
        assert!(mutated > 0 && restored, "expected state.tables rollback from empty cache (mutated={mutated}, restored={restored})");

        for len in [1usize, 2, 3, 5, 8, 14, 64, 512, 1000, 4500, 16] {
            let a: Vec<u64> = (0..len).map(|_| rng.gen()).collect();
            let b: Vec<u64> = (0..len).map(|_| rng.gen()).collect();
            let product = Product::new(len, len, &DEVICE).unwrap();
            let mut out = vec![0u64; product.out_len()];
            let mut scratch = vec![0u64; product.scratch_len()];
            let (fetched, ran) = (fetches(), gpu::PRODUCTS.get());
            let top = product.mul(&a, &b, &mut out, &mut scratch);
            assert_eq!(gpu::PRODUCTS.get(), ran + 1, "expected GPU product at len={len}");
            assert_eq!(fetches(), fetched, "GPU 30-bit product populated CPU twiddle cache at len={len}");
            out.push(top);
            assert_eq!(out, schoolbook(&a, &b)[..2 * len], "GPU 30-bit product mismatch at len={len}");
        }
        // Also verify rollback when upgrading already-cached tables to a larger size.
        let bigger_sizes = crate::size::ntt_sizes32(40_000, 20_000).unwrap();
        let (mutated2, restored2) = ok(gpu::tables32_rollback_check(&bigger_sizes, &DEVICE), "tables32 rollback on upgrade");
        assert!(mutated2 > 0 && restored2, "expected state.tables rollback on upgrade (mutated={mutated2}, restored={restored2})");
        // Verify pure odd `core == 1` transforms & convolutions on `ensure_table32` + `device_group = 1`.
        for &n in &[1usize, 3, 5, 9, 15] {
            let mut got = vec![0u32; n];
            let a: Vec<u64> = (0..n.min(4)).map(|_| rng.gen()).collect();
            let b: Vec<u64> = (0..n.min(4)).map(|_| rng.gen()).collect();
            ok(gpu::convolution::<P1>(&a, Some(&b), &mut got, &DEVICE.with_device_group(1)), "odd core=1 gpu conv");
            let mut want = vec![0u32; n];
            let mut tw_buf = vec![0u64; n];
            let tw = SliceNTTTwidles::<P1>::build(&mut tw_buf);
            let mut scr = vec![0u32; n];
            ntt_convolution32::<P1>(&a, &b, &mut want, &tw, &mut scr, &SERIAL);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g % P1::P, w % P1::P, "pure odd core=1 convolution mismatch at n={n}");
            }
        }
        for &n in &[1usize, 3, 9, 27] {
            let mut got = vec![0u32; n];
            let a: Vec<u64> = (0..n.min(4)).map(|_| rng.gen()).collect();
            let b: Vec<u64> = (0..n.min(4)).map(|_| rng.gen()).collect();
            ok(gpu::convolution::<P8>(&a, Some(&b), &mut got, &DEVICE.with_device_group(1)), "odd core=1 gpu conv P8");
            let mut want = vec![0u32; n];
            let mut tw_buf = vec![0u64; n];
            let tw = SliceNTTTwidles::<P8>::build(&mut tw_buf);
            let mut scr = vec![0u32; n];
            ntt_convolution32::<P8>(&a, &b, &mut want, &tw, &mut scr, &SERIAL);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g % P8::P, w % P8::P, "pure odd core=1 convolution P8 mismatch at n={n}");
            }
        }
    }

    // The 60-bit device arithmetic and butterflies against the CPU's, word for word, in both word
    // forms.
    fn arithmetic64_holds<Q: NTTPrime64>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
        let p = Q::P;
        const CASES: usize = 4096;
        fn any(rng: &mut StdRng) -> u64 {
            match rng.gen_range(0..8) {
                0 => 0,
                1 => u64::MAX,
                2 => 1u64 << rng.gen_range(0..64),
                3 => (1u64 << rng.gen_range(0..64)) - 1,
                _ => rng.gen(),
            }
        }
        let root = |rng: &mut StdRng| {
            let w = word(rng, p);
            [w, shoup64(w, p)]
        };
        type Want = fn([u64; 8], [[u64; 2]; 4]) -> [u64; 8];
        let mut ops: Vec<(u32, [u64; 8], Option<Want>)> = vec![
            (0, [0; 8], Some(|v, _| {
                let t = mul_wide64(v[0], v[1]);
                [t as u64, (t >> 64) as u64, 0, 0, 0, 0, 0, 0]
            })),
            (1, [0; 8], Some(|v, r| [mul_shoup64(v[0], r[0], Q::P), 0, 0, 0, 0, 0, 0, 0])),
            (3, [16, 0, 0, 0, 0, 0, 0, 0], Some(|v, _| [<u64 as Lanes64>::settled::<Q>(v[0]), 0, 0, 0, 0, 0, 0, 0])),
            (4, [16, 16, 0, 0, 0, 0, 0, 0], Some(|v, _| [point_on::<u64, Q>(v[0], v[1]), 0, 0, 0, 0, 0, 0, 0])),
            (5, [0; 8], Some(|v, _| [loaded64::<Q>(v[0], 4), loaded64::<Q>(v[0], 2), 0, 0, 0, 0, 0, 0])),
            (6, [0; 8], Some(|v, _| {
                let t = mul_wide64(v[0], Q::P);
                [t as u64, (t >> 64) as u64, 0, 0, 0, 0, 0, 0]
            })),
            (7, [0; 8], Some(|v, _| [v[0].wrapping_add(v[1]), v[0].wrapping_sub(v[1]), (v[0] < v[1]) as u64, 0, 0, 0, 0, 0])),
        ];
        let flies: [(u32, [u64; 8]); 32] = [
            (10, [14, 0, 0, 0, 0, 0, 0, 0]),
            (11, [16, 0, 0, 0, 0, 0, 0, 0]),
            (12, [12, 12, 0, 0, 0, 0, 0, 0]),
            (13, [16, 16, 0, 0, 0, 0, 0, 0]),
            (14, [4, 4, 4, 4, 0, 0, 0, 0]),
            (15, [16, 16, 16, 16, 0, 0, 0, 0]),
            (16, [8, 8, 0, 0, 0, 0, 0, 0]),
            (17, [16, 16, 0, 0, 0, 0, 0, 0]),
            (18, [4, 4, 0, 0, 0, 0, 0, 0]),
            (19, [16, 16, 0, 0, 0, 0, 0, 0]),
            (20, [4, 4, 0, 0, 0, 0, 0, 0]),
            (21, [4, 4, 4, 4, 0, 0, 0, 0]),
            (22, [4, 4, 4, 4, 0, 0, 0, 0]),
            (23, [4, 4, 0, 0, 0, 0, 0, 0]),
            (24, [16, 4, 0, 0, 0, 0, 0, 0]),
            (30, [12, 0, 0, 0, 0, 0, 0, 0]),
            (31, [12, 2, 2, 0, 0, 0, 0, 0]),
            (32, [16, 0, 0, 0, 0, 0, 0, 0]),
            (33, [12, 2, 2, 0, 0, 0, 0, 0]),
            (34, [4, 4, 4, 0, 0, 0, 0, 0]),
            (35, [4, 4, 4, 0, 0, 0, 0, 0]),
            (36, [8, 0, 0, 0, 0, 0, 0, 0]),
            (37, [8, 2, 2, 2, 2, 0, 0, 0]),
            (38, [16, 0, 0, 0, 0, 0, 0, 0]),
            (39, [8, 2, 2, 2, 2, 0, 0, 0]),
            (40, [4, 4, 4, 4, 4, 0, 0, 0]),
            (41, [4, 4, 4, 4, 4, 0, 0, 0]),
            (42, [4, 16, 16, 16, 16, 16, 16, 0]),
            (43, [4, 2, 2, 2, 2, 2, 2, 0]),
            (44, [16, 16, 16, 16, 16, 16, 16, 0]),
            (45, [4, 2, 2, 2, 2, 2, 2, 0]),
            (46, [4, 4, 4, 4, 4, 4, 4, 0]),
        ];
        ops.extend(flies.map(|(op, bounds)| (op, bounds, None)));
        for native in [false, true] {
            for &(op, bounds, want) in &ops {
                let mut cases = Vec::with_capacity(16 * CASES);
                let mut wants = Vec::with_capacity(8 * CASES);
                for _ in 0..CASES {
                    let v: [u64; 8] = std::array::from_fn(|i| if bounds[i] == 0 { any(&mut rng) } else { word(&mut rng, bounds[i] * p) });
                    let r: [[u64; 2]; 4] = std::array::from_fn(|_| root(&mut rng));
                    cases.extend(v);
                    cases.extend(r.iter().flatten());
                    wants.extend(match want {
                        Some(want) => want(v, r),
                        None => probe_butterfly64::<Q>(op, v, r),
                    });
                }
                let (got, was) = ok(gpu::probe64::<Q>(op, &cases, native), "the 60-bit probe");
                if native && !was {
                    println!("the 60-bit words as the device's 64-bit integers NOT checked: it has none");
                    break;
                }
                assert!(got == wants, "operation {op} mod {p}, native {native}: the words differ");
            }
            for k in [1u64, 2, 4, 8, 16] {
                let mut cases = Vec::with_capacity(16 * CASES);
                let mut wants = Vec::with_capacity(8 * CASES);
                for _ in 0..CASES {
                    let v = match (2 * k).checked_mul(p) {
                        Some(bound) => word(&mut rng, bound),
                        None => any(&mut rng),
                    };
                    cases.extend([v, k * p, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                    wants.extend([under(v, k * p), 0, 0, 0, 0, 0, 0, 0]);
                }
                let (got, was) = ok(gpu::probe64::<Q>(2, &cases, native), "the 60-bit probe");
                assert!(!native || was || got == wants);
                assert!(got == wants, "under {k}p mod {p}, native {native}: the words differ");
            }
        }
    }

    #[test]
    fn test_device64_arithmetic_matches_the_cpu() {
        if here("test_device64_arithmetic_matches_the_cpu") {
            each_prime64!(arithmetic64_holds, 0xa64);
        }
    }

    pub(super) const DEVICE64: Tuning = SERIAL
        .with_device_from(Some(0))
        .with_device_wide(Some(0))
        .with_device_layers64(2)
        .with_device_group64(256)
        .with_device_columns64(16)
        .with_device_native64(1)
        .with_device_trip64(27)
        .with_device_batch64(Some(1 << 10));

    fn transforms64_agree<Q: NTTPrime64>((sizes, tunings, seed): (&[usize], &[Tuning], u64)) {
        let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
        let p = Q::P;
        for t in tunings {
            for &n in sizes {
                let tw = dyn_ntt_table64::<Q>(n);
                for (inverse, takes) in [(false, 16), (false, 8), (false, loaded_under(n)), (true, 4)] {
                    let x: Vec<u64> = (0..n).map(|_| word(&mut rng, takes * p)).collect();
                    let (mut got, mut want) = (x.clone(), x);
                    if inverse {
                        transform64::<Q, NTTBackward>(&mut want, &tw, t, 16);
                        ok(gpu::transform64::<Q, NTTBackward>(&mut got, 16, t), "a 60-bit transform");
                    } else {
                        transform64::<Q, NTTForward>(&mut want, &tw, t, takes);
                        ok(gpu::transform64::<Q, NTTForward>(&mut got, takes, t), "a 60-bit transform");
                    }
                    assert!(got == want, "at {n} points mod {p}, backward {inverse}, from {takes}p, under {t:?}: the words differ");
                }
            }
        }
    }

    // The device's own tables against the CPU's, whole and split into rows.
    fn tables64_agree<Q: NTTPrime64>(sizes: &[usize]) {
        let p = Q::P;
        for &n in sizes {
            let tw = dyn_ntt_table64::<Q>(n);
            let (core, twists) = (1usize << n.trailing_zeros(), stage_twists64::<Q>(n));
            let odd = n / core;
            let mut want: Vec<[u64; 2]> = twists.concat();
            for block in 0..odd {
                want.extend_from_slice(&tw.core(block)[..core]);
            }
            let (got, t0, _) = ok(gpu::table64::<Q>(n, None, &DEVICE64), "a 60-bit table");
            assert!(t0 == twists.iter().map(|level| level.len()).sum::<usize>() && got == want, "{n} points' table mod {p}");
            for most in [n / 2, n / odd, n / odd / 4, n / 3, n / 5, n / 7] {
                let (got, t0, split) = ok(gpu::table64::<Q>(n, Some((most, None)), &DEVICE64), "a 60-bit column table");
                let split = split.unwrap();
                let mut want: Vec<[u64; 2]> = twists.iter().take(split.d).flatten().copied().collect();
                assert!(t0 == want.len(), "{n} points' columns mod {p} under {split:?}: their twists");
                for block in 0..odd {
                    want.extend_from_slice(&tw.core(block)[..1 << split.dc]);
                }
                assert!(got == want, "{n} points' columns mod {p} under {split:?}");
                for r in 0..split.rows {
                    let (got, t0, _) = ok(gpu::table64::<Q>(n, Some((most, Some(r))), &DEVICE64), "a 60-bit row table");
                    let mut want = Vec::new();
                    if split.d < twists.len() {
                        for level in &twists[split.d..] {
                            let share = level.len() / split.rows;
                            want.extend_from_slice(&level[r * share..(r + 1) * share]);
                        }
                        assert!(t0 == want.len());
                        let blocks = odd / split.rows;
                        for block in r * blocks..(r + 1) * blocks {
                            want.extend_from_slice(&tw.core(block)[..core]);
                        }
                    } else {
                        let per = split.rows / odd;
                        let (roots, at) = (tw.core(r / per), r % per);
                        want.push(roots[0]);
                        let mut m = 1;
                        while m < split.len {
                            let from = (m << split.dc) + at * m;
                            want.extend_from_slice(&roots[from..from + m]);
                            m *= 2;
                        }
                        assert!(t0 == 0);
                    }
                    assert!(got == want, "{n} points' row {r} mod {p} under {split:?}");
                }
            }
        }
    }

    #[test]
    fn test_device64_tables_are_the_cpus() {
        if !here("test_device64_tables_are_the_cpus") {
            return;
        }
        let sizes = [1 << 12, 3 << 10, 5 << 9, 7 << 9, 9 << 8, 15 << 8, 21 << 7, 25 << 7, 27 << 7, 45 << 6, 135 << 5];
        each_prime64!(tables64_agree, &sizes);
        tables64_agree::<Q2>(&[1 << 20, 135 << 13]);
    }

    // Which kinds of 60-bit pass the tests' sizes and tunings reach.
    fn reached64(cases: &[(usize, Tuning)]) -> ([bool; 8], bool) {
        let mut seen = [false; 8];
        let mut native = false;
        for (n, t) in cases {
            let Some((trips, passes, words)) = gpu::passes64(*n, t) else { continue };
            native |= words;
            let steps = steps64(*n, 16, false, t);
            let stages = steps.iter().filter(|s| matches!(s, Step64::Stage { .. })).count();
            for (range, _, _, shape) in &passes {
                match shape {
                    None => seen[0] = true,
                    Some(true) => seen[1] = true,
                    Some(false) => seen[2] = true,
                }
                let top8 = steps[stages + range.start..stages + range.end].iter().any(|s| matches!(s, Step64::Top8 { .. }));
                seen[3] |= shape.is_some() && top8 && t.device_layers64() == 2;
            }
            for points in trips {
                seen[4] |= points % 3 == 0;
                seen[5] |= points % 5 == 0;
                seen[6] |= points % 7 == 0;
                seen[7] |= ![3, 5, 7].contains(&points);
            }
        }
        (seen, native)
    }

    #[test]
    fn test_device64_transforms_match() {
        if !here("test_device64_transforms_match") {
            return;
        }
        let shapes = [
            DEVICE64,
            DEVICE64.with_device_layers64(3),
            DEVICE64.with_device_layers64(4),
            DEVICE64.with_device_columns64(1),
            DEVICE64.with_device_columns64(256),
            DEVICE64.with_device_group64(1),
            DEVICE64.with_device_group64(2),
            DEVICE64.with_device_native64(0),
            DEVICE64.with_device_trip64(7),
            DEVICE64.with_device_trip64(135),
            DEVICE64.with_top8_min(Some(8)),
            DEVICE64.with_top8_min(None),
        ];
        let small = sizes64(2000);
        let large = [1usize << 14, 1 << 15, 1 << 17, 3 << 14, 5 << 13, 7 << 13, 9 << 12, 15 << 12, 21 << 11, 25 << 11, 27 << 11, 45 << 10, 135 << 9];
        let longest = [1usize << 20, 15 << 16];
        let mut cases: Vec<(usize, Tuning)> = small.iter().map(|&n| (n, DEVICE64)).collect();
        cases.extend(large.iter().flat_map(|&n| shapes.iter().map(move |&t| (n, t))));
        let (seen, native) = reached64(&cases);
        assert!(seen == [true; 8], "the sizes reach every kind of pass: {seen:?}");
        if !native {
            println!("the 60-bit words as the device's 64-bit integers NOT checked: it has none");
        }
        each_prime64!(transforms64_agree, (&small, &[DEVICE64], 0x7064));
        transforms64_agree::<Q1>((&large, &shapes, 0x7065));
        transforms64_agree::<Q2>((&longest, &[DEVICE64], 0x7066));
    }

    // The device's 60-bit convolutions and squares against the CPU's, word for word.
    fn convolutions64_agree<Q: NTTPrime64>((sizes, tunings, seed): (&[usize], &[Tuning], u64)) {
        let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
        for t in tunings {
            for &n in sizes {
                let tw = dyn_ntt_table64::<Q>(n);
                let lengths = [(n, n), (n / 2 + 1, n.div_ceil(3)), (1, n), (rng.gen_range(1..=n), rng.gen_range(1..=n))];
                for (la, lb) in lengths {
                    let a: Vec<u64> = (0..la).map(|_| rng.gen()).collect();
                    let b: Vec<u64> = (0..lb).map(|_| rng.gen()).collect();
                    let (mut want, mut scratch, mut got) = (vec![0u64; n], vec![0u64; n], vec![u64::MAX; n]);
                    ntt_convolution64::<Q>(&a, &b, &mut want, &tw, &mut scratch, t);
                    ok(gpu::convolution64::<Q>(&a, Some(&b), &mut got, t), "a 60-bit convolution");
                    assert!(got == want, "a convolution of {la} by {lb} limbs at {n} points mod {}, under {t:?}: the words differ", Q::P);
                    ntt_sqr_convolution64::<Q>(&a, &mut want, &tw, t);
                    ok(gpu::convolution64::<Q>(&a, None, &mut got, t), "a 60-bit square");
                    assert!(got == want, "a square of {la} limbs at {n} points mod {}, under {t:?}: the words differ", Q::P);
                }
            }
        }
    }

    #[test]
    fn test_device64_convolutions_match() {
        if !here("test_device64_convolutions_match") {
            return;
        }
        let small = sizes64(2000);
        let large = [1usize << 14, 1 << 15, 3 << 14, 5 << 13, 7 << 13, 9 << 12, 15 << 12, 21 << 11, 25 << 11, 27 << 11, 45 << 10, 135 << 9];
        let shapes = [DEVICE64, DEVICE64.with_device_layers64(3), DEVICE64.with_device_columns64(1), DEVICE64.with_device_group64(1), DEVICE64.with_device_native64(0)];
        let mut seen = [false; 6];
        for (n, t) in small.iter().map(|&n| (n, DEVICE64)).chain(large.iter().flat_map(|&n| shapes.iter().map(move |&t| (n, t)))) {
            let Some((trips, passes, _)) = gpu::passes64(n, &t) else { continue };
            let fused = passes.last().is_some_and(|pass| pass.3 == Some(false));
            seen[0] |= fused;
            seen[1] |= !fused && n >= 2;
            seen[2] |= !trips.is_empty();
            seen[3] |= trips.is_empty() && passes.len() > fused as usize && passes[0].3 == Some(true);
            seen[4] |= trips.is_empty() && passes.len() > fused as usize && passes[0].3.is_none();
            seen[5] |= trips.is_empty() && passes.len() == 1 && fused;
        }
        assert!(seen == [true; 6], "the sizes reach every kind of load and product: {seen:?}");
        each_prime64!(convolutions64_agree, (&small, &[DEVICE64], 0xc064));
        convolutions64_agree::<Q1>((&large, &shapes, 0xc065));
        convolutions64_agree::<Q3>((&[1 << 20, 27 << 15], &[DEVICE64], 0xc066));
    }

    pub(super) fn device64_limbs(a: &[u64], b: Option<&[u64]>, t: &Tuning) -> Vec<u64> {
        device64_limbs_in(a, b, t, 6)
    }

    // With `words` n words of scratch.
    pub(super) fn device64_limbs_in(a: &[u64], b: Option<&[u64]>, t: &Tuning, words: usize) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let len = a.len() + lb - 1;
        let n = ntt_size64(len, a.len().min(lb)).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
        let mut scratch = vec![0x5ca7_c4ed_5ca7_c4edu64; words * n];
        ok(gpu::product64(n, a, b, Out::Split([&mut lo, &mut mid, &mut hi]), &mut scratch, t), "a 60-bit product");
        carried(&lo, &mid, &hi)
    }

    fn wide_limbs(a: &[u64], b: Option<&[u64]>) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let n = ntt_size64(a.len() + lb - 1, a.len().min(lb)).unwrap();
        product_limbs(a, b, Some(&Plan::Wide(n)), &SERIAL)
    }

    // The device's 60-bit products against schoolbook, the CPU's and the device's 30-bit tier.
    #[test]
    fn test_device64_products_match() {
        if !here("test_device64_products_match") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x9c64);
        for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
            let limb = edge_limb;
            let ones = round % 4 == 3;
            let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let t = [DEVICE64, DEVICE64.with_device_layers64(3), DEVICE64.with_device_native64(0), DEVICE64.with_device_group64(1)][round % 4];
            assert!(device64_limbs(&a, Some(&b), &t) == schoolbook(&a, &b), "{la} by {lb} limbs, {t:?}");
            assert!(device64_limbs(&a, None, &t) == schoolbook(&a, &a), "{la} limbs squared, {t:?}");
            assert!(product_limbs(&a, Some(&b), None, &t) == schoolbook(&a, &b), "{la} by {lb} limbs through ntt_product");
            // A plan with its tables lent, of the pool's primes or the 60-bit ones, goes to the device
            // as any other.
            for t in [t, t.with_wide(Some(0))] {
                let ran = gpu::PRODUCTS.get();
                assert!(lent_product_limbs(&a, Some(&b), &t) == schoolbook(&a, &b)[..la + lb], "{la} by {lb} limbs on a plan with lent tables, {t:?}");
                assert!(gpu::PRODUCTS.get() == ran + 1, "a product on a plan with lent tables did not reach the device, {t:?}");
                shorter_on_the_device(&a, &b, &t);
            }
        }
        let lens: &[usize] = if cfg!(debug_assertions) { &[1 << 11, 3000] } else { &[1 << 14, 3 << 14, 5 << 14, 100_000, 1 << 18] };
        for &l in lens {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 7).map(|_| rng.gen()).collect());
            let want = wide_limbs(&a, Some(&b));
            assert!(device64_limbs(&a, Some(&b), &DEVICE64) == want, "{l} by {} limbs", b.len());
            assert!(device64_limbs(&a, None, &DEVICE64) == wide_limbs(&a, None), "{l} limbs squared");
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_device_wide(None)) == want, "the 30-bit tier on the device");
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_device_wide(Some(0))) == want, "the 60-bit tier on the device");
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_wide(Some(0)).with_device_wide(Some(0))) == want, "the 60-bit tier on both");
        }
    }

    #[test]
    fn test_a_declined_product64_runs_on_the_cpu() {
        let mut rng = StdRng::seed_from_u64(0xdec64);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..300).map(|_| rng.gen()).collect(), (0..200).map(|_| rng.gen()).collect());
        gpu::DECLINE.set(true);
        let got = [product_limbs(&a, Some(&b), None, &DEVICE64), product_limbs(&a, None, None, &DEVICE64)];
        // On a plan of the 60-bit tier with lent tables the CPU runs it on those.
        let wide = DEVICE64.with_wide(Some(0));
        let (fetched, ran) = (fetches(), gpu::PRODUCTS.get());
        let lent = [lent_product_limbs(&a, Some(&b), &wide), lent_product_limbs(&a, None, &wide)];
        let stayed = fetches() == fetched && gpu::PRODUCTS.get() == ran;
        gpu::DECLINE.set(false);
        assert!(got == [schoolbook(&a, &b), schoolbook(&a, &a)], "a declined product");
        assert!(lent == [&schoolbook(&a, &b)[..500], &schoolbook(&a, &a)[..600]] && stayed, "a declined product on lent 60-bit tables");
    }

    // Products held as rows (small `device_chunk64`) and out of core (small `device_memory64`) against
    // the CPU's limbs.
    #[test]
    fn test_device64_rows_match() {
        if !here("test_device64_rows_match") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x6064);
        for l in [2048usize, 4096, 1500, 1580, 1780, 2100] {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 9).map(|_| rng.gen()).collect());
            let n = ntt_size64(a.len() + b.len() - 1, b.len()).unwrap();
            let (want, square) = (wide_limbs(&a, Some(&b)), wide_limbs(&a, None));
            let mut shapes = Vec::new();
            for rows in [2, 16, 135, n / 16] {
                for batch in [1, 4, usize::MAX] {
                    shapes.push(DEVICE64.with_device_chunk64(Some(n / rows)).with_device_batch64(Some(batch)));
                }
            }
            for row in [n / 4, 256, 16] {
                shapes.push(DEVICE64.with_device_memory64(Some(64 * row)));
            }
            for t in &shapes {
                assert!(device64_limbs(&a, Some(&b), t) == want, "{l} by {} limbs at {n} points, {t:?}", b.len());
                assert!(device64_limbs(&a, None, t) == square, "{l} limbs squared at {n} points, {t:?}");
            }
            for row in [n / 4, 16] {
                let t = DEVICE64.with_device_memory64(Some(64 * row));
                assert!(device64_limbs_in(&a, Some(&b), &t, 4) == want, "{l} by {} limbs at {n} points in 4n words, {t:?}", b.len());
            }
        }
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..3000).map(|_| rng.gen()).collect(), (0..40).map(|_| rng.gen()).collect());
        let want = wide_limbs(&a, Some(&b));
        for rows in [2, 16] {
            let t = DEVICE64.with_device_chunk64(Some(4096 / rows));
            assert!(device64_limbs(&a, Some(&b), &t) == want, "3000 by 40 limbs, {t:?}");
            assert!(device64_limbs(&a, Some(&b), &t.with_device_memory64(Some(64 * 4096 / rows))) == want, "3000 by 40 limbs out of core, {t:?}");
        }
        use gpu::reached64::*;
        let seen = gpu::REACHED64.get();
        assert!(seen & (THREE | ONE_OUT | ROW0 | FIRST | NONE) == THREE | ONE_OUT | ROW0 | FIRST | NONE, "the sizes reach {seen:#b} of a split product's ways");
    }

    // Out of core on halved pieces at mixed sizes, in 6n and 4n words of scratch.
    #[test]
    fn test_device64_halved_pieces_match() {
        if !here("test_device64_halved_pieces_match") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x4a1f);
        for (la, lb) in [(1780, None), (3000, Some(40)), (2100, Some(2100))] {
            let a: Vec<u64> = (0..la).map(|_| rng.gen()).collect();
            let b: Option<Vec<u64>> = lb.map(|lb| (0..lb).map(|_| rng.gen()).collect());
            let b = b.as_deref();
            let want = wide_limbs(&a, b);
            // Decision Gate #4 Option 4A: `wide` (60-bit plan) holds `Mode64::Out` (`>= 4*n` mul /
            // `3*n` sqr), while serial `Plan::Pool` (`DEVICE64`) skips `Mode64::Out` when scratch
            // is shorter and falls back cleanly to CPU.
            gpu::OOM64.set(u32::MAX);
            let got = product_limbs(&a, b, None, &DEVICE64.with_wide(Some(0)));
            let ways = u32::MAX - gpu::OOM64.get();
            gpu::OOM64.set(0);
            assert!(got == want, "{la} by {lb:?} limbs, every way out of memory, on the CPU");
            assert!(ways >= 3 + 4, "{la} by {lb:?} limbs: {ways} ways of holding it");
            gpu::OOM64.set(u32::MAX);
            let got_serial = product_limbs(&a, b, None, &DEVICE64);
            let serial_ways = u32::MAX - gpu::OOM64.get();
            gpu::OOM64.set(0);
            assert!(got_serial == want, "{la} by {lb:?} limbs serial Plan::Pool OOM fallback");
            assert!(serial_ways == 3 || serial_ways == ways, "{la} by {lb:?} limbs: unexpected serial ways {serial_ways}");
            for words in [6, 4] {
                let mut last = usize::MAX;
                for failures in 3..ways {
                    gpu::OOM64.set(failures);
                    let got = device64_limbs_in(&a, b, &DEVICE64, words);
                    let piece = gpu::PIECE64.get();
                    assert!(gpu::OOM64.get() == 0 && got == want, "{la} by {lb:?} limbs in {words}n words, out of core on pieces of {piece} points");
                    assert!(piece < last, "{la} by {lb:?} limbs: pieces of {piece} points after {last}");
                    last = piece;
                }
            }
        }
    }

    // Out of memory on each way in turn, a product is held the next way; past them all it is declined
    // and runs on the CPU.
    #[test]
    fn test_device64_out_of_memory_steps_down() {
        if !here("test_device64_out_of_memory_steps_down") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x00e4);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..3000).map(|_| rng.gen()).collect(), (0..2000).map(|_| rng.gen()).collect());
        let want = wide_limbs(&a, Some(&b));
        // Pooled and wide plans hold `Mode64::Out` (`3 + 7` ways); serial `Plan::Pool` (`DEVICE64`)
        // skips `Mode64::Out` (`3` ways) and falls back cleanly to CPU (Decision Gate #4 Option 4A).
        for t in [DEVICE64.with_pool_from(Some(0)), DEVICE64.with_wide(Some(0))] {
            gpu::OOM64.set(u32::MAX);
            let got = product_limbs(&a, Some(&b), None, &t);
            let ways = u32::MAX - gpu::OOM64.get();
            gpu::OOM64.set(0);
            assert!(got == want, "a product every way ran out of memory on, on the CPU, {t:?}");
            assert!(ways == 3 + 7, "{ways} ways of holding the product, where three and seven out of core were, {t:?}");
        }
        gpu::OOM64.set(u32::MAX);
        let got_serial = product_limbs(&a, Some(&b), None, &DEVICE64);
        let serial_ways = u32::MAX - gpu::OOM64.get();
        gpu::OOM64.set(0);
        assert!(got_serial == want, "serial Plan::Pool OOM fallback to CPU");
        assert_eq!(serial_ways, 3, "serial Plan::Pool with short scratch should try the 3 VRAM ways and skip Mode64::Out");
        let ways = 3 + 7;
        for failures in 0..ways {
            gpu::OOM64.set(failures);
            let got = device64_limbs(&a, Some(&b), &DEVICE64);
            assert!(gpu::OOM64.get() == 0 && got == want, "after {failures} ways ran out of memory");
            if failures >= 3 {
                let piece = gpu::PIECE64.get();
                assert!(piece == 5120 >> (failures - 3), "out of core after {failures} ways on pieces of {piece} points");
            }
        }
        assert!(gpu::REACHED64.get() & gpu::reached64::WHOLE_ROW != 0, "no row was the whole transform");
    }

    const DEVICE_BOTH: Tuning = DEVICE64.with_device_layers(4).with_device_group(256).with_device_columns(32).with_device_int64(1);

    // A device spectrum's words against the CPU's: word for word, or by residue and range under the
    // rounded policy.
    fn spectrum_words_match(plan: &SpectrumPlan, device: &Spectrum, cpu: &Spectrum, what: &str) {
        let got = device.device_bytes();
        let want: Vec<u8> = cpu.words().iter().flat_map(|word| word.to_le_bytes()).take(got.len()).collect();
        let (primes, sizes) = (crate::spectrum::plan_primes(plan), crate::spectrum::plan_sizes(plan));
        let pool = primes[0] < 1 << 32;
        if !pool || !<Red as Reduce>::ROUNDED {
            assert!(got == want, "{what}: the device's words are not the CPU's, {primes:?} at {sizes:?}");
            return;
        }
        let (mut got, mut want) = (got.as_chunks::<4>().0.iter(), want.as_chunks::<4>().0.iter());
        for (&p, &n) in primes.iter().zip(&sizes) {
            for (&g, &w) in got.by_ref().take(n).zip(want.by_ref().take(n)) {
                let (g, w) = (u32::from_le_bytes(g) as u64, u32::from_le_bytes(w) as u64);
                assert!(g < 2 * p && w < 2 * p && g % p == w % p, "{what}: {g} on the device and {w} on the CPU mod {p}");
            }
        }
    }

    // GPU spectra against a CPU plan's of the same primes and sizes.
    #[test]
    fn test_device_spectra_match_the_cpu() {
        gpu::NO_DEVICE.set(true);
        assert!(matches!(SpectrumPlan::gpu32(64, Bound::Terms(64), &DEVICE_BOTH), Err(NttError::NoDevice)));
        assert!(matches!(SpectrumPlan::gpu64(64, Bound::Terms(64), &DEVICE_BOTH), Err(NttError::NoDevice)));
        gpu::NO_DEVICE.set(false);
        if !here("test_device_spectra_match_the_cpu") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xde55);
        let bound = Bound::Signed(176);
        let lens = [1usize, 2, 5, 12, 47, 100, 300, 7 << 4, 21 << 3, 25 << 3, 27 << 3, 45 << 2, 135, 9 << 5, 3000, (1 << 13) + 5];
        for (round, &len) in lens.iter().enumerate() {
            let t = [DEVICE_BOTH, DEVICE_BOTH.with_twist_run(1024), DEVICE_BOTH.with_twist_run(16), DEVICE_BOTH.with_device_native64(0)][round % 4];
            let small = round % 2 == 1;
            let cap = (len / 2).max(1);
            let x: Vec<Vec<u64>> = (0..3).map(|_| (0..rng.gen_range(1..=cap)).map(|_| if small { rng.gen::<u64>() >> 24 } else { rng.gen() }).collect()).collect();
            let outputs: Vec<Vec<BatchTerm>> = (0..3)
                .map(|_| {
                    (0..4)
                        .filter_map(|_| {
                            let (a, b) = (rng.gen_range(0..3), rng.gen_range(0..3));
                            let room = len.checked_sub(x[a].len() + x[b].len() - 1)?;
                            let rho = if small { rng.gen_range(0..=63) } else { rng.gen_range(0..=40) };
                            Some(BatchTerm { a, b, shift: 64 * rng.gen_range(0..=room) as u64 + rho, minus: rng.gen() })
                        })
                        .collect()
                })
                .collect();
            let want: Vec<Vec<[u64; 3]>> = outputs.iter().map(|terms| batch_sums(&x, terms, len).iter().map(|c| [c[0], c[1], c[2]]).collect()).collect();
            for (on, off) in [(SpectrumPlan::gpu32(len, bound, &t), SpectrumPlan::cpu32(len, bound, &t)), (SpectrumPlan::gpu64(len, bound, &t), SpectrumPlan::cpu64(len, bound, &t))] {
                let (on, off) = (on.unwrap(), off.unwrap());
                let got = run_batch(&on, &x, &outputs, len);
                assert!(got == want, "a batch at {len} points on the device, {:?}, {outputs:?}", crate::spectrum::plan_primes(&on));
                assert!(got == run_batch(&off, &x, &outputs, len));
                assert!(run_batch_as(&on, &x, &outputs, len, true) == want, "a fused batch at {len} points on the device, {:?}, {outputs:?}", crate::spectrum::plan_primes(&on));
            }
        }

        for (len, pool) in [(5000usize, true), (5000, false), (15 << 9, true), (45 << 7, false), (1 << 14, true)] {
            let (x, y, z): (Vec<u64>, Vec<u64>, Vec<u64>) = ((0..len / 3).map(|_| rng.gen::<u64>() >> 8).collect(), (0..len / 4).map(|_| rng.gen::<u64>() >> 8).collect(), (0..len / 10).map(|_| rng.gen::<u64>() >> 8).collect());
            let (bound, cpu) = (Bound::Bits(176), SERIAL.with_load_top_from(None));
            let (on, off) = match pool {
                true => (SpectrumPlan::gpu32(len, bound, &DEVICE_BOTH), SpectrumPlan::cpu32(len, bound, &cpu)),
                false => (SpectrumPlan::gpu64(len, bound, &DEVICE_BOTH), SpectrumPlan::cpu64(len, bound, &cpu)),
            };
            let (on, off) = (on.unwrap(), off.unwrap());
            let w = off.spectrum_len();
            let mut host = vec![0u64; 5 * w];
            let mut parts = host.chunks_exact_mut(w);
            let mut stores: Vec<DeviceStorage> = (0..5).map(|_| on.device_storage().unwrap()).collect();
            let [ds0, ds1, ds2, ds3, ds4] = &mut stores[..] else { unreachable!() };
            let (dx, cx) = (on.forward(&x, ds0), off.forward(&x, parts.next().unwrap()));
            spectrum_words_match(&on, &dx, &cx, "a forward transform");
            let (dy, cy) = (on.forward(&y, ds1), off.forward(&y, parts.next().unwrap()));
            let (dz, cz) = (on.forward(&z, ds2), off.forward(&z, parts.next().unwrap()));
            let (mut dacc, mut cacc) = (on.zeroed(ds3), off.zeroed(parts.next().unwrap()));
            dacc.mul_add_shifted(&dx, &dy, 64 * 9 + 13, Sign::Minus);
            cacc.mul_add_shifted(&cx, &cy, 64 * 9 + 13, Sign::Minus);
            spectrum_words_match(&on, &dacc, &cacc, "a shifted term");
            dacc.mul_add(&dy, &dz);
            cacc.mul_add(&cy, &cz);
            spectrum_words_match(&on, &dacc, &cacc, "a term added");
            {
                // Fused on the device: the same words as the CPU's fused terms, and as its own one at a time.
                let fused = [(&dx, &dy, 64 * 3 + 5, Sign::Minus), (&dy, &dz, 0, Sign::Plus), (&dz, &dx, 64 * 7, Sign::Plus), (&dx, &dx, 40, Sign::Minus)];
                let cfused = [(&cx, &cy, 64 * 3 + 5, Sign::Minus), (&cy, &cz, 0, Sign::Plus), (&cz, &cx, 64 * 7, Sign::Plus), (&cx, &cx, 40, Sign::Minus)];
                let (mut s5, mut s6) = (on.device_storage().unwrap(), on.device_storage().unwrap());
                let (mut df, mut ds) = (on.zeroed(&mut s5), on.zeroed(&mut s6));
                let mut cbuf = vec![0u64; w];
                let mut cf = off.zeroed(&mut cbuf);
                df.mul_add_terms(&fused);
                cf.mul_add_terms(&cfused);
                for &(a, b, shift, sign) in &fused {
                    ds.mul_add_shifted(a, b, shift, sign);
                }
                spectrum_words_match(&on, &df, &cf, "fused terms");
                assert!(df.device_bytes() == ds.device_bytes(), "fused terms on the device are not its terms one at a time");
                // Room for one operand pair at a time: a pass per term, the first alone fresh.
                gpu::TERMS_CAP.set(6);
                let mut s7 = on.device_storage().unwrap();
                let mut dc = on.zeroed(&mut s7);
                dc.mul_add_terms(&fused);
                gpu::TERMS_CAP.set(usize::MAX);
                assert!(dc.device_bytes() == ds.device_bytes(), "fused terms split across passes");
                // COR-08: limit 5 cannot fuse a twisted 2-operand term (needs 6 bindings), so it
                // falls back to single-term dispatches while fusing 1-operand and untwisted terms.
                gpu::TERMS_CAP.set(5);
                let mut s8 = on.device_storage().unwrap();
                let mut d5 = on.zeroed(&mut s8);
                d5.mul_add_terms(&fused);
                gpu::TERMS_CAP.set(usize::MAX);
                assert!(d5.device_bytes() == ds.device_bytes(), "fused terms split with single fallback at limit 5");
                // COR-01: accumulating into a `forward()` spectrum (not `zeroed()`), single & fused,
                // including under `TERMS_CAP = 5` (`TermsChunk::Single { wide: true }`).
                let (mut s9, mut s10, mut s11, mut s12) = (on.device_storage().unwrap(), on.device_storage().unwrap(), on.device_storage().unwrap(), on.device_storage().unwrap());
                let (mut df_fwd, mut ds_fwd, mut dm_fwd, mut d5_fwd) = (on.forward(&x, &mut s9), on.forward(&x, &mut s10), on.forward(&x, &mut s11), on.forward(&x, &mut s12));
                let (mut cf_buf, mut cs_buf, mut cm_buf) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
                let (mut cf_fwd, mut cs_fwd, mut cm_fwd) = (off.forward(&x, &mut cf_buf), off.forward(&x, &mut cs_buf), off.forward(&x, &mut cm_buf));
                df_fwd.mul_add_terms(&fused);
                cf_fwd.mul_add_terms(&cfused);
                for &(a, b, shift, sign) in &fused {
                    ds_fwd.mul_add_shifted(a, b, shift, sign);
                }
                for &(a, b, shift, sign) in &cfused {
                    cs_fwd.mul_add_shifted(a, b, shift, sign);
                }
                dm_fwd.mul_add_shifted(&dx, &dy, 64 * 3 + 5, Sign::Minus);
                cm_fwd.mul_add_shifted(&cx, &cy, 64 * 3 + 5, Sign::Minus);
                gpu::TERMS_CAP.set(5);
                d5_fwd.mul_add_terms(&fused);
                gpu::TERMS_CAP.set(usize::MAX);
                spectrum_words_match(&on, &df_fwd, &cf_fwd, "fused terms into forward");
                spectrum_words_match(&on, &ds_fwd, &cs_fwd, "single terms into forward");
                spectrum_words_match(&on, &dm_fwd, &cm_fwd, "minus term into forward");
                assert!(df_fwd.device_bytes() == ds_fwd.device_bytes(), "fused vs single into forward on device");
                assert!(d5_fwd.device_bytes() == ds_fwd.device_bytes(), "fused single-fallback wide into forward at limit 5");
            }
            let (mut dprod, mut cprod) = (on.forward(&z, ds4), off.forward(&z, parts.next().unwrap()));
            dprod.mul_assign(&dy);
            cprod.mul_assign(&cy);
            spectrum_words_match(&on, &dprod, &cprod, "a pointwise product");
            dprod.square();
            cprod.square();
            spectrum_words_match(&on, &dprod, &cprod, "a square");
            assert!(2 * (y.len() + z.len() - 1) - 1 + z.len() - 1 <= len);
            dacc.mul_add(&dprod, &dz);
            cacc.mul_add(&cprod, &cz);
            assert!(band(&on, dacc, 0, len) == band(&off, cacc, 0, len), "a sum of terms at {len} points, pool {pool}");
        }

        for (s, pool) in [(100usize, true), (257, false), (1500, true), (1500, false)] {
            let (x, y): (Vec<u64>, Vec<u64>) = ((0..2 * s - 1).map(|_| rng.gen()).collect(), (0..s).map(|_| rng.gen()).collect());
            let (len, bound) = (2 * s + 1, Bound::Terms(s as u64));
            let (on, off) = match pool {
                true => (SpectrumPlan::gpu32(len, bound, &DEVICE_BOTH), SpectrumPlan::cpu32(len, bound, &SERIAL)),
                false => (SpectrumPlan::gpu64(len, bound, &DEVICE_BOTH), SpectrumPlan::cpu64(len, bound, &SERIAL)),
            };
            let (on, off) = (on.unwrap(), off.unwrap());
            let (mut a, mut b, mut c) = (on.device_storage().unwrap(), on.device_storage().unwrap(), on.device_storage().unwrap());
            let mut sum = on.zeroed(&mut c);
            sum.mul_add(&on.forward(&x, &mut a), &on.forward(&y, &mut b));
            let got = band(&on, sum, s - 3, s + 2);
            let w = off.spectrum_len();
            let (mut a, mut b, mut c) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let mut sum = off.zeroed(&mut c);
            sum.mul_add(&off.forward(&x, &mut a), &off.forward(&y, &mut b));
            assert!(got == band(&off, sum, s - 3, s + 2), "the middle band of {} by {s} limbs on the device, pool {pool}", 2 * s - 1);
        }

        // COR-01 + COR-04 GPU: trigger Scale32, Scale64 (both native u64 and u32-pair WGSL),
        // fresh-fold accumulation (`deg > DEG_CAP`), and `WIDE` under u32-pair WGSL.
        for (pool, t, label) in [
            (true, DEVICE_BOTH, "gpu32"),
            (false, DEVICE_BOTH, "gpu64-native"),
            (false, DEVICE_BOTH.with_device_native64(0), "gpu64-pairs"),
        ] {
            let bound = Bound::Bits(128);
            let on = if pool { SpectrumPlan::gpu32(8, bound, &t) } else { SpectrumPlan::gpu64(8, bound, &t) }.unwrap();
            let off = if pool { SpectrumPlan::cpu32(8, bound, &SERIAL) } else { SpectrumPlan::cpu64(8, bound, &SERIAL) }.unwrap();
            let (mut sa, mut sb, mut sc, mut sd, mut se) = (
                on.device_storage().unwrap(),
                on.device_storage().unwrap(),
                on.device_storage().unwrap(),
                on.device_storage().unwrap(),
                on.device_storage().unwrap(),
            );
            let mut a = on.forward(&[1], &mut sa);
            let one = on.forward(&[1], &mut sb);
            let val = on.forward(&[0x1234_5678_9abc_def0, 42], &mut sc);
            for _ in 0..30 {
                a.square();
            }
            // At `a.deg == DEG_CAP`: accumulating `a * one` (single & fused) exercises GPU fresh-fold (`into = 0`).
            let mut acc_s = on.zeroed(&mut sd);
            acc_s.mul_add(&a, &one);
            let (lo, mid, hi) = band(&on, acc_s, 0, 8);
            assert_eq!((lo[0], mid[0], hi[0]), (1, 0, 0), "GPU fresh-fold mul_add ({label})");
            let mut acc_t = on.zeroed(&mut se);
            acc_t.mul_add_terms(&[(&a, &one, 0, Sign::Plus), (&val, &one, 0, Sign::Plus)]);
            let (lo, mid, hi) = band(&on, acc_t, 0, 8);
            assert_eq!((lo[0], mid[0], hi[0]), (0x1234_5678_9abc_def1, 0, 0), "GPU fresh-fold mul_add_terms ({label})");
            assert_eq!((lo[1], mid[1], hi[1]), (42, 0, 0), "GPU fresh-fold mul_add_terms limb 1 ({label})");
            // Pointwise `mul_assign` and `square` past `DEG_CAP` exercise `Scale32`/`Scale64`.
            a.mul_assign(&val);
            a.mul_assign(&one);
            a.square();
            let (lo, mid, hi) = band(&on, a, 0, 8);
            let want = coefficient_sums(&[0x1234_5678_9abc_def0, 42], &[0x1234_5678_9abc_def0, 42], None);
            for k in 0..8 {
                let w = want.get(k).copied().unwrap_or([0; 3]);
                assert_eq!([lo[k], mid[k], hi[k]], w, "GPU Scale renormalization ({label}) k={k}");
            }
            // COR-01 `WIDE` into `forward(&x)` under both native and pairs WGSL.
            let (mut sf, mut sg) = (on.device_storage().unwrap(), on.device_storage().unwrap());
            let mut df = on.forward(&[0xdead_beef_cafe_babe, 7], &mut sf);
            let mut dg = on.forward(&[0xdead_beef_cafe_babe, 7], &mut sg);
            let w = off.spectrum_len();
            let (mut cb, mut cv, mut c1) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let mut cf = off.forward(&[0xdead_beef_cafe_babe, 7], &mut cb);
            let cv_s = off.forward(&[0x1234_5678_9abc_def0, 42], &mut cv);
            let c1_s = off.forward(&[1], &mut c1);
            df.mul_add_shifted(&val, &one, 64, Sign::Minus);
            dg.mul_add_terms(&[(&val, &one, 64, Sign::Minus)]);
            cf.mul_add_shifted(&cv_s, &c1_s, 64, Sign::Minus);
            spectrum_words_match(&on, &df, &cf, &format!("COR-01 WIDE single ({label})"));
            spectrum_words_match(&on, &dg, &cf, &format!("COR-01 WIDE fused ({label})"));
        }

        // An empty operand adds nothing; a device fault is the way back's error through every spectrum
        // made from it (including across `fresh` short-circuits, COR-14).
        let plan = SpectrumPlan::gpu64(8, Bound::Terms(8), &DEVICE_BOTH).unwrap();
        let mut stores: Vec<DeviceStorage> = (0..5).map(|_| plan.device_storage().unwrap()).collect();
        let [a, b, c, d, e] = &mut stores[..] else { unreachable!() };
        let (empty, one) = (plan.forward(&[], a), plan.forward(&[3], b));
        assert!(empty.error().is_none() && one.error().is_none());
        let mut sum = plan.zeroed(&mut *c);
        sum.mul_add(&empty, &one);
        assert!(sum.error().is_none());
        assert!(band(&plan, sum, 0, 8) == (vec![0; 8], vec![0; 8], vec![0; 8]));
        // `scope` on a GPU plan runs inline and preserves outer/inner interoperability.
        let scoped_ok = plan.scope(4, |scoped| {
            let mut s = scoped.zeroed(&mut *c);
            s.mul_add(&one, &one);
            assert!(s.error().is_none());
            band(scoped, s, 0, 8)
        });
        assert_eq!(scoped_ok.0[0], 9);
        gpu::DECLINE.set(true);
        let mut failed = plan.forward(&[3, 4], d);
        gpu::DECLINE.set(false);
        assert!(matches!(failed.error(), Some(NttError::Device(why)) if why == "the test asked"));
        assert!(matches!(failed.error(), Some(NttError::Device(why)) if why == "the test asked"));
        let mut sum = plan.zeroed(&mut *c);
        sum.mul_add(&failed, &one);
        assert!(matches!(sum.error(), Some(NttError::Device(why)) if why == "the test asked"));
        let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let got = plan.invert(sum, &mut lo, &mut mid, &mut hi);
        assert!(matches!(got, Err(NttError::Device(ref why)) if why == "the test asked"), "{got:?}");
        // Multiply faulted spectrum by empty -> `failed` becomes `fresh` while keeping its `fault`.
        failed.mul_assign(&empty);
        assert!(matches!(failed.error(), Some(NttError::Device(why)) if why == "the test asked"));
        let mut sum = plan.zeroed(&mut *c);
        sum.mul_add(&failed, &one);
        assert!(matches!(sum.error(), Some(NttError::Device(why)) if why == "the test asked"));
        assert!(matches!(plan.invert(sum, &mut lo, &mut mid, &mut hi), Err(NttError::Device(ref why)) if why == "the test asked"));
        let mut sum = plan.zeroed(&mut *c);
        sum.mul_add_terms(&[(&failed, &one, 0, Sign::Plus), (&one, &one, 0, Sign::Plus)]);
        assert!(matches!(sum.error(), Some(NttError::Device(why)) if why == "the test asked"));
        assert!(matches!(plan.invert(sum, &mut lo, &mut mid, &mut hi), Err(NttError::Device(ref why)) if why == "the test asked"));
        let mut z = plan.zeroed(e);
        z.mul_assign(&failed);
        assert!(matches!(z.error(), Some(NttError::Device(why)) if why == "the test asked"));
        assert!(matches!(plan.invert(z, &mut lo, &mut mid, &mut hi), Err(NttError::Device(ref why)) if why == "the test asked"));

        let refused = |what: &str, f: &mut dyn FnMut()| assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
        let cpu = SpectrumPlan::cpu64(8, Bound::Terms(8), &SERIAL).unwrap();
        refused("host words on a GPU plan", &mut || drop(plan.forward(&[1], &mut vec![0u64; plan.spectrum_len()])));
        refused("a device's storage on a CPU plan", &mut || drop(cpu.forward(&[1], &mut plan.device_storage().unwrap())));
        refused("a CPU plan's device storage", &mut || drop(cpu.device_storage()));
        refused("spectra of a GPU plan and a CPU one", &mut || {
            let (mut host, mut device) = (vec![0u64; cpu.spectrum_len()], plan.device_storage().unwrap());
            let mut acc = vec![0u64; cpu.spectrum_len()];
            cpu.zeroed(&mut acc).mul_add(&cpu.forward(&[1], &mut host), &plan.forward(&[1], &mut device));
        });
    }

    fn band(plan: &SpectrumPlan, s: Spectrum, from: usize, count: usize) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let (mut lo, mut mid, mut hi) = (vec![1u64; count], vec![2u64; count], vec![3u64; count]);
        plan.invert_band(s, from, &mut lo, &mut mid, &mut hi).unwrap();
        (lo, mid, hi)
    }

    // `Product` on the device's 60-bit tier in every way it holds a product, in the plan's scratch
    // alone.
    #[test]
    fn test_device_products_carry_in_every_way() {
        if !here("test_device_products_carry_in_every_way") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xca7);
        let rows = DEVICE64.with_device_chunk64(Some(1 << 10)).with_device_batch64(Some(16));
        let out_of_core = rows.with_device_memory64(Some(1 << 16));
        let ways = [(DEVICE64, 0, 0), (DEVICE64, 1, 1), (rows, 0, 2), (DEVICE64, 2, 2), (out_of_core, 0, 3), (out_of_core, 1, 3), (DEVICE64, 3, 3)];
        for (la, lb) in [(5000usize, 4000usize), (3000, 3000), (7, 1)] {
            let operands = [(vec![u64::MAX; la], vec![u64::MAX; lb]), ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect())];
            for (a, b) in &operands {
                let want = schoolbook(a, b)[..la + lb].to_vec();
                let n64 = ntt_size64(la + lb - 1, la.min(lb)).unwrap();
                for &(t, oom, way) in &ways {
                    for t in [t, t.with_pool_from(Some(0)), t.with_wide(Some(0))] {
                        let product = Product::new(la, lb, &t).unwrap();
                        assert_eq!(product.scratch_len(), Product::new(la, lb, &t.with_device_from(None)).unwrap().scratch_len());
                        let mut got = vec![3u64; product.out_len()];
                        gpu::OOM64.set(oom);
                        gpu::MODE64.set(u32::MAX);
                        let top = product.mul(a, b, &mut got, &mut vec![9u64; product.scratch_len()]);
                        gpu::OOM64.set(0);
                        got.push(top);
                        if la > 7 {
                            if way == 3 && product.scratch_len() < 4 * n64 {
                                // Decision Gate #4 Option 4A: serial `Plan::Pool` skips `Mode64::Out`
                                // and falls back cleanly to CPU when VRAM modes decline.
                                assert_eq!(gpu::MODE64.get(), u32::MAX, "short scratch should fall back to CPU, {t:?}");
                            } else {
                                assert_eq!(gpu::MODE64.get(), way, "{la} by {lb} limbs after {oom} ways out of memory, {t:?}");
                            }
                        }
                        assert!(got == want, "{la} by {lb} limbs held in way {way}, {t:?}");
                        if la == lb {
                            let mut got = vec![3u64; 2 * la + 1];
                            gpu::OOM64.set(oom);
                            gpu::MODE64.set(u32::MAX);
                            let top = product.sqr(a, &mut got, &mut vec![9u64; product.sqr_scratch_len()]);
                            gpu::OOM64.set(0);
                            if la > 7 {
                                if way == 3 && product.sqr_scratch_len() < 3 * n64 {
                                    assert_eq!(gpu::MODE64.get(), u32::MAX, "short sqr scratch should fall back to CPU, {t:?}");
                                } else {
                                    assert_eq!(gpu::MODE64.get(), way, "{la} limbs squared after {oom} ways out of memory, {t:?}");
                                }
                            }
                            assert!(got == schoolbook(a, a) && top == 0, "{la} limbs squared, held in way {way}");
                        }
                    }
                }
            }
        }
    }

    // Exercise the discrete-GPU parallel `MAP_READ` readback path (`>= 4 MiB`, non-page-multiple
    // limb counts) for both carried (`copy_bytes`) and split (`spread`) outputs on 30-bit and
    // 60-bit tiers, verifying bit-exact agreement with the CPU.
    #[test]
    fn test_device_parallel_readback_matches_cpu() {
        if !here("test_device_parallel_readback_matches_cpu") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x6060);
        // Carried: 262_145 + 262_145 = 524_290 limbs (> 4 MiB, non-page-multiple).
        let n_car = 262_145usize;
        let a_car: Vec<u64> = (0..n_car).map(|_| rng.gen()).collect();
        let b_car: Vec<u64> = (0..n_car).map(|_| rng.gen()).collect();
        for &(base, wide) in &[(DEVICE, None), (DEVICE64, Some(0))] {
            let gpu_t = base.with_wide(wide).with_pool_from(Some(0)).with_pool_from64(Some(0));
            let cpu_t = gpu_t.with_device_from(None);
            let pg = Product::new(n_car, n_car, &gpu_t).unwrap();
            let pc = Product::new(n_car, n_car, &cpu_t).unwrap();
            let (mut out_g, mut out_c) = (vec![0u64; 2 * n_car], vec![0u64; 2 * n_car]);
            let before = gpu::PRODUCTS.get();
            let top_g = pg.mul(&a_car, &b_car, &mut out_g, &mut vec![0u64; pg.scratch_len()]);
            assert!(gpu::PRODUCTS.get() > before, "carried parallel readback declined on device");
            let top_c = pc.mul(&a_car, &b_car, &mut out_c, &mut vec![0u64; pc.scratch_len()]);
            assert!(out_g == out_c && top_g == top_c, "carried parallel readback mismatch (wide={wide:?})");
        }
        // Split: 174_765 + 174_765 - 1 = 349_529 limbs x 3 (> 8 MiB, non-page-multiple).
        let n_spl = 174_765usize;
        let len_spl = 2 * n_spl - 1;
        let a_spl: Vec<u64> = (0..n_spl).map(|_| rng.gen()).collect();
        let b_spl: Vec<u64> = (0..n_spl).map(|_| rng.gen()).collect();
        for &(base, wide) in &[(DEVICE, None), (DEVICE64, Some(0))] {
            let gpu_t = base.with_wide(wide).with_pool_from(Some(0)).with_pool_from64(Some(0));
            let cpu_t = gpu_t.with_device_from(None);
            let (mut lo_g, mut mid_g, mut hi_g) = (vec![0u64; len_spl], vec![0u64; len_spl], vec![0u64; len_spl]);
            let (mut lo_c, mut mid_c, mut hi_c) = (vec![0u64; len_spl], vec![0u64; len_spl], vec![0u64; len_spl]);
            let mut sg = vec![0u64; ntt_product_scratch_len(n_spl, n_spl, &gpu_t).unwrap()];
            let mut sc = vec![0u64; ntt_product_scratch_len(n_spl, n_spl, &cpu_t).unwrap()];
            let before = gpu::PRODUCTS.get();
            ntt_product(&a_spl, Some(&b_spl), &mut lo_g, &mut mid_g, &mut hi_g, &mut sg, &gpu_t).unwrap();
            assert!(gpu::PRODUCTS.get() > before, "split parallel readback declined on device");
            ntt_product(&a_spl, Some(&b_spl), &mut lo_c, &mut mid_c, &mut hi_c, &mut sc, &cpu_t).unwrap();
            assert!(lo_g == lo_c && mid_g == mid_c && hi_g == hi_c, "split parallel readback mismatch (wide={wide:?})");
        }
    }

    // OPT-04: GPU 60-bit carrying CRT in `Mode64::Rows` and `Mode64::Out`, explicitly covering
    // Hazard #3 (straddling `total` strictly inside a workgroup with max carry into `top`,
    // including `count == 1`, interior, `count == group - 1`, and exact boundary `count == 0`),
    // fallback when `b < group64`, `group64 == 1`, u32-pair WGSL, and zero scratch on `Mode64::Rows`.
    #[test]
    fn test_device64_rows_and_out_carrying_crt() {
        if !here("test_device64_rows_and_out_carrying_crt") {
            return;
        }
        use gpu::reached64::*;
        let mut rng = StdRng::seed_from_u64(0x04ca_7764);
        // (la, lb, group64, cap, expect_straddle):
        // - (4096, 4096): total=8191, n=8192, cap=4096 -> rows=2, b=512, 8191%128=127 (count == group-1)
        // - (4481, 4481): total=8961, n=9216=9*1024, cap=4096 -> rows=9, b=64, 8961%64=1 (count == 1, odd rows)
        // - (7681, 7681): total=15361, n=16384, cap=4096 -> rows=4, b=256, 15361%128=1 (count == 1, group=128)
        // - (4000, 4000): total=7999, n=8192, cap=4096 -> rows=2, b=512, 7999%128=63 (interior)
        // - (5000, 4000): total=8999, n=9216=9*1024, cap=4096 -> rows=9, b=64, 8999%64=39 (interior, odd rows)
        // - (4097, 4096): total=8192, n=8192, cap=4096 -> rows=2, b=512, 8192%128=0 (exact boundary)
        let cases = [
            (4096usize, 4096usize, 128u32, 4096usize, true),
            (4481, 4481, 64, 4096, true),
            (7681, 7681, 128, 4096, true),
            (4000, 4000, 128, 4096, true),
            (5000, 4000, 64, 4096, true),
            (4097, 4096, 128, 4096, false),
            (4000, 4000, 1, 4096, false),
        ];
        for &(la, lb, group, cap, expect_straddle) in &cases {
            let max_a = vec![u64::MAX; la];
            let max_b = vec![u64::MAX; lb];
            let want_max = ones_product(la, lb)[..la + lb].to_vec();
            assert_eq!(*want_max.last().unwrap(), u64::MAX, "test expects max carry into top");
            let rand_a: Vec<u64> = (0..la).map(|_| rng.gen()).collect();
            let rand_b: Vec<u64> = (0..lb).map(|_| rng.gen()).collect();
            let want_rand = schoolbook(&rand_a, &rand_b)[..la + lb].to_vec();
            for native in [1u32, 0] {
                if native == 0 && !(la == 4096 && group == 128) && !(la == 4481 && lb == 4481) {
                    continue;
                }
                let base = DEVICE64.with_wide(Some(0)).with_device_group64(group).with_device_native64(native);
                let rows_t = base.with_device_chunk64(Some(cap));
                let out_t = base.with_device_memory64(Some(64 * cap));
                for (t, want_mode, want_bit, label) in [(rows_t, 2u32, CARRY_ROWS, "Rows"), (out_t, 3u32, CARRY_OUT, "Out")] {
                    let plan = Product::new(la, lb, &t).unwrap();
                    let mut scratch = vec![DIRTY; plan.scratch_len()];
                    for ((a, b), want) in [((&max_a, &max_b), &want_max), ((&rand_a, &rand_b), &want_rand)] {
                        let mut got = vec![DIRTY; plan.out_len()];
                        gpu::REACHED64.set(0);
                        gpu::MODE64.set(u32::MAX);
                        let top = plan.mul(a, b, &mut got, &mut scratch);
                        got.push(top);
                        assert_eq!(gpu::MODE64.get(), want_mode, "{label} mode mismatch for ({la}, {lb}) group={group} native={native}");
                        let seen = gpu::REACHED64.get();
                        assert_ne!(seen & want_bit, 0, "{label} did not take carrying CRT for ({la}, {lb}) group={group}");
                        assert_eq!(seen & CARRY_STRADDLE != 0, expect_straddle, "{label} straddle reach mismatch for ({la}, {lb}) group={group}");
                        assert_eq!(got, *want, "{label} carried product mismatch for ({la}, {lb}) group={group} native={native}");
                    }
                    if la == lb && native == 1 {
                        let mut got = vec![DIRTY; plan.out_len()];
                        gpu::REACHED64.set(0);
                        let top = plan.sqr(&max_a, &mut got, &mut scratch);
                        got.push(top);
                        assert_ne!(gpu::REACHED64.get() & want_bit, 0);
                        assert_eq!(got, want_max, "{label} carried sqr mismatch for ({la}) group={group}");
                    }
                }
            }
        }

        // Fallback when `b < group64` (small `device_batch64` or `group64 > b`): both `Rows` and `Out`.
        let (la, lb) = (4096usize, 4096usize);
        let (max_a, max_b) = (vec![u64::MAX; la], vec![u64::MAX; lb]);
        let want = ones_product(la, lb)[..la + lb].to_vec();
        for (t, want_mode, label) in [
            (DEVICE64.with_wide(Some(0)).with_device_group64(128).with_device_chunk64(Some(4096)).with_device_batch64(Some(64)), 2, "Rows small batch"),
            (DEVICE64.with_wide(Some(0)).with_device_group64(128).with_device_memory64(Some(64 * 4096)).with_device_batch64(Some(64)), 3, "Out small batch"),
            (DEVICE64.with_wide(Some(0)).with_device_group64(1024).with_device_chunk64(Some(4096)), 2, "Rows group > b"),
        ] {
            let plan = Product::new(la, lb, &t).unwrap();
            let mut got = vec![DIRTY; plan.out_len()];
            gpu::REACHED64.set(0);
            gpu::MODE64.set(u32::MAX);
            let top = plan.mul(&max_a, &max_b, &mut got, &mut vec![DIRTY; plan.scratch_len()]);
            got.push(top);
            assert_eq!(gpu::MODE64.get(), want_mode, "{label}");
            assert_ne!(gpu::REACHED64.get() & CARRY_FALLBACK, 0, "{label} did not hit fallback");
            assert_eq!(got, want, "{label} fallback mismatch");
        }

        // `Mode64::Rows` with carrying CRT drops the `2 * len` host scratch requirement (succeeds with empty scratch).
        let mut got = vec![DIRTY; la + lb - 1];
        let mut top = DIRTY;
        let t = DEVICE64.with_wide(Some(0)).with_device_group64(128).with_device_chunk64(Some(4096));
        gpu::REACHED64.set(0);
        gpu::product_rows64_direct(8192, 4096, &max_a, Some(&max_b), &mut got, &mut top, &mut [], false, &t).unwrap();
        assert_ne!(gpu::REACHED64.get() & CARRY_ROWS, 0);
        assert_ne!(gpu::REACHED64.get() & CARRY_STRADDLE, 0);
        got.push(top);
        assert_eq!(got, want, "Mode64::Rows carried product with empty scratch mismatch");

        // `Mode64::Out` with exact `4 * n` scratch (`together = false`) and `3 * n` scratch (`sqr`) + carrying CRT.
        let mut got = vec![DIRTY; la + lb - 1];
        let mut top = DIRTY;
        let mut scratch4 = vec![DIRTY; 4 * 8192];
        gpu::REACHED64.set(0);
        gpu::product_rows64_direct(8192, 4096, &max_a, Some(&max_b), &mut got, &mut top, &mut scratch4, true, &t).unwrap();
        assert_ne!(gpu::REACHED64.get() & CARRY_OUT, 0);
        assert_ne!(gpu::REACHED64.get() & CARRY_STRADDLE, 0);
        got.push(top);
        assert_eq!(got, want, "Mode64::Out carried mul with 4n scratch mismatch");

        let mut got = vec![DIRTY; la + lb - 1];
        let mut top = DIRTY;
        let mut scratch3 = vec![DIRTY; 3 * 8192];
        gpu::REACHED64.set(0);
        gpu::product_rows64_direct(8192, 4096, &max_a, None, &mut got, &mut top, &mut scratch3, true, &t).unwrap();
        assert_ne!(gpu::REACHED64.get() & CARRY_OUT, 0);
        got.push(top);
        assert_eq!(got, want, "Mode64::Out carried sqr with 3n scratch mismatch");

        // `WHOLE_ROW` (`split.d == 0`, `rows == 1, len == n`) with carrying CRT in `Rows` (empty scratch) and `Out` (`4n` scratch).
        for (out_of_core, want_bit, scr_len, label) in [(false, CARRY_ROWS, 0usize, "WHOLE_ROW Rows"), (true, CARRY_OUT, 4 * 8192, "WHOLE_ROW Out")] {
            let mut got = vec![DIRTY; la + lb - 1];
            let mut top = DIRTY;
            let mut scr = vec![DIRTY; scr_len];
            gpu::REACHED64.set(0);
            gpu::product_rows64_direct(8192, 8192, &max_a, Some(&max_b), &mut got, &mut top, &mut scr, out_of_core, &t).unwrap();
            let seen = gpu::REACHED64.get();
            assert_ne!(seen & WHOLE_ROW, 0, "{label} did not hit WHOLE_ROW");
            assert_ne!(seen & want_bit, 0, "{label} did not take carrying CRT");
            assert_ne!(seen & CARRY_STRADDLE, 0, "{label} did not hit straddle");
            got.push(top);
            assert_eq!(got, want, "{label} mismatch");
        }

        // Reused larger plan with tiny operands (`total < len`, hitting `if j0 >= total { break; }` in
        // `Rows64::finish`) plus interior-row straddle (`rows = 4, len = 4096, total = 5000`).
        for &(n, cap, ta, tb, expect_straddle) in &[
            (8192usize, 4096usize, 1usize, 1usize, true),       // total = 1 (< len, count = 1)
            (8192, 4096, 64, 64, true),                          // total = 127 (count = group - 1)
            (8192, 4096, 65, 64, false),                         // total = 128 (exact boundary)
            (8192, 4096, 65, 65, true),                          // total = 129 (count = 1 in wg 1)
            (8192, 4096, 251, 250, true),                        // total = 500 (interior < b)
            (16384, 4096, 2501, 2500, true),                     // total = 5000 (straddles row 1 of 4)
        ] {
            let (ma, mb) = (vec![u64::MAX; ta], vec![u64::MAX; tb]);
            let want_t = ones_product(ta, tb)[..ta + tb].to_vec();
            for (out_of_core, want_bit, scr_len, label) in [(false, CARRY_ROWS, 0usize, "Rows"), (true, CARRY_OUT, 4 * n, "Out")] {
                let mut got = vec![DIRTY; ta + tb - 1];
                let mut top = DIRTY;
                let mut scr = vec![DIRTY; scr_len];
                gpu::REACHED64.set(0);
                gpu::product_rows64_direct(n, cap, &ma, Some(&mb), &mut got, &mut top, &mut scr, out_of_core, &t).unwrap();
                let seen = gpu::REACHED64.get();
                assert_ne!(seen & want_bit, 0, "{label} ({ta},{tb}) n={n} did not take carrying CRT");
                assert_eq!(seen & CARRY_STRADDLE != 0, expect_straddle, "{label} ({ta},{tb}) n={n} straddle mismatch");
                got.push(top);
                assert_eq!(got, want_t, "{label} ({ta},{tb}) n={n} mismatch");
            }
        }
    }

    // The strict entries on the device against the CPU, and a missing or failing device.
    #[test]
    fn test_device_strict_entries_match_the_cpu() {
        gpu::NO_DEVICE.set(true);
        assert!(matches!(Convolution::gpu32(Shape::Cyclic { n: 64 }, &DEVICE), Err(NttError::NoDevice)));
        assert!(matches!(Convolution::gpu64(Shape::Linear { a: 5, b: 5 }, &DEVICE64), Err(NttError::NoDevice)));
        let (a, b) = (vec![u64::MAX; 300], vec![u64::MAX; 200]);
        let product = Product::new(300, 200, &DEVICE).unwrap();
        let mut out = vec![0u64; 500];
        product.mul(&a, &b, &mut out, &mut vec![0u64; product.scratch_len()]);
        assert_eq!(out, ones_product(300, 200)[..500]);
        gpu::NO_DEVICE.set(false);
        if !here("test_device_strict_entries_match_the_cpu") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x9b0);
        let limbs = |rng: &mut StdRng, len: usize| -> Vec<u64> { (0..len).map(|_| rng.gen()).collect() };
        let shapes = [Shape::Linear { a: 3000, b: 1000 }, Shape::Linear { a: 1, b: 1 }, Shape::Cyclic { n: 1 << 12 }, Shape::Cyclic { n: 3 << 10 }];
        for shape in shapes {
            let (la, lb) = match shape {
                Shape::Linear { a, b } => (a, b),
                Shape::Cyclic { n } => (n, n - n / 4),
            };
            let (x, y) = (limbs(&mut rng, la), limbs(&mut rng, lb));
            let square = match shape {
                Shape::Linear { a, .. } => Shape::Linear { a, b: a },
                cyclic => cyclic,
            };
            let pairs = [
                (Convolution::gpu32(shape, &DEVICE), Convolution::cpu32(shape, &SERIAL), Convolution::gpu32(square, &DEVICE), Convolution::cpu32(square, &SERIAL)),
                (Convolution::gpu64(shape, &DEVICE64), Convolution::cpu64(shape, &SERIAL), Convolution::gpu64(square, &DEVICE64), Convolution::cpu64(square, &SERIAL)),
            ];
            for (on, off, on_sq, off_sq) in pairs {
                let (on, off, on_sq, off_sq) = (on.unwrap(), off.unwrap(), on_sq.unwrap(), off_sq.unwrap());
                assert!(convolved(&on, &x, Some(&y)) == convolved(&off, &x, Some(&y)), "{shape:?} on the device, {on:?}");
                assert!(convolved(&on_sq, &x, None) == convolved(&off_sq, &x, None), "{square:?} squared on the device");
                // Shorter sequences than the plan's own, which a linear shape takes as a cyclic one does.
                let (sx, sy) = (&x[..la - la / 3], &y[..lb - lb / 2]);
                assert!(on.takes(sx.len(), sy.len()) && convolved(&on, sx, Some(sy)) == convolved(&off, sx, Some(sy)), "{shape:?} on shorter sequences on the device");
                assert!(convolved(&on_sq, sx, None) == convolved(&off_sq, sx, None), "{square:?} on a shorter square on the device");
            }
        }
        let shape = Shape::Linear { a: 5000, b: 4000 };
        let (x, y) = (limbs(&mut rng, 5000), limbs(&mut rng, 4000));
        let tight = Convolution::gpu64(shape, &DEVICE64.with_device_memory64(Some(1 << 16))).unwrap();
        assert!(convolved(&tight, &x, Some(&y)) == convolved(&Convolution::cpu64(shape, &SERIAL).unwrap(), &x, Some(&y)), "out of core on the device");
        let conv = Convolution::gpu32(shape, &DEVICE).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![0u64; conv.len()], vec![0u64; conv.len()], vec![0u64; conv.len()]);
        gpu::DECLINE.set(true);
        let failed = conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut vec![0u64; conv.scratch_len()]);
        gpu::DECLINE.set(false);
        assert!(matches!(failed, Err(NttError::Device(ref why)) if why == "the test asked"), "{failed:?}");

        for (la, lb) in [(1000usize, 700usize), (5000, 5000), (1, 1)] {
            let (a, b) = (limbs(&mut rng, la), limbs(&mut rng, lb));
            let cpu = Product::new(la, lb, &SERIAL).unwrap();
            let mut want = vec![0u64; cpu.out_len()];
            let top = cpu.mul(&a, &b, &mut want, &mut vec![0u64; cpu.scratch_len()]);
            want.push(top);
            assert!(top != 0, "a product of {la} by {lb} limbs with no top limb to return");
            for t in [DEVICE, DEVICE64] {
                let product = Product::new(la, lb, &t).unwrap();
                assert_eq!(product.scratch_len(), Product::new(la, lb, &t.with_device_from(None)).unwrap().scratch_len());
                let mut got = vec![3u64; product.out_len()];
                let top = product.mul(&a, &b, &mut got, &mut vec![9u64; product.scratch_len()]);
                got.push(top);
                assert!(got == want, "a product of {la} by {lb} limbs on the device, {t:?}");
                gpu::DECLINE.set(true);
                let mut got = vec![3u64; product.out_len()];
                let top = product.mul(&a, &b, &mut got, &mut vec![9u64; product.scratch_len()]);
                gpu::DECLINE.set(false);
                got.push(top);
                assert!(got == want, "a product of {la} by {lb} limbs the device declined");
            }
        }

        // COR-05 GPU: empty operands through `Convolution` AND directly through `gpu::product64`
        // (reaching `Rows64::chunk` `la == 0` under forced GPU64 column passes).
        for conv in [
            Convolution::gpu32(Shape::Linear { a: 1, b: 1 }, &DEVICE).unwrap(),
            Convolution::gpu64(Shape::Linear { a: 1, b: 1 }, &DEVICE64).unwrap(),
            Convolution::gpu64(Shape::Linear { a: 512, b: 512 }, &DEVICE64.with_device_chunk64(Some(64))).unwrap(),
            Convolution::gpu64(Shape::Linear { a: 512, b: 512 }, &DEVICE64.with_device_memory64(Some(1 << 14))).unwrap(),
        ] {
            let n = conv.len();
            let mut scratch = vec![9u64; conv.scratch_len()];
            for (x, y) in [(&[][..], &[3u64, 4][..]), (&[3u64, 4][..], &[][..]), (&[][..], &[][..])] {
                let (mut lo, mut mid, mut hi) = (vec![DIRTY; n], vec![DIRTY; n], vec![DIRTY; n]);
                conv.mul(x, y, &mut lo, &mut mid, &mut hi, &mut scratch).unwrap();
                assert!(lo.iter().all(|&v| v == 0) && mid.iter().all(|&v| v == 0) && hi.iter().all(|&v| v == 0), "empty GPU mul {conv:?}");
            }
            let (mut lo, mut mid, mut hi) = (vec![DIRTY; n], vec![DIRTY; n], vec![DIRTY; n]);
            conv.sqr(&[], &mut lo, &mut mid, &mut hi, &mut scratch).unwrap();
            assert!(lo.iter().all(|&v| v == 0) && mid.iter().all(|&v| v == 0) && hi.iter().all(|&v| v == 0), "empty GPU sqr {conv:?}");
        }
        for t in [
            DEVICE64.with_device_chunk64(Some(64)),
            DEVICE64.with_device_chunk64(Some(64)).with_device_memory64(Some(1 << 14)),
        ] {
            let n = 1024usize;
            let mut scratch = vec![9u64; 4 * n];
            for (x, y) in [(&[][..], Some(&[3u64, 4][..])), (&[3u64, 4][..], Some(&[][..])), (&[][..], None)] {
                let (mut lo, mut mid, mut hi) = (vec![DIRTY; n], vec![DIRTY; n], vec![DIRTY; n]);
                gpu::REACHED64.set(0);
                gpu::product64(n, x, y, crate::convolution::Out::Split([&mut lo, &mut mid, &mut hi]), &mut scratch, &t).unwrap();
                assert_ne!(gpu::REACHED64.get() & gpu::reached64::NONE, 0, "direct gpu::product64 did not reach Rows64::chunk empty path under {t:?}");
                assert!(lo.iter().all(|&v| v == 0) && mid.iter().all(|&v| v == 0) && hi.iter().all(|&v| v == 0), "direct empty gpu::product64 under {t:?}");
            }
        }

        // COR-12 live hardware: 30-bit `device_layers = 4, device_group = 256` (pair exceeds 32 KiB SLM)
        // and 60-bit `device_group64 = 1024` carrying CRT. Assert `gpu::PRODUCTS` increments so a
        // silent CPU fallback cannot pass the test.
        let (a, b) = (limbs(&mut rng, 4096), limbs(&mut rng, 4096));
        let cpu = Product::new(4096, 4096, &SERIAL).unwrap();
        let mut want = vec![0u64; cpu.out_len()];
        let top = cpu.mul(&a, &b, &mut want, &mut vec![0u64; cpu.scratch_len()]);
        want.push(top);
        for t in [
            DEVICE.with_device_layers(4).with_device_group(256),
            DEVICE64.with_device_group64(1024),
        ] {
            let p = Product::new(4096, 4096, &t).unwrap();
            let mut got = vec![0u64; p.out_len()];
            gpu::PRODUCTS.set(0);
            let top = p.mul(&a, &b, &mut got, &mut vec![0u64; p.scratch_len()]);
            assert_eq!(gpu::PRODUCTS.get(), 1, "COR-12 live GPU product silently fell back to CPU under {t:?}");
            got.push(top);
            assert_eq!(got, want, "COR-12 live GPU product under {t:?}");
        }
        let conv32 = Convolution::gpu32(Shape::Linear { a: 4096, b: 4096 }, &DEVICE.with_device_layers(4).with_device_group(256)).unwrap();
        let ref32 = Convolution::cpu32(Shape::Linear { a: 4096, b: 4096 }, &SERIAL).unwrap();
        assert_eq!(convolved(&conv32, &a, Some(&b)), convolved(&ref32, &a, Some(&b)), "COR-12 live GPU32 conv with device_layers=4");
    }

    // Synthetic host-side checks for COR-05, COR-08, COR-12, and COR-13 (run even without a GPU adapter).
    #[test]
    fn test_gpu_limit_planners_and_index_checks() {
        // COR-05: host-side verification of `Rows64::chunk` with empty `limbs` slice.
        gpu::REACHED64.set(0);
        let (rows, batch, words) = gpu::rows64_chunk_empty_check(1024, 64, &DEVICE64).unwrap();
        assert_ne!(gpu::REACHED64.get() & gpu::reached64::NONE, 0);
        assert!(rows > 1 && batch > 0);
        assert_eq!(words, [(rows * batch) as u32, 0, 0, 0]);

        // COR-08: `plan_term_chunks` across storage-buffer limits 4, 5, 6, 7.
        let items = [(0u8, 1u8, true), (0u8, 0u8, true), (0u8, 1u8, false)];
        let c4 = gpu::plan_term_chunks(&items, false, true, 4);
        assert!(matches!(c4[0], gpu::TermsChunk::Single { ti: 0, fresh: false, wide: true }));
        assert!(matches!(c4[1], gpu::TermsChunk::Single { ti: 1, fresh: false, wide: false }));
        assert!(matches!(c4[2], gpu::TermsChunk::Fused { ref ops, ref terms, fresh: false, wide: false } if ops == &[0, 1] && terms == &[(2, 0, 1)]));

        let c5 = gpu::plan_term_chunks(&items, true, true, 5);
        assert!(matches!(c5[0], gpu::TermsChunk::Single { ti: 0, fresh: true, wide: false }));
        assert!(matches!(c5[1], gpu::TermsChunk::Fused { ref ops, ref terms, fresh: false, wide: false } if ops == &[0] && terms == &[(1, 0, 0)]));
        assert!(matches!(c5[2], gpu::TermsChunk::Fused { ref ops, ref terms, fresh: false, wide: false } if ops == &[0, 1] && terms == &[(2, 0, 1)]));

        let c6 = gpu::plan_term_chunks(&items, false, true, 6);
        assert_eq!(c6.len(), 1);
        assert!(matches!(c6[0], gpu::TermsChunk::Fused { ref ops, ref terms, fresh: false, wide: true } if ops == &[0, 1] && terms.len() == 3));

        let three_ops = [(0u8, 1u8, true), (2u8, 0u8, true)];
        assert_eq!(gpu::plan_term_chunks(&three_ops, true, false, 6).len(), 2);
        assert_eq!(gpu::plan_term_chunks(&three_ops, true, false, 7).len(), 1);

        // COR-12: paired 30-bit tile workgroup storage (with 16-byte WebGPU variable rounding) &
        // storage-buffer count gating.
        assert!(!gpu::tile_pair_fits(2, true, 11, 8, 16_384));
        assert!(gpu::tile_pair_fits(2, true, 11, 8, 16_896));
        assert!(!gpu::tile_pair_fits(2, true, 12, 8, 32_768));
        assert!(gpu::tile_pair_fits(2, true, 12, 8, 33_792));
        // `tile_words(5) = 33`: 4*33 = 132 rounds up to 144 B per array (288 B for pair).
        assert!(!gpu::tile_pair_fits(2, false, 5, 8, 287));
        assert!(gpu::tile_pair_fits(2, false, 5, 8, 288));
        assert!(!gpu::tile_pair_fits(2, true, 10, 4, 16_384));
        assert!(gpu::tile_pair_fits(2, false, 10, 4, 16_384));
        assert!(gpu::tile_pair_fits(2, true, 10, 5, 16_384));
        assert!(!gpu::tile_pair_fits(1, false, 10, 8, 16_384));

        // COR-12: carrying CRT workgroup clamping with WebGPU 16-byte per-variable rounding
        // and power-of-two normalization.
        assert_eq!(gpu::carry_group(1024, 16_384), Some(512));
        assert_eq!(gpu::carry_group(512, 16_384), Some(512));
        assert_eq!(gpu::carry_group(1024, 32_768), Some(1024));
        assert_eq!(gpu::carry_group(256, 7_168), Some(256));
        assert_eq!(gpu::carry_group(256, 7_167), Some(128));
        assert_eq!(gpu::carry_group(256, 79), None);
        assert_eq!(gpu::carry_group(256, 80), Some(2));
        assert_eq!(gpu::carry_group(1, 80), Some(1));
        assert_eq!(gpu::carry_group(300, 16_384), Some(256));
        assert_eq!(gpu::carry_group(0, 16_384), None);

        // COR-13: exact boundary and overflow checks for GPU dispatch indices.
        assert!(gpu::check_crt64_indices(1_431_655_765, 0, false, 256).is_ok());
        assert!(gpu::check_crt64_indices(1_431_655_766, 0, false, 256).is_err());
        assert!(gpu::check_crt64_indices(10, u32::MAX as usize - 5, false, 256).is_err());
        assert!(gpu::check_crt32_indices(715_827_882, 0, false, 256).is_ok());
        assert!(gpu::check_crt32_indices(715_827_883, 0, false, 256).is_err());
        assert!(gpu::check_crt32_indices(10, u32::MAX as usize - 5, false, 256).is_err());
        assert!(gpu::check_table64_indices(0, 1, 31, 0).is_ok());
        assert!(gpu::check_table64_indices(0, 1, 32, 0).is_err());
        assert!(gpu::check_table64_indices(0, 2, 31, 0).is_err());
        assert!(gpu::check_table64_indices(0, 1usize << 31, 0, 0).is_ok());
        assert!(gpu::check_table64_indices(0, (1usize << 31) + 1, 0, 0).is_err());
        assert!(gpu::check_grid_indices(4_294_901_760, 256, 65_535, 1, 0, 256).is_ok());
        assert!(gpu::check_grid_indices(4_294_901_761, 256, 65_535, 1, 0, 256).is_err());
        assert!(gpu::check_terms_indices(u32::MAX as usize, 0, 0).is_ok());
        #[cfg(target_pointer_width = "64")]
        {
            assert!(gpu::check_grid_indices(u32::MAX as usize + 1, 256, 65_535, 1, 0, 256).is_err());
            assert!(gpu::check_grid_indices(256, 256, 65_535, u32::MAX as usize + 1, 0, 256).is_err());
            assert!(gpu::check_grid_indices(256, 256, 65_535, 1, (u32::MAX as usize / 256) + 1, 256).is_err());
            assert!(gpu::check_terms_indices(u32::MAX as usize + 1, 0, 0).is_err());
            assert!(gpu::check_terms_indices(0, u32::MAX as usize + 1, 0).is_err());
            assert!(gpu::check_terms_indices(0, 0, u32::MAX as usize + 1).is_err());
        }
    }

    // OPT-01 GPU: host overlap-add landing (`land_chunk`) works on CPU even without an adapter,
    // and live GPU 30-bit / 60-bit chunked products match CPU Direct while incrementing `PRODUCTS`.
    #[test]
    fn test_device_chunked_products_match_cpu() {
        // 1. Deterministic CPU verification of `gpu::land_chunk` across group sizes and carry chains.
        let pack_chunk = |raw: &[u64], tails: &[(u64, u64)]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(8 * (raw.len() + 2 * tails.len()));
            for &v in raw {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for &(t0, t1) in tails {
                bytes.extend_from_slice(&t0.to_le_bytes());
                bytes.extend_from_slice(&t1.to_le_bytes());
            }
            bytes
        };
        let add_big = |dst: &mut [u64], offset: usize, add: &[u64]| {
            let mut carry = 0u64;
            for (i, &v) in add.iter().enumerate() {
                let (s0, c0) = dst[offset + i].overflowing_add(v);
                let (s1, c1) = s0.overflowing_add(carry);
                dst[offset + i] = s1;
                carry = (c0 | c1) as u64;
            }
            let mut idx = offset + add.len();
            while carry != 0 {
                let (s, c) = dst[idx].overflowing_add(carry);
                dst[idx] = s;
                carry = c as u64;
                idx += 1;
            }
        };
        let mut rng = StdRng::seed_from_u64(0x01c4_0069);
        for group in [1usize, 4, 16, 256] {
            for (c, s, k) in [(4usize, 1usize, 5usize), (5, 3, 4), (5, 9, 4), (16, 7, 3), (17, 17, 3), (257, 5, 2)] {
                let l = (k - 1) * c + (c / 2).max(1);
                let least = l + s - 1;
                let mut out = vec![DIRTY; least];
                let mut want = vec![0u64; least + 2];
                let mut pending_top = 0u64;
                for i in 0..k {
                    let base = i * c;
                    let ci = (l - base).min(c);
                    let mi = ci + s - 1;
                    let groups = mi.div_ceil(group);
                    let all_ones = (i + group) % 2 == 0;
                    let raw: Vec<u64> = (0..mi).map(|_| if all_ones { u64::MAX } else { rng.gen() }).collect();
                    let mut tails = Vec::with_capacity(groups);
                    for g in 0..groups {
                        let last_g = g + 1 == groups;
                        // Keep total chunk value < 2^(64*(mi + 1)) so top never overflows u64.
                        let t0 = if last_g { (s as u64).saturating_sub(1) } else if all_ones { u64::MAX } else { rng.gen() };
                        let t1 = if last_g { 0 } else if all_ones { 1 } else { rng.gen_range(0..4) };
                        tails.push((t0, t1));
                    }
                    let bytes = pack_chunk(&raw, &tails);
                    gpu::land_chunk(&bytes, &mut out[base..base + mi], if i == 0 { 0 } else { s }, &mut pending_top, group);
                    // Accumulate exact reference into `want`.
                    add_big(&mut want, base, &raw);
                    for (g, &(t0, t1)) in tails.iter().enumerate() {
                        let pos = base + ((g + 1) * group).min(mi);
                        add_big(&mut want, pos, &[t0, t1]);
                    }
                }
                assert_eq!(&out[..least], &want[..least], "land_chunk limbs mismatch (group={group}, c={c}, s={s}, k={k})");
                assert_eq!(pending_top, want[least], "land_chunk top mismatch (group={group}, c={c}, s={s}, k={k})");
                assert_eq!(want[least + 1], 0, "synthetic land_chunk test overflowed top limb");
            }
        }

        // 2. Deterministic CPU verification of `gpu::plan_chunk_batches` (alignment, coverage,
        //    staging/VRAM buffer caps, `device_memory64` I/O budget, and `max_chunks`).
        for align in [8u64, 32, 256] {
            for group in [1u32, 16, 256] {
                for (l, s, chunk_len, per_buf_cap, max_io, max_chunks) in [
                    (100usize, 100usize, 128usize, 64 << 20, u64::MAX, 64usize),       // single chunk (`l <= chunk_len`)
                    (8191, 129, 128, 64 << 20, u64::MAX, 64),                          // `chunk_len < s`, exact 64 chunks
                    (8193, 129, 128, 64 << 20, u64::MAX, 64),                          // > 64 chunks -> 2 batches
                    (8191, 1, 128, 64 << 20, u64::MAX, 7),                             // `s == 1`, multi-batch
                    (16_384, 512, 1024, 32 * 1024, u64::MAX, 64),                      // tight per-buffer cap
                    (16_384, 512, 1024, 64 << 20, 48 * 1024, 64),                      // tight total I/O budget
                    (4097, 256, 769, 1, 1, 64),                                        // cap below 1 chunk still makes progress (1 chunk/batch)
                ] {
                    let batches = gpu::plan_chunk_batches(l, s, chunk_len, group, align, per_buf_cap, max_io, max_chunks);
                    assert!(!batches.is_empty());
                    let mut expected_base = 0usize;
                    for batch in &batches {
                        assert!(!batch.slots.is_empty() && batch.slots.len() <= max_chunks);
                        assert!(batch.in_bytes > 0 && batch.out_bytes > 0);
                        assert_eq!(batch.in_bytes % 8, 0);
                        assert_eq!(batch.out_bytes % 8, 0);
                        if batch.slots.len() > 1 {
                            let in_alloc = batch.in_bytes.next_multiple_of(256);
                            let out_alloc = batch.out_bytes.next_multiple_of(256);
                            assert!(in_alloc <= per_buf_cap, "batch in_alloc {in_alloc} > cap {per_buf_cap}");
                            assert!(out_alloc <= per_buf_cap, "batch out_alloc {out_alloc} > cap {per_buf_cap}");
                            assert!(in_alloc + out_alloc <= max_io, "batch io {} > max_io {max_io}", in_alloc + out_alloc);
                        }
                        let (mut prev_in_end, mut prev_out_end) = (0u64, 0u64);
                        for slot in &batch.slots {
                            assert_eq!(slot.base, expected_base);
                            assert_eq!(slot.ci, (l - expected_base).min(chunk_len));
                            assert_eq!(slot.mi, slot.ci + s - 1);
                            assert_eq!(slot.in_offset % align, 0);
                            assert_eq!(slot.out_offset % align, 0);
                            assert!(slot.in_offset >= prev_in_end);
                            assert!(slot.out_offset >= prev_out_end);
                            let in_end = slot.in_offset + 8 * slot.ci as u64;
                            let out_end = slot.out_offset + slot.out_bytes;
                            assert!(in_end <= batch.in_bytes);
                            assert!(out_end <= batch.out_bytes);
                            prev_in_end = in_end;
                            prev_out_end = out_end;
                            expected_base += slot.ci;
                        }
                        assert_eq!(prev_in_end, batch.in_bytes);
                        assert_eq!(prev_out_end, batch.out_bytes);
                    }
                    assert_eq!(expected_base, l);
                }
            }
        }

        // 3. Host-side mode-selection & Gate #4A checks (run unconditionally, even without a GPU adapter,
        //    so mode mismatches can never hide behind the sandbox adapter skip).
        let cases = [(4096usize, 256usize), (4097, 256), (4095, 256), (3000, 128), (128, 3000), (16_384, 512)];
        let tunings = [
            DEVICE.with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max(1024),
            // Unfused 30-bit (`Pointwise`, `group = 1` maximizing `carried_bytes == 24 * mi`).
            DEVICE.with_device_layers(1).with_device_group(1).with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max(1024),
            DEVICE64.with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max(1024).with_chunk_max64(2048),
            DEVICE64.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max64(2048),
            // u32-pair 60-bit WGSL path (non-SHADER_INT64 GPUs) with minimum carry group.
            DEVICE64.with_wide(Some(0)).with_device_native64(0).with_device_group64(1).with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max64(2048),
        ];
        // Also cover smaller `chunk_max64 = 1024` on shapes where `2 * s < 1024`.
        let small_chunk64_t = DEVICE64.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max64(1024);
        let (edge_l, edge_s) = (8191usize, 129usize);
        let lt_s_tunings = [
            DEVICE.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(64),
            DEVICE64.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max64(64),
        ];
        let t_tight = DEVICE64.with_wide(Some(0)).with_device_memory64(Some(1)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max64(512);
        let direct_fast_tunings = [
            DEVICE.with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max(16_384),
            DEVICE64.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(64).with_chunk_max64(16_384),
        ];

        for &(la, lb) in &cases {
            let least = la + lb - 1;
            for t in &tunings {
                let product = Product::new(la, lb, t).unwrap();
                assert!(matches!(product.mode(), Some(ProductMode::Chunked { .. })), "expected Chunked for ({la}, {lb}), {t:?}");
                // Every test case here must exceed the tier's `chunk_max` so live GPU runs exercise
                // `product_chunked32` / `product_chunked64` rather than the direct fast-path.
                let tier_cap = if matches!(product.mode(), Some(ProductMode::Chunked { inner: Plan::Wide(_), .. })) || t.device_wide() == Some(0) {
                    t.chunk_max64()
                } else {
                    t.chunk_max()
                };
                assert!(least > tier_cap, "expected least={least} > tier_cap={tier_cap} for ({la}, {lb}), {t:?}");
                // Gate #4A: `scratch_len()` must be independent of `device_from`.
                let cpu_product = Product::new(la, lb, &t.with_device_from(None)).unwrap();
                assert_eq!(product.scratch_len(), cpu_product.scratch_len(), "scratch_len depended on device_from for ({la}, {lb})");
            }
        }
        assert!(matches!(Product::new(4096, 256, &small_chunk64_t).unwrap().mode(), Some(ProductMode::Chunked { .. })));
        for t in &lt_s_tunings {
            let prod = Product::new(edge_l, edge_s, t).unwrap();
            assert!(
                matches!(prod.mode(), Some(ProductMode::Chunked { chunk_len, .. }) if chunk_len < edge_s),
                "expected Chunked with chunk_len < {edge_s}, got {:?} for {t:?}",
                prod.mode()
            );
        }
        assert!(matches!(Product::new(edge_l, edge_s, &t_tight).unwrap().mode(), Some(ProductMode::Chunked { .. })));
        for t in &direct_fast_tunings {
            let prod = Product::new(4096, 256, t).unwrap();
            assert!(matches!(prod.mode(), Some(ProductMode::Chunked { .. })), "expected Chunked for direct fast-path test, {t:?}");
            let cpu_prod = Product::new(4096, 256, &t.with_device_from(None)).unwrap();
            assert_eq!(prod.scratch_len(), cpu_prod.scratch_len());
        }
        let mid_budget64 = match Product::new(4096, 256, &direct_fast_tunings[1]).unwrap().mode() {
            Some(ProductMode::Chunked { inner: Plan::Wide(inner_n), chunk_len, .. }) => {
                let (l, s) = (4096usize, 256usize);
                let direct_n = ntt_size64(l + s - 1, s).unwrap();
                let chunked_bytes = 8 * (6 * inner_n + chunk_len.min(l) + s + 3 * (chunk_len.min(l) + s - 1) + 3 * (2 * inner_n + 2 * 135));
                let direct_bytes = 8 * (4 * direct_n + l + s + 3 * (l + s - 1) + 3 * (2 * direct_n + 2 * 135));
                assert!(chunked_bytes < direct_bytes, "expected chunked64 ({chunked_bytes}) < direct64 ({direct_bytes})");
                (chunked_bytes + direct_bytes) / 2
            }
            other => panic!("expected 60-bit Chunked mode for mid_budget64, got {other:?}"),
        };
        let t_mid = direct_fast_tunings[1].with_device_memory64(Some(mid_budget64));
        assert!(matches!(Product::new(4096, 256, &t_mid).unwrap().mode(), Some(ProductMode::Chunked { .. })));

        // `device_chunk64` boundary where `2*direct_n + 270 <= most` and `3*len <= most` but
        // `3*direct_n > most` (`limbs_out(direct_n)` exceeds `device_chunk64`), so `product64_whole`
        // must decline `too_large` and fall through to `product_chunked64`.
        let chunk64_cap = {
            let (l, s) = (4096usize, 256usize);
            let direct_n = ntt_size64(l + s - 1, s).unwrap();
            let len = l + s - 1;
            let cap = 3 * len + (3 * direct_n - 3 * len) / 2;
            assert!(2 * direct_n + 2 * 135 <= cap && 3 * len <= cap && 3 * direct_n > cap);
            cap
        };
        let t_chunk64_cap = direct_fast_tunings[1].with_device_chunk64(Some(chunk64_cap));
        assert!(matches!(Product::new(4096, 256, &t_chunk64_cap).unwrap().mode(), Some(ProductMode::Chunked { .. })));

        // Deterministic CPU verification of GPU chunk re-planning (`gpu_chunk_plan32` / `gpu_chunk_plan64`):
        // tiny CPU chunks for small `s` are lifted into the GPU occupancy sweet spot while honoring
        // `chunk_max`, `chunk_max64`, and `device_wide`, and avoiding multi-trip 60-bit odd parts.
        {
            let default_gpu32 = Tuning::preset(1).with_device_from(Some(0));
            for (l, s) in [(524_288usize, 256usize), (1_048_576, 1), (1_048_576, 16), (1_048_576, 256)] {
                let prod = Product::new(l, s, &default_gpu32).unwrap();
                let Some(ProductMode::Chunked { inner: Plan::Pool(base_sizes), chunk_len: base_c, .. }) = prod.mode() else {
                    panic!("expected 30-bit Chunked for ({l}, {s})");
                };
                let base_min = base_sizes.sizes().iter().copied().min().unwrap();
                let (gpu_sizes, gpu_c) = crate::convolution::gpu_chunk_plan32(l, s, base_sizes, base_c, &default_gpu32);
                let gpu_min = gpu_sizes.sizes().iter().copied().min().unwrap();
                assert!(gpu_min > base_min, "expected gpu_chunk_plan32 to lift ({l}, {s}) above {base_min}, got {gpu_min}");
                assert!(gpu_min >= 1 << 17 && gpu_min < l + s - 1, "unexpected gpu_min={gpu_min} for ({l}, {s})");
                assert!(gpu_c >= base_c && gpu_c + s - 1 <= gpu_min && gpu_c + s - 1 <= default_gpu32.chunk_max());
                // Respects `device_wide` ceiling.
                let wide_cap_t = default_gpu32.with_device_wide(Some(100_000));
                let (w_sizes, w_c) = crate::convolution::gpu_chunk_plan32(l, s, base_sizes, base_c, &wide_cap_t);
                assert!(w_c + s - 1 < 100_000, "gpu_chunk_plan32 crossed device_wide: {}", w_c + s - 1);
                assert!(w_sizes.sizes().iter().all(|&n| w_c + s - 1 <= n));
            }
            let default_gpu64 = Tuning::preset(1).with_device_from(Some(0)).with_device_wide(Some(0));
            for (l, s) in [(524_288usize, 16usize), (524_288, 256), (1_048_576, 1), (1_048_576, 256)] {
                let prod = Product::new(l, s, &default_gpu64).unwrap();
                let Some(ProductMode::Chunked { inner, chunk_len: base_c, .. }) = prod.mode() else {
                    panic!("expected Chunked for ({l}, {s})");
                };
                let base_n = match inner {
                    Plan::Wide(n) => n,
                    Plan::Pool(_) => ntt_size64(base_c + s - 1, s.min(base_c)).unwrap(),
                };
                let (gpu_n, gpu_c) = crate::convolution::gpu_chunk_plan64(l, s, base_n, base_c, &default_gpu64);
                assert!(gpu_n > base_n, "expected gpu_chunk_plan64 to lift ({l}, {s}) above {base_n}, got {gpu_n}");
                assert!(gpu_n >= 1 << 16 && gpu_n < l + s - 1, "unexpected gpu_n={gpu_n} for ({l}, {s})");
                assert!(gpu_c >= base_c && gpu_c + s - 1 <= gpu_n && gpu_c + s - 1 <= default_gpu64.chunk_max64());
                let odd = gpu_n >> gpu_n.trailing_zeros();
                assert!(odd <= 9, "expected single-trip low odd part <= 9 for ({l}, {s}), got gpu_n={gpu_n} (odd={odd})");
            }
        }
        // Small-`s` live GPU re-planning cases (`(16_384, 1)` and `(16_384, 16)` with `chunk_max=8192`).
        let small_s_tunings = [
            DEVICE.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(8192),
            DEVICE64.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max64(8192),
        ];
        for (l, s) in [(16_384usize, 1usize), (16_384, 16)] {
            for t in &small_s_tunings {
                let prod = Product::new(l, s, t).unwrap();
                assert!(matches!(prod.mode(), Some(ProductMode::Chunked { .. })), "expected Chunked for small-s ({l}, {s})");
                let Some(ProductMode::Chunked { inner, chunk_len: base_c, .. }) = prod.mode() else {
                    unreachable!();
                };
                match inner {
                    Plan::Pool(sizes) => {
                        let (_, gpu_c) = crate::convolution::gpu_chunk_plan32(l, s, sizes, base_c, t);
                        assert!(gpu_c > base_c, "expected gpu_chunk_plan32 lift for ({l}, {s})");
                    }
                    Plan::Wide(n) => {
                        let (_, gpu_c) = crate::convolution::gpu_chunk_plan64(l, s, n, base_c, t);
                        assert!(gpu_c > base_c, "expected gpu_chunk_plan64 lift for ({l}, {s})");
                    }
                }
            }
        }

        // 4. Live GPU 30-bit and 60-bit chunked products.
        if !here("test_device_chunked_products_match_cpu") {
            return;
        }
        struct ResetBatchCap;
        impl Drop for ResetBatchCap {
            fn drop(&mut self) {
                gpu::CHUNK_BATCH_CAP.set(usize::MAX);
                gpu::DECLINE.set(false);
            }
        }
        let _reset_guard = ResetBatchCap;

        for (la, lb) in cases {
            let (a_rand, b_rand): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| edge_limb(&mut rng)).collect(), (0..lb).map(|_| edge_limb(&mut rng)).collect());
            let (a_ones, b_ones) = (vec![u64::MAX; la], vec![u64::MAX; lb]);
            for (a, b, label) in [(&a_rand, &b_rand, "rand"), (&a_ones, &b_ones, "ones")] {
                let direct_t = SERIAL.with_chunk_from(None);
                let direct = Product::new(la, lb, &direct_t).unwrap();
                let mut want = vec![0u64; la + lb];
                direct.mul(a, b, &mut want, &mut vec![0u64; direct.scratch_len()]);
                for t in &tunings {
                    let product = Product::new(la, lb, t).unwrap();
                    let mut scratch = vec![DIRTY; product.scratch_len()];
                    // Exact `least` length returning `top`.
                    let mut out_least = vec![DIRTY; product.out_len()];
                    let before = gpu::PRODUCTS.get();
                    let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                    let top = product.mul(a, b, &mut out_least, &mut scratch);
                    assert_eq!(gpu::PRODUCTS.get(), before + 1, "GPU chunked did not execute on device ({la}x{lb} {label}, {t:?})");
                    assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1, "expected product_chunked32/64 ({la}x{lb} {label}, {t:?})");
                    assert_eq!(&out_least[..], &want[..la + lb - 1], "GPU chunked limbs mismatch ({la}x{lb} {label}, {t:?})");
                    assert_eq!(top, want[la + lb - 1], "GPU chunked top mismatch ({la}x{lb} {label}, {t:?})");
                    // `least + 5` length with trailing zeros.
                    let mut out_wide = vec![DIRTY; la + lb + 4];
                    let before = gpu::PRODUCTS.get();
                    let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                    let ret = product.mul(a, b, &mut out_wide, &mut scratch);
                    assert_eq!(gpu::PRODUCTS.get(), before + 1);
                    assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                    assert_eq!(ret, 0);
                    assert_eq!(&out_wide[..la + lb], &want[..]);
                    assert!(out_wide[la + lb..].iter().all(|&v| v == 0));
                    // Device decline falls back to CPU chunked without incrementing `PRODUCTS`.
                    gpu::DECLINE.set(true);
                    let mut out_fb = vec![DIRTY; la + lb];
                    let before = gpu::PRODUCTS.get();
                    let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                    let ret = product.mul(a, b, &mut out_fb, &mut scratch);
                    gpu::DECLINE.set(false);
                    assert_eq!(gpu::PRODUCTS.get(), before, "declined GPU chunked incremented PRODUCTS");
                    assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked, "declined GPU chunked incremented CHUNKED_PRODUCTS");
                    assert_eq!(ret, 0);
                    assert_eq!(out_fb, want, "declined GPU chunked fallback mismatch ({la}x{lb} {label}, {t:?})");
                }
            }
        }

        // Small `chunk_max64 = 1024` plus multi-batch execution (`CHUNK_BATCH_CAP` in {1, 2}) across
        // all 5 tunings with all-ones and random inputs (exercises carry chains across batch boundaries).
        for (la, lb) in [(4096usize, 256usize), (16_384, 512)] {
            let a_ones = vec![u64::MAX; la];
            let b_ones = vec![u64::MAX; lb];
            let a_rand: Vec<u64> = (0..la).map(|_| edge_limb(&mut rng)).collect();
            let b_rand: Vec<u64> = (0..lb).map(|_| edge_limb(&mut rng)).collect();
            let direct = Product::new(la, lb, &SERIAL.with_chunk_from(None)).unwrap();
            let (mut want_ones, mut want_rand) = (vec![0u64; la + lb], vec![0u64; la + lb]);
            let mut dscratch = vec![0u64; direct.scratch_len()];
            direct.mul(&a_ones, &b_ones, &mut want_ones, &mut dscratch);
            direct.mul(&a_rand, &b_rand, &mut want_rand, &mut dscratch);

            let extra: Vec<Tuning> = if la == 4096 {
                tunings.iter().copied().chain([small_chunk64_t]).collect()
            } else {
                tunings.to_vec()
            };
            for cap in [2usize, 1] {
                gpu::CHUNK_BATCH_CAP.set(cap);
                for t in &extra {
                    let product = Product::new(la, lb, t).unwrap();
                    let mut scratch = vec![DIRTY; product.scratch_len()];
                    for (a, b, want, label) in [(&a_ones, &b_ones, &want_ones, "ones"), (&a_rand, &b_rand, &want_rand, "rand")] {
                        let mut out = vec![DIRTY; la + lb];
                        let before = gpu::PRODUCTS.get();
                        let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                        assert_eq!(product.mul(a, b, &mut out, &mut scratch), 0);
                        assert_eq!(gpu::PRODUCTS.get(), before + 1);
                        assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                        assert_eq!(&out, want, "multi-batch (cap={cap}) mismatch ({la}x{lb} {label}, {t:?})");
                    }
                }
            }
            gpu::CHUNK_BATCH_CAP.set(usize::MAX);
        }

        // Budget decline (`device_memory64 = Some(1)`), `s == 1`, `long <= chunk_len`, and `chunk_len < s` on GPU.
        {
            let (l, s) = (edge_l, edge_s);
            let a: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
            let b: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
            let direct_t = SERIAL.with_chunk_from(None);
            let direct = Product::new(l, s, &direct_t).unwrap();
            let mut want = vec![0u64; l + s];
            direct.mul(&a, &b, &mut want, &mut vec![0u64; direct.scratch_len()]);

            // `chunk_len < s` (`chunk_len = 128 < s = 129`) on both GPU 30-bit and GPU 60-bit.
            for t in &lt_s_tunings {
                let prod = Product::new(l, s, t).unwrap();
                let mut out = vec![DIRTY; l + s];
                let mut scratch = vec![DIRTY; prod.scratch_len()];
                let before = gpu::PRODUCTS.get();
                let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                assert_eq!(prod.mul(&a, &b, &mut out, &mut scratch), 0);
                assert_eq!(gpu::PRODUCTS.get(), before + 1);
                assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                assert_eq!(out, want, "GPU chunked chunk_len < s mismatch, {t:?}");
                // `s == 1` and `long <= chunk_len` reuse on GPU.
                let mut out1 = vec![DIRTY; l + 1];
                let before = gpu::PRODUCTS.get();
                let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                prod.mul(&a, &[b[0]], &mut out1, &mut scratch);
                assert_eq!(gpu::PRODUCTS.get(), before + 1);
                assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                assert_eq!(out1, schoolbook(&a, &[b[0]])[..l + 1]);
                let mut out_short = vec![DIRTY; 200];
                let before = gpu::PRODUCTS.get();
                let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                prod.mul(&a[..100], &b[..100], &mut out_short, &mut scratch);
                assert_eq!(gpu::PRODUCTS.get(), before + 1);
                assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                assert_eq!(out_short, schoolbook(&a[..100], &b[..100])[..200]);
            }

            // Tight `device_memory64` declines `product_chunked64` cleanly back to CPU.
            let prod = Product::new(l, s, &t_tight).unwrap();
            let mut out = vec![DIRTY; l + s];
            let before = gpu::PRODUCTS.get();
            let before_chunked = gpu::CHUNKED_PRODUCTS.get();
            assert_eq!(prod.mul(&a, &b, &mut out, &mut vec![DIRTY; prod.scratch_len()]), 0);
            assert_eq!(gpu::PRODUCTS.get(), before, "budget-declined GPU64 chunked must fall back to CPU");
            assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked);
            assert_eq!(out, want, "budget-declined GPU64 chunked CPU fallback mismatch");
        }

        // Direct GPU fast-path when `least <= tier_chunk_max` (zero host scratch), plus budget
        // fallthrough from direct 60-bit to `product_chunked64`.
        {
            let (l, s) = (4096usize, 256usize);
            let a_ones = vec![u64::MAX; l];
            let b_ones = vec![u64::MAX; s];
            let a_rand: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
            let b_rand: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
            let direct = Product::new(l, s, &SERIAL.with_chunk_from(None)).unwrap();
            let (mut want_ones, mut want_rand) = (vec![0u64; l + s], vec![0u64; l + s]);
            let mut dscratch = vec![0u64; direct.scratch_len()];
            direct.mul(&a_ones, &b_ones, &mut want_ones, &mut dscratch);
            direct.mul(&a_rand, &b_rand, &mut want_rand, &mut dscratch);

            for t in &direct_fast_tunings {
                let prod = Product::new(l, s, t).unwrap();
                let mut scratch = vec![DIRTY; prod.scratch_len()];
                for (a, b, want, label) in [(&a_ones, &b_ones, &want_ones, "ones"), (&a_rand, &b_rand, &want_rand, "rand")] {
                    let mut out = vec![DIRTY; l + s];
                    let before = gpu::PRODUCTS.get();
                    let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                    assert_eq!(prod.mul(a, b, &mut out, &mut scratch), 0);
                    assert_eq!(gpu::PRODUCTS.get(), before + 1);
                    assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked, "expected direct GPU fast-path ({label}, {t:?})");
                    assert_eq!(&out, want, "direct GPU fast-path mismatch ({label}, {t:?})");
                    let mut out_least = vec![DIRTY; prod.out_len()];
                    let before = gpu::PRODUCTS.get();
                    let top = prod.mul(a, b, &mut out_least, &mut scratch);
                    assert_eq!(gpu::PRODUCTS.get(), before + 1);
                    assert_eq!(&out_least[..], &want[..l + s - 1]);
                    assert_eq!(top, want[l + s - 1]);
                }
                gpu::DECLINE.set(true);
                let mut out_fb = vec![DIRTY; l + s];
                let before = gpu::PRODUCTS.get();
                let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                assert_eq!(prod.mul(&a_rand, &b_rand, &mut out_fb, &mut scratch), 0);
                gpu::DECLINE.set(false);
                assert_eq!(gpu::PRODUCTS.get(), before);
                assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked);
                assert_eq!(out_fb, want_rand);
            }

            // Budget between chunked and direct 60-bit: `product64_whole` declines `too_large` and
            // `on_device_chunked` falls through to `product_chunked64`.
            let prod_mid = Product::new(l, s, &t_mid).unwrap();
            let mut out = vec![DIRTY; l + s];
            let before = gpu::PRODUCTS.get();
            let before_chunked = gpu::CHUNKED_PRODUCTS.get();
            assert_eq!(prod_mid.mul(&a_rand, &b_rand, &mut out, &mut vec![DIRTY; prod_mid.scratch_len()]), 0);
            assert_eq!(gpu::PRODUCTS.get(), before + 1);
            assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1, "expected fallback from direct 60-bit to product_chunked64");
            assert_eq!(out, want_rand);

            // `device_chunk64` boundary (`3 * len <= cap < 3 * direct_n`): `product64_whole` must
            // decline `too_large` and fall through to `product_chunked64`.
            let prod_cap = Product::new(l, s, &t_chunk64_cap).unwrap();
            let mut out = vec![DIRTY; l + s];
            let before = gpu::PRODUCTS.get();
            let before_chunked = gpu::CHUNKED_PRODUCTS.get();
            assert_eq!(prod_cap.mul(&a_rand, &b_rand, &mut out, &mut vec![DIRTY; prod_cap.scratch_len()]), 0);
            assert_eq!(gpu::PRODUCTS.get(), before + 1);
            assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1, "expected device_chunk64 fallthrough to product_chunked64");
            assert_eq!(out, want_rand);

            // Single-limb reuse `(1, 1)` on direct fast-path plans (both 30-bit and 60-bit).
            for t in &direct_fast_tunings {
                let prod = Product::new(l, s, t).unwrap();
                let mut out1 = vec![DIRTY; 2];
                let before = gpu::PRODUCTS.get();
                assert_eq!(prod.mul(&[u64::MAX], &[u64::MAX], &mut out1, &mut vec![DIRTY; prod.scratch_len()]), 0);
                assert_eq!(gpu::PRODUCTS.get(), before + 1);
                assert_eq!(out1, [1, u64::MAX - 1]);
            }
        }

        // Small-`s` lifted GPU chunked products on 30-bit and 60-bit (`gpu_chunk_plan32` / `gpu_chunk_plan64`).
        for (l, s) in [(16_384usize, 1usize), (16_384, 16)] {
            let a_ones = vec![u64::MAX; l];
            let b_ones = vec![u64::MAX; s];
            let a_rand: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
            let b_rand: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
            let direct = Product::new(l, s, &SERIAL.with_chunk_from(None)).unwrap();
            let (mut want_ones, mut want_rand) = (vec![0u64; l + s], vec![0u64; l + s]);
            let mut dscratch = vec![0u64; direct.scratch_len()];
            direct.mul(&a_ones, &b_ones, &mut want_ones, &mut dscratch);
            direct.mul(&a_rand, &b_rand, &mut want_rand, &mut dscratch);
            for t in &small_s_tunings {
                let prod = Product::new(l, s, t).unwrap();
                let mut scratch = vec![DIRTY; prod.scratch_len()];
                for (a, b, want, label) in [(&a_ones, &b_ones, &want_ones, "ones"), (&a_rand, &b_rand, &want_rand, "rand")] {
                    let mut out = vec![DIRTY; l + s];
                    let before = gpu::PRODUCTS.get();
                    let before_chunked = gpu::CHUNKED_PRODUCTS.get();
                    assert_eq!(prod.mul(a, b, &mut out, &mut scratch), 0);
                    assert_eq!(gpu::PRODUCTS.get(), before + 1);
                    assert_eq!(gpu::CHUNKED_PRODUCTS.get(), before_chunked + 1);
                    assert_eq!(&out, want, "lifted small-s GPU chunked mismatch ({l}x{s} {label}, {t:?})");
                }
            }
        }
    }
}

// The calls on files against the same calls in memory, and what they refuse.
#[cfg(feature = "files")]
mod files {
    use super::*;
    use std::path::{Path, PathBuf};

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let dir = std::env::temp_dir().join(format!("bigbits-ntt-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }
        fn at(&self, file: &str) -> PathBuf {
            self.0.join(file)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn put(path: &Path, words: &[u64]) {
        std::fs::write(path, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }

    fn get(path: &Path) -> Vec<u64> {
        std::fs::read(path).unwrap().as_chunks::<8>().0.iter().map(|&b| u64::from_le_bytes(b)).collect()
    }

    #[test]
    fn test_calls_on_files_are_the_calls_in_memory() {
        let dir = Dir::new("files");
        let mut rng = StdRng::seed_from_u64(0xf11e);
        for (la, lb) in [(1usize, 1usize), (300, 77), (5000, 4000), (0, 3)] {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
            put(&dir.at("a"), &a);
            put(&dir.at("b"), &b);
            for t in [SERIAL, SERIAL.with_wide(Some(0)), ON_POOL] {
                let product = Product::new(la, lb, &t).unwrap();
                let mut want = vec![0u64; la + lb];
                product.mul(&a, &b, &mut want, &mut vec![0u64; product.scratch_len()]);
                Product::mul_files(&dir.at("a"), &dir.at("b"), &dir.at("ab"), &dir.at("scratch"), &t).unwrap();
                assert!(get(&dir.at("ab")) == want, "{la} by {lb} limbs from files, {t:?}");
                assert!(!dir.at("scratch").exists(), "the scratch file outlived the call");
                Product::sqr_files(&dir.at("a"), &dir.at("aa"), &dir.at("scratch"), &t).unwrap();
                let square = Product::new(la, la, &t).unwrap();
                let mut want = vec![0u64; 2 * la];
                square.sqr(&a, &mut want, &mut vec![0u64; square.scratch_len()]);
                assert!(get(&dir.at("aa")) == want, "{la} limbs squared from files");
            }
            if la == 0 {
                continue;
            }
            let shape = Shape::Linear { a: la, b: lb };
            for conv in [Convolution::cpu32(shape, &SERIAL).unwrap(), Convolution::cpu64(shape, &ON_POOL).unwrap()] {
                conv.mul_files(&dir.at("a"), &dir.at("b"), &dir.at("c"), &dir.at("scratch")).unwrap();
                let got = get(&dir.at("c"));
                let len = conv.len();
                let want = convolved(&conv, &a, Some(&b));
                assert!((0..len).all(|k| [got[k], got[len + k], got[2 * len + k]] == want[k]), "{shape:?} from files, {conv:?}");
            }
        }
        let n = Convolution::cyclic_len64(1000).unwrap();
        let (x, y): (Vec<u64>, Vec<u64>) = ((0..n - 9).map(|_| rng.gen()).collect(), (0..n / 2).map(|_| rng.gen()).collect());
        put(&dir.at("x"), &x);
        put(&dir.at("y"), &y);
        let conv = Convolution::cpu64(Shape::Cyclic { n }, &SERIAL).unwrap();
        conv.sqr_files(&dir.at("x"), &dir.at("c"), &dir.at("scratch")).unwrap();
        let got = get(&dir.at("c"));
        assert!((0..n).all(|k| [got[k], got[n + k], got[2 * n + k]] == coefficient_sums(&x, &x, Some(n))[k]), "a cyclic square from a file");

        std::fs::write(dir.at("odd"), [1u8, 2, 3]).unwrap();
        let invalid = |r: Result<(), NttError>, kind: std::io::ErrorKind| matches!(r, Err(NttError::Io(ref e)) if e.kind() == kind);
        assert!(invalid(Product::mul_files(&dir.at("odd"), &dir.at("b"), &dir.at("o"), &dir.at("s"), &SERIAL), std::io::ErrorKind::InvalidData));
        put(&dir.at("long"), &vec![1; n + 1]);
        assert!(invalid(conv.mul_files(&dir.at("long"), &dir.at("x"), &dir.at("o"), &dir.at("s")), std::io::ErrorKind::InvalidInput));
        assert!(invalid(Product::mul_files(&dir.at("none"), &dir.at("b"), &dir.at("o"), &dir.at("s"), &SERIAL), std::io::ErrorKind::NotFound));
        put(&dir.at("s"), &[1]);
        assert!(invalid(Product::mul_files(&dir.at("a"), &dir.at("b"), &dir.at("o"), &dir.at("s"), &SERIAL), std::io::ErrorKind::AlreadyExists));
        assert!(get(&dir.at("s")) == [1], "a call wrote a scratch file that was the caller's");
        assert!(invalid(Product::mul_files(&dir.at("a"), &dir.at("b"), &dir.at("a"), &dir.at("t"), &SERIAL), std::io::ErrorKind::InvalidInput));
        assert!(invalid(Product::mul_files(&dir.at("a"), &dir.at("b"), &dir.at("o"), &dir.at("o"), &SERIAL), std::io::ErrorKind::InvalidInput));
    }

    // COR-09 & audit:67: hard-link aliasing is rejected across all 4 public file APIs without
    // truncating inputs; failures preserve existing outputs and leave no temp files behind.
    #[test]
    fn test_files_reject_hard_links_and_preserve_existing_output() {
        let dir = Dir::new("files-hardlink");
        let a_words = vec![0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888, 0x9999_aaaa_bbbb_cccc];
        let b_words = vec![0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210, 0x1357_9bdf_2468_ace0];
        let (a, b) = (dir.at("a"), dir.at("b"));
        put(&a, &a_words);
        put(&b, &b_words);
        let conv = Convolution::cpu64(Shape::Linear { a: 3, b: 3 }, &SERIAL).unwrap();
        let is_invalid = |r: Result<(), NttError>| matches!(r, Err(NttError::Io(ref e)) if e.kind() == std::io::ErrorKind::InvalidInput);

        #[cfg(unix)]
        {
            let link_out = dir.at("link_out");
            std::fs::hard_link(&a, &link_out).unwrap();
            assert!(is_invalid(Product::mul_files(&a, &b, &link_out, &dir.at("sc"), &SERIAL)));
            assert!(is_invalid(Product::sqr_files(&a, &link_out, &dir.at("sc"), &SERIAL)));
            assert!(is_invalid(conv.mul_files(&a, &b, &link_out, &dir.at("sc"))));
            assert!(is_invalid(conv.sqr_files(&a, &link_out, &dir.at("sc"))));
            assert_eq!(get(&a), a_words, "hard-linked output truncated input a");

            let link_scratch = dir.at("link_scratch");
            std::fs::hard_link(&a, &link_scratch).unwrap();
            assert!(is_invalid(Product::mul_files(&a, &b, &dir.at("out_ok"), &link_scratch, &SERIAL)));
            assert!(is_invalid(Product::sqr_files(&a, &dir.at("out_ok"), &link_scratch, &SERIAL)));
            assert!(is_invalid(conv.mul_files(&a, &b, &dir.at("out_ok"), &link_scratch)));
            assert!(is_invalid(conv.sqr_files(&a, &dir.at("out_ok"), &link_scratch)));
            assert_eq!(get(&a), a_words, "hard-linked scratch truncated input a");
            let _ = std::fs::remove_file(&link_out);
            let _ = std::fs::remove_file(&link_scratch);
        }
        let _ = is_invalid;

        // Existing destination is preserved untouched when any call fails (existing scratch or bad input).
        let sentinel = vec![0xdead_beef_cafe_babeu64; 4];
        let out = dir.at("existing_out");
        let existing_scratch = dir.at("taken_scratch");
        put(&out, &sentinel);
        put(&existing_scratch, &[7]);
        assert!(Product::mul_files(&a, &b, &out, &existing_scratch, &SERIAL).is_err());
        assert_eq!(get(&out), sentinel, "Product::mul_files clobbered existing out on scratch collision");
        assert!(Product::sqr_files(&a, &out, &existing_scratch, &SERIAL).is_err());
        assert_eq!(get(&out), sentinel, "Product::sqr_files clobbered existing out on scratch collision");
        assert!(conv.mul_files(&a, &b, &out, &existing_scratch).is_err());
        assert_eq!(get(&out), sentinel, "Convolution::mul_files clobbered existing out on scratch collision");
        assert!(conv.sqr_files(&a, &out, &existing_scratch).is_err());
        assert_eq!(get(&out), sentinel, "Convolution::sqr_files clobbered existing out on scratch collision");

        // Directory target is rejected cleanly without touching it.
        let out_dir = dir.at("dir_target");
        std::fs::create_dir(&out_dir).unwrap();
        assert!(Product::mul_files(&a, &b, &out_dir, &dir.at("fresh_sc"), &SERIAL).is_err());
        assert!(!dir.at("fresh_sc").exists(), "scratch file leaked on directory target failure");

        // Overwriting an existing `out` atomically on success leaves no temporary files behind.
        Product::mul_files(&a, &b, &out, &dir.at("sc_ok"), &SERIAL).unwrap();
        let want = schoolbook(&a_words, &b_words);
        assert_eq!(get(&out), want[..a_words.len() + b_words.len()]);
        Product::sqr_files(&a, &out, &dir.at("sc_ok"), &SERIAL).unwrap();
        assert_eq!(get(&out), schoolbook(&a_words, &a_words)[..2 * a_words.len()]);
        conv.mul_files(&a, &b, &out, &dir.at("sc_ok")).unwrap();
        conv.sqr_files(&a, &out, &dir.at("sc_ok")).unwrap();
        for entry in std::fs::read_dir(&dir.0).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.starts_with(".bigbits-ntt-tmp-"), "leftover staging temp file: {name}");
        }
    }

    // OPT-01: `Product::mul_files` automatically inherits `ProductMode::Chunked` with smaller scratch.
    #[test]
    fn test_files_chunked_product() {
        let dir = Dir::new("files-chunked");
        let mut rng = StdRng::seed_from_u64(0xf11e_c400);
        let (la, lb) = (18_000usize, 512usize);
        let a: Vec<u64> = (0..la).map(|_| edge_limb(&mut rng)).collect();
        let b: Vec<u64> = (0..lb).map(|_| edge_limb(&mut rng)).collect();
        put(&dir.at("a"), &a);
        put(&dir.at("b"), &b);
        let direct_t = Tuning::preset(1).with_chunk_from(None);
        let direct = Product::new(la, lb, &direct_t).unwrap();
        let mut want = vec![0u64; la + lb];
        direct.mul(&a, &b, &mut want, &mut vec![0u64; direct.scratch_len()]);
        for t in [Tuning::preset(1), Tuning::preset(1).with_wide(Some(0)), ON_POOL.with_chunk_from(Some(1 << 14))] {
            let plan = Product::new(la, lb, &t).unwrap();
            assert!(matches!(plan.mode(), Some(ProductMode::Chunked { .. })), "expected Chunked for mul_files, {t:?}");
            Product::mul_files(&dir.at("a"), &dir.at("b"), &dir.at("ab"), &dir.at("scratch"), &t).unwrap();
            assert!(!dir.at("scratch").exists(), "chunked scratch file outlived mul_files");
            assert_eq!(get(&dir.at("ab")), want, "chunked mul_files mismatch, {t:?}");
        }
    }
}

// COR-01: accumulating into a 60-bit `forward()` spectrum (not `zeroed()`), single & fused,
// including subtraction and batches > TERMS_BATCH (8), plus skipped empty leading terms.
#[test]
fn test_spectra64_accumulate_into_forward() {
    let mut rng = StdRng::seed_from_u64(0xc001);
    let add_signed = |dst: &mut [[u64; 3]], x: &[u64]| {
        for (k, &v) in x.iter().enumerate() {
            let (s0, c0) = dst[k][0].overflowing_add(v);
            let (s1, c1) = dst[k][1].overflowing_add(c0 as u64);
            dst[k] = [s0, s1, dst[k][2].wrapping_add(c1 as u64)];
        }
    };
    let check_case = |plan: &SpectrumPlan, a: &[u64], b: &[u64], c: &[u64], terms: &[BatchTerm]| {
        let len = plan.len();
        let w = plan.spectrum_len();
        let xs = [b.to_vec(), c.to_vec()];
        let mut want: Vec<[u64; 3]> = batch_sums(&xs, terms, len).iter().map(|v| [v[0], v[1], v[2]]).collect();
        add_signed(&mut want, a);

        let (mut sb, mut sc, mut se) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
        let (sp_b, sp_c, sp_e) = (plan.forward(b, &mut sb), plan.forward(c, &mut sc), plan.forward(&[], &mut se));
        let ops = [&sp_b, &sp_c];

        // 1. One term at a time into `forward(a)`, starting with a skipped empty term to verify `wide` stays set.
        let mut s1 = vec![0u64; w];
        let mut acc1 = plan.forward(a, &mut s1);
        acc1.mul_add(&sp_e, &sp_b);
        for term in terms {
            acc1.mul_add_shifted(ops[term.a], ops[term.b], term.shift, if term.minus { Sign::Minus } else { Sign::Plus });
        }
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        plan.invert(acc1, &mut lo, &mut mid, &mut hi).unwrap();
        let got1: Vec<[u64; 3]> = (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect();
        assert_eq!(got1, want, "COR-01 single mul_add_shifted into forward({len})");

        // 2. Fused `mul_add_terms` into `forward(a)` with a leading empty term.
        let mut s2 = vec![0u64; w];
        let mut acc2 = plan.forward(a, &mut s2);
        let mut list: Vec<(&Spectrum, &Spectrum, u64, Sign)> = vec![(&sp_e, &sp_b, 0, Sign::Plus)];
        list.extend(terms.iter().map(|term| (ops[term.a], ops[term.b], term.shift, if term.minus { Sign::Minus } else { Sign::Plus })));
        acc2.mul_add_terms(&list);
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        plan.invert(acc2, &mut lo, &mut mid, &mut hi).unwrap();
        let got2: Vec<[u64; 3]> = (0..len).map(|k| [lo[k], mid[k], hi[k]]).collect();
        assert_eq!(got2, want, "COR-01 fused mul_add_terms into forward({len})");
    };

    // Exact audit reproducer: all-MAX operands, Minus into forward.
    let plan = SpectrumPlan::cpu64(8, Bound::Signed(170), &SERIAL).unwrap();
    check_case(&plan, &[1, 1], &[u64::MAX, u64::MAX], &[u64::MAX, 1], &[BatchTerm { a: 0, b: 0, shift: 0, minus: true }]);
    check_case(&plan, &[u64::MAX; 4], &[u64::MAX; 4], &[u64::MAX; 3], &[BatchTerm { a: 0, b: 0, shift: 0, minus: false }]);

    for (round, len) in [12usize, 16, 64, 135, 300].into_iter().enumerate() {
        let t = [SERIAL, ON_POOL, SERIAL.with_twist_run(16)][round % 3];
        let plan = SpectrumPlan::cpu64(len, Bound::Signed(176), &t).unwrap();
        let l = (len / 4).max(1);
        let a: Vec<u64> = (0..len).map(|_| rng.gen::<u64>()).collect();
        let b: Vec<u64> = (0..l).map(|_| rng.gen::<u64>() >> 10).collect();
        let c: Vec<u64> = (0..l).map(|_| rng.gen::<u64>() >> 10).collect();
        // Exercise 1, 2, and 11 (> TERMS_BATCH = 8) terms, plain + shifted + Minus + Plus.
        let one_minus = vec![BatchTerm { a: 0, b: 1, shift: 0, minus: true }];
        let two_mixed = vec![
            BatchTerm { a: 0, b: 1, shift: 0, minus: true },
            BatchTerm { a: 1, b: 0, shift: 64 * (l / 2) as u64 + 7, minus: false },
        ];
        let eleven: Vec<BatchTerm> = (0..11)
            .map(|j| BatchTerm {
                a: j % 2,
                b: (j / 2) % 2,
                shift: if j % 3 == 0 { 0 } else { 64 * (j % (l + 1)) as u64 + (j as u64 % 5) },
                minus: j % 2 == 0,
            })
            .collect();
        check_case(&plan, &a, &b, &c, &one_minus);
        check_case(&plan, &a, &b, &c, &two_mixed);
        check_case(&plan, &a, &b, &c, &eleven);
    }
}

// COR-02: overflowing `a + b - 1` returns `Err(TooLarge)` and `takes()` returns `false` without wrapping.
#[test]
fn test_overflowing_product_and_convolution_lengths_error() {
    let bad = [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, 2), (usize::MAX / 2 + 2, usize::MAX / 2 + 2), (usize::MAX, usize::MAX)];
    for (a, b) in bad {
        let shape = Shape::Linear { a, b };
        assert!(matches!(Product::new(a, b, &SERIAL), Err(NttError::TooLarge { .. })), "Product::new({a}, {b})");
        assert!(matches!(Product::table_len(a, b, &SERIAL), Err(NttError::TooLarge { .. })), "Product::table_len({a}, {b})");
        assert!(matches!(Convolution::cpu32(shape, &SERIAL), Err(NttError::TooLarge { .. })), "Convolution::cpu32({a}, {b})");
        assert!(matches!(Convolution::cpu64(shape, &SERIAL), Err(NttError::TooLarge { .. })), "Convolution::cpu64({a}, {b})");
        assert!(matches!(Convolution::table_len32(shape), Err(NttError::TooLarge { .. })), "Convolution::table_len32({a}, {b})");
        assert!(matches!(Convolution::table_len64(shape), Err(NttError::TooLarge { .. })), "Convolution::table_len64({a}, {b})");
        assert!(dev::ntt_product_scratch_len(a, b, &SERIAL).is_err(), "ntt_product_scratch_len({a}, {b})");
    }
    let prod = Product::new(4, 4, &SERIAL).unwrap();
    assert!(!prod.takes(usize::MAX, 2) && !prod.takes(2, usize::MAX) && !prod.takes(usize::MAX, usize::MAX));
    for conv in [Convolution::cpu32(Shape::Linear { a: 4, b: 4 }, &SERIAL).unwrap(), Convolution::cpu64(Shape::Linear { a: 4, b: 4 }, &SERIAL).unwrap()] {
        assert!(!conv.takes(usize::MAX, 2) && !conv.takes(2, usize::MAX) && !conv.takes(usize::MAX, usize::MAX));
        assert!(conv.takes(0, usize::MAX) && conv.takes(usize::MAX, 0));
    }
}

// COR-03: 60-bit planner respects the target's address-space `MAX_SIZE64` limit.
#[test]
fn test_size64_respects_address_space_limit() {
    assert!(MAX_SIZE64.checked_mul(6 * core::mem::size_of::<u64>()).is_some_and(|bytes| bytes <= isize::MAX as usize));
    assert!(ntt_size64(MAX_SIZE64 + 1, 1).is_err());
    #[cfg(target_pointer_width = "32")]
    {
        assert!(ntt_size64(50_000_000, 1).is_err());
        assert!(matches!(Convolution::cpu64(Shape::Cyclic { n: 45 << 24 }, &SERIAL), Err(NttError::TooLarge { .. })));
        assert!(matches!(SpectrumPlan::cpu64(50_000_000, Bound::Terms(1), &SERIAL), Err(NttError::TooLarge { .. })));
    }
}

// COR-04, audit:66, and reach saturation: degree renormalization, fresh fold, `invert_band`
// overflow check, `reach` saturation, and `Term.limbs: u64` exact modulo reduction.
#[test]
fn test_spectrum_deg_reach_band_and_large_shift_bounds() {
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };
    for pool in [true, false] {
        for t in [SERIAL, ON_POOL] {
            let bound = Bound::Bits(128);
            let plan = if pool { SpectrumPlan::cpu32(8, bound, &t) } else { SpectrumPlan::cpu64(8, bound, &t) }.unwrap();
            let w = plan.spectrum_len();

            // 1. 35x square() of [1] stays exact (reproduces COR-04a).
            let mut sbuf = vec![0u64; w];
            let mut s = plan.forward(&[1], &mut sbuf);
            for _ in 0..35 {
                s.square();
            }
            let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
            plan.invert(s, &mut lo, &mut mid, &mut hi).unwrap();
            assert_eq!(lo[0], 1, "35x square of 1 pool={pool}");
            assert!(lo[1..].iter().all(|&v| v == 0) && mid == [0; 8] && hi == [0; 8]);

            // 2. Non-trivial value crossing `DEG_CAP` triggers `Scale32`/`Scale64` and stays exact.
            let val = [0x1234_5678_9abc_def0u64, 42];
            let (mut ba, mut bone, mut bval, mut bacc) = (vec![0u64; w], vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let mut a = plan.forward(&[1], &mut ba);
            let one = plan.forward(&[1], &mut bone);
            let y = plan.forward(&val, &mut bval);
            for _ in 0..30 {
                a.square(); // deg = 2^30 - 1
            }
            a.mul_assign(&y); // deg = 2^30 == DEG_CAP
            // Also test fresh fold (`into = 0`) when `x.deg + y.deg + 1 > DEG_CAP` in `mul_add` & `mul_add_terms`.
            let mut acc = plan.zeroed(&mut bacc);
            acc.mul_add(&a, &one);
            let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
            plan.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
            assert_eq!((lo[0], lo[1], lo[2], mid, hi), (val[0], val[1], 0, [0; 8], [0; 8]), "fresh fold mul_add pool={pool}");

            let mut acc = plan.zeroed(&mut bacc);
            acc.mul_add_terms(&[(&a, &one, 0, Sign::Plus), (&one, &y, 64, Sign::Plus)]);
            let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
            plan.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
            assert_eq!(lo[0], val[0], "fresh fold mul_add_terms[0] pool={pool}");
            assert_eq!(lo[1], val[1].wrapping_add(val[0]), "fresh fold mul_add_terms[1] pool={pool}");
            assert_eq!(lo[2], val[1], "fresh fold mul_add_terms[2] pool={pool}");
            assert!(mid[0] == 0 && mid[1] == (val[1].checked_add(val[0]).is_none() as u64) && mid[2] == 0);

            // Now cross DEG_CAP in `pointwise` (`new_deg = 2^30 + 1 > DEG_CAP`) -> Scale32/Scale64!
            a.mul_assign(&one);
            a.square();
            let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
            plan.invert(a, &mut lo, &mut mid, &mut hi).unwrap();
            let want = coefficient_sums(&val, &val, None);
            for k in 0..8 {
                assert_eq!([lo[k], mid[k], hi[k]], want.get(k).copied().unwrap_or([0; 3]), "Scale32/64 pool={pool} k={k}");
            }

            // 3. `invert_band` overflow check (COR-04b).
            refused("invert_band from=usize::MAX len=1", &mut || {
                let mut buf = vec![0u64; w];
                let s = plan.forward(&[1], &mut buf);
                let (mut lo, mut mid, mut hi) = ([0u64; 1], [0u64; 1], [0u64; 1]);
                let _ = plan.invert_band(s, usize::MAX, &mut lo, &mut mid, &mut hi);
            });
            refused("invert_band from=usize::MAX len=0", &mut || {
                let mut buf = vec![0u64; w];
                let s = plan.forward(&[1], &mut buf);
                let _ = plan.invert_band(s, usize::MAX, &mut [], &mut [], &mut []);
            });

            // 4. `reach` saturation across mul_add_shifted, square, mul_assign, mul_add_terms (COR-04c).
            let mut bacc = vec![0u64; w];
            let mut acc = plan.zeroed(&mut bacc);
            acc.mul_add_shifted(&one, &one, u64::MAX, Sign::Plus);
            acc.square();
            acc.mul_assign(&one);
            acc.mul_add_terms(&[(&one, &one, u64::MAX, Sign::Plus), (&one, &one, u64::MAX, Sign::Minus)]);
            refused("invert saturated reach", &mut || {
                let mut bacc2 = vec![0u64; w];
                let mut acc2 = plan.zeroed(&mut bacc2);
                acc2.mul_add_shifted(&one, &one, u64::MAX, Sign::Plus);
                acc2.square();
                let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                let _ = plan.invert(acc2, &mut lo, &mut mid, &mut hi);
            });
        }
    }

    // 5. audit:66: `Term.limbs: u64` reduces `limbs % n` in `u64` without clamping to `u32::MAX` on 32-bit.
    // On n = 12 (non-power-of-two): `(2^32 + 5) % 12 == 9`, whereas `u32::MAX % 12 == 3`.
    let plan = SpectrumPlan::cpu64(12, Bound::Terms(4), &SERIAL).unwrap();
    let w = plan.spectrum_len();
    let (mut bx, mut b1, mut b2) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
    let x = plan.forward(&[7, 13], &mut bx);
    let mut big = plan.zeroed(&mut b1);
    let mut small = plan.zeroed(&mut b2);
    let limbs = (1u64 << 32) + 5;
    big.mul_add_shifted(&x, &x, limbs * 64 + 11, Sign::Plus);
    small.mul_add_shifted(&x, &x, (limbs % 12) * 64 + 11, Sign::Plus);
    assert_eq!(big.words(), small.words(), "large 64-bit limb shift must reduce modulo n without u32 clamp");
}

// COR-05 & OPT-06: empty operands zero outputs cleanly on both CPU tiers, linear and cyclic.
#[test]
fn test_empty_operands_in_convolutions() {
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };
    for shape in [Shape::Linear { a: 1, b: 1 }, Shape::Linear { a: 7, b: 3 }, Shape::Cyclic { n: 16 }] {
        for t in [SERIAL, ON_POOL] {
            for conv in [Convolution::cpu32(shape, &t).unwrap(), Convolution::cpu64(shape, &t).unwrap()] {
                let len = conv.len();
                let mut scratch = vec![DIRTY; conv.scratch_len()];
                if matches!(shape, Shape::Linear { a: 1, b: 1 }) {
                    assert!(conv.takes(0, 2) && conv.takes(2, 0));
                }
                for (x, y) in [(&[][..], &[3u64, 4][..]), (&[3u64, 4][..], &[][..]), (&[][..], &[][..])] {
                    let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                    conv.mul(x, y, &mut lo, &mut mid, &mut hi, &mut scratch).unwrap();
                    assert!(lo.iter().all(|&v| v == 0) && mid.iter().all(|&v| v == 0) && hi.iter().all(|&v| v == 0), "empty mul {shape:?}");
                }
                let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                conv.sqr(&[], &mut lo, &mut mid, &mut hi, &mut scratch).unwrap();
                assert!(lo.iter().all(|&v| v == 0) && mid.iter().all(|&v| v == 0) && hi.iter().all(|&v| v == 0), "empty sqr {shape:?}");

                // Output & scratch length assertions still fire on empty operands.
                refused("short output on empty mul", &mut || {
                    let (mut lo, mut mid, mut hi) = (vec![0u64; len - 1], vec![0u64; len], vec![0u64; len]);
                    let _ = conv.mul(&[], &[1], &mut lo, &mut mid, &mut hi, &mut scratch);
                });
                if conv.scratch_len() > 0 {
                    refused("short scratch on empty mul", &mut || {
                        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
                        let mut short = vec![0u64; conv.scratch_len() - 1];
                        let _ = conv.mul(&[], &[1], &mut lo, &mut mid, &mut hi, &mut short);
                    });
                }
            }
        }
    }
}

// COR-06: `SpectrumPlan` identity checks include `min_len` and `bound`, even when physical prime sizes match.
#[test]
fn test_spectra_plan_key_rejects_mismatched_len_or_bound() {
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };
    for pool in [true, false] {
        let p1 = if pool { SpectrumPlan::cpu32(100, Bound::Bits(100), &SERIAL) } else { SpectrumPlan::cpu64(100, Bound::Bits(100), &SERIAL) }.unwrap();
        let p2 = if pool { SpectrumPlan::cpu32(120, Bound::Bits(100), &SERIAL) } else { SpectrumPlan::cpu64(120, Bound::Bits(100), &SERIAL) }.unwrap();
        let p3 = if pool { SpectrumPlan::cpu32(100, Bound::Signed(140), &SERIAL) } else { SpectrumPlan::cpu64(100, Bound::Signed(140), &SERIAL) }.unwrap();
        assert_eq!(plan_primes(&p1), plan_primes(&p2), "test setup expects identical prime sizes for min_len test");
        assert_eq!(plan_primes(&p1), plan_primes(&p3), "test setup expects identical prime sizes for bound test");
        let w = p1.spectrum_len();
        refused("invert with different min_len", &mut || {
            let mut b = vec![0u64; w];
            let s = p1.forward(&[1], &mut b);
            let (mut lo, mut mid, mut hi) = (vec![0u64; 100], vec![0u64; 100], vec![0u64; 100]);
            let _ = p2.invert(s, &mut lo, &mut mid, &mut hi);
        });
        refused("invert with different bound", &mut || {
            let mut b = vec![0u64; w];
            let s = p1.forward(&[1], &mut b);
            let (mut lo, mut mid, mut hi) = (vec![0u64; 100], vec![0u64; 100], vec![0u64; 100]);
            let _ = p3.invert(s, &mut lo, &mut mid, &mut hi);
        });
        refused("mul_add with different min_len", &mut || {
            let (mut b1, mut b2) = (vec![0u64; w], vec![0u64; w]);
            let s1 = p1.forward(&[1], &mut b1);
            p2.zeroed(&mut b2).mul_add(&s1, &s1);
        });
        refused("mul_add with different bound", &mut || {
            let (mut b1, mut b3) = (vec![0u64; w], vec![0u64; w]);
            let s1 = p1.forward(&[1], &mut b1);
            p3.zeroed(&mut b3).mul_add(&s1, &s1);
        });
    }
}

// COR-07: `SpectrumPlan::forward` rejects non-empty input when `min_len == 0` and accepts `&[]`.
#[test]
fn test_zero_len_spectrum_plan_forward_contract() {
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };
    for plan in [SpectrumPlan::cpu32(0, Bound::Bits(64), &SERIAL).unwrap(), SpectrumPlan::cpu64(0, Bound::Bits(64), &SERIAL).unwrap()] {
        let mut buf = vec![0u64; plan.spectrum_len()];
        let s = plan.forward(&[], &mut buf);
        plan.invert(s, &mut [], &mut [], &mut []).unwrap();
        refused("forward(&[42]) on 0-len plan", &mut || {
            let mut buf = vec![0u64; plan.spectrum_len()];
            let _ = plan.forward(&[42], &mut buf);
        });
    }
}

// COR-10: a 1-thread rayon pool stays off the pool (`!on_pool()`) even when a floor is reached.
#[cfg(feature = "std")]
#[test]
fn test_one_thread_pool_stays_off_pool() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            assert!(!placed(Some(0), 1, &SERIAL, |t| t.on_pool()), "1-thread pool set on_pool = true");
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        assert_eq!(rayon::current_num_threads(), 1);
        rayon::scope(|_| {
            assert!(!placed(Some(0), 1, &SERIAL, |t| t.on_pool()), "1-thread wasm pool set on_pool = true");
        });
    }
}

#[test]
fn test_graduated_pool_budget_and_bit_identity() {
    use super::{pool_budget_for, split_budget_raw};

    // Apple Silicon uses 128 B lines, others 64 B.
    if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        assert_eq!(Tuning::preset(1).line(), 128);
    } else {
        assert_eq!(Tuning::preset(1).line(), 64);
    }

    // Graduated task budgets: `1` below floor or on a 1-thread pool, `24` balanced stealable tasks
    // at `1x floor` (`(work * 6) / floor * 4`), promoting to `usize::MAX` once `tasks >= 2 * pool`
    // (immediately at `1x floor` for 2–12t pools; smoothly graduated on 16–64+t pools).
    assert_eq!(pool_budget_for(None, 1_000_000, 8), 1);
    assert_eq!(pool_budget_for(Some(100), 99, 8), 1);
    assert_eq!(pool_budget_for(Some(100), 100, 1), 1);
    assert_eq!(pool_budget_for(Some(0), 1, 8), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 2), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 4), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 6), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 8), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 12), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 16), 24);
    assert_eq!(pool_budget_for(Some(100), 120, 16), 28);
    assert_eq!(pool_budget_for(Some(100), 134, 16), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 24), 24);
    assert_eq!(pool_budget_for(Some(100), 150, 24), 36);
    assert_eq!(pool_budget_for(Some(100), 200, 24), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 32), 24);
    assert_eq!(pool_budget_for(Some(100), 200, 32), 48);
    assert_eq!(pool_budget_for(Some(100), 267, 32), usize::MAX);
    assert_eq!(pool_budget_for(Some(100), 100, 64), 24);
    assert_eq!(pool_budget_for(Some(100), 200, 64), 48);
    assert_eq!(pool_budget_for(Some(100), 400, 64), 96);
    assert_eq!(pool_budget_for(Some(100), 534, 64), usize::MAX);

    // Budget splitting conserves sub-pool budgets and keeps full-pool (`usize::MAX`) unbounded.
    assert_eq!(split_budget_raw(1, 2, 3), (1, 1));
    assert_eq!(split_budget_raw(usize::MAX, 2, 3), (usize::MAX, usize::MAX));
    assert_eq!(split_budget_raw(24, 1, 2), (8, 16));
    assert_eq!(split_budget_raw(24, 1, 1), (12, 12));
    for budget in 2..=24usize {
        for (wl, wr) in [(1usize, 1usize), (1, 2), (2, 3), (3, 5), (4, 1)] {
            let (l, r) = split_budget_raw(budget, wl, wr);
            assert!(l >= 1 && r >= 1 && l + r == budget, "budget={budget} ({wl},{wr}) -> ({l},{r})");
        }
    }

    // Bit-identical outputs across every sub-pool budget (2..=7) and full pool for 30-bit and 60-bit
    // products, squares, chunked products, convolutions, spectra, and lent tables.
    let mut rng = StdRng::seed_from_u64(0x6dad_u64.wrapping_add(0x600d));
    let a: Vec<u64> = (0..1024).map(|_| rng.gen()).collect();
    let b: Vec<u64> = (0..1024).map(|_| rng.gen()).collect();
    let long: Vec<u64> = (0..4096).map(|_| rng.gen()).collect();
    let short: Vec<u64> = (0..256).map(|_| rng.gen()).collect();

    for wide in [false, true] {
        let base = if wide { ON_POOL.with_wide(Some(0)) } else { ON_POOL.with_wide(None) }
            .with_cut_light(Cut { least: 64, count: 2 })
            .with_cut_stage(Cut { least: 64, count: 1 })
            .with_cut_core(Cut { least: 64, count: 1 })
            .with_cut_crt(Cut { least: 64, count: 2 })
            .with_cut_last(Cut { least: 64, count: 2 });
        let serial = base.with_pool_from(None).with_pool_from64(None);
        let p_ser = Product::new(a.len(), b.len(), &serial).unwrap();
        let mut want_mul = vec![0u64; a.len() + b.len()];
        let mut want_sqr = vec![0u64; 2 * a.len()];
        let mut scr_ser = vec![0u64; p_ser.scratch_len()];
        p_ser.mul(&a, &b, &mut want_mul, &mut scr_ser);
        p_ser.sqr(&a, &mut want_sqr, &mut scr_ser);

        // Chunked unbalanced product reference.
        let ch_ser = serial.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(512).with_chunk_max64(512);
        let pc_ser = Product::new(long.len(), short.len(), &ch_ser).unwrap();
        let mut want_ch = vec![0u64; long.len() + short.len()];
        let mut scr_ch = vec![0u64; pc_ser.scratch_len()];
        pc_ser.mul(&long, &short, &mut want_ch, &mut scr_ch);

        // SpectrumPlan reference (leave room for the 3-limb shift).
        let sp_len = a.len() + b.len() + 4;
        let sp_ser = SpectrumPlan::cpu(sp_len, Bound::Terms(a.len() as u64), &serial).unwrap();
        let mut s_x = vec![0u64; sp_ser.spectrum_len()];
        let mut s_y = vec![0u64; sp_ser.spectrum_len()];
        let mut s_a = vec![0u64; sp_ser.spectrum_len()];
        let sx = sp_ser.forward(&a, &mut s_x);
        let sy = sp_ser.forward(&b, &mut s_y);
        let mut acc = sp_ser.zeroed(&mut s_a);
        acc.mul_add_shifted(&sx, &sy, 64 * 3 + 7, Sign::Plus);
        let (mut w_lo, mut w_mid, mut w_hi) = (vec![0u64; sp_len], vec![0u64; sp_len], vec![0u64; sp_len]);
        sp_ser.invert(acc, &mut w_lo, &mut w_mid, &mut w_hi).unwrap();

        for budget in [2usize, 3, 4, 5, 6, 7, usize::MAX] {
            // Test direct sub-pool budgets via `with_budget` (both outside and inside rayon).
            let tb = base.with_pool_from(None).with_pool_from64(None).with_budget(budget);
            let p = Product::new(a.len(), b.len(), &tb).unwrap();
            let mut got_mul = vec![0u64; a.len() + b.len()];
            let mut got_sqr = vec![0u64; 2 * a.len()];
            let mut scr = vec![0u64; p.scratch_len()];
            p.mul(&a, &b, &mut got_mul, &mut scr);
            p.sqr(&a, &mut got_sqr, &mut scr);
            assert_eq!(got_mul, want_mul, "mul mismatch wide={wide} budget={budget}");
            assert_eq!(got_sqr, want_sqr, "sqr mismatch wide={wide} budget={budget}");

            // Lent tables under sub-pool budget.
            let mut tbl = vec![0u64; Product::table_len(a.len(), b.len(), &tb).unwrap()];
            let pl = Product::new_in(a.len(), b.len(), &mut tbl, &tb).unwrap();
            let mut got_lent = vec![0u64; a.len() + b.len()];
            pl.mul(&a, &b, &mut got_lent, &mut scr);
            assert_eq!(got_lent, want_mul, "lent mul mismatch wide={wide} budget={budget}");

            // Chunked product under sub-pool budget.
            let ch_b = tb.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(512).with_chunk_max64(512);
            let pc = Product::new(long.len(), short.len(), &ch_b).unwrap();
            let mut got_ch = vec![0u64; long.len() + short.len()];
            let mut scr_c = vec![0u64; pc.scratch_len()];
            pc.mul(&long, &short, &mut got_ch, &mut scr_c);
            assert_eq!(got_ch, want_ch, "chunked mul mismatch wide={wide} budget={budget}");

            // SpectrumPlan under sub-pool budget.
            let sp = SpectrumPlan::cpu(sp_len, Bound::Terms(a.len() as u64), &tb).unwrap();
            let sx = sp.forward(&a, &mut s_x);
            let sy = sp.forward(&b, &mut s_y);
            let mut acc = sp.zeroed(&mut s_a);
            acc.mul_add_shifted(&sx, &sy, 64 * 3 + 7, Sign::Plus);
            let (mut g_lo, mut g_mid, mut g_hi) = (vec![0u64; sp_len], vec![0u64; sp_len], vec![0u64; sp_len]);
            sp.invert(acc, &mut g_lo, &mut g_mid, &mut g_hi).unwrap();
            assert_eq!((&g_lo, &g_mid, &g_hi), (&w_lo, &w_mid, &w_hi), "spectrum mismatch wide={wide} budget={budget}");
        }
    }
}

// COR-11: signed `ScaledCrt32::limbs` and `ScaledCrt64::limbs` agree with bulk signed CRT.
#[test]
fn test_signed_scaled_crt_limbs_match_bulk() {
    let mut rng = StdRng::seed_from_u64(0xc011);
    // Test 5-prime and 6-prime 30-bit signed CRT.
    for (sizes, bits) in [(ntt_sizes32(64, 4).unwrap(), 145u32), (cyclic32(128, Bound::Signed(176)).unwrap(), 176u32)] {
        let crt = CRT32.scaled(&sizes).signed(bits);
        let k = sizes.cnt;
        let len = 32;
        let res_vecs: Vec<Vec<u32>> = (0..k).map(|j| {
            let p = NTT_POOL[sizes.primes[j]];
            (0..len).map(|i| match i {
                0 => 0,
                1 => 1,
                2 => p - 1,
                3 => p - 2,
                _ => rng.gen_range(0..p),
            }).collect()
        }).collect();
        let res_refs: Vec<&[u32]> = res_vecs.iter().map(|v| v.as_slice()).collect();
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        crt.crt(&res_refs, &mut lo, &mut mid, &mut hi, &SERIAL);
        for i in 0..len {
            let r: Vec<u32> = (0..k).map(|j| res_vecs[j][i]).collect();
            assert_eq!(crt.limbs(&r), [lo[i], mid[i], hi[i]], "ScaledCrt32::limbs signed ({k} primes, i={i})");
        }
    }
    // Test 60-bit signed CRT.
    let crt64 = CRT64.scaled(64).signed(176);
    let len = 32;
    let res64: [Vec<u64>; 3] = core::array::from_fn(|j| {
        let p = NTT_PRIMES64[j];
        (0..len).map(|i| match i {
            0 => 0,
            1 => 1,
            2 => p - 1,
            3 => p - 2,
            _ => rng.gen_range(0..p),
        }).collect()
    });
    let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
    crt64.crt([&res64[0], &res64[1], &res64[2]], &mut lo, &mut mid, &mut hi);
    for i in 0..len {
        assert_eq!(crt64.limbs([res64[0][i], res64[1][i], res64[2][i]]), [lo[i], mid[i], hi[i]], "ScaledCrt64::limbs signed (i={i})");
    }
}

// COR-14: `cyclic32` and `cyclic64` agree on error precedence (`TooLarge` before `NotASize`).
#[test]
fn test_cyclic_error_precedence_parity() {
    assert!(matches!(cyclic32(11, Bound::Bits(190)), Err(NttError::TooLarge { .. })));
    assert!(matches!(cyclic64(11, Bound::Bits(190)), Err(NttError::TooLarge { .. })));
    assert!(matches!(cyclic32(11, Bound::Terms(1)), Err(NttError::NotASize { n: 11 })));
    assert!(matches!(cyclic64(11, Bound::Terms(1)), Err(NttError::NotASize { n: 11 })));
}

// COR-15: safe `dev` transforms, convolutions, and table builders validate sizes, table coverage,
// and slice bounds in release (not just debug), without poisoning global caches.
#[test]
fn test_dev_entry_points_validate_in_release() {
    let refused = |what: &str, f: &mut dyn FnMut()| {
        assert!(!cfg!(panic = "unwind") || std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{what} was not refused");
    };

    // Short 30-bit twiddle table (16 points) passed to 32-point transforms & convolutions.
    let mut tw_buf16 = vec![0u64; 16];
    let tw16 = SliceNTTTwidles::<P1>::build(&mut tw_buf16);
    refused("dev::ntt32 short table", &mut || dev::ntt32::<P1, NTTForward>(&mut [0u32; 32], &tw16, &SERIAL));
    refused("dev::transform32 short table", &mut || dev::transform32::<P1, NTTForward>(&mut [0u32; 32], &tw16, &SERIAL));
    refused("dev::ntt_one_lane short table", &mut || dev::ntt_one_lane::<P1, NTTForward>(&mut [0u32; 32], &tw16, &SERIAL));
    refused("dev::ntt_convolution32 short table", &mut || {
        dev::ntt_convolution32::<P1>(&[1; 8], &[1; 8], &mut [0u32; 32], &tw16, &mut [0u32; 32], &SERIAL);
    });
    refused("dev::ntt_sqr_convolution32 short table", &mut || {
        dev::ntt_sqr_convolution32::<P1>(&[1; 8], &mut [0u32; 32], &tw16, &SERIAL);
    });

    // Non-smooth (len 11) and unsupported radix-7 (len 14) on 30-bit transforms even with oversized valid table.
    let mut tw_buf64 = vec![0u64; 64];
    let tw64 = SliceNTTTwidles::<P1>::build(&mut tw_buf64);
    for bad_len in [11usize, 14] {
        refused("dev::ntt32 bad len", &mut || dev::ntt32::<P1, NTTForward>(&mut vec![0u32; bad_len], &tw64, &SERIAL));
        refused("dev::transform32 bad len", &mut || dev::transform32::<P1, NTTForward>(&mut vec![0u32; bad_len], &tw64, &SERIAL));
        refused("dev::ntt_one_lane bad len", &mut || dev::ntt_one_lane::<P1, NTTForward>(&mut vec![0u32; bad_len], &tw64, &SERIAL));
    }

    // Short 60-bit twiddle table (16 points) and invalid len (11) & oversized `a_buf` under `fills64`.
    let mut tw64_buf16 = vec![0u64; 32];
    let tw64_16 = SliceNTTTwidles64::<Q1>::build(&mut tw64_buf16);
    refused("dev::ntt64 short table", &mut || dev::ntt64::<Q1, NTTForward>(&mut [0u64; 32], &tw64_16, &SERIAL));
    refused("dev::ntt64_reduced short table", &mut || dev::ntt64_reduced::<Q1, NTTForward>(&mut [0u64; 32], &tw64_16));
    refused("dev::ntt_convolution64 short table", &mut || {
        dev::ntt_convolution64::<Q1>(&[1; 8], &[1; 8], &mut [0u64; 32], &tw64_16, &mut [0u64; 32], &SERIAL);
    });
    refused("dev::ntt_sqr_convolution64 short table", &mut || {
        dev::ntt_sqr_convolution64::<Q1>(&[1; 8], &mut [0u64; 32], &tw64_16, &SERIAL);
    });
    refused("dev::ntt64 bad len 11", &mut || dev::ntt64::<Q1, NTTForward>(&mut [0u64; 11], &tw64_16, &SERIAL));
    refused("dev::ntt64_reduced bad len 11", &mut || dev::ntt64_reduced::<Q1, NTTForward>(&mut [0u64; 11], &tw64_16));
    refused("dev::ntt_convolution64 oversized a under fills64", &mut || {
        dev::ntt_convolution64::<Q1>(&[1; 17], &[1; 4], &mut [0u64; 16], &tw64_16, &mut [0u64; 16], &SERIAL);
    });
    refused("dev::ntt_sqr_convolution64 oversized a under fills64", &mut || {
        dev::ntt_sqr_convolution64::<Q1>(&[1; 17], &mut [0u64; 16], &tw64_16, &SERIAL);
    });

    // Table builders reject invalid sizes and odd buffer lengths.
    refused("SliceNTTTwidles::build(0)", &mut || { let _ = SliceNTTTwidles::<P1>::build(&mut []); });
    refused("SliceNTTTwidles::build(11)", &mut || { let _ = SliceNTTTwidles::<P1>::build(&mut [0u64; 11]); });
    refused("SliceNTTTwidles::build(14)", &mut || { let _ = SliceNTTTwidles::<P1>::build(&mut [0u64; 14]); });
    refused("SliceNTTTwidles64::build(11)", &mut || { let _ = SliceNTTTwidles64::<Q1>::build(&mut [0u64; 22]); });
    refused("SliceNTTTwidles64::build odd buf", &mut || { let _ = SliceNTTTwidles64::<Q1>::build(&mut [0u64; 3]); });

    // Dynamic caches validate BEFORE locking so panics never poison the global `RwLock` caches.
    #[cfg(feature = "std")]
    {
        refused("dyn_ntt_table32(0)", &mut || drop(dev::dyn_ntt_table32::<P1>(0)));
        refused("dyn_ntt_table32(11)", &mut || drop(dev::dyn_ntt_table32::<P1>(11)));
        refused("dyn_ntt_table32(14)", &mut || drop(dev::dyn_ntt_table32::<P1>(14)));
        refused("dyn_ntt_table64(0)", &mut || drop(dev::dyn_ntt_table64::<Q1>(0)));
        refused("dyn_ntt_table64(11)", &mut || drop(dev::dyn_ntt_table64::<Q1>(11)));
        // Valid calls immediately after must succeed (caches unpoisoned).
        let _ = dev::dyn_ntt_table32::<P1>(16);
        let _ = dev::dyn_ntt_table64::<Q1>(16);

        // Short leaf tables validate `spine`, `kept`, and full-table requirement (`ntt64_reduced`).
        let short64 = super::twiddles::short_ntt_table64::<Q1>(1024, 256);
        dev::ntt64::<Q1, NTTForward>(&mut vec![0u64; 1024], &short64, &SERIAL.with_leaf64(256));
        refused("dev::ntt64 short leaf table for 4096", &mut || {
            dev::ntt64::<Q1, NTTForward>(&mut vec![0u64; 4096], &short64, &SERIAL.with_leaf64(256));
        });
        refused("dev::ntt64 short leaf table with smaller leaf64", &mut || {
            dev::ntt64::<Q1, NTTForward>(&mut vec![0u64; 1024], &short64, &SERIAL.with_leaf64(64));
        });
        refused("dev::ntt64_reduced short leaf table", &mut || {
            dev::ntt64_reduced::<Q1, NTTForward>(&mut vec![0u64; 1024], &short64);
        });
    }

    // `dev::ntt_product_scratch_len` and `dev::ntt_product` handle empty operands and reject oversized outputs.
    assert_eq!(dev::ntt_product_scratch_len(0, 5, &SERIAL), Ok(0));
    assert_eq!(dev::ntt_product_scratch_len(5, 0, &SERIAL), Ok(0));
    assert_eq!(dev::ntt_product_scratch_len(0, 0, &SERIAL), Ok(0));
    #[cfg(feature = "std")]
    {
        dev::ntt_product(&[], Some(&[3, 4]), &mut [], &mut [], &mut [], &mut [], &SERIAL).unwrap();
        dev::ntt_product(&[3, 4], Some(&[]), &mut [], &mut [], &mut [], &mut [], &SERIAL).unwrap();
        dev::ntt_product(&[], None, &mut [], &mut [], &mut [], &mut [], &SERIAL).unwrap();
        refused("dev::ntt_product non-empty output for empty input", &mut || {
            let (mut lo, mut mid, mut hi) = ([0u64; 4], [0u64; 4], [0u64; 4]);
            let _ = dev::ntt_product(&[], Some(&[3, 4]), &mut lo, &mut mid, &mut hi, &mut [], &SERIAL);
        });
        refused("dev::ntt_product oversized output", &mut || {
            let mut scratch = vec![0u64; dev::ntt_product_scratch_len(2, 2, &SERIAL).unwrap()];
            let (mut lo, mut mid, mut hi) = ([0u64; 5], [0u64; 5], [0u64; 5]);
            let _ = dev::ntt_product(&[1, 2], Some(&[3, 4]), &mut lo, &mut mid, &mut hi, &mut scratch, &SERIAL);
        });
        refused("dev::ntt_product mismatched output lengths", &mut || {
            let mut scratch = vec![0u64; dev::ntt_product_scratch_len(2, 2, &SERIAL).unwrap()];
            let (mut lo, mut mid, mut hi) = ([0u64; 3], [0u64; 2], [0u64; 3]);
            let _ = dev::ntt_product(&[1, 2], Some(&[3, 4]), &mut lo, &mut mid, &mut hi, &mut scratch, &SERIAL);
        });
    }
}

// COR-16: 6-prime search accepts feasible 6-prime bounds (exact audit reproducer at n = 65)
// and holds every `Bound::Bits(178)` and `Bound::Signed(177)` across all lengths.
#[test]
fn test_six_prime_search_holds_feasible_bounds() {
    let t = Tuning::preset(1);
    let plan32 = SpectrumPlan::cpu32(65, Bound::Terms(2_131_415_722_463_294), &t).unwrap();
    let plan64 = SpectrumPlan::cpu64(65, Bound::Terms(30), &t).unwrap();
    let x = vec![u64::MAX; 30];
    let mut b32 = vec![0u64; 2 * plan32.spectrum_len()];
    let (s32x, s32a) = b32.split_at_mut(plan32.spectrum_len());
    let sx = plan32.forward(&x, s32x);
    let mut acc = plan32.zeroed(s32a);
    acc.mul_add(&sx, &sx);
    let (mut lo32, mut mid32, mut hi32) = (vec![0u64; 65], vec![0u64; 65], vec![0u64; 65]);
    plan32.invert(acc, &mut lo32, &mut mid32, &mut hi32).unwrap();

    let mut b64 = vec![0u64; 2 * plan64.spectrum_len()];
    let (s64x, s64a) = b64.split_at_mut(plan64.spectrum_len());
    let sx = plan64.forward(&x, s64x);
    let mut acc = plan64.zeroed(s64a);
    acc.mul_add(&sx, &sx);
    let (mut lo64, mut mid64, mut hi64) = (vec![0u64; 65], vec![0u64; 65], vec![0u64; 65]);
    plan64.invert(acc, &mut lo64, &mut mid64, &mut hi64).unwrap();
    assert_eq!((lo32, mid32, hi32), (lo64, mid64, hi64));

    for n in [0usize, 1, 65, 129, 257, 1025, 7_077_889, 9_437_185, 10_485_761, NTT_MAX_LEN] {
        assert!(sizes32_holding(n, Bound::Bits(178)).is_some(), "Bound::Bits(178) rejected at {n}");
        assert!(sizes32_holding(n, Bound::Signed(177)).is_some(), "Bound::Signed(177) rejected at {n}");
    }
}

// COR-17: spectrum batch placement work estimate saturates instead of overflowing `usize`
// on both 30-bit and 60-bit CPU tiers.
#[test]
fn test_spectrum_batch_work_estimate_saturates() {
    let plan = SpectrumPlan::cpu64(8, Bound::Bits(25), &Tuning::preset(1)).unwrap();
    let mut buf = vec![0u64; plan.spectrum_len()];
    let one = plan.forward(&[1], &mut buf);
    // Exact 65,536-term audit count saturates on 32-bit (`wasm32`) without overflow panic.
    let many: Vec<_> = (0..65_536).map(|_| (&one, &one, 0u64, Sign::Plus)).collect();
    let w64 = super::spectrum::terms_work64(65_536, &many);
    let w32 = super::spectrum::terms_work32(65_536 * 5, &many);
    #[cfg(target_pointer_width = "32")]
    assert_eq!((w64, w32), (usize::MAX, usize::MAX));
    #[cfg(target_pointer_width = "64")]
    assert!(w64 == 65_536 * 65_536 && w32 == 65_536 * (65_536 * 5 / 5));

    // Also verify saturation on 64-bit targets using huge point counts.
    let few = [(&one, &one, 0u64, Sign::Plus); 8];
    assert_eq!(super::spectrum::terms_work64(usize::MAX / 2, &few), usize::MAX);
    assert_eq!(super::spectrum::terms_work32(usize::MAX, &few), usize::MAX);
    let shifted = [(&one, &one, 64u64, Sign::Plus); 8];
    assert_eq!(super::spectrum::terms_work64(usize::MAX / 2, &shifted), usize::MAX);
    assert_eq!(super::spectrum::terms_work32(usize::MAX, &shifted), usize::MAX);
}

// End-to-end COR-17: 65,536 copies of `[1] * [1]` into a 65,536-point 60-bit spectrum (release).
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_spectrum_65536_term_batch_runs_cleanly() {
    let plan = SpectrumPlan::cpu64(65_536, Bound::Bits(25), &Tuning::preset(1)).unwrap();
    let w = plan.spectrum_len();
    let (mut b1, mut b2) = (vec![0u64; w], vec![0u64; w]);
    let one = plan.forward(&[1], &mut b1);
    let mut acc = plan.zeroed(&mut b2);
    let terms: Vec<_> = (0..65_536).map(|_| (&one, &one, 0u64, Sign::Plus)).collect();
    acc.mul_add_terms(&terms);
    let (mut lo, mut mid, mut hi) = (vec![0u64; 1], vec![0u64; 1], vec![0u64; 1]);
    plan.invert_band(acc, 0, &mut lo, &mut mid, &mut hi).unwrap();
    assert_eq!((lo[0], mid[0], hi[0]), (65_536, 0, 0));
}

// Phase 2 (API-03 & INT-09): exported tier capacity & signed bit constants match exact acceptance
// boundaries on both 64-bit and 32-bit (wasm32) targets, and `max_*_len*` const fns hold and saturate.
#[test]
fn test_phase2_tier_capacity_and_signed_bounds() {
    let t = Tuning::preset(1);
    assert_eq!(SpectrumPlan::MAX_LEN32_FIVE, 15 << 21);
    assert_eq!(SpectrumPlan::MAX_LEN32_SIX, 9 << 21);
    assert_eq!(SpectrumPlan::MAX_SIGNED_BITS32, 177);
    assert_eq!(SpectrumPlan::MAX_SIGNED_BITS64, 177);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(SpectrumPlan::MAX_LEN64, 135 << 41);
    #[cfg(target_pointer_width = "32")]
    assert_eq!(SpectrumPlan::MAX_LEN64, 21 << 21);

    // Exact 30-bit 5-prime, 6-prime, and signed boundaries.
    assert!(SpectrumPlan::cpu32(SpectrumPlan::MAX_LEN32_FIVE, Bound::Terms(1), &t).is_ok());
    assert!(matches!(SpectrumPlan::cpu32(SpectrumPlan::MAX_LEN32_FIVE + 1, Bound::Terms(1), &t), Err(NttError::TooLarge { .. })));
    assert!(SpectrumPlan::cpu32(SpectrumPlan::MAX_LEN32_SIX, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32), &t).is_ok());
    assert!(matches!(
        SpectrumPlan::cpu32(SpectrumPlan::MAX_LEN32_SIX + 1, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32), &t),
        Err(NttError::TooLarge { .. })
    ));
    assert!(matches!(
        SpectrumPlan::cpu32(1024, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32 + 1), &t),
        Err(NttError::TooLarge { .. })
    ));

    // Exact 60-bit length and signed boundaries (on wasm32, `MAX_LEN64 == 21 << 21` succeeds and `+ 1` fails).
    let max64 = SpectrumPlan::cpu64(SpectrumPlan::MAX_LEN64, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64), &t).unwrap();
    assert_eq!(max64.len(), SpectrumPlan::MAX_LEN64);
    assert_eq!(
        SpectrumPlan::lens64(SpectrumPlan::MAX_LEN64, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64)).unwrap(),
        (SpectrumPlan::table_len64(SpectrumPlan::MAX_LEN64, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64)).unwrap(), max64.spectrum_len())
    );
    assert!(matches!(
        SpectrumPlan::cpu64(SpectrumPlan::MAX_LEN64 + 1, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64), &t),
        Err(NttError::TooLarge { .. })
    ));
    assert!(matches!(
        SpectrumPlan::cpu64(1024, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64 + 1), &t),
        Err(NttError::TooLarge { .. })
    ));

    // `const fn` per-coefficient sizing helpers match `SLOPE / 2 * n + EXTRA` and saturate cleanly.
    const T32_0: usize = SpectrumPlan::max_table_len32(0);
    const S32_0: usize = SpectrumPlan::max_spectrum_len32(0);
    const T64_0: usize = SpectrumPlan::max_table_len64(0);
    const S64_0: usize = SpectrumPlan::max_spectrum_len64(0);
    assert_eq!((T32_0, S32_0, T64_0, S64_0), (SpectrumPlan::TABLE_EXTRA32, SpectrumPlan::SPECTRUM_EXTRA32, SpectrumPlan::TABLE_EXTRA64, SpectrumPlan::SPECTRUM_EXTRA64));
    assert_eq!(SpectrumPlan::max_table_len32(usize::MAX), usize::MAX);
    assert_eq!(SpectrumPlan::max_spectrum_len32(usize::MAX), usize::MAX);
    assert_eq!(SpectrumPlan::max_table_len64(usize::MAX), usize::MAX);
    assert_eq!(SpectrumPlan::max_spectrum_len64(usize::MAX), usize::MAX);
}

// Phase 2 (API-04): `SpectrumPlan::cpu` tier selection & fallback, and `SpectrumPlan::scope`
// single-handoff placement, 1-thread pool adherence (COR-10), and outer/inner spectrum interop.
#[test]
fn test_phase2_spectrum_cpu_and_scope() {
    let t = SERIAL.with_wide(Some(500));
    let p_small = SpectrumPlan::cpu(499, Bound::Signed(170), &t).unwrap();
    let p_wide = SpectrumPlan::cpu(500, Bound::Signed(170), &t).unwrap();
    let p_zero = SpectrumPlan::cpu(0, Bound::Bits(64), &t).unwrap();
    let p_zero_wide = SpectrumPlan::cpu(0, Bound::Bits(64), &SERIAL.with_wide(Some(0))).unwrap();
    assert!(!p_small.is_wide() && p_wide.is_wide() && !p_zero.is_wide() && p_zero_wide.is_wide());

    // Falls back to 60-bit past 30-bit 5-prime and 6-prime length reach.
    let past32 = SpectrumPlan::cpu(SpectrumPlan::MAX_LEN32_FIVE + 1, Bound::Terms(1), &SERIAL.with_wide(None)).unwrap();
    assert!(past32.is_wide());
    let past32_six = SpectrumPlan::cpu(SpectrumPlan::MAX_LEN32_SIX + 1, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32), &SERIAL.with_wide(None)).unwrap();
    assert!(past32_six.is_wide());

    // Falls back to 30-bit when `wide` prefers 60-bit but a 6-prime 30-bit bound exceeds `MODULUS64`.
    let big_terms = Bound::Terms(super::size::NTT_MAX_TERMS64 + 1000);
    assert!(SpectrumPlan::cpu64(64, big_terms, &SERIAL).is_err());
    assert!(SpectrumPlan::cpu32(64, big_terms, &SERIAL).is_ok());
    let fallback32 = SpectrumPlan::cpu(64, big_terms, &SERIAL.with_wide(Some(0))).unwrap();
    assert!(!fallback32.is_wide());

    // Both tiers reject out-of-range bounds.
    assert!(matches!(SpectrumPlan::cpu(64, Bound::Signed(178), &SERIAL), Err(NttError::TooLarge { .. })));

    // `scope`: placement threshold, single hand-off, outer/inner interop, and 1-thread pool guard.
    let mut rng = StdRng::seed_from_u64(0x5c09e);
    let (x, y): (Vec<u64>, Vec<u64>) = ((0..200).map(|_| rng.gen()).collect(), (0..150).map(|_| rng.gen()).collect());
    let len = 400;
    let bound = Bound::Signed(170);
    let want = coefficient_sums(&x, &y, None);

    for wide in [false, true] {
        let base = if wide { SERIAL.with_wide(Some(0)) } else { SERIAL.with_wide(None) };
        let plan_pts = if wide {
            SpectrumPlan::cpu64(len, bound, &base).unwrap().spectrum_len()
        } else {
            SpectrumPlan::table_len32(len, bound).unwrap()
        };
        // Set pool floor strictly between `2 * plan_pts` and `3 * plan_pts`.
        let floor = 2 * plan_pts + 1;
        let t_gated = if wide { base.with_pool_from64(Some(floor)) } else { base.with_pool_from(Some(floor)) };
        let plan = SpectrumPlan::cpu(len, bound, &t_gated).unwrap();
        assert_eq!(plan.is_wide(), wide);

        let here = std::thread::current().id();
        let (below_pool, below_same_thread) = plan.scope(2, |scoped| (scoped.on_pool(), std::thread::current().id() == here));
        assert!(!below_pool && below_same_thread, "ops=2 should stay off pool (wide={wide})");

        // `ops == 0` must never enter the pool even when `pool_from == Some(0)`, while preserving
        // `on_pool` when nested inside an already-active `scope`.
        let on_pool_plan = SpectrumPlan::cpu(len, bound, &if wide { ON_POOL.with_wide(Some(0)) } else { ON_POOL.with_wide(None) }).unwrap();
        let (zero_pool, zero_same_thread) = on_pool_plan.scope(0, |scoped| (scoped.on_pool(), std::thread::current().id() == here));
        assert!(!zero_pool && zero_same_thread, "ops=0 must not enter pool even with pool_from=Some(0) (wide={wide})");

        if rayon::current_num_threads() > 1 {
            let (above_pool, on_worker, nested_zero_pool) = plan.scope(3, |scoped| {
                let nested = scoped.scope(0, |inner| inner.on_pool());
                (scoped.on_pool(), rayon::current_thread_index().is_some(), nested)
            });
            assert!(above_pool && on_worker && nested_zero_pool, "ops=3 should enter pool once and nested ops=0 keep on_pool (wide={wide})");
        }

        // Outer spectrum (`sx`) combined with inner scoped spectra (`sy`, `acc`) and inverted by `scoped`,
        // AND an outer spectrum inverted directly by `scoped`.
        let w = plan.spectrum_len();
        let mut store = vec![DIRTY; 4 * w];
        let (xs, rest) = store.split_at_mut(w);
        let (ys, rest) = rest.split_at_mut(w);
        let (acc_buf, outer_acc_buf) = rest.split_at_mut(w);
        let sx = plan.forward(&x, xs);
        let mut outer_acc = plan.zeroed(outer_acc_buf);
        outer_acc.mul_add(&sx, &sx);

        let (lo, mid, hi, sq_lo) = plan.scope(4, |scoped| {
            let sy = scoped.forward(&y, ys);
            let mut acc = scoped.zeroed(acc_buf);
            acc.mul_add(&sx, &sy);
            let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
            scoped.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
            let (mut slo, mut smid, mut shi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
            scoped.invert(outer_acc, &mut slo, &mut smid, &mut shi).unwrap();
            (lo, mid, hi, slo)
        });
        assert!((0..want.len()).all(|k| [lo[k], mid[k], hi[k]] == want[k]), "scope outer+inner mul_add failed (wide={wide})");
        assert!((want.len()..len).all(|k| [lo[k], mid[k], hi[k]] == [0; 3]));
        let want_sq = coefficient_sums(&x, &x, None);
        assert!((0..want_sq.len()).all(|k| sq_lo[k] == want_sq[k][0]), "scope invert of outer spectrum failed (wide={wide})");

        // Also test lent plan `scope` (cpu32_in / cpu64_in).
        let (tbl, sp) = if wide { SpectrumPlan::lens64(len, bound) } else { SpectrumPlan::lens32(len, bound) }.unwrap();
        let mut tables = vec![DIRTY; tbl];
        let lent = if wide {
            SpectrumPlan::cpu64_in(len, bound, &mut tables, &t_gated)
        } else {
            SpectrumPlan::cpu32_in(len, bound, &mut tables, &t_gated)
        }
        .unwrap();
        let mut lstore = vec![DIRTY; 3 * sp];
        let (lxs, lrest) = lstore.split_at_mut(sp);
        let (lys, lacc) = lrest.split_at_mut(sp);
        let lsx = lent.forward(&x, lxs);
        let (llo, lmid, lhi) = lent.scope(3, |scoped| {
            let lsy = scoped.forward(&y, lys);
            let mut acc = scoped.zeroed(lacc);
            acc.mul_add(&lsx, &lsy);
            let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
            scoped.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
            (lo, mid, hi)
        });
        assert_eq!((llo, lmid, lhi), (lo, mid, hi));
    }

    // COR-10 parity: inside a 1-thread rayon pool, `scope` keeps `on_pool == false`.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let plan = SpectrumPlan::cpu32(64, Bound::Bits(70), &ON_POOL).unwrap();
            assert!(!plan.scope(8, |scoped| scoped.on_pool()), "1-thread pool set scoped.on_pool = true");
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let plan = SpectrumPlan::cpu32(64, Bound::Bits(70), &ON_POOL).unwrap();
        assert!(!plan.scope(8, |scoped| scoped.on_pool()), "1-thread wasm pool set scoped.on_pool = true");
    }
}

// Phase 2 (API-08): verify `AddTerm*::on_plain/on_twisted` and `AddTerms*::on_plain/on_twisted`
// (including batch splits across `TWISTS_BATCH64 = 2`, `TWISTS_BATCH32 = 4`, `TERMS_BATCH = 8`,
// `wide = true` forward accumulators, and shifts that are exact multiples of prime size `n`).
#[test]
fn test_phase2_add_terms_unshifted_and_multi_shifted_batches() {
    let mut rng = StdRng::seed_from_u64(0xadd73264);
    let ops: Vec<Vec<u64>> = (0..4).map(|i| (0..[30, 45, 50, 20][i]).map(|_| rng.gen()).collect()).collect();
    let base_op: Vec<u64> = (0..60).map(|_| rng.gen()).collect();
    let len = 256;
    let bound = Bound::Signed(170);

    // 1. All-unshifted batches (1, 2, 8, 11 terms -> exercises `on_plain` + `TERMS_BATCH` split).
    let unshifted_11: Vec<(usize, usize, u64, Sign)> = vec![
        (0, 1, 0, Sign::Plus),
        (1, 2, 1, Sign::Minus),
        (2, 3, 5, Sign::Plus),
        (3, 0, 0, Sign::Minus),
        (0, 0, 3, Sign::Plus),
        (1, 1, 7, Sign::Minus),
        (2, 2, 0, Sign::Plus),
        (3, 3, 2, Sign::Plus),
        (0, 2, 4, Sign::Minus),
        (1, 3, 0, Sign::Plus),
        (0, 3, 6, Sign::Minus),
    ];
    // 2. Multi-shifted batches (2, 3, 4, 5, 9 shifted terms -> crosses TWISTS_BATCH64=2, TWISTS_BATCH32=4, TERMS_BATCH=8).
    let multi_shifted_9: Vec<(usize, usize, u64, Sign)> = vec![
        (0, 1, 64, Sign::Plus),
        (1, 2, 64 * 2 + 3, Sign::Minus),
        (2, 3, 64 * 3, Sign::Plus),
        (3, 0, 64 * 4 + 5, Sign::Minus),
        (0, 0, 64 * 5 + 1, Sign::Plus),
        (1, 1, 64 * 6, Sign::Minus),
        (2, 2, 64 * 7 + 2, Sign::Plus),
        (3, 3, 64 * 8 + 4, Sign::Minus),
        (0, 2, 64 * 9, Sign::Plus),
    ];
    // 3. Interleaved unshifted + shifted terms (crosses both TWISTS_BATCH64 and TWISTS_BATCH32).
    let interleaved: Vec<(usize, usize, u64, Sign)> = vec![
        (0, 1, 0, Sign::Plus),
        (1, 2, 64 * 2 + 1, Sign::Minus),
        (2, 3, 64 * 3, Sign::Plus),
        (3, 0, 4, Sign::Minus),
        (0, 0, 64 * 4 + 2, Sign::Plus),
        (1, 1, 64 * 5, Sign::Minus),
        (2, 2, 0, Sign::Plus),
        (3, 3, 64 * 6 + 3, Sign::Minus),
        (0, 2, 7, Sign::Plus),
        (1, 3, 64 * 7, Sign::Minus),
    ];

    for t in [SERIAL, ON_POOL] {
        for pool in [true, false] {
            let plan = if pool { SpectrumPlan::cpu32(len, bound, &t) } else { SpectrumPlan::cpu64(len, bound, &t) }.unwrap();
            let w = plan.spectrum_len();
            let mut store = vec![DIRTY; 7 * w];
            let mut chunks = store.chunks_exact_mut(w);
            let s: Vec<_> = (0..4).map(|i| plan.forward(&ops[i], chunks.next().unwrap())).collect();
            let empty_s = plan.forward(&[], chunks.next().unwrap());
            let (acc_seq_buf, acc_fused_buf) = (chunks.next().unwrap(), chunks.next().unwrap());

            for &start_from_forward in &[false, true] {
                for case in [
                    &unshifted_11[..1],
                    &unshifted_11[..2],
                    &unshifted_11[..8],
                    &unshifted_11[..],
                    &multi_shifted_9[..2],
                    &multi_shifted_9[..3],
                    &multi_shifted_9[..4],
                    &multi_shifted_9[..5],
                    &multi_shifted_9[..],
                    &interleaved[..],
                ] {
                    let mut seq = if start_from_forward { plan.forward(&base_op, &mut *acc_seq_buf) } else { plan.zeroed(&mut *acc_seq_buf) };
                    let mut fused = if start_from_forward { plan.forward(&base_op, &mut *acc_fused_buf) } else { plan.zeroed(&mut *acc_fused_buf) };
                    let terms: Vec<_> = case.iter().map(|&(a, b, sh, sg)| (&s[a], &s[b], sh, sg)).collect();
                    for &(x, y, sh, sg) in &terms {
                        seq.mul_add_shifted(x, y, sh, sg);
                    }
                    fused.mul_add_terms(&terms);
                    let (mut lo1, mut mid1, mut hi1) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                    let (mut lo2, mut mid2, mut hi2) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                    plan.invert(seq, &mut lo1, &mut mid1, &mut hi1).unwrap();
                    plan.invert(fused, &mut lo2, &mut mid2, &mut hi2).unwrap();
                    assert_eq!(
                        (lo1, mid1, hi1),
                        (lo2, mid2, hi2),
                        "fused != sequential (pool={pool}, forward={start_from_forward}, terms={})",
                        terms.len()
                    );
                }

                // 4. Fresh (empty) terms interleaved with shifted terms across TWISTS_BATCH splits.
                let mut seq = if start_from_forward { plan.forward(&base_op, &mut *acc_seq_buf) } else { plan.zeroed(&mut *acc_seq_buf) };
                let mut fused = if start_from_forward { plan.forward(&base_op, &mut *acc_fused_buf) } else { plan.zeroed(&mut *acc_fused_buf) };
                let with_fresh = [
                    (&empty_s, &s[0], 64, Sign::Plus),
                    (&s[0], &s[1], 64 * 2, Sign::Plus),
                    (&s[1], &empty_s, 64 * 3, Sign::Minus),
                    (&s[2], &s[3], 64 * 4 + 1, Sign::Minus),
                    (&s[0], &s[2], 0, Sign::Plus),
                    (&empty_s, &empty_s, 64 * 5, Sign::Plus),
                    (&s[1], &s[3], 64 * 5 + 3, Sign::Plus),
                    (&s[2], &s[0], 64 * 6, Sign::Minus),
                    (&s[3], &s[1], 64 * 7, Sign::Plus),
                ];
                for &(x, y, sh, sg) in &with_fresh {
                    seq.mul_add_shifted(x, y, sh, sg);
                }
                fused.mul_add_terms(&with_fresh);
                let (mut lo1, mut mid1, mut hi1) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                let (mut lo2, mut mid2, mut hi2) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                plan.invert(seq, &mut lo1, &mut mid1, &mut hi1).unwrap();
                plan.invert(fused, &mut lo2, &mut mid2, &mut hi2).unwrap();
                assert_eq!((lo1, mid1, hi1), (lo2, mid2, hi2), "fresh-interleaved fused != sequential (pool={pool}, forward={start_from_forward})");

                // 5. Exact `n`-limb wrap shift (`shift = 64 * 256`, so `is_shifted = true` at the
                // batcher while `term.shift(256) == 0` routes n=256 primes onto `on_plain`).
                let (mut u_buf, mut v_buf) = (vec![DIRTY; w], vec![DIRTY; w]);
                let (su, sv) = (plan.forward(&[ops[0][0], ops[0][1]], &mut u_buf), plan.forward(&[ops[1][0]], &mut v_buf));
                let wrap_terms = [
                    (&su, &sv, 64 * 256, Sign::Plus),
                    (&sv, &sv, 64 * 256 + 3, Sign::Minus),
                    (&su, &su, 64 * 256 + 1, Sign::Plus),
                ];
                let mut seq = if start_from_forward { plan.forward(&base_op, &mut *acc_seq_buf) } else { plan.zeroed(&mut *acc_seq_buf) };
                let mut fused = if start_from_forward { plan.forward(&base_op, &mut *acc_fused_buf) } else { plan.zeroed(&mut *acc_fused_buf) };
                for &(x, y, sh, sg) in &wrap_terms {
                    seq.mul_add_shifted(x, y, sh, sg);
                }
                fused.mul_add_terms(&wrap_terms);
                // `su * su` shifted by 256 limbs has reach = 2 + 2 - 1 + 256 = 259; band from 3..256 is exact.
                let band_from = 3;
                let band_len = len - band_from;
                let (mut lo1, mut mid1, mut hi1) = (vec![DIRTY; band_len], vec![DIRTY; band_len], vec![DIRTY; band_len]);
                let (mut lo2, mut mid2, mut hi2) = (vec![DIRTY; band_len], vec![DIRTY; band_len], vec![DIRTY; band_len]);
                plan.invert_band(seq, band_from, &mut lo1, &mut mid1, &mut hi1).unwrap();
                plan.invert_band(fused, band_from, &mut lo2, &mut mid2, &mut hi2).unwrap();
                assert_eq!((lo1, mid1, hi1), (lo2, mid2, hi2), "exact-wrap shift fused != sequential (pool={pool}, forward={start_from_forward})");
            }
        }
    }
}

// Phase 2 (API-01, API-05, API-06): `Spectrum::error()`, `Product::lens`/`scratch_len_for`/`sqr_scratch_len`,
// and `Convolution::sqr_scratch_len` across empty, overflow, and normal cases.
#[test]
fn test_phase2_spectrum_error_and_static_sizing() {
    let t = SERIAL;
    // Empty and overflow edge cases for `Product::lens` and `scratch_len_for`.
    for (la, lb) in [(0, 0), (0, 5), (5, 0)] {
        assert_eq!(Product::lens(la, lb, &t).unwrap(), (0, 0));
        assert_eq!(Product::scratch_len_for(la, lb, &t).unwrap(), 0);
        let p = Product::new(la, lb, &t).unwrap();
        assert_eq!(p.sqr_scratch_len(), 0);
    }
    for (la, lb) in [(usize::MAX, 2), (usize::MAX / 2 + 2, usize::MAX / 2 + 2)] {
        assert!(matches!(Product::lens(la, lb, &t), Err(NttError::TooLarge { .. })));
        assert!(matches!(Product::scratch_len_for(la, lb, &t), Err(NttError::TooLarge { .. })));
    }
    // `SpectrumPlan::lens32/64` and `spectrum_len32/64` at `min_len = 0`.
    let p32_0 = SpectrumPlan::cpu32(0, Bound::Bits(64), &t).unwrap();
    assert_eq!(SpectrumPlan::lens32(0, Bound::Bits(64)).unwrap(), (SpectrumPlan::table_len32(0, Bound::Bits(64)).unwrap(), p32_0.spectrum_len()));
    assert_eq!(SpectrumPlan::spectrum_len32(0, Bound::Bits(64)).unwrap(), p32_0.spectrum_len());
    let p64_0 = SpectrumPlan::cpu64(0, Bound::Bits(64), &t).unwrap();
    assert_eq!(SpectrumPlan::lens64(0, Bound::Bits(64)).unwrap(), (SpectrumPlan::table_len64(0, Bound::Bits(64)).unwrap(), p64_0.spectrum_len()));
    assert_eq!(SpectrumPlan::spectrum_len64(0, Bound::Bits(64)).unwrap(), p64_0.spectrum_len());

    // `Spectrum::error()` on CPU (always `None`) and with an injected fault (non-consuming + propagates).
    let plan = SpectrumPlan::cpu64(8, Bound::Terms(8), &t).unwrap();
    let w = plan.spectrum_len();
    let (mut b1, mut b2, mut b3, mut b4) = (vec![0u64; w], vec![0u64; w], vec![0u64; w], vec![0u64; w]);
    let mut bad = plan.forward(&[3, 4], &mut b1);
    let good = plan.forward(&[5], &mut b2);
    assert!(bad.error().is_none() && good.error().is_none());
    bad.inject_fault("simulated device fault");
    assert!(matches!(bad.error(), Some(NttError::Device(why)) if why == "simulated device fault"));
    // Non-consuming and idempotent.
    assert!(matches!(bad.error(), Some(NttError::Device(why)) if why == "simulated device fault"));
    let mut acc = plan.zeroed(&mut b3);
    assert!(acc.error().is_none());
    acc.mul_add(&bad, &good);
    assert!(matches!(acc.error(), Some(NttError::Device(why)) if why == "simulated device fault"));
    let (mut lo, mut mid, mut hi) = ([0u64; 8], [0u64; 8], [0u64; 8]);
    assert!(matches!(plan.invert(acc, &mut lo, &mut mid, &mut hi), Err(NttError::Device(why)) if why == "simulated device fault"));
    let mut acc2 = plan.zeroed(&mut b4);
    acc2.mul_add_terms(&[(&good, &good, 0, Sign::Plus), (&bad, &good, 64, Sign::Minus)]);
    assert!(matches!(acc2.error(), Some(NttError::Device(why)) if why == "simulated device fault"));
    assert!(matches!(plan.invert(acc2, &mut lo, &mut mid, &mut hi), Err(NttError::Device(why)) if why == "simulated device fault"));
}

// Phase 3 (OPT-01, OPT-17): exhaustive 1D overlap-add chunking verification matrix.
#[test]
fn test_chunked_products_match_direct_and_schoolbook() {
    let mut rng = StdRng::seed_from_u64(0xc400_0001);

    let check_product = |la: usize, lb: usize, a: &[u64], b: &[u64], t: &Tuning, label: &str| {
        let direct_t = t.with_chunk_from(None);
        let direct = Product::new(la, lb, &direct_t).unwrap();
        assert!(matches!(direct.mode(), Some(ProductMode::Direct(_))));
        let mut want = vec![0u64; la + lb];
        direct.mul(a, b, &mut want, &mut vec![0u64; direct.scratch_len()]);

        let product = Product::new(la, lb, t).unwrap();
        let (tbl_len, scr_len) = Product::lens(la, lb, t).unwrap();
        assert_eq!((tbl_len, scr_len), (Product::table_len(la, lb, t).unwrap(), Product::scratch_len_for(la, lb, t).unwrap()));
        assert_eq!(scr_len, product.scratch_len());
        let mut tables = vec![DIRTY; tbl_len];
        let lent = Product::new_in(la, lb, &mut tables, t).unwrap();
        assert_eq!(lent.mode(), product.mode());

        for (plan, kind) in [(&product, "cached"), (&lent, "lent")] {
            let mut scratch = vec![DIRTY; scr_len];
            // 1. Exact `least` (`la + lb - 1`): verify returned `top`.
            let mut out_least = vec![DIRTY; la + lb - 1];
            let top = plan.mul(a, b, &mut out_least, &mut scratch);
            assert_eq!(&out_least[..], &want[..la + lb - 1], "{label} ({kind}, least limbs)");
            assert_eq!(top, want[la + lb - 1], "{label} ({kind}, least top)");

            // 2. `least + 1` (`la + lb`): verify `out[least] == top` and return `0`.
            let mut out_exact = vec![DIRTY; la + lb];
            scratch.fill(DIRTY);
            assert_eq!(plan.mul(a, b, &mut out_exact, &mut scratch), 0, "{label} ({kind}, exact ret)");
            assert_eq!(out_exact, want, "{label} ({kind}, exact)");

            // 3. `least + 5`: verify trailing zeros.
            let mut out_extra = vec![DIRTY; la + lb + 4];
            scratch.fill(DIRTY);
            assert_eq!(plan.mul(a, b, &mut out_extra, &mut scratch), 0, "{label} ({kind}, extra ret)");
            assert_eq!(&out_extra[..la + lb], &want[..], "{label} ({kind}, extra limbs)");
            assert!(out_extra[la + lb..].iter().all(|&v| v == 0), "{label} ({kind}, trailing zeros)");
        }
    };

    // 1. Exact geometry coverage: k in {2, 3, 7, 17}, l % c in {0, 1, c - 1}, swapped (la, lb),
    //    30-bit & 60-bit, ones_product, alternating 0/u64::MAX, boundary spikes, and random.
    let base32 = SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_chunk_max(1024);
    let base64 = base32.with_wide(Some(0)).with_chunk_max64(1024);
    let mut seen_k = [false; 4]; // tracks k == 2, 3, 7, 17
    for (tier_name, base_t) in [("30-bit", base32), ("60-bit", base64)] {
        let s = 64usize;
        let probe = Product::new(8192, s, &base_t).unwrap();
        let Some(ProductMode::Chunked { chunk_len: c_ref, .. }) = probe.mode() else {
            panic!("expected Chunked mode on {tier_name}");
        };
        for (ki, target_k) in [2usize, 3, 7, 17].into_iter().enumerate() {
            let p_base = Product::new(target_k * c_ref, s, &base_t).unwrap();
            let Some(ProductMode::Chunked { chunk_len: c, .. }) = p_base.mode() else {
                panic!("expected Chunked at ({}, {s}) on {tier_name}", target_k * c_ref);
            };
            if (target_k * c_ref).div_ceil(c) == target_k {
                seen_k[ki] = true;
            }
            let mut scratch = vec![DIRTY; p_base.scratch_len()];
            for rem_kind in 0..3 {
                let l = match rem_kind {
                    0 => target_k * c,
                    1 => (target_k - 1) * c + 1,
                    _ => target_k * c - 1,
                };
                assert!(p_base.takes(l, s), "plan must take rem_kind={rem_kind} l={l} s={s}");
                // All-ones (maximizes carry chains across every chunk boundary) vs closed form `ones_product`.
                let ones_a = vec![u64::MAX; l];
                let ones_b = vec![u64::MAX; s];
                let mut got_ones = vec![DIRTY; l + s + 1];
                p_base.mul(&ones_a, &ones_b, &mut got_ones, &mut scratch);
                assert_eq!(got_ones, ones_product(l, s), "ones_product ({tier_name} l={l} s={s} c={c})");

                // Alternating 0 / u64::MAX.
                let alt_a: Vec<u64> = (0..l).map(|i| if i % 2 == 0 { u64::MAX } else { 0 }).collect();
                let alt_b: Vec<u64> = (0..s).map(|i| if i % 2 == 0 { 0 } else { u64::MAX }).collect();
                let mut got_alt = vec![DIRTY; l + s];
                p_base.mul(&alt_a, &alt_b, &mut got_alt, &mut scratch);
                check_product(l, s, &alt_a, &alt_b, &base_t, &format!("{tier_name} alt l={l} s={s}"));
                let direct_t = base_t.with_chunk_from(None);
                let direct = Product::new(l, s, &direct_t).unwrap();
                let mut want_alt = vec![0u64; l + s];
                direct.mul(&alt_a, &alt_b, &mut want_alt, &mut vec![0u64; direct.scratch_len()]);
                assert_eq!(got_alt, want_alt, "{tier_name} alt on p_base l={l} s={s} c={c}");

                // Boundary spikes at i*c - 1, i*c, i*c + s - 1, i*c + s.
                let mut spike_a = vec![0u64; l];
                let mut i = 1usize;
                while i * c <= l {
                    for idx in [i * c - 1, i * c, (i * c).saturating_add(s - 1), (i * c).saturating_add(s)] {
                        if idx < l {
                            spike_a[idx] = u64::MAX;
                        }
                    }
                    i += 1;
                }
                spike_a[0] = u64::MAX;
                spike_a[l - 1] = u64::MAX;
                let mut spike_b = vec![0u64; s];
                spike_b[0] = u64::MAX;
                spike_b[s - 1] = u64::MAX;
                let mut got_spike = vec![DIRTY; l + s];
                p_base.mul(&spike_a, &spike_b, &mut got_spike, &mut scratch);
                let mut want_spike = vec![0u64; l + s];
                direct.mul(&spike_a, &spike_b, &mut want_spike, &mut vec![0u64; direct.scratch_len()]);
                assert_eq!(got_spike, want_spike, "{tier_name} spikes on p_base l={l} s={s} c={c}");

                // Dense random limbs, both (l, s) and swapped (s, l).
                let rand_a: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
                let rand_b: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
                check_product(l, s, &rand_a, &rand_b, &base_t, &format!("{tier_name} rand l={l} s={s}"));
                if rem_kind == 1 {
                    check_product(s, l, &rand_b, &rand_a, &base_t, &format!("{tier_name} swapped s={s} l={l}"));
                }
            }
        }
        // Small shape checked directly against schoolbook.
        let (sl, ss) = (1000usize, 48usize);
        let sa: Vec<u64> = (0..sl).map(|_| edge_limb(&mut rng)).collect();
        let sb: Vec<u64> = (0..ss).map(|_| edge_limb(&mut rng)).collect();
        let small_t = base_t.with_chunk_max(256).with_chunk_max64(256);
        let sp = Product::new(sl, ss, &small_t).unwrap();
        assert!(matches!(sp.mode(), Some(ProductMode::Chunked { .. })));
        let mut out = vec![DIRTY; sl + ss + 1];
        sp.mul(&sa, &sb, &mut out, &mut vec![DIRTY; sp.scratch_len()]);
        assert_eq!(out, schoolbook(&sa, &sb), "{tier_name} small chunked vs schoolbook");
    }
    assert!(seen_k.iter().all(|&seen| seen), "not all target chunk counts {{2, 3, 7, 17}} reached: {seen_k:?}");

    // 2. Worker lanes in {1, 2, 4, 8} + cross-pool plan/sizing invariance (skipped on wasm32).
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (l, s) = (8192usize, 64usize);
        let a_rand: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
        let b_rand: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
        let a_ones = vec![u64::MAX; l];
        let b_ones = vec![u64::MAX; s];
        let tier_tunings = [
            ("30-bit", ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(512)),
            ("60-bit", ON_POOL.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max64(512)),
        ];
        // Build plans outside any custom pool: every pool width must get identical mode, lens, and takes().
        let outer: Vec<_> = tier_tunings
            .iter()
            .map(|(name, t)| {
                let prod = Product::new(l, s, t).unwrap();
                let lens = Product::lens(l, s, t).unwrap();
                assert_eq!(lens.1, prod.scratch_len(), "outer scratch_len_for != scratch_len ({name})");
                (prod, lens)
            })
            .collect();
        let hw_threads = super::plan_threads();
        for width in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().unwrap();
            pool.install(|| {
                for (ti, (tier_name, t)) in tier_tunings.iter().enumerate() {
                    let prod = Product::new(l, s, t).unwrap();
                    let (outer_prod, outer_lens) = &outer[ti];
                    assert_eq!(prod.mode(), outer_prod.mode(), "mode must be pool-independent ({tier_name}, width={width})");
                    assert_eq!(Product::lens(l, s, t).unwrap(), *outer_lens, "lens must be pool-independent ({tier_name}, width={width})");
                    let Some(ProductMode::Chunked { lanes, chunk_len, short_cap, .. }) = prod.mode() else {
                        panic!("expected Chunked at width={width} ({tier_name})");
                    };
                    let k = l.div_ceil(chunk_len);
                    assert!(k >= 8, "expected >= 8 chunks at width={width}");
                    assert_eq!(lanes, hw_threads.min(k), "expected lanes == hw_threads.min(k) ({tier_name})");
                    assert_eq!(
                        prod.takes(l, short_cap + 1),
                        outer_prod.takes(l, short_cap + 1),
                        "takes() must be pool-independent ({tier_name}, width={width})"
                    );
                    let active_call_lanes = super::convolution::chunked_call_lanes(lanes, width > 1, width, k, s, chunk_len);
                    assert_eq!(active_call_lanes, width.min(lanes), "call_lanes mismatch ({tier_name}, width={width})");

                    // Random & all-ones (forces carry ripple through parallel tail stitch!).
                    check_product(l, s, &a_rand, &b_rand, t, &format!("{tier_name} lanes={width} rand"));
                    check_product(l, s, &a_ones, &b_ones, t, &format!("{tier_name} lanes={width} ones"));
                    // Execute the plan constructed OUTSIDE this pool with scratch sized OUTSIDE this pool.
                    let mut out_cross = vec![DIRTY; l + s + 1];
                    let mut scr_cross = vec![DIRTY; outer_lens.1];
                    outer_prod.mul(&a_ones, &b_ones, &mut out_cross, &mut scr_cross);
                    assert_eq!(out_cross, ones_product(l, s), "{tier_name} cross-pool reuse width={width}");
                    // Remainder = 1 limb on final chunk (tests last group with 1-limb remainder).
                    let l_rem1 = (l / chunk_len) * chunk_len + 1;
                    check_product(l_rem1, s, &a_ones[..l_rem1], &b_ones, t, &format!("{tier_name} lanes={width} rem1 ones"));
                    // Reused plan with smaller `long` dropping `call_lanes` to 1.
                    let mut scratch = vec![DIRTY; prod.scratch_len()];
                    let short_l = chunk_len / 2;
                    let mut out_short = vec![DIRTY; short_l + s + 1];
                    prod.mul(&a_rand[..short_l], &b_rand, &mut out_short, &mut scratch);
                    assert_eq!(out_short, schoolbook(&a_rand[..short_l], &b_rand), "{tier_name} lanes={width} short reuse");
                    // `s == 1` reuse on parallel plan (tests `spill == 0` in parallel tail stitch!).
                    let mut out_s1 = vec![DIRTY; l + 2];
                    prod.mul(&a_ones, &[u64::MAX], &mut out_s1, &mut scratch);
                    assert_eq!(out_s1, ones_product(l, 1), "{tier_name} lanes={width} s=1 reuse");
                }
            });
        }
    }
}

// Phase 3 (Hazards #4A, #4B & `takes()` reuse): `2 * s > chunk_max`, `chunk_len < s`, reuse for
// shorter/longer/swapped/empty inputs, and `sqr` on a `Chunked` plan.
#[test]
fn test_chunked_edge_cases_and_takes() {
    let mut rng = StdRng::seed_from_u64(0xc400_0002);

    // Hazard #4A & #4B: `2 * s > chunk_max` must NOT panic in `clamp`, and when `chunk_len < s`
    // (explicitly reached at `(8191, 129)` where `min_n = 256, chunk_len = 128 < s = 129`),
    // `lanes` MUST drop to 1 and BOTH `mul` and `sqr(&b)` (which exceeds `inner.min_size()` and
    // takes `Product::sqr`'s chunked fallback!) must be exact.
    let mut saw_chunk_lt_s = [false; 4];
    for (ti, (tier_name, t)) in [
        ("30-bit", SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_chunk_max(64)),
        ("60-bit", SERIAL.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_chunk_max64(64)),
        ("30-bit pool", ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_chunk_max(64)),
        ("60-bit pool", ON_POOL.with_wide(Some(0)).with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_ratio(2).with_chunk_max64(64)),
    ]
    .into_iter()
    .enumerate()
    {
        for (l, s) in [(500usize, 200usize), (600, 100), (1500, 256), (8191, 129)] {
            let prod = Product::new(l, s, &t).unwrap();
            assert!(prod.takes(l, s), "plan made for ({l}, {s}) must take ({l}, {s}) ({tier_name})");
            assert!(prod.takes(s, l), "takes must be symmetric ({l}, {s}) ({tier_name})");
            if let Some(ProductMode::Chunked { inner, chunk_len, short_cap, lanes }) = prod.mode() {
                if lanes > 1 {
                    assert!(short_cap <= chunk_len, "Hazard #4B violated: short_cap={short_cap} > chunk_len={chunk_len} with lanes={lanes}");
                }
                if chunk_len < s {
                    assert_eq!(lanes, 1, "Hazard #4B violated: chunk_len={chunk_len} < s={s} must force lanes=1");
                    assert!(2 * s - 1 > inner.min_size(), "expected sqr({s}) to exercise chunked sqr fallback");
                    saw_chunk_lt_s[ti] = true;
                }
            }
            let a: Vec<u64> = (0..l).map(|_| edge_limb(&mut rng)).collect();
            let b: Vec<u64> = (0..s).map(|_| edge_limb(&mut rng)).collect();
            let mut out = vec![DIRTY; l + s + 1];
            let mut scratch = vec![DIRTY; prod.scratch_len()];
            prod.mul(&a, &b, &mut out, &mut scratch);
            assert_eq!(out, schoolbook(&a, &b), "Hazard #4A/4B ({l}x{s} {tier_name})");

            // `sqr` on the shorter operand (exercises `Product::sqr`'s chunked fallback when `chunk_len < s`!).
            assert!(prod.takes(s, s), "plan for ({l}, {s}) should take sqr({s}) ({tier_name})");
            let mut sq = vec![DIRTY; 2 * s + 1];
            prod.sqr(&b, &mut sq, &mut scratch[..prod.sqr_scratch_len()]);
            assert_eq!(sq, schoolbook(&b, &b), "sqr({s}) on chunked plan ({l}x{s} {tier_name})");
        }
    }
    assert!(saw_chunk_lt_s.iter().all(|&seen| seen), "chunk_len < s + chunked sqr fallback not reached on all 4 configs: {saw_chunk_lt_s:?}");

    // Voluntary `wide` crossover (`ntt_sizes32(l + s - 1, s).is_ok()`) must NOT force low-ratio
    // `tier_preserve` chunking into slower 6-prime serial 30-bit chunks, while high-ratio shapes
    // still chunk in 30-bit and true 30-bit ceiling spills still preserve 30-bit.
    let p4 = Tuning::preset(4);
    if p4.wide().is_some_and(|w| w <= 8_500_000) {
        let low_ratio = Product::new(6_000_000, 2_500_000, &p4).unwrap();
        assert!(matches!(low_ratio.mode(), Some(ProductMode::Direct(Plan::Wide(_)))), "6M x 2.5M at wide=8.4M must stay Direct 60-bit, got {:?}", low_ratio.mode());
        let high_ratio = Product::new(12_000_000, 250_000, &p4).unwrap();
        assert!(matches!(high_ratio.mode(), Some(ProductMode::Chunked { inner: Plan::Pool(_), .. })), "12M x 250K at wide=8.4M should chunk in 30-bit, got {:?}", high_ratio.mode());
    }

    // `takes()` reuse: shorter (`long <= chunk_len` -> 1 chunk), swapped, `long > long_max` with
    // `short <= short_cap`, empty `(0, s)` / `(l, 0)`, and `sqr` on a chunked plan.
    let t = SERIAL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(512);
    let (l, s) = (2000usize, 64usize);
    let prod = Product::new(l, s, &t).unwrap();
    let Some(ProductMode::Chunked { chunk_len, short_cap, .. }) = prod.mode() else {
        panic!("expected Chunked");
    };
    assert!(short_cap >= s);
    let mut scratch = vec![DIRTY; prod.scratch_len()];

    // Shorter inputs (`long <= chunk_len` -> 1 chunk).
    let (sa, sb): (Vec<u64>, Vec<u64>) = ((0..chunk_len.min(100)).map(|_| edge_limb(&mut rng)).collect(), (0..32).map(|_| edge_limb(&mut rng)).collect());
    assert!(prod.takes(sa.len(), sb.len()) && prod.takes(sb.len(), sa.len()));
    let mut out = vec![DIRTY; sa.len() + sb.len() + 1];
    prod.mul(&sa, &sb, &mut out, &mut scratch);
    assert_eq!(out, schoolbook(&sa, &sb));
    prod.mul(&sb, &sa, &mut out, &mut scratch);
    assert_eq!(out, schoolbook(&sb, &sa));

    // Longer `long > long_max` with `short <= short_cap`.
    let big_l = 3 * l + 17;
    assert!(prod.takes(big_l, short_cap) && prod.takes(short_cap, big_l));
    let big_a = vec![u64::MAX; big_l];
    let cap_b = vec![u64::MAX; short_cap];
    let mut out_big = vec![DIRTY; big_l + short_cap + 1];
    prod.mul(&big_a, &cap_b, &mut out_big, &mut scratch);
    assert_eq!(out_big, ones_product(big_l, short_cap));

    // Empty operands on a chunked plan.
    assert!(prod.takes(0, s) && prod.takes(l, 0) && prod.takes(0, 0));
    let mut empty_out = vec![DIRTY; 4];
    assert_eq!(prod.mul(&[], &cap_b, &mut empty_out, &mut scratch), 0);
    assert_eq!(empty_out, [0; 4]);
    empty_out.fill(DIRTY);
    assert_eq!(prod.mul(&big_a, &[], &mut empty_out, &mut scratch), 0);
    assert_eq!(empty_out, [0; 4]);

    // `sqr` on a chunked plan (`x.len() <= short_cap.min(chunk_len)`).
    let sq_len = short_cap.min(chunk_len).min(50);
    let sq_a: Vec<u64> = (0..sq_len).map(|_| edge_limb(&mut rng)).collect();
    assert!(prod.takes(sq_len, sq_len));
    let mut sq_out = vec![DIRTY; 2 * sq_len + 1];
    prod.sqr(&sq_a, &mut sq_out, &mut scratch[..prod.sqr_scratch_len()]);
    assert_eq!(sq_out, schoolbook(&sq_a, &sq_a));
}

// Phase 3 (Hazard #4B): a parallel `Chunked` plan (`lanes > 1`) refuses `short > short_cap` and panics.
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "does not take operands")]
fn test_chunked_parallel_refuses_short_past_short_cap() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| {
        let t = ON_POOL.with_chunk_from(Some(0)).with_chunk_min_short(1).with_chunk_max(512);
        let prod = Product::new(4096, 64, &t).unwrap();
        let Some(ProductMode::Chunked { short_cap, lanes, .. }) = prod.mode() else {
            panic!("wrong mode");
        };
        assert!(lanes > 1, "expected parallel chunked plan");
        assert!(!prod.takes(4096, short_cap + 1), "must reject short > short_cap when lanes > 1");
        let a = vec![1u64; 4096];
        let b = vec![1u64; short_cap + 1];
        let mut out = vec![0u64; a.len() + b.len()];
        let mut scratch = vec![0u64; prod.scratch_len()];
        prod.mul(&a, &b, &mut out, &mut scratch);
    });
}

// Phase 3 (OPT-01): 30-bit tier preservation past `MAX_LEN32_FIVE` (`31_457_280`) in `--release`.
#[cfg(target_pointer_width = "64")]
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn test_chunked_preserves_30_bit_tier_past_ceiling() {
    let (l, s) = (35_000_000usize, 1_000usize);
    for t in [Tuning::preset(1), Tuning::preset(1).with_wide(None)] {
        let direct_t = t.with_chunk_from(None);
        let direct = Product::new(l, s, &direct_t).unwrap();
        assert!(matches!(direct.mode(), Some(ProductMode::Direct(Plan::Wide(_)))), "direct must spill to 60-bit past 31.4M");
        let chunked = Product::new(l, s, &t).unwrap();
        match chunked.mode() {
            Some(ProductMode::Chunked { inner: Plan::Pool(sizes), .. }) => {
                assert_eq!(sizes.primes().len(), 5, "35M x 1K should stay in 5-prime 30-bit tier");
            }
            other => panic!("expected 30-bit Chunked plan for 35M x 1K, got {other:?}"),
        }
        assert!(
            chunked.scratch_len() * 4 < direct.scratch_len(),
            "expected >=4x less scratch: chunked={}, direct={}",
            chunked.scratch_len(),
            direct.scratch_len()
        );
    }
    // Verify exact `ones_product(35_000_000, 1_000)` in one pass without duplicating 280 MB `want`.
    let t = Tuning::preset(1);
    let chunked = Product::new(l, s, &t).unwrap();
    let a = vec![u64::MAX; l];
    let b = vec![u64::MAX; s];
    let mut out = vec![0u64; l + s];
    let mut scratch = vec![0u64; chunked.scratch_len()];
    assert_eq!(chunked.mul(&a, &b, &mut out, &mut scratch), 0);
    assert_eq!(out[0], 1);
    assert!(out[1..s].iter().all(|&v| v == 0), "ones_product[1..s] must be 0");
    assert!(out[s..l].iter().all(|&v| v == u64::MAX), "ones_product[s..l] must be u64::MAX");
    assert_eq!(out[l], u64::MAX - 1);
    assert!(out[l + 1..].iter().all(|&v| v == u64::MAX), "ones_product[l+1..] must be u64::MAX");
}
