//! Ground truth: the field, the tables, transforms against their sums, convolutions against the
//! cyclic sum, the CRT, the size choice, and whole products against schoolbook.
use super::convolution::{
    load32, load_head, load_stretch_on, load_top, load_top_head, load_top_stretch_on, pointwise32,
    pointwise_stretch_on,
};
use super::field::{factor_as, size_parts, Lanes, Lazy, Modulus, Reduce, Rounded};
use super::size::{all_sizes, all_sizes64, POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};
use super::transform::{fills64, ntt_radix, pool_grain, stage_on, stage_stretch, stretches, Knobs32, Shared};
use super::twiddles::{factors_on, stages, NTTDir};
use super::{convolution::*, crt::*, field::*, size::*, transform::*, twiddles::*, *};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// `$f::<P>(args)` for every prime of the pool.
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

    assert!(two.clone() == two && two != three);
    assert_eq!(two.pow(10).from(), 1024);
    assert_eq!(three.pow(P1::P as u64 - 1).from(), 1);
    // A whole limb goes in by its halves.
    assert_eq!(Montgomery::<P1>::to(u64::MAX).from() as u64, u64::MAX % P1::P as u64);
}

// A pool prime is a prime between 2^29 and 2^30, its generator's powers are primitive roots of
// every size it has, and its butterflies' constants are the roots they are meant to be.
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
            // Its order holds every power of the radix in P - 1.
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

// A policy's products and butterflies a lane at a time: their values and ranges, from operands at
// the ends of the ranges they take. Both policies on every target.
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
    each_prime32!(lazy_forms_hold, u64, 0x1a2f);
    fn both<P: NTTPrime32>(seed: u64) {
        policy_holds::<Lazy, P>(seed);
        policy_holds::<Rounded, P>(seed);
    }
    each_prime32!(both, u64, 0x90f1);
}

// Every size P has up to `max` points: 1, 3, 5, 9, 15 or 27 times a power of two, as P - 1 allows.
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

// Both transforms against their sums at every size P has to 600 points: forward into the stages'
// order, backward from it. Values run to the top of each range, where a missing correction would
// wrap; debug builds assert every bound.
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

// The sum of x[j] w^(j k) mod P at each k, for w an n-th root of one: what a transform stands
// for.
fn sums32<P: NTTPrime32>(x: &[u32], w: u32) -> Vec<u32> {
    let (n, p) = (x.len(), P::P);
    let mut pw = vec![1u32; n];
    for i in 1..n {
        pw[i] = mod_mul32(pw[i - 1], w, p);
    }
    (0..n).map(|k| x.iter().enumerate().fold(0, |acc, (j, &x)| add_mod(acc, mod_mul32(x % p, pw[j * k % n], p), p))).collect()
}

// `ntt32` at every size P has to 600 points, on residues to p - 1: forward gives each frequency's
// sum on `ntt_root32`'s root, in the stages' order and in frequency order after
// `ntt_natural_order`; backward after forward is the input; backward of any spectrum (via
// `ntt_transform_order`) is the inverse's sum.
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

// `reorder` both ways and `NttSpectrum` against `spectrum_order`: every size to 2,000 points, and
// sizes for each path (bit reversal in place to 2^13 and by tiles past it, with even and odd
// middles; a mixed size through the stack to 3,840 points and cut into chunks once and twice; seven
// rows cut once; 21, 25, 27, 45 and 135 rows through the stack and cut once, and 135 twice). In turn
// and on the pool, on both tiers' words.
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
        for par in [false, true] {
            let mut got = slots.clone();
            reorder(&mut got, false, par, &SERIAL);
            assert!(got == want, "{n} points in order, across the pool {par}");
            reorder(&mut got, true, par, &SERIAL);
            assert!(got == slots, "{n} points back in a transform's order, across the pool {par}");
        }
        // And read where they lie: the frequency at each slot is found there.
        let read = NttSpectrum::new(&slots);
        assert!((0..n).all(|slot| read.slot(order[slot]) == slot && read[order[slot]] == slot as u32), "{n} points read by frequency");
        let mut got: Vec<u64> = (0..n as u64).collect();
        reorder(&mut got, false, false, &SERIAL);
        assert!(got.iter().zip(&want).all(|(&g, &w)| g == w as u64), "{n} words in order");
        reorder(&mut got, true, false, &SERIAL);
        assert!(got.iter().enumerate().all(|(slot, &g)| g == slot as u64), "{n} words back in a transform's order");
    }
}

#[test]
fn test_transforms_match_the_sums() {
    each_prime32!(transforms_match, u64, 0xd1f);
    each_prime32!(caller_transforms_match, u64, 0xca11);
}

// What `ntt32` and `ntt64` add, and both spectrum orders, on the pool at sizes whose passes are cut
// (asserted), against the lazy transforms' residues. Backward's pairs are an odd count, so
// stretches end at every vector remainder.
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

// A 60-bit lane form against a word, at the ends and at random: wrapping sums, both halves of a
// product against the 128-bit one, `under` over its whole domain (lanes under 2kp, kp to 2^63), and
// the kernels' two products.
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
        assert!(lanes(va.mul_hi(vb)) == each(&high), "{name}: mul_hi of {a:?}, {b:?}");
        assert!(each(&mul_hi_halves) == each(&high), "the high word from halves, of {a:?}, {b:?}");
        assert!(va.top() == *a.iter().max().unwrap(), "{name}: top of {a:?}");
        assert!(lanes(va.reverse()).iter().rev().eq(a.iter()), "{name}: reverse");

        let kp: Vec<u64> = (0..V::N).map(|_| [1, 2, 1 << 63, rng.gen_range(1..=1 << 63)][rng.gen_range(0..4)]).collect();
        let x: Vec<u64> = kp.iter().map(|&kp| [0, kp - 1, kp, kp - 1 + kp, word(&mut rng, kp) + word(&mut rng, kp)][rng.gen_range(0..5)]).collect();
        let (vx, vkp) = unsafe { (V::load(x.as_ptr()), V::load(kp.as_ptr())) };
        let want: Vec<u64> = x.iter().zip(&kp).map(|(&x, &kp)| if x < kp { x } else { x - kp }).collect();
        assert!(lanes(vx.under(vkp)) == want, "{name}: under of {x:?} by {kp:?}");

        // The product by a root, of any word, and the pointwise product, of two under 16p.
        let (p, w) = (Q3::P, rng.gen_range(0..Q3::P));
        let pair = [w, shoup64(w, p)];
        let want: Vec<u64> = a.iter().map(|&a| mul_shoup64(a, pair, p)).collect();
        assert!(lanes(shoup_on(va, splat2(pair), V::splat(p))) == want, "{name}: shoup_on of {a:?} by {w}");

        // Words that lie in turn, taken apart by twos and by fours, and put back.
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
        // The second operand as a word brings it under 2p, which is the target's to choose.
        let narrow = |y: u64| Lanes64::settled::<Q3>(y);
        assert!(y.iter().all(|&y| narrow(y) < 2 * p && narrow(y) % p == y % p), "a word settled, of {y:?}");
        let want: Vec<u64> = x.iter().zip(&y).map(|(&x, &y)| mont_mul_lazy64(x, narrow(y), p, Q3::P_INV)).collect();
        assert!(lanes(point_on::<V, Q3>(vx, vy)) == want, "{name}: point_on of {x:?}, {y:?}");
    }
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

    // AVX-512's 64-bit permute tables followed as the permute follows them (lane i is word `by[i]`
    // of a's eight then b's): `load2`, `load4` and `store4` must take words apart by twos and fours
    // and put them back.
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
            lanes64_agree_with::<super::field::Avx2x64>("AVX2, 64-bit lanes");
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

// An operand's load a lane at a time: its head, then the other limbs by the one-lane kernel.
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

// The load fused with the widest layer, a lane at a time.
fn load_top_one_lane<P: NTTPrime32>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32]) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    // SAFETY: as `load_top` has it.
    unsafe { load_top_stretch_on::<u32, P>(rest, dst, h, w, wp, 0, rest.len()) };
}

// A radix stage's butterflies over `x` in stretches of `grain`, against the stage whole a lane
// at a time.
fn stage_stretches_agree<P: NTTPrime32, D: NTTDir>(x: &[u32], radix: usize, w: &[u32], wp: &[u32], grain: usize) {
    let n = x.len();
    let (mut got, mut want) = (x.to_vec(), x.to_vec());
    let at = Shared(got.as_mut_ptr());
    stretches(n / radix, grain, &|from, to| stage_stretch::<P, D>(at, n, radix, w, wp, from, to, Knobs32::of(&SERIAL)));
    // SAFETY: the stage's tables, for a transform of this length.
    unsafe { stage_on::<u32, P, D>(&mut want, radix, w, wp, Knobs32::of(&SERIAL)) };
    assert!(got == want, "radix-{radix} stage of {n} points in stretches of {grain} on {}", lanes_in_use());
}

// The kernels in this machine's lanes against one lane, to the bit: each odd part, both directions,
// values to the top of each range; each pooled pass run whole and cut at a small grain.
fn kernels_agree<P: NTTPrime32>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
    let p = P::P;
    // 27 2^13 past a leaf, under its three radix-3 stages, where the prime has it.
    let mut sizes = sizes32::<P>(27 << 13);
    sizes.retain(|&n| n <= 64 || (n >= 1 << 11 && n <= 1 << 13) || n == 1 << 14 || n == 27 << 13);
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

            // The pointwise product and square.
            let y = fill(2 * p);
            let grain = 32 + n / 7;
            for b in [Some(&y[..]), None] {
                let (mut want, mut whole, mut cut) = (got.clone(), got.clone(), got.clone());
                // SAFETY: the n points of `want`, and of `y` where there is one.
                unsafe { pointwise_stretch_on::<u32, P>(Shared(want.as_mut_ptr()), b, 0, n) };
                pointwise32::<P>(&mut whole, b, usize::MAX);
                pointwise32::<P>(&mut cut, b, grain);
                assert!(want == whole && want == cut, "pointwise product of {n} points on {}", lanes_in_use());
            }

            let wide = fill(4 * p);
            let (mut got, mut want) = (wide.clone(), wide.clone());
            transform32::<P, NTTBackward>(&mut got, &tw, &SERIAL);
            ntt_one_lane::<P, NTTBackward>(&mut want, &tw, &SERIAL);
            assert!(got == want, "backward at {n} points on {}", lanes_in_use());

            // A caller's transforms in these lanes: the lazy ones' residues a lane at a time,
            // brought under p; backward's turned about and over n.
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
            load32::<P>(&limbs, &mut got, usize::MAX);
            load_one_lane::<P>(&limbs, &mut want);
            load32::<P>(&limbs, &mut cut, grain);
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
                load32::<P>(limbs, &mut whole, usize::MAX);
                transform32::<P, NTTForward>(&mut whole, &tw, &SERIAL);
                let (lower, upper) = got.split_at_mut(n / 2);
                transform32::<P, NTTForward>(lower, &tw, &SERIAL);
                transform32::<P, NTTForward>(upper, &tw, &SERIAL);
                assert!(got.iter().zip(&whole).all(|(&g, &w)| g % p == w % p && g < 2 * p), "fused load at {n} points");
            }
        }
    }
}

#[test]
fn test_kernels_agree_with_one_lane() {
    each_prime32!(kernels_agree, u64, 0x51d);
    // Every narrower form the machine has too (AVX2 on an AVX-512 CPU). The cap is process-wide and
    // harmless: every form gives the same values.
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
    // The 60-bit tier has no one-lane entry: its kernels under a one-lane tuning are the reference
    // every vector form must match.
    let (one, mut seen) = (kernels64_leave(0x64d, 1), vec![1]);
    for lanes in [2, 4, 8] {
        let has = lanes64_within(lanes);
        if !seen.contains(&has) {
            seen.push(has);
            assert!(kernels64_leave(0x64d, lanes) == one, "the 60-bit tier's kernels in {has} lanes against one");
        }
    }
    if seen.len() == 1 {
        println!("the 60-bit tier's vector kernels NOT checked: this machine runs it a word at a time");
    }
}

// What the 60-bit kernels leave in at most `lanes` lanes: both transforms, a convolution and a
// square, at every size to 300 points and one of each odd part past a leaf, some with every gate
// open.
fn kernels64_leave(seed: u64, lanes: usize) -> Vec<Vec<u64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let (p, mut out) = (Q2::P, Vec::new());
    let (serial, split) = (SERIAL.with_lanes64(lanes), SPLIT.with_lanes64(lanes));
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
        // The transforms as a caller has them, of residues.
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
    out
}

// Both convolutions mod P against the cyclic sum at every size P has to 2,000 points. Operands up
// to 48 limbs keep the reference short and wrap to 96 points; limbs run past P.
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

        // Scratch comes filled, as a caller's pooled or stack scratch does.
        let mut table = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0x5ca7_c4ed; n];
        let mut second = vec![0x5ca7_c4ed; n];

        ntt_convolution32::<P>(&a, &b, &mut res, &tw, &mut second, gates);
        assert_eq!(read32::<P>(&res), cyclic(&a, &b, n, P::P as u64), "product at {n} points, {gates:?}");

        ntt_sqr_convolution32::<P>(&b, &mut res, &tw, gates);
        assert_eq!(read32::<P>(&res), cyclic(&b, &b, n, P::P as u64), "square at {n} points, {gates:?}");

        // The process's cached tables are the same tables.
        let tw = dyn_ntt_table32::<P>(n);
        ntt_convolution32::<P>(&b, &a, &mut res, &tw, &mut second, gates);
        assert_eq!(read32::<P>(&res), cyclic(&a, &b, n, P::P as u64), "product at {n} points on the cache");

        // And with every point of the result in play.
        dense_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
    }
}

// The cyclic convolution of a and b at n points mod p, each coefficient times n: what a
// convolution leaves, as `read32` and `read64` give it. b's zero limbs are passed over.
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

// The tests' own tunings, so a re-measured preset cannot stop a test reaching its path. `SERIAL`
// never uses the pool; `ON_POOL` puts every call on it and splits everything; `SPLIT` is that as
// code under a public call sees it.
pub(crate) const SERIAL: Tuning = Tuning::FLOOR
    .with_leaf_log(12)
    .with_load_top_from(512)
    .with_prefetch_from(1 << 18)
    .with_prefetch_ahead(256)
    .with_crt_block(256)
    .with_tile_ahead(4)
    .with_tile_ask_from(8 << 20)
    .with_line(128)
    .with_leaf64(1 << 12)
    .with_tile64(1 << 9)
    .with_top8_min(1 << 11)
    .with_lanes64(usize::MAX)
    .with_cut_light(Cut { least: 1 << 15, count: 8 })
    .with_cut_stage(Cut { least: 1 << 12, count: 4 })
    .with_cut_core(Cut { least: 1 << 12, count: 1 })
    .with_cut_crt(Cut { least: 1 << 12, count: 4 })
    .with_cut_last(Cut { least: 1 << 15, count: 8 });
pub(crate) const ON_POOL: Tuning = SERIAL.with_pool_from(0).with_pool_from64(0).with_split_from(0);
pub(crate) const SPLIT: Tuning = ON_POOL.pooled();
// `SPLIT` with a radix stage's legs cut from 256 points: the 60-bit composites' nested stages in
// stretches at sizes a debug build can afford.
const FINE: Tuning = SPLIT.with_cut_stage(Cut { least: 1 << 8, count: 4 });

// A convolution's coefficients times its size, mod P, from what it leaves: a point times 2^32
// is that, and the points are anywhere in [0, 4p).
fn read32<P: NTTPrime32>(res: &[u32]) -> Vec<u64> {
    assert!(res.iter().all(|&r| r < 4 * P::P));
    res.iter().map(|&r| Montgomery::<P>::to(r as u64).val() as u64).collect()
}

#[test]
fn test_convolutions_match_the_cyclic_sum() {
    // With no split, and with every step that can split doing so.
    for gates in [&SERIAL, &SPLIT] {
        each_prime32!(convolutions_match, (&'static Tuning, u64), (gates, 0x9a7e));
    }
}

// A convolution with every result point in play at a few passes' cost: one operand fills the
// transform, the other is a few limbs far apart. A mostly-zero result would hide a skipped
// butterfly.
fn dense_convolution_matches<P: NTTPrime32>(
    n: usize,
    tw: &impl NTTTwidles32<P>,
    rng: &mut StdRng,
    gates: &Tuning,
) {
    dense_convolution_of::<P>(n, (n, n), &[0, n / 3, n / 2 + 1, n - 1], tw, rng, gates);
}

// The same on operands of half the points (n / 2 and n / 2 + 1 limbs), the shape whose load is
// one pass with the widest layer. Nothing wraps, and three copies still reach every point.
fn half_convolution_matches<P: NTTPrime32>(
    n: usize,
    tw: &impl NTTTwidles32<P>,
    rng: &mut StdRng,
    gates: &Tuning,
) {
    dense_convolution_of::<P>(n, (n / 2, n / 2 + 1), &[0, n / 3, n / 2], tw, rng, gates);
}

// One operand of `long` random limbs, the other `short` limbs that are zero but at `taps`.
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

// That past a leaf (2^12 points), where the core goes depth first: one and two levels over leaves
// of both sizes, alone and under radix-3 and radix-5 stages.
fn large_convolutions_match<P: NTTPrime32>(max: usize) {
    let mut rng = StdRng::seed_from_u64(0x1a26e ^ P::P as u64);
    let mut sizes = sizes32::<P>(max);
    sizes.retain(|&n| n > 1 << SERIAL.leaf_log && (n.is_power_of_two() || n.trailing_zeros() == SERIAL.leaf_log + 1));
    for n in sizes {
        let tw = dyn_ntt_table32::<P>(n);
        dense_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
        // And by the load that is one pass with the widest layer, whose halves go on alone.
        if n.is_power_of_two() {
            half_convolution_matches::<P>(n, &tw, &mut rng, &SERIAL);
        }
    }
}

#[test]
fn test_large_convolutions_match_the_cyclic_sum() {
    // Every prime to two sizes past a leaf, and two of them on to two levels.
    each_prime32!(large_convolutions_match, usize, 1 << 14);
    large_convolutions_match::<P1>(1 << 17);
    large_convolutions_match::<P3>(1 << 15);
    // With every gate open: the core's quarters and stretches on the pool, a stage's butterflies
    // cut from legs of 2^14 points (radix 5 at 15 2^13, both at 15 2^14), loads and the pointwise
    // product from 2^18. Shorter sizes run those passes whole.
    assert!(SPLIT.cut_stage.grain((15 << 13) / 5, true) != usize::MAX, "15 2^13 points no longer cut a radix-5 stage");
    assert!(SPLIT.cut_stage.grain((15 << 14) / 15, true) != usize::MAX, "15 2^14 points no longer cut a radix-3 stage");
    assert!(pool_grain(1 << 18, &SPLIT) != usize::MAX, "2^18 points no longer cut a load");
    let mut rng = StdRng::seed_from_u64(0x9a7e5);
    for n in [1usize << 13, 1 << 16, 1 << 17, 15 << 13, 15 << 14, 1 << 18] {
        dense_convolution_matches::<P1>(n, &dyn_ntt_table32::<P1>(n), &mut rng, &SPLIT);
    }
    // 27 2^k's three radix-3 stages: past a leaf on one thread, and each stage cut into
    // stretches (its third's legs are 2^14 points) with its blocks side by side.
    assert!(SPLIT.cut_stage.grain(1 << 14, true) != usize::MAX, "27 2^14 points no longer cut their third radix-3 stage");
    for (n, gates) in [(27usize << 13, &SERIAL), (27 << 14, &SPLIT)] {
        dense_convolution_matches::<P8>(n, &dyn_ntt_table32::<P8>(n), &mut rng, gates);
    }
    // The fused load in stretches, and its halves side by side.
    for n in [1usize << 13, 1 << 18] {
        half_convolution_matches::<P1>(n, &dyn_ntt_table32::<P1>(n), &mut rng, &SPLIT);
    }
}

// A table's second words under policy R against division: in lanes and a word at a time, at a
// residue's ends and at random, at lengths leaving every vector remainder.
fn factors_match<R: Reduce, P: NTTPrime32>(seed: u64) {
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
fn lane_factors_match<P: NTTPrime32>(seed: u64) {
    factors_match::<Lazy, P>(seed);
    factors_match::<Rounded, P>(seed);
}

// A built table against what it holds: stage legs are powers of the stage's root, core layers
// powers of theirs, every factor its power's, and the roots fit together (a stage's root to its
// radix is the next stage's).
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

// The cache's tables against tables built for the one size, asked for in an order that grows
// the core under handles already given out.
fn cached_tables_match<P: NTTPrime32>(_: ()) {
    let mut sizes = sizes32::<P>(1 << 11);
    // Large, small, then the rest: the core grows twice, with handles still held.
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
    each_prime32!(cached_tables_match);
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

// The CRT's limbs against their number. A coefficient is chosen by Garner digits at 0, 1, the
// prime's two largest and at random, so from 0 to the product less one; its remainders go in as
// convolutions of several sizes leave them. Five and six primes in several orders.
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
        let crt = CRT32.scaled(&sizes);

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
                let r_inv = mod_pow32(((1u64 << 32) % p as u64) as u32, p as u64 - 2, p);
                let rem = want.iter().rev().fold(0u128, |r, &l| ((r << 64) | l as u128) % p as u128) as u32;
                let carried = mod_mul32(mod_mul32(rem, n, p), r_inv, p);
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
            crt.crt(&refs, &mut lo, &mut mid, &mut hi, &SERIAL);
            assert!((0..len).all(|t| [lo[t], mid[t], hi[t]] == want), "bulk CRT of {len} coefficients");
        }
    }
}

// Whether prime P has a transform of n points: 1, 3, 5, 9 or 15 times a power of two that
// divides P - 1 with it.
fn is_size_of<P: NTTPrime32>(n: usize) -> bool {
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
    // 45 and 25 are not sizes, though P3 - 1 holds both. 27 is where p - 1 has three 3s (P8 to
    // 27 2^21) and not where it has two (P7). P2 - 1 has one 3, so no size of nine, and P7 - 1
    // no 5.
    assert!(!is_size_of::<P3>(45) && !is_size_of::<P3>(25) && is_size_of::<P8>(27 << 21) && !is_size_of::<P7>(27));
    assert!(!is_size_of::<P2>(9) && !is_size_of::<P7>(5) && is_size_of::<P1>(15 << 24));
    // Nor is 7 a size of the pool's, though P2 - 1 and P7 - 1 hold one: it is the 60-bit tier's.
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
                // Cheapest first.
                assert!(i == 0 || ntt_cost(sizes.sizes()[i - 1]) <= ntt_cost(size));
            }
            // The primes' product holds a coefficient of that many terms.
            assert!(sizes.modulus()[2] as u128 >= terms as u128);
        }
    }
    // Five primes while they hold the coefficient, six past that, none past the pool's reach.
    assert_eq!(ntt_sizes32(1 << 10, 1 << 9).unwrap().cnt, 5);
    assert_eq!(ntt_sizes32(1 << 23, 1 << 22).unwrap().cnt, 6);
    // A balanced product reaches 9 2^21 coefficients, the longest size six of the pool's primes
    // have; one of few terms, which five primes hold, reaches 15 2^21, the longest five have (P8's
    // 27 2^20 the fifth). Past either the answer is the error, which says what was asked: such a
    // product is the 60-bit tier's.
    assert!(ntt_sizes32(9 << 21, 9 << 20).is_ok());
    let past = (9 << 21) + 1;
    assert_eq!(ntt_sizes32(past, past / 2), Err(NttTooLarge { coefficients: past, terms: past / 2 }));
    assert!(ntt_sizes32(15 << 21, 3).is_ok());
    assert_eq!(ntt_sizes32((15 << 21) + 1, 3), Err(NttTooLarge { coefficients: (15 << 21) + 1, terms: 3 }));
    assert!(ntt_sizes32(1 << 27, 1).is_err());
    assert!(find_ntt_size::<P6>(27 << 19).is_ok() && find_ntt_size::<P6>((27 << 19) + 1).is_err());

    // The choice costs the least of every five and six pool primes that hold the coefficient, five
    // on a tie: past each size from a million points, at a balanced product's terms and fewer.
    for from in all_sizes().into_iter().filter(|&s| s >= 1 << 20 && s < NTT_MAX_LEN) {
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

// The size of the pool's prime idx for n coefficients, where it has one.
fn size_within_pool(idx: usize, n: usize) -> Option<usize> {
    with_ntt_prime(idx, SizeOf(n))
}

// The pool's guarantee (`examples/pool_search.rs`): every product to `NTT_MAX_LEN` coefficients has
// five primes (six where five do not hold it) each within `POOL_COST_BOUND` of the cheapest size,
// and `ntt_sizes32` costs no more. Sizes change only past a size, so the worst case is one
// coefficient past each, at the longest balanced product's terms before the next.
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
            let got = ntt_sizes32(n, terms).unwrap_or_else(|_| panic!("no primes for {n} coefficients"));
            assert!(pool_holds(got.primes(), terms) && total(got.primes()) <= total(plain));
            for (&idx, &size) in got.primes().iter().zip(got.sizes()) {
                assert!(size >= n && Some(size) == each[idx]);
            }
            // The whole interval takes the same primes: its last length too.
            assert_eq!(ntt_sizes32(end, terms), Ok(got));
        }
        six += (ntt_sizes32(n, (end + 1) / 2).unwrap().cnt == 6) as usize;
    }
    // As the search printed for this pool (the figures are beside the cost table).
    assert_eq!(six, POOL_SIX_PRIME_LENGTHS);
}

// A prime's size for a number of coefficients, where it has one that large.
struct SizeOf(usize);

impl NTTPrimeFn for SizeOf {
    type Out = Option<usize>;
    fn call<P: NTTPrime32>(self) -> Option<usize> {
        // Where the prime has a size that long, asking for it does not fail.
        (P::MAX_SIZE >= self.0 as u64).then(|| find_ntt_size::<P>(self.0).unwrap())
    }
}

// One prime's convolution of a whole product, by the prime's place in the pool.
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

// a b (a squared with no b) as limbs, by the whole path a caller takes: sizes, a convolution a
// prime, the CRT, and the coefficients' limbs summed a limb apart.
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

// A product's limbs from its coefficients' three limbs each, summed a limb apart.
fn carried(lo: &[u64], mid: &[u64], hi: &[u64]) -> Vec<u64> {
    let len = lo.len();
    let mut out = vec![0u64; len + 2];
    let mut carry = 0u128;
    for k in 0..len + 2 {
        let at = |limbs: &[u64], back: usize| k.checked_sub(back).and_then(|i| limbs.get(i)).copied();
        carry += at(lo, 0).unwrap_or(0) as u128;
        carry += at(mid, 1).unwrap_or(0) as u128;
        carry += at(hi, 2).unwrap_or(0) as u128;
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
const PRODUCT_SHAPES: [(usize, usize); 22] = [
    (1, 1), (1, 2), (2, 2), (3, 2), (4, 4), (5, 5), (7, 3), (8, 8), (13, 12), (23, 23),
    (33, 32), (40, 9), (64, 64), (65, 64), (100, 28), (129, 127), (150, 91), (300, 1), (333, 300),
    (500, 461), (513, 512), (600, 40),
];

#[test]
fn test_products_match_schoolbook() {
    let mut rng = StdRng::seed_from_u64(0x9c0d);
    for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
        let limb = |rng: &mut StdRng| match rng.gen_range(0..6) {
            0 => 0,
            1 => u64::MAX,
            _ => rng.gen(),
        };
        let ones = round % 4 == 3;
        let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
        let gates = if round % 2 == 0 { &SERIAL } else { &SPLIT };
        assert_eq!(ntt_product32(&a, Some(&b), gates), schoolbook(&a, &b), "{la} by {lb} limbs");
        assert_eq!(ntt_product32(&a, None, gates), schoolbook(&a, &a), "{la} limbs squared");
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

// All-ones products (the largest coefficients) at the edge of five primes: the longest square on
// five and a limb longer, and a product whose shorter operand is exactly what five hold, and a limb
// more.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes unoptimised: run with --release")]
fn test_all_ones_products_at_the_six_prime_switch() {
    let mut sizes = all_sizes();
    sizes.retain(|&n| n <= NTT_MAX_LEN);

    // l limbs squared: 2l - 1 coefficients of up to l terms. Between two sizes more terms never
    // take fewer primes, so the last l on five is found by halving. It can also end a stretch, the
    // next starting on six.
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
    // And on the device, where the feature has one.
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

    // The first stretch (from, to] whose cheapest five hold fewer terms than a product that long
    // can have, and the product at its edge.
    let (to, five) = sizes
        .windows(2)
        .map(|pair| (pair[1], ntt_sizes32(pair[0] + 1, 1).unwrap()))
        .find(|&(to, five)| 2 * five.modulus()[2] as usize + 1 <= to)
        .expect("five primes hold every product");
    let hold = five.modulus()[2] as usize;
    assert_eq!(ntt_sizes32(to, hold), Ok(five));
    assert_ne!(ntt_sizes32(to, hold + 1), Ok(five));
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

// The 60-bit tier: primes and arithmetic, transforms against their sums, convolutions against the
// cyclic sum, the CRT, and products against schoolbook and the tier below (which shares no kernel).

// `$f::<Q>(args)` for each of the 60-bit tier's primes.
macro_rules! each_prime64 {
    ($f:ident, $args:expr) => {{
        $f::<Q1>($args);
        $f::<Q2>($args);
        $f::<Q3>($args);
    }};
}

// Miller-Rabin on the first twelve primes, which decides every 64-bit number.
fn is_prime64(n: u64) -> bool {
    let bases = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 || bases.iter().any(|&b| n % b == 0) {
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

// Every size of the 60-bit tier to `max` points (1, 3, 5, 7, 9, 15, 21, 25, 27, 45 or 135 times a
// power of two): its primes have them all.
fn sizes64(max: usize) -> Vec<usize> {
    all_sizes64().into_iter().filter(|&n| n <= max).collect()
}

// A value at one of a range's ends, or anywhere in it.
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
    // The rest of the primes' shape is asserted where they are listed.
    assert!(is_prime64(p));
    assert_eq!(NTT_PRIMES64[Q::IDX], p);
    assert_eq!(p.wrapping_mul(Q::P_INV), 1);
    assert_eq!(Q::R as u128, (1u128 << 64) % p as u128);

    // A root asked for has the order asked for: one to it, and not one to it over a prime.
    for den in [1u64, 2, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135, 1 << 20, 9 << 30, 1 << 41, 7 << 41, 135 << 41, 4725 << 41] {
        let w = root64::<Q>(1, den);
        assert_eq!(mod_pow64(w, den, p), 1);
        for q in [2, 3, 5, 7] {
            assert!(den % q != 0 || mod_pow64(w, den / q, p) != 1, "a {den}th root of order under {den}");
        }
    }
    // A root goes with its second word, floor(w 2^64 / p).
    let pair = |w: u64| [w, (((w as u128) << 64) / p as u128) as u64];
    // Every table's roots, and each root a twist asks for of every odd part's divisors.
    for (table, den) in [(&Q::W135[..], 135u64), (&Q::W25[..], 25), (&Q::W21[..], 21)] {
        assert!(table.iter().enumerate().all(|(i, &w)| w == pair(root64::<Q>(i as u64, den))), "the {den}th roots");
    }
    let dens = NTT_ODD_PARTS64.iter().flat_map(|&odd| (1..=odd).filter(move |den| odd % den == 0));
    for den in dens {
        for num in 0..2 * den {
            assert_eq!(unit_root64::<Q>(num, den), pair(root64::<Q>(num as u64, den as u64)), "w_{den}^{num}");
        }
    }

    // The quotient step keeps the residue and leaves under 65/64 p, at every multiple of p a word
    // holds, either side, and at random; `settled` gives the same residue under 2p.
    assert_eq!(Q::M52, ((1u128 << 72) / p as u128) as u64);
    let edges = (0..=u64::MAX / p).flat_map(|k| [k * p, k * p + 1, (k * p).saturating_sub(1), (k * p).saturating_add(p / 2)]);
    let random: Vec<u64> = (0..20_000).map(|_| rng.gen()).collect();
    for x in edges.chain([u64::MAX, u64::MAX - 1, (1 << 52) - 1, 1 << 52]).chain(random) {
        let r = quotient_step64(x, Q::M52, p);
        assert!(r % p == x % p && r < p + p / 64, "quotient_step64({x}) leaves {r}");
        let (under, settled) = (x % (16 * p), Lanes64::settled::<Q>(x % (16 * p)));
        assert!(settled < 2 * p && settled % p == under % p, "{under} settled leaves {settled}");
    }

    // Montgomery's multiply takes any word by a residue: its value, and its range lazy and not.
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

        // Shoup's multiply takes any word by a root: the second word made with no division is
        // the one the division gives, and the product is in [0, 2p).
        assert_eq!(shoup_of64::<Q>(b), pair(b), "the second word of {b}");
        let got = mul_shoup64(a, pair(b), p);
        assert!(got < 2 * p, "mul_shoup64({a}, {b}) leaves {got}");
        assert_eq!(got % p, mod_mul64(a % p, b, p), "mul_shoup64({a}, {b})");
    }
}

#[test]
fn test_primes64_are_sound() {
    each_prime64!(prime64_is_sound, 0x64a);
    // The terms the three hold: their product over 2^128, by the 192-bit reference.
    let product = NTT_PRIMES64.iter().fold([1, 0, 0], |m, &p| mul_add_192(m, p, 0));
    assert_eq!(NTT_MAX_TERMS64, product[2]);
    assert!(NTT_MAX_TERMS64 > 1 << 50);
}

// Both transforms against their sums at every size to 320 points: forward into the stages' order
// (`spectrum_order`), backward from it; the plain form and a caller's.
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

            // `ntt64`: forward leaves the same residues (in frequency order once reordered);
            // backward after it is the input; backward of any spectrum is the inverse's sum.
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

// The sum of x[j] w^(j k) mod Q at each k, for w an n-th root of one.
fn sums64<Q: NTTPrime64>(x: &[u64], w: u64) -> Vec<u64> {
    let (n, p) = (x.len(), Q::P);
    let mut pw = vec![1u64; n];
    for i in 1..n {
        pw[i] = mod_mul64(pw[i - 1], w, p);
    }
    (0..n).map(|k| x.iter().enumerate().fold(0, |acc, (j, &x)| (acc + mod_mul64(x, pw[j * k % n], p)) % p)).collect()
}

// The lazy transforms against the plain ones: the same residues within each promised range, from
// the top of each input range. Sizes to 600 points, then one of each odd part past a leaf, with odd
// and even layer counts.
fn lazy64_matches_reduced<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    let large = [1usize << 13, 1 << 14, 3 << 13, 3 << 14, 5 << 12, 5 << 13, 7 << 12, 7 << 13, 9 << 12, 9 << 13, 15 << 12, 15 << 13];
    // The composites' blocks past a leaf of 64 points, with odd and even counts of layers: their
    // own sizes past a leaf of the usual length take too long in a debug build.
    const SHORT_LEAF: Tuning = SERIAL.with_leaf64(1 << 6);
    let short = [21usize << 7, 21 << 8, 25 << 7, 25 << 8, 27 << 7, 27 << 8, 45 << 7, 45 << 8, 135 << 7, 135 << 8];
    let sizes = sizes64(600).into_iter().chain(large).map(|n| (n, &SERIAL)).chain(short.map(|n| (n, &SHORT_LEAF)));
    for (n, gates) in sizes {
        let tw = dyn_ntt_table64::<Q>(n);
        for case in 0..2 {
            // Forward as a caller runs it, forward from a loaded operand's range (4p for a power of
            // two, 2p otherwise), and backward.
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

// The network as the device runs it (`steps64`, `stage_twists64`), a level at a time on the CPU's
// butterflies, against `transform64` word for word: every size to 2,000 points and larger ones of
// each odd part, `top8_min` at both its ends and the tests' own, forward from 16p and from a loaded
// operand's range, and backward.
fn steps64_are_the_network<Q: NTTPrime64>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
    let p = Q::P;
    let large = [1usize << 13, 1 << 14, 3 << 12, 5 << 12, 7 << 11, 9 << 11, 15 << 10, 21 << 9, 25 << 9, 27 << 9, 45 << 8, 135 << 7];
    for n in sizes64(2000).into_iter().chain(large) {
        let tw = dyn_ntt_table64::<Q>(n);
        for gates in [SERIAL, SERIAL.with_top8_min(8), SERIAL.with_top8_min(usize::MAX)] {
            // 8p is no operand's range, but it parts the folds that 16p, 4p and 2p agree on.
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
                assert!(got == want, "at {n} points, backward {inverse}, from {takes}p, top8 from {}: {steps:?}", gates.top8_min());
            }
        }
    }
}

#[test]
fn test_steps64_are_the_network() {
    each_prime64!(steps64_are_the_network, 0x5e64);
}

// The lazy transforms with every gate open against the plain ones, at sizes each asserted to reach
// its path: a core's quarters and stretches (2^16; 2^17 for an odd count's eighths; 2^15 with the
// eighths whole), stages' blocks and stretches (radix 3, 5, both, and 7), and 2^18. Then with
// `trip`, its sixteen legs in stretches at 2^18, and trips of every count of layers from blocks of
// 2^12 points and of 16 (the whole core's top among them).
#[test]
fn test_split_transforms64_match() {
    const TRIP: Tuning = SPLIT.with_trip(1 << 12);
    let trips = [4u32, 6].map(|layers| [TRIP.with_trip_layers(layers), SPLIT.with_trip(16).with_trip_layers(layers)]).concat();
    assert!(trips.iter().map(|t| t.trip_layers()).max() == Some(6));
    assert!([1usize << 16, (1 << 17) / 8, (3 << 14) / 3, (15 << 14) / 15, (7 << 14) / 7].iter().all(|&block| block >= TRIP.trip() && core_splits(block, &TRIP)));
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
        // The trip makes the passes a trip each would: the words are the same.
        for t in &trips {
            let mut tripped = x.clone();
            transform64::<Q1, NTTForward>(&mut tripped, &tw, t, 16);
            assert!(tripped == got, "forward at {n} points, {} layers a trip from {}", t.trip_layers(), t.trip());
        }

        let x: Vec<u64> = (0..n).map(|_| word(&mut rng, 4 * p)).collect();
        let (mut got, mut want): (Vec<u64>, Vec<u64>) = (x.clone(), x.iter().map(|&x| x % p).collect());
        transform64::<Q1, NTTBackward>(&mut got, &tw, &SPLIT, 16);
        ntt64_reduced::<Q1, NTTBackward>(&mut want, &tw);
        assert!(got.iter().zip(&want).all(|(&g, &w)| g < 16 * p && g % p == w), "backward at {n} points, every gate open");
        for t in &trips {
            let mut tripped = x.clone();
            transform64::<Q1, NTTBackward>(&mut tripped, &tw, t, 16);
            assert!(tripped == got, "backward at {n} points, {} layers a trip from {}", t.trip_layers(), t.trip());
        }
    }
    // The composites cut `FINE`: each nested stage in stretches, its blocks side by side, down to
    // cores split into quarters.
    for n in [21usize << 12, 25 << 12, 27 << 11, 45 << 11, 135 << 10] {
        // The innermost stage's legs are as long as a core.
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

// Two radix-3 stages in one trip (`trip9`) leave the words a trip each leaves: forward from 16p
// and from a loaded operand's range, and backward, on one thread and with every gate open (blocks
// side by side, stretches cut from 256 points), at sizes with two radix-3 stages in turn as the
// whole transform's (9), with one more under them (27), under radix 5 (45) and both (135).
#[test]
fn test_radix9_trips_leave_the_same_words() {
    let mut rng = StdRng::seed_from_u64(0x99);
    let p = Q3::P;
    for n in [9usize, 18, 9 << 6, 9 << 13, 27, 27 << 5, 27 << 12, 45, 45 << 4, 45 << 11, 135, 135 << 3, 135 << 9] {
        let tw = dyn_ntt_table64::<Q3>(n);
        for plain in [SERIAL, FINE] {
            let tripped = plain.with_trip9(9);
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

// A convolution's coefficients times its size, mod Q, from what it leaves: a point times 2^64,
// and the points are anywhere in [0, 16p).
fn read64<Q: NTTPrime64>(res: &[u64]) -> Vec<u64> {
    assert!(res.iter().all(|&r| r < 16 * Q::P));
    res.iter().map(|&r| mod_mul64(r % Q::P, Q::R, Q::P)).collect()
}

// Both convolutions mod Q against the cyclic sum at every size to 2,000 points: short operands past
// Q (wrapping to 96 points), then one filling the transform against a few far-apart limbs.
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
        // Scratch comes filled.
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

// The leaves' own roots (`short_ntt_table64`, `Tuning::leaf_roots64`) leave the words the whole
// table does: transforms each way and convolutions, at every odd part, with leaves of 256 to 4,096
// points (the short table a 64th of a leaf from the top, so every leaf makes its roots), the trips
// of four and six layers (whose leaves are smaller), on one thread and with every gate open.
#[test]
fn test_leaf_roots64_leave_the_same_words() {
    let mut rng = StdRng::seed_from_u64(0x1eaf);
    let mut sizes = vec![1usize << 12, 1 << 13, 3 << 12, 5 << 11, 7 << 11, 9 << 10, 15 << 10, 21 << 9, 25 << 9, 27 << 9, 45 << 8, 135 << 7];
    if !cfg!(debug_assertions) {
        sizes.extend([1 << 16, 1 << 17, 1 << 18, 3 << 16, 7 << 15, 135 << 11]);
    }
    // The last: leaves longer than any core, under the whole core's six-layer trip.
    let tunings = [SERIAL.with_leaf64(256), SERIAL.with_leaf64(4096), SPLIT.with_leaf64(1024), SPLIT.with_leaf64(256).with_trip(256), SPLIT.with_leaf64(4096).with_trip(1 << 12).with_trip_layers(6), SPLIT.with_leaf64(1 << 30).with_trip(16).with_trip_layers(6)];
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
    // Past a leaf, and with every gate open where loads and the pointwise product are cut too (from
    // 2^18): a full operand against a few far-apart limbs.
    assert!(pool_grain(1 << 18, &SPLIT) != usize::MAX, "2^18 points no longer cut a load");
    let mut rng = StdRng::seed_from_u64(0x651);
    // With every gate open and a load long enough to cut, the first pass loads tile by tile: every
    // kind of first pass (top pass of even and odd layer counts, radix 3, 5, 7 and two radix-3
    // stages in turn), with operands
    // that fill the transform or end in either half.
    let filled = [1usize << 18, 1 << 19, 3 << 17, 5 << 16, 7 << 16, 9 << 15];
    for n in filled {
        assert!(fills64(n, &SPLIT) && !fills64(n, &SERIAL) && !fills64(n / 8, &SPLIT), "{n} points no longer fill as they go");
    }
    // And the whole transform's two radix-3 stages in one trip, as it loads (`trip9`).
    const TRIP9: Tuning = SPLIT.with_trip9(9);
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
        // The buffers come with what was in them, which a load must leave nothing of.
        let (mut res, mut second): (Vec<u64>, Vec<u64>) = ((0..n).map(|_| rng.gen()).collect(), (0..n).map(|_| rng.gen()).collect());
        ntt_convolution64::<Q2>(&a, &b, &mut res, &dyn_ntt_table64::<Q2>(n), &mut second, gates);
        assert!(read64::<Q2>(&res) == cyclic(&a, &b, n, Q2::P), "dense product at {n} points, {gates:?}");
    }
}

// The CRT's limbs against their number: a coefficient by Garner digits at their ends or anywhere,
// its residues as each size's convolution leaves them, and anywhere in a word.
#[test]
fn test_crt64_returns_the_coefficient() {
    let mut rng = StdRng::seed_from_u64(0x64d);
    let p = NTT_PRIMES64;
    for round in 0..20_000 {
        let n = [1usize, 15, 9 << 7, 1 << 20, 5 << 18, 3 << 12, 7 << 10, 21 << 9, 25 << 10, 27 << 9, 45 << 7, 135 << 8][round % 12];
        let crt = CRT64.scaled(n);
        let x: Vec<u64> = p.iter().map(|&p| word(&mut rng, p)).collect();
        let want = (0..3).rev().fold([0u64; 3], |c, j| mul_add_192(c, p[j], x[j]));
        let r: Vec<u64> = (0..3)
            .map(|j| {
                let rem = want.iter().rev().fold(0u128, |r, &l| ((r << 64) | l as u128) % p[j] as u128) as u64;
                let r_inv = mod_pow64(((1u128 << 64) % p[j] as u128) as u64, p[j] - 2, p[j]);
                let carried = mod_mul64(mod_mul64(rem, n as u64 % p[j], p[j]), r_inv, p[j]);
                // Any word that is that residue.
                carried + p[j] * rng.gen_range(0..(u64::MAX - carried) / p[j] + 1)
            })
            .collect();
        assert_eq!(crt.limbs([r[0], r[1], r[2]]), want, "digits {x:?} at {n} points");
    }
    // The bulk form (digits a vector at a time) against one coefficient at a time, any words as
    // residues, at lengths leaving a partial vector.
    let crt = CRT64.scaled(3 << 12);
    for len in [0usize, 1, 7, 8, 37, 64, 259] {
        let res: Vec<Vec<u64>> = (0..3).map(|_| (0..len).map(|_| word(&mut rng, u64::MAX)).collect()).collect();
        let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        crt.crt([&res[0], &res[1], &res[2]], &mut lo, &mut mid, &mut hi, &SERIAL);
        for t in 0..len {
            assert_eq!([lo[t], mid[t], hi[t]], crt.limbs([res[0][t], res[1][t], res[2][t]]), "coefficient {t} of {len}");
        }
    }
}

// One prime's convolution of a whole product, on the 60-bit tier.
fn residues64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, n: usize, gates: &Tuning) -> Vec<u64> {
    let tw = dyn_ntt_table64::<Q>(n);
    let mut res = vec![0u64; n];
    match b {
        Some(b) => ntt_convolution64::<Q>(a, b, &mut res, &tw, &mut vec![0u64; n], gates),
        None => ntt_sqr_convolution64::<Q>(a, &mut res, &tw, gates),
    }
    res
}

// a b (a squared with no b) as limbs by the 60-bit tier's whole path: the size, a convolution
// a prime, the CRT, and the coefficients' limbs summed a limb apart.
fn ntt_product64(a: &[u64], b: Option<&[u64]>, gates: &Tuning) -> Vec<u64> {
    let other = b.unwrap_or(a);
    let len = a.len() + other.len() - 1;
    let n = ntt_size64(len, a.len().min(other.len())).unwrap();
    let res = [residues64::<Q1>(a, b, n, gates), residues64::<Q2>(a, b, n, gates), residues64::<Q3>(a, b, n, gates)];
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT64.scaled(n).crt([&res[0], &res[1], &res[2]], &mut lo, &mut mid, &mut hi, &SERIAL);
    carried(&lo, &mid, &hi)
}

// 60-bit products and squares against schoolbook and the tier below in the tier's test shapes; then
// against the tier below alone at larger sizes, one per odd part, all-ones among them.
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
    // 2^12, 3 2^11, 5 2^10, 9 2^9, 15 2^8 points, past a leaf at 2^14, an odd layer count at 2^13
    // (top three in one trip), then 7 2^9 and 7 2^11, 135 2^5, 21 2^8, 45 2^7, 25 2^8 and 27 2^8,
    // on one thread and every gate open.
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
        // A size, at or above n, and the least there is.
        assert!(size >= n && all_sizes64().contains(&size), "{n} coefficients get {size} points");
        assert!(all_sizes64().into_iter().all(|other| other < n || other >= size));
    }
    assert_eq!(ntt_size64(1, 1), Ok(1));
    // No size that long, and (where a length can say so) more terms than the primes hold.
    assert_eq!(ntt_size64(usize::MAX, 1), Err(NttTooLarge { coefficients: usize::MAX, terms: 1 }));
    #[cfg(target_pointer_width = "64")]
    assert!(ntt_size64(64, NTT_MAX_TERMS64 as usize).is_ok() && ntt_size64(64, NTT_MAX_TERMS64 as usize + 1).is_err());
}

// `ntt_product` against schoolbook on the tier it picks and, by a given plan, on the 60-bit tier at
// the same shapes. Squares too, primes in turn and side by side.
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
    // Long enough that the CRT is cut into stretches, on both tiers, against the per-prime
    // path of each, whose CRT is whole.
    let (a, b): (Vec<u64>, Vec<u64>) = ((0..9000).map(|_| rng.gen()).collect(), (0..8000).map(|_| rng.gen()).collect());
    let len = a.len() + b.len() - 1;
    assert!(SPLIT.cut_crt.grain(len, true) != usize::MAX, "{len} coefficients no longer cut a CRT");
    let want = ntt_product32(&a, Some(&b), &SERIAL);
    assert!(want == ntt_product64(&a, Some(&b), &SERIAL));
    let wide = Plan::Wide(ntt_size64(len, b.len()).unwrap());
    for on in [None, Some(&wide)] {
        assert!(product_limbs(&a, Some(&b), on, &SPLIT) == want, "a product of {len} coefficients on the pool, 60-bit tier {}", on.is_some());
    }

    // The choice: the pool to the end of its reach (9 2^21 coefficients), the 60-bit tier past
    // it at its least size, and the error where a product is too large for that too.
    let reach = 9usize << 20;
    assert!(matches!(plan(reach, reach + 1, &SERIAL), Ok(Plan::Pool(..))));
    assert!(matches!(plan(reach + 1, reach + 1, &SERIAL), Ok(Plan::Wide(n)) if n == 5 << 22));
    // The 60-bit tier's primes in turn share one second buffer: off the pool, and on it from
    // `turn64`.
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &SERIAL), Ok(4 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL), Ok(6 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL.with_turn64(5 << 22)), Ok(4 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(reach + 1, reach + 1, &ON_POOL.with_turn64((5 << 22) + 1)), Ok(6 * (5 << 22)));
    assert_eq!(ntt_product_scratch_len(3, 4, &SERIAL), Ok(ntt_sizes32(6, 3).unwrap().sizes().iter().sum()));
    #[cfg(target_pointer_width = "64")]
    assert_eq!(ntt_product_scratch_len(1 << 60, 1 << 60, &SERIAL), Err(NttTooLarge { coefficients: (1 << 61) - 1, terms: 1 << 60 }));
}

// Every product's scratch holds a 60-bit product out of core on the device (three primes' rows and
// y's, 4n words of its size), whichever tier the CPU's plan is: on the pool's, five primes or six
// at sizes of at least the product's length each, against four of the least 60-bit size at or
// above it, never more than 9/8 of the length. So `gpu::product64` can always take that way and
// asks the caller for nothing more. The lengths are every one to 4,096 and each 60-bit size and
// the length past it, where that size is furthest above the length, to past the pool's reach.
#[test]
fn test_every_products_scratch_holds_the_device_out_of_core() {
    let lengths = (1..=4096).chain(all_sizes64().into_iter().filter(|&s| s <= 1 << 24).flat_map(|s| [s, s + 1]));
    for len in lengths {
        let (la, lb) = (len.div_ceil(2), len / 2 + 1);
        let n = ntt_size64(len, lb).unwrap();
        for t in [SERIAL, ON_POOL, SERIAL.with_wide(0)] {
            let have = ntt_product_scratch_len(la, lb, &t).unwrap();
            assert!(have >= 4 * n, "a product of {len} coefficients asks {have} words, out of core on the device takes {}", 4 * n);
        }
    }
}


// A product's limbs by the crate's own call, on whichever tier the tuning sends it to or on
// a plan, in scratch as long as either says and no longer. Scratch and outputs come filled.
fn product_limbs(a: &[u64], b: Option<&[u64]>, on: Option<&Plan>, t: &Tuning) -> Vec<u64> {
    let lb = b.unwrap_or(a).len();
    let len = a.len() + lb - 1;
    let need = on.map_or_else(|| ntt_product_scratch_len(a.len(), lb, t).unwrap(), |plan| plan.scratch_len(t));
    let mut scratch = vec![0x5ca7_c4ed_5ca7_c4edu64; need];
    let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
    match on {
        Some(plan) => product_on(plan, a, b, [&mut lo, &mut mid, &mut hi], &mut scratch, t),
        None => ntt_product(a, b, &mut lo, &mut mid, &mut hi, &mut scratch, t).unwrap(),
    }
    carried(&lo, &mid, &hi)
}

// Everything a caller can ask, at sizes reaching each path, as residues and limbs: what no tuning
// may change (lazy words may).
fn works(t: &Tuning, seed: u64) -> Vec<Vec<u64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::new();
    // The pool's tier on one of its primes: a caller's transforms each way, a spectrum in the
    // frequencies' order and back, a convolution and a square.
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
    // The 60-bit tier the same.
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
    // Whole products and a square, on whichever tier the tuning sends them to.
    for (la, lb) in [(1usize, 1usize), (40, 9), (513, 512), (700, 300)] {
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
        for other in [Some(&b[..]), None] {
            out.push(product_limbs(&a, other, None, t));
        }
    }
    out
}

// A field's names as `with_named` takes them: its own, or a cut's two parts.
fn field_parts(name: &str) -> Vec<String> {
    if SERIAL.named(name).is_some() { vec![name.to_string()] } else { vec![format!("{name}.least"), format!("{name}.count")] }
}

// Every value a setter leaves gives the same results: each field at its range's ends and outside
// it, off and on the pool, and random tunings. A low `wide` sends products to the 60-bit tier, a
// low `trip` runs passes two a trip, a low cut fills the first pass.
#[test]
fn test_any_tuning_gives_the_same_results() {
    const M: usize = usize::MAX;
    let ends: &[(&str, &[usize])] = &[
        ("pool_from", &[0, 100, 5000, M]),
        ("pool_from64", &[0, 100, 5000, M]),
        ("split_from", &[0, 100, 1000, M]),
        ("wide", &[0, 1, 600, 1500]),
        ("trip", &[0, 16, 256, 4096]),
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
        ("tile_ahead", &[0, 64, M]),
        ("tile_ask_from", &[0, M]),
        ("line", &[0, 8, 4096, M]),
        ("leaf64", &[0, 4, 16, 64, 1 << 20, M]),
        ("tile64", &[0, 1, 3, 1 << 20]),
        ("top8_min", &[0, 8, 1 << 13, M]),
        ("lanes64", &[0, 1, 2, 4, 8]),
        // Built with `wgpu`, products go to the device where there is one.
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
    // Values that matter only together: asking ahead from the first point, the fill and the trip
    // with the cuts that reach them, the 60-bit tier with capped lanes.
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
    // And from one of the pool's threads, where a call over its floor runs in place.
    rayon::scope(|_| {
        check(ON_POOL);
        for from in [300, 5000, M] {
            check(ON_POOL.with_split_from(from));
        }
        check(ON_POOL.with_pool_from(6000).with_pool_from64(6000));
    });
    // A debug build takes each end on one of the two; a release build on both.
    let mut round = 0;
    for ((name, values), paired) in ends.iter().map(|end| (end, false)).chain(pairs.iter().map(|pair| (pair, true))) {
        for &value in *values {
            for (which, base) in [SERIAL, ON_POOL].into_iter().enumerate() {
                round += 1;
                if cfg!(debug_assertions) && round % 2 != which {
                    continue;
                }
                let mut t = base.with_named(name, value).unwrap();
                // A device's field on its own path: products sent to the device, and the 60-bit
                // tier's to that tier.
                if name.starts_with("device_") && *name != "device_from" {
                    t = t.with_device_from(0);
                }
                if name.ends_with("64") {
                    t = t.with_device_wide(0);
                }
                // Where the 60-bit tier's primes run, and whose leaves make their roots, is its
                // products' alone.
                if ["turn64", "leaf_roots64"].contains(name) {
                    t = t.with_wide(0);
                }
                if paired {
                    t = t.with_prefetch_ahead(1 << 20).with_tile_ahead(64).with_cut_light(Cut { least: 16, count: 1 }).with_cut_core(Cut { least: 16, count: 1 });
                    t = t.with_cut_stage(Cut { least: 16, count: 1 }).with_cut_last(Cut { least: 16, count: 1 }).with_trip(16).with_lanes64(4);
                }
                check(t);
            }
        }
    }
    // NTT_FUZZ asks for more of the random ones than a run of the suite takes, from a seed
    // of its own (NTT_SEED).
    let mut rng = StdRng::seed_from_u64(super::profile::env_or("NTT_SEED", 0x7a12));
    for _ in 0..super::profile::env_or("NTT_FUZZ", if cfg!(debug_assertions) { 16 } else { 96 }) {
        let mut t = if rng.gen() { SERIAL } else { ON_POOL };
        for name in Tuning::NAMES {
            for name in field_parts(name) {
                let value = match rng.gen_range(0..6) {
                    0 => 0,
                    1 => M,
                    2 => rng.gen_range(0..64),
                    3 => 1usize << rng.gen_range(0..24),
                    _ => continue,
                };
                t = t.with_named(&name, value).unwrap();
            }
        }
        // From a thread outside the pool, or from one of the pool's.
        if rng.gen() {
            check(t);
        } else {
            rayon::scope(|_| check(t));
        }
    }
}

// A call runs where its work puts it: under `pool_from` in place, unsplit; over it, taken to the
// pool from outside or kept in place on it, handed the tuning split from `split_from`.
#[test]
fn test_a_call_is_placed_by_its_work() {
    let t = SERIAL.with_pool_from(100).with_split_from(7);
    let pooled = t.pooled();
    assert!(!t.on_pool && !t.splits(usize::MAX - 1) && pooled.on_pool && pooled.splits(7) && !pooled.splits(6));
    assert!(pooled.pooled() == pooled && pooled != t && [pooled.pool_from(), pooled.split_from()] == [100, 7]);
    // A caller's tuning splits nothing until a call is on the pool, and on it nothing splits under
    // a `split_from` of never, though whole transforms still run side by side.
    let whole = SERIAL.with_pool_from(0).pooled();
    assert!(!ON_POOL.on_pool && !ON_POOL.splits(usize::MAX - 1) && SPLIT.on_pool && SPLIT.splits(0) && whole.on_pool && !whole.splits(usize::MAX - 1));
    let here = std::thread::current().id();
    let stayed = |got: &Tuning| *got == t && std::thread::current().id() == here;
    assert!(placed(t.pool_from, 99, &t, stayed));
    // With one thread a pool has nothing to take a call for, and rayon may have made this
    // thread its only worker (WebAssembly).
    if rayon::current_num_threads() > 1 {
        assert!(placed(t.pool_from, 100, &t, |got| *got == pooled && rayon::current_thread_index().is_some()));
        rayon::scope(|_| {
            let here = std::thread::current().id();
            assert!(placed(t.pool_from, 99, &t, |got| *got == t));
            assert!(placed(t.pool_from, 100, &t, |got| *got == pooled && std::thread::current().id() == here));
        });
    }
    // A convolution through each: the same points.
    let mut rng = StdRng::seed_from_u64(0x91ace);
    let (a, b): (Vec<u64>, Vec<u64>) = ((0..1 << 9).map(|_| rng.gen()).collect(), (0..1 << 9).map(|_| rng.gen()).collect());
    let tw = dyn_ntt_table32::<P1>(1 << 10);
    let run = |t: &Tuning| {
        let (mut res, mut second) = (vec![0u32; 1 << 10], vec![0u32; 1 << 10]);
        ntt_convolution32::<P1>(&a, &b, &mut res, &tw, &mut second, t);
        read32::<P1>(&res)
    };
    let want = run(&SERIAL);
    // 3,072 points of work: under the floor, over it, and over it from a pool's thread.
    let (under, over) = (ON_POOL.with_pool_from(3073), ON_POOL.with_pool_from(3072));
    assert!(run(&under) == want && run(&over) == want && run(&SPLIT) == want && rayon::scope(|_| run(&over)) == want);

    // The 60-bit tier's calls go by a floor of their own, and the pool's tier's by theirs.
    let t = SERIAL.with_pool_from(100).with_pool_from64(50).with_split_from(7);
    let pooled = t.pooled();
    assert!(placed(t.pool_from64, 49, &t, |got| *got == t) && placed(t.pool_from, 99, &t, |got| *got == t));
    if rayon::current_num_threads() > 1 {
        assert!(placed(t.pool_from64, 50, &t, |got| *got == pooled && rayon::current_thread_index().is_some()));
        assert!(placed(t.pool_from, 50, &t, |got| *got == t && rayon::current_thread_index().is_none()));
    }
    let tw = dyn_ntt_table64::<Q1>(1 << 10);
    let run = |t: &Tuning| {
        let (mut res, mut second) = (vec![0u64; 1 << 10], vec![0u64; 1 << 10]);
        ntt_convolution64::<Q1>(&a, &b, &mut res, &tw, &mut second, t);
        read64::<Q1>(&res)
    };
    let want = run(&SERIAL);
    let (under, over) = (ON_POOL.with_pool_from64(3073), ON_POOL.with_pool_from64(3072));
    assert!(run(&under) == want && run(&over) == want && rayon::scope(|_| run(&over)) == want);
    // With the pool's tier never on the pool and this one always, and the other way about.
    assert!(run(&ON_POOL.with_pool_from(usize::MAX)) == want && run(&ON_POOL.with_pool_from64(usize::MAX)) == want);
}

// A preset is the row of the greatest thread count at or under the pool's; a field has a
// name, a range its setter keeps, and a place in what a tuning prints.
#[test]
fn test_presets_names_and_ranges() {
    let rows = super::preset::PRESETS;
    for threads in [0usize, 1, 2, 3, 4, 7, 8, 64, usize::MAX] {
        let want = rows.iter().rev().find(|(least, _)| *least <= threads.max(1)).unwrap().1;
        assert!(Tuning::preset(threads) == want, "the preset for {threads} threads");
    }
    let one = Tuning::preset(1);
    // One thread's never uses the pool, and no row is a tuning as the code under a call has it.
    assert!(one.pool_from() == usize::MAX && one.pool_from64() == usize::MAX && rows.iter().all(|(_, row)| !row.on_pool));

    for name in Tuning::NAMES {
        for part in field_parts(name) {
            let had = one.named(&part).unwrap_or_else(|| panic!("{part} names no field"));
            // A value the field holds is kept, and the others are left as they were.
            let set = one.with_named(&part, had).unwrap();
            assert!(set == one, "{part} set to what it held");
            let moved = one.with_named(&part, 1 << 10).unwrap();
            assert!(Tuning::NAMES.iter().all(|other| part.starts_with(other) || moved.named(other) == one.named(other)), "{part} moved another field");
        }
    }
    assert!(one.with_named("leaf", 1).is_none() && one.with_named("pool_from.least", 1).is_none() && one.named("cut_core").is_none());

    // What a setter makes of a number outside its field's range.
    assert_eq!([one.with_leaf64(0).leaf64(), one.with_leaf64(5000).leaf64(), one.with_leaf64(usize::MAX).leaf64()], [4, 4096, 1 << (usize::BITS - 2)]);
    assert_eq!([one.with_crt_block(0).crt_block(), one.with_crt_block(300).crt_block(), one.with_crt_block(usize::MAX).crt_block()], [64, 256, 1024]);
    assert_eq!([one.with_leaf_log(0).leaf_log(), one.with_leaf_log(99).leaf_log()], [6, 30]);
    assert_eq!([one.with_trip(0).trip(), one.with_top8_min(0).top8_min(), one.with_lanes64(0).lanes64()], [16, 8, 1]);
    assert_eq!([one.with_line(0).line(), one.with_tile_ahead(1000).tile_ahead(), one.with_prefetch_ahead(usize::MAX).prefetch_ahead(), one.with_tile64(0).tile64()], [8, 64, 1 << 20, 1]);
    assert_eq!(one.with_cut_core(Cut { least: 0, count: 0 }).cut_core(), Cut { least: 1, count: 1 });

    // A tuning prints as the calls that make it.
    assert_eq!(format!("{one:?}"), "Tuning::preset(1)");
    let made = one.with_pool_from(7).with_cut_core(Cut { least: 99, count: 2 }).with_leaf64(64);
    assert_eq!(format!("{made:?}"), "Tuning::preset(1).with_pool_from(7).with_cut_core(Cut { least: 99, count: 2 }).with_leaf64(64)");
}

// The tier boundary is the tuning's `wide`: the plan either side of it, its scratch, and the
// products against schoolbook on one thread and with every gate open.
#[test]
fn test_the_tier_boundary_is_the_tunings() {
    let (la, lb) = (300usize, 200usize);
    let (len, size) = (la + lb - 1, ntt_size64(la + lb - 1, lb).unwrap());
    assert!(matches!(plan(la, lb, &SERIAL), Ok(Plan::Pool(..))));
    assert!(matches!(plan(la, lb, &SERIAL.with_wide(len + 1)), Ok(Plan::Pool(..))));
    assert!(matches!(plan(la, lb, &SERIAL.with_wide(len)), Ok(Plan::Wide(n)) if n == size));
    assert_eq!(ntt_product_scratch_len(la, lb, &SERIAL.with_wide(0)), Ok(4 * size));
    assert_eq!(ntt_product_scratch_len(la, lb, &ON_POOL.with_wide(0)), Ok(6 * size));
    assert_eq!(ntt_product_scratch_len(la, lb, &SERIAL), Ok(ntt_sizes32(len, lb).unwrap().sizes().iter().sum()));

    let mut rng = StdRng::seed_from_u64(0x71e2);
    for (la, lb) in [(1usize, 1usize), (13, 12), (150, 91), (513, 512)] {
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..la).map(|_| rng.gen()).collect(), (0..lb).map(|_| rng.gen()).collect());
        for other in [Some(&b[..]), None] {
            let want = schoolbook(&a, other.unwrap_or(&a));
            let len = la + other.map_or(la, |b| b.len()) - 1;
            for wide in [0, len, len + 1, usize::MAX] {
                for base in [SERIAL, SPLIT] {
                    let t = base.with_wide(wide);
                    assert!(product_limbs(&a, other, None, &t) == want, "{la} by {} limbs with the boundary at {wide}", len + 1 - la);
                }
            }
        }
    }
}

// The 30-bit tier on a GPU (`gpu.rs`): its arithmetic against the field's, word for word on every
// target; its transforms and convolutions against the CPU's, word for word where the CPU's policy is
// Shoup's (`Red` is `Lazy`: x86-64) and by residue within each output's range where it is the
// rounded multiply's (AArch64); its products against schoolbook and the CPU's limbs; and the way
// back to the CPU where it declines. A test that finds no device says so.
#[cfg(feature = "wgpu")]
mod device {
    use super::*;
    use crate::gpu;

    // Every product on the device: four layers of the core in registers, workgroups of 256 (tiles
    // of 4,096 points), strided tiles of at least 32 columns, 64-bit products where the device has
    // them.
    pub(super) const DEVICE: Tuning = SERIAL.with_device_from(0).with_device_layers(4).with_device_group(256).with_device_columns(32).with_device_int64(1);

    // Whether there is a device: a test with none says so and stops.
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

    // The device's words against the CPU's, as the section's head says.
    fn agree(got: &[u32], want: &[u32], p: u32, bound: u32, what: &str) {
        assert!(got.len() == want.len());
        if <Red as Reduce>::ROUNDED {
            assert!(got.iter().all(|&g| g < bound), "{what}: a word at or past {bound}");
            assert!(got.iter().zip(want).all(|(&g, &w)| g % p == w % p), "{what}: the residues differ");
        } else {
            assert!(got == want, "{what}: the words differ");
        }
    }

    // A word under `bound` (2^32 for any): at one of the ends the lazy forms name, or anywhere.
    fn word32(rng: &mut StdRng, p: u32, bound: u64) -> u32 {
        let p = p as u64;
        let ends = [0, bound - 1, p - 1, p, 2 * p - 1, 2 * p, 4 * p - 1];
        match rng.gen_range(0..10) {
            k @ 0..=6 if ends[k] < bound => ends[k] as u32,
            _ => rng.gen_range(0..bound) as u32,
        }
    }

    // Each function of the device's arithmetic (`probe` in `gpu.wgsl`) against the field's, word for
    // word, from operands at the ends of the ranges it takes and at random.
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
            // The unit layer's butterflies (sums alone, the same under either policy).
            (8, narrow, Box::new(|a, b, _, _| {
                let (x, y) = crate::transform::dif2_unit::<u32>(a, b, &m);
                [x, y]
            })),
            (9, wide, Box::new(|a, b, _, _| {
                let (x, y) = crate::transform::dit2_unit::<u32>(a, b, &m);
                [x, y]
            })),
        ];
        // Under both forms of `mul32`: 16-bit halves, and 64-bit products where the device has them.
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

    // Both transforms against the CPU's `transform32` at every size of P to `max` points and at those
    // of `more` P has, from words at the top of each range and at random, under each of `tunings`.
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
        // The sizes reach both kinds of tile pass, and passes of one to three exchanges.
        let shapes = |n: usize, t: &Tuning| gpu::core_passes(n, t).unwrap().0;
        let reached = |sizes: &[usize], t: &Tuning, strided: bool| sizes.iter().any(|&n| shapes(n, t).iter().any(|pass| pass.2 == Some(strided)));
        assert!(reached(more, &DEVICE, true) && reached(more, &DEVICE, false), "the sizes reach no tile pass of a kind");
        assert!(more.iter().any(|&n| shapes(n, &DEVICE).iter().any(|pass| pass.2.is_some() && pass.0 > 8)), "no tile pass of three exchanges");
        if !gpu::core_passes(1, &DEVICE).unwrap().1 {
            println!("the device has no 64-bit integers: their products NOT checked");
        }
        each_prime32!(transforms_agree, (usize, &'static [usize], &'static [Tuning], u64), (2000, more, &[DEVICE], 0x9d));
        // Every count of layers in registers, at sizes leaving every remainder of them, tiles of every
        // count of columns and of fewer threads, and the products of 16-bit halves.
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

    // Both convolutions mod P against the cyclic sum and the CPU's words, at every size P has to 2,000
    // points, and a dense one (every point of the result in play) at those of `more` P has.
    fn convolutions_agree<P: NTTPrime32>((more, seed): (&'static [usize], u64)) {
        let mut rng = StdRng::seed_from_u64(seed ^ P::P as u64);
        let p = P::P;
        // The CPU's without its fused load, which leaves other lazy words.
        let cpu = SERIAL.with_load_top_from(usize::MAX);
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
            // A square at the same size, of limbs scattered so the cyclic sum stays linear.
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
        // A core whose last pass is a contiguous tile pass takes it, the pointwise product and the
        // first backward pass in one kernel, and a power of two whose first pass strides loads the
        // limbs in it (`Job::convolution`, `Job::forward`): the sizes reach both.
        let passes = |n: usize| gpu::core_passes(n, &DEVICE).unwrap().0;
        let fused = |n: usize| passes(n).last().is_some_and(|pass| pass.1 == 0 && pass.2 == Some(false));
        assert!(more.iter().any(|&n| fused(n)), "the sizes reach no fused pass");
        assert!(more.iter().any(|&n| n.is_power_of_two() && passes(n)[0].2 == Some(true)), "the sizes reach no strided pass that loads");
        each_prime32!(convolutions_agree, (&'static [usize], u64), (more, 0x9f));
    }

    // a b (a squared with no b) on the device, its limbs summed a limb apart.
    pub(super) fn device_limbs(a: &[u64], b: Option<&[u64]>, t: &Tuning) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let len = a.len() + lb - 1;
        let sizes = ntt_sizes32(len, a.len().min(lb)).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
        ok(gpu::product(&sizes, a, b, [&mut lo, &mut mid, &mut hi], t), "a product");
        carried(&lo, &mid, &hi)
    }

    // Products and squares on the device against schoolbook, as the CPU's are held (and through
    // `ntt_product`, which sends them there), then larger ones against the CPU's limbs.
    #[test]
    fn test_device_products_match_schoolbook() {
        if !here("the device's products") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x9c0e);
        for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
            let limb = |rng: &mut StdRng| match rng.gen_range(0..6) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.gen(),
            };
            let ones = round % 4 == 3;
            let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            // Every count of layers a pass and a workgroup of each kind.
            let t = DEVICE.with_device_layers(1 + round as u32 % 4).with_device_group([256, 64, 1][round % 3]);
            assert!(device_limbs(&a, Some(&b), &t) == schoolbook(&a, &b), "{la} by {lb} limbs, {t:?}");
            assert!(device_limbs(&a, None, &t) == schoolbook(&a, &a), "{la} limbs squared, {t:?}");
            assert!(product_limbs(&a, Some(&b), None, &t) == schoolbook(&a, &b), "{la} by {lb} limbs through ntt_product");
        }
        let lens: &[usize] = if cfg!(debug_assertions) { &[1 << 11, 3000] } else { &[1 << 14, 3 << 14, 5 << 14, 100_000, 1 << 18] };
        for &l in lens {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 7).map(|_| rng.gen()).collect());
            assert!(device_limbs(&a, Some(&b), &DEVICE) == product_limbs(&a, Some(&b), None, &SERIAL), "{l} by {} limbs", b.len());
            assert!(device_limbs(&a, None, &DEVICE) == product_limbs(&a, None, None, &SERIAL), "{l} limbs squared");
        }
    }

    // A product the device declines runs on the CPU, into the same outputs: with no device as well.
    #[test]
    fn test_a_declined_product_runs_on_the_cpu() {
        let mut rng = StdRng::seed_from_u64(0xdec1);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..300).map(|_| rng.gen()).collect(), (0..200).map(|_| rng.gen()).collect());
        gpu::DECLINE.set(true);
        let got = [product_limbs(&a, Some(&b), None, &DEVICE), product_limbs(&a, None, None, &DEVICE)];
        gpu::DECLINE.set(false);
        assert!(got == [schoolbook(&a, &b), schoolbook(&a, &a)], "a declined product");
    }

    // The 60-bit tier's words on the device (`gpu64.wgsl`) against the CPU's, word for word, in
    // both forms of a word: each function of its arithmetic, then each butterfly with each of its
    // flags, on 4,096 cases a prime at the ends of the ranges they take.
    fn arithmetic64_holds<Q: NTTPrime64>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed ^ Q::P);
        let p = Q::P;
        const CASES: usize = 4096;
        // Any word, often one at or next to a power of two.
        fn any(rng: &mut StdRng) -> u64 {
            match rng.gen_range(0..8) {
                0 => 0,
                1 => u64::MAX,
                2 => 1u64 << rng.gen_range(0..64),
                3 => (1u64 << rng.gen_range(0..64)) - 1,
                _ => rng.gen(),
            }
        }
        // A root with its second word, or one at an end.
        let root = |rng: &mut StdRng| {
            let w = word(rng, p);
            [w, shoup64(w, p)]
        };
        // Each operation: what bounds its eight points as p's (0 for any word), and the CPU's words.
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
        // The butterflies (`probe_butterfly64`), with the ranges `transform.rs` asserts of their
        // points.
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
            // `under` by each multiple the kernels bring a word under, from under twice it.
            for k in [1u64, 2, 4, 8, 16] {
                let mut cases = Vec::with_capacity(16 * CASES);
                let mut wants = Vec::with_capacity(8 * CASES);
                for _ in 0..CASES {
                    // Twice 16p passes a word: a limb is any word, which 16p takes.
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

    // Every product on the device's 60-bit tier, from any length: two layers of the core a thread,
    // workgroups of 256 (tiles of 1,024 points), strided tiles of at least 16 columns, trips to 27
    // points, the device's 64-bit integers where it has them.
    pub(super) const DEVICE64: Tuning = SERIAL
        .with_device_from(0)
        .with_device_wide(0)
        .with_device_layers64(2)
        .with_device_group64(256)
        .with_device_columns64(16)
        .with_device_native64(1)
        .with_device_trip64(27)
        .with_device_batch64(1 << 10);

    // The device's 60-bit transforms against the CPU's, word for word: forward from 16p, from 8p and
    // from a loaded operand's range, and backward, at `sizes` under each of `tunings`.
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

    // The tables the device makes for itself (`gpu::table64`) against the CPU's, word for word: a
    // whole transform's at each odd part, and split into rows, the columns' and every row's, split
    // inside the stages, at their end and inside the core.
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

    // Which kinds of pass (`gpu::passes64`) the 60-bit tests' sizes and tunings reach: a pass in
    // registers, a strided tile pass, a contiguous one, a tile phase holding more than the
    // tuning's registers (the top three layers at two), and trips of each radix, of one stage and
    // of several. The device's 64-bit integers or not, as it says.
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
        // The shapes: each count of registers, one column and 256, workgroups too small for a tile
        // (one thread) and of two threads, pairs of 32-bit words, a trip a stage and every stage in
        // one, the top three layers from 8 points and never.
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
            DEVICE64.with_top8_min(8),
            DEVICE64.with_top8_min(usize::MAX),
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

    // The device's 60-bit convolutions and squares against the CPU's, word for word, at `sizes`
    // under each of `tunings`: operands that fill the size, that end in each half of it, of one limb,
    // and of any lengths. The CPU's are held to the cyclic sum by their own tests.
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
        // What the sizes reach: the fused product, the pointwise product alone, and the limbs loaded
        // by a trip, by a strided tile pass, by a pass in registers and by a pass of their own.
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

    // A product on the device's 60-bit tier, at the size the CPU's takes.
    pub(super) fn device64_limbs(a: &[u64], b: Option<&[u64]>, t: &Tuning) -> Vec<u64> {
        device64_limbs_in(a, b, t, 6)
    }

    // The same with `words` n words of scratch (out of core 6 hold every prime's x and y at once, 4
    // a prime's at a time).
    pub(super) fn device64_limbs_in(a: &[u64], b: Option<&[u64]>, t: &Tuning, words: usize) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let len = a.len() + lb - 1;
        let n = ntt_size64(len, a.len().min(lb)).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![7u64; len], vec![7u64; len], vec![7u64; len]);
        // As much scratch as the CPU's 60-bit tier asks (6n), which out of core holds the rows.
        let mut scratch = vec![0x5ca7_c4ed_5ca7_c4edu64; words * n];
        ok(gpu::product64(n, a, b, [&mut lo, &mut mid, &mut hi], &mut scratch, t), "a 60-bit product");
        carried(&lo, &mid, &hi)
    }

    // The CPU's 60-bit tier's product, at the size it takes.
    fn wide_limbs(a: &[u64], b: Option<&[u64]>) -> Vec<u64> {
        let lb = b.unwrap_or(a).len();
        let n = ntt_size64(a.len() + lb - 1, a.len().min(lb)).unwrap();
        product_limbs(a, b, Some(&Plan::Wide(n)), &SERIAL)
    }

    // The device's 60-bit products and squares against schoolbook, under shapes of each kind and
    // through `ntt_product` (which `DEVICE64` sends to it), with the all-ones operands at the edge of
    // each shape; then larger ones against the CPU's 60-bit limbs and the device's 30-bit tier's.
    #[test]
    fn test_device64_products_match() {
        if !here("test_device64_products_match") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x9c64);
        for (round, &(la, lb)) in PRODUCT_SHAPES.iter().enumerate() {
            let limb = |rng: &mut StdRng| match rng.gen_range(0..6) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.gen(),
            };
            let ones = round % 4 == 3;
            let a: Vec<u64> = (0..la).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let b: Vec<u64> = (0..lb).map(|_| if ones { u64::MAX } else { limb(&mut rng) }).collect();
            let t = [DEVICE64, DEVICE64.with_device_layers64(3), DEVICE64.with_device_native64(0), DEVICE64.with_device_group64(1)][round % 4];
            assert!(device64_limbs(&a, Some(&b), &t) == schoolbook(&a, &b), "{la} by {lb} limbs, {t:?}");
            assert!(device64_limbs(&a, None, &t) == schoolbook(&a, &a), "{la} limbs squared, {t:?}");
            assert!(product_limbs(&a, Some(&b), None, &t) == schoolbook(&a, &b), "{la} by {lb} limbs through ntt_product");
        }
        let lens: &[usize] = if cfg!(debug_assertions) { &[1 << 11, 3000] } else { &[1 << 14, 3 << 14, 5 << 14, 100_000, 1 << 18] };
        for &l in lens {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 7).map(|_| rng.gen()).collect());
            let want = wide_limbs(&a, Some(&b));
            assert!(device64_limbs(&a, Some(&b), &DEVICE64) == want, "{l} by {} limbs", b.len());
            assert!(device64_limbs(&a, None, &DEVICE64) == wide_limbs(&a, None), "{l} limbs squared");
            // The device's two tiers, each as `ntt_product` sends a product there.
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_device_wide(usize::MAX)) == want, "the 30-bit tier on the device");
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_device_wide(0)) == want, "the 60-bit tier on the device");
            // Where the CPU's plan is the 60-bit tier's too, as past the pool's reach.
            assert!(product_limbs(&a, Some(&b), None, &DEVICE.with_wide(0).with_device_wide(0)) == want, "the 60-bit tier on both");
        }
    }

    #[test]
    fn test_a_declined_product64_runs_on_the_cpu() {
        let mut rng = StdRng::seed_from_u64(0xdec64);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..300).map(|_| rng.gen()).collect(), (0..200).map(|_| rng.gen()).collect());
        gpu::DECLINE.set(true);
        let got = [product_limbs(&a, Some(&b), None, &DEVICE64), product_limbs(&a, None, None, &DEVICE64)];
        gpu::DECLINE.set(false);
        assert!(got == [schoolbook(&a, &b), schoolbook(&a, &a)], "a declined product");
    }

    // Products on the device's 60-bit tier held as rows across buffers (a small `device_chunk64`)
    // and out of core (a small `device_memory64`), against the CPU's 60-bit limbs: sizes of each kind
    // of first step, split inside the stages and inside the core, from two rows to the 135 blocks of
    // 135 2^k, batches from one column to a row's, and squares.
    #[test]
    fn test_device64_rows_match() {
        if !here("test_device64_rows_match") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x6064);
        // Operands whose products are 2^12 (two layers on top), 2^13 (three), 3 2^10, 25 2^7, 7 2^9
        // and 135 2^5 points.
        for l in [2048usize, 4096, 1500, 1580, 1780, 2100] {
            let (a, b): (Vec<u64>, Vec<u64>) = ((0..l).map(|_| rng.gen()).collect(), (0..l - l / 9).map(|_| rng.gen()).collect());
            let n = ntt_size64(a.len() + b.len() - 1, b.len()).unwrap();
            let (want, square) = (wide_limbs(&a, Some(&b)), wide_limbs(&a, None));
            let mut shapes = Vec::new();
            for rows in [2, 16, 135, n / 16] {
                for batch in [1, 4, usize::MAX] {
                    shapes.push(DEVICE64.with_device_chunk64(n / rows).with_device_batch64(batch));
                }
            }
            for row in [n / 4, 256, 16] {
                shapes.push(DEVICE64.with_device_memory64(64 * row));
            }
            for t in &shapes {
                assert!(device64_limbs(&a, Some(&b), t) == want, "{l} by {} limbs at {n} points, {t:?}", b.len());
                assert!(device64_limbs(&a, None, t) == square, "{l} limbs squared at {n} points, {t:?}");
            }
            // Out of core with scratch for a prime's x and y at a time, the least it takes.
            for row in [n / 4, 16] {
                let t = DEVICE64.with_device_memory64(64 * row);
                assert!(device64_limbs_in(&a, Some(&b), &t, 4) == want, "{l} by {} limbs at {n} points in 4n words, {t:?}", b.len());
            }
        }
        // A lopsided product: its long operand's limbs reach row 0 of a batch.
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..3000).map(|_| rng.gen()).collect(), (0..40).map(|_| rng.gen()).collect());
        let want = wide_limbs(&a, Some(&b));
        for rows in [2, 16] {
            let t = DEVICE64.with_device_chunk64(4096 / rows);
            assert!(device64_limbs(&a, Some(&b), &t) == want, "3000 by 40 limbs, {t:?}");
            assert!(device64_limbs(&a, Some(&b), &t.with_device_memory64(64 * 4096 / rows)) == want, "3000 by 40 limbs out of core, {t:?}");
        }
        use gpu::reached64::*;
        let seen = gpu::REACHED64.get();
        assert!(seen & (THREE | ONE_OUT | ROW0 | FIRST | NONE) == THREE | ONE_OUT | ROW0 | FIRST | NONE, "the sizes reach {seen:#b} of a split product's ways");
    }

    // Out of core on halved pieces, at mixed sizes: a square at 7 2^9 points, a lopsided product at 3
    // 2^10 and one at 135 2^5, each held out of core on every piece halving reaches (the ways before
    // it, and the pieces before each, taken to run out of memory), in 6n words of scratch and 4n.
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
            gpu::OOM64.set(u32::MAX);
            let got = product_limbs(&a, b, None, &DEVICE64);
            let ways = u32::MAX - gpu::OOM64.get();
            gpu::OOM64.set(0);
            assert!(got == want, "{la} by {lb:?} limbs, every way out of memory, on the CPU");
            assert!(ways >= 3 + 4, "{la} by {lb:?} limbs: {ways} ways of holding it");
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

    // A product the device runs out of memory on, a way of holding it at a time, is held the next
    // way: whole with the tables kept, with one prime's at a time, as rows, out of core, and then out
    // of core on pieces of half the size again until halving makes none smaller. Past them all it is
    // declined, and `ntt_product` runs it on the CPU.
    #[test]
    fn test_device64_out_of_memory_steps_down() {
        if !here("test_device64_out_of_memory_steps_down") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x00e4);
        let (a, b): (Vec<u64>, Vec<u64>) = ((0..3000).map(|_| rng.gen()).collect(), (0..2000).map(|_| rng.gen()).collect());
        let want = wide_limbs(&a, Some(&b));
        // Every way taken to run out of memory, counted: at 5,120 points out of core is tried on
        // pieces of 5,120 points down to 80 (rows of 64, a batch of one column).
        gpu::OOM64.set(u32::MAX);
        let got = product_limbs(&a, Some(&b), None, &DEVICE64);
        let ways = u32::MAX - gpu::OOM64.get();
        gpu::OOM64.set(0);
        assert!(got == want, "a product every way ran out of memory on, on the CPU");
        assert!(ways == 3 + 7, "{ways} ways of holding the product, where three and seven out of core were");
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
}
