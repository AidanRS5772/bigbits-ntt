//! The field, the CRT and the size search on their own, and each prime's convolutions against
//! the cyclic sum they stand for. The transforms' structured-operand tests are their callers'.
use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn neg_inv_mod_2_64_runtime(p: u64) -> u64 {
    let mut x: u64 = 1;
    while x.wrapping_mul(p) != u64::MAX {
        let tmp = x.wrapping_mul(p).wrapping_add(2);
        x = x.wrapping_mul(tmp);
    }
    x
}

#[test]
fn test_montgomery_no_asm_helpers_mod_17() {
    let p = 17u64;
    let p_inv = neg_inv_mod_2_64_runtime(p);
    assert_eq!(p.wrapping_mul(p_inv), u64::MAX);

    for t in [0u128, 1, 16, 17, 18, 255, 256, u64::MAX as u128] {
        assert_eq!(reduce_no_asm(t, p, p_inv), (t % p as u128) as u64);
    }

    for a in 0..p {
        for b in 0..p {
            assert_eq!(
                mul_reduce_no_asm(a, b, p, p_inv),
                (a * b) % p,
                "mul_reduce_no_asm({a}, {b})"
            );
        }
    }

    assert_eq!(add_mod_no_asm(5, 7, p), 12);
    assert_eq!(add_mod_no_asm(10, 9, p), 2);
    assert_eq!(sub_mod_no_asm(12, 5, p), 7);
    assert_eq!(sub_mod_no_asm(5, 12, p), 10);
    assert_eq!(neg_mod_no_asm(0, p), 0);
    assert_eq!(neg_mod_no_asm(5, p), 12);
}

#[test]
fn test_ntt_const_arithmetic_helpers() {
    assert_eq!(exp_cnt(360), [3, 2, 1]);

    let p_inv = neg_inv_mod_2_64(17);
    assert_eq!(17u64.wrapping_mul(p_inv), u64::MAX);

    for &(a, b) in &[
        (0u64, 0u64),
        (1, u64::MAX),
        (0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321),
        (u64::MAX, u64::MAX),
    ] {
        let (hi, lo) = split_mul(a, b);
        let expected = (a as u128) * (b as u128);
        assert_eq!(lo, expected as u64, "split_mul lo");
        assert_eq!(hi, (expected >> 64) as u64, "split_mul hi");
    }

    for &(a, b, p) in &[
        (123_456_789, 987_654_321, P1::P),
        (P2::P - 2, P2::P - 3, P2::P),
    ] {
        let expected = ((a as u128) * (b as u128) % (p as u128)) as u64;
        assert_eq!(mod_mul(a, b, p), expected, "mod_mul({a}, {b}, {p})");
    }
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

    let mut acc = two;
    acc += three;
    assert_eq!(acc.from(), 5);
    acc -= two;
    assert_eq!(acc.from(), 3);

    let mut res = vec![0u64; 4];
    acc_convolution::<P1, _>(&[2, 3], &[4, 5], &mut res, |a, b| {
        Montgomery::fuse_mul_to(a, b)
    });
    let mont: &[Montgomery<P1>] = unsafe { std::mem::transmute(&res[..]) };
    let got: Vec<u64> = mont.iter().map(|&m| m.from()).collect();
    assert_eq!(&got[..3], &[8, 22, 15]);
}

// The CRT's three limbs against the number they stand for. A coefficient is chosen by its Garner
// digits, c = x1 + x2 P1 + x3 P1 P2, each at 0, 1, its prime's two largest and at random, so c
// runs from 0 to the primes' product less one. Its remainders mod the primes, worked out here in
// u128, go in as convolutions of several sizes leave them, and c's limbs must come back. The
// digits' constants hold the sizes' and the primes' inverses folded together, so one wrong
// constant fails every case, and the ends are where a reduction's last subtraction is wrong first.
#[test]
fn test_ntt_crt_returns_the_coefficient() {
    let (p1, p2, p3) = (P1::P as u128, P2::P as u128, P3::P as u128);
    let p1p2 = p1 * p2;
    let mut rng = StdRng::seed_from_u64(0xc27);
    let digit = |rng: &mut StdRng, p: u64| match rng.gen_range(0..6) {
        0 => 0,
        1 => 1,
        2 => p - 1,
        3 => p - 2,
        _ => rng.gen_range(0..p),
    };
    let sizes = [
        [1, 1, 1],
        [8, 9, 10],
        [1 << 20, 3 << 19, 5 << 18],
        [81 * 25 * 64, 1 << 30, 243 * 128],
    ];
    for round in 0..20_000 {
        let (x1, x2, x3) = (digit(&mut rng, P1::P), digit(&mut rng, P2::P), digit(&mut rng, P3::P));
        let (x1, x2, x3) = (x1 as u128, x2 as u128, x3 as u128);
        // c in 192 bits: x1 + x2 P1 is under P1 P2, and x3 P1 P2 goes on in two halves.
        let low = x1 + x2 * p1;
        let (m0, m1) = (x3 * (p1p2 as u64) as u128, x3 * (p1p2 >> 64));
        let l0 = (low as u64) as u128 + (m0 as u64) as u128;
        let l1 = (low >> 64) + (m0 >> 64) + (m1 as u64) as u128 + (l0 >> 64);
        let l2 = (m1 >> 64) + (l1 >> 64);
        assert_eq!(l2 >> 64, 0);
        let want = [l0 as u64, l1 as u64, l2 as u64];
        let rem = [
            x1 as u64,
            ((x1 + x2 * (p1 % p2)) % p2) as u64,
            ((x1 + x2 % p3 * (p1 % p3) + x3 * (p1p2 % p3)) % p3) as u64,
        ];
        let n = sizes[round % sizes.len()];
        assert_eq!(crt_limbs(rem, n), want, "digits ({x1}, {x2}, {x3}), sizes {n:?}");
    }
}

#[test]
fn test_find_max_ntt_size() {
    for n in [1usize, 2, 3, 5, 25, 26, 27, 35, 513] {
        let got = find_max_ntt_size(n);
        assert!(got >= n, "find_max_ntt_size({n})={got} is too small");
    }
    assert_eq!(find_max_ntt_size(25), 25);
    assert_eq!(find_max_ntt_size(27), 27);
}

// Every size P has up to `max` points: 2^a 3^b 5^c within the powers that divide P - 1.
fn smooth_sizes<P: NTTPrime>(max: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    for a in 0..=P::EXP[0].min(12) {
        for b in 0..=P::EXP[1] {
            for c in 0..=P::EXP[2] {
                let n = (1usize << a) * 3usize.pow(b as u32) * 5usize.pow(c as u32);
                if n <= max {
                    sizes.push(n);
                }
            }
        }
    }
    sizes.sort_unstable();
    sizes
}

// ntt_convolution and ntt_sqr_convolution mod P against the cyclic sum worked out in u128, at
// every size P has to 2,000 points: each radix alone and every mix of them. A convolution leaves
// a coefficient times its size in Montgomery form. Operands of up to 48 limbs keep the reference
// quadratic sum short; to 96 points they wrap, and past that every point still takes part in
// the transforms. The limbs run past P, as a caller's do.
fn convolutions_match<P: NTTPrime>(gates: Gates, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let p = P::P as u128;
    let cyclic = |a: &[u64], b: &[u64], n: usize| {
        let mut want = vec![0u64; n];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                let term = (x as u128 % p) * (y as u128 % p) % p;
                let at = &mut want[(i + j) % n];
                *at = ((*at as u128 + term) % p) as u64;
            }
        }
        for c in want.iter_mut() {
            *c = (*c as u128 * n as u128 % p) as u64;
        }
        want
    };
    let read = |res: &[u64]| -> Vec<u64> {
        let mont: &[Montgomery<P>] = unsafe { std::mem::transmute(res) };
        mont.iter().map(|m| m.from()).collect()
    };
    for n in smooth_sizes::<P>(2000) {
        let len = n.min(48);
        let limb = |rng: &mut StdRng| match rng.gen_range(0..8) {
            0 => 0,
            1 => u64::MAX,
            2 => P::P - 1,
            _ => rng.gen(),
        };
        let a: Vec<u64> = (0..rng.gen_range(1..=len)).map(|_| limb(&mut rng)).collect();
        let b: Vec<u64> = (0..len).map(|_| limb(&mut rng)).collect();

        // Scratch comes filled, as a caller's pooled or stack scratch does.
        let mut table = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let mut res = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let mut second = vec![0x5ca7_c4ed_5ca7_c4ed; n];
        let mut scratch = vec![0x5ca7_c4ed_5ca7_c4ed; ntt_convolution_scratch_len(n, gates)];

        ntt_convolution::<P>(&a, &b, &mut res, &tw, &mut second, &mut scratch, gates);
        assert_eq!(read(&res), cyclic(&a, &b, n), "product at {n} points, {gates:?}");

        let scratch = &mut scratch[..ntt_scratch_len(n, gates)];
        ntt_sqr_convolution::<P>(&b, &mut res, &tw, scratch, gates);
        assert_eq!(read(&res), cyclic(&b, &b, n), "square at {n} points, {gates:?}");
    }
}

#[test]
fn test_convolutions_match_the_cyclic_sum() {
    // With no split, and with every step that can split doing so, on scratch of its own a part.
    let split = Gates { par: 0, par_radix3: 0, par_radix5: 0 };
    for gates in [Gates::SERIAL, split] {
        convolutions_match::<P1>(gates, 0x9a7e_0001);
        convolutions_match::<P2>(gates, 0x9a7e_0002);
        convolutions_match::<P3>(gates, 0x9a7e_0003);
    }
}
