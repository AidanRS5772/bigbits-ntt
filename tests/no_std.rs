//! What a build without `std` has, through the public names alone: every plan on twiddle tables it
//! is lent, every call where it is made, nothing from a heap or a pool.
//!
//! `cargo test --no-default-features --test no_std` builds the crate `no_std`, with no dependency,
//! and runs this against it (the test itself is an ordinary program with `std`). Under the default
//! features the same calls run on the build with `std`, and both must come to `WORDS` (and, built
//! for release, to `LARGE`), digests of every word the calls write: so the two builds give the same
//! limbs, and the unit tests, which are the build with `std`'s, hold the build without it too.

use bigbits_ntt::{Bound, Convolution, NttError, Product, Shape, Sign, SpectrumPlan, Tuning};

// What a buffer the crate fills holds before the call, and what a table holds before it is built.
const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;

// The digest of every word the calls below write, the same in every build and on every target; and
// of the products from 2^14 limbs, which a release build runs.
const WORDS: u64 = 0xfcf9_9d83_4c14_4408;
const LARGE: u64 = 0xf69b_b8fd_9fbf_4bf9;

// Dense limbs, every one its own.
fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            state ^ state >> 29
        })
        .collect()
}

// FNV-1a over the words' bytes.
fn digest(acc: &mut u64, words: &[u64]) {
    for word in words {
        for byte in word.to_le_bytes() {
            *acc = (*acc ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

// a b in a.len() + b.len() limbs.
fn schoolbook(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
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

// (2^(64 l) - 1) (2^(64 m) - 1) in l + m limbs, for l >= m.
fn ones_product(l: usize, m: usize) -> Vec<u64> {
    let mut want = vec![u64::MAX; l + m];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want
}

// Each coefficient of x y as three limbs, low first: linear, or mod z^n - 1.
fn sums(x: &[u64], y: &[u64], cyclic: Option<usize>) -> Vec<[u64; 3]> {
    let len = cyclic.unwrap_or((x.len() + y.len()).saturating_sub(1));
    let mut c = vec![[0u64; 3]; len];
    for (i, &xi) in x.iter().enumerate() {
        for (j, &yj) in y.iter().enumerate() {
            let k = cyclic.map_or(i + j, |n| (i + j) % n);
            let (low, over) = (c[k][0] as u128 | (c[k][1] as u128) << 64).overflowing_add(xi as u128 * yj as u128);
            c[k] = [low as u64, (low >> 64) as u64, c[k][2] + over as u64];
        }
    }
    c
}

// `lo`, `mid` and `hi` as coefficients of three limbs.
fn coefficients(lo: &[u64], mid: &[u64], hi: &[u64]) -> Vec<[u64; 3]> {
    lo.iter().zip(mid).zip(hi).map(|((&lo, &mid), &hi)| [lo, mid, hi]).collect()
}

// One thread's preset on each tier, and a preset that asks for the pool: a build without `std` has
// none, and runs its calls where they are made.
fn tunings() -> [Tuning; 3] {
    [Tuning::preset(1).with_wide(None), Tuning::preset(1).with_wide(Some(0)), Tuning::preset(8)]
}

// Products against schoolbook, whole and in their least limbs, with shorter operands and a square on
// the same plan, and all ones against their closed form (past 5003 limbs, those alone).
fn products(shapes: &[(usize, usize)], words: &mut u64) {
    for &(la, lb) in shapes {
        let (a, b) = (limbs(la, 3), limbs(lb, 5));
        for tuning in tunings() {
            let (tbl, scr) = Product::lens(la, lb, &tuning).unwrap();
            assert_eq!((tbl, scr), (Product::table_len(la, lb, &tuning).unwrap(), Product::scratch_len_for(la, lb, &tuning).unwrap()));
            let mut tables = vec![DIRTY; tbl];
            let product = Product::new_in(la, lb, &mut tables, &tuning).unwrap();
            assert_eq!(product.scratch_len(), scr);
            assert!(product.sqr_scratch_len() <= scr);
            if tuning.pool_from().is_none() && tuning.pool_from64().is_none() {
                assert!(scr <= Product::SCRATCH_TURN_SLOPE * (la + lb) / 2 + Product::SCRATCH_TURN_EXTRA);
            }
            let mut scratch = vec![DIRTY; scr];
            assert!(product.out_len() == la + lb - 1 && product.takes(la, lb));

            let (mut whole, mut least) = (vec![DIRTY; la + lb], vec![DIRTY; la + lb - 1]);
            assert_eq!(product.mul(&a, &b, &mut whole, &mut scratch), 0);
            let top = product.mul(&a, &b, &mut least, &mut scratch);
            assert!(whole[..la + lb - 1] == least[..] && whole[la + lb - 1] == top, "{la} by {lb} limbs in their least, {tuning:?}");
            digest(words, &whole);
            if la <= 5003 {
                assert!(whole == schoolbook(&a, &b), "{la} by {lb} limbs, {tuning:?}");
            }

            // All ones: the greatest coefficients the primes must hold.
            let (l, m) = (la.max(lb), la.min(lb));
            product.mul(&vec![u64::MAX; la], &vec![u64::MAX; lb], &mut whole, &mut scratch);
            assert!(whole == ones_product(l, m), "{la} by {lb} limbs of ones, {tuning:?}");

            // The same plan and tables on shorter operands, and on the shorter one squared.
            let (sa, sb) = (la - la / 3, lb - lb / 4);
            let s = sa.min(sb);
            assert!(product.takes(sa, sb) && product.takes(s, s) && !product.takes(3 * la, 3 * lb));
            let (mut short, mut square) = (vec![DIRTY; sa + sb], vec![DIRTY; 2 * s]);
            product.mul(&a[..sa], &b[..sb], &mut short, &mut scratch);
            product.sqr(&a[..s], &mut square, &mut scratch[..product.sqr_scratch_len()]);
            digest(words, &short);
            digest(words, &square);
            if la <= 5003 {
                assert!(short == schoolbook(&a[..sa], &b[..sb]), "{sa} by {sb} limbs on a plan made for {la} by {lb}, {tuning:?}");
                assert!(square == schoolbook(&a[..s], &a[..s]), "{s} limbs squared on a plan made for {la} by {lb}, {tuning:?}");
            }
        }
    }
}

// Unbalanced products taking the 1D overlap-add chunked path, checked against schoolbook or direct
// (`chunk_from = None`), all-ones, shorter/swapped operands, and squaring the short operand.
fn chunked_products(words: &mut u64) {
    for (la, lb, force) in [(3_072usize, 256usize, true), (18_000, 512, false)] {
        let (a, b) = (limbs(la, 29), limbs(lb, 31));
        for base in tunings() {
            let tuning = if force { base.with_chunk_from(Some(0)) } else { base };
            let direct_tuning = base.with_chunk_from(None);
            let (tbl, scr) = Product::lens(la, lb, &tuning).unwrap();
            assert_eq!((tbl, scr), (Product::table_len(la, lb, &tuning).unwrap(), Product::scratch_len_for(la, lb, &tuning).unwrap()));
            let direct_scr = Product::scratch_len_for(la, lb, &direct_tuning).unwrap();
            if tuning.chunk_from().is_some_and(|from| la + lb > from) {
                assert!(scr < direct_scr, "expected chunked scratch < direct for ({la}, {lb}), {tuning:?}");
            }

            let mut tables = vec![DIRTY; tbl];
            let product = Product::new_in(la, lb, &mut tables, &tuning).unwrap();
            assert_eq!(product.scratch_len(), scr);
            assert!(product.sqr_scratch_len() <= scr);
            if tuning.pool_from().is_none() && tuning.pool_from64().is_none() {
                assert!(scr <= Product::SCRATCH_TURN_SLOPE * (la + lb) / 2 + Product::SCRATCH_TURN_EXTRA);
            }
            let mut scratch = vec![DIRTY; scr];
            assert!(product.out_len() == la + lb - 1 && product.takes(la, lb) && product.takes(lb, la));

            let (mut whole, mut least) = (vec![DIRTY; la + lb], vec![DIRTY; la + lb - 1]);
            assert_eq!(product.mul(&a, &b, &mut whole, &mut scratch), 0);
            let top = product.mul(&a, &b, &mut least, &mut scratch);
            assert!(whole[..la + lb - 1] == least[..] && whole[la + lb - 1] == top, "chunked {la} by {lb}, {tuning:?}");
            digest(words, &whole);
            if la <= 5003 {
                assert!(whole == schoolbook(&a, &b), "chunked {la} by {lb}, {tuning:?}");
            } else {
                let (dtbl, dscr) = Product::lens(la, lb, &direct_tuning).unwrap();
                let mut dtables = vec![DIRTY; dtbl];
                let direct = Product::new_in(la, lb, &mut dtables, &direct_tuning).unwrap();
                let mut want = vec![DIRTY; la + lb];
                direct.mul(&a, &b, &mut want, &mut vec![DIRTY; dscr]);
                assert!(whole == want, "chunked {la} by {lb} vs direct, {tuning:?}");
            }

            // All ones across every chunk boundary.
            product.mul(&vec![u64::MAX; la], &vec![u64::MAX; lb], &mut whole, &mut scratch);
            assert!(whole == ones_product(la, lb), "chunked {la} by {lb} ones, {tuning:?}");

            // Shorter, swapped, and squared short operand on the same lent plan.
            let (sa, sb) = (la - la / 3, lb - lb / 4);
            assert!(product.takes(sa, sb) && product.takes(sb, sa) && product.takes(sb, sb) && !product.takes(3 * la, 3 * lb));
            let (mut short, mut swapped, mut square) = (vec![DIRTY; sa + sb], vec![DIRTY; sa + sb], vec![DIRTY; 2 * sb]);
            product.mul(&a[..sa], &b[..sb], &mut short, &mut scratch);
            product.mul(&b[..sb], &a[..sa], &mut swapped, &mut scratch);
            assert_eq!(short, swapped);
            product.sqr(&b[..sb], &mut square, &mut scratch[..product.sqr_scratch_len()]);
            digest(words, &short);
            digest(words, &square);
            if la <= 5003 {
                assert!(short == schoolbook(&a[..sa], &b[..sb]), "chunked short {sa} by {sb}, {tuning:?}");
                assert!(square == schoolbook(&b[..sb], &b[..sb]), "chunked sqr {sb}, {tuning:?}");
            }
        }
    }
}

// Linear and cyclic convolutions on both tiers against their sums.
fn convolutions(words: &mut u64) {
    for (la, lb) in [(1usize, 1usize), (40, 9), (333, 300), (700, 512)] {
        let (x, y) = (limbs(la, 7), limbs(lb, 11));
        for tuning in tunings() {
            for pool in [true, false] {
                let n = if pool { Convolution::cyclic_len32(la) } else { Convolution::cyclic_len64(la) }.unwrap();
                for shape in [Shape::Linear { a: la, b: lb }, Shape::Cyclic { n }] {
                    let mut tables = vec![DIRTY; if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap()];
                    let conv = if pool { Convolution::cpu32_in(shape, &mut tables, &tuning) } else { Convolution::cpu64_in(shape, &mut tables, &tuning) }.unwrap();
                    let len = conv.len();
                    let bound_l = match shape {
                        Shape::Linear { a, b } => a + b,
                        Shape::Cyclic { n } => n,
                    };
                    if pool && tuning.pool_from().is_none() {
                        assert!(conv.scratch_len() <= Convolution::SCRATCH_TURN_SLOPE32 * bound_l / 2 + Convolution::SCRATCH_TURN_EXTRA32);
                    }
                    assert!(conv.sqr_scratch_len() <= conv.scratch_len());
                    let cyclic = matches!(shape, Shape::Cyclic { .. }).then_some(len);
                    let (mut lo, mut mid, mut hi, mut scratch) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; conv.scratch_len()]);
                    conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut scratch).unwrap();
                    assert!(coefficients(&lo, &mid, &hi) == sums(&x, &y, cyclic), "{la} by {lb} points, {conv:?}");
                    for limbs in [&lo, &mid, &hi] {
                        digest(words, limbs);
                    }
                    // The shorter sequence squared, which either shape takes.
                    let s = &y[..lb.min(la)];
                    assert!(conv.takes(s.len(), s.len()));
                    conv.sqr(s, &mut lo, &mut mid, &mut hi, &mut scratch[..conv.sqr_scratch_len()]).unwrap();
                    let mut want = sums(s, s, cyclic);
                    want.resize(len, [0; 3]);
                    assert!(coefficients(&lo, &mid, &hi) == want, "{} points squared, {conv:?}", s.len());
                    digest(words, &lo);
                }
            }
        }
    }
}

// Spectra in words the caller lends: a product as a sum's one term and as a pointwise product, a
// square, and a band of the product, each against its sums; and a sum of a plain and a shifted,
// subtracted term in the digest.
fn spectra(words: &mut u64) {
    for (la, lb) in [(1usize, 1usize), (40, 9), (333, 300), (700, 512)] {
        let (x, y) = (limbs(la, 13), limbs(lb, 17));
        // The coefficients of x y, and of y^2 a limb up.
        let len = (la + lb - 1).max(2 * lb);
        let mut want = sums(&x, &y, None);
        want.resize(len, [0; 3]);
        for tuning in tunings() {
            for pool in [true, false] {
                for bound in [Bound::Terms(la as u64), Bound::Signed(170)] {
                    let (tbl, sp) = if pool { SpectrumPlan::lens32(len, bound) } else { SpectrumPlan::lens64(len, bound) }.unwrap();
                    let sp2 = if pool { SpectrumPlan::spectrum_len32(len, bound) } else { SpectrumPlan::spectrum_len64(len, bound) }.unwrap();
                    assert_eq!((tbl, sp), (if pool { SpectrumPlan::table_len32(len, bound) } else { SpectrumPlan::table_len64(len, bound) }.unwrap(), sp2));
                    if pool {
                        assert!(tbl <= SpectrumPlan::max_table_len32(len) && sp <= SpectrumPlan::max_spectrum_len32(len));
                    } else {
                        assert!(tbl <= SpectrumPlan::max_table_len64(len) && sp <= SpectrumPlan::max_spectrum_len64(len));
                    }
                    let mut tables = vec![DIRTY; tbl];
                    let plan = if pool { SpectrumPlan::cpu32_in(len, bound, &mut tables, &tuning) } else { SpectrumPlan::cpu64_in(len, bound, &mut tables, &tuning) }.unwrap();
                    assert_eq!(plan.spectrum_len(), sp);
                    let mut store = vec![DIRTY; 3 * sp];
                    let (xs, rest) = store.split_at_mut(sp);
                    let (ys, acc) = rest.split_at_mut(sp);
                    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
                    assert!(sx.error().is_none() && sy.error().is_none());
                    let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);

                    let mut sum = plan.zeroed(&mut *acc);
                    sum.mul_add(&sx, &sy);
                    plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
                    assert!(coefficients(&lo, &mid, &hi) == want, "{la} by {lb} limbs as spectra, {plan:?}");
                    digest(words, &lo);

                    // The pointwise product in x's place, read from a coefficient on; and y squared.
                    let mut times = plan.forward(&x, &mut *acc);
                    times.mul_assign(&sy);
                    let from = len / 3;
                    let band = len - from;
                    plan.invert_band(times, from, &mut lo[..band], &mut mid[..band], &mut hi[..band]).unwrap();
                    assert!(coefficients(&lo[..band], &mid[..band], &hi[..band]) == want[from..], "{la} by {lb} limbs from coefficient {from}, {plan:?}");
                    let mut squared = plan.forward(&y, &mut *acc);
                    squared.square();
                    plan.invert(squared, &mut lo, &mut mid, &mut hi).unwrap();
                    let mut want_sq = sums(&y, &y, None);
                    want_sq.resize(len, [0; 3]);
                    assert!(coefficients(&lo, &mid, &hi) == want_sq, "{lb} limbs squared as a spectrum, {plan:?}");
                    digest(words, &lo);

                    if matches!(bound, Bound::Signed(_)) {
                        // x y - 2^64 y^2, each coefficient in 192-bit two's complement.
                        let mut sum = plan.zeroed(&mut *acc);
                        sum.mul_add(&sx, &sy);
                        sum.mul_add_shifted(&sy, &sy, 64, Sign::Minus);
                        assert!(sum.error().is_none());
                        plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
                        let (mut flo, mut fmid, mut fhi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
                        // Outer (`sx`, `sy`) + scoped plan interop, and both shifted and unshifted `mul_add_terms`.
                        plan.scope(3, |scoped| {
                            let mut fused = scoped.zeroed(&mut *acc);
                            fused.mul_add_terms(&[(&sx, &sy, 0, Sign::Plus), (&sy, &sy, 64, Sign::Minus)]);
                            assert!(fused.error().is_none());
                            scoped.invert(fused, &mut flo, &mut fmid, &mut fhi).unwrap();
                        });
                        assert!((&flo, &fmid, &fhi) == (&lo, &mid, &hi), "{la} by {lb} limbs as fused spectra, {plan:?}");
                        for limbs in [&lo, &mid, &hi] {
                            digest(words, limbs);
                        }
                        // Unshifted `mul_add_terms` fast path (`on_plain`) vs sequential `mul_add_shifted`.
                        let mut seq = plan.zeroed(&mut *acc);
                        seq.mul_add_shifted(&sx, &sy, 0, Sign::Plus);
                        seq.mul_add_shifted(&sy, &sy, 3, Sign::Minus);
                        seq.mul_add_shifted(&sx, &sy, 1, Sign::Plus);
                        plan.invert(seq, &mut lo, &mut mid, &mut hi).unwrap();
                        let mut plain = plan.zeroed(&mut *acc);
                        plain.mul_add_terms(&[(&sx, &sy, 0, Sign::Plus), (&sy, &sy, 3, Sign::Minus), (&sx, &sy, 1, Sign::Plus)]);
                        plan.invert(plain, &mut flo, &mut fmid, &mut fhi).unwrap();
                        assert!((&flo, &fmid, &fhi) == (&lo, &mid, &hi), "{la} by {lb} limbs as unshifted fused spectra, {plan:?}");
                        digest(words, &flo);
                    }
                }
            }
        }
    }
}

#[test]
fn a_build_without_std_gives_the_same_words() {
    let build = if cfg!(feature = "std") { "with" } else { "without" };
    let mut words = 0xcbf2_9ce4_8422_2325;
    products(&[(1, 1), (9, 40), (300, 700), (2000, 2100), (5003, 5000)], &mut words);
    chunked_products(&mut words);
    convolutions(&mut words);
    spectra(&mut words);
    println!("the crate {build} `std`: {words:#018x}");
    assert_eq!(words, WORDS, "this build's words are not the other's");
    // Where the crate is made for, in a build that is optimized.
    if !cfg!(debug_assertions) {
        let mut large = 0xcbf2_9ce4_8422_2325;
        products(&[(1 << 14, 1 << 14), (40_000, 17_000), (65_536, 1_024), (1 << 17, 3 << 15)], &mut large);
        println!("the crate {build} `std`, from 2^14 limbs: {large:#018x}");
        assert_eq!(large, LARGE, "this build's words are not the other's");
    }
}

// What a plan cannot do it says at once, in words that need no heap.
#[test]
fn errors_are_said_without_a_heap() {
    let t = Tuning::default();
    let too_large = Product::table_len(usize::MAX / 2, usize::MAX / 2, &t).unwrap_err();
    assert!(matches!(too_large, NttError::TooLarge { .. }) && !too_large.to_string().is_empty());
    let mut tables = [0u64; 64];
    assert!(matches!(Convolution::cpu32_in(Shape::Cyclic { n: 27 << 4 }, &mut tables, &t), Err(NttError::NotASize { .. })));
    // A tuning prints as the code that makes it; preset(0), min_preset_pool_from, and clamp/tier constants work without `std`.
    assert_eq!(Tuning::preset(0), Tuning::preset(1));
    assert_eq!(format!("{:?}", Tuning::preset(1)), "Tuning::preset(1)");
    assert_eq!(format!("{:?}", Tuning::preset(1).with_wide(Some(0))), "Tuning::preset(1).with_wide(Some(0))");
    assert_eq!(format!("{:?}", Tuning::preset(1).with_chunk_from(None)), "Tuning::preset(1).with_chunk_from(None)");
    assert_eq!(Tuning::preset(1).with_chunk_from(None).chunk_from(), None);
    assert!(Tuning::min_preset_pool_from().is_none_or(|v| v > 0));
    assert!(Tuning::min_preset_pool_from64().is_none_or(|v| v > 0));
    assert_eq!(Tuning::preset(1).with_trip(Some(0)).trip(), Some(Tuning::TRIP_MIN));
    assert_eq!(Tuning::preset(1).with_load_top_from(Some(0)).load_top_from(), Some(Tuning::LOAD_TOP_FROM_MIN));
    assert_eq!(Tuning::preset(1).with_line(0).line(), Tuning::LINE_RANGE.0);
    assert_eq!(Tuning::preset(1).with_line(usize::MAX).line(), Tuning::LINE_RANGE.1);
    assert_eq!(Tuning::preset(1).with_device_group(0).device_group(), Tuning::DEVICE_GROUP_RANGE.0);
    assert_eq!(Tuning::preset(1).with_device_group(u32::MAX).device_group(), Tuning::DEVICE_GROUP_RANGE.1);
    const { assert!(SpectrumPlan::MAX_LEN32_SIX < SpectrumPlan::MAX_LEN32_FIVE && SpectrumPlan::MAX_LEN32_FIVE < SpectrumPlan::MAX_LEN64) };
    const { assert!(Product::SCRATCH_TURN_SLOPE < Product::SCRATCH_SLOPE && Convolution::SCRATCH_TURN_SLOPE32 < Convolution::SCRATCH_SLOPE32) };
    assert_eq!((SpectrumPlan::MAX_SIGNED_BITS32, SpectrumPlan::MAX_SIGNED_BITS64), (177, 177));
    assert!(SpectrumPlan::lens32(SpectrumPlan::MAX_LEN32_FIVE, Bound::Terms(1)).is_ok());
    assert!(matches!(SpectrumPlan::lens32(SpectrumPlan::MAX_LEN32_FIVE + 1, Bound::Terms(1)), Err(NttError::TooLarge { .. })));
    assert!(SpectrumPlan::lens32(SpectrumPlan::MAX_LEN32_SIX, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32)).is_ok());
    assert!(matches!(SpectrumPlan::lens32(SpectrumPlan::MAX_LEN32_SIX + 1, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS32)), Err(NttError::TooLarge { .. })));
    assert!(SpectrumPlan::lens64(SpectrumPlan::MAX_LEN64, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64)).is_ok());
    assert!(matches!(SpectrumPlan::lens64(SpectrumPlan::MAX_LEN64 + 1, Bound::Signed(SpectrumPlan::MAX_SIGNED_BITS64)), Err(NttError::TooLarge { .. })));
}
