//! Every name the crate exports, each used as a caller would use it, with what the caller has to
//! know written beside it. Every result is checked: products and convolutions against schoolbook,
//! and a batch of shifted, signed products against its sums.
//!
//!     cargo run --example api_tour
//!     cargo run --release --features wgpu --example api_tour   # the same, and the strict GPU plans
//!     cargo run --release --features files --example api_tour  # and the calls on files
//!
//! There are two levels, and each is a plan: made for a shape, it says at once what it cannot do
//! (an `NttError`) and how long every buffer is. The caller lends every buffer: the twiddle tables
//! too, where it asks (`lent_tables`), and then a call on one thread takes nothing from the heap
//! (`on_the_stack`).
//!
//! 1. `Product`: big integers' limbs in, their product's limbs out. Everything else is the crate's.
//! 2. `Convolution`: two sequences' linear or cyclic convolution, each coefficient exact as three
//!    limbs, on the 32-bit primes or the 64-bit ones, on the CPU or a GPU. Beside it
//!    `SpectrumPlan`: operands kept as spectra, sums of shifted products made there.

use bigbits_ntt::{Bound, Convolution, Cut, DeviceStorage, NttError, Product, Shape, Sign, Spectrum, SpectrumPlan, SpectrumStorage, Tuning};

fn main() -> Result<(), NttError> {
    tunings();
    let (a, b) = (limbs(1_000, 1), limbs(700, 2));
    product(&a, &b)?;
    convolutions(&a, &b)?;
    batch()?;
    products_of_spectra()?;
    lent_tables(&a, &b)?;
    on_the_stack::<64>()?;
    on_the_stack::<1000>()?;
    spectra_on_a_gpu()?;
    middle_product()?;
    refusals();
    #[cfg(feature = "files")]
    files(&a, &b)?;
    println!("every check passed");
    Ok(())
}

// A tuning: every number that changes only speed. Each field has a getter and a setter that brings
// the value into its range; every tuning gives the same results. A plan keeps a copy of the one it
// was made under.
fn tunings() {
    // One thread, the pool never touched: what `Tuning::default()` and `preset(0)` are.
    assert_eq!(Tuning::default(), Tuning::preset(1));
    assert_eq!(Tuning::preset(0), Tuning::preset(1));
    // What this target measured for a pool this wide: a call with enough work goes to rayon's pool.
    let pooled = Tuning::preset_for_pool();
    assert_eq!(pooled, Tuning::preset(rayon::current_num_threads()));
    assert!(Tuning::min_preset_pool_from().is_none_or(|min| pooled.pool_from().is_none_or(|v| v >= min)));
    assert!(Tuning::min_preset_pool_from64().is_none_or(|min| pooled.pool_from64().is_none_or(|v| v >= min)));
    println!("preset({}) = {pooled:?}", rayon::current_num_threads());
    // A field that says from what size something is done is an `Option`: `None` is never.
    let mine = Tuning::default()
        .with_load_top_from(Some(1))
        .with_trip(Some(0))
        .with_line(0)
        .with_device_group(0)
        .with_cut_light(Cut { least: 0, count: 0 });
    assert_eq!(
        (mine.load_top_from(), mine.trip(), mine.line(), mine.device_group(), mine.cut_light()),
        (Some(Tuning::LOAD_TOP_FROM_MIN), Some(Tuning::TRIP_MIN), Tuning::LINE_RANGE.0, Tuning::DEVICE_GROUP_RANGE.0, Cut { least: Tuning::CUT_MIN, count: Tuning::CUT_MIN })
    );
    let mine = mine.with_named("trip", Some(1 << 20)).unwrap();
    assert_eq!((mine.load_top_from(), mine.trip(), mine.device_from()), (Some(Tuning::LOAD_TOP_FROM_MIN), Some(1 << 20), None));
    // A cut: how a pass is cut into stretches across the pool (stretches of `least` points, and
    // only where that makes `count` of them). Every field by name, for a tuner.
    let cut = Cut { least: 1 << 13, count: 2 };
    let mine = mine.with_cut_light(cut);
    assert_eq!((mine.cut_light(), mine.named("cut_light.least")), (cut, Some(Some(1 << 13))));
    // By name a field that can be off takes and gives `None`; a plain number refuses it.
    assert!(mine.with_named("trip", None).unwrap().named("trip") == Some(None) && mine.with_named("line", None).is_none());
    assert!(mine.with_chunk_from(None).chunk_from().is_none() && mine.with_named("chunk_from", Some(0)).unwrap().chunk_from() == Some(0));
    assert!(Tuning::NAMES.iter().all(|name| mine.named(name).is_some() || mine.named(&format!("{name}.least")).is_some()));
}

// 1. A product of two big integers: `a.len() + b.len()` limbs, carried, in at least one fewer. The
// tier (30-bit or 60-bit primes) and, built with `wgpu`, the device (from the tuning's `device_from`)
// are the crate's.
fn product(a: &[u64], b: &[u64]) -> Result<(), NttError> {
    let whole = schoolbook(a, b);
    let t = Tuning::default();
    let (tables, scratch_need) = Product::lens(a.len(), b.len(), &t)?;
    let product = Product::new(a.len(), b.len(), &t)?;
    assert_eq!((tables, scratch_need), (Product::table_len(a.len(), b.len(), &t)?, Product::scratch_len_for(a.len(), b.len(), &t)?));
    assert_eq!(scratch_need, product.scratch_len());
    let mut scratch = vec![0u64; product.scratch_len()];
    // In the least limbs, `out_len` (`a.len() + b.len() - 1`), the top limb is returned.
    let mut out = vec![0u64; product.out_len()];
    let top = product.mul(a, b, &mut out, &mut scratch);
    assert!(out == whole[..product.out_len()] && top == whole[product.out_len()]);
    // In more it is written after them, zeros after it, and 0 is returned.
    let mut out = vec![u64::MAX; a.len() + b.len() + 2];
    assert!(product.mul(a, b, &mut out, &mut scratch) == 0);
    assert!(out[..whole.len()] == whole && out[whole.len()..] == [0, 0]);
    // A square: a plan of one length twice, taking `sqr_scratch_len()` limbs of scratch.
    let square = Product::new(a.len(), a.len(), &t)?;
    let mut out = vec![0u64; 2 * a.len()];
    square.sqr(a, &mut out, &mut vec![0u64; square.sqr_scratch_len()]);
    assert!(out == schoolbook(a, a));
    // A plan takes every pair of lengths its transforms hold, so one made for the longest operands
    // serves the shorter ones, in its own scratch and at its own cost: `takes` says which.
    let (short_a, short_b) = (&a[..a.len() / 2], &b[..b.len() - 1]);
    assert!(product.takes(short_a.len(), short_b.len()) && !product.takes(3 * a.len(), 3 * b.len()));
    let mut out = vec![0u64; short_a.len() + short_b.len()];
    product.mul(short_a, short_b, &mut out, &mut scratch);
    assert!(out == schoolbook(short_a, short_b));
    // The 60-bit primes inside the 30-bit tier's reach, on the pool, from `wide`.
    let wide = Tuning::preset(rayon::current_num_threads()).with_wide(Some(0));
    let product = Product::new(a.len(), b.len(), &wide)?;
    let mut out = vec![0u64; a.len() + b.len()];
    product.mul(a, b, &mut out, &mut vec![0u64; product.scratch_len()]);
    assert!(out == whole);
    // Unbalanced products automatically take 1D overlap-add chunking from `chunk_from` on.
    let (long, short) = (limbs(3_072, 12), limbs(256, 13));
    let chunked = Product::new(long.len(), short.len(), &t.with_chunk_from(Some(0)))?;
    let mut out = vec![0u64; long.len() + short.len()];
    chunked.mul(&long, &short, &mut out, &mut vec![0u64; chunked.scratch_len()]);
    assert!(out == schoolbook(&long, &short));
    println!("Product: {} by {} limbs, both tiers, a square, and an unbalanced chunked product", a.len(), b.len());
    Ok(())
}

// 2. Convolutions: the caller names the primes and the device, and nothing falls back.
fn convolutions(a: &[u64], b: &[u64]) -> Result<(), NttError> {
    let t = Tuning::default();
    let shape = Shape::Linear { a: a.len(), b: b.len() };
    let want = coefficients(a, b, None);
    for conv in [Convolution::cpu32(shape, &t)?, Convolution::cpu64(shape, &t)?] {
        assert!(convolved(&conv, a, b)? == want, "{conv:?}");
        let (mut lo, mut mid, mut hi) = (vec![0; conv.len()], vec![0; conv.len()], vec![0; conv.len()]);
        conv.sqr(b, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.sqr_scratch_len()])?;
        assert!((0..2 * b.len() - 1).all(|k| [lo[k], mid[k], hi[k]] == coefficients(b, b, None)[k]));
    }
    // The 32-bit primes on twiddle tables built in memory the caller lends, not the process's.
    let mut tables = vec![0u64; Convolution::table_len32(shape)?];
    let lent = Convolution::cpu32_in(shape, &mut tables, &t)?;
    assert!(convolved(&lent, a, b)? == want);
    // A linear plan takes shorter sequences too, into its own `len` coefficients: zeros past theirs.
    let (short_a, short_b) = (&a[..a.len() / 2], &b[..b.len() - 1]);
    assert!(lent.takes(short_a.len(), short_b.len()) && !lent.takes(a.len() + 1, b.len()));
    let mut short = coefficients(short_a, short_b, None);
    short.resize(lent.len(), [0; 3]);
    assert!(convolved(&lent, short_a, short_b)? == short);
    // Mod z^n - 1, every prime at the same n: the least n the tier takes at or above a length.
    let n = Convolution::cyclic_len32(1500)?;
    let cyclic = Convolution::cpu32(Shape::Cyclic { n }, &t)?;
    assert!(convolved(&cyclic, a, b)? == coefficients(a, b, Some(n)));
    // On a GPU where the build has `wgpu` and the machine an adapter; `NoDevice` otherwise.
    match Convolution::gpu64(shape, &t) {
        Ok(on_gpu) => assert!(convolved(&on_gpu, a, b)? == want),
        Err(NttError::NoDevice) => println!("(no GPU: Convolution::gpu64 says NoDevice)"),
        Err(other) => return Err(other),
    }
    println!("Convolution: linear on both tiers and lent tables, cyclic at {n} points");
    Ok(())
}

// A batch (BigBits' batch multiplier): outputs that are signed sums of shifted products of a few
// operands, each operand transformed once on every prime and every output inverted once. The plan
// is made for the coefficients its results have and what they are under; spectra live in storage
// the caller lends.
fn batch() -> Result<(), NttError> {
    let (x, y, z) = (limbs(300, 3), limbs(250, 4), limbs(200, 5));
    // out = x y - 2^(64 10 + 5) z^2 + y z: each term under 2^(128 + 9 + 5) by its limb products.
    let len = 600;
    let bound = Bound::Signed(176);
    const {
        assert!(176 <= SpectrumPlan::MAX_SIGNED_BITS32 && 176 <= SpectrumPlan::MAX_SIGNED_BITS64);
        assert!(SpectrumPlan::MAX_LEN32_SIX <= SpectrumPlan::MAX_LEN32_FIVE && SpectrumPlan::MAX_LEN32_FIVE <= SpectrumPlan::MAX_LEN64);
    }
    assert!(len <= SpectrumPlan::MAX_LEN32_SIX);
    let plan = SpectrumPlan::cpu(len, bound, &Tuning::preset_for_pool())?;
    let words = plan.spectrum_len();
    let mut store = vec![0u64; 4 * words];
    let mut parts = store.chunks_exact_mut(words);
    let sx = plan.forward(&x, parts.next().unwrap());
    assert!(sx.error().is_none());
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    // Outer (`sx`) and scoped (`sy`, `sz`, `out`) spectra interoperate inside `scope`.
    plan.scope(4, |scoped| -> Result<(), NttError> {
        let sy = scoped.forward(&y, parts.next().unwrap());
        let sz = scoped.forward(&z, parts.next().unwrap());
        let mut out = scoped.zeroed(parts.next().unwrap());
        out.mul_add_terms(&[(&sx, &sy, 0, Sign::Plus), (&sz, &sz, 64 * 10 + 5, Sign::Minus), (&sy, &sz, 0, Sign::Plus)]);
        assert!(out.error().is_none());
        scoped.invert(out, &mut lo, &mut mid, &mut hi)
    })?;
    // The same sums by schoolbook, in 192-bit two's complement.
    let mut want = vec![[0u64; 3]; len];
    let mut add = |k: usize, c: [u64; 3], minus: bool| {
        let (s, t) = (want[k], if minus { neg192(c) } else { c });
        want[k] = add192(s, t);
    };
    for (k, c) in coefficients(&x, &y, None).into_iter().enumerate() {
        add(k, c, false);
    }
    for (k, c) in coefficients(&z, &z, None).into_iter().enumerate() {
        add(k + 10, shl192(c, 5), true);
    }
    for (k, c) in coefficients(&y, &z, None).into_iter().enumerate() {
        add(k, c, false);
    }
    assert!((0..len).all(|k| [lo[k], mid[k], hi[k]] == want[k]));
    println!("SpectrumPlan: a batch of three signed, shifted terms on three spectra");
    Ok(())
}

// A spectrum times a spectrum, in place: a product of the integers they stand for, the same as the
// term it would be in a sum.
fn products_of_spectra() -> Result<(), NttError> {
    // Limbs of 20 bits, so that (x y)^2's coefficients (under 350 (150 2^40)^2, about 2^103) are
    // held by the bound and by a u128 schoolbook.
    let small = |v: Vec<u64>| v.into_iter().map(|limb| limb >> 44).collect::<Vec<u64>>();
    let (x, y) = (small(limbs(200, 8)), small(limbs(150, 9)));
    let len = 2 * (x.len() + y.len() - 1) - 1;
    let plan = SpectrumPlan::cpu32(len, Bound::Bits(104), &Tuning::default())?;
    let words = plan.spectrum_len();
    let mut store = vec![0u64; 5 * words];
    let mut parts = store.chunks_exact_mut(words);
    let (sx, sy) = (plan.forward(&x, parts.next().unwrap()), plan.forward(&y, parts.next().unwrap()));
    // (x y)^2 as x times y in place, then squared in place...
    let mut squared: Spectrum = plan.forward(&x, parts.next().unwrap());
    squared.mul_assign(&sy);
    squared.square();
    // ... and as the term (x y)(x y), with x y a term of its own.
    let mut xy = plan.zeroed(parts.next().unwrap());
    xy.mul_add(&sx, &sy);
    let mut again = plan.zeroed(parts.next().unwrap());
    again.mul_add(&xy, &xy);
    let invert = |s: Spectrum| -> Result<_, NttError> {
        let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
        plan.invert(s, &mut lo, &mut mid, &mut hi)?;
        Ok((lo, mid, hi))
    };
    let poly = |a: &[u128], b: &[u128]| {
        let mut c = vec![0u128; a.len() + b.len() - 1];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                c[i + j] += ai * bj;
            }
        }
        c
    };
    let wide = |v: &[u64]| v.iter().map(|&limb| limb as u128).collect::<Vec<u128>>();
    let xy = poly(&wide(&x), &wide(&y));
    let want = poly(&xy, &xy);
    let split = |(lo, mid, hi): (Vec<u64>, Vec<u64>, Vec<u64>)| (0..len).map(|k| (lo[k] as u128 | (mid[k] as u128) << 64, hi[k])).collect::<Vec<_>>();
    let want: Vec<(u128, u64)> = want.into_iter().map(|c| (c, 0)).collect();
    assert!(split(invert(squared)?) == want && split(invert(again)?) == want);
    println!("Spectrum: a product and a square in place, as a sum's term would be");
    Ok(())
}

// Every plan on twiddle tables built in memory the caller lends, where the others take the process's
// (built once a size, kept for the process, on the heap): `table_len` says how many words, the plan
// borrows them and builds its tables there as it is made. With them lent, a call on the CPU that does
// not reach the pool allocates nothing.
fn lent_tables(a: &[u64], b: &[u64]) -> Result<(), NttError> {
    // One thread's preset never touches the pool. `wide` picks a product's tier, so the length of
    // its tables is the tuning's too.
    let t = Tuning::preset(1);
    for t in [t, t.with_wide(Some(0))] {
        let mut tables = vec![0u64; Product::table_len(a.len(), b.len(), &t)?];
        let product = Product::new_in(a.len(), b.len(), &mut tables, &t)?;
        let mut out = vec![0u64; a.len() + b.len()];
        product.mul(a, b, &mut out, &mut vec![0u64; product.scratch_len()]);
        assert!(out == schoolbook(a, b));
    }
    // A convolution names its primes, so its tables do: `cpu32_in` is above, this is the 60-bit one.
    let shape = Shape::Linear { a: a.len(), b: b.len() };
    let want = coefficients(a, b, None);
    let mut tables = vec![0u64; Convolution::table_len64(shape)?];
    let lent = Convolution::cpu64_in(shape, &mut tables, &t)?;
    assert!(convolved(&lent, a, b)? == want);
    // Spectra on either tier: a b as a product of two spectra.
    let len = a.len() + b.len() - 1;
    let bound = Bound::Terms(b.len() as u64);
    let (mut tables32, mut tables64) = (vec![0u64; SpectrumPlan::table_len32(len, bound)?], vec![0u64; SpectrumPlan::table_len64(len, bound)?]);
    for plan in [SpectrumPlan::cpu32_in(len, bound, &mut tables32, &t)?, SpectrumPlan::cpu64_in(len, bound, &mut tables64, &t)?] {
        let words = plan.spectrum_len();
        let mut store = vec![0u64; 2 * words];
        let (of_a, of_b) = store.split_at_mut(words);
        let mut product = plan.forward(a, of_a);
        product.mul_assign(&plan.forward(b, of_b));
        let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
        plan.invert(product, &mut lo, &mut mid, &mut hi)?;
        assert!((0..len).all(|k| [lo[k], mid[k], hi[k]] == want[k]));
    }

    // Every buffer a plan takes is under a line in L, at every length: L is a + b for a product and a
    // linear convolution (n for a cyclic one, the plan's length for spectra), and each line is a pair
    // of constants, `SLOPE * L / 2 + EXTRA` words. A slope counts a limb of each of two operands (and
    // is even), so operands of N limbs take `SLOPE * N + EXTRA`. They are this target's: the 30-bit
    // tier's slope is 16 on AArch64 and x86-64, 18 on WebAssembly.
    let l = a.len() + b.len();
    let under = |words: usize, slope: usize, extra: usize| words <= slope * l / 2 + extra;
    let wide = t.with_wide(Some(0));
    for t in [t, wide, Tuning::default()] {
        let product = Product::new(a.len(), b.len(), &t)?;
        assert!(under(Product::table_len(a.len(), b.len(), &t)?, Product::TABLE_SLOPE, Product::TABLE_EXTRA));
        assert!(under(product.scratch_len(), Product::SCRATCH_SLOPE, Product::SCRATCH_EXTRA));
        assert!(under(product.scratch_len(), Product::SCRATCH_TURN_SLOPE, Product::SCRATCH_TURN_EXTRA));
    }
    let (conv32, conv64) = (Convolution::cpu32(shape, &t)?, Convolution::cpu64(shape, &t)?);
    assert!(under(Convolution::table_len32(shape)?, Convolution::TABLE_SLOPE32, Convolution::TABLE_EXTRA32));
    assert!(under(conv32.scratch_len(), Convolution::SCRATCH_SLOPE32, Convolution::SCRATCH_EXTRA32));
    assert!(under(conv32.scratch_len(), Convolution::SCRATCH_TURN_SLOPE32, Convolution::SCRATCH_TURN_EXTRA32));
    assert!(under(Convolution::table_len64(shape)?, Convolution::TABLE_SLOPE64, Convolution::TABLE_EXTRA64));
    // The 60-bit scratch is three primes' side by side on the pool and two's in turn off it, as here.
    assert!(under(Convolution::cpu64(shape, &Tuning::default())?.scratch_len(), Convolution::SCRATCH_SLOPE64, Convolution::SCRATCH_EXTRA64));
    assert!(under(conv64.scratch_len(), Convolution::SCRATCH_TURN_SLOPE64, Convolution::SCRATCH_TURN_EXTRA64));
    let (plan32, plan64) = (SpectrumPlan::cpu32(l, bound, &t)?, SpectrumPlan::cpu64(l, bound, &t)?);
    assert_eq!(SpectrumPlan::lens32(l, bound)?, (SpectrumPlan::table_len32(l, bound)?, SpectrumPlan::spectrum_len32(l, bound)?));
    assert_eq!(SpectrumPlan::lens64(l, bound)?, (SpectrumPlan::table_len64(l, bound)?, SpectrumPlan::spectrum_len64(l, bound)?));
    assert!(SpectrumPlan::table_len32(l, bound)? <= SpectrumPlan::max_table_len32(l));
    assert!(plan32.spectrum_len() <= SpectrumPlan::max_spectrum_len32(l));
    assert!(SpectrumPlan::table_len64(l, bound)? <= SpectrumPlan::max_table_len64(l));
    assert!(plan64.spectrum_len() <= SpectrumPlan::max_spectrum_len64(l));
    assert!(under(SpectrumPlan::table_len32(l, bound)?, SpectrumPlan::TABLE_SLOPE32, SpectrumPlan::TABLE_EXTRA32));
    assert!(under(plan32.spectrum_len(), SpectrumPlan::SPECTRUM_SLOPE32, SpectrumPlan::SPECTRUM_EXTRA32));
    assert!(under(SpectrumPlan::table_len64(l, bound)?, SpectrumPlan::TABLE_SLOPE64, SpectrumPlan::TABLE_EXTRA64));
    assert!(under(plan64.spectrum_len(), SpectrumPlan::SPECTRUM_SLOPE64, SpectrumPlan::SPECTRUM_EXTRA64));
    println!("Lent tables: a product, a convolution and spectra on each tier, every buffer under its line");
    Ok(())
}

// K rows of N words and E more, one after another: memory of the form K N + E. Where N is a const
// generic an array's length cannot be worked out from it, but a count of rows that does not depend on
// N can be: so a plan's constants size its buffers as `SLOPE` rows (a slope counts a limb of each
// operand) and `EXTRA` words.
#[repr(C)]
struct Words<const N: usize, const K: usize, const E: usize> {
    rows: [[u64; N]; K],
    extra: [u64; E],
}

impl<const N: usize, const K: usize, const E: usize> Words<N, K, E> {
    const fn new() -> Self {
        Words { rows: [[0; N]; K], extra: [0; E] }
    }

    fn words(&mut self) -> &mut [u64] {
        // SAFETY: `repr(C)` over nothing but `u64`s, so K N + E of them with no padding, all this
        // borrow's.
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast::<u64>(), K * N + E) }
    }
}

// A caller whose memory is sized when it is compiled (BigBits' static integers): two N-limb integers'
// product with every buffer on the stack, tables and scratch by `Product`'s constants. One thread's
// preset sends nothing to the pool and no preset sends a product to a GPU (`device_from` is `None`),
// so the product takes nothing from the heap (`tests/no_heap.rs` counts).
fn on_the_stack<const N: usize>() -> Result<(), NttError> {
    let a: [u64; N] = std::array::from_fn(|i| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let b: [u64; N] = std::array::from_fn(|i| !(i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_TURN_SLOPE }, { Product::SCRATCH_TURN_EXTRA }>::new();
    let mut out = [[0u64; N]; 2];
    let product = Product::new_in(N, N, tables.words(), &Tuning::preset(1))?;
    // Scratch may be longer than `scratch_len`, and `out` than `out_len`, which is 2 N - 1: in 2 N
    // limbs the product is whole.
    product.mul(&a, &b, out.as_flattened_mut(), scratch.words());
    assert!(out.as_flattened() == schoolbook(&a, &b));
    println!("Product: {N} by {N} limbs with tables, scratch and limbs on the stack");
    Ok(())
}

// A GPU's spectra: the same calls, each spectrum in a `DeviceStorage` the caller makes of the plan
// and holds, every call on the device. The way back returns the device's first fault. Code over
// either kind of storage takes `impl SpectrumStorage`.
fn spectra_on_a_gpu() -> Result<(), NttError> {
    let (x, y) = (limbs(300, 10), limbs(200, 11));
    let len = x.len() + y.len() - 1;
    let plan = match SpectrumPlan::gpu64(len, Bound::Terms(200), &Tuning::default()) {
        Ok(plan) => plan,
        Err(NttError::NoDevice) => {
            println!("(no GPU: SpectrumPlan::gpu64 says NoDevice)");
            return Ok(());
        }
        Err(other) => return Err(other),
    };
    fn product<'a>(plan: &'a SpectrumPlan, x: &[u64], y: &[u64], [a, b, c]: [impl SpectrumStorage<'a>; 3], len: usize) -> Result<Vec<[u64; 3]>, NttError> {
        let mut sum = plan.zeroed(c);
        sum.mul_add(&plan.forward(x, a), &plan.forward(y, b));
        let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
        plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
        Ok((0..len).map(|k| [lo[k], mid[k], hi[k]]).collect())
    }
    let mut stores: [DeviceStorage; 3] = [plan.device_storage()?, plan.device_storage()?, plan.device_storage()?];
    let [a, b, c] = &mut stores;
    assert!(product(&plan, &x, &y, [a, b, c], len)? == coefficients(&x, &y, None));
    // The same function on a CPU plan's host words.
    let cpu = SpectrumPlan::cpu64(len, Bound::Terms(200), &Tuning::default())?;
    let mut words = vec![0u64; 3 * cpu.spectrum_len()];
    let mut parts = words.chunks_exact_mut(cpu.spectrum_len());
    let host = [parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap()];
    assert!(product(&cpu, &x, &y, host, len)? == coefficients(&x, &y, None));
    println!("SpectrumPlan::gpu64: a product in device storage, as on the CPU");
    Ok(())
}

// A middle product (long of 2s - 1 limbs by short of s): the coefficients from s - 3 on, at 2s + 1
// points, where what wraps lands below them.
fn middle_product() -> Result<(), NttError> {
    let s = 400;
    let (long, short) = (limbs(2 * s - 1, 6), limbs(s, 7));
    let plan = SpectrumPlan::cpu32(2 * s + 1, Bound::Terms(s as u64), &Tuning::default())?;
    let words = plan.spectrum_len();
    let (mut a, mut b, mut c) = (vec![0u64; words], vec![0u64; words], vec![0u64; words]);
    let (sl, ss) = (plan.forward(&long, &mut a), plan.forward(&short, &mut b));
    let mut sum = plan.zeroed(&mut c);
    sum.mul_add(&sl, &ss);
    let (from, len) = (s - 3, s + 2);
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    plan.invert_band(sum, from, &mut lo, &mut mid, &mut hi)?;
    let full = coefficients(&long, &short, None);
    assert!((0..len).all(|k| [lo[k], mid[k], hi[k]] == full[from + k]));
    println!("SpectrumPlan: the middle {len} coefficients of a {} by {s} product", 2 * s - 1);
    Ok(())
}

// What a plan refuses is an error at once, before any buffer.
fn refusals() {
    let t = Tuning::default();
    // Past the 30-bit tier's reach (about 9 2^21 coefficients), but not the 60-bit tier's.
    let big = Shape::Linear { a: 5 << 21, b: 5 << 21 };
    assert!(matches!(Convolution::cpu32(big, &t), Err(NttError::TooLarge { .. })));
    assert!(Convolution::cpu64(big, &t).is_ok());
    // 27 2^k is a size of only two of the pool's primes, so no cyclic convolution there.
    assert!(matches!(Convolution::cpu32(Shape::Cyclic { n: 27 << 4 }, &t), Err(NttError::NotASize { .. })));
    // Past both tiers; and every error says what it is.
    let past = Product::new(1 << 60, 1 << 60, &t).unwrap_err();
    println!("past both tiers: {past}");
}

// Built with `files`: the same product, square and convolution from files past memory. A file is
// its words, little-endian; each call maps its files, and makes and removes its scratch file.
#[cfg(feature = "files")]
fn files(a: &[u64], b: &[u64]) -> Result<(), NttError> {
    use std::path::Path;
    let dir = std::env::temp_dir().join(format!("bigbits-ntt-tour-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let write = |path: &Path, words: &[u64]| std::fs::write(path, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let read = |path: &Path| -> std::io::Result<Vec<u64>> {
        Ok(std::fs::read(path)?.as_chunks::<8>().0.iter().map(|&word| u64::from_le_bytes(word)).collect())
    };
    let (pa, pb, out, scratch) = (dir.join("a"), dir.join("b"), dir.join("out"), dir.join("scratch"));
    write(&pa, a)?;
    write(&pb, b)?;
    let t = Tuning::default();
    Product::mul_files(&pa, &pb, &out, &scratch, &t)?;
    assert!(read(&out)? == schoolbook(a, b));
    std::fs::remove_file(&out)?;
    Product::sqr_files(&pa, &out, &scratch, &t)?;
    assert!(read(&out)? == schoolbook(a, a));
    std::fs::remove_file(&out)?;
    // A convolution's file is its lo, then its mid, then its hi; the inputs must be its shape's.
    let conv = Convolution::cpu64(Shape::Linear { a: a.len(), b: b.len() }, &t)?;
    conv.mul_files(&pa, &pb, &out, &scratch)?;
    let (words, len) = (read(&out)?, conv.len());
    assert!(coefficients(a, b, None).iter().enumerate().all(|(k, c)| *c == [words[k], words[len + k], words[2 * len + k]]));
    std::fs::remove_dir_all(&dir)?;
    println!("files: a product, a square and a convolution, each from files and into one");
    Ok(())
}

// A convolution's coefficients by its own call, a coefficient a row.
fn convolved(conv: &Convolution, a: &[u64], b: &[u64]) -> Result<Vec<[u64; 3]>, NttError> {
    let len = conv.len();
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    conv.mul(a, b, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()])?;
    Ok((0..len).map(|k| [lo[k], mid[k], hi[k]]).collect())
}

// Each coefficient of a b by schoolbook (mod z^n - 1 where given), in three limbs.
fn coefficients(a: &[u64], b: &[u64], cyclic: Option<usize>) -> Vec<[u64; 3]> {
    let len = cyclic.unwrap_or(a.len() + b.len() - 1);
    let mut c = vec![[0u64; 3]; len];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let k = cyclic.map_or(i + j, |n| (i + j) % n);
            let xy = x as u128 * y as u128;
            c[k] = add192(c[k], [xy as u64, (xy >> 64) as u64, 0]);
        }
    }
    c
}

// The product of a and b by schoolbook, `a.len() + b.len()` limbs.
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

fn add192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let (l0, c0) = a[0].overflowing_add(b[0]);
    let (l1, c1) = a[1].overflowing_add(b[1]);
    let (l1, c2) = l1.overflowing_add(c0 as u64);
    [l0, l1, a[2].wrapping_add(b[2]).wrapping_add((c1 | c2) as u64)]
}

fn neg192(a: [u64; 3]) -> [u64; 3] {
    add192(a.map(|limb| !limb), [1, 0, 0])
}

fn shl192(a: [u64; 3], k: u32) -> [u64; 3] {
    [a[0] << k, a[1] << k | a[0] >> (64 - k), a[2] << k | a[1] >> (64 - k)]
}

// Limbs of any value, all ones first: splitmix64 from a seed.
fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    (0..len).map(|i| if i < 3 { u64::MAX } else { next() }).collect()
}
