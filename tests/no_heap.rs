//! A plan on lent tables takes nothing from the heap: every level of the API and both tiers, off the
//! pool, as a caller with only the stack calls it. Through the public names alone, and in a binary of
//! its own, because the count is the process's allocator's.
//!
//! A build with `std`'s: what a lent plan gives is held here to the plans on the process's tables.
//! (`tests/no_std.rs` is the build without it.)
#![cfg(feature = "std")]

use bigbits_ntt::{Bound, Convolution, Product, Shape, Sign, SpectrumPlan, Tuning};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

// The system's allocator, counting each thread's calls for memory.
struct Counting;

thread_local! {
    // Made when the thread is, with nothing to drop: reading it allocates nothing.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

// SAFETY: every call is the system allocator's own.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

// How often `work` asked for memory, on this thread.
fn allocations(work: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    work();
    ALLOCATIONS.with(Cell::get) - before
}

// What a buffer the crate fills holds before the call, and what a table holds before it is built.
const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;

// One thread's preset on each tier: the pool is never touched and nothing goes to a GPU.
fn tiers() -> [Tuning; 2] {
    [Tuning::preset(1).with_wide(None), Tuning::preset(1).with_wide(Some(0))]
}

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

// Operands to 2^14 limbs, where the crate's speed is judged, and small ones.
const SHAPES: [(usize, usize); 6] = [(1, 1), (9, 40), (300, 700), (2000, 2100), (5000, 5003), (1 << 14, 1 << 14)];

#[test]
fn the_count_sees_an_allocation() {
    assert!(allocations(|| drop(std::hint::black_box(Vec::<u64>::with_capacity(100)))) > 0);
    assert_eq!(
        allocations(|| {
            std::hint::black_box([0u64; 100]);
        }),
        0
    );
    // A plan on the process's tables builds them: a size no other test here has.
    let (a, mut out) = (limbs(3 << 9, 1), vec![0u64; 3 << 10]);
    for tuning in tiers() {
        let mut scratch = vec![0u64; Product::new(3 << 9, 3 << 9, &tuning).unwrap().scratch_len()];
        let made = allocations(|| {
            Product::new(3 << 9, 3 << 9, &tuning).unwrap().sqr(&a, &mut out, &mut scratch);
        });
        assert!(made > 0, "{tuning:?}");
    }
}

#[test]
fn products_on_lent_tables_take_no_heap() {
    for (la, lb) in SHAPES {
        let (a, b) = (limbs(la, 3), limbs(lb, 5));
        for tuning in tiers() {
            let cached = Product::new(la, lb, &tuning).unwrap();
            let (mut want, mut want_sq) = (vec![DIRTY; la + lb], vec![DIRTY; 2 * la]);
            let mut scratch = vec![DIRTY; cached.scratch_len().max(Product::new(la, la, &tuning).unwrap().scratch_len())];
            cached.mul(&a, &b, &mut want, &mut scratch);
            Product::new(la, la, &tuning).unwrap().sqr(&a, &mut want_sq, &mut scratch);
            let want_top = want_sq.pop().unwrap();
            // Shorter operands, which the plan made for these takes too: on plans made for them.
            let (sa, sb) = (la - la / 3, lb - lb / 4);
            let (mut want_short, mut want_short_sq) = (vec![DIRTY; sa + sb], vec![DIRTY; 2 * sa]);
            Product::new(sa, sb, &tuning).unwrap().mul(&a[..sa], &b[..sb], &mut want_short, &mut scratch);
            Product::new(sa, sa, &tuning).unwrap().sqr(&a[..sa], &mut want_short_sq, &mut scratch);

            let mut tables = vec![DIRTY; Product::table_len(la, lb, &tuning).unwrap().max(Product::table_len(la, la, &tuning).unwrap())];
            // The product whole, and the square in its least limbs, its top limb returned.
            let (mut got, mut got_sq, mut got_top) = (vec![DIRTY; la + lb], vec![DIRTY; 2 * la - 1], DIRTY);
            let (mut got_short, mut got_short_sq, mut took) = (vec![DIRTY; sa + sb], vec![DIRTY; 2 * sa], false);
            let made = allocations(|| {
                let (tbl, scr) = Product::lens(la, lb, &tuning).unwrap();
                assert_eq!((tbl, scr), (Product::table_len(la, lb, &tuning).unwrap(), Product::scratch_len_for(la, lb, &tuning).unwrap()));
                let product = Product::new_in(la, lb, &mut tables, &tuning).unwrap();
                assert_eq!(product.scratch_len(), scr);
                product.mul(&a, &b, &mut got, &mut scratch[..scr]);
                // The same plan and tables on the shorter operands, and on the shorter one squared.
                took = product.takes(sa, sb) && product.takes(sa, sa);
                product.mul(&a[..sa], &b[..sb], &mut got_short, &mut scratch[..scr]);
                product.sqr(&a[..sa], &mut got_short_sq, &mut scratch[..product.sqr_scratch_len()]);
                let square = Product::new_in(la, la, &mut tables, &tuning).unwrap();
                got_top = square.sqr(&a, &mut got_sq, &mut scratch[..square.sqr_scratch_len()]);
            });
            assert_eq!(made, 0, "a product of {la} by {lb} limbs on lent tables allocated, {tuning:?}");
            assert!(got == want && (got_sq, got_top) == (want_sq, want_top) && got.iter().any(|&limb| limb != DIRTY), "{la} by {lb} limbs, {tuning:?}");
            assert!(took && got_short == want_short && got_short_sq == want_short_sq, "{sa} by {sb} limbs on a plan made for {la} by {lb}, {tuning:?}");
        }
    }
}

#[test]
fn chunked_products_on_lent_tables_take_no_heap() {
    for (la, lb, force) in [(3_072usize, 256usize, true), (18_000, 512, false)] {
        let (a, b) = (limbs(la, 29), limbs(lb, 31));
        for base in tiers() {
            let tuning = if force { base.with_chunk_from(Some(0)) } else { base };
            let direct_tuning = base.with_chunk_from(None);
            let direct = Product::new(la, lb, &direct_tuning).unwrap();
            let (mut want, mut want_sq) = (vec![DIRTY; la + lb], vec![DIRTY; 2 * lb]);
            let mut direct_scratch = vec![DIRTY; direct.scratch_len().max(Product::new(lb, lb, &direct_tuning).unwrap().scratch_len())];
            direct.mul(&a, &b, &mut want, &mut direct_scratch);
            Product::new(lb, lb, &direct_tuning).unwrap().sqr(&b, &mut want_sq, &mut direct_scratch);
            let want_top = *want.last().unwrap();

            let (sa, sb) = (la - la / 3, lb - lb / 4);
            let (mut want_short, mut want_short_sq) = (vec![DIRTY; sa + sb], vec![DIRTY; 2 * sb]);
            Product::new(sa, sb, &direct_tuning).unwrap().mul(&a[..sa], &b[..sb], &mut want_short, &mut direct_scratch);
            Product::new(sb, sb, &direct_tuning).unwrap().sqr(&b[..sb], &mut want_short_sq, &mut direct_scratch);

            let (tbl, scr) = Product::lens(la, lb, &tuning).unwrap();
            // Confirm chunking actually engaged and stayed strictly inside linear bounds.
            assert!(scr < direct.scratch_len(), "expected chunked scratch < direct for ({la}, {lb}) under {tuning:?}");
            assert!(tbl <= Product::TABLE_SLOPE * (la + lb) / 2 + Product::TABLE_EXTRA);
            assert!(scr <= Product::SCRATCH_TURN_SLOPE * (la + lb) / 2 + Product::SCRATCH_TURN_EXTRA);

            let mut tables = vec![DIRTY; tbl];
            let mut scratch = vec![DIRTY; scr];
            let (mut got, mut got_least, mut got_top) = (vec![DIRTY; la + lb], vec![DIRTY; la + lb - 1], DIRTY);
            let (mut got_short, mut got_swap, mut got_sq, mut got_short_sq, mut took) =
                (vec![DIRTY; sa + sb], vec![DIRTY; sa + sb], vec![DIRTY; 2 * lb], vec![DIRTY; 2 * sb], false);
            let made = allocations(|| {
                let (t2, s2) = Product::lens(la, lb, &tuning).unwrap();
                assert_eq!((t2, s2), (tbl, scr));
                let product = Product::new_in(la, lb, &mut tables, &tuning).unwrap();
                assert_eq!(product.scratch_len(), scr);
                assert_eq!(product.mul(&a, &b, &mut got, &mut scratch), 0);
                got_top = product.mul(&a, &b, &mut got_least, &mut scratch);
                took = product.takes(sa, sb) && product.takes(sb, sa) && product.takes(lb, lb) && product.takes(sb, sb);
                product.mul(&a[..sa], &b[..sb], &mut got_short, &mut scratch);
                product.mul(&b[..sb], &a[..sa], &mut got_swap, &mut scratch);
                product.sqr(&b, &mut got_sq, &mut scratch[..product.sqr_scratch_len()]);
                product.sqr(&b[..sb], &mut got_short_sq, &mut scratch[..product.sqr_scratch_len()]);
            });
            assert_eq!(made, 0, "chunked product ({la}, {lb}) on lent tables allocated, {tuning:?}");
            assert!(got == want && got_least == want[..la + lb - 1] && got_top == want_top, "chunked ({la}, {lb}), {tuning:?}");
            assert!(took && got_short == want_short && got_swap == want_short && got_sq == want_sq && got_short_sq == want_short_sq, "chunked reuse ({la}, {lb}), {tuning:?}");
        }
    }
    // Pure sizing queries (`table_len`, `scratch_len_for`, `lens`) must NEVER touch or initialize
    // rayon's global thread pool (nor allocate on the heap), even for multi-thread pooled presets!
    for pooled in [Tuning::preset(2), Tuning::preset(4), Tuning::preset(8), Tuning::preset(4).with_wide(Some(0))] {
        let made = allocations(|| {
            let (t1, s1) = Product::lens(65_536, 4_096, &pooled).unwrap();
            let t2 = Product::table_len(65_536, 4_096, &pooled).unwrap();
            let s2 = Product::scratch_len_for(65_536, 4_096, &pooled).unwrap();
            assert_eq!((t1, s1), (t2, s2));
            assert!(t1 <= Product::TABLE_SLOPE * (65_536 + 4_096) / 2 + Product::TABLE_EXTRA);
            assert!(s1 <= Product::SCRATCH_SLOPE * (65_536 + 4_096) / 2 + Product::SCRATCH_EXTRA);
        });
        assert_eq!(made, 0, "Product::lens/table_len/scratch_len_for allocated or touched rayon under {pooled:?}");
    }
}

// A convolution and a square on `conv`, into `out` (six runs of its length).
fn convolve(conv: &Convolution, x: &[u64], y: &[u64], out: &mut [u64], scratch: &mut [u64]) {
    let mut runs = out.chunks_exact_mut(conv.len());
    let mut next = || runs.next().unwrap();
    conv.mul(x, y, next(), next(), next(), &mut scratch[..conv.scratch_len()]).unwrap();
    conv.sqr(x, next(), next(), next(), &mut scratch[..conv.sqr_scratch_len()]).unwrap();
}

#[test]
fn convolutions_on_lent_tables_take_no_heap() {
    let tuning = Tuning::preset(1);
    for (la, lb) in SHAPES {
        let (x, y) = (limbs(la, 7), limbs(lb, 11));
        for pool in [true, false] {
            let cyclic = if pool { Convolution::cyclic_len32(la.max(lb)) } else { Convolution::cyclic_len64(la.max(lb)) }.unwrap();
            // A square of x is as long as x by x, so the linear shape is the square's.
            for shape in [Shape::Linear { a: la, b: la }, Shape::Cyclic { n: cyclic }] {
                let y = if matches!(shape, Shape::Linear { .. }) { &limbs(la, 11) } else { &y };
                let cached = if pool { Convolution::cpu32(shape, &tuning) } else { Convolution::cpu64(shape, &tuning) }.unwrap();
                let (mut want, mut got) = (vec![DIRTY; 6 * cached.len()], vec![DIRTY; 6 * cached.len()]);
                let mut scratch = vec![DIRTY; cached.scratch_len()];
                convolve(&cached, &x, y, &mut want, &mut scratch);

                let mut tables = vec![DIRTY; if pool { Convolution::table_len32(shape) } else { Convolution::table_len64(shape) }.unwrap()];
                let made = allocations(|| {
                    let lent = if pool { Convolution::cpu32_in(shape, &mut tables, &tuning) } else { Convolution::cpu64_in(shape, &mut tables, &tuning) }.unwrap();
                    convolve(&lent, &x, y, &mut got, &mut scratch);
                });
                assert_eq!(made, 0, "{shape:?} on lent tables allocated, on the {} primes", if pool { "pool's" } else { "60-bit" });
                assert!(got == want && got.iter().any(|&limb| limb != DIRTY), "{shape:?}");
            }
        }
    }
}

// Everything a spectrum plan does, on `plan`: a sum of a plain and a shifted, subtracted term (one
// at a time and fused); a product of two spectra; a square, read as a band. Spectra in `store`
// (three of them), the coefficients into `out` (twelve runs of the plan's length).
fn spectra(plan: &SpectrumPlan, x: &[u64], y: &[u64], store: &mut [u64], out: &mut [u64]) {
    let len = plan.len();
    let mut stores = store.chunks_exact_mut(plan.spectrum_len());
    let (of_x, of_y, third) = (stores.next().unwrap(), stores.next().unwrap(), stores.next().unwrap());
    let mut runs = out.chunks_exact_mut(len);
    let mut next = || runs.next().unwrap();
    let (fx, fy) = (plan.forward(x, of_x), plan.forward(y, of_y));

    let mut sum = plan.zeroed(&mut *third);
    sum.mul_add(&fx, &fy);
    sum.mul_add_shifted(&fx, &fy, 64 * 3 + 5, Sign::Minus);
    plan.invert(sum, next(), next(), next()).unwrap();

    let mut fused = plan.zeroed(&mut *third);
    fused.mul_add_terms(&[(&fx, &fy, 0, Sign::Plus), (&fx, &fy, 64 * 3 + 5, Sign::Minus)]);
    assert!(fused.error().is_none());
    plan.invert(fused, next(), next(), next()).unwrap();

    // Unshifted `mul_add_terms` fast path (`on_plain`) and `scope` with outer/inner interop.
    plan.scope(3, |scoped| {
        let mut plain = scoped.zeroed(&mut *third);
        plain.mul_add_terms(&[(&fx, &fy, 0, Sign::Plus), (&fx, &fy, 5, Sign::Minus)]);
        assert!(plain.error().is_none());
        scoped.invert(plain, next(), next(), next()).unwrap();
    });

    let mut both = plan.forward(x, &mut *third);
    both.mul_assign(&fy);
    plan.invert(both, next(), next(), next()).unwrap();

    let mut square = plan.forward(x, &mut *third);
    square.square();
    plan.invert_band(square, 2, &mut next()[..len - 2], &mut next()[..len - 2], &mut next()[..len - 2]).unwrap();
}

#[test]
fn spectra_on_lent_tables_take_no_heap() {
    let tuning = Tuning::preset(1);
    let bound = Bound::Signed(170);
    for (la, lb) in SHAPES {
        let (x, y) = (limbs(la, 13), limbs(lb, 17));
        // Room for x y three limbs up, and for x squared (x is the shorter).
        let len = la + lb + 3;
        for pool in [true, false] {
            let cached = if pool { SpectrumPlan::cpu32(len, bound, &tuning) } else { SpectrumPlan::cpu64(len, bound, &tuning) }.unwrap();
            let mut store = vec![DIRTY; 3 * cached.spectrum_len()];
            let (mut want, mut got) = (vec![DIRTY; 15 * len], vec![DIRTY; 15 * len]);
            spectra(&cached, &x, &y, &mut store, &mut want);

            let mut tables = vec![DIRTY; if pool { SpectrumPlan::table_len32(len, bound) } else { SpectrumPlan::table_len64(len, bound) }.unwrap()];
            store.fill(DIRTY);
            let made = allocations(|| {
                let (tbl, sp) = if pool { SpectrumPlan::lens32(len, bound) } else { SpectrumPlan::lens64(len, bound) }.unwrap();
                let sp2 = if pool { SpectrumPlan::spectrum_len32(len, bound) } else { SpectrumPlan::spectrum_len64(len, bound) }.unwrap();
                assert_eq!(sp, sp2);
                if pool {
                    assert!(tbl <= SpectrumPlan::max_table_len32(len) && sp <= SpectrumPlan::max_spectrum_len32(len));
                } else {
                    assert!(tbl <= SpectrumPlan::max_table_len64(len) && sp <= SpectrumPlan::max_spectrum_len64(len));
                }
                let lent = if pool { SpectrumPlan::cpu32_in(len, bound, &mut tables, &tuning) } else { SpectrumPlan::cpu64_in(len, bound, &mut tables, &tuning) }.unwrap();
                assert_eq!(lent.spectrum_len(), sp);
                spectra(&lent, &x, &y, &mut store, &mut got);
            });
            assert_eq!(made, 0, "spectra of {len} coefficients on lent tables allocated, on the {} primes", if pool { "pool's" } else { "60-bit" });
            assert!(got == want && got.iter().any(|&limb| limb != DIRTY), "spectra of {len} coefficients");
        }
    }
}

// K rows of N words and E more, one after another: memory of the form K N + E, which is what a caller
// whose sizes are const generics can have on the stack (an array's length cannot be worked out from N,
// but a count of rows that does not depend on it can be).
#[repr(C)]
struct Words<const N: usize, const K: usize, const E: usize> {
    rows: [[u64; N]; K],
    extra: [u64; E],
}

impl<const N: usize, const K: usize, const E: usize> Words<N, K, E> {
    const fn new() -> Self {
        Words { rows: [[DIRTY; N]; K], extra: [DIRTY; E] }
    }

    fn words(&mut self) -> &mut [u64] {
        // SAFETY: `repr(C)` over nothing but `u64`s, so K N + E of them with no padding, all this
        // borrow's.
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast::<u64>(), K * N + E) }
    }
}

// The product of two N-limb integers with everything on the stack, sized by `Product`'s constants
// (a slope is the rows of N words: it counts a limb of each operand): its limbs, and how often it
// asked for memory.
fn product_on_the_stack<const N: usize>(a: &[u64; N], b: &[u64; N], tuning: &Tuning) -> ([[u64; N]; 2], [[u64; N]; 2], usize) {
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_TURN_SLOPE }, { Product::SCRATCH_TURN_EXTRA }>::new();
    let mut out = [[DIRTY; N]; 2];
    let mut sq = [[DIRTY; N]; 2];
    let made = allocations(|| {
        let product = Product::new_in(N, N, tables.words(), tuning).unwrap();
        assert!(product.sqr_scratch_len() <= product.scratch_len());
        if N >= 7 {
            assert!(product.sqr_scratch_len() < product.scratch_len());
        }
        product.mul(a, b, out.as_flattened_mut(), scratch.words());
        product.sqr(a, sq.as_flattened_mut(), &mut scratch.words()[..product.sqr_scratch_len()]);
    });
    (out, sq, made)
}

// The same through a `Convolution` of the pool's primes: the coefficients' low words.
fn convolution_on_the_stack<const N: usize>(x: &[u64; N], y: &[u64; N], tuning: &Tuning) -> ([[u64; N]; 2], usize) {
    let mut tables = Words::<N, { Convolution::TABLE_SLOPE32 }, { Convolution::TABLE_EXTRA32 }>::new();
    let mut scratch = Words::<N, { Convolution::SCRATCH_TURN_SLOPE32 }, { Convolution::SCRATCH_TURN_EXTRA32 }>::new();
    let (mut lo, mut mid, mut hi) = ([[DIRTY; N]; 2], [[DIRTY; N]; 2], [[DIRTY; N]; 2]);
    let made = allocations(|| {
        let conv = Convolution::cpu32_in(Shape::Linear { a: N, b: N }, tables.words(), tuning).unwrap();
        let len = conv.len();
        assert!(conv.sqr_scratch_len() <= conv.scratch_len());
        conv.sqr(x, &mut lo.as_flattened_mut()[..len], &mut mid.as_flattened_mut()[..len], &mut hi.as_flattened_mut()[..len], &mut scratch.words()[..conv.sqr_scratch_len()]).unwrap();
        conv.mul(x, y, &mut lo.as_flattened_mut()[..len], &mut mid.as_flattened_mut()[..len], &mut hi.as_flattened_mut()[..len], scratch.words()).unwrap();
    });
    (lo, made)
}

// And through spectra of the 60-bit primes, of 2 N coefficients, with the primes in turn.
fn spectra_on_the_stack<const N: usize>(x: &[u64; N], y: &[u64; N], tuning: &Tuning) -> ([[u64; N]; 2], usize) {
    let mut tables = Words::<N, { SpectrumPlan::TABLE_SLOPE64 }, { SpectrumPlan::TABLE_EXTRA64 }>::new();
    let mut of_x = Words::<N, { SpectrumPlan::SPECTRUM_SLOPE64 }, { SpectrumPlan::SPECTRUM_EXTRA64 }>::new();
    let mut of_y = Words::<N, { SpectrumPlan::SPECTRUM_SLOPE64 }, { SpectrumPlan::SPECTRUM_EXTRA64 }>::new();
    let (mut lo, mut mid, mut hi) = ([[DIRTY; N]; 2], [[DIRTY; N]; 2], [[DIRTY; N]; 2]);
    let made = allocations(|| {
        let plan = SpectrumPlan::cpu64_in(2 * N, Bound::Terms(N as u64), tables.words(), tuning).unwrap();
        let fy = plan.forward(y, of_y.words());
        let mut product = plan.forward(x, of_x.words());
        product.mul_assign(&fy);
        plan.invert(product, lo.as_flattened_mut(), mid.as_flattened_mut(), hi.as_flattened_mut()).unwrap();
    });
    (lo, made)
}

fn on_the_stack<const N: usize>() {
    let (a, b): ([u64; N], [u64; N]) = (limbs(N, 19).try_into().unwrap(), limbs(N, 23).try_into().unwrap());
    let mut low = Vec::new();
    for tuning in tiers() {
        let cached = Product::new(N, N, &tuning).unwrap();
        let (mut want, mut want_sq) = (vec![DIRTY; 2 * N], vec![DIRTY; 2 * N]);
        cached.mul(&a, &b, &mut want, &mut vec![DIRTY; cached.scratch_len()]);
        cached.sqr(&a, &mut want_sq, &mut vec![DIRTY; cached.sqr_scratch_len()]);
        let (got, got_sq, made) = product_on_the_stack(&a, &b, &tuning);
        assert_eq!(made, 0, "a product of {N} limbs on the stack allocated, {tuning:?}");
        assert!(got.as_flattened() == want && got_sq.as_flattened() == want_sq, "a product of {N} limbs on the stack, {tuning:?}");
        // A coefficient's low word is the same on either tier.
        let conv = Convolution::cpu64(Shape::Linear { a: N, b: N }, &tuning).unwrap();
        let (mut lo, mut mid, mut hi) = (vec![DIRTY; 2 * N - 1], vec![DIRTY; 2 * N - 1], vec![DIRTY; 2 * N - 1]);
        conv.mul(&a, &b, &mut lo, &mut mid, &mut hi, &mut vec![DIRTY; conv.scratch_len()]).unwrap();
        low = lo;
    }
    let tuning = Tuning::preset(1);
    let (got, made) = convolution_on_the_stack(&a, &b, &tuning);
    assert_eq!(made, 0, "a convolution of {N} points on the stack allocated");
    assert!(got.as_flattened()[..2 * N - 1] == low, "a convolution of {N} points on the stack");
    let (got, made) = spectra_on_the_stack(&a, &b, &tuning);
    assert_eq!(made, 0, "spectra of {N} points on the stack allocated");
    assert!(got.as_flattened()[..2 * N - 1] == low && got[1][N - 1] == 0, "spectra of {N} points on the stack");
}

// As a caller whose memory is sized when it is compiled calls it: N a const generic, every buffer
// K N + E words by the plans' constants.
#[test]
fn plans_sized_by_their_constants_run_on_the_stack() {
    on_the_stack::<1>();
    on_the_stack::<7>();
    on_the_stack::<64>();
    on_the_stack::<1000>();
}
