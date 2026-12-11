//! One prime's cyclic convolution (forward transforms, a pointwise product, one backward), and a
//! whole product, which chooses its tier.
use super::crt::{Carry, ScaledCrt32, ScaledCrt64, CRT32, CRT64};
use super::field::{
    as_points, by_arch, limb_residue, load_residue, on_lanes64, with_ntt_prime, Flag, Kernel64, Lanes, Lanes64, Modulus,
    NTTPrime32, NTTPrime64, NTTPrimeFn, Off, Red, Reduce, Q1, Q2, Q3,
};
use super::size::{
    cyclic32, cyclic64, least_cyclic32, least_cyclic64, ntt_size64, ntt_sizes32, size64_holding, sizes32_holding, Bound, NttError,
    NttSizes, NttTooLarge, MODULUS64, NTT_MAX_PRIMES, POINTS32, TABLE_POINTS64, TURN_POINTS64,
};
use super::transform::{core_halves, each_stretch, fills64, loaded_under, pool_grain, stretches, transform32_on, transform64, transform64_of, under, Shared};
use super::twiddles::{lend32, lend64, validate_ntt32, validate_ntt64, with_tables32, with_tables64, Lent, LentTables32, LentTables64, NTTBackward, NTTForward, NTTTwidles32, NTTTwidles64};
use super::{gpu_here, join, join_if, placed, reaches, Device, Tuning};

// Residues of limbs [from, to), limb j at slot `last - j`.
#[inline(always)]
unsafe fn load_range<V: Lanes, P: NTTPrime32>(src: *const u64, last: *mut u32, (from, to): (usize, usize)) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let mut j = from;
    while j < to {
        let (lo, hi) = V::load_limbs(src.add(j));
        let residue = load_residue::<V, P>(lo, hi, &m);
        residue.reverse().store(last.sub(j + V::N - 1));
        j += V::N;
    }
}

// Limb 0 at slot 0, zeros where no limb lands; returns the other limbs.
#[inline(always)]
pub(crate) fn load_head<'a, P: NTTPrime32>(src: &'a [u64], dst: &mut [u32]) -> &'a [u64] {
    let n = dst.len();
    debug_assert!(src.len() <= n);
    let Some((&first, rest)) = src.split_first() else {
        dst.fill(0);
        return src;
    };
    dst[0] = limb_residue::<P>(first);
    dst[1..n - rest.len()].fill(0);
    rest
}

#[inline(always)]
pub(crate) unsafe fn load_stretch_on<V: Lanes, P: NTTPrime32>(rest: &[u64], last: Shared, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    load_range::<V, P>(rest.as_ptr(), last.0, (from, whole));
    load_range::<u32, P>(rest.as_ptr(), last.0, (whole, to));
}

by_arch!(fn load_stretch<P: NTTPrime32>(rest: &[u64], last: Shared, from: usize, to: usize) => load_stretch_on);

// Residues in [0, 2p), limb j at slot (n - j) mod n: one root serves both directions.
#[inline(always)]
pub(crate) fn load32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], grain: usize) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: each limb has its own slot.
        let last = Shared(unsafe { dst.as_mut_ptr().add(dst.len() - 1) });
        stretches(rest.len(), grain, &|from, to| load_stretch::<P>(rest, last, from, to));
    }
}

// a[i] = a[i] b[i] / 2^32, wide (narrow where N).
#[inline(always)]
unsafe fn pointwise_range<V: Lanes, P: NTTPrime32, N: Flag>(a: *mut u32, b: *const u32, (from, to): (usize, usize)) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let p_inv = V::splat(P::P_INV.wrapping_neg());
    let mut i = from;
    while i < to {
        let prod = Red::pointwise(V::load(a.add(i)), V::load(b.add(i)), p_inv, &m);
        if N::ON { Red::fold(prod, &m) } else { prod }.store(a.add(i));
        i += V::N;
    }
}

#[inline(always)]
pub(crate) unsafe fn pointwise_stretch_on<V: Lanes, P: NTTPrime32, N: Flag>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) {
    let b = b.map_or(a.0 as *const u32, |b| b.as_ptr());
    let whole = to - (to - from) % V::N;
    pointwise_range::<V, P, N>(a.0, b, (from, whole));
    pointwise_range::<u32, P, N>(a.0, b, (whole, to));
}

by_arch!(fn pointwise_stretch<P: NTTPrime32, N: Flag>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) => pointwise_stretch_on);

// Out of line, so a convolution stays small enough to inline.
#[inline(never)]
pub(crate) fn pointwise32<P: NTTPrime32, N: Flag>(a: &mut [u32], b: Option<&[u32]>, grain: usize) {
    debug_assert!(b.is_none_or(|b| b.len() >= a.len()));
    let x = Shared(a.as_mut_ptr());
    stretches(a.len(), grain, &|from, to| pointwise_stretch::<P, N>(x, b, from, to));
}

// Load fused with the widest layer: the lower half is zero but point 0, so the butterfly is (0, y) ->
// (y, -y w^j). Limb i sits at j = h - 1 - i.
#[inline(always)]
unsafe fn load_top_range<V: Lanes, P: NTTPrime32>(
    rest: *const u64,
    dst: *mut u32,
    h: usize,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let mut i = from;
    while i < to {
        let (lo, hi) = V::load_limbs(rest.add(i));
        let y = load_residue::<V, P>(lo, hi, &m).reverse();
        let j = h - i - V::N;
        let (t, tp) = (V::load(w.add(h + j)), V::load(wp.add(h + j)));
        y.store(dst.add(j));
        Red::mul_diff(V::splat(0), y, t, tp, &m).store(dst.add(h + j));
        i += V::N;
    }
}

// Points 0 and h and the zeros; returns limbs 1 to h - 1.
#[inline(always)]
pub(crate) fn load_top_head<'a, P: NTTPrime32>(src: &'a [u64], dst: &mut [u32], w: &[u32], wp: &[u32]) -> &'a [u64] {
    let h = dst.len() / 2;
    debug_assert!(dst.len().is_power_of_two() && h >= 1 && w.len() >= 2 * h && wp.len() >= 2 * h);
    debug_assert!(!src.is_empty() && src.len() - 1 <= h);
    let m = Modulus::<u32>::new::<P>();
    let first = limb_residue::<P>(src[0]);
    let far = if src.len() - 1 == h { limb_residue::<P>(src[h]) } else { 0 };
    dst[0] = Red::fold(Red::add(first, far, &m), &m);
    dst[h] = Red::mul_diff(first, far, w[h], wp[h], &m);
    let rest = &src[1..src.len().min(h)];
    dst[1..h - rest.len()].fill(0);
    dst[h + 1..2 * h - rest.len()].fill(0);
    rest
}

#[inline(always)]
pub(crate) unsafe fn load_top_stretch_on<V: Lanes, P: NTTPrime32>(
    rest: &[u64],
    dst: Shared,
    h: usize,
    w: &[u32],
    wp: &[u32],
    from: usize,
    to: usize,
) {
    let whole = to - (to - from) % V::N;
    let tw = (w.as_ptr(), wp.as_ptr());
    load_top_range::<V, P>(rest.as_ptr(), dst.0, h, tw, (from, whole));
    load_top_range::<u32, P>(rest.as_ptr(), dst.0, h, tw, (whole, to));
}

by_arch!(fn load_top_stretch<P: NTTPrime32>(rest: &[u64], dst: Shared, h: usize, w: &[u32], wp: &[u32], from: usize, to: usize) => load_top_stretch_on);

#[inline(always)]
pub(crate) fn load_top<P: NTTPrime32>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32], grain: usize) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    stretches(rest.len(), grain, &|from, to| load_top_stretch::<P>(rest, dst, h, w, wp, from, to));
}

pub(crate) fn forward32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = dst.len();
    let fused = reaches(tuning.load_top_from, n)
        && n.is_power_of_two()
        && !src.is_empty()
        && src.len() - 1 <= n / 2;
    let grain = pool_grain(n, tuning);
    if !fused {
        load32::<P>(src, dst, grain);
        return transform32_on::<P, NTTForward>(dst, tw, tuning);
    }
    let (w, wp) = tw.core();
    load_top::<P>(src, dst, w, wp, grain);
    core_halves::<P>(dst, w, wp, tuning);
}

/// The cyclic convolution of `a_buf` and `b_buf` mod P at `res.len()` points, into `res`: each
/// coefficient times that size over 2^32, in [0, 4p), in order. `buf_scratch` holds as many points,
/// for the second operand. Its work for `Tuning::pool_from` is three times its points.
#[inline]
pub fn ntt_convolution32<P: NTTPrime32>(
    a_buf: &[u64],
    b_buf: &[u64],
    res: &mut [u32],
    tw: &impl NTTTwidles32<P>,
    buf_scratch: &mut [u32],
    tuning: &Tuning,
) {
    let n = res.len();
    assert!(a_buf.len() <= n && b_buf.len() <= n, "a convolution of {n} points was given {} and {} limbs", a_buf.len(), b_buf.len());
    assert!(buf_scratch.len() >= n, "a convolution of {n} points takes {n} scratch words and was given {}", buf_scratch.len());
    if n == 0 {
        return;
    }
    validate_ntt32::<P>(n, tw);
    placed(tuning.pool_from, n.saturating_mul(3), tuning, |tuning| convolution32::<P>(a_buf, Some(b_buf), res, tw, buf_scratch, tuning))
}

/// `ntt_convolution32` of `buf` with itself, on one forward transform (work: twice its points).
#[inline]
pub fn ntt_sqr_convolution32<P: NTTPrime32>(buf: &[u64], res: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = res.len();
    assert!(buf.len() <= n, "a square convolution of {n} points was given {} limbs", buf.len());
    if n == 0 {
        return;
    }
    validate_ntt32::<P>(n, tw);
    placed(tuning.pool_from, n.saturating_mul(2), tuning, |tuning| convolution32::<P>(buf, None, res, tw, &mut [], tuning))
}

// a times b, or a squared.
#[inline(always)]
fn convolution32<P: NTTPrime32>(a: &[u64], b: Option<&[u64]>, res: &mut [u32], tw: &impl NTTTwidles32<P>, scratch: &mut [u32], tuning: &Tuning) {
    let n = res.len();
    let second = if let Some(b) = b {
        debug_assert!(scratch.len() >= n);
        let second = &mut scratch[..n];
        join_if(tuning.on_pool, || forward32::<P>(a, res, tw, tuning), || forward32::<P>(b, second, tw, tuning));
        Some(&*second)
    } else {
        forward32::<P>(a, res, tw, tuning);
        None
    };
    pointwise32::<P, Off>(res, second, pool_grain(n, tuning));
    transform32_on::<P, NTTBackward>(res, tw, tuning);
}

// Limbs under 4p for a power of two, 2p for a mixed size, so the first step brings nothing into range.
pub(crate) fn forward64<Q: NTTPrime64>(src: &[u64], dst: &mut [u64], tw: &impl NTTTwidles64<Q>, tuning: &Tuning) {
    let n = dst.len();
    debug_assert!(src.len() <= n);
    let Some((&first, rest)) = src.split_first() else {
        return dst.fill(0);
    };
    let takes = loaded_under(n);
    if fills64(n, tuning) {
        return transform64_of::<Q, _>(dst, tw, tuning, takes, &|slot, out: &mut [u64]| load_slots::<Q>(src, n, slot, out, takes));
    }
    dst[0] = loaded64::<Q>(first, takes);
    dst[1..n - rest.len()].fill(0);
    load64::<Q>(rest, &mut dst[n - rest.len()..], takes, pool_grain(n, tuning));
    transform64::<Q, NTTForward>(dst, tw, tuning, takes);
}

fn load_slots<Q: NTTPrime64>(src: &[u64], n: usize, from: usize, out: &mut [u64], takes: u64) {
    let (from, out) = match (from, out) {
        (0, [first, rest @ ..]) => {
            *first = src.first().map_or(0, |&limb| loaded64::<Q>(limb, takes));
            (1, rest)
        }
        other => other,
    };
    debug_assert!(from + out.len() <= n);
    // Slot s holds limb n - s; slots past the operand come first and are zero.
    let least = n + 1 - from - out.len();
    let have = src.len().min(n + 1 - from).saturating_sub(least);
    let (zeros, limbs) = out.split_at_mut(out.len() - have);
    zeros.fill(0);
    for (slot, &limb) in limbs.iter_mut().rev().zip(&src[least.min(src.len())..]) {
        *slot = loaded64::<Q>(limb, takes);
    }
}

#[inline(always)]
pub(crate) fn loaded64<Q: NTTPrime64>(limb: u64, takes: u64) -> u64 {
    let x = under(under(under(limb, 16 * Q::P), 8 * Q::P), 4 * Q::P);
    if takes == 2 {
        under(x, 2 * Q::P)
    } else {
        x
    }
}

pub(crate) fn load64<Q: NTTPrime64>(limbs: &[u64], slots: &mut [u64], takes: u64, grain: usize) {
    let len = limbs.len();
    if len <= grain {
        for (slot, &limb) in slots.iter_mut().rev().zip(limbs) {
            *slot = loaded64::<Q>(limb, takes);
        }
        return;
    }
    let (first, last) = limbs.split_at(len / 2);
    let (far, near) = slots.split_at_mut(len - len / 2);
    join(|| load64::<Q>(first, near, takes, grain), || load64::<Q>(last, far, takes, grain));
}

// a[i] = a[i] b[i] / 2^64 (squared with no b).
pub(crate) fn pointwise64<Q: NTTPrime64>(a: &mut [u64], b: Option<&[u64]>, grain: usize) {
    if a.len() <= grain {
        return on_lanes64::<Q, _>(Pointwise { a, b });
    }
    each_stretch([a], grain, 0, &|at, [a]| on_lanes64::<Q, _>(Pointwise { b: b.map(|b| &b[at..at + a.len()]), a }));
}

struct Pointwise<'a> {
    a: &'a mut [u64],
    b: Option<&'a [u64]>,
}

impl<Q: NTTPrime64> Kernel64<Q> for Pointwise<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        debug_assert!(self.b.is_none_or(|b| b.len() == self.a.len()));
        let (len, a) = (self.a.len(), self.a.as_mut_ptr());
        let b = self.b.map_or(a as *const u64, |b| b.as_ptr());
        let mut at = points_on::<V, Q>(a, b, 0, len);
        if <V::Narrow as Lanes64>::N < V::N {
            at = points_on::<V::Narrow, Q>(a, b, at, len);
        }
        if <V::Narrow as Lanes64>::N > 1 {
            points_on::<u64, Q>(a, b, at, len);
        }
    }
}

#[inline(always)]
unsafe fn points_on<V: Lanes64, Q: NTTPrime64>(a: *mut u64, b: *const u64, mut at: usize, len: usize) -> usize {
    while at + V::N <= len {
        point_on::<V, Q>(V::load(a.add(at)), V::load(b.add(at))).store(a.add(at));
        at += V::N;
    }
    at
}

// a b / 2^64 for a under 16p and b under 2p: under 3p (under 2p where a is under 2p too).
#[inline(always)]
pub(crate) fn point_settled_on<V: Lanes64, Q: NTTPrime64>(a: V, b: V) -> V {
    let p = V::splat(Q::P);
    debug_assert!(a.top() < 16 * Q::P && b.top() < 2 * Q::P);
    let m = a.mul_lo(b).mul_lo(V::splat(Q::P_INV));
    a.mul_hi(b).vsub(m.mul_hi(p)).vadd(p)
}

// a b / 2^64 for points under 16p: b brought under 2p, the product under 3p.
#[inline(always)]
pub(crate) fn point_on<V: Lanes64, Q: NTTPrime64>(a: V, b: V) -> V {
    debug_assert!(b.top() < 16 * Q::P);
    point_settled_on::<V, Q>(a, b.settled::<Q>())
}

/// The 60-bit tier's cyclic convolution mod Q at `res.len()` points, into `res`: each coefficient
/// times that size over 2^64, in [0, 16p), in order. `buf_scratch` holds as many points. Its floor
/// is `Tuning::pool_from64`.
pub fn ntt_convolution64<Q: NTTPrime64>(
    a_buf: &[u64],
    b_buf: &[u64],
    res: &mut [u64],
    tw: &impl NTTTwidles64<Q>,
    buf_scratch: &mut [u64],
    tuning: &Tuning,
) {
    let n = res.len();
    assert!(a_buf.len() <= n && b_buf.len() <= n, "a 60-bit convolution of {n} points was given {} and {} limbs", a_buf.len(), b_buf.len());
    assert!(buf_scratch.len() >= n, "a 60-bit convolution of {n} points takes {n} scratch words and was given {}", buf_scratch.len());
    if n == 0 {
        return;
    }
    validate_ntt64::<Q>(n, tw, Some(tuning.leaf64));
    placed(tuning.pool_from64, n.saturating_mul(3), tuning, |tuning| convolution64::<Q>(a_buf, Some(b_buf), res, tw, buf_scratch, tuning))
}

/// `ntt_convolution64` of `buf` with itself, on one forward transform.
pub fn ntt_sqr_convolution64<Q: NTTPrime64>(buf: &[u64], res: &mut [u64], tw: &impl NTTTwidles64<Q>, tuning: &Tuning) {
    let n = res.len();
    assert!(buf.len() <= n, "a 60-bit square convolution of {n} points was given {} limbs", buf.len());
    if n == 0 {
        return;
    }
    validate_ntt64::<Q>(n, tw, Some(tuning.leaf64));
    placed(tuning.pool_from64, n.saturating_mul(2), tuning, |tuning| convolution64::<Q>(buf, None, res, tw, &mut [], tuning))
}

fn convolution64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, res: &mut [u64], tw: &impl NTTTwidles64<Q>, scratch: &mut [u64], tuning: &Tuning) {
    let n = res.len();
    let second = if let Some(b) = b {
        let second = &mut scratch[..n];
        join_if(tuning.on_pool, || forward64::<Q>(a, res, tw, tuning), || forward64::<Q>(b, second, tw, tuning));
        Some(&*second)
    } else {
        forward64::<Q>(a, res, tw, tuning);
        None
    };
    pointwise64::<Q>(res, second, pool_grain(n, tuning));
    transform64::<Q, NTTBackward>(res, tw, tuning, 16);
}

// The pool's primes, each at its own size, or the three 60-bit primes at one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    Pool(NttSizes),
    Wide(usize),
}

pub(crate) fn plan(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Plan, NttTooLarge> {
    debug_assert!(len_a > 0 && len_b > 0);
    let terms = len_a.min(len_b);
    let Some(len) = len_a.checked_add(len_b - 1) else {
        return Err(NttTooLarge { coefficients: usize::MAX, terms });
    };
    let pool = ntt_sizes32(len, terms);
    if pool.is_err() || reaches(tuning.wide, len) {
        if let Ok(n) = ntt_size64(len, terms) {
            return Ok(Plan::Wide(n));
        }
    }
    pool.map(Plan::Pool)
}

impl Plan {
    // A result and a second buffer a prime; on the 60-bit tier with its primes in turn, one shared
    // second buffer.
    pub(crate) fn scratch_len(&self, tuning: &Tuning) -> usize {
        match self {
            Plan::Pool(sizes) => sizes.points(),
            Plan::Wide(n) => {
                let (work, floor) = self.work(false, tuning);
                if in_turn64(*n, reaches(floor, work), tuning) { 4 * n } else { 6 * n }
            }
        }
    }

    // Whether it holds a convolution of `len` coefficients, each of at most `terms` products of two
    // words: none wraps in a transform of its primes, and their product is past the greatest. What a
    // plan holds is all its calls ask of the operands' lengths: its tables and its scratch are its
    // sizes', whatever lengths it was made for.
    pub(crate) fn holds(&self, len: usize, terms: usize) -> bool {
        let bound = Bound::Terms(terms as u64);
        match self {
            Plan::Pool(sizes) => sizes.sizes().iter().all(|&n| len <= n) && bound.held_by(sizes.modulus()),
            Plan::Wide(n) => len <= *n && bound.held_by(MODULUS64),
        }
    }

    // The words of tables it takes lent: a transform's length a pool prime, two words a point of each
    // 60-bit prime.
    pub(crate) fn table_len(&self) -> usize {
        match self {
            Plan::Pool(sizes) => sizes.points(),
            Plan::Wide(n) => 6 * n,
        }
    }

    // The `u64` words one spectrum takes: two 32-bit points per word on the pool, three words a
    // point on the 60-bit tier.
    pub(crate) fn spectrum_len(&self) -> usize {
        match self {
            Plan::Pool(sizes) => sizes.points().div_ceil(2),
            Plan::Wide(n) => 3 * n,
        }
    }

    // Its tables, built in `tables`: placed as a call is, by what the build counts for against its
    // tier's floor.
    pub(crate) fn lend<'t>(&self, tables: &'t mut [u64], tuning: &Tuning) -> Lent<'t> {
        let (work, floor) = self.table_work(tuning);
        placed(floor, work, tuning, |tuning| match self {
            Plan::Pool(sizes) => Lent::Pool(lend32(sizes, tables, tuning)),
            Plan::Wide(n) => Lent::Wide(lend64(*n, tables, tuning)),
        })
    }

    // What building its tables counts for, in a transform's points, and its tier's pool floor: a
    // root is a part of what a point of a transform costs.
    pub(crate) fn table_work(&self, tuning: &Tuning) -> (usize, Option<usize>) {
        match self {
            Plan::Pool(sizes) => (sizes.points() / TABLES32, tuning.pool_from),
            Plan::Wide(n) => (n.saturating_mul(3) / TABLES64, tuning.pool_from64),
        }
    }

    // Its primes' convolutions' points (3n a prime, 2n squared) and its tier's pool floor.
    fn work(&self, square: bool, tuning: &Tuning) -> (usize, Option<usize>) {
        let (points, floor) = match self {
            Plan::Pool(sizes) => (sizes.points(), tuning.pool_from),
            Plan::Wide(n) => (n.saturating_mul(3), tuning.pool_from64),
        };
        (points.saturating_mul(if square { 2 } else { 3 }), floor)
    }
}

// A table's roots that count for `placed` as a point of a transform, on each tier: with a preset's
// floor, the least build the pool gains on with its threads asleep (the i7, `tune --work tables`).
const TABLES32: usize = 5;
const TABLES64: usize = 4;

fn in_turn64(n: usize, on_pool: bool, tuning: &Tuning) -> bool {
    !on_pool || reaches(tuning.turn64, n)
}

/// The limbs of scratch `ntt_product` needs for these operand lengths (twice one length for a
/// square) under this tuning.
pub fn ntt_product_scratch_len(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<usize, NttTooLarge> {
    if len_a == 0 || len_b == 0 {
        return Ok(0);
    }
    Ok(plan(len_a, len_b, tuning)?.scratch_len(tuning))
}

/// Each coefficient of a b (a squared) as `lo[k] + mid[k] 2^64 + hi[k] 2^128`, `a.len() + b.len() -
/// 1` of them, on the tier and device the tuning picks, in `scratch` (`ntt_product_scratch_len`).
#[cfg(feature = "std")]
pub fn ntt_product(
    a: &[u64],
    b: Option<&[u64]>,
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
    scratch: &mut [u64],
    tuning: &Tuning,
) -> Result<(), NttTooLarge> {
    let lb = b.unwrap_or(a).len();
    if a.is_empty() || lb == 0 {
        assert!(lo.is_empty() && mid.is_empty() && hi.is_empty(), "an empty product has no coefficients, got {}, {}, {}", lo.len(), mid.len(), hi.len());
        return Ok(());
    }
    let plan = plan(a.len(), lb, tuning)?;
    product_any(&plan, None, a, b, Out::Split([lo, mid, hi]), scratch, tuning);
    Ok(())
}

/// A product of two big integers, a times b, on number-theoretic transforms: the tier, its primes
/// and their sizes chosen for the operands' lengths, every prime's convolution, the CRT, and the
/// carries, into the product's own limbs.
///
/// Make one for the longest operands, then lend each call its product's limbs and the plan's
/// scratch. The product of operands of a and b limbs has a + b, and a call takes at least a + b -
/// 1 to write: given just those it returns the top limb, and given more it writes the top limb
/// after them, zeros after it, and returns 0.
///
/// **A plan multiplies operands of every length its transforms hold** ([`takes`](Product::takes)):
/// the lengths it was made for, any no longer than them, and a little past them. So a plan and
/// its tables are made once and kept, and a new one is made only for lengths it does not take. A
/// call costs what the plan's transforms cost whatever its operands' lengths, so operands far
/// under the plan's are worth a plan of their own.
///
/// Built with the `wgpu` feature, a product of at least the tuning's
/// [`device_from`](Tuning::device_from) coefficients runs on a GPU where there is one, and on the
/// CPU where there is none or it declines: the same limbs either way.
///
/// ```
/// use bigbits_ntt::{Product, Tuning};
///
/// let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
/// let product = Product::new(a.len(), b.len(), &Tuning::default())?;
/// let mut scratch = vec![0u64; product.scratch_len()];
/// // In the least limbs, a.len() + b.len() - 1, the top limb is returned.
/// let mut out = vec![0u64; product.out_len()];
/// let top = product.mul(&a, &b, &mut out, &mut scratch);
/// assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
/// // In more, it is written after them, zeros after it, and 0 is returned.
/// let mut whole = vec![0u64; a.len() + b.len() + 1];
/// assert_eq!(product.mul(&a, &b, &mut whole, &mut scratch), 0);
/// assert_eq!(whole, [0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7, 7, 0]);
///
/// // A square: a plan of one length twice.
/// let square = Product::new(a.len(), a.len(), &Tuning::default())?;
/// let mut out = vec![0u64; 2 * a.len()];
/// square.sqr(&a, &mut out, &mut vec![0u64; square.scratch_len()]);
///
/// // The plan made for 3 and 4 limbs takes shorter operands too, in its own scratch.
/// assert!(product.takes(2, 4) && !product.takes(300, 400));
/// let mut out = [0u64; 6];
/// product.mul(&a[..2], &b, &mut out, &mut scratch);
/// assert_eq!(out, [0xffff_ffff_ffff_fffd, 9, 0xb, 0xffff_ffff_ffff_fffb, 8, 0xffff_ffff_ffff_fffe]);
/// # Ok::<(), bigbits_ntt::NttError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Product<'t> {
    plan: Option<Plan>,
    lens: (usize, usize),
    lent: Option<Lent<'t>>,
    tuning: Tuning,
}

impl Product<'static> {
    /// A product of operands of `len_a` and `len_b` limbs under `tuning`, on the process's twiddle
    /// tables: in a build with `std` (without it a plan is made by [`new_in`](Product::new_in)).
    /// The error is for one too large for either tier.
    #[cfg(feature = "std")]
    pub fn new(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, NttError> {
        Self::made(len_a, len_b, tuning)
    }

    // The plan for the lengths, with no tables yet: the process's, or those `new_in` lends it.
    fn made(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, NttError> {
        let plan = if len_a == 0 || len_b == 0 { None } else { Some(plan(len_a, len_b, tuning)?) };
        Ok(Product { plan, lens: (len_a, len_b), lent: None, tuning: *tuning })
    }

    /// The `u64` words of tables [`new_in`](Product::new_in) takes for these lengths under
    /// `tuning` (whose [`wide`](Tuning::wide) picks the tier): a word a point of each prime's
    /// transform on the 30-bit tier, two on the 60-bit tier.
    pub fn table_len(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<usize, NttError> {
        Ok(Self::lens(len_a, len_b, tuning)?.0)
    }

    /// The `u64` limbs of scratch [`mul`](Self::mul) takes for these lengths under `tuning`: the
    /// same as [`scratch_len`](Self::scratch_len) of a plan made for them.
    pub fn scratch_len_for(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<usize, NttError> {
        Ok(Self::lens(len_a, len_b, tuning)?.1)
    }

    /// Returns `(table_len, scratch_len)` for these lengths under `tuning` in a single planning
    /// pass.
    pub fn lens(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<(usize, usize), NttError> {
        let product = Product::made(len_a, len_b, tuning)?;
        Ok((product.plan.map_or(0, |plan| plan.table_len()), product.scratch_len()))
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the line every product's tables are under:
    /// `TABLE_SLOPE * N + TABLE_EXTRA` words hold the tables of any product of operands of at most
    /// N limbs each, whatever the tuning. A slope counts the words a limb of each of the two
    /// operands, and is even: [`table_len`](Self::table_len) is at most `TABLE_SLOPE *
    /// (len_a + len_b) / 2 + TABLE_EXTRA`. That is how a caller whose memory is sized when it is
    /// compiled lends them:
    ///
    /// ```
    /// use bigbits_ntt::{Product, Tuning};
    ///
    /// // A product of two N-limb integers with everything it takes on the stack.
    /// const N: usize = 64;
    /// let mut tables = [0u64; Product::TABLE_SLOPE * N + Product::TABLE_EXTRA];
    /// let mut scratch = [0u64; Product::SCRATCH_SLOPE * N + Product::SCRATCH_EXTRA];
    /// let mut out = [0u64; 2 * N];
    ///
    /// // One thread's preset: the pool is never touched, and no preset sends a product to a GPU,
    /// // so nothing here allocates. In 2 N limbs the product is whole, and 0 is returned.
    /// let product = Product::new_in(N, N, &mut tables, &Tuning::preset(1))?;
    /// product.mul(&[u64::MAX; N], &[u64::MAX; N], &mut out, &mut scratch[..product.scratch_len()]);
    /// // (2^4096 - 1)^2 = 2^8192 - 2^4097 + 1.
    /// assert_eq!((out[0], out[N - 1], out[N], out[2 * N - 1]), (1, 0, u64::MAX - 1, u64::MAX));
    /// # Ok::<(), bigbits_ntt::NttError>(())
    /// ```
    ///
    /// Where N is a const generic an array's length cannot be worked out from it, and the same
    /// numbers size a block of `TABLE_SLOPE` rows of N words with `TABLE_EXTRA` more.
    ///
    /// The numbers are this target's (the 30-bit tier's come from its cost table, proved against
    /// it when the crate is built): a slope of 16 on AArch64 and x86-64, of 18 on WebAssembly.
    /// They hold at every length the 30-bit tier takes, and on the 60-bit tier to 135 2^38
    /// coefficients (about 3.7 10^13), past which its sizes are further apart.
    pub const TABLE_SLOPE: usize = 2 * most(POINTS32.0, TABLE_POINTS64.0);
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = most(POINTS32.1, TABLE_POINTS64.1);
    /// With [`SCRATCH_EXTRA`](Self::SCRATCH_EXTRA), the line every product's scratch is under:
    /// `SCRATCH_SLOPE * N + SCRATCH_EXTRA` words hold it for operands of at most N limbs each
    /// ([`scratch_len`](Self::scratch_len) is at most `SCRATCH_SLOPE * (len_a + len_b) / 2 +
    /// SCRATCH_EXTRA`), whatever the tuning. As [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const SCRATCH_SLOPE: usize = 2 * most(POINTS32.0, TABLE_POINTS64.0);
    /// See [`SCRATCH_SLOPE`](Self::SCRATCH_SLOPE).
    pub const SCRATCH_EXTRA: usize = most(POINTS32.1, TABLE_POINTS64.1);
}

const fn most(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

impl<'t> Product<'t> {
    /// [`new`](Product::new) with its twiddle tables built here in `tables` (at least
    /// [`table_len`](Product::table_len) words, which need not be zeroed), which the plan holds
    /// while it lives: the process's cache is neither read nor grown, and a call that stays on the
    /// CPU and off the pool allocates nothing. On the 60-bit tier the tables are whole, whatever
    /// [`leaf_roots64`](Tuning::leaf_roots64). Tables too short panic here.
    ///
    /// A product the tuning sends to a GPU ([`device_from`](Tuning::device_from), `None` in every
    /// preset) runs there as [`new`](Product::new)'s does, on the device's own tables.
    pub fn new_in(len_a: usize, len_b: usize, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, NttError> {
        let mut product: Product<'t> = Product::made(len_a, len_b, tuning)?;
        product.lent = product.plan.map(|plan| plan.lend(tables, tuning));
        Ok(product)
    }

    /// Whether the plan multiplies operands of `len_a` and `len_b` limbs: whether its transforms
    /// hold the `len_a + len_b - 1` coefficients, and its primes a coefficient of the shorter
    /// operand's length in products of two limbs. A plan takes the lengths it was made for, every
    /// pair with neither operand longer than its own, and what more its transforms hold (they are
    /// the least of the tier's sizes its own lengths fit, a few percent past them at most
    /// lengths). An empty operand is always taken: its product is zero.
    ///
    /// ```
    /// use bigbits_ntt::{Product, Tuning};
    ///
    /// let product = Product::new(17_000, 17_000, &Tuning::default())?;
    /// assert!(product.takes(17_000, 17_000) && product.takes(9, 17_000) && product.takes(20_000, 14_000));
    /// assert!(!product.takes(40_000, 40_000));
    /// # Ok::<(), bigbits_ntt::NttError>(())
    /// ```
    pub fn takes(&self, len_a: usize, len_b: usize) -> bool {
        if len_a == 0 || len_b == 0 {
            return true;
        }
        let Some(len) = len_a.checked_add(len_b - 1) else {
            return false;
        };
        self.plan.is_some_and(|plan| plan.holds(len, len_a.min(len_b)))
    }

    /// The least limbs `out` may be in a call on the lengths the plan was made for: `len_a +
    /// len_b - 1`, all of the product but its top limb, which a call given just these returns
    /// (none where an operand is empty). A call on other lengths takes its own operands' `a.len()
    /// + b.len() - 1`.
    pub fn out_len(&self) -> usize {
        match self.lens {
            (0, _) | (_, 0) => 0,
            (len_a, len_b) => len_a + len_b - 1,
        }
    }

    /// The limbs of scratch a call takes: the same whether it runs on the CPU or on a GPU, and at
    /// most `SCRATCH_SLOPE * N + SCRATCH_EXTRA` for operands of at most N limbs each
    /// ([`SCRATCH_SLOPE`](Product::SCRATCH_SLOPE)).
    pub fn scratch_len(&self) -> usize {
        self.plan.map_or(0, |plan| plan.scratch_len(&self.tuning))
    }

    /// The limbs of scratch [`sqr`](Self::sqr) takes: at most [`scratch_len`](Self::scratch_len).
    pub fn sqr_scratch_len(&self) -> usize {
        self.scratch_len()
    }

    /// `out` = a b. `a` and `b` are of any lengths the plan [`takes`](Self::takes) (others panic),
    /// `out` is at least `a.len() + b.len() - 1` long ([`out_len`](Self::out_len), for the lengths
    /// the plan was made for) and `scratch` at least [`scratch_len`](Self::scratch_len); neither
    /// needs to be zeroed.
    ///
    /// The product's top limb, limb `a.len() + b.len() - 1`, is returned where `out` is just that
    /// long. Where `out` is longer it is written there, with zeros in every limb after it, and 0
    /// is returned. So `out` holds the whole product from `a.len() + b.len()` limbs. An empty
    /// operand's product is zero in every limb of `out`.
    pub fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        assert!(
            self.takes(a.len(), b.len()),
            "a product made for {} and {} limbs does not take operands of {} and {}",
            self.lens.0,
            self.lens.1,
            a.len(),
            b.len()
        );
        self.run(a, Some(b), out, scratch)
    }

    /// `out` = a², on a plan that [`takes`](Self::takes) `a.len()` twice: `out` and what is
    /// returned as [`mul`](Self::mul)'s, with `scratch` at least
    /// [`sqr_scratch_len`](Self::sqr_scratch_len).
    pub fn sqr(&self, a: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        assert!(self.takes(a.len(), a.len()), "a product made for {} and {} limbs does not take a square of {}", self.lens.0, self.lens.1, a.len());
        self.run(a, None, out, scratch)
    }

    fn run(&self, a: &[u64], b: Option<&[u64]>, out: &mut [u64], scratch: &mut [u64]) -> u64 {
        // All of this call's product but its top limb: none where an operand is empty.
        let least = match (a.len(), b.unwrap_or(a).len()) {
            (0, _) | (_, 0) => 0,
            (len_a, len_b) => len_a + len_b - 1,
        };
        assert!(out.len() >= least, "a product of at least {least} limbs was given {} to write", out.len());
        let need = if b.is_none() { self.sqr_scratch_len() } else { self.scratch_len() };
        assert!(scratch.len() >= need, "a product takes {need} limbs of scratch and was given {}", scratch.len());
        let (limbs, past) = out.split_at_mut(least);
        let mut top = 0;
        if let (Some(plan), true) = (&self.plan, least > 0) {
            product_any(plan, self.lent.as_ref(), a, b, Out::Carried(limbs, &mut top), scratch, &self.tuning);
        }
        // The top limb goes after the others where `out` has the room, and zeros after it.
        match past.split_first_mut() {
            Some((first, rest)) => {
                *first = top;
                rest.fill(0);
                0
            }
            None => top,
        }
    }
}

/// What an integer convolution is of, and so how many coefficients it makes.
///
/// ```
/// use bigbits_ntt::{Convolution, Shape, Tuning};
///
/// let t = Tuning::default();
/// // A linear shape makes a + b - 1 coefficients (none where a sequence is empty), a cyclic one n.
/// assert_eq!(Convolution::cpu64(Shape::Linear { a: 5, b: 3 }, &t)?.len(), 7);
/// assert_eq!(Convolution::cpu64(Shape::Linear { a: 0, b: 3 }, &t)?.len(), 0);
/// assert_eq!(Convolution::cpu64(Shape::Cyclic { n: 12 }, &t)?.len(), 12);
/// # Ok::<(), bigbits_ntt::NttError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// The linear convolution of sequences of `a` and `b` points: `a + b - 1` coefficients (none
    /// where either is empty), coefficient k the sum of `x[i] y[j]` over i + j = k.
    Linear { a: usize, b: usize },
    /// The cyclic convolution mod z^n - 1 of sequences of at most n points: n coefficients,
    /// coefficient k the sum of `x[i] y[j]` over i + j = k mod n. Every prime runs at n points, so n is
    /// a size enough of the tier's primes share: [`Convolution::cyclic_len32`] and
    /// [`cyclic_len64`](Convolution::cyclic_len64) give the least at or above a length.
    Cyclic { n: usize },
}

/// An exact integer convolution of two sequences of `u64` (or of one with itself) on
/// number-theoretic transforms, every coefficient as three limbs: coefficient k is `lo[k] + mid[k]
/// 2^64 + hi[k] 2^128`. Nothing is carried from one coefficient into the next.
///
/// The constructor names the primes and where it runs: `cpu32` and `gpu32` the pool of 30-bit
/// primes (five or six of them, to a few million coefficients), `cpu64` and `gpu64` the three
/// 60-bit primes (much further). Each says at once what it cannot do: a shape past its tier
/// ([`NttError::TooLarge`]), a cyclic length too few of its primes share
/// ([`NttError::NotASize`]), a GPU that is not there ([`NttError::NoDevice`]). Nothing falls
/// back to another tier or device. `cpu32_in` builds the plan's twiddle tables in memory the
/// caller lends, where the others use the process's.
///
/// ```
/// use bigbits_ntt::{Convolution, Shape, Tuning};
///
/// let (x, y) = ([1u64, 2, 3, 4], [5u64, 6]);
/// let conv = Convolution::cpu32(Shape::Linear { a: x.len(), b: y.len() }, &Tuning::default())?;
/// let (mut lo, mut mid, mut hi) = (vec![0; conv.len()], vec![0; conv.len()], vec![0; conv.len()]);
/// conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()])?;
/// assert_eq!(lo, [5, 16, 27, 38, 24]);
///
/// // The same mod z^4 - 1, on the 60-bit primes: the top coefficient wraps onto the first.
/// let n = Convolution::cyclic_len64(4)?;
/// let conv = Convolution::cpu64(Shape::Cyclic { n }, &Tuning::default())?;
/// let (mut lo, mut mid, mut hi) = (vec![0; n], vec![0; n], vec![0; n]);
/// conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()])?;
/// assert_eq!(lo, [29, 16, 27, 38]);
/// # Ok::<(), bigbits_ntt::NttError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Convolution<'t> {
    shape: Shape,
    plan: Option<Plan>,
    len: usize,
    device: Device,
    lent: Option<Lent<'t>>,
    tuning: Tuning,
}

impl Convolution<'static> {
    /// On the CPU, on the pool of 30-bit primes, on the process's twiddle tables: in a build with
    /// `std` (without it, [`cpu32_in`](Convolution::cpu32_in)).
    #[cfg(feature = "std")]
    pub fn cpu32(shape: Shape, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(true, shape, Device::Cpu, tuning)
    }

    /// On the CPU, on the three 60-bit primes, on the process's twiddle tables: in a build with
    /// `std` (without it, [`cpu64_in`](Convolution::cpu64_in)).
    #[cfg(feature = "std")]
    pub fn cpu64(shape: Shape, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(false, shape, Device::Cpu, tuning)
    }

    /// On a GPU (built with the `wgpu` feature), on the pool of 30-bit primes.
    pub fn gpu32(shape: Shape, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(true, shape, Device::Gpu, tuning)
    }

    /// On a GPU (built with the `wgpu` feature), on the three 60-bit primes.
    pub fn gpu64(shape: Shape, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(false, shape, Device::Gpu, tuning)
    }

    /// The `u64` words of tables [`cpu32_in`](Convolution::cpu32_in) takes for this shape: a
    /// transform's length for each of its primes.
    pub fn table_len32(shape: Shape) -> Result<usize, NttError> {
        Ok(plan_of(true, shape)?.0.map_or(0, |plan| plan.table_len()))
    }

    /// The `u64` words of tables [`cpu64_in`](Convolution::cpu64_in) takes for this shape: two a
    /// point of the transform for each of the three primes.
    pub fn table_len64(shape: Shape) -> Result<usize, NttError> {
        Ok(plan_of(false, shape)?.0.map_or(0, |plan| plan.table_len()))
    }

    /// With [`TABLE_EXTRA32`](Self::TABLE_EXTRA32), the line a 30-bit plan's tables are under:
    /// [`table_len32`](Self::table_len32) is at most `TABLE_SLOPE32 * L / 2 + TABLE_EXTRA32` words,
    /// for L = a + b of a linear shape and n of a cyclic one, at every length the tier takes. So
    /// `TABLE_SLOPE32 * N + TABLE_EXTRA32` words hold them for operands of at most N limbs each
    /// (or 2 N points of a cyclic shape): a slope counts the words a limb of each of the two
    /// operands, and is even. For a caller whose memory is sized when it is compiled
    /// ([`Product::TABLE_SLOPE`] shows how). This target's, from its cost table and proved against
    /// it when the crate is built: a slope of 16 on AArch64 and x86-64, of 18 on WebAssembly.
    pub const TABLE_SLOPE32: usize = 2 * POINTS32.0;
    /// See [`TABLE_SLOPE32`](Self::TABLE_SLOPE32).
    pub const TABLE_EXTRA32: usize = POINTS32.1;
    /// With [`SCRATCH_EXTRA32`](Self::SCRATCH_EXTRA32), the line a 30-bit plan's scratch is under:
    /// [`scratch_len`](Self::scratch_len) is at most `SCRATCH_SLOPE32 * L / 2 + SCRATCH_EXTRA32`
    /// words, as [`TABLE_SLOPE32`](Self::TABLE_SLOPE32).
    pub const SCRATCH_SLOPE32: usize = 2 * POINTS32.0;
    /// See [`SCRATCH_SLOPE32`](Self::SCRATCH_SLOPE32).
    pub const SCRATCH_EXTRA32: usize = POINTS32.1;
    /// With [`TABLE_EXTRA64`](Self::TABLE_EXTRA64), the line a 60-bit plan's tables are under:
    /// [`table_len64`](Self::table_len64) is at most `TABLE_SLOPE64 * L / 2 + TABLE_EXTRA64` words,
    /// L as for [`TABLE_SLOPE32`](Self::TABLE_SLOPE32), to 135 2^38 coefficients (about 3.7 10^13;
    /// the tier's sizes are further apart past that). The same on every target: 14 and 6.
    pub const TABLE_SLOPE64: usize = 2 * TABLE_POINTS64.0;
    /// See [`TABLE_SLOPE64`](Self::TABLE_SLOPE64).
    pub const TABLE_EXTRA64: usize = TABLE_POINTS64.1;
    /// With [`SCRATCH_EXTRA64`](Self::SCRATCH_EXTRA64), the line a 60-bit plan's scratch is under
    /// whatever the tuning: [`scratch_len`](Self::scratch_len) is at most `SCRATCH_SLOPE64 * L /
    /// 2 + SCRATCH_EXTRA64` words, as [`TABLE_SLOPE64`](Self::TABLE_SLOPE64). 14 and 6.
    pub const SCRATCH_SLOPE64: usize = 2 * TABLE_POINTS64.0;
    /// See [`SCRATCH_SLOPE64`](Self::SCRATCH_SLOPE64).
    pub const SCRATCH_EXTRA64: usize = TABLE_POINTS64.1;
    /// With [`SCRATCH_TURN_EXTRA64`](Self::SCRATCH_TURN_EXTRA64), the lower line a 60-bit plan's
    /// scratch is under where its primes run in turn, sharing one buffer: under a tuning that
    /// never takes the pool ([`pool_from64`](Tuning::pool_from64) `None`, as in
    /// [`Tuning::preset(1)`](Tuning::preset)) or that has [`turn64`](Tuning::turn64) at
    /// `Some(0)`. 10 and 4.
    pub const SCRATCH_TURN_SLOPE64: usize = 2 * TURN_POINTS64.0;
    /// See [`SCRATCH_TURN_SLOPE64`](Self::SCRATCH_TURN_SLOPE64).
    pub const SCRATCH_TURN_EXTRA64: usize = TURN_POINTS64.1;

    /// The least n at or above `min` for which `Shape::Cyclic { n }` runs on the 30-bit primes.
    pub fn cyclic_len32(min: usize) -> Result<usize, NttError> {
        least_cyclic32(min)
    }

    /// The least n at or above `min` for which `Shape::Cyclic { n }` runs on the 60-bit primes.
    pub fn cyclic_len64(min: usize) -> Result<usize, NttError> {
        least_cyclic64(min)
    }

    fn on(pool: bool, shape: Shape, device: Device, tuning: &Tuning) -> Result<Self, NttError> {
        if device == Device::Gpu && !gpu_here() {
            return Err(NttError::NoDevice);
        }
        let (plan, len) = plan_of(pool, shape)?;
        Ok(Convolution { shape, plan, len, device, lent: None, tuning: *tuning })
    }
}

impl<'t> Convolution<'t> {
    /// On the CPU, on the pool of 30-bit primes, with its twiddle tables built here in `tables`
    /// (at least [`table_len32`](Convolution::table_len32) words, which need not be zeroed), which
    /// the plan holds while it lives. The process's cache is neither read nor grown, and a call
    /// that stays off the pool allocates nothing. Tables too short panic here.
    pub fn cpu32_in(shape: Shape, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, NttError> {
        let mut conv: Convolution<'t> = Convolution::on(true, shape, Device::Cpu, tuning)?;
        conv.lent = conv.plan.map(|plan| plan.lend(tables, tuning));
        Ok(conv)
    }

    /// On the CPU, on the three 60-bit primes, with its twiddle tables built here in `tables` (at
    /// least [`table_len64`](Convolution::table_len64) words), as
    /// [`cpu32_in`](Convolution::cpu32_in)'s are. The tables are whole, whatever
    /// [`leaf_roots64`](Tuning::leaf_roots64): 48 bytes a point, in memory for a call on files too.
    pub fn cpu64_in(shape: Shape, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, NttError> {
        let mut conv: Convolution<'t> = Convolution::on(false, shape, Device::Cpu, tuning)?;
        conv.lent = conv.plan.map(|plan| plan.lend(tables, tuning));
        Ok(conv)
    }

    /// What it convolves.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    #[cfg(feature = "files")]
    pub(crate) fn lean(&self) -> Self {
        Convolution { tuning: self.tuning.with_leaf_roots64(Some(0)), ..*self }
    }

    /// The coefficients it makes, the length of each of `lo`, `mid` and `hi`.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it makes no coefficients (a linear shape with an empty sequence).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The `u64` words of scratch a call takes: under a line in the shape's lengths
    /// ([`SCRATCH_SLOPE32`](Convolution::SCRATCH_SLOPE32),
    /// [`SCRATCH_SLOPE64`](Convolution::SCRATCH_SLOPE64)).
    pub fn scratch_len(&self) -> usize {
        self.plan.map_or(0, |plan| plan.scratch_len(&self.tuning))
    }

    /// The `u64` words of scratch [`sqr`](Self::sqr) takes: at most
    /// [`scratch_len`](Self::scratch_len).
    pub fn sqr_scratch_len(&self) -> usize {
        self.scratch_len()
    }

    /// Whether the plan convolves sequences of `x` and `y` points. A cyclic shape takes at most n
    /// of each. A linear one takes its own lengths and every pair no longer than them, and any
    /// other whose `x + y - 1` coefficients are within its [`len`](Self::len) with the shorter
    /// sequence within what its primes hold in a coefficient (the shorter of the shape's lengths,
    /// at least). An empty sequence is always taken: every coefficient is zero.
    pub fn takes(&self, x: usize, y: usize) -> bool {
        match self.shape {
            Shape::Linear { .. } => {
                x == 0
                    || y == 0
                    || x.checked_add(y - 1)
                        .is_some_and(|len| len <= self.len && self.plan.is_some_and(|plan| plan.holds(len, x.min(y))))
            }
            Shape::Cyclic { n } => x <= n && y <= n,
        }
    }

    /// The convolution of `x` and `y` into `lo`, `mid` and `hi` ([`len`](Self::len) each):
    /// sequences of any lengths the plan [`takes`](Self::takes) (others panic), of any `u64`s.
    /// Every coefficient past a linear shape's `x.len() + y.len() - 1` is zero. No buffer needs to
    /// be zeroed. The error is a GPU's.
    pub fn mul(&self, x: &[u64], y: &[u64], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], scratch: &mut [u64]) -> Result<(), NttError> {
        assert!(self.takes(x.len(), y.len()), "a convolution of {:?} does not take sequences of {} and {}", self.shape, x.len(), y.len());
        self.run(x, Some(y), [lo, mid, hi], scratch)
    }

    /// The convolution of `x` with itself, on one forward transform a prime: on a plan that
    /// [`takes`](Self::takes) `x.len()` twice, with `scratch` at least
    /// [`sqr_scratch_len`](Self::sqr_scratch_len).
    pub fn sqr(&self, x: &[u64], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], scratch: &mut [u64]) -> Result<(), NttError> {
        assert!(self.takes(x.len(), x.len()), "a convolution of {:?} does not take a square of {}", self.shape, x.len());
        self.run(x, None, [lo, mid, hi], scratch)
    }

    fn run(&self, x: &[u64], y: Option<&[u64]>, out: [&mut [u64]; 3], scratch: &mut [u64]) -> Result<(), NttError> {
        assert!(out.iter().all(|limbs| limbs.len() == self.len), "a convolution of {} coefficients was given limbs of {} to write", self.len, out[0].len());
        let need = if y.is_none() { self.sqr_scratch_len() } else { self.scratch_len() };
        assert!(scratch.len() >= need, "a convolution takes {need} words of scratch and was given {}", scratch.len());
        let Some(plan) = &self.plan else {
            return Ok(());
        };
        if x.is_empty() || y.is_some_and(|y| y.is_empty()) {
            for limbs in out {
                limbs.fill(0);
            }
            return Ok(());
        }
        match self.device {
            Device::Cpu => {
                convolve_on(plan, self.len, self.lent.as_ref(), x, y, Out::Split(out), scratch, &self.tuning);
                Ok(())
            }
            Device::Gpu => on_gpu(plan, x, y, out, scratch, &self.tuning),
        }
    }
}

// Strict: a device's decline is the call's error.
fn on_gpu(plan: &Plan, x: &[u64], y: Option<&[u64]>, out: [&mut [u64]; 3], scratch: &mut [u64], tuning: &Tuning) -> Result<(), NttError> {
    #[cfg(feature = "wgpu")]
    {
        match plan {
            Plan::Pool(sizes) => super::gpu::product(sizes, x, y, Out::Split(out), tuning)?,
            Plan::Wide(n) => super::gpu::product64(*n, x, y, Out::Split(out), scratch, tuning)?,
        }
        Ok(())
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (plan, x, y, out, scratch, tuning);
        Err(NttError::NoDevice)
    }
}

// None for an empty linear shape.
fn plan_of(pool: bool, shape: Shape) -> Result<(Option<Plan>, usize), NttError> {
    match shape {
        Shape::Linear { a, b } => {
            if a == 0 || b == 0 {
                return Ok((None, 0));
            }
            let bound = Bound::Terms(a.min(b) as u64);
            let Some(len) = a.checked_add(b - 1) else {
                return Err(NttError::TooLarge { coefficients: usize::MAX, bound });
            };
            Ok((Some(plan_holding(pool, len, bound)?), len))
        }
        Shape::Cyclic { n } => {
            let bound = Bound::Terms(n as u64);
            let plan = if pool { Plan::Pool(cyclic32(n, bound)?) } else { cyclic64(n, bound).map(|()| Plan::Wide(n))? };
            Ok((Some(plan), n))
        }
    }
}

pub(crate) fn plan_holding(pool: bool, len: usize, bound: Bound) -> Result<Plan, NttError> {
    let plan = if pool { sizes32_holding(len, bound).map(Plan::Pool) } else { size64_holding(len, bound).map(Plan::Wide) };
    plan.ok_or(NttError::TooLarge { coefficients: len, bound })
}

// Three limbs a coefficient apart, or carried into the product's limbs: a limb a coefficient, and the
// limb owed past the last.
pub(crate) enum Out<'a> {
    Split([&'a mut [u64]; 3]),
    Carried(&'a mut [u64], &'a mut u64),
}

impl Out<'_> {
    #[cfg(feature = "wgpu")]
    pub(crate) fn coefficients(&self) -> usize {
        match self {
            Out::Split([lo, ..]) => lo.len(),
            Out::Carried(out, _) => out.len(),
        }
    }

    fn holds(&self, len: usize) -> bool {
        match self {
            Out::Split([lo, mid, hi]) => lo.len() == len && mid.len() == len && hi.len() == len,
            Out::Carried(out, _) => out.len() == len,
        }
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn reborrow(&mut self) -> Out<'_> {
        match self {
            Out::Split([lo, mid, hi]) => Out::Split([&mut **lo, &mut **mid, &mut **hi]),
            Out::Carried(out, top) => Out::Carried(out, top),
        }
    }
}

// Whether the device ran it: where the tuning asks and the device takes it. Outputs and scratch as the
// CPU's.
#[cfg(feature = "wgpu")]
fn on_device(plan: &Plan, a: &[u64], b: Option<&[u64]>, out: Out<'_>, scratch: &mut [u64], tuning: &Tuning) -> bool {
    let (la, lb) = (a.len(), b.unwrap_or(a).len());
    let (len, terms) = (la + lb - 1, la.min(lb));
    if !reaches(tuning.device_from, len) {
        return false;
    }
    assert!(out.holds(len) && scratch.len() >= plan.scratch_len(tuning), "a product's outputs or its scratch are too short");
    if !reaches(tuning.device_wide, len) {
        let sizes = match plan {
            Plan::Pool(sizes) => Ok(*sizes),
            Plan::Wide(_) => ntt_sizes32(len, terms),
        };
        if let Ok(sizes) = sizes {
            return super::gpu::product(&sizes, a, b, out, tuning).is_ok();
        }
    }
    let n = match plan {
        Plan::Wide(n) => Ok(*n),
        Plan::Pool(_) => ntt_size64(len, terms),
    };
    n.is_ok_and(|n| super::gpu::product64(n, a, b, out, scratch, tuning).is_ok())
}

// On the device where it takes it, else the CPU: there on the plan's lent tables, where it has them.
#[cfg_attr(not(feature = "wgpu"), allow(unused_mut))]
fn product_any(plan: &Plan, lent: Option<&Lent<'_>>, a: &[u64], b: Option<&[u64]>, mut out: Out<'_>, scratch: &mut [u64], tuning: &Tuning) {
    #[cfg(feature = "wgpu")]
    if on_device(plan, a, b, out.reborrow(), &mut *scratch, tuning) {
        #[cfg(test)]
        super::gpu::PRODUCTS.set(super::gpu::PRODUCTS.get() + 1);
        return;
    }
    convolve_on(plan, a.len() + b.unwrap_or(a).len() - 1, lent, a, b, out, scratch, tuning)
}

// On the CPU whatever the tuning says of a device, on the process's tables: the tests' and the timings'.
#[cfg(test)]
pub(crate) fn product_on(plan: &Plan, a: &[u64], b: Option<&[u64]>, out: Out<'_>, scratch: &mut [u64], tuning: &Tuning) {
    convolve_on(plan, a.len() + b.unwrap_or(a).len() - 1, None, a, b, out, scratch, tuning)
}

// The first `len` coefficients of every prime's cyclic convolution, through the CRT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convolve_on(
    plan: &Plan,
    len: usize,
    lent: Option<&Lent<'_>>,
    a: &[u64],
    b: Option<&[u64]>,
    out: Out<'_>,
    scratch: &mut [u64],
    tuning: &Tuning,
) {
    assert!(out.holds(len) && scratch.len() >= plan.scratch_len(tuning), "a product's outputs or its scratch are too short");
    let (work, floor) = plan.work(b.is_none(), tuning);
    placed(floor, work, tuning, |tuning| {
        let par = tuning.on_pool;
        let grain = tuning.cut_crt.grain(len, par);
        match plan {
            Plan::Pool(sizes) => {
                let points = &mut as_points(scratch)[..2 * plan.scratch_len(tuning)];
                primes32(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), a, b, points, tuning);
                // Each prime's result is the first half of its part.
                let mut res: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
                let mut rest = &points[..];
                for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                    (*res, rest) = (&rest[..n], &rest[2 * n..]);
                }
                let (crt, res) = (CRT32.scaled(sizes), &res[..sizes.cnt]);
                match out {
                    Out::Split(limbs) => crt32_stretches(&crt, res, limbs, grain, tuning),
                    Out::Carried(out, top) => carried(out, top, grain, &|at, limbs| {
                        let mut part = [&[][..]; NTT_MAX_PRIMES];
                        for (part, res) in part.iter_mut().zip(res) {
                            *part = &res[at..at + limbs.len()];
                        }
                        let mut carry = Carry::default();
                        crt.crt_into(&part[..res.len()], limbs.len(), [limbs, &mut [], &mut []], &mut carry, tuning);
                        carry.tail()
                    }),
                }
            }
            Plan::Wide(n) => {
                let n = *n;
                let (res, seconds) = scratch.split_at_mut(3 * n);
                let (r1, rest) = res.split_at_mut(n);
                let (r2, r3) = rest.split_at_mut(n);
                let tw = |j: usize| lent.map(|lent| lent.wide(j));
                if in_turn64(n, par, tuning) {
                    let second = &mut seconds[..n];
                    prime64::<Q1>(a, b, r1, second, tw(0), tuning);
                    prime64::<Q2>(a, b, r2, second, tw(1), tuning);
                    prime64::<Q3>(a, b, r3, second, tw(2), tuning);
                } else {
                    let (s1, rest) = seconds.split_at_mut(n);
                    let (s2, s3) = rest.split_at_mut(n);
                    let s3 = &mut s3[..n];
                    join(
                        || prime64::<Q1>(a, b, r1, s1, tw(0), tuning),
                        || join(|| prime64::<Q2>(a, b, r2, s2, tw(1), tuning), || prime64::<Q3>(a, b, r3, s3, tw(2), tuning)),
                    );
                }
                let (crt, res) = (CRT64.scaled(n), [&*r1, &*r2, &*r3]);
                match out {
                    Out::Split(limbs) => crt64_stretches(&crt, res, limbs, grain),
                    Out::Carried(out, top) => carried(out, top, grain, &|at, limbs| {
                        let mut carry = Carry::default();
                        let part = res.map(|r| &r[at..at + limbs.len()]);
                        crt.crt_into(part, limbs.len(), [limbs, &mut [], &mut []], &mut carry);
                        carry.tail()
                    }),
                }
            }
        }
    })
}

// A product's limbs, `crt(at, limbs)` carrying from `at` and returning what is owed past: in stretches
// across the pool, each tail added into the ones after, and the last's first limb the product's `top`.
fn carried(limbs: &mut [u64], top: &mut u64, grain: usize, crt: &(impl Fn(usize, &mut [u64]) -> [u64; 3] + Sync)) {
    let tail = carry_stretches(limbs, 0, grain, crt);
    debug_assert!(tail[1] == 0 && tail[2] == 0, "a product carried past its limbs: {tail:x?}");
    *top = tail[0];
}

fn carry_stretches(limbs: &mut [u64], at: usize, grain: usize, crt: &(impl Fn(usize, &mut [u64]) -> [u64; 3] + Sync)) -> [u64; 3] {
    let len = limbs.len();
    if len <= grain {
        return crt(at, limbs);
    }
    let (left, right) = limbs.split_at_mut(len / 2);
    let (owed, mut tail) = join(|| carry_stretches(left, at, grain, crt), || carry_stretches(right, at + len / 2, grain, crt));
    add_owed(right, &mut tail, owed);
    tail
}

// `owed` added into `limbs` then `tail`; the carry stops where it ends.
fn add_owed(limbs: &mut [u64], tail: &mut [u64; 3], owed: [u64; 3]) {
    let mut carry = 0u64;
    for i in 0.. {
        let add = owed.get(i).copied().unwrap_or(0);
        if i >= 3 && carry == 0 {
            return;
        }
        let slot = match limbs.get_mut(i) {
            Some(limb) => limb,
            None => match tail.get_mut(i - limbs.len()) {
                Some(limb) => limb,
                None => {
                    debug_assert!(add == 0 && carry == 0, "a stretch's tail carried past the product");
                    return;
                }
            },
        };
        let (sum, over1) = slot.overflowing_add(add);
        let (sum, over2) = sum.overflowing_add(carry);
        *slot = sum;
        carry = (over1 | over2) as u64;
    }
}

pub(crate) fn crt32_stretches(crt: &ScaledCrt32, res: &[&[u32]], limbs: [&mut [u64]; 3], grain: usize, tuning: &Tuning) {
    each_stretch(limbs, grain, 0, &|at, [lo, mid, hi]| {
        let mut part = [&[][..]; NTT_MAX_PRIMES];
        for (part, res) in part.iter_mut().zip(res) {
            *part = &res[at..at + lo.len()];
        }
        crt.crt(&part[..res.len()], lo, mid, hi, tuning)
    });
}

pub(crate) fn crt64_stretches(crt: &ScaledCrt64, res: [&[u64]; 3], limbs: [&mut [u64]; 3], grain: usize) {
    each_stretch(limbs, grain, 0, &|at, [lo, mid, hi]| crt.crt(res.map(|r| &r[at..at + lo.len()]), lo, mid, hi));
}

// One pool prime's convolution into the first half of `buf`, the second half its scratch.
struct Prime32<'a> {
    a: &'a [u64],
    b: Option<&'a [u64]>,
    buf: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Prime32<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let (res, second) = self.buf.split_at_mut(self.buf.len() / 2);
        with_tables32!(P, self.lent, res.len(), |tw| convolution32_on::<P>(self.a, self.b, res, tw, second, self.tuning))
    }
}

#[inline(always)]
fn convolution32_on<P: NTTPrime32>(a: &[u64], b: Option<&[u64]>, res: &mut [u32], tw: &impl NTTTwidles32<P>, second: &mut [u32], tuning: &Tuning) {
    match b {
        Some(b) => convolution32::<P>(a, Some(b), res, tw, second, tuning),
        None => convolution32::<P>(a, None, res, tw, second, tuning),
    }
}

fn primes32(primes: &[usize], sizes: &[usize], lent: Option<&[LentTables32<'_>]>, a: &[u64], b: Option<&[u64]>, mut points: &mut [u32], tuning: &Tuning) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    if !tuning.on_pool {
        for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
            let (buf, rest) = points.split_at_mut(2 * n);
            with_ntt_prime(prime, Prime32 { a, b, buf, lent: lent_at(j), tuning });
            points = rest;
        }
        return;
    }
    if let [prime] = primes {
        return with_ntt_prime(*prime, Prime32 { a, b, buf: &mut points[..2 * sizes[0]], lent: lent_at(0), tuning });
    }
    let half = primes.len() / 2;
    let (first, last) = points.split_at_mut(2 * sizes[..half].iter().sum::<usize>());
    let (lent_first, lent_last) = (lent.map(|lent| &lent[..half]), lent.map(|lent| &lent[half..]));
    join(
        || primes32(&primes[..half], &sizes[..half], lent_first, a, b, first, tuning),
        || primes32(&primes[half..], &sizes[half..], lent_last, a, b, last, tuning),
    );
}

fn prime64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, res: &mut [u64], second: &mut [u64], lent: Option<LentTables64<'_>>, tuning: &Tuning) {
    with_tables64!(Q, lent, res.len(), tuning, |tw| convolution64::<Q>(a, b, res, tw, second, tuning))
}
