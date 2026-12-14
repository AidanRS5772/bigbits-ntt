//! One prime's cyclic convolution (forward transforms, a pointwise product, one backward), and a
//! whole product, which chooses its tier.
use super::crt::{AddCarry, Carry, ScaledCrt32, ScaledCrt64, CRT32, CRT64};
use super::field::{
    as_points, by_arch, limb_residue, load_residue, on_lanes64, typed, with_ntt_prime, Flag, Kernel64, Lanes, Lanes64, Modulus,
    NTTPrime32, NTTPrime64, NTTPrimeFn, Off, On, Red, Reduce, Q1, Q2, Q3,
};
use super::size::{
    cyclic32, cyclic64, least_cyclic32, least_cyclic64, ntt_cost, ntt_size64, ntt_sizes32, size64_holding, sizes32_holding, Bound, NttError,
    NttSizes, NttTooLarge, MAX_LEN32_FIVE, MAX_LEN32_SIX, MAX_LEN64, MODULUS64, NTT_MAX_PRIMES, POINTS32, TABLE_POINTS64, TURN_POINTS32,
    TURN_POINTS64,
};
use super::transform::{core_halves, each_stretch, fills64, loaded_under, pool_grain, stretches, transform32_on, transform64, transform64_of, under, Shared};
use super::twiddles::{lend32, lend64, validate_ntt32, validate_ntt64, with_tables32, with_tables64, Lent, LentTables32, LentTables64, NTTBackward, NTTForward, NTTTwidles32, NTTTwidles64};
use super::{gpu_here, join, join3, join_if, placed, plan_threads, pool_threads, reaches, split_budget_raw, Device, Tuning};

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
pub(crate) fn load32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], grain: usize, budget: usize) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: each limb has its own slot.
        let last = Shared(unsafe { dst.as_mut_ptr().add(dst.len() - 1) });
        stretches(rest.len(), grain, budget, &|from, to| load_stretch::<P>(rest, last, from, to));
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
pub(crate) fn pointwise32<P: NTTPrime32, N: Flag>(a: &mut [u32], b: Option<&[u32]>, grain: usize, budget: usize) {
    debug_assert!(b.is_none_or(|b| b.len() >= a.len()));
    let x = Shared(a.as_mut_ptr());
    stretches(a.len(), grain, budget, &|from, to| pointwise_stretch::<P, N>(x, b, from, to));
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
pub(crate) fn load_top<P: NTTPrime32>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32], grain: usize, budget: usize) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    stretches(rest.len(), grain, budget, &|from, to| load_top_stretch::<P>(rest, dst, h, w, wp, from, to));
}

pub(crate) fn forward32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = dst.len();
    let fused = reaches(tuning.load_top_from, n)
        && n.is_power_of_two()
        && !src.is_empty()
        && src.len() - 1 <= n / 2;
    let grain = pool_grain(n, tuning);
    if !fused {
        load32::<P>(src, dst, grain, tuning.pool_budget);
        return transform32_on::<P, NTTForward>(dst, tw, tuning);
    }
    let (w, wp) = tw.core();
    load_top::<P>(src, dst, w, wp, grain, tuning.pool_budget);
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
        let (ta, tb) = tuning.split_budget(1, 1);
        join_if(tuning.on_pool(), || forward32::<P>(a, res, tw, &ta), || forward32::<P>(b, second, tw, &tb));
        Some(&*second)
    } else {
        forward32::<P>(a, res, tw, tuning);
        None
    };
    pointwise32::<P, Off>(res, second, pool_grain(n, tuning), tuning.pool_budget);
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
    load64::<Q>(rest, &mut dst[n - rest.len()..], takes, pool_grain(n, tuning), tuning.pool_budget);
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
    let start = least.min(src.len());
    load_rev64::<Q>(&src[start..start + have], limbs, takes);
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

#[inline(always)]
fn loaded64_on<V: Lanes64, Q: NTTPrime64, Two: Flag>(v: V) -> V {
    let x = v.under_any(V::splat(16 * Q::P)).under(V::splat(8 * Q::P)).under(V::splat(4 * Q::P));
    if Two::ON {
        x.under(V::splat(2 * Q::P))
    } else {
        x
    }
}

struct LoadRev64<'a, Two> {
    src: &'a [u64],
    dst: &'a mut [u64],
    _two: core::marker::PhantomData<Two>,
}

impl<Q: NTTPrime64, Two: Flag> Kernel64<Q> for LoadRev64<'_, Two> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        debug_assert!(self.src.len() == self.dst.len());
        let len = self.src.len();
        let (src, dst) = (self.src.as_ptr(), self.dst.as_mut_ptr());
        let mut i = load_rev64_lanes::<V, Q, Two>(src, dst, 0, len);
        if <V::Narrow as Lanes64>::N < V::N {
            i = load_rev64_lanes::<V::Narrow, Q, Two>(src, dst, i, len);
        }
        if <V::Narrow as Lanes64>::N > 1 {
            load_rev64_lanes::<u64, Q, Two>(src, dst, i, len);
        }
    }
}

#[inline(always)]
unsafe fn load_rev64_lanes<V: Lanes64, Q: NTTPrime64, Two: Flag>(src: *const u64, dst: *mut u64, mut i: usize, len: usize) -> usize {
    while i + V::N <= len {
        loaded64_on::<V, Q, Two>(V::load(src.add(i))).reverse().store(dst.add(len - i - V::N));
        i += V::N;
    }
    i
}

#[inline(always)]
fn load_rev64<Q: NTTPrime64>(src: &[u64], dst: &mut [u64], takes: u64) {
    debug_assert!(src.len() == dst.len());
    typed!(Two = takes == 2 => on_lanes64::<Q, _>(LoadRev64::<Two> { src, dst, _two: core::marker::PhantomData }));
}

pub(crate) fn load64<Q: NTTPrime64>(limbs: &[u64], slots: &mut [u64], takes: u64, grain: usize, budget: usize) {
    let len = limbs.len();
    if budget <= 1 || len <= grain {
        load_rev64::<Q>(limbs, slots, takes);
        return;
    }
    let (b_left, b_right) = split_budget_raw(budget, 1, 1);
    let mid = if b_left == b_right {
        len / 2
    } else {
        (((len as u128 * b_left as u128) / budget as u128) as usize).clamp(1, len - 1)
    };
    let (first, last) = limbs.split_at(mid);
    let (far, near) = slots.split_at_mut(len - mid);
    join(|| load64::<Q>(first, near, takes, grain, b_left), || load64::<Q>(last, far, takes, grain, b_right));
}

// a[i] = a[i] b[i] / 2^64 (squared with no b).
pub(crate) fn pointwise64<Q: NTTPrime64>(a: &mut [u64], b: Option<&[u64]>, grain: usize, budget: usize) {
    if budget <= 1 || a.len() <= grain {
        return on_lanes64::<Q, _>(Pointwise { a, b });
    }
    each_stretch([a], grain, budget, 0, &|at, [a]| on_lanes64::<Q, _>(Pointwise { b: b.map(|b| &b[at..at + a.len()]), a }));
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
    a.mul_hi(b).sub_mul_hi_p(m, p).vadd(p)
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
        let (ta, tb) = tuning.split_budget(1, 1);
        join_if(tuning.on_pool(), || forward64::<Q>(a, res, tw, &ta), || forward64::<Q>(b, second, tw, &tb));
        Some(&*second)
    } else {
        forward64::<Q>(a, res, tw, tuning);
        None
    };
    pointwise64::<Q>(res, second, pool_grain(n, tuning), tuning.pool_budget);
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
    // A result and a second buffer a prime when running on the pool; when running in turn, one
    // shared second buffer of the largest prime's size after the contiguous prime results.
    pub(crate) fn scratch_len(&self, tuning: &Tuning) -> usize {
        match self {
            Plan::Pool(sizes) => {
                let (work, floor) = self.work(false, tuning);
                if tuning.on_pool() || reaches(floor, work) {
                    sizes.points()
                } else {
                    let max_n = sizes.sizes().iter().copied().max().unwrap_or(0);
                    (sizes.points() + max_n).div_ceil(2)
                }
            }
            Plan::Wide(n) => {
                let (work, floor) = self.work(false, tuning);
                if in_turn64(*n, tuning.on_pool() || reaches(floor, work), tuning) { 4 * n } else { 6 * n }
            }
        }
    }

    // A result buffer a prime, packed contiguously (no second operand buffer).
    pub(crate) fn sqr_scratch_len(&self) -> usize {
        self.spectrum_len()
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

    pub(crate) fn min_size(&self) -> usize {
        match self {
            Plan::Pool(sizes) => sizes.sizes().iter().copied().min().unwrap_or(0),
            Plan::Wide(n) => *n,
        }
    }

    // Pure-integer relative transform cost for comparing discrete chunk counts (`no_std`-safe).
    fn chunk_cost(&self) -> u128 {
        match self {
            Plan::Pool(sizes) => sizes.sizes().iter().map(|&n| ntt_cost(n) as u128).sum(),
            Plan::Wide(n) => {
                let n = (*n).max(2);
                let k = n.ilog2();
                // Piecewise-linear `16 * log2(n)` in Q4 fixed point, strictly monotone in `n`.
                let frac = ((n as u128) << 4) >> k;
                let log_q4 = (k as u128) * 16 + (frac - 16);
                (n as u128).saturating_mul(log_q4.max(16))
            }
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

    // Its primes' convolutions' points (3n a prime, 2n squared) plus the 30-bit multi-prime CRT
    // pass (measured ~3/8 of a forward transform across the 5–6 primes), and its tier's pool floor.
    fn work(&self, square: bool, tuning: &Tuning) -> (usize, Option<usize>) {
        let mult = if square { 2 } else { 3 };
        match self {
            Plan::Pool(sizes) => {
                let points = sizes.points();
                let crt = points.saturating_mul(3) / 8;
                (points.saturating_mul(mult).saturating_add(crt), tuning.pool_from)
            }
            Plan::Wide(n) => (n.saturating_mul(3).saturating_mul(mult), tuning.pool_from64),
        }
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

// Either one full-length NTT or 1D overlap-add chunking over the longer operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProductMode {
    Direct(Plan),
    Chunked {
        inner: Plan,
        chunk_len: usize,
        short_cap: usize,
        lanes: usize,
    },
}

impl ProductMode {
    fn plan(&self) -> Plan {
        match *self {
            ProductMode::Direct(plan) | ProductMode::Chunked { inner: plan, .. } => plan,
        }
    }

    fn scratch_len(&self, tuning: &Tuning) -> usize {
        match *self {
            ProductMode::Direct(plan) => plan.scratch_len(tuning),
            ProductMode::Chunked { inner, short_cap, lanes, .. } => {
                let spec_words = inner.spectrum_len();
                if lanes <= 1 {
                    2 * spec_words
                } else {
                    (1 + lanes) * spec_words + (lanes - 1) * short_cap
                }
            }
        }
    }

    fn sqr_scratch_len(&self, tuning: &Tuning) -> usize {
        match *self {
            ProductMode::Direct(plan) => plan.sqr_scratch_len(),
            ProductMode::Chunked { inner, chunk_len, short_cap, .. } => {
                // Whenever `short_cap <= chunk_len`, every `a` accepted by `takes(a, a)` fits in
                // `inner` directly (`2 * a - 1 <= chunk_len + a - 1 <= inner.min_size()`).
                if short_cap <= chunk_len {
                    inner.sqr_scratch_len()
                } else {
                    self.scratch_len(tuning)
                }
            }
        }
    }
}

fn chunked_work(inner: &Plan, num_chunks: usize, tuning: &Tuning) -> (usize, Option<usize>) {
    let (points, floor) = match inner {
        Plan::Pool(sizes) => (sizes.points(), tuning.pool_from),
        Plan::Wide(n) => (n.saturating_mul(3), tuning.pool_from64),
    };
    // 1 forward transform of the short operand + 2 transforms (forward + backward) per chunk.
    let transforms = num_chunks.saturating_mul(2).saturating_add(1);
    (points.saturating_mul(transforms), floor)
}

fn plan_chunked(len_a: usize, len_b: usize, direct: Plan, tuning: &Tuning) -> Option<ProductMode> {
    tuning.chunk_from?;
    let (l, s) = (len_a.max(len_b), len_a.min(len_b));
    if l < 2usize.saturating_mul(s) {
        return None;
    }
    let direct_len = l + s - 1;

    // Prefer 30-bit `inner` whenever `2 * s` fits inside the 30-bit pool's reach and below `wide`.
    let tier32_reach = if ntt_sizes32(MAX_LEN32_FIVE, s).is_ok() {
        Some(MAX_LEN32_FIVE)
    } else if ntt_sizes32(MAX_LEN32_SIX, s).is_ok() {
        Some(MAX_LEN32_SIX)
    } else {
        None
    };
    let wide_cap = tuning.wide.map_or(usize::MAX, |w| w.saturating_sub(1));
    let tier32_max = tier32_reach.map_or(0, |r| r.min(wide_cap));
    let use_pool = tier32_max >= 2 * s && ntt_sizes32(2 * s, s).is_ok();
    let (tier_max, tier_chunk_max) = if use_pool { (tier32_max, tuning.chunk_max) } else { (MAX_LEN64, tuning.chunk_max64) };
    // Never panic when `2 * s > tier_chunk_max`; fall back to `Direct` if `2 * s > tier_max`.
    if 2 * s > tier_max {
        return None;
    }
    let upper = tier_max.min(tier_chunk_max).max(2 * s);

    // Triggers: mandatory 30-bit tier preservation (only when 30-bit truly cannot hold `direct_len`,
    // not when `tuning.wide` voluntarily picked 60-bit as faster), or same-tier performance crossover.
    let direct_pool = if use_pool {
        match direct {
            Plan::Pool(sizes) => Some(sizes),
            Plan::Wide(_) => ntt_sizes32(direct_len, s).ok(),
        }
    } else {
        None
    };
    let tier_preserve = use_pool && direct_pool.is_none();
    let same_tier = reaches(tuning.chunk_from, direct_len)
        && l >= tuning.chunk_ratio.saturating_mul(s)
        && (s >= tuning.chunk_min_short || direct_len > tier_chunk_max);
    if !tier_preserve && !same_tier {
        return None;
    }

    // Score discrete candidate chunk counts `k >= k_min >= 2` to avoid last-chunk padding waste.
    let c_max = (upper - s + 1).max(1);
    let k_min = l.div_ceil(c_max).max(2);
    let prod = (l as u128).saturating_mul(s as u128).saturating_mul(245) / 100;
    let c_star = (prod.isqrt() as usize).clamp(s, c_max);
    let candidates = [(l / c_star).max(k_min), l.div_ceil(c_star).max(k_min), k_min];

    let mut best: Option<(u128, Plan)> = None;
    for (idx, &k) in candidates.iter().enumerate() {
        if candidates[..idx].contains(&k) {
            continue;
        }
        let c_k = l.div_ceil(k);
        let need_len = c_k + s - 1;
        let inner = if use_pool {
            ntt_sizes32(need_len, s).ok().map(Plan::Pool)
        } else {
            ntt_size64(need_len, s).ok().map(Plan::Wide)
        };
        if let Some(inner) = inner {
            let score = 100u128.saturating_add(245u128.saturating_mul(k as u128)).saturating_mul(inner.chunk_cost());
            if best.is_none_or(|(least, _)| score < least) {
                best = Some((score, inner));
            }
        }
    }
    let (best_score, inner) = best?;
    let min_n = inner.min_size();
    if !tier_preserve {
        // Keep both sides in the same cost units (`Plan::Pool` vs `Plan::Pool`, `Plan::Wide` vs `Plan::Wide`).
        let direct_ref = direct_pool.map_or(direct, Plan::Pool);
        let direct_score = 345u128.saturating_mul(direct_ref.chunk_cost());
        if min_n >= direct_len || best_score.saturating_mul(100) > direct_score.saturating_mul(92) {
            return None;
        }
    }
    let chunk_len = (min_n - s + 1).min(l.div_ceil(2)).max(1);
    let num_chunks = l.div_ceil(chunk_len);
    let (total_work, floor) = chunked_work(&inner, num_chunks, tuning);
    let pooled = tuning.on_pool() || reaches(floor, total_work);

    // Hard compile-time `TABLE_SLOPE` / `SCRATCH_SLOPE` (or `SCRATCH_TURN_SLOPE` when serial) gate.
    let direct_table_budget = (Product::TABLE_SLOPE / 2)
        .saturating_mul(len_a.saturating_add(len_b))
        .saturating_add(Product::TABLE_EXTRA);
    let (scratch_slope, scratch_extra) = if pooled {
        (Product::SCRATCH_SLOPE, Product::SCRATCH_EXTRA)
    } else {
        (Product::SCRATCH_TURN_SLOPE, Product::SCRATCH_TURN_EXTRA)
    };
    let direct_scratch_budget = (scratch_slope / 2)
        .saturating_mul(len_a.saturating_add(len_b))
        .saturating_add(scratch_extra);
    let spec_words = inner.spectrum_len();
    let serial_scratch = 2usize.saturating_mul(spec_words);
    if inner.table_len() > direct_table_budget || serial_scratch > direct_scratch_budget {
        return None;
    }

    // Parallel chunk-group lane cap (`OPT-17`): cap `short_cap <= chunk_len` whenever `lanes > 1`
    // so every chunk before a group's final chunk stays inside `out_g`, and the final chunk's
    // overlap `0..s` fits inside `out_g[out_g.len() - chunk_len..]`. Uses `plan_threads()` rather
    // than `rayon::current_num_threads()` so planning/sizing queries never initialize the global
    // rayon pool and stay identical across every pool width; `product_chunked` clamps `call_lanes`
    // to the active pool at call time.
    let raw_short_cap = min_n - chunk_len + 1;
    let parallel_short_cap = raw_short_cap.min(chunk_len);
    let lanes = if parallel_short_cap >= s && num_chunks >= 2 && reaches(floor, total_work) {
        let threads = plan_threads();
        if threads <= 1 {
            1
        } else {
            let per_extra = spec_words.saturating_add(parallel_short_cap);
            let max_by_scratch = 1 + direct_scratch_budget.saturating_sub(serial_scratch) / per_extra.max(1);
            threads.min(num_chunks).min(max_by_scratch).max(1)
        }
    } else {
        1
    };
    // Cap `short_cap <= chunk_len` whenever `s <= chunk_len` (`parallel_short_cap >= s`) so both
    // parallel chunk groups (Hazard #4B) and serial `Chunked` plans halve `sqr_scratch_len()` to
    // `inner.sqr_scratch_len()` (no smooth-slack 2x blowup). When `chunk_len < s`, keep
    // `raw_short_cap` (`lanes == 1`) so `takes(l, s)` and `takes(s, s)` stay valid.
    let short_cap = if parallel_short_cap >= s { parallel_short_cap } else { raw_short_cap };
    Some(ProductMode::Chunked { inner, chunk_len, short_cap, lanes })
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
    mode: Option<ProductMode>,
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
        let mode = if len_a == 0 || len_b == 0 {
            None
        } else {
            let direct = plan(len_a, len_b, tuning)?;
            Some(plan_chunked(len_a, len_b, direct, tuning).unwrap_or(ProductMode::Direct(direct)))
        };
        Ok(Product { mode, lens: (len_a, len_b), lent: None, tuning: *tuning })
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
        Ok((product.mode.map_or(0, |mode| mode.plan().table_len()), product.scratch_len()))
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
    /// With [`SCRATCH_TURN_EXTRA`](Self::SCRATCH_TURN_EXTRA), the lower line a product's scratch
    /// is under where its primes run in turn, sharing one second buffer: under a tuning that stays
    /// off the pool ([`pool_from`](Tuning::pool_from) and [`pool_from64`](Tuning::pool_from64)
    /// both `None`, as in [`Tuning::preset(1)`](Tuning::preset) and [`Tuning::default`]). A slope
    /// of 10 on AArch64 and x86-64, of 12 on WebAssembly; holds to 135 2^38 coefficients on the
    /// 60-bit tier.
    pub const SCRATCH_TURN_SLOPE: usize = 2 * most(TURN_POINTS32.0, TURN_POINTS64.0);
    /// See [`SCRATCH_TURN_SLOPE`](Self::SCRATCH_TURN_SLOPE).
    pub const SCRATCH_TURN_EXTRA: usize = most(TURN_POINTS32.1, TURN_POINTS64.1);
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
        product.lent = product.mode.map(|mode| mode.plan().lend(tables, tuning));
        Ok(product)
    }

    #[cfg(test)]
    pub(crate) fn mode(&self) -> Option<ProductMode> {
        self.mode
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
        let Some(mode) = self.mode else {
            return false;
        };
        match mode {
            ProductMode::Direct(plan) => len_a.checked_add(len_b - 1).is_some_and(|len| plan.holds(len, len_a.min(len_b))),
            ProductMode::Chunked { inner, chunk_len, short_cap, .. } => {
                let (long, short) = (len_a.max(len_b), len_a.min(len_b));
                long.checked_add(short - 1).is_some()
                    && short <= short_cap
                    && chunk_len.checked_add(short - 1).is_some_and(|need| inner.holds(need, chunk_len.min(short)))
            }
        }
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
        self.mode.map_or(0, |mode| mode.scratch_len(&self.tuning))
    }

    /// The limbs of scratch [`sqr`](Self::sqr) takes: one packed result buffer per prime (no
    /// second operand buffer) on every direct plan — including every square plan
    /// `Product::new(n, n, ..)` — and every chunked plan with `s <= chunk_len`, and always at most
    /// [`scratch_len`](Self::scratch_len).
    pub fn sqr_scratch_len(&self) -> usize {
        self.mode.map_or(0, |mode| mode.sqr_scratch_len(&self.tuning))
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
        if let (Some(mode), true) = (self.mode, least > 0) {
            match mode {
                ProductMode::Direct(plan) => {
                    product_any(&plan, self.lent.as_ref(), a, b, Out::Carried(limbs, &mut top), scratch, &self.tuning);
                }
                ProductMode::Chunked { inner, chunk_len, short_cap, lanes } => match b {
                    None if inner.holds(least, a.len()) => {
                        product_any(&inner, self.lent.as_ref(), a, None, Out::Carried(limbs, &mut top), scratch, &self.tuning);
                    }
                    _ => {
                        let b = b.unwrap_or(a);
                        let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                        product_chunked(inner, chunk_len, short_cap, lanes, self.lent.as_ref(), long, short, limbs, &mut top, scratch, &self.tuning);
                    }
                },
            }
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
    /// With [`SCRATCH_TURN_EXTRA32`](Self::SCRATCH_TURN_EXTRA32), the lower line a 30-bit plan's
    /// scratch is under where its primes run in turn, sharing one second buffer: under a tuning
    /// that stays off the pool ([`pool_from`](Tuning::pool_from) `None`, as in
    /// [`Tuning::preset(1)`](Tuning::preset) and [`Tuning::default`]). Proved against this
    /// target's cost table when the crate is built: a slope of 10 on AArch64 and x86-64, of 12 on
    /// WebAssembly.
    pub const SCRATCH_TURN_SLOPE32: usize = 2 * TURN_POINTS32.0;
    /// See [`SCRATCH_TURN_SLOPE32`](Self::SCRATCH_TURN_SLOPE32).
    pub const SCRATCH_TURN_EXTRA32: usize = TURN_POINTS32.1;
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

    /// The `u64` words of scratch [`sqr`](Self::sqr) takes: one packed result buffer per prime (no
    /// second operand buffer), at most [`scratch_len`](Self::scratch_len).
    pub fn sqr_scratch_len(&self) -> usize {
        self.plan.map_or(0, |plan| plan.sqr_scratch_len())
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
    let need = if b.is_none() { plan.sqr_scratch_len() } else { plan.scratch_len(tuning) };
    assert!(out.holds(len) && scratch.len() >= need, "a product's outputs or its scratch are too short");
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
    let need = if b.is_none() { plan.sqr_scratch_len() } else { plan.scratch_len(tuning) };
    assert!(out.holds(len) && scratch.len() >= need, "a product's outputs or its scratch are too short");
    let (work, floor) = plan.work(b.is_none(), tuning);
    placed(floor, work, tuning, |tuning| {
        let par = tuning.on_pool();
        let grain = tuning.cut_crt.grain(len, par);
        match plan {
            Plan::Pool(sizes) => {
                let mut res: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
                let points = as_points(scratch);
                if let Some(b) = b {
                    if par {
                        let points = &mut points[..2 * sizes.points()];
                        primes32(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), a, b, points, tuning);
                        // Each prime's result is the first half of its part.
                        let mut rest = &points[..];
                        for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                            (*res, rest) = (&rest[..n], &rest[2 * n..]);
                        }
                    } else {
                        let total = sizes.points();
                        let max_n = sizes.sizes().iter().copied().max().unwrap_or(0);
                        let (results, rest) = points.split_at_mut(total);
                        let second = &mut rest[..max_n];
                        primes32_turn(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), a, b, results, second, tuning);
                        // Prime results are packed contiguously with one shared second buffer after them.
                        let mut rest = &results[..];
                        for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                            (*res, rest) = rest.split_at(n);
                        }
                    }
                } else {
                    let points = &mut points[..sizes.points()];
                    primes32_sqr(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), a, points, tuning);
                    // Prime results are packed contiguously with no second-operand gaps.
                    let mut rest = &points[..];
                    for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                        (*res, rest) = rest.split_at(n);
                    }
                }
                let (crt, res) = (CRT32.scaled(sizes), &res[..sizes.cnt]);
                match out {
                    Out::Split(limbs) => crt32_stretches(&crt, res, limbs, grain, tuning),
                    Out::Carried(out, top) => carried(out, top, grain, tuning.pool_budget, &|at, limbs| {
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
                if b.is_none() {
                    if in_turn64(n, par, tuning) {
                        prime64::<Q1>(a, None, r1, &mut [], tw(0), tuning);
                        prime64::<Q2>(a, None, r2, &mut [], tw(1), tuning);
                        prime64::<Q3>(a, None, r3, &mut [], tw(2), tuning);
                    } else {
                        join3(
                            tuning,
                            |t| prime64::<Q1>(a, None, r1, &mut [], tw(0), t),
                            |t| prime64::<Q2>(a, None, r2, &mut [], tw(1), t),
                            |t| prime64::<Q3>(a, None, r3, &mut [], tw(2), t),
                        );
                    }
                } else if in_turn64(n, par, tuning) {
                    let second = &mut seconds[..n];
                    prime64::<Q1>(a, b, r1, second, tw(0), tuning);
                    prime64::<Q2>(a, b, r2, second, tw(1), tuning);
                    prime64::<Q3>(a, b, r3, second, tw(2), tuning);
                } else {
                    let (s1, rest) = seconds.split_at_mut(n);
                    let (s2, s3) = rest.split_at_mut(n);
                    let s3 = &mut s3[..n];
                    join3(
                        tuning,
                        |t| prime64::<Q1>(a, b, r1, s1, tw(0), t),
                        |t| prime64::<Q2>(a, b, r2, s2, tw(1), t),
                        |t| prime64::<Q3>(a, b, r3, s3, tw(2), t),
                    );
                }
                let (crt, res) = (CRT64.scaled(n), [&*r1, &*r2, &*r3]);
                match out {
                    Out::Split(limbs) => crt64_stretches(&crt, res, limbs, grain, tuning.pool_budget),
                    Out::Carried(out, top) => carried(out, top, grain, tuning.pool_budget, &|at, limbs| {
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
fn carried(limbs: &mut [u64], top: &mut u64, grain: usize, budget: usize, crt: &(impl Fn(usize, &mut [u64]) -> [u64; 3] + Sync)) {
    let tail = carry_stretches(limbs, 0, grain, budget, crt);
    debug_assert!(tail[1] == 0 && tail[2] == 0, "a product carried past its limbs: {tail:x?}");
    *top = tail[0];
}

fn carry_stretches(limbs: &mut [u64], at: usize, grain: usize, budget: usize, crt: &(impl Fn(usize, &mut [u64]) -> [u64; 3] + Sync)) -> [u64; 3] {
    let len = limbs.len();
    if budget <= 1 || len <= grain {
        return crt(at, limbs);
    }
    let (b_left, b_right) = split_budget_raw(budget, 1, 1);
    let mid = if b_left == b_right {
        len / 2
    } else {
        (((len as u128 * b_left as u128) / budget as u128) as usize).clamp(1, len - 1)
    };
    let (left, right) = limbs.split_at_mut(mid);
    let (owed, mut tail) = join(
        || carry_stretches(left, at, grain, b_left, crt),
        || carry_stretches(right, at + mid, grain, b_right, crt),
    );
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
    each_stretch(limbs, grain, tuning.pool_budget, 0, &|at, [lo, mid, hi]| {
        let mut part = [&[][..]; NTT_MAX_PRIMES];
        for (part, res) in part.iter_mut().zip(res) {
            *part = &res[at..at + lo.len()];
        }
        crt.crt(&part[..res.len()], lo, mid, hi, tuning)
    });
}

pub(crate) fn crt64_stretches(crt: &ScaledCrt64, res: [&[u64]; 3], limbs: [&mut [u64]; 3], grain: usize, budget: usize) {
    each_stretch(limbs, grain, budget, 0, &|at, [lo, mid, hi]| crt.crt(res.map(|r| &r[at..at + lo.len()]), lo, mid, hi));
}

// One pool prime's convolution into the first half of `buf`, the second half its scratch.
struct Prime32<'a> {
    a: &'a [u64],
    b: &'a [u64],
    buf: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Prime32<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let (res, second) = self.buf.split_at_mut(self.buf.len() / 2);
        with_tables32!(P, self.lent, res.len(), |tw| convolution32::<P>(self.a, Some(self.b), res, tw, second, self.tuning))
    }
}

fn primes32(primes: &[usize], sizes: &[usize], lent: Option<&[LentTables32<'_>]>, a: &[u64], b: &[u64], mut points: &mut [u32], tuning: &Tuning) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    if primes.len() == 1 || !tuning.on_pool() {
        for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
            let (buf, rest) = points.split_at_mut(2 * n);
            with_ntt_prime(prime, Prime32 { a, b, buf, lent: lent_at(j), tuning });
            points = rest;
        }
        return;
    }
    let half = primes.len() / 2;
    let (first, last) = points.split_at_mut(2 * sizes[..half].iter().sum::<usize>());
    let (lent_first, lent_last) = (lent.map(|lent| &lent[..half]), lent.map(|lent| &lent[half..]));
    let (t_left, t_right) = tuning.split_budget(half, primes.len() - half);
    join(
        || primes32(&primes[..half], &sizes[..half], lent_first, a, b, first, &t_left),
        || primes32(&primes[half..], &sizes[half..], lent_last, a, b, last, &t_right),
    );
}

// One pool prime's convolution into `res` using a shared `second` buffer.
struct Prime32Turn<'a> {
    a: &'a [u64],
    b: &'a [u64],
    res: &'a mut [u32],
    second: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Prime32Turn<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        with_tables32!(P, self.lent, self.res.len(), |tw| convolution32::<P>(self.a, Some(self.b), self.res, tw, self.second, self.tuning))
    }
}

#[allow(clippy::too_many_arguments)]
fn primes32_turn(
    primes: &[usize],
    sizes: &[usize],
    lent: Option<&[LentTables32<'_>]>,
    a: &[u64],
    b: &[u64],
    mut results: &mut [u32],
    second: &mut [u32],
    tuning: &Tuning,
) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
        let (res, rest) = results.split_at_mut(n);
        with_ntt_prime(prime, Prime32Turn { a, b, res, second: &mut second[..n], lent: lent_at(j), tuning });
        results = rest;
    }
}

// One pool prime's square into `res` with no second operand buffer.
struct Prime32Sqr<'a> {
    a: &'a [u64],
    res: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Prime32Sqr<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        with_tables32!(P, self.lent, self.res.len(), |tw| convolution32::<P>(self.a, None, self.res, tw, &mut [], self.tuning))
    }
}

fn primes32_sqr(primes: &[usize], sizes: &[usize], lent: Option<&[LentTables32<'_>]>, a: &[u64], mut points: &mut [u32], tuning: &Tuning) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    if primes.len() == 1 || !tuning.on_pool() {
        for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
            let (res, rest) = points.split_at_mut(n);
            with_ntt_prime(prime, Prime32Sqr { a, res, lent: lent_at(j), tuning });
            points = rest;
        }
        return;
    }
    let half = primes.len() / 2;
    let (first, last) = points.split_at_mut(sizes[..half].iter().sum());
    let (lent_first, lent_last) = (lent.map(|lent| &lent[..half]), lent.map(|lent| &lent[half..]));
    let (t_left, t_right) = tuning.split_budget(half, primes.len() - half);
    join(
        || primes32_sqr(&primes[..half], &sizes[..half], lent_first, a, first, &t_left),
        || primes32_sqr(&primes[half..], &sizes[half..], lent_last, a, last, &t_right),
    );
}

fn prime64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, res: &mut [u64], second: &mut [u64], lent: Option<LentTables64<'_>>, tuning: &Tuning) {
    with_tables64!(Q, lent, res.len(), tuning, |tw| convolution64::<Q>(a, b, res, tw, second, tuning))
}

// GPU chunked re-planning thresholds: CPU `plan_chunked` sizes chunks for L1/L2 cache (`~isqrt(l*s)`),
// which can drop to 1.6K–32K points when `s` is small and starve GPU occupancy across hundreds of
// tiny dispatches. Because GPU chunking uses zero host scratch, `on_device_chunked` can lift tiny
// chunks into the GPU occupancy sweet spot while staying within `chunk_max` / `chunk_max64` and
// `device_wide`, falling back to the base plan if a larger chunk exceeds VRAM budgets.
#[cfg(feature = "wgpu")]
const GPU_MIN_CHUNK32: usize = 1 << 17;
#[cfg(feature = "wgpu")]
const GPU_TARGET_CHUNK32: usize = 1 << 18;
#[cfg(feature = "wgpu")]
const GPU_MIN_CHUNK64: usize = 1 << 16;
#[cfg(feature = "wgpu")]
const GPU_TARGET_CHUNK64: usize = 1 << 17;

#[cfg(feature = "wgpu")]
pub(crate) fn gpu_chunk_plan32(l: usize, s: usize, base_sizes: NttSizes, base_chunk_len: usize, tuning: &Tuning) -> (NttSizes, usize) {
    let base_min_n = base_sizes.sizes().iter().copied().min().unwrap_or(0);
    let least = l + s - 1;
    let wide_cap = tuning.device_wide.map_or(usize::MAX, |w| w.saturating_sub(1));
    let upper = tuning.chunk_max.min(wide_cap).min(least);
    if base_min_n >= GPU_MIN_CHUNK32.min(upper) || l <= base_chunk_len || upper < 2usize.saturating_mul(s) {
        return (base_sizes, base_chunk_len);
    }
    let target_n = GPU_TARGET_CHUNK32.min(upper);
    let c_max = upper.saturating_sub(s).saturating_add(1).max(base_chunk_len);
    let k_min = l.div_ceil(c_max).max(2);
    let c_target = target_n.saturating_sub(s).saturating_add(1).clamp(base_chunk_len, c_max);
    let candidates = [(l / c_target).max(k_min), l.div_ceil(c_target).max(k_min), k_min];
    let mut best: Option<(u128, NttSizes)> = None;
    for (idx, &k) in candidates.iter().enumerate() {
        if candidates[..idx].contains(&k) {
            continue;
        }
        let c_k = l.div_ceil(k);
        let need = c_k + s - 1;
        if need > upper {
            continue;
        }
        if let Ok(sizes) = ntt_sizes32(need, s) {
            let min_n = sizes.sizes().iter().copied().min().unwrap_or(0);
            if min_n >= least || min_n <= base_min_n {
                continue;
            }
            let score = 100u128.saturating_add(245u128.saturating_mul(k as u128)).saturating_mul(Plan::Pool(sizes).chunk_cost());
            if best.is_none_or(|(least_s, _)| score < least_s) {
                best = Some((score, sizes));
            }
        }
    }
    if let Some((_, sizes)) = best {
        let min_n = sizes.sizes().iter().copied().min().unwrap_or(0);
        let chunk_len = (min_n - s + 1).min(c_max).min(l.div_ceil(2)).max(1);
        (sizes, chunk_len)
    } else {
        (base_sizes, base_chunk_len)
    }
}

// Prefer low-odd-part 60-bit sizes (`odd in {1, 3, 5, 9}`) on GPU so chunk transforms run in a
// single outer trip without register-heavy 27/45/135 multi-trip stages; fall back to `ntt_size64`
// if no low-odd-part size fits under `cap`.
#[cfg(feature = "wgpu")]
fn gpu_size64(need: usize, terms: usize, cap: usize) -> Result<usize, NttTooLarge> {
    let plain = ntt_size64(need, terms)?;
    let mut best: Option<usize> = None;
    for odd in [1usize, 3, 5, 9] {
        let q = need.div_ceil(odd);
        let Some(two) = q.checked_next_power_of_two() else {
            continue;
        };
        let Some(size) = odd.checked_mul(two) else {
            continue;
        };
        if size < cap && ntt_size64(size, terms) == Ok(size) && best.is_none_or(|b| size < b) {
            best = Some(size);
        }
    }
    Ok(best.unwrap_or(plain))
}

#[cfg(feature = "wgpu")]
pub(crate) fn gpu_chunk_plan64(l: usize, s: usize, base_n: usize, base_chunk_len: usize, tuning: &Tuning) -> (usize, usize) {
    let least = l + s - 1;
    let upper = tuning.chunk_max64.min(least);
    if base_n >= GPU_MIN_CHUNK64.min(upper) || l <= base_chunk_len || upper < 2usize.saturating_mul(s) {
        return (base_n, base_chunk_len);
    }
    let target_n = GPU_TARGET_CHUNK64.min(upper);
    let c_max = upper.saturating_sub(s).saturating_add(1).max(base_chunk_len);
    let k_min = l.div_ceil(c_max).max(2);
    let c_target = target_n.saturating_sub(s).saturating_add(1).clamp(base_chunk_len, c_max);
    let candidates = [(l / c_target).max(k_min), l.div_ceil(c_target).max(k_min), k_min];
    let mut best: Option<(u128, usize)> = None;
    for (idx, &k) in candidates.iter().enumerate() {
        if candidates[..idx].contains(&k) {
            continue;
        }
        let c_k = l.div_ceil(k);
        let need = c_k + s - 1;
        if need > upper {
            continue;
        }
        if let Ok(n) = gpu_size64(need, s, least) {
            if n >= least || n <= base_n {
                continue;
            }
            let score = 100u128.saturating_add(245u128.saturating_mul(k as u128)).saturating_mul(Plan::Wide(n).chunk_cost());
            if best.is_none_or(|(least_s, _)| score < least_s) {
                best = Some((score, n));
            }
        }
    }
    if let Some((_, n)) = best {
        let chunk_len = (n - s + 1).min(c_max).min(l.div_ceil(2)).max(1);
        (n, chunk_len)
    } else {
        (base_n, base_chunk_len)
    }
}

#[cfg(feature = "wgpu")]
fn on_device_chunked(inner: Plan, chunk_len: usize, long: &[u64], short: &[u64], out: &mut [u64], top: &mut u64, tuning: &Tuning) -> bool {
    let least = long.len() + short.len() - 1;
    if !reaches(tuning.device_from, least) {
        return false;
    }
    let chunk_need = chunk_len.min(long.len()) + short.len() - 1;
    let terms = short.len().min(chunk_len);
    if !reaches(tuning.device_wide, chunk_need) {
        // When the whole product already fits inside the 30-bit cache/VRAM target (`chunk_max`)
        // without crossing `device_wide`, a single direct GPU convolution avoids per-chunk
        // dispatch overhead and low small-grid occupancy while requiring zero host scratch.
        if least <= tuning.chunk_max && !reaches(tuning.device_wide, least) {
            if let Ok(direct_sizes) = ntt_sizes32(least, short.len()) {
                match super::gpu::product(&direct_sizes, long, Some(short), Out::Carried(&mut *out, &mut *top), tuning) {
                    Ok(()) => return true,
                    Err(e) if !e.too_large => return false,
                    Err(_) => super::gpu::release_buffers(),
                }
            }
        }
        let sizes = match inner {
            Plan::Pool(sizes) => Ok(sizes),
            Plan::Wide(_) => ntt_sizes32(chunk_need, terms),
        };
        if let Ok(sizes) = sizes {
            let (gpu_sizes, gpu_chunk_len) = gpu_chunk_plan32(long.len(), short.len(), sizes, chunk_len, tuning);
            return match super::gpu::product_chunked32(&gpu_sizes, gpu_chunk_len, long, short, out, top, tuning) {
                Ok(()) => true,
                Err(e) if e.too_large && (gpu_sizes != sizes || gpu_chunk_len != chunk_len) => {
                    super::gpu::product_chunked32(&sizes, chunk_len, long, short, out, top, tuning).is_ok()
                }
                Err(_) => false,
            };
        }
    }
    if least <= tuning.chunk_max64 {
        if let Ok(direct_n) = ntt_size64(least, short.len()) {
            match super::gpu::product64_whole(direct_n, long, Some(short), Out::Carried(&mut *out, &mut *top), tuning) {
                Ok(()) => return true,
                Err(e) if !e.too_large => return false,
                Err(_) => {}
            }
        }
    }
    let n = match inner {
        Plan::Wide(n) => Ok(n),
        Plan::Pool(_) => ntt_size64(chunk_need, terms),
    };
    let Ok(n) = n else {
        return false;
    };
    let (gpu_n, gpu_chunk_len) = gpu_chunk_plan64(long.len(), short.len(), n, chunk_len, tuning);
    match super::gpu::product_chunked64(gpu_n, gpu_chunk_len, long, short, out, top, tuning) {
        Ok(()) => true,
        Err(e) if e.too_large && (gpu_n != n || gpu_chunk_len != chunk_len) => {
            super::gpu::product_chunked64(n, chunk_len, long, short, out, top, tuning).is_ok()
        }
        Err(_) => false,
    }
}

pub(crate) fn chunked_call_lanes(lanes: usize, on_pool: bool, active_threads: usize, k: usize, s: usize, chunk_len: usize) -> usize {
    if lanes > 1 && on_pool && active_threads > 1 {
        let min_chunks_per_group = s.div_ceil(chunk_len).max(1);
        lanes.min(active_threads).min(k / min_chunks_per_group).max(1)
    } else {
        1
    }
}

// 1D overlap-add chunked multiplication over `long` (`l >= s >= 1`): transforms `short` once into
// `b_spec`, then streams chunks of `long` (on GPU if accepted, else serially or across parallel
// chunk groups on the CPU).
#[allow(clippy::too_many_arguments)]
fn product_chunked(
    inner: Plan,
    chunk_len: usize,
    short_cap: usize,
    lanes: usize,
    lent: Option<&Lent<'_>>,
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    top: &mut u64,
    scratch: &mut [u64],
    tuning: &Tuning,
) {
    let (l, s) = (long.len(), short.len());
    debug_assert!(l >= s && s >= 1 && chunk_len >= 1 && out.len() == l + s - 1);
    #[cfg(feature = "wgpu")]
    if on_device_chunked(inner, chunk_len, long, short, out, top, tuning) {
        #[cfg(test)]
        super::gpu::PRODUCTS.set(super::gpu::PRODUCTS.get() + 1);
        return;
    }
    let k = l.div_ceil(chunk_len);
    let (total_work, floor) = chunked_work(&inner, k, tuning);
    placed(floor, total_work, tuning, |t| {
        let spec_words = inner.spectrum_len();
        let active_threads = if t.on_pool() { pool_threads().min(t.pool_budget) } else { 1 };
        let call_lanes = chunked_call_lanes(lanes, t.on_pool(), active_threads, k, s, chunk_len);
        let (b_spec, rest) = scratch.split_at_mut(spec_words);
        let (work_all, rest) = rest.split_at_mut(call_lanes * spec_words);
        let tails = if call_lanes > 1 { &mut rest[..(call_lanes - 1) * short_cap] } else { &mut [] };

        // Step 1: transform `short` once into `b_spec`.
        forward_spec(&inner, lent, short, b_spec, t);

        // Build CRT constants once and share by reference across all chunks and lanes.
        let mut run = |crt: ChunkCrt<'_>| {
            if call_lanes == 1 {
                // Step 2: serial chunk loop (parallelizing inside each chunk if `t.on_pool()`).
                *top = run_chunk_range(&crt, lent, long, short, b_spec, work_all, out, None, 0, k, chunk_len, t);
                return;
            }

            // Step 3: parallel chunk groups writing to strictly disjoint slices of `out` + private
            // `short_cap`-limb tail buffers, followed by one linear serial tail stitch.
            // Keep `lane_t` pooled when `k` splits unevenly across lanes (e.g., 3 chunks on 2 threads)
            // so early-finishing threads can steal inner prime work from heavier lanes.
            let balanced = k.is_multiple_of(call_lanes) || k >= 3 * call_lanes;
            let lane_t = if call_lanes >= active_threads && balanced { t.unpooled() } else { *t };
            let mut final_top = run_chunk_groups(
                &crt,
                lent,
                long,
                short,
                b_spec,
                work_all,
                tails,
                out,
                0,
                call_lanes,
                call_lanes,
                k,
                chunk_len,
                short_cap,
                &lane_t,
            );
            for g in 0..call_lanes - 1 {
                let c1 = (g + 1) * k / call_lanes;
                let start = c1 * chunk_len;
                let tail = &tails[g * short_cap..g * short_cap + s];
                add_tail(&mut out[start..], &mut final_top, tail);
            }
            *top = final_top;
        };
        match inner {
            Plan::Pool(sizes) => {
                let scaled = CRT32.scaled(&sizes);
                run(ChunkCrt::Pool(sizes, &scaled));
            }
            Plan::Wide(n) => {
                let scaled = CRT64.scaled(n);
                run(ChunkCrt::Wide(n, &scaled));
            }
        }
    });
}

enum ChunkCrt<'a> {
    Pool(NttSizes, &'a ScaledCrt32),
    Wide(usize, &'a ScaledCrt64),
}

// Forward-transform `src` across all primes of `plan` into a packed spectrum slice `dst`.
fn forward_spec(plan: &Plan, lent: Option<&Lent<'_>>, src: &[u64], dst: &mut [u64], tuning: &Tuning) {
    match plan {
        Plan::Pool(sizes) => {
            let pts = &mut as_points(dst)[..sizes.points()];
            forward_primes32(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), src, pts, tuning);
        }
        Plan::Wide(n) => {
            let n = *n;
            let (b1, rest) = dst[..3 * n].split_at_mut(n);
            let (b2, b3) = rest.split_at_mut(n);
            let tw = |j: usize| lent.map(|lent| lent.wide(j));
            join3(
                tuning,
                |t| forward_prime64::<Q1>(src, b1, tw(0), t),
                |t| forward_prime64::<Q2>(src, b2, tw(1), t),
                |t| forward_prime64::<Q3>(src, b3, tw(2), t),
            );
        }
    }
}

struct ForwardPrime32<'a> {
    src: &'a [u64],
    dst: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for ForwardPrime32<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        with_tables32!(P, self.lent, self.dst.len(), |tw| forward32::<P>(self.src, self.dst, tw, self.tuning))
    }
}

fn forward_primes32(primes: &[usize], sizes: &[usize], lent: Option<&[LentTables32<'_>]>, src: &[u64], mut pts: &mut [u32], tuning: &Tuning) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    if primes.len() == 1 || !tuning.on_pool() {
        for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
            let (buf, rest) = pts.split_at_mut(n);
            with_ntt_prime(prime, ForwardPrime32 { src, dst: buf, lent: lent_at(j), tuning });
            pts = rest;
        }
        return;
    }
    let half = primes.len() / 2;
    let (first, last) = pts.split_at_mut(sizes[..half].iter().sum());
    let (lent_first, lent_last) = (lent.map(|lent| &lent[..half]), lent.map(|lent| &lent[half..]));
    let (t_left, t_right) = tuning.split_budget(half, primes.len() - half);
    join(
        || forward_primes32(&primes[..half], &sizes[..half], lent_first, src, first, &t_left),
        || forward_primes32(&primes[half..], &sizes[half..], lent_last, src, last, &t_right),
    );
}

fn forward_prime64<Q: NTTPrime64>(src: &[u64], dst: &mut [u64], lent: Option<LentTables64<'_>>, tuning: &Tuning) {
    with_tables64!(Q, lent, dst.len(), tuning, |tw| forward64::<Q>(src, dst, tw, tuning))
}

struct ChunkPrime32<'a> {
    chunk: &'a [u64],
    b_spec: &'a [u32],
    work: &'a mut [u32],
    lent: Option<LentTables32<'a>>,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for ChunkPrime32<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let n = self.work.len();
        with_tables32!(P, self.lent, n, |tw| {
            forward32::<P>(self.chunk, self.work, tw, self.tuning);
            pointwise32::<P, Off>(self.work, Some(self.b_spec), pool_grain(n, self.tuning), self.tuning.pool_budget);
            transform32_on::<P, NTTBackward>(self.work, tw, self.tuning);
        })
    }
}

fn chunk_primes32(
    primes: &[usize],
    sizes: &[usize],
    lent: Option<&[LentTables32<'_>]>,
    chunk: &[u64],
    mut b_pts: &[u32],
    mut work_pts: &mut [u32],
    tuning: &Tuning,
) {
    let lent_at = |j: usize| lent.map(|lent| lent[j]);
    if primes.len() == 1 || !tuning.on_pool() {
        for (j, (&prime, &n)) in primes.iter().zip(sizes).enumerate() {
            let (b_j, b_rest) = b_pts.split_at(n);
            let (w_j, w_rest) = work_pts.split_at_mut(n);
            with_ntt_prime(prime, ChunkPrime32 { chunk, b_spec: b_j, work: w_j, lent: lent_at(j), tuning });
            (b_pts, work_pts) = (b_rest, w_rest);
        }
        return;
    }
    let half = primes.len() / 2;
    let split = sizes[..half].iter().sum();
    let (b_first, b_last) = b_pts.split_at(split);
    let (w_first, w_last) = work_pts.split_at_mut(split);
    let (lent_first, lent_last) = (lent.map(|lent| &lent[..half]), lent.map(|lent| &lent[half..]));
    let (t_left, t_right) = tuning.split_budget(half, primes.len() - half);
    join(
        || chunk_primes32(&primes[..half], &sizes[..half], lent_first, chunk, b_first, w_first, &t_left),
        || chunk_primes32(&primes[half..], &sizes[half..], lent_last, chunk, b_last, w_last, &t_right),
    );
}

fn chunk_prime64<Q: NTTPrime64>(chunk: &[u64], b_spec: &[u64], work: &mut [u64], lent: Option<LentTables64<'_>>, tuning: &Tuning) {
    let n = work.len();
    with_tables64!(Q, lent, n, tuning, |tw| {
        forward64::<Q>(chunk, work, tw, tuning);
        pointwise64::<Q>(work, Some(b_spec), pool_grain(n, tuning), tuning.pool_budget);
        transform64::<Q, NTTBackward>(work, tw, tuning, 16);
    })
}

fn crt32_add<O: Flag>(crt: &ScaledCrt32, res: &[&[u32]], from: usize, dst: &mut [u64], carry: &mut AddCarry<O>, tuning: &Tuning) {
    if dst.is_empty() {
        return;
    }
    let mut part = [&[][..]; NTT_MAX_PRIMES];
    for (part, res) in part.iter_mut().zip(res) {
        *part = &res[from..from + dst.len()];
    }
    crt.crt_into(&part[..res.len()], dst.len(), [dst, &mut [], &mut []], carry, tuning);
}

fn crt64_add<O: Flag>(crt: &ScaledCrt64, res: [&[u64]; 3], from: usize, dst: &mut [u64], carry: &mut AddCarry<O>) {
    if dst.is_empty() {
        return;
    }
    let part = res.map(|r| &r[from..from + dst.len()]);
    crt.crt_into(part, dst.len(), [dst, &mut [], &mut []], carry);
}

// Run chunks `[c0..c1)` sequentially into `out_g` (starting at global limb `c0 * chunk_len`).
// When `tail_g` is `Some(tail)`, group `g < call_lanes - 1`'s final chunk spills its upper `s`
// limbs into `tail[..s]` and returns 0; when `None`, writes all limbs through `least` and returns
// the product's top limb.
#[allow(clippy::too_many_arguments)]
fn run_chunk_range(
    crt: &ChunkCrt<'_>,
    lent: Option<&Lent<'_>>,
    long: &[u64],
    short: &[u64],
    b_spec: &[u64],
    work: &mut [u64],
    out_g: &mut [u64],
    mut tail_g: Option<&mut [u64]>,
    c0: usize,
    c1: usize,
    chunk_len: usize,
    tuning: &Tuning,
) -> u64 {
    let (l, s) = (long.len(), short.len());
    let mut pending_top = 0u64;
    for i in c0..c1 {
        let base = i * chunk_len;
        let ci = (l - base).min(chunk_len);
        let mi = ci + s - 1;
        let chunk = &long[base..base + ci];
        let local = (i - c0) * chunk_len;
        let overlap = if i > c0 { s } else { 0 };
        let is_spill = i + 1 == c1 && tail_g.is_some();

        match crt {
            ChunkCrt::Pool(sizes, scaled) => {
                let b_pts = &as_points_ref(b_spec)[..sizes.points()];
                let work_pts = &mut as_points(work)[..sizes.points()];
                chunk_primes32(sizes.primes(), sizes.sizes(), lent.map(Lent::pool), chunk, b_pts, work_pts, tuning);
                let mut res: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
                let mut rest = &work_pts[..];
                for (slot, &n) in res.iter_mut().zip(sizes.sizes()) {
                    (*slot, rest) = rest.split_at(n);
                }
                let res = &res[..sizes.cnt];
                if is_spill {
                    let tail = &mut tail_g.as_deref_mut().unwrap()[..s];
                    let dst = &mut out_g[local..local + chunk_len];
                    let mut carry = if overlap > 0 {
                        dst[overlap - 1] = pending_top;
                        let mut c_on = AddCarry::<On>::default();
                        crt32_add(scaled, res, 0, &mut dst[..overlap], &mut c_on, tuning);
                        c_on.into_overlap::<Off>()
                    } else {
                        AddCarry::<Off>::default()
                    };
                    crt32_add(scaled, res, overlap, &mut dst[overlap..], &mut carry, tuning);
                    let spill = s - 1;
                    if spill > 0 {
                        crt32_add(scaled, res, chunk_len, &mut tail[..spill], &mut carry, tuning);
                    }
                    tail[spill] = carry.top();
                } else {
                    let dst = &mut out_g[local..local + mi];
                    let grain = if tail_g.is_none() { tuning.cut_crt.grain(mi, tuning.on_pool()) } else { usize::MAX };
                    if overlap > 0 {
                        dst[overlap - 1] = pending_top;
                        if grain < usize::MAX {
                            let (ov, rest) = dst.split_at_mut(overlap);
                            let owed0 = carry_stretches(ov, 0, grain, tuning.pool_budget, &|at, limbs| {
                                let mut carry = AddCarry::<On>::default();
                                crt32_add(scaled, res, at, limbs, &mut carry, tuning);
                                carry.tail()
                            });
                            let tail = if rest.is_empty() {
                                owed0
                            } else {
                                let mut tail = carry_stretches(rest, overlap, grain, tuning.pool_budget, &|at, limbs| {
                                    let mut carry = AddCarry::<Off>::default();
                                    crt32_add(scaled, res, at, limbs, &mut carry, tuning);
                                    carry.tail()
                                });
                                add_owed(rest, &mut tail, owed0);
                                tail
                            };
                            debug_assert!(tail[1] == 0 && tail[2] == 0, "a chunked product carried past its limbs: {tail:x?}");
                            pending_top = tail[0];
                        } else {
                            let mut carry = AddCarry::<On>::default();
                            crt32_add(scaled, res, 0, &mut dst[..overlap], &mut carry, tuning);
                            let mut carry = carry.into_overlap::<Off>();
                            crt32_add(scaled, res, overlap, &mut dst[overlap..], &mut carry, tuning);
                            pending_top = carry.top();
                        }
                    } else if grain < usize::MAX {
                        carried(dst, &mut pending_top, grain, tuning.pool_budget, &|at, limbs| {
                            let mut carry = AddCarry::<Off>::default();
                            crt32_add(scaled, res, at, limbs, &mut carry, tuning);
                            carry.tail()
                        });
                    } else {
                        let mut carry = AddCarry::<Off>::default();
                        crt32_add(scaled, res, 0, dst, &mut carry, tuning);
                        pending_top = carry.top();
                    }
                }
            }
            ChunkCrt::Wide(n, scaled) => {
                let n = *n;
                let (b1, b_rest) = b_spec[..3 * n].split_at(n);
                let (b2, b3) = b_rest.split_at(n);
                let (w1, w_rest) = work[..3 * n].split_at_mut(n);
                let (w2, w3) = w_rest.split_at_mut(n);
                let tw = |j: usize| lent.map(|lent| lent.wide(j));
                join3(
                    tuning,
                    |t| chunk_prime64::<Q1>(chunk, b1, w1, tw(0), t),
                    |t| chunk_prime64::<Q2>(chunk, b2, w2, tw(1), t),
                    |t| chunk_prime64::<Q3>(chunk, b3, w3, tw(2), t),
                );
                let res = [&*w1, &*w2, &*w3];
                if is_spill {
                    let tail = &mut tail_g.as_deref_mut().unwrap()[..s];
                    let dst = &mut out_g[local..local + chunk_len];
                    let mut carry = if overlap > 0 {
                        dst[overlap - 1] = pending_top;
                        let mut c_on = AddCarry::<On>::default();
                        crt64_add(scaled, res, 0, &mut dst[..overlap], &mut c_on);
                        c_on.into_overlap::<Off>()
                    } else {
                        AddCarry::<Off>::default()
                    };
                    crt64_add(scaled, res, overlap, &mut dst[overlap..], &mut carry);
                    let spill = s - 1;
                    if spill > 0 {
                        crt64_add(scaled, res, chunk_len, &mut tail[..spill], &mut carry);
                    }
                    tail[spill] = carry.top();
                } else {
                    let dst = &mut out_g[local..local + mi];
                    let grain = if tail_g.is_none() { tuning.cut_crt.grain(mi, tuning.on_pool()) } else { usize::MAX };
                    if overlap > 0 {
                        dst[overlap - 1] = pending_top;
                        if grain < usize::MAX {
                            let (ov, rest) = dst.split_at_mut(overlap);
                            let owed0 = carry_stretches(ov, 0, grain, tuning.pool_budget, &|at, limbs| {
                                let mut carry = AddCarry::<On>::default();
                                crt64_add(scaled, res, at, limbs, &mut carry);
                                carry.tail()
                            });
                            let tail = if rest.is_empty() {
                                owed0
                            } else {
                                let mut tail = carry_stretches(rest, overlap, grain, tuning.pool_budget, &|at, limbs| {
                                    let mut carry = AddCarry::<Off>::default();
                                    crt64_add(scaled, res, at, limbs, &mut carry);
                                    carry.tail()
                                });
                                add_owed(rest, &mut tail, owed0);
                                tail
                            };
                            debug_assert!(tail[1] == 0 && tail[2] == 0, "a chunked product carried past its limbs: {tail:x?}");
                            pending_top = tail[0];
                        } else {
                            let mut carry = AddCarry::<On>::default();
                            crt64_add(scaled, res, 0, &mut dst[..overlap], &mut carry);
                            let mut carry = carry.into_overlap::<Off>();
                            crt64_add(scaled, res, overlap, &mut dst[overlap..], &mut carry);
                            pending_top = carry.top();
                        }
                    } else if grain < usize::MAX {
                        carried(dst, &mut pending_top, grain, tuning.pool_budget, &|at, limbs| {
                            let mut carry = AddCarry::<Off>::default();
                            crt64_add(scaled, res, at, limbs, &mut carry);
                            carry.tail()
                        });
                    } else {
                        let mut carry = AddCarry::<Off>::default();
                        crt64_add(scaled, res, 0, dst, &mut carry);
                        pending_top = carry.top();
                    }
                }
            }
        }
    }
    pending_top
}

// Reinterpret read-only `u64` words as twice as many `u32` points (packed 30-bit spectrum).
fn as_points_ref(words: &[u64]) -> &[u32] {
    // SAFETY: `u32` has stricter-or-equal alignment and no invalid bit patterns.
    unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u32, 2 * words.len()) }
}

// Execute parallel chunk groups `[g0..g1)` recursively via `join`, with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn run_chunk_groups(
    crt: &ChunkCrt<'_>,
    lent: Option<&Lent<'_>>,
    long: &[u64],
    short: &[u64],
    b_spec: &[u64],
    work: &mut [u64],
    tails: &mut [u64],
    out: &mut [u64],
    g0: usize,
    g1: usize,
    call_lanes: usize,
    k: usize,
    chunk_len: usize,
    short_cap: usize,
    tuning: &Tuning,
) -> u64 {
    if g1 - g0 == 1 {
        let c0 = g0 * k / call_lanes;
        let c1 = (g0 + 1) * k / call_lanes;
        let tail = if g0 + 1 < call_lanes { Some(tails) } else { None };
        return run_chunk_range(crt, lent, long, short, b_spec, work, out, tail, c0, c1, chunk_len, tuning);
    }
    let mid = (g0 + g1) / 2;
    let c_g0 = g0 * k / call_lanes;
    let c_mid = mid * k / call_lanes;
    let spec_words = match crt {
        ChunkCrt::Pool(sizes, _) => sizes.points().div_ceil(2),
        ChunkCrt::Wide(n, _) => 3 * n,
    };
    let (out_l, out_r) = out.split_at_mut((c_mid - c_g0) * chunk_len);
    let (work_l, work_r) = work.split_at_mut((mid - g0) * spec_words);
    let (tails_l, tails_r) = tails.split_at_mut((mid - g0) * short_cap);
    let (t_left, t_right) = tuning.split_budget(mid - g0, g1 - mid);
    let (_, top) = join(
        || run_chunk_groups(crt, lent, long, short, b_spec, work_l, tails_l, out_l, g0, mid, call_lanes, k, chunk_len, short_cap, &t_left),
        || run_chunk_groups(crt, lent, long, short, b_spec, work_r, tails_r, out_r, mid, g1, call_lanes, k, chunk_len, short_cap, &t_right),
    );
    top
}

// Add group `g`'s `s`-limb overlap tail into `dst` (starting at `c1_g * chunk_len`), propagating
// any carry through `dst` and into `top`.
fn add_tail(dst: &mut [u64], top: &mut u64, tail: &[u64]) {
    debug_assert!(dst.len() >= tail.len());
    let mut carry = 0u64;
    for (slot, &add) in dst.iter_mut().zip(tail) {
        let (s0, c0) = slot.overflowing_add(add);
        let (s1, c1) = s0.overflowing_add(carry);
        *slot = s1;
        carry = (c0 | c1) as u64;
    }
    if carry != 0 {
        for slot in &mut dst[tail.len()..] {
            let (s, c) = slot.overflowing_add(1);
            *slot = s;
            if !c {
                return;
            }
        }
        let (s, c) = (*top).overflowing_add(1);
        *top = s;
        debug_assert!(!c, "parallel chunk tail stitch carried past the product");
    }
}
