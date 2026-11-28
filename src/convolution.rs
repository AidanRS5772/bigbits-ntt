//! One prime's cyclic convolution (forward transforms, a pointwise product, one backward), and a
//! whole product, which chooses its tier.
use super::crt::{ScaledCrt32, ScaledCrt64, CRT32, CRT64};
use super::field::{
    by_arch, limb_residue, load_residue, on_lanes64, with_ntt_prime, Kernel64, Lanes, Lanes64, Modulus,
    NTTPrime32, NTTPrime64, NTTPrimeFn, Red, Reduce, Q1, Q2, Q3,
};
use super::size::{ntt_size64, ntt_sizes32, NttSizes, NttTooLarge, NTT_MAX_PRIMES};
use super::transform::{core_halves, each_stretch, fills64, loaded_under, pool_grain, stretches, transform32, transform64, transform64_of, under, Shared};
use super::twiddles::{dyn_ntt_table32, dyn_ntt_table64, short_ntt_table64, NTTBackward, NTTForward, NTTTwidles32, NTTTwidles64};
use super::{join, join_if, placed, Tuning};

// The residues of the limbs [from, to) of `src`, limb j at slot `last - j`.
#[inline(always)]
unsafe fn load_range<V: Lanes, P: NTTPrime32>(
    src: *const u64,
    last: *mut u32,
    (from, to): (usize, usize),
) {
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

// The first limb at slot 0 and zeros as far as the other limbs reach back from the end. Gives those
// limbs.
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

// Limbs [from, to) of an operand's rest: in lanes while whole vectors go, then a limb at a time.
#[inline(always)]
pub(crate) unsafe fn load_stretch_on<V: Lanes, P: NTTPrime32>(rest: &[u64], last: Shared, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    load_range::<V, P>(rest.as_ptr(), last.0, (from, whole));
    load_range::<u32, P>(rest.as_ptr(), last.0, (whole, to));
}

by_arch!(fn load_stretch<P: NTTPrime32>(rest: &[u64], last: Shared, from: usize, to: usize) => load_stretch_on);

// The operand's residues in [0, 2p), limb j at slot (n - j) mod n (both directions use one root,
// which the negated index makes up for), the rest in stretches of `grain` across the pool.
#[inline(always)]
pub(crate) fn load32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], grain: usize) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: limb j goes to slot n - 1 - j alone, so stretches of j share no slot.
        let last = Shared(unsafe { dst.as_mut_ptr().add(dst.len() - 1) });
        stretches(rest.len(), grain, &|from, to| load_stretch::<P>(rest, last, from, to));
    }
}

// a[i] = a[i] b[i] / 2^32 for i in [from, to), wide from values in [0, 2p).
#[inline(always)]
unsafe fn pointwise_range<V: Lanes, P: NTTPrime32>(
    a: *mut u32,
    b: *const u32,
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let p_inv = V::splat(P::P_INV.wrapping_neg());
    let mut i = from;
    while i < to {
        let prod = Red::pointwise(V::load(a.add(i)), V::load(b.add(i)), p_inv, &m);
        prod.store(a.add(i));
        i += V::N;
    }
}

// That over a's points [from, to), by a itself with no b.
#[inline(always)]
pub(crate) unsafe fn pointwise_stretch_on<V: Lanes, P: NTTPrime32>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) {
    let b = b.map_or(a.0 as *const u32, |b| b.as_ptr());
    let whole = to - (to - from) % V::N;
    pointwise_range::<V, P>(a.0, b, (from, whole));
    pointwise_range::<u32, P>(a.0, b, (whole, to));
}

by_arch!(fn pointwise_stretch<P: NTTPrime32>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) => pointwise_stretch_on);

// a[i] = a[i] b[i] / 2^32 in stretches of `grain` across the pool. Out of line, so a convolution
// stays small enough to inline.
#[inline(never)]
pub(crate) fn pointwise32<P: NTTPrime32>(a: &mut [u32], b: Option<&[u32]>, grain: usize) {
    debug_assert!(b.is_none_or(|b| b.len() >= a.len()));
    let x = Shared(a.as_mut_ptr());
    stretches(a.len(), grain, &|from, to| pointwise_stretch::<P>(x, b, from, to));
}

// The load and the forward transform's widest layer in one pass (a power of two of points, an
// operand that ends in the upper half): the lower half is zero but for point 0, so the butterfly is
// (0, y) -> (y, -y w^j). Limbs [from, to) past the first; limb i sits at j = h - 1 - i.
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

// The fused load's points 0 and h (the one pair with both halves) and the zeros. Gives limbs 1 to h
// - 1.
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

// The fused load: its head, then the other limbs in stretches of `grain` across the pool.
#[inline(always)]
pub(crate) fn load_top<P: NTTPrime32>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32], grain: usize) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    // Limb i goes to points h - 1 - i and 2h - 1 - i alone.
    stretches(rest.len(), grain, &|from, to| load_top_stretch::<P>(rest, dst, h, w, wp, from, to));
}

// An operand loaded and transformed forward, the load fused with the widest layer where that
// applies.
fn forward32<P: NTTPrime32>(src: &[u64], dst: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = dst.len();
    let fused = n >= tuning.load_top_from
        && n.is_power_of_two()
        && !src.is_empty()
        && src.len() - 1 <= n / 2;
    let grain = pool_grain(n, tuning);
    if !fused {
        load32::<P>(src, dst, grain);
        return transform32::<P, NTTForward>(dst, tw, tuning);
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
    placed(tuning.pool_from, res.len().saturating_mul(3), tuning, |tuning| convolution32::<P>(a_buf, Some(b_buf), res, tw, buf_scratch, tuning))
}

/// `ntt_convolution32` of `buf` with itself, on one forward transform (work: twice its points).
#[inline]
pub fn ntt_sqr_convolution32<P: NTTPrime32>(
    buf: &[u64],
    res: &mut [u32],
    tw: &impl NTTTwidles32<P>,
    tuning: &Tuning,
) {
    placed(tuning.pool_from, res.len().saturating_mul(2), tuning, |tuning| convolution32::<P>(buf, None, res, tw, &mut [], tuning))
}

// A convolution where it has been put: a by b, or by itself with no b (and no scratch).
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
    pointwise32::<P>(res, second, pool_grain(n, tuning));
    transform32::<P, NTTBackward>(res, tw, tuning);
}

// A 60-bit operand loaded and transformed forward, limb j at slot (n - j) mod n. Limbs are brought
// under 4p for a power of two and 2p for a mixed size, so the transform's first step brings nothing
// into range.
fn forward64<Q: NTTPrime64>(src: &[u64], dst: &mut [u64], tw: &impl NTTTwidles64<Q>, tuning: &Tuning) {
    let n = dst.len();
    debug_assert!(src.len() <= n);
    let Some((&first, rest)) = src.split_first() else {
        return dst.fill(0);
    };
    let takes = loaded_under(n);
    // Where the first pass is cut for the pool it takes the limbs itself, a tile at a time.
    if fills64(n, tuning) {
        return transform64_of::<Q, _>(dst, tw, tuning, takes, &|slot, out: &mut [u64]| load_slots::<Q>(src, n, slot, out, takes));
    }
    dst[0] = loaded64::<Q>(first, takes);
    dst[1..n - rest.len()].fill(0);
    load64::<Q>(rest, &mut dst[n - rest.len()..], takes, pool_grain(n, tuning));
    transform64::<Q, NTTForward>(dst, tw, tuning, takes);
}

// The slots from `from` on of an operand loaded at n points, into `out`.
fn load_slots<Q: NTTPrime64>(src: &[u64], n: usize, from: usize, out: &mut [u64], takes: u64) {
    let (from, out) = match (from, out) {
        (0, [first, rest @ ..]) => {
            *first = src.first().map_or(0, |&limb| loaded64::<Q>(limb, takes));
            (1, rest)
        }
        other => other,
    };
    debug_assert!(from + out.len() <= n);
    // Slot s holds limb n - s; the slots past the operand's end come first and are zero.
    let least = n + 1 - from - out.len();
    let have = src.len().min(n + 1 - from).saturating_sub(least);
    let (zeros, limbs) = out.split_at_mut(out.len() - have);
    zeros.fill(0);
    for (slot, &limb) in limbs.iter_mut().rev().zip(&src[least.min(src.len())..]) {
        *slot = loaded64::<Q>(limb, takes);
    }
}

// A limb under `takes` p's (4 or 2), by conditional subtracts on every target.
#[inline(always)]
pub(crate) fn loaded64<Q: NTTPrime64>(limb: u64, takes: u64) -> u64 {
    let x = under(under(under(limb, 16 * Q::P), 8 * Q::P), 4 * Q::P);
    if takes == 2 {
        under(x, 2 * Q::P)
    } else {
        x
    }
}

// Limb i at the i-th slot from the end, in stretches of `grain` across the pool.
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

// a[i] = a[i] b[i] / 2^64 (squared with no b), in stretches of `grain` across the pool.
pub(crate) fn pointwise64<Q: NTTPrime64>(a: &mut [u64], b: Option<&[u64]>, grain: usize, lanes: usize) {
    // Whole where it is not cut, with no call between.
    if a.len() <= grain {
        return on_lanes64::<Q, _>(Pointwise { a, b }, lanes);
    }
    each_stretch([a], grain, 0, &|at, [a]| on_lanes64::<Q, _>(Pointwise { b: b.map(|b| &b[at..at + a.len()]), a }, lanes));
}

// The kernel that is a stretch of the pointwise product: a's points by b's, or by a's own.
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

// The points from `at` on, V::N at a time while they last.
#[inline(always)]
unsafe fn points_on<V: Lanes64, Q: NTTPrime64>(a: *mut u64, b: *const u64, mut at: usize, len: usize) -> usize {
    while at + V::N <= len {
        point_on::<V, Q>(V::load(a.add(at)), V::load(b.add(at))).store(a.add(at));
        at += V::N;
    }
    at
}

// a b / 2^64 for two spectra's points under 16p: b is brought under 2p, the product is under 3p.
// Montgomery's reduction without its last subtraction.
#[inline(always)]
pub(crate) fn point_on<V: Lanes64, Q: NTTPrime64>(a: V, b: V) -> V {
    let p = V::splat(Q::P);
    debug_assert!(a.top() < 16 * Q::P && b.top() < 16 * Q::P);
    let b = b.settled::<Q>();
    let m = a.mul_lo(b).mul_lo(V::splat(Q::P_INV));
    a.mul_hi(b).vsub(m.mul_hi(p)).vadd(p)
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
    debug_assert!(buf_scratch.len() >= res.len());
    placed(tuning.pool_from64, res.len().saturating_mul(3), tuning, |tuning| convolution64::<Q>(a_buf, Some(b_buf), res, tw, buf_scratch, tuning))
}

/// `ntt_convolution64` of `buf` with itself, on one forward transform.
pub fn ntt_sqr_convolution64<Q: NTTPrime64>(buf: &[u64], res: &mut [u64], tw: &impl NTTTwidles64<Q>, tuning: &Tuning) {
    placed(tuning.pool_from64, res.len().saturating_mul(2), tuning, |tuning| convolution64::<Q>(buf, None, res, tw, &mut [], tuning))
}

// A convolution where it has been put: a by b, or by itself with no b (and no scratch).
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
    pointwise64::<Q>(res, second, pool_grain(n, tuning), tuning.lanes64);
    transform64::<Q, NTTBackward>(res, tw, tuning, 16);
}

// How a product runs: on the pool's primes, each at its own size, or on the three 60-bit primes at
// one.
pub(crate) enum Plan {
    Pool(NttSizes),
    Wide(usize),
}

pub(crate) fn plan(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Plan, NttTooLarge> {
    debug_assert!(len_a > 0 && len_b > 0);
    let (len, terms) = (len_a + len_b - 1, len_a.min(len_b));
    let pool = ntt_sizes32(len, terms);
    // The 60-bit tier past the pool's reach, and inside it from the tuning's `wide`.
    if pool.is_err() || len >= tuning.wide {
        if let Ok(n) = ntt_size64(len, terms) {
            return Ok(Plan::Wide(n));
        }
    }
    pool.map(Plan::Pool)
}

impl Plan {
    // A result and a second buffer for each prime (on the pool two 32-bit points a limb). On the
    // 60-bit tier where its primes run in turn (`in_turn64`), a result each and one second buffer
    // they share. A square's work is less, so a product's is what decides it.
    pub(crate) fn scratch_len(&self, tuning: &Tuning) -> usize {
        match self {
            Plan::Pool(sizes) => sizes.sizes().iter().sum(),
            Plan::Wide(n) => {
                let (work, floor) = self.work(false, tuning);
                if in_turn64(*n, work >= floor, tuning) { 4 * n } else { 6 * n }
            }
        }
    }

    // Its work, its primes' convolutions together (3n points a prime for a product, 2n for a square),
    // and its tier's floor, against which `placed` puts it on the pool or not.
    fn work(&self, square: bool, tuning: &Tuning) -> (usize, usize) {
        let (points, floor) = match self {
            Plan::Pool(sizes) => (sizes.sizes().iter().sum::<usize>(), tuning.pool_from),
            Plan::Wide(n) => (n.saturating_mul(3), tuning.pool_from64),
        };
        (points.saturating_mul(if square { 2 } else { 3 }), floor)
    }
}

// Whether a 60-bit product of n points runs its primes in turn, sharing one second buffer: off the
// pool, and on it from the tuning's `turn64`.
fn in_turn64(n: usize, on_pool: bool, tuning: &Tuning) -> bool {
    !on_pool || n >= tuning.turn64
}

/// The limbs of scratch `ntt_product` needs for these operand lengths (twice one length for a
/// square) under this tuning.
pub fn ntt_product_scratch_len(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<usize, NttTooLarge> {
    Ok(plan(len_a, len_b, tuning)?.scratch_len(tuning))
}

/// Each coefficient of a times b (a squared with no b) as three limbs: coefficient k is `lo[k] +
/// mid[k] * 2^64 + hi[k] * 2^128`. The outputs are `a.len() + b.len() - 1` long.
///
/// Runs on the 30-bit pool where that reaches (and the tuning's `wide` allows) and on the 60-bit
/// primes past it, on the process's tables, in `scratch` (`ntt_product_scratch_len`). The error is
/// for a product too large for either tier.
///
/// Built with the `wgpu` feature, a product of at least the tuning's `device_from` coefficients
/// runs on a GPU: on the 30-bit tier where that has sizes for it and the product is under the
/// tuning's `device_wide`, on the 60-bit tier otherwise. It runs on the CPU where there is no device
/// or the device declines it (the same limbs either way, and the same scratch asked for).
pub fn ntt_product(
    a: &[u64],
    b: Option<&[u64]>,
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
    scratch: &mut [u64],
    tuning: &Tuning,
) -> Result<(), NttTooLarge> {
    let plan = plan(a.len(), b.unwrap_or(a).len(), tuning)?;
    #[cfg(feature = "wgpu")]
    if on_device(&plan, a, b, [&mut *lo, &mut *mid, &mut *hi], &mut *scratch, tuning) {
        return Ok(());
    }
    product_on(&plan, a, b, [lo, mid, hi], scratch, tuning);
    Ok(())
}

// A product on the GPU, where the tuning asks and the device takes it: whether it ran there. Its
// outputs and scratch are held to what the CPU's are, so a caller's program is the same with or
// without a device. The device's tier is its own choice (`device_wide`), whichever the CPU's plan.
#[cfg(feature = "wgpu")]
fn on_device(plan: &Plan, a: &[u64], b: Option<&[u64]>, out: [&mut [u64]; 3], scratch: &mut [u64], tuning: &Tuning) -> bool {
    let (la, lb) = (a.len(), b.unwrap_or(a).len());
    let (len, terms) = (la + lb - 1, la.min(lb));
    if len < tuning.device_from {
        return false;
    }
    assert!(out.iter().all(|limbs| limbs.len() == len) && scratch.len() >= plan.scratch_len(tuning), "a product's outputs or its scratch are too short");
    if len < tuning.device_wide {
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
    // Out of core the device's rows are kept in the scratch, which the CPU writes again after a
    // decline.
    n.is_ok_and(|n| super::gpu::product64(n, a, b, out, scratch, tuning).is_ok())
}

// `ntt_product` on a plan, which the tests give it to reach the 60-bit tier at any size.
pub(crate) fn product_on(plan: &Plan, a: &[u64], b: Option<&[u64]>, [lo, mid, hi]: [&mut [u64]; 3], scratch: &mut [u64], tuning: &Tuning) {
    let len = a.len() + b.unwrap_or(a).len() - 1;
    assert!(lo.len() == len && scratch.len() >= plan.scratch_len(tuning), "a product's outputs or its scratch are too short");
    let (work, floor) = plan.work(b.is_none(), tuning);
    // Every prime's convolution, in turn or (on the pool) side by side, then the CRT.
    placed(floor, work, tuning, |tuning| {
        let par = tuning.on_pool;
        let grain = tuning.cut_crt.grain(len, par);
        match plan {
            Plan::Pool(sizes) => {
                // SAFETY: a u64's bytes are two u32s', and its alignment is at least theirs.
                let points = unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr() as *mut u32, 2 * plan.scratch_len(tuning)) };
                primes32(sizes.primes(), sizes.sizes(), a, b, points, tuning);
                // Each prime's result is the first half of its part of the scratch.
                let mut res: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
                let mut rest = &points[..];
                for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                    (*res, rest) = (&rest[..n], &rest[2 * n..]);
                }
                crt32_stretches(&CRT32.scaled(sizes), &res[..sizes.cnt], [lo, mid, hi], grain, tuning);
            }
            // The three results, then the second buffer they share in turn, or side by side one each.
            Plan::Wide(n) => {
                let n = *n;
                let (res, seconds) = scratch.split_at_mut(3 * n);
                let (r1, rest) = res.split_at_mut(n);
                let (r2, r3) = rest.split_at_mut(n);
                if in_turn64(n, par, tuning) {
                    let second = &mut seconds[..n];
                    prime64::<Q1>(a, b, r1, second, tuning);
                    prime64::<Q2>(a, b, r2, second, tuning);
                    prime64::<Q3>(a, b, r3, second, tuning);
                } else {
                    let (s1, rest) = seconds.split_at_mut(n);
                    let (s2, s3) = rest.split_at_mut(n);
                    let s3 = &mut s3[..n];
                    join(|| prime64::<Q1>(a, b, r1, s1, tuning), || join(|| prime64::<Q2>(a, b, r2, s2, tuning), || prime64::<Q3>(a, b, r3, s3, tuning)));
                }
                crt64_stretches(&CRT64.scaled(n), [&*r1, &*r2, &*r3], [lo, mid, hi], grain, tuning);
            }
        }
    })
}

// The pool's CRT in stretches of `grain` across the pool: each stretch of the limbs from the
// same stretch of every prime's residues. Out of the product's own function, which stays small.
fn crt32_stretches(crt: &ScaledCrt32, res: &[&[u32]], limbs: [&mut [u64]; 3], grain: usize, tuning: &Tuning) {
    each_stretch(limbs, grain, 0, &|at, [lo, mid, hi]| {
        let mut part = [&[][..]; NTT_MAX_PRIMES];
        for (part, res) in part.iter_mut().zip(res) {
            *part = &res[at..at + lo.len()];
        }
        crt.crt(&part[..res.len()], lo, mid, hi, tuning)
    });
}

fn crt64_stretches(crt: &ScaledCrt64, res: [&[u64]; 3], limbs: [&mut [u64]; 3], grain: usize, tuning: &Tuning) {
    each_stretch(limbs, grain, 0, &|at, [lo, mid, hi]| crt.crt(res.map(|r| &r[at..at + lo.len()]), lo, mid, hi, tuning));
}

// One pool prime's convolution, by its place in the pool: into the first half of `buf`, the second
// half its scratch.
struct Prime32<'a> {
    a: &'a [u64],
    b: Option<&'a [u64]>,
    buf: &'a mut [u32],
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Prime32<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let (res, second) = self.buf.split_at_mut(self.buf.len() / 2);
        let tw = dyn_ntt_table32::<P>(res.len());
        // An arm each: the convolution is inlined for the operand it has.
        match self.b {
            Some(b) => convolution32::<P>(self.a, Some(b), res, &tw, second, self.tuning),
            None => convolution32::<P>(self.a, None, res, &tw, second, self.tuning),
        }
    }
}

// A product's primes, each in its part of the scratch: in turn, or halved across the pool.
fn primes32(primes: &[usize], sizes: &[usize], a: &[u64], b: Option<&[u64]>, mut points: &mut [u32], tuning: &Tuning) {
    if !tuning.on_pool {
        for (&prime, &n) in primes.iter().zip(sizes) {
            let (buf, rest) = points.split_at_mut(2 * n);
            with_ntt_prime(prime, Prime32 { a, b, buf, tuning });
            points = rest;
        }
        return;
    }
    if let [prime] = primes {
        return with_ntt_prime(*prime, Prime32 { a, b, buf: &mut points[..2 * sizes[0]], tuning });
    }
    let half = primes.len() / 2;
    let (first, last) = points.split_at_mut(2 * sizes[..half].iter().sum::<usize>());
    join_if(
        tuning.on_pool,
        || primes32(&primes[..half], &sizes[..half], a, b, first, tuning),
        || primes32(&primes[half..], &sizes[half..], a, b, last, tuning),
    );
}

// A 60-bit prime's convolution, laid out the same way.
fn prime64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, res: &mut [u64], second: &mut [u64], tuning: &Tuning) {
    let n = res.len();
    // From `leaf_roots64` its leaves make their own roots, and its tables stop above them.
    if 1 << n.trailing_zeros() >= tuning.leaf_roots64 {
        return convolution64::<Q>(a, b, res, &short_ntt_table64::<Q>(n, tuning.leaf64), second, tuning);
    }
    convolution64::<Q>(a, b, res, &dyn_ntt_table64::<Q>(n), second, tuning)
}
