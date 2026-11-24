//! One prime's cyclic convolution: forward transforms, a pointwise product, one backward.
use super::field::{by_arch, limb_residue, load_residue, Lanes, Modulus, Montgomery, NTTPrime, Red, Reduce};
use super::transform::{core_halves, ntt, pool_grain, stretches, Shared};
use super::twiddles::{NTTBackward, NTTForward, NTTTwidles};
use super::{join_if, Gates};

// The residues of the limbs [from, to) of `src`, limb j at slot `last - j`: the lanes of a vector
// of them go down in the opposite order.
#[inline(always)]
unsafe fn load_range<V: Lanes, P: NTTPrime>(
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

// The operand's first limb at slot 0 and zeros as far as its other limbs reach back from the
// end. Gives those limbs.
#[inline(always)]
pub(crate) fn load_head<'a, P: NTTPrime>(src: &'a [u64], dst: &mut [u32]) -> &'a [u64] {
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

// The limbs [from, to) of an operand's rest at the slots back from `last`: in lanes while whole
// vectors go, then a limb at a time.
#[inline(always)]
pub(crate) unsafe fn load_stretch_on<V: Lanes, P: NTTPrime>(rest: &[u64], last: Shared, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    load_range::<V, P>(rest.as_ptr(), last.0, (from, whole));
    load_range::<u32, P>(rest.as_ptr(), last.0, (whole, to));
}

by_arch!(fn load_stretch<P: NTTPrime>(rest: &[u64], last: Shared, from: usize, to: usize) => load_stretch_on);

// The operand's residues in [0, 2p), limb j at slot (n - j) mod n and zeros between: the
// transforms use one root for both directions, which a negated index makes up for. The limbs
// past the first go in stretches of `grain` across the pool.
#[inline(always)]
pub(crate) fn load<P: NTTPrime>(src: &[u64], dst: &mut [u32], grain: usize) {
    let rest = load_head::<P>(src, dst);
    if !rest.is_empty() {
        // SAFETY: limb j goes to slot n - 1 - j alone, so stretches of j share no slot.
        let last = Shared(unsafe { dst.as_mut_ptr().add(dst.len() - 1) });
        stretches(rest.len(), grain, &|from, to| load_stretch::<P>(rest, last, from, to));
    }
}

// a[i] = a[i] b[i] / 2^32 for i in [from, to), wide from values in [0, 2p).
#[inline(always)]
unsafe fn pointwise_range<V: Lanes, P: NTTPrime>(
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

// That over the points [from, to) of `a`, by `a` itself with no `b`, for a square: in lanes
// while whole vectors go, then a lane at a time.
#[inline(always)]
pub(crate) unsafe fn pointwise_stretch_on<V: Lanes, P: NTTPrime>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) {
    let b = b.map_or(a.0 as *const u32, |b| b.as_ptr());
    let whole = to - (to - from) % V::N;
    pointwise_range::<V, P>(a.0, b, (from, whole));
    pointwise_range::<u32, P>(a.0, b, (whole, to));
}

by_arch!(fn pointwise_stretch<P: NTTPrime>(a: Shared, b: Option<&[u32]>, from: usize, to: usize) => pointwise_stretch_on);

// The pointwise product of `a` and `b` into `a`, in stretches of `grain` across the pool. Out
// of line, so that a convolution stays small enough to inline where it is called.
#[inline(never)]
pub(crate) fn pointwise<P: NTTPrime>(a: &mut [u32], b: Option<&[u32]>, grain: usize) {
    debug_assert!(b.is_none_or(|b| b.len() >= a.len()));
    let x = Shared(a.as_mut_ptr());
    stretches(a.len(), grain, &|from, to| pointwise_stretch::<P>(x, b, from, to));
}

// The load and the forward transform's widest layer in one pass, for a power of two of points
// and an operand that stops in its upper half. All but the first point of the lower half is
// then zero, so the layer's butterfly is (0, y) -> (y, (0 - y) w^j): the residue stored twice,
// once times its twiddle. The limbs [from, to) past the first: limb i sits at j = h - 1 - i.
#[inline(always)]
unsafe fn load_top_range<V: Lanes, P: NTTPrime>(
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
        // The lanes are points j to j + N - 1, on the layer's twiddles for them.
        let j = h - i - V::N;
        let (t, tp) = (V::load(w.add(h + j)), V::load(wp.add(h + j)));
        y.store(dst.add(j));
        Red::mul_diff(V::splat(0), y, t, tp, &m).store(dst.add(h + j));
        i += V::N;
    }
}

// The fused load's point 0 and point h, the only pair with both halves (the first limb, and
// limb h where there is one; their twiddle is 1), and the zeros under where the other limbs
// go. Gives the limbs 1 to h - 1 that there are.
#[inline(always)]
pub(crate) fn load_top_head<'a, P: NTTPrime>(src: &'a [u64], dst: &mut [u32], w: &[u32], wp: &[u32]) -> &'a [u64] {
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

// The limbs [from, to) of those, at points h - 1 down in both halves.
#[inline(always)]
pub(crate) unsafe fn load_top_stretch_on<V: Lanes, P: NTTPrime>(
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

by_arch!(fn load_top_stretch<P: NTTPrime>(rest: &[u64], dst: Shared, h: usize, w: &[u32], wp: &[u32], from: usize, to: usize) => load_top_stretch_on);

// The fused load: its head, then the other limbs in stretches of `grain` across the pool.
#[inline(always)]
pub(crate) fn load_top<P: NTTPrime>(src: &[u64], dst: &mut [u32], w: &[u32], wp: &[u32], grain: usize) {
    let rest = load_top_head::<P>(src, dst, w, wp);
    let (h, dst) = (dst.len() / 2, Shared(dst.as_mut_ptr()));
    // Limb i goes to points h - 1 - i and 2h - 1 - i alone, so stretches of i share no point.
    stretches(rest.len(), grain, &|from, to| load_top_stretch::<P>(rest, dst, h, w, wp, from, to));
}

// Under this many points the fused layer loses to the second transform's entry it takes (13%
// of a convolution at 64 points, on NEON and under WebAssembly alike).
const LOAD_TOP_FROM: usize = 512;

// An operand loaded and transformed forward: together through the widest layer where that
// applies (`load_top_range`), the two halves under it then being transforms of their own.
fn forward<P: NTTPrime>(src: &[u64], dst: &mut [u32], tw: &impl NTTTwidles<P>, gates: Gates) {
    let n = dst.len();
    let fused = n >= LOAD_TOP_FROM
        && n.is_power_of_two()
        && !src.is_empty()
        && src.len() - 1 <= n / 2;
    // Past the core's gate the load is cut into stretches across the pool, as the core is.
    let grain = pool_grain(n, gates.par_core);
    if !fused {
        load::<P>(src, dst, grain);
        return ntt::<P, NTTForward>(dst, tw, gates);
    }
    let (w, wp) = tw.core();
    load_top::<P>(src, dst, w, wp, grain);
    core_halves::<P>(dst, w, wp, gates.par_core);
}

/// The cyclic convolution of `a_buf` and `b_buf` mod P at `res.len()` points, into `res`: each
/// coefficient times that size and over 2^32, in [0, 4p), in order. `buf_scratch` holds as many
/// points as `res`, for the second operand. Past `gates.par` points the two forward transforms
/// run side by side.
#[inline]
pub fn ntt_convolution<P: NTTPrime>(
    a_buf: &[u64],
    b_buf: &[u64],
    res: &mut [u32],
    tw: &impl NTTTwidles<P>,
    buf_scratch: &mut [u32],
    gates: Gates,
) {
    let n = res.len();
    debug_assert!(buf_scratch.len() >= n);
    let second = &mut buf_scratch[..n];

    join_if(
        n > gates.par,
        || forward::<P>(a_buf, res, tw, gates),
        || forward::<P>(b_buf, second, tw, gates),
    );

    pointwise::<P>(res, Some(second), pool_grain(n, gates.par_core));
    ntt::<P, NTTBackward>(res, tw, gates);
}

/// `ntt_convolution` of `buf` with itself, on one forward transform.
#[inline]
pub fn ntt_sqr_convolution<P: NTTPrime>(
    buf: &[u64],
    res: &mut [u32],
    tw: &impl NTTTwidles<P>,
    gates: Gates,
) {
    forward::<P>(buf, res, tw, gates);
    pointwise::<P>(res, None, pool_grain(res.len(), gates.par_core));
    ntt::<P, NTTBackward>(res, tw, gates);
}

/// The plain (not cyclic) convolution of `a_buf` and `b_buf` summed into `res` term by term,
/// in Montgomery form: `op` gives a pair of limbs' product.
pub fn acc_convolution<P: NTTPrime, F>(a_buf: &[u64], b_buf: &[u64], res: &mut [u32], op: F)
where
    F: Fn(u64, u64) -> Montgomery<P>,
{
    let mont_res: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    for (i, &a) in a_buf.iter().enumerate() {
        for (j, &b) in b_buf.iter().enumerate() {
            mont_res[i + j] += op(a, b);
        }
    }
}
