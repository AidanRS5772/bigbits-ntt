//! The transforms: radix 3 and 5 as the outer stages, a power-of-two core under them, all in
//! place. Forward is decimation in frequency and leaves the spectrum in the order its stages
//! make; backward is the same network transposed, which takes that order back.
use super::field::{by_arch, Lanes, Modulus, Montgomery, NTTPrime, Red, Reduce, MAX_LANES};
use super::twiddles::{NTTDir, NTTForward, NTTTwidles};
use super::{join, join_if, Gates};

/// The transform of `buf` in place on `tw`'s tables, forward or backward by `D`.
///
/// Forward takes [0, 2p) to [0, 2p): X[k] = sum of x[j] w^(j k), in the stages' order. Backward
/// takes that order, [0, 4p) to [0, 4p): sum of X[k] w^(j k) at j. Both use w itself, so
/// backward after forward is n x[-j]; a convolution loads its operands at negated indices.
pub fn ntt<P: NTTPrime, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles<P>, gates: Gates) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    // A power of two is the core alone: the shortest way in for a small transform.
    if n.is_power_of_two() {
        let (w, wp) = tw.core();
        return core_par::<P, D>(buf, w, wp, gates.par_core);
    }
    if !splits(n, gates) {
        // One thread: one kernel call, the tables and lanes found once.
        return ntt_serial::<P, D>(buf, &Tables::of(n, tw));
    }
    ntt_outer::<P, D>(buf, tw, gates);
}

// Whether any step of a transform of n points is past its gate.
fn splits(mut n: usize, gates: Gates) -> bool {
    while n > 1 {
        match ntt_radix(n) {
            2 => return core_splits(n, gates.par_core),
            radix if n > stage_gate(radix, gates) => return true,
            radix => n /= radix,
        }
    }
    false
}

// The points past which a radix-3 or radix-5 stage runs its blocks side by side.
fn stage_gate(radix: usize, gates: Gates) -> usize {
    if radix == 3 {
        gates.par_radix3
    } else {
        gates.par_radix5
    }
}

// Whether a core of n points splits on the pool, with its gate at `gate` points.
fn core_splits(n: usize, gate: usize) -> bool {
    n > gate && n >= PAR_CORE_MIN
}

// A transform's tables: each outer stage's radix (0 for none), w and w', then the core's.
#[derive(Clone, Copy)]
struct Tables<'a> {
    outer: [(usize, &'a [u32], &'a [u32]); 2],
    core: (&'a [u32], &'a [u32]),
}

impl<'a> Tables<'a> {
    // `twiddles::stages`' walk, written out: going through it costs a 60-point transform 2%.
    fn of<P: NTTPrime>(mut n: usize, tw: &'a impl NTTTwidles<P>) -> Self {
        let mut outer: [(usize, &[u32], &[u32]); 2] = [(0, &[], &[]); 2];
        let mut at = 0;
        while n > 1 && ntt_radix(n) != 2 {
            let radix = ntt_radix(n);
            let (w, wp) = tw.stage(radix, n);
            outer[at] = (radix, w, wp);
            at += 1;
            n /= radix;
        }
        Tables { outer, core: tw.core() }
    }
}

// The outermost stage's radix: 5 first, then 3, then the core. The tables follow it too.
pub(crate) fn ntt_radix(n: usize) -> usize {
    if n % 5 == 0 {
        5
    } else if n % 3 == 0 {
        3
    } else {
        2
    }
}

// A twiddle and its second word (`factor`) across the lanes.
type Tw<V> = (V, V);

#[inline(always)]
unsafe fn load_tw<V: Lanes>(w: *const u32, wp: *const u32) -> Tw<V> {
    (V::load(w), V::load(wp))
}

// The butterflies, in the policy's steps (`Reduce`): forward (`dif`, and `Red::gs`) narrow to
// narrow, backward (`dit`, and `Red::ct`) wide to wide, each the other's transpose.

// The layer of two points a block: its twiddle is 1, so a fold stands in for the multiply.
#[inline(always)]
fn dif2_unit<V: Lanes>(x: V, y: V, m: &Modulus<V>) -> (V, V) {
    (Red::fold(Red::add(x, y, m), m), Red::fold(Red::sub(x, y, m), m))
}

#[inline(always)]
fn dit2_unit<V: Lanes>(x: V, y: V, m: &Modulus<V>) -> (V, V) {
    let (a, b) = (Red::fold(x, m), Red::fold(y, m));
    (Red::add(a, b, m), Red::sub(a, b, m))
}

// With g a primitive cube root of one (g^2 = -1 - g):
//   y0 = x0 + x1 + x2
//   y1 = (x0 + g x1 + g^2 x2) t1 = ((x0 - x2) + g (x1 - x2)) t1
//   y2 = (x0 + g^2 x1 + g x2) t2 = ((x0 - x1) - g (x1 - x2)) t2
#[inline(always)]
fn dif3<V: Lanes>(x: [V; 3], t: [Tw<V>; 2], g: Tw<V>, m: &Modulus<V>) -> [V; 3] {
    let [x0, x1, x2] = x;
    let sum = Red::fold(Red::add(x1, x2, m), m);
    let diff = Red::mul_diff(x1, x2, g.0, g.1, m);
    let e1 = Red::fold(Red::sub(x0, x2, m), m);
    let e2 = Red::fold(Red::sub(x0, x1, m), m);
    [
        Red::fold(Red::add(x0, sum, m), m),
        Red::mul_sum(e1, diff, t[0].0, t[0].1, m),
        Red::mul_diff(e2, diff, t[1].0, t[1].1, m),
    ]
}

// With b = x1 t1 and c = x2 t2:
//   y0 = a + b + c
//   y1 = a + g b + g^2 c = (a - c) + g (b - c)
//   y2 = a + g^2 b + g c = (a - b) - g (b - c)
#[inline(always)]
fn dit3<V: Lanes>(x: [V; 3], t: [Tw<V>; 2], g: Tw<V>, m: &Modulus<V>) -> [V; 3] {
    let a = Red::fold(x[0], m);
    let b = Red::mul_wide(x[1], t[0].0, t[0].1, m);
    let c = Red::mul_wide(x[2], t[1].0, t[1].1, m);
    let sum = Red::fold(Red::add(b, c, m), m);
    let diff = Red::mul_diff(b, c, g.0, g.1, m);
    let e1 = Red::fold(Red::sub(a, c, m), m);
    let e2 = Red::fold(Red::sub(a, b, m), m);
    [Red::add(a, sum, m), Red::add(e1, diff, m), Red::sub(e2, diff, m)]
}

// The radix-5 butterfly's core, shared by both directions. With g a primitive fifth root and
// k = [(g + g^4) / 2, (g^2 + g^3) / 2, (g - g^4) / 2, (g^2 - g^3) / 2] = [al, be, ga, de], the
// sums s1 = b + e, s2 = c + d and differences d1 = b - e, d2 = c - d give
//   a + g b + g^2 c + g^3 d + g^4 e = (a + al s1 + be s2) + (ga d1 + de d2) = u1 + v1
//   a + g^4 b + g^3 c + g^2 d + g e = u1 - v1
//   a + g^2 b + g^4 c + g d + g^3 e = (a + be s1 + al s2) + (de d1 - ga d2) = u2 + v2
//   a + g^3 b + g c + g^4 d + g^2 e = u2 - v2
// Returns a + b + c + d + e and u1, v1, u2, v2, all narrow, from narrow a, b, c, d, e.
#[inline(always)]
fn radix5_core<V: Lanes>(x: [V; 5], k: [Tw<V>; 4], m: &Modulus<V>) -> [V; 5] {
    let [a, b, c, d, e] = x;
    let [al, be, ga, de] = k;
    let s1 = Red::fold(Red::add(b, e, m), m);
    let s2 = Red::fold(Red::add(c, d, m), m);
    let y0 = Red::fold(Red::add(a, Red::fold(Red::add(s1, s2, m), m), m), m);

    let as1 = Red::mul_sum(b, e, al.0, al.1, m);
    let bs2 = Red::mul_sum(c, d, be.0, be.1, m);
    let gd1 = Red::mul_diff(b, e, ga.0, ga.1, m);
    let dd2 = Red::mul_diff(c, d, de.0, de.1, m);
    let u1 = Red::fold(Red::add(a, Red::fold(Red::add(as1, bs2, m), m), m), m);
    let v1 = Red::fold(Red::add(gd1, dd2, m), m);

    let bs1 = Red::mul_sum(b, e, be.0, be.1, m);
    let as2 = Red::mul_sum(c, d, al.0, al.1, m);
    let dd1 = Red::mul_diff(b, e, de.0, de.1, m);
    let gd2 = Red::mul_diff(c, d, ga.0, ga.1, m);
    let u2 = Red::fold(Red::add(a, Red::fold(Red::add(bs1, as2, m), m), m), m);
    let v2 = Red::fold(Red::sub(dd1, gd2, m), m);

    [y0, u1, v1, u2, v2]
}

// y_i = (sum of x_l g^(i l)) t_i, t_0 = 1.
#[inline(always)]
fn dif5<V: Lanes>(x: [V; 5], t: [Tw<V>; 4], k: [Tw<V>; 4], m: &Modulus<V>) -> [V; 5] {
    let [y0, u1, v1, u2, v2] = radix5_core::<V>(x, k, m);
    [
        y0,
        Red::mul_sum(u1, v1, t[0].0, t[0].1, m),
        Red::mul_sum(u2, v2, t[1].0, t[1].1, m),
        Red::mul_diff(u2, v2, t[2].0, t[2].1, m),
        Red::mul_diff(u1, v1, t[3].0, t[3].1, m),
    ]
}

// y_i = sum of (x_l t_l) g^(i l).
#[inline(always)]
fn dit5<V: Lanes>(x: [V; 5], t: [Tw<V>; 4], k: [Tw<V>; 4], m: &Modulus<V>) -> [V; 5] {
    let x = [
        Red::fold(x[0], m),
        Red::mul_wide(x[1], t[0].0, t[0].1, m),
        Red::mul_wide(x[2], t[1].0, t[1].1, m),
        Red::mul_wide(x[3], t[2].0, t[2].1, m),
        Red::mul_wide(x[4], t[3].0, t[3].1, m),
    ];
    let [y0, u1, v1, u2, v2] = radix5_core::<V>(x, k, m);
    // y0 is narrow, and wide holds it.
    [
        y0,
        Red::add(u1, v1, m),
        Red::add(u2, v2, m),
        Red::sub(u2, v2, m),
        Red::sub(u1, v1, m),
    ]
}

// One layer of the core over a block: the butterflies of x[j] and y[j] for j in [from, to), on
// the layer's twiddles. `to - from` is a multiple of the lanes.
#[inline(always)]
unsafe fn pass_2<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    y: *mut u32,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let mut j = from;
    while j < to {
        let (a, b) = (V::load(x.add(j)), V::load(y.add(j)));
        let t = load_tw::<V>(w.add(j), wp.add(j));
        let (a, b) = if D::INV {
            Red::ct(a, b, t.0, t.1, &m)
        } else {
            Red::gs(a, b, t.0, t.1, &m)
        };
        a.store(x.add(j));
        b.store(y.add(j));
        j += V::N;
    }
}

// A radix-3 stage's butterflies over the three legs of `buf`, for j in [from, to).
#[inline(always)]
unsafe fn pass_3<V: Lanes, P: NTTPrime, D: NTTDir>(
    buf: *mut u32,
    leg: usize,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let g = Montgomery::<P>::W3;
    let g = (V::splat(g.w), V::splat(g.wp));
    let at = |i: usize, j: usize| i * leg + j;
    let mut j = from;
    while j < to {
        let x = [V::load(buf.add(j)), V::load(buf.add(at(1, j))), V::load(buf.add(at(2, j)))];
        let t = [
            load_tw::<V>(w.add(j), wp.add(j)),
            load_tw::<V>(w.add(at(1, j)), wp.add(at(1, j))),
        ];
        let [y0, y1, y2] = if D::INV {
            dit3::<V>(x, t, g, &m)
        } else {
            dif3::<V>(x, t, g, &m)
        };
        y0.store(buf.add(j));
        y1.store(buf.add(at(1, j)));
        y2.store(buf.add(at(2, j)));
        j += V::N;
    }
}

// A radix-5 stage reads five streams of points and eight of twiddles, more than a processor's
// own prefetcher follows: out of cache it runs at a third of its speed in it. So from legs of
// this many points (where the stage has left the second-level cache) it asks for each
// stream's lanes this far ahead itself. Under that the asking costs 5% and gains nothing.
const PREFETCH_FROM: usize = 1 << 18;
const PREFETCH_AHEAD: usize = 256;

// A radix-5 stage's butterflies over the five legs of `buf`, for j in [from, to).
#[inline(always)]
unsafe fn pass_5<V: Lanes, P: NTTPrime, D: NTTDir>(
    buf: *mut u32,
    leg: usize,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let [al, be, ga, de] = Montgomery::<P>::W5;
    let k = [
        (V::splat(al.w), V::splat(al.wp)),
        (V::splat(be.w), V::splat(be.wp)),
        (V::splat(ga.w), V::splat(ga.wp)),
        (V::splat(de.w), V::splat(de.wp)),
    ];
    let far = leg >= PREFETCH_FROM;
    let at = |i: usize, j: usize| i * leg + j;
    let mut j = from;
    while j < to {
        if far {
            let ahead = j + PREFETCH_AHEAD;
            let mut i = 0;
            while i < 5 {
                V::prefetch(buf.wrapping_add(at(i, ahead)));
                if i < 4 {
                    V::prefetch(w.wrapping_add(at(i, ahead)));
                    V::prefetch(wp.wrapping_add(at(i, ahead)));
                }
                i += 1;
            }
        }
        let x = [
            V::load(buf.add(j)),
            V::load(buf.add(at(1, j))),
            V::load(buf.add(at(2, j))),
            V::load(buf.add(at(3, j))),
            V::load(buf.add(at(4, j))),
        ];
        let t = [
            load_tw::<V>(w.add(j), wp.add(j)),
            load_tw::<V>(w.add(at(1, j)), wp.add(at(1, j))),
            load_tw::<V>(w.add(at(2, j)), wp.add(at(2, j))),
            load_tw::<V>(w.add(at(3, j)), wp.add(at(3, j))),
        ];
        let [y0, y1, y2, y3, y4] = if D::INV {
            dit5::<V>(x, t, k, &m)
        } else {
            dif5::<V>(x, t, k, &m)
        };
        y0.store(buf.add(j));
        y1.store(buf.add(at(1, j)));
        y2.store(buf.add(at(2, j)));
        y3.store(buf.add(at(3, j)));
        y4.store(buf.add(at(4, j)));
        j += V::N;
    }
}

// Two layers at once over four quarters of q points, j in [from, to): four butterflies on the
// same four points, in half the trips through memory. `w`, `wp` are the core's whole tables.
#[inline(always)]
unsafe fn pass_4<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    q: usize,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::new::<P>();
    let (wide, wide_p) = (w.add(2 * q), wp.add(2 * q));
    let (narrow, narrow_p) = (w.add(q), wp.add(q));
    let mut j = from;
    while j < to {
        let x0 = V::load(x.add(j));
        let x1 = V::load(x.add(q + j));
        let x2 = V::load(x.add(2 * q + j));
        let x3 = V::load(x.add(3 * q + j));
        // The wide layer's twiddles for each quarter's pairs, and the narrow layer's.
        let ta = load_tw::<V>(wide.add(j), wide_p.add(j));
        let tb = load_tw::<V>(wide.add(q + j), wide_p.add(q + j));
        let tc = load_tw::<V>(narrow.add(j), narrow_p.add(j));
        let (x0, x1, x2, x3) = if D::INV {
            let (x0, x1) = Red::ct(x0, x1, tc.0, tc.1, &m);
            let (x2, x3) = Red::ct(x2, x3, tc.0, tc.1, &m);
            let (x0, x2) = Red::ct(x0, x2, ta.0, ta.1, &m);
            let (x1, x3) = Red::ct(x1, x3, tb.0, tb.1, &m);
            (x0, x1, x2, x3)
        } else {
            let (x0, x2) = Red::gs(x0, x2, ta.0, ta.1, &m);
            let (x1, x3) = Red::gs(x1, x3, tb.0, tb.1, &m);
            let (x0, x1) = Red::gs(x0, x1, tc.0, tc.1, &m);
            let (x2, x3) = Red::gs(x2, x3, tc.0, tc.1, &m);
            (x0, x1, x2, x3)
        };
        x0.store(x.add(j));
        x1.store(x.add(q + j));
        x2.store(x.add(2 * q + j));
        x3.store(x.add(3 * q + j));
        j += V::N;
    }
}

// The twiddles of the layer of half-size H in the lanes `split::<H>` leaves its points in:
// where a lane's point came from, mod the block, is its power.
#[inline(always)]
unsafe fn narrow_tw<V: Lanes, const H: usize>((w, wp): (*const u32, *const u32)) -> Tw<V> {
    let mut at = [0u32; 2 * MAX_LANES];
    let mut i = 0;
    while i < 2 * V::N {
        at[i] = i as u32;
        i += 1;
    }
    let (first, _) = V::split::<H>(V::load(at.as_ptr()), V::load(at.as_ptr().add(V::N)));
    first.store(at.as_mut_ptr());
    let (mut tw, mut twp) = ([0u32; MAX_LANES], [0u32; MAX_LANES]);
    let mut lane = 0;
    while lane < V::N {
        let j = at[lane] as usize % (2 * H);
        debug_assert!(j < H);
        tw[lane] = *w.add(H + j);
        twp[lane] = *wp.add(H + j);
        lane += 1;
    }
    load_tw::<V>(tw.as_ptr(), twp.as_ptr())
}

// One layer whose blocks' halves, of H points, are shorter than a vector, on two vectors of
// points: the halves shuffled apart, the butterflies, and the halves shuffled back.
#[inline(always)]
fn narrow_step<V: Lanes, D: NTTDir, const H: usize>(
    a: V,
    b: V,
    t: Tw<V>,
    m: &Modulus<V>,
) -> (V, V) {
    let (x, y) = V::split::<H>(a, b);
    let (x, y) = match (H, D::INV) {
        (1, false) => dif2_unit::<V>(x, y, m),
        (1, true) => dit2_unit::<V>(x, y, m),
        (_, false) => Red::gs(x, y, t.0, t.1, m),
        (_, true) => Red::ct(x, y, t.0, t.1, m),
    };
    V::join::<H>(x, y)
}

// Every layer of half-size TOP (under the lanes) and down over n points, two vectors a step,
// between one load and one store.
#[inline(always)]
unsafe fn narrow_run<V: Lanes, P: NTTPrime, D: NTTDir, const TOP: usize>(
    x: *mut u32,
    n: usize,
    tw: (*const u32, *const u32),
) {
    debug_assert!(TOP < V::N && n % (2 * V::N) == 0);
    let m = Modulus::<V>::new::<P>();
    let none = (V::splat(0), V::splat(0));
    let t2 = if TOP >= 2 { narrow_tw::<V, 2>(tw) } else { none };
    let t4 = if TOP >= 4 { narrow_tw::<V, 4>(tw) } else { none };
    let t8 = if TOP >= 8 { narrow_tw::<V, 8>(tw) } else { none };
    let mut k = 0;
    while k < n {
        let (mut a, mut b) = (V::load(x.add(k)), V::load(x.add(k + V::N)));
        if !D::INV {
            if TOP >= 8 {
                (a, b) = narrow_step::<V, D, 8>(a, b, t8, &m);
            }
            if TOP >= 4 {
                (a, b) = narrow_step::<V, D, 4>(a, b, t4, &m);
            }
            if TOP >= 2 {
                (a, b) = narrow_step::<V, D, 2>(a, b, t2, &m);
            }
            (a, b) = narrow_step::<V, D, 1>(a, b, none, &m);
        } else {
            (a, b) = narrow_step::<V, D, 1>(a, b, none, &m);
            if TOP >= 2 {
                (a, b) = narrow_step::<V, D, 2>(a, b, t2, &m);
            }
            if TOP >= 4 {
                (a, b) = narrow_step::<V, D, 4>(a, b, t4, &m);
            }
            if TOP >= 8 {
                (a, b) = narrow_step::<V, D, 8>(a, b, t8, &m);
            }
        }
        a.store(x.add(k));
        b.store(x.add(k + V::N));
        k += 2 * V::N;
    }
}

// The layer of two points a block, a lane at a time.
#[inline(always)]
unsafe fn unit_pass_2<P: NTTPrime, D: NTTDir>(x: *mut u32, n: usize) {
    let m = Modulus::<u32>::new::<P>();
    let mut k = 0;
    while k < n {
        let (a, b) = if D::INV {
            dit2_unit::<u32>(*x.add(k), *x.add(k + 1), &m)
        } else {
            dif2_unit::<u32>(*x.add(k), *x.add(k + 1), &m)
        };
        *x.add(k) = a;
        *x.add(k + 1) = b;
        k += 2;
    }
}

// Every layer of half-size `top` and down over n points: the layers narrower than a vector.
#[inline(always)]
pub(crate) unsafe fn narrow_tail<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    n: usize,
    top: usize,
    tw: (*const u32, *const u32),
) {
    if V::N == 1 {
        debug_assert!(top == 1);
        return unit_pass_2::<P, D>(x, n);
    }
    match top {
        1 => narrow_run::<V, P, D, 1>(x, n, tw),
        2 => narrow_run::<V, P, D, 2>(x, n, tw),
        4 => narrow_run::<V, P, D, 4>(x, n, tw),
        8 => narrow_run::<V, P, D, 8>(x, n, tw),
        _ => unreachable!(),
    }
}

// The layer of half-size h over every block of m points.
#[inline(always)]
pub(crate) unsafe fn single_layer<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    m: usize,
    h: usize,
    tw: (*const u32, *const u32),
) {
    let layer = (tw.0.add(h), tw.1.add(h));
    let mut k = 0;
    while k < m {
        pass_2::<V, P, D>(x.add(k), x.add(k + h), layer, (0, h));
        k += 2 * h;
    }
}

// The layers of half-sizes 2q and q over every block of m points.
#[inline(always)]
pub(crate) unsafe fn double_layer<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    m: usize,
    q: usize,
    tw: (*const u32, *const u32),
) {
    let mut k = 0;
    while k < m {
        pass_4::<V, P, D>(x.add(k), q, tw, (0, q));
        k += 4 * q;
    }
}

// The core over m points that fit the cache (at least two vectors), a layer after another.
// Layers of half-size `wide_from` and up go in pairs; under that they are the narrow ones.
// The layer of half-size 1 is the unit one in every form, so every form does the same steps.
#[inline(always)]
unsafe fn leaf_on<V: Lanes, P: NTTPrime, D: NTTDir>(x: *mut u32, m: usize, tw: (*const u32, *const u32)) {
    debug_assert!(m >= 2 && m >= 2 * V::N || V::N == 1);
    let wide_from = if V::N > 2 { V::N } else { 2 };
    let top = m / 2;
    // The wide layers, `top` down to `wide_from`, go in pairs; an odd one out is the widest.
    let odd = top >= wide_from && (top / wide_from).trailing_zeros() % 2 == 0;
    if !D::INV {
        let mut h = top;
        if odd {
            single_layer::<V, P, D>(x, m, h, tw);
            h /= 2;
        }
        while h >= 2 * wide_from {
            double_layer::<V, P, D>(x, m, h / 2, tw);
            h /= 4;
        }
        narrow_tail::<V, P, D>(x, m, h, tw);
    } else {
        // The narrow layers reach to just under `wide_from`, or to the top of a short block.
        let mut h = if top < wide_from { top } else { wide_from / 2 };
        narrow_tail::<V, P, D>(x, m, h, tw);
        h *= 2;
        while 2 * h <= top {
            double_layer::<V, P, D>(x, m, h, tw);
            h *= 4;
        }
        if odd {
            single_layer::<V, P, D>(x, m, top, tw);
        }
    }
}

// `leaf_on` for any m: a lane at a time where m is short of two vectors.
#[inline(always)]
pub(crate) unsafe fn leaf<V: Lanes, P: NTTPrime, D: NTTDir>(x: *mut u32, m: usize, tw: (*const u32, *const u32)) {
    if m < 2 {
        return;
    }
    if V::N > 1 && m < 2 * V::N {
        leaf_on::<u32, P, D>(x, m, tw)
    } else {
        leaf_on::<V, P, D>(x, m, tw)
    }
}

// The largest core done a layer after another: it and its twiddles fit a first-level cache.
pub(crate) const LEAF_LOG: u32 = 12;

// A core of 2^log points' leaves, as a power of two: past a leaf's size 2^12 or 2^11 points,
// whichever leaves an even number of layers above.
#[inline(always)]
pub(crate) const fn leaf_log(log: u32) -> u32 {
    if log <= LEAF_LOG {
        log
    } else {
        LEAF_LOG - (log - LEAF_LOG) % 2
    }
}

// The core over the n points at `x`. Past a leaf's size it goes depth first: a block's two
// widest layers in one pass, then each quarter to its end, so a block is finished while it is
// in cache. Backward is the same in reverse.
#[inline(always)]
unsafe fn core_block<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    n: usize,
    tw: (*const u32, *const u32),
) {
    debug_assert!(n.is_power_of_two());
    let log = n.trailing_zeros();
    if log <= LEAF_LOG {
        return leaf::<V, P, D>(x, n, tw);
    }
    let leaf_log = leaf_log(log);
    let leaf_len = 1usize << leaf_log;
    let levels = (log - leaf_log) / 2;
    let mut at = 0;
    while at < n {
        if !D::INV {
            // Before a leaf, the pass of every block that starts at it, widest first.
            let mut level = 0;
            while level < levels {
                let len = n >> (2 * level);
                if at & (len - 1) == 0 {
                    pass_4::<V, P, D>(x.add(at), len / 4, tw, (0, len / 4));
                }
                level += 1;
            }
        }
        leaf::<V, P, D>(x.add(at), leaf_len, tw);
        at += leaf_len;
        if D::INV {
            // After a leaf, the pass of every block that ends at it, narrowest first.
            let mut level = levels;
            while level > 0 {
                level -= 1;
                let len = n >> (2 * level);
                if at & (len - 1) == 0 {
                    pass_4::<V, P, D>(x.add(at - len), len / 4, tw, (0, len / 4));
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn core_2_on<V: Lanes, P: NTTPrime, D: NTTDir>(
    buf: &mut [u32],
    w: &[u32],
    wp: &[u32],
) {
    debug_assert!(w.len() >= buf.len() && wp.len() >= buf.len());
    core_block::<V, P, D>(buf.as_mut_ptr(), buf.len(), (w.as_ptr(), wp.as_ptr()))
}

// The core over each block of `len` points. Blocks shorter than two vectors have only narrow
// layers, which run across block ends, so each layer is taken over all of them at once; what
// is past the last two whole vectors is done a lane at a time.
#[inline(always)]
unsafe fn cores_on<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: *mut u32,
    n: usize,
    len: usize,
    tw: (*const u32, *const u32),
) {
    if len < 2 {
        return;
    }
    let mut at = 0;
    if V::N > 1 && len < 2 * V::N {
        let whole = n - n % (2 * V::N);
        if whole > 0 {
            narrow_tail::<V, P, D>(x, whole, len / 2, tw);
        }
        while whole + at < n {
            leaf_on::<u32, P, D>(x.add(whole + at), len, tw);
            at += len;
        }
        return;
    }
    while at < n {
        core_block::<V, P, D>(x.add(at), len, tw);
        at += len;
    }
}

// A whole transform on one thread: forward, each outer stage's butterflies over each of its
// blocks, outermost first, then the cores; backward, the same from the cores out.
#[inline(always)]
unsafe fn ntt_on<V: Lanes, P: NTTPrime, D: NTTDir>(buf: &mut [u32], tables: &Tables) {
    let (x, n) = (buf.as_mut_ptr(), buf.len());
    let [(r0, ..), (r1, ..)] = tables.outer;
    // The blocks' length at each outer stage, and the cores'.
    let lens = [n, if r0 == 0 { n } else { n / r0 }];
    let core = if r1 == 0 { lens[1] } else { lens[1] / r1 };
    let tw = (tables.core.0.as_ptr(), tables.core.1.as_ptr());
    debug_assert!(core.is_power_of_two() && (core < 2 || tables.core.0.len() >= core));

    if D::INV {
        cores_on::<V, P, D>(x, n, core, tw);
    }
    let mut step = 0;
    while step < 2 {
        // Forward takes the stages outermost first, backward innermost first.
        let at = if D::INV { 1 - step } else { step };
        let (radix, w, wp) = tables.outer[at];
        if radix != 0 {
            let mut block = 0;
            while block < n {
                let part = std::slice::from_raw_parts_mut(x.add(block), lens[at]);
                stage_on::<V, P, D>(part, radix, w, wp);
                block += lens[at];
            }
        }
        step += 1;
    }
    if !D::INV {
        cores_on::<V, P, D>(x, n, core, tw);
    }
}

// The butterflies [from, to) of a radix-3 or radix-5 stage over the n points at `x`, on a leg of
// twiddles for each leg of points but the first: in lanes while whole vectors go, then a lane
// at a time.
#[inline(always)]
unsafe fn stage_stretch_on<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: Shared,
    n: usize,
    radix: usize,
    w: &[u32],
    wp: &[u32],
    from: usize,
    to: usize,
) {
    debug_assert!(n % radix == 0 && w.len() == (radix - 1) * (n / radix) && wp.len() == w.len());
    let whole = to - (to - from) % V::N;
    let tw = (w.as_ptr(), wp.as_ptr());
    // A leg's length in each arm, where the radix it is divided by is a constant.
    if radix == 3 {
        pass_3::<V, P, D>(x.0, n / 3, tw, (from, whole));
        pass_3::<u32, P, D>(x.0, n / 3, tw, (whole, to));
    } else {
        pass_5::<V, P, D>(x.0, n / 5, tw, (from, whole));
        pass_5::<u32, P, D>(x.0, n / 5, tw, (whole, to));
    }
}

// The whole stage over `buf`.
#[inline(always)]
pub(crate) unsafe fn stage_on<V: Lanes, P: NTTPrime, D: NTTDir>(
    buf: &mut [u32],
    radix: usize,
    w: &[u32],
    wp: &[u32],
) {
    let n = buf.len();
    let leg = if radix == 3 { n / 3 } else { n / 5 };
    stage_stretch_on::<V, P, D>(Shared(buf.as_mut_ptr()), n, radix, w, wp, 0, leg);
}

by_arch!(pub(crate) fn core_2<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32]) => core_2_on);
by_arch!(pub(crate) fn stage_stretch<P: NTTPrime, D: NTTDir>(x: Shared, n: usize, radix: usize, w: &[u32], wp: &[u32], from: usize, to: usize) => stage_stretch_on);
by_arch!(fn ntt_serial<P: NTTPrime, D: NTTDir>(buf: &mut [u32], tables: &Tables<'_>) => ntt_on);

// The smallest core that splits on the pool: a pass over a quarter of it is whole vectors.
const PAR_CORE_MIN: usize = 256;

// Points shared across the pool: each task takes a stretch of them no other touches.
#[derive(Clone, Copy)]
pub(crate) struct Shared(pub(crate) *mut u32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

// The butterflies [from, to) of a block's two widest layers, its quarters q points long.
#[inline(always)]
unsafe fn double_stretch_on<V: Lanes, P: NTTPrime, D: NTTDir>(
    x: Shared,
    q: usize,
    w: &[u32],
    wp: &[u32],
    from: usize,
    to: usize,
) {
    pass_4::<V, P, D>(x.0, q, (w.as_ptr(), wp.as_ptr()), (from, to))
}

by_arch!(fn double_stretch<P: NTTPrime, D: NTTDir>(x: Shared, q: usize, w: &[u32], wp: &[u32], from: usize, to: usize) => double_stretch_on);

// `f` over [0, len) in stretches of at most `grain` across the pool, each but the last a whole
// number of vectors of any width. At a grain of `usize::MAX` the pass runs whole where it is.
#[inline(always)]
pub(crate) fn stretches(len: usize, grain: usize, f: &(impl Fn(usize, usize) + Sync)) {
    if len <= grain {
        f(0, len)
    } else {
        halves(0, len, grain, f)
    }
}

fn halves(from: usize, to: usize, grain: usize, f: &(impl Fn(usize, usize) + Sync)) {
    // Nothing under two vectors is cut: its half would not end on a vector.
    if to - from <= grain.max(2 * MAX_LANES) {
        return f(from, to);
    }
    let mid = from + ((to - from) / 2 & !(MAX_LANES - 1));
    join(|| halves(from, mid, grain, f), || halves(mid, to, grain, f));
}

// How a pass is cut into stretches across the pool: a quarter of its gate long, no shorter than
// `least`, and only where that makes `count` of them. A task for a microsecond of work costs
// more than it saves, and a pass halved between a fast core and a slow one waits on the slow.
pub(crate) struct Cut {
    least: usize,
    count: usize,
}

// A load or a pointwise product, at a fifth of a nanosecond a point.
const LIGHT: Cut = Cut { least: 1 << 15, count: 8 };
// A radix stage's butterflies.
pub(crate) const STAGE: Cut = Cut { least: 1 << 12, count: 4 };
// The core's two widest layers, wherever the core splits.
const CORE: Cut = Cut { least: 1 << 12, count: 1 };

impl Cut {
    // The grain of a pass of `len` gated at `gate` points: `usize::MAX`, the pass whole, where
    // its transform does not split or the stretches would be too few.
    pub(crate) fn grain(&self, len: usize, splits: bool, gate: usize) -> usize {
        let grain = (gate / 4).max(self.least);
        if splits && len / self.count >= grain {
            grain
        } else {
            usize::MAX
        }
    }
}

// The grain of a light pass over a transform of n points, which is cut where its core would
// split (`gate` is the core's).
pub(crate) fn pool_grain(n: usize, gate: usize) -> usize {
    LIGHT.grain(n, core_splits(n, gate), gate)
}

// The core past `gate` points on the pool: the two widest layers in stretches, then the four
// quarters side by side, down to the gate. The same passes as on one thread.
fn core_par<P: NTTPrime, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], gate: usize) {
    let n = buf.len();
    if !core_splits(n, gate) {
        return core_2::<P, D>(buf, w, wp);
    }
    debug_assert!(n.is_power_of_two() && w.len() >= n && wp.len() >= n);
    // The two widest layers: butterfly j touches points j, q + j, 2q + j and 3q + j, so
    // stretches of j share nothing.
    let q = n / 4;
    let grain = CORE.grain(q, true, gate);
    let widest = |buf: &mut [u32]| {
        let x = Shared(buf.as_mut_ptr());
        stretches(q, grain, &|from, to| double_stretch::<P, D>(x, q, w, wp, from, to))
    };
    if !D::INV {
        widest(buf);
    }
    each_block(buf, q, true, &|quarter| core_par::<P, D>(quarter, w, wp, gate));
    if D::INV {
        widest(buf);
    }
}

// The halves of a forward core whose widest layer is done (`load_top`), each a core of its own.
pub(crate) fn core_halves<P: NTTPrime>(buf: &mut [u32], w: &[u32], wp: &[u32], gate: usize) {
    let half = buf.len() / 2;
    let core = |half: &mut [u32]| core_par::<P, NTTForward>(half, w, wp, gate);
    each_block(buf, half, core_splits(half, gate), &core);
}

// `f` over each block of `len` points: in turn, or halved across the pool.
fn each_block(buf: &mut [u32], len: usize, par: bool, f: &(impl Fn(&mut [u32]) + Sync)) {
    let blocks = buf.len() / len;
    debug_assert!(buf.len() == blocks * len);
    if blocks <= 1 {
        return f(buf);
    }
    let (a, b) = buf.split_at_mut(blocks / 2 * len);
    join_if(par, || each_block(a, len, par, f), || each_block(b, len, par, f));
}

/// `ntt` with every kernel a lane at a time, on one thread: what the vector kernels are tested
/// against and timed against.
#[doc(hidden)]
pub fn ntt_one_lane<P: NTTPrime, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles<P>) {
    if buf.len() < 2 {
        return;
    }
    // SAFETY: the tables are those of a transform of this length.
    unsafe { ntt_on::<u32, P, D>(buf, &Tables::of(buf.len(), tw)) }
}

// A transform with a radix-3 or radix-5 stage outermost and a split somewhere in it: the
// stage's butterflies, then its blocks side by side past its gate.
fn ntt_outer<P: NTTPrime, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles<P>, gates: Gates) {
    let n = buf.len();
    let radix = ntt_radix(n);
    let (w, wp) = tw.stage(radix, n);
    let gate = stage_gate(radix, gates);
    let (par, leg) = (n > gate, n / radix);
    // The stage's own butterflies, in stretches across the pool past its gate: butterfly j
    // touches point j of each leg, so stretches of j share nothing.
    let grain = STAGE.grain(leg, par, gate);
    let butterflies = |buf: &mut [u32]| {
        let x = Shared(buf.as_mut_ptr());
        stretches(leg, grain, &|from, to| stage_stretch::<P, D>(x, n, radix, w, wp, from, to))
    };
    if !D::INV {
        butterflies(buf);
    }
    each_block(buf, leg, par, &|block| ntt::<P, D>(block, tw, gates));
    if D::INV {
        butterflies(buf);
    }
}
