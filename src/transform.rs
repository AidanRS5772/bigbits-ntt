//! The transforms in place: radix 3, 5 (and 7 on the 60-bit tier) outer stages over a power-of-two
//! core. Forward is decimation in frequency into the stages' order; backward is its transpose. `ntt32`
//! and `ntt64` add a pass that leaves residues and makes backward the inverse.
use super::field::{
    typed, Flag,
    ahead, by_arch, mul_shoup, on_lanes64, shoup_of64, shoup_on, shoup_pre, shoup_under, splat2, splat4, Kernel64, Lanes, Lanes64,
    MAX_LANES, Modulus, Montgomery, mul_shoup64, NTTPrime32, NTTPrime64, Red, Reduce, size_parts64, unit_root64,
    NTT_ODD_PARTS64,
};
use super::preset::REORDER_WORK;
use super::twiddles::{validate_ntt32, validate_ntt64, LeafRoots64, NTTDir, NTTForward, NTTTwidles32, NTTTwidles64, MAX_STAGES32};
use super::{join, placed, reaches, split_budget_raw, Cut, Tuning};

/// The transform of `buf` in place mod P, forward or backward by `D`, residues under p in and out.
/// Forward leaves the sums of `x[j] w^(j k)`, w = `ntt_root32::<P>(n)`, in the stages' order
/// (`ntt_natural_order` puts them in frequency order). Backward is the inverse. Its work for
/// `Tuning::pool_from` is its points.
pub fn ntt32<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    debug_assert!(buf.iter().all(|&x| x < P::P));
    let n = buf.len();
    if n < 2 {
        return;
    }
    validate_ntt32::<P>(n, tw);
    placed(tuning.pool_from, n, tuning, |tuning| {
        transform32_on::<P, D>(buf, tw, tuning);
        let grain = tuning.cut_last.grain(n, core_splits(n, tuning));
        if D::INV {
            // 1 / n = p - (p - 1) / n, since n divides p - 1.
            let c = P::P - (P::P - 1) / n as u32;
            let cp = shoup_pre(c, P::P);
            let (first, front, middle, back) = about_zero(buf);
            for x in core::iter::once(first).chain(middle) {
                let r = mul_shoup(*x, c, cp, P::P);
                *x = r.min(r.wrapping_sub(P::P));
            }
            each_facing(front, back, grain / 2, tuning.pool_budget, &|front, back| mirror::<P>(front, back, c, cp));
        } else {
            let x = Shared(buf.as_mut_ptr());
            stretches(n, grain, tuning.pool_budget, &|from, to| reduce_stretch::<P>(x, from, to));
        }
    })
}

/// A forward transform's spectrum put in frequency order in place: slot k then holds the sum of
/// `x[j] w^(j k)`. `ntt_transform_order` is the way back.
/// `buf` is as long as a transform, of any word; no scratch. Its work for `Tuning::pool_from` is a
/// part of its points the target measured (on the M1 3/8 for a power of two, 3/4 otherwise).
pub fn ntt_natural_order<T: Copy + Send>(buf: &mut [T], tuning: &Tuning) {
    let n = buf.len();
    placed(tuning.pool_from, reorder_work::<T>(n), tuning, |t| {
        let budget = if pool_grain(n, t) != usize::MAX { t.pool_budget } else { 1 };
        reorder(buf, false, budget, t)
    })
}

/// The inverse of `ntt_natural_order`: a spectrum in frequency order, put in the order a backward
/// transform takes.
pub fn ntt_transform_order<T: Copy + Send>(buf: &mut [T], tuning: &Tuning) {
    let n = buf.len();
    placed(tuning.pool_from, reorder_work::<T>(n), tuning, |t| {
        let budget = if pool_grain(n, t) != usize::MAX { t.pool_budget } else { 1 };
        reorder(buf, true, budget, t)
    })
}

// A reordering's work in transform points: the target's sixteenths of a point a word, by the word's
// size and whether n is a power of two.
const fn reorder_work<T>(n: usize) -> usize {
    let (two, mixed) = REORDER_WORK[(size_of::<T>() > 4) as usize];
    n / 16 * if n.is_power_of_two() { two } else { mixed }
}

/// A forward transform's spectrum read by frequency where it lies: `spectrum[k]` is the sum of
/// `x[j] w^(j k)`.
pub struct NttSpectrum<'a, T> {
    points: &'a [T],
    part: usize,
    bits: u32,
}

impl<'a, T> NttSpectrum<'a, T> {
    /// Over a forward transform's points. Panics on a length no transform has.
    pub fn new(points: &'a [T]) -> Self {
        let n = points.len();
        let Some((part, bits)) = size_parts64(n.max(1)) else { panic!("{n} points are no transform's") };
        NttSpectrum { points, part, bits: bits as u32 }
    }

    /// Where among the points the sum for frequency `k` lies.
    pub fn slot(&self, k: usize) -> usize {
        assert!(k < self.points.len(), "a transform of {} points has no frequency {k}", self.points.len());
        // Frequency a q + e is in the block holding e mod a, at q bit-reversed.
        let odd = NTT_ODD_PARTS64[self.part];
        let block = RESIDUE_BLOCKS[self.part][k % odd] as usize;
        (block << self.bits) + turned_bits(k / odd, self.bits)
    }
}

impl<T> core::ops::Index<usize> for NttSpectrum<'_, T> {
    type Output = T;

    fn index(&self, k: usize) -> &T {
        &self.points[self.slot(k)]
    }
}

// The frequency at `slot` after a forward transform: a radix-r stage leaves i mod r in its block i.
pub(crate) const fn frequency(mut n: usize, mut slot: usize) -> usize {
    debug_assert!(slot < n);
    let (mut k, mut step) = (0, 1);
    while n > 1 {
        let radix = ntt_radix(n);
        n /= radix;
        k += step * (slot / n);
        step *= radix;
        slot %= n;
    }
    k
}

// Stages' order to frequency order, or `back`. Block d of a 2^t holds a q + to[d] at q's bit reversal:
// each block is bit-reversed, then the a blocks interleaved.
pub(crate) fn reorder<T: Copy + Send>(buf: &mut [T], back: bool, budget: usize, t: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    let Some((part, twos)) = size_parts64(n) else { panic!("{n} points are no transform's") };
    let block = 1 << twos;
    let odd = n / block;
    let short = odd > 1 && n <= INTERLEAVE_HELD;
    let blocks = |buf: &mut [T]| {
        if !short {
            each_block(buf, block, budget, 0, &|_, block, b| bit_reverse(block, b, t));
        }
    };
    if !back {
        blocks(buf);
    }
    if odd > 1 {
        interleave(buf, odd, &BLOCK_RESIDUES[part], (short, back), budget);
    }
    if back {
        blocks(buf);
    }
}

// Per odd part, the frequencies mod it that a transform's blocks hold in turn.
pub(crate) const BLOCK_RESIDUES: [[u8; ODD_MAX]; NTT_ODD_PARTS64.len()] = {
    let mut residues = [[0; ODD_MAX]; NTT_ODD_PARTS64.len()];
    let mut part = 0;
    while part < NTT_ODD_PARTS64.len() {
        let (odd, mut d) = (NTT_ODD_PARTS64[part], 0);
        while d < odd {
            residues[part][d] = frequency(odd, d) as u8;
            d += 1;
        }
        part += 1;
    }
    residues
};

// Two shifts, since an index may have no bits.
const fn turned_bits(q: usize, bits: u32) -> usize {
    q.reverse_bits() >> 1 >> (usize::BITS - 1 - bits)
}

const RESIDUE_BLOCKS: [[u8; ODD_MAX]; NTT_ODD_PARTS64.len()] = {
    let mut blocks = [[0; ODD_MAX]; NTT_ODD_PARTS64.len()];
    let mut part = 0;
    while part < NTT_ODD_PARTS64.len() {
        let (odd, mut d) = (NTT_ODD_PARTS64[part], 0);
        while d < odd {
            blocks[part][BLOCK_RESIDUES[part][d] as usize] = d as u8;
            d += 1;
        }
        part += 1;
    }
    blocks
};

pub(crate) const ODD_MAX: usize = {
    let (mut most, mut part) = (0, 0);
    while part < NTT_ODD_PARTS64.len() {
        if NTT_ODD_PARTS64[part] > most {
            most = NTT_ODD_PARTS64[part];
        }
        part += 1;
    }
    assert!(most <= 256);
    most
};

// Tile side in bits (4,096 points on the stack), and tiles per pool task.
const TILE_LOG: u32 = 6;
const TILE_GRAIN: usize = 8;

// Bit reversal by tiles: an index is top, middle and low parts; one middle's points are a tile of runs,
// swapped with the turned middle's tile run for run.
fn bit_reverse<T: Copy + Send>(x: &mut [T], budget: usize, t: &Tuning) {
    let bits = x.len().trailing_zeros();
    debug_assert!(x.len().is_power_of_two());
    if bits < 2 {
        return;
    }
    let side = (bits / 2).min(TILE_LOG);
    let (mid, len) = (bits - 2 * side, 1usize << side);
    let mut turned = [0usize; 1 << TILE_LOG];
    for (i, turned) in turned[..len].iter_mut().enumerate() {
        *turned = i.reverse_bits() >> (usize::BITS - side);
    }
    let x = Shared(x.as_mut_ptr());
    if mid > 1 {
        return tiles(x, (side, mid), &turned, (0, 1 << mid), budget, t);
    }
    // A middle of at most one bit turns to itself: swap in place.
    for b in 0..1usize << mid {
        for u in 0..len {
            for v in u + 1..len {
                let at = |top: usize, low: usize| (top << (side + mid)) + (b << side) + low;
                // SAFETY: both in bounds, u is not v.
                unsafe { core::ptr::swap(x.0.add(at(u, turned[v])), x.0.add(at(v, turned[u]))) };
            }
        }
    }
}

fn tiles<T: Copy + Send>(x: Shared<T>, (side, mid): (u32, u32), turned: &[usize; 1 << TILE_LOG], (from, to): (usize, usize), budget: usize, t: &Tuning) {
    if budget > 1 && to - from > TILE_GRAIN {
        let (b_left, b_right) = split_budget_raw(budget, 1, 1);
        let half = if b_left == b_right {
            (from + to) / 2
        } else {
            let off = (((to - from) as u128 * b_left as u128) / budget as u128) as usize;
            from + off.clamp(1, to - from - 1)
        };
        join(|| tiles(x, (side, mid), turned, (from, half), b_left, t), || tiles(x, (side, mid), turned, (half, to), b_right, t));
        return;
    }
    let len = 1usize << side;
    // Whether this buffer is past the cache: there, ask for runs a few ahead.
    let (ask_ahead, asks, line) = (t.tile_ahead, reaches(t.tile_ask_from, size_of::<T>() << (2 * side + mid)), t.line);
    let mut held = core::mem::MaybeUninit::<[T; 1 << (2 * TILE_LOG)]>::uninit();
    let held = held.as_mut_ptr() as *mut T;
    for b in from..to {
        let pair = turned_bits(b, mid);
        if b > pair {
            continue;
        }
        // SAFETY: runs are in the buffer and the stack holds a tile; a pair of middles is taken once,
        // by its lesser.
        unsafe {
            let run = |a: usize, b: usize| x.0.add((a << (side + mid)) + (b << side));
            let ask = |a: usize, b: usize| {
                if !asks {
                    return;
                }
                let run = x.0.wrapping_add(((a + ask_ahead) << (side + mid)) + (b << side));
                for at in (0..len).step_by((line / size_of::<T>()).max(1)) {
                    ahead(run.wrapping_add(at));
                }
                ahead(run.wrapping_add(len - 1));
            };
            for a in 0..len {
                ask(a, b);
                core::ptr::copy_nonoverlapping(run(a, b), held.add(a << side), len);
            }
            // Point (a, c) of the pair tile is held at (c turned, a turned); a tile that is its own
            // pair takes them.
            for a in 0..len {
                ask(a, pair);
                let at = run(a, pair);
                for c in 0..len {
                    let from = held.add((turned[c] << side) + turned[a]);
                    if b == pair {
                        *at.add(c) = *from;
                    } else {
                        core::ptr::swap(at.add(c), from);
                    }
                }
            }
            if b != pair {
                for a in 0..len {
                    ask(a, b);
                    core::ptr::copy_nonoverlapping(held.add(a << side), run(a, b), len);
                }
            }
        }
    }
}

// The most points of a matrix that go through the stack, and the most chunks a row is cut into past
// that.
const INTERLEAVE_HELD: usize = 3840;
const INTERLEAVE_CHUNKS: usize = 256;

// Rows to columns: point q of row d goes to q rows + to[d] (or back). A short matrix goes through the
// stack (with `turn`, bit-reversing q); a longer one moves chunks along their permutation's cycles.
// `turn` and `back` stay values: as const generics this was 1-3% slower.
fn interleave<T: Copy + Send>(x: &mut [T], rows: usize, to: &[u8; ODD_MAX], (turn, back): (bool, bool), budget: usize) {
    let len = x.len() / rows;
    if x.len() <= INTERLEAVE_HELD {
        let bits = len.trailing_zeros();
        let mut held = core::mem::MaybeUninit::<[T; INTERLEAVE_HELD]>::uninit();
        // SAFETY: the matrix fits the buffer.
        let held = unsafe {
            core::ptr::copy_nonoverlapping(x.as_ptr(), held.as_mut_ptr() as *mut T, x.len());
            core::slice::from_raw_parts(held.as_ptr() as *const T, x.len())
        };
        // By index: as an iterator this was 2-3% slower.
        #[allow(clippy::needless_range_loop)]
        for d in 0..rows {
            for q in 0..len {
                let column = if turn { turned_bits(q, bits) } else { q };
                let (in_rows, in_columns) = (d * len + q, column * rows + to[d] as usize);
                if back {
                    x[in_rows] = held[in_columns];
                } else {
                    x[in_columns] = held[in_rows];
                }
            }
        }
        return;
    }
    let reach = 1 << (INTERLEAVE_HELD / rows).ilog2();
    let chunks = (len / reach).min(INTERLEAVE_CHUNKS);
    let chunk = len / chunks;
    let columns = |x: &mut [T]| each_block(x, rows * chunk, budget, 0, &|_, columns, b| interleave(columns, rows, to, (false, back), b));
    if back {
        columns(x);
    }
    // Chunk c of row d goes to c rows + d (or back); each cycle swapped through from its start.
    let goes = |at: usize| if back { at % rows * chunks + at / rows } else { at % chunks * rows + at / chunks };
    let mut moved = [0u64; ODD_MAX * INTERLEAVE_CHUNKS / 64];
    for start in 0..rows * chunks {
        if moved[start / 64] >> (start % 64) & 1 == 1 {
            continue;
        }
        let mut at = goes(start);
        while at != start {
            moved[at / 64] |= 1 << (at % 64);
            let (low, high) = x.split_at_mut(start.max(at) * chunk);
            low[start.min(at) * chunk..][..chunk].swap_with_slice(&mut high[..chunk]);
            at = goes(at);
        }
    }
    if !back {
        columns(x);
    }
}

/// The lazy network `ntt32` is made of, which a convolution runs as it is.
/// Forward takes [0, 2p) to [0, 2p): `X[k]` is the sum of `x[j] w^(j k)`, in the stages' order.
/// Backward takes that order, [0, 4p) to [0, 4p): the sum of `X[k] w^(j k)` at j. Both use w, so
/// backward after forward is `n x[-j]`.
#[doc(hidden)]
pub fn transform32<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    validate_ntt32::<P>(n, tw);
    transform32_on::<P, D>(buf, tw, tuning);
}

pub(crate) fn transform32_on<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    if n.is_power_of_two() {
        let (w, wp) = tw.core();
        return core_par::<P, D>(buf, w, wp, tuning);
    }
    if !splits(n, tuning) {
        return ntt_serial::<P, D>(buf, &Tables::of(n, tw), Knobs32::of(tuning));
    }
    ntt_outer::<P, D>(buf, tw, tuning);
}

#[derive(Clone, Copy)]
pub(crate) struct Knobs32 {
    leaf_log: u32,
    prefetch_from: Option<usize>,
    prefetch_ahead: usize,
}

impl Knobs32 {
    #[inline(always)]
    pub(crate) fn of(tuning: &Tuning) -> Self {
        Knobs32 { leaf_log: tuning.leaf_log, prefetch_from: tuning.prefetch_from, prefetch_ahead: tuning.prefetch_ahead }
    }
}

// Whether any step of a transform of n points splits; never off the pool.
fn splits(mut n: usize, t: &Tuning) -> bool {
    while n > 1 {
        match ntt_radix(n) {
            2 => return core_splits(n, t),
            _ if t.splits(n) => return true,
            radix => n /= radix,
        }
    }
    false
}

// A quarter of a split core must be whole vectors.
const CORE_SPLIT_MIN: usize = 256;

#[inline(always)]
pub(crate) fn core_splits(n: usize, t: &Tuning) -> bool {
    t.splits(n) && n >= CORE_SPLIT_MIN
}

#[derive(Clone, Copy)]
struct Tables<'a> {
    outer: [(usize, &'a [u32], &'a [u32]); MAX_STAGES32],
    core: (&'a [u32], &'a [u32]),
}

impl<'a> Tables<'a> {
    // `twiddles::stages`' walk inlined: through it a 60-point transform is 2% slower.
    fn of<P: NTTPrime32>(mut n: usize, tw: &'a impl NTTTwidles32<P>) -> Self {
        let mut outer: [(usize, &[u32], &[u32]); MAX_STAGES32] = [(0, &[], &[]); MAX_STAGES32];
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

// The outermost stage's radix: the largest prime first, 7 (60-bit only), 5, 3, then the core.
pub(crate) const fn ntt_radix(n: usize) -> usize {
    if n.is_multiple_of(7) {
        7
    } else if n.is_multiple_of(5) {
        5
    } else if n.is_multiple_of(3) {
        3
    } else {
        2
    }
}

type Tw<V> = (V, V);

#[inline(always)]
unsafe fn load_tw<V: Lanes>(w: *const u32, wp: *const u32) -> Tw<V> {
    (V::load(w), V::load(wp))
}

// Butterflies in the policy's steps: forward narrow to narrow, backward wide to wide.

// Half-size 1: the twiddle is 1, so a fold stands in for the multiply.
#[inline(always)]
pub(crate) fn dif2_unit<V: Lanes>(x: V, y: V, m: &Modulus<V>) -> (V, V) {
    (Red::fold(Red::add(x, y, m), m), Red::fold(Red::sub(x, y, m), m))
}

#[inline(always)]
pub(crate) fn dit2_unit<V: Lanes>(x: V, y: V, m: &Modulus<V>) -> (V, V) {
    let (a, b) = (Red::fold(x, m), Red::fold(y, m));
    (Red::add(a, b, m), Red::sub(a, b, m))
}

// With g a primitive cube root of one (g^2 = -1 - g):
// y0 = x0 + x1 + x2
// y1 = ((x0 - x2) + g (x1 - x2)) t1
// y2 = ((x0 - x1) - g (x1 - x2)) t2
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

// With b = x1 t1, c = x2 t2:
// y0 = a + b + c, y1 = (a - c) + g (b - c), y2 = (a - b) - g (b - c)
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

// Radix-5 core for both directions. k = [(g + g^4)/2, (g^2 + g^3)/2, (g - g^4)/2, (g^2 - g^3)/2],
// s1 = b + e, s2 = c + d, d1 = b - e, d2 = c - d:
// u1 = a + k0 s1 + k1 s2, v1 = k2 d1 + k3 d2 (outputs 1 and 4 are u1 +- v1),
// u2 = a + k1 s1 + k0 s2, v2 = k3 d1 - k2 d2 (outputs 2 and 3 are u2 +- v2).
// Returns the sum and u1, v1, u2, v2, narrow from narrow inputs.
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

// y_i = (sum of x_l g^(i l)) t_i.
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
    [
        y0,
        Red::add(u1, v1, m),
        Red::add(u2, v2, m),
        Red::sub(u2, v2, m),
        Red::sub(u1, v1, m),
    ]
}

// One core layer over a block, j in [from, to).
#[inline(always)]
unsafe fn pass_2<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, y: *mut u32, (w, wp): (*const u32, *const u32), (from, to): (usize, usize)) {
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

#[inline(always)]
unsafe fn pass_3<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: *mut u32, leg: usize, (w, wp): (*const u32, *const u32), (from, to): (usize, usize)) {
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

// Reads five point and eight twiddle streams, so from legs of `prefetch_from` it prefetches itself.

#[inline(always)]
unsafe fn pass_5<V: Lanes, P: NTTPrime32, D: NTTDir>(
    buf: *mut u32,
    leg: usize,
    (w, wp): (*const u32, *const u32),
    (from, to): (usize, usize),
    knobs: Knobs32,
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
    let far = reaches(knobs.prefetch_from, leg);
    let at = |i: usize, j: usize| i * leg + j;
    let mut j = from;
    while j < to {
        if far {
            let ahead = j + knobs.prefetch_ahead;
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

// Two layers at once over four quarters of q points.
#[inline(always)]
unsafe fn pass_4<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, q: usize, (w, wp): (*const u32, *const u32), (from, to): (usize, usize)) {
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

// Half-size H's twiddles in the lane order `split::<H>` leaves.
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

#[inline(always)]
fn narrow_step<V: Lanes, D: NTTDir, const H: usize>(a: V, b: V, t: Tw<V>, m: &Modulus<V>) -> (V, V) {
    let (x, y) = V::split::<H>(a, b);
    let (x, y) = match (H, D::INV) {
        (1, false) => dif2_unit::<V>(x, y, m),
        (1, true) => dit2_unit::<V>(x, y, m),
        (_, false) => Red::gs(x, y, t.0, t.1, m),
        (_, true) => Red::ct(x, y, t.0, t.1, m),
    };
    V::join::<H>(x, y)
}

// Every layer from half-size TOP down, two vectors between one load and one store.
#[inline(always)]
unsafe fn narrow_run<V: Lanes, P: NTTPrime32, D: NTTDir, const TOP: usize>(x: *mut u32, n: usize, tw: (*const u32, *const u32)) {
    debug_assert!(TOP < V::N && n.is_multiple_of(2 * V::N));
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

#[inline(always)]
unsafe fn unit_pass_2<P: NTTPrime32, D: NTTDir>(x: *mut u32, n: usize) {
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

#[inline(always)]
pub(crate) unsafe fn narrow_tail<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, n: usize, top: usize, tw: (*const u32, *const u32)) {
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

#[inline(always)]
pub(crate) unsafe fn single_layer<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, m: usize, h: usize, tw: (*const u32, *const u32)) {
    let layer = (tw.0.add(h), tw.1.add(h));
    let mut k = 0;
    while k < m {
        pass_2::<V, P, D>(x.add(k), x.add(k + h), layer, (0, h));
        k += 2 * h;
    }
}

#[inline(always)]
pub(crate) unsafe fn double_layer<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, m: usize, q: usize, tw: (*const u32, *const u32)) {
    let mut k = 0;
    while k < m {
        pass_4::<V, P, D>(x.add(k), q, tw, (0, q));
        k += 4 * q;
    }
}

// The core over m cached points: wide layers in pairs, the narrow ones, the unit layer last.
#[inline(always)]
unsafe fn leaf_on<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, m: usize, tw: (*const u32, *const u32)) {
    debug_assert!(m >= 2 && m >= 2 * V::N || V::N == 1);
    let wide_from = if V::N > 2 { V::N } else { 2 };
    let top = m / 2;
    // An odd one out among the wide layers is the widest.
    let odd = top >= wide_from && (top / wide_from).trailing_zeros().is_multiple_of(2);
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

#[inline(always)]
pub(crate) unsafe fn leaf<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, m: usize, tw: (*const u32, *const u32)) {
    if m < 2 {
        return;
    }
    if V::N > 1 && m < 2 * V::N {
        leaf_on::<u32, P, D>(x, m, tw)
    } else {
        leaf_on::<V, P, D>(x, m, tw)
    }
}

// A leaf's log: a leaf or half of it, whichever leaves an even count of layers above.
#[inline(always)]
pub(crate) const fn leaf_log(log: u32, leaf: u32) -> u32 {
    if log <= leaf {
        log
    } else {
        leaf - (log - leaf) % 2
    }
}

// Past a leaf, depth first: a block's two widest layers, then each quarter. Backward the reverse.
#[inline(always)]
unsafe fn core_block<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, n: usize, tw: (*const u32, *const u32), k: Knobs32) {
    debug_assert!(n.is_power_of_two());
    let log = n.trailing_zeros();
    if log <= k.leaf_log {
        return leaf::<V, P, D>(x, n, tw);
    }
    let leaf_log = leaf_log(log, k.leaf_log);
    let leaf_len = 1usize << leaf_log;
    let levels = (log - leaf_log) / 2;
    let mut at = 0;
    while at < n {
        if !D::INV {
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
unsafe fn core_2_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], k: Knobs32) {
    debug_assert!(w.len() >= buf.len() && wp.len() >= buf.len());
    core_block::<V, P, D>(buf.as_mut_ptr(), buf.len(), (w.as_ptr(), wp.as_ptr()), k)
}

// Blocks under two vectors have only narrow layers, taken over all blocks at once.
#[inline(always)]
unsafe fn cores_on<V: Lanes, P: NTTPrime32, D: NTTDir>(x: *mut u32, n: usize, len: usize, tw: (*const u32, *const u32), k: Knobs32) {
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
        core_block::<V, P, D>(x.add(at), len, tw, k);
        at += len;
    }
}

// One thread: forward the outer stages then the cores; backward the reverse.
#[inline(always)]
unsafe fn ntt_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tables: &Tables, k: Knobs32) {
    let (x, n) = (buf.as_mut_ptr(), buf.len());
    let mut lens = [n; MAX_STAGES32 + 1];
    let mut i = 0;
    while i < MAX_STAGES32 {
        let radix = tables.outer[i].0;
        lens[i + 1] = match lens[i].checked_div(radix) {
            Some(len) => len,
            None => lens[i],
        };
        i += 1;
    }
    let core = lens[MAX_STAGES32];
    let tw = (tables.core.0.as_ptr(), tables.core.1.as_ptr());
    debug_assert!(core.is_power_of_two() && (core < 2 || tables.core.0.len() >= core));

    if D::INV {
        cores_on::<V, P, D>(x, n, core, tw, k);
    }
    let mut step = 0;
    while step < MAX_STAGES32 {
        let at = if D::INV { MAX_STAGES32 - 1 - step } else { step };
        let (radix, w, wp) = tables.outer[at];
        if radix != 0 {
            let mut block = 0;
            while block < n {
                let part = core::slice::from_raw_parts_mut(x.add(block), lens[at]);
                stage_on::<V, P, D>(part, radix, w, wp, k);
                block += lens[at];
            }
        }
        step += 1;
    }
    if !D::INV {
        cores_on::<V, P, D>(x, n, core, tw, k);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_stretch_on<V: Lanes, P: NTTPrime32, D: NTTDir>(
    x: Shared,
    n: usize,
    radix: usize,
    w: &[u32],
    wp: &[u32],
    from: usize,
    to: usize,
    k: Knobs32,
) {
    debug_assert!(n.is_multiple_of(radix) && w.len() == (radix - 1) * (n / radix) && wp.len() == w.len());
    let whole = to - (to - from) % V::N;
    let tw = (w.as_ptr(), wp.as_ptr());
    // Each arm divides by a constant.
    if radix == 3 {
        pass_3::<V, P, D>(x.0, n / 3, tw, (from, whole));
        pass_3::<u32, P, D>(x.0, n / 3, tw, (whole, to));
    } else {
        pass_5::<V, P, D>(x.0, n / 5, tw, (from, whole), k);
        pass_5::<u32, P, D>(x.0, n / 5, tw, (whole, to), k);
    }
}

#[inline(always)]
pub(crate) unsafe fn stage_on<V: Lanes, P: NTTPrime32, D: NTTDir>(buf: &mut [u32], radix: usize, w: &[u32], wp: &[u32], k: Knobs32) {
    let n = buf.len();
    let leg = if radix == 3 { n / 3 } else { n / 5 };
    stage_stretch_on::<V, P, D>(Shared(buf.as_mut_ptr()), n, radix, w, wp, 0, leg, k);
}

by_arch!(pub(crate) fn core_2<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], k: Knobs32) => core_2_on);
by_arch!(pub(crate) fn stage_stretch<P: NTTPrime32, D: NTTDir>(x: Shared, n: usize, radix: usize, w: &[u32], wp: &[u32], from: usize, to: usize, k: Knobs32) => stage_stretch_on);
by_arch!(fn ntt_serial<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tables: &Tables<'_>, k: Knobs32) => ntt_on);

// Shared across the pool: each task has its own stretch.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T = u32>(pub(crate) *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

#[inline(always)]
unsafe fn double_stretch_on<V: Lanes, P: NTTPrime32, D: NTTDir>(x: Shared, q: usize, w: &[u32], wp: &[u32], from: usize, to: usize) {
    pass_4::<V, P, D>(x.0, q, (w.as_ptr(), wp.as_ptr()), (from, to))
}

by_arch!(fn double_stretch<P: NTTPrime32, D: NTTDir>(x: Shared, q: usize, w: &[u32], wp: &[u32], from: usize, to: usize) => double_stretch_on);

// `f` over [0, len) in stretches of at most `grain` (capped by `budget` leaves), each but the last
// whole vectors.
#[inline(always)]
pub(crate) fn stretches(len: usize, grain: usize, budget: usize, f: &(impl Fn(usize, usize) + Sync)) {
    if budget <= 1 || len <= grain {
        f(0, len)
    } else {
        halves(0, len, grain, budget, f)
    }
}

fn halves(from: usize, to: usize, grain: usize, budget: usize, f: &(impl Fn(usize, usize) + Sync)) {
    let span = to - from;
    if budget <= 1 || span <= grain.max(2 * MAX_LANES) {
        return f(from, to);
    }
    let (b_left, b_right) = split_budget_raw(budget, 1, 1);
    let mid_off = if b_left == b_right {
        (span / 2) & !(MAX_LANES - 1)
    } else {
        (((span as u128 * b_left as u128) / budget as u128) as usize) & !(MAX_LANES - 1)
    };
    if mid_off == 0 || mid_off >= span {
        return f(from, to);
    }
    let mid = from + mid_off;
    join(|| halves(from, mid, grain, b_left, f), || halves(mid, to, grain, b_right, f));
}

// `least` points a stretch, only where that makes `count` of them.
impl Cut {
    pub(crate) fn grain(&self, len: usize, splits: bool) -> usize {
        if splits && len / self.count >= self.least {
            self.least
        } else {
            usize::MAX
        }
    }
}

pub(crate) fn pool_grain(n: usize, t: &Tuning) -> usize {
    t.cut_light.grain(n, core_splits(n, t))
}

// `ntt32` forward: under p from under 2p, four vectors a turn.
#[inline(always)]
unsafe fn reduce_range<V: Lanes, P: NTTPrime32>(x: *mut u32, (from, to): (usize, usize)) {
    debug_assert!((to - from) % V::N == 0);
    let p = V::splat(P::P);
    let mut i = from;
    while i + 4 * V::N <= to {
        let (a, b) = (V::load(x.add(i)), V::load(x.add(i + V::N)));
        let (c, d) = (V::load(x.add(i + 2 * V::N)), V::load(x.add(i + 3 * V::N)));
        debug_assert!(a.all_lt(2 * P::P) && b.all_lt(2 * P::P) && c.all_lt(2 * P::P) && d.all_lt(2 * P::P));
        a.vmin(a.vsub(p)).store(x.add(i));
        b.vmin(b.vsub(p)).store(x.add(i + V::N));
        c.vmin(c.vsub(p)).store(x.add(i + 2 * V::N));
        d.vmin(d.vsub(p)).store(x.add(i + 3 * V::N));
        i += 4 * V::N;
    }
    while i < to {
        let v = V::load(x.add(i));
        debug_assert!(v.all_lt(2 * P::P));
        v.vmin(v.vsub(p)).store(x.add(i));
        i += V::N;
    }
}

#[inline(always)]
unsafe fn reduce_stretch_on<V: Lanes, P: NTTPrime32>(x: Shared, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    reduce_range::<V, P>(x.0, (from, whole));
    reduce_range::<u32, P>(x.0, (whole, to));
}

by_arch!(fn reduce_stretch<P: NTTPrime32>(x: Shared, from: usize, to: usize) => reduce_stretch_on);

// `ntt32` backward: points j and n - j swap, each times 1/n under p.
#[inline(always)]
unsafe fn mirror_range<V: Lanes, P: NTTPrime32>(front: *mut u32, back: *mut u32, len: usize, (c, cp): (u32, u32), (from, to): (usize, usize)) {
    debug_assert!((to - from) % V::N == 0);
    let (p, c, cp) = (V::splat(P::P), V::splat(c), V::splat(cp));
    let mut i = from;
    while i < to {
        let (near, far) = (front.add(i), back.add(len - i - V::N));
        let (x, y) = (V::load(near), V::load(far));
        shoup_under(y, c, cp, p).reverse().store(near);
        shoup_under(x, c, cp, p).reverse().store(far);
        i += V::N;
    }
}

#[inline(always)]
unsafe fn mirror_on<V: Lanes, P: NTTPrime32>(front: &mut [u32], back: &mut [u32], c: u32, cp: u32) {
    debug_assert!(front.len() == back.len());
    let (len, front, back) = (front.len(), front.as_mut_ptr(), back.as_mut_ptr());
    let whole = len - len % V::N;
    mirror_range::<V, P>(front, back, len, (c, cp), (0, whole));
    mirror_range::<u32, P>(front, back, len, (c, cp), (whole, len));
}

by_arch!(fn mirror<P: NTTPrime32>(front: &mut [u32], back: &mut [u32], c: u32, cp: u32) => mirror_on);

// Points as negating the index moves them: the first and an even count's middle stay; two stretches
// face each other.
fn about_zero<T>(buf: &mut [T]) -> (&mut T, &mut [T], &mut [T], &mut [T]) {
    let (first, rest) = buf.split_first_mut().expect("a transform has a point");
    let pairs = rest.len() / 2;
    let (front, rest) = rest.split_at_mut(pairs);
    let (middle, back) = rest.split_at_mut(rest.len() - pairs);
    (first, front, middle, back)
}

fn each_facing<T: Send>(front: &mut [T], back: &mut [T], grain: usize, budget: usize, f: &(impl Fn(&mut [T], &mut [T]) + Sync)) {
    let len = front.len();
    if budget <= 1 || len <= grain.max(1) {
        return f(front, back);
    }
    let (b_left, b_right) = split_budget_raw(budget, 1, 1);
    let mid = if b_left == b_right {
        len / 2
    } else {
        (((len as u128 * b_left as u128) / budget as u128) as usize).clamp(1, len - 1)
    };
    let (near, far) = front.split_at_mut(mid);
    let (facing_far, facing_near) = back.split_at_mut(len - mid);
    join(|| each_facing(near, facing_near, grain, b_left, f), || each_facing(far, facing_far, grain, b_right, f));
}

fn core_par<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], w: &[u32], wp: &[u32], t: &Tuning) {
    let n = buf.len();
    if !core_splits(n, t) {
        return core_2::<P, D>(buf, w, wp, Knobs32::of(t));
    }
    debug_assert!(n.is_power_of_two() && w.len() >= n && wp.len() >= n);
    // Butterfly j touches j, q + j, 2q + j, 3q + j: stretches share nothing.
    let q = n / 4;
    let grain = t.cut_core.grain(q, true);
    let widest = |buf: &mut [u32]| {
        let x = Shared(buf.as_mut_ptr());
        stretches(q, grain, t.pool_budget, &|from, to| double_stretch::<P, D>(x, q, w, wp, from, to))
    };
    if !D::INV {
        widest(buf);
    }
    each_block(buf, q, t.pool_budget, 0, &|_, quarter, b| core_par::<P, D>(quarter, w, wp, &t.with_budget(b)));
    if D::INV {
        widest(buf);
    }
}

pub(crate) fn core_halves<P: NTTPrime32>(buf: &mut [u32], w: &[u32], wp: &[u32], t: &Tuning) {
    let half = buf.len() / 2;
    let budget = if core_splits(half, t) { t.pool_budget } else { 1 };
    each_block(buf, half, budget, 0, &|_, half, b| core_par::<P, NTTForward>(half, w, wp, &t.with_budget(b)));
}

// `f` over each block with its index and remaining worker budget: in turn, or halved across the pool.
fn each_block<T: Send>(buf: &mut [T], len: usize, budget: usize, at: usize, f: &(impl Fn(usize, &mut [T], usize) + Sync)) {
    let blocks = buf.len() / len;
    debug_assert!(buf.len() == blocks * len);
    if blocks <= 1 || budget <= 1 {
        for (i, blk) in buf.chunks_exact_mut(len).enumerate() {
            f(at + i, blk, budget);
        }
        return;
    }
    let half = blocks / 2;
    let (a, b) = buf.split_at_mut(half * len);
    let (b_left, b_right) = split_budget_raw(budget, half, blocks - half);
    join(|| each_block(a, len, b_left, at, f), || each_block(b, len, b_right, at + half, f));
}

/// `transform32` a lane at a time on one thread: what the vector kernels are tested and timed
/// against.
#[doc(hidden)]
pub fn ntt_one_lane<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles32<P>, tuning: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    validate_ntt32::<P>(n, tw);
    // SAFETY: `validate_ntt32` verified the size and tables.
    unsafe { ntt_on::<u32, P, D>(buf, &Tables::of(n, tw), Knobs32::of(tuning)) }
}

fn ntt_outer<P: NTTPrime32, D: NTTDir>(buf: &mut [u32], tw: &impl NTTTwidles32<P>, t: &Tuning) {
    let n = buf.len();
    let radix = ntt_radix(n);
    let (w, wp) = tw.stage(radix, n);
    let k = Knobs32::of(t);
    let (par, leg) = (t.splits(n), n / radix);
    let budget = if par { t.pool_budget } else { 1 };
    let grain = t.cut_stage.grain(leg, par);
    let butterflies = |buf: &mut [u32]| {
        let x = Shared(buf.as_mut_ptr());
        stretches(leg, grain, budget, &|from, to| stage_stretch::<P, D>(x, n, radix, w, wp, from, to, k))
    };
    if !D::INV {
        butterflies(buf);
    }
    each_block(buf, leg, budget, 0, &|_, block, b| transform32_on::<P, D>(block, tw, &t.with_budget(b)));
    if D::INV {
        butterflies(buf);
    }
}

// The 60-bit tier. A block of m points is a polynomial mod z^m - c (c = 1 for the whole buffer); each
// stage splits a block by c's roots, so a twiddle belongs to a block.

/// The 60-bit tier's transform in place mod Q, forward or backward by `D`, residues in and out
/// (`ntt32`'s contract). Forward's root is `ntt_root64::<Q>(n)`. Its floor is
/// `Tuning::pool_from64`.
pub fn ntt64<Q: NTTPrime64, D: NTTDir>(buf: &mut [u64], tw: &impl NTTTwidles64<Q>, tuning: &Tuning) {
    debug_assert!(buf.iter().all(|&x| x < Q::P));
    let n = buf.len();
    if n < 2 {
        return;
    }
    validate_ntt64::<Q>(n, tw, Some(tuning.leaf64));
    placed(tuning.pool_from64, n, tuning, |t| {
        let grain = t.cut_last.grain(n, core_splits(n, t));
        if D::INV {
            transform64::<Q, D>(buf, tw, t, 16);
            let c = shoup_of64::<Q>(Q::P - (Q::P - 1) / n as u64);
            let (first, front, middle, back) = about_zero(buf);
            for x in core::iter::once(first).chain(middle) {
                *x = under(mul_shoup64(*x, c, Q::P), Q::P);
            }
            each_facing(front, back, grain / 2, t.pool_budget, &|front, back| on_lanes64::<Q, _>(Mirror { front, back, c }));
        } else {
            transform64::<Q, D>(buf, tw, t, loaded_under(n));
            pass64::<Q, 1>(buf, grain, t.pool_budget, Reduced);
        }
    })
}

// p's a loaded operand is under: 4 for a power of two, 2 for a mixed size.
pub(crate) const fn loaded_under(n: usize) -> u64 {
    if n.is_power_of_two() { 4 } else { 2 }
}

// The lazy network: forward [0, 16p) to [0, 16p) (input under `takes` p's); backward [0, 4p) to [0,
// 16p), giving n x[-j] after forward.
pub(crate) fn transform64<Q: NTTPrime64, D: NTTDir>(buf: &mut [u64], tw: &impl NTTTwidles64<Q>, t: &Tuning, takes: u64) {
    network64::<Q, D, fn(usize, &mut [u64])>(buf, tw, t, takes, None)
}

// `fill(slot, out)` writes the input from `slot` on.
pub(crate) trait Fill64: Fn(usize, &mut [u64]) + Sync {}
impl<F: Fn(usize, &mut [u64]) + Sync> Fill64 for F {}

// Forward of `fill`'s points, the first pass filling a tile at a time.
pub(crate) fn transform64_of<Q: NTTPrime64, F: Fill64>(buf: &mut [u64], tw: &impl NTTTwidles64<Q>, t: &Tuning, takes: u64, fill: &F) {
    debug_assert!(fills64(buf.len(), t));
    network64::<Q, NTTForward, F>(buf, tw, t, takes, Some(fill))
}

// Whether the first pass fills: where it and the load are both cut for the pool.
#[inline]
pub(crate) fn fills64(n: usize, t: &Tuning) -> bool {
    pool_grain(n, t) != usize::MAX
        && match ntt_radix(n) {
            2 => n.trailing_zeros().is_multiple_of(2) || reaches(t.top8_min, n),
            _ => t.splits(n),
        }
}

fn network64<Q: NTTPrime64, D: NTTDir, F: Fill64>(buf: &mut [u64], tw: &impl NTTTwidles64<Q>, t: &Tuning, takes: u64, fill: Option<&F>) {
    debug_assert!(fill.is_none() || !D::INV);
    if buf.len() >= 2 {
        blocks64::<Q, D, F>(buf, tw, t, (1, 0), takes, fill);
    }
}

// Block `at` of `blocks`: its stage, twisted by its frequency's root, then each sub-block, down to a
// core. Forward from values under `bound` p's, which `grows` keeps under 16p.
fn blocks64<Q: NTTPrime64, D: NTTDir, F: Fill64>(x: &mut [u64], tw: &impl NTTTwidles64<Q>, t: &Tuning, (blocks, at): (usize, usize), mut bound: u64, fill: Option<&F>) {
    let (len, whole) = (x.len(), blocks == 1);
    let radix = ntt_radix(len);
    if radix == 2 {
        let (roots, leaves) = (tw.core(at), tw.leaves(at));
        return if D::INV { core64_bwd::<Q>(x, roots, leaves, t, whole) } else { core64_fwd::<Q, F>(x, roots, leaves, bound, t, whole, fill) };
    }
    if nines64(len, t) {
        return trip9_64::<Q, D, F>(x, tw, t, (blocks, at), bound, fill);
    }
    let (freq, grain) = (frequency(blocks, at), stage_grain(radix, len, t));
    let budget = if t.splits(len) { t.pool_budget } else { 1 };
    // The whole transform's legs are untwisted, so forward skips the twist where they are under 2p.
    if !D::INV {
        let unit = whole && bound <= 2;
        let fold = grows(&mut bound, stage_adds(radix));
        match fill {
            Some(fill) => first_stage64::<Q, F>(x, radix, (fold, unit), grain, fill, t),
            None => stage64::<Q, D>(x, radix, blocks, freq, (fold, unit), grain, budget),
        }
    }
    each_block(x, len / radix, budget, at * radix, &|at, x, b| blocks64::<Q, D, fn(usize, &mut [u64])>(x, tw, &t.with_budget(b), (blocks * radix, at), bound, None));
    if D::INV {
        stage64::<Q, D>(x, radix, blocks, freq, (false, whole), grain, budget);
    }
}

#[inline(always)]
fn nines64(len: usize, t: &Tuning) -> bool {
    reaches(t.trip9, len) && ntt_radix(len) == 3 && ntt_radix(len / 3) == 3
}

// A radix-3 stage and its thirds' in one trip (`nine64`), then each ninth: the same steps and folds as
// `blocks64`.
fn trip9_64<Q: NTTPrime64, D: NTTDir, F: Fill64>(
    x: &mut [u64],
    tw: &impl NTTTwidles64<Q>,
    t: &Tuning,
    (blocks, at): (usize, usize),
    mut bound: u64,
    fill: Option<&F>,
) {
    let len = x.len();
    let (whole, grain, roots) = (blocks == 1, stage_grain(9, len, t), roots9::<Q>(blocks, at));
    let budget = if t.splits(len) { t.pool_budget } else { 1 };
    if !D::INV {
        let unit = whole && bound <= 2;
        let (fold, folds) = (grows(&mut bound, stage_adds(3)), grows(&mut bound, stage_adds(3)));
        // A fold leaves the bound at 12p, so the second stage does not fold too.
        debug_assert!(!(fold && folds) && !(unit && (fold || folds)));
        match (fold, unit, folds) {
            (true, ..) => nine_fwd::<Q, F, true, false, false>(x, grain, roots, fill, t),
            (_, true, _) => nine_fwd::<Q, F, false, true, false>(x, grain, roots, fill, t),
            (_, _, true) => nine_fwd::<Q, F, false, false, true>(x, grain, roots, fill, t),
            _ => nine_fwd::<Q, F, false, false, false>(x, grain, roots, fill, t),
        }
    }
    each_block(x, len / 9, budget, at * 9, &|at, x, b| blocks64::<Q, D, fn(usize, &mut [u64])>(x, tw, &t.with_budget(b), (blocks * 9, at), bound, None));
    if D::INV {
        if whole {
            nine_bwd::<Q, true>(x, grain, roots, t)
        } else {
            nine_bwd::<Q, false>(x, grain, roots, t)
        }
    }
}

type Roots9 = ([[u64; 2]; 2], [[[u64; 2]; 2]; 3]);

fn roots9<Q: NTTPrime64>(blocks: usize, at: usize) -> Roots9 {
    let twists = |blocks: usize, freq: usize| [unit_root64::<Q>(freq, blocks * 3), unit_root64::<Q>(2 * freq, blocks * 3)];
    (twists(blocks, frequency(blocks, at)), [0, 1, 2].map(|j| twists(blocks * 3, frequency(blocks * 3, at * 3 + j))))
}

fn nine_fwd<Q: NTTPrime64, F: Fill64, const FOLD: bool, const UNIT: bool, const FOLDS: bool>(x: &mut [u64], grain: usize, (first, thirds): Roots9, fill: Option<&F>, t: &Tuning) {
    nine64::<Q, _, _, F>(x, grain, (Stage3Fwd::<FOLD, UNIT> { rho: first }, thirds.map(|rho| Stage3Fwd::<FOLDS, false> { rho })), false, fill, t)
}

fn nine_bwd<Q: NTTPrime64, const UNIT: bool>(x: &mut [u64], grain: usize, (first, thirds): Roots9, t: &Tuning) {
    nine64::<Q, _, _, fn(usize, &mut [u64])>(x, grain, (Stage3Bwd::<UNIT> { rho: first }, thirds.map(|rho| Stage3Bwd::<false> { rho })), true, None, t)
}

// A radix-3 stage (`first`) and its thirds' in one trip, a tile of ninths at a time: the same steps as
// a trip each. Forward the block's stage first; backward its thirds' first.
fn nine64<Q: NTTPrime64, A: Butterfly64<3> + Sync, B: Butterfly64<3> + Sync, F: Fill64>(
    x: &mut [u64],
    grain: usize,
    (first, thirds): (A, [B; 3]),
    inv: bool,
    fill: Option<&F>,
    t: &Tuning,
) {
    let leg = x.len() / 9;
    tiles64(legs64::<9>(x), grain, t.pool_budget, t.tile64, &|at, mut tile| {
        if let Some(fill) = fill {
            tile.iter_mut().enumerate().for_each(|(k, part)| fill(k * leg + at, part));
        }
        let [x0, x1, x2, x3, x4, x5, x6, x7, x8] = tile;
        if inv {
            sweep64::<Q, 3>([&mut *x0, &mut *x1, &mut *x2], thirds[0]);
            sweep64::<Q, 3>([&mut *x3, &mut *x4, &mut *x5], thirds[1]);
            sweep64::<Q, 3>([&mut *x6, &mut *x7, &mut *x8], thirds[2]);
        }
        // Leg i is ninths 3i to 3i + 2: butterflies meet ninths j, 3 + j, 6 + j.
        sweep64::<Q, 3>([&mut *x0, &mut *x3, &mut *x6], first);
        sweep64::<Q, 3>([&mut *x1, &mut *x4, &mut *x7], first);
        sweep64::<Q, 3>([&mut *x2, &mut *x5, &mut *x8], first);
        if !inv {
            sweep64::<Q, 3>([x0, x1, x2], thirds[0]);
            sweep64::<Q, 3>([x3, x4, x5], thirds[1]);
            sweep64::<Q, 3>([x6, x7, x8], thirds[2]);
        }
    });
}

#[inline(always)]
fn stage_grain(radix: usize, len: usize, t: &Tuning) -> usize {
    t.cut_stage.grain(len / radix, t.splits(len))
}

// Whether unmultiplied points come down before a step adding `by` p's (to 8p, or 4p before radix 7).
// Moves the bound on.
#[inline(always)]
fn grows(bound: &mut u64, by: u64) -> bool {
    let fold = *bound + by > 16;
    if fold {
        *bound = 8.min(16 - by);
    }
    *bound += by;
    fold
}

#[inline(always)]
fn stage_adds(radix: usize) -> u64 {
    2 * (radix as u64 - 1)
}

// The network a level at a time, as the device runs it: the passes `blocks64`, `core64_fwd` and
// `block64_fwd` make, with their flags. `trip`, `trip9`, `leaf64`, `tile64` and the lanes only regroup
// them.
#[cfg(any(test, feature = "wgpu"))]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Step64 {
    Stage { radix: u32, fold: bool, unit: bool },
    Top8 { fold: bool },
    Pass4Unit { fold: bool },
    Pass2Unit { fold: bool },
    Pass2 { fold: bool },
    Pass4 { fold: bool },
}

#[cfg(any(test, feature = "wgpu"))]
impl Step64 {
    pub(crate) const fn layers(self) -> u32 {
        match self {
            Step64::Stage { .. } => 0,
            Step64::Top8 { .. } => 3,
            Step64::Pass4Unit { .. } | Step64::Pass4 { .. } => 2,
            Step64::Pass2Unit { .. } | Step64::Pass2 { .. } => 1,
        }
    }

    #[cfg(feature = "wgpu")]
    pub(crate) const fn radix(self) -> Option<u32> {
        match self {
            Step64::Stage { radix, .. } => Some(radix),
            _ => None,
        }
    }
}

// The steps of a transform, outermost first, as forward runs them. Forward from values under `takes`
// p's, folding where `grows` says; backward (`inv`, from 4p) no folds.
#[cfg(any(test, feature = "wgpu"))]
pub(crate) fn steps64(n: usize, takes: u64, inv: bool, t: &Tuning) -> Vec<Step64> {
    let mut steps = Vec::new();
    if n < 2 {
        return steps;
    }
    let (mut len, mut bound, mut whole) = (n, takes, true);
    while ntt_radix(len) != 2 {
        let radix = ntt_radix(len);
        let unit = whole && bound <= 2;
        let fold = grows(&mut bound, stage_adds(radix));
        steps.push(Step64::Stage { radix: radix as u32, fold, unit });
        (len, whole) = (len / radix, false);
    }
    let k = len.trailing_zeros();
    let mut pairs = k / 2;
    if whole && len >= 4 {
        let top = if k % 2 == 1 && reaches(t.top8_min, len) {
            pairs -= 1;
            Step64::Top8 { fold: bound > 4 }
        } else if k % 2 == 1 {
            Step64::Pass2Unit { fold: bound > 8 }
        } else {
            pairs -= 1;
            Step64::Pass4Unit { fold: bound > 4 }
        };
        steps.push(top);
        bound = 16;
    } else if k % 2 == 1 {
        let fold = grows(&mut bound, 2);
        steps.push(Step64::Pass2 { fold });
    }
    for _ in 0..pairs {
        let fold = grows(&mut bound, 4);
        steps.push(Step64::Pass4 { fold });
    }
    if inv {
        for (at, step) in steps.iter_mut().enumerate() {
            *step = match *step {
                Step64::Stage { radix, .. } => Step64::Stage { radix, fold: false, unit: at == 0 },
                Step64::Top8 { .. } => Step64::Top8 { fold: false },
                Step64::Pass4Unit { .. } => Step64::Pass4Unit { fold: false },
                Step64::Pass2Unit { .. } => Step64::Pass2Unit { fold: false },
                Step64::Pass2 { .. } => Step64::Pass2 { fold: false },
                Step64::Pass4 { .. } => Step64::Pass4 { fold: false },
            };
        }
    }
    steps
}

// Each outer stage's twists: block `at` twists leg l by w^(f l), w the primitive (blocks r)-th root, f
// its frequency; at [at (r - 1) + l - 1].
#[cfg(any(test, feature = "wgpu"))]
pub(crate) fn stage_twists64<Q: NTTPrime64>(n: usize) -> Vec<Vec<[u64; 2]>> {
    let (mut len, mut blocks, mut levels) = (n.max(1), 1, Vec::new());
    while ntt_radix(len) != 2 {
        let radix = ntt_radix(len);
        let twists = (0..blocks).flat_map(|at| {
            let freq = frequency(blocks, at);
            (1..radix).map(move |l| unit_root64::<Q>(freq * l, blocks * radix))
        });
        levels.push(twists.collect());
        (len, blocks) = (len / radix, blocks * radix);
    }
    levels
}

// The steps a level at a time over every block, as the device runs them on the CPU's butterflies.
#[cfg(test)]
pub(crate) fn run_steps64<Q: NTTPrime64, D: NTTDir>(x: &mut [u64], tw: &impl NTTTwidles64<Q>, steps: &[Step64], t: &Tuning) {
    let n = x.len();
    if n < 2 {
        return;
    }
    let (core, twists) = (1usize << n.trailing_zeros(), stage_twists64::<Q>(n));
    let odd = n / core;
    let (mut blocks, mut level, mut depth, mut places) = (1usize, 0usize, 0u32, Vec::new());
    for step in steps {
        places.push((blocks, level, depth));
        if let Step64::Stage { radix, .. } = *step {
            (blocks, level) = (blocks * radix as usize, level + 1);
        }
        depth += step.layers();
    }
    let one = usize::MAX;
    let mut order: Vec<_> = steps.iter().zip(&places).collect();
    if D::INV {
        order.reverse();
    }
    for (&step, &(blocks, level, depth)) in order {
        if let Step64::Stage { radix, fold, unit } = step {
            let r = radix as usize;
            for (at, block) in x.chunks_exact_mut(n / blocks).enumerate() {
                let rho = |l: usize| twists[level][at * (r - 1) + l - 1];
                typed!(F = fold, U = unit => match (r, D::INV) {
                    (3, false) => pass64::<Q, 3>(block, one, 1, Stage3Fwd::<{ F::ON }, { U::ON }> { rho: [rho(1), rho(2)] }),
                    (3, true) => pass64::<Q, 3>(block, one, 1, Stage3Bwd::<{ U::ON }> { rho: [rho(1), rho(2)] }),
                    (5, false) => pass64::<Q, 5>(block, one, 1, Stage5Fwd::<{ F::ON }, { U::ON }>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
                    (5, true) => pass64::<Q, 5>(block, one, 1, Stage5Bwd::<{ U::ON }>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
                    (_, false) => pass64::<Q, 7>(block, one, 1, Stage7Fwd::<{ F::ON }, { U::ON }>::of::<Q>()),
                    (_, true) => pass64::<Q, 7>(block, one, 1, Stage7Bwd::of::<Q>()),
                })
            }
            continue;
        }
        let m = 1usize << depth;
        for (b, part) in x.chunks_exact_mut(core).enumerate().take(odd) {
            let roots = tw.core(b);
            let four = |i: usize| [roots[m + i], roots[2 * (m + i)], roots[2 * (m + i) + 1]];
            for (i, block) in part.chunks_exact_mut(core >> depth).enumerate() {
                match (step, D::INV) {
                    (Step64::Pass4 { fold }, false) => typed!(F = fold => pass64::<Q, 4>(block, one, 1, Pass4Fwd::<{ F::ON }> { roots: four(i) })),
                    (Step64::Pass4 { .. }, true) => pass64::<Q, 4>(block, one, 1, Pass4Bwd { roots: four(i) }),
                    (Step64::Pass2 { fold }, false) => typed!(F = fold => pass64::<Q, 2>(block, one, 1, Pass2Fwd::<{ F::ON }> { s: roots[m + i] })),
                    (Step64::Pass2 { .. }, true) => pass64::<Q, 2>(block, one, 1, Pass2Bwd { s: roots[m + i] }),
                    (Step64::Pass4Unit { fold }, false) => typed!(F = fold => pass64::<Q, 4>(block, one, 1, Pass4FwdUnit::<{ F::ON }> { u1: roots[3] })),
                    (Step64::Pass4Unit { .. }, true) => pass64::<Q, 4>(block, one, 1, Pass4BwdUnit { u1: roots[3] }),
                    (Step64::Pass2Unit { fold }, false) => typed!(F = fold => pass64::<Q, 2>(block, one, 1, Pass2FwdUnit::<{ F::ON }>)),
                    (Step64::Pass2Unit { .. }, true) => pass64::<Q, 2>(block, one, 1, Pass2BwdUnit),
                    (Step64::Top8 { fold }, false) => typed!(F = fold => top8_fwd::<Q, fn(usize, &mut [u64]), { F::ON }>(block, roots, one, None, t)),
                    (Step64::Top8 { .. }, true) => top8_bwd::<Q>(block, roots, one, t),
                    (Step64::Stage { .. }, _) => unreachable!(),
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn under(x: u64, kp: u64) -> u64 {
    x.min(x.wrapping_sub(kp))
}

#[inline(always)]
fn legs64<const N: usize>(x: &mut [u64]) -> [&mut [u64]; N] {
    let mut legs = x.chunks_exact_mut(x.len() / N);
    core::array::from_fn(|_| legs.next().unwrap())
}

// `f` over legs cut at the same places into stretches of at most `grain` (capped by `budget`
// leaves), each with its start.
pub(crate) fn each_stretch<const N: usize>(legs: [&mut [u64]; N], grain: usize, budget: usize, at: usize, f: &(impl Fn(usize, [&mut [u64]; N]) + Sync)) {
    let len = legs[0].len();
    if budget <= 1 || len <= grain {
        return f(at, legs);
    }
    let (b_left, b_right) = split_budget_raw(budget, 1, 1);
    let mid = if b_left == b_right {
        len / 2
    } else {
        (((len as u128 * b_left as u128) / budget as u128) as usize).clamp(1, len - 1)
    };
    let mut left: [&mut [u64]; N] = core::array::from_fn(|_| Default::default());
    let mut right: [&mut [u64]; N] = core::array::from_fn(|_| Default::default());
    for (i, leg) in legs.into_iter().enumerate() {
        (left[i], right[i]) = leg.split_at_mut(mid);
    }
    join(|| each_stretch(left, grain, b_left, at, f), || each_stretch(right, grain, b_right, at + mid, f));
}

// One butterfly across N legs, on a word or a vector of each.
pub(crate) trait Butterfly64<const N: usize>: Copy {
    fn on<V: Lanes64, Q: NTTPrime64>(self, x: [V; N]) -> [V; N];
}

#[inline(always)]
pub(crate) fn multiples<V: Lanes64, Q: NTTPrime64>() -> [V; 4] {
    [V::splat(Q::P), V::splat(2 * Q::P), V::splat(4 * Q::P), V::splat(8 * Q::P)]
}

#[inline(always)]
fn mul<V: Lanes64>(x: V, w: [u64; 2], p: V) -> V {
    shoup_on(x, splat2(w), p)
}

#[inline(always)]
unsafe fn lanes_on<V: Lanes64, Q: NTTPrime64, const N: usize>(legs: [*mut u64; N], mut at: usize, len: usize, step: impl Butterfly64<N>) -> usize {
    let end = at + (len - at) / V::N * V::N;
    while at < end {
        let mut x = [V::splat(0); N];
        for k in 0..N {
            x[k] = V::load(legs[k].add(at));
        }
        let y = step.on::<V, Q>(x);
        for k in 0..N {
            y[k].store(legs[k].add(at));
        }
        at += V::N;
    }
    at
}

#[inline(always)]
pub(crate) unsafe fn sweep_on<V: Lanes64, Q: NTTPrime64, const N: usize>(legs: [&mut [u64]; N], step: impl Butterfly64<N>) {
    let len = legs[0].len();
    debug_assert!(legs.iter().all(|leg| leg.len() == len));
    let legs = legs.map(|leg| leg.as_mut_ptr());
    let mut at = lanes_on::<V, Q, N>(legs, 0, len, step);
    if <V::Narrow as Lanes64>::N < V::N {
        at = lanes_on::<V::Narrow, Q, N>(legs, at, len, step);
    }
    if <V::Narrow as Lanes64>::N > 1 {
        lanes_on::<u64, Q, N>(legs, at, len, step);
    }
}

struct Sweep<'a, B, const N: usize> {
    legs: [&'a mut [u64]; N],
    step: B,
}

impl<Q: NTTPrime64, B: Butterfly64<N>, const N: usize> Kernel64<Q> for Sweep<'_, B, N> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        sweep_on::<V, Q, N>(self.legs, self.step)
    }
}

pub(crate) fn pass64<Q: NTTPrime64, const N: usize>(x: &mut [u64], grain: usize, budget: usize, step: impl Butterfly64<N> + Sync) {
    each_stretch(legs64::<N>(x), grain, budget, 0, &|_, legs| on_lanes64::<Q, _>(Sweep { legs, step }));
}

#[derive(Clone, Copy)]
pub(crate) struct Reduced;

impl Butterfly64<1> for Reduced {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x]: [V; 1]) -> [V; 1] {
        let [p, p2, p4, p8] = multiples::<V, Q>();
        debug_assert!(x.top() < 16 * Q::P);
        [x.under(p8).under(p4).under(p2).under(p)]
    }
}

struct Mirror<'a> {
    front: &'a mut [u64],
    back: &'a mut [u64],
    c: [u64; 2],
}

impl<Q: NTTPrime64> Kernel64<Q> for Mirror<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        debug_assert!(self.front.len() == self.back.len());
        let (len, front, back) = (self.front.len(), self.front.as_mut_ptr(), self.back.as_mut_ptr());
        let mut at = mirror_lanes::<V, Q>(front, back, 0, len, self.c);
        if <V::Narrow as Lanes64>::N < V::N {
            at = mirror_lanes::<V::Narrow, Q>(front, back, at, len, self.c);
        }
        if <V::Narrow as Lanes64>::N > 1 {
            mirror_lanes::<u64, Q>(front, back, at, len, self.c);
        }
    }
}

#[inline(always)]
unsafe fn mirror_lanes<V: Lanes64, Q: NTTPrime64>(front: *mut u64, back: *mut u64, mut at: usize, len: usize, c: [u64; 2]) -> usize {
    let (c, p) = (splat2::<V>(c), V::splat(Q::P));
    while at + V::N <= len {
        let (near, far) = (front.add(at), back.add(len - at - V::N));
        let (x, y) = (V::load(near), V::load(far));
        shoup_on(y, c, p).under(p).reverse().store(near);
        shoup_on(x, c, p).under(p).reverse().store(far);
        at += V::N;
    }
    at
}

// Length-3 transform: x0 under B, t under 2p (4p with `WIDE`), to values under B + 4p (B + 8p).
#[inline(always)]
fn dft3<V: Lanes64, Q: NTTPrime64, const WIDE: bool>(x0: V, t1: V, t2: V) -> [V; 3] {
    let [p, p2, p4, _] = multiples::<V, Q>();
    let (one, both) = if WIDE { (p4, V::splat(6 * Q::P)) } else { (p2, p4) };
    debug_assert!(x0.top() < if WIDE { 8 } else { 12 } * Q::P && t1.top().max(t2.top()) < if WIDE { 4 } else { 2 } * Q::P);
    let m = mul(t1.vadd(one).vsub(t2), Q::W135[45], p);
    [x0.vadd(t1).vadd(t2), x0.vadd(one).vsub(t2).vadd(m), x0.vadd(both).vsub(t1).vsub(m)]
}

// Length-5 transform (`K5`): x0 under B, t under 2p, to values under B + 8p. Constants come as words:
// as code constants the loop rebuilt them each turn. With `WIDE` the t are under 4p; only the sums'
// total is brought back under 8p.
#[inline(always)]
fn dft5<V: Lanes64, Q: NTTPrime64, const WIDE: bool>(x0: V, [t1, t2, t3, t4]: [V; 4], k: &[[u64; 2]; 5], [p, p2, p4, p8]: [V; 4]) -> [V; 5] {
    let (one, two) = if WIDE { (p4, p8) } else { (p2, p4) };
    debug_assert!(x0.top() < 8 * Q::P && t1.top().max(t2.top()).max(t3.top()).max(t4.top()) < if WIDE { 4 } else { 2 } * Q::P);
    let (a1, a2) = (t1.vadd(t4), t2.vadd(t3));
    let (b1, b2) = (t1.vadd(one).vsub(t4), t2.vadd(one).vsub(t3));
    let s = if WIDE { a1.vadd(a2).under(p8) } else { a1.vadd(a2) };
    let u = x0.vadd(mul(s, k[0], p));
    let e = mul(a1.vadd(two).vsub(a2), k[1], p);
    let (v1, v2) = (u.vadd(e), u.vadd(p2).vsub(e));
    let g = mul(b1.vadd(b2), k[2], p);
    let (h1, h2) = (mul(b1, k[3], p), mul(b2, k[4], p));
    let (q1, q2) = (g.vadd(h2), h1.vadd(p2).vsub(g));
    [x0.vadd(s), v1.vadd(q1), v2.vadd(q2), v2.vadd(p4).vsub(q2), v1.vadd(p4).vsub(q1)]
}

// Length-7 transform (`K7`): x0 under B (at most 4p), t under 2p, to values under B + 12p. Pair sums
// and differences each meet three constants as a circulant: its mean and three products, eight in all.
// With `WIDE` the t are under 4p: the sums' total is kept under 8p, the differences' under 16p.
// Constants are words: as code constants they were rebuilt every turn.
#[inline(always)]
fn dft7<V: Lanes64, Q: NTTPrime64, const WIDE: bool>(x0: V, [t1, t2, t3, t4, t5, t6]: [V; 6], k: &[[u64; 2]; 8], [p4, p6]: [V; 2]) -> [V; 7] {
    let [p, p2, _, p8] = multiples::<V, Q>();
    let (one, two) = if WIDE { (p4, p8) } else { (p2, p4) };
    debug_assert!(x0.top() < 4 * Q::P);
    debug_assert!(t1.top().max(t2.top()).max(t3.top()).max(t4.top()).max(t5.top()).max(t6.top()) < if WIDE { 4 } else { 2 } * Q::P);
    let (a1, a2, a3) = (t1.vadd(t6), t2.vadd(t5), t3.vadd(t4));
    let (b1, b2, b3) = (t1.vadd(one).vsub(t6), t2.vadd(one).vsub(t5), t4.vadd(one).vsub(t3));
    let (sum, dif) = if WIDE {
        (a1.vadd(a2).under(p8).vadd(a3).under(p8), b1.vadd(b2).under(p8).vadd(b3))
    } else {
        (a1.vadd(a2).vadd(a3), b1.vadd(b2).vadd(b3))
    };
    // Shared by outputs k and 7 - k, under B + 6p.
    let u = x0.vadd(mul(sum, k[0], p));
    let (m13, m23) = (mul(a1.vadd(two).vsub(a3), k[1], p), mul(a2.vadd(two).vsub(a3), k[2], p));
    let m12 = mul(a1.vadd(two).vsub(a2), k[3], p);
    let (g1, g2, g3) = (u.vadd(m13).vadd(m23), u.vadd(p4).vsub(m12).vsub(m13), u.vadd(m12).vadd(p2).vsub(m23));
    // Their difference, under 6p.
    let v = mul(dif, k[4], p);
    let (n13, n23) = (mul(b1.vadd(two).vsub(b3), k[5], p), mul(b2.vadd(two).vsub(b3), k[6], p));
    let n12 = mul(b1.vadd(two).vsub(b2), k[7], p);
    let (v1, v2, v3) = (v.vadd(n13).vadd(n23), v.vadd(p4).vsub(n12).vsub(n13), v.vadd(n12).vadd(p2).vsub(n23));
    [
        x0.vadd(sum),
        g1.vadd(v1),
        g2.vadd(v2),
        g3.vadd(p6).vsub(v3),
        g3.vadd(v3),
        g2.vadd(p6).vsub(v2),
        g1.vadd(p6).vsub(v1),
    ]
}

// Radix-3 forward: legs 1, 2 twisted, then the transform. `FOLD` brings leg 0 under 8p first; `UNIT` is
// the outermost stage (untwisted, legs under 2p).
#[derive(Clone, Copy)]
struct Stage3Fwd<const FOLD: bool, const UNIT: bool> {
    rho: [[u64; 2]; 2],
}

impl<const FOLD: bool, const UNIT: bool> Butterfly64<3> for Stage3Fwd<FOLD, UNIT> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2]: [V; 3]) -> [V; 3] {
        if UNIT {
            return dft3::<V, Q, false>(x0, x1, x2);
        }
        let [p, _, _, p8] = multiples::<V, Q>();
        let leg0 = if FOLD { x0.under(p8) } else { x0 };
        dft3::<V, Q, false>(leg0, mul(x1, self.rho[0], p), mul(x2, self.rho[1], p))
    }
}

// Its transpose: legs under 4p in; leg 0 (12p) brought under 4p. `UNIT` is the last step: legs brought
// under 2p first (taken as they come it was 9-16% slower).
#[derive(Clone, Copy)]
struct Stage3Bwd<const UNIT: bool> {
    rho: [[u64; 2]; 2],
}

impl<const UNIT: bool> Butterfly64<3> for Stage3Bwd<UNIT> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2]: [V; 3]) -> [V; 3] {
        let [p, p2, p4, p8] = multiples::<V, Q>();
        debug_assert!(x0.top().max(x1.top()).max(x2.top()) < 4 * Q::P);
        if UNIT {
            return dft3::<V, Q, false>(x0, x1.under(p2), x2.under(p2));
        }
        let [z0, z1, z2] = dft3::<V, Q, true>(x0, x1, x2);
        [z0.under(p8).under(p4), mul(z1, self.rho[0], p), mul(z2, self.rho[1], p)]
    }
}

// The same of radix 5; `k` and `m` as words (`dft5`).
#[derive(Clone, Copy)]
struct Stage5Fwd<const FOLD: bool, const UNIT: bool> {
    rho: [[u64; 2]; 4],
    k: [[u64; 2]; 5],
    m: [u64; 4],
}

impl<const FOLD: bool, const UNIT: bool> Stage5Fwd<FOLD, UNIT> {
    fn of<Q: NTTPrime64>(rho: [[u64; 2]; 4]) -> Self {
        Stage5Fwd { rho, k: Q::K5, m: multiples::<u64, Q>() }
    }
}

impl<const FOLD: bool, const UNIT: bool> Butterfly64<5> for Stage5Fwd<FOLD, UNIT> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2, x3, x4]: [V; 5]) -> [V; 5] {
        // Code constants here: as words this loop was 5% slower.
        if UNIT {
            return dft5::<V, Q, false>(x0, [x1, x2, x3, x4], &Q::K5, multiples::<V, Q>());
        }
        let m = splat4::<V>(self.m);
        let ([p, _, _, p8], rho) = (m, &self.rho);
        let leg0 = if FOLD { x0.under(p8) } else { x0 };
        let t = [mul(x1, rho[0], p), mul(x2, rho[1], p), mul(x3, rho[2], p), mul(x4, rho[3], p)];
        dft5::<V, Q, false>(leg0, t, &self.k, m)
    }
}

// Its transpose: legs under 4p in; leg 0 back under 4p, the others twisted. `UNIT` leaves every leg
// under 12p.
#[derive(Clone, Copy)]
struct Stage5Bwd<const UNIT: bool> {
    rho: [[u64; 2]; 4],
    k: [[u64; 2]; 5],
    m: [u64; 4],
}

impl<const UNIT: bool> Stage5Bwd<UNIT> {
    fn of<Q: NTTPrime64>(rho: [[u64; 2]; 4]) -> Self {
        Stage5Bwd { rho, k: Q::K5, m: multiples::<u64, Q>() }
    }
}

impl<const UNIT: bool> Butterfly64<5> for Stage5Bwd<UNIT> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2, x3, x4]: [V; 5]) -> [V; 5] {
        debug_assert!(x0.top().max(x1.top()).max(x2.top()).max(x3.top()).max(x4.top()) < 4 * Q::P);
        if UNIT {
            let m = multiples::<V, Q>();
            return dft5::<V, Q, true>(x0, [x1, x2, x3, x4], &Q::K5, m);
        }
        let (m, rho) = (splat4::<V>(self.m), &self.rho);
        let [p, _, p4, p8] = m;
        let z = dft5::<V, Q, true>(x0, [x1, x2, x3, x4], &self.k, m);
        [
            z[0].under(p8).under(p4),
            mul(z[1], rho[0], p),
            mul(z[2], rho[1], p),
            mul(z[3], rho[2], p),
            mul(z[4], rho[3], p),
        ]
    }
}

// Radix-7 forward, only ever outermost, so never twisted: with `UNIT` legs are under 2p; otherwise they
// come from 16p to 2p, and `FOLD` brings leg 0 under 4p.
#[derive(Clone, Copy)]
struct Stage7Fwd<const FOLD: bool, const UNIT: bool> {
    k: [[u64; 2]; 8],
    m: [u64; 2],
}

impl<const FOLD: bool, const UNIT: bool> Stage7Fwd<FOLD, UNIT> {
    fn of<Q: NTTPrime64>() -> Self {
        Stage7Fwd { k: Q::K7, m: [4 * Q::P, 6 * Q::P] }
    }
}

impl<const FOLD: bool, const UNIT: bool> Butterfly64<7> for Stage7Fwd<FOLD, UNIT> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2, x3, x4, x5, x6]: [V; 7]) -> [V; 7] {
        let m = splat2::<V>(self.m);
        if UNIT {
            return dft7::<V, Q, false>(x0, [x1, x2, x3, x4, x5, x6], &self.k, m);
        }
        let [_, _, p4, p8] = multiples::<V, Q>();
        let leg0 = if FOLD { x0.under(p8).under(p4) } else { x0 };
        let t = [x1.settled::<Q>(), x2.settled::<Q>(), x3.settled::<Q>(), x4.settled::<Q>(), x5.settled::<Q>(), x6.settled::<Q>()];
        dft7::<V, Q, false>(leg0, t, &self.k, m)
    }
}

// Its transpose, the last step: under 4p in, 16p out.
#[derive(Clone, Copy)]
struct Stage7Bwd {
    k: [[u64; 2]; 8],
}

impl Stage7Bwd {
    fn of<Q: NTTPrime64>() -> Self {
        Stage7Bwd { k: Q::K7 }
    }
}

impl Butterfly64<7> for Stage7Bwd {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [x0, x1, x2, x3, x4, x5, x6]: [V; 7]) -> [V; 7] {
        let [_, _, p4, _] = multiples::<V, Q>();
        dft7::<V, Q, true>(x0, [x1, x2, x3, x4, x5, x6], &self.k, [p4, V::splat(6 * Q::P)])
    }
}

// One block's outer stage: mod z^m - w_blocks^freq, legs twisted by powers of w_(blocks radix)^freq.
fn stage64<Q: NTTPrime64, D: NTTDir>(x: &mut [u64], radix: usize, blocks: usize, freq: usize, (fold, unit): (bool, bool), grain: usize, budget: usize) {
    let rho = |i: usize| unit_root64::<Q>(freq * i, blocks * radix);
    debug_assert!(radix != 7 || (blocks == 1 && (unit || !D::INV)));
    typed!(F = fold, U = unit => match (radix, D::INV) {
        (3, false) => pass64::<Q, 3>(x, grain, budget, Stage3Fwd::<{ F::ON }, { U::ON }> { rho: [rho(1), rho(2)] }),
        (3, true) => pass64::<Q, 3>(x, grain, budget, Stage3Bwd::<{ U::ON }> { rho: [rho(1), rho(2)] }),
        (7, false) => pass64::<Q, 7>(x, grain, budget, Stage7Fwd::<{ F::ON }, { U::ON }>::of::<Q>()),
        (7, true) => pass64::<Q, 7>(x, grain, budget, Stage7Bwd::of::<Q>()),
        (_, false) => pass64::<Q, 5>(x, grain, budget, Stage5Fwd::<{ F::ON }, { U::ON }>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
        (_, true) => pass64::<Q, 5>(x, grain, budget, Stage5Bwd::<{ U::ON }>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
    })
}

fn first_stage64<Q: NTTPrime64, F: Fill64>(x: &mut [u64], radix: usize, (fold, unit): (bool, bool), grain: usize, fill: &F, t: &Tuning) {
    let one = unit_root64::<Q>(0, radix);
    typed!(G = fold, U = unit => match radix {
        3 => filled_pass64::<Q, F, 3>(x, grain, Stage3Fwd::<{ G::ON }, { U::ON }> { rho: [one; 2] }, fill, t),
        7 => filled_pass64::<Q, F, 7>(x, grain, Stage7Fwd::<{ G::ON }, { U::ON }>::of::<Q>(), fill, t),
        _ => filled_pass64::<Q, F, 5>(x, grain, Stage5Fwd::<{ G::ON }, { U::ON }>::of::<Q>([one; 4]), fill, t),
    })
}

fn filled_pass64<Q: NTTPrime64, F: Fill64, const N: usize>(x: &mut [u64], grain: usize, step: impl Butterfly64<N> + Sync, fill: &F, t: &Tuning) {
    let leg = x.len() / N;
    tiles64(legs64::<N>(x), grain, t.pool_budget, t.tile64, &|at, mut tile| {
        tile.iter_mut().enumerate().for_each(|(k, part)| fill(k * leg + at, part));
        sweep64::<Q, N>(tile, step)
    });
}

#[inline(always)]
fn roots4(roots: &[[u64; 2]], m: usize, i: usize) -> [[u64; 2]; 3] {
    [roots[m + i], roots[2 * (m + i)], roots[2 * (m + i) + 1]]
}

trait Pass4: Copy {
    fn of(roots: [[u64; 2]; 3]) -> Self;
    fn roots(self) -> [[u64; 2]; 3];
    fn each<V: Lanes64, Q: NTTPrime64>(x: [V; 4], roots: [[V; 2]; 3]) -> [V; 4];
}

impl<B: Pass4> Butterfly64<4> for B {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, x: [V; 4]) -> [V; 4] {
        let [s, u0, u1] = self.roots();
        Self::each::<V, Q>(x, [splat2(s), splat2(u0), splat2(u1)])
    }
}

// Blocks of four points from block `b`, V::N at a time: a vector a leg, a lane a block.
#[inline(always)]
unsafe fn quads_on<V: Lanes64, Q: NTTPrime64, B: Pass4>(x: *mut u64, s: *const u64, u: *const u64, mut b: usize, blocks: usize) -> usize {
    let end = b + (blocks - b) / V::N * V::N;
    while b < end {
        let ([s0, s1], [u0, u1, u2, u3]) = (V::load2(s.add(2 * b)), V::load4(u.add(4 * b)));
        let y = B::each::<V, Q>(V::load4(x.add(4 * b)), [[s0, s1], [u0, u1], [u2, u3]]);
        V::store4(y, x.add(4 * b));
        b += V::N;
    }
    b
}

#[inline(always)]
unsafe fn leaf_pass<V: Lanes64, Q: NTTPrime64, B: Pass4>(x: &mut [u64], block: usize, roots: &[[u64; 2]], m: usize, i: usize) {
    let (blocks, at) = (x.len() / block, (m + i) * (x.len() / block));
    let (s, u) = (&roots[at..at + blocks], &roots[2 * at..2 * (at + blocks)]);
    if block == 4 {
        let (x, s, u) = (x.as_mut_ptr(), s.as_ptr() as *const u64, u.as_ptr() as *const u64);
        let mut b = quads_on::<V, Q, B>(x, s, u, 0, blocks);
        if <V::Narrow as Lanes64>::N < V::N {
            b = quads_on::<V::Narrow, Q, B>(x, s, u, b, blocks);
        }
        if <V::Narrow as Lanes64>::N > 1 {
            quads_on::<u64, Q, B>(x, s, u, b, blocks);
        }
        return;
    }
    for ((x, &s), &[u0, u1]) in x.chunks_exact_mut(block).zip(s).zip(u.as_chunks::<2>().0) {
        sweep_on::<V, Q, 4>(legs64(x), B::of([s, u0, u1]));
    }
}

// (x, y) -> (x + s y, x - s y), x under 14p (folded under 8p first with `FOLD`).
#[derive(Clone, Copy)]
struct Pass2Fwd<const FOLD: bool> {
    s: [u64; 2],
}

impl<const FOLD: bool> Butterfly64<2> for Pass2Fwd<FOLD> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [a, b]: [V; 2]) -> [V; 2] {
        let [p, p2, _, p8] = multiples::<V, Q>();
        let u = if FOLD { a.under(p8) } else { a };
        debug_assert!(u.top() < 14 * Q::P);
        let t = mul(b, self.s, p);
        [u.vadd(t), u.vadd(p2).vsub(t)]
    }
}

// Two layers over quarters: the first two under 12p (8p with `FOLD`); leaves them under that and 4p.
#[derive(Clone, Copy)]
struct Pass4Fwd<const FOLD: bool> {
    roots: [[u64; 2]; 3],
}

impl<const FOLD: bool> Pass4 for Pass4Fwd<FOLD> {
    #[inline(always)]
    fn of(roots: [[u64; 2]; 3]) -> Self {
        Self { roots }
    }
    #[inline(always)]
    fn roots(self) -> [[u64; 2]; 3] {
        self.roots
    }
    #[inline(always)]
    fn each<V: Lanes64, Q: NTTPrime64>([a, b, c, d]: [V; 4], [s, u0, u1]: [[V; 2]; 3]) -> [V; 4] {
        let [p, p2, _, p8] = multiples::<V, Q>();
        let (xa, xb) = if FOLD { (a.under(p8), b.under(p8)) } else { (a, b) };
        debug_assert!(xa.top() < 12 * Q::P && xb.top() < 12 * Q::P);
        let (tc, td) = (shoup_on(c, s, p), shoup_on(d, s, p));
        let (a1, c1) = (xa.vadd(tc), xa.vadd(p2).vsub(tc));
        let (b1, d1) = (xb.vadd(td), xb.vadd(p2).vsub(td));
        let (tb, td) = (shoup_on(b1, u0, p), shoup_on(d1, u1, p));
        [a1.vadd(tb), a1.vadd(p2).vsub(tb), c1.vadd(td), c1.vadd(p2).vsub(td)]
    }
}

// A whole transform's top pass: under 4p in (16p with `FOLD`), 16p out.
#[derive(Clone, Copy)]
struct Pass4FwdUnit<const FOLD: bool> {
    u1: [u64; 2],
}

impl<const FOLD: bool> Butterfly64<4> for Pass4FwdUnit<FOLD> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, mut x: [V; 4]) -> [V; 4] {
        let [p, p2, p4, p8] = multiples::<V, Q>();
        for x in &mut x {
            if FOLD {
                *x = x.under(p8).under(p4);
            }
            debug_assert!(x.top() < 4 * Q::P);
        }
        let [xa, xb, xc, xd] = x;
        let (a1, c1) = (xa.vadd(xc), xa.vadd(p4).vsub(xc));
        let (b1, d1) = (xb.vadd(xd), xb.vadd(p4).vsub(xd));
        let t = mul(d1, self.u1, p);
        [a1.vadd(b1), a1.vadd(p8).vsub(b1), c1.vadd(t), c1.vadd(p2).vsub(t)]
    }
}

// A whole transform's lone top layer: under 8p in (16p with `FOLD`), 16p out.
#[derive(Clone, Copy)]
struct Pass2FwdUnit<const FOLD: bool>;

impl<const FOLD: bool> Butterfly64<2> for Pass2FwdUnit<FOLD> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [a, b]: [V; 2]) -> [V; 2] {
        let [_, _, _, p8] = multiples::<V, Q>();
        let (u, v) = if FOLD { (a.under(p8), b.under(p8)) } else { (a, b) };
        debug_assert!(u.top() < 8 * Q::P && v.top() < 8 * Q::P);
        [u.vadd(v), u.vadd(p8).vsub(v)]
    }
}

// The same in `top8_fwd`: under 4p in (16p with `FOLD`); sums under 4p, differences under 8p.
#[derive(Clone, Copy)]
struct Top2Fwd<const FOLD: bool>;

impl<const FOLD: bool> Butterfly64<2> for Top2Fwd<FOLD> {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [a, b]: [V; 2]) -> [V; 2] {
        let [_, _, p4, p8] = multiples::<V, Q>();
        let (u, v) = if FOLD { (a.under(p8).under(p4), b.under(p8).under(p4)) } else { (a, b) };
        debug_assert!(u.top() < 4 * Q::P && v.top() < 4 * Q::P);
        [u.vadd(v).under(p4), u.vadd(p4).vsub(v)]
    }
}

// `f` over a block's legs a tile at a time, so each leg's run stays cached through `f`'s passes; `f` is
// told the tile's place.
fn tiles64<const N: usize>(legs: [&mut [u64]; N], grain: usize, budget: usize, tile: usize, f: &(impl Fn(usize, [&mut [u64]; N]) + Sync)) {
    each_stretch(legs, grain, budget, 0, &|mut at, mut legs: [&mut [u64]; N]| {
        while !legs[0].is_empty() {
            let points = tile.min(legs[0].len());
            let tile = legs.each_mut().map(|leg| {
                let (tile, rest) = core::mem::take(leg).split_at_mut(points);
                *leg = rest;
                tile
            });
            f(at, tile);
            at += points;
        }
    });
}

#[inline(always)]
fn sweep64<Q: NTTPrime64, const N: usize>(legs: [&mut [u64]; N], step: impl Butterfly64<N>) {
    on_lanes64::<Q, _>(Sweep { legs, step })
}

// A block's top layers in one trip, a tile of each of its N = 4^levels legs at a time: the passes a
// trip each would make, in order, so the words are the same. `whole`: the top pass is on roots of one.
#[allow(clippy::too_many_arguments)]
fn multi64<Q: NTTPrime64, const N: usize>(x: &mut [u64], grain: usize, roots: &[[u64; 2]], (m, i): (usize, usize), whole: bool, folds: [bool; 3], inv: bool, t: &Tuning) {
    let levels = N.trailing_zeros() / 2;
    // Half `tile64` points a leg whatever the count: shorter runs were slower.
    let tile = (t.tile64 / 2).max(1);
    let grain = if grain == usize::MAX { grain } else { (grain * 16 / N).max(tile) };
    tiles64(legs64::<N>(x), grain, t.pool_budget, tile, &|_, mut legs: [&mut [u64]; N]| {
        for step in 0..levels {
            let s = if inv { levels - 1 - step } else { step };
            let (span, quarter) = (N >> (2 * s), N >> (2 * s + 2));
            for q in 0..1usize << (2 * s) {
                let (mm, ii) = (m << (2 * s), (i << (2 * s)) + q);
                for r in 0..quarter {
                    let at = q * span + r;
                    let [a, b, c, d] = legs.get_disjoint_mut([at, at + quarter, at + 2 * quarter, at + 3 * quarter]).unwrap();
                    let four = [&mut **a, &mut **b, &mut **c, &mut **d];
                    match (inv, whole && s == 0) {
                        (false, true) => typed!(F = folds[s as usize] => sweep64::<Q, 4>(four, Pass4FwdUnit::<{ F::ON }> { u1: roots[3] })),
                        (false, false) => typed!(F = folds[s as usize] => sweep64::<Q, 4>(four, Pass4Fwd::<{ F::ON }> { roots: roots4(roots, mm, ii) })),
                        (true, true) => sweep64::<Q, 4>(four, Pass4BwdUnit { u1: roots[3] }),
                        (true, false) => sweep64::<Q, 4>(four, Pass4Bwd { roots: roots4(roots, mm, ii) }),
                    }
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn multi64_of<Q: NTTPrime64>(x: &mut [u64], grain: usize, roots: &[[u64; 2]], at: (usize, usize), whole: bool, (folds, levels): ([bool; 3], u32), inv: bool, t: &Tuning) {
    match levels {
        2 => multi64::<Q, 16>(x, grain, roots, at, whole, folds, inv, t),
        _ => multi64::<Q, 64>(x, grain, roots, at, whole, folds, inv, t),
    }
}

#[inline(always)]
fn doubles64(len: usize, t: &Tuning) -> bool {
    reaches(t.trip, len) && core_splits(len, t)
}

#[inline(always)]
fn trip_layers64(len: usize, t: &Tuning) -> u32 {
    t.trip_layers.min(len.trailing_zeros() & !1).max(4)
}

// Each level's fold forward from `bound` p's, and the bound after.
fn trip_folds64(layers: u32, mut bound: u64) -> ([bool; 3], u64) {
    let mut folds = [false; 3];
    for fold in folds.iter_mut().take(layers as usize / 2) {
        *fold = grows(&mut bound, 4);
    }
    (folds, bound)
}

// A whole transform's top three layers in one trip, tiles of eighths; leaves all under 16p.
fn top8_fwd<Q: NTTPrime64, F: Fill64, const FOLD: bool>(x: &mut [u64], roots: &[[u64; 2]], grain: usize, fill: Option<&F>, t: &Tuning) {
    let (first, second) = (Pass4FwdUnit::<false> { u1: roots[3] }, Pass4Fwd::<false> { roots: roots4(roots, 2, 1) });
    let leg = x.len() / 8;
    tiles64(legs64::<8>(x), grain, t.pool_budget, t.tile64, &|at, mut tile| {
        if let Some(fill) = fill {
            tile.iter_mut().enumerate().for_each(|(k, part)| fill(k * leg + at, part));
        }
        let [x0, x1, x2, x3, x4, x5, x6, x7] = tile;
        sweep64::<Q, 2>([&mut *x0, &mut *x4], Top2Fwd::<FOLD>);
        sweep64::<Q, 2>([&mut *x1, &mut *x5], Top2Fwd::<FOLD>);
        sweep64::<Q, 2>([&mut *x2, &mut *x6], Top2Fwd::<FOLD>);
        sweep64::<Q, 2>([&mut *x3, &mut *x7], Top2Fwd::<FOLD>);
        sweep64::<Q, 4>([x0, x1, x2, x3], first);
        sweep64::<Q, 4>([x4, x5, x6, x7], second);
    });
}

struct LeafFwd<'a> {
    x: &'a mut [u64],
    roots: &'a [[u64; 2]],
    m: usize,
    i: usize,
    bound: u64,
}

impl<Q: NTTPrime64> Kernel64<Q> for LeafFwd<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let Self { x, roots, m, i, mut bound } = self;
        let mut block = x.len();
        while block > 1 {
            if grows(&mut bound, 4) {
                leaf_pass::<V, Q, Pass4Fwd<true>>(x, block, roots, m, i);
            } else {
                leaf_pass::<V, Q, Pass4Fwd<false>>(x, block, roots, m, i);
            }
            block /= 4;
        }
    }
}

// A core forward from `bound` p's. An odd layer out is the widest, alone or with the two under it (from
// `top8_min`).
fn core64_fwd<Q: NTTPrime64, F: Fill64>(x: &mut [u64], roots: &[[u64; 2]], leaves: Option<&LeafRoots64>, mut bound: u64, t: &Tuning, whole: bool, fill: Option<&F>) {
    let n = x.len();
    debug_assert!(n.is_power_of_two() && (fill.is_none() || whole && n >= 4));
    let (par, odd) = (core_splits(n, t), n.trailing_zeros() % 2 == 1);
    let budget = if par { t.pool_budget } else { 1 };
    let blocks = |x: &mut [u64], kids: usize, bound: u64| each_block(x, n / kids, budget, 0, &|at, part, b| block64_fwd::<Q>(part, roots, leaves, kids, at, bound, &t.with_budget(b)));
    if whole && n >= 4 {
        debug_assert!(roots[1][0] == 1 && roots[2][0] == 1);
        if odd && reaches(t.top8_min, n) {
            let grain = t.cut_core.grain(n / 8, par);
            if bound > 4 {
                top8_fwd::<Q, F, true>(x, roots, grain, fill, t);
            } else {
                top8_fwd::<Q, F, false>(x, roots, grain, fill, t);
            }
            return blocks(x, 8, 16);
        }
        if odd {
            let grain = t.cut_core.grain(n / 2, par);
            typed!(F = bound > 8 => pass64::<Q, 2>(x, grain, budget, Pass2FwdUnit::<{ F::ON }>));
            return blocks(x, 2, 16);
        }
        let (grain, u1) = (t.cut_core.grain(n / 4, par), roots[3]);
        if let Some(fill) = fill {
            debug_assert!(bound <= 4);
            filled_pass64::<Q, F, 4>(x, grain, Pass4FwdUnit::<false> { u1 }, fill, t);
        } else if doubles64(n, t) {
            let layers = trip_layers64(n, t);
            let (under, after) = trip_folds64(layers - 2, 16);
            multi64_of::<Q>(x, t.cut_core.grain(n / 16, par), roots, (1, 0), true, ([bound > 4, under[0], under[1]], layers / 2), false, t);
            return blocks(x, 1 << layers, after);
        } else {
            typed!(F = bound > 4 => pass64::<Q, 4>(x, grain, budget, Pass4FwdUnit::<{ F::ON }> { u1 }));
        }
        return blocks(x, 4, 16);
    }
    if !odd {
        return block64_fwd::<Q>(x, roots, leaves, 1, 0, bound, t);
    }
    let (grain, s) = (t.cut_core.grain(n / 2, par), roots[1]);
    typed!(F = grows(&mut bound, 2) => pass64::<Q, 2>(x, grain, budget, Pass2Fwd::<{ F::ON }> { s }));
    blocks(x, 2, bound)
}

// Block i of the layer with m blocks forward: two layers a pass (or `trip_layers` a trip), depth first
// to a leaf.
fn block64_fwd<Q: NTTPrime64>(x: &mut [u64], roots: &[[u64; 2]], leaves: Option<&LeafRoots64>, m: usize, i: usize, mut bound: u64, t: &Tuning) {
    let len = x.len();
    if len <= t.leaf64 {
        return leaf_roots64::<Q, _>(roots, leaves, m, i, len, |roots, m, i| on_lanes64::<Q, _>(LeafFwd { x, roots, m, i, bound }));
    }
    let par = core_splits(len, t);
    let budget = if par { t.pool_budget } else { 1 };
    let kids = if doubles64(len, t) {
        let layers = trip_layers64(len, t);
        let folds;
        (folds, bound) = trip_folds64(layers, bound);
        multi64_of::<Q>(x, t.cut_core.grain(len / 16, par), roots, (m, i), false, (folds, layers / 2), false, t);
        1 << layers
    } else {
        let (grain, roots4) = (t.cut_core.grain(len / 4, par), roots4(roots, m, i));
        typed!(F = grows(&mut bound, 4) => pass64::<Q, 4>(x, grain, budget, Pass4Fwd::<{ F::ON }> { roots: roots4 }));
        4
    };
    each_block(x, len / kids, budget, kids * i, &|at, part, b| block64_fwd::<Q>(part, roots, leaves, kids * m, at, bound, &t.with_budget(b)));
}

// A leaf's roots: its core's table, or where that stops above it (`leaf_roots64`) its own, made in this
// thread's buffer (in a build with `std`: the prime is that buffer's alone).
#[cfg_attr(not(feature = "std"), allow(clippy::extra_unused_type_parameters))]
fn leaf_roots64<Q: NTTPrime64, R>(roots: &[[u64; 2]], leaves: Option<&LeafRoots64>, m: usize, i: usize, len: usize, f: impl FnOnce(&[[u64; 2]], usize, usize) -> R) -> R {
    // Without `std` there are only whole tables (a lent plan's): no leaf has roots of its own.
    #[cfg(not(feature = "std"))]
    let _ = len;
    match leaves {
        #[cfg(feature = "std")]
        Some(leaves) if roots.len() < m * len => LEAF_ROOTS.with(|cell| {
            let mut own = cell.borrow_mut();
            own.resize(len.max(2), [0, 0]);
            leaves.leaf::<Q>(m, i, &mut own[..len]);
            f(&own[..len.max(2)], 1, 0)
        }),
        _ => f(roots, m, i),
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static LEAF_ROOTS: core::cell::RefCell<std::vec::Vec<[u64; 2]>> = const { core::cell::RefCell::new(std::vec::Vec::new()) };
}

// The transposes, under 4p in and out. (u, v) -> (u + v, s (u - v)).
#[derive(Clone, Copy)]
struct Pass2Bwd {
    s: [u64; 2],
}

impl Butterfly64<2> for Pass2Bwd {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [u, v]: [V; 2]) -> [V; 2] {
        let [p, _, p4, _] = multiples::<V, Q>();
        debug_assert!(u.top() < 4 * Q::P && v.top() < 4 * Q::P);
        [u.vadd(v).under(p4), mul(u.vadd(p4).vsub(v), self.s, p)]
    }
}

// The sum of sums reaches 16p and is brought back under 4p.
#[derive(Clone, Copy)]
struct Pass4Bwd {
    roots: [[u64; 2]; 3],
}

impl Pass4 for Pass4Bwd {
    #[inline(always)]
    fn of(roots: [[u64; 2]; 3]) -> Self {
        Self { roots }
    }
    #[inline(always)]
    fn roots(self) -> [[u64; 2]; 3] {
        self.roots
    }
    #[inline(always)]
    fn each<V: Lanes64, Q: NTTPrime64>([a, b, c, d]: [V; 4], [s, u0, u1]: [[V; 2]; 3]) -> [V; 4] {
        let [p, p2, p4, p8] = multiples::<V, Q>();
        debug_assert!(a.top().max(b.top()).max(c.top()).max(d.top()) < 4 * Q::P);
        let (a1, b1) = (a.vadd(b), shoup_on(a.vadd(p4).vsub(b), u0, p));
        let (c1, d1) = (c.vadd(d), shoup_on(c.vadd(p4).vsub(d), u1, p));
        [
            a1.vadd(c1).under(p8).under(p4),
            b1.vadd(d1),
            shoup_on(a1.vadd(p8).vsub(c1), s, p),
            shoup_on(b1.vadd(p2).vsub(d1), s, p),
        ]
    }
}

// Under 4p in, 16p out.
#[derive(Clone, Copy)]
struct Pass4BwdUnit {
    u1: [u64; 2],
}

impl Butterfly64<4> for Pass4BwdUnit {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [a, b, c, d]: [V; 4]) -> [V; 4] {
        let [p, p2, p4, p8] = multiples::<V, Q>();
        debug_assert!(a.top().max(b.top()).max(c.top()).max(d.top()) < 4 * Q::P);
        let (a1, b1) = (a.vadd(b), a.vadd(p4).vsub(b));
        let (c1, d1) = (c.vadd(d), mul(c.vadd(p4).vsub(d), self.u1, p));
        [a1.vadd(c1), b1.vadd(d1), a1.vadd(p8).vsub(c1), b1.vadd(p2).vsub(d1)]
    }
}

// Under 4p in, 8p out.
#[derive(Clone, Copy)]
struct Pass2BwdUnit;

impl Butterfly64<2> for Pass2BwdUnit {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [u, v]: [V; 2]) -> [V; 2] {
        let [_, _, p4, _] = multiples::<V, Q>();
        debug_assert!(u.top() < 4 * Q::P && v.top() < 4 * Q::P);
        [u.vadd(v), u.vadd(p4).vsub(v)]
    }
}

// The first half from 16p to 8p, the second from 4p; both leave under 12p.
#[derive(Clone, Copy)]
struct Top2Bwd;

impl Butterfly64<2> for Top2Bwd {
    #[inline(always)]
    fn on<V: Lanes64, Q: NTTPrime64>(self, [u, v]: [V; 2]) -> [V; 2] {
        let [_, _, p4, p8] = multiples::<V, Q>();
        debug_assert!(u.top() < 16 * Q::P && v.top() < 4 * Q::P);
        let u = u.under(p8);
        [u.vadd(v), u.vadd(p4).vsub(v)]
    }
}

fn top8_bwd<Q: NTTPrime64>(x: &mut [u64], roots: &[[u64; 2]], grain: usize, t: &Tuning) {
    let (first, second) = (Pass4BwdUnit { u1: roots[3] }, Pass4Bwd { roots: roots4(roots, 2, 1) });
    tiles64(legs64::<8>(x), grain, t.pool_budget, t.tile64, &|_, [x0, x1, x2, x3, x4, x5, x6, x7]| {
        sweep64::<Q, 4>([&mut *x0, &mut *x1, &mut *x2, &mut *x3], first);
        sweep64::<Q, 4>([&mut *x4, &mut *x5, &mut *x6, &mut *x7], second);
        sweep64::<Q, 2>([x0, x4], Top2Bwd);
        sweep64::<Q, 2>([x1, x5], Top2Bwd);
        sweep64::<Q, 2>([x2, x6], Top2Bwd);
        sweep64::<Q, 2>([x3, x7], Top2Bwd);
    });
}

struct LeafBwd<'a> {
    x: &'a mut [u64],
    roots: &'a [[u64; 2]],
    m: usize,
    i: usize,
}

impl<Q: NTTPrime64> Kernel64<Q> for LeafBwd<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let Self { x, roots, m, i } = self;
        let mut block = 4;
        while block <= x.len() {
            leaf_pass::<V, Q, Pass4Bwd>(x, block, roots, m, i);
            block *= 4;
        }
    }
}

fn core64_bwd<Q: NTTPrime64>(x: &mut [u64], roots: &[[u64; 2]], leaves: Option<&LeafRoots64>, t: &Tuning, whole: bool) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let (par, odd) = (core_splits(n, t), n.trailing_zeros() % 2 == 1);
    let budget = if par { t.pool_budget } else { 1 };
    let blocks = |x: &mut [u64], kids: usize| each_block(x, n / kids, budget, 0, &|at, part, b| block64_bwd::<Q>(part, roots, leaves, kids, at, &t.with_budget(b)));
    if whole && n >= 4 {
        if odd && reaches(t.top8_min, n) {
            blocks(x, 8);
            return top8_bwd::<Q>(x, roots, t.cut_core.grain(n / 8, par), t);
        }
        if odd {
            blocks(x, 2);
            return pass64::<Q, 2>(x, t.cut_core.grain(n / 2, par), budget, Pass2BwdUnit);
        }
        if doubles64(n, t) {
            let layers = trip_layers64(n, t);
            blocks(x, 1 << layers);
            return multi64_of::<Q>(x, t.cut_core.grain(n / 16, par), roots, (1, 0), true, ([false; 3], layers / 2), true, t);
        }
        blocks(x, 4);
        return pass64::<Q, 4>(x, t.cut_core.grain(n / 4, par), budget, Pass4BwdUnit { u1: roots[3] });
    }
    if !odd {
        return block64_bwd::<Q>(x, roots, leaves, 1, 0, t);
    }
    blocks(x, 2);
    pass64::<Q, 2>(x, t.cut_core.grain(n / 2, par), budget, Pass2Bwd { s: roots[1] });
}

fn block64_bwd<Q: NTTPrime64>(x: &mut [u64], roots: &[[u64; 2]], leaves: Option<&LeafRoots64>, m: usize, i: usize, t: &Tuning) {
    let len = x.len();
    if len <= t.leaf64 {
        return leaf_roots64::<Q, _>(roots, leaves, m, i, len, |roots, m, i| on_lanes64::<Q, _>(LeafBwd { x, roots, m, i }));
    }
    let par = core_splits(len, t);
    let budget = if par { t.pool_budget } else { 1 };
    let layers = if doubles64(len, t) { trip_layers64(len, t) } else { 2 };
    let kids = 1 << layers;
    each_block(x, len / kids, budget, kids * i, &|at, part, b| block64_bwd::<Q>(part, roots, leaves, kids * m, at, &t.with_budget(b)));
    if layers > 2 {
        multi64_of::<Q>(x, t.cut_core.grain(len / 16, par), roots, (m, i), false, ([false; 3], layers / 2), true, t)
    } else {
        pass64::<Q, 4>(x, t.cut_core.grain(len / 4, par), budget, Pass4Bwd { roots: roots4(roots, m, i) })
    }
}

/// `transform64` a layer at a time on residues, one thread: what the lazy kernels are tested
/// against.
#[doc(hidden)]
pub fn ntt64_reduced<Q: NTTPrime64, D: NTTDir>(buf: &mut [u64], tw: &impl NTTTwidles64<Q>) {
    let n = buf.len();
    if n >= 2 {
        validate_ntt64::<Q>(n, tw, None);
        reduced64::<Q, D>(buf, tw, (1, 0));
    }
}

fn reduced64<Q: NTTPrime64, D: NTTDir>(x: &mut [u64], tw: &impl NTTTwidles64<Q>, (blocks, at): (usize, usize)) {
    let len = x.len();
    let radix = ntt_radix(len);
    if radix == 2 {
        return core64_reduced::<Q, D>(x, tw.core(at));
    }
    let freq = frequency(blocks, at);
    if !D::INV {
        stage64_reduced::<Q, D>(x, radix, blocks, freq);
    }
    for (i, block) in x.chunks_exact_mut(len / radix).enumerate() {
        reduced64::<Q, D>(block, tw, (blocks * radix, at * radix + i));
    }
    if D::INV {
        stage64_reduced::<Q, D>(x, radix, blocks, freq);
    }
}

#[inline(always)]
fn add64(a: u64, b: u64, p: u64) -> u64 {
    under(a + b, p)
}

#[inline(always)]
fn sub64(a: u64, b: u64, p: u64) -> u64 {
    let d = a.wrapping_sub(b);
    d.min(d.wrapping_add(p))
}

// One block's stage on residues: forward twists leg i by rho^i, then transforms; backward the
// transpose.
fn stage64_reduced<Q: NTTPrime64, D: NTTDir>(x: &mut [u64], radix: usize, blocks: usize, freq: usize) {
    let leg = x.len() / radix;
    let mul = |a: u64, w: [u64; 2]| under(mul_shoup64(a, w, Q::P), Q::P);
    let twist = |i: usize| unit_root64::<Q>(freq * i, blocks * radix);
    for j in 0..leg {
        let mut t = [0u64; 7];
        for (i, t) in t.iter_mut().enumerate().take(radix) {
            let v = x[i * leg + j];
            *t = if D::INV { v } else { mul(v, twist(i)) };
        }
        for k in 0..radix {
            let sum = (0..radix).fold(0, |sum, i| add64(sum, mul(t[i], unit_root64::<Q>(i * k, radix)), Q::P));
            x[k * leg + j] = if D::INV { mul(sum, twist(k)) } else { sum };
        }
    }
}

fn core64_reduced<Q: NTTPrime64, D: NTTDir>(x: &mut [u64], roots: &[[u64; 2]]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two() && roots.len() >= n);
    let layers = n.trailing_zeros();
    for step in 0..layers {
        let d = if D::INV { layers - 1 - step } else { step };
        let (m, h) = (1usize << d, n >> (d + 1));
        for (block, &s) in x.chunks_exact_mut(2 * h).zip(&roots[m..2 * m]) {
            let (lo, hi) = block.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi) {
                if D::INV {
                    let (u, v) = (*a, *b);
                    *a = add64(u, v, Q::P);
                    *b = under(mul_shoup64(sub64(u, v, Q::P), s, Q::P), Q::P);
                } else {
                    let t = under(mul_shoup64(*b, s, Q::P), Q::P);
                    let u = *a;
                    *a = add64(u, t, Q::P);
                    *b = sub64(u, t, Q::P);
                }
            }
        }
    }
}

// Probes for `profile_passes64`.
#[cfg(test)]
pub(crate) fn probe_pass64<Q: NTTPrime64>(kind: &str, x: &mut [u64], roots: &[[u64; 2]], grain: usize, t: &Tuning) {
    let (s, four, rho) = (roots[3], roots4(roots, 2, 1), |i: usize| unit_root64::<Q>(i, 9));
    let b = if grain < usize::MAX { usize::MAX } else { 1 };
    let tp = t.with_budget(b);
    match kind {
        "top8_fwd" => top8_fwd::<Q, fn(usize, &mut [u64]), false>(x, roots, grain, None, &tp),
        "pass4_fwd_unit" => pass64::<Q, 4>(x, grain, b, Pass4FwdUnit::<false> { u1: s }),
        "pass2_fwd" => pass64::<Q, 2>(x, grain, b, Pass2Fwd::<false> { s }),
        "pass4_fwd" => pass64::<Q, 4>(x, grain, b, Pass4Fwd::<false> { roots: four }),
        "pass4_fwd_fold" => pass64::<Q, 4>(x, grain, b, Pass4Fwd::<true> { roots: four }),
        "top8_bwd" => top8_bwd::<Q>(x, roots, grain, &tp),
        "pass4_bwd_unit" => pass64::<Q, 4>(x, grain, b, Pass4BwdUnit { u1: s }),
        "pass2_bwd" => pass64::<Q, 2>(x, grain, b, Pass2Bwd { s }),
        "pass4_bwd" => pass64::<Q, 4>(x, grain, b, Pass4Bwd { roots: four }),
        "stage3_fwd_unit" => pass64::<Q, 3>(x, grain, b, Stage3Fwd::<false, true> { rho: [rho(1), rho(2)] }),
        "stage3_fwd" => pass64::<Q, 3>(x, grain, b, Stage3Fwd::<false, false> { rho: [rho(1), rho(2)] }),
        "stage3_bwd" => pass64::<Q, 3>(x, grain, b, Stage3Bwd::<false> { rho: [rho(1), rho(2)] }),
        "stage5_fwd_unit" => pass64::<Q, 5>(x, grain, b, Stage5Fwd::<false, true>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
        "stage5_fwd" => pass64::<Q, 5>(x, grain, b, Stage5Fwd::<false, false>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
        "stage5_bwd" => pass64::<Q, 5>(x, grain, b, Stage5Bwd::<false>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
        "stage5_bwd_unit" => pass64::<Q, 5>(x, grain, b, Stage5Bwd::<true>::of::<Q>([rho(1), rho(2), rho(3), rho(4)])),
        "stage3_bwd_unit" => pass64::<Q, 3>(x, grain, b, Stage3Bwd::<true> { rho: [rho(1), rho(2)] }),
        "stage7_fwd_unit" => pass64::<Q, 7>(x, grain, b, Stage7Fwd::<false, true>::of::<Q>()),
        "stage7_fwd" => pass64::<Q, 7>(x, grain, b, Stage7Fwd::<true, false>::of::<Q>()),
        "stage7_bwd" => pass64::<Q, 7>(x, grain, b, Stage7Bwd::of::<Q>()),
        "stage9_fwd_unit" | "stage9_fwd" | "stage9_bwd_unit" | "stage9_bwd" => {
            let (unit, inv) = (kind.ends_with("unit"), kind.contains("bwd"));
            let roots = if unit { roots9::<Q>(1, 0) } else { roots9::<Q>(5, 1) };
            let none: Option<&fn(usize, &mut [u64])> = None;
            match (inv, unit) {
                (false, true) => nine_fwd::<Q, _, false, true, false>(x, grain, roots, none, &tp),
                (false, false) => nine_fwd::<Q, _, false, false, false>(x, grain, roots, none, &tp),
                (true, true) => nine_bwd::<Q, true>(x, grain, roots, &tp),
                (true, false) => nine_bwd::<Q, false>(x, grain, roots, &tp),
            }
        }
        "reduced" => pass64::<Q, 1>(x, grain, b, Reduced),
        other => panic!("{other:?} names no pass"),
    }
}

// The device probe's butterflies (`gpu64.wgsl`'s `probe`, ops 10 to 46) on the CPU: eight points and
// four roots in, eight words out.
#[cfg(all(test, feature = "wgpu"))]
pub(crate) fn probe_butterfly64<Q: NTTPrime64>(op: u32, v: [u64; 8], r: [[u64; 2]; 4]) -> [u64; 8] {
    let mut y = [0u64; 8];
    let mut put = |z: &[u64]| y[..z.len()].copy_from_slice(z);
    let ([a, b, c, d, e, f, g, _], roots) = (v, [r[0], r[1], r[2]]);
    let (fold, unit) = (|at: u32| (op - at) & 2 != 0, |at: u32| (op - at) & 1 != 0);
    match op {
        10 => put(&Pass2Fwd::<false> { s: r[0] }.on::<u64, Q>([a, b])),
        11 => put(&Pass2Fwd::<true> { s: r[0] }.on::<u64, Q>([a, b])),
        12 => put(&Pass4Fwd::<false> { roots }.on::<u64, Q>([a, b, c, d])),
        13 => put(&Pass4Fwd::<true> { roots }.on::<u64, Q>([a, b, c, d])),
        14 => put(&Pass4FwdUnit::<false> { u1: r[0] }.on::<u64, Q>([a, b, c, d])),
        15 => put(&Pass4FwdUnit::<true> { u1: r[0] }.on::<u64, Q>([a, b, c, d])),
        16 => put(&Pass2FwdUnit::<false>.on::<u64, Q>([a, b])),
        17 => put(&Pass2FwdUnit::<true>.on::<u64, Q>([a, b])),
        18 => put(&Top2Fwd::<false>.on::<u64, Q>([a, b])),
        19 => put(&Top2Fwd::<true>.on::<u64, Q>([a, b])),
        20 => put(&Pass2Bwd { s: r[0] }.on::<u64, Q>([a, b])),
        21 => put(&Pass4Bwd { roots }.on::<u64, Q>([a, b, c, d])),
        22 => put(&Pass4BwdUnit { u1: r[0] }.on::<u64, Q>([a, b, c, d])),
        23 => put(&Pass2BwdUnit.on::<u64, Q>([a, b])),
        24 => put(&Top2Bwd.on::<u64, Q>([a, b])),
        30..=33 => typed!(F = fold(30), U = unit(30) => put(&Stage3Fwd::<{ F::ON }, { U::ON }> { rho: [r[0], r[1]] }.on::<u64, Q>([a, b, c]))),
        34 | 35 => typed!(U = op == 35 => put(&Stage3Bwd::<{ U::ON }> { rho: [r[0], r[1]] }.on::<u64, Q>([a, b, c]))),
        36..=39 => typed!(F = fold(36), U = unit(36) => put(&Stage5Fwd::<{ F::ON }, { U::ON }>::of::<Q>(r).on::<u64, Q>([a, b, c, d, e]))),
        40 | 41 => typed!(U = op == 41 => put(&Stage5Bwd::<{ U::ON }>::of::<Q>(r).on::<u64, Q>([a, b, c, d, e]))),
        42..=45 => typed!(F = fold(42), U = unit(42) => put(&Stage7Fwd::<{ F::ON }, { U::ON }>::of::<Q>().on::<u64, Q>([a, b, c, d, e, f, g]))),
        46 => put(&Stage7Bwd::of::<Q>().on::<u64, Q>([a, b, c, d, e, f, g])),
        other => panic!("{other} is no butterfly of the probe's"),
    }
    y
}

#[cfg(test)]
pub(crate) fn probe_leaves64<Q: NTTPrime64>(x: &mut [u64], roots: &[[u64; 2]], len: usize, inv: bool, own: bool, par: bool) {
    let m = x.len() / len;
    each_block(x, len, if par { usize::MAX } else { 1 }, 0, &|at, leaf, _| {
        let i = if own { at } else { 0 };
        if inv {
            on_lanes64::<Q, _>(LeafBwd { x: leaf, roots, m, i })
        } else {
            on_lanes64::<Q, _>(LeafFwd { x: leaf, roots, m, i, bound: 8 })
        }
    });
}
