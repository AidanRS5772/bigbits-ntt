//! Twiddle tables: for each stage of a transform, the powers of a root of unity it multiplies
//! by, each with the second word the target's multiply wants beside it (`factor`), in the
//! order the stage reads them.
//!
//! A transform of n = a 2^k points has up to two outer stages (radix 5, then radix 3, as `ntt`
//! takes them) and a power-of-two core. Each outer stage has a table of its own. The core's
//! layers are one table, the same for every length: at `[h + j]`, w^j for w a primitive 2h-th
//! root, so the table for 2^k points is the front of the table for 2^(k + 1).
//!
//! Every stage's root is a power of the one generator, and the backward transform is the
//! forward's transpose on the same tables: there is no inverse table.
use super::field::{
    by_arch, factor, mod_mul, mul_shoup, ntt_pool, rounded_from, shoup_lanes, shoup_pre,
    size_parts, Lanes, Montgomery, NTTPrime, Red, Reduce,
};
use super::transform::ntt_radix;
use std::marker::PhantomData;
use std::sync::{Arc, RwLock};

pub trait NTTDir {
    const INV: bool;
}

pub struct NTTForward {}

impl NTTDir for NTTForward {
    const INV: bool = false;
}

pub struct NTTBackward {}

impl NTTDir for NTTBackward {
    const INV: bool = true;
}

pub trait NTTTwidles<P: NTTPrime>: Send + Sync {
    /// The radix-`radix` stage (3 or 5) of a transform of `len` points: for each leg i of
    /// 1..radix in turn, w^(i j) for j under len / radix, w a primitive len-th root. Every w,
    /// then every w'.
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]);

    /// The core's layers, at least as far as the transform's power of two: at `[h + j]`, w^j
    /// for w a primitive 2h-th root. Every w, then every w'.
    fn core(&self) -> (&[u32], &[u32]);
}

// A primitive len-th root of one: a power of the one generator for every len, so a stage's
// root to its radix is the root of the stage under it.
const fn root<P: NTTPrime>(len: usize) -> u32 {
    let parts = size_parts(len);
    debug_assert!(parts.is_some() && (P::P as usize - 1) % len == 0);
    let (part, twos) = match parts {
        Some(parts) => parts,
        None => (0, 0),
    };
    Montgomery::<P>::ROOTS[part][twos]
}

// dst[i] = src[i] c mod p, under p, for src under p: Shoup's multiply and one correction.
#[inline(always)]
unsafe fn scale_on<V: Lanes, P: NTTPrime>(src: &[u32], dst: &mut [u32], c: u32) {
    debug_assert!(src.len() == dst.len());
    let cp = shoup_pre(c, P::P);
    let whole = src.len() - src.len() % V::N;
    {
        let (p, cw, cwp) = (V::splat(P::P), V::splat(c), V::splat(cp));
        let mut i = 0;
        while i < whole {
            let r = shoup_lanes(V::load(src.as_ptr().add(i)), cw, cwp, p);
            r.vmin(r.vsub(p)).store(dst.as_mut_ptr().add(i));
            i += V::N;
        }
    }
    for i in whole..src.len() {
        let r = mul_shoup(src[i], c, cp, P::P);
        dst[i] = r.min(r.wrapping_sub(P::P));
    }
}

// wp[i] = the second word policy R wants beside w[i] (`factor_as`), for w under p, with no
// division. With F = floor(2^62 / p) (2^32 and a 32-bit part), floor(4w F / 2^32) is
// floor(w 2^32 / p) or one less; what that leaves of w 2^32 is under 2p, and one correction
// by p says which. That is Shoup's; the rounded multiply's is half of it, rounded up.
// In lanes where the lanes are for it (`Lanes::FACTORS_IN_LANES`), a word at a time otherwise.
#[inline(always)]
pub(crate) unsafe fn factors_on<V: Lanes, R: Reduce, P: NTTPrime>(w: &[u32], wp: &mut [u32]) {
    debug_assert!(w.len() == wp.len());
    let whole = if V::FACTORS_IN_LANES { w.len() - w.len() % V::N } else { 0 };
    {
        let p = V::splat(P::P);
        let f_low = V::splat(((1u64 << 62) / P::P as u64) as u32);
        let per_p = V::splat((((1u64 << 32) + P::P as u64 - 1) / P::P as u64) as u32);
        let mut i = 0;
        while i < whole {
            let x = V::load(w.as_ptr().add(i));
            let x2 = x.vadd(x);
            let x4 = x2.vadd(x2);
            let q = x4.vadd(x4.mul_hi(f_low));
            let left = V::splat(0).vsub(q.mul_lo(p));
            let under = left.vmin(left.vsub(p));
            let mut floor = q.vadd(left.vsub(under).mul_hi(per_p));
            if R::ROUNDED {
                // (floor + 1) / 2 as the high half of a product by 2^31: a lane has no shift.
                floor = floor.vadd(V::splat(1)).mul_hi(V::splat(1 << 31));
            }
            floor.store(wp.as_mut_ptr().add(i));
            i += V::N;
        }
    }
    for (wp, &w) in wp[whole..].iter_mut().zip(&w[whole..]) {
        *wp = factor_of::<R, P>(w);
    }
}

// One of them, as `factors_on` works it out but in one 64-bit product.
#[inline(always)]
fn factor_of<R: Reduce, P: NTTPrime>(w: u32) -> u32 {
    let q = ((w as u64 * ((1u64 << 62) / P::P as u64)) >> 30) as u32;
    let left = 0u32.wrapping_sub(q.wrapping_mul(P::P));
    let floor = q + (left >= P::P) as u32;
    if R::ROUNDED {
        rounded_from(floor)
    } else {
        floor
    }
}

by_arch!(fn scale<P: NTTPrime>(src: &[u32], dst: &mut [u32], c: u32) => scale_on);
by_arch!(pub(crate) fn factors<R: Reduce, P: NTTPrime>(w: &[u32], wp: &mut [u32]) => factors_on);

// w[j] = base^j under p, each with its second word (`factor`), by doubling: a stretch is the
// powers before it times the base to their number, so none waits on the one before it.
fn powers<P: NTTPrime>(base: u32, w: &mut [u32], wp: &mut [u32]) {
    let m = w.len();
    debug_assert!(wp.len() == m);
    if m == 0 {
        return;
    }
    w[0] = 1;
    // `acc` is the base to the power of `have`.
    let (mut acc, mut have) = (base, 1);
    while have < m {
        let more = have.min(m - have);
        let (done, rest) = w.split_at_mut(have);
        if more < 16 {
            // A short stretch where it is, with no call.
            for (next, &power) in rest[..more].iter_mut().zip(done.iter()) {
                *next = mod_mul(power, acc, P::P);
            }
        } else {
            scale::<P>(&done[..more], &mut rest[..more], acc);
        }
        acc = mod_mul(acc, acc, P::P);
        have += more;
    }
    // The few of a short table where they are, with no call.
    if m <= 16 {
        for (wp, &w) in wp.iter_mut().zip(w.iter()) {
            *wp = factor_of::<Red, P>(w);
        }
    } else {
        factors::<Red, P>(w, wp);
    }
}

// A radix stage's table for `len` points: leg i's powers at [(i - 1) m, i m), m = len / radix.
fn fill_stage<P: NTTPrime>(radix: usize, len: usize, w: &mut [u32], wp: &mut [u32]) {
    let m = len / radix;
    debug_assert!(w.len() == legs(radix, len) && wp.len() == w.len());
    let base = root::<P>(len);
    let mut leg = base;
    for (w, wp) in w.chunks_exact_mut(m).zip(wp.chunks_exact_mut(m)) {
        powers::<P>(leg, w, wp);
        leg = mod_mul(leg, base, P::P);
    }
}

// How much of the core's table each prime has as a constant: the layers of every transform to
// this many points. Building them is a fifth of a small product on lent tables.
pub(crate) const CORE_FRONT: usize = 1 << 10;

// The front of prime P's core table, w and then each one's second word, laid out as
// `fill_core` lays the table out.
struct CoreFront<P: NTTPrime>(PhantomData<P>);

impl<P: NTTPrime> CoreFront<P> {
    const TABLE: [[u32; CORE_FRONT]; 2] = {
        // [0] is no layer's.
        let mut table = [[0u32; CORE_FRONT]; 2];
        table[0][0] = 1;
        table[1][0] = factor(1, P::P);
        let mut h = 1;
        while h < CORE_FRONT {
            let w = root::<P>(2 * h);
            let (mut j, mut power) = (0, 1);
            while j < h {
                table[0][h + j] = power;
                table[1][h + j] = factor(power, P::P);
                power = mod_mul(power, w, P::P);
                j += 1;
            }
            h *= 2;
        }
        table
    };
}

// The core's tables past their first `have` entries, which are there (none, or a power of
// two: whole layers), to their end: the layer of half-size h is the first h powers of a
// primitive 2h-th root, at [h, 2h). What the constant front holds of them is copied, and the
// layers past it are worked out.
fn fill_core<P: NTTPrime>(have: usize, w: &mut [u32], wp: &mut [u32]) {
    let len = w.len();
    debug_assert!(len.is_power_of_two() && wp.len() == len);
    debug_assert!(have == 0 || have.is_power_of_two());
    let held = len.min(CORE_FRONT);
    if have < held {
        let front: &'static [[u32; CORE_FRONT]; 2] = &CoreFront::<P>::TABLE;
        w[have..held].copy_from_slice(&front[0][have..held]);
        wp[have..held].copy_from_slice(&front[1][have..held]);
    }
    let mut h = held.max(have);
    while h < len {
        powers::<P>(root::<P>(2 * h), &mut w[h..2 * h], &mut wp[h..2 * h]);
        h *= 2;
    }
}

// How many twiddles a radix stage of `len` points has: a leg for each leg of points but one.
fn legs(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

// A transform's outer stages, outermost first, each its radix (0 for none) and length, and its
// core's length.
pub(crate) fn stages(mut n: usize) -> ([(usize, usize); 2], usize) {
    let mut outer = [(0, 0); 2];
    let mut cnt = 0;
    while n > 1 && ntt_radix(n) != 2 {
        let radix = ntt_radix(n);
        outer[cnt] = (radix, n);
        cnt += 1;
        n /= radix;
    }
    debug_assert!(n.is_power_of_two(), "a size is 1, 3, 5, 9 or 15 times a power of two");
    (outer, n)
}

// The static path's tables: built for one convolution in limbs its scratch lends.
pub struct SliceNTTTwidles<'t, P: NTTPrime> {
    // Each outer stage's w and w', outermost first, then the core's.
    tw: &'t [u32],
    // Each outer stage's radix (0 for none), length and place in `tw`, and the core's place
    // and length.
    outer: [(usize, usize, usize); 2],
    core: (usize, usize),
    _phantom: PhantomData<P>,
}

impl<'t, P: NTTPrime> SliceNTTTwidles<'t, P> {
    // The tables of a transform of buf.len() points, which fill all of buf.
    pub fn build(buf: &'t mut [u64]) -> Self {
        let n = buf.len();
        // SAFETY: a u64's bytes are two u32s', and its alignment is at least theirs.
        let tw = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u32, 2 * n) };
        let (stages, core) = stages(n);
        let mut outer = [(0, 0, 0); 2];
        let mut at = 0;
        for (slot, (radix, len)) in outer.iter_mut().zip(stages) {
            if radix != 0 {
                let legs = legs(radix, len);
                let (w, wp) = tw[at..at + 2 * legs].split_at_mut(legs);
                fill_stage::<P>(radix, len, w, wp);
                *slot = (radix, len, at);
                at += 2 * legs;
            }
        }
        debug_assert!(tw.len() - at == 2 * core);
        // A core the constant front holds is read from it, and its limbs here go unused.
        if core > CORE_FRONT {
            let (w, wp) = tw[at..].split_at_mut(core);
            fill_core::<P>(0, w, wp);
        }
        Self {
            tw,
            outer,
            core: (at, core),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> NTTTwidles<P> for SliceNTTTwidles<'_, P> {
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]) {
        for (r, l, at) in self.outer {
            if (r, l) == (radix, len) {
                let legs = legs(r, l);
                return (&self.tw[at..at + legs], &self.tw[at + legs..at + 2 * legs]);
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn core(&self) -> (&[u32], &[u32]) {
        let (at, len) = self.core;
        if len <= CORE_FRONT {
            let front: &'static [[u32; CORE_FRONT]; 2] = &CoreFront::<P>::TABLE;
            return (&front[0][..len], &front[1][..len]);
        }
        self.tw[at..at + 2 * len].split_at(len)
    }
}

// A prime's tables for the whole process: the core as far as any transform has needed it, and
// every outer stage one has run.
pub struct DynNTTTables<P: NTTPrime> {
    // The core's w and w', each half of the vector.
    core: Option<Arc<Vec<u32>>>,
    // By kind of stage and the twos in its length: a stage's w and w', each half.
    stages: [[Option<Arc<Vec<u32>>>; 32]; 4],
    _phantom: PhantomData<P>,
}

// A stage's place in `stages`, by its length's odd part (3, 5, 9 or 15, which says its radix)
// and twos.
fn stage_slot(len: usize) -> (usize, usize) {
    match size_parts(len) {
        Some((part, twos)) if part > 0 => (part - 1, twos),
        _ => unreachable!("no stage has {len} points"),
    }
}

impl<P: NTTPrime> DynNTTTables<P> {
    const fn new() -> Self {
        DynNTTTables {
            core: None,
            stages: [const { [const { None }; 32] }; 4],
            _phantom: PhantomData,
        }
    }

    // Handles on the tables of a transform of these stages, where all of them are built.
    fn handles(&self, outer: [(usize, usize); 2], core: usize) -> Option<DynNTTTwidles<P>> {
        let table = self.core.as_ref().filter(|table| table.len() / 2 >= core)?;
        let mut found = [None, None];
        for (slot, (radix, len)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                *slot = Some(((radix, len), Arc::clone(self.stages[kind][twos].as_ref()?)));
            }
        }
        Some(DynNTTTwidles {
            core: Arc::clone(table),
            outer: found,
            _phantom: PhantomData,
        })
    }

    // The core grown to `len` points' layers: the layers it has are the new table's front.
    fn ensure_core(&mut self, len: usize) {
        let have = self.core.as_ref().map_or(0, |table| table.len() / 2);
        if len <= have {
            return;
        }
        let mut grown = vec![0u32; 2 * len];
        let (w, wp) = grown.split_at_mut(len);
        if let Some(table) = &self.core {
            w[..have].copy_from_slice(&table[..have]);
            wp[..have].copy_from_slice(&table[have..]);
        }
        fill_core::<P>(have, w, wp);
        self.core = Some(Arc::new(grown));
    }

    fn ensure_stage(&mut self, radix: usize, len: usize) {
        let (kind, twos) = stage_slot(len);
        if self.stages[kind][twos].is_none() {
            let legs = legs(radix, len);
            let mut tw = vec![0u32; 2 * legs];
            let (w, wp) = tw.split_at_mut(legs);
            fill_stage::<P>(radix, len, w, wp);
            self.stages[kind][twos] = Some(Arc::new(tw));
        }
    }
}

// Shared tables: a handle taken from the cache survives the cache growing its core.
pub struct DynNTTTwidles<P: NTTPrime> {
    core: Arc<Vec<u32>>,
    outer: [Option<((usize, usize), Arc<Vec<u32>>)>; 2],
    _phantom: PhantomData<P>,
}

impl<P: NTTPrime> Clone for DynNTTTwidles<P> {
    fn clone(&self) -> Self {
        DynNTTTwidles {
            core: Arc::clone(&self.core),
            outer: self.outer.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> NTTTwidles<P> for DynNTTTwidles<P> {
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]) {
        for (key, tw) in self.outer.iter().flatten() {
            if *key == (radix, len) {
                return tw.split_at(tw.len() / 2);
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn core(&self) -> (&[u32], &[u32]) {
        self.core.split_at(self.core.len() / 2)
    }
}

// One for the process: a product's primes run on whichever of the pool's threads take them.
pub type DynNTTCache<P> = RwLock<DynNTTTables<P>>;

macro_rules! pool_caches {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(pub static $cache: DynNTTCache<super::field::$name> = RwLock::new(DynNTTTables::new());)*
    };
}
ntt_pool!(pool_caches);

// The tables for a transform of n points, from the prime's cache, as handles: no lock is held
// while a transform runs. What is missing is built under the write lock, where another thread
// wanting it waits.
pub fn dyn_ntt_table<P: NTTPrime>(n: usize) -> DynNTTTwidles<P> {
    let (outer, core) = stages(n);
    // A lock a panic was holding guards tables that are whole or absent, never half built.
    let found = P::cache().read().unwrap_or_else(|e| e.into_inner()).handles(outer, core);
    if let Some(tw) = found {
        return tw;
    }
    let mut cache = P::cache().write().unwrap_or_else(|e| e.into_inner());
    cache.ensure_core(core);
    for (radix, len) in outer {
        if radix != 0 {
            cache.ensure_stage(radix, len);
        }
    }
    cache.handles(outer, core).unwrap()
}
