//! Twiddle tables: for each stage of a transform, the powers of a root of unity with each one's
//! second word (`factor`), in the order the stage reads them.
//!
//! A transform of n = a 2^k points has up to three outer stages (radix 5, then 3, as 27 has three
//! 3s), each with its own table, and a power-of-two core whose layers are one table for every length: at `[h + j]`, w^j
//! for w a primitive 2h-th root. Every root is a power of one generator, and backward is forward's
//! transpose on the same tables: there is no inverse table.
use super::field::{
    by_arch, factor, mod_mul32, mod_mul64, mul_shoup, mul_shoup64, ntt_pool, ntt_primes64, root64, rounded_from,
    shoup_of64, shoup_pre, shoup_under, size_parts, size_parts64, Lanes, Montgomery, NTTPrime32,
    NTTPrime64, Red, Reduce, NTT_ODD_PARTS,
};
use super::transform::{frequency, ntt_radix, under};
use std::collections::BTreeMap;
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

/// A pool prime's tables for a transform: the process's (`dyn_ntt_table32`) or ones built in lent
/// memory (`SliceNTTTwidles`). Sealed.
pub trait NTTTwidles32<P: NTTPrime32>: Tables32<P> {}

pub trait Tables32<P: NTTPrime32>: Send + Sync {
    // The radix-`radix` stage (3 or 5) of `len` points: for each leg i of 1..radix, w^(i j) for j
    // under len / radix. Every w, then every w'.
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]);

    // The core's layers, at least to the transform's power of two: at `[h + j]`, w^j for w a
    // primitive 2h-th root. Every w, then every w'.
    fn core(&self) -> (&[u32], &[u32]);
}

// A primitive len-th root of one, a power of the one generator.
const fn root<P: NTTPrime32>(len: usize) -> u32 {
    let parts = size_parts(len);
    debug_assert!(parts.is_some() && (P::P as usize - 1) % len == 0);
    let (part, twos) = match parts {
        Some(parts) => parts,
        None => (0, 0),
    };
    Montgomery::<P>::ROOTS[part][twos]
}

/// The primitive n-th root of one that `ntt32` mod P goes by. Panics where P has no transform of
/// `n` points.
pub fn ntt_root32<P: NTTPrime32>(n: usize) -> u32 {
    assert!(size_parts(n).is_some() && (P::P as usize - 1) % n == 0, "{} has no transform of {n} points", P::P);
    root::<P>(n)
}

/// The same for a prime of the 60-bit tier (`ntt64`).
pub fn ntt_root64<Q: NTTPrime64>(n: usize) -> u64 {
    assert!(size_parts64(n).is_some() && (Q::P - 1) % n as u64 == 0, "{} has no transform of {n} points", Q::P);
    root64::<Q>(1, n as u64)
}

// dst[i] = src[i] c mod p, under p, for src under p.
#[inline(always)]
unsafe fn scale_on<V: Lanes, P: NTTPrime32>(src: &[u32], dst: &mut [u32], c: u32) {
    debug_assert!(src.len() == dst.len());
    let cp = shoup_pre(c, P::P);
    let whole = src.len() - src.len() % V::N;
    {
        let (p, cw, cwp) = (V::splat(P::P), V::splat(c), V::splat(cp));
        let mut i = 0;
        while i < whole {
            shoup_under(V::load(src.as_ptr().add(i)), cw, cwp, p).store(dst.as_mut_ptr().add(i));
            i += V::N;
        }
    }
    for i in whole..src.len() {
        let r = mul_shoup(src[i], c, cp, P::P);
        dst[i] = r.min(r.wrapping_sub(P::P));
    }
}

// wp[i] = the second word policy R wants beside w[i], with no division: with F = floor(2^62 / p),
// floor(4w F / 2^32) is floor(w 2^32 / p) or one less, and one correction says which. The rounded
// multiply's is half of that, rounded up. In lanes where they are for it.
#[inline(always)]
pub(crate) unsafe fn factors_on<V: Lanes, R: Reduce, P: NTTPrime32>(w: &[u32], wp: &mut [u32]) {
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

// One of them, in one 64-bit product.
#[inline(always)]
fn factor_of<R: Reduce, P: NTTPrime32>(w: u32) -> u32 {
    let q = ((w as u64 * ((1u64 << 62) / P::P as u64)) >> 30) as u32;
    let left = 0u32.wrapping_sub(q.wrapping_mul(P::P));
    let floor = q + (left >= P::P) as u32;
    if R::ROUNDED {
        rounded_from(floor)
    } else {
        floor
    }
}

by_arch!(fn scale<P: NTTPrime32>(src: &[u32], dst: &mut [u32], c: u32) => scale_on);
by_arch!(pub(crate) fn factors<R: Reduce, P: NTTPrime32>(w: &[u32], wp: &mut [u32]) => factors_on);

// w[j] = base^j under p with its second word, by doubling: each stretch is the powers before it
// times the base to their number.
fn powers<P: NTTPrime32>(base: u32, w: &mut [u32], wp: &mut [u32]) {
    let m = w.len();
    debug_assert!(wp.len() == m);
    if m == 0 {
        return;
    }
    w[0] = 1;
    let (mut acc, mut have) = (base, 1);
    while have < m {
        let more = have.min(m - have);
        let (done, rest) = w.split_at_mut(have);
        if more < 16 {
            // A short stretch with no call.
            for (next, &power) in rest[..more].iter_mut().zip(done.iter()) {
                *next = mod_mul32(power, acc, P::P);
            }
        } else {
            scale::<P>(&done[..more], &mut rest[..more], acc);
        }
        acc = mod_mul32(acc, acc, P::P);
        have += more;
    }
    if m <= 16 {
        for (wp, &w) in wp.iter_mut().zip(w.iter()) {
            *wp = factor_of::<Red, P>(w);
        }
    } else {
        factors::<Red, P>(w, wp);
    }
}

// A radix stage's table for `len` points: leg i's powers at [(i - 1) m, i m), m = len / radix.
fn fill_stage<P: NTTPrime32>(radix: usize, len: usize, w: &mut [u32], wp: &mut [u32]) {
    let m = len / radix;
    debug_assert!(w.len() == legs(radix, len) && wp.len() == w.len());
    let base = root::<P>(len);
    let mut leg = base;
    for (w, wp) in w.chunks_exact_mut(m).zip(wp.chunks_exact_mut(m)) {
        powers::<P>(leg, w, wp);
        leg = mod_mul32(leg, base, P::P);
    }
}

// The core's table past its first `have` entries (none, or whole layers) to its end: the layer
// of half-size h is the first h powers of a primitive 2h-th root, at [h, 2h).
fn fill_core32<P: NTTPrime32>(have: usize, w: &mut [u32], wp: &mut [u32]) {
    let len = w.len();
    debug_assert!(len.is_power_of_two() && wp.len() == len);
    debug_assert!(have == 0 || have.is_power_of_two());
    if have == 0 {
        // [0] is no layer's.
        (w[0], wp[0]) = (1, factor(1, P::P));
    }
    let mut h = have.max(1);
    while h < len {
        powers::<P>(root::<P>(2 * h), &mut w[h..2 * h], &mut wp[h..2 * h]);
        h *= 2;
    }
}

// The twiddles of a radix stage of `len` points: a leg for each leg of points but one.
pub(crate) fn legs(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

// The most outer stages a pool size has: 27 2^k's three radix-3 stages.
pub(crate) const MAX_STAGES32: usize = 3;

// A transform's outer stages, outermost first (radix, 0 for none, and length), and its core's
// length.
pub(crate) fn stages(mut n: usize) -> ([(usize, usize); MAX_STAGES32], usize) {
    let mut outer = [(0, 0); MAX_STAGES32];
    let mut cnt = 0;
    while n > 1 && ntt_radix(n) != 2 {
        let radix = ntt_radix(n);
        outer[cnt] = (radix, n);
        cnt += 1;
        n /= radix;
    }
    debug_assert!(n.is_power_of_two(), "a pool size is 1, 3, 5, 9, 15 or 27 times a power of two");
    (outer, n)
}

// Tables built for one convolution in limbs the caller lends.
pub struct SliceNTTTwidles<'t, P: NTTPrime32> {
    // Each outer stage's w and w', outermost first, then the core's.
    tw: &'t [u32],
    // Each outer stage's radix (0 for none), length and place in `tw`; the core's place and length.
    outer: [(usize, usize, usize); MAX_STAGES32],
    core: (usize, usize),
    _phantom: PhantomData<P>,
}

impl<'t, P: NTTPrime32> SliceNTTTwidles<'t, P> {
    // The tables of a transform of buf.len() points, which fill all of buf.
    pub fn build(buf: &'t mut [u64]) -> Self {
        let n = buf.len();
        // SAFETY: a u64's bytes are two u32s', and its alignment is at least theirs.
        let tw = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u32, 2 * n) };
        let (stages, core) = stages(n);
        let mut outer = [(0, 0, 0); MAX_STAGES32];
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
        let (w, wp) = tw[at..].split_at_mut(core);
        fill_core32::<P>(0, w, wp);
        Self { tw, outer, core: (at, core), _phantom: PhantomData }
    }
}

impl<P: NTTPrime32> NTTTwidles32<P> for SliceNTTTwidles<'_, P> {}

impl<P: NTTPrime32> Tables32<P> for SliceNTTTwidles<'_, P> {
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
        self.tw[at..at + 2 * len].split_at(len)
    }
}

// A prime's tables for the process: the core as far as any transform has needed, and every outer
// stage one has run.
pub struct DynNTTTables32<P: NTTPrime32> {
    // The core's w and w', each half of the vector.
    core: Option<Arc<Vec<u32>>>,
    // By a stage's odd part and the twos in its length: its w and w', each half.
    stages: [[Option<Arc<Vec<u32>>>; 32]; NTT_ODD_PARTS.len() - 1],
    _phantom: PhantomData<P>,
}

// A stage's place in `stages`, by its length's odd part (3, 5, 9, 15 or 27) and twos.
fn stage_slot(len: usize) -> (usize, usize) {
    match size_parts(len) {
        Some((part, twos)) if part > 0 => (part - 1, twos),
        _ => unreachable!("no stage has {len} points"),
    }
}

impl<P: NTTPrime32> DynNTTTables32<P> {
    const fn new() -> Self {
        DynNTTTables32 { core: None, stages: [const { [const { None }; 32] }; NTT_ODD_PARTS.len() - 1], _phantom: PhantomData }
    }

    // Handles on a transform's tables, where all of them are built.
    fn handles(&self, outer: [(usize, usize); MAX_STAGES32], core: usize) -> Option<DynNTTTwidles32<P>> {
        let table = self.core.as_ref().filter(|table| table.len() / 2 >= core)?;
        let mut found = [const { None }; MAX_STAGES32];
        for (slot, (radix, len)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                *slot = Some(((radix, len), Arc::clone(self.stages[kind][twos].as_ref()?)));
            }
        }
        Some(DynNTTTwidles32 { core: Arc::clone(table), outer: found, _phantom: PhantomData })
    }

    // The core grown to `len` points' layers: what it has is the new table's front.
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
        fill_core32::<P>(have, w, wp);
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

// Shared tables: a handle survives the cache growing its core.
pub struct DynNTTTwidles32<P: NTTPrime32> {
    core: Arc<Vec<u32>>,
    outer: [Option<((usize, usize), Arc<Vec<u32>>)>; MAX_STAGES32],
    _phantom: PhantomData<P>,
}

impl<P: NTTPrime32> Clone for DynNTTTwidles32<P> {
    fn clone(&self) -> Self {
        DynNTTTwidles32 { core: Arc::clone(&self.core), outer: self.outer.clone(), _phantom: PhantomData }
    }
}

impl<P: NTTPrime32> NTTTwidles32<P> for DynNTTTwidles32<P> {}

impl<P: NTTPrime32> Tables32<P> for DynNTTTwidles32<P> {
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

// One for the process: a product's primes run on whichever threads take them.
pub type DynNTTCache32<P> = RwLock<DynNTTTables32<P>>;

macro_rules! pool_caches {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(pub static $cache: DynNTTCache32<super::field::$name> = RwLock::new(DynNTTTables32::new());)*
    };
}
ntt_pool!(pool_caches);

// A transform's tables from the prime's cache, as handles: no lock is held while a transform runs.
// What is missing is built under the write lock.
pub fn dyn_ntt_table32<P: NTTPrime32>(n: usize) -> DynNTTTwidles32<P> {
    let (outer, core) = stages(n);
    // A poisoned lock guards tables that are whole or absent, never half built.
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

// The 60-bit tier's tables. Its network takes a root a block: a block of m points is a polynomial
// mod z^m - c, split by c's roots. Outer stages' twiddles are constants, and the core has a table
// for each kind of block the outer stages leave.

/// A 60-bit prime's tables for a transform (`dyn_ntt_table64`). Sealed, as the pool's are.
pub trait NTTTwidles64<Q: NTTPrime64>: Tables64<Q> {}

pub trait Tables64<Q: NTTPrime64>: Send + Sync {
    // The core's roots under outer block `block`: at `[m + i]`, the root that splits block i of the
    // layer with m blocks, with its second word.
    fn core(&self, block: usize) -> &[[u64; 2]];
    // Where the core's table stops above its leaves, what they make their roots of.
    fn leaves(&self, _block: usize) -> Option<&LeafRoots64> {
        None
    }
}

// What a core's leaves make their roots of where its table stops above them (`ShortNTTTwidles64`):
// the first root of each layer of the core's kind (`spine`, its root 2^d), the step of each bit of
// a root's index (`steps`, `fill_core64`'s), and a leaf's table of the untwisted kind (`unit`).
pub struct LeafRoots64 {
    spine: Vec<[u64; 2]>,
    steps: Vec<[u64; 2]>,
    unit: Arc<Vec<[u64; 2]>>,
}

impl LeafRoots64 {
    // Block i of the layer with m blocks' roots, a block of `out.len()` points, as its own table: at
    // [2^d + j] root (m + i) 2^d + j of its core's (for d under the block's layers and j under 2^d).
    // That root is the layer's first, (m + i) 2^d, times the unit table's 2^d + j, and the first is
    // the spine's at that depth times the step of each bit of i moved up d: each product brought
    // under p, so the residues, and the second words, are the table's.
    pub(crate) fn leaf<Q: NTTPrime64>(&self, m: usize, i: usize, out: &mut [[u64; 2]]) {
        let (layers, dm) = (out.len().trailing_zeros() as usize, m.trailing_zeros() as usize);
        debug_assert!(out.len().is_power_of_two() && self.unit.len() >= out.len() && self.spine.len() > dm + layers.saturating_sub(1));
        for d in 0..layers {
            let first = shoup_of64::<Q>(times_steps64::<Q>(self.spine[dm + d][0], i, &self.steps[d..]));
            out[1 << d] = first;
            for (root, unit) in out[(1 << d) + 1..2 << d].iter_mut().zip(&self.unit[(1 << d) + 1..2 << d]) {
                *root = shoup_of64::<Q>(under(mul_shoup64(unit[0], first, Q::P), Q::P));
            }
        }
    }
}

// A core table's kind: its blocks' twist w_odd^freq as w_den^num in lowest terms, which is its key
// in the cache. Blocks of different odd parts with one twist share a table.
pub(crate) fn core_kind(odd: usize, freq: usize) -> (u64, u64) {
    let (mut a, mut b) = (freq, odd);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    ((freq / a) as u64, (odd / a) as u64)
}

// The first root of each layer [2^d, 2^(d + 1)) of a core table of blocks twisted by w_den^num, d
// under `layers`: a 2^(d + 1)-th root of the twist, root64(num, den 2^(d + 1)). The deepest is
// worked out and each above it is the square of the one under it, the same residue.
pub(crate) fn layer_roots64<Q: NTTPrime64>((num, den): (u64, u64), layers: u32) -> Vec<u64> {
    let mut roots = vec![0; layers as usize];
    let mut w = root64::<Q>(num, den << layers);
    for root in roots.iter_mut().rev() {
        *root = w;
        w = mod_mul64(w, w, Q::P);
    }
    roots
}

// The step of bit t of a core table's index, for t under `bits`: the primitive 2^(t + 2)-th root
// (the first roots of an untwisted kind's layers from the second).
pub(crate) fn core_steps64<Q: NTTPrime64>(bits: u32) -> Vec<[u64; 2]> {
    layer_roots64::<Q>((1, 2), bits).into_iter().map(shoup_of64::<Q>).collect()
}

// Root m + i of a core table from root m: times the step of each set bit of i (`steps[t]` for bit
// t), each product brought under p, so the residue and its second word are the table's.
#[inline]
pub(crate) fn times_steps64<Q: NTTPrime64>(mut w: u64, i: usize, steps: &[[u64; 2]]) -> u64 {
    let mut rest = i;
    while rest != 0 {
        w = under(mul_shoup64(w, steps[rest.trailing_zeros() as usize], Q::P), Q::P);
        rest &= rest - 1;
    }
    w
}

// A core table past its first `have` entries, for blocks twisted by w_den^num. Layer [m, 2m): its
// first block's root is a 2m-th root of the twist, and block i + l has block i's root times the
// primitive 4l-th root (the roots in bit-reversed order).
pub(crate) fn fill_core64<Q: NTTPrime64>(kind: (u64, u64), have: usize, table: &mut [[u64; 2]]) {
    let len = table.len();
    debug_assert!(len.is_power_of_two() && (have == 0 || have.is_power_of_two()));
    let (firsts, steps) = (layer_roots64::<Q>(kind, len.trailing_zeros()), core_steps64::<Q>(len.trailing_zeros().saturating_sub(1)));
    let mut m = have.max(1);
    while m < len {
        table[m] = shoup_of64::<Q>(firsts[m.trailing_zeros() as usize]);
        let mut l = 1;
        while l < m {
            let step = steps[l.trailing_zeros() as usize];
            let (done, rest) = table[m..2 * m].split_at_mut(l);
            for (next, &[root, _]) in rest[..l].iter_mut().zip(done.iter()) {
                *next = shoup_of64::<Q>(under(mul_shoup64(root, step, Q::P), Q::P));
            }
            l *= 2;
        }
        m *= 2;
    }
}

// A prime's tables for the process: each kind of core as far as a transform has needed.
pub struct DynNTTTables64<Q: NTTPrime64> {
    cores: BTreeMap<(u64, u64), Arc<Vec<[u64; 2]>>>,
    _phantom: PhantomData<Q>,
}

impl<Q: NTTPrime64> DynNTTTables64<Q> {
    const fn new() -> Self {
        DynNTTTables64 { cores: BTreeMap::new(), _phantom: PhantomData }
    }

    // Handles on the tables of a transform of `odd` blocks of `core` points, where all are built.
    fn handles(&self, odd: usize, core: usize) -> Option<DynNTTTwidles64<Q>> {
        let table = |block| self.cores.get(&core_kind(odd, frequency(odd, block))).filter(|table| table.len() >= core).cloned();
        let cores = (0..odd).map(table).collect::<Option<Vec<_>>>()?;
        Some(DynNTTTwidles64 { cores, _phantom: PhantomData })
    }

    // One kind's table grown to `core` points' layers.
    fn ensure(&mut self, kind: (u64, u64), core: usize) {
        let have = self.cores.get(&kind).map_or(0, |table| table.len());
        if core <= have {
            return;
        }
        let mut grown = vec![[0u64; 2]; core];
        if let Some(table) = self.cores.get(&kind) {
            grown[..have].copy_from_slice(table);
        }
        fill_core64::<Q>(kind, have, &mut grown);
        self.cores.insert(kind, Arc::new(grown));
    }
}

pub struct DynNTTTwidles64<Q: NTTPrime64> {
    // Each outer block's core table, by the block's place.
    cores: Vec<Arc<Vec<[u64; 2]>>>,
    _phantom: PhantomData<Q>,
}

impl<Q: NTTPrime64> Clone for DynNTTTwidles64<Q> {
    fn clone(&self) -> Self {
        DynNTTTwidles64 { cores: self.cores.clone(), _phantom: PhantomData }
    }
}

impl<Q: NTTPrime64> NTTTwidles64<Q> for DynNTTTwidles64<Q> {}

impl<Q: NTTPrime64> Tables64<Q> for DynNTTTwidles64<Q> {
    fn core(&self, block: usize) -> &[[u64; 2]] {
        &self.cores[block]
    }
}

pub type DynNTTCache64<Q> = RwLock<DynNTTTables64<Q>>;

macro_rules! caches64 {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(pub static $cache: DynNTTCache64<super::field::$name> = RwLock::new(DynNTTTables64::new());)*
    };
}
ntt_primes64!(caches64);

// A product's 60-bit tables where its leaves make their own roots (`Tuning::leaf_roots64`): each
// outer block's core table as far as a 64th of its leaf's points from the top, and at least 64
// roots (the passes above the leaves read no further, the trips of `trip_layers` included), from
// the prime's cache, and what the leaves make the rest of. About a 64th of the tables' memory and
// of their reads.
pub(crate) struct ShortNTTTwidles64<Q: NTTPrime64> {
    table: DynNTTTwidles64<Q>,
    kept: usize,
    leaves: Vec<LeafRoots64>,
}

impl<Q: NTTPrime64> NTTTwidles64<Q> for ShortNTTTwidles64<Q> {}

impl<Q: NTTPrime64> Tables64<Q> for ShortNTTTwidles64<Q> {
    // The cache's table may be longer (another call's): the front of it, which the leaves go by.
    fn core(&self, block: usize) -> &[[u64; 2]] {
        &self.table.core(block)[..self.kept]
    }
    fn leaves(&self, block: usize) -> Option<&LeafRoots64> {
        Some(&self.leaves[block])
    }
}

// A transform of n points' tables with leaves of `leaf` points (`Tuning::leaf64`) making their own.
pub(crate) fn short_ntt_table64<Q: NTTPrime64>(n: usize, leaf: usize) -> ShortNTTTwidles64<Q> {
    let k = n.max(1).trailing_zeros();
    let (core, odd) = (1usize << k, n.max(1) >> k);
    // A pass above the leaves reads a block's roots at its depth and the layers it takes (six at
    // most, a trip of `trip_layers`), so under core / leaf blocks it reads under 64 core / leaf;
    // the whole core's top, which is above the leaves however long they are, under 64.
    let kept = (core / leaf.max(1)).saturating_mul(64).clamp(64.min(core), core);
    let table = dyn_ntt_table64::<Q>(odd * kept);
    let unit = dyn_ntt_table64::<Q>(leaf.min(core)).cores[0].clone();
    let steps = core_steps64::<Q>(k.saturating_sub(1));
    let leaves = (0..odd)
        .map(|block| {
            let spine = layer_roots64::<Q>(core_kind(odd, frequency(odd, block)), k).into_iter().map(shoup_of64::<Q>).collect();
            LeafRoots64 { spine, steps: steps.clone(), unit: unit.clone() }
        })
        .collect();
    ShortNTTTwidles64 { table, kept, leaves }
}

/// The 60-bit tier's tables for a transform of n points, from the prime's cache, as handles.
pub fn dyn_ntt_table64<Q: NTTPrime64>(n: usize) -> DynNTTTwidles64<Q> {
    debug_assert!(size_parts64(n.max(1)).is_some(), "{n} points are no transform's");
    let core = 1 << n.max(1).trailing_zeros();
    let odd = n.max(1) / core;
    let found = Q::cache().read().unwrap_or_else(|e| e.into_inner()).handles(odd, core);
    if let Some(tw) = found {
        return tw;
    }
    let mut cache = Q::cache().write().unwrap_or_else(|e| e.into_inner());
    for block in 0..odd {
        cache.ensure(core_kind(odd, frequency(odd, block)), core);
    }
    cache.handles(odd, core).unwrap()
}
