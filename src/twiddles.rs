//! Twiddle tables: each stage's root powers with their second words, in the order the stage reads
//! them. The core's layers are one table for every length, at `[h + j]` w^j for w a primitive 2h-th
//! root. Backward is forward's transpose on the same tables: there is no inverse table.
use super::field::{
    as_points, by_arch, factor, mod_mul32, mod_mul64, mul_shoup, mul_shoup64, root64, rounded_from, shoup_of64, shoup_pre,
    shoup_under, size_parts, size_parts64, with_ntt_prime, Lanes, Montgomery, NTTPrime32, NTTPrime64, NTTPrimeFn, Red, Reduce,
    Q1, Q2, Q3,
};
// The process's caches': a cache a prime, in a build with `std` alone.
#[cfg(feature = "std")]
use super::field::{ntt_pool, ntt_primes64, NTT_ODD_PARTS};
use super::size::{NttSizes, NTT_MAX_PRIMES};
use super::transform::{frequency, ntt_radix, under};
use super::{join, split_budget_raw, Tuning};
#[cfg(feature = "std")]
use std::collections::BTreeMap;
use core::marker::PhantomData;
#[cfg(feature = "std")]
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
    // Leg i's w^(i j) for j under len / radix, i in 1..radix: every w, then every w'.
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]);

    // The core: at `[h + j]`, w^j for w a primitive 2h-th root. Every w, then every w'.
    fn core(&self) -> (&[u32], &[u32]);
}

const fn root<P: NTTPrime32>(len: usize) -> u32 {
    let parts = size_parts(len);
    debug_assert!(parts.is_some() && (P::P as usize - 1).is_multiple_of(len));
    let (part, twos) = match parts {
        Some(parts) => parts,
        None => (0, 0),
    };
    Montgomery::<P>::ROOTS[part][twos]
}

pub(crate) fn valid_size32<P: NTTPrime32>(n: usize) -> bool {
    size_parts(n).is_some() && (P::P as usize - 1).is_multiple_of(n)
}

pub(crate) fn valid_size64<Q: NTTPrime64>(n: usize) -> bool {
    size_parts64(n).is_some() && (Q::P - 1).is_multiple_of(n as u64)
}

pub(crate) fn validate_ntt32<P: NTTPrime32>(n: usize, tw: &impl NTTTwidles32<P>) {
    assert!(valid_size32::<P>(n), "{} has no transform of {n} points", P::P);
    let (outer, core) = stages(n);
    let (w, wp) = tw.core();
    assert!(
        w.len() >= core && wp.len() >= core,
        "a 30-bit twiddle table core of ({}, {}) is too short for {n} points (core {core})",
        w.len(),
        wp.len()
    );
    for (radix, len) in outer {
        if radix != 0 {
            let (sw, swp) = tw.stage(radix, len);
            let need = legs(radix, len);
            assert!(
                sw.len() >= need && swp.len() >= need,
                "a radix-{radix} stage table of ({}, {}) is too short for {len} points (need {need})",
                sw.len(),
                swp.len()
            );
        }
    }
}

pub(crate) fn validate_ntt64<Q: NTTPrime64>(n: usize, tw: &impl NTTTwidles64<Q>, leaf: Option<usize>) {
    assert!(valid_size64::<Q>(n), "{} has no transform of {n} points", Q::P);
    let core = 1usize << n.trailing_zeros();
    let odd = n / core;
    assert!(
        tw.blocks() == odd,
        "a 60-bit twiddle table of {} blocks does not match {n} points ({odd} blocks)",
        tw.blocks()
    );
    for block in 0..odd {
        let have = tw.core(block).len();
        assert!(
            have >= core || leaf.is_some_and(|leaf| tw.leaves(block).is_some_and(|leaves| leaves.covers(core, have, leaf))),
            "a 60-bit twiddle table core of {have} roots is too short for {n} points (core {core})"
        );
    }
}

/// The primitive n-th root of one that `ntt32` mod P goes by. Panics where P has no transform of
/// `n` points.
pub fn ntt_root32<P: NTTPrime32>(n: usize) -> u32 {
    assert!(valid_size32::<P>(n), "{} has no transform of {n} points", P::P);
    root::<P>(n)
}

/// The same for a prime of the 60-bit tier (`ntt64`).
pub fn ntt_root64<Q: NTTPrime64>(n: usize) -> u64 {
    assert!(valid_size64::<Q>(n), "{} has no transform of {n} points", Q::P);
    root64::<Q>(1, n as u64)
}

// dst[i] = src[i] c under p, for src under p.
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

// Second words without division: with F = floor(2^62 / p), floor(4w F / 2^32) is floor(w 2^32 / p) or
// one less. The rounded policy's is half that, rounded up.
#[inline(always)]
pub(crate) unsafe fn factors_on<V: Lanes, R: Reduce, P: NTTPrime32>(w: &[u32], wp: &mut [u32]) {
    debug_assert!(w.len() == wp.len());
    let whole = if V::FACTORS_IN_LANES { w.len() - w.len() % V::N } else { 0 };
    {
        let p = V::splat(P::P);
        let f_low = V::splat(((1u64 << 62) / P::P as u64) as u32);
        let per_p = V::splat((1u64 << 32).div_ceil(P::P as u64) as u32);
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
                floor = floor.vadd(V::splat(1)).shr1();
            }
            floor.store(wp.as_mut_ptr().add(i));
            i += V::N;
        }
    }
    for (wp, &w) in wp[whole..].iter_mut().zip(&w[whole..]) {
        *wp = factor_of::<R, P>(w);
    }
}

#[inline(always)]
pub(crate) fn factor_of<R: Reduce, P: NTTPrime32>(w: u32) -> u32 {
    let q = ((w as u64 * ((1u64 << 62) / P::P as u64)) >> 30) as u32;
    let left = 0u32.wrapping_sub(q.wrapping_mul(P::P));
    let floor = q + (left >= P::P) as u32;
    if R::ROUNDED {
        rounded_from(floor)
    } else {
        floor
    }
}

by_arch!(pub(crate) fn scale<P: NTTPrime32>(src: &[u32], dst: &mut [u32], c: u32) => scale_on);
by_arch!(pub(crate) fn factors<R: Reduce, P: NTTPrime32>(w: &[u32], wp: &mut [u32]) => factors_on);

// w[j] = base^j with its second word, by doubling.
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

// Leg i's powers at [(i - 1) m, i m), m = len / radix.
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

// The core past its first `have` entries: layer h is the first h powers of a primitive 2h-th root, at
// [h, 2h).
fn fill_core32<P: NTTPrime32>(have: usize, w: &mut [u32], wp: &mut [u32]) {
    let len = w.len();
    debug_assert!(len.is_power_of_two() && wp.len() == len);
    debug_assert!(have == 0 || have.is_power_of_two());
    if have == 0 {
        (w[0], wp[0]) = (1, factor(1, P::P));
    }
    let mut h = have.max(1);
    while h < len {
        powers::<P>(root::<P>(2 * h), &mut w[h..2 * h], &mut wp[h..2 * h]);
        h *= 2;
    }
}

pub(crate) fn legs(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

pub(crate) const MAX_STAGES32: usize = 3;

// A transform's outer stages, outermost first ((radix, length), radix 0 for none), and its core's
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

pub struct SliceNTTTwidles<'t, P: NTTPrime32> {
    // Each outer stage's w and w', then the core's.
    tw: &'t [u32],
    // Each outer stage's (radix, length, place in `tw`); the core's (place, length).
    outer: [(usize, usize, usize); MAX_STAGES32],
    core: (usize, usize),
    _phantom: PhantomData<P>,
}

impl<'t, P: NTTPrime32> SliceNTTTwidles<'t, P> {
    pub fn build(buf: &'t mut [u64]) -> Self {
        let n = buf.len();
        assert!(valid_size32::<P>(n), "{} has no transform of {n} points", P::P);
        let tw = as_points(buf);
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

impl<'t, P: NTTPrime32> SliceNTTTwidles<'t, P> {
    pub(crate) fn untyped(&self) -> LentTables32<'t> {
        LentTables32 { tw: self.tw, outer: self.outer, core: self.core }
    }

    pub(crate) fn typed(lent: LentTables32<'t>) -> Self {
        SliceNTTTwidles { tw: lent.tw, outer: lent.outer, core: lent.core, _phantom: PhantomData }
    }
}

// A prime's lent tables without its type.
#[derive(Clone, Copy)]
pub(crate) struct LentTables32<'t> {
    tw: &'t [u32],
    outer: [(usize, usize, usize); MAX_STAGES32],
    core: (usize, usize),
}

// A plan's pool primes' tables, built in `tables`: a prime after another where it is, side by side on
// the pool (`tuning.pool_budget`, as `placed` hands it).
pub(crate) fn lend32<'t>(sizes: &NttSizes, tables: &'t mut [u64], tuning: &Tuning) -> [LentTables32<'t>; NTT_MAX_PRIMES] {
    assert!(tables.len() >= sizes.points(), "a plan's tables take {} words and were lent {}", sizes.points(), tables.len());
    let mut lent = [LentTables32 { tw: &[], outer: [(0, 0, 0); MAX_STAGES32], core: (0, 0) }; NTT_MAX_PRIMES];
    build32(sizes.primes(), sizes.sizes(), &mut tables[..sizes.points()], &mut lent[..sizes.cnt], tuning.pool_budget);
    lent
}

// These primes' tables one after another in `tables`, into `lent`: in turn, or halved across `budget`.
fn build32<'t>(primes: &[usize], sizes: &[usize], mut tables: &'t mut [u64], lent: &mut [LentTables32<'t>], budget: usize) {
    if primes.len() == 1 || budget <= 1 {
        for ((&prime, &n), slot) in primes.iter().zip(sizes).zip(lent.iter_mut()) {
            let (buf, rest) = tables.split_at_mut(n);
            *slot = with_ntt_prime(prime, Build { buf });
            tables = rest;
        }
        return;
    }
    #[cfg(test)]
    joined(0);
    let half = primes.len() / 2;
    let (first, last) = tables.split_at_mut(sizes[..half].iter().sum());
    let (lent_first, lent_last) = lent.split_at_mut(half);
    let (b_left, b_right) = split_budget_raw(budget, half, primes.len() - half);
    join(
        move || build32(&primes[..half], &sizes[..half], first, lent_first, b_left),
        move || build32(&primes[half..], &sizes[half..], last, lent_last, b_right),
    );
}

struct Build<'t> {
    buf: &'t mut [u64],
}

impl<'t> NTTPrimeFn for Build<'t> {
    type Out = LentTables32<'t>;
    fn call<P: NTTPrime32>(self) -> LentTables32<'t> {
        SliceNTTTwidles::<P>::build(self.buf).untyped()
    }
}

// `body` with `tw` a pool prime's tables: lent ones, or the process's.
macro_rules! with_tables32 {
    ($p:ty, $lent:expr, $n:expr, |$tw:ident| $body:expr) => {
        match $lent {
            Some(lent) => {
                let $tw = &$crate::twiddles::SliceNTTTwidles::<$p>::typed(lent);
                $body
            }
            #[cfg(feature = "std")]
            None => {
                let $tw = &$crate::twiddles::dyn_ntt_table32::<$p>($n);
                $body
            }
            #[cfg(not(feature = "std"))]
            None => unreachable!("a plan without lent tables in a build without `std`"),
        }
    };
}
pub(crate) use with_tables32;

// `body` with `tw` a 60-bit prime's tables: lent ones (whole, whatever `leaf_roots64`), short ones from
// `leaf_roots64`, or the process's.
macro_rules! with_tables64 {
    ($q:ty, $lent:expr, $n:expr, $t:expr, |$tw:ident| $body:expr) => {{
        let (n, t): (usize, &$crate::Tuning) = ($n, $t);
        match $lent {
            Some(lent) => {
                let $tw = &$crate::twiddles::SliceNTTTwidles64::<$q>::typed(lent);
                $body
            }
            #[cfg(feature = "std")]
            None if $crate::reaches(t.leaf_roots64, 1 << n.trailing_zeros()) => {
                let $tw = &$crate::twiddles::short_ntt_table64::<$q>(n, t.leaf64);
                $body
            }
            #[cfg(feature = "std")]
            None => {
                let $tw = &$crate::twiddles::dyn_ntt_table64::<$q>(n);
                $body
            }
            #[cfg(not(feature = "std"))]
            None => {
                let _ = (n, t);
                unreachable!("a plan without lent tables in a build without `std`")
            }
        }
    }};
}
pub(crate) use with_tables64;

// A plan's lent tables, of its tier. The pool's are the larger (a prime's stages each have a table);
// a box for them would be an allocation, which lent tables are there to do without.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Lent<'t> {
    Pool([LentTables32<'t>; NTT_MAX_PRIMES]),
    Wide([LentTables64<'t>; 3]),
}

impl<'t> Lent<'t> {
    // The pool's primes' tables; a 60-bit plan has none of these.
    pub(crate) fn pool(&self) -> &[LentTables32<'t>] {
        match self {
            Lent::Pool(tables) => tables,
            Lent::Wide(_) => unreachable!("a plan on the pool's primes was lent the 60-bit tier's tables"),
        }
    }

    // The j-th 60-bit prime's tables.
    pub(crate) fn wide(&self, j: usize) -> LentTables64<'t> {
        match self {
            Lent::Wide(tables) => tables[j],
            Lent::Pool(_) => unreachable!("a plan on the 60-bit primes was lent the pool's tables"),
        }
    }
}

// How often this thread has taken tables from the process's caches: a plan on lent tables never does.
#[cfg(test)]
thread_local! {
    pub(crate) static CACHE_FETCHES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

// The joins this thread has made building lent tables: between primes, between a prime's blocks, and
// inside a block's table.
#[cfg(test)]
thread_local! {
    pub(crate) static TABLE_JOINS: core::cell::Cell<[usize; 3]> = const { core::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
fn joined(kind: usize) {
    TABLE_JOINS.with(|joins| {
        let mut made = joins.get();
        made[kind] += 1;
        joins.set(made);
    });
}

impl core::fmt::Debug for LentTables32<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "LentTables32 {{ {} words }}", self.tw.len() / 2)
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
        panic!("the table has no radix-{radix} stage of {len} points")
    }

    fn core(&self) -> (&[u32], &[u32]) {
        let (at, len) = self.core;
        self.tw[at..at + 2 * len].split_at(len)
    }
}

#[cfg(feature = "std")]
pub struct DynNTTTables32<P: NTTPrime32> {
    core: Option<Arc<Vec<u32>>>,
    // By odd part and twos: w then w'.
    stages: [[Option<Arc<Vec<u32>>>; 32]; NTT_ODD_PARTS.len() - 1],
    _phantom: PhantomData<P>,
}

#[cfg(feature = "std")]
fn stage_slot(len: usize) -> (usize, usize) {
    match size_parts(len) {
        Some((part, twos)) if part > 0 => (part - 1, twos),
        _ => unreachable!("no stage has {len} points"),
    }
}

#[cfg(feature = "std")]
impl<P: NTTPrime32> DynNTTTables32<P> {
    const fn new() -> Self {
        DynNTTTables32 { core: None, stages: [const { [const { None }; 32] }; NTT_ODD_PARTS.len() - 1], _phantom: PhantomData }
    }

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

#[cfg(feature = "std")]
type OuterTable32 = Option<((usize, usize), Arc<Vec<u32>>)>;

#[cfg(feature = "std")]
pub struct DynNTTTwidles32<P: NTTPrime32> {
    core: Arc<Vec<u32>>,
    outer: [OuterTable32; MAX_STAGES32],
    _phantom: PhantomData<P>,
}

#[cfg(feature = "std")]
impl<P: NTTPrime32> Clone for DynNTTTwidles32<P> {
    fn clone(&self) -> Self {
        DynNTTTwidles32 { core: Arc::clone(&self.core), outer: self.outer.clone(), _phantom: PhantomData }
    }
}

#[cfg(feature = "std")]
impl<P: NTTPrime32> NTTTwidles32<P> for DynNTTTwidles32<P> {}

#[cfg(feature = "std")]
impl<P: NTTPrime32> Tables32<P> for DynNTTTwidles32<P> {
    fn stage(&self, radix: usize, len: usize) -> (&[u32], &[u32]) {
        for (key, tw) in self.outer.iter().flatten() {
            if *key == (radix, len) {
                return tw.split_at(tw.len() / 2);
            }
        }
        panic!("the table has no radix-{radix} stage of {len} points")
    }

    fn core(&self) -> (&[u32], &[u32]) {
        self.core.split_at(self.core.len() / 2)
    }
}

#[cfg(feature = "std")]
pub type DynNTTCache32<P> = RwLock<DynNTTTables32<P>>;

#[cfg(feature = "std")]
macro_rules! pool_caches {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(pub static $cache: DynNTTCache32<super::field::$name> = RwLock::new(DynNTTTables32::new());)*
    };
}
#[cfg(feature = "std")]
ntt_pool!(pool_caches);

// A transform's tables from the prime's cache; what is missing is built under the write lock. No lock
// is held while a transform runs.
#[cfg(feature = "std")]
pub fn dyn_ntt_table32<P: NTTPrime32>(n: usize) -> DynNTTTwidles32<P> {
    assert!(valid_size32::<P>(n), "{} has no transform of {n} points", P::P);
    #[cfg(test)]
    CACHE_FETCHES.with(|fetches| fetches.set(fetches.get() + 1));
    let (outer, core) = stages(n);
    // A poisoned lock guards tables that are whole or absent.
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

// The 60-bit tier's tables: a block of m points is a polynomial mod z^m - c, split by c's roots. Outer
// stages' twiddles are constants; the core has a table per kind of block.

/// A 60-bit prime's tables for a transform (`dyn_ntt_table64`). Sealed, as the pool's are.
pub trait NTTTwidles64<Q: NTTPrime64>: Tables64<Q> {}

pub trait Tables64<Q: NTTPrime64>: Send + Sync {
    // How many odd-part core blocks this table holds.
    fn blocks(&self) -> usize;
    // At `[m + i]`, the root splitting block i of the layer with m blocks, with its second word.
    fn core(&self, block: usize) -> &[[u64; 2]];
    fn leaves(&self, _block: usize) -> Option<&LeafRoots64> {
        None
    }
}

// What leaves make their roots from where the table stops above them: each layer's first root
// (`spine`), each index bit's step (`steps`), and an untwisted leaf table (`unit`).
#[cfg(not(feature = "std"))]
pub enum LeafRoots64 {}

#[cfg(not(feature = "std"))]
impl LeafRoots64 {
    pub(crate) fn covers(&self, _core: usize, _have: usize, _leaf: usize) -> bool {
        match *self {}
    }
}

#[cfg(feature = "std")]
pub struct LeafRoots64 {
    spine: Vec<[u64; 2]>,
    steps: Vec<[u64; 2]>,
    unit: Arc<Vec<[u64; 2]>>,
}

#[cfg(feature = "std")]
impl LeafRoots64 {
    pub(crate) fn covers(&self, core: usize, have: usize, leaf: usize) -> bool {
        let need_kept = (core / leaf.max(1)).saturating_mul(64).clamp(64.min(core), core);
        self.spine.len() >= core.trailing_zeros() as usize
            && self.steps.len() >= (core.trailing_zeros() as usize).saturating_sub(1)
            && self.unit.len() >= leaf.min(core)
            && have >= need_kept
    }

    // Block i of the layer with m blocks as its own table: root (m + i) 2^d + j is the spine's at depth
    // d times the steps of i's bits, times `unit[2^d + j]`, each brought under p.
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

// A core's kind: its twist w_odd^freq as w_den^num in lowest terms, its cache key.
pub(crate) fn core_kind(odd: usize, freq: usize) -> (u64, u64) {
    let (mut a, mut b) = (freq, odd);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    ((freq / a) as u64, (odd / a) as u64)
}

// Each layer's first root, a 2^(d + 1)-th root of the twist: the deepest worked out, each above it its
// square.
#[cfg(feature = "std")]
pub(crate) fn layer_roots64<Q: NTTPrime64>(kind: (u64, u64), layers: u32) -> Vec<u64> {
    let mut roots = vec![0; layers as usize];
    layer_roots64_into::<Q>(kind, &mut roots);
    roots
}

// The same into `roots`, a layer each: no allocation, for tables built in lent memory.
fn layer_roots64_into<Q: NTTPrime64>((num, den): (u64, u64), roots: &mut [u64]) {
    let mut w = root64::<Q>(num, den << roots.len());
    for root in roots.iter_mut().rev() {
        *root = w;
        w = mod_mul64(w, w, Q::P);
    }
}

// The step of index bit t: the primitive 2^(t + 2)-th root.
#[cfg(feature = "std")]
pub(crate) fn core_steps64<Q: NTTPrime64>(bits: u32) -> Vec<[u64; 2]> {
    layer_roots64::<Q>((1, 2), bits).into_iter().map(shoup_of64::<Q>).collect()
}

// Root m + i from root m: times the step of each set bit of i, each under p.
#[inline]
pub(crate) fn times_steps64<Q: NTTPrime64>(mut w: u64, i: usize, steps: &[[u64; 2]]) -> u64 {
    let mut rest = i;
    while rest != 0 {
        w = under(mul_shoup64(w, steps[rest.trailing_zeros() as usize], Q::P), Q::P);
        rest &= rest - 1;
    }
    w
}

// A core table past its first `have` entries, for blocks twisted by w_den^num, roots in bit-reversed
// order.
#[cfg(feature = "std")]
pub(crate) fn fill_core64<Q: NTTPrime64>(kind: (u64, u64), have: usize, table: &mut [[u64; 2]]) {
    fill_core64_cut::<Q>(kind, have, table, usize::MAX, 1)
}

// The same on the pool: a table over `grain` roots with `budget > 1` has its top layer, half of it,
// made beside the layers under it (`usize::MAX` or `budget <= 1`: a layer after another, where it is).
fn fill_core64_cut<Q: NTTPrime64>(kind: (u64, u64), have: usize, table: &mut [[u64; 2]], grain: usize, budget: usize) {
    let len = table.len();
    debug_assert!(len.is_power_of_two() && (have == 0 || have.is_power_of_two()));
    // A root a layer and a step a bit, on the stack: a table has under 64 layers.
    let (layers, bits) = (len.trailing_zeros() as usize, len.trailing_zeros().saturating_sub(1) as usize);
    let (mut firsts, mut units, mut steps) = ([0u64; usize::BITS as usize], [0u64; usize::BITS as usize], [[0u64; 2]; usize::BITS as usize]);
    layer_roots64_into::<Q>(kind, &mut firsts[..layers]);
    layer_roots64_into::<Q>((1, 2), &mut units[..bits]);
    for (step, &unit) in steps.iter_mut().zip(&units[..bits]) {
        *step = shoup_of64::<Q>(unit);
    }
    let from = have.max(1);
    if budget > 1 && len > grain && from <= len / 2 {
        #[cfg(test)]
        joined(2);
        // The two are the same work: the layers under the top one are as many roots as it is.
        let (under_it, top) = table.split_at_mut(len / 2);
        join(|| fill_layer64::<Q>(firsts[top.len().trailing_zeros() as usize], &steps, top), || fill_layers64::<Q>(&firsts, &steps, from, under_it));
    } else {
        fill_layers64::<Q>(&firsts, &steps, from, table);
    }
}

// Layers `[m, 2m)` of a core table from m = `from` to its length, each from its first root.
#[inline]
fn fill_layers64<Q: NTTPrime64>(firsts: &[u64], steps: &[[u64; 2]], from: usize, table: &mut [[u64; 2]]) {
    let mut m = from;
    while m < table.len() {
        fill_layer64::<Q>(firsts[m.trailing_zeros() as usize], steps, &mut table[m..2 * m]);
        m *= 2;
    }
}

// A layer from its first root: each half is the one before it times a step.
// Stays scalar `u64`: `shoup_of64` needs a 64x64->128-bit high multiply, so scalar beats emulated
// SIMD on both AVX2 (1.65-1.71x faster) and wasm32 SIMD128 (1.39x faster).
#[inline]
fn fill_layer64<Q: NTTPrime64>(first: u64, steps: &[[u64; 2]], layer: &mut [[u64; 2]]) {
    layer[0] = shoup_of64::<Q>(first);
    let mut l = 1;
    while l < layer.len() {
        let step = steps[l.trailing_zeros() as usize];
        let (done, rest) = layer.split_at_mut(l);
        for (next, &[root, _]) in rest[..l].iter_mut().zip(done.iter()) {
            *next = shoup_of64::<Q>(under(mul_shoup64(root, step, Q::P), Q::P));
        }
        l *= 2;
    }
}

/// A 60-bit prime's tables for one transform, built in memory the caller lends: a table a block of
/// the core, each `core` roots, one after another (a transform of n points has n / core blocks, each
/// of its own twist, so n roots: two words a point).
pub struct SliceNTTTwidles64<'t, Q: NTTPrime64> {
    tw: &'t [[u64; 2]],
    core: usize,
    _phantom: PhantomData<Q>,
}

impl<'t, Q: NTTPrime64> SliceNTTTwidles64<'t, Q> {
    /// `buf` is two words a point of the transform.
    pub fn build(buf: &'t mut [u64]) -> Self {
        Self::build_cut(buf, usize::MAX, 1)
    }

    // The same with its blocks' tables side by side on the pool, cut while a run of them is over
    // `grain` roots and `budget > 1` (`usize::MAX` or `budget <= 1`: a block after another, where it is).
    pub(crate) fn build_cut(buf: &'t mut [u64], grain: usize, budget: usize) -> Self {
        let buf_len = buf.len();
        let (tw, odd_word) = buf.as_chunks_mut::<2>();
        let n = tw.len();
        assert!(odd_word.is_empty() && valid_size64::<Q>(n), "{} has no transform of {n} points (buffer length {buf_len})", Q::P);
        let core = 1usize << n.trailing_zeros();
        fill_blocks64::<Q>(n / core, 0, core, tw, grain, budget);
        Self { tw, core, _phantom: PhantomData }
    }

    pub(crate) fn untyped(&self) -> LentTables64<'t> {
        LentTables64 { tw: self.tw, core: self.core }
    }

    pub(crate) fn typed(lent: LentTables64<'t>) -> Self {
        SliceNTTTwidles64 { tw: lent.tw, core: lent.core, _phantom: PhantomData }
    }
}

impl<Q: NTTPrime64> NTTTwidles64<Q> for SliceNTTTwidles64<'_, Q> {}

impl<Q: NTTPrime64> Tables64<Q> for SliceNTTTwidles64<'_, Q> {
    fn blocks(&self) -> usize {
        self.tw.len() / self.core
    }

    fn core(&self, block: usize) -> &[[u64; 2]] {
        &self.tw[block * self.core..][..self.core]
    }
}

// A 60-bit prime's lent tables without its type.
#[derive(Clone, Copy)]
pub(crate) struct LentTables64<'t> {
    tw: &'t [[u64; 2]],
    core: usize,
}

impl core::fmt::Debug for LentTables64<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "LentTables64 {{ {} words }}", 2 * self.tw.len())
    }
}

// Blocks `from..` of a transform of `odd` blocks, a table of `core` roots each, one after another in
// `tables`: in turn, or each half on the pool while they are over `grain` roots and `budget > 1`,
// and then a table over `grain` roots in two (`fill_core64_cut`).
fn fill_blocks64<Q: NTTPrime64>(odd: usize, from: usize, core: usize, tables: &mut [[u64; 2]], grain: usize, budget: usize) {
    let blocks = tables.len() / core;
    if budget > 1 && blocks > 1 && tables.len() > grain {
        #[cfg(test)]
        joined(1);
        let half = blocks / 2;
        let (first, last) = tables.split_at_mut(half * core);
        let (b_left, b_right) = split_budget_raw(budget, half, blocks - half);
        join(
            || fill_blocks64::<Q>(odd, from, core, first, grain, b_left),
            || fill_blocks64::<Q>(odd, from + half, core, last, grain, b_right),
        );
        return;
    }
    for (block, table) in tables.chunks_exact_mut(core).enumerate() {
        // No pass reads the first entry (a root is at `[m + i]`, m at least 1): zero, as the cache's.
        table[0] = [0, 0];
        fill_core64_cut::<Q>(core_kind(odd, frequency(odd, from + block)), 0, table, grain, budget);
    }
}

// The three primes' tables for a transform of n points, built in `tables`, two words a point a prime: a
// prime after another where it is, side by side on the pool (`tuning.pool_budget`, as `placed` hands it),
// and there each prime's blocks side by side too and a block's table in two, cut as a light pass is.
pub(crate) fn lend64<'t>(n: usize, tables: &'t mut [u64], tuning: &Tuning) -> [LentTables64<'t>; 3] {
    assert!(tables.len() / 6 >= n, "a plan's tables take {} words and were lent {}", 6 * n, tables.len());
    let (t1, rest) = tables.split_at_mut(2 * n);
    let (t2, rest) = rest.split_at_mut(2 * n);
    let t3 = &mut rest[..2 * n];
    if !tuning.on_pool() {
        return [
            SliceNTTTwidles64::<Q1>::build(t1).untyped(),
            SliceNTTTwidles64::<Q2>::build(t2).untyped(),
            SliceNTTTwidles64::<Q3>::build(t3).untyped(),
        ];
    }
    #[cfg(test)]
    joined(0);
    let grain = tuning.cut_light.grain(n, true);
    let (b1, b23) = split_budget_raw(tuning.pool_budget, 1, 2);
    let (l1, (l2, l3)) = if b23 <= 1 {
        join(
            || SliceNTTTwidles64::<Q1>::build_cut(t1, grain, b1).untyped(),
            || {
                (
                    SliceNTTTwidles64::<Q2>::build_cut(t2, grain, 1).untyped(),
                    SliceNTTTwidles64::<Q3>::build_cut(t3, grain, 1).untyped(),
                )
            },
        )
    } else {
        let (b2, b3) = split_budget_raw(b23, 1, 1);
        join(
            || SliceNTTTwidles64::<Q1>::build_cut(t1, grain, b1).untyped(),
            || {
                join(
                    || SliceNTTTwidles64::<Q2>::build_cut(t2, grain, b2).untyped(),
                    || SliceNTTTwidles64::<Q3>::build_cut(t3, grain, b3).untyped(),
                )
            },
        )
    };
    [l1, l2, l3]
}

#[cfg(feature = "std")]
pub struct DynNTTTables64<Q: NTTPrime64> {
    cores: BTreeMap<(u64, u64), Arc<Vec<[u64; 2]>>>,
    _phantom: PhantomData<Q>,
}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> DynNTTTables64<Q> {
    const fn new() -> Self {
        DynNTTTables64 { cores: BTreeMap::new(), _phantom: PhantomData }
    }

    fn handles(&self, odd: usize, core: usize) -> Option<DynNTTTwidles64<Q>> {
        let table = |block| self.cores.get(&core_kind(odd, frequency(odd, block))).filter(|table| table.len() >= core).cloned();
        let cores = (0..odd).map(table).collect::<Option<Vec<_>>>()?;
        Some(DynNTTTwidles64 { cores, _phantom: PhantomData })
    }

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

#[cfg(feature = "std")]
pub struct DynNTTTwidles64<Q: NTTPrime64> {
    cores: Vec<Arc<Vec<[u64; 2]>>>,
    _phantom: PhantomData<Q>,
}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> Clone for DynNTTTwidles64<Q> {
    fn clone(&self) -> Self {
        DynNTTTwidles64 { cores: self.cores.clone(), _phantom: PhantomData }
    }
}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> NTTTwidles64<Q> for DynNTTTwidles64<Q> {}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> Tables64<Q> for DynNTTTwidles64<Q> {
    fn blocks(&self) -> usize {
        self.cores.len()
    }

    fn core(&self, block: usize) -> &[[u64; 2]] {
        &self.cores[block]
    }
}

#[cfg(feature = "std")]
pub type DynNTTCache64<Q> = RwLock<DynNTTTables64<Q>>;

#[cfg(feature = "std")]
macro_rules! caches64 {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(pub static $cache: DynNTTCache64<super::field::$name> = RwLock::new(DynNTTTables64::new());)*
    };
}
#[cfg(feature = "std")]
ntt_primes64!(caches64);

// 60-bit tables that stop a 64th of a leaf from the top (`Tuning::leaf_roots64`); leaves make the rest
// of their roots.
#[cfg(feature = "std")]
pub(crate) struct ShortNTTTwidles64<Q: NTTPrime64> {
    table: DynNTTTwidles64<Q>,
    kept: usize,
    leaves: Vec<LeafRoots64>,
}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> NTTTwidles64<Q> for ShortNTTTwidles64<Q> {}

#[cfg(feature = "std")]
impl<Q: NTTPrime64> Tables64<Q> for ShortNTTTwidles64<Q> {
    fn blocks(&self) -> usize {
        self.table.blocks()
    }

    // The cache's table may be longer: its front.
    fn core(&self, block: usize) -> &[[u64; 2]] {
        &self.table.core(block)[..self.kept]
    }
    fn leaves(&self, block: usize) -> Option<&LeafRoots64> {
        Some(&self.leaves[block])
    }
}

#[cfg(feature = "std")]
pub(crate) fn short_ntt_table64<Q: NTTPrime64>(n: usize, leaf: usize) -> ShortNTTTwidles64<Q> {
    let k = n.max(1).trailing_zeros();
    let (core, odd) = (1usize << k, n.max(1) >> k);
    // A pass above the leaves reads under 64 core / leaf roots, the core's top under 64.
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
#[cfg(feature = "std")]
pub fn dyn_ntt_table64<Q: NTTPrime64>(n: usize) -> DynNTTTwidles64<Q> {
    assert!(valid_size64::<Q>(n), "{} has no transform of {n} points", Q::P);
    #[cfg(test)]
    CACHE_FETCHES.with(|fetches| fetches.set(fetches.get() + 1));
    let core = 1 << n.trailing_zeros();
    let odd = n / core;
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
