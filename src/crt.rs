//! The CRT over the primes a product ran on: a coefficient's residues to its three limbs.
use super::field::{
    by_arch, typed, Flag, Off, On, Kernel64, Lanes, Lanes64, MAX_LANES64, mod_mul32, mod_mul64, mod_pow32, mod_pow64, Modulus, mul_wide64, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL, NTT_POOL_CNT, NTT_PRIMES64, on_lanes64, Red, Reduce, Shoup, shoup64, shoup_on, size_parts, size_parts64, splat2,
};
use super::size::{pow2_192, NttSizes, NTT_MAX_PRIMES, NTT_MIN_PRIMES};
use core::marker::PhantomData;

pub struct CRT32 {
    // inv[i][j]: prime i inverted mod prime j; odd[j][i]: odd part i inverted mod prime j.
    inv: [[u32; NTT_POOL_CNT]; NTT_POOL_CNT],
    odd: [[u32; NTT_ODD_PARTS.len()]; NTT_POOL_CNT],
}

impl CRT32 {
    const fn new() -> Self {
        let mut inv = [[0; NTT_POOL_CNT]; NTT_POOL_CNT];
        let mut i = 0;
        while i < NTT_POOL_CNT {
            let mut j = 0;
            while j < NTT_POOL_CNT {
                if i != j {
                    let p = NTT_POOL[j];
                    inv[i][j] = mod_pow32(NTT_POOL[i], p as u64 - 2, p);
                }
                j += 1;
            }
            i += 1;
        }
        let mut odd = [[0; NTT_ODD_PARTS.len()]; NTT_POOL_CNT];
        let mut j = 0;
        while j < NTT_POOL_CNT {
            let mut i = 0;
            while i < NTT_ODD_PARTS.len() {
                odd[j][i] = mod_pow32(NTT_ODD_PARTS[i] as u32, NTT_POOL[j] as u64 - 2, NTT_POOL[j]);
                i += 1;
            }
            j += 1;
        }
        CRT32 { inv, odd }
    }

    // Residue j is the coefficient times n_j / 2^32.
    pub fn scaled(&self, sizes: &NttSizes) -> ScaledCrt32 {
        self.scaled_by(sizes, 1)
    }

    // Residues times n_j / 2^(32 deg): after `deg` pointwise products.
    pub(crate) fn scaled_by(&self, sizes: &NttSizes, deg: u32) -> ScaledCrt32 {
        let cnt = sizes.cnt;
        assert!((NTT_MIN_PRIMES..=NTT_MAX_PRIMES).contains(&cnt));
        let mut p = [0; NTT_MAX_PRIMES];
        let mut k = [[Shoup { w: 0, wp: 0 }; NTT_MAX_PRIMES]; NTT_MAX_PRIMES];
        for j in 0..cnt {
            p[j] = NTT_POOL[sizes.primes[j]];
            let mut run = 1;
            for i in (0..j).rev() {
                run = mod_mul32(run, self.inv[sizes.primes[i]][sizes.primes[j]], p[j]);
                k[j][i] = Shoup::new(run, p[j]);
            }
            let parts = size_parts(sizes.sizes[j]).filter(|&(_, twos)| twos <= 32);
            let (part, twos) = parts.expect("not a transform's size");
            let shift = pow2_mod32(32 * deg as i64 - twos as i64, p[j]);
            let scale = mod_mul32(shift, self.odd[sizes.primes[j]][part], p[j]);
            k[j][j] = Shoup::new(mod_mul32(run, scale, p[j]), p[j]);
        }
        ScaledCrt32 {
            cnt,
            p,
            k,
            bias: [0; NTT_MAX_PRIMES],
            offset: [0; 3],
            #[cfg(any(target_pointer_width = "64", test))]
            wide: wide_products(&p),
            #[cfg(any(not(target_pointer_width = "64"), test))]
            words: word_products(&p, cnt),
        }
    }
}

#[inline(always)]
fn sub192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let (l0, b0) = a[0].overflowing_sub(b[0]);
    let (l1, b1) = a[1].overflowing_sub(b[1]);
    let (l1, b1x) = l1.overflowing_sub(b0 as u64);
    let l2 = a[2].wrapping_sub(b[2]).wrapping_sub((b1 | b1x) as u64);
    [l0, l1, l2]
}

// 2^e mod p, e of either sign.
pub(crate) const fn pow2_mod32(e: i64, p: u32) -> u32 {
    if e >= 0 {
        mod_pow32(2, e as u64, p)
    } else {
        mod_pow32(p / 2 + 1, e.unsigned_abs(), p)
    }
}

pub(crate) const fn pow2_mod64(e: i64, p: u64) -> u64 {
    if e >= 0 {
        mod_pow64(2, e as u64, p)
    } else {
        mod_pow64(p / 2 + 1, e.unsigned_abs(), p)
    }
}

// Where each coefficient's limbs go. Outputs are separate slices so stores cannot alias.
pub(crate) trait Sink {
    // SAFETY: the outputs hold coefficient t.
    unsafe fn put(&mut self, t: usize, limbs: [u64; 3], out: [*mut u64; 3]);
    #[cfg(target_pointer_width = "64")]
    #[inline(always)]
    unsafe fn put8(&mut self, t: usize, l0: [u64; 8], l1: [u64; 8], l2: [u64; 8], out: [*mut u64; 3]) {
        let mut i = 0;
        while i < 8 {
            self.put(t + i, [l0[i], l1[i], l2[i]], out);
            i += 1;
        }
    }
}

pub(crate) struct Split;

impl Sink for Split {
    #[inline(always)]
    unsafe fn put(&mut self, t: usize, [l0, l1, l2]: [u64; 3], [lo, mid, hi]: [*mut u64; 3]) {
        *lo.add(t) = l0;
        *mid.add(t) = l1;
        *hi.add(t) = l2;
    }
    #[cfg(target_pointer_width = "64")]
    #[inline(always)]
    unsafe fn put8(&mut self, t: usize, l0: [u64; 8], l1: [u64; 8], l2: [u64; 8], [lo, mid, hi]: [*mut u64; 3]) {
        core::ptr::copy_nonoverlapping(l0.as_ptr(), lo.add(t), 8);
        core::ptr::copy_nonoverlapping(l1.as_ptr(), mid.add(t), 8);
        core::ptr::copy_nonoverlapping(l2.as_ptr(), hi.add(t), 8);
    }
}

// Carried into a product's limbs at out[t]: `next` and `after` are owed to the next two limbs. A
// coefficient's top limb is under 2^51, so `after` stays a word.
#[derive(Default)]
pub(crate) struct Carry {
    next: u64,
    after: u64,
}

impl Sink for Carry {
    #[inline(always)]
    unsafe fn put(&mut self, t: usize, limbs: [u64; 3], [out, _, _]: [*mut u64; 3]) {
        *out.add(t) = self.step(limbs);
    }
}

impl Carry {
    #[inline(always)]
    pub(crate) fn step(&mut self, [l0, l1, l2]: [u64; 3]) -> u64 {
        let (limb, carry) = self.next.overflowing_add(l0);
        let owed = self.after as u128 + l1 as u128 + carry as u128;
        debug_assert!(l2 < u64::MAX);
        (self.next, self.after) = (owed as u64, l2 + (owed >> 64) as u64);
        limb
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn top(&self) -> u64 {
        debug_assert!(self.after == 0, "a product carried past its limbs");
        self.next
    }

    // What is owed past the last limb, low first.
    pub(crate) fn tail(&self) -> [u64; 3] {
        [self.next, self.after, 0]
    }
}

// Carried into `out[t]` for 1D overlap-add chunking: when `O::ON`, adds the existing limb at
// `out[t]` into the carry before storing; when `O::OFF`, overwrites `out[t]` directly without
// reading it. Kept separate from `Carry` so `Direct` keeps zero overhead and zero runtime flags.
pub(crate) struct AddCarry<O: Flag> {
    next: u64,
    after: u64,
    _overlap: PhantomData<O>,
}

impl<O: Flag> Default for AddCarry<O> {
    #[inline(always)]
    fn default() -> Self {
        AddCarry { next: 0, after: 0, _overlap: PhantomData }
    }
}

impl<O: Flag> AddCarry<O> {
    #[inline(always)]
    pub(crate) fn into_overlap<O2: Flag>(self) -> AddCarry<O2> {
        AddCarry { next: self.next, after: self.after, _overlap: PhantomData }
    }

    #[inline(always)]
    pub(crate) fn top(&self) -> u64 {
        debug_assert!(self.after == 0, "a chunked product carried past its limbs");
        self.next
    }

    #[inline(always)]
    pub(crate) fn tail(&self) -> [u64; 3] {
        [self.next, self.after, 0]
    }

    #[inline(always)]
    fn step(&mut self, existing: u64, [l0, l1, l2]: [u64; 3]) -> u64 {
        if O::ON {
            let (sum0, c0) = self.next.overflowing_add(l0);
            let (limb, c1) = sum0.overflowing_add(existing);
            let owed = self.after as u128 + l1 as u128 + c0 as u128 + c1 as u128;
            debug_assert!(l2 < u64::MAX);
            (self.next, self.after) = (owed as u64, l2 + (owed >> 64) as u64);
            limb
        } else {
            let (limb, carry) = self.next.overflowing_add(l0);
            let owed = self.after as u128 + l1 as u128 + carry as u128;
            debug_assert!(l2 < u64::MAX);
            (self.next, self.after) = (owed as u64, l2 + (owed >> 64) as u64);
            limb
        }
    }
}

impl<O: Flag> Sink for AddCarry<O> {
    #[inline(always)]
    unsafe fn put(&mut self, t: usize, limbs: [u64; 3], [out, _, _]: [*mut u64; 3]) {
        let slot = out.add(t);
        let existing = if O::ON { *slot } else { 0 };
        *slot = self.step(existing, limbs);
    }
}

// p0 p1 and p0 p1 p2 p3 as (low, high).
#[cfg(any(target_pointer_width = "64", test))]
fn wide_products(p: &[u32; NTT_MAX_PRIMES]) -> (u64, (u64, u64)) {
    let two = p[0] as u128 * p[1] as u128;
    let four = two * (p[2] as u128 * p[3] as u128);
    (two as u64, (four as u64, (four >> 64) as u64))
}

// At [j], the product of the primes before j in 32-bit words.
#[cfg(any(not(target_pointer_width = "64"), test, feature = "wgpu"))]
fn word_products(p: &[u32; NTT_MAX_PRIMES], cnt: usize) -> [[u32; 5]; NTT_MAX_PRIMES] {
    let mut words = [[0u32; 5]; NTT_MAX_PRIMES];
    let mut prod = [1u32, 0, 0, 0, 0, 0];
    for j in 0..cnt {
        words[j].copy_from_slice(&prod[..5]);
        let mut carry = 0u64;
        for word in prod.iter_mut() {
            let t = *word as u64 * p[j] as u64 + carry;
            *word = t as u32;
            carry = t >> 32;
        }
    }
    words
}

// Garner's digits multiplied out: x_j = r_j k[j][j] - sum x_i k[j][i], the sizes and 2^32 folded in.
pub struct ScaledCrt32 {
    cnt: usize,
    p: [u32; NTT_MAX_PRIMES],
    k: [[Shoup; NTT_MAX_PRIMES]; NTT_MAX_PRIMES],
    // Signed: 2^bits as each digit's term takes it, and 2^bits itself.
    bias: [u32; NTT_MAX_PRIMES],
    offset: [u64; 3],
    #[cfg(any(target_pointer_width = "64", test))]
    wide: (u64, (u64, u64)),
    #[cfg(any(not(target_pointer_width = "64"), test))]
    words: [[u32; 5]; NTT_MAX_PRIMES],
}

// Digits in [0, p_j) from residues in [0, 4p_j).
#[inline(always)]
fn digits<const K: usize, G: Flag>(crt: &ScaledCrt32, r: [u32; K]) -> [u32; K] {
    let mut x = r;
    let mut j = 0;
    while j < K {
        let m = Modulus::<u32>::of(crt.p[j]);
        let own = crt.k[j][j];
        let mut digit = Red::mul_wide(r[j], own.w, own.wp, &m);
        if G::ON {
            digit = Red::fold(Red::add(digit, crt.bias[j], &m), &m);
        }
        let mut i = 0;
        while i < j {
            let k = crt.k[j][i];
            digit = Red::fold(Red::sub_mul(digit, x[i], k.w, k.wp, &m), &m);
            i += 1;
        }
        x[j] = digit.min(digit.wrapping_sub(m.p));
        j += 1;
    }
    x
}

// Limbs from digit pairs, with 64x64 -> 128 multiplies.
#[cfg(any(target_pointer_width = "64", test))]
#[inline(always)]
pub(crate) fn assemble_wide<const K: usize>(crt: &ScaledCrt32, x: [u32; K]) -> [u64; 3] {
    let p = &crt.p;
    let d0 = x[0] as u64 + x[1] as u64 * p[0] as u64;
    let d1 = x[2] as u64 + x[3] as u64 * p[2] as u64;
    let d2 = if K == 6 {
        x[4] as u64 + x[5] as u64 * p[4] as u64
    } else {
        x[4] as u64
    };
    let (two, four) = crt.wide;
    let mid = d1 as u128 * two as u128;
    let (top_lo, top_hi) = (d2 as u128 * four.0 as u128, d2 as u128 * four.1 as u128);
    let sum01 = d0 as u128 + mid + top_lo;
    let hi12 = (sum01 >> 64) + top_hi;
    [sum01 as u64, hi12 as u64, (hi12 >> 64) as u64]
}

// The same in 32-bit words, carries run once.
#[cfg(any(not(target_pointer_width = "64"), test))]
#[inline(always)]
pub(crate) fn assemble_words<const K: usize>(crt: &ScaledCrt32, x: [u32; K]) -> [u64; 3] {
    const LOW: u64 = 0xffff_ffff;
    let (mut lo, mut hi) = ([0u64; 6], [0u64; 6]);
    lo[0] = x[0] as u64;
    let mut j = 1;
    while j < K {
        let mut t = 0;
        while t < j {
            let prod = x[j] as u64 * crt.words[j][t] as u64;
            lo[t] += prod & LOW;
            hi[t] += prod >> 32;
            t += 1;
        }
        j += 1;
    }
    let mut word = [0u64; 6];
    let mut carry = 0;
    let mut t = 0;
    while t < 6 {
        let sum = lo[t] + if t > 0 { hi[t - 1] } else { 0 } + carry;
        word[t] = sum & LOW;
        carry = sum >> 32;
        t += 1;
    }
    [word[0] | word[1] << 32, word[2] | word[3] << 32, word[4] | word[5] << 32]
}

#[inline(always)]
pub(crate) fn assemble<const K: usize>(crt: &ScaledCrt32, x: [u32; K]) -> [u64; 3] {
    #[cfg(target_pointer_width = "64")]
    {
        assemble_wide(crt, x)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        assemble_words(crt, x)
    }
}

// A block size as a type: as a variable stride it cost 11%.
use super::Tuning;

// 64-byte aligned so every prime's block starts on a cache line (and every SIMD lane width).
#[repr(C, align(64))]
pub(crate) struct Aligned<const N: usize>([u32; N]);

pub(crate) trait Block {
    const N: usize;
    type Buf;
}
pub(crate) struct Blk<const N: usize>;
impl<const N: usize> Block for Blk<N> {
    const N: usize = N;
    type Buf = Aligned<N>;
}

// Digit J over a block, coefficient t's digit i at `digit[i B::N + t]`.
#[inline(always)]
unsafe fn digit_range<V: Lanes, B: Block, G: Flag, const J: usize>(crt: &ScaledCrt32, res: *const u32, digit: *mut u32, (from, to): (usize, usize)) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::of(crt.p[J]);
    let own = crt.k[J][J];
    let bias = V::splat(crt.bias[J]);
    let mut at = from;
    while at < to {
        let mut acc = Red::mul_wide(V::load(res.add(at)), V::splat(own.w), V::splat(own.wp), &m);
        if G::ON {
            acc = Red::fold(Red::add(acc, bias, &m), &m);
        }
        let mut i = 0;
        while i < J {
            let (k, x) = (crt.k[J][i], V::load(digit.add(i * B::N + at)));
            acc = Red::fold(Red::sub_mul(acc, x, V::splat(k.w), V::splat(k.wp), &m), &m);
            i += 1;
        }
        acc.vmin(acc.vsub(m.p)).store(digit.add(J * B::N + at));
        at += V::N;
    }
}

#[cold]
#[inline(never)]
unsafe fn digit_tail<B: Block, G: Flag, const J: usize>(crt: &ScaledCrt32, res: *const u32, digit: *mut u32, whole: usize, cnt: usize) {
    digit_range::<u32, B, G, J>(crt, res, digit, (whole, cnt));
}

#[inline(always)]
unsafe fn digit_block<V: Lanes, B: Block, G: Flag, const J: usize>(crt: &ScaledCrt32, res: *const u32, digit: *mut u32, cnt: usize) {
    let whole = cnt - cnt % V::N;
    digit_range::<V, B, G, J>(crt, res, digit, (0, whole));
    if whole < cnt {
        digit_tail::<B, G, J>(crt, res, digit, whole, cnt);
    }
}

#[cold]
#[inline(never)]
unsafe fn assemble_tail<B: Block, G: Flag, S: Sink, const K: usize>(
    crt: &ScaledCrt32,
    block: *const u32,
    from: usize,
    cnt: usize,
    at: usize,
    out: [*mut u64; 3],
    sink: &mut S,
) {
    let mut t = from;
    while t < cnt {
        let mut x = [0u32; K];
        let mut j = 0;
        while j < K {
            x[j] = *block.add(j * B::N + t);
            j += 1;
        }
        let limbs = assemble::<K>(crt, x);
        sink.put(at + t, if G::ON { sub192(limbs, crt.offset) } else { limbs }, out);
        t += 1;
    }
}

#[inline(always)]
unsafe fn crt_on<V: Lanes, B: Block, G: Flag, S: Sink, const K: usize>(
    crt: &ScaledCrt32,
    res: &[&[u32]],
    len: usize,
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
    sink: &mut S,
) {
    let out = [lo.as_mut_ptr(), mid.as_mut_ptr(), hi.as_mut_ptr()];
    // Every entry read is written in the same block; stack space is sized to `B::N` (`K * B::N * 4` bytes).
    const {
        assert!(core::mem::size_of::<B::Buf>() == B::N * core::mem::size_of::<u32>());
        assert!(core::mem::align_of::<B::Buf>() >= core::mem::align_of::<u32>());
    }
    let mut digit = core::mem::MaybeUninit::<[B::Buf; K]>::uninit();
    let block = digit.as_mut_ptr().cast::<u32>();
    let mut at = 0;
    while at < len {
        let cnt = (len - at).min(B::N);
        digit_block::<V, B, G, 0>(crt, res[0].as_ptr().add(at), block, cnt);
        digit_block::<V, B, G, 1>(crt, res[1].as_ptr().add(at), block, cnt);
        digit_block::<V, B, G, 2>(crt, res[2].as_ptr().add(at), block, cnt);
        digit_block::<V, B, G, 3>(crt, res[3].as_ptr().add(at), block, cnt);
        digit_block::<V, B, G, 4>(crt, res[4].as_ptr().add(at), block, cnt);
        if K == 6 {
            digit_block::<V, B, G, 5>(crt, res[5].as_ptr().add(at), block, cnt);
        }
        #[cfg(target_pointer_width = "64")]
        if V::WIDE_CRT {
            let whole = cnt & !7;
            let mut t = 0;
            while t < whole {
                let (l0, l1, l2) = V::assemble_wide8::<K>(&crt.p, crt.wide.0, crt.wide.1, crt.offset, G::ON, block, B::N, t);
                sink.put8(at + t, l0, l1, l2, out);
                t += 8;
            }
            if whole < cnt {
                assemble_tail::<B, G, S, K>(crt, block, whole, cnt, at, out, sink);
            }
        } else {
            let mut t = 0;
            while t < cnt {
                let mut x = [0u32; K];
                let mut j = 0;
                while j < K {
                    x[j] = *block.add(j * B::N + t);
                    j += 1;
                }
                let limbs = assemble::<K>(crt, x);
                sink.put(at + t, if G::ON { sub192(limbs, crt.offset) } else { limbs }, out);
                t += 1;
            }
        }
        #[cfg(not(target_pointer_width = "64"))]
        {
            let mut t = 0;
            while t < cnt {
                let mut x = [0u32; K];
                let mut j = 0;
                while j < K {
                    x[j] = *block.add(j * B::N + t);
                    j += 1;
                }
                let limbs = assemble::<K>(crt, x);
                sink.put(at + t, if G::ON { sub192(limbs, crt.offset) } else { limbs }, out);
                t += 1;
            }
        }
        at += cnt;
    }
}

#[inline(always)]
unsafe fn crt_any_on<V: Lanes, B: Block, G: Flag, S: Sink>(
    crt: &ScaledCrt32,
    res: &[&[u32]],
    len: usize,
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
    sink: &mut S,
) {
    match crt.cnt {
        5 => crt_on::<V, B, G, S, 5>(crt, res, len, lo, mid, hi, sink),
        _ => crt_on::<V, B, G, S, 6>(crt, res, len, lo, mid, hi, sink),
    }
}

by_arch!(#[inline(never)] fn crt_any<B: Block, G: Flag, S: Sink>(crt: &ScaledCrt32, res: &[&[u32]], len: usize, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], sink: &mut S) => crt_any_on);

impl ScaledCrt32 {
    // Coefficients under 2^bits either side of zero, left as 192-bit two's complement: 2^bits is added
    // through each digit's term and taken off the limbs.
    pub(crate) fn signed(mut self, bits: u32) -> ScaledCrt32 {
        self.offset = pow2_192(bits).expect("a signed bound under 2^191");
        for j in 0..self.cnt {
            let p = self.p[j];
            let before = if j == 0 { 1 } else { self.k[j][0].w };
            self.bias[j] = mod_mul32(pow2_mod32(bits as i64, p), before, p);
        }
        self
    }

    pub(crate) fn is_signed(&self) -> bool {
        self.offset != [0; 3]
    }

    /// Every coefficient's limbs into `lo`, `mid`, `hi` from the primes' convolutions (`res[j]` is
    /// prime j's), `tuning.crt_block()` coefficients at a time.
    pub fn crt(&self, res: &[&[u32]], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], tuning: &Tuning) {
        assert!(mid.len() == lo.len() && hi.len() == lo.len());
        self.crt_into(res, lo.len(), [lo, mid, hi], &mut Split, tuning)
    }

    pub(crate) fn crt_into<S: Sink>(&self, res: &[&[u32]], len: usize, [lo, mid, hi]: [&mut [u64]; 3], sink: &mut S, tuning: &Tuning) {
        assert!(res.len() == self.cnt);
        assert!(res.iter().all(|r| r.len() >= len));
        typed!(G = self.is_signed() => self.crt_block::<G, S>(res, len, [lo, mid, hi], sink, tuning))
    }

    fn crt_block<G: Flag, S: Sink>(&self, res: &[&[u32]], len: usize, [lo, mid, hi]: [&mut [u64]; 3], sink: &mut S, tuning: &Tuning) {
        match tuning.crt_block {
            64 => crt_any::<Blk<64>, G, S>(self, res, len, lo, mid, hi, sink),
            128 => crt_any::<Blk<128>, G, S>(self, res, len, lo, mid, hi, sink),
            256 => crt_any::<Blk<256>, G, S>(self, res, len, lo, mid, hi, sink),
            512 => crt_any::<Blk<512>, G, S>(self, res, len, lo, mid, hi, sink),
            _ => crt_any::<Blk<1024>, G, S>(self, res, len, lo, mid, hi, sink),
        }
    }

    /// A coefficient's three limbs, low first, from its residues, each anywhere in [0, 4p).
    #[inline(always)]
    pub fn limbs(&self, r: &[u32]) -> [u64; 3] {
        assert!(r.len() == self.cnt);
        typed!(G = self.is_signed() => {
            let limbs = match self.cnt {
                5 => {
                    let r: [u32; 5] = r.try_into().unwrap();
                    assemble(self, digits::<5, G>(self, r))
                }
                _ => {
                    let r: [u32; 6] = r.try_into().unwrap();
                    assemble(self, digits::<6, G>(self, r))
                }
            };
            if G::ON { sub192(limbs, self.offset) } else { limbs }
        })
    }
}

// Layout of `device_words`: prime j at [j], k[j][i] at [CRT_K + j(j+1)/2 + i] with its second word at
// CRT_K_SHOUP, the primes before j at [CRT_PRODUCTS + 5j], bias at [CRT_BIAS + j], 2^bits at
// [CRT_OFFSET + t].
#[cfg(feature = "wgpu")]
pub(crate) const CRT_K: usize = NTT_MAX_PRIMES;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_K_SHOUP: usize = CRT_K + NTT_MAX_PRIMES * (NTT_MAX_PRIMES + 1) / 2;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_PRODUCTS: usize = CRT_K_SHOUP + NTT_MAX_PRIMES * (NTT_MAX_PRIMES + 1) / 2;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_BIAS: usize = CRT_PRODUCTS + 5 * NTT_MAX_PRIMES;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_OFFSET: usize = CRT_BIAS + NTT_MAX_PRIMES;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_DEVICE_WORDS: usize = (CRT_OFFSET + 6).next_multiple_of(4);

#[cfg(feature = "wgpu")]
impl ScaledCrt32 {
    pub(crate) fn device_words(&self) -> [u32; CRT_DEVICE_WORDS] {
        let mut c = [0u32; CRT_DEVICE_WORDS];
        let words = word_products(&self.p, self.cnt);
        for j in 0..self.cnt {
            c[j] = self.p[j];
            let tri = j * (j + 1) / 2;
            for i in 0..=j {
                c[CRT_K + tri + i] = self.k[j][i].w;
                c[CRT_K_SHOUP + tri + i] = super::field::shoup_pre(self.k[j][i].w, self.p[j]);
            }
            c[CRT_PRODUCTS + 5 * j..CRT_PRODUCTS + 5 * j + 5].copy_from_slice(&words[j]);
            c[CRT_BIAS + j] = self.bias[j];
        }
        for (t, limb) in self.offset.iter().enumerate() {
            c[CRT_OFFSET + 2 * t] = *limb as u32;
            c[CRT_OFFSET + 2 * t + 1] = (limb >> 32) as u32;
        }
        c
    }

    pub(crate) fn primes(&self) -> usize {
        self.cnt
    }
}

pub static CRT32: CRT32 = CRT32::new();

/// The 60-bit tier's CRT, over its three primes: a coefficient's residues to its three limbs.
pub struct CRT64 {
    inv: [[u64; 3]; 3],
    odd: [[u64; NTT_ODD_PARTS64.len()]; 3],
}

impl CRT64 {
    const fn new() -> Self {
        let p = NTT_PRIMES64;
        let mut inv = [[0; 3]; 3];
        let mut odd = [[0; NTT_ODD_PARTS64.len()]; 3];
        let mut j = 0;
        while j < 3 {
            let mut i = 0;
            while i < 3 {
                if i != j {
                    inv[i][j] = mod_pow64(p[i], p[j] - 2, p[j]);
                }
                i += 1;
            }
            let mut i = 0;
            while i < NTT_ODD_PARTS64.len() {
                odd[j][i] = mod_pow64(NTT_ODD_PARTS64[i] as u64, p[j] - 2, p[j]);
                i += 1;
            }
            j += 1;
        }
        CRT64 { inv, odd }
    }

    /// The CRT for `ntt_convolution64`'s residues: each prime's is its coefficient times n over
    /// 2^64.
    pub fn scaled(&self, n: usize) -> ScaledCrt64 {
        self.scaled_by(n, 1)
    }

    // Residues times n / 2^(64 deg).
    pub(crate) fn scaled_by(&self, n: usize, deg: u32) -> ScaledCrt64 {
        let parts = size_parts64(n).filter(|&(_, twos)| twos < 64);
        let (part, twos) = parts.expect("not a transform's size");
        let p = NTT_PRIMES64;
        let mut k = [[[0; 2]; 3]; 3];
        for j in 0..3 {
            let mont = |x: u64| [x, shoup64(x, p[j])];
            let mut run = 1;
            for i in (0..j).rev() {
                run = mod_mul64(run, self.inv[i][j], p[j]);
                k[j][i] = mont(run);
            }
            let shift = pow2_mod64(64 * deg as i64 - twos as i64, p[j]);
            let scale = mod_mul64(shift, self.odd[j][part], p[j]);
            k[j][j] = mont(mod_mul64(run, scale, p[j]));
        }
        let two = p[0] as u128 * p[1] as u128;
        ScaledCrt64 { k, two: (two as u64, (two >> 64) as u64), bias: [0; 3], offset: [0; 3] }
    }
}

/// Garner's digits as `ScaledCrt32` has them, over three primes: six multiplies by a constant.
pub struct ScaledCrt64 {
    k: [[[u64; 2]; 3]; 3],
    two: (u64, u64),
    bias: [u64; 3],
    offset: [u64; 3],
}

impl ScaledCrt64 {
    pub(crate) fn signed(mut self, bits: u32) -> ScaledCrt64 {
        self.offset = pow2_192(bits).expect("a signed bound under 2^191");
        for (j, (bias, &p)) in self.bias.iter_mut().zip(&NTT_PRIMES64).enumerate() {
            let before = if j == 0 { 1 } else { self.k[j][0][0] };
            *bias = mod_mul64(pow2_mod64(bits as i64, p), before, p);
        }
        self
    }

    pub(crate) fn is_signed(&self) -> bool {
        self.offset != [0; 3]
    }

    // Digits from any 64-bit residues, lazy until each is brought under its prime.
    #[inline(always)]
    fn digits<V: Lanes64, G: Flag>(&self, r: [V; 3]) -> [V; 3] {
        let (p, k) = (NTT_PRIMES64, &self.k);
        let [p0, p1, p2] = [V::splat(p[0]), V::splat(p[1]), V::splat(p[2])];
        let (twice0, twice1, twice2, four1, four2) = (V::splat(2 * p[0]), V::splat(2 * p[1]), V::splat(2 * p[2]), V::splat(4 * p[1]), V::splat(4 * p[2]));
        let x0 = shoup_on(r[0], splat2(k[0][0]), p0);
        let x0 = if G::ON { x0.vadd(V::splat(self.bias[0])).under(twice0) } else { x0 };
        let x0 = x0.under(p0);
        let x1 = shoup_on(r[1], splat2(k[1][1]), p1).vadd(twice1).vsub(shoup_on(x0, splat2(k[1][0]), p1));
        let x1 = if G::ON { x1.vadd(V::splat(self.bias[1])).under(four1) } else { x1 };
        let x1 = x1.under(twice1).under(p1);
        let x2 = shoup_on(r[2], splat2(k[2][2]), p2).vadd(four2);
        let x2 = x2.vsub(shoup_on(x0, splat2(k[2][0]), p2)).vsub(shoup_on(x1, splat2(k[2][1]), p2));
        let x2 = if G::ON { x2.vadd(V::splat(self.bias[2])) } else { x2 };
        [x0, x1, x2.under(four2).under(twice2).under(p2)]
    }

    // x0 + x1 p0 is under 2^120, x2 (p0 p1) under 2^180.
    #[inline(always)]
    fn assemble(&self, [x0, x1, x2]: [u64; 3]) -> [u64; 3] {
        let low = x0 as u128 + mul_wide64(x1, NTT_PRIMES64[0]);
        let (top_lo, top_hi) = (mul_wide64(x2, self.two.0), mul_wide64(x2, self.two.1));
        let sum01 = low + top_lo;
        let hi12 = (sum01 >> 64) + top_hi;
        [sum01 as u64, hi12 as u64, (hi12 >> 64) as u64]
    }

    /// Its constants as a GPU's CRT takes them (`gpu.rs`, `crt_kernel64`): `k[j][i]` with their second
    /// words, and p0 p1's low and high limbs.
    #[cfg(feature = "wgpu")]
    pub(crate) fn parts(&self) -> ([[[u64; 2]; 3]; 3], (u64, u64)) {
        (self.k, self.two)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn signed_parts(&self) -> Option<([u64; 3], [u64; 3])> {
        self.is_signed().then_some((self.bias, self.offset))
    }

    /// A coefficient's three limbs, low first, from its residues, each any 64-bit value.
    #[inline(always)]
    pub fn limbs(&self, r: [u64; 3]) -> [u64; 3] {
        if self.is_signed() {
            sub192(self.assemble(self.digits::<u64, On>(r)), self.offset)
        } else {
            self.assemble(self.digits::<u64, Off>(r))
        }
    }

    /// Every coefficient's limbs into `lo`, `mid`, `hi` from the three primes' convolutions, in the
    /// build's lanes.
    pub fn crt(&self, res: [&[u64]; 3], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) {
        assert!(mid.len() == lo.len() && hi.len() == lo.len());
        self.crt_into(res, lo.len(), [lo, mid, hi], &mut Split)
    }

    pub(crate) fn crt_into<S: Sink>(&self, res: [&[u64]; 3], len: usize, out: [&mut [u64]; 3], sink: &mut S) {
        assert!(res.iter().all(|r| r.len() >= len));
        typed!(G = self.is_signed() => on_lanes64::<(), _>(Crt64Kernel::<S, G> { crt: self, res, len, out, sink, _bias: PhantomData }))
    }
}

// Digits a vector at a time from four lanes, limbs a word at a time.
struct Crt64Kernel<'a, S, G> {
    crt: &'a ScaledCrt64,
    res: [&'a [u64]; 3],
    len: usize,
    out: [&'a mut [u64]; 3],
    sink: &'a mut S,
    _bias: PhantomData<G>,
}

impl<S: Sink, G: Flag> Kernel64<()> for Crt64Kernel<'_, S, G> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let Self { crt, res, len, out, sink, .. } = self;
        let (out, mut t) = (out.map(|o| o.as_mut_ptr()), 0);
        if V::N >= 4 {
            let mut digits = [[0u64; MAX_LANES64]; 3];
            while t + V::N <= len {
                let r = [V::load(res[0].as_ptr().add(t)), V::load(res[1].as_ptr().add(t)), V::load(res[2].as_ptr().add(t))];
                let x = crt.digits::<V, G>(r);
                for k in 0..3 {
                    x[k].store(digits[k].as_mut_ptr());
                }
                // By index: iterators change the x86-64 code, untimed there.
                #[allow(clippy::needless_range_loop)]
                for j in 0..V::N {
                    let limbs = crt.assemble([digits[0][j], digits[1][j], digits[2][j]]);
                    sink.put(t + j, if G::ON { sub192(limbs, crt.offset) } else { limbs }, out);
                }
                t += V::N;
            }
        }
        // Slices cut to `len` so no index is checked.
        let [r0, r1, r2] = res.map(|r| &r[..len]);
        for t in t..len {
            let limbs = crt.assemble(crt.digits::<u64, G>([r0[t], r1[t], r2[t]]));
            sink.put(t, if G::ON { sub192(limbs, crt.offset) } else { limbs }, out);
        }
    }
}

pub static CRT64: CRT64 = CRT64::new();
