//! The CRT over the primes a product ran on: a coefficient's residues to its three limbs.
use super::field::{
    by_arch, Kernel64, Lanes, Lanes64, MAX_LANES64, mod_mul32, mod_mul64, mod_pow32, mod_pow64, Modulus, mul_wide64, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL, NTT_POOL_CNT, NTT_PRIMES64, on_lanes64, Red, Reduce, Shoup, shoup64, shoup_on, size_parts, size_parts64, splat2,
};
use super::size::{NttSizes, NTT_MAX_PRIMES, NTT_MIN_PRIMES};

pub struct CRT32 {
    // inv[i][j]: the pool's prime i, inverted mod its prime j.
    inv: [[u32; NTT_POOL_CNT]; NTT_POOL_CNT],
    // odd[j][i]: a size's odd part `NTT_ODD_PARTS[i]`, inverted mod the pool's prime j.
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

    // The CRT for a convolution's residues: prime j's is its coefficient times n_j over 2^32. Five
    // or six primes.
    pub fn scaled(&self, sizes: &NttSizes) -> ScaledCrt32 {
        let cnt = sizes.cnt;
        assert!((NTT_MIN_PRIMES..=NTT_MAX_PRIMES).contains(&cnt));
        let mut p = [0; NTT_MAX_PRIMES];
        let mut k = [[Shoup { w: 0, wp: 0 }; NTT_MAX_PRIMES]; NTT_MAX_PRIMES];
        for j in 0..cnt {
            p[j] = NTT_POOL[sizes.primes[j]];
            // The primes from i to j - 1, inverted mod p: from i = j - 1 down.
            let mut run = 1;
            for i in (0..j).rev() {
                run = mod_mul32(run, self.inv[sizes.primes[i]][sizes.primes[j]], p[j]);
                k[j][i] = Shoup::new(run, p[j]);
            }
            // The residue's own: every prime before it inverted, and 2^32 over its size (a shift
            // and the odd part's constant).
            let parts = size_parts(sizes.sizes[j]).filter(|&(_, twos)| twos <= 32);
            let (part, twos) = parts.expect("not a transform's size");
            let shift = ((1u64 << (32 - twos)) % p[j] as u64) as u32;
            let scale = mod_mul32(shift, self.odd[sizes.primes[j]][part], p[j]);
            k[j][j] = Shoup::new(mod_mul32(run, scale, p[j]), p[j]);
        }
        ScaledCrt32 {
            cnt,
            p,
            k,
            #[cfg(any(target_pointer_width = "64", test))]
            wide: wide_products(&p),
            #[cfg(any(not(target_pointer_width = "64"), test))]
            words: word_products(&p, cnt),
        }
    }
}

// p0 p1, under 2^60, and p0 p1 p2 p3, under 2^120, as its low limb and its high.
#[cfg(any(target_pointer_width = "64", test))]
fn wide_products(p: &[u32; NTT_MAX_PRIMES]) -> (u64, (u64, u64)) {
    let two = p[0] as u128 * p[1] as u128;
    let four = two * (p[2] as u128 * p[3] as u128);
    (two as u64, (four as u64, (four >> 64) as u64))
}

// At [j], the product of the primes before j, in 32-bit words, low first.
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

// Garner's digits of a coefficient, c = x0 + x1 p0 + x2 p0 p1 + ..., multiplied out: x_j = r_j
// k[j][j] - x_0 k[j][0] - ... - x_(j-1) k[j][j-1], the sizes and the 2^32 in the constants.
pub struct ScaledCrt32 {
    cnt: usize,
    p: [u32; NTT_MAX_PRIMES],
    k: [[Shoup; NTT_MAX_PRIMES]; NTT_MAX_PRIMES],
    // The primes' products the limbs are made with, by the target's word; the tests hold both
    // forms.
    #[cfg(any(target_pointer_width = "64", test))]
    wide: (u64, (u64, u64)),
    #[cfg(any(not(target_pointer_width = "64"), test))]
    words: [[u32; 5]; NTT_MAX_PRIMES],
}

// One coefficient's K digits, digit j in [0, p_j), from residues anywhere in [0, 4p_j).
#[inline(always)]
fn digits<const K: usize>(crt: &ScaledCrt32, r: [u32; K]) -> [u32; K] {
    let mut x = r;
    let mut j = 0;
    while j < K {
        let m = Modulus::<u32>::of(crt.p[j]);
        let own = crt.k[j][j];
        let mut digit = Red::mul_wide(r[j], own.w, own.wp, &m);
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

// A coefficient's limbs from its digits in pairs: d0 = x0 + x1 p0, d1 = x2 + x3 p2, d2 = x4 + x5
// p4, c = d0 + d1 (p0 p1) + d2 (p0 p1 p2 p3). For a 64 by 64 multiply with both halves.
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
    let c0 = d0 as u128 + (mid as u64) as u128 + (top_lo as u64) as u128;
    let c1 = (c0 >> 64) + (mid >> 64) + (top_lo >> 64) + (top_hi as u64) as u128;
    let c2 = (c1 >> 64) + (top_hi >> 64);
    [c0 as u64, c1 as u64, c2 as u64]
}

// The same with no product wider than 64 bits: c = x0 + x1 M1 + x2 M2 + ..., M_j in 32-bit words,
// each product's halves summed by column and the carries run once.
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

// The coefficients whose digits are worked out before their limbs: a tuning's `crt_block`, a
// constant of each kernel (as a variable stride it cost 11% of the CRT).
use super::Tuning;

pub(crate) trait Block {
    const N: usize;
}
pub(crate) struct Blk<const N: usize>;
impl<const N: usize> Block for Blk<N> {
    const N: usize = N;
}
// The most a block holds: what the stack has room for.
const BLOCK_MOST: usize = 1024;

// Digit J of the coefficients [from, to) of a block, a digit at a time so a pass holds only its J +
// 1 constants. Coefficient t's digit i is at `digit[i B::N + t]`.
#[inline(always)]
unsafe fn digit_range<V: Lanes, B: Block, const J: usize>(
    crt: &ScaledCrt32,
    res: *const u32,
    digit: *mut u32,
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::of(crt.p[J]);
    let own = crt.k[J][J];
    let mut at = from;
    while at < to {
        // Kept narrow as its terms come off, then brought under p.
        let mut acc = Red::mul_wide(V::load(res.add(at)), V::splat(own.w), V::splat(own.wp), &m);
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

// In lanes while whole vectors go, then a coefficient at a time.
#[inline(always)]
unsafe fn digit_block<V: Lanes, B: Block, const J: usize>(
    crt: &ScaledCrt32,
    res: *const u32,
    digit: *mut u32,
    cnt: usize,
) {
    let whole = cnt - cnt % V::N;
    digit_range::<V, B, J>(crt, res, digit, (0, whole));
    digit_range::<u32, B, J>(crt, res, digit, (whole, cnt));
}

// A block of coefficients at a time: each digit over the block, then each coefficient's limbs.
#[inline(always)]
unsafe fn crt_on<V: Lanes, B: Block, const K: usize>(
    crt: &ScaledCrt32,
    res: &[&[u32]],
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
) {
    let len = lo.len();
    // Not filled first: every entry read was written in the same block. Reached by pointer only.
    debug_assert!(B::N <= BLOCK_MOST);
    let mut digit = std::mem::MaybeUninit::<[[u32; BLOCK_MOST]; K]>::uninit();
    let block = digit.as_mut_ptr() as *mut u32;
    let mut at = 0;
    while at < len {
        let cnt = (len - at).min(B::N);
        digit_block::<V, B, 0>(crt, res[0].as_ptr().add(at), block, cnt);
        digit_block::<V, B, 1>(crt, res[1].as_ptr().add(at), block, cnt);
        digit_block::<V, B, 2>(crt, res[2].as_ptr().add(at), block, cnt);
        digit_block::<V, B, 3>(crt, res[3].as_ptr().add(at), block, cnt);
        digit_block::<V, B, 4>(crt, res[4].as_ptr().add(at), block, cnt);
        if K == 6 {
            digit_block::<V, B, 5>(crt, res[5].as_ptr().add(at), block, cnt);
        }
        let mut t = 0;
        while t < cnt {
            let mut x = [0u32; K];
            let mut j = 0;
            while j < K {
                x[j] = *block.add(j * B::N + t);
                j += 1;
            }
            let [l0, l1, l2] = assemble::<K>(crt, x);
            *lo.get_unchecked_mut(at + t) = l0;
            *mid.get_unchecked_mut(at + t) = l1;
            *hi.get_unchecked_mut(at + t) = l2;
            t += 1;
        }
        at += cnt;
    }
}

#[inline(always)]
unsafe fn crt_any_on<V: Lanes, B: Block>(
    crt: &ScaledCrt32,
    res: &[&[u32]],
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
) {
    match crt.cnt {
        5 => crt_on::<V, B, 5>(crt, res, lo, mid, hi),
        _ => crt_on::<V, B, 6>(crt, res, lo, mid, hi),
    }
}

by_arch!(fn crt_any<B: Block>(crt: &ScaledCrt32, res: &[&[u32]], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) => crt_any_on);

impl ScaledCrt32 {
    /// Every coefficient's limbs into `lo`, `mid`, `hi` from the primes' convolutions (`res[j]` is
    /// prime j's), `tuning.crt_block()` coefficients at a time.
    pub fn crt(&self, res: &[&[u32]], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], tuning: &Tuning) {
        assert!(res.len() == self.cnt);
        assert!(mid.len() == lo.len() && hi.len() == lo.len());
        assert!(res.iter().all(|r| r.len() >= lo.len()));
        // The sizes `Tuning::with_crt_block` leaves.
        match tuning.crt_block {
            64 => crt_any::<Blk<64>>(self, res, lo, mid, hi),
            128 => crt_any::<Blk<128>>(self, res, lo, mid, hi),
            256 => crt_any::<Blk<256>>(self, res, lo, mid, hi),
            512 => crt_any::<Blk<512>>(self, res, lo, mid, hi),
            _ => crt_any::<Blk<1024>>(self, res, lo, mid, hi),
        }
    }

    /// A coefficient's three limbs, low first, from its residues, each anywhere in [0, 4p).
    #[inline(always)]
    pub fn limbs(&self, r: &[u32]) -> [u64; 3] {
        assert!(r.len() == self.cnt);
        match self.cnt {
            5 => {
                let r: [u32; 5] = r.try_into().unwrap();
                assemble(self, digits(self, r))
            }
            _ => {
                let r: [u32; 6] = r.try_into().unwrap();
                assemble(self, digits(self, r))
            }
        }
    }
}

// What the GPU's CRT takes (`gpu.wgsl`'s `Crt`), in one block of words: prime j at [j], `k[j][i]` at
// [6 + j (j + 1) / 2 + i] with its second word for Shoup's multiply 21 further on (this target's
// policy may hold the rounded one), and the product of the primes before j in 32-bit words at [48 +
// 5 j + t].
// Where `ScaledCrt32::device_words` lays out its parts, which the device's CRT reads by (`gpu.rs`):
// prime j at [j], k[j][i] at [CRT_K + j (j + 1) / 2 + i], its second word at [CRT_K_SHOUP + j (j + 1)
// / 2 + i], and the product of the primes before j, five words, at [CRT_PRODUCTS + 5 j].
#[cfg(feature = "wgpu")]
pub(crate) const CRT_K: usize = NTT_MAX_PRIMES;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_K_SHOUP: usize = CRT_K + NTT_MAX_PRIMES * (NTT_MAX_PRIMES + 1) / 2;
#[cfg(feature = "wgpu")]
pub(crate) const CRT_PRODUCTS: usize = CRT_K_SHOUP + NTT_MAX_PRIMES * (NTT_MAX_PRIMES + 1) / 2;

#[cfg(feature = "wgpu")]
impl ScaledCrt32 {
    // Padded to whole vec4s, as the device's uniform holds them.
    pub(crate) fn device_words(&self) -> [u32; 80] {
        let mut c = [0u32; 80];
        let words = word_products(&self.p, self.cnt);
        for j in 0..self.cnt {
            c[j] = self.p[j];
            let tri = j * (j + 1) / 2;
            for i in 0..=j {
                c[CRT_K + tri + i] = self.k[j][i].w;
                c[CRT_K_SHOUP + tri + i] = super::field::shoup_pre(self.k[j][i].w, self.p[j]);
            }
            c[CRT_PRODUCTS + 5 * j..CRT_PRODUCTS + 5 * j + 5].copy_from_slice(&words[j]);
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
    // inv[i][j]: prime i, inverted mod prime j.
    inv: [[u64; 3]; 3],
    // odd[j][i]: a size's odd part `NTT_ODD_PARTS64[i]`, inverted mod prime j.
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
        let parts = size_parts64(n).filter(|&(_, twos)| twos < 64);
        let (part, twos) = parts.expect("not a transform's size");
        let p = NTT_PRIMES64;
        let mut k = [[[0; 2]; 3]; 3];
        for j in 0..3 {
            // With its second word, for Shoup's multiply.
            let mont = |x: u64| [x, shoup64(x, p[j])];
            // The primes from i to j - 1, inverted mod prime j: from i = j - 1 down.
            let mut run = 1;
            for i in (0..j).rev() {
                run = mod_mul64(run, self.inv[i][j], p[j]);
                k[j][i] = mont(run);
            }
            // The residue's own: those, and 2^64 over the size.
            let shift = ((1u128 << (64 - twos)) % p[j] as u128) as u64;
            let scale = mod_mul64(shift, self.odd[j][part], p[j]);
            k[j][j] = mont(mod_mul64(run, scale, p[j]));
        }
        let two = p[0] as u128 * p[1] as u128;
        ScaledCrt64 { k, two: (two as u64, (two >> 64) as u64) }
    }
}

/// Garner's digits as `ScaledCrt32` has them, over three primes: six multiplies by a constant.
pub struct ScaledCrt64 {
    k: [[[u64; 2]; 3]; 3],
    // p0 p1, its low limb and its high.
    two: (u64, u64),
}

impl ScaledCrt64 {
    // A coefficient's three digits from any 64-bit residues, in whichever lanes: lazy until each is
    // brought under its prime.
    #[inline(always)]
    fn digits<V: Lanes64>(&self, r: [V; 3]) -> [V; 3] {
        let (p, k) = (NTT_PRIMES64, &self.k);
        let [p0, p1, p2] = [V::splat(p[0]), V::splat(p[1]), V::splat(p[2])];
        let (twice1, twice2, four2) = (V::splat(2 * p[1]), V::splat(2 * p[2]), V::splat(4 * p[2]));
        let x0 = shoup_on(r[0], splat2(k[0][0]), p0).under(p0);
        let x1 = shoup_on(r[1], splat2(k[1][1]), p1).vadd(twice1).vsub(shoup_on(x0, splat2(k[1][0]), p1));
        let x1 = x1.under(twice1).under(p1);
        let x2 = shoup_on(r[2], splat2(k[2][2]), p2).vadd(four2);
        let x2 = x2.vsub(shoup_on(x0, splat2(k[2][0]), p2)).vsub(shoup_on(x1, splat2(k[2][1]), p2));
        [x0, x1, x2.under(four2).under(twice2).under(p2)]
    }

    // A coefficient's limbs from its digits: x0 + x1 p0 is under 2^120, x2 (p0 p1) under 2^180.
    #[inline(always)]
    fn assemble(&self, [x0, x1, x2]: [u64; 3]) -> [u64; 3] {
        let low = x0 as u128 + mul_wide64(x1, NTT_PRIMES64[0]);
        let (top_lo, top_hi) = (mul_wide64(x2, self.two.0), mul_wide64(x2, self.two.1));
        let c0 = (low as u64) as u128 + (top_lo as u64) as u128;
        let c1 = (c0 >> 64) + (low >> 64) + (top_lo >> 64) + (top_hi as u64) as u128;
        let c2 = (c1 >> 64) + (top_hi >> 64);
        [c0 as u64, c1 as u64, c2 as u64]
    }

    /// Its constants as a GPU's CRT takes them (`gpu.rs`, `crt_kernel64`): k[j][i] with their second
    /// words, and p0 p1's low and high limbs.
    #[cfg(feature = "wgpu")]
    pub(crate) fn parts(&self) -> ([[[u64; 2]; 3]; 3], (u64, u64)) {
        (self.k, self.two)
    }

    /// A coefficient's three limbs, low first, from its residues, each any 64-bit value.
    #[inline(always)]
    pub fn limbs(&self, r: [u64; 3]) -> [u64; 3] {
        self.assemble(self.digits::<u64>(r))
    }

    /// Every coefficient's limbs into `lo`, `mid`, `hi` from the three primes' convolutions, in at
    /// most `tuning.lanes64()` lanes.
    pub fn crt(&self, res: [&[u64]; 3], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64], tuning: &Tuning) {
        assert!(mid.len() == lo.len() && hi.len() == lo.len());
        assert!(res.iter().all(|r| r.len() >= lo.len()));
        on_lanes64::<(), _>(Crt64Kernel { crt: self, res, limbs: [lo, mid, hi] }, tuning.lanes64);
    }
}

// The CRT over a stretch: the digits a vector at a time from four lanes up, each coefficient's
// limbs a word at a time (sums with carries).
struct Crt64Kernel<'a> {
    crt: &'a ScaledCrt64,
    res: [&'a [u64]; 3],
    limbs: [&'a mut [u64]; 3],
}

impl Kernel64<()> for Crt64Kernel<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let Self { crt, res, limbs: [lo, mid, hi] } = self;
        let (len, mut t) = (lo.len(), 0);
        if V::N >= 4 {
            let mut digits = [[0u64; MAX_LANES64]; 3];
            while t + V::N <= len {
                let r = [V::load(res[0].as_ptr().add(t)), V::load(res[1].as_ptr().add(t)), V::load(res[2].as_ptr().add(t))];
                let x = crt.digits::<V>(r);
                for k in 0..3 {
                    x[k].store(digits[k].as_mut_ptr());
                }
                for j in 0..V::N {
                    [lo[t + j], mid[t + j], hi[t + j]] = crt.assemble([digits[0][j], digits[1][j], digits[2][j]]);
                }
                t += V::N;
            }
        }
        // Every slice at the limbs' length, so no index is checked a coefficient.
        let ([r0, r1, r2], mid, hi) = (res.map(|r| &r[..len]), &mut mid[..len], &mut hi[..len]);
        for t in t..len {
            [lo[t], mid[t], hi[t]] = crt.limbs([r0[t], r1[t], r2[t]]);
        }
    }
}

pub static CRT64: CRT64 = CRT64::new();
