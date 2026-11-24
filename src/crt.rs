//! The CRT over the primes a product ran on: a coefficient's residues to its three limbs.
use super::field::{
    by_arch, mod_mul, mod_pow, size_parts, Lanes, Modulus, Red, Reduce, Shoup, NTT_ODD_PARTS,
    NTT_POOL, NTT_POOL_CNT,
};
use super::size::{NttSizes, NTT_MAX_PRIMES, NTT_MIN_PRIMES};

pub struct CRT {
    // inv[i][j]: the pool's prime i, inverted mod its prime j.
    inv: [[u32; NTT_POOL_CNT]; NTT_POOL_CNT],
    // odd[j][i]: a size's odd part `NTT_ODD_PARTS[i]`, inverted mod the pool's prime j.
    odd: [[u32; NTT_ODD_PARTS.len()]; NTT_POOL_CNT],
}

impl CRT {
    const fn new() -> Self {
        let mut inv = [[0; NTT_POOL_CNT]; NTT_POOL_CNT];
        let mut i = 0;
        while i < NTT_POOL_CNT {
            let mut j = 0;
            while j < NTT_POOL_CNT {
                if i != j {
                    let p = NTT_POOL[j];
                    inv[i][j] = mod_pow(NTT_POOL[i], p as u64 - 2, p);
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
                odd[j][i] = mod_pow(NTT_ODD_PARTS[i] as u32, NTT_POOL[j] as u64 - 2, NTT_POOL[j]);
                i += 1;
            }
            j += 1;
        }
        CRT { inv, odd }
    }

    // The CRT for residues that carry their transforms' sizes: prime j's is its coefficient
    // times n_j over 2^32, as a convolution leaves it. Five or six primes.
    pub fn scaled(&self, sizes: &NttSizes) -> ScaledCrt {
        let cnt = sizes.cnt;
        assert!((NTT_MIN_PRIMES..=NTT_MAX_PRIMES).contains(&cnt));
        let mut p = [0; NTT_MAX_PRIMES];
        let mut k = [[Shoup { w: 0, wp: 0 }; NTT_MAX_PRIMES]; NTT_MAX_PRIMES];
        for j in 0..cnt {
            p[j] = NTT_POOL[sizes.primes[j]];
            // The primes from i to j - 1, inverted mod p: from i = j - 1 down.
            let mut run = 1;
            for i in (0..j).rev() {
                run = mod_mul(run, self.inv[sizes.primes[i]][sizes.primes[j]], p[j]);
                k[j][i] = Shoup::new(run, p[j]);
            }
            // The residue's own: every prime before it inverted, and 2^32 over its size, which
            // is 2^(32 - k) over the size's odd part: a shift and a constant, no inversion.
            let parts = size_parts(sizes.sizes[j]).filter(|&(_, twos)| twos <= 32);
            let (part, twos) = parts.expect("not a transform's size");
            let shift = ((1u64 << (32 - twos)) % p[j] as u64) as u32;
            let scale = mod_mul(shift, self.odd[sizes.primes[j]][part], p[j]);
            k[j][j] = Shoup::new(mod_mul(run, scale, p[j]), p[j]);
        }
        ScaledCrt {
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

// At [j], the product of the primes before j (under 2^(30 j), so j words), a 32-bit word at a
// time, low first.
#[cfg(any(not(target_pointer_width = "64"), test))]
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

// Garner's digits of a coefficient c from its scaled residues, c = x0 + x1 p0 + x2 p0 p1 + ...,
// multiplied out: x_j = r_j k[j][j] - x_0 k[j][0] - ... - x_(j-1) k[j][j-1]. The sizes'
// inverses, the primes' and the pointwise product's 2^32 are in the constants, so digit j is
// j + 1 multiplies by a constant (fifteen for five primes, twenty-one for six), in lanes.
pub struct ScaledCrt {
    cnt: usize,
    p: [u32; NTT_MAX_PRIMES],
    k: [[Shoup; NTT_MAX_PRIMES]; NTT_MAX_PRIMES],
    // The primes' products the limbs are made with, as the target's assembly reads them. The
    // tests hold both forms.
    #[cfg(any(target_pointer_width = "64", test))]
    wide: (u64, (u64, u64)),
    #[cfg(any(not(target_pointer_width = "64"), test))]
    words: [[u32; 5]; NTT_MAX_PRIMES],
}

// One coefficient's K digits from its residues, digit j in [0, p_j): the residues anywhere in
// [0, 4p_j), as a convolution leaves them.
#[inline(always)]
fn digits<const K: usize>(crt: &ScaledCrt, r: [u32; K]) -> [u32; K] {
    let mut x = r;
    let mut j = 0;
    while j < K {
        let m = Modulus::<u32>::of(crt.p[j]);
        // The digit, kept narrow as its terms come off, then brought under p.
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

// A coefficient's limbs from its digits, taken in pairs: with d0 = x0 + x1 p0,
// d1 = x2 + x3 p2 and d2 = x4 + x5 p4, each under 2^60, c = d0 + d1 (p0 p1) + d2 (p0 p1 p2 p3).
// For a machine with a 64 by 64 multiply that keeps both halves.
#[cfg(any(target_pointer_width = "64", test))]
#[inline(always)]
pub(crate) fn assemble_wide<const K: usize>(crt: &ScaledCrt, x: [u32; K]) -> [u64; 3] {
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

// The same limbs with no product wider than 64 bits (WebAssembly, where a 128-bit product is a
// call): c = x0 + x1 M1 + x2 M2 + ..., M_j the primes before j in 32-bit words. A digit times a
// word goes as two halves to two columns' sums, and the carries run once at the end.
#[cfg(any(not(target_pointer_width = "64"), test))]
#[inline(always)]
pub(crate) fn assemble_words<const K: usize>(crt: &ScaledCrt, x: [u32; K]) -> [u64; 3] {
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
pub(crate) fn assemble<const K: usize>(crt: &ScaledCrt, x: [u32; K]) -> [u64; 3] {
    #[cfg(target_pointer_width = "64")]
    {
        assemble_wide(crt, x)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        assemble_words(crt, x)
    }
}

// The coefficients whose digits are worked out before their limbs: few enough to stay in cache.
const BLOCK: usize = 256;

// Digit J of the coefficients [from, to) of a block, from their residues mod prime J and the
// digits before it. A digit at a time over the block, so a pass holds only its J + 1 constants
// in registers (a coefficient's whole chain would hold forty vectors of them for six primes).
// `digit` is the block: coefficient t's digit i is at [i BLOCK + t].
#[inline(always)]
unsafe fn digit_range<V: Lanes, const J: usize>(
    crt: &ScaledCrt,
    res: *const u32,
    digit: *mut u32,
    (from, to): (usize, usize),
) {
    debug_assert!((to - from) % V::N == 0);
    let m = Modulus::<V>::of(crt.p[J]);
    let own = crt.k[J][J];
    let mut at = from;
    while at < to {
        // The digit, kept narrow as its terms come off, then brought under p.
        let mut acc = Red::mul_wide(V::load(res.add(at)), V::splat(own.w), V::splat(own.wp), &m);
        let mut i = 0;
        while i < J {
            let (k, x) = (crt.k[J][i], V::load(digit.add(i * BLOCK + at)));
            acc = Red::fold(Red::sub_mul(acc, x, V::splat(k.w), V::splat(k.wp), &m), &m);
            i += 1;
        }
        acc.vmin(acc.vsub(m.p)).store(digit.add(J * BLOCK + at));
        at += V::N;
    }
}

// In lanes as far as whole vectors go, a coefficient at a time for the rest of the block.
#[inline(always)]
unsafe fn digit_block<V: Lanes, const J: usize>(
    crt: &ScaledCrt,
    res: *const u32,
    digit: *mut u32,
    cnt: usize,
) {
    let whole = cnt - cnt % V::N;
    digit_range::<V, J>(crt, res, digit, (0, whole));
    digit_range::<u32, J>(crt, res, digit, (whole, cnt));
}

// A block of coefficients at a time: each digit over the block, then each coefficient's limbs.
#[inline(always)]
unsafe fn crt_on<V: Lanes, const K: usize>(
    crt: &ScaledCrt,
    res: &[&[u32]],
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
) {
    let len = lo.len();
    // Not filled first: digit J's entries [0, cnt) are written by `digit_block::<V, J>` before
    // a later digit or the limbs read them, and nothing else is read. It is reached by
    // pointer only, so no reference to it is made while it is part written.
    let mut digit = std::mem::MaybeUninit::<[[u32; BLOCK]; K]>::uninit();
    let block = digit.as_mut_ptr() as *mut u32;
    let mut at = 0;
    while at < len {
        let cnt = (len - at).min(BLOCK);
        digit_block::<V, 0>(crt, res[0].as_ptr().add(at), block, cnt);
        digit_block::<V, 1>(crt, res[1].as_ptr().add(at), block, cnt);
        digit_block::<V, 2>(crt, res[2].as_ptr().add(at), block, cnt);
        digit_block::<V, 3>(crt, res[3].as_ptr().add(at), block, cnt);
        digit_block::<V, 4>(crt, res[4].as_ptr().add(at), block, cnt);
        if K == 6 {
            digit_block::<V, 5>(crt, res[5].as_ptr().add(at), block, cnt);
        }
        let mut t = 0;
        while t < cnt {
            let mut x = [0u32; K];
            let mut j = 0;
            while j < K {
                x[j] = *block.add(j * BLOCK + t);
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

// `crt_on` for the CRT's five primes or six.
#[inline(always)]
unsafe fn crt_any_on<V: Lanes>(
    crt: &ScaledCrt,
    res: &[&[u32]],
    lo: &mut [u64],
    mid: &mut [u64],
    hi: &mut [u64],
) {
    match crt.cnt {
        5 => crt_on::<V, 5>(crt, res, lo, mid, hi),
        _ => crt_on::<V, 6>(crt, res, lo, mid, hi),
    }
}

by_arch!(fn crt_any<>(crt: &ScaledCrt, res: &[&[u32]], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) => crt_any_on);

impl ScaledCrt {
    /// How many primes' residues a coefficient has.
    pub fn cnt(&self) -> usize {
        self.cnt
    }

    /// Every coefficient's limbs, the low ones in `lo`, then `mid`, then `hi`, from the primes'
    /// convolutions: `res[j]` is prime j's, and each slice here covers `lo.len()` coefficients.
    pub fn crt(&self, res: &[&[u32]], lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) {
        assert!(res.len() == self.cnt);
        assert!(mid.len() == lo.len() && hi.len() == lo.len());
        assert!(res.iter().all(|r| r.len() >= lo.len()));
        crt_any(self, res, lo, mid, hi)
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

pub static CRT: CRT = CRT::new();
