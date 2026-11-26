//! The pool's primes and arithmetic mod each: Montgomery's form for constants and the pointwise
//! product, Shoup's multiply by a known factor, the butterflies' lazy forms, all over the lanes of
//! a vector.
use super::twiddles::{DynNTTCache32, DynNTTCache64};
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub(crate) const NTT_RADIX_CNT: usize = 3;

pub(crate) const NTT_RADIX: [usize; NTT_RADIX_CNT] = [2, 3, 5];

/// The odd parts a transform's length may have: a length is one of these times a power of two.
pub const NTT_ODD_PARTS: [usize; 5] = [1, 3, 5, 9, 15];

pub const fn exp_cnt(mut p: u64) -> [usize; NTT_RADIX_CNT] {
    let mut exp = [0; NTT_RADIX_CNT];
    let mut idx = 0;
    while idx < NTT_RADIX_CNT {
        let q = NTT_RADIX[idx] as u64;
        while p % q == 0 {
            exp[idx] += 1;
            p /= q;
        }
        idx += 1;
    }
    return exp;
}

// Whether a prime whose P - 1 holds these powers of 2, 3 and 5 has transforms of odd part `odd`.
pub const fn odd_part_fits(odd: usize, exp: [usize; NTT_RADIX_CNT]) -> bool {
    match odd {
        1 => true,
        3 => exp[1] >= 1,
        5 => exp[2] >= 1,
        9 => exp[1] >= 2,
        15 => exp[1] >= 1 && exp[2] >= 1,
        _ => false,
    }
}

pub(crate) const fn neg_inv_mod_2_32(p: u32) -> u32 {
    let mut x: u32 = 1;
    while x.wrapping_mul(p) != u32::MAX {
        let mut tmp = x.wrapping_mul(p);
        tmp = tmp.wrapping_add(2);
        x = x.wrapping_mul(tmp);
    }
    return x;
}

pub const fn mod_mul32(a: u32, b: u32, p: u32) -> u32 {
    ((a as u64 * b as u64) % p as u64) as u32
}

pub const fn mod_pow32(a: u32, mut exp: u64, p: u32) -> u32 {
    let mut base = a % p;
    let mut result = 1 % p;
    while exp > 0 {
        if exp & 1 == 1 {
            result = mod_mul32(result, base, p);
        }
        base = mod_mul32(base, base, p);
        exp >>= 1;
    }
    result
}

// A size's odd part, by its place in `NTT_ODD_PARTS`, and its twos. None for what is no size.
pub(crate) const fn size_parts(size: usize) -> Option<(usize, usize)> {
    if size == 0 {
        return None;
    }
    let twos = size.trailing_zeros() as usize;
    let mut part = 0;
    while part < NTT_ODD_PARTS.len() {
        if NTT_ODD_PARTS[part] == size >> twos {
            return Some((part, twos));
        }
        part += 1;
    }
    None
}

/// A prime of the pool: its value and its place in the pool. The pool is fixed, so the trait
/// is sealed: its constants and tables are `Prime32`'s, which the crate keeps.
pub trait NTTPrime32: Prime32 + Send + Sync {
    const P: u32 = Self::PRIME;
    const IDX: usize;
}

// What the crate knows of a pool prime, all of it worked out from the prime when compiled.
pub trait Prime32: Sized + 'static {
    // Between 2^29 and 2^30: four times it fits a lane, which the lazy forms need.
    const PRIME: u32;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::PRIME as u64 - 1);
    // The largest transform the prime has: its largest odd part times every 2 in P - 1.
    const MAX_SIZE: u64 = {
        let (mut odd, mut idx) = (1u64, 0);
        while idx < NTT_ODD_PARTS.len() {
            if odd_part_fits(NTT_ODD_PARTS[idx], Self::EXP) {
                odd = NTT_ODD_PARTS[idx] as u64;
            }
            idx += 1;
        }
        odd << Self::EXP[0]
    };
    const R: u32 = ((1u64 << 32) % Self::PRIME as u64) as u32;
    const P_INV: u32 = neg_inv_mod_2_32(Self::PRIME);
    const R_SQR: u32 = mod_mul32(Self::R, Self::R, Self::PRIME);
    const R_CUB: u32 = mod_mul32(Self::R, Self::R_SQR, Self::PRIME);

    // The process's twiddle tables for the prime.
    fn cache() -> &'static DynNTTCache32<Self>
    where
        Self: NTTPrime32;
}

// The pool: each prime's index, type, twiddle cache and value; `$m` is handed the list. The
// cheapest pool of the fewest primes that keeps the guarantee (`examples/pool_search.rs`).
macro_rules! ntt_pool {
    ($m:ident) => {
        $m! {
            0 P1 DYN_NTT_CACHE_P1 754974721; // 2^24 * 3^2 * 5 + 1
            1 P2 DYN_NTT_CACHE_P2 880803841; // 7 * 2^23 * 3 * 5 + 1
            2 P3 DYN_NTT_CACHE_P3 943718401; // 2^22 * 3^2 * 5^2 + 1
            3 P4 DYN_NTT_CACHE_P4 802160641; // 17 * 2^20 * 3^2 * 5 + 1
            4 P5 DYN_NTT_CACHE_P5 975175681; // 31 * 2^21 * 3 * 5 + 1
            5 P6 DYN_NTT_CACHE_P6 1005060097; // 71 * 2^19 * 3^3 + 1
            6 P7 DYN_NTT_CACHE_P7 924844033; // 49 * 2^21 * 3^2 + 1
            7 P8 DYN_NTT_CACHE_P8 962592769; // 17 * 2^21 * 3^3 + 1
        }
    };
}
pub(crate) use ntt_pool;

/// Something to do with a prime chosen at run time: `with_ntt_prime` calls it with the type.
pub trait NTTPrimeFn {
    type Out;
    fn call<P: NTTPrime32>(self) -> Self::Out;
}

macro_rules! pool_primes {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(
            pub struct $name;
            impl Prime32 for $name {
                const PRIME: u32 = $p;
                fn cache() -> &'static DynNTTCache32<Self> {
                    &super::twiddles::$cache
                }
            }
            impl NTTPrime32 for $name {
                const IDX: usize = $idx;
            }
            const _: () = assert!($p > 1 << 29 && $p < 1 << 30 && NTT_POOL[$idx] == $p);
        )*

        pub(crate) const NTT_POOL_CNT: usize = [$($p as u32),*].len();

        /// The pool's primes by index.
        pub const NTT_POOL: [u32; NTT_POOL_CNT] = [$($p),*];

        /// The powers of 2, 3 and 5 in each pool prime less one.
        pub(crate) const NTT_POOL_EXP: [[usize; NTT_RADIX_CNT]; NTT_POOL_CNT] =
            [$(<$name as Prime32>::EXP),*];

        /// `f` with the type of the pool's prime `idx`.
        pub fn with_ntt_prime<F: NTTPrimeFn>(idx: usize, f: F) -> F::Out {
            match idx {
                $($idx => f.call::<$name>(),)*
                _ => panic!("the pool has no prime {idx}"),
            }
        }
    };
}
ntt_pool!(pool_primes);

/// A factor known ahead and the second word this target's multiply by it wants (`factor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shoup {
    pub w: u32,
    pub wp: u32,
}

impl Shoup {
    pub const fn new(w: u32, p: u32) -> Self {
        Shoup { w, wp: factor(w, p) }
    }
}

/// floor(w 2^32 / p), what Shoup's multiply wants beside w. For w under p.
#[inline(always)]
pub(crate) const fn shoup_pre(w: u32, p: u32) -> u32 {
    (((w as u64) << 32) / p as u64) as u32
}

/// round(w 2^31 / p), what the rounded multiply wants beside w (`mul_rounded`).
#[inline(always)]
pub(crate) const fn rounded_pre(w: u32, p: u32) -> u32 {
    rounded_from(shoup_pre(w, p))
}

// `rounded_pre` from `shoup_pre`, for what has the one already.
#[inline(always)]
pub(crate) const fn rounded_from(floor: u32) -> u32 {
    ((floor as u64 + 1) >> 1) as u32
}

// The word a multiply wants beside a known factor w: the rounded one's or Shoup's.
#[inline(always)]
pub(crate) const fn factor_as(rounded: bool, w: u32, p: u32) -> u32 {
    if rounded {
        rounded_pre(w, p)
    } else {
        shoup_pre(w, p)
    }
}

/// The word kept beside a known factor w on this target (the tables' second words, every
/// `Shoup`): the one the target's policy (`Red`) multiplies by.
#[inline(always)]
pub(crate) const fn factor(w: u32, p: u32) -> u32 {
    factor_as(<Red as Reduce>::ROUNDED, w, p)
}

/// w d mod p as a signed value in (-p, p), for signed d and f = `rounded_pre(w)`: d w less p times
/// the rounded product of d and f over 2^31.
#[inline(always)]
#[cfg(test)]
pub(crate) const fn mul_rounded(d: u32, w: u32, f: u32, p: u32) -> u32 {
    let q = ((d as i32 as i64 * f as i32 as i64 + (1 << 30)) >> 31) as u32;
    w.wrapping_mul(d).wrapping_sub(q.wrapping_mul(p))
}

/// w x mod p in [0, 2p), for any x: the quotient estimate is the true one or one less.
#[inline(always)]
pub(crate) const fn mul_shoup(x: u32, w: u32, wp: u32, p: u32) -> u32 {
    let q = ((x as u64 * wp as u64) >> 32) as u32;
    w.wrapping_mul(x).wrapping_sub(q.wrapping_mul(p))
}

/// A limb mod p in [0, 2p): its high half times 2^32, by Shoup's multiply, and its low half.
#[inline(always)]
pub(crate) fn limb_residue<P: NTTPrime32>(limb: u64) -> u32 {
    let m = Modulus::<u32>::new::<P>();
    load_residue::<u32, P>(limb as u32, (limb >> 32) as u32, &m)
}

// Lanes of u32 and the arithmetic the kernels are written in. A lane on its own (`u32`) is the
// scalar form every vector form must agree with.
pub(crate) trait Lanes: Copy {
    const N: usize;
    // Whether a table's second words are worked out in these lanes (`factors_on`): not in
    // WebAssembly's, nor a lane at a time.
    const FACTORS_IN_LANES: bool;
    fn splat(x: u32) -> Self;
    unsafe fn load(src: *const u32) -> Self;
    unsafe fn store(self, dst: *mut u32);
    // Wrapping, as the lazy forms' subtractions rely on.
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    fn vmin(self, rhs: Self) -> Self;
    fn mul_lo(self, rhs: Self) -> Self;
    fn mul_hi(self, rhs: Self) -> Self;
    // The lanes as signed: their product over 2^31, rounded (the half up). Only the forms of a
    // target whose policy multiplies this way have it (`Rounded`, on AArch64).
    #[cfg_attr(all(not(target_arch = "aarch64"), not(test)), allow(dead_code))]
    fn mul_hi_rd(self, _rhs: Self) -> Self {
        unreachable!("this target's policy does not multiply by a rounding high multiply")
    }
    // The lanes as signed, for the same forms: twice their product over 2^32, rounded down,
    // and half their difference.
    #[cfg_attr(all(not(target_arch = "aarch64"), not(test)), allow(dead_code))]
    fn mul_hi_dbl(self, _rhs: Self) -> Self {
        unreachable!("this target's policy does not multiply by a doubling high multiply")
    }
    #[cfg_attr(all(not(target_arch = "aarch64"), not(test)), allow(dead_code))]
    fn half_sub(self, _rhs: Self) -> Self {
        unreachable!("this target's policy takes no half differences")
    }
    // Whether every lane is under `bound`: for the debug checks of the lazy forms' ranges.
    fn all_lt(self, bound: u32) -> bool;
    // For a layer whose halves, of H points, are shorter than a vector: two vectors of points to
    // every block's first halves and second halves, and back. H is a power of two under N.
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self);
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self);
    // N limbs' low halves and their high halves, a limb a lane, in the limbs' order.
    unsafe fn load_limbs(src: *const u64) -> (Self, Self);
    // The lanes in the opposite order.
    fn reverse(self) -> Self;
    // A hint that the lanes at `ptr` are about to be read. It reads nothing, so any address
    // will do and giving none is right too: only NEON's is measured, so only NEON gives one.
    #[inline(always)]
    fn prefetch(_ptr: *const u32) {}
}

// The most lanes a vector has.
pub(crate) const MAX_LANES: usize = 16;

// `Lanes::split` as a table, for lanes that shuffle by one: which of two vectors' 2N points go to
// each lane of the first halves' vector ([0]) and the second halves' ([1]).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const fn split_lanes<const N: usize>(h: usize) -> [[u32; N]; 2] {
    let mut out = [[0; N]; 2];
    let (mut point, mut lane) = (0, 0);
    while point < 2 * N {
        if point % (2 * h) < h {
            out[0][lane] = point as u32;
            out[1][lane] = (point + h) as u32;
            lane += 1;
        }
        point += 1;
    }
    out
}

// `Lanes::join` as a table: where each point of the first vector ([0]) and the second ([1])
// comes back from, a lane of the first halves' vector, or N plus a lane of the second halves'.
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const fn join_lanes<const N: usize>(h: usize) -> [[u32; N]; 2] {
    let mut out = [[0; N]; 2];
    let mut point = 0;
    while point < 2 * N {
        // Its block's place among the blocks, times a half, plus its place in its half.
        let lane = point / (2 * h) * h + point % h;
        let from = if point % (2 * h) < h { lane } else { N + lane };
        out[point / N][point % N] = from as u32;
        point += 1;
    }
    out
}

// The most lanes the kernels may take: the machine's widest unless capped.
static LANES_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Caps the lanes the kernels run in, for the whole process, to time one form against another.
/// `usize::MAX` lifts it. Every form gives the same values.
#[doc(hidden)]
pub fn set_ntt_lanes_cap(cap: usize) {
    LANES_CAP.store(cap, std::sync::atomic::Ordering::Relaxed);
}

/// The lanes the kernels run in on this machine: 16 with AVX-512, 8 with AVX2, 4 with NEON or
/// WebAssembly's SIMD, 1 otherwise.
#[inline(always)]
pub fn ntt_lanes() -> usize {
    let cap = LANES_CAP.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    {
        if cap >= 16 && std::is_x86_feature_detected!("avx512f") {
            16
        } else if cap >= 8 && std::is_x86_feature_detected!("avx2") {
            8
        } else {
            1
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if cap >= Vector::N {
            Vector::N
        } else {
            1
        }
    }
}

// The vector lanes of a target that has one form of them, known when the crate is built:
// NEON, WebAssembly's SIMD, or none. x86-64 has two and asks the CPU.
#[cfg(target_arch = "aarch64")]
pub(crate) type Vector = Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) type Vector = Wasm;
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) type Vector = u32;

impl Lanes for u32 {
    const N: usize = 1;
    const FACTORS_IN_LANES: bool = false;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        x
    }
    #[inline(always)]
    unsafe fn load(src: *const u32) -> Self {
        *src
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u32) {
        *dst = self;
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline(always)]
    fn vmin(self, rhs: Self) -> Self {
        Ord::min(self, rhs)
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        ((self as u64 * rhs as u64) >> 32) as u32
    }
    #[inline(always)]
    fn mul_hi_rd(self, rhs: Self) -> Self {
        ((self as i32 as i64 * rhs as i32 as i64 + (1 << 30)) >> 31) as u32
    }
    #[inline(always)]
    fn mul_hi_dbl(self, rhs: Self) -> Self {
        // Saturating, as the instruction is, at its one overflow: -2^31 by -2^31.
        ((self as i32 as i64 * rhs as i32 as i64) >> 31).min(i32::MAX as i64) as u32
    }
    #[inline(always)]
    fn half_sub(self, rhs: Self) -> Self {
        ((self as i32 as i64 - rhs as i32 as i64) >> 1) as u32
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        self < bound
    }
    fn split<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("no layer is narrower than one lane")
    }
    fn join<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("no layer is narrower than one lane")
    }
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        (*src as u32, (*src >> 32) as u32)
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        self
    }
}

// NEON: four lanes, on every AArch64.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Neon(core::arch::aarch64::uint32x4_t);

#[cfg(target_arch = "aarch64")]
impl Lanes for Neon {
    const N: usize = 4;
    const FACTORS_IN_LANES: bool = true;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        unsafe { Neon(core::arch::aarch64::vdupq_n_u32(x)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const u32) -> Self {
        Neon(core::arch::aarch64::vld1q_u32(src))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u32) {
        core::arch::aarch64::vst1q_u32(dst, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vaddq_u32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vsubq_u32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmin(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vminq_u32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vmulq_u32(self.0, rhs.0)) }
    }
    // The two widening multiplies' products, and of each its high half.
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let lo = vmull_u32(vget_low_u32(self.0), vget_low_u32(rhs.0));
            let hi = vmull_high_u32(self.0, rhs.0);
            Neon(vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi)))
        }
    }
    // One instruction: the signed, saturating, rounding, doubling high multiply. It saturates
    // only for -2^31 by -2^31, and a factor is positive.
    #[inline(always)]
    fn mul_hi_rd(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let high = vqrdmulhq_s32(vreinterpretq_s32_u32(self.0), vreinterpretq_s32_u32(rhs.0));
            Neon(vreinterpretq_u32_s32(high))
        }
    }
    // One instruction each. The multiply saturates only for -2^31 by -2^31.
    #[inline(always)]
    fn mul_hi_dbl(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let high = vqdmulhq_s32(vreinterpretq_s32_u32(self.0), vreinterpretq_s32_u32(rhs.0));
            Neon(vreinterpretq_u32_s32(high))
        }
    }
    #[inline(always)]
    fn half_sub(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let half = vhsubq_s32(vreinterpretq_s32_u32(self.0), vreinterpretq_s32_u32(rhs.0));
            Neon(vreinterpretq_u32_s32(half))
        }
    }
    #[inline(always)]
    fn prefetch(ptr: *const u32) {
        // SAFETY: a prefetch faults on no address and writes nothing.
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        unsafe { core::arch::aarch64::vmaxvq_u32(self.0) < bound }
    }
    // H = 1: the even lanes and the odd. H = 2: the low pairs and the high.
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::aarch64::*;
        unsafe {
            match H {
                1 => (Neon(vuzp1q_u32(a.0, b.0)), Neon(vuzp2q_u32(a.0, b.0))),
                2 => {
                    let (a, b) = (vreinterpretq_u64_u32(a.0), vreinterpretq_u64_u32(b.0));
                    (
                        Neon(vreinterpretq_u32_u64(vtrn1q_u64(a, b))),
                        Neon(vreinterpretq_u32_u64(vtrn2q_u64(a, b))),
                    )
                }
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::aarch64::*;
        unsafe {
            match H {
                1 => (Neon(vzip1q_u32(x.0, y.0)), Neon(vzip2q_u32(x.0, y.0))),
                // Swapping pairs is its own inverse.
                2 => Self::split::<2>(x, y),
                _ => unreachable!(),
            }
        }
    }
    // Each limb narrowed to its low half, and shifted down and narrowed to its high.
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        use core::arch::aarch64::*;
        let (a, b) = (vld1q_u64(src), vld1q_u64(src.add(2)));
        (
            Neon(vmovn_high_u64(vmovn_u64(a), b)),
            Neon(vshrn_high_n_u64(vshrn_n_u64(a, 32), b, 32)),
        )
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let pairs = vrev64q_u32(self.0);
            Neon(vextq_u32(pairs, pairs, 2))
        }
    }
}

// AVX2: eight lanes. Only to be used where the CPU has it (`ntt_lanes` asks), and inside a
// function compiled for it, which is where these inline.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(core::arch::x86_64::__m256i);

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx2 {
    const N: usize = 8;
    const FACTORS_IN_LANES: bool = true;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_set1_epi32(x as i32)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const u32) -> Self {
        Avx2(core::arch::x86_64::_mm256_loadu_si256(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u32) {
        core::arch::x86_64::_mm256_storeu_si256(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_add_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_sub_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmin(self, rhs: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_min_epu32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_mullo_epi32(self.0, rhs.0)) }
    }
    // The widening multiply takes the even lanes: once as they lie, once with the odd lanes
    // shifted down, and the two sets of high halves interleaved.
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let even = _mm256_mul_epu32(self.0, rhs.0);
            let odd = _mm256_mul_epu32(_mm256_srli_epi64(self.0, 32), _mm256_srli_epi64(rhs.0, 32));
            Avx2(_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0b1010_1010))
        }
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        let mut lanes = [0u32; 8];
        unsafe { self.store(lanes.as_mut_ptr()) };
        lanes.iter().all(|&lane| lane < bound)
    }
    // H = 4: the low halves and the high. H = 2 and H = 1: the same within each half of a vector,
    // so the lanes come out in an order of their own, which a layer's twiddles follow.
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            match H {
                1 => {
                    let (a, b) = (_mm256_castsi256_ps(a.0), _mm256_castsi256_ps(b.0));
                    (
                        Avx2(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88))),
                        Avx2(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD))),
                    )
                }
                2 => (
                    Avx2(_mm256_unpacklo_epi64(a.0, b.0)),
                    Avx2(_mm256_unpackhi_epi64(a.0, b.0)),
                ),
                4 => (
                    Avx2(_mm256_permute2x128_si256(a.0, b.0, 0x20)),
                    Avx2(_mm256_permute2x128_si256(a.0, b.0, 0x31)),
                ),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            match H {
                1 => (
                    Avx2(_mm256_unpacklo_epi32(x.0, y.0)),
                    Avx2(_mm256_unpackhi_epi32(x.0, y.0)),
                ),
                // Each is its own inverse.
                2 => Self::split::<2>(x, y),
                4 => Self::split::<4>(x, y),
                _ => unreachable!(),
            }
        }
    }
    // The even lanes of two vectors of limbs are the low halves, the odd the high: the shuffle
    // takes them within each half of a vector, and the permute puts the limbs back in order.
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        use core::arch::x86_64::*;
        let a = _mm256_castsi256_ps(_mm256_loadu_si256(src as *const _));
        let b = _mm256_castsi256_ps(_mm256_loadu_si256(src.add(4) as *const _));
        let lo = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
        let hi = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
        (
            Avx2(_mm256_permute4x64_epi64(lo, 0b11_01_10_00)),
            Avx2(_mm256_permute4x64_epi64(hi, 0b11_01_10_00)),
        )
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let order = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            Avx2(_mm256_permutevar8x32_epi32(self.0, order))
        }
    }
}

// AVX-512: sixteen lanes, from AVX-512F alone. Under the same terms as `Avx2`. Its shuffles are
// one two-source permute each, on `split_lanes` and `join_lanes`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx512(core::arch::x86_64::__m512i);

#[cfg(target_arch = "x86_64")]
impl Avx512 {
    const SPLIT: [[[u32; 16]; 2]; 4] =
        [split_lanes(1), split_lanes(2), split_lanes(4), split_lanes(8)];
    const JOIN: [[[u32; 16]; 2]; 4] = [join_lanes(1), join_lanes(2), join_lanes(4), join_lanes(8)];
    const REVERSE: [u32; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

    // Each lane of the two results from the lane of a or (16 and up) of b that `table` names.
    #[inline(always)]
    fn permute2(a: Self, b: Self, table: &[[u32; 16]; 2]) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            let first = _mm512_loadu_si512(table[0].as_ptr() as *const _);
            let second = _mm512_loadu_si512(table[1].as_ptr() as *const _);
            (
                Avx512(_mm512_permutex2var_epi32(a.0, first, b.0)),
                Avx512(_mm512_permutex2var_epi32(a.0, second, b.0)),
            )
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx512 {
    const N: usize = 16;
    const FACTORS_IN_LANES: bool = true;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_set1_epi32(x as i32)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const u32) -> Self {
        Avx512(core::arch::x86_64::_mm512_loadu_si512(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u32) {
        core::arch::x86_64::_mm512_storeu_si512(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_add_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_sub_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmin(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_min_epu32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_mullo_epi32(self.0, rhs.0)) }
    }
    // As AVX2's: the even lanes' products, the odd lanes' with them shifted down, and the high
    // halves interleaved, the mask taking the odd lanes from the second.
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let even = _mm512_mul_epu32(self.0, rhs.0);
            let odd = _mm512_mul_epu32(_mm512_srli_epi64(self.0, 32), _mm512_srli_epi64(rhs.0, 32));
            Avx512(_mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd))
        }
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        use core::arch::x86_64::*;
        unsafe { _mm512_cmplt_epu32_mask(self.0, _mm512_set1_epi32(bound as i32)) == 0xFFFF }
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        Self::permute2(a, b, &Self::SPLIT[H.trailing_zeros() as usize])
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        Self::permute2(x, y, &Self::JOIN[H.trailing_zeros() as usize])
    }
    // Two vectors of limbs are a layer of half-size 1 in 32-bit lanes: the low halves first.
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        Self::split::<1>(Self::load(src as *const u32), Self::load(src.add(8) as *const u32))
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let order = _mm512_loadu_si512(Self::REVERSE.as_ptr() as *const _);
            Avx512(_mm512_permutexvar_epi32(order, self.0))
        }
    }
}

// WebAssembly's SIMD: four lanes, where the module is built with `simd128` (a module either has
// it or does not: there is nothing to ask at run time).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct Wasm(core::arch::wasm32::v128);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Lanes for Wasm {
    const N: usize = 4;
    const FACTORS_IN_LANES: bool = false;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        Wasm(core::arch::wasm32::u32x4_splat(x))
    }
    #[inline(always)]
    unsafe fn load(src: *const u32) -> Self {
        Wasm(core::arch::wasm32::v128_load(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u32) {
        core::arch::wasm32::v128_store(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::u32x4_add(self.0, rhs.0))
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::u32x4_sub(self.0, rhs.0))
    }
    #[inline(always)]
    fn vmin(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::u32x4_min(self.0, rhs.0))
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::u32x4_mul(self.0, rhs.0))
    }
    // The two widening multiplies' products, and of each its high half: the odd 32-bit lanes.
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::wasm32::*;
        let lo = u64x2_extmul_low_u32x4(self.0, rhs.0);
        let hi = u64x2_extmul_high_u32x4(self.0, rhs.0);
        Wasm(u32x4_shuffle::<1, 3, 5, 7>(lo, hi))
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        use core::arch::wasm32::*;
        u32x4_all_true(u32x4_lt(self.0, u32x4_splat(bound)))
    }
    // H = 1: the even lanes and the odd. H = 2: the low pairs and the high.
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (
                Wasm(u32x4_shuffle::<0, 2, 4, 6>(a.0, b.0)),
                Wasm(u32x4_shuffle::<1, 3, 5, 7>(a.0, b.0)),
            ),
            2 => (
                Wasm(u32x4_shuffle::<0, 1, 4, 5>(a.0, b.0)),
                Wasm(u32x4_shuffle::<2, 3, 6, 7>(a.0, b.0)),
            ),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (
                Wasm(u32x4_shuffle::<0, 4, 1, 5>(x.0, y.0)),
                Wasm(u32x4_shuffle::<2, 6, 3, 7>(x.0, y.0)),
            ),
            // Swapping pairs is its own inverse.
            2 => Self::split::<2>(x, y),
            _ => unreachable!(),
        }
    }
    // Four limbs are eight 32-bit lanes, low half first (WebAssembly is little-endian): the
    // even ones and the odd.
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        Self::split::<1>(Self::load(src as *const u32), Self::load(src.add(2) as *const u32))
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        Wasm(core::arch::wasm32::u32x4_shuffle::<3, 2, 1, 0>(self.0, self.0))
    }
}

// `fn name<generics>(args) => kernel` declares `name`, which runs `kernel::<V, generics>(args)` on
// the machine's widest lanes. The kernel is `#[inline(always)] unsafe fn` with the lanes as its
// first type parameter.
macro_rules! by_arch {
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) => $kernel:ident) => {
        $(#[$attr])*
        $vis fn $name<$($g: $bound),*>($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                unsafe fn avx512<$($g: $bound),*>($($arg: $ty),*) {
                    $kernel::<$crate::field::Avx512, $($g),*>($($arg),*)
                }
                #[target_feature(enable = "avx2")]
                unsafe fn avx2<$($g: $bound),*>($($arg: $ty),*) {
                    $kernel::<$crate::field::Avx2, $($g),*>($($arg),*)
                }
                // SAFETY: `ntt_lanes` gives 16 only where the CPU has AVX-512F, 8 only where it
                // has AVX2.
                match $crate::field::ntt_lanes() {
                    16 => unsafe { avx512::<$($g),*>($($arg),*) },
                    8 => unsafe { avx2::<$($g),*>($($arg),*) },
                    _ => unsafe { $kernel::<u32, $($g),*>($($arg),*) },
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            match $crate::field::ntt_lanes() {
                1 => unsafe { $kernel::<u32, $($g),*>($($arg),*) },
                _ => unsafe { $kernel::<$crate::field::Vector, $($g),*>($($arg),*) },
            }
        }
    };
}
pub(crate) use by_arch;

// A prime across the lanes: p, 2p, and p itself for the debug checks.
#[derive(Clone, Copy)]
pub(crate) struct Modulus<V> {
    pub p: V,
    pub p2: V,
    pub q: u32,
}

impl<V: Lanes> Modulus<V> {
    #[inline(always)]
    pub fn new<P: NTTPrime32>() -> Self {
        Self::of(P::P)
    }

    #[inline(always)]
    pub fn of(p: u32) -> Self {
        Modulus {
            p: V::splat(p),
            p2: V::splat(2 * p),
            q: p,
        }
    }
}

// Shoup's multiply across the lanes: x w in [0, 2p) for any x, wp = floor(w 2^32 / p).
#[inline(always)]
pub(crate) fn shoup_lanes<V: Lanes>(x: V, w: V, wp: V, p: V) -> V {
    w.mul_lo(x).vsub(x.mul_hi(wp).mul_lo(p))
}

// The same under p: one correction more.
#[inline(always)]
pub(crate) fn shoup_under<V: Lanes>(x: V, w: V, wp: V, p: V) -> V {
    let r = shoup_lanes(x, w, wp, p);
    r.vmin(r.vsub(p))
}

// How a butterfly keeps its values in range and multiplies by a known factor: Harvey's lazy
// forms. A value is narrow ([0, 2p)) or wide ([0, 4p), which fits a lane). The sums are shared:
//   add, sub: narrow, narrow -> wide        fold: wide -> narrow        narrow: any lane -> narrow
// The products are the policy's, each taking a factor w with its second word f and giving a
// narrow value, and each named for what it takes, as the rounded multiply wants a signed lane:
//   mul_diff: (a - b) w and mul_sum: (a + b) w, of narrow a and b        mul_wide: x w, of wide x
//   sub_mul: acc - x w, wide, of narrow acc and x under 2^31 (the CRT's step)
//   gs, ct: the radix-2 butterflies whole, narrow to narrow and wide to wide
//   pointwise: a b / 2^32, wide, of narrow a and b and no known factor
// A debug build checks each step's range.
pub(crate) trait Reduce {
    // Whether the products are the rounded multiply's (second word round(w 2^31 / p)) or Shoup's
    // (floor(w 2^32 / p)).
    const ROUNDED: bool;

    fn mul_diff<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_sum<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_wide<V: Lanes>(x: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V;
    // (x, y) -> (x + y w, x - y w), wide to wide.
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V);

    // a b / 2^32, wide, of narrow a and b: the pointwise product. `p_inv` is p's inverse mod
    // 2^32 (the negative of `NTTPrime32::P_INV`).
    fn pointwise<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V;

    // (x, y) -> (x + y, (x - y) w), narrow to narrow.
    #[inline(always)]
    fn gs<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V) {
        (Self::fold(Self::add(x, y, m), m), Self::mul_diff(x, y, w, f, m))
    }

    // x under 2p stays: the subtraction wraps past it and the minimum keeps x.
    #[inline(always)]
    fn fold<V: Lanes>(x: V, m: &Modulus<V>) -> V {
        debug_assert!(x.all_lt(4 * m.q));
        x.vmin(x.vsub(m.p2))
    }

    #[inline(always)]
    fn add<V: Lanes>(a: V, b: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        a.vadd(b)
    }

    // a + 2p - b, in (0, 4p).
    #[inline(always)]
    fn sub<V: Lanes>(a: V, b: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        a.vadd(m.p2).vsub(b)
    }

    // A lane is under 2^32, which is under 8p: one correction by 4p, then one by 2p.
    #[inline(always)]
    fn narrow<V: Lanes>(x: V, m: &Modulus<V>) -> V {
        let x = x.vmin(x.vsub(m.p2.vadd(m.p2)));
        x.vmin(x.vsub(m.p2))
    }
}

// Products by Shoup's multiply: f is floor(w 2^32 / p) and the multiply takes any lane, so a
// product is the sum or difference, then the multiply.
#[cfg_attr(all(target_arch = "aarch64", not(test)), allow(dead_code))]
pub(crate) struct Lazy;

impl Reduce for Lazy {
    const ROUNDED: bool = false;

    #[inline(always)]
    fn mul_diff<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V {
        shoup_lanes(Self::sub(a, b, m), w, f, m.p)
    }

    #[inline(always)]
    fn mul_sum<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V {
        shoup_lanes(Self::add(a, b, m), w, f, m.p)
    }

    #[inline(always)]
    fn mul_wide<V: Lanes>(x: V, w: V, f: V, m: &Modulus<V>) -> V {
        shoup_lanes(x, w, f, m.p)
    }

    // acc + 2p - x w.
    #[inline(always)]
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(acc.all_lt(2 * m.q));
        acc.vadd(m.p2).vsub(shoup_lanes(x, w, f, m.p))
    }

    // Montgomery's reduction without its last subtraction: in (0, 2p).
    #[inline(always)]
    fn pointwise<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        let lo = a.mul_lo(b);
        let hi = a.mul_hi(b);
        let mp = lo.mul_lo(p_inv).mul_hi(m.p);
        hi.vsub(mp).vadd(m.p)
    }

    #[inline(always)]
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V) {
        debug_assert!(y.all_lt(4 * m.q));
        let a = Self::fold(x, m);
        let b = shoup_lanes(y, w, f, m.p);
        (a.vadd(b), a.vadd(m.p2).vsub(b))
    }
}

// Products by the rounded multiply: it takes a signed lane to a signed value in (-p, p), which p
// added makes narrow. A difference of two narrow values is signed already.
#[cfg_attr(all(not(target_arch = "aarch64"), not(test)), allow(dead_code))]
pub(crate) struct Rounded;

impl Rounded {
    // d w as a signed value in (-p, p), for a signed d.
    #[cfg_attr(all(not(target_arch = "aarch64"), not(test)), allow(dead_code))]
    #[inline(always)]
    fn signed<V: Lanes>(d: V, w: V, f: V, m: &Modulus<V>) -> V {
        w.mul_lo(d).vsub(d.mul_hi_rd(f).mul_lo(m.p))
    }
}

impl Reduce for Rounded {
    const ROUNDED: bool = true;

    #[inline(always)]
    fn mul_diff<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        Self::signed(a.vsub(b), w, f, m).vadd(m.p)
    }

    #[inline(always)]
    fn mul_sum<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        Self::signed(a.vadd(b).vsub(m.p2), w, f, m).vadd(m.p)
    }

    #[inline(always)]
    fn mul_wide<V: Lanes>(x: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(x.all_lt(4 * m.q));
        Self::signed(x.vsub(m.p2), w, f, m).vadd(m.p)
    }

    // acc + p - x w, the product signed.
    #[inline(always)]
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(acc.all_lt(2 * m.q) && x.all_lt(1 << 31));
        acc.vadd(m.p).vsub(Self::signed(x, w, f, m))
    }

    // Montgomery's reduction on the signed doubling high multiply: a b / 2^32 mod p in (-p / 2, 3p
    // / 2), which p added makes wide.
    #[inline(always)]
    fn pointwise<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        let quotient = a.mul_lo(b).mul_lo(p_inv);
        a.mul_hi_dbl(b).half_sub(quotient.mul_hi_dbl(m.p)).vadd(m.p)
    }

    // The product stays signed: x and p, plus it and less it.
    #[inline(always)]
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V) {
        debug_assert!(y.all_lt(4 * m.q));
        let a = Self::fold(x, m).vadd(m.p);
        let b = Self::signed(y.vsub(m.p2), w, f, m);
        (a.vadd(b), a.vsub(b))
    }
}

// The policy the kernels run with, which is the one `factor` makes the tables for.
#[cfg(target_arch = "aarch64")]
pub(crate) type Red = Rounded;
#[cfg(not(target_arch = "aarch64"))]
pub(crate) type Red = Lazy;

// A limb's residue, narrow, from its two halves: the high one times 2^32 mod p, by Shoup's
// multiply under every policy, as it is any lane at all.
#[inline(always)]
pub(crate) fn load_residue<V: Lanes, P: NTTPrime32>(lo: V, hi: V, m: &Modulus<V>) -> V {
    let (r, rp) = Montgomery::<P>::SHOUP_R;
    let hi = shoup_lanes(hi, V::splat(r), V::splat(rp), m.p);
    Red::fold(Red::add(Red::narrow(lo, m), hi, m), m)
}

#[repr(transparent)]
#[derive(Debug)]
pub(crate) struct Montgomery<P: NTTPrime32> {
    pub(super) val: u32,
    _phantom: PhantomData<P>,
}

/// t / 2^32 mod p, for t under p 2^32.
#[inline(always)]
pub(crate) const fn reduce_mont(t: u64, p: u32, p_inv: u32) -> u32 {
    let m = (t as u32).wrapping_mul(p_inv);
    let mp = m as u64 * p as u64;
    // The low halves sum to 0 mod 2^32, so they carry unless t's is 0.
    let mut val = ((t >> 32) + (mp >> 32) + (t as u32 != 0) as u64) as u32;
    if val >= p {
        val -= p;
    }
    val
}

#[inline(always)]
pub(crate) const fn mul_reduce_mont(a: u32, b: u32, p: u32, p_inv: u32) -> u32 {
    reduce_mont(a as u64 * b as u64, p, p_inv)
}

#[inline(always)]
pub(crate) const fn add_mod(mut a: u32, b: u32, p: u32) -> u32 {
    a += b;
    if a >= p {
        a -= p;
    }
    a
}

#[inline(always)]
pub(crate) const fn sub_mod(a: u32, b: u32, p: u32) -> u32 {
    let diff = a.wrapping_sub(b);
    let mask = ((a < b) as u32).wrapping_neg();
    diff.wrapping_add(p & mask)
}

#[inline(always)]
pub(crate) const fn neg_mod(a: u32, p: u32) -> u32 {
    let mask = ((a != 0) as u32).wrapping_neg();
    p.wrapping_sub(a) & mask
}

impl<P: NTTPrime32> Montgomery<P> {
    const fn raw(val: u32) -> Self {
        Montgomery { val, _phantom: PhantomData }
    }

    pub(super) const ONE: Self = Self::raw(P::R);

    pub(super) const HALF: Self = Self::to((P::P as u64 + 1) / 2);

    pub(super) const G: Self = Self::prim_root();

    // A primitive cube root of one, where P - 1 has a 3.
    pub(super) const G3: Self = Self::G.pow((P::P as u64 - 1) / 3);

    // A primitive fifth root, where it has a 5.
    pub(super) const G5: Self = Self::G.pow((P::P as u64 - 1) / 5);

    // The roots of one the tables are made of: at [i][k], a primitive root of order
    // NTT_ODD_PARTS[i] 2^k (0 where the prime has no such size), every one a power of G.
    pub(super) const ROOTS: [[u32; 32]; NTT_ODD_PARTS.len()] = {
        let mut roots = [[0; 32]; NTT_ODD_PARTS.len()];
        let mut i = 0;
        while i < NTT_ODD_PARTS.len() {
            if odd_part_fits(NTT_ODD_PARTS[i], P::EXP) {
                // The root of the largest size, and each smaller one its square.
                let order = (NTT_ODD_PARTS[i] as u64) << P::EXP[0];
                let mut root = Self::G.pow((P::P as u64 - 1) / order);
                let mut k = P::EXP[0];
                loop {
                    roots[i][k] = root.from();
                    if k == 0 {
                        break;
                    }
                    root = root.const_mul(root);
                    k -= 1;
                }
            }
            i += 1;
        }
        roots
    };

    // 2^32 mod p, a limb's high half's weight, and its factor for Shoup's multiply.
    pub(super) const SHOUP_R: (u32, u32) = (P::R, shoup_pre(P::R, P::P));

    // The radix-3 butterfly's constant: G3.
    pub(super) const W3: Shoup = Shoup::new(Self::G3.from(), P::P);

    // The radix-5 butterfly's: for g = G5, (g + g^4) / 2, (g^2 + g^3) / 2, (g - g^4) / 2 and
    // (g^2 - g^3) / 2.
    pub(super) const W5: [Shoup; 4] = {
        let g = Self::G5;
        let g2 = g.const_mul(g);
        let g3 = g2.const_mul(g);
        let g4 = g3.const_mul(g);
        let half = Self::HALF;
        let alpha = g.const_add(g4).const_mul(half);
        let beta = g2.const_add(g3).const_mul(half);
        let gamma = g.const_sub(g4).const_mul(half);
        let delta = g2.const_sub(g3).const_mul(half);
        [
            Shoup::new(alpha.from(), P::P),
            Shoup::new(beta.from(), P::P),
            Shoup::new(gamma.from(), P::P),
            Shoup::new(delta.from(), P::P),
        ]
    };

    const fn const_mul(self, rhs: Self) -> Self {
        Self::raw(mul_reduce_mont(self.val, rhs.val, P::P, P::P_INV))
    }

    const fn const_add(self, rhs: Self) -> Self {
        Self::raw(add_mod(self.val, rhs.val, P::P))
    }

    const fn const_sub(self, rhs: Self) -> Self {
        Self::raw(sub_mod(self.val, rhs.val, P::P))
    }

    // The least g past 1 whose order holds every 2, 3 and 5 of P - 1, so g to the (P - 1) / n
    // is a primitive n-th root for each size n the prime has.
    const fn prim_root() -> Self {
        let mut g = Montgomery::ONE;
        let mut found = false;
        while !found {
            g = g.const_add(Self::ONE);
            found = true;
            let mut idx = 0;
            while idx < NTT_RADIX_CNT && found {
                let q = NTT_RADIX[idx] as u64;
                found &= P::EXP[idx] == 0 || g.pow((P::P as u64 - 1) / q).val != P::R;
                idx += 1;
            }
        }
        return g;
    }

    /// Any limb's Montgomery form: its low half by R^2 and its high half by R^3.
    pub const fn to(a: u64) -> Self {
        let lo = mul_reduce_mont(a as u32, P::R_SQR, P::P, P::P_INV);
        let hi = mul_reduce_mont((a >> 32) as u32, P::R_CUB, P::P, P::P_INV);
        Self::raw(add_mod(lo, hi, P::P))
    }

    pub const fn from(self) -> u32 {
        reduce_mont(self.val as u64, P::P, P::P_INV)
    }

    /// The Montgomery form itself: the value times 2^32 mod P.
    #[cfg(test)]
    pub fn val(self) -> u32 {
        self.val
    }

    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                result = result.const_mul(base);
            }
            base = base.const_mul(base);
            exp >>= 1;
        }
        result
    }
}

impl<P: NTTPrime32> Copy for Montgomery<P> {}

impl<P: NTTPrime32> Clone for Montgomery<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: NTTPrime32> PartialEq for Montgomery<P> {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl<P: NTTPrime32> Eq for Montgomery<P> {}

// Each operator and its assigning form, from the const form of the same.
macro_rules! montgomery_ops {
    ($($op:ident $f:ident $assign:ident $f_assign:ident $by:ident;)*) => {$(
        impl<P: NTTPrime32> $op for Montgomery<P> {
            type Output = Self;
            fn $f(self, rhs: Self) -> Self {
                self.$by(rhs)
            }
        }

        impl<P: NTTPrime32> $assign for Montgomery<P> {
            fn $f_assign(&mut self, rhs: Self) {
                *self = self.$by(rhs);
            }
        }
    )*};
}
montgomery_ops! {
    Add add AddAssign add_assign const_add;
    Sub sub SubAssign sub_assign const_sub;
    Mul mul MulAssign mul_assign const_mul;
}

impl<P: NTTPrime32> Neg for Montgomery<P> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::raw(neg_mod(self.val, P::P))
    }
}

// The tier above the pool (`docs/ntt-60bit.md`): three primes under 2^60, whole 64-bit limbs
// as coefficients, Montgomery's multiply with 2^64. Every item of it carries a 64.

/// p's inverse mod 2^64, for p odd.
pub(crate) const fn inv_mod_2_64(p: u64) -> u64 {
    // p is its own inverse mod 8, and each step doubles the bits that are right.
    let mut x = p;
    let mut i = 0;
    while i < 5 {
        x = x.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(x)));
        i += 1;
    }
    x
}

pub(crate) const fn mod_mul64(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

pub(crate) const fn mod_pow64(a: u64, mut exp: u64, p: u64) -> u64 {
    let mut base = a % p;
    let mut result = 1 % p;
    while exp > 0 {
        if exp & 1 == 1 {
            result = mod_mul64(result, base, p);
        }
        base = mod_mul64(base, base, p);
        exp >>= 1;
    }
    result
}

/// a b / 2^64 mod p in (0, 2p), for any a and b under p: Montgomery's reduction without its last
/// subtraction. What the tests hold the pointwise product to.
#[cfg(test)]
pub(crate) const fn mont_mul_lazy64(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let t = mul_wide64(a, b);
    let m = (t as u64).wrapping_mul(p_inv);
    ((t >> 64) as u64).wrapping_sub(mul_hi64(m, p)).wrapping_add(p)
}

/// The same under p.
#[cfg(test)]
pub(crate) const fn mont_mul64(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let r = mont_mul_lazy64(a, b, p, p_inv);
    if r >= p {
        r - p
    } else {
        r
    }
}

/// A root's second word for Shoup's multiply: floor(w 2^64 / p), for w under p.
pub(crate) const fn shoup64(w: u64, p: u64) -> u64 {
    (((w as u128) << 64) / p as u128) as u64
}

/// x w mod p in [0, 2p), for any x and for a root w under p with its second word wq
/// (`shoup64`): three multiplies, where Montgomery's product of two unknowns is four.
#[inline(always)]
pub(crate) const fn mul_shoup64(x: u64, [w, wq]: [u64; 2], p: u64) -> u64 {
    x.wrapping_mul(w).wrapping_sub(mul_hi64(x, wq).wrapping_mul(p))
}

// The least element whose order holds every 2, 3 and 5 of p - 1: each root a transform uses is
// a power of it.
const fn generator64(p: u64) -> u64 {
    let exp = exp_cnt(p - 1);
    let mut g = 2;
    loop {
        let mut found = true;
        let mut idx = 0;
        while idx < NTT_RADIX_CNT {
            let q = NTT_RADIX[idx] as u64;
            found &= exp[idx] == 0 || mod_pow64(g, (p - 1) / q, p) != 1;
            idx += 1;
        }
        if found {
            return g;
        }
        g += 1;
    }
}

/// A prime of the 60-bit tier: its value and its index among the three. Sealed, as the pool's
/// primes are.
pub trait NTTPrime64: Prime64 + Send + Sync {
    const P: u64 = Self::PRIME;
    const IDX: usize;
}

// What the crate knows of a 60-bit prime.
pub trait Prime64: Sized + 'static {
    // Under 2^60: sixteen times it fits a word, which the lazy schedule rests on.
    const PRIME: u64;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::PRIME - 1);
    // The prime's inverse mod 2^64: the positive one, as `mont_mul_lazy64` takes it.
    const P_INV: u64 = inv_mod_2_64(Self::PRIME);
    const R: u64 = ((1u128 << 64) % Self::PRIME as u128) as u64;
    const G: u64 = generator64(Self::PRIME);
    // floor(2^123 / p), from which a root's second word is made with no division.
    const F: u64 = ((1u128 << 123) / Self::PRIME as u128) as u64;
    // floor(2^72 / p): a word's top twelve bits times this, over 2^20, is the word over p or
    // one less (`quotient_step64`).
    const M52: u64 = ((1u128 << 72) / Self::PRIME as u128) as u64;
    // The 15th and the 9th roots of one, w^i at [i], each with its second word: an outer
    // stage's constants and its blocks' twiddles.
    const W15: [[u64; 2]; 15] = unit_roots64::<Self, 15>();
    const W9: [[u64; 2]; 9] = unit_roots64::<Self, 9>();
    // The radix-5 butterfly's five constants (`dft5` in `transform.rs`), each with its second
    // word.
    const K5: [[u64; 2]; 5] = radix5_constants64::<Self>();

    // The process's twiddle tables for the prime.
    fn cache() -> &'static DynNTTCache64<Self>
    where
        Self: NTTPrime64;
}

// Whether a word is brought under 2p by one step on its quotient or by conditional subtracts is the
// target's (`preset.rs`).
pub(crate) use super::preset::QUOTIENT_STEP;

// Any word x brought under 2p with two short multiplies: q, from x's top twelve bits times
// floor(2^72 / p), is floor(x / p) or one less.
#[inline(always)]
pub(crate) const fn quotient_step64(x: u64, m52: u64, p: u64) -> u64 {
    x - (((x >> 52) * m52) >> 20) * p
}

/// w^num for w the primitive den-th root of one that is a power of the prime's generator, as
/// it is (not in Montgomery form). `den` divides Q::P - 1.
pub(crate) const fn root64<Q: Prime64>(num: u64, den: u64) -> u64 {
    debug_assert!((Q::PRIME - 1) % den == 0);
    mod_pow64(Q::G, (Q::PRIME - 1) / den * (num % den), Q::PRIME)
}

// A root with its second word.
const fn shoup_pair64<Q: Prime64>(w: u64) -> [u64; 2] {
    [w, shoup64(w, Q::PRIME)]
}

/// The same for a root worked out at run time, with no division: floor(w F / 2^59) is the
/// second word or up to two less, and what that leaves of w 2^64 says by how much.
#[inline(always)]
pub(crate) fn shoup_of64<Q: Prime64>(w: u64) -> [u64; 2] {
    let q = (mul_wide64(w, Q::F) >> 59) as u64;
    let left = 0u64.wrapping_sub(q.wrapping_mul(Q::PRIME));
    [w, q + (left >= Q::PRIME) as u64 + (left >= 2 * Q::PRIME) as u64]
}

const fn unit_roots64<Q: Prime64, const N: usize>() -> [[u64; 2]; N] {
    let mut out = [[0; 2]; N];
    let mut i = 0;
    while i < N {
        out[i] = shoup_pair64::<Q>(root64::<Q>(i as u64, N as u64));
        i += 1;
    }
    out
}

// With w the primitive fifth root and alpha = w + w^4, beta = w^2 + w^3, gamma = w - w^4,
// delta = w^2 - w^3: -1/4, (alpha - beta)/4, gamma/2, (delta + gamma)/2, (delta - gamma)/2.
const fn radix5_constants64<Q: Prime64>() -> [[u64; 2]; 5] {
    let p = Q::PRIME;
    let w = root64::<Q>(1, 5);
    let w2 = mod_mul64(w, w, p);
    let (w3, w4) = (mod_mul64(w2, w, p), mod_mul64(w2, w2, p));
    let (alpha, beta) = ((w + w4) % p, (w2 + w3) % p);
    let (gamma, delta) = ((w + p - w4) % p, (w2 + p - w3) % p);
    let half = (p + 1) / 2;
    let quarter = mod_mul64(half, half, p);
    [
        shoup_pair64::<Q>(p - quarter),
        shoup_pair64::<Q>(mod_mul64((alpha + p - beta) % p, quarter, p)),
        shoup_pair64::<Q>(mod_mul64(gamma, half, p)),
        shoup_pair64::<Q>(mod_mul64((delta + gamma) % p, half, p)),
        shoup_pair64::<Q>(mod_mul64((delta + p - gamma) % p, half, p)),
    ]
}

/// w^num with its second word, for w the primitive den-th root of one, den one of 1, 3, 5, 9,
/// 15.
#[inline(always)]
pub(crate) fn unit_root64<Q: NTTPrime64>(num: usize, den: usize) -> [u64; 2] {
    match den {
        9 => Q::W9[num % 9],
        _ => Q::W15[num * (15 / den) % 15],
    }
}

// The tier's primes: each one's index, type, twiddle cache and value. All three have
// 45 2^48 dividing p - 1 and are 1 mod 2^32 (which only a GPU's reduction uses).
macro_rules! ntt_primes64 {
    ($m:ident) => {
        $m! {
            0 Q1 DYN_NTT_CACHE_Q1 861313428734607361;  // 17 * 2^50 * 3^2 * 5 + 1
            1 Q2 DYN_NTT_CACHE_Q2 937311672446484481;  // 37 * 2^49 * 3^2 * 5 + 1
            2 Q3 DYN_NTT_CACHE_Q3 1076641785918259201; // 17 * 2^48 * 3^2 * 5^2 + 1
        }
    };
}
pub(crate) use ntt_primes64;

macro_rules! primes64 {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(
            pub struct $name;
            impl Prime64 for $name {
                const PRIME: u64 = $p;
                fn cache() -> &'static DynNTTCache64<Self> {
                    &super::twiddles::$cache
                }
            }
            impl NTTPrime64 for $name {
                const IDX: usize = $idx;
            }
            const _: () = assert!($p < 1u64 << 60 && ($p - 1) % (45u64 << 48) == 0 && $p % (1u64 << 32) == 1);
        )*

        /// The 60-bit tier's primes by index.
        pub const NTT_PRIMES64: [u64; 3] = [$($p),*];
    };
}
ntt_primes64!(primes64);

// The high word of a b from the four products of their halves: what a vector does, and what
// a word does where a 128-bit product is a call (every target without 64-bit registers).
#[cfg(any(not(target_pointer_width = "64"), test))]
#[inline(always)]
pub(crate) const fn mul_hi_halves(a: u64, b: u64) -> u64 {
    const LOW: u64 = 0xffff_ffff;
    let (al, ah, bl, bh) = (a & LOW, a >> 32, b & LOW, b >> 32);
    let (ll, lh, hl, hh) = (al * bl, al * bh, ah * bl, ah * bh);
    let mid = (ll >> 32) + (lh & LOW) + (hl & LOW);
    hh + (lh >> 32) + (hl >> 32) + (mid >> 32)
}

// a b whole: one multiply where the target has 64-bit registers, and of halves elsewhere.
#[inline(always)]
pub(crate) const fn mul_wide64(a: u64, b: u64) -> u128 {
    #[cfg(target_pointer_width = "64")]
    {
        a as u128 * b as u128
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        (mul_hi_halves(a, b) as u128) << 64 | a.wrapping_mul(b) as u128
    }
}

// The high word of a b.
#[inline(always)]
pub(crate) const fn mul_hi64(a: u64, b: u64) -> u64 {
    (mul_wide64(a, b) >> 64) as u64
}

// The 60-bit tier's lanes: one word, or a vector of 64-bit lanes. None of the vector sets has the
// high half of a 64 by 64 product, so each makes it of four 32 by 32 ones. There is no NEON form.
pub(crate) trait Lanes64: Copy {
    const N: usize;
    // The lanes that what a vector leaves of a stretch is done in: half as many where the
    // target has them, or one.
    type Narrow: Lanes64;
    fn splat(x: u64) -> Self;
    unsafe fn load(src: *const u64) -> Self;
    unsafe fn store(self, dst: *mut u64);
    // Sums and differences wrap.
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    // Each lane under 2 kp brought under kp, for kp at most 2^63: the difference's sign says which,
    // so no unsigned compare is needed.
    fn under(self, kp: Self) -> Self;
    // The low and the high word of the lanes' 128-bit products.
    fn mul_lo(self, rhs: Self) -> Self;
    fn mul_hi(self, rhs: Self) -> Self;
    // 2 N (4 N) words that lie in turn, taken apart: lane j of vector k is word 2 j + k (4 j + k).
    // `store4` puts four back.
    unsafe fn load2(src: *const u64) -> [Self; 2];
    unsafe fn load4(src: *const u64) -> [Self; 4];
    unsafe fn store4(x: [Self; 4], dst: *mut u64);
    // The lanes in the opposite order.
    fn reverse(self) -> Self;
    // Each lane under 16p brought under 2p, for the pointwise product: by conditional
    // subtracts, or where `QUOTIENT_STEP` says by the step on its quotient.
    #[inline(always)]
    fn settled<Q: Prime64>(self) -> Self {
        let p = Q::PRIME;
        self.under(Self::splat(8 * p)).under(Self::splat(4 * p)).under(Self::splat(2 * p))
    }
    // The greatest lane: for the kernels' range checks, which only a debug build makes.
    fn top(self) -> u64 {
        let mut lanes = [0; MAX_LANES64];
        unsafe { self.store(lanes.as_mut_ptr()) };
        lanes[..Self::N].iter().copied().fold(0, u64::max)
    }
}

// The most 64-bit lanes a vector has (AVX-512's).
pub(crate) const MAX_LANES64: usize = 8;

// `mul_shoup64` across the lanes, each by a root of its own: x w in [0, 2p) for any x, wq
// being w's second word.
#[inline(always)]
pub(crate) fn shoup_on<V: Lanes64>(x: V, [w, wq]: [V; 2], p: V) -> V {
    x.mul_lo(w).vsub(x.mul_hi(wq).mul_lo(p))
}

// A root's two words in every lane.
#[inline(always)]
pub(crate) fn splat2<V: Lanes64>([w, wq]: [u64; 2]) -> [V; 2] {
    [V::splat(w), V::splat(wq)]
}

impl Lanes64 for u64 {
    const N: usize = 1;
    type Narrow = u64;
    #[inline(always)]
    fn splat(x: u64) -> Self {
        x
    }
    #[inline(always)]
    unsafe fn load(src: *const u64) -> Self {
        *src
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u64) {
        *dst = self
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        self.min(self.wrapping_sub(kp))
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        self.wrapping_mul(rhs)
    }
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        mul_hi64(self, rhs)
    }
    #[inline(always)]
    unsafe fn load2(src: *const u64) -> [Self; 2] {
        [*src, *src.add(1)]
    }
    #[inline(always)]
    unsafe fn load4(src: *const u64) -> [Self; 4] {
        [*src, *src.add(1), *src.add(2), *src.add(3)]
    }
    #[inline(always)]
    unsafe fn store4(x: [Self; 4], dst: *mut u64) {
        (*dst, *dst.add(1), *dst.add(2), *dst.add(3)) = (x[0], x[1], x[2], x[3]);
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        self
    }
    #[inline(always)]
    fn settled<Q: Prime64>(self) -> Self {
        if QUOTIENT_STEP {
            return quotient_step64(self, Q::M52, Q::PRIME);
        }
        let p = Q::PRIME;
        self.under(8 * p).under(4 * p).under(2 * p)
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2x64(core::arch::x86_64::__m256i);

#[cfg(target_arch = "x86_64")]
impl Lanes64 for Avx2x64 {
    const N: usize = 4;
    type Narrow = u64;
    #[inline(always)]
    fn splat(x: u64) -> Self {
        unsafe { Avx2x64(core::arch::x86_64::_mm256_set1_epi64x(x as i64)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const u64) -> Self {
        Avx2x64(core::arch::x86_64::_mm256_loadu_si256(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u64) {
        core::arch::x86_64::_mm256_storeu_si256(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Avx2x64(core::arch::x86_64::_mm256_add_epi64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Avx2x64(core::arch::x86_64::_mm256_sub_epi64(self.0, rhs.0)) }
    }
    // A blend by the difference's own sign bit: the lane where it is set.
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (x, d) = (_mm256_castsi256_pd(self.0), _mm256_castsi256_pd(_mm256_sub_epi64(self.0, kp.0)));
            Avx2x64(_mm256_castpd_si256(_mm256_blendv_pd(d, x, d)))
        }
    }
    // The low halves' product and, shifted up a half, the low word of the two cross products.
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (a, b) = (self.0, rhs.0);
            let cross = _mm256_add_epi64(
                _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), b),
                _mm256_mul_epu32(a, _mm256_srli_epi64::<32>(b)),
            );
            Avx2x64(_mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64::<32>(cross)))
        }
    }
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (a, b, low) = (self.0, rhs.0, _mm256_set1_epi64x(0xffff_ffff));
            let (ah, bh) = (_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(b));
            let (ll, lh) = (_mm256_mul_epu32(a, b), _mm256_mul_epu32(a, bh));
            let (hl, hh) = (_mm256_mul_epu32(ah, b), _mm256_mul_epu32(ah, bh));
            let mid = _mm256_add_epi64(
                _mm256_srli_epi64::<32>(ll),
                _mm256_add_epi64(_mm256_and_si256(lh, low), _mm256_and_si256(hl, low)),
            );
            let carried = _mm256_add_epi64(_mm256_srli_epi64::<32>(lh), _mm256_srli_epi64::<32>(hl));
            Avx2x64(_mm256_add_epi64(_mm256_add_epi64(hh, carried), _mm256_srli_epi64::<32>(mid)))
        }
    }
    // An unpack takes the even (odd) words of each 128-bit half of two vectors, which leaves
    // the halves' middle words crossed.
    #[inline(always)]
    unsafe fn load2(src: *const u64) -> [Self; 2] {
        use core::arch::x86_64::*;
        let (v0, v1) = (Self::load(src).0, Self::load(src.add(4)).0);
        [
            Avx2x64(_mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_unpacklo_epi64(v0, v1))),
            Avx2x64(_mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_unpackhi_epi64(v0, v1))),
        ]
    }
    #[inline(always)]
    unsafe fn load4(src: *const u64) -> [Self; 4] {
        Self::transpose([Self::load(src), Self::load(src.add(4)), Self::load(src.add(8)), Self::load(src.add(12))])
    }
    #[inline(always)]
    unsafe fn store4(x: [Self; 4], dst: *mut u64) {
        let rows = Self::transpose(x);
        for (k, row) in rows.into_iter().enumerate() {
            row.store(dst.add(4 * k));
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Avx2x64(core::arch::x86_64::_mm256_permute4x64_epi64::<0b00_01_10_11>(self.0)) }
    }
}

#[cfg(target_arch = "x86_64")]
impl Avx2x64 {
    // Four vectors of four as the rows of a square, to its columns: taking sixteen words
    // apart by fours, and putting them back, are both this.
    #[inline(always)]
    unsafe fn transpose([r0, r1, r2, r3]: [Self; 4]) -> [Self; 4] {
        use core::arch::x86_64::*;
        let (t0, t1) = (_mm256_unpacklo_epi64(r0.0, r1.0), _mm256_unpackhi_epi64(r0.0, r1.0));
        let (t2, t3) = (_mm256_unpacklo_epi64(r2.0, r3.0), _mm256_unpackhi_epi64(r2.0, r3.0));
        [
            Avx2x64(_mm256_permute2x128_si256::<0x20>(t0, t2)),
            Avx2x64(_mm256_permute2x128_si256::<0x20>(t1, t3)),
            Avx2x64(_mm256_permute2x128_si256::<0x31>(t0, t2)),
            Avx2x64(_mm256_permute2x128_si256::<0x31>(t1, t3)),
        ]
    }
}

// AVX-512F with DQ, whose low multiply of 64-bit lanes is one instruction.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx512x64(core::arch::x86_64::__m512i);

#[cfg(target_arch = "x86_64")]
impl Lanes64 for Avx512x64 {
    const N: usize = 8;
    type Narrow = Avx2x64;
    #[inline(always)]
    fn splat(x: u64) -> Self {
        unsafe { Avx512x64(core::arch::x86_64::_mm512_set1_epi64(x as i64)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const u64) -> Self {
        Avx512x64(core::arch::x86_64::_mm512_loadu_si512(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u64) {
        core::arch::x86_64::_mm512_storeu_si512(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Avx512x64(core::arch::x86_64::_mm512_add_epi64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Avx512x64(core::arch::x86_64::_mm512_sub_epi64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe { Avx512x64(_mm512_min_epu64(self.0, _mm512_sub_epi64(self.0, kp.0))) }
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        unsafe { Avx512x64(core::arch::x86_64::_mm512_mullo_epi64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (a, b, low) = (self.0, rhs.0, _mm512_set1_epi64(0xffff_ffff));
            let (ah, bh) = (_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b));
            let (ll, lh) = (_mm512_mul_epu32(a, b), _mm512_mul_epu32(a, bh));
            let (hl, hh) = (_mm512_mul_epu32(ah, b), _mm512_mul_epu32(ah, bh));
            let mid = _mm512_add_epi64(
                _mm512_srli_epi64::<32>(ll),
                _mm512_add_epi64(_mm512_and_si512(lh, low), _mm512_and_si512(hl, low)),
            );
            let carried = _mm512_add_epi64(_mm512_srli_epi64::<32>(lh), _mm512_srli_epi64::<32>(hl));
            Avx512x64(_mm512_add_epi64(_mm512_add_epi64(hh, carried), _mm512_srli_epi64::<32>(mid)))
        }
    }
    #[inline(always)]
    unsafe fn load2(src: *const u64) -> [Self; 2] {
        let (v0, v1) = (Self::load(src), Self::load(src.add(8)));
        [Self::pick(v0, &PICK64.evens, v1), Self::pick(v0, &PICK64.odds, v1)]
    }
    // In two steps: each pair of vectors to its words by fours, a leg a half, then the
    // halves of two of those together.
    #[inline(always)]
    unsafe fn load4(src: *const u64) -> [Self; 4] {
        let v = [Self::load(src), Self::load(src.add(8)), Self::load(src.add(16)), Self::load(src.add(24))];
        let (e01, o01) = (Self::pick(v[0], &PICK64.fours_low, v[1]), Self::pick(v[0], &PICK64.fours_high, v[1]));
        let (e23, o23) = (Self::pick(v[2], &PICK64.fours_low, v[3]), Self::pick(v[2], &PICK64.fours_high, v[3]));
        [
            Self::pick(e01, &PICK64.low_halves, e23),
            Self::pick(e01, &PICK64.high_halves, e23),
            Self::pick(o01, &PICK64.low_halves, o23),
            Self::pick(o01, &PICK64.high_halves, o23),
        ]
    }
    // The other way: two legs' words in turn, then two of those by pairs.
    #[inline(always)]
    unsafe fn store4([a, b, c, d]: [Self; 4], dst: *mut u64) {
        let (ab_low, ab_high) = (Self::pick(a, &PICK64.turn_low, b), Self::pick(a, &PICK64.turn_high, b));
        let (cd_low, cd_high) = (Self::pick(c, &PICK64.turn_low, d), Self::pick(c, &PICK64.turn_high, d));
        Self::pick(ab_low, &PICK64.pairs_low, cd_low).store(dst);
        Self::pick(ab_low, &PICK64.pairs_high, cd_low).store(dst.add(8));
        Self::pick(ab_high, &PICK64.pairs_low, cd_high).store(dst.add(16));
        Self::pick(ab_high, &PICK64.pairs_high, cd_high).store(dst.add(24));
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self::pick(self, &PICK64.reversed, self) }
    }
}

#[cfg(target_arch = "x86_64")]
impl Avx512x64 {
    // The two-source permute: lane i is word `by[i]` of a's eight and then b's.
    #[inline(always)]
    unsafe fn pick(a: Self, by: &[i64; 8], b: Self) -> Self {
        use core::arch::x86_64::*;
        Avx512x64(_mm512_permutex2var_epi64(a.0, _mm512_loadu_si512(by.as_ptr() as *const _), b.0))
    }
}

// What AVX-512's 64-bit lanes take words apart and put them back by, as plain tables a test can
// follow on any machine.
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) struct Pick64 {
    // Sixteen words to their even ones and their odd ones.
    pub evens: [i64; 8],
    pub odds: [i64; 8],
    // Sixteen words, four blocks of four, to the first two legs a half (the last two).
    pub fours_low: [i64; 8],
    pub fours_high: [i64; 8],
    // Two vectors' low halves together, and their high halves.
    pub low_halves: [i64; 8],
    pub high_halves: [i64; 8],
    // Two vectors' words in turn: of their low halves, and of their high halves.
    pub turn_low: [i64; 8],
    pub turn_high: [i64; 8],
    // Two vectors' pairs of words in turn: of their low halves, and of their high halves.
    pub pairs_low: [i64; 8],
    pub pairs_high: [i64; 8],
    // One vector's words, the last first.
    pub reversed: [i64; 8],
}

#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const PICK64: Pick64 = Pick64 {
    evens: [0, 2, 4, 6, 8, 10, 12, 14],
    odds: [1, 3, 5, 7, 9, 11, 13, 15],
    fours_low: [0, 4, 8, 12, 1, 5, 9, 13],
    fours_high: [2, 6, 10, 14, 3, 7, 11, 15],
    low_halves: [0, 1, 2, 3, 8, 9, 10, 11],
    high_halves: [4, 5, 6, 7, 12, 13, 14, 15],
    turn_low: [0, 8, 1, 9, 2, 10, 3, 11],
    turn_high: [4, 12, 5, 13, 6, 14, 7, 15],
    pairs_low: [0, 1, 8, 9, 2, 3, 10, 11],
    pairs_high: [4, 5, 12, 13, 6, 7, 14, 15],
    reversed: [7, 6, 5, 4, 3, 2, 1, 0],
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct Wasm64(core::arch::wasm32::v128);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Lanes64 for Wasm64 {
    const N: usize = 2;
    type Narrow = u64;
    #[inline(always)]
    fn splat(x: u64) -> Self {
        Wasm64(core::arch::wasm32::u64x2_splat(x))
    }
    #[inline(always)]
    unsafe fn load(src: *const u64) -> Self {
        Wasm64(core::arch::wasm32::v128_load(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut u64) {
        core::arch::wasm32::v128_store(dst as *mut _, self.0)
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        Wasm64(core::arch::wasm32::i64x2_add(self.0, rhs.0))
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        Wasm64(core::arch::wasm32::i64x2_sub(self.0, rhs.0))
    }
    // The lane where the difference's sign, shifted across the word, is set.
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        use core::arch::wasm32::*;
        let d = i64x2_sub(self.0, kp.0);
        Wasm64(v128_bitselect(self.0, d, i64x2_shr(d, 63)))
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        Wasm64(core::arch::wasm32::i64x2_mul(self.0, rhs.0))
    }
    // Each lane's low halves and its high halves are brought together in the low two 32-bit
    // lanes, where a widening multiply gives both lanes' product of them.
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::wasm32::*;
        let (a, b, low) = (self.0, rhs.0, u64x2_splat(0xffff_ffff));
        let (al, ah) = (u32x4_shuffle::<0, 2, 4, 6>(a, a), u32x4_shuffle::<1, 3, 5, 7>(a, a));
        let (bl, bh) = (u32x4_shuffle::<0, 2, 4, 6>(b, b), u32x4_shuffle::<1, 3, 5, 7>(b, b));
        let (ll, lh) = (u64x2_extmul_low_u32x4(al, bl), u64x2_extmul_low_u32x4(al, bh));
        let (hl, hh) = (u64x2_extmul_low_u32x4(ah, bl), u64x2_extmul_low_u32x4(ah, bh));
        let mid = i64x2_add(u64x2_shr(ll, 32), i64x2_add(v128_and(lh, low), v128_and(hl, low)));
        let carried = i64x2_add(u64x2_shr(lh, 32), u64x2_shr(hl, 32));
        Wasm64(i64x2_add(i64x2_add(hh, carried), u64x2_shr(mid, 32)))
    }
    #[inline(always)]
    unsafe fn load2(src: *const u64) -> [Self; 2] {
        use core::arch::wasm32::*;
        let (v0, v1) = (Self::load(src).0, Self::load(src.add(2)).0);
        [Wasm64(u64x2_shuffle::<0, 2>(v0, v1)), Wasm64(u64x2_shuffle::<1, 3>(v0, v1))]
    }
    #[inline(always)]
    unsafe fn load4(src: *const u64) -> [Self; 4] {
        use core::arch::wasm32::*;
        let v = [Self::load(src).0, Self::load(src.add(2)).0, Self::load(src.add(4)).0, Self::load(src.add(6)).0];
        [
            Wasm64(u64x2_shuffle::<0, 2>(v[0], v[2])),
            Wasm64(u64x2_shuffle::<1, 3>(v[0], v[2])),
            Wasm64(u64x2_shuffle::<0, 2>(v[1], v[3])),
            Wasm64(u64x2_shuffle::<1, 3>(v[1], v[3])),
        ]
    }
    #[inline(always)]
    unsafe fn store4([a, b, c, d]: [Self; 4], dst: *mut u64) {
        use core::arch::wasm32::*;
        Wasm64(u64x2_shuffle::<0, 2>(a.0, b.0)).store(dst);
        Wasm64(u64x2_shuffle::<0, 2>(c.0, d.0)).store(dst.add(2));
        Wasm64(u64x2_shuffle::<1, 3>(a.0, b.0)).store(dst.add(4));
        Wasm64(u64x2_shuffle::<1, 3>(c.0, d.0)).store(dst.add(6));
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        Wasm64(core::arch::wasm32::u64x2_shuffle::<1, 0>(self.0, self.0))
    }
}

/// The 64-bit lanes the 60-bit kernels run in on this machine: 8 with AVX-512 (F and DQ), 4 with
/// AVX2, 2 with WebAssembly's SIMD, 1 otherwise.
#[doc(hidden)]
#[inline(always)]
pub fn ntt_lanes64() -> usize {
    match ntt_lanes() {
        #[cfg(target_arch = "x86_64")]
        16 if std::is_x86_feature_detected!("avx512dq") => 8,
        #[cfg(target_arch = "x86_64")]
        8 | 16 => 4,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        4 => 2,
        _ => 1,
    }
}

// The widest form the machine has at or under `most` lanes (`Tuning::lanes64`): past
// AVX-512's eight that is AVX2's four, and under any vector a word at a time.
#[inline(always)]
pub(crate) fn lanes64_within(most: usize) -> usize {
    let lanes = ntt_lanes64();
    if lanes <= most {
        lanes
    } else if lanes == 8 && most >= 4 {
        4
    } else {
        1
    }
}

// A kernel of the 60-bit tier on a prime Q: a struct of its arguments, run in whichever
// lanes.
pub(crate) trait Kernel64<Q> {
    unsafe fn run<V: Lanes64>(self);
}

// `kernel` in the widest lanes the machine has, of at most `most`. `run` and all it calls must be
// `#[inline(always)]` with no closures holding vector work.
#[inline(always)]
pub(crate) fn on_lanes64<Q, K: Kernel64<Q>>(kernel: K, most: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,avx512dq")]
        unsafe fn avx512<Q, K: Kernel64<Q>>(kernel: K) {
            kernel.run::<Avx512x64>()
        }
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<Q, K: Kernel64<Q>>(kernel: K) {
            kernel.run::<Avx2x64>()
        }
        // SAFETY: `ntt_lanes64` gives 8 only where the CPU has AVX-512F and DQ, and 4 only
        // where it has AVX2, and `lanes64_within` gives no form the machine has not.
        match lanes64_within(most) {
            8 => unsafe { avx512::<Q, K>(kernel) },
            4 => unsafe { avx2::<Q, K>(kernel) },
            _ => unsafe { kernel.run::<u64>() },
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    match lanes64_within(most) {
        2 => unsafe { kernel.run::<Wasm64>() },
        _ => unsafe { kernel.run::<u64>() },
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    unsafe {
        debug_assert!(lanes64_within(most) == 1);
        kernel.run::<u64>()
    }
}
