//! The pool's primes and arithmetic mod each: Montgomery's form for constants and the pointwise
//! product, Shoup's multiply by a known factor, the lazy forms the butterflies keep their values
//! in, and all of it over the lanes of a vector.
use super::twiddles::DynNTTCache;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub const NTT_RADIX_CNT: usize = 3;

pub const NTT_RADIX: [usize; NTT_RADIX_CNT] = [2, 3, 5];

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

pub const fn neg_inv_mod_2_32(p: u32) -> u32 {
    let mut x: u32 = 1;
    while x.wrapping_mul(p) != u32::MAX {
        let mut tmp = x.wrapping_mul(p);
        tmp = tmp.wrapping_add(2);
        x = x.wrapping_mul(tmp);
    }
    return x;
}

pub const fn mod_mul(a: u32, b: u32, p: u32) -> u32 {
    ((a as u64 * b as u64) % p as u64) as u32
}

pub const fn mod_pow(a: u32, mut exp: u64, p: u32) -> u32 {
    let mut base = a % p;
    let mut result = 1 % p;
    while exp > 0 {
        if exp & 1 == 1 {
            result = mod_mul(result, base, p);
        }
        base = mod_mul(base, base, p);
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

pub trait NTTPrime: Send + Sync + Sized + 'static {
    // Between 2^29 and 2^30: four times it fits a lane, which the lazy forms need.
    const P: u32;
    // Its place in the pool.
    const IDX: usize;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::P as u64 - 1);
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
    const R: u32 = ((1u64 << 32) % Self::P as u64) as u32;
    const P_INV: u32 = neg_inv_mod_2_32(Self::P);
    const R_SQR: u32 = mod_mul(Self::R, Self::R, Self::P);
    const R_CUB: u32 = mod_mul(Self::R, Self::R_SQR, Self::P);

    // The process's twiddle tables for the prime.
    fn cache() -> &'static DynNTTCache<Self>;
}

// The pool: each prime's index, type, twiddle cache and value; `$m` is handed the list. The
// fewest primes that give every product to 2^23 coefficients five or six transforms within a
// quarter of the cheapest size's cost, and the cheapest such pool (`examples/pool_search.rs`).
macro_rules! ntt_pool {
    ($m:ident) => {
        $m! {
            0 P1 DYN_NTT_CACHE_P1 754974721; // 2^24 * 3^2 * 5 + 1
            1 P2 DYN_NTT_CACHE_P2 880803841; // 7 * 2^23 * 3 * 5 + 1
            2 P3 DYN_NTT_CACHE_P3 943718401; // 2^22 * 3^2 * 5^2 + 1
            3 P4 DYN_NTT_CACHE_P4 802160641; // 17 * 2^20 * 3^2 * 5 + 1
            4 P5 DYN_NTT_CACHE_P5 975175681; // 31 * 2^21 * 3 * 5 + 1
            5 P6 DYN_NTT_CACHE_P6 972029953; // 103 * 2^20 * 3^2 + 1
            6 P7 DYN_NTT_CACHE_P7 924844033; // 49 * 2^21 * 3^2 + 1
            7 P8 DYN_NTT_CACHE_P8 962592769; // 17 * 2^21 * 3^3 + 1
        }
    };
}
pub(crate) use ntt_pool;

/// Something to do with a prime chosen at run time: `with_ntt_prime` calls it with the type.
pub trait NTTPrimeFn {
    type Out;
    fn call<P: NTTPrime>(self) -> Self::Out;
}

macro_rules! pool_primes {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(
            pub struct $name;
            impl NTTPrime for $name {
                const P: u32 = $p;
                const IDX: usize = $idx;
                fn cache() -> &'static DynNTTCache<Self> {
                    &super::twiddles::$cache
                }
            }
            const _: () = assert!($p > 1 << 29 && $p < 1 << 30 && NTT_POOL[$idx] == $p);
        )*

        pub const NTT_POOL_CNT: usize = [$($p as u32),*].len();

        /// The pool's primes by index.
        pub const NTT_POOL: [u32; NTT_POOL_CNT] = [$($p),*];

        /// The powers of 2, 3 and 5 in each pool prime less one.
        pub const NTT_POOL_EXP: [[usize; NTT_RADIX_CNT]; NTT_POOL_CNT] =
            [$(<$name as NTTPrime>::EXP),*];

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
pub struct Shoup {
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
pub const fn shoup_pre(w: u32, p: u32) -> u32 {
    (((w as u64) << 32) / p as u64) as u32
}

/// round(w 2^31 / p), what the rounded multiply wants beside w (`mul_rounded`).
#[inline(always)]
pub const fn rounded_pre(w: u32, p: u32) -> u32 {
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
pub const fn factor(w: u32, p: u32) -> u32 {
    factor_as(<Red as Reduce>::ROUNDED, w, p)
}

/// w d mod p as a signed value in (-p, p), for signed d and f = `rounded_pre(w)`: d w less p
/// times the rounded product of d and f over 2^31. That quotient is off by under a half plus
/// |d| / 2^32, so what is left is under p in size.
#[inline(always)]
pub const fn mul_rounded(d: u32, w: u32, f: u32, p: u32) -> u32 {
    let q = ((d as i32 as i64 * f as i32 as i64 + (1 << 30)) >> 31) as u32;
    w.wrapping_mul(d).wrapping_sub(q.wrapping_mul(p))
}

/// w x mod p in [0, 2p), for any x: the quotient estimate is the true one or one less.
#[inline(always)]
pub const fn mul_shoup(x: u32, w: u32, wp: u32, p: u32) -> u32 {
    let q = ((x as u64 * wp as u64) >> 32) as u32;
    w.wrapping_mul(x).wrapping_sub(q.wrapping_mul(p))
}

/// A limb mod p in [0, 2p): its high half times 2^32, by Shoup's multiply, and its low half.
#[inline(always)]
pub fn limb_residue<P: NTTPrime>(limb: u64) -> u32 {
    let m = Modulus::<u32>::new::<P>();
    load_residue::<u32, P>(limb as u32, (limb >> 32) as u32, &m)
}

// Lanes of u32 and the arithmetic the kernels are written in. A lane on its own (`u32`) is the
// scalar form every vector form must agree with.
pub(crate) trait Lanes: Copy {
    const N: usize;
    // Whether a table's second words are worked out in these lanes (`factors_on`): not where
    // the high multiply is an engine's (WebAssembly: 1.7 times slower under V8) or the lane is
    // one, where a 64-bit product a word does it.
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
    // For a layer whose blocks' halves, of H points, are shorter than a vector: two vectors of
    // its points to every block's first half and every block's second half, lane for lane, and
    // back. H is a power of two under N.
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

// `Lanes::split` as a table, for lanes that shuffle by one: of the 2N points of two vectors,
// which go to each lane of the first halves' vector ([0]) and of the second halves' ([1]), the
// blocks in order. Points under N are the first vector's.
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

/// Caps the lanes the kernels run in, for the whole process: to time one form against another
/// on a machine that has both (AVX2 against AVX-512, either against one lane). `usize::MAX`
/// lifts it. Every form gives the same values, so a cap changes nothing but the time.
#[doc(hidden)]
pub fn set_ntt_lanes_cap(cap: usize) {
    LANES_CAP.store(cap, std::sync::atomic::Ordering::Relaxed);
}

/// The lanes the kernels run in on this machine: 16 with AVX-512, 8 with AVX2, 4 with NEON or
/// WebAssembly's SIMD, 1 with none of them. On x86-64 the CPU is asked; elsewhere it is the
/// target's features.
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
    // H = 4: the low halves and the high. H = 2 and H = 1: the same within each half of a
    // vector, which the shuffles work in, so the lanes come out in an order of their own; a
    // layer's twiddles are laid out by the same shuffle.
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

// `fn name<generics>(args) => kernel` declares `name`, which runs `kernel::<V, generics>(args)`
// on the machine's widest lanes (`ntt_lanes`). The kernel is an `#[inline(always)] unsafe fn`
// whose first type parameter is the lanes.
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
    pub fn new<P: NTTPrime>() -> Self {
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
    // Whether the products are the rounded multiply's, which wants round(w 2^31 / p) beside a
    // factor w, or Shoup's, which wants floor(w 2^32 / p). `factor` and the table builders go
    // by the running policy's.
    const ROUNDED: bool;

    fn mul_diff<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_sum<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_wide<V: Lanes>(x: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V;
    // (x, y) -> (x + y w, x - y w), wide to wide.
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V);

    // a b / 2^32, wide, of narrow a and b: the pointwise product. `p_inv` is p's inverse mod
    // 2^32 (the negative of `NTTPrime::P_INV`).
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

// Products by the rounded multiply (`mul_rounded`): f is round(w 2^31 / p), and the multiply
// takes a signed lane to a signed value in (-p, p), which p added makes narrow. The operand is
// made signed first, for free: a difference of two narrow values is, and a sum or a wide value
// less 2p is. The high half is one instruction on NEON.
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

    // Montgomery's reduction on the signed high multiply: a b and (a b / p mod 2^32) p agree in
    // their low halves, so twice their high halves differ by an even number, half of which is
    // a b / 2^32 mod p exactly. It is in (-p / 2, 3p / 2), which p added makes wide. Six
    // instructions on NEON, against ten for the unsigned form's two high multiplies.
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
pub(crate) fn load_residue<V: Lanes, P: NTTPrime>(lo: V, hi: V, m: &Modulus<V>) -> V {
    let (r, rp) = Montgomery::<P>::SHOUP_R;
    let hi = shoup_lanes(hi, V::splat(r), V::splat(rp), m.p);
    Red::fold(Red::add(Red::narrow(lo, m), hi, m), m)
}

#[repr(transparent)]
#[derive(Debug)]
pub struct Montgomery<P: NTTPrime> {
    pub(super) val: u32,
    _phantom: PhantomData<P>,
}

/// t / 2^32 mod p, for t under p 2^32.
#[inline(always)]
pub const fn reduce_mont(t: u64, p: u32, p_inv: u32) -> u32 {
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
pub const fn mul_reduce_mont(a: u32, b: u32, p: u32, p_inv: u32) -> u32 {
    reduce_mont(a as u64 * b as u64, p, p_inv)
}

#[inline(always)]
pub const fn add_mod(mut a: u32, b: u32, p: u32) -> u32 {
    a += b;
    if a >= p {
        a -= p;
    }
    a
}

#[inline(always)]
pub const fn sub_mod(a: u32, b: u32, p: u32) -> u32 {
    let diff = a.wrapping_sub(b);
    let mask = ((a < b) as u32).wrapping_neg();
    diff.wrapping_add(p & mask)
}

#[inline(always)]
pub const fn neg_mod(a: u32, p: u32) -> u32 {
    let mask = ((a != 0) as u32).wrapping_neg();
    p.wrapping_sub(a) & mask
}

impl<P: NTTPrime> Montgomery<P> {
    const fn raw(val: u32) -> Self {
        Montgomery { val, _phantom: PhantomData }
    }

    pub const ZERO: Self = Self::raw(0);

    pub(super) const ONE: Self = Self::raw(P::R);

    pub(super) const HALF: Self = Self::to((P::P as u64 + 1) / 2);

    pub(super) const G: Self = Self::prim_root();

    // A primitive cube root of one, where P - 1 has a 3.
    pub(super) const G3: Self = Self::G.pow((P::P as u64 - 1) / 3);

    // A primitive fifth root, where it has a 5.
    pub(super) const G5: Self = Self::G.pow((P::P as u64 - 1) / 5);

    // The roots of one the tables are made of: at [i][k], a primitive root of order
    // NTT_ODD_PARTS[i] 2^k (0 where the prime has no such size). Every one a power of G, so a
    // root to the power of a radix is the root of the size that much smaller.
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
    #[inline(always)]
    pub fn val(self) -> u32 {
        self.val
    }

    pub fn fuse_mul_to(a: u64, b: u64) -> Self {
        Self::to(a) * Self::to(b)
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

impl<P: NTTPrime> Copy for Montgomery<P> {}

impl<P: NTTPrime> Clone for Montgomery<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: NTTPrime> PartialEq for Montgomery<P> {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl<P: NTTPrime> Eq for Montgomery<P> {}

// Each operator and its assigning form, from the const form of the same.
macro_rules! montgomery_ops {
    ($($op:ident $f:ident $assign:ident $f_assign:ident $by:ident;)*) => {$(
        impl<P: NTTPrime> $op for Montgomery<P> {
            type Output = Self;
            fn $f(self, rhs: Self) -> Self {
                self.$by(rhs)
            }
        }

        impl<P: NTTPrime> $assign for Montgomery<P> {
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

impl<P: NTTPrime> Neg for Montgomery<P> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::raw(neg_mod(self.val, P::P))
    }
}
