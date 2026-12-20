//! Primes, modular arithmetic, and the vector lanes the kernels run on.
#[cfg(feature = "std")]
use super::twiddles::{DynNTTCache32, DynNTTCache64};
use core::marker::PhantomData;

pub(crate) const NTT_RADIX_CNT: usize = 3;

pub(crate) const NTT_RADIX: [usize; NTT_RADIX_CNT] = [2, 3, 5];

/// Odd parts of the pool's transform lengths: a length is one of these times a power of two.
pub const NTT_ODD_PARTS: [usize; 6] = [1, 3, 5, 9, 15, 27];

/// The 60-bit tier's odd parts: the pool's, 7, and the composites its radices make in turn, the
/// largest prime first (21 = 7 3, 25 = 5 5, 27 = 3 3 3, 45 = 5 3 3, 135 = 5 3 3 3).
pub const NTT_ODD_PARTS64: [usize; 11] = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135];

const _: () = {
    let mut i = 0;
    while i < NTT_ODD_PARTS.len() {
        let mut found = false;
        let mut j = 0;
        while j < NTT_ODD_PARTS64.len() {
            found |= NTT_ODD_PARTS64[j] == NTT_ODD_PARTS[i];
            j += 1;
        }
        assert!(found);
        i += 1;
    }
};

pub const fn exp_cnt(mut p: u64) -> [usize; NTT_RADIX_CNT] {
    let mut exp = [0; NTT_RADIX_CNT];
    let mut idx = 0;
    while idx < NTT_RADIX_CNT {
        let q = NTT_RADIX[idx] as u64;
        while p.is_multiple_of(q) {
            exp[idx] += 1;
            p /= q;
        }
        idx += 1;
    }
    exp
}

pub const fn odd_part_fits(odd: usize, exp: [usize; NTT_RADIX_CNT]) -> bool {
    match odd {
        1 => true,
        3 => exp[1] >= 1,
        5 => exp[2] >= 1,
        9 => exp[1] >= 2,
        15 => exp[1] >= 1 && exp[2] >= 1,
        27 => exp[1] >= 3,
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
    x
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

// A size's index in `NTT_ODD_PARTS` and its twos.
pub(crate) const fn size_parts(size: usize) -> Option<(usize, usize)> {
    parts_among(size, &NTT_ODD_PARTS)
}

pub(crate) const fn size_parts64(size: usize) -> Option<(usize, usize)> {
    parts_among(size, &NTT_ODD_PARTS64)
}

const fn parts_among(size: usize, odds: &[usize]) -> Option<(usize, usize)> {
    if size == 0 {
        return None;
    }
    let twos = size.trailing_zeros() as usize;
    let mut part = 0;
    while part < odds.len() {
        if odds[part] == size >> twos {
            return Some((part, twos));
        }
        part += 1;
    }
    None
}

/// A prime of the pool. Sealed: its constants and tables are `Prime32`'s.
pub trait NTTPrime32: Prime32 + Send + Sync {
    const P: u32 = Self::PRIME;
    const IDX: usize;
}

pub trait Prime32: Sized + 'static {
    // In (2^29, 2^30): 4p fits a lane.
    const PRIME: u32;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::PRIME as u64 - 1);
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

    #[cfg(feature = "std")]
    fn cache() -> &'static DynNTTCache32<Self>
    where
        Self: NTTPrime32;
}

// The pool, handed to `$m`: index, type, table cache, value (`examples/pool_search.rs`).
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
#[cfg(feature = "std")]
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
                #[cfg(feature = "std")]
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

/// A known factor and its second word for this target's multiply (`factor`).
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

#[inline(always)]
pub(crate) const fn rounded_from(floor: u32) -> u32 {
    ((floor as u64 + 1) >> 1) as u32
}

#[inline(always)]
pub(crate) const fn factor_as(rounded: bool, w: u32, p: u32) -> u32 {
    if rounded {
        rounded_pre(w, p)
    } else {
        shoup_pre(w, p)
    }
}

/// The second word this target's policy (`Red`) multiplies by: every table's and `Shoup`'s.
#[inline(always)]
pub(crate) const fn factor(w: u32, p: u32) -> u32 {
    factor_as(<Red as Reduce>::ROUNDED, w, p)
}

/// w d mod p, signed in (-p, p), for signed d and f = `rounded_pre(w)`.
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

/// A limb mod p in [0, 2p).
#[inline(always)]
pub(crate) fn limb_residue<P: NTTPrime32>(limb: u64) -> u32 {
    let m = Modulus::<u32>::new::<P>();
    load_residue::<u32, P>(limb as u32, (limb >> 32) as u32, &m)
}

// u32 lanes the kernels are written in; `u32` is the form every vector form must match.
pub(crate) trait Lanes: Copy {
    const N: usize;
    // Whether tables' second words are made in these lanes (not WebAssembly's or one lane).
    const FACTORS_IN_LANES: bool;
    fn splat(x: u32) -> Self;
    unsafe fn load(src: *const u32) -> Self;
    unsafe fn store(self, dst: *mut u32);
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    fn vmin(self, rhs: Self) -> Self;
    fn mul_lo(self, rhs: Self) -> Self;
    fn mul_hi(self, rhs: Self) -> Self;
    // The rounded policy's (AArch64 NEON): signed product over 2^31, rounded half up.
    #[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
    fn mul_hi_rd(self, _rhs: Self) -> Self {
        unreachable!("this target's policy does not multiply by a rounding high multiply")
    }
    // Twice the product over 2^32 rounded down; half the difference.
    #[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
    fn mul_hi_dbl(self, _rhs: Self) -> Self {
        unreachable!("this target's policy does not multiply by a doubling high multiply")
    }
    #[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
    fn half_sub(self, _rhs: Self) -> Self {
        unreachable!("this target's policy takes no half differences")
    }
    #[inline(always)]
    fn shr1(self) -> Self {
        self.mul_hi(Self::splat(1 << 31))
    }
    fn all_lt(self, bound: u32) -> bool;
    // For a layer with halves of H < N points: two vectors to every block's first and second halves,
    // and back.
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self);
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self);
    unsafe fn load_limbs(src: *const u64) -> (Self, Self);
    fn reverse(self) -> Self;
    // Asks for the line at `ptr` (`ahead`): NEON, AVX2 and AVX-512 do; one lane and WebAssembly not.
    #[inline(always)]
    fn prefetch(_ptr: *const u32) {}
    // Whether this backend provides an 8-wide vectorized 30-bit CRT limb assembly (`assemble_wide8`).
    #[cfg_attr(not(target_pointer_width = "64"), allow(dead_code))]
    const WIDE_CRT: bool = false;
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(target_pointer_width = "64"), allow(dead_code))]
    unsafe fn assemble_wide8<const K: usize>(
        _p: &[u32; 6],
        _two: u64,
        _four: (u64, u64),
        _offset: [u64; 3],
        _signed: bool,
        _block: *const u32,
        _stride: usize,
        _t: usize,
    ) -> ([u64; 8], [u64; 8], [u64; 8]) {
        unreachable!()
    }
}

pub(crate) const MAX_LANES: usize = 16;

// A hint to read the line at `ptr` into the cache: `prfm` on AArch64, `prefetcht0` on x86-64 (SSE,
// so any x86-64 build), nothing elsewhere.
#[inline(always)]
pub(crate) fn ahead<T>(ptr: *const T) {
    // SAFETY: a prefetch faults on no address and writes nothing.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags, readonly))
    };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(ptr as *const i8)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

// `Lanes::split` as a permute table: the points (of 2N) each lane of the first- and second-halves
// vectors takes.
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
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

// `Lanes::join` as a table: each point's source, a first-halves lane or N plus a second-halves lane.
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const fn join_lanes<const N: usize>(h: usize) -> [[u32; N]; 2] {
    let mut out = [[0; N]; 2];
    let mut point = 0;
    while point < 2 * N {
        let lane = point / (2 * h) * h + point % h;
        let from = if point % (2 * h) < h { lane } else { N + lane };
        out[point / N][point % N] = from as u32;
        point += 1;
    }
    out
}

// The build's lanes, fixed at compile time. Only x86-64 built without AVX2 decides at run time (from
// the CPU), and a test build may cap them (`cap_lanes`); those paths may not name the build's form,
// hence `allow(dead_code)`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(dead_code)]
pub(crate) type Vector = Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
pub(crate) type Vector = Wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[allow(dead_code)]
pub(crate) type Vector = Avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512f")))]
#[allow(dead_code)]
pub(crate) type Vector = Avx2;
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "avx2")
)))]
#[allow(dead_code)]
pub(crate) type Vector = u32;

// What an x86-64 CPU has that the build did not ask for, asked of it once: AVX2, AVX-512F and
// AVX-512DQ, by CPUID and XCR0 in `core` alone, bit for bit as `std`'s `is_x86_feature_detected!`
// asks (which a build without `std` does not have). The wrappers of `by_arch!` and `on_lanes64` are
// sound by what this finds, and `test_the_cpu_is_asked_as_std_asks` holds it to `std`'s.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
pub(crate) mod cpu {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU8, Ordering};

    // Set once the CPU has been asked, so nothing found is not zero.
    const ASKED: u8 = 1;
    pub(crate) const AVX2: u8 = 2;
    pub(crate) const AVX512F: u8 = 4;
    pub(crate) const AVX512DQ: u8 = 8;

    static FOUND: AtomicU8 = AtomicU8::new(0);

    // The features found, each its bit: a load of one byte after the first call. Two threads that both
    // ask first store the same byte.
    #[inline(always)]
    pub(crate) fn found() -> u8 {
        match FOUND.load(Ordering::Relaxed) {
            0 => ask(),
            found => found,
        }
    }

    #[cold]
    #[inline(never)]
    fn ask() -> u8 {
        let found = ASKED | features();
        FOUND.store(found, Ordering::Relaxed);
        found
    }

    // A wider register counts only where the system keeps it across a switch: OSXSAVE, then XCR0's SSE
    // and AVX bits for AVX2, and its opmask and two ZMM bits too for AVX-512. `#[target_feature]` takes
    // AVX-512F to bring FMA and F16C with it, which no CPU has to, so AVX-512 counts only with both.
    // Under SGX nothing is asked (CPUID faults in an enclave) and the kernels run a lane at a time.
    //
    // `__cpuid` is a safe fn on newer toolchains (1.99's is) and was an unsafe one: the blocks build on
    // either.
    #[allow(unused_unsafe)]
    fn features() -> u8 {
        if cfg!(target_env = "sgx") {
            return 0;
        }
        // SAFETY: every x86-64 CPU has CPUID.
        let (most, one) = unsafe { (__cpuid(0).eax, __cpuid(1).ecx) };
        let (xsave, osxsave) = (one & (1 << 26) != 0, one & (1 << 27) != 0);
        if most < 7 || !xsave || !osxsave {
            return 0;
        }
        // SAFETY: OSXSAVE says the system has turned XGETBV on.
        let (saved, seven) = unsafe { (_xgetbv(0), __cpuid_count(7, 0).ebx) };
        if saved & 0x6 != 0x6 {
            return 0;
        }
        let mut found = 0;
        let avx = one & (1 << 28) != 0;
        if avx && seven & (1 << 5) != 0 {
            found |= AVX2;
        }
        let (fma, f16c) = (one & (1 << 12) != 0, one & (1 << 29) != 0);
        if found & AVX2 != 0 && saved & 0xe0 == 0xe0 && fma && f16c && seven & (1 << 16) != 0 {
            found |= AVX512F;
            if seven & (1 << 17) != 0 {
                found |= AVX512DQ;
            }
        }
        found
    }
}

/// The lanes the 30-bit kernels run in: the build's form's (16 with AVX-512, 8 with AVX2, 4 with NEON
/// or WebAssembly's SIMD, 1 otherwise), and on x86-64 built without AVX2 what the CPU has.
#[inline(always)]
pub fn ntt_lanes() -> usize {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    let lanes = match cpu::found() {
        found if found & cpu::AVX512F != 0 => 16,
        found if found & cpu::AVX2 != 0 => 8,
        _ => 1,
    };
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let lanes = Vector::N;
    #[cfg(test)]
    let lanes = capped(lanes);
    lanes
}

#[cfg(test)]
static LANES_CAP: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(usize::MAX);

/// In a test build, every kernel in the widest form the machine has at or under `cap` lanes of the
/// 30-bit tier (1: a lane at a time; 8 on an AVX-512 build: AVX2), process-wide, until set again
/// (`usize::MAX`: the build's own). Every form gives the same values, so a test running beside it
/// is not changed.
#[cfg(test)]
pub(crate) fn cap_lanes(cap: usize) {
    LANES_CAP.store(cap, core::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
fn capped(lanes: usize) -> usize {
    let cap = LANES_CAP.load(core::sync::atomic::Ordering::Relaxed);
    if lanes <= cap {
        lanes
    } else if lanes == 16 && cap >= 8 {
        8
    } else {
        1
    }
}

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
        // Saturates, as the instruction does, at -2^31 by -2^31.
        ((self as i32 as i64 * rhs as i32 as i64) >> 31).min(i32::MAX as i64) as u32
    }
    #[inline(always)]
    fn half_sub(self, rhs: Self) -> Self {
        ((self as i32 as i64 - rhs as i32 as i64) >> 1) as u32
    }
    #[inline(always)]
    fn shr1(self) -> Self {
        self >> 1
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[derive(Clone, Copy)]
pub(crate) struct Neon(core::arch::aarch64::uint32x4_t);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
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
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let lo = vmull_u32(vget_low_u32(self.0), vget_low_u32(rhs.0));
            let hi = vmull_high_u32(self.0, rhs.0);
            Neon(vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi)))
        }
    }
    // One instruction; saturates only at -2^31 by -2^31, and factors are positive.
    #[inline(always)]
    fn mul_hi_rd(self, rhs: Self) -> Self {
        use core::arch::aarch64::*;
        unsafe {
            let high = vqrdmulhq_s32(vreinterpretq_s32_u32(self.0), vreinterpretq_s32_u32(rhs.0));
            Neon(vreinterpretq_u32_s32(high))
        }
    }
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
    fn shr1(self) -> Self {
        unsafe { Neon(core::arch::aarch64::vshrq_n_u32::<1>(self.0)) }
    }
    #[inline(always)]
    fn prefetch(ptr: *const u32) {
        ahead(ptr)
    }
    #[inline(always)]
    fn all_lt(self, bound: u32) -> bool {
        unsafe { core::arch::aarch64::vmaxvq_u32(self.0) < bound }
    }
    // H = 1: even lanes and odd. H = 2: low pairs and high.
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::aarch64::*;
        unsafe {
            match H {
                1 => (Neon(vuzp1q_u32(a.0, b.0)), Neon(vuzp2q_u32(a.0, b.0))),
                2 => {
                    let (a, b) = (vreinterpretq_u64_u32(a.0), vreinterpretq_u64_u32(b.0));
                    (Neon(vreinterpretq_u32_u64(vtrn1q_u64(a, b))), Neon(vreinterpretq_u32_u64(vtrn2q_u64(a, b))))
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
                2 => Self::split::<2>(x, y),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        use core::arch::aarch64::*;
        #[cfg(target_endian = "little")]
        {
            let pair = vld2q_u32(src as *const u32);
            (Neon(pair.0), Neon(pair.1))
        }
        #[cfg(target_endian = "big")]
        {
            let (a, b) = (vld1q_u64(src), vld1q_u64(src.add(2)));
            (Neon(vmovn_high_u64(vmovn_u64(a), b)), Neon(vshrn_high_n_u64(vshrn_n_u64(a, 32), b, 32)))
        }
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

// AVX2: in a build that enables it, or in a function compiled for it where the CPU has it.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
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
    // H = 4: low halves and high. H = 2, 1: the same within each 128-bit half; the twiddles follow that
    // order.
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            match H {
                1 => {
                    let (a, b) = (_mm256_castsi256_ps(a.0), _mm256_castsi256_ps(b.0));
                    (Avx2(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88))), Avx2(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD))))
                }
                2 => (Avx2(_mm256_unpacklo_epi64(a.0, b.0)), Avx2(_mm256_unpackhi_epi64(a.0, b.0))),
                4 => (Avx2(_mm256_permute2x128_si256(a.0, b.0, 0x20)), Avx2(_mm256_permute2x128_si256(a.0, b.0, 0x31))),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            match H {
                1 => (Avx2(_mm256_unpacklo_epi32(x.0, y.0)), Avx2(_mm256_unpackhi_epi32(x.0, y.0))),
                2 => Self::split::<2>(x, y),
                4 => Self::split::<4>(x, y),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        use core::arch::x86_64::*;
        let a = _mm256_castsi256_ps(_mm256_loadu_si256(src as *const _));
        let b = _mm256_castsi256_ps(_mm256_loadu_si256(src.add(4) as *const _));
        let lo = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
        let hi = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
        (Avx2(_mm256_permute4x64_epi64(lo, 0b11_01_10_00)), Avx2(_mm256_permute4x64_epi64(hi, 0b11_01_10_00)))
    }
    #[inline(always)]
    fn prefetch(ptr: *const u32) {
        ahead(ptr)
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

// AVX-512F: each shuffle is one two-source permute on `split_lanes`/`join_lanes`.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx512(core::arch::x86_64::__m512i);

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
impl Avx512 {
    const SPLIT: [[[u32; 16]; 2]; 4] =
        [split_lanes(1), split_lanes(2), split_lanes(4), split_lanes(8)];
    const JOIN: [[[u32; 16]; 2]; 4] = [join_lanes(1), join_lanes(2), join_lanes(4), join_lanes(8)];
    const REVERSE: [u32; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

    #[inline(always)]
    fn permute2(a: Self, b: Self, table: &[[u32; 16]; 2]) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            let first = _mm512_loadu_si512(table[0].as_ptr() as *const _);
            let second = _mm512_loadu_si512(table[1].as_ptr() as *const _);
            (Avx512(_mm512_permutex2var_epi32(a.0, first, b.0)), Avx512(_mm512_permutex2var_epi32(a.0, second, b.0)))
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
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        Self::split::<1>(Self::load(src as *const u32), Self::load(src.add(8) as *const u32))
    }
    #[inline(always)]
    fn prefetch(ptr: *const u32) {
        ahead(ptr)
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let order = _mm512_loadu_si512(Self::REVERSE.as_ptr() as *const _);
            Avx512(_mm512_permutexvar_epi32(order, self.0))
        }
    }
    const WIDE_CRT: bool = true;
    #[inline(always)]
    unsafe fn assemble_wide8<const K: usize>(
        p: &[u32; 6],
        two: u64,
        four: (u64, u64),
        offset: [u64; 3],
        signed: bool,
        block: *const u32,
        stride: usize,
        t: usize,
    ) -> ([u64; 8], [u64; 8], [u64; 8]) {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn mul60x60(a: __m512i, b_lo: __m512i, b_hi: __m512i) -> (__m512i, __m512i) {
            let ah = _mm512_shuffle_epi32::<0xF5>(a);
            let ll = _mm512_mul_epu32(a, b_lo);
            let lh = _mm512_mul_epu32(a, b_hi);
            let hl = _mm512_mul_epu32(ah, b_lo);
            let hh = _mm512_mul_epu32(ah, b_hi);
            let sum = _mm512_add_epi64(_mm512_srli_epi64::<32>(ll), _mm512_add_epi64(lh, hl));
            let lo = _mm512_mask_blend_epi32(0xAAAA, ll, _mm512_slli_epi64::<32>(sum));
            let hi = _mm512_add_epi64(hh, _mm512_srli_epi64::<32>(sum));
            (lo, hi)
        }
        #[inline(always)]
        unsafe fn mul60x64(a: __m512i, b_lo: __m512i, b_hi: __m512i, low: __m512i) -> (__m512i, __m512i) {
            let ah = _mm512_shuffle_epi32::<0xF5>(a);
            let ll = _mm512_mul_epu32(a, b_lo);
            let lh = _mm512_mul_epu32(a, b_hi);
            let hl = _mm512_mul_epu32(ah, b_lo);
            let hh = _mm512_mul_epu32(ah, b_hi);
            let s = _mm512_add_epi64(lh, _mm512_srli_epi64::<32>(ll));
            let u = _mm512_add_epi64(hl, _mm512_and_si512(s, low));
            let lo = _mm512_mask_blend_epi32(0xAAAA, ll, _mm512_slli_epi64::<32>(u));
            let hi = _mm512_add_epi64(_mm512_add_epi64(hh, _mm512_srli_epi64::<32>(s)), _mm512_srli_epi64::<32>(u));
            (lo, hi)
        }
        #[inline(always)]
        unsafe fn mul30x64(a: __m512i, b_lo: __m512i, b_hi: __m512i) -> (__m512i, __m512i) {
            let ll = _mm512_mul_epu32(a, b_lo);
            let lh = _mm512_mul_epu32(a, b_hi);
            let s = _mm512_add_epi64(_mm512_srli_epi64::<32>(ll), lh);
            let lo = _mm512_mask_blend_epi32(0xAAAA, ll, _mm512_slli_epi64::<32>(s));
            let hi = _mm512_srli_epi64::<32>(s);
            (lo, hi)
        }
        let splat = |v: u64| _mm512_set1_epi64(v as i64);
        let ld = |j: usize| _mm512_cvtepu32_epi64(_mm256_loadu_si256(block.add(j * stride + t) as *const _));
        let (x0, x1, x2, x3, x4) = (ld(0), ld(1), ld(2), ld(3), ld(4));
        let d0 = _mm512_add_epi64(x0, _mm512_mul_epu32(x1, splat(p[0] as u64)));
        let d1 = _mm512_add_epi64(x2, _mm512_mul_epu32(x3, splat(p[2] as u64)));
        let d2 = if K == 6 {
            _mm512_add_epi64(x4, _mm512_mul_epu32(ld(5), splat(p[4] as u64)))
        } else {
            x4
        };
        let (mid_lo, mid_hi) = mul60x60(d1, splat(two as u32 as u64), splat(two >> 32));
        let (f0l, f0h) = (splat(four.0 as u32 as u64), splat(four.0 >> 32));
        let (f1l, f1h) = (splat(four.1 as u32 as u64), splat(four.1 >> 32));
        let (top_lo_0, top_lo_1, top_hi_0, top_hi_1) = if K == 6 {
            let low = splat(0xffff_ffff);
            let (a0, a1) = mul60x64(d2, f0l, f0h, low);
            let (b0, b1) = mul60x60(d2, f1l, f1h);
            (a0, a1, b0, b1)
        } else {
            let (a0, a1) = mul30x64(d2, f0l, f0h);
            let (b0, b1) = mul30x64(d2, f1l, f1h);
            (a0, a1, b0, b1)
        };
        let one = splat(1);
        let s0 = _mm512_add_epi64(d0, mid_lo);
        let c0 = _mm512_cmplt_epu64_mask(s0, d0);
        let mut l0 = _mm512_add_epi64(s0, top_lo_0);
        let c1 = _mm512_cmplt_epu64_mask(l0, s0);
        let s1 = _mm512_add_epi64(mid_hi, top_lo_1);
        let s1 = _mm512_mask_add_epi64(s1, c0, s1, one);
        let s1 = _mm512_mask_add_epi64(s1, c1, s1, one);
        let mut l1 = _mm512_add_epi64(s1, top_hi_0);
        let c2 = _mm512_cmplt_epu64_mask(l1, s1);
        let mut l2 = _mm512_mask_add_epi64(top_hi_1, c2, top_hi_1, one);
        if signed {
            let (o0, o1, o2) = (splat(offset[0]), splat(offset[1]), splat(offset[2]));
            let zero = _mm512_setzero_si512();
            let b0 = _mm512_cmplt_epu64_mask(l0, o0);
            l0 = _mm512_sub_epi64(l0, o0);
            let b1 = _mm512_cmplt_epu64_mask(l1, o1);
            let t1 = _mm512_sub_epi64(l1, o1);
            let b1x = _mm512_mask_cmpeq_epu64_mask(b0, t1, zero);
            l1 = _mm512_mask_sub_epi64(t1, b0, t1, one);
            let t2 = _mm512_sub_epi64(l2, o2);
            l2 = _mm512_mask_sub_epi64(t2, b1 | b1x, t2, one);
        }
        let (mut r0, mut r1, mut r2) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        _mm512_storeu_si512(r0.as_mut_ptr() as *mut _, l0);
        _mm512_storeu_si512(r1.as_mut_ptr() as *mut _, l1);
        _mm512_storeu_si512(r2.as_mut_ptr() as *mut _, l2);
        (r0, r1, r2)
    }
}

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
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (Wasm(u32x4_shuffle::<0, 2, 4, 6>(a.0, b.0)), Wasm(u32x4_shuffle::<1, 3, 5, 7>(a.0, b.0))),
            2 => (Wasm(u32x4_shuffle::<0, 1, 4, 5>(a.0, b.0)), Wasm(u32x4_shuffle::<2, 3, 6, 7>(a.0, b.0))),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (Wasm(u32x4_shuffle::<0, 4, 1, 5>(x.0, y.0)), Wasm(u32x4_shuffle::<2, 6, 3, 7>(x.0, y.0))),
            2 => Self::split::<2>(x, y),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    unsafe fn load_limbs(src: *const u64) -> (Self, Self) {
        Self::split::<1>(Self::load(src as *const u32), Self::load(src.add(2) as *const u32))
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        Wasm(core::arch::wasm32::u32x4_shuffle::<3, 2, 1, 0>(self.0, self.0))
    }
}

// `fn name<generics>(args) => kernel` declares `name`, running `kernel::<Vector, generics>(args)`. The
// kernel is `#[inline(always)] unsafe fn` with the lanes as its first type parameter. On x86-64 without
// AVX2, and in tests, the lanes are chosen at run time by `ntt_lanes`.
macro_rules! by_arch {
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) => $kernel:ident) => {
        $(#[$attr])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<$($g: $bound),*>($($arg: $ty),*) {
            // SAFETY: `Vector` is a form the target has.
            #[cfg(not(any(test, all(target_arch = "x86_64", not(target_feature = "avx2")))))]
            unsafe {
                $kernel::<$crate::field::Vector, $($g),*>($($arg),*)
            }
            #[cfg(all(any(test, all(target_arch = "x86_64", not(target_feature = "avx2"))), target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512<$($g: $bound),*>($($arg: $ty),*) {
                    $kernel::<$crate::field::Avx512, $($g),*>($($arg),*)
                }
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2<$($g: $bound),*>($($arg: $ty),*) {
                    $kernel::<$crate::field::Avx2, $($g),*>($($arg),*)
                }
                // SAFETY: `ntt_lanes` gives 16 only with AVX-512F, 8 only with AVX2.
                match $crate::field::ntt_lanes() {
                    16 => unsafe { avx512::<$($g),*>($($arg),*) },
                    8 => unsafe { avx2::<$($g),*>($($arg),*) },
                    _ => unsafe { $kernel::<u32, $($g),*>($($arg),*) },
                }
            }
            #[cfg(all(test, not(target_arch = "x86_64")))]
            match $crate::field::ntt_lanes() {
                1 => unsafe { $kernel::<u32, $($g),*>($($arg),*) },
                _ => unsafe { $kernel::<$crate::field::Vector, $($g),*>($($arg),*) },
            }
        }
    };
}
pub(crate) use by_arch;

// Words as the 32-bit points they hold, two a word.
pub(crate) fn as_points(words: &mut [u64]) -> &mut [u32] {
    // SAFETY: a u64 is two u32s, at least as aligned.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u32, 2 * words.len()) }
}

pub(crate) fn as_points_of(words: &[u64]) -> &[u32] {
    unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u32, 2 * words.len()) }
}

// A flag as a type, so no loop tests it.
pub(crate) trait Flag {
    const ON: bool;
}
pub(crate) struct On;
pub(crate) struct Off;
impl Flag for On {
    const ON: bool = true;
}
impl Flag for Off {
    const ON: bool = false;
}

// `typed!(F = fresh, M = minus => body)`: one copy of `body` per combination, each name `On` or `Off`.
macro_rules! typed {
    ($ty:ident = $flag:expr $(, $rest:ident = $more:expr)* => $body:expr) => {
        if $flag {
            type $ty = $crate::field::On;
            $crate::field::typed!($($rest = $more),* => $body)
        } else {
            type $ty = $crate::field::Off;
            $crate::field::typed!($($rest = $more),* => $body)
        }
    };
    (=> $body:expr) => {
        $body
    };
}
pub(crate) use typed;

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

// Shoup's multiply: x w in [0, 2p) for any x, wp = floor(w 2^32 / p).
#[inline(always)]
pub(crate) fn shoup_lanes<V: Lanes>(x: V, w: V, wp: V, p: V) -> V {
    w.mul_lo(x).vsub(x.mul_hi(wp).mul_lo(p))
}

#[inline(always)]
pub(crate) fn shoup_under<V: Lanes>(x: V, w: V, wp: V, p: V) -> V {
    let r = shoup_lanes(x, w, wp, p);
    r.vmin(r.vsub(p))
}

// Lazy reduction policy. Narrow is [0, 2p), wide [0, 4p). add and sub: narrow to wide; fold: wide to
// narrow. mul_diff/mul_sum: (a -+ b) w of narrow a, b; mul_wide: x w of wide x; sub_mul: acc - x w, the
// CRT's step; gs and ct: radix-2 butterflies; pointwise: a b / 2^32. Debug builds check every range.
pub(crate) trait Reduce {
    // Rounded multiply (round(w 2^31 / p)) or Shoup's (floor(w 2^32 / p)).
    const ROUNDED: bool;

    fn mul_diff<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_sum<V: Lanes>(a: V, b: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn mul_wide<V: Lanes>(x: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V;
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V);

    // `p_inv` is p's inverse mod 2^32 (minus `P_INV`).
    fn pointwise<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V;

    // (a b / 2^32) w in [0, 2p).
    #[inline(always)]
    fn pointwise_mul<V: Lanes>(a: V, b: V, p_inv: V, w: V, f: V, m: &Modulus<V>) -> V {
        Self::mul_wide(Self::pointwise(a, b, p_inv, m), w, f, m)
    }

    // (a b / 2^32) w1 w2 in [0, 2p).
    #[inline(always)]
    fn pointwise_mul2<V: Lanes>(a: V, b: V, p_inv: V, (w1, f1): (V, V), (w2, f2): (V, V), m: &Modulus<V>) -> V {
        let turned = Self::pointwise_mul(a, b, p_inv, w1, f1, m);
        Self::mul_wide(turned, w2, f2, m)
    }

    #[inline(always)]
    fn gs<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V) {
        (Self::fold(Self::add(x, y, m), m), Self::mul_diff(x, y, w, f, m))
    }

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

    #[inline(always)]
    fn sub<V: Lanes>(a: V, b: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        a.vadd(m.p2).vsub(b)
    }

    // Any lane is under 8p: one correction by 4p, one by 2p.
    #[inline(always)]
    fn narrow<V: Lanes>(x: V, m: &Modulus<V>) -> V {
        let x = x.vmin(x.vsub(m.p2.vadd(m.p2)));
        x.vmin(x.vsub(m.p2))
    }
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "neon", not(test)), allow(dead_code))]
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

    #[inline(always)]
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(acc.all_lt(2 * m.q));
        acc.vadd(m.p2).vsub(shoup_lanes(x, w, f, m.p))
    }

    // Montgomery's reduction without the last subtraction: (0, 2p).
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

// The rounded multiply takes a signed lane to (-p, p); adding p makes it narrow.
#[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
pub(crate) struct Rounded;

impl Rounded {
    #[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
    #[inline(always)]
    fn signed<V: Lanes>(d: V, w: V, f: V, m: &Modulus<V>) -> V {
        w.mul_lo(d).vsub(d.mul_hi_rd(f).mul_lo(m.p))
    }

    // Montgomery's reduction on the doubling high multiply, signed in (-p/2, 3p/2).
    #[cfg_attr(all(not(all(target_arch = "aarch64", target_feature = "neon")), not(test)), allow(dead_code))]
    #[inline(always)]
    fn pointwise_signed<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V {
        debug_assert!(a.all_lt(2 * m.q) && b.all_lt(2 * m.q));
        let quotient = a.mul_lo(b).mul_lo(p_inv);
        a.mul_hi_dbl(b).half_sub(quotient.mul_hi_dbl(m.p))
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

    #[inline(always)]
    fn sub_mul<V: Lanes>(acc: V, x: V, w: V, f: V, m: &Modulus<V>) -> V {
        debug_assert!(acc.all_lt(2 * m.q) && x.all_lt(1 << 31));
        acc.vadd(m.p).vsub(w.mul_lo(x)).vadd(x.mul_hi_rd(f).mul_lo(m.p))
    }

    // Montgomery's reduction on the doubling high multiply: (-p/2, 3p/2), plus p is wide.
    #[inline(always)]
    fn pointwise<V: Lanes>(a: V, b: V, p_inv: V, m: &Modulus<V>) -> V {
        Self::pointwise_signed(a, b, p_inv, m).vadd(m.p)
    }

    #[inline(always)]
    fn pointwise_mul<V: Lanes>(a: V, b: V, p_inv: V, w: V, f: V, m: &Modulus<V>) -> V {
        Self::signed(Self::pointwise_signed(a, b, p_inv, m), w, f, m).vadd(m.p)
    }

    #[inline(always)]
    fn pointwise_mul2<V: Lanes>(a: V, b: V, p_inv: V, (w1, f1): (V, V), (w2, f2): (V, V), m: &Modulus<V>) -> V {
        let turned = Self::signed(Self::pointwise_signed(a, b, p_inv, m), w1, f1, m);
        Self::signed(turned, w2, f2, m).vadd(m.p)
    }

    #[inline(always)]
    fn ct<V: Lanes>(x: V, y: V, w: V, f: V, m: &Modulus<V>) -> (V, V) {
        debug_assert!(y.all_lt(4 * m.q));
        let a = Self::fold(x, m).vadd(m.p);
        let b = Self::signed(y.vsub(m.p2), w, f, m);
        (a.vadd(b), a.vsub(b))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) type Red = Rounded;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
pub(crate) type Red = Lazy;

// A limb's narrow residue from its halves; the high half times 2^32 by Shoup's multiply.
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

impl<P: NTTPrime32> Montgomery<P> {
    const fn raw(val: u32) -> Self {
        Montgomery { val, _phantom: PhantomData }
    }

    pub(super) const ONE: Self = Self::raw(P::R);

    pub(super) const HALF: Self = Self::to((P::P as u64).div_ceil(2));

    pub(super) const G: Self = Self::to(generator(P::P as u64, &[3, 5]));

    pub(super) const G3: Self = Self::G.pow((P::P as u64 - 1) / 3);

    pub(super) const G5: Self = Self::G.pow((P::P as u64 - 1) / 5);

    // [i][k]: a root of order NTT_ODD_PARTS[i] 2^k (0 where the prime has none), a power of G.
    pub(super) const ROOTS: [[u32; 32]; NTT_ODD_PARTS.len()] = {
        let mut roots = [[0; 32]; NTT_ODD_PARTS.len()];
        let mut i = 0;
        while i < NTT_ODD_PARTS.len() {
            if odd_part_fits(NTT_ODD_PARTS[i], P::EXP) {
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

    pub(super) const SHOUP_R: (u32, u32) = (P::R, shoup_pre(P::R, P::P));

    pub(super) const W3: Shoup = Shoup::new(Self::G3.from(), P::P);

    // For g = G5: (g + g^4) / 2, (g^2 + g^3) / 2, (g - g^4) / 2, (g^2 - g^3) / 2.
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

// The 60-bit tier: three primes under 2^60 on whole limbs.

/// p's inverse mod 2^64, for p odd.
pub(crate) const fn inv_mod_2_64(p: u64) -> u64 {
    // Newton's iteration: p is its own inverse mod 8.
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

/// a b / 2^64 mod p in (0, 2p) for a, b under p: lazy Montgomery, what the tests hold the pointwise
/// product to.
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

/// x w mod p in [0, 2p) for any x and a root w with second word wq (`shoup64`).
#[inline(always)]
pub(crate) const fn mul_shoup64(x: u64, [w, wq]: [u64; 2], p: u64) -> u64 {
    x.wrapping_mul(w).wrapping_sub(mul_hi64(x, wq).wrapping_mul(p))
}

const ROOT_PRIMES64: [u64; 3] = [3, 5, 7];

// The least g whose order holds every 2 and every one of these primes in p - 1.
const fn generator(p: u64, primes: &[u64]) -> u64 {
    const fn holds(g: u64, q: u64, p: u64) -> bool {
        !(p - 1).is_multiple_of(q) || mod_pow64(g, (p - 1) / q, p) != 1
    }
    let mut g = 2;
    loop {
        let mut found = holds(g, 2, p);
        let mut idx = 0;
        while idx < primes.len() {
            found &= holds(g, primes[idx], p);
            idx += 1;
        }
        if found {
            return g;
        }
        g += 1;
    }
}

/// A 60-bit prime. Sealed, as the pool's are.
pub trait NTTPrime64: Prime64 + Send + Sync {
    const P: u64 = Self::PRIME;
    const IDX: usize;
}

pub trait Prime64: Sized + 'static {
    // In (2^59, 2^60): 16p fits a word, and a word is under 32p.
    const PRIME: u64;
    const P_INV: u64 = inv_mod_2_64(Self::PRIME);
    const R: u64 = ((1u128 << 64) % Self::PRIME as u128) as u64;
    const G: u64 = generator(Self::PRIME, &ROOT_PRIMES64);
    // floor(2^123 / p): second words with no division.
    const F: u64 = ((1u128 << 123) / Self::PRIME as u128) as u64;
    const M52: u64 = ((1u128 << 72) / Self::PRIME as u128) as u64;
    // The 135th, 25th and 21st roots of one with second words; every odd part divides one.
    const W135: [[u64; 2]; 135] = unit_roots64::<Self, 135>();
    const W25: [[u64; 2]; 25] = unit_roots64::<Self, 25>();
    const W21: [[u64; 2]; 21] = unit_roots64::<Self, 21>();
    // The radix-5 butterfly's constants (`dft5`), with second words.
    const K5: [[u64; 2]; 5] = radix5_constants64::<Self>();
    const K7: [[u64; 2]; 8] = radix7_constants64::<Self>();

    #[cfg(feature = "std")]
    fn cache() -> &'static DynNTTCache64<Self>
    where
        Self: NTTPrime64;
}

pub(crate) use super::preset::QUOTIENT_STEP;

// Any word under 2p: its top twelve bits times floor(2^72 / p), over 2^20, is floor(x / p) or one less.
#[inline(always)]
pub(crate) const fn quotient_step64(x: u64, m52: u64, p: u64) -> u64 {
    x - (((x >> 52) * m52) >> 20) * p
}

/// w^num for w the primitive den-th root (a power of G), plain, not Montgomery. `den` divides p -
/// 1.
pub(crate) const fn root64<Q: Prime64>(num: u64, den: u64) -> u64 {
    debug_assert!((Q::PRIME - 1) % den == 0);
    mod_pow64(Q::G, (Q::PRIME - 1) / den * (num % den), Q::PRIME)
}

const fn shoup_pair64<Q: Prime64>(w: u64) -> [u64; 2] {
    [w, shoup64(w, Q::PRIME)]
}

/// The same at run time with no division: floor(w F / 2^59) is the second word or up to two less,
/// and the remainder says which.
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

// For the fifth root w, a = w + w^4, b = w^2 + w^3, c = w - w^4, d = w^2 - w^3: -1/4, (a - b)/4, c/2,
// (d + c)/2, (d - c)/2.
const fn radix5_constants64<Q: Prime64>() -> [[u64; 2]; 5] {
    let p = Q::PRIME;
    let w = root64::<Q>(1, 5);
    let w2 = mod_mul64(w, w, p);
    let (w3, w4) = (mod_mul64(w2, w, p), mod_mul64(w2, w2, p));
    let (alpha, beta) = ((w + w4) % p, (w2 + w3) % p);
    let (gamma, delta) = ((w + p - w4) % p, (w2 + p - w3) % p);
    let half = p.div_ceil(2);
    let quarter = mod_mul64(half, half, p);
    [
        shoup_pair64::<Q>(p - quarter),
        shoup_pair64::<Q>(mod_mul64((alpha + p - beta) % p, quarter, p)),
        shoup_pair64::<Q>(mod_mul64(gamma, half, p)),
        shoup_pair64::<Q>(mod_mul64((delta + gamma) % p, half, p)),
        shoup_pair64::<Q>(mod_mul64((delta + p - gamma) % p, half, p)),
    ]
}

// For the seventh root w, C_m = (w^m + w^-m) / 2, S_m = (w^m - w^-m) / 2, s = (S_1 + S_2 + S_4) / 3:
// -1/6, C_m + 1/6, then s, S_m - s.
const fn radix7_constants64<Q: Prime64>() -> [[u64; 2]; 8] {
    let p = Q::PRIME;
    let half = p.div_ceil(2);
    let sixth = mod_pow64(6, p - 2, p);
    const fn part<Q: Prime64>(m: usize, odd: bool, half: u64) -> u64 {
        let p = Q::PRIME;
        let (up, down) = (root64::<Q>(m as u64, 7), root64::<Q>(7 - m as u64, 7));
        mod_mul64((up + if odd { p - down } else { down }) % p, half, p)
    }
    let s = [part::<Q>(1, true, half), part::<Q>(2, true, half), part::<Q>(4, true, half)];
    let mean = mod_mul64((s[0] + s[1] + s[2]) % p, mod_pow64(3, p - 2, p), p);
    let mut k = [[0; 2]; 8];
    k[0] = shoup_pair64::<Q>(p - sixth);
    k[4] = shoup_pair64::<Q>(mean);
    let mut i = 0;
    while i < 3 {
        k[1 + i] = shoup_pair64::<Q>((part::<Q>(i + 1, false, half) + sixth) % p);
        k[5 + i] = shoup_pair64::<Q>((s[i] + p - mean) % p);
        i += 1;
    }
    k
}

/// w^num with its second word, for w the primitive den-th root, den dividing 135, 25 or 21.
#[inline(always)]
pub(crate) fn unit_root64<Q: NTTPrime64>(num: usize, den: usize) -> [u64; 2] {
    if 135 % den == 0 {
        Q::W135[num % den * (135 / den)]
    } else if 25 % den == 0 {
        Q::W25[num % den * (25 / den)]
    } else {
        assert!(21 % den == 0, "no table holds the {den}th roots");
        Q::W21[num % den * (21 / den)]
    }
}

// The 60-bit primes: index, type, table cache, value. In (2^59, 2^60), 4725 2^41 | p - 1, and 1 mod
// 2^32.
macro_rules! ntt_primes64 {
    ($m:ident) => {
        $m! {
            0 Q1 DYN_NTT_CACHE_Q1 654594247596441601; // 4725 * 63 * 2^41 + 1
            1 Q2 DYN_NTT_CACHE_Q2 758498096421273601; // 4725 * 73 * 2^41 + 1
            2 Q3 DYN_NTT_CACHE_Q3 924744254541004801; // 4725 * 89 * 2^41 + 1
        }
    };
}
#[cfg(feature = "std")]
pub(crate) use ntt_primes64;

macro_rules! primes64 {
    ($($idx:literal $name:ident $cache:ident $p:literal;)*) => {
        $(
            pub struct $name;
            impl Prime64 for $name {
                const PRIME: u64 = $p;
                #[cfg(feature = "std")]
                fn cache() -> &'static DynNTTCache64<Self> {
                    &super::twiddles::$cache
                }
            }
            impl NTTPrime64 for $name {
                const IDX: usize = $idx;
            }
            const _: () = assert!($p > 1u64 << 59 && $p < 1u64 << 60 && ($p - 1) % (4725u64 << 41) == 0 && $p % (1u64 << 32) == 1);
        )*

        /// The 60-bit tier's primes by index.
        pub const NTT_PRIMES64: [u64; 3] = [$($p),*];
    };
}
ntt_primes64!(primes64);

// The high word of a b from four half products.
#[cfg(any(not(target_pointer_width = "64"), test))]
#[inline(always)]
pub(crate) const fn mul_hi_halves(a: u64, b: u64) -> u64 {
    const LOW: u64 = 0xffff_ffff;
    let (al, ah, bl, bh) = (a & LOW, a >> 32, b & LOW, b >> 32);
    let (ll, lh, hl, hh) = (al * bl, al * bh, ah * bl, ah * bh);
    let mid = (ll >> 32) + (lh & LOW) + (hl & LOW);
    hh + (lh >> 32) + (hl >> 32) + (mid >> 32)
}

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

#[inline(always)]
pub(crate) const fn mul_hi64(a: u64, b: u64) -> u64 {
    (mul_wide64(a, b) >> 64) as u64
}

// The 60-bit tier's lanes. No vector set has a 64-bit high multiply; each builds it of four 32-bit
// ones.
pub(crate) trait Lanes64: Copy {
    const N: usize;
    // What a vector leaves of a stretch: half as many lanes, or one.
    type Narrow: Lanes64;
    fn splat(x: u64) -> Self;
    unsafe fn load(src: *const u64) -> Self;
    unsafe fn store(self, dst: *mut u64);
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    fn vxor(self, rhs: Self) -> Self;
    // Each lane under 2kp brought under kp (kp at most 2^63), by the difference's sign.
    fn under(self, kp: Self) -> Self;
    // Each lane brought under kp for any u64 `self` and `kp` (used for 16p > 2^63).
    #[inline(always)]
    fn under_any(self, kp: Self) -> Self {
        self.under(kp)
    }
    fn mul_lo(self, rhs: Self) -> Self;
    fn mul_hi(self, rhs: Self) -> Self;
    // Product with a 60-bit prime `p = 1 + ph * 2^32` (`0 < ph = p >> 32 < 2^32 - 1`).
    #[inline(always)]
    fn mul_lo_p(self, p: Self) -> Self {
        self.mul_lo(p)
    }
    #[inline(always)]
    fn mul_hi_p(self, p: Self) -> Self {
        self.mul_hi(p)
    }
    // `self - q.mul_lo_p(p)`: kept separate so AVX2 does not fold `-(q * p)` into `q * (-p)`.
    #[inline(always)]
    fn sub_mul_lo_p(self, q: Self, p: Self) -> Self {
        self.vsub(q.mul_lo_p(p))
    }
    // `self - m.mul_hi_p(p)`: kept separate so AVX2 does not fold `-(xh * ph)` into `xh * (-ph)`.
    #[inline(always)]
    fn sub_mul_hi_p(self, m: Self, p: Self) -> Self {
        self.vsub(m.mul_hi_p(p))
    }
    // Words in turn taken apart: lane j of vector k is word 2 j + k (4 j + k).
    unsafe fn load2(src: *const u64) -> [Self; 2];
    unsafe fn load4(src: *const u64) -> [Self; 4];
    unsafe fn store4(x: [Self; 4], dst: *mut u64);
    fn reverse(self) -> Self;
    // Each lane under 16p brought under 2p.
    #[inline(always)]
    fn settled<Q: Prime64>(self) -> Self {
        let p = Q::PRIME;
        self.under(Self::splat(8 * p)).under(Self::splat(4 * p)).under(Self::splat(2 * p))
    }
    fn top(self) -> u64 {
        let mut lanes = [0; MAX_LANES64];
        unsafe { self.store(lanes.as_mut_ptr()) };
        lanes[..Self::N].iter().copied().fold(0, u64::max)
    }
}

pub(crate) const MAX_LANES64: usize = 8;

#[inline(always)]
pub(crate) fn shoup_on<V: Lanes64>(x: V, [w, wq]: [V; 2], p: V) -> V {
    x.mul_lo(w).sub_mul_lo_p(x.mul_hi(wq), p)
}

#[inline(always)]
pub(crate) fn splat2<V: Lanes64>([w, wq]: [u64; 2]) -> [V; 2] {
    [V::splat(w), V::splat(wq)]
}

#[inline(always)]
pub(crate) fn splat4<V: Lanes64>([a, b, c, d]: [u64; 4]) -> [V; 4] {
    [V::splat(a), V::splat(b), V::splat(c), V::splat(d)]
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
    fn vxor(self, rhs: Self) -> Self {
        self ^ rhs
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
    #[inline(always)]
    fn vxor(self, rhs: Self) -> Self {
        unsafe { Avx2x64(core::arch::x86_64::_mm256_xor_si256(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (x, d) = (_mm256_castsi256_pd(self.0), _mm256_castsi256_pd(_mm256_sub_epi64(self.0, kp.0)));
            Avx2x64(_mm256_castpd_si256(_mm256_blendv_pd(d, x, d)))
        }
    }
    #[inline(always)]
    fn under_any(self, kp: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let sign = _mm256_set1_epi64x(i64::MIN);
            let lt = _mm256_cmpgt_epi64(_mm256_xor_si256(kp.0, sign), _mm256_xor_si256(self.0, sign));
            let d = _mm256_sub_epi64(self.0, kp.0);
            Avx2x64(_mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(d), _mm256_castsi256_pd(self.0), _mm256_castsi256_pd(lt))))
        }
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let (a, b) = (self.0, rhs.0);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64::<32>(a), b), _mm256_mul_epu32(a, _mm256_srli_epi64::<32>(b)));
            Avx2x64(_mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64::<32>(cross)))
        }
    }
    #[inline(always)]
    fn mul_hi(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            // Shuffle odd 32-bit halves with `vpshufd` so LLVM keeps `vpmuludq` vectorized
            // rather than folding splat `rhs` into scalar `mulq`.
            let (a, b, low) = (self.0, rhs.0, _mm256_set1_epi64x(0xffff_ffff));
            let (ah, bh) = (_mm256_shuffle_epi32::<0xF5>(a), _mm256_shuffle_epi32::<0xF5>(b));
            let (ll, lh) = (_mm256_mul_epu32(a, b), _mm256_mul_epu32(a, bh));
            let (hl, hh) = (_mm256_mul_epu32(ah, b), _mm256_mul_epu32(ah, bh));
            let t = _mm256_add_epi64(lh, _mm256_srli_epi64::<32>(ll));
            let u = _mm256_add_epi64(hl, _mm256_and_si256(t, low));
            Avx2x64(_mm256_add_epi64(_mm256_add_epi64(hh, _mm256_srli_epi64::<32>(t)), _mm256_srli_epi64::<32>(u)))
        }
    }
    #[inline(always)]
    fn mul_lo_p(self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm256_srli_epi64::<32>(p.0);
            let xh = _mm256_srli_epi64::<32>(self.0);
            let hi = _mm256_add_epi64(xh, _mm256_mul_epu32(self.0, ph));
            Avx2x64(_mm256_blend_epi32::<0xaa>(self.0, _mm256_slli_epi64::<32>(hi)))
        }
    }
    #[inline(always)]
    fn mul_hi_p(self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm256_srli_epi64::<32>(p.0);
            let xh = _mm256_srli_epi64::<32>(self.0);
            let mid = _mm256_add_epi64(xh, _mm256_mul_epu32(self.0, ph));
            Avx2x64(_mm256_add_epi64(_mm256_mul_epu32(xh, ph), _mm256_srli_epi64::<32>(mid)))
        }
    }
    #[inline(always)]
    fn sub_mul_lo_p(self, q: Self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm256_srli_epi64::<32>(p.0);
            let t = _mm256_sub_epi64(self.0, q.0);
            Avx2x64(_mm256_sub_epi64(t, _mm256_slli_epi64::<32>(_mm256_mul_epu32(q.0, ph))))
        }
    }
    #[inline(always)]
    fn sub_mul_hi_p(self, m: Self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm256_srli_epi64::<32>(p.0);
            let xh = _mm256_srli_epi64::<32>(m.0);
            let mid = _mm256_add_epi64(xh, _mm256_mul_epu32(m.0, ph));
            let neg_ph = _mm256_sub_epi64(_mm256_set1_epi64x(1i64 << 32), ph);
            let t = _mm256_sub_epi64(self.0, _mm256_srli_epi64::<32>(mid));
            let t = _mm256_add_epi64(t, _mm256_mul_epu32(xh, neg_ph));
            Avx2x64(_mm256_sub_epi64(t, _mm256_slli_epi64::<32>(xh)))
        }
    }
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
    // Rows of a 4x4 square to columns.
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

// AVX-512F with DQ, for its one-instruction low multiply.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512dq")), not(test)), allow(dead_code))]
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
    fn vxor(self, rhs: Self) -> Self {
        unsafe { Avx512x64(core::arch::x86_64::_mm512_xor_si512(self.0, rhs.0)) }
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
            // Shuffle odd 32-bit halves with `vpshufd` so LLVM keeps `vpmuludq` vectorized
            // rather than folding splat `rhs` into scalar `mulq`.
            let (a, b, low) = (self.0, rhs.0, _mm512_set1_epi64(0xffff_ffff));
            let (ah, bh) = (_mm512_shuffle_epi32::<0xF5>(a), _mm512_shuffle_epi32::<0xF5>(b));
            let (ll, lh) = (_mm512_mul_epu32(a, b), _mm512_mul_epu32(a, bh));
            let (hl, hh) = (_mm512_mul_epu32(ah, b), _mm512_mul_epu32(ah, bh));
            let t = _mm512_add_epi64(lh, _mm512_srli_epi64::<32>(ll));
            let u = _mm512_add_epi64(hl, _mm512_and_si512(t, low));
            Avx512x64(_mm512_add_epi64(_mm512_add_epi64(hh, _mm512_srli_epi64::<32>(t)), _mm512_srli_epi64::<32>(u)))
        }
    }
    #[inline(always)]
    fn mul_lo_p(self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm512_srli_epi64::<32>(p.0);
            Avx512x64(_mm512_add_epi64(self.0, _mm512_slli_epi64::<32>(_mm512_mul_epu32(self.0, ph))))
        }
    }
    #[inline(always)]
    fn mul_hi_p(self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm512_srli_epi64::<32>(p.0);
            let xh = _mm512_srli_epi64::<32>(self.0);
            let mid = _mm512_add_epi64(xh, _mm512_mul_epu32(self.0, ph));
            Avx512x64(_mm512_add_epi64(_mm512_mul_epu32(xh, ph), _mm512_srli_epi64::<32>(mid)))
        }
    }
    #[inline(always)]
    fn sub_mul_lo_p(self, q: Self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm512_srli_epi64::<32>(p.0);
            let t = _mm512_sub_epi64(self.0, q.0);
            Avx512x64(_mm512_sub_epi64(t, _mm512_slli_epi64::<32>(_mm512_mul_epu32(q.0, ph))))
        }
    }
    #[inline(always)]
    fn sub_mul_hi_p(self, m: Self, p: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ph = _mm512_srli_epi64::<32>(p.0);
            let xh = _mm512_srli_epi64::<32>(m.0);
            let mid = _mm512_add_epi64(xh, _mm512_mul_epu32(m.0, ph));
            let neg_ph = _mm512_sub_epi64(_mm512_set1_epi64(1i64 << 32), ph);
            let t = _mm512_sub_epi64(self.0, _mm512_srli_epi64::<32>(mid));
            let t = _mm512_add_epi64(t, _mm512_mul_epu32(xh, neg_ph));
            Avx512x64(_mm512_sub_epi64(t, _mm512_slli_epi64::<32>(xh)))
        }
    }
    #[inline(always)]
    unsafe fn load2(src: *const u64) -> [Self; 2] {
        let (v0, v1) = (Self::load(src), Self::load(src.add(8)));
        [Self::pick(v0, &PICK64.evens, v1), Self::pick(v0, &PICK64.odds, v1)]
    }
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
    #[inline(always)]
    #[cfg_attr(all(target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512dq")), not(test)), allow(dead_code))]
    unsafe fn pick(a: Self, by: &[i64; 8], b: Self) -> Self {
        use core::arch::x86_64::*;
        Avx512x64(_mm512_permutex2var_epi64(a.0, _mm512_loadu_si512(by.as_ptr() as *const _), b.0))
    }
}

// AVX-512's 64-bit permutes as tables, which a test can follow anywhere.
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512dq")), not(test)), allow(dead_code))]
pub(crate) struct Pick64 {
    pub evens: [i64; 8],
    pub odds: [i64; 8],
    pub fours_low: [i64; 8],
    pub fours_high: [i64; 8],
    pub low_halves: [i64; 8],
    pub high_halves: [i64; 8],
    pub turn_low: [i64; 8],
    pub turn_high: [i64; 8],
    pub pairs_low: [i64; 8],
    pub pairs_high: [i64; 8],
    pub reversed: [i64; 8],
}

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512dq")), not(test)), allow(dead_code))]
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
    #[inline(always)]
    fn vxor(self, rhs: Self) -> Self {
        Wasm64(core::arch::wasm32::v128_xor(self.0, rhs.0))
    }
    #[inline(always)]
    fn under(self, kp: Self) -> Self {
        use core::arch::wasm32::*;
        let d = i64x2_sub(self.0, kp.0);
        Wasm64(v128_bitselect(self.0, d, i64x2_shr(d, 63)))
    }
    #[inline(always)]
    fn under_any(self, kp: Self) -> Self {
        use core::arch::wasm32::*;
        let sign = u64x2_splat(1u64 << 63);
        let lt = i64x2_gt(v128_xor(kp.0, sign), v128_xor(self.0, sign));
        Wasm64(v128_bitselect(self.0, i64x2_sub(self.0, kp.0), lt))
    }
    #[inline(always)]
    fn mul_lo(self, rhs: Self) -> Self {
        Wasm64(core::arch::wasm32::i64x2_mul(self.0, rhs.0))
    }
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
    fn mul_lo_p(self, p: Self) -> Self {
        use core::arch::wasm32::*;
        let ph = u32x4_shuffle::<1, 1, 3, 3>(p.0, p.0);
        Wasm64(i64x2_add(self.0, u64x2_shl(i32x4_mul(self.0, ph), 32)))
    }
    #[inline(always)]
    fn mul_hi_p(self, p: Self) -> Self {
        use core::arch::wasm32::*;
        let ph = u32x4_shuffle::<1, 3, 1, 3>(p.0, p.0);
        let xl_xh = u32x4_shuffle::<0, 2, 1, 3>(self.0, self.0);
        let xh = u64x2_shr(self.0, 32);
        let mid = i64x2_add(xh, u64x2_extmul_low_u32x4(xl_xh, ph));
        Wasm64(i64x2_add(u64x2_extmul_high_u32x4(xl_xh, ph), u64x2_shr(mid, 32)))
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

// The 60-bit tier's form of the build: AVX-512 needs DQ; AArch64 has none.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
#[allow(dead_code)]
pub(crate) type Vector64 = Avx512x64;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512dq"))))]
#[allow(dead_code)]
pub(crate) type Vector64 = Avx2x64;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
pub(crate) type Vector64 = Wasm64;
#[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx2"), all(target_arch = "wasm32", target_feature = "simd128"))))]
#[allow(dead_code)]
pub(crate) type Vector64 = u64;

/// The 64-bit lanes the 60-bit kernels run in: 8 with AVX-512 (F and DQ), 4 with AVX2, 2 with
/// WebAssembly's SIMD, 1 otherwise; the build's, or on x86-64 built without AVX2 the CPU's.
#[doc(hidden)]
#[inline(always)]
pub fn ntt_lanes64() -> usize {
    let dq = cfg!(target_feature = "avx512dq");
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    let dq = dq || cpu::found() & cpu::AVX512DQ != 0;
    match ntt_lanes() {
        16 if dq => 8,
        8 | 16 if cfg!(target_arch = "x86_64") => 4,
        4 if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) => 2,
        _ => 1,
    }
}

pub(crate) trait Kernel64<Q> {
    unsafe fn run<V: Lanes64>(self);
}

// `kernel` in `Vector64`, as `by_arch!` runs a 30-bit kernel. `run` and all under it must be
// `#[inline(always)]` with no closures holding vector work.
#[inline(always)]
pub(crate) fn on_lanes64<Q, K: Kernel64<Q>>(kernel: K) {
    // SAFETY: `Vector64` is a form the target has.
    #[cfg(not(any(test, all(target_arch = "x86_64", not(target_feature = "avx2")))))]
    unsafe {
        kernel.run::<Vector64>()
    }
    #[cfg(all(any(test, all(target_arch = "x86_64", not(target_feature = "avx2"))), target_arch = "x86_64"))]
    {
        #[target_feature(enable = "avx512f,avx512dq")]
        unsafe fn avx512<Q, K: Kernel64<Q>>(kernel: K) {
            kernel.run::<Avx512x64>()
        }
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<Q, K: Kernel64<Q>>(kernel: K) {
            kernel.run::<Avx2x64>()
        }
        // SAFETY: `ntt_lanes64` gives 8 only with AVX-512F and DQ, 4 only with AVX2.
        match ntt_lanes64() {
            8 => unsafe { avx512::<Q, K>(kernel) },
            4 => unsafe { avx2::<Q, K>(kernel) },
            _ => unsafe { kernel.run::<u64>() },
        }
    }
    #[cfg(all(test, target_arch = "wasm32", target_feature = "simd128"))]
    match ntt_lanes64() {
        2 => unsafe { kernel.run::<Wasm64>() },
        _ => unsafe { kernel.run::<u64>() },
    }
    #[cfg(all(test, not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))))]
    unsafe {
        kernel.run::<u64>()
    }
}
