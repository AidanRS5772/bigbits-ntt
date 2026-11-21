//! The three primes, arithmetic mod each in Montgomery form, and its asm kernels.
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub const NTT_RADIX_CNT: usize = 3;

pub const NTT_RADIX: [usize; NTT_RADIX_CNT] = [2, 3, 5];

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

pub const fn neg_inv_mod_2_64(p: u64) -> u64 {
    let mut x: u64 = 1;
    while x.wrapping_mul(p) != u64::MAX {
        let mut tmp = x.wrapping_mul(p);
        tmp = tmp.wrapping_add(2);
        x = x.wrapping_mul(tmp);
    }
    return x;
}

pub const fn split_mul(a: u64, b: u64) -> (u64, u64) {
    const MASK: u64 = (1 << 32) - 1;
    let a0 = a & MASK;
    let a1 = a >> 32;
    let b0 = b & MASK;
    let b1 = b >> 32;
    let mut r11 = a1 * b1;
    let mut r00 = a0 * b0;
    let r10 = a1 * b0;
    let r01 = a0 * b1;
    let (mid_sum, c0) = r10.overflowing_add(r01);
    r11 += mid_sum >> 32;
    if c0 {
        r11 += 1 << 32;
    }
    let (lo_sum, c1) = r00.overflowing_add(mid_sum << 32);
    r00 = lo_sum;
    if c1 {
        r11 += 1;
    }
    (r11, r00)
}

pub const fn mod_mul(a: u64, b: u64, p: u64) -> u64 {
    const MASK: u64 = (1 << 32) - 1;
    let d = p << 1;
    let (mut hi, mut lo) = split_mul(a, b);
    hi = (hi << 1) | (lo >> 63);
    lo <<= 1;
    let n1 = lo >> 32;
    let n0 = lo & MASK;
    let d1 = d >> 32;
    let d0 = d & MASK;

    let mut q = hi / d1;
    let mut r = hi % d1;
    let mut c0 = q * d0;
    let mut c1 = (r << 32) + n1;
    if c0 > c1 {
        q -= 1;
        if d < (c0 - c1) {
            q -= 1;
        }
    }
    q &= MASK;

    let rem = (hi << 32).wrapping_add(n1).wrapping_sub(q.wrapping_mul(d));
    q = rem / d1;
    r = rem % d1;
    c0 = q * d0;
    c1 = (r << 32) + n0;
    if c0 > c1 {
        q -= 1;
        if d < (c0 - c1) {
            q -= 1;
        }
    }
    q &= MASK;

    (rem << 32).wrapping_add(n0).wrapping_sub(q.wrapping_mul(d)) >> 1
}

pub trait NTTPrime: Send + Sync {
    const P: u64;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::P - 1);
    // The largest transform the prime has: every radix to the power it divides P - 1 by.
    const MAX_SIZE: u64 = {
        let (mut n, mut idx) = (1u64, 0);
        while idx < NTT_RADIX_CNT {
            n *= (NTT_RADIX[idx] as u64).pow(Self::EXP[idx] as u32);
            idx += 1;
        }
        n
    };
    const R: u64 = (u64::MAX % Self::P) + 1;
    const P_INV: u64 = neg_inv_mod_2_64(Self::P);
    const R_SQR: u64 = mod_mul(Self::R, Self::R, Self::P);
    const R_CUB: u64 = mod_mul(Self::R, Self::R_SQR, Self::P);
}

// MIN_EXP = [46, 3, 2]
pub struct P1;
impl NTTPrime for P1 {
    const P: u64 = 5937362789990400001;
    // 2^46 * 3^3 * 5^5 + 1
}

pub struct P2;
impl NTTPrime for P2 {
    const P: u64 = 8122312296706867201;
    // 19 * 2^46 * 3^5 * 5^2 + 1
}

pub struct P3;
impl NTTPrime for P3 {
    const P: u64 = 7552325468867788801;
    // 53 * 2^46 * 3^4 * 5^2 + 1
}

// A kernel on this architecture: its asm on x86-64 and AArch64, the portable form elsewhere.
macro_rules! by_arch {
    ($x86:ident, $aarch:ident, $plain:ident($($arg:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        unsafe {
            $x86($($arg),*)
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            $aarch($($arg),*)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            $plain($($arg),*)
        }
    }};
}

#[repr(transparent)]
#[derive(Debug)]
pub struct Montgomery<P: NTTPrime> {
    pub(super) val: u64,
    _phantom: PhantomData<P>,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce_x86(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let t_hi = (t >> 64) as u64;

    let val: u64;

    core::arch::asm!(
        // m = t_lo * p_inv mod 2^64
        "mov {m}, {t_lo}",
        "imul {m}, {p_inv}",

        // rdx:rax = m * p
        "mov rax, {m}",
        "mul {p}",

        // rdx = high(m*p) + t_hi + carry(low(m*p) + t_lo)
        "add rax, {t_lo}",
        "adc rdx, {t_hi}",

        // conditional subtract p
        "mov {tmp}, rdx",
        "sub {tmp}, {p}",
        "cmovnc rdx, {tmp}",

        m = out(reg) _,
        tmp = out(reg) _,

        t_lo = in(reg) t_lo,
        t_hi = in(reg) t_hi,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        out("rax") _,
        out("rdx") val,

        options(nostack, nomem, pure),
    );

    val
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_aarch(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let t_hi = (t >> 64) as u64;

    let val: u64;

    core::arch::asm!(
        // m = t_lo * p_inv mod 2^64
        "mul {m}, {t_lo}, {p_inv}",

        // mp_lo = low64(m * p)
        // mp_hi = high64(m * p)
        "mul {mp_lo}, {m}, {p}",
        "umulh {mp_hi}, {m}, {p}",

        // val = t_hi + mp_hi + carry(t_lo + mp_lo)
        "adds {mp_lo}, {mp_lo}, {t_lo}",
        "adc {val}, {mp_hi}, {t_hi}",

        // conditional subtract p
        "subs {tmp}, {val}, {p}",
        "csel {val}, {tmp}, {val}, hs",

        m = out(reg) _,
        mp_lo = out(reg) _,
        mp_hi = out(reg) _,
        tmp = out(reg) _,

        val = out(reg) val,

        t_lo = in(reg) t_lo,
        t_hi = in(reg) t_hi,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        options(nostack, nomem, pure),
    );

    val
}

#[inline(always)]
pub fn reduce_no_asm(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let m = t_lo.wrapping_mul(p_inv);
    let mp = (m as u128) * (p as u128);

    let mut val = ((t + mp) >> 64) as u64;

    if val >= p {
        val -= p;
    }

    val
}

#[inline]
pub fn reduce_mont(t: u128, p: u64, p_inv: u64) -> u64 {
    by_arch!(reduce_x86, reduce_aarch, reduce_no_asm(t, p, p_inv))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_reduce_x86(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let val: u64;

    core::arch::asm!(
        // rdx:rax = a * b
        "mul {b}",

        // Save t_lo and t_hi
        "mov {t_lo}, rax",
        "mov {t_hi}, rdx",

        // m = t_lo * p_inv mod 2^64
        "mov {m}, rax",
        "imul {m}, {p_inv}",

        // rdx:rax = m * p
        "mov rax, {m}",
        "mul {p}",

        // val = t_hi + high(m*p) + carry(t_lo + low(m*p))
        "add rax, {t_lo}",
        "adc rdx, {t_hi}",

        // Conditional subtract p
        "mov {tmp}, rdx",
        "sub {tmp}, {p}",
        "cmovnc rdx, {tmp}",

        t_lo = out(reg) _,
        t_hi = out(reg) _,
        m = out(reg) _,
        tmp = out(reg) _,

        inout("rax") a => _,
        b = in(reg) b,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        out("rdx") val,

        options(nostack, nomem, pure),
    );

    val
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_reduce_aarch(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let val: u64;

    core::arch::asm!(
        // t = a * b
        "mul {t_lo}, {a}, {b}",
        "umulh {t_hi}, {a}, {b}",

        // m = t_lo * p_inv mod 2^64
        "mul {m}, {t_lo}, {p_inv}",

        // mp = m * p
        "mul {mp_lo}, {m}, {p}",
        "umulh {mp_hi}, {m}, {p}",

        // val = t_hi + mp_hi + carry(t_lo + mp_lo)
        "adds {mp_lo}, {mp_lo}, {t_lo}",
        "adc {val}, {mp_hi}, {t_hi}",

        // if val >= p, val -= p
        "subs {tmp}, {val}, {p}",
        "csel {val}, {tmp}, {val}, hs",

        t_lo = out(reg) _,
        t_hi = out(reg) _,
        m = out(reg) _,
        mp_lo = out(reg) _,
        mp_hi = out(reg) _,
        tmp = out(reg) _,

        val = out(reg) val,

        a = in(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        options(nostack, nomem, pure),
    );

    val
}

#[inline(always)]
pub fn mul_reduce_no_asm(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    reduce_no_asm((a as u128) * (b as u128), p, p_inv)
}

#[inline]
pub(super) fn mul_reduce_mont(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    by_arch!(mul_reduce_x86, mul_reduce_aarch, mul_reduce_no_asm(a, b, p, p_inv))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn add_mod_x86(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "add {a}, {b}",
        "mov {tmp}, {a}",
        "sub {tmp}, {p}",
        "cmovnc {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_mod_aarch(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "add {a}, {a}, {b}",
        "subs {tmp}, {a}, {p}",
        "csel {a}, {tmp}, {a}, hs",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn add_mod_no_asm(mut a: u64, b: u64, p: u64) -> u64 {
    a += b;
    if a >= p {
        a -= p;
    }
    a
}

#[inline]
pub fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    by_arch!(add_mod_x86, add_mod_aarch, add_mod_no_asm(a, b, p))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sub_mod_x86(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "sub {a}, {b}",
        "sbb {tmp}, {tmp}",
        "and {tmp}, {p}",
        "add {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sub_mod_aarch(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "subs {a}, {a}, {b}",
        "csel {tmp}, xzr, {p}, hs",
        "add {a}, {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn sub_mod_no_asm(a: u64, b: u64, p: u64) -> u64 {
    let diff = a.wrapping_sub(b);
    let mask = ((a < b) as u64).wrapping_neg();
    diff.wrapping_add(p & mask)
}

#[inline(always)]
pub fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    by_arch!(sub_mod_x86, sub_mod_aarch, sub_mod_no_asm(a, b, p))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn neg_mod_x86(mut a: u64, p: u64) -> u64 {
    core::arch::asm!(
        "test {a}, {a}",
        "mov {tmp}, {p}",
        "sub {tmp}, {a}",
        "cmovnz {a}, {tmp}",
        a = inout(reg) a,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neg_mod_aarch(mut a: u64, p: u64) -> u64 {
    core::arch::asm!(
        "cmp {a}, #0",
        "sub {tmp}, {p}, {a}",
        "csel {a}, xzr, {tmp}, eq",
        a = inout(reg) a,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn neg_mod_no_asm(a: u64, p: u64) -> u64 {
    let mask = ((a != 0) as u64).wrapping_neg();
    p.wrapping_sub(a) & mask
}

#[inline]
fn neg_mod(a: u64, p: u64) -> u64 {
    by_arch!(neg_mod_x86, neg_mod_aarch, neg_mod_no_asm(a, p))
}

impl<P: NTTPrime> Montgomery<P> {
    pub const ZERO: Self = Montgomery {
        val: 0,
        _phantom: PhantomData,
    };

    pub(super) const ONE: Self = Montgomery {
        val: P::R,
        _phantom: PhantomData,
    };

    pub(super) const HALF: Self = Self::const_to((P::P + 1) / 2);

    pub(super) const G: Self = Self::prim_root();

    pub(super) const G3: Self = Self::G.const_pow((P::P - 1) / 3);

    pub(super) const INV_G3: Self = Self::G3.const_pow(2);

    pub(super) const G5: Self = Self::G.const_pow((P::P - 1) / 5);

    pub(super) const INV_G5: Self = Self::G5.const_pow(4);

    #[inline(always)]
    const fn const_reduce(t_hi: u64, t_lo: u64) -> u64 {
        let m = t_lo.wrapping_mul(P::P_INV);
        let (mp_hi, mp_lo) = split_mul(m, P::P);
        let (_, c) = mp_lo.overflowing_add(t_lo);
        let mut val = t_hi + mp_hi + c as u64;
        if val >= P::P {
            val -= P::P;
        }
        val
    }

    const fn const_to(a: u64) -> Self {
        let (t_hi, t_lo) = split_mul(a, P::R_SQR);
        Montgomery {
            val: Self::const_reduce(t_hi, t_lo),
            _phantom: PhantomData,
        }
    }

    const fn mul_mut(&mut self, rhs: Self) {
        let (t_hi, t_lo) = split_mul(self.val, rhs.val);
        self.val = Self::const_reduce(t_hi, t_lo);
    }

    const fn const_pow(self, pow: u64) -> Self {
        if pow == 0 {
            return Self::ONE;
        } else if pow == 1 {
            return self;
        }
        let mut val = self.const_pow(pow / 2);
        val.mul_mut(val);
        if pow & 1 == 1 {
            val.mul_mut(self);
        }
        return val;
    }

    const fn add_mut(&mut self, rhs: Self) {
        self.val += rhs.val;
        if self.val >= P::P {
            self.val -= P::P;
        }
    }

    const fn prim_root() -> Self {
        let mut g = Montgomery::ONE;
        let mut found = false;
        while !found {
            g.add_mut(Self::ONE);
            found = true;
            let mut idx = 0;
            while idx < NTT_RADIX_CNT && found {
                let q = NTT_RADIX[idx] as u64;
                found &= g.const_pow((P::P - 1) / q).val != P::R;
                idx += 1;
            }
        }
        return g;
    }

    pub fn to(a: u64) -> Self {
        Montgomery {
            val: mul_reduce_mont(a, P::R_SQR, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }

    pub(super) fn to_mut(&mut self) {
        self.val = mul_reduce_mont(self.val, P::R_SQR, P::P, P::P_INV);
    }

    pub fn from(self) -> u64 {
        reduce_mont(self.val as u128, P::P, P::P_INV)
    }

    /// The Montgomery form itself: the value times 2^64 mod P, as a transmuted limb holds it.
    #[inline(always)]
    pub fn val(self) -> u64 {
        self.val
    }

    pub fn fuse_mul_to(a: u64, b: u64) -> Self {
        let c = mul_reduce_mont(a, b, P::P, P::P_INV);
        Montgomery {
            val: mul_reduce_mont(c, P::R_CUB, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }

    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                result *= base;
            }
            base *= base;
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

impl<P: NTTPrime> AddAssign for Montgomery<P> {
    fn add_assign(&mut self, rhs: Self) {
        self.val = add_mod(self.val, rhs.val, P::P);
    }
}

impl<P: NTTPrime> Add for Montgomery<P> {
    type Output = Montgomery<P>;
    fn add(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: add_mod(self.val, rhs.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> SubAssign for Montgomery<P> {
    fn sub_assign(&mut self, rhs: Self) {
        self.val = sub_mod(self.val, rhs.val, P::P);
    }
}

impl<P: NTTPrime> Sub for Montgomery<P> {
    type Output = Montgomery<P>;
    fn sub(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: sub_mod(self.val, rhs.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> Neg for Montgomery<P> {
    type Output = Montgomery<P>;
    fn neg(self) -> Self::Output {
        Montgomery {
            val: neg_mod(self.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> Mul for Montgomery<P> {
    type Output = Montgomery<P>;
    fn mul(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: mul_reduce_mont(self.val, rhs.val, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> MulAssign for Montgomery<P> {
    fn mul_assign(&mut self, rhs: Self) {
        self.val = mul_reduce_mont(self.val, rhs.val, P::P, P::P_INV);
    }
}
