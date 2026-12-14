//! Spectra kept between calls: operands' forward transforms on a plan's primes, sums of their
//! shifted, scaled and signed products, and the way back through the CRT. A spectrum is lazy, in the
//! stages' order, and counts the 2^-32 (2^-64) factors its products carry.
use super::convolution::{crt32_stretches, crt64_stretches, forward32, forward64, plan_holding, point_on, point_settled_on, pointwise32, pointwise64, Plan};
use super::crt::{pow2_mod32, pow2_mod64, ScaledCrt32, ScaledCrt64, CRT32, CRT64};
use super::field::{
    as_points, as_points_of, by_arch, typed, Flag, mod_mul32, mod_pow32, mod_pow64, mul_shoup64, on_lanes64, shoup_of64, shoup_on, shoup_pre,
    shoup_under, size_parts64, splat2, with_ntt_prime, Kernel64, Lanes, Lanes64, Modulus, NTTPrime32, NTTPrime64, NTTPrimeFn, Off, On, Red,
    Reduce, Shoup, NTT_ODD_PARTS64, Q1, Q2, Q3,
};
use super::size::{
    Bound, NttError, NttSizes, MAX_LEN32_FIVE, MAX_LEN32_SIX, MAX_LEN64, MAX_SIGNED_BITS32, MAX_SIGNED_BITS64, NTT_MAX_PRIMES, POINTS32,
    SPECTRUM_POINTS64, TABLE_POINTS64,
};
use super::transform::{each_stretch, pass64, pool_grain, stretches, transform32_on, transform64, under, Reduced, Shared, BLOCK_RESIDUES, ODD_MAX};
use super::twiddles::{
    factor_of, factors, ntt_root32, ntt_root64, scale, times_steps64, with_tables32, with_tables64, Lent, LentTables32, LentTables64,
    NTTBackward,
};
use super::{gpu_here, join, join3, placed, Device, Tuning};
use core::marker::PhantomData;
use core::mem::MaybeUninit;

/// Whether a term adds or takes away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

/// Transforms kept for a batch of products: every operand's spectrum on the primes and sizes one
/// plan holds, sums of their products made in the spectrum, and one way back each. What a batch
/// of products that share operands runs on, where each product its own call would transform every
/// operand again.
///
/// A plan is made for the coefficients its results may have (`min_len`: each prime runs at a size
/// of at least that many points) and what they are under ([`Bound`], signed or not), which sets
/// how many primes it takes. A spectrum lives in memory the caller lends
/// ([`spectrum_len`](Self::spectrum_len) words).
///
/// A result is exact where nothing wraps onto it: [`invert`](Self::invert) and
/// [`invert_band`](Self::invert_band) assert that each coefficient they read is below `min_len`
/// and that no term reaches `min_len` past it (a term of operands of a and b limbs, shifted by d,
/// reaches a + b - 1 + d).
///
/// ```
/// use bigbits_ntt::{Bound, Sign, SpectrumPlan, Tuning};
///
/// // x y - 2^64 y^2, for x = 3 + 2^64 and y = 5: coefficients 15 and 5 - 25 = -20.
/// let (x, y) = ([3u64, 1], [5u64]);
/// let plan = SpectrumPlan::cpu64(3, Bound::Signed(140), &Tuning::default())?;
/// let mut store = vec![0u64; 3 * plan.spectrum_len()];
/// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
/// let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
/// let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
/// let mut sum = plan.zeroed(acc);
/// sum.mul_add(&sx, &sy);
/// sum.mul_add_shifted(&sy, &sy, 64, Sign::Minus);
/// let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
/// plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
/// // Each coefficient as 192-bit two's complement: 15, then -20.
/// assert_eq!((lo, mid, hi), ([15, (-20i64) as u64], [0, u64::MAX], [0, u64::MAX]));
/// # Ok::<(), bigbits_ntt::NttError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SpectrumPlan<'t> {
    plan: Plan,
    min_len: usize,
    bound: Bound,
    device: Device,
    lent: Option<Lent<'t>>,
    tuning: Tuning,
}

impl SpectrumPlan<'static> {
    /// On the CPU, choosing the 30-bit or 60-bit tier from `tuning.wide()` and each tier's reach,
    /// matching [`Product::new`](crate::Product::new). On the process's twiddle tables: in a build
    /// with `std`.
    #[cfg(feature = "std")]
    pub fn cpu(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError> {
        if super::reaches(tuning.wide, min_len) {
            if let Ok(plan) = Self::cpu64(min_len, bound, tuning) {
                return Ok(plan);
            }
            Self::cpu32(min_len, bound, tuning)
        } else {
            Self::cpu32(min_len, bound, tuning).or_else(|_| Self::cpu64(min_len, bound, tuning))
        }
    }

    /// On the CPU, on the pool of 30-bit primes: five or six, each at the cheapest of its sizes from
    /// `min_len` points, whose product holds `bound`. On the process's twiddle tables: in a build
    /// with `std` (without it, [`cpu32_in`](SpectrumPlan::cpu32_in)).
    #[cfg(feature = "std")]
    pub fn cpu32(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(true, min_len, bound, Device::Cpu, tuning)
    }

    /// On the CPU, on the three 60-bit primes, at the least size from `min_len` points. On the
    /// process's twiddle tables: in a build with `std` (without it,
    /// [`cpu64_in`](SpectrumPlan::cpu64_in)).
    #[cfg(feature = "std")]
    pub fn cpu64(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(false, min_len, bound, Device::Cpu, tuning)
    }

    /// On a GPU (built with the `wgpu` feature), on the pool of 30-bit primes as
    /// [`cpu32`](Self::cpu32) chooses them: its spectra live on the device, in
    /// [`DeviceStorage`] the caller makes of the plan ([`device_storage`](Self::device_storage)),
    /// and every call runs there. [`NttError::NoDevice`] where there is none.
    pub fn gpu32(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(true, min_len, bound, Device::Gpu, tuning)
    }

    /// On a GPU, on the three 60-bit primes, as [`gpu32`](Self::gpu32) is on the pool's.
    pub fn gpu64(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError> {
        Self::on(false, min_len, bound, Device::Gpu, tuning)
    }

    fn on(pool: bool, min_len: usize, bound: Bound, device: Device, tuning: &Tuning) -> Result<Self, NttError> {
        if device == Device::Gpu && !gpu_here() {
            return Err(NttError::NoDevice);
        }
        let plan = plan_holding(pool, min_len.max(1), bound)?;
        Ok(SpectrumPlan { plan, min_len, bound, device, lent: None, tuning: *tuning })
    }

    /// The `u64` words of tables [`cpu32_in`](SpectrumPlan::cpu32_in) takes for these: a
    /// transform's length for each prime.
    pub fn table_len32(min_len: usize, bound: Bound) -> Result<usize, NttError> {
        Ok(Self::lens32(min_len, bound)?.0)
    }

    /// The `u64` words of tables [`cpu64_in`](SpectrumPlan::cpu64_in) takes for these: two a point
    /// of the transform for each of the three primes.
    pub fn table_len64(min_len: usize, bound: Bound) -> Result<usize, NttError> {
        Ok(Self::lens64(min_len, bound)?.0)
    }

    /// The `u64` words one 30-bit spectrum takes for these: the same as
    /// [`spectrum_len`](Self::spectrum_len) of a 30-bit plan made for them.
    pub fn spectrum_len32(min_len: usize, bound: Bound) -> Result<usize, NttError> {
        Ok(Self::lens32(min_len, bound)?.1)
    }

    /// The `u64` words one 60-bit spectrum takes for these: the same as
    /// [`spectrum_len`](Self::spectrum_len) of a 60-bit plan made for them.
    pub fn spectrum_len64(min_len: usize, bound: Bound) -> Result<usize, NttError> {
        Ok(Self::lens64(min_len, bound)?.1)
    }

    /// Returns `(table_len, spectrum_len)` for a 30-bit plan in a single planning pass.
    pub fn lens32(min_len: usize, bound: Bound) -> Result<(usize, usize), NttError> {
        let plan = plan_holding(true, min_len.max(1), bound)?;
        Ok((plan.table_len(), plan.spectrum_len()))
    }

    /// Returns `(table_len, spectrum_len)` for a 60-bit plan in a single planning pass.
    pub fn lens64(min_len: usize, bound: Bound) -> Result<(usize, usize), NttError> {
        let plan = plan_holding(false, min_len.max(1), bound)?;
        Ok((plan.table_len(), plan.spectrum_len()))
    }

    /// Max coefficients held by 5 primes of the 30-bit pool (`15 << 21 = 31_457_280`).
    pub const MAX_LEN32_FIVE: usize = MAX_LEN32_FIVE;
    /// Max coefficients held by 6 primes of the 30-bit pool (`9 << 21 = 18_874_368`).
    pub const MAX_LEN32_SIX: usize = MAX_LEN32_SIX;
    /// Max coefficients held by the 60-bit tier (`135 << 41` on 64-bit; `21 << 21 = 44_040_192` on
    /// 32-bit targets so `6 * n` words fit one slice).
    pub const MAX_LEN64: usize = MAX_LEN64;
    /// Max signed bit bound (`Bound::Signed(bits)`) held by six 30-bit primes (`177`).
    pub const MAX_SIGNED_BITS32: u32 = MAX_SIGNED_BITS32;
    /// Max signed bit bound (`Bound::Signed(bits)`) held by the three 60-bit primes (`177`).
    pub const MAX_SIGNED_BITS64: u32 = MAX_SIGNED_BITS64;

    /// With [`TABLE_EXTRA32`](Self::TABLE_EXTRA32), the line a 30-bit plan's tables are under:
    /// [`table_len32`](Self::table_len32) is at most `TABLE_SLOPE32 * min_len / 2 +
    /// TABLE_EXTRA32` words, whatever the bound, at every length the tier takes. So
    /// `TABLE_SLOPE32 * N + TABLE_EXTRA32` words hold them for a plan of 2 N coefficients, the
    /// product of two operands of N limbs: a slope counts the words a limb of each of the two,
    /// and is even. For a caller whose memory is sized when it is compiled
    /// ([`Product::TABLE_SLOPE`](crate::Product::TABLE_SLOPE) shows how). This target's, from its
    /// cost table and proved against it when the crate is built: a slope of 16 on AArch64 and
    /// x86-64, of 18 on WebAssembly.
    pub const TABLE_SLOPE32: usize = 2 * POINTS32.0;
    /// See [`TABLE_SLOPE32`](Self::TABLE_SLOPE32).
    pub const TABLE_EXTRA32: usize = POINTS32.1;
    /// With [`SPECTRUM_EXTRA32`](Self::SPECTRUM_EXTRA32), the line a 30-bit plan's spectrum is
    /// under: [`spectrum_len`](Self::spectrum_len) is at most `SPECTRUM_SLOPE32 * min_len / 2 +
    /// SPECTRUM_EXTRA32` words (half the tables': a point is half a word). 8 on AArch64 and
    /// x86-64, 10 on WebAssembly.
    pub const SPECTRUM_SLOPE32: usize = 2 * POINTS32.0.div_ceil(2);
    /// See [`SPECTRUM_SLOPE32`](Self::SPECTRUM_SLOPE32).
    pub const SPECTRUM_EXTRA32: usize = POINTS32.1.div_ceil(2);
    /// With [`TABLE_EXTRA64`](Self::TABLE_EXTRA64), the line a 60-bit plan's tables are under:
    /// [`table_len64`](Self::table_len64) is at most `TABLE_SLOPE64 * min_len / 2 +
    /// TABLE_EXTRA64` words, to 135 2^38 coefficients (about 3.7 10^13; the tier's sizes are
    /// further apart past that). The same on every target: 14 and 6.
    pub const TABLE_SLOPE64: usize = 2 * TABLE_POINTS64.0;
    /// See [`TABLE_SLOPE64`](Self::TABLE_SLOPE64).
    pub const TABLE_EXTRA64: usize = TABLE_POINTS64.1;
    /// With [`SPECTRUM_EXTRA64`](Self::SPECTRUM_EXTRA64), the line a 60-bit plan's spectrum is
    /// under: [`spectrum_len`](Self::spectrum_len) is at most `SPECTRUM_SLOPE64 * min_len / 2 +
    /// SPECTRUM_EXTRA64` words, as [`TABLE_SLOPE64`](Self::TABLE_SLOPE64). 8 and 3.
    pub const SPECTRUM_SLOPE64: usize = 2 * SPECTRUM_POINTS64.0;
    /// See [`SPECTRUM_SLOPE64`](Self::SPECTRUM_SLOPE64).
    pub const SPECTRUM_EXTRA64: usize = SPECTRUM_POINTS64.1;

    /// Worst-case [`table_len32`](Self::table_len32) for `min_len` coefficients:
    /// `(TABLE_SLOPE32 / 2) * min_len + TABLE_EXTRA32`.
    pub const fn max_table_len32(min_len: usize) -> usize {
        min_len.saturating_mul(Self::TABLE_SLOPE32 / 2).saturating_add(Self::TABLE_EXTRA32)
    }

    /// Worst-case [`spectrum_len32`](Self::spectrum_len32) for `min_len` coefficients:
    /// `(SPECTRUM_SLOPE32 / 2) * min_len + SPECTRUM_EXTRA32`.
    pub const fn max_spectrum_len32(min_len: usize) -> usize {
        min_len.saturating_mul(Self::SPECTRUM_SLOPE32 / 2).saturating_add(Self::SPECTRUM_EXTRA32)
    }

    /// Worst-case [`table_len64`](Self::table_len64) for `min_len` coefficients (to 135 2^38):
    /// `(TABLE_SLOPE64 / 2) * min_len + TABLE_EXTRA64`.
    pub const fn max_table_len64(min_len: usize) -> usize {
        min_len.saturating_mul(Self::TABLE_SLOPE64 / 2).saturating_add(Self::TABLE_EXTRA64)
    }

    /// Worst-case [`spectrum_len64`](Self::spectrum_len64) for `min_len` coefficients (to 135 2^38):
    /// `(SPECTRUM_SLOPE64 / 2) * min_len + SPECTRUM_EXTRA64`.
    pub const fn max_spectrum_len64(min_len: usize) -> usize {
        min_len.saturating_mul(Self::SPECTRUM_SLOPE64 / 2).saturating_add(Self::SPECTRUM_EXTRA64)
    }
}

impl<'t> SpectrumPlan<'t> {
    /// `cpu32` with its twiddle tables built in `tables` (at least
    /// [`table_len32`](SpectrumPlan::table_len32) words, which need not be zeroed), which the plan
    /// holds while it lives. The process's cache is neither read nor grown, and a call that stays
    /// off the pool allocates nothing. Tables too short panic here.
    pub fn cpu32_in(min_len: usize, bound: Bound, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, NttError> {
        let mut plan: SpectrumPlan<'t> = SpectrumPlan::on(true, min_len, bound, Device::Cpu, tuning)?;
        plan.lent = Some(plan.plan.lend(tables, tuning));
        Ok(plan)
    }

    /// `cpu64` with its twiddle tables built in `tables` (at least
    /// [`table_len64`](SpectrumPlan::table_len64) words), as
    /// [`cpu32_in`](SpectrumPlan::cpu32_in)'s are. The tables are whole, whatever
    /// [`leaf_roots64`](Tuning::leaf_roots64).
    pub fn cpu64_in(min_len: usize, bound: Bound, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, NttError> {
        let mut plan: SpectrumPlan<'t> = SpectrumPlan::on(false, min_len, bound, Device::Cpu, tuning)?;
        plan.lent = Some(plan.plan.lend(tables, tuning));
        Ok(plan)
    }

    /// The coefficients its spectra stand for, `min_len`: every prime's size is at least that.
    pub fn len(&self) -> usize {
        self.min_len
    }

    /// Whether it was made for no coefficients.
    pub fn is_empty(&self) -> bool {
        self.min_len == 0
    }

    /// What its results are under.
    pub fn bound(&self) -> Bound {
        self.bound
    }

    /// The `u64` words a spectrum takes: in host storage on a CPU plan, in a [`DeviceStorage`] on a
    /// GPU plan. Under a line in the plan's length
    /// ([`SPECTRUM_SLOPE32`](SpectrumPlan::SPECTRUM_SLOPE32),
    /// [`SPECTRUM_SLOPE64`](SpectrumPlan::SPECTRUM_SLOPE64)); storage may be longer.
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    /// Runs a multi-call spectrum session (`ops` transform-equivalents) under a single rayon pool
    /// hand-off when `ops * plan_points` reaches the tier's pool floor (`pool_from` / `pool_from64`),
    /// passing a scoped plan whose pool placement is already active. Spectra made on the outer plan
    /// and on the scoped plan share the same plan identity and combine freely.
    ///
    /// On GPU plans, when `ops == 0`, in `no_std`, or on a 1-thread pool, runs `f(self)` directly
    /// where called.
    pub fn scope<R: Send>(&self, ops: usize, f: impl FnOnce(&Self) -> R + Send) -> R {
        if self.device == Device::Gpu || ops == 0 {
            return f(self);
        }
        let (points, floor) = match self.plan {
            Plan::Pool(sizes) => (sizes.points(), self.tuning.pool_from),
            Plan::Wide(n) => (n.saturating_mul(3), self.tuning.pool_from64),
        };
        placed(floor, points.saturating_mul(ops), &self.tuning, |t| {
            let scoped = SpectrumPlan { tuning: *t, ..*self };
            f(&scoped)
        })
    }

    /// One spectrum's room on a GPU plan's device, which the caller holds and lends to
    /// [`forward`](Self::forward) or [`zeroed`](Self::zeroed) as a CPU plan's caller lends host
    /// words. [`NttError::Device`] where the device cannot make it. Panics on a CPU plan.
    pub fn device_storage(&self) -> Result<DeviceStorage, NttError> {
        assert!(self.device == Device::Gpu, "a CPU plan's spectra are in host storage, not on a device");
        device::storage(self)
    }

    /// The spectrum of `x` (at most [`len`](Self::len) limbs, of any value) in `storage`: on a CPU
    /// plan [`spectrum_len`](Self::spectrum_len) host words, which need not be zeroed, and on a GPU
    /// plan a [`DeviceStorage`] of its own.
    pub fn forward<'a>(&'a self, x: &[u64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        assert!(x.len() <= self.min_len, "a spectrum plan of {} coefficients was given {} limbs", self.min_len, x.len());
        let mut words = self.storage(storage.words());
        let t = &self.tuning;
        let fault = match &mut words {
            // Its words are not read.
            _ if x.is_empty() => None,
            Words::Host(words) => {
                match self.plan {
                    Plan::Pool(sizes) => {
                        let points = points32(words, &sizes);
                        placed(t.pool_from, points.len(), t, |t| primes32(self, &sizes, points, &Forward32 { x }, t));
                    }
                    Plan::Wide(n) => placed(t.pool_from64, 3 * n, t, |t| primes64(self, n, words, &Forward64 { x }, t)),
                }
                None
            }
            Words::Device(store) => device::forward(self, x, store).err(),
        };
        Spectrum { plan: self, words, deg: 0, wide: !x.is_empty(), reach: x.len(), fresh: x.is_empty(), fault }
    }

    /// A spectrum of nothing in `storage` (as [`forward`](Self::forward)'s), to sum terms into: it
    /// touches no memory until its first.
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let words = self.storage(storage.words());
        Spectrum { plan: self, words, deg: 0, wide: false, reach: 0, fresh: true, fault: None }
    }

    /// The coefficients `s` stands for, from the first: `lo`, `mid` and `hi` (each as long, at most
    /// [`len`](Self::len)) as `Convolution` leaves them, in 192-bit two's complement where the
    /// plan's bound is signed. The error is a GPU plan's: the device's first fault in any call that
    /// made `s` ([`NttError::Device`]).
    pub fn invert(&self, s: Spectrum<'_>, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), NttError> {
        self.invert_band(s, 0, lo, mid, hi)
    }

    /// The coefficients from `from` on, as many as `lo` holds: exact where `from + lo.len()` is at
    /// most the plan's `len` and no term of `s` reaches `len` points past `from` (what wraps lands
    /// below it). The error is a GPU plan's, as [`invert`](Self::invert)'s.
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), NttError> {
        let len = lo.len();
        assert!(mid.len() == len && hi.len() == len, "a band's limbs differ in length: {}, {}, {}", len, mid.len(), hi.len());
        assert!(s.plan.key() == self.key(), "a spectrum inverted by another plan than its own");
        assert!(
            from.checked_add(len).is_some_and(|end| end <= self.min_len),
            "coefficients {from} to {} are past the plan's {}",
            from.saturating_add(len),
            self.min_len
        );
        assert!(
            s.fresh || from.saturating_add(self.min_len) >= s.reach,
            "coefficients from {from} take what wraps from {} on, and a term reaches {}",
            from.saturating_add(self.min_len),
            s.reach
        );
        if let Some(fault) = s.fault {
            return Err(device_error(fault));
        }
        if s.fresh || len == 0 {
            for limbs in [lo, mid, hi] {
                limbs.fill(0);
            }
            return Ok(());
        }
        let Spectrum { words, deg, wide, .. } = s;
        let t = &self.tuning;
        let words = match words {
            Words::Host(words) => words,
            Words::Device(store) => return device::invert(self, store, (deg, wide), from, [lo, mid, hi]).map_err(device_error),
        };
        match self.plan {
            Plan::Pool(sizes) => {
                let points = points32(words, &sizes);
                placed(t.pool_from, points.len(), t, |t| {
                    primes32(self, &sizes, points, &Backward32, t);
                    let mut res: [&[u32]; NTT_MAX_PRIMES] = [&[]; NTT_MAX_PRIMES];
                    let mut rest = &points[..];
                    for (res, &n) in res.iter_mut().zip(sizes.sizes()) {
                        (*res, rest) = (&rest[from..n], &rest[n..]);
                    }
                    crt32_stretches(&self.crt32(&sizes, deg), &res[..sizes.cnt], [lo, mid, hi], t.cut_crt.grain(len, t.on_pool()), t);
                });
            }
            Plan::Wide(n) => placed(t.pool_from64, 3 * n, t, |t| {
                primes64(self, n, words, &Backward64 { wide }, t);
                let (r1, rest) = words.split_at(n);
                let (r2, r3) = rest.split_at(n);
                let res = [&r1[from..], &r2[from..], &r3[from..n]];
                crt64_stretches(&self.crt64(n, deg), res, [lo, mid, hi], t.cut_crt.grain(len, t.on_pool()), t.pool_budget);
            }),
        }
        Ok(())
    }

    // `deg` factors of 2^-32, signed where the bound is.
    fn crt32(&self, sizes: &NttSizes, deg: u32) -> ScaledCrt32 {
        let crt = CRT32.scaled_by(sizes, deg);
        match self.bound {
            Bound::Signed(bits) => crt.signed(bits),
            _ => crt,
        }
    }

    fn crt64(&self, n: usize, deg: u32) -> ScaledCrt64 {
        let crt = CRT64.scaled_by(n, deg);
        match self.bound {
            Bound::Signed(bits) => crt.signed(bits),
            _ => crt,
        }
    }

    fn storage<'a>(&self, storage: Words<'a>) -> Words<'a> {
        match (storage, self.device) {
            (Words::Host(words), Device::Cpu) => {
                let need = self.spectrum_len();
                assert!(words.len() >= need, "a spectrum takes {need} words and was lent {}", words.len());
                Words::Host(&mut words[..need])
            }
            (Words::Device(store), Device::Gpu) => {
                assert!(store.plan == self.plan, "a device's storage lent to another plan than its own: {:?} and {:?}", store.plan, self.plan);
                Words::Device(store)
            }
            (Words::Host(_), Device::Gpu) => panic!("a GPU plan's spectra are in its `DeviceStorage`, not in host words"),
            (Words::Device(_), Device::Cpu) => panic!("a CPU plan's spectra are in host words, not in `DeviceStorage`"),
        }
    }

    #[cfg(test)]
    pub(crate) fn on_pool(&self) -> bool {
        self.tuning.on_pool()
    }

    #[cfg(test)]
    pub(crate) fn is_wide(&self) -> bool {
        matches!(self.plan, Plan::Wide(_))
    }

    #[cfg(all(test, feature = "wgpu"))]
    pub(crate) fn on_gpu(&self) -> bool {
        self.device == Device::Gpu
    }

    fn key(&self) -> (Plan, Device, usize, Bound) {
        (self.plan, self.device, self.min_len, self.bound)
    }

    fn lent_at(&self, at: usize) -> Option<LentTables32<'t>> {
        self.lent.as_ref().map(|lent| lent.pool()[at])
    }

    fn lent64_at(&self, at: usize) -> Option<LentTables64<'t>> {
        self.lent.as_ref().map(|lent| lent.wide(at))
    }
}

fn points32<'a>(words: &'a mut [u64], sizes: &NttSizes) -> &'a mut [u32] {
    &mut as_points(words)[..sizes.points()]
}

fn points32_of<'a>(words: &'a [u64], sizes: &NttSizes) -> &'a [u32] {
    &as_points_of(words)[..sizes.points()]
}

/// One spectrum of a [`SpectrumPlan`]'s: an operand's forward transform on every prime, or a sum
/// of products of them. It borrows its plan and its storage.
///
/// A product of spectra is a product of the integers (or the polynomials) they stand for, so a
/// product of several is made in the spectrum and comes back once:
///
/// ```
/// use bigbits_ntt::{Bound, Spectrum, SpectrumPlan, Tuning};
///
/// // ((x y) z)^2 for x = 2, y = 3 + 2^64 and z = 5: x y z = 30 + 10 2^64, whose square has the
/// // coefficients 900, 600 and 100.
/// let plan = SpectrumPlan::cpu32(3, Bound::Bits(64), &Tuning::default())?;
/// let mut store = vec![0u64; 3 * plan.spectrum_len()];
/// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
/// let (ys, zs) = rest.split_at_mut(plan.spectrum_len());
/// let mut s: Spectrum = plan.forward(&[2], xs);
/// let (y, z) = (plan.forward(&[3, 1], ys), plan.forward(&[5], zs));
/// s.mul_assign(&y);
/// s.mul_assign(&z);
/// s.square();
/// let (mut lo, mut mid, mut hi) = ([0u64; 3], [0u64; 3], [0u64; 3]);
/// plan.invert(s, &mut lo, &mut mid, &mut hi)?;
/// assert_eq!((lo, mid, hi), ([900, 600, 100], [0; 3], [0; 3]));
/// # Ok::<(), bigbits_ntt::NttError>(())
/// ```
// What a device says of a fault. A build without `std` has no device and no `String`: there a fault
// has no value, so no spectrum holds one.
#[cfg(feature = "std")]
type Fault = std::string::String;
#[cfg(not(feature = "std"))]
#[derive(Clone, Debug)]
enum Fault {}

#[cfg(feature = "std")]
fn device_error(fault: Fault) -> NttError {
    NttError::Device(fault)
}
#[cfg(not(feature = "std"))]
fn device_error(fault: Fault) -> NttError {
    match fault {}
}

pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    words: Words<'a>,
    // Factors of 2^-32 (or 2^-64) each coefficient carries.
    deg: u32,
    // 60-bit words under 16p (a forward's), not 4p.
    wide: bool,
    reach: usize,
    // Nothing yet: words not read.
    fresh: bool,
    // The device's first fault, returned by `invert`.
    fault: Option<Fault>,
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Spectrum {{ reach: {}, deg: {}, fresh: {}, fault: {:?} }}", self.reach, self.deg, self.fresh, self.fault)
    }
}

/// One spectrum's room on a GPU: what a plan made by [`SpectrumPlan::gpu32`] or
/// [`gpu64`](SpectrumPlan::gpu64) keeps a spectrum in, where a CPU plan takes host words. Made by
/// the plan ([`SpectrumPlan::device_storage`]) and held by the caller, who lends it to
/// [`forward`](SpectrumPlan::forward) or [`zeroed`](SpectrumPlan::zeroed) as it would host words;
/// dropping it frees the device's memory. It serves only plans of its own primes and sizes.
///
/// ```
/// use bigbits_ntt::{Bound, NttError, SpectrumPlan, Tuning};
///
/// // x y on the device, where there is one: x = 3 + 2^64, y = 5.
/// let plan = match SpectrumPlan::gpu64(3, Bound::Bits(70), &Tuning::default()) {
///     Ok(plan) => plan,
///     Err(NttError::NoDevice) => return Ok(()),
///     Err(other) => return Err(other),
/// };
/// let (mut xs, mut ys, mut acc) = (plan.device_storage()?, plan.device_storage()?, plan.device_storage()?);
/// let (sx, sy) = (plan.forward(&[3, 1], &mut xs), plan.forward(&[5], &mut ys));
/// let mut sum = plan.zeroed(&mut acc);
/// sum.mul_add(&sx, &sy);
/// let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
/// plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
/// assert_eq!(lo, [15, 5]);
/// # Ok::<(), NttError>(())
/// ```
pub struct DeviceStorage {
    plan: Plan,
    #[cfg(feature = "wgpu")]
    spectrum: super::gpu::DeviceSpectrum,
}

impl core::fmt::Debug for DeviceStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "DeviceStorage {{ plan: {:?} }}", self.plan)
    }
}

/// What a spectrum lives in: host words a CPU plan's caller lends (`&mut [u64]`, `&mut [u64; N]` or,
/// in a build with `std`, `&mut Vec<u64>`: [`SpectrumPlan::spectrum_len`] words), or a GPU plan's
/// [`DeviceStorage`]. Taken
/// by [`SpectrumPlan::forward`] and [`SpectrumPlan::zeroed`]; implemented for those alone.
pub trait SpectrumStorage<'a>: storage::Lent<'a> {}

mod storage {
    pub trait Lent<'a> {
        fn words(self) -> super::Words<'a>;
    }
}

pub enum Words<'a> {
    Host(&'a mut [u64]),
    Device(&'a mut DeviceStorage),
}

impl<'a> storage::Lent<'a> for &'a mut [u64] {
    fn words(self) -> Words<'a> {
        Words::Host(self)
    }
}

#[cfg(feature = "std")]
impl<'a> storage::Lent<'a> for &'a mut std::vec::Vec<u64> {
    fn words(self) -> Words<'a> {
        Words::Host(self)
    }
}

impl<'a, const N: usize> storage::Lent<'a> for &'a mut [u64; N] {
    fn words(self) -> Words<'a> {
        Words::Host(self)
    }
}

impl<'a> storage::Lent<'a> for &'a mut DeviceStorage {
    fn words(self) -> Words<'a> {
        Words::Device(self)
    }
}

impl<'a, T: storage::Lent<'a>> SpectrumStorage<'a> for T {}

impl Spectrum<'_> {
    /// The first device error recorded while building this spectrum, if any (always `None` on CPU
    /// plans). Does not consume the spectrum or clear the error.
    pub fn error(&self) -> Option<NttError> {
        self.fault.clone().map(device_error)
    }

    /// `self` += x y.
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.mul_add_shifted(x, y, 0, Sign::Plus)
    }

    /// `self` ±= 2^shift x y, with the shift in bits: whole limbs of it move the product's
    /// coefficients up (cyclically, at each prime's size: the plan's band rule says what is
    /// exact), the rest multiplies them. The plan's bound must hold the scaled sums.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: u64, sign: Sign) {
        self.same(x);
        self.same(y);
        if self.fault.is_none() {
            self.fault = x.fault.clone().or_else(|| y.fault.clone());
        }
        if x.fresh || y.fresh {
            return;
        }
        let limbs = shift / 64;
        let deg = x.deg + y.deg + 1;
        let into = if self.fresh {
            if deg > DEG_CAP { 0 } else { deg }
        } else {
            self.deg
        };
        let term = Term::new(x, y, shift, sign, into, self.fresh);
        let wide = self.wide && !self.fresh;
        let plan = self.plan;
        let t = &plan.tuning;
        match (&mut self.words, &x.words, &y.words) {
            (Words::Host(acc), Words::Host(xw), Words::Host(yw)) => match plan.plan {
                Plan::Pool(sizes) => {
                    let (xs, ys) = (points32_of(xw, &sizes), points32_of(yw, &sizes));
                    let points = points32(acc, &sizes);
                    let work = points.len() / if limbs == 0 { PLAIN32 } else { SHIFTED32 };
                    let op = AddTerm32 { x: xs, y: ys, term };
                    placed(t.pool_from, work, t, |t| primes32(plan, &sizes, points, &op, t));
                }
                Plan::Wide(n) => {
                    let op = AddTerm64 { x: xw, y: yw, term, wide };
                    let work = n.saturating_mul(3) / if limbs == 0 { PLAIN64 } else { SHIFTED64 };
                    placed(t.pool_from64, work, t, |t| primes64(plan, n, acc, &op, t));
                }
            },
            (Words::Device(acc), Words::Device(xs), Words::Device(ys)) => {
                let before = self.fault.take();
                self.fault = before.or_else(|| device::term(plan, acc, xs, ys, term, wide).err());
            }
            _ => unreachable!("the spectra of one plan are all in its kind of storage"),
        }
        self.deg = term.into;
        self.wide = false;
        self.reach = if self.fresh { term.reach } else { self.reach.max(term.reach) };
        self.fresh = false;
    }

    /// `self` ±= 2^shift x y for every `(x, y, shift, sign)` in `terms`, in order.
    ///
    /// Gives the same result as calling [`mul_add_shifted`](Spectrum::mul_add_shifted) on each
    /// term in turn, in one pass over `self` so the accumulator and any shared operands stay in
    /// cache on the CPU and are read once per dispatch on the GPU.
    ///
    /// ```
    /// use bigbits_ntt::{Bound, Sign, SpectrumPlan, Tuning};
    ///
    /// // (3 + 2^64) * 5 - 2^64 * (5 * 5) = 15 - 20 * 2^64.
    /// let plan = SpectrumPlan::cpu32(3, Bound::Signed(70), &Tuning::default())?;
    /// let mut store = vec![0u64; 3 * plan.spectrum_len()];
    /// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
    /// let (ys, accs) = rest.split_at_mut(plan.spectrum_len());
    /// let (x, y) = (plan.forward(&[3, 1], xs), plan.forward(&[5], ys));
    /// let mut acc = plan.zeroed(accs);
    /// acc.mul_add_terms(&[(&x, &y, 0, Sign::Plus), (&y, &y, 64, Sign::Minus)]);
    /// let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    /// plan.invert(acc, &mut lo, &mut mid, &mut hi)?;
    /// assert_eq!((lo[0], mid[0], hi[0]), (15, 0, 0));
    /// assert_eq!((lo[1], mid[1], hi[1]), (20u64.wrapping_neg(), u64::MAX, u64::MAX));
    /// # Ok::<(), bigbits_ntt::NttError>(())
    /// ```
    pub fn mul_add_terms(&mut self, terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)]) {
        let mut active_count = 0usize;
        let mut first_active = None;
        for (i, &(x, y, _, _)) in terms.iter().enumerate() {
            self.same(x);
            self.same(y);
            if self.fault.is_none() {
                self.fault = x.fault.clone().or_else(|| y.fault.clone());
            }
            if !x.fresh && !y.fresh {
                if first_active.is_none() {
                    first_active = Some(i);
                }
                active_count += 1;
            }
        }
        if active_count == 0 {
            return;
        }
        if active_count == 1 {
            let (x, y, shift, sign) = terms[first_active.unwrap()];
            return self.mul_add_shifted(x, y, shift, sign);
        }
        let (first_x, first_y, _, _) = terms[first_active.unwrap()];
        let first_deg = first_x.deg + first_y.deg + 1;
        let into = if self.fresh {
            if first_deg > DEG_CAP { 0 } else { first_deg }
        } else {
            self.deg
        };
        let wide = self.wide && !self.fresh;
        let plan = self.plan;
        let t = &plan.tuning;
        match &mut self.words {
            Words::Host(acc) => match plan.plan {
                Plan::Pool(sizes) => {
                    let points = points32(acc, &sizes);
                    let work = terms_work32(points.len(), terms);
                    placed(t.pool_from, work, t, |t| {
                        let mut batch = [(&[][..], &[][..], Term::EMPTY); TERMS_BATCH];
                        let mut count = 0;
                        let mut shifted = 0;
                        let mut is_first = true;
                        for &(x, y, shift, sign) in terms {
                            if x.fresh || y.fresh {
                                continue;
                            }
                            let is_shifted = shift >= 64;
                            if count == TERMS_BATCH || (is_shifted && shifted == TWISTS_BATCH32) {
                                primes32(plan, &sizes, points, &AddTerms32 { items: &batch[..count] }, t);
                                count = 0;
                                shifted = 0;
                            }
                            let (Words::Host(xw), Words::Host(yw)) = (&x.words, &y.words) else {
                                unreachable!("the spectra of one plan are all in its kind of storage")
                            };
                            batch[count] = (points32_of(xw, &sizes), points32_of(yw, &sizes), Term::new(x, y, shift, sign, into, self.fresh && is_first));
                            is_first = false;
                            count += 1;
                            shifted += is_shifted as usize;
                        }
                        if count > 0 {
                            primes32(plan, &sizes, points, &AddTerms32 { items: &batch[..count] }, t);
                        }
                    });
                }
                Plan::Wide(n) => {
                    let work = terms_work64(n, terms);
                    placed(t.pool_from64, work, t, |t| {
                        let mut batch = [(&[][..], &[][..], Term::EMPTY); TERMS_BATCH];
                        let mut count = 0;
                        let mut shifted = 0;
                        let mut is_first = true;
                        let mut first_batch = true;
                        for &(x, y, shift, sign) in terms {
                            if x.fresh || y.fresh {
                                continue;
                            }
                            let is_shifted = shift >= 64;
                            if count == TERMS_BATCH || (is_shifted && shifted == TWISTS_BATCH64) {
                                primes64(plan, n, acc, &AddTerms64 { items: &batch[..count], wide: wide && first_batch }, t);
                                first_batch = false;
                                count = 0;
                                shifted = 0;
                            }
                            let (Words::Host(xw), Words::Host(yw)) = (&x.words, &y.words) else {
                                unreachable!("the spectra of one plan are all in its kind of storage")
                            };
                            batch[count] = (&**xw, &**yw, Term::new(x, y, shift, sign, into, self.fresh && is_first));
                            is_first = false;
                            count += 1;
                            shifted += is_shifted as usize;
                        }
                        if count > 0 {
                            primes64(plan, n, acc, &AddTerms64 { items: &batch[..count], wide: wide && first_batch }, t);
                        }
                    });
                }
            },
            Words::Device(acc) => {
                let before = self.fault.take();
                self.fault = before.or_else(|| device::terms(plan, acc, terms, into, self.fresh, wide).err());
            }
        }
        let mut max_reach = 0usize;
        for &(x, y, shift, _) in terms {
            if !x.fresh && !y.fresh {
                let reach_limbs = usize::try_from(shift / 64).unwrap_or(usize::MAX);
                max_reach = max_reach.max(x.reach.saturating_add(y.reach.saturating_sub(1)).saturating_add(reach_limbs));
            }
        }
        self.deg = into;
        self.wide = false;
        self.reach = if self.fresh { max_reach } else { self.reach.max(max_reach) };
        self.fresh = false;
    }

    /// `self` = `self` y: a pointwise product, the coefficients' convolution.
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        if self.fault.is_none() {
            self.fault = y.fault.clone();
        }
        if self.fresh {
            return;
        }
        if y.fresh {
            self.deg = 0;
            self.fresh = true;
            self.wide = false;
            self.reach = 0;
            return;
        }
        self.pointwise(Some(y));
    }

    /// `self` = `self` squared.
    pub fn square(&mut self) {
        if !self.fresh {
            self.pointwise(None);
        }
    }

    fn pointwise(&mut self, y: Option<&Spectrum<'_>>) {
        let (deg, reach) = y.map_or((self.deg, self.reach), |y| (y.deg, y.reach));
        let new_deg = self.deg + deg + 1;
        let plan = self.plan;
        let t = &plan.tuning;
        match &mut self.words {
            Words::Host(acc) => {
                let y = y.map(|y| match &y.words {
                    Words::Host(words) => &**words,
                    Words::Device(_) => unreachable!("the spectra of one plan are all in its kind of storage"),
                });
                match plan.plan {
                    Plan::Pool(sizes) => {
                        let ys = y.map(|y| points32_of(y, &sizes));
                        let points = points32(acc, &sizes);
                        placed(t.pool_from, points.len() / PLAIN32, t, |t| primes32(plan, &sizes, points, &Times32 { y: ys }, t));
                    }
                    Plan::Wide(n) => placed(t.pool_from64, n.saturating_mul(3) / PLAIN64, t, |t| primes64(plan, n, acc, &Times64 { y }, t)),
                }
            }
            Words::Device(acc) => {
                let ys = y.map(|y| match &y.words {
                    Words::Device(store) => &**store,
                    Words::Host(_) => unreachable!("the spectra of one plan are all in its kind of storage"),
                });
                let before = self.fault.take().or_else(|| y.and_then(|y| y.fault.clone()));
                self.fault = before.or_else(|| device::times(plan, acc, ys).err());
            }
        }
        if new_deg > DEG_CAP {
            match &mut self.words {
                Words::Host(acc) => match plan.plan {
                    Plan::Pool(sizes) => {
                        let points = points32(acc, &sizes);
                        placed(t.pool_from, points.len() / PLAIN32, t, |t| primes32(plan, &sizes, points, &Scale32 { deg: new_deg }, t));
                    }
                    Plan::Wide(n) => placed(t.pool_from64, n.saturating_mul(3) / PLAIN64, t, |t| primes64(plan, n, acc, &Scale64 { deg: new_deg }, t)),
                },
                Words::Device(acc) => {
                    if self.fault.is_none() {
                        self.fault = device::scale(plan, acc, new_deg).err();
                    }
                }
            }
            self.deg = 0;
        } else {
            self.deg = new_deg;
        }
        self.wide = false;
        self.reach = self.reach.saturating_add(reach.saturating_sub(1));
    }

    #[cfg(all(test, feature = "std"))]
    pub(crate) fn inject_fault(&mut self, msg: &str) {
        self.fault = Some(msg.to_string());
    }

    #[cfg(test)]
    pub(crate) fn words(&self) -> &[u64] {
        match &self.words {
            Words::Host(words) => words,
            Words::Device(_) => panic!("a device's spectrum: `device_bytes`"),
        }
    }

    // The device's points as host storage would hold them.
    #[cfg(all(test, feature = "wgpu"))]
    pub(crate) fn device_bytes(&self) -> Vec<u8> {
        let Words::Device(store) = &self.words else { panic!("a host's spectrum: `words`") };
        let word = match self.plan.plan {
            Plan::Pool(_) => 4,
            Plan::Wide(_) => 8,
        };
        let held = super::gpu::spectrum_bytes(&store.spectrum, &self.plan.tuning).expect("a device spectrum's words");
        held.iter().zip(plan_sizes(self.plan)).flat_map(|(bytes, n)| bytes[..word * n].to_vec()).collect()
    }

    fn same(&self, other: &Spectrum<'_>) {
        assert!(
            self.plan.key() == other.plan.key(),
            "spectra of different plans combined: {:?} (len {}, {:?}) on the {:?} and {:?} (len {}, {:?}) on the {:?}",
            self.plan.plan,
            self.plan.min_len,
            self.plan.bound,
            self.plan.device,
            other.plan.plan,
            other.plan.min_len,
            other.plan.bound,
            other.plan.device
        );
    }
}

// Keep every live spectrum's degree <= DEG_CAP so `x.deg + y.deg + 1` never overflows `u32`.
const DEG_CAP: u32 = 1 << 30;

// A term counts for `placed` as its points over these: its time as a share of a forward transform (M1,
// one thread).
const SHIFTED32: usize = 3;
const PLAIN32: usize = 5;
const SHIFTED64: usize = 2;
const PLAIN64: usize = 3;

pub(crate) fn terms_work32(points: usize, terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)]) -> usize {
    let mut work = 0usize;
    for &(x, y, shift, _) in terms {
        if !x.fresh && !y.fresh {
            work = work.saturating_add(points / if shift / 64 == 0 { PLAIN32 } else { SHIFTED32 });
        }
    }
    work
}

pub(crate) fn terms_work64(n: usize, terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)]) -> usize {
    let mut work = 0usize;
    for &(x, y, shift, _) in terms {
        if !x.fresh && !y.fresh {
            work = work.saturating_add(n.saturating_mul(3) / if shift / 64 == 0 { PLAIN64 } else { SHIFTED64 });
        }
    }
    work
}

// x y 2^(64 limbs + bits), its factors, its reach, and the sum it goes into: its factors (`into`) and
// whether it is the first (`fresh`).
#[derive(Clone, Copy)]
struct Term {
    deg: u32,
    limbs: u64,
    bits: u32,
    sign: Sign,
    reach: usize,
    into: u32,
    fresh: bool,
}

impl Term {
    const EMPTY: Term = Term { deg: 0, limbs: 0, bits: 0, sign: Sign::Plus, reach: 0, into: 0, fresh: false };

    fn new(x: &Spectrum<'_>, y: &Spectrum<'_>, shift: u64, sign: Sign, into: u32, fresh: bool) -> Term {
        let limbs = shift / 64;
        let reach_limbs = usize::try_from(limbs).unwrap_or(usize::MAX);
        Term {
            deg: x.deg + y.deg + 1,
            limbs,
            bits: (shift % 64) as u32,
            sign,
            reach: x.reach.saturating_add(y.reach.saturating_sub(1)).saturating_add(reach_limbs),
            into,
            fresh,
        }
    }

    // 2^bits and 2^(32 (deg - into)); the device takes it from here too.
    fn scale32<P: NTTPrime32>(&self) -> u32 {
        pow2_mod32(self.bits as i64 + 32 * (self.deg as i64 - self.into as i64), P::P)
    }

    fn scale64<Q: NTTPrime64>(&self) -> u64 {
        pow2_mod64(self.bits as i64 + 64 * (self.deg as i64 - self.into as i64), Q::P)
    }

    fn shift(&self, n: usize) -> usize {
        (self.limbs % n as u64) as usize
    }

    fn minus(&self) -> bool {
        self.sign == Sign::Minus
    }
}

// Per pool prime: `at` is its points' place, `lent` its lent tables if any.
trait PrimeOp32: Sync {
    fn on<P: NTTPrime32>(&self, at: usize, points: &mut [u32], lent: Option<LentTables32<'_>>, t: &Tuning);
}

fn primes32<O: PrimeOp32>(plan: &SpectrumPlan<'_>, sizes: &NttSizes, points: &mut [u32], op: &O, t: &Tuning) {
    halves32(plan, sizes, 0, 0, sizes.cnt, points, op, t)
}

#[allow(clippy::too_many_arguments)]
fn halves32<O: PrimeOp32>(plan: &SpectrumPlan<'_>, sizes: &NttSizes, at: usize, first: usize, end: usize, points: &mut [u32], op: &O, t: &Tuning) {
    if !t.on_pool() || end - first == 1 {
        let mut at = at;
        let mut rest = points;
        for j in first..end {
            let (mine, more) = rest.split_at_mut(sizes.sizes[j]);
            with_ntt_prime(sizes.primes[j], Visit32 { plan, j, at, points: mine, op, t });
            at += sizes.sizes[j];
            rest = more;
        }
        return;
    }
    let half = first + (end - first) / 2;
    let len: usize = sizes.sizes[first..half].iter().sum();
    let (left, right) = points.split_at_mut(len);
    let (t_left, t_right) = t.split_budget(half - first, end - half);
    join(|| halves32(plan, sizes, at, first, half, left, op, &t_left), || halves32(plan, sizes, at + len, half, end, right, op, &t_right));
}

struct Visit32<'v, O> {
    plan: &'v SpectrumPlan<'v>,
    j: usize,
    at: usize,
    points: &'v mut [u32],
    op: &'v O,
    t: &'v Tuning,
}

impl<O: PrimeOp32> NTTPrimeFn for Visit32<'_, O> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        self.op.on::<P>(self.at, self.points, self.plan.lent_at(self.j), self.t)
    }
}

// Per 60-bit prime: `j` is its place, `lent` its lent tables if any.
trait PrimeOp64: Sync {
    fn on<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], lent: Option<LentTables64<'_>>, t: &Tuning);
}

fn primes64<O: PrimeOp64>(plan: &SpectrumPlan<'_>, n: usize, words: &mut [u64], op: &O, t: &Tuning) {
    let (w1, rest) = words.split_at_mut(n);
    let (w2, w3) = rest.split_at_mut(n);
    let tw = |j: usize| plan.lent64_at(j);
    join3(t, |t| op.on::<Q1>(0, w1, tw(0), t), |t| op.on::<Q2>(1, w2, tw(1), t), |t| op.on::<Q3>(2, w3, tw(2), t));
}

struct Forward32<'x> {
    x: &'x [u64],
}

impl PrimeOp32 for Forward32<'_> {
    fn on<P: NTTPrime32>(&self, _: usize, points: &mut [u32], lent: Option<LentTables32<'_>>, t: &Tuning) {
        with_tables32!(P, lent, points.len(), |tw| forward32::<P>(self.x, points, tw, t))
    }
}

struct Forward64<'x> {
    x: &'x [u64],
}

impl PrimeOp64 for Forward64<'_> {
    fn on<Q: NTTPrime64>(&self, _: usize, points: &mut [u64], lent: Option<LentTables64<'_>>, t: &Tuning) {
        with_tables64!(Q, lent, points.len(), t, |tw| forward64::<Q>(self.x, points, tw, t))
    }
}

struct Backward32;

impl PrimeOp32 for Backward32 {
    fn on<P: NTTPrime32>(&self, _: usize, points: &mut [u32], lent: Option<LentTables32<'_>>, t: &Tuning) {
        with_tables32!(P, lent, points.len(), |tw| transform32_on::<P, NTTBackward>(points, tw, t))
    }
}

// From under 4p: a forward's (16p) reduced first.
struct Backward64 {
    wide: bool,
}

impl PrimeOp64 for Backward64 {
    fn on<Q: NTTPrime64>(&self, _: usize, points: &mut [u64], lent: Option<LentTables64<'_>>, t: &Tuning) {
        if self.wide {
            pass64::<Q, 1>(points, pool_grain(points.len(), t), t.pool_budget, Reduced);
        }
        with_tables64!(Q, lent, points.len(), t, |tw| transform64::<Q, NTTBackward>(points, tw, t, 16))
    }
}

struct Times32<'y> {
    y: Option<&'y [u32]>,
}

impl PrimeOp32 for Times32<'_> {
    fn on<P: NTTPrime32>(&self, at: usize, points: &mut [u32], _: Option<LentTables32<'_>>, t: &Tuning) {
        let n = points.len();
        pointwise32::<P, On>(points, self.y.map(|y| &y[at..at + n]), pool_grain(n, t), t.pool_budget);
    }
}

struct Times64<'y> {
    y: Option<&'y [u64]>,
}

impl PrimeOp64 for Times64<'_> {
    fn on<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], _: Option<LentTables64<'_>>, t: &Tuning) {
        let n = points.len();
        pointwise64::<Q>(points, self.y.map(|y| &y[j * n..(j + 1) * n]), pool_grain(n, t), t.pool_budget);
    }
}

// Renormalize `deg` factors of 2^-32 (or 2^-64) in place so `deg` resets to 0.
struct Scale32 {
    deg: u32,
}

impl PrimeOp32 for Scale32 {
    fn on<P: NTTPrime32>(&self, _: usize, points: &mut [u32], _: Option<LentTables32<'_>>, t: &Tuning) {
        let k = pow2_mod32(32 * self.deg as i64, P::P);
        if k == 1 {
            return;
        }
        let n = points.len();
        let k = Shoup::new(k, P::P);
        let acc = Shared(points.as_mut_ptr());
        stretches(n, pool_grain(n, t), t.pool_budget, &|from, to| scale_stretch::<P>(acc, k, from, to));
    }
}

#[inline(always)]
unsafe fn scale_range<V: Lanes, P: NTTPrime32>(acc: *mut u32, k: Shoup, (from, to): (usize, usize)) {
    let m = Modulus::<V>::new::<P>();
    let (kw, kf) = (V::splat(k.w), V::splat(k.wp));
    let mut i = from;
    while i < to {
        Red::mul_wide(V::load(acc.add(i)), kw, kf, &m).store(acc.add(i));
        i += V::N;
    }
}

#[inline(always)]
unsafe fn scale_stretch_on<V: Lanes, P: NTTPrime32>(acc: Shared, k: Shoup, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    scale_range::<V, P>(acc.0, k, (from, whole));
    scale_range::<u32, P>(acc.0, k, (whole, to));
}

by_arch!(#[inline(always)] fn scale_stretch<P: NTTPrime32>(acc: Shared, k: Shoup, from: usize, to: usize) => scale_stretch_on);

struct Scale64 {
    deg: u32,
}

impl PrimeOp64 for Scale64 {
    fn on<Q: NTTPrime64>(&self, _: usize, points: &mut [u64], _: Option<LentTables64<'_>>, t: &Tuning) {
        let k = pow2_mod64(64 * self.deg as i64, Q::P);
        if k == 1 {
            return;
        }
        let n = points.len();
        let k = shoup_of64::<Q>(k);
        each_stretch([points], pool_grain(n, t), t.pool_budget, 0, &|_, [acc]| on_lanes64::<Q, _>(ScaleKernel64 { acc, k }));
    }
}

struct ScaleKernel64<'a> {
    acc: &'a mut [u64],
    k: [u64; 2],
}

impl<Q: NTTPrime64> Kernel64<Q> for ScaleKernel64<'_> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let (len, acc) = (self.acc.len(), self.acc.as_mut_ptr());
        let mut at = scale64_on::<V, Q>(acc, self.k, 0, len);
        if <V::Narrow as Lanes64>::N < V::N {
            at = scale64_on::<V::Narrow, Q>(acc, self.k, at, len);
        }
        if <V::Narrow as Lanes64>::N > 1 {
            scale64_on::<u64, Q>(acc, self.k, at, len);
        }
    }
}

#[inline(always)]
unsafe fn scale64_on<V: Lanes64, Q: NTTPrime64>(acc: *mut u64, k: [u64; 2], mut at: usize, len: usize) -> usize {
    let (kv, p) = (splat2::<V>(k), V::splat(Q::P));
    while at + V::N <= len {
        shoup_on(V::load(acc.add(at)), kv, p).store(acc.add(at));
        at += V::N;
    }
    at
}

// acc ±= x y K: K = 2^bits with the factors brought to the sum's, times the twist where shifted.
struct AddTerm32<'s> {
    x: &'s [u32],
    y: &'s [u32],
    term: Term,
}

impl AddTerm32<'_> {
    #[inline(never)]
    fn on_plain<P: NTTPrime32>(&self, points: &mut [u32], x: &[u32], y: &[u32], k: u32, t: &Tuning) {
        let n = points.len();
        let acc = Shared(points.as_mut_ptr());
        let grain = pool_grain(n, t);
        let (fresh, minus) = (self.term.fresh, self.term.minus());
        let k = Shoup::new(k, P::P);
        typed!(F = fresh, M = minus, K = k.w != 1 => stretches(n, grain, t.pool_budget, &|from, to| add_stretch::<P, F, M, K>(acc, x, y, k, from, to)));
    }

    #[inline(never)]
    fn on_twisted<P: NTTPrime32>(&self, points: &mut [u32], x: &[u32], y: &[u32], shift: usize, k: u32, t: &Tuning) {
        let n = points.len();
        let acc = Shared(points.as_mut_ptr());
        let grain = pool_grain(n, t);
        let (fresh, minus) = (self.term.fresh, self.term.minus());
        let mut twist = MaybeUninit::<Twist32>::uninit();
        let twist = Twist32::init::<Red, P>(&mut twist, n, shift, k, t.twist_run);
        typed!(F = fresh, M = minus => stretches(n, grain, t.pool_budget, &|from, to| twisted_stretch::<P, F, M>(acc, x, y, twist, from, to)));
    }
}

impl PrimeOp32 for AddTerm32<'_> {
    fn on<P: NTTPrime32>(&self, at: usize, points: &mut [u32], _: Option<LentTables32<'_>>, t: &Tuning) {
        let n = points.len();
        let (x, y) = (&self.x[at..at + n], &self.y[at..at + n]);
        let (k, shift) = (self.term.scale32::<P>(), self.term.shift(n));
        if shift == 0 {
            self.on_plain::<P>(points, x, y, k, t);
        } else {
            self.on_twisted::<P>(points, x, y, shift, k, t);
        }
    }
}

// Terms fused into one pass over the accumulator on the CPU: kept on the stack so lent plans take
// nothing from the heap and a build without `std` runs the same code. Shifted terms are capped per
// batch (`TWISTS_BATCH*`) to keep peak stack to ~37–39 KiB, and unshifted batches allocate no
// `Twist` tables on the stack at all.
const TERMS_BATCH: usize = 8;
const TWISTS_BATCH32: usize = 4;
const TWISTS_BATCH64: usize = 2;

struct AddTerms32<'s> {
    items: &'s [(&'s [u32], &'s [u32], Term)],
}

struct PreparedPlain32<'s> {
    x: &'s [u32],
    y: &'s [u32],
    k: Shoup,
    fresh: bool,
    minus: bool,
}

struct Prepared32<'s> {
    x: &'s [u32],
    y: &'s [u32],
    k: Shoup,
    twist: Option<usize>,
    fresh: bool,
    minus: bool,
}

impl AddTerms32<'_> {
    #[inline(never)]
    fn on_plain<P: NTTPrime32>(&self, at: usize, points: &mut [u32], t: &Tuning) {
        let n = points.len();
        debug_assert!(self.items.len() <= TERMS_BATCH);
        let mut prepared = [const { MaybeUninit::<PreparedPlain32<'_>>::uninit() }; TERMS_BATCH];
        for (slot, &(xs, ys, term)) in self.items.iter().enumerate() {
            let (x, y) = (&xs[at..at + n], &ys[at..at + n]);
            let k = Shoup::new(term.scale32::<P>(), P::P);
            prepared[slot].write(PreparedPlain32 { x, y, k, fresh: term.fresh, minus: term.minus() });
        }
        // SAFETY: `self.items.len()` entries of `prepared` are initialized.
        let prepared = unsafe { core::slice::from_raw_parts(prepared.as_ptr().cast::<PreparedPlain32<'_>>(), self.items.len()) };
        let acc = Shared(points.as_mut_ptr());
        let grain = pool_grain(n, t);
        let chunk = t.twist_run.max(256);
        stretches(n, grain, t.pool_budget, &|from, to| {
            let mut c = from;
            while c < to {
                let end = ((c / chunk + 1) * chunk).min(to);
                for term in prepared {
                    typed!(F = term.fresh, M = term.minus, K = term.k.w != 1 => add_stretch::<P, F, M, K>(acc, term.x, term.y, term.k, c, end));
                }
                c = end;
            }
        });
    }

    #[inline(never)]
    fn on_twisted<P: NTTPrime32>(&self, at: usize, points: &mut [u32], t: &Tuning) {
        let n = points.len();
        debug_assert!(self.items.len() <= TERMS_BATCH);
        let mut twists = [const { MaybeUninit::<Twist32>::uninit() }; TWISTS_BATCH32];
        let mut prepared = [const { MaybeUninit::<Prepared32<'_>>::uninit() }; TERMS_BATCH];
        let mut twists_len = 0;
        for (slot, &(xs, ys, term)) in self.items.iter().enumerate() {
            let (x, y) = (&xs[at..at + n], &ys[at..at + n]);
            let (k, shift) = (term.scale32::<P>(), term.shift(n));
            let (fresh, minus) = (term.fresh, term.minus());
            let entry = if shift == 0 {
                Prepared32 { x, y, k: Shoup::new(k, P::P), twist: None, fresh, minus }
            } else {
                Twist32::init::<Red, P>(&mut twists[twists_len], n, shift, k, t.twist_run);
                let idx = twists_len;
                twists_len += 1;
                Prepared32 { x, y, k: Shoup { w: 1, wp: 0 }, twist: Some(idx), fresh, minus }
            };
            prepared[slot].write(entry);
        }
        // SAFETY: `self.items.len()` entries of `prepared` and `twists_len` entries of `twists` are initialized.
        let prepared = unsafe { core::slice::from_raw_parts(prepared.as_ptr().cast::<Prepared32<'_>>(), self.items.len()) };
        let twists = unsafe { core::slice::from_raw_parts(twists.as_ptr().cast::<Twist32>(), twists_len) };
        let acc = Shared(points.as_mut_ptr());
        let grain = pool_grain(n, t);
        let chunk = t.twist_run.max(256);
        stretches(n, grain, t.pool_budget, &|from, to| {
            let mut c = from;
            while c < to {
                let end = ((c / chunk + 1) * chunk).min(to);
                for term in prepared {
                    if let Some(idx) = term.twist {
                        typed!(F = term.fresh, M = term.minus => twisted_stretch::<P, F, M>(acc, term.x, term.y, &twists[idx], c, end));
                    } else {
                        typed!(F = term.fresh, M = term.minus, K = term.k.w != 1 => add_stretch::<P, F, M, K>(acc, term.x, term.y, term.k, c, end));
                    }
                }
                c = end;
            }
        });
    }
}

impl PrimeOp32 for AddTerms32<'_> {
    fn on<P: NTTPrime32>(&self, at: usize, points: &mut [u32], _: Option<LentTables32<'_>>, t: &Tuning) {
        let n = points.len();
        if self.items.iter().all(|(_, _, term)| term.shift(n) == 0) {
            self.on_plain::<P>(at, points, t);
        } else {
            self.on_twisted::<P>(at, points, t);
        }
    }
}

// Written where F, else added (subtracted where M), narrow.
#[inline(always)]
unsafe fn settle<V: Lanes, F: Flag, M: Flag>(acc: *mut u32, i: usize, term: V, m: &Modulus<V>) {
    if F::ON && !M::ON {
        debug_assert!(term.all_lt(2 * m.q));
        term.store(acc.add(i));
        return;
    }
    let before = if F::ON { V::splat(0) } else { V::load(acc.add(i)) };
    let sum = if M::ON { Red::sub(before, term, m) } else { Red::add(before, term, m) };
    Red::fold(sum, m).store(acc.add(i));
}

#[inline(always)]
unsafe fn add_range<V: Lanes, P: NTTPrime32, F: Flag, M: Flag, K: Flag>(acc: *mut u32, x: *const u32, y: *const u32, k: Shoup, (from, to): (usize, usize)) {
    let m = Modulus::<V>::new::<P>();
    let p_inv = V::splat(P::P_INV.wrapping_neg());
    let (kw, kf) = (V::splat(k.w), V::splat(k.wp));
    let mut i = from;
    while i < to {
        let (a, b) = (V::load(x.add(i)), V::load(y.add(i)));
        let term = if K::ON {
            Red::pointwise_mul(a, b, p_inv, kw, kf, &m)
        } else {
            let pw = Red::pointwise(a, b, p_inv, &m);
            if <Red as Reduce>::ROUNDED { Red::fold(pw, &m) } else { pw }
        };
        settle::<V, F, M>(acc, i, term, &m);
        i += V::N;
    }
}

#[inline(always)]
unsafe fn add_stretch_on<V: Lanes, P: NTTPrime32, F: Flag, M: Flag, K: Flag>(acc: Shared, x: &[u32], y: &[u32], k: Shoup, from: usize, to: usize) {
    let whole = to - (to - from) % V::N;
    add_range::<V, P, F, M, K>(acc.0, x.as_ptr(), y.as_ptr(), k, (from, whole));
    add_range::<u32, P, F, M, K>(acc.0, x.as_ptr(), y.as_ptr(), k, (whole, to));
}

by_arch!(#[inline(always)] fn add_stretch<P: NTTPrime32, F: Flag, M: Flag, K: Flag>(acc: Shared, x: &[u32], y: &[u32], k: Shoup, from: usize, to: usize) => add_stretch_on);

pub(crate) const TWIST_MOST: usize = 1024;

// Shifts a product up by d at n = a 2^t points. Slot s = b 2^t + q holds frequency e_b + a rev_t(q), to
// multiply by W^f, W = w^(n - d). With q = h L + l, W^f(s) = T[l] R(b, h): T a table of the run, R one
// constant a run (the scale k folded in).
// 64-byte aligned with `w`/`wp` first so both run tables stay cache-line and SIMD aligned.
#[repr(C, align(64))]
struct Twist32 {
    w: [u32; TWIST_MOST],
    wp: [u32; TWIST_MOST],
    log_run: u32,
    twos: u32,
    // W^e_b k.
    block: [u32; ODD_MAX],
    // (W^a)^(2^(t - λ - 1 - i)) for bit i of h, with its second word.
    steps: [(u32, u32); 64],
}

impl Twist32 {
    fn init<R: Reduce, P: NTTPrime32>(slot: &mut MaybeUninit<Twist32>, n: usize, d: usize, k: u32, run: usize) -> &Twist32 {
        let p = P::P;
        let Some((part, twos)) = size_parts64(n) else { unreachable!("{n} is no pool size") };
        let odd = NTT_ODD_PARTS64[part];
        let log_run = (run.min(1 << twos)).trailing_zeros();
        let root = ntt_root32::<P>(n);
        let w_shift = mod_pow32(root, (n - d) as u64, p);
        let u = mod_pow32(w_shift, odd as u64, p);
        let mut up = [0u32; 65];
        up[0] = u;
        for i in 1..=twos {
            up[i] = mod_mul32(up[i - 1], up[i - 1], p);
        }
        // SAFETY: `Twist32` holds only integer primitives and arrays/tuples of them, so all-zero
        // bytes is valid. Initializing in place avoids a second ~9 KiB stack copy.
        let twist = unsafe {
            slot.as_mut_ptr().write_bytes(0, 1);
            slot.assume_init_mut()
        };
        twist.log_run = log_run;
        twist.twos = twos as u32;
        // T by doubling: T[2^m + j] = T[j] V^(2^(λ - 1 - m)).
        twist.w[0] = 1;
        for m in 0..log_run as usize {
            let (done, next) = twist.w[..2 << m].split_at_mut(1 << m);
            scale::<P>(done, next, up[twos - 1 - m]);
        }
        let len = 1usize << log_run;
        factors::<R, P>(&twist.w[..len], &mut twist.wp[..len]);
        // k W^e for e under the odd part, by one Shoup multiply each.
        debug_assert!(k < p);
        let (mut by, w_pre) = ([k; ODD_MAX], shoup_pre(w_shift, p));
        for e in 1..odd {
            by[e] = shoup_under(by[e - 1], w_shift, w_pre, p);
        }
        for (block, &e) in twist.block.iter_mut().zip(&BLOCK_RESIDUES[part]).take(odd) {
            *block = by[e as usize];
        }
        let high = twos - log_run as usize;
        for i in 0..high {
            let s = up[high - 1 - i];
            twist.steps[i] = (s, shoup_pre(s, p));
        }
        twist
    }

    #[inline(always)]
    fn run_constant<R: Reduce, P: NTTPrime32>(&self, g: usize) -> Shoup {
        let per = 1usize << (self.twos - self.log_run);
        let (b, mut h) = (g / per, g % per);
        let mut r = self.block[b];
        while h != 0 {
            let (s, sp) = self.steps[h.trailing_zeros() as usize];
            r = shoup_under(r, s, sp, P::P);
            h &= h - 1;
        }
        Shoup { w: r, wp: factor_of::<R, P>(r) }
    }
}

#[inline(always)]
unsafe fn twisted_range<V: Lanes, P: NTTPrime32, F: Flag, M: Flag>(
    acc: *mut u32,
    x: *const u32,
    y: *const u32,
    t: (*const u32, *const u32),
    r: Shoup,
    (from, to): (usize, usize),
    l0: usize,
) {
    let m = Modulus::<V>::new::<P>();
    let p_inv = V::splat(P::P_INV.wrapping_neg());
    let (rw, rf) = (V::splat(r.w), V::splat(r.wp));
    let mut i = from;
    while i < to {
        let l = l0 + (i - from);
        let term = Red::pointwise_mul2(V::load(x.add(i)), V::load(y.add(i)), p_inv, (V::load(t.0.add(l)), V::load(t.1.add(l))), (rw, rf), &m);
        settle::<V, F, M>(acc, i, term, &m);
        i += V::N;
    }
}

#[inline(always)]
unsafe fn twisted_stretch_on<V: Lanes, P: NTTPrime32, F: Flag, M: Flag>(acc: Shared, x: &[u32], y: &[u32], twist: &Twist32, from: usize, to: usize) {
    let run = 1usize << twist.log_run;
    let table = (twist.w.as_ptr(), twist.wp.as_ptr());
    let mut i = from;
    while i < to {
        let g = i / run;
        let end = ((g + 1) * run).min(to);
        let r = twist.run_constant::<Red, P>(g);
        let l0 = i - g * run;
        let whole = end - (end - i) % V::N;
        twisted_range::<V, P, F, M>(acc.0, x.as_ptr(), y.as_ptr(), table, r, (i, whole), l0);
        twisted_range::<u32, P, F, M>(acc.0, x.as_ptr(), y.as_ptr(), table, r, (whole, end), l0 + (whole - i));
        i = end;
    }
}

by_arch!(#[inline(always)] fn twisted_stretch<P: NTTPrime32, F: Flag, M: Flag>(acc: Shared, x: &[u32], y: &[u32], twist: &Twist32, from: usize, to: usize) => twisted_stretch_on);

// 60-bit: the sum is kept under 4p; a term under 3p is added, or taken from 3p more.
// When `wide` is set, the incoming accumulator holds forward-transform residues in [0, 16p).
struct AddTerm64<'s> {
    x: &'s [u64],
    y: &'s [u64],
    term: Term,
    wide: bool,
}

impl AddTerm64<'_> {
    #[inline(never)]
    fn on_plain<Q: NTTPrime64>(&self, points: &mut [u64], x: &[u64], y: &[u64], k: u64, t: &Tuning) {
        let n = points.len();
        let plain = k == 1;
        let k = shoup_of64::<Q>(k);
        let grain = pool_grain(n, t);
        let (fresh, minus, wide) = (self.term.fresh, self.term.minus(), self.wide && !self.term.fresh);
        if fresh {
            typed!(M = minus, K = !plain => each_stretch([points], grain, t.pool_budget, 0, &|at, [acc]| {
                let (x, y) = (&x[at..at + acc.len()], &y[at..at + acc.len()]);
                let kernel = AddKernel64::<On, M, K, Off> { acc, x, y, at, k, twist: None, flags: PhantomData };
                on_lanes64::<Q, _>(kernel)
            }))
        } else {
            typed!(M = minus, K = !plain, W = wide => each_stretch([points], grain, t.pool_budget, 0, &|at, [acc]| {
                let (x, y) = (&x[at..at + acc.len()], &y[at..at + acc.len()]);
                let kernel = AddKernel64::<Off, M, K, W> { acc, x, y, at, k, twist: None, flags: PhantomData };
                on_lanes64::<Q, _>(kernel)
            }))
        }
    }

    #[inline(never)]
    fn on_twisted<Q: NTTPrime64>(&self, points: &mut [u64], x: &[u64], y: &[u64], shift: usize, k: u64, t: &Tuning) {
        let n = points.len();
        let mut twist = MaybeUninit::<Twist64>::uninit();
        let twist = Twist64::init::<Q>(&mut twist, n, shift, k, t.twist_run);
        let grain = pool_grain(n, t);
        let (fresh, minus, wide) = (self.term.fresh, self.term.minus(), self.wide && !self.term.fresh);
        if fresh {
            typed!(M = minus => each_stretch([points], grain, t.pool_budget, 0, &|at, [acc]| {
                let (x, y) = (&x[at..at + acc.len()], &y[at..at + acc.len()]);
                let kernel = AddKernel64::<On, M, On, Off> { acc, x, y, at, k: [0, 0], twist: Some(twist), flags: PhantomData };
                on_lanes64::<Q, _>(kernel)
            }))
        } else {
            typed!(M = minus, W = wide => each_stretch([points], grain, t.pool_budget, 0, &|at, [acc]| {
                let (x, y) = (&x[at..at + acc.len()], &y[at..at + acc.len()]);
                let kernel = AddKernel64::<Off, M, On, W> { acc, x, y, at, k: [0, 0], twist: Some(twist), flags: PhantomData };
                on_lanes64::<Q, _>(kernel)
            }))
        }
    }
}

impl PrimeOp64 for AddTerm64<'_> {
    fn on<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], _: Option<LentTables64<'_>>, t: &Tuning) {
        let n = points.len();
        let (x, y) = (&self.x[j * n..(j + 1) * n], &self.y[j * n..(j + 1) * n]);
        let (k, shift) = (self.term.scale64::<Q>(), self.term.shift(n));
        if shift == 0 {
            self.on_plain::<Q>(points, x, y, k, t);
        } else {
            self.on_twisted::<Q>(points, x, y, shift, k, t);
        }
    }
}

struct AddTerms64<'s> {
    items: &'s [(&'s [u64], &'s [u64], Term)],
    wide: bool,
}

#[derive(Clone, Copy)]
struct PreparedPlain64<'s> {
    x: &'s [u64],
    y: &'s [u64],
    k: [u64; 2],
    plain: bool,
    fresh: bool,
    minus: bool,
    wide: bool,
}

#[derive(Clone, Copy)]
struct Prepared64<'s> {
    x: &'s [u64],
    y: &'s [u64],
    k: [u64; 2],
    plain: bool,
    twist: Option<usize>,
    fresh: bool,
    minus: bool,
    wide: bool,
}

impl PreparedPlain64<'_> {
    #[inline(always)]
    fn kind_rank(&self) -> u8 {
        if self.plain { 1 } else { 0 }
    }
}

impl Prepared64<'_> {
    #[inline(always)]
    fn kind_rank(&self) -> u8 {
        if self.twist.is_some() {
            0
        } else if !self.plain {
            1
        } else {
            2
        }
    }
}

// Insertion sort on <= TERMS_BATCH (8) items by kind rank, preserving order within equal ranks.
fn sort_by_kind<T: Copy>(items: &mut [T], rank: impl Fn(&T) -> u8) {
    for i in 1..items.len() {
        let cur = items[i];
        let r = rank(&cur);
        let mut j = i;
        while j > 0 && rank(&items[j - 1]) > r {
            items[j] = items[j - 1];
            j -= 1;
        }
        items[j] = cur;
    }
}

// Compile-time term evaluator for fused 2..=4 term 60-bit kernels: zero runtime branches in loops.
trait Kind64<'a>: Copy {
    type Param: Copy;
    type RunConst: Copy;
    type VecState<V: Lanes64>: Copy;
    const TWISTED: bool;
    fn run_const<Q: NTTPrime64>(param: Self::Param, g: usize) -> Self::RunConst;
    fn splat<V: Lanes64>(rc: Self::RunConst) -> Self::VecState<V>;
    unsafe fn eval<V: Lanes64, Q: NTTPrime64>(x: V, y: V, st: Self::VecState<V>, l: usize, p: V) -> V;
}

#[derive(Clone, Copy)]
struct PlainKind64;

impl<'a> Kind64<'a> for PlainKind64 {
    type Param = ();
    type RunConst = ();
    type VecState<V: Lanes64> = ();
    const TWISTED: bool = false;
    #[inline(always)]
    fn run_const<Q: NTTPrime64>(_: (), _: usize) {}
    #[inline(always)]
    fn splat<V: Lanes64>(_: ()) {}
    #[inline(always)]
    unsafe fn eval<V: Lanes64, Q: NTTPrime64>(x: V, y: V, _: (), _: usize, _: V) -> V {
        point_on::<V, Q>(x, y)
    }
}

#[derive(Clone, Copy)]
struct ScaledKind64;

impl<'a> Kind64<'a> for ScaledKind64 {
    type Param = [u64; 2];
    type RunConst = [u64; 2];
    type VecState<V: Lanes64> = [V; 2];
    const TWISTED: bool = false;
    #[inline(always)]
    fn run_const<Q: NTTPrime64>(k: [u64; 2], _: usize) -> [u64; 2] {
        k
    }
    #[inline(always)]
    fn splat<V: Lanes64>(k: [u64; 2]) -> [V; 2] {
        splat2::<V>(k)
    }
    #[inline(always)]
    unsafe fn eval<V: Lanes64, Q: NTTPrime64>(x: V, y: V, kv: [V; 2], _: usize, p: V) -> V {
        point_settled_on::<V, Q>(x, shoup_on(y, kv, p))
    }
}

#[derive(Clone, Copy)]
struct TwistedKind64;

impl<'a> Kind64<'a> for TwistedKind64 {
    type Param = &'a Twist64;
    type RunConst = (&'a Twist64, [u64; 2]);
    type VecState<V: Lanes64> = ([V; 2], *const u64, *const u64);
    const TWISTED: bool = true;
    #[inline(always)]
    fn run_const<Q: NTTPrime64>(tw: &'a Twist64, g: usize) -> (&'a Twist64, [u64; 2]) {
        (tw, tw.run_constant::<Q>(g))
    }
    #[inline(always)]
    fn splat<V: Lanes64>((tw, r): (&'a Twist64, [u64; 2])) -> ([V; 2], *const u64, *const u64) {
        (splat2::<V>(r), tw.w.as_ptr(), tw.wq.as_ptr())
    }
    #[inline(always)]
    unsafe fn eval<V: Lanes64, Q: NTTPrime64>(x: V, y: V, (rv, w, wq): ([V; 2], *const u64, *const u64), l: usize, p: V) -> V {
        let xr = shoup_on(x, rv, p);
        let yt = shoup_on(y, [V::load(w.add(l)), V::load(wq.add(l))], p);
        point_settled_on::<V, Q>(xr, yt)
    }
}

// Compile-time operand load graphs for shared-operand deduplication in registers.
trait Operands64<const K: usize>: Copy {
    type Ptrs: Copy;
    unsafe fn load<V: Lanes64>(ptrs: Self::Ptrs, at: usize) -> [(V, V); K];
}

#[derive(Clone, Copy)]
struct Distinct<const K: usize>;

impl<const K: usize> Operands64<K> for Distinct<K> {
    type Ptrs = [(*const u64, *const u64); K];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(ptrs: Self::Ptrs, at: usize) -> [(V, V); K] {
        core::array::from_fn(|i| (V::load(ptrs[i].0.add(at)), V::load(ptrs[i].1.add(at))))
    }
}

#[derive(Clone, Copy)]
struct Squares<const K: usize>;

impl<const K: usize> Operands64<K> for Squares<K> {
    type Ptrs = [*const u64; K];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(ptrs: Self::Ptrs, at: usize) -> [(V, V); K] {
        core::array::from_fn(|i| {
            let v = V::load(ptrs[i].add(at));
            (v, v)
        })
    }
}

// 2 terms sharing one operand: (v0, v1), (v0, v2).
#[derive(Clone, Copy)]
struct Shared2XX;

impl Operands64<2> for Shared2XX {
    type Ptrs = [*const u64; 3];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(p: Self::Ptrs, at: usize) -> [(V, V); 2] {
        let (v0, v1, v2) = (V::load(p[0].add(at)), V::load(p[1].add(at)), V::load(p[2].add(at)));
        [(v0, v1), (v0, v2)]
    }
}

// 2 terms chained: (v0, v1), (v1, v2).
#[derive(Clone, Copy)]
struct Shared2YX;

impl Operands64<2> for Shared2YX {
    type Ptrs = [*const u64; 3];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(p: Self::Ptrs, at: usize) -> [(V, V); 2] {
        let (v0, v1, v2) = (V::load(p[0].add(at)), V::load(p[1].add(at)), V::load(p[2].add(at)));
        [(v0, v1), (v1, v2)]
    }
}

// 3 terms forming a 3-cycle over 3 distinct operands: (v0, v1), (v1, v2), (v2, v0).
#[derive(Clone, Copy)]
struct Cycle3;

impl Operands64<3> for Cycle3 {
    type Ptrs = [*const u64; 3];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(p: Self::Ptrs, at: usize) -> [(V, V); 3] {
        let (v0, v1, v2) = (V::load(p[0].add(at)), V::load(p[1].add(at)), V::load(p[2].add(at)));
        [(v0, v1), (v1, v2), (v2, v0)]
    }
}

// 3 terms pairwise over 3 distinct operands: (v0, v1), (v0, v2), (v1, v2).
#[derive(Clone, Copy)]
struct Star3;

impl Operands64<3> for Star3 {
    type Ptrs = [*const u64; 3];
    #[inline(always)]
    unsafe fn load<V: Lanes64>(p: Self::Ptrs, at: usize) -> [(V, V); 3] {
        let (v0, v1, v2) = (V::load(p[0].add(at)), V::load(p[1].add(at)), V::load(p[2].add(at)));
        [(v0, v1), (v0, v2), (v1, v2)]
    }
}

// Branchless signed-term accumulator parameters: `s_i = if minus { 3p - t_i } else { t_i }`,
// encoded as `(t_i ^ mask_i) + (minus ? 3p + 1 : 0)` with all biases summed once into `bias`.
#[inline(always)]
fn sign_masks64<Q: NTTPrime64, const K: usize>(minus: [bool; K]) -> ([u64; K], u64) {
    let mut masks = [0u64; K];
    let mut bias = 0u64;
    let step = (3 * Q::P).wrapping_add(1);
    for i in 0..K {
        if minus[i] {
            masks[i] = u64::MAX;
            bias = bias.wrapping_add(step);
        }
    }
    (masks, bias)
}

struct Fused2Kernel64<'a, F, K0: Kind64<'a>, K1: Kind64<'a>, L: Operands64<2>> {
    acc: &'a mut [u64],
    ptrs: L::Ptrs,
    p0: K0::Param,
    p1: K1::Param,
    at: usize,
    log_run: u32,
    masks: [u64; 2],
    bias: u64,
    flags: PhantomData<(F, L)>,
}

impl<'a, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, L: Operands64<2>> Kernel64<Q> for Fused2Kernel64<'a, F, K0, K1, L> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let (len, acc) = (self.acc.len(), self.acc.as_mut_ptr());
        if !K0::TWISTED && !K1::TWISTED {
            let rc = (K0::run_const::<Q>(self.p0, 0), K1::run_const::<Q>(self.p1, 0));
            let mut at = fused2_on::<V, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, 0, len, 0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused2_on::<V::Narrow, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused2_on::<u64, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            return;
        }
        let log_run = self.log_run;
        let run = 1usize << log_run;
        let mask = run - 1;
        let mut i = 0;
        while i < len {
            let pos = self.at + i;
            let g = pos >> log_run;
            let l0 = pos & mask;
            let end = (i + (run - l0)).min(len);
            let rc = (K0::run_const::<Q>(self.p0, g), K1::run_const::<Q>(self.p1, g));
            let mut at = fused2_on::<V, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, i, end, l0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused2_on::<V::Narrow, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused2_on::<u64, Q, F, K0, K1, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            i = end;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fused2_on<'a, V: Lanes64, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, L: Operands64<2>>(
    acc: *mut u64,
    ptrs: L::Ptrs,
    (rc0, rc1): (K0::RunConst, K1::RunConst),
    masks: [u64; 2],
    bias: u64,
    mut at: usize,
    end: usize,
    mut l: usize,
) -> usize {
    let (s0, s1) = (K0::splat::<V>(rc0), K1::splat::<V>(rc1));
    let (p, four, eight) = (V::splat(Q::P), V::splat(4 * Q::P), V::splat(8 * Q::P));
    let (m0, m1, bias) = (V::splat(masks[0]), V::splat(masks[1]), V::splat(bias));
    while at + V::N <= end {
        let [(x0, y0), (x1, y1)] = L::load::<V>(ptrs, at);
        let t0 = K0::eval::<V, Q>(x0, y0, s0, l, p);
        let t1 = K1::eval::<V, Q>(x1, y1, s1, l, p);
        let sum = if F::ON {
            bias.vadd(t0.vxor(m0)).vadd(t1.vxor(m1))
        } else {
            let cur = V::load(acc.add(at));
            debug_assert!(cur.top() < 4 * Q::P);
            cur.vadd(bias).vadd(t0.vxor(m0)).vadd(t1.vxor(m1))
        };
        if F::ON {
            debug_assert!(sum.top() < 8 * Q::P);
            sum.under(four).store(acc.add(at));
        } else {
            debug_assert!(sum.top() < 16 * Q::P);
            sum.under(eight).under(four).store(acc.add(at));
        }
        at += V::N;
        l += V::N;
    }
    at
}

struct Fused3Kernel64<'a, F, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, L: Operands64<3>> {
    acc: &'a mut [u64],
    ptrs: L::Ptrs,
    p0: K0::Param,
    p1: K1::Param,
    p2: K2::Param,
    at: usize,
    log_run: u32,
    masks: [u64; 3],
    bias: u64,
    flags: PhantomData<(F, L)>,
}

impl<'a, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, L: Operands64<3>> Kernel64<Q> for Fused3Kernel64<'a, F, K0, K1, K2, L> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let (len, acc) = (self.acc.len(), self.acc.as_mut_ptr());
        if !K0::TWISTED && !K1::TWISTED && !K2::TWISTED {
            let rc = (K0::run_const::<Q>(self.p0, 0), K1::run_const::<Q>(self.p1, 0), K2::run_const::<Q>(self.p2, 0));
            let mut at = fused3_on::<V, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, 0, len, 0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused3_on::<V::Narrow, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused3_on::<u64, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            return;
        }
        let log_run = self.log_run;
        let run = 1usize << log_run;
        let mask = run - 1;
        let mut i = 0;
        while i < len {
            let pos = self.at + i;
            let g = pos >> log_run;
            let l0 = pos & mask;
            let end = (i + (run - l0)).min(len);
            let rc = (K0::run_const::<Q>(self.p0, g), K1::run_const::<Q>(self.p1, g), K2::run_const::<Q>(self.p2, g));
            let mut at = fused3_on::<V, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, i, end, l0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused3_on::<V::Narrow, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused3_on::<u64, Q, F, K0, K1, K2, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            i = end;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fused3_on<'a, V: Lanes64, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, L: Operands64<3>>(
    acc: *mut u64,
    ptrs: L::Ptrs,
    (rc0, rc1, rc2): (K0::RunConst, K1::RunConst, K2::RunConst),
    masks: [u64; 3],
    bias: u64,
    mut at: usize,
    end: usize,
    mut l: usize,
) -> usize {
    let (s0, s1, s2) = (K0::splat::<V>(rc0), K1::splat::<V>(rc1), K2::splat::<V>(rc2));
    let (p, four, eight) = (V::splat(Q::P), V::splat(4 * Q::P), V::splat(8 * Q::P));
    let (m0, m1, m2, bias) = (V::splat(masks[0]), V::splat(masks[1]), V::splat(masks[2]), V::splat(bias));
    while at + V::N <= end {
        let [(x0, y0), (x1, y1), (x2, y2)] = L::load::<V>(ptrs, at);
        let t0 = K0::eval::<V, Q>(x0, y0, s0, l, p);
        let t1 = K1::eval::<V, Q>(x1, y1, s1, l, p);
        let t2 = K2::eval::<V, Q>(x2, y2, s2, l, p);
        let mut sum = if F::ON {
            bias
        } else {
            let cur = V::load(acc.add(at));
            debug_assert!(cur.top() < 4 * Q::P);
            cur.vadd(bias)
        };
        sum = sum.vadd(t0.vxor(m0)).vadd(t1.vxor(m1)).vadd(t2.vxor(m2));
        debug_assert!(sum.top() < 16 * Q::P);
        sum.under(eight).under(four).store(acc.add(at));
        at += V::N;
        l += V::N;
    }
    at
}

struct Fused4Kernel64<'a, F, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, K3: Kind64<'a>, L: Operands64<4>> {
    acc: &'a mut [u64],
    ptrs: L::Ptrs,
    p0: K0::Param,
    p1: K1::Param,
    p2: K2::Param,
    p3: K3::Param,
    at: usize,
    log_run: u32,
    masks: [u64; 4],
    bias: u64,
    flags: PhantomData<(F, L)>,
}

impl<'a, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, K3: Kind64<'a>, L: Operands64<4>> Kernel64<Q>
    for Fused4Kernel64<'a, F, K0, K1, K2, K3, L>
{
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let (len, acc) = (self.acc.len(), self.acc.as_mut_ptr());
        if !K0::TWISTED && !K1::TWISTED && !K2::TWISTED && !K3::TWISTED {
            let rc = (
                K0::run_const::<Q>(self.p0, 0),
                K1::run_const::<Q>(self.p1, 0),
                K2::run_const::<Q>(self.p2, 0),
                K3::run_const::<Q>(self.p3, 0),
            );
            let mut at = fused4_on::<V, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, 0, len, 0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused4_on::<V::Narrow, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused4_on::<u64, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, at, len, 0);
            }
            return;
        }
        let log_run = self.log_run;
        let run = 1usize << log_run;
        let mask = run - 1;
        let mut i = 0;
        while i < len {
            let pos = self.at + i;
            let g = pos >> log_run;
            let l0 = pos & mask;
            let end = (i + (run - l0)).min(len);
            let rc = (
                K0::run_const::<Q>(self.p0, g),
                K1::run_const::<Q>(self.p1, g),
                K2::run_const::<Q>(self.p2, g),
                K3::run_const::<Q>(self.p3, g),
            );
            let mut at = fused4_on::<V, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, i, end, l0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = fused4_on::<V::Narrow, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            if <V::Narrow as Lanes64>::N > 1 {
                fused4_on::<u64, Q, F, K0, K1, K2, K3, L>(acc, self.ptrs, rc, self.masks, self.bias, at, end, l0 + (at - i));
            }
            i = end;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fused4_on<'a, V: Lanes64, Q: NTTPrime64, F: Flag, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, K3: Kind64<'a>, L: Operands64<4>>(
    acc: *mut u64,
    ptrs: L::Ptrs,
    (rc0, rc1, rc2, rc3): (K0::RunConst, K1::RunConst, K2::RunConst, K3::RunConst),
    masks: [u64; 4],
    bias: u64,
    mut at: usize,
    end: usize,
    mut l: usize,
) -> usize {
    let (s0, s1, s2, s3) = (K0::splat::<V>(rc0), K1::splat::<V>(rc1), K2::splat::<V>(rc2), K3::splat::<V>(rc3));
    let (p, four, eight) = (V::splat(Q::P), V::splat(4 * Q::P), V::splat(8 * Q::P));
    let (m0, m1, m2, m3, bias) = (V::splat(masks[0]), V::splat(masks[1]), V::splat(masks[2]), V::splat(masks[3]), V::splat(bias));
    while at + V::N <= end {
        let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = L::load::<V>(ptrs, at);
        let t0 = K0::eval::<V, Q>(x0, y0, s0, l, p);
        let t1 = K1::eval::<V, Q>(x1, y1, s1, l, p);
        let t2 = K2::eval::<V, Q>(x2, y2, s2, l, p);
        let t3 = K3::eval::<V, Q>(x3, y3, s3, l, p);
        let mut sum = if F::ON {
            bias
        } else {
            let cur = V::load(acc.add(at));
            debug_assert!(cur.top() < 4 * Q::P);
            cur.vadd(bias)
        };
        sum = sum.vadd(t0.vxor(m0)).vadd(t1.vxor(m1)).vadd(t2.vxor(m2)).vadd(t3.vxor(m3));
        debug_assert!(sum.top() < 16 * Q::P);
        sum.under(eight).under(four).store(acc.add(at));
        at += V::N;
        l += V::N;
    }
    at
}

#[allow(clippy::too_many_arguments)]
fn run_fused2<'a, Q: NTTPrime64, K0: Kind64<'a>, K1: Kind64<'a>>(
    acc: &'a mut [u64],
    ptrs: [(*const u64, *const u64); 2],
    p0: K0::Param,
    p1: K1::Param,
    at: usize,
    log_run: u32,
    minus: [bool; 2],
    fresh: bool,
) {
    let (masks, bias) = sign_masks64::<Q, 2>(minus);
    let [(x0, y0), (x1, y1)] = ptrs;
    typed!(F = fresh => {
        if x0 == y0 && x1 == y1 {
            on_lanes64::<Q, _>(Fused2Kernel64::<F, K0, K1, Squares<2>> { acc, ptrs: [x0, x1], p0, p1, at, log_run, masks, bias, flags: PhantomData });
        } else if x0 == x1 {
            on_lanes64::<Q, _>(Fused2Kernel64::<F, K0, K1, Shared2XX> { acc, ptrs: [x0, y0, y1], p0, p1, at, log_run, masks, bias, flags: PhantomData });
        } else if y0 == x1 {
            on_lanes64::<Q, _>(Fused2Kernel64::<F, K0, K1, Shared2YX> { acc, ptrs: [x0, y0, y1], p0, p1, at, log_run, masks, bias, flags: PhantomData });
        } else {
            on_lanes64::<Q, _>(Fused2Kernel64::<F, K0, K1, Distinct<2>> { acc, ptrs, p0, p1, at, log_run, masks, bias, flags: PhantomData });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_fused3<'a, Q: NTTPrime64, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>>(
    acc: &'a mut [u64],
    ptrs: [(*const u64, *const u64); 3],
    p0: K0::Param,
    p1: K1::Param,
    p2: K2::Param,
    at: usize,
    log_run: u32,
    minus: [bool; 3],
    fresh: bool,
) {
    let (masks, bias) = sign_masks64::<Q, 3>(minus);
    let [(x0, y0), (x1, y1), (x2, y2)] = ptrs;
    typed!(F = fresh => {
        if x0 == y0 && x1 == y1 && x2 == y2 {
            on_lanes64::<Q, _>(Fused3Kernel64::<F, K0, K1, K2, Squares<3>> { acc, ptrs: [x0, x1, x2], p0, p1, p2, at, log_run, masks, bias, flags: PhantomData });
        } else if y0 == x1 && y1 == x2 && y2 == x0 {
            on_lanes64::<Q, _>(Fused3Kernel64::<F, K0, K1, K2, Cycle3> { acc, ptrs: [x0, y0, y1], p0, p1, p2, at, log_run, masks, bias, flags: PhantomData });
        } else if x0 == x1 && y0 == x2 && y1 == y2 {
            on_lanes64::<Q, _>(Fused3Kernel64::<F, K0, K1, K2, Star3> { acc, ptrs: [x0, y0, y1], p0, p1, p2, at, log_run, masks, bias, flags: PhantomData });
        } else {
            on_lanes64::<Q, _>(Fused3Kernel64::<F, K0, K1, K2, Distinct<3>> { acc, ptrs, p0, p1, p2, at, log_run, masks, bias, flags: PhantomData });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_fused4<'a, Q: NTTPrime64, K0: Kind64<'a>, K1: Kind64<'a>, K2: Kind64<'a>, K3: Kind64<'a>>(
    acc: &'a mut [u64],
    ptrs: [(*const u64, *const u64); 4],
    p0: K0::Param,
    p1: K1::Param,
    p2: K2::Param,
    p3: K3::Param,
    at: usize,
    log_run: u32,
    minus: [bool; 4],
    fresh: bool,
) {
    let (masks, bias) = sign_masks64::<Q, 4>(minus);
    let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = ptrs;
    typed!(F = fresh => {
        if x0 == y0 && x1 == y1 && x2 == y2 && x3 == y3 {
            on_lanes64::<Q, _>(Fused4Kernel64::<F, K0, K1, K2, K3, Squares<4>> { acc, ptrs: [x0, x1, x2, x3], p0, p1, p2, p3, at, log_run, masks, bias, flags: PhantomData });
        } else {
            on_lanes64::<Q, _>(Fused4Kernel64::<F, K0, K1, K2, K3, Distinct<4>> { acc, ptrs, p0, p1, p2, p3, at, log_run, masks, bias, flags: PhantomData });
        }
    });
}

// Reorder equal-kind adjacent terms in a 3-term slice so a 3-cycle or star matches `Cycle3`/`Star3`.
fn align_shared3<T: Copy>(items: &mut [T; 3], rank: impl Fn(&T) -> u8, ptrs: impl Fn(&T) -> (*const u64, *const u64)) {
    let matches = |s: &[T; 3]| {
        let [(x0, y0), (x1, y1), (x2, y2)] = [ptrs(&s[0]), ptrs(&s[1]), ptrs(&s[2])];
        (y0 == x1 && y1 == x2 && y2 == x0) || (x0 == x1 && y0 == x2 && y1 == y2)
    };
    if matches(items) {
        return;
    }
    let r = [rank(&items[0]), rank(&items[1]), rank(&items[2])];
    if r[0] == r[1] {
        items.swap(0, 1);
        if matches(items) {
            return;
        }
        items.swap(0, 1);
    }
    if r[1] == r[2] {
        items.swap(1, 2);
        if matches(items) {
            return;
        }
        items.swap(1, 2);
    }
    if r[0] == r[2] {
        // All three ranks equal (sorted): try remaining cyclic/transposed orders.
        for &(a, b, c) in &[(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)] {
            let cand = [items[a], items[b], items[c]];
            if matches(&cand) {
                *items = cand;
                return;
            }
        }
    }
}

fn dispatch_plain_sub<Q: NTTPrime64>(acc: &mut [u64], abs: usize, items: &[PreparedPlain64<'_>], fresh: bool) {
    let end = abs + acc.len();
    match items.len() {
        2 => {
            let mut s = [items[0], items[1]];
            if s[0].kind_rank() == s[1].kind_rank() {
                let (x0, y0) = (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr());
                let (x1, y1) = (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr());
                if x0 != y0 && x0 != x1 && y0 != x1 && x0 == y1 {
                    s.swap(0, 1);
                }
            }
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus];
            match (s[0].plain, s[1].plain) {
                (true, true) => run_fused2::<Q, PlainKind64, PlainKind64>(acc, ptrs, (), (), abs, 0, minus, fresh),
                (false, true) => run_fused2::<Q, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, (), abs, 0, minus, fresh),
                (false, false) => run_fused2::<Q, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, abs, 0, minus, fresh),
                _ => unreachable!("sorted scaled before plain"),
            }
        }
        3 => {
            let mut s = [items[0], items[1], items[2]];
            align_shared3(&mut s, PreparedPlain64::kind_rank, |t| (t.x[abs..end].as_ptr(), t.y[abs..end].as_ptr()));
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
                (s[2].x[abs..end].as_ptr(), s[2].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus, s[2].minus];
            match (s[0].plain, s[1].plain, s[2].plain) {
                (true, true, true) => run_fused3::<Q, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, (), (), (), abs, 0, minus, fresh),
                (false, true, true) => run_fused3::<Q, ScaledKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, (), (), abs, 0, minus, fresh),
                (false, false, true) => run_fused3::<Q, ScaledKind64, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, (), abs, 0, minus, fresh),
                (false, false, false) => run_fused3::<Q, ScaledKind64, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, abs, 0, minus, fresh),
                _ => unreachable!("sorted scaled before plain"),
            }
        }
        4 => {
            let s = [items[0], items[1], items[2], items[3]];
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
                (s[2].x[abs..end].as_ptr(), s[2].y[abs..end].as_ptr()),
                (s[3].x[abs..end].as_ptr(), s[3].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus, s[2].minus, s[3].minus];
            match (s[0].plain, s[1].plain, s[2].plain, s[3].plain) {
                (true, true, true, true) => run_fused4::<Q, PlainKind64, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, (), (), (), (), abs, 0, minus, fresh),
                (false, true, true, true) => run_fused4::<Q, ScaledKind64, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, (), (), (), abs, 0, minus, fresh),
                (false, false, true, true) => run_fused4::<Q, ScaledKind64, ScaledKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, (), (), abs, 0, minus, fresh),
                (false, false, false, true) => run_fused4::<Q, ScaledKind64, ScaledKind64, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, (), abs, 0, minus, fresh),
                (false, false, false, false) => run_fused4::<Q, ScaledKind64, ScaledKind64, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, s[3].k, abs, 0, minus, fresh),
                _ => unreachable!("sorted scaled before plain"),
            }
        }
        _ => unreachable!("plain sub-batch length must be 2..=4"),
    }
}

fn dispatch_mixed_sub<Q: NTTPrime64>(acc: &mut [u64], abs: usize, items: &[Prepared64<'_>], twists: &[Twist64], fresh: bool) {
    let end = abs + acc.len();
    let log_run = items[0].twist.map_or(0, |idx| twists[idx].log_run);
    match items.len() {
        2 => {
            let mut s = [items[0], items[1]];
            if s[0].kind_rank() == s[1].kind_rank() {
                let (x0, y0) = (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr());
                let (x1, y1) = (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr());
                if x0 != y0 && x0 != x1 && y0 != x1 && x0 == y1 {
                    s.swap(0, 1);
                }
            }
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus];
            match (s[0].kind_rank(), s[1].kind_rank()) {
                (0, 0) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused2::<Q, TwistedKind64, TwistedKind64>(acc, ptrs, tw0, tw1, abs, log_run, minus, fresh);
                }
                (0, 1) => run_fused2::<Q, TwistedKind64, ScaledKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, abs, log_run, minus, fresh),
                (0, 2) => run_fused2::<Q, TwistedKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], (), abs, log_run, minus, fresh),
                (1, 1) => run_fused2::<Q, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, abs, 0, minus, fresh),
                (1, 2) => run_fused2::<Q, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, (), abs, 0, minus, fresh),
                (2, 2) => run_fused2::<Q, PlainKind64, PlainKind64>(acc, ptrs, (), (), abs, 0, minus, fresh),
                _ => unreachable!("sorted twisted < scaled < plain"),
            }
        }
        3 => {
            let mut s = [items[0], items[1], items[2]];
            align_shared3(&mut s, Prepared64::kind_rank, |t| (t.x[abs..end].as_ptr(), t.y[abs..end].as_ptr()));
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
                (s[2].x[abs..end].as_ptr(), s[2].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus, s[2].minus];
            match (s[0].kind_rank(), s[1].kind_rank(), s[2].kind_rank()) {
                (0, 0, 1) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused3::<Q, TwistedKind64, TwistedKind64, ScaledKind64>(acc, ptrs, tw0, tw1, s[2].k, abs, log_run, minus, fresh);
                }
                (0, 0, 2) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused3::<Q, TwistedKind64, TwistedKind64, PlainKind64>(acc, ptrs, tw0, tw1, (), abs, log_run, minus, fresh);
                }
                (0, 1, 1) => run_fused3::<Q, TwistedKind64, ScaledKind64, ScaledKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, s[2].k, abs, log_run, minus, fresh),
                (0, 1, 2) => run_fused3::<Q, TwistedKind64, ScaledKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, (), abs, log_run, minus, fresh),
                (0, 2, 2) => run_fused3::<Q, TwistedKind64, PlainKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], (), (), abs, log_run, minus, fresh),
                (1, 1, 1) => run_fused3::<Q, ScaledKind64, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, abs, 0, minus, fresh),
                (1, 1, 2) => run_fused3::<Q, ScaledKind64, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, (), abs, 0, minus, fresh),
                (1, 2, 2) => run_fused3::<Q, ScaledKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, (), (), abs, 0, minus, fresh),
                (2, 2, 2) => run_fused3::<Q, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, (), (), (), abs, 0, minus, fresh),
                _ => unreachable!("sorted twisted (<=2) < scaled < plain"),
            }
        }
        4 => {
            let s = [items[0], items[1], items[2], items[3]];
            let ptrs = [
                (s[0].x[abs..end].as_ptr(), s[0].y[abs..end].as_ptr()),
                (s[1].x[abs..end].as_ptr(), s[1].y[abs..end].as_ptr()),
                (s[2].x[abs..end].as_ptr(), s[2].y[abs..end].as_ptr()),
                (s[3].x[abs..end].as_ptr(), s[3].y[abs..end].as_ptr()),
            ];
            let minus = [s[0].minus, s[1].minus, s[2].minus, s[3].minus];
            match (s[0].kind_rank(), s[1].kind_rank(), s[2].kind_rank(), s[3].kind_rank()) {
                (0, 0, 1, 1) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused4::<Q, TwistedKind64, TwistedKind64, ScaledKind64, ScaledKind64>(acc, ptrs, tw0, tw1, s[2].k, s[3].k, abs, log_run, minus, fresh);
                }
                (0, 0, 1, 2) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused4::<Q, TwistedKind64, TwistedKind64, ScaledKind64, PlainKind64>(acc, ptrs, tw0, tw1, s[2].k, (), abs, log_run, minus, fresh);
                }
                (0, 0, 2, 2) => {
                    let (tw0, tw1) = (&twists[s[0].twist.unwrap()], &twists[s[1].twist.unwrap()]);
                    debug_assert_eq!(tw0.log_run, tw1.log_run);
                    run_fused4::<Q, TwistedKind64, TwistedKind64, PlainKind64, PlainKind64>(acc, ptrs, tw0, tw1, (), (), abs, log_run, minus, fresh);
                }
                (0, 1, 1, 1) => run_fused4::<Q, TwistedKind64, ScaledKind64, ScaledKind64, ScaledKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, s[2].k, s[3].k, abs, log_run, minus, fresh),
                (0, 1, 1, 2) => run_fused4::<Q, TwistedKind64, ScaledKind64, ScaledKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, s[2].k, (), abs, log_run, minus, fresh),
                (0, 1, 2, 2) => run_fused4::<Q, TwistedKind64, ScaledKind64, PlainKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], s[1].k, (), (), abs, log_run, minus, fresh),
                (0, 2, 2, 2) => run_fused4::<Q, TwistedKind64, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, &twists[s[0].twist.unwrap()], (), (), (), abs, log_run, minus, fresh),
                (1, 1, 1, 1) => run_fused4::<Q, ScaledKind64, ScaledKind64, ScaledKind64, ScaledKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, s[3].k, abs, 0, minus, fresh),
                (1, 1, 1, 2) => run_fused4::<Q, ScaledKind64, ScaledKind64, ScaledKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, s[2].k, (), abs, 0, minus, fresh),
                (1, 1, 2, 2) => run_fused4::<Q, ScaledKind64, ScaledKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, s[1].k, (), (), abs, 0, minus, fresh),
                (1, 2, 2, 2) => run_fused4::<Q, ScaledKind64, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, s[0].k, (), (), (), abs, 0, minus, fresh),
                (2, 2, 2, 2) => run_fused4::<Q, PlainKind64, PlainKind64, PlainKind64, PlainKind64>(acc, ptrs, (), (), (), (), abs, 0, minus, fresh),
                _ => unreachable!("sorted twisted (<=2) < scaled < plain"),
            }
        }
        _ => unreachable!("mixed sub-batch length must be 2..=4"),
    }
}

impl AddTerms64<'_> {
    #[inline(never)]
    fn on_plain<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], t: &Tuning) {
        let n = points.len();
        let count = self.items.len();
        debug_assert!(count <= TERMS_BATCH);
        let mut prepared = [const { MaybeUninit::<PreparedPlain64<'_>>::uninit() }; TERMS_BATCH];
        for (slot, &(xs, ys, term)) in self.items.iter().enumerate() {
            let (x, y) = (&xs[j * n..(j + 1) * n], &ys[j * n..(j + 1) * n]);
            let k = term.scale64::<Q>();
            let plain = k == 1;
            let wide = self.wide && slot == 0 && !term.fresh;
            prepared[slot].write(PreparedPlain64 { x, y, k: shoup_of64::<Q>(k), plain, fresh: term.fresh, minus: term.minus(), wide });
        }
        // SAFETY: `count` entries of `prepared` are initialized.
        let prepared = unsafe { core::slice::from_raw_parts_mut(prepared.as_mut_ptr().cast::<PreparedPlain64<'_>>(), count) };
        let grain = pool_grain(n, t);
        if !self.wide && count >= 2 {
            let fresh = prepared[0].fresh;
            debug_assert!(prepared[1..].iter().all(|term| !term.fresh));
            sort_by_kind(prepared, PreparedPlain64::kind_rank);
            if count <= 4 {
                each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
                    dispatch_plain_sub::<Q>(stretch, base, prepared, fresh);
                });
            } else {
                let split = if count == 5 { 3 } else { 4 };
                let chunk = t.twist_run.clamp(256, 512);
                each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
                    let mut off = 0;
                    while off < stretch.len() {
                        let abs = base + off;
                        let end_abs = ((abs / chunk + 1) * chunk).min(base + stretch.len());
                        let len = end_abs - abs;
                        let acc = &mut stretch[off..off + len];
                        dispatch_plain_sub::<Q>(acc, abs, &prepared[..split], fresh);
                        dispatch_plain_sub::<Q>(acc, abs, &prepared[split..], false);
                        off += len;
                    }
                });
            }
            return;
        }
        let chunk = t.twist_run.clamp(256, 512);
        each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
            let mut off = 0;
            while off < stretch.len() {
                let abs = base + off;
                let end_abs = ((abs / chunk + 1) * chunk).min(base + stretch.len());
                let len = end_abs - abs;
                let acc = &mut stretch[off..off + len];
                for term in &*prepared {
                    let (x, y) = (&term.x[abs..end_abs], &term.y[abs..end_abs]);
                    if term.fresh {
                        typed!(M = term.minus, K = !term.plain => {
                            let kernel = AddKernel64::<On, M, K, Off> { acc, x, y, at: abs, k: term.k, twist: None, flags: PhantomData };
                            on_lanes64::<Q, _>(kernel);
                        });
                    } else {
                        typed!(M = term.minus, K = !term.plain, W = term.wide => {
                            let kernel = AddKernel64::<Off, M, K, W> { acc, x, y, at: abs, k: term.k, twist: None, flags: PhantomData };
                            on_lanes64::<Q, _>(kernel);
                        });
                    }
                }
                off += len;
            }
        });
    }

    #[inline(never)]
    fn on_twisted<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], t: &Tuning) {
        let n = points.len();
        let count = self.items.len();
        debug_assert!(count <= TERMS_BATCH);
        let mut twists = [const { MaybeUninit::<Twist64>::uninit() }; TWISTS_BATCH64];
        let mut prepared = [const { MaybeUninit::<Prepared64<'_>>::uninit() }; TERMS_BATCH];
        let mut twists_len = 0;
        for (slot, &(xs, ys, term)) in self.items.iter().enumerate() {
            let (x, y) = (&xs[j * n..(j + 1) * n], &ys[j * n..(j + 1) * n]);
            let (k, shift) = (term.scale64::<Q>(), term.shift(n));
            let (k_shoup, plain, twist) = if shift != 0 {
                Twist64::init::<Q>(&mut twists[twists_len], n, shift, k, t.twist_run);
                let idx = twists_len;
                twists_len += 1;
                ([0, 0], false, Some(idx))
            } else {
                (shoup_of64::<Q>(k), k == 1, None)
            };
            let wide = self.wide && slot == 0 && !term.fresh;
            prepared[slot].write(Prepared64 { x, y, k: k_shoup, plain, twist, fresh: term.fresh, minus: term.minus(), wide });
        }
        // SAFETY: `count` entries of `prepared` and `twists_len` entries of `twists` are initialized.
        let prepared = unsafe { core::slice::from_raw_parts_mut(prepared.as_mut_ptr().cast::<Prepared64<'_>>(), count) };
        let twists = unsafe { core::slice::from_raw_parts(twists.as_ptr().cast::<Twist64>(), twists_len) };
        let grain = pool_grain(n, t);
        if !self.wide && count >= 2 {
            let fresh = prepared[0].fresh;
            debug_assert!(prepared[1..].iter().all(|term| !term.fresh));
            sort_by_kind(prepared, Prepared64::kind_rank);
            if count <= 4 {
                each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
                    dispatch_mixed_sub::<Q>(stretch, base, prepared, twists, fresh);
                });
            } else {
                let split = if count == 5 { 3 } else { 4 };
                let chunk = t.twist_run.clamp(256, 512);
                each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
                    let mut off = 0;
                    while off < stretch.len() {
                        let abs = base + off;
                        let end_abs = ((abs / chunk + 1) * chunk).min(base + stretch.len());
                        let len = end_abs - abs;
                        let acc = &mut stretch[off..off + len];
                        dispatch_mixed_sub::<Q>(acc, abs, &prepared[..split], twists, fresh);
                        dispatch_mixed_sub::<Q>(acc, abs, &prepared[split..], twists, false);
                        off += len;
                    }
                });
            }
            return;
        }
        let chunk = t.twist_run.clamp(256, 512);
        each_stretch([points], grain, t.pool_budget, 0, &|base, [stretch]| {
            let mut off = 0;
            while off < stretch.len() {
                let abs = base + off;
                let end_abs = ((abs / chunk + 1) * chunk).min(base + stretch.len());
                let len = end_abs - abs;
                let acc = &mut stretch[off..off + len];
                for term in &*prepared {
                    let (x, y) = (&term.x[abs..end_abs], &term.y[abs..end_abs]);
                    let twist = term.twist.map(|idx| &twists[idx]);
                    if term.fresh {
                        typed!(M = term.minus, K = !term.plain => {
                            let kernel = AddKernel64::<On, M, K, Off> { acc, x, y, at: abs, k: term.k, twist, flags: PhantomData };
                            on_lanes64::<Q, _>(kernel);
                        });
                    } else {
                        typed!(M = term.minus, K = !term.plain, W = term.wide => {
                            let kernel = AddKernel64::<Off, M, K, W> { acc, x, y, at: abs, k: term.k, twist, flags: PhantomData };
                            on_lanes64::<Q, _>(kernel);
                        });
                    }
                }
                off += len;
            }
        });
    }
}

impl PrimeOp64 for AddTerms64<'_> {
    fn on<Q: NTTPrime64>(&self, j: usize, points: &mut [u64], _: Option<LentTables64<'_>>, t: &Tuning) {
        let n = points.len();
        if self.items.iter().all(|(_, _, term)| term.shift(n) == 0) {
            self.on_plain::<Q>(j, points, t);
        } else {
            self.on_twisted::<Q>(j, points, t);
        }
    }
}

#[repr(C, align(64))]
struct Twist64 {
    w: [u64; TWIST_MOST],
    wq: [u64; TWIST_MOST],
    log_run: u32,
    twos: u32,
    block: [u64; ODD_MAX],
    steps: [[u64; 2]; 64],
}

impl Twist64 {
    fn init<Q: NTTPrime64>(slot: &mut MaybeUninit<Twist64>, n: usize, d: usize, k: u64, run: usize) -> &Twist64 {
        let p = Q::P;
        let Some((part, twos)) = size_parts64(n) else { unreachable!("{n} is no 60-bit size") };
        let odd = NTT_ODD_PARTS64[part];
        let log_run = (run.min(1 << twos)).trailing_zeros();
        let root = ntt_root64::<Q>(n);
        let w_shift = mod_pow64(root, (n - d) as u64, p);
        let u = mod_pow64(w_shift, odd as u64, p);
        // Squares by Shoup's multiply: a 128-bit remainder is a call.
        let mut up = [0u64; 65];
        up[0] = u;
        for i in 1..=twos {
            up[i] = under(mul_shoup64(up[i - 1], shoup_of64::<Q>(up[i - 1]), p), p);
        }
        // SAFETY: `Twist64` holds only integer primitives and arrays of them, so all-zero bytes is
        // valid. Initializing in place avoids a second ~18 KiB stack copy.
        let twist = unsafe {
            slot.as_mut_ptr().write_bytes(0, 1);
            slot.assume_init_mut()
        };
        twist.log_run = log_run;
        twist.twos = twos as u32;
        twist.w[0] = 1;
        for m in 0..log_run as usize {
            let step = shoup_of64::<Q>(up[twos - 1 - m]);
            for j in 0..1usize << m {
                twist.w[(1 << m) + j] = under(mul_shoup64(twist.w[j], step, p), p);
            }
        }
        for l in 0..1usize << log_run {
            twist.wq[l] = shoup_of64::<Q>(twist.w[l])[1];
        }
        // k W^e for e under the odd part, by one Shoup multiply each.
        debug_assert!(k < p);
        let (mut by, step) = ([k; ODD_MAX], shoup_of64::<Q>(w_shift));
        for e in 1..odd {
            by[e] = under(mul_shoup64(by[e - 1], step, p), p);
        }
        for (block, &e) in twist.block.iter_mut().zip(&BLOCK_RESIDUES[part]).take(odd) {
            *block = by[e as usize];
        }
        let high = twos - log_run as usize;
        for i in 0..high {
            twist.steps[i] = shoup_of64::<Q>(up[high - 1 - i]);
        }
        twist
    }

    #[inline(always)]
    fn run_constant<Q: NTTPrime64>(&self, g: usize) -> [u64; 2] {
        let per = 1usize << (self.twos - self.log_run);
        shoup_of64::<Q>(times_steps64::<Q>(self.block[g / per], g % per, &self.steps))
    }
}

struct AddKernel64<'a, F, M, K, W> {
    acc: &'a mut [u64],
    x: &'a [u64],
    y: &'a [u64],
    // The stretch's start in the prime's points, which its runs go by.
    at: usize,
    k: [u64; 2],
    twist: Option<&'a Twist64>,
    flags: PhantomData<(F, M, K, W)>,
}

impl<Q: NTTPrime64, F: Flag, M: Flag, K: Flag, W: Flag> Kernel64<Q> for AddKernel64<'_, F, M, K, W> {
    #[inline(always)]
    unsafe fn run<V: Lanes64>(self) {
        let len = self.acc.len();
        let (acc, x, y) = (self.acc.as_mut_ptr(), self.x.as_ptr(), self.y.as_ptr());
        let Some(twist) = self.twist else {
            let mut at = add64_on::<V, Q, F, M, K, W>(acc, x, y, self.k, 0, len);
            if <V::Narrow as Lanes64>::N < V::N {
                at = add64_on::<V::Narrow, Q, F, M, K, W>(acc, x, y, self.k, at, len);
            }
            if <V::Narrow as Lanes64>::N > 1 {
                add64_on::<u64, Q, F, M, K, W>(acc, x, y, self.k, at, len);
            }
            return;
        };
        let run = 1usize << twist.log_run;
        let mut i = 0;
        while i < len {
            let g = (self.at + i) / run;
            let end = ((g + 1) * run - self.at).min(len);
            let r = twist.run_constant::<Q>(g);
            let l0 = self.at + i - g * run;
            let mut at = twisted64_on::<V, Q, F, M, W>(acc, x, y, twist, r, i, end, l0);
            if <V::Narrow as Lanes64>::N < V::N {
                at = twisted64_on::<V::Narrow, Q, F, M, W>(acc, x, y, twist, r, at, end, l0 + (at - i));
            }
            if <V::Narrow as Lanes64>::N > 1 {
                twisted64_on::<u64, Q, F, M, W>(acc, x, y, twist, r, at, end, l0 + (at - i));
            }
            i = end;
        }
    }
}

// Written where F, else added under 4p (taken from 3p more where M).
// Where W is set, acc[i] comes from a forward transform (in [0, 16p)) and is reduced under 4p first.
#[inline(always)]
unsafe fn settle64<V: Lanes64, Q: NTTPrime64, F: Flag, M: Flag, W: Flag>(acc: *mut u64, i: usize, term: V) {
    let (three, four) = (V::splat(3 * Q::P), V::splat(4 * Q::P));
    let value = if F::ON {
        if M::ON { three.vsub(term) } else { term }
    } else {
        let mut cur = V::load(acc.add(i));
        if W::ON {
            debug_assert!(cur.top() < 16 * Q::P);
            // Brings [0, 16p) into [0, 4p) with exact sign bits on AVX2/WASM (8p < 2^63).
            cur = cur.under(V::splat(8 * Q::P)).under(four);
        } else {
            debug_assert!(cur.top() < 4 * Q::P);
        }
        if M::ON {
            cur.vadd(three).vsub(term).under(four)
        } else {
            cur.vadd(term).under(four)
        }
    };
    value.store(acc.add(i));
}

#[inline(always)]
unsafe fn add64_on<V: Lanes64, Q: NTTPrime64, F: Flag, M: Flag, K: Flag, W: Flag>(acc: *mut u64, x: *const u64, y: *const u64, k: [u64; 2], mut at: usize, len: usize) -> usize {
    let (kv, p) = (splat2::<V>(k), V::splat(Q::P));
    while at + V::N <= len {
        let (xv, yv) = (V::load(x.add(at)), V::load(y.add(at)));
        let term = if K::ON { point_settled_on::<V, Q>(xv, shoup_on(yv, kv, p)) } else { point_on::<V, Q>(xv, yv) };
        settle64::<V, Q, F, M, W>(acc, at, term);
        at += V::N;
    }
    at
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn twisted64_on<V: Lanes64, Q: NTTPrime64, F: Flag, M: Flag, W: Flag>(
    acc: *mut u64,
    x: *const u64,
    y: *const u64,
    twist: &Twist64,
    r: [u64; 2],
    mut at: usize,
    end: usize,
    l0: usize,
) -> usize {
    let (rv, p) = (splat2::<V>(r), V::splat(Q::P));
    let start = at;
    while at + V::N <= end {
        let l = l0 + (at - start);
        let xr = shoup_on(V::load(x.add(at)), rv, p);
        let yt = shoup_on(V::load(y.add(at)), [V::load(twist.w.as_ptr().add(l)), V::load(twist.wq.as_ptr().add(l))], p);
        settle64::<V, Q, F, M, W>(acc, at, point_settled_on::<V, Q>(xr, yt));
        at += V::N;
    }
    at
}

#[cfg(test)]
pub(crate) fn plan_primes(plan: &SpectrumPlan<'_>) -> Vec<u64> {
    match plan.plan {
        Plan::Pool(sizes) => sizes.primes().iter().map(|&idx| super::field::NTT_POOL[idx] as u64).collect(),
        Plan::Wide(_) => super::field::NTT_PRIMES64.to_vec(),
    }
}

#[cfg(all(test, feature = "wgpu"))]
pub(crate) fn plan_sizes(plan: &SpectrumPlan<'_>) -> Vec<usize> {
    match plan.plan {
        Plan::Pool(sizes) => sizes.sizes().to_vec(),
        Plan::Wide(n) => vec![n; 3],
    }
}

// A spectrum's calls on the device. The twist is made by the CPU's code with `Lazy`'s second words.
#[cfg(feature = "wgpu")]
mod device {
    use super::*;
    use crate::field::Lazy;
    use crate::gpu::{self, DeviceTerm};

    pub(super) fn storage(plan: &SpectrumPlan<'_>) -> Result<DeviceStorage, NttError> {
        let spectrum = match plan.plan {
            Plan::Pool(sizes) => gpu::device_spectrum(sizes.sizes(), 4),
            Plan::Wide(n) => gpu::device_spectrum(&[n; 3], 8),
        }?;
        Ok(DeviceStorage { plan: plan.plan, spectrum })
    }

    pub(super) fn forward(plan: &SpectrumPlan<'_>, x: &[u64], store: &DeviceStorage) -> Result<(), String> {
        let t = &plan.tuning;
        match plan.plan {
            Plan::Pool(sizes) => gpu::spectrum_forward32(&sizes, x, &store.spectrum, t),
            Plan::Wide(n) => gpu::spectrum_forward64(n, x, &store.spectrum, t),
        }
        .map_err(|declined| declined.reason)
    }

    pub(super) fn term(plan: &SpectrumPlan<'_>, acc: &DeviceStorage, x: &DeviceStorage, y: &DeviceStorage, term: Term, wide: bool) -> Result<(), String> {
        let (t, run) = (&plan.tuning, plan.tuning.twist_run);
        match plan.plan {
            Plan::Pool(sizes) => {
                let terms: Vec<DeviceTerm<u32>> = sizes.primes().iter().zip(sizes.sizes()).map(|(&idx, &n)| with_ntt_prime(idx, Term32 { n, term, run })).collect();
                gpu::spectrum_term32(&sizes, &acc.spectrum, &x.spectrum, &y.spectrum, &terms, t)
            }
            Plan::Wide(n) => {
                let terms = [term64::<Q1>(n, term, run), term64::<Q2>(n, term, run), term64::<Q3>(n, term, run)];
                gpu::spectrum_term64(n, &acc.spectrum, &x.spectrum, &y.spectrum, &terms, wide, t)
            }
        }
        .map_err(|declined| declined.reason)
    }

    pub(super) fn terms(
        plan: &SpectrumPlan<'_>,
        acc: &DeviceStorage,
        terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)],
        into: u32,
        fresh: bool,
        wide: bool,
    ) -> Result<(), String> {
        let items: Vec<(&DeviceStorage, &DeviceStorage, Term)> = terms
            .iter()
            .filter(|&&(x, y, _, _)| !x.fresh && !y.fresh)
            .enumerate()
            .map(|(j, &(x, y, shift, sign))| {
                let (Words::Device(xs), Words::Device(ys)) = (&x.words, &y.words) else {
                    unreachable!("the spectra of one plan are all in its kind of storage")
                };
                (&**xs, &**ys, Term::new(x, y, shift, sign, into, fresh && j == 0))
            })
            .collect();
        let (t, run) = (&plan.tuning, plan.tuning.twist_run);
        match plan.plan {
            Plan::Pool(sizes) => {
                let built: Vec<(&gpu::DeviceSpectrum, &gpu::DeviceSpectrum, Vec<DeviceTerm<u32>>)> = items
                    .iter()
                    .map(|&(x, y, term)| {
                        let per: Vec<DeviceTerm<u32>> = sizes.primes().iter().zip(sizes.sizes()).map(|(&idx, &n)| with_ntt_prime(idx, Term32 { n, term, run })).collect();
                        (&x.spectrum, &y.spectrum, per)
                    })
                    .collect();
                gpu::spectrum_terms32(&sizes, &acc.spectrum, &built, fresh, t)
            }
            Plan::Wide(n) => {
                let built: Vec<(&gpu::DeviceSpectrum, &gpu::DeviceSpectrum, [DeviceTerm<u64>; 3])> = items
                    .iter()
                    .map(|&(x, y, term)| {
                        let per = [term64::<Q1>(n, term, run), term64::<Q2>(n, term, run), term64::<Q3>(n, term, run)];
                        (&x.spectrum, &y.spectrum, per)
                    })
                    .collect();
                gpu::spectrum_terms64(n, &acc.spectrum, &built, fresh, wide, t)
            }
        }
        .map_err(|declined| declined.reason)
    }

    struct ScalePrime32 {
        deg: u32,
    }

    impl NTTPrimeFn for ScalePrime32 {
        type Out = [u32; 2];
        fn call<P: NTTPrime32>(self) -> [u32; 2] {
            let k = pow2_mod32(32 * self.deg as i64, P::P);
            [k, shoup_pre(k, P::P)]
        }
    }

    pub(super) fn scale(plan: &SpectrumPlan<'_>, acc: &DeviceStorage, deg: u32) -> Result<(), String> {
        let t = &plan.tuning;
        match plan.plan {
            Plan::Pool(sizes) => {
                let scales: Vec<[u32; 2]> = sizes.primes().iter().map(|&idx| with_ntt_prime(idx, ScalePrime32 { deg })).collect();
                gpu::spectrum_scale32(&sizes, &acc.spectrum, &scales, t)
            }
            Plan::Wide(n) => {
                let scales = [
                    shoup_of64::<Q1>(pow2_mod64(64 * deg as i64, Q1::P)),
                    shoup_of64::<Q2>(pow2_mod64(64 * deg as i64, Q2::P)),
                    shoup_of64::<Q3>(pow2_mod64(64 * deg as i64, Q3::P)),
                ];
                gpu::spectrum_scale64(n, &acc.spectrum, &scales, t)
            }
        }
        .map_err(|declined| declined.reason)
    }

    struct Term32 {
        n: usize,
        term: Term,
        run: usize,
    }

    impl NTTPrimeFn for Term32 {
        type Out = DeviceTerm<u32>;
        fn call<P: NTTPrime32>(self) -> DeviceTerm<u32> {
            let Term32 { n, term, run } = self;
            let (k, shift) = (term.scale32::<P>(), term.shift(n));
            let (fresh, minus) = (term.fresh, term.minus());
            if shift == 0 {
                return DeviceTerm { fresh, minus, scale: (k != 1).then(|| [k, shoup_pre(k, P::P)]), twist: None };
            }
            let mut twist = MaybeUninit::<Twist32>::uninit();
            let twist = Twist32::init::<Lazy, P>(&mut twist, n, shift, k, run);
            let len = 1usize << twist.log_run;
            let table = twist.w[..len].iter().chain(&twist.wp[..len]).copied().collect();
            let runs = (0..n / len)
                .flat_map(|g| {
                    let r = twist.run_constant::<Lazy, P>(g);
                    [r.w, r.wp]
                })
                .collect();
            DeviceTerm { fresh, minus, scale: None, twist: Some((table, runs, twist.log_run)) }
        }
    }

    fn term64<Q: NTTPrime64>(n: usize, term: Term, run: usize) -> DeviceTerm<u64> {
        let (k, shift) = (term.scale64::<Q>(), term.shift(n));
        let (fresh, minus) = (term.fresh, term.minus());
        if shift == 0 {
            return DeviceTerm { fresh, minus, scale: (k != 1).then(|| shoup_of64::<Q>(k)), twist: None };
        }
        let mut twist = MaybeUninit::<Twist64>::uninit();
        let twist = Twist64::init::<Q>(&mut twist, n, shift, k, run);
        let len = 1usize << twist.log_run;
        let table = (0..len).flat_map(|l| [twist.w[l], twist.wq[l]]).collect();
        let runs = (0..n / len).flat_map(|g| twist.run_constant::<Q>(g)).collect();
        DeviceTerm { fresh, minus, scale: None, twist: Some((table, runs, twist.log_run)) }
    }

    pub(super) fn times(plan: &SpectrumPlan<'_>, acc: &DeviceStorage, y: Option<&DeviceStorage>) -> Result<(), String> {
        let (t, y) = (&plan.tuning, y.map(|y| &y.spectrum));
        match plan.plan {
            Plan::Pool(sizes) => gpu::spectrum_times32(&sizes, &acc.spectrum, y, t),
            Plan::Wide(n) => gpu::spectrum_times64(n, &acc.spectrum, y, t),
        }
        .map_err(|declined| declined.reason)
    }

    pub(super) fn invert(plan: &SpectrumPlan<'_>, store: &DeviceStorage, (deg, wide): (u32, bool), from: usize, out: [&mut [u64]; 3]) -> Result<(), String> {
        let t = &plan.tuning;
        match plan.plan {
            Plan::Pool(sizes) => gpu::spectrum_invert32(&sizes, &store.spectrum, &plan.crt32(&sizes, deg), from, out, t),
            Plan::Wide(n) => gpu::spectrum_invert64(n, &store.spectrum, wide, &plan.crt64(n, deg), from, out, t),
        }
        .map_err(|declined| declined.reason)
    }
}

// Without `wgpu` no GPU plan exists, so nothing here is reached.
#[cfg(not(feature = "wgpu"))]
mod device {
    use super::*;

    pub(super) fn storage(_: &SpectrumPlan<'_>) -> Result<DeviceStorage, NttError> {
        Err(NttError::NoDevice)
    }

    pub(super) fn forward(_: &SpectrumPlan<'_>, _: &[u64], _: &DeviceStorage) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }

    pub(super) fn term(_: &SpectrumPlan<'_>, _: &DeviceStorage, _: &DeviceStorage, _: &DeviceStorage, _: Term, _: bool) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }

    pub(super) fn terms(_: &SpectrumPlan<'_>, _: &DeviceStorage, _: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)], _: u32, _: bool, _: bool) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }

    pub(super) fn scale(_: &SpectrumPlan<'_>, _: &DeviceStorage, _: u32) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }

    pub(super) fn times(_: &SpectrumPlan<'_>, _: &DeviceStorage, _: Option<&DeviceStorage>) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }

    pub(super) fn invert(_: &SpectrumPlan<'_>, _: &DeviceStorage, _: (u32, bool), _: usize, _: [&mut [u64]; 3]) -> Result<(), Fault> {
        unreachable!("a GPU plan without the `wgpu` feature")
    }
}
