//! Number-theoretic transforms on 30-bit primes (a pool of eight, in SIMD lanes) and on three
//! 60-bit primes, at the two levels a caller works at:
//!
//! - **A product** ([`Product`]): two big integers' limbs in, their product's limbs out. The
//!   primes, the transforms and the carries are all the crate's, and so is the choice of tier.
//! - **A convolution** ([`Convolution`]): two sequences of `u64`, each coefficient of their linear or
//!   cyclic convolution exact as three limbs, on the 32-bit primes or the 64-bit ones, on the CPU
//!   or a GPU, as the caller names. Beside it [`SpectrumPlan`]: operands kept as spectra on every
//!   prime, sums of shifted products of them made in the spectrum, and one way back each.
//!
//! Each is a plan made for a shape, which says at once what it cannot do ([`NttError`]) and how
//! long every buffer is; the caller lends every buffer and passes a [`Tuning`]. The twiddle tables
//! are the process's, or built in memory the caller lends ([`Product::new_in`], and `cpu32_in` and
//! `cpu64_in` of the other two): a call on such a plan that stays on the CPU and off the pool
//! takes nothing from the heap. Every buffer is under a line in the plan's lengths, which each
//! plan's `SLOPE` and `EXTRA` constants give ([`Product::TABLE_SLOPE`]: `SLOPE * N + EXTRA` words
//! for operands of N limbs), for a caller whose memory is sized when it is compiled. Built with the
//! `wgpu` feature the GPU runs what a plan sends it, and a GPU's spectra live in a
//! [`DeviceStorage`] the caller holds; with `files`, a product or a convolution runs from files past
//! memory.
//!
//! The `std` feature is on by default. Without it (`default-features = false`) the crate is
//! `no_std` and has no dependency: there is no process to keep tables for and no pool, so every plan
//! is made on tables the caller lends and every call runs where it is made. A plan takes every
//! length its tables hold ([`Product::takes`]), so it is made once and kept.
//!
//! ## Internal stack footprint
//!
//! Even when all caller buffers live off the stack, the kernels use fixed stack scratch:
//! - 30-bit CRT: 5–6 KiB digit buffer (~8 KiB total frame on AArch64) at the presets' default
//!   block size (`256` coefficients; up to 24 KiB buffer / ~26.5 KiB frame at `1024`). 60-bit CRT
//!   uses < 1 KiB.
//! - Shifted spectrum terms: ~9.2 KiB frame (~10.1 KiB peak with `Twist32::init`) for single-term
//!   30-bit `mul_add_shifted`, and ~18.2 KiB (~19.9 KiB peak with `Twist64::init`) for 60-bit.
//!   Plain (`shift == 0`) `mul_add` and unshifted `mul_add_terms` batches allocate no twist tables
//!   on the stack (< 1 KiB). Shifted `mul_add_terms` batches cap concurrent twists to 4 on the
//!   30-bit tier and 2 on the 60-bit tier (~37–39 KiB peak on either tier).

// Without the `std` feature the crate is `no_std`, with no heap and no dependency: plans on tables
// the caller lends, every call where it is made. (A test build links `std` for its harness whatever
// the features; the unit tests themselves are a build with `std`'s, so without it the helpers they
// alone call are left over.)
#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(all(test, not(feature = "std")), allow(dead_code, unused_imports))]
#![allow(long_running_const_eval)]

mod convolution;
mod crt;
mod field;
#[cfg(feature = "files")]
mod files;
#[cfg(feature = "wgpu")]
mod gpu;
mod preset;
mod size;
mod spectrum;
mod transform;
mod twiddles;

#[cfg(all(test, feature = "std"))]
mod profile;
#[cfg(all(test, feature = "std"))]
mod tests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// The public API: 12 names, with `Tuning` and `Cut` below.
pub use convolution::{Convolution, Product, Shape};
pub use size::{Bound, NttError};
pub use spectrum::{DeviceStorage, Sign, Spectrum, SpectrumPlan, SpectrumStorage};

// Not API: for the benchmark, examples and timings.
#[doc(hidden)]
pub mod dev {
    #[cfg(feature = "std")]
    pub use crate::convolution::ntt_product;
    pub use crate::convolution::{ntt_convolution32, ntt_convolution64, ntt_product_scratch_len, ntt_sqr_convolution32, ntt_sqr_convolution64};
    pub use crate::crt::{ScaledCrt32, ScaledCrt64, CRT32, CRT64};
    pub use crate::field::{
        exp_cnt, mod_mul32, mod_pow32, ntt_lanes, ntt_lanes64, odd_part_fits, with_ntt_prime,
        NTTPrime32, NTTPrime64, NTTPrimeFn, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL, NTT_PRIMES64, P1, P2, P3, P4, P5,
        P6, P7, P8, Q1, Q2, Q3,
    };
    pub use crate::size::{find_ntt_size, ntt_cost, ntt_size64, ntt_sizes32, NttSizes, NttTooLarge, NTT_MAX_LEN, NTT_MAX_PRIMES};
    pub use crate::transform::{
        ntt32, ntt64, ntt64_reduced, ntt_natural_order, ntt_one_lane, ntt_transform_order, transform32, NttSpectrum,
    };
    pub use crate::twiddles::{ntt_root32, ntt_root64, NTTBackward, NTTDir, NTTForward, NTTTwidles32, NTTTwidles64, SliceNTTTwidles};
    #[cfg(feature = "std")]
    pub use crate::twiddles::{dyn_ntt_table32, dyn_ntt_table64, DynNTTTwidles32, DynNTTTwidles64};
    /// The GPU a product runs on where its tuning sends it (`Tuning::device_from`), if any.
    #[cfg(feature = "wgpu")]
    pub use crate::gpu::adapter as gpu_adapter;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Device {
    Cpu,
    Gpu,
}

pub(crate) fn gpu_here() -> bool {
    #[cfg(feature = "wgpu")]
    {
        gpu::adapter().is_some()
    }
    #[cfg(not(feature = "wgpu"))]
    {
        false
    }
}

/// How a pass is cut into stretches across rayon's pool: stretches of `least` points, and only
/// where that makes `count` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The fewest points a stretch has.
    pub least: usize,
    /// The fewest stretches a pass is cut into.
    pub count: usize,
}

const fn within(v: usize, least: usize, most: usize) -> usize {
    if v < least {
        least
    } else if v > most {
        most
    } else {
        v
    }
}

const fn cut(c: Cut) -> Cut {
    Cut { least: within(c.least, Tuning::CUT_MIN, usize::MAX), count: within(c.count, Tuning::CUT_MIN, usize::MAX) }
}

// Whether `n` is at or past a threshold; `None` is never.
#[inline(always)]
pub(crate) const fn reaches(from: Option<usize>, n: usize) -> bool {
    match from {
        Some(from) => n >= from,
        None => false,
    }
}

// `n`, and no more than a limit; `None` is no limit.
#[inline(always)]
#[allow(dead_code)]
pub(crate) const fn capped(n: usize, most: Option<usize>) -> usize {
    match most {
        Some(most) if most < n => most,
        _ => n,
    }
}

// A threshold or a limit no less than `least`; `None` stays.
const fn at_least(v: Option<usize>, least: usize) -> Option<usize> {
    match v {
        Some(v) => Some(within(v, least, usize::MAX)),
        None => None,
    }
}

// A field's value by the rest of its name: nothing, or a cut's `.least` and `.count`. Only a field
// that can be `None` takes or gives one.
trait Knob: Sized {
    fn part(&self, part: &str) -> Option<Option<usize>>;
    fn with_part(self, part: &str, value: Option<usize>) -> Option<Self>;
    fn source(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result;
}

impl Knob for usize {
    fn part(&self, part: &str) -> Option<Option<usize>> {
        part.is_empty().then_some(Some(*self))
    }
    fn with_part(self, part: &str, value: Option<usize>) -> Option<Self> {
        value.filter(|_| part.is_empty())
    }
    fn source(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if *self == usize::MAX {
            f.write_str("usize::MAX")
        } else {
            write!(f, "{self}")
        }
    }
}

impl Knob for Option<usize> {
    fn part(&self, part: &str) -> Option<Option<usize>> {
        part.is_empty().then_some(*self)
    }
    fn with_part(self, part: &str, value: Option<usize>) -> Option<Self> {
        part.is_empty().then_some(value)
    }
    fn source(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Some(value) => {
                f.write_str("Some(")?;
                value.source(f)?;
                f.write_str(")")
            }
            None => f.write_str("None"),
        }
    }
}

impl Knob for u32 {
    fn part(&self, part: &str) -> Option<Option<usize>> {
        part.is_empty().then_some(Some(*self as usize))
    }
    fn with_part(self, part: &str, value: Option<usize>) -> Option<Self> {
        value.filter(|_| part.is_empty()).map(|value| value.min(u32::MAX as usize) as u32)
    }
    fn source(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self}")
    }
}

impl Knob for Cut {
    fn part(&self, part: &str) -> Option<Option<usize>> {
        match part {
            ".least" => Some(Some(self.least)),
            ".count" => Some(Some(self.count)),
            _ => None,
        }
    }
    fn with_part(self, part: &str, value: Option<usize>) -> Option<Self> {
        match part {
            ".least" => Some(Cut { least: value?, ..self }),
            ".count" => Some(Cut { count: value?, ..self }),
            _ => None,
        }
    }
    fn source(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Cut { least: ")?;
        self.least.source(f)?;
        f.write_str(", count: ")?;
        self.count.source(f)?;
        f.write_str(" }")
    }
}

macro_rules! tuning {
    (
        pub { $( $(#[$doc:meta])* $field:ident, $with:ident: $ty:ty = |$v:ident| $fix:expr; )* }
        crate { $( $(#[$cdoc:meta])* $cfield:ident, $cwith:ident: $cty:ty = |$cv:ident| $cfix:expr; )* }
    ) => {
        /// Every number that changes how fast the crate runs and nothing else, that differs by
        /// machine. A caller passes one to each call.
        ///
        /// [`Tuning::preset`] gives this target's measured values for a thread count. Each field's
        /// setter (`with_...`) brings its value into range, so every `Tuning` gives the same
        /// results; the setters are the only way to change one. Numbers that measured the same on
        /// every machine timed are the crate's own and not fields here.
        ///
        /// A field that says from what size something is done, or the most of something, is an
        /// `Option<usize>`: `None` is never (or no limit), `Some(0)` always.
        ///
        /// ```
        /// use bigbits_ntt::Tuning;
        /// // The preset for a pool of eight threads, its 30-bit tier kept off the pool under
        /// // more work.
        /// let tuning = Tuning::preset(8).with_pool_from(Some(1 << 18));
        /// assert_eq!(tuning.pool_from(), Some(1 << 18));
        /// // One thread's preset never touches the pool, and no preset a GPU.
        /// assert_eq!(Tuning::preset(1).pool_from(), None);
        /// assert_eq!(tuning.device_from(), None);
        /// ```
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub struct Tuning {
            $(pub(crate) $field: $ty,)*
            // The crate's own: the same on every machine timed, set by the presets alone.
            $(pub(crate) $cfield: $cty,)*
            // Active worker budget on the pool (`1` = off pool / unsplit; `2..pool` = sub-pool
            // graduated cap; `usize::MAX` = full pool work-stealing). Set by `pooled`/`with_budget`.
            pub(crate) pool_budget: usize,
        }

        impl Tuning {
            $(
                $(#[$doc])*
                #[inline]
                pub const fn $field(&self) -> $ty {
                    self.$field
                }

                #[doc = concat!("This tuning with [`", stringify!($field), "`](Self::", stringify!($field), ") set, brought into its range.")]
                #[inline]
                #[must_use]
                pub const fn $with(mut self, $v: $ty) -> Self {
                    self.$field = $fix;
                    self
                }
            )*
            $(
                $(#[$cdoc])*
                #[inline]
                #[allow(dead_code)]
                pub(crate) const fn $cfield(&self) -> $cty {
                    self.$cfield
                }

                #[inline]
                #[must_use]
                #[allow(dead_code)]
                pub(crate) const fn $cwith(mut self, $cv: $cty) -> Self {
                    self.$cfield = $cfix;
                    self
                }
            )*
        }

        impl Tuning {
            /// The fields' names for [`with_named`](Self::with_named); a cut's are `<field>.least`
            /// and `<field>.count`.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($field),)*];

            /// This tuning with the named field set through its setter; `None` for no such name,
            /// and for `None` given to a field that is a plain number (which is how to tell the
            /// two kinds of field apart by name).
            #[must_use]
            pub fn with_named(self, name: &str, value: Option<usize>) -> Option<Self> {
                $(
                    if let Some(part) = name.strip_prefix(stringify!($field)) {
                        if part.is_empty() || part.starts_with('.') {
                            return Some(self.$with(Knob::with_part(self.$field, part, value)?));
                        }
                    }
                )*
                None
            }

            /// The named field's value, a plain number's as `Some` of it; `None` for no such name.
            pub fn named(&self, name: &str) -> Option<Option<usize>> {
                $(
                    if let Some(part) = name.strip_prefix(stringify!($field)) {
                        if part.is_empty() || part.starts_with('.') {
                            return Knob::part(&self.$field, part);
                        }
                    }
                )*
                None
            }

            // Every field's name, the crate's own too: for its tests and its timings (`NTT_TUNE`).
            #[allow(dead_code)]
            pub(crate) const ALL_NAMES: &'static [&'static str] = &[$(stringify!($field),)* $(stringify!($cfield),)*];

            // `with_named` over every field, the crate's own too.
            #[allow(dead_code)]
            pub(crate) fn with_any_named(self, name: &str, value: Option<usize>) -> Option<Self> {
                if let Some(set) = self.with_named(name, value) {
                    return Some(set);
                }
                $(
                    if let Some(part) = name.strip_prefix(stringify!($cfield)) {
                        if part.is_empty() || part.starts_with('.') {
                            return Some(self.$cwith(Knob::with_part(self.$cfield, part, value)?));
                        }
                    }
                )*
                None
            }

            // `named` over every field, the crate's own too.
            #[allow(dead_code)]
            pub(crate) fn any_named(&self, name: &str) -> Option<Option<usize>> {
                if let Some(value) = self.named(name) {
                    return Some(value);
                }
                $(
                    if let Some(part) = name.strip_prefix(stringify!($cfield)) {
                        if part.is_empty() || part.starts_with('.') {
                            return Knob::part(&self.$cfield, part);
                        }
                    }
                )*
                None
            }
        }

        /// As the calls that make it: the preset it comes from, then the fields it changes.
        impl core::fmt::Debug for Tuning {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                // A caller's tuning is a preset with fields set, so it has the crate's own numbers of
                // a row; of those rows, the one it changes least.
                let mut from: Option<(usize, Tuning, usize)> = None;
                for &(threads, row) in preset::PRESETS {
                    if true $(&& row.$cfield == self.$cfield)* {
                        let changes = 0 $(+ (row.$field != self.$field) as usize)*;
                        if from.is_none_or(|(.., least)| changes < least) {
                            from = Some((threads, row, changes));
                        }
                    }
                }
                let (threads, base) = from.map_or((1, Tuning::preset(1)), |(threads, row, _)| (threads, row));
                write!(f, "Tuning::preset({threads})")?;
                $(
                    if self.$field != base.$field {
                        write!(f, ".{}(", stringify!($with))?;
                        Knob::source(&self.$field, f)?;
                        f.write_str(")")?;
                    }
                )*
                // Only the crate's own tunings (its tests') have numbers of no row.
                if from.is_none() {
                    $(
                        if self.$cfield != base.$cfield {
                            write!(f, " {}=", stringify!($cfield))?;
                            Knob::source(&self.$cfield, f)?;
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

tuning! {
    pub {
        /// The work from which a call of the 30-bit tier runs on rayon's pool, in the points its
        /// transforms go over: a spectrum's forward transform its primes' points, a convolution 3 n a
        /// prime, a square 2 n, a [`Product`] its primes' convolutions plus the 30-bit multi-prime
        /// CRT pass (3/8 of a forward transform), and a spectrum's term or pointwise product a
        /// fraction of its primes' points (what it costs against a transform), as building a plan's
        /// tables in lent memory is a fraction of their roots.
        /// `None`: never, as in every one-thread preset.
        ///
        /// Under it a call never touches the pool. Over it, a call from outside the pool is taken there
        /// whole with a worker budget graduated from `work / floor` up to the active pool width;
        /// from one of the pool's threads it runs where it is.
        pool_from, with_pool_from: Option<usize> = |v| v;
        /// [`pool_from`](Self::pool_from) for the 60-bit tier's calls (a 64-bit convolution or
        /// spectrum, a product on that tier), in its points (each about three times the work).
        pool_from64, with_pool_from64: Option<usize> = |v| v;
        /// On the pool, the points from which a block of one transform splits into pieces run side by
        /// side (never a core under 256 points). `None`: no transform splits. Whole transforms
        /// always run side by side there.
        split_from, with_split_from: Option<usize> = |v| v;
        /// Coefficients from which a [`Product`] or [`SpectrumPlan::cpu`] takes the 60-bit tier
        /// where the 30-bit one also reaches (a [`Convolution`] or explicit `cpu32`/`cpu64` names
        /// its own). `None`: only past its reach.
        wide, with_wide: Option<usize> = |v| v;
        /// Coefficients (`len_a + len_b - 1`) from which an unbalanced [`Product`] runs 1D
        /// overlap-add chunking over its longer operand (reusing the shorter operand's spectrum
        /// across chunks and keeping unbalanced products inside the 30-bit tier past its single-
        /// transform reach). `None`: never chunk (always a single full-length transform).
        chunk_from, with_chunk_from: Option<usize> = |v| v;
        /// The least block of the 60-bit core whose two-layer pass and its quarters' passes share one
        /// trip where the core splits. `None`: never. At least [`Tuning::TRIP_MIN`] (16).
        trip, with_trip: Option<usize> = |v| at_least(v, Tuning::TRIP_MIN);
        /// Points a prime from which a 60-bit product's three primes run in turn on the pool, each
        /// convolution splitting on its own, sharing one buffer for the second operand's points: there
        /// [`Product::scratch_len`] and [`Convolution::scratch_len`] ask 4 words a point, not 6. Off
        /// the pool they always run in turn. `None`: side by side on the pool at every size.
        turn64, with_turn64: Option<usize> = |v| v;
        /// How a load or a pointwise product is cut for the pool, and a 60-bit plan's tables as they
        /// are built in lent memory there. Each field is at least [`Tuning::CUT_MIN`] (1).
        cut_light, with_cut_light: Cut = |v| cut(v);
        /// Points from which a 30-bit convolution loads an operand and runs its widest layer in one
        /// pass. `None`: never. At least [`Tuning::LOAD_TOP_FROM_MIN`] (2).
        load_top_from, with_load_top_from: Option<usize> = |v| at_least(v, Tuning::LOAD_TOP_FROM_MIN);
        /// The bytes of a cache line, how far apart a spectrum's reordering into frequency order asks
        /// for its runs ahead: [`Tuning::LINE_RANGE`] (8 to 4,096). Only the crate's own tools reorder
        /// a spectrum; no plan reads this.
        line, with_line: usize = |v| within(v, Tuning::LINE_RANGE.0, Tuning::LINE_RANGE.1);
        /// Points of a 60-bit product's core from which its leaves make their own roots, of a leaf's
        /// table and a root a layer, and its tables hold only what the passes above them read (a 64th of
        /// a leaf from the top): of the tables' 16 bytes a point a prime, and their reads, nearly
        /// nothing, for the arithmetic of the leaves' roots. The same words. `None`: never. A plan on
        /// lent tables (`cpu64_in`, [`Product::new_in`]) holds whole tables and does not read this.
        leaf_roots64, with_leaf_roots64: Option<usize> = |v| v;
        /// Coefficients from which a [`Product`] runs on a GPU (built with the `wgpu` feature),
        /// whichever tier it would take on the CPU: there on the 30-bit tier where that has sizes and
        /// the product is under [`device_wide`](Self::device_wide), and on the 60-bit tier otherwise.
        /// `None`: never, as in every preset. Without the feature, with no device, or where the
        /// device declines a product (its limits, its memory, an error), the product runs on the CPU.
        /// A [`Convolution`] made by `gpu32` or `gpu64` runs there at every size.
        device_from, with_device_from: Option<usize> = |v| v;
        /// The threads a workgroup on the GPU in the 30-bit tier: a power of two in
        /// [`Tuning::DEVICE_GROUP_RANGE`] (1 to 256). A workgroup's tile in workgroup memory is the
        /// points its threads hold, and the core's passes take a tile at a time where a block holds one
        /// (and the device's workgroup memory does).
        device_group, with_device_group: u32 = |v| 1 << (usize::BITS - 1 - within(v as usize, Tuning::DEVICE_GROUP_RANGE.0 as usize, Tuning::DEVICE_GROUP_RANGE.1 as usize).leading_zeros());
        /// Coefficients from which a product on a GPU runs on the 60-bit tier where the 30-bit tier also
        /// has sizes for it. `None`: only past the 30-bit tier's reach, where the device always
        /// runs the 60-bit tier.
        device_wide, with_device_wide: Option<usize> = |v| v;
        /// Whether the 60-bit tier's GPU kernels hold a word as one of the device's 64-bit integers,
        /// where it has them, rather than as two 32-bit ones: 0 or 1. The words are the same.
        device_native64, with_device_native64: u32 = |v| within(v as usize, 0, 1) as u32;
        /// The most bytes a 60-bit product holds on the GPU, the tables kept for the process among them.
        /// Past it a product holds one prime's tables at a time, and past that it runs out of core,
        /// through the scratch. `None`: what the device has.
        device_memory64, with_device_memory64: Option<usize> = |v| v;
    }
    crate {
        /// The layers such a trip takes: the block's pass and the passes under it, as many as this (and
        /// the block has), a tile of each of its 2^this legs at a time. 4 (its pass and its quarters')
        /// or 6. The same words at either.
        trip_layers, with_trip_layers: u32 = |v| (within(v as usize, 4, 6) & !1) as u32;
        /// The least block of the 60-bit tier whose radix-3 stage and its thirds' share one trip over
        /// it, a tile at a time (a radix-9 trip: the same steps as a trip each). `None`: never.
        /// At least 9.
        trip9, with_trip9: Option<usize> = |v| at_least(v, 9);
        /// How a radix stage's butterflies are cut for the pool.
        cut_stage, with_cut_stage: Cut = |v| cut(v);
        /// How a pass of the core is cut for the pool, wherever the core splits.
        cut_core, with_cut_core: Cut = |v| cut(v);
        /// How a product's or a spectrum's CRT is cut for the pool.
        cut_crt, with_cut_crt: Cut = |v| cut(v);
        /// How the last pass of a reduced transform is cut for the pool (nothing follows it in the
        /// call). Only the crate's own tools run one: no plan reads this.
        cut_last, with_cut_last: Cut = |v| cut(v);
        /// The 30-bit tier's leaf, as a power of two of points: the largest core done layer by layer. 6
        /// to 30.
        leaf_log, with_leaf_log: u32 = |v| within(v as usize, 6, 30) as u32;
        /// The legs, in points, from which the 30-bit radix-5 stage asks for its streams ahead.
        /// `None`: never.
        prefetch_from, with_prefetch_from: Option<usize> = |v| v;
        /// How many points ahead it asks. At most 2^20.
        prefetch_ahead, with_prefetch_ahead: usize = |v| within(v, 0, 1 << 20);
        /// The coefficients the 30-bit CRT works on at a time: a power of two from 64 to 1,024.
        crt_block, with_crt_block: usize = |v| 1 << (usize::BITS - 1 - within(v, 64, 1024).leading_zeros());
        /// The points a spectrum's shifted term goes over on one table of its twist, and so one
        /// constant: a power of two from 16 to 1,024 (a table that long a prime is on the stack).
        twist_run, with_twist_run: usize = |v| 1 << (usize::BITS - 1 - within(v, 16, 1024).leading_zeros());
        /// The runs ahead that a spectrum's reordering into frequency order asks for. At most 64. Only
        /// the crate's own tools reorder a spectrum: no plan reads this or the next two.
        tile_ahead, with_tile_ahead: usize = |v| within(v, 0, 64);
        /// The bytes of a buffer from which a reordering asks ahead at all. `None`: never.
        tile_ask_from, with_tile_ask_from: Option<usize> = |v| v;
        /// The 60-bit tier's leaf, in points: the largest block done a pass at a time. A power of four,
        /// at least 4.
        leaf64, with_leaf64: usize = |v| 1 << ((usize::BITS - 1 - within(v, 4, usize::MAX).leading_zeros()) & !1);
        /// The points of each leg in a tile where the 60-bit tier makes several passes in one trip. At
        /// least 1.
        tile64, with_tile64: usize = |v| within(v, 1, usize::MAX);
        /// Points from which a 60-bit power-of-two transform with an odd count of layers runs its top
        /// three in one trip. `None`: never. At least 8.
        top8_min, with_top8_min: Option<usize> = |v| at_least(v, 8);
        /// The layers of the core a GPU thread holds in registers at once, in a pass of its own or
        /// between two exchanges of a tile in workgroup memory: 1 to 4.
        device_layers, with_device_layers: u32 = |v| within(v as usize, 1, 4) as u32;
        /// The least columns of a tile a core pass on the GPU strides over, which a row of the tile has
        /// adjacent: a power of two from 1 to 256. A pass but the last takes up to the tile's layers
        /// less their log.
        device_columns, with_device_columns: u32 = |v| 1 << (usize::BITS - 1 - within(v as usize, 1, 256).leading_zeros());
        /// Whether the GPU's kernels make a product's high half of one 64-bit product, where the device
        /// has 64-bit integers, rather than of four 16-bit ones: 0 or 1. The words are the same.
        device_int64, with_device_int64: u32 = |v| within(v as usize, 0, 1) as u32;
        /// The layers of the 60-bit core a GPU thread holds in registers between two exchanges of a
        /// tile: 2 to 4. A thread holds 2^`device_layers64` points, and runs whole two-layer passes on
        /// them.
        device_layers64, with_device_layers64: u32 = |v| within(v as usize, 2, 4) as u32;
        /// The threads a workgroup on the GPU in the 60-bit tier: a power of two from 1 to 1,024, and no
        /// more than the device takes.
        device_group64, with_device_group64: u32 = |v| 1 << (usize::BITS - 1 - within(v as usize, 1, 1024).leading_zeros());
        /// The least columns of a tile a 60-bit core pass on the GPU strides over: a power of two from 1
        /// to 256.
        device_columns64, with_device_columns64: u32 = |v| 1 << (usize::BITS - 1 - within(v as usize, 1, 256).leading_zeros());
        /// The most points a GPU thread holds in one trip over a 60-bit transform's outer stages: they
        /// run in trips of as many whole stages as that holds, outermost first. 7 to 135.
        device_trip64, with_device_trip64: usize = |v| within(v, 7, 135);
        /// The most points of a 60-bit array the GPU holds in one buffer: past it, or past what the
        /// device's buffers hold, an array is held as rows, the blocks its first levels leave. `None`:
        /// what the device's buffers hold. At least 16.
        device_chunk64, with_device_chunk64: Option<usize> = |v| at_least(v, 16);
        /// The columns of every row that a GPU pass over rows takes at once, where an array is held as
        /// rows or a product runs out of core. `None`: every column. At least 1.
        device_batch64, with_device_batch64: Option<usize> = |v| at_least(v, 1);
        /// Minimum long-to-short operand ratio (`l / s`) from which a same-tier [`Product`] uses
        /// 1D overlap-add chunking: 2 to 64.
        chunk_ratio, with_chunk_ratio: usize = |v| within(v, 2, 64);
        /// Target maximum inner transform size (points) for a 30-bit chunked [`Product`] (at least
        /// 64); keeps per-chunk working sets cache-resident.
        chunk_max, with_chunk_max: usize = |v| within(v, 64, usize::MAX);
        /// Target maximum inner transform size (points) for a 60-bit chunked [`Product`] (at least
        /// 64); keeps per-chunk working sets cache- and VRAM-resident.
        chunk_max64, with_chunk_max64: usize = |v| within(v, 64, usize::MAX);
        /// Minimum shorter-operand length (limbs) from which same-tier chunking triggers under
        /// [`chunk_max`](Self::chunk_max): at least 1.
        chunk_min_short, with_chunk_min_short: usize = |v| within(v, 1, usize::MAX);
    }
}

/// The one-thread preset, [`Tuning::preset(1)`](Tuning::preset): the pool is never touched.
impl Default for Tuning {
    fn default() -> Tuning {
        Tuning::preset(1)
    }
}

impl Tuning {
    /// Minimum value [`with_trip`](Self::with_trip) keeps (`Some(v)` clamps up to this).
    pub const TRIP_MIN: usize = 16;
    /// Minimum [`Cut::least`] and [`Cut::count`] [`with_cut_light`](Self::with_cut_light) keeps.
    pub const CUT_MIN: usize = 1;
    /// Minimum value [`with_load_top_from`](Self::with_load_top_from) keeps.
    pub const LOAD_TOP_FROM_MIN: usize = 2;
    /// Inclusive `(min, max)` range [`with_line`](Self::with_line) keeps.
    pub const LINE_RANGE: (usize, usize) = (8, 4096);
    /// Inclusive `(min, max)` power-of-two range [`with_device_group`](Self::with_device_group) keeps.
    pub const DEVICE_GROUP_RANGE: (u32, u32) = (1, 256);

    /// This target's measured values for a pool of `threads` threads: the row of the greatest
    /// thread count at or under it (an Apple M1's on AArch64, an Intel Core i7-8750H's on x86-64;
    /// other targets take the M1's).
    ///
    /// `threads <= 1` (including `0`) selects the one-thread serial preset, which never touches the
    /// pool: pass it where the caller's own threads are at work. Use
    /// [`Tuning::preset_for_pool`] to match the active rayon pool's thread count instead of passing
    /// `0`. A wider preset uses the pool from [`pool_from`](Self::pool_from) of work. A build
    /// without the `std` feature has no pool: every preset's calls run where they are made, on one
    /// thread, and give the same words.
    ///
    /// Two things are the caller's and matter more than any field. The pool's width: with slow and
    /// fast cores, a pool of all of them is slower than one of the fast cores until calls are large
    /// (on an M1, under about half a million points). And whether the calling thread is one of the
    /// pool's: from outside, each call over its floor is handed over and waited for.
    ///
    /// ```
    /// use bigbits_ntt::Tuning;
    ///
    /// // `preset(0)` is the one-thread serial preset, not "all CPUs".
    /// assert_eq!(Tuning::preset(0), Tuning::preset(1));
    /// assert_eq!(Tuning::preset(0).pool_from(), None);
    /// // Match the active rayon pool instead:
    /// assert_eq!(Tuning::preset_for_pool(), Tuning::preset(rayon::current_num_threads()));
    /// ```
    pub const fn preset(threads: usize) -> Tuning {
        let rows = preset::PRESETS;
        let (mut best, mut at) = (rows[0].1, 1);
        while at < rows.len() {
            if rows[at].0 <= threads {
                best = rows[at].1;
            }
            at += 1;
        }
        best
    }

    /// This target's [`preset`](Self::preset) for the active rayon pool's thread count
    /// (`Tuning::preset(rayon::current_num_threads())`).
    #[cfg(feature = "std")]
    pub fn preset_for_pool() -> Tuning {
        Self::preset(rayon::current_num_threads())
    }

    /// Minimum [`pool_from`](Self::pool_from) across all multi-thread rows of [`Tuning::preset`] on
    /// this target (`None` on targets whose presets never use the pool, such as WebAssembly).
    pub const fn min_preset_pool_from() -> Option<usize> {
        let rows = preset::PRESETS;
        let (mut least, mut at) = (None, 1);
        while at < rows.len() {
            if let Some(v) = rows[at].1.pool_from {
                least = match least {
                    Some(cur) if cur <= v => Some(cur),
                    _ => Some(v),
                };
            }
            at += 1;
        }
        least
    }

    /// Minimum [`pool_from64`](Self::pool_from64) across all multi-thread rows of [`Tuning::preset`]
    /// on this target (`None` on targets whose presets never use the pool, such as WebAssembly).
    pub const fn min_preset_pool_from64() -> Option<usize> {
        let rows = preset::PRESETS;
        let (mut least, mut at) = (None, 1);
        while at < rows.len() {
            if let Some(v) = rows[at].1.pool_from64 {
                least = match least {
                    Some(cur) if cur <= v => Some(cur),
                    _ => Some(v),
                };
            }
            at += 1;
        }
        least
    }

    #[inline(always)]
    pub(crate) const fn on_pool(&self) -> bool {
        self.pool_budget > 1
    }

    #[inline(always)]
    pub(crate) const fn with_budget(&self, budget: usize) -> Tuning {
        let mut t = *self;
        t.pool_budget = if budget > 1 { budget } else { 1 };
        t
    }

    #[inline(always)]
    pub(crate) const fn split_budget(&self, w_left: usize, w_right: usize) -> (Tuning, Tuning) {
        let (left, right) = split_budget_raw(self.pool_budget, w_left, w_right);
        (self.with_budget(left), self.with_budget(right))
    }

    #[cfg(test)]
    pub(crate) const fn pooled(&self) -> Tuning {
        self.with_budget(usize::MAX)
    }

    pub(crate) const fn unpooled(&self) -> Tuning {
        self.with_budget(1)
    }

    #[inline(always)]
    pub(crate) const fn splits(&self, n: usize) -> bool {
        self.pool_budget > 1 && reaches(self.split_from, n)
    }

    // Every field at its least, the pool unused: presets build on it.
    pub(crate) const FLOOR: Tuning = Tuning {
        pool_from: None,
        pool_from64: None,
        split_from: None,
        wide: None,
        chunk_from: None,
        trip: None,
        trip_layers: 4,
        trip9: None,
        turn64: None,
        cut_light: Cut { least: 1, count: 1 },
        cut_stage: Cut { least: 1, count: 1 },
        cut_core: Cut { least: 1, count: 1 },
        cut_crt: Cut { least: 1, count: 1 },
        cut_last: Cut { least: 1, count: 1 },
        leaf_log: 6,
        load_top_from: Some(2),
        prefetch_from: None,
        prefetch_ahead: 0,
        crt_block: 64,
        twist_run: 16,
        tile_ahead: 0,
        tile_ask_from: None,
        line: 8,
        leaf64: 4,
        leaf_roots64: None,
        tile64: 1,
        top8_min: Some(8),
        device_from: None,
        device_layers: 1,
        device_group: 1,
        device_columns: 1,
        device_int64: 0,
        device_wide: None,
        device_layers64: 2,
        device_group64: 1,
        device_columns64: 1,
        device_native64: 0,
        device_trip64: 7,
        device_chunk64: None,
        device_batch64: Some(1),
        device_memory64: None,
        chunk_ratio: 2,
        chunk_max: 64,
        chunk_max64: 64,
        chunk_min_short: 1,
        pool_budget: 1,
    };
}

// Prove the exported public knob range constants match `tuning!`'s actual clamps.
const _: () = {
    let one = Tuning::preset(1);
    assert!(matches!(one.with_trip(Some(0)).trip(), Some(v) if v == Tuning::TRIP_MIN));
    assert!(matches!(one.with_trip(Some(Tuning::TRIP_MIN)).trip(), Some(v) if v == Tuning::TRIP_MIN));
    let c = one.with_cut_light(Cut { least: 0, count: 0 }).cut_light();
    assert!(c.least == Tuning::CUT_MIN && c.count == Tuning::CUT_MIN);
    assert!(matches!(one.with_load_top_from(Some(0)).load_top_from(), Some(v) if v == Tuning::LOAD_TOP_FROM_MIN));
    assert!(one.with_line(0).line() == Tuning::LINE_RANGE.0);
    assert!(one.with_line(usize::MAX).line() == Tuning::LINE_RANGE.1);
    assert!(one.with_device_group(0).device_group() == Tuning::DEVICE_GROUP_RANGE.0);
    assert!(one.with_device_group(u32::MAX).device_group() == Tuning::DEVICE_GROUP_RANGE.1);
};

#[cfg(all(feature = "std", target_os = "linux"))]
fn linux_parallelism() -> Option<usize> {
    // Query the calling thread's CPU affinity mask on the stack so planning/sizing queries
    // never allocate on the heap (Rust's `std::thread::available_parallelism` on Linux reads
    // `/proc` and `/sys/fs/cgroup` through heap-allocated buffers).
    extern "C" {
        fn sched_getaffinity(pid: core::ffi::c_int, cpusetsize: usize, mask: *mut usize) -> core::ffi::c_int;
    }
    let mut mask = [0usize; 128];
    // SAFETY: `mask` is a valid, aligned, writable buffer of `size_of_val(&mask)` bytes.
    let rc = unsafe { sched_getaffinity(0, core::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    if rc == 0 {
        let count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
        if count > 0 {
            return Some(count);
        }
    }
    None
}

// Hardware parallelism for sizing parallel chunk lanes during planning without touching rayon's
// global thread pool or allocating on the heap (`1` without `std` or on single-threaded targets
// such as WebAssembly).
#[inline]
pub(crate) fn plan_threads() -> usize {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static CACHED: AtomicUsize = AtomicUsize::new(0);
        let cached = CACHED.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        #[cfg(target_os = "linux")]
        let detected = linux_parallelism().unwrap_or(1);
        #[cfg(not(target_os = "linux"))]
        let detected = std::thread::available_parallelism().map(core::num::NonZeroUsize::get).unwrap_or(1);
        let n = detected.max(1);
        CACHED.store(n, Ordering::Relaxed);
        n
    }
    #[cfg(not(feature = "std"))]
    {
        1
    }
}

// Active rayon pool width (1 without `std`). Only call after `placed()` has entered a pool.
#[inline]
pub(crate) fn pool_threads() -> usize {
    #[cfg(feature = "std")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "std"))]
    {
        1
    }
}

// Split a worker budget across two sibling tasks with relative weights `(w_left, w_right)`.
// `1` stays serial (`(1, 1)`), `usize::MAX` (full pool authorized) stays unbounded on both sides
// so full-pool work-stealing cuts down to `Cut::least` / `split_from`, and sub-pool caps `2..pool`
// partition strictly into `left + right == budget` so joins never wake idle extra threads.
#[inline(always)]
pub(crate) const fn split_budget_raw(budget: usize, w_left: usize, w_right: usize) -> (usize, usize) {
    if budget <= 1 {
        return (1, 1);
    }
    if budget == usize::MAX {
        return (usize::MAX, usize::MAX);
    }
    let total = w_left + w_right;
    let left = if total == 0 {
        budget / 2
    } else {
        let num = (budget as u128) * (w_left as u128) + (total as u128) / 2;
        let p = (num / (total as u128)) as usize;
        if p < 1 {
            1
        } else if p >= budget {
            budget - 1
        } else {
            p
        }
    };
    (left, budget - left)
}

// Over-decomposition factor on heterogeneous (P+E / big.LITTLE) pools (matching
// `bigbits-fft/src/par.rs`): capping a call to 4–7 indivisible tasks lets a slow E-core grab a
// large chunk and stall the fast P-cores, whereas multiplying the task budget by `STEAL_OVER = 4`
// keeps chunks stealable while still capping wide heterogeneous pools (16–24+ threads).
#[cfg(feature = "std")]
const STEAL_OVER: usize = 4;

// Number of fast (P-core) hardware threads on heterogeneous CPUs, or `usize::MAX` on homogeneous
// machines. Cached once in an atomic with zero heap allocations:
// - macOS (`aarch64` & `x86_64`): `sysctlbyname` (`hw.nperflevels`, `hw.perflevel0.logicalcpu`).
// - x86-64 (non-macOS): CPUID leaf `0x07` EDX bit 15 (`HYBRID`); on Linux counts P-core threads
//   from `/sys/devices/cpu_core/cpus`, else defaults conservatively to `4`.
// - Linux non-x86-64 (e.g. ARM big.LITTLE): scans `/sys/devices/system/cpu/cpu{i}/cpu_capacity`.
// - Other / `wasm32`: `usize::MAX` (homogeneous).
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn fast_cores() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static CACHED: AtomicUsize = AtomicUsize::new(0);
        let v = CACHED.load(Ordering::Relaxed);
        if v != 0 {
            return v;
        }
        let detected = detect_fast_cores();
        CACHED.store(detected, Ordering::Relaxed);
        detected
    }
    #[cfg(target_arch = "wasm32")]
    {
        usize::MAX
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[cold]
#[inline(never)]
fn detect_fast_cores() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(levels) = macos_sysctl_u32(c"hw.nperflevels") {
            if levels >= 2 {
                let fast = macos_sysctl_u32(c"hw.perflevel0.logicalcpu")
                    .or_else(|| macos_sysctl_u32(c"hw.perflevel0.physicalcpu"))
                    .unwrap_or(4) as usize;
                return fast.clamp(1, usize::MAX - 1);
            }
            return usize::MAX;
        }
        if cfg!(target_arch = "aarch64") { 4 } else { usize::MAX }
    }
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
        if x86_64_is_hybrid() {
            #[cfg(target_os = "linux")]
            if let Some(n) = linux_x86_pcore_threads() {
                return n.clamp(1, usize::MAX - 1);
            }
            return 4;
        }
        usize::MAX
    }
    #[cfg(all(not(target_os = "macos"), not(target_arch = "x86_64"), target_os = "linux"))]
    {
        linux_arm_fast_cores()
    }
    #[cfg(all(not(target_os = "macos"), not(target_arch = "x86_64"), not(target_os = "linux")))]
    {
        usize::MAX
    }
}

#[cfg(all(feature = "std", target_os = "macos"))]
fn macos_sysctl_u32(name: &core::ffi::CStr) -> Option<u32> {
    extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> core::ffi::c_int;
    }
    let mut val: u32 = 0;
    let mut len = core::mem::size_of::<u32>();
    // SAFETY: `name` is NUL-terminated; `oldp` points to `len` writable bytes; `newp` is null.
    let rc = unsafe { sysctlbyname(name.as_ptr(), (&mut val as *mut u32).cast(), &mut len, core::ptr::null(), 0) };
    if rc == 0 && len == core::mem::size_of::<u32>() {
        Some(val)
    } else {
        None
    }
}

#[cfg(all(feature = "std", not(target_os = "macos"), target_arch = "x86_64"))]
#[allow(unused_unsafe)]
fn x86_64_is_hybrid() -> bool {
    if cfg!(target_env = "sgx") {
        return false;
    }
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: every x86-64 CPU supports CPUID; subleaf (7, 0) exists whenever leaf 0 EAX >= 7.
    let most = unsafe { __cpuid(0).eax };
    if most < 7 {
        return false;
    }
    let edx = unsafe { __cpuid_count(7, 0).edx };
    edx & (1 << 15) != 0
}

#[cfg(all(feature = "std", target_os = "linux", not(target_arch = "wasm32")))]
fn read_sysfs_stack(path_nul: &[u8], buf: &mut [u8]) -> Option<usize> {
    extern "C" {
        fn open(path: *const core::ffi::c_char, oflag: core::ffi::c_int, ...) -> core::ffi::c_int;
        fn read(fd: core::ffi::c_int, buf: *mut core::ffi::c_void, count: usize) -> isize;
        fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
    }
    debug_assert!(path_nul.last() == Some(&0));
    // SAFETY: `path_nul` is NUL-terminated; `O_RDONLY == 0` on Linux; `buf` is valid for `buf.len()`.
    let fd = unsafe { open(path_nul.as_ptr().cast(), 0) };
    if fd < 0 {
        return None;
    }
    let n = unsafe { read(fd, buf.as_mut_ptr().cast(), buf.len()) };
    unsafe { close(fd) };
    if n > 0 { Some(n as usize) } else { None }
}

#[cfg(any(
    all(test, feature = "std"),
    all(feature = "std", target_os = "linux", not(target_arch = "x86_64"), not(target_arch = "wasm32"))
))]
pub(crate) fn parse_decimal_u32(bytes: &[u8]) -> Option<u32> {
    let mut val: u32 = 0;
    let mut any = false;
    for &b in bytes {
        if b.is_ascii_digit() {
            val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
            any = true;
        } else if any || !b.is_ascii_whitespace() {
            break;
        }
    }
    any.then_some(val)
}

#[cfg(any(all(test, feature = "std"), all(feature = "std", target_os = "linux", target_arch = "x86_64")))]
pub(crate) fn parse_cpu_list_count(bytes: &[u8]) -> usize {
    let mut total = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
            i += 1;
        }
        if i >= bytes.len() || !bytes[i].is_ascii_digit() {
            break;
        }
        let mut a = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            a = a.saturating_mul(10).saturating_add((bytes[i] - b'0') as usize);
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'-' {
            i += 1;
            let mut b = 0usize;
            let mut has_b = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                b = b.saturating_mul(10).saturating_add((bytes[i] - b'0') as usize);
                i += 1;
                has_b = true;
            }
            if has_b && b >= a {
                total = total.saturating_add(b - a + 1);
            }
        } else {
            total = total.saturating_add(1);
        }
    }
    total
}

#[cfg(all(feature = "std", target_os = "linux", target_arch = "x86_64"))]
fn linux_x86_pcore_threads() -> Option<usize> {
    let mut buf = [0u8; 128];
    let n = read_sysfs_stack(b"/sys/devices/cpu_core/cpus\0", &mut buf)?;
    let count = parse_cpu_list_count(&buf[..n]);
    (count > 0).then_some(count)
}

#[cfg(all(feature = "std", target_os = "linux", not(target_arch = "x86_64"), not(target_arch = "wasm32")))]
fn linux_arm_fast_cores() -> usize {
    const MAX_SCAN: usize = 64;
    let mut caps = [0u32; MAX_SCAN];
    let mut seen = 0usize;
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    let mut missing_run = 0usize;
    let mut path = [0u8; 64];
    let prefix = b"/sys/devices/system/cpu/cpu";
    let suffix = b"/cpu_capacity\0";
    path[..prefix.len()].copy_from_slice(prefix);
    let mut val_buf = [0u8; 32];
    for cpu in 0..MAX_SCAN {
        let mut pos = prefix.len();
        if cpu >= 10 {
            path[pos] = b'0' + (cpu / 10) as u8;
            pos += 1;
        }
        path[pos] = b'0' + (cpu % 10) as u8;
        pos += 1;
        path[pos..pos + suffix.len()].copy_from_slice(suffix);
        let len = pos + suffix.len();
        if let Some(n) = read_sysfs_stack(&path[..len], &mut val_buf) {
            if let Some(cap) = parse_decimal_u32(&val_buf[..n]) {
                if cap > 0 {
                    caps[seen] = cap;
                    seen += 1;
                    min_cap = min_cap.min(cap);
                    max_cap = max_cap.max(cap);
                    missing_run = 0;
                    continue;
                }
            }
        }
        missing_run += 1;
        if cpu >= 8 && missing_run >= 4 {
            break;
        }
    }
    if seen >= 2 && (min_cap as u64) * 5 < (max_cap as u64) * 4 {
        let fast = caps[..seen].iter().filter(|&&c| (c as u64) * 4 >= (max_cap as u64) * 3).count();
        fast.clamp(1, usize::MAX - 1)
    } else {
        usize::MAX
    }
}

// Graduated worker budget for `work` against `floor` on a pool of `pool_max` threads given the
// host's `fast_cores` (`usize::MAX` for homogeneous CPUs): `1` when below floor or on a 1-thread
// pool, `usize::MAX` once `floor == 0` or the graduated count saturates the pool (authorizing
// full-pool work-stealing), and `2..` in between.
// Because `pool_from`/`pool_from64` are already ~100–250 us of work (~4 workers' worth), `1x floor`
// opens at 4 workers and scales linearly (`(work * 4) / floor`), saturating 2–4 core pools right at
// the floor while graduating wide (8–64+ thread) pools smoothly without thread stampedes.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) const fn pool_budget_for_topology(floor: Option<usize>, work: usize, pool_max: usize, fast_cores: usize) -> usize {
    let Some(floor) = floor else {
        return 1;
    };
    if pool_max <= 1 || work < floor {
        return 1;
    }
    if floor == 0 {
        return usize::MAX;
    }
    let scaled = (work as u128).saturating_mul(4) / (floor as u128);
    let w = if scaled > pool_max as u128 {
        pool_max
    } else if scaled < 2 {
        2
    } else {
        scaled as usize
    };
    if w >= pool_max {
        return usize::MAX;
    }
    if pool_max > fast_cores {
        let tasks = w.saturating_mul(STEAL_OVER);
        if tasks >= pool_max.saturating_mul(2) {
            usize::MAX
        } else {
            tasks
        }
    } else {
        w
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn pool_budget_for(floor: Option<usize>, work: usize, pool_max: usize) -> usize {
    pool_budget_for_topology(floor, work, pool_max, fast_cores())
}

// Under `floor` the call runs where it is, unsplit; over it, placed on the pool (taken there once
// from outside it) with a graduated worker budget derived from `work / floor`.
#[inline(always)]
pub(crate) fn placed<R: Send>(floor: Option<usize>, work: usize, tuning: &Tuning, call: impl FnOnce(&Tuning) -> R + Send) -> R {
    if !reaches(floor, work) {
        return call(tuning);
    }
    placed_past(floor, work, tuning, call)
}

#[inline(never)]
fn placed_past<R: Send>(floor: Option<usize>, work: usize, tuning: &Tuning, call: impl FnOnce(&Tuning) -> R + Send) -> R {
    #[cfg(feature = "std")]
    {
        let pool = rayon::current_num_threads();
        if pool > 1 {
            let computed = pool_budget_for(floor, work, pool);
            let budget = if tuning.pool_budget > computed { tuning.pool_budget } else { computed };
            let pooled = tuning.with_budget(budget);
            if rayon::current_thread_index().is_some() {
                return call(&pooled);
            }
            return rayon::scope(|_| call(&pooled));
        }
    }
    #[cfg(not(feature = "std"))]
    let _ = (floor, work);
    call(tuning)
}

// In turn on a pool of one thread.
#[cfg(feature = "std")]
fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    if rayon::current_num_threads() == 1 {
        return (a(), b());
    }
    rayon::join(a, b)
}

// Without `std` there is no pool: in turn.
#[cfg(not(feature = "std"))]
fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    (a(), b())
}

fn join_if(par: bool, a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
    if par {
        join(a, b);
    } else {
        a();
        b();
    }
}

// Run three equal-weight tasks (e.g. the three 60-bit primes), distributing `t.pool_budget`
// proportionally so sub-pool budgets of 2 or 3 never spawn nested inner splits.
fn join3(
    t: &Tuning,
    f1: impl FnOnce(&Tuning) + Send,
    f2: impl FnOnce(&Tuning) + Send,
    f3: impl FnOnce(&Tuning) + Send,
) {
    if t.pool_budget <= 1 {
        f1(t);
        f2(t);
        f3(t);
        return;
    }
    let (t1, t23) = t.split_budget(1, 2);
    if t23.pool_budget <= 1 {
        join(|| f1(&t1), || {
            f2(&t23);
            f3(&t23);
        });
    } else {
        let (t2, t3) = t23.split_budget(1, 1);
        join(|| f1(&t1), || join(|| f2(&t2), || f3(&t3)));
    }
}
