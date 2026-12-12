//! Transform sizes: the cheapest size a prime has for a length, and the primes a product runs on.

use super::field::{
    odd_part_fits, size_parts, size_parts64, NTTPrime32, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL,
    NTT_POOL_CNT, NTT_POOL_EXP, NTT_PRIMES64, NTT_RADIX_CNT,
};

/// The most primes a product runs on: six pass 2^174, enough for any coefficient the pool's sizes
/// make.
pub const NTT_MAX_PRIMES: usize = 6;

/// The fewest: five pass 2^145, a coefficient of up to 2^17 terms.
pub(crate) const NTT_MIN_PRIMES: usize = 5;

/// The longest product the pool's guarantee covers (five or six primes, each within a quarter of
/// the least cost): 2^23 coefficients. Past it `ntt_sizes32` answers while enough primes have a
/// size.
pub const NTT_MAX_LEN: usize = 1 << 23;

/// The most twos a size has: the cost table's reach, and no pool prime has more.
pub(crate) const NTT_MAX_TWOS32: usize = 24;

use super::preset::NTT_COSTS;
pub(crate) use super::preset::{POINTS32, TURN_POINTS32};
#[cfg(all(test, feature = "std"))]
pub(crate) use super::preset::{POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};

const fn cost_at(part: usize, twos: usize) -> u64 {
    ((NTT_ODD_PARTS[part] << twos) as u64) * NTT_COSTS[part][twos] as u64
}

// What `candidates` relies on: no size costs less than both the one half it and a quarter of it, and
// every pool size is in the table.
const _: () = {
    let mut part = 0;
    while part < NTT_ODD_PARTS.len() {
        let mut twos = 2;
        while twos <= NTT_MAX_TWOS32 {
            let cost = cost_at(part, twos);
            assert!(cost >= cost_at(part, twos - 1) || cost >= cost_at(part, twos - 2));
            twos += 1;
        }
        part += 1;
    }
    let mut idx = 0;
    while idx < NTT_POOL_CNT {
        assert!(NTT_POOL_EXP[idx][0] <= NTT_MAX_TWOS32);
        idx += 1;
    }
};

/// What a convolution of `size` points costs; only ratios of it mean anything.
#[doc(hidden)]
pub fn ntt_cost(size: usize) -> u64 {
    let parts = size_parts(size).filter(|&(_, twos)| twos <= NTT_MAX_TWOS32);
    debug_assert!(parts.is_some(), "{size} is no transform's size");
    let (part, twos) = parts.unwrap_or((0, 0));
    cost_at(part, twos)
}

// (cost, points, odd part, twos).
type Candidate = (u64, usize, usize, usize);

// The choice of sizes is `const`: the proof of the plans' linear bounds, below, runs it when the crate
// is built.
const fn least_twos(n: usize, odd: usize) -> u32 {
    let need = n.div_ceil(odd);
    let need = if need == 0 { 1 } else { need };
    usize::BITS - (need - 1).leading_zeros()
}

// For each odd part, the least size reaching n and the one above.
const fn candidates(n: usize) -> [Candidate; 2 * NTT_ODD_PARTS.len()] {
    let mut out = [(u64::MAX, 0, 0, usize::MAX); 2 * NTT_ODD_PARTS.len()];
    let mut part = 0;
    while part < NTT_ODD_PARTS.len() {
        let (odd, least) = (NTT_ODD_PARTS[part], least_twos(n, NTT_ODD_PARTS[part]) as usize);
        let mut slot = 0;
        while slot < 2 {
            let twos = least + slot;
            if twos <= NTT_MAX_TWOS32 {
                out[2 * part + slot] = (cost_at(part, twos), odd << twos, odd, twos);
            }
            slot += 1;
        }
        part += 1;
    }
    out
}

// The cheapest a prime with these powers in P - 1 has; the smaller between equals (a size is one odd
// part and one count of twos, so no two candidates are the same).
const fn size_among(candidates: &[Candidate; 2 * NTT_ODD_PARTS.len()], exp: [usize; NTT_RADIX_CNT]) -> Option<(u64, usize)> {
    let mut best: Option<(u64, usize)> = None;
    let mut at = 0;
    while at < candidates.len() {
        let (cost, size, odd, twos) = candidates[at];
        if twos <= exp[0] && odd_part_fits(odd, exp) {
            best = match best {
                Some((least, held)) if least < cost || (least == cost && held < size) => best,
                _ => Some((cost, size)),
            };
        }
        at += 1;
    }
    best
}

// Each pool prime's cheapest size for n points as (cost, size, prime), cheapest first and the larger
// prime first among equals, and how many have one.
const fn found32(n: usize) -> ([(u64, usize, usize); NTT_POOL_CNT], usize) {
    let candidates = candidates(n);
    let mut found = [(0u64, 0usize, 0usize); NTT_POOL_CNT];
    let (mut cnt, mut idx) = (0, 0);
    while idx < NTT_POOL_CNT {
        if let Some((cost, size)) = size_among(&candidates, NTT_POOL_EXP[idx]) {
            // Into its place among those before it: at most eight.
            let mut at = cnt;
            while at > 0 && (cost < found[at - 1].0 || (cost == found[at - 1].0 && NTT_POOL[idx] > NTT_POOL[found[at - 1].2])) {
                found[at] = found[at - 1];
                at -= 1;
            }
            found[at] = (cost, size, idx);
            cnt += 1;
        }
        idx += 1;
    }
    (found, cnt)
}

// Non-cheapest six-prime subsets are considered only while their points stay within this slope
// (without consulting `POINTS32.1`, keeping the compile-time bound proof non-circular).
const fn six_prime_cap(n: usize) -> usize {
    n.saturating_mul(POINTS32.0)
}

// The most points a plan for n coefficients has, whatever its bound: `sizes32_holding` takes any five
// primes, the six cheapest, or another six within `six_prime_cap(n)`. `None` where fewer than five
// primes have a size.
const fn most_points32(n: usize) -> Option<usize> {
    let (found, cnt) = found32(n);
    if cnt < NTT_MIN_PRIMES {
        return None;
    }
    let mut taken = [false; NTT_POOL_CNT];
    let (mut five, mut round) = (0, 0);
    while round < NTT_MIN_PRIMES {
        let (mut most, mut at) = (cnt, 0);
        while at < cnt {
            if !taken[at] && (most == cnt || found[at].1 > found[most].1) {
                most = at;
            }
            at += 1;
        }
        taken[most] = true;
        five += found[most].1;
        round += 1;
    }
    let mut six = 0;
    if cnt >= NTT_MAX_PRIMES {
        let cap = six_prime_cap(n);
        let cheapest_six = (1u32 << NTT_MAX_PRIMES) - 1;
        let mut mask = 0u32;
        while mask < (1u32 << cnt) {
            if mask.count_ones() as usize == NTT_MAX_PRIMES {
                let (mut pts, mut at) = (0, 0);
                while at < cnt {
                    if (mask >> at) & 1 == 1 {
                        pts += found[at].1;
                    }
                    at += 1;
                }
                if (mask == cheapest_six || pts <= cap) && pts > six {
                    six = pts;
                }
            }
            mask += 1;
        }
    }
    Some(if six > five { six } else { five })
}

// The least 30-bit smooth size at or above `lo` (or `lo` past the largest smooth size): `found32(n)`
// is constant on `[lo, next_smooth32(lo)]` whenever `lo` is `1` past a smooth size.
const fn next_smooth32(lo: usize) -> usize {
    let (mut best, mut part) = (usize::MAX, 0);
    while part < NTT_ODD_PARTS.len() {
        let odd = NTT_ODD_PARTS[part];
        let twos = least_twos(lo, odd) as usize;
        if twos <= NTT_MAX_TWOS32 {
            let sz = odd << twos;
            if sz < best {
                best = sz;
            }
        }
        part += 1;
    }
    if best == usize::MAX { lo } else { best }
}

// The greatest excess of serial 30-bit scratch words `(sum + max).div_ceil(2)` over `slope * n`
// across all `n` in `[lo, hi]` where `found32(n)` is constant. Checks every non-cheapest six-prime
// mask at its exact mid-interval entry point `n_min = max(lo, ceil(pts / POINTS32.0))` whenever
// `n_min <= hi`, without consulting `TURN_POINTS32`, keeping the compile-time proof non-circular
// and complete for all `n >= 0`.
const fn most_turn_over32(lo: usize, hi: usize, slope: usize) -> u64 {
    let (found, cnt) = found32(lo);
    if cnt < NTT_MIN_PRIMES {
        return 0;
    }
    let mut taken = [false; NTT_POOL_CNT];
    let (mut five_sum, mut five_max, mut round) = (0, 0, 0);
    while round < NTT_MIN_PRIMES {
        let (mut most, mut at) = (cnt, 0);
        while at < cnt {
            if !taken[at] && (most == cnt || found[at].1 > found[most].1) {
                most = at;
            }
            at += 1;
        }
        taken[most] = true;
        let sz = found[most].1;
        if sz > five_max {
            five_max = sz;
        }
        five_sum += sz;
        round += 1;
    }
    let five = (five_sum + five_max).div_ceil(2);
    let mut most = (five as u64).saturating_sub(slope as u64 * lo as u64);
    if cnt >= NTT_MAX_PRIMES {
        let cheapest_six = (1u32 << NTT_MAX_PRIMES) - 1;
        let mut mask = 0u32;
        while mask < (1u32 << cnt) {
            if mask.count_ones() as usize == NTT_MAX_PRIMES {
                let (mut pts, mut max_sz, mut at) = (0, 0, 0);
                while at < cnt {
                    if (mask >> at) & 1 == 1 {
                        let sz = found[at].1;
                        pts += sz;
                        if sz > max_sz {
                            max_sz = sz;
                        }
                    }
                    at += 1;
                }
                let n_min = if mask == cheapest_six {
                    lo
                } else {
                    let n_req = pts.div_ceil(POINTS32.0);
                    if n_req > lo { n_req } else { lo }
                };
                if n_min <= hi {
                    let words = (pts + max_sz).div_ceil(2);
                    let over = (words as u64).saturating_sub(slope as u64 * n_min as u64);
                    if over > most {
                        most = over;
                    }
                }
            }
            mask += 1;
        }
    }
    most
}

// The excess of a plan's points over `slope` times its coefficients, at its most over every length: the
// least `extra` the slope takes. A prime's size only changes where n passes a size, and a line is least
// at the first n past one, so those n (and none, which plans as one point) are all there is to try.
pub(crate) const fn least_extra32(slope: usize) -> usize {
    let (mut most, mut part, mut twos) = (0u64, 0, 0);
    while part <= NTT_ODD_PARTS.len() {
        // No coefficients and one, then the first n past each size.
        let n = if part == NTT_ODD_PARTS.len() { twos } else { (NTT_ODD_PARTS[part] << twos) + 1 };
        if let Some(points) = most_points32(n) {
            let over = (points as u64).saturating_sub(slope as u64 * n as u64);
            most = if over > most { over } else { most };
        }
        twos += 1;
        if twos > if part == NTT_ODD_PARTS.len() { 1 } else { NTT_MAX_TWOS32 } {
            (part, twos) = (part + 1, 0);
        }
    }
    most as usize
}

// The exact maximum excess of a serial 30-bit plan's scratch words over `slope` times its
// coefficients across every `n >= 0`.
pub(crate) const fn least_turn_extra32(slope: usize) -> usize {
    let (mut most, mut part, mut twos) = (0u64, 0, 0);
    while part <= NTT_ODD_PARTS.len() {
        let (lo, hi) = if part == NTT_ODD_PARTS.len() {
            (twos, twos)
        } else {
            let lo = (NTT_ODD_PARTS[part] << twos) + 1;
            (lo, next_smooth32(lo))
        };
        let over = most_turn_over32(lo, hi, slope);
        most = if over > most { over } else { most };
        twos += 1;
        if twos > if part == NTT_ODD_PARTS.len() { 1 } else { NTT_MAX_TWOS32 } {
            (part, twos) = (part + 1, 0);
        }
    }
    most as usize
}

// **The 30-bit tier's linear bounds**, proved for this target's cost table when the crate is built: a
// plan for n coefficients has at most `POINTS32.0 * n + POINTS32.1` points, whatever its bound (its
// tables and parallel scratch are that many words and a spectrum half), and at most
// `TURN_POINTS32.0 * n + TURN_POINTS32.1` words of serial scratch. A cyclic plan has every prime at
// n, so serial scratch is at most `(6 n + n).div_ceil(2) <= 4 n`.
const _: () = {
    assert!(NTT_MAX_PRIMES <= POINTS32.0);
    assert!(least_extra32(POINTS32.0) <= POINTS32.1, "a plan of the pool's has more points than this target's `POINTS32` allows");
    assert!((NTT_MAX_PRIMES + 1).div_ceil(2) <= TURN_POINTS32.0);
    assert!(
        least_turn_extra32(TURN_POINTS32.0) <= TURN_POINTS32.1,
        "a serial 30-bit plan takes more scratch words than this target's `TURN_POINTS32` allows"
    );
};

/// A product too large for the tier asked: too few primes have a transform of `coefficients`
/// points, or their product cannot hold a coefficient of `terms` terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttTooLarge {
    pub coefficients: usize,
    pub terms: usize,
}

impl core::fmt::Display for NttTooLarge {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let NttTooLarge { coefficients, terms } = self;
        write!(f, "a product of {coefficients} coefficients of {terms} terms is too large for these primes")
    }
}

impl core::error::Error for NttTooLarge {}

/// What every coefficient of a result is known to lie under, which decides how many primes a
/// transform needs: their product must tell every value it allows apart.
///
/// ```
/// use bigbits_ntt::{Bound, NttError, SpectrumPlan, Tuning};
///
/// // Both tiers hold a coefficient to 2^177 either side of zero, and no further.
/// let t = Tuning::default();
/// assert!(SpectrumPlan::cpu64(1 << 10, Bound::Signed(177), &t).is_ok());
/// assert!(matches!(SpectrumPlan::cpu32(1 << 10, Bound::Signed(178), &t), Err(NttError::TooLarge { .. })));
/// // A sum of 2^40 products of two limbs is under 2^168.
/// assert!(SpectrumPlan::cpu32(1 << 10, Bound::Terms(1 << 40), &t).is_ok());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// A sum of at most this many products of two limbs: under `terms` 2^128.
    Terms(u64),
    /// Under 2^bits.
    Bits(u32),
    /// Under 2^bits either side of zero. Such a coefficient comes out as 192-bit two's complement.
    Signed(u32),
}

impl Bound {
    // The least modulus that tells apart every value allowed, or `None` from 2^192.
    pub(crate) const fn need(self) -> Option<[u64; 3]> {
        match self {
            Bound::Terms(terms) => Some([0, 0, terms]),
            Bound::Bits(bits) => pow2_192(bits),
            Bound::Signed(bits) if bits < u32::MAX => pow2_192(bits + 1),
            Bound::Signed(_) => None,
        }
    }

    pub(crate) const fn held_by(self, modulus: [u64; 3]) -> bool {
        match self.need() {
            Some(need) => !less192(modulus, need),
            None => false,
        }
    }
}

pub(crate) const fn pow2_192(bits: u32) -> Option<[u64; 3]> {
    if bits >= 192 {
        return None;
    }
    let mut x = [0u64; 3];
    x[(bits / 64) as usize] = 1 << (bits % 64);
    Some(x)
}

const fn less192(a: [u64; 3], b: [u64; 3]) -> bool {
    let mut i = 3;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// Why a plan cannot be made or a call cannot run. Every other mistake (a buffer of the wrong
/// length, spectra of different plans) is the caller's and panics.
///
/// ```
/// use bigbits_ntt::{Convolution, NttError, Shape, Tuning};
///
/// // Only two of the pool's primes have a transform of 27 2^10 points, too few for a cyclic
/// // convolution on that tier; the 60-bit primes all have it.
/// let (shape, t) = (Shape::Cyclic { n: 27 << 10 }, Tuning::default());
/// match Convolution::cpu32(shape, &t) {
///     Err(NttError::NotASize { n }) => assert_eq!(n, 27 << 10),
///     other => panic!("{other:?}"),
/// }
/// assert!(Convolution::cpu64(shape, &t).is_ok());
/// // The least length the pool's primes take from there.
/// let n = Convolution::cyclic_len32(27 << 10)?;
/// assert!(n > 27 << 10 && Convolution::cpu32(Shape::Cyclic { n }, &t).is_ok());
/// # Ok::<(), NttError>(())
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum NttError {
    /// Past what the tier reaches: no size of its primes has `coefficients` points, or their
    /// product cannot tell apart every value `bound` allows.
    TooLarge { coefficients: usize, bound: Bound },
    /// A cyclic convolution of `n` points: not a size enough of the tier's primes share to hold its
    /// coefficients (`Convolution::cyclic_len32` and `cyclic_len64` give the least that is).
    NotASize { n: usize },
    /// A GPU was asked for and there is none: the crate was built without the `wgpu` feature, or
    /// the machine has no adapter.
    NoDevice,
    /// The GPU failed the work or could not hold it.
    #[cfg(feature = "std")]
    Device(std::string::String),
    /// A file could not be read, made or written, or its length is not what the plan takes.
    #[cfg(feature = "std")]
    Io(std::io::Error),
}

impl core::fmt::Display for NttError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            NttError::TooLarge { coefficients, bound } => write!(
                f,
                "{coefficients} coefficients under {bound:?} are past what the primes asked for hold: the 32-bit primes reach \
                 about 9 2^21 coefficients of a balanced product, the 64-bit 135 2^41, both a coefficient under 2^177 either \
                 side of zero"
            ),
            NttError::NotASize { n } => write!(
                f,
                "{n} points is not a size enough of the tier's primes share (`Convolution::cyclic_len32` or `cyclic_len64` gives the least that is)"
            ),
            NttError::NoDevice => write!(f, "no GPU: the crate is built without the `wgpu` feature, or the machine has no adapter"),
            #[cfg(feature = "std")]
            NttError::Device(reason) => write!(f, "the GPU failed the work: {reason}"),
            #[cfg(feature = "std")]
            NttError::Io(err) => write!(f, "a file: {err}"),
        }
    }
}

impl core::error::Error for NttError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            #[cfg(feature = "std")]
            NttError::Io(err) => Some(err),
            _ => None,
        }
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for NttError {
    fn from(err: std::io::Error) -> Self {
        NttError::Io(err)
    }
}

impl From<NttTooLarge> for NttError {
    fn from(err: NttTooLarge) -> Self {
        NttError::TooLarge { coefficients: err.coefficients, bound: Bound::Terms(err.terms as u64) }
    }
}

/// The cheapest of P's sizes with at least n points.
pub fn find_ntt_size<P: NTTPrime32>(n: usize) -> Result<usize, NttTooLarge> {
    let size = size_among(&candidates(n), P::EXP).map(|(_, size)| size);
    size.ok_or(NttTooLarge { coefficients: n, terms: 0 })
}

/// The primes a product runs on, by place in the pool, and each one's transform size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttSizes {
    pub(crate) cnt: usize,
    pub(crate) primes: [usize; NTT_MAX_PRIMES],
    pub(crate) sizes: [usize; NTT_MAX_PRIMES],
}

impl NttSizes {
    pub fn primes(&self) -> &[usize] {
        &self.primes[..self.cnt]
    }

    pub fn sizes(&self) -> &[usize] {
        &self.sizes[..self.cnt]
    }

    pub(crate) fn points(&self) -> usize {
        self.sizes().iter().sum()
    }

    pub(crate) fn modulus(&self) -> [u64; 3] {
        product_of(self.primes())
    }

    fn at(primes: &[usize], n: usize) -> NttSizes {
        let mut sizes = NttSizes { cnt: primes.len(), primes: [0; NTT_MAX_PRIMES], sizes: [0; NTT_MAX_PRIMES] };
        sizes.primes[..primes.len()].copy_from_slice(primes);
        sizes.sizes[..primes.len()].fill(n);
        sizes
    }
}

fn product_of(primes: &[usize]) -> [u64; 3] {
    let mut prod = [1u64, 0, 0];
    for &idx in primes {
        let mut carry = 0u128;
        for limb in prod.iter_mut() {
            let t = *limb as u128 * NTT_POOL[idx] as u128 + carry;
            *limb = t as u64;
            carry = t >> 64;
        }
    }
    prod
}

fn pool_largest_first() -> [usize; NTT_POOL_CNT] {
    let mut order: [usize; NTT_POOL_CNT] = core::array::from_fn(|idx| idx);
    order.sort_unstable_by_key(|&idx| core::cmp::Reverse(NTT_POOL[idx]));
    order
}

#[cfg(test)]
pub(crate) fn all_sizes() -> Vec<usize> {
    sizes_among(&NTT_ODD_PARTS)
}

#[cfg(test)]
pub(crate) fn all_sizes64() -> Vec<usize> {
    sizes_among(&NTT_ODD_PARTS64)
}

#[cfg(test)]
fn sizes_among(odds: &[usize]) -> Vec<usize> {
    let mut sizes: Vec<usize> = odds.iter().flat_map(|&odd| (0..=NTT_MAX_TWOS32).map(move |k| odd << k)).collect();
    sizes.sort_unstable();
    sizes
}

/// The primes and sizes for a product of n coefficients of at most `terms` limb products each (the
/// shorter operand's length): each prime at its cheapest size, and the five or six that hold such a
/// coefficient at the least total cost, cheapest first. The error is for a product past the pool's
/// reach.
pub fn ntt_sizes32(n: usize, terms: usize) -> Result<NttSizes, NttTooLarge> {
    sizes32_holding(n, Bound::Terms(terms as u64)).ok_or(NttTooLarge { coefficients: n, terms })
}

// `ntt_sizes32` under any bound: `None` past the pool's reach.
pub(crate) fn sizes32_holding(n: usize, bound: Bound) -> Option<NttSizes> {
    // Each prime's size, cheapest first, the larger prime first among equals.
    let (found, cnt) = found32(n);
    let found = &found[..cnt];

    let take = |mask: u32| {
        let mut sizes = NttSizes { cnt: 0, primes: [0; NTT_MAX_PRIMES], sizes: [0; NTT_MAX_PRIMES] };
        let mut total = 0;
        for (at, &(cost, size, idx)) in found.iter().enumerate() {
            if mask >> at & 1 == 1 {
                sizes.primes[sizes.cnt] = idx;
                sizes.sizes[sizes.cnt] = size;
                sizes.cnt += 1;
                total += cost;
            }
        }
        (total, sizes)
    };
    let holds = |sizes: &NttSizes| bound.held_by(sizes.modulus());

    if cnt < NTT_MIN_PRIMES {
        return None;
    }
    let (_, five) = take(0b11111);
    if holds(&five) {
        return Some(five);
    }
    // Otherwise the cheapest valid 5-prime or 6-prime subset (preferring fewer primes on cost ties).
    // Non-cheapest 6-prime subsets are capped at `six_prime_cap(n)` so `POINTS32` stays unchanged.
    let cap = six_prime_cap(n);
    let cheapest_six = (1u32 << NTT_MAX_PRIMES) - 1;
    let mut best: Option<(u64, NttSizes)> = None;
    for mask in 0u32..1 << cnt {
        let ones = mask.count_ones() as usize;
        if ones != NTT_MIN_PRIMES && ones != NTT_MAX_PRIMES {
            continue;
        }
        let (total, sizes) = take(mask);
        if ones == NTT_MAX_PRIMES && mask != cheapest_six && sizes.points() > cap {
            continue;
        }
        let better = best.as_ref().is_none_or(|(least, held)| (total, sizes.cnt) < (*least, held.cnt));
        if better && holds(&sizes) {
            best = Some((total, sizes));
        }
    }
    best.map(|(_, sizes)| sizes)
}

fn pool_primes_with(n: usize) -> Option<([usize; NTT_POOL_CNT], usize)> {
    let (part, twos) = size_parts(n)?;
    let (mut have, mut cnt) = ([0; NTT_POOL_CNT], 0);
    for idx in pool_largest_first() {
        let exp = NTT_POOL_EXP[idx];
        if twos <= exp[0] && odd_part_fits(NTT_ODD_PARTS[part], exp) {
            have[cnt] = idx;
            cnt += 1;
        }
    }
    Some((have, cnt))
}

// Every prime at n: the five largest that have it, or six where five do not hold `bound`. Too few:
// `NotASize`, or `TooLarge` where no six primes would hold it.
pub(crate) fn cyclic32(n: usize, bound: Bound) -> Result<NttSizes, NttError> {
    let have = pool_primes_with(n);
    if let Some((have, cnt)) = have {
        for take in NTT_MIN_PRIMES..=cnt.min(NTT_MAX_PRIMES) {
            let sizes = NttSizes::at(&have[..take], n);
            if bound.held_by(sizes.modulus()) {
                return Ok(sizes);
            }
        }
    }
    if !bound.held_by(product_of(&pool_largest_first()[..NTT_MAX_PRIMES])) {
        return Err(NttError::TooLarge { coefficients: n, bound });
    }
    Err(NttError::NotASize { n })
}

// The least n from `min` the pool takes cyclically, n terms a coefficient. Only each odd part's least
// size can be.
pub(crate) fn least_cyclic32(min: usize) -> Result<usize, NttError> {
    let least = NTT_ODD_PARTS
        .iter()
        .filter_map(|&odd| odd.checked_mul(1usize.checked_shl(least_twos(min, odd))?))
        .filter(|&n| cyclic32(n, Bound::Terms(n as u64)).is_ok())
        .min();
    least.ok_or(NttError::TooLarge { coefficients: min, bound: Bound::Terms(min as u64) })
}

/// The most twos a 60-bit size has: what its three primes share.
pub(crate) const NTT_MAX_TWOS64: usize = {
    let (p, mut i, mut least) = (NTT_PRIMES64, 0, u32::MAX);
    while i < p.len() {
        let twos = (p[i] - 1).trailing_zeros();
        least = if twos < least { twos } else { least };
        i += 1;
    }
    least as usize
};

/// The three 60-bit primes' product, low limb first: about 2^178.3.
pub(crate) const MODULUS64: [u64; 3] = {
    let p = NTT_PRIMES64;
    let two = p[0] as u128 * p[1] as u128;
    let lo = (two as u64) as u128 * p[2] as u128;
    let hi = (two >> 64) * p[2] as u128 + (lo >> 64);
    [lo as u64, hi as u64, (hi >> 64) as u64]
};

/// The most terms a 60-bit coefficient may sum: the three primes' product over 2^128, about 2^51.
#[cfg(test)]
pub(crate) const NTT_MAX_TERMS64: u64 = MODULUS64[2];

/// The 60-bit tier's size for a product of n coefficients of at most `terms` limb products: the
/// least there is, of 1, 3, 5, 7, 9, 15, 21, 25, 27, 45 or 135 times a power of two (its primes
/// share their sizes).
pub fn ntt_size64(n: usize, terms: usize) -> Result<usize, NttTooLarge> {
    size64_holding(n, Bound::Terms(terms as u64)).ok_or(NttTooLarge { coefficients: n, terms })
}

pub(crate) fn size64_holding(n: usize, bound: Bound) -> Option<usize> {
    least_size64(n).filter(|_| bound.held_by(MODULUS64))
}

// Every 60-bit plan's tables (6 * n u64 words) must fit in one Rust slice (<= isize::MAX bytes).
pub(crate) const MAX_SIZE64: usize = (isize::MAX as usize) / (6 * core::mem::size_of::<u64>());

// The largest valid 60-bit transform size on this target: `135 << 41` on 64-bit,
// `21 << 21 = 44_040_192` on 32-bit (`MAX_SIZE64 = 44_739_242` is not a smooth size).
const fn max_size64() -> usize {
    let (mut best, mut part) = (0usize, 0);
    while part < NTT_ODD_PARTS64.len() {
        let odd = NTT_ODD_PARTS64[part];
        let mut twos = 0u32;
        while twos <= NTT_MAX_TWOS64 as u32 {
            if let Some(two) = 1usize.checked_shl(twos) {
                if let Some(size) = odd.checked_mul(two) {
                    if size <= MAX_SIZE64 && size > best {
                        best = size;
                    }
                }
            }
            twos += 1;
        }
        part += 1;
    }
    best
}

pub(crate) const MAX_LEN32_FIVE: usize = 15 << 21;
pub(crate) const MAX_LEN32_SIX: usize = 9 << 21;
pub(crate) const MAX_LEN64: usize = max_size64();
pub(crate) const MAX_SIGNED_BITS32: u32 = 177;
pub(crate) const MAX_SIGNED_BITS64: u32 = 177;

const fn product_of_const(primes: &[usize], cnt: usize) -> [u64; 3] {
    let mut prod = [1u64, 0, 0];
    let mut at = 0;
    while at < cnt {
        let p = NTT_POOL[primes[at]] as u128;
        let mut carry = 0u128;
        let mut i = 0;
        while i < 3 {
            let t = prod[i] as u128 * p + carry;
            prod[i] = t as u64;
            carry = t >> 64;
            i += 1;
        }
        at += 1;
    }
    prod
}

// Prove every exported tier ceiling and signed bit bound at compile time on every target.
const _: () = {
    assert!(found32(MAX_LEN32_FIVE).1 == NTT_MIN_PRIMES);
    assert!(found32(MAX_LEN32_FIVE + 1).1 < NTT_MIN_PRIMES);
    let (found_six, cnt_six) = found32(MAX_LEN32_SIX);
    assert!(cnt_six == NTT_MAX_PRIMES);
    assert!(found32(MAX_LEN32_SIX + 1).1 < NTT_MAX_PRIMES);
    let mut six_primes = [0usize; NTT_MAX_PRIMES];
    let mut i = 0;
    while i < NTT_MAX_PRIMES {
        six_primes[i] = found_six[i].2;
        i += 1;
    }
    assert!(Bound::Signed(MAX_SIGNED_BITS32).held_by(product_of_const(&six_primes, NTT_MAX_PRIMES)));
    // Largest six primes in the pool still cannot hold MAX_SIGNED_BITS32 + 1.
    let mut largest = [0usize; NTT_POOL_CNT];
    let mut k = 0;
    while k < NTT_POOL_CNT {
        largest[k] = k;
        let mut j = k;
        while j > 0 && NTT_POOL[largest[j]] > NTT_POOL[largest[j - 1]] {
            let tmp = largest[j];
            largest[j] = largest[j - 1];
            largest[j - 1] = tmp;
            j -= 1;
        }
        k += 1;
    }
    assert!(!Bound::Signed(MAX_SIGNED_BITS32 + 1).held_by(product_of_const(&largest, NTT_MAX_PRIMES)));
    assert!(matches!(least_size64(MAX_LEN64), Some(n) if n == MAX_LEN64));
    assert!(least_size64(MAX_LEN64 + 1).is_none());
    #[cfg(target_pointer_width = "64")]
    assert!(MAX_LEN64 == 135 << 41);
    #[cfg(target_pointer_width = "32")]
    assert!(MAX_LEN64 == 21 << 21);
    assert!(Bound::Signed(MAX_SIGNED_BITS64).held_by(MODULUS64));
    assert!(!Bound::Signed(MAX_SIGNED_BITS64 + 1).held_by(MODULUS64));
};

// The least of the 60-bit tier's sizes with n points, where there is one.
const fn least_size64(n: usize) -> Option<usize> {
    let (mut least, mut part): (Option<usize>, usize) = (None, 0);
    while part < NTT_ODD_PARTS64.len() {
        let twos = least_twos(n, NTT_ODD_PARTS64[part]);
        let size = match 1usize.checked_shl(twos) {
            Some(two) if twos as usize <= NTT_MAX_TWOS64 => match NTT_ODD_PARTS64[part].checked_mul(two) {
                Some(size) if size <= MAX_SIZE64 => Some(size),
                _ => None,
            },
            _ => None,
        };
        least = match (least, size) {
            (Some(held), Some(size)) if size < held => Some(size),
            (None, size) => size,
            _ => least,
        };
        part += 1;
    }
    least
}

/// The 60-bit tier's lines, each a (slope, extra): a plan for n coefficients, of a size of s points,
/// has its words within `slope * n + extra`. Its tables and its scratch with the primes side by side
/// are 6 s words, its scratch with them in turn 4 s, a spectrum 3 s. A size is within a ninth of the
/// one under it, so a seventh more than the points does; the extra is a plan for no coefficients,
/// which is a plan for one point. The public slopes are twice these (`Convolution::TABLE_SLOPE64` and
/// the rest): they count a limb of each of two operands, where n is both's.
pub(crate) const TABLE_POINTS64: (usize, usize) = (7, 6);
pub(crate) const TURN_POINTS64: (usize, usize) = (5, 4);
pub(crate) const SPECTRUM_POINTS64: (usize, usize) = (4, 3);

// Each with its words a point.
const POINTS64: [(usize, (usize, usize)); 3] = [(6, TABLE_POINTS64), (4, TURN_POINTS64), (3, SPECTRUM_POINTS64)];

/// The coefficients to which those hold: the tier's sizes are that close to here and thin out above
/// (the next is 21 2^41), as its primes share only 2^41. About 3.7 10^13.
pub(crate) const POINTS64_REACH: u64 = 135 << 38;

// Whether a plan for n coefficients is within them, or past their reach or the tier's.
const fn within64(n: usize) -> bool {
    let size = match least_size64(n) {
        Some(size) if n as u64 <= POINTS64_REACH => size as u64,
        _ => return true,
    };
    let mut at = 0;
    while at < POINTS64.len() {
        let (words, (slope, extra)) = POINTS64[at];
        if words as u64 * size > slope as u64 * n as u64 + extra as u64 {
            return false;
        }
        at += 1;
    }
    true
}

// **The 60-bit tier's linear bounds**, proved when the crate is built, as the pool's are: at no
// coefficients, at one, and at the first n past each size a `usize` holds.
const _: () = {
    assert!(within64(0) && within64(1));
    let mut part = 0;
    while part < NTT_ODD_PARTS64.len() {
        let mut twos = 0;
        while twos <= NTT_MAX_TWOS64 as u32 {
            let size = match 1usize.checked_shl(twos) {
                Some(two) => NTT_ODD_PARTS64[part].checked_mul(two),
                None => None,
            };
            if let Some(size) = size {
                assert!(size == usize::MAX || within64(size + 1), "a 60-bit plan has more points than `POINTS64` allows");
            }
            twos += 1;
        }
        part += 1;
    }
};

pub(crate) fn cyclic64(n: usize, bound: Bound) -> Result<(), NttError> {
    if !bound.held_by(MODULUS64) {
        return Err(NttError::TooLarge { coefficients: n, bound });
    }
    match size_parts64(n) {
        Some((_, twos)) if twos <= NTT_MAX_TWOS64 => {
            if n > MAX_SIZE64 {
                return Err(NttError::TooLarge { coefficients: n, bound });
            }
            Ok(())
        }
        _ => Err(NttError::NotASize { n }),
    }
}

pub(crate) fn least_cyclic64(min: usize) -> Result<usize, NttError> {
    let least = size64_holding(min, Bound::Terms(0)).filter(|&n| cyclic64(n, Bound::Terms(n as u64)).is_ok());
    least.ok_or(NttError::TooLarge { coefficients: min, bound: Bound::Terms(min as u64) })
}
