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
#[cfg(test)]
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

fn least_twos(n: usize, odd: usize) -> u32 {
    let need = n.div_ceil(odd).max(1);
    usize::BITS - (need - 1).leading_zeros()
}

// For each odd part, the least size reaching n and the one above.
fn candidates(n: usize) -> [Candidate; 2 * NTT_ODD_PARTS.len()] {
    let mut out = [(u64::MAX, 0, 0, usize::MAX); 2 * NTT_ODD_PARTS.len()];
    for (part, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
        let least = least_twos(n, odd) as usize;
        for (slot, twos) in (least..least + 2).enumerate() {
            if twos <= NTT_MAX_TWOS32 {
                out[2 * part + slot] = (cost_at(part, twos), odd << twos, odd, twos);
            }
        }
    }
    out
}

// The cheapest a prime with these powers in P - 1 has; the smaller between equals.
fn size_among(candidates: &[Candidate], exp: [usize; NTT_RADIX_CNT]) -> Option<(u64, usize)> {
    candidates
        .iter()
        .filter(|&&(_, _, odd, twos)| twos <= exp[0] && odd_part_fits(odd, exp))
        .min()
        .map(|&(cost, size, _, _)| (cost, size))
}

/// A product too large for the tier asked: too few primes have a transform of `coefficients`
/// points, or their product cannot hold a coefficient of `terms` terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttTooLarge {
    pub coefficients: usize,
    pub terms: usize,
}

impl std::fmt::Display for NttTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let NttTooLarge { coefficients, terms } = self;
        write!(f, "a product of {coefficients} coefficients of {terms} terms is too large for these primes")
    }
}

impl std::error::Error for NttTooLarge {}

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
    Device(String),
    /// A file could not be read, made or written, or its length is not what the plan takes.
    Io(std::io::Error),
}

impl std::fmt::Display for NttError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
            NttError::Device(reason) => write!(f, "the GPU failed the work: {reason}"),
            NttError::Io(err) => write!(f, "a file: {err}"),
        }
    }
}

impl std::error::Error for NttError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NttError::Io(err) => Some(err),
            _ => None,
        }
    }
}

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
    let mut order: [usize; NTT_POOL_CNT] = std::array::from_fn(|idx| idx);
    order.sort_unstable_by_key(|&idx| std::cmp::Reverse(NTT_POOL[idx]));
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
    let candidates = candidates(n);
    let mut found = [(0u64, 0usize, 0usize); NTT_POOL_CNT];
    let mut cnt = 0;
    for (idx, &exp) in NTT_POOL_EXP.iter().enumerate() {
        if let Some((cost, size)) = size_among(&candidates, exp) {
            found[cnt] = (cost, size, idx);
            cnt += 1;
        }
    }
    let found = &mut found[..cnt];
    found.sort_unstable_by_key(|&(cost, _, idx)| (cost, std::cmp::Reverse(NTT_POOL[idx])));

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
    // Otherwise the cheaper of the cheapest six and five that hold it.
    let mut best = Some(take(0b111111)).filter(|(_, six)| six.cnt == NTT_MAX_PRIMES && holds(six));
    for mask in 0u32..1 << cnt {
        if mask.count_ones() as usize != NTT_MIN_PRIMES {
            continue;
        }
        let (total, five) = take(mask);
        let better = best.as_ref().is_none_or(|(least, held)| (total, five.cnt) < (*least, held.cnt));
        if better && holds(&five) {
            best = Some((total, five));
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
    let least = NTT_ODD_PARTS64
        .iter()
        .filter_map(|&odd| {
            let twos = least_twos(n, odd);
            (twos as usize <= NTT_MAX_TWOS64).then(|| odd.checked_mul(1usize.checked_shl(twos)?)).flatten()
        })
        .min();
    least.filter(|_| bound.held_by(MODULUS64))
}

pub(crate) fn cyclic64(n: usize, bound: Bound) -> Result<(), NttError> {
    match size_parts64(n) {
        Some((_, twos)) if twos <= NTT_MAX_TWOS64 => {}
        _ => return Err(NttError::NotASize { n }),
    }
    if !bound.held_by(MODULUS64) {
        return Err(NttError::TooLarge { coefficients: n, bound });
    }
    Ok(())
}

pub(crate) fn least_cyclic64(min: usize) -> Result<usize, NttError> {
    let least = size64_holding(min, Bound::Terms(0)).filter(|&n| cyclic64(n, Bound::Terms(n as u64)).is_ok());
    least.ok_or(NttError::TooLarge { coefficients: min, bound: Bound::Terms(min as u64) })
}
