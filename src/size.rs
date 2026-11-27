//! Transform sizes: the cheapest size a prime has for a length, and the primes a product runs on.

use super::field::{
    odd_part_fits, size_parts, NTTPrime32, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL, NTT_POOL_CNT,
    NTT_POOL_EXP, NTT_PRIMES64, NTT_RADIX_CNT,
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

// The measured cost of a convolution a point at each size (`preset.rs`), with the pool search's
// figures for the tests.
use super::preset::NTT_COSTS;
#[cfg(test)]
pub(crate) use super::preset::{POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};

// What a convolution of NTT_ODD_PARTS[part] 2^twos points costs.
const fn cost_at(part: usize, twos: usize) -> u64 {
    ((NTT_ODD_PARTS[part] << twos) as u64) * NTT_COSTS[part][twos] as u64
}

// What `candidates` relies on: no size costs less than both the size half it and a quarter of it,
// and the table reaches every size a pool prime has.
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

// A size for n coefficients: its cost, points, odd part and twos.
type Candidate = (u64, usize, usize, usize);

// The least k with odd 2^k at or above n.
fn least_twos(n: usize, odd: usize) -> u32 {
    let need = n.div_ceil(odd).max(1);
    usize::BITS - (need - 1).leading_zeros()
}

// For each odd part, the least size that reaches n and the one above (twice the points can cost
// less).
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

// The cheapest of them a prime with these powers in P - 1 has; the smaller between equals.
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

    // The primes' product, low limb first.
    pub(crate) fn modulus(&self) -> [u64; 3] {
        let mut prod = [1u64, 0, 0];
        for &idx in self.primes() {
            let mut carry = 0u128;
            for limb in prod.iter_mut() {
                let t = *limb as u128 * NTT_POOL[idx] as u128 + carry;
                *limb = t as u64;
                carry = t >> 64;
            }
        }
        prod
    }
}

// Every size the pool has, least first.
#[cfg(test)]
pub(crate) fn all_sizes() -> Vec<usize> {
    sizes_among(&NTT_ODD_PARTS)
}

// Every size of the 60-bit tier to as many twos as the pool's go, least first.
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
    let too_large = NttTooLarge { coefficients: n, terms };
    // Each prime's size, cheapest first, the larger prime first among equals.
    let candidates = candidates(n);
    let mut found = [(0u64, 0usize, 0usize); NTT_POOL_CNT];
    let mut cnt = 0;
    for idx in 0..NTT_POOL_CNT {
        if let Some((cost, size)) = size_among(&candidates, NTT_POOL_EXP[idx]) {
            found[cnt] = (cost, size, idx);
            cnt += 1;
        }
    }
    let found = &mut found[..cnt];
    found.sort_unstable_by_key(|&(cost, _, idx)| (cost, std::cmp::Reverse(NTT_POOL[idx])));

    // The primes a mask marks, with their total cost.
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
    // A coefficient is under terms 2^128, so a product holds it when its top limb is at least
    // terms.
    let holds = |sizes: &NttSizes| sizes.modulus()[2] as u128 >= terms as u128;

    if cnt < NTT_MIN_PRIMES {
        return Err(too_large);
    }
    // The cheapest five, where they hold the coefficient: every product but the longest.
    let (_, five) = take(0b11111);
    if holds(&five) {
        return Ok(five);
    }
    // Otherwise whichever costs less: the cheapest six, or five that hold it.
    let mut best = Some(take(0b111111)).filter(|(_, six)| six.cnt == NTT_MAX_PRIMES && holds(six));
    for mask in 0u32..1 << cnt {
        if mask.count_ones() as usize != NTT_MIN_PRIMES {
            continue;
        }
        let (total, five) = take(mask);
        // Five over six at equal cost, and the first five found.
        let better = best.as_ref().is_none_or(|(least, held)| (total, five.cnt) < (*least, held.cnt));
        if better && holds(&five) {
            best = Some((total, five));
        }
    }
    best.map(|(_, sizes)| sizes).ok_or(too_large)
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

/// The most terms a 60-bit coefficient may sum: the three primes' product over 2^128, about 2^51.
pub(crate) const NTT_MAX_TERMS64: u64 = {
    let p = NTT_PRIMES64;
    let two = p[0] as u128 * p[1] as u128;
    let (lo, hi) = ((two as u64) as u128 * p[2] as u128, (two >> 64) * p[2] as u128);
    (((lo >> 64) + hi) >> 64) as u64
};

/// The 60-bit tier's size for a product of n coefficients of at most `terms` limb products: the
/// least there is, of 1, 3, 5, 7, 9, 15, 21, 25, 27, 45 or 135 times a power of two (its primes
/// share their sizes).
pub fn ntt_size64(n: usize, terms: usize) -> Result<usize, NttTooLarge> {
    let least = NTT_ODD_PARTS64
        .iter()
        .filter_map(|&odd| {
            let twos = least_twos(n, odd);
            (twos as usize <= NTT_MAX_TWOS64).then(|| odd.checked_mul(1usize.checked_shl(twos)?)).flatten()
        })
        .min();
    least.filter(|_| terms as u64 <= NTT_MAX_TERMS64).ok_or(NttTooLarge { coefficients: n, terms })
}
