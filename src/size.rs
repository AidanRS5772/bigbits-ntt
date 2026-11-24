//! Transform sizes: the cheapest size a prime has for a number of coefficients, and the primes
//! a product runs on.
use std::sync::LazyLock;

use super::field::{
    odd_part_fits, size_parts, NTTPrime, NTT_ODD_PARTS, NTT_POOL, NTT_POOL_CNT, NTT_POOL_EXP,
    NTT_RADIX_CNT,
};

/// The most primes a product runs on. Six of them pass 2^174, so they hold any coefficient the
/// pool's sizes can make.
pub const NTT_MAX_PRIMES: usize = 6;

/// The fewest: five pass 2^145, which holds a coefficient of up to 2^17 terms whichever five.
pub const NTT_MIN_PRIMES: usize = 5;

/// The longest product the pool has five or six primes for with each transform within a quarter
/// of the least cost any size could have: 2^23 coefficients, two operands of 32 MB. Past it
/// `ntt_sizes` still answers while enough primes have a size, at more cost.
pub const NTT_MAX_LEN: usize = 1 << 23;

/// The most twos a size has: the cost table goes that far, and no pool prime has more.
pub(crate) const NTT_MAX_TWOS: usize = 24;

type Costs = [[u32; NTT_MAX_TWOS + 1]; NTT_ODD_PARTS.len()];

// What a convolution costs a point at each size, as measured: at [i][k], for NTT_ODD_PARTS[i]
// times 2^k points, 1024 being a point of a 2^10-point convolution. Sizes are chosen by it, not
// by length: a radix stage costs more a point than the core's layers it stands in for, and a
// small transform's fixed costs are spread over few points (15 2^k costs more than 2^(k + 4) at
// every k). `profile_costs` and `scripts/cost-table.py` make the rows; past 2^22 points they
// carry on at the last slope. x86-64 takes the table measured on NEON until it is timed.
//
// With each table, what `pool_search` prints of the crate's pool under it, for the tests: the
// bound (over, under) on what a transform of its cheapest five or six primes costs over the
// least there is, and how many lengths take six primes. The pool was chosen by the first.
#[cfg(not(target_arch = "wasm32"))]
mod measured {
    pub const NTT_COSTS: super::Costs = [
        [4830, 4830, 3006, 2013, 1497, 1125, 1014, 867, 868, 957, 1024, 1087, 1152, 1254, 1359, 1382, 1462, 1678, 1779, 1804, 2085, 2267, 2436, 2596, 2768], // 1 2^k
        [7353, 5169, 2775, 1627, 1268, 1087, 988, 986, 1051, 1165, 1227, 1361, 1395, 1498, 1595, 1713, 1831, 1842, 2064, 2221, 2409, 2553, 2731, 2892, 3049], // 3 2^k
        [6186, 4401, 2094, 1494, 1232, 1175, 1125, 1083, 1194, 1198, 1357, 1462, 1477, 1567, 1781, 1796, 1940, 2207, 2439, 2619, 2796, 2988, 3162, 3342, 3523], // 5 2^k
        [5070, 3171, 1574, 1319, 1165, 1144, 1128, 1145, 1232, 1367, 1446, 1527, 1593, 1595, 1713, 1812, 1947, 2157, 2291, 2436, 2574, 2725, 2867, 3009, 3149], // 9 2^k
        [4913, 3161, 1468, 1355, 1188, 1227, 1229, 1255, 1290, 1514, 1535, 1646, 1778, 1827, 1869, 1996, 2201, 2568, 2825, 3041, 3270, 3511, 3734, 3959, 4189], // 15 2^k
    ];
    #[cfg(test)]
    pub const POOL_COST_BOUND: (u64, u64) = (5, 4);
    #[cfg(test)]
    pub const POOL_SIX_PRIME_LENGTHS: usize = 5;
}

// The same under WebAssembly (V8, the same machine), where the stages cost relatively more and
// the pool's worst transform is 1.28 of the least (`pool_search crate`, built for it).
#[cfg(target_arch = "wasm32")]
mod measured {
    pub const NTT_COSTS: super::Costs = [
        [6545, 6545, 3973, 3047, 1883, 1332, 1191, 1004, 973, 960, 1024, 1052, 1140, 1207, 1267, 1313, 1402, 1449, 1536, 1662, 1914, 1971, 2042, 2167, 2293], // 1 2^k
        [7731, 5513, 2809, 2184, 1544, 1315, 1159, 1152, 1156, 1221, 1257, 1366, 1392, 1477, 1518, 1622, 1653, 1793, 1993, 2105, 2155, 2279, 2401, 2503, 2602], // 3 2^k
        [6150, 4199, 2337, 2025, 1622, 1509, 1404, 1426, 1444, 1512, 1565, 1650, 1686, 1772, 1816, 1907, 2006, 2261, 2397, 2474, 2615, 2768, 2882, 2997, 3128], // 5 2^k
        [4901, 3190, 1826, 1649, 1399, 1360, 1291, 1324, 1353, 1435, 1482, 1569, 1607, 1690, 1731, 1843, 1923, 2145, 2200, 2318, 2436, 2562, 2663, 2779, 2894], // 9 2^k
        [4261, 2910, 1782, 1782, 1622, 1622, 1572, 1616, 1645, 1740, 1768, 1869, 1909, 1989, 2026, 2163, 2344, 2686, 2700, 2866, 3039, 3195, 3323, 3478, 3631], // 15 2^k
    ];
    #[cfg(test)]
    pub const POOL_COST_BOUND: (u64, u64) = (13, 10);
    #[cfg(test)]
    pub const POOL_SIX_PRIME_LENGTHS: usize = 5;
}

use measured::NTT_COSTS;
#[cfg(test)]
pub(crate) use measured::{POOL_COST_BOUND, POOL_SIX_PRIME_LENGTHS};

// What a convolution of NTT_ODD_PARTS[part] 2^twos points costs.
const fn cost_at(part: usize, twos: usize) -> u64 {
    ((NTT_ODD_PARTS[part] << twos) as u64) * NTT_COSTS[part][twos] as u64
}

// What `candidates` leans on, of whichever table is built: no size costs less than both the
// size half it and the size a quarter of it (so of an odd part's sizes that reach a length the
// cheapest is the least or twice it), and the table reaches every size a pool prime has.
const _: () = {
    let mut part = 0;
    while part < NTT_ODD_PARTS.len() {
        let mut twos = 2;
        while twos <= NTT_MAX_TWOS {
            let cost = cost_at(part, twos);
            assert!(cost >= cost_at(part, twos - 1) || cost >= cost_at(part, twos - 2));
            twos += 1;
        }
        part += 1;
    }
    let mut idx = 0;
    while idx < NTT_POOL_CNT {
        assert!(NTT_POOL_EXP[idx][0] <= NTT_MAX_TWOS);
        idx += 1;
    }
};

/// What a convolution of `size` points costs, for choosing between sizes: only ratios of it
/// mean anything. `size` is a size (1, 3, 5, 9 or 15 times a power of two up to 2^24).
pub fn ntt_cost(size: usize) -> u64 {
    let parts = size_parts(size).filter(|&(_, twos)| twos <= NTT_MAX_TWOS);
    debug_assert!(parts.is_some(), "{size} is no transform's size");
    let (part, twos) = parts.unwrap_or((0, 0));
    cost_at(part, twos)
}

// A size worth choosing for n coefficients: its cost, points, odd part and twos.
type Candidate = (u64, usize, usize, usize);

// The sizes worth choosing from for n coefficients: for each odd part, the least power of two
// times it that reaches n and the one above (at the smallest sizes twice the points can cost
// less).
fn candidates(n: usize) -> [Candidate; 2 * NTT_ODD_PARTS.len()] {
    let mut out = [(u64::MAX, 0, 0, usize::MAX); 2 * NTT_ODD_PARTS.len()];
    for (part, odd) in NTT_ODD_PARTS.into_iter().enumerate() {
        // The least k with odd 2^k at or above n.
        let need = n.div_ceil(odd).max(1);
        let least = (usize::BITS - (need - 1).leading_zeros()) as usize;
        for (slot, twos) in (least..least + 2).enumerate() {
            if twos <= NTT_MAX_TWOS {
                out[2 * part + slot] = (cost_at(part, twos), odd << twos, odd, twos);
            }
        }
    }
    out
}

// The cheapest of them a prime has, whose P - 1 holds these powers: the smaller between equals.
fn size_among(candidates: &[Candidate], exp: [usize; NTT_RADIX_CNT]) -> Option<(u64, usize)> {
    candidates
        .iter()
        .filter(|&&(_, _, odd, twos)| twos <= exp[0] && odd_part_fits(odd, exp))
        .min()
        .map(|&(cost, size, _, _)| (cost, size))
}

/// The size prime P runs a transform of at least n points at: the cheapest of its sizes.
pub fn find_ntt_size<P: NTTPrime>(n: usize) -> usize {
    size_among(&candidates(n), P::EXP).expect("Input Is too large for NTT").1
}

/// The primes a product runs on, by their place in the pool, and each one's transform size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttSizes {
    pub cnt: usize,
    pub primes: [usize; NTT_MAX_PRIMES],
    pub sizes: [usize; NTT_MAX_PRIMES],
}

impl NttSizes {
    pub fn primes(&self) -> &[usize] {
        &self.primes[..self.cnt]
    }

    pub fn sizes(&self) -> &[usize] {
        &self.sizes[..self.cnt]
    }

    // The primes' product, low limb first.
    pub fn modulus(&self) -> [u64; 3] {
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

/// The primes and sizes for a product of n coefficients, each a sum of at most `terms` products
/// of two limbs (the shorter operand's length): each prime at its cheapest size for n, and the
/// five or six of them whose product holds such a coefficient and whose transforms cost the
/// least together, cheapest first. None where too few primes have a size that large.
pub fn ntt_sizes(n: usize, terms: usize) -> Option<NttSizes> {
    // The cheapest five, where they hold the coefficient: every product but the longest.
    let at = CHEAPEST_FIVE.partition_point(|&(end, ..)| end < n);
    match CHEAPEST_FIVE.get(at) {
        Some(&(_, five, held)) if terms as u64 <= held => Some(five),
        _ => ntt_sizes_search(n, terms),
    }
}

// Every size there is, whichever prime has it or none, least first.
pub(crate) fn all_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> =
        NTT_ODD_PARTS.iter().flat_map(|&odd| (0..=NTT_MAX_TWOS).map(move |k| odd << k)).collect();
    sizes.sort_unstable();
    sizes
}

// The answer of `ntt_sizes` for every product five primes hold, worked out once: the sizes do
// not change between one size and the next, so for each size, least first, the five cheapest
// primes for the lengths that end at it and the terms their product holds (its top limb).
static CHEAPEST_FIVE: LazyLock<Vec<(usize, NttSizes, u64)>> = LazyLock::new(|| {
    all_sizes()
        .into_iter()
        .map_while(|end| ntt_sizes_search(end, 1).map(|five| (end, five, five.modulus()[2])))
        .collect()
});

// `ntt_sizes` from the primes' sizes.
fn ntt_sizes_search(n: usize, terms: usize) -> Option<NttSizes> {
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

    // The primes at the places a mask marks, with what their transforms cost together.
    let take = |mask: u32| {
        let mut sizes = NttSizes {
            cnt: 0,
            primes: [0; NTT_MAX_PRIMES],
            sizes: [0; NTT_MAX_PRIMES],
        };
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
    // A coefficient is under terms 2^128: a product holds it when its top limb is at least terms.
    let holds = |sizes: &NttSizes| sizes.modulus()[2] as u128 >= terms as u128;

    // The cheapest five first.
    if cnt < NTT_MIN_PRIMES {
        return None;
    }
    let (_, five) = take(0b11111);
    if holds(&five) {
        return Some(five);
    }
    // Past that, whichever costs less in all: the cheapest six, or five that hold it.
    let mut best = Some(take(0b111111)).filter(|(_, six)| six.cnt == NTT_MAX_PRIMES && holds(six));
    for mask in 0u32..1 << cnt {
        if mask.count_ones() as usize != NTT_MIN_PRIMES {
            continue;
        }
        let (total, five) = take(mask);
        // Five over six at the same cost, and the first five found over a later one.
        let better = best.as_ref().is_none_or(|(least, held)| (total, five.cnt) < (*least, held.cnt));
        if better && holds(&five) {
            best = Some((total, five));
        }
    }
    best.map(|(_, sizes)| sizes)
}

pub fn find_max_ntt_size(n: usize, terms: usize) -> usize {
    let sizes = ntt_sizes(n, terms).expect("Input Is too large for NTT");
    sizes.sizes().iter().copied().max().unwrap()
}
