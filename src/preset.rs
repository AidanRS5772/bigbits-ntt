//! What has been measured, a target at a time: the tunings `Tuning::preset` gives (a row a thread
//! count), the table of what a convolution costs at each size, and how a 60-bit word is brought
//! under 2p.
//!
//! `m1` is an Apple M1's, which AArch64 takes. Every other target starts from it and names what it
//! has measured itself. `examples/tune.rs` prints a target's rows (`--all --threads 1,2,4,8
//! --rows`), `scripts/preset-check.sh` is what they must pass, and `NTT_COSTS` comes from
//! `profile_costs` and `scripts/cost-table.py`. CLAUDE.md has what each number was held to.
use crate::field::NTT_ODD_PARTS;
use crate::size::NTT_MAX_TWOS32;
use crate::{Cut, Tuning};

/// What a convolution costs a point at each size: at [i][k], for `NTT_ODD_PARTS[i]` 2^k points.
pub(crate) type Costs = [[u32; NTT_MAX_TWOS32 + 1]; NTT_ODD_PARTS.len()];

// The Apple M1's (NEON; the 60-bit tier a word at a time). Other targets use only what they do not
// name.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
mod m1 {
    use super::{Costs, Cut, Tuning};

    // What no pool's width changes. The pool is not used.
    pub(crate) const BASE: Tuning = Tuning::FLOOR
        .with_leaf_log(12)
        .with_load_top_from(512)
        // Only NEON asks ahead (`Lanes::prefetch`), and only AArch64 in a reordering (`ahead`).
        .with_prefetch_from(1 << 18)
        .with_prefetch_ahead(256)
        .with_crt_block(256)
        .with_tile_ahead(4)
        .with_tile_ask_from(8 << 20)
        .with_line(128)
        .with_leaf64(1 << 12)
        .with_tile64(1 << 9)
        .with_top8_min(1 << 11)
        // Two radix-3 stages in one trip from blocks of 2^19 points, on every row (the user's
        // choice, 2026-11-26): on eight threads it gains 2 to 8% from about 4M points and lost on
        // smaller blocks; on one thread it reads about 1% slower.
        .with_trip9(1 << 19)
        // NEON has no 64-bit multiply: no lanes to take.
        .with_lanes64(usize::MAX)
        .with_cut_light(Cut { least: 1 << 15, count: 8 })
        .with_cut_stage(Cut { least: 1 << 12, count: 4 })
        .with_cut_core(Cut { least: 1 << 12, count: 1 })
        .with_cut_crt(Cut { least: 1 << 12, count: 4 })
        .with_cut_last(Cut { least: 1 << 15, count: 8 })
        .with_split_from(1 << 12);

    // A row a thread count; a pool takes the greatest at or under its width. The floors are the
    // tuner's ladders (`--only pool`, `--only pool64`): the least work at which each tier's calls
    // gain both back to back and 200 us apart. The cuts are its sweeps on the worse of those two
    // readings, then read against their neighbours all four ways. Rows 4 and 8 differ in their
    // floors and one count: four of the eight cores are slow. No row has `trip`; every row has
    // `trip9` from `BASE`.
    pub(crate) const PRESETS: &[(usize, Tuning)] = &[
        (1, BASE.with_wide(16777215)),
        (2, BASE.with_pool_from(30720).with_pool_from64(13824).with_wide(12582911).with_cut_light(Cut { least: 1 << 10, count: 8 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 10, count: 8 })),
        (4, BASE.with_pool_from(49152).with_pool_from64(27648).with_wide(8388607).with_cut_light(Cut { least: 1 << 12, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
        (8, BASE.with_pool_from(98304).with_pool_from64(73728).with_wide(8388607).with_cut_light(Cut { least: 1 << 13, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
    ];

    // What a convolution costs a point at each size (1024: a point at 2^10 points), by which sizes
    // are chosen. With it, what `pool_search` prints of the pool for the tests: the bound (over,
    // under) on a chosen transform's cost over the least, and how many lengths take six primes.
    pub(crate) const NTT_COSTS: Costs = [
        [4830, 4830, 3006, 2013, 1497, 1125, 1014, 867, 868, 957, 1024, 1087, 1152, 1254, 1359, 1382, 1462, 1678, 1779, 1804, 2085, 2267, 2436, 2596, 2768], // 1 2^k
        [7353, 5169, 2775, 1627, 1268, 1087, 988, 986, 1051, 1165, 1227, 1361, 1395, 1498, 1595, 1713, 1831, 1842, 2064, 2221, 2409, 2553, 2731, 2892, 3049], // 3 2^k
        [6186, 4401, 2094, 1494, 1232, 1175, 1125, 1083, 1194, 1198, 1357, 1462, 1477, 1567, 1781, 1796, 1940, 2207, 2439, 2619, 2796, 2988, 3162, 3342, 3523], // 5 2^k
        [5070, 3171, 1574, 1319, 1165, 1144, 1128, 1145, 1232, 1367, 1446, 1527, 1593, 1595, 1713, 1812, 1947, 2157, 2291, 2436, 2574, 2725, 2867, 3009, 3149], // 9 2^k
        [4913, 3161, 1468, 1355, 1188, 1227, 1229, 1255, 1290, 1514, 1535, 1646, 1778, 1827, 1869, 1996, 2201, 2568, 2825, 3041, 3270, 3511, 3734, 3959, 4189], // 15 2^k
    ];
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (5, 4);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 4;

    // Whether a 60-bit word is brought under 2p by one step on its quotient or by conditional
    // subtracts. It changes lazy words, never residues, so it is no part of a tuning.
    pub(crate) const QUOTIENT_STEP: bool = true;
}

#[cfg(target_arch = "aarch64")]
pub(crate) use m1::*;

// x86-64: nothing of its own measured yet (docs/tuning-x86.md). Its vectors keep the subtracts.
#[cfg(target_arch = "x86_64")]
mod x86_64 {
    pub(crate) use super::m1::*;

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(target_arch = "x86_64")]
pub(crate) use x86_64::*;

// WebAssembly (V8 under Node): its own cost table and the one row; it has had no pool to measure.
#[cfg(target_arch = "wasm32")]
mod wasm32 {
    pub(crate) use super::m1::*;
    use super::{Costs, Tuning};

    pub(crate) const PRESETS: &[(usize, Tuning)] = &[(1, BASE)];

    pub(crate) const NTT_COSTS: Costs = [
        [6545, 6545, 3973, 3047, 1883, 1332, 1191, 1004, 973, 960, 1024, 1052, 1140, 1207, 1267, 1313, 1402, 1449, 1536, 1662, 1914, 1971, 2042, 2167, 2293], // 1 2^k
        [7731, 5513, 2809, 2184, 1544, 1315, 1159, 1152, 1156, 1221, 1257, 1366, 1392, 1477, 1518, 1622, 1653, 1793, 1993, 2105, 2155, 2279, 2401, 2503, 2602], // 3 2^k
        [6150, 4199, 2337, 2025, 1622, 1509, 1404, 1426, 1444, 1512, 1565, 1650, 1686, 1772, 1816, 1907, 2006, 2261, 2397, 2474, 2615, 2768, 2882, 2997, 3128], // 5 2^k
        [4901, 3190, 1826, 1649, 1399, 1360, 1291, 1324, 1353, 1435, 1482, 1569, 1607, 1690, 1731, 1843, 1923, 2145, 2200, 2318, 2436, 2562, 2663, 2779, 2894], // 9 2^k
        [4261, 2910, 1782, 1782, 1622, 1622, 1572, 1616, 1645, 1740, 1768, 1869, 1909, 1989, 2026, 2163, 2344, 2686, 2700, 2866, 3039, 3195, 3323, 3478, 3631], // 15 2^k
    ];
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (13, 10);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 4;

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(target_arch = "wasm32")]
pub(crate) use wasm32::*;

// Any other target: the M1's rows, and conditional subtracts.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "wasm32")))]
mod other {
    pub(crate) use super::m1::*;

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "wasm32")))]
pub(crate) use other::*;

// The rows are in order from one thread, which never uses the pool.
const _: () = {
    assert!(!PRESETS.is_empty() && PRESETS[0].0 == 1);
    assert!(PRESETS[0].1.pool_from == usize::MAX && PRESETS[0].1.pool_from64 == usize::MAX);
    let mut at = 1;
    while at < PRESETS.len() {
        assert!(PRESETS[at - 1].0 < PRESETS[at].0);
        at += 1;
    }
};
