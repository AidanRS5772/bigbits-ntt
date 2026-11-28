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
        // The GPU (the `wgpu` feature), by the tuner on one thread and on eight alike, over
        // products of 65,536 to 2^20 limbs (2026-11-27, the kernels with fused, loading and
        // paired passes): three layers of the core in registers (four 60 to 65% slower, two
        // level to 5%), workgroups of 256 (tiles of 2,048 points; 64 and 128 7% slower),
        // strided tiles of 32 columns (16 3 to 8% slower), 64-bit products (16-bit halves 19
        // to 24% slower). No row sends a product there (`device_from`): the caller opts in.
        .with_device_layers(3)
        .with_device_group(256)
        .with_device_columns(32)
        .with_device_int64(1)
        // The 60-bit tier on the GPU, by the tuner on one thread and on eight alike (2026-11-27,
        // `.prof-opt/2026-11-27-gpu64/raw/tune_device.txt`, products of 65,536 to 2^20 limbs): a
        // thread a two-layer pass (three 41% slower, four 25%), workgroups of 128 (256 3.9%
        // slower), trips to 27 points (15 won once and not again), the device's 64-bit integers
        // (pairs 57% slower). Strided tiles of 8 columns, from paired products past the tuner's
        // sizes then: a strided pass takes six layers where 16 columns let it take four, so 2^21
        // limbs an operand take 27 trips over the buffer where they took 36 (1.13x faster), and
        // 2^20 limbs read level.
        // `device_wide` is never: inside the pool's reach the device's 30-bit tier is the faster
        // at every size to 4M limbs (by 29% at 2M, 5% at 4M), so the 60-bit tier is the device's
        // past it. Batches are as many columns as fit (`device_batch64`), not measured: rows and
        // out of core only ever run here when a tuning forces them.
        .with_device_layers64(2)
        .with_device_group64(128)
        .with_device_columns64(8)
        .with_device_native64(1)
        .with_device_trip64(27)
        .with_device_batch64(usize::MAX)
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
        [4975, 4975, 3896, 2221, 1639, 1139, 937, 897, 899, 956, 1024, 1083, 1166, 1392, 1392, 1461, 1578, 1680, 1812, 1940, 2095, 2242, 2408, 2557, 2710], // 1 2^k
        [7584, 5573, 2824, 1842, 1332, 1182, 1060, 1053, 1097, 1163, 1231, 1413, 1424, 1510, 1602, 1724, 1847, 1963, 2105, 2257, 2417, 2559, 2707, 2858, 3005], // 3 2^k
        [7197, 5152, 2340, 1664, 1314, 1215, 1147, 1161, 1201, 1269, 1407, 1612, 1612, 1690, 1797, 1921, 2042, 2329, 2556, 2713, 2910, 3120, 3313, 3503, 3700], // 5 2^k
        [5351, 3393, 1736, 1424, 1243, 1224, 1206, 1224, 1276, 1396, 1480, 1540, 1609, 1710, 1813, 1950, 2082, 2205, 2354, 2486, 2620, 2754, 2888, 3021, 3155], // 9 2^k
        [5409, 3421, 1566, 1413, 1290, 1311, 1311, 1326, 1381, 1580, 1580, 1664, 1792, 1902, 2010, 2145, 2299, 2658, 2808, 3006, 3221, 3441, 3636, 3843, 4052], // 15 2^k
        [3883, 2725, 1416, 1392, 1335, 1377, 1377, 1408, 1578, 1578, 1642, 1741, 1803, 1930, 2051, 2176, 2293, 2508, 2651, 2801, 2958, 3123, 3276, 3432, 3590], // 27 2^k
    ];
    // The bound is 63/50, not the search's 5/4: with 27 a size, 27 2^k is the least at lengths
    // where only two primes (P6, P8) have it, and the pool reads 1.2599 there.
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (63, 50);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 5;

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
        // Not measured yet: dear enough that no 27 size is ever chosen.
        [1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000], // 27 2^k
    ];
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (13, 10);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 5;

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
