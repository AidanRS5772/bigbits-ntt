//! What has been measured, by target: `Tuning::preset`'s rows, the cost table (and the line its
//! plans' points are under), and how a 60-bit word is brought under 2p. `m1` is the M1's, which
//! other targets start from.
use crate::field::NTT_ODD_PARTS;
use crate::size::NTT_MAX_TWOS32;
use crate::{Cut, Tuning};

/// What a convolution costs a point at each size: at `[i][k]`, for `NTT_ODD_PARTS[i]` 2^k points.
pub(crate) type Costs = [[u32; NTT_MAX_TWOS32 + 1]; NTT_ODD_PARTS.len()];

/// The line a plan's points are under: any five or six of the pool's primes a plan takes for n
/// coefficients, each at its cheapest size by the target's costs, have at most `.0 * n + .1` points
/// between them. A caller with memory of fixed size holds a plan's tables, scratch and spectra by
/// it (`Product::TABLE_SLOPE` and the rest, whose slopes are twice this one: they count a limb of
/// each of two operands, where n is both's). `size.rs` proves it when the crate is built and its
/// tests hold `.1` to the least there is; after a change to the costs or the pool, the build says
/// if it no longer holds and `test_plans_are_within_their_linear_bounds` what the least is.
pub(crate) type Points = (usize, usize);

/// What a spectrum's reordering counts for `placed`, in sixteenths of a transform point a word:
/// `[32-bit words, 64-bit words]`, each `(a power of two, a mixed size)`. Its time against a
/// transform's, read where the pool gains on it and where it loses.
pub(crate) type ReorderWork = [(usize, usize); 2];

// The Apple M1's (NEON; the 60-bit tier a word at a time). Other targets override what they name.
#[cfg_attr(not(all(target_arch = "aarch64", target_os = "macos")), allow(dead_code))]
mod m1 {
    use super::{Costs, Cut, Points, ReorderWork, Tuning};

    // What no pool width changes.
    pub(crate) const BASE: Tuning = Tuning::FLOOR
        .with_leaf_log(12)
        .with_load_top_from(Some(512))
        .with_prefetch_from(Some(1 << 18))
        .with_prefetch_ahead(256)
        .with_crt_block(256)
        .with_twist_run(1024)
        .with_tile_ahead(4)
        .with_tile_ask_from(Some(8 << 20))
        .with_line(128)
        .with_leaf64(1 << 12)
        .with_tile64(1 << 9)
        .with_top8_min(Some(1 << 11))
        .with_trip9(Some(1 << 19))
        .with_device_layers(3)
        .with_device_group(256)
        .with_device_columns(32)
        .with_device_int64(1)
        .with_device_layers64(2)
        .with_device_group64(128)
        .with_device_columns64(8)
        .with_device_native64(1)
        .with_device_trip64(27)
        .with_device_batch64(None)
        .with_cut_light(Cut { least: 1 << 15, count: 8 })
        .with_cut_stage(Cut { least: 1 << 12, count: 4 })
        .with_cut_core(Cut { least: 1 << 12, count: 1 })
        .with_cut_crt(Cut { least: 1 << 12, count: 4 })
        .with_cut_last(Cut { least: 1 << 15, count: 8 })
        .with_split_from(Some(1 << 12))
        .with_chunk_from(Some(1 << 14))
        .with_chunk_ratio(5)
        .with_chunk_max(1 << 19)
        .with_chunk_max64(1 << 18)
        .with_chunk_min_short(256);

    // A row per thread count; a pool takes the greatest at or under its width.
    pub(crate) const PRESETS: &[(usize, Tuning)] = &[
        (1, BASE.with_wide(Some(16777215))),
        (2, BASE.with_pool_from(Some(36864)).with_pool_from64(Some(19200)).with_wide(Some(12582911)).with_cut_light(Cut { least: 1 << 10, count: 8 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 10, count: 8 })),
        (4, BASE.with_pool_from(Some(49152)).with_pool_from64(Some(27648)).with_wide(Some(8388607)).with_cut_light(Cut { least: 1 << 12, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
        (8, BASE.with_pool_from(Some(96000)).with_pool_from64(Some(64512)).with_wide(Some(8388607)).with_chunk_from(Some(1 << 17)).with_cut_light(Cut { least: 1 << 13, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
    ];

    // A convolution's cost a point by size (1024 = 1x at 2^10 points), and the pool search's figures
    // for the tests.
    pub(crate) const NTT_COSTS: Costs = [
        [4975, 4975, 3896, 2221, 1639, 1139, 937, 897, 899, 956, 1024, 1083, 1166, 1392, 1392, 1461, 1578, 1680, 1812, 1940, 2095, 2242, 2408, 2557, 2710], // 1 2^k
        [7584, 5573, 2824, 1842, 1332, 1182, 1060, 1053, 1097, 1163, 1231, 1413, 1424, 1510, 1602, 1724, 1847, 1963, 2105, 2257, 2417, 2559, 2707, 2858, 3005], // 3 2^k
        [7197, 5152, 2340, 1664, 1314, 1215, 1147, 1161, 1201, 1269, 1407, 1612, 1612, 1690, 1797, 1921, 2042, 2329, 2556, 2713, 2910, 3120, 3313, 3503, 3700], // 5 2^k
        [5351, 3393, 1736, 1424, 1243, 1224, 1206, 1224, 1276, 1396, 1480, 1540, 1609, 1710, 1813, 1950, 2082, 2205, 2354, 2486, 2620, 2754, 2888, 3021, 3155], // 9 2^k
        [5409, 3421, 1566, 1413, 1290, 1311, 1311, 1326, 1381, 1580, 1580, 1664, 1792, 1902, 2010, 2145, 2299, 2658, 2808, 3006, 3221, 3441, 3636, 3843, 4052], // 15 2^k
        [3883, 2725, 1416, 1392, 1335, 1377, 1377, 1408, 1578, 1578, 1642, 1741, 1803, 1930, 2051, 2176, 2293, 2508, 2651, 2801, 2958, 3123, 3276, 3432, 3590], // 27 2^k
    ];
    // 63/50, not 5/4: 27 2^k is the cheapest size where only P6 and P8 have it.
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (63, 50);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 5;

    // Under this table any plan of the pool's for n coefficients has at most 8 n + 120 points: the
    // six cheapest primes come to 8 n just past 15 2^20, and at 65 coefficients to 120 over.
    pub(crate) const POINTS32: Points = (8, 120);
    // Serial 30-bit scratch with one shared second buffer: `(sum(n_j) + max(n_j)).div_ceil(2)`
    // u64 words stays within `5 n + 59`.
    pub(crate) const TURN_POINTS32: Points = (5, 59);

    // 3/8 of a point a word for a power of two, 3/4 for a mixed size, whatever the word.
    pub(crate) const REORDER_WORK: ReorderWork = [(6, 12), (6, 12)];

    // A 60-bit word brought under 2p by one quotient step, or by conditional subtracts. Lazy words
    // differ, residues do not.
    pub(crate) const QUOTIENT_STEP: bool = true;
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) use m1::*;

// Generic AArch64 (Graviton, Ampere, Cortex-A on Linux/Windows/etc.): standard 64-byte cache lines
// rather than Apple Silicon's 128-byte lines; `NTT_COSTS`, `POINTS32`, and `leaf_log = 12` (16 KiB
// on 30-bit) stay shared with `m1`.
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
mod aarch64_generic {
    pub(crate) use super::m1::*;
    use super::{Cut, Tuning};

    pub(crate) const BASE: Tuning = super::m1::BASE.with_line(64);

    pub(crate) const PRESETS: &[(usize, Tuning)] = &[
        (1, BASE.with_wide(Some(16777215))),
        (2, BASE.with_pool_from(Some(36864)).with_pool_from64(Some(19200)).with_wide(Some(12582911)).with_cut_light(Cut { least: 1 << 10, count: 8 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 10, count: 8 })),
        (4, BASE.with_pool_from(Some(49152)).with_pool_from64(Some(27648)).with_wide(Some(8388607)).with_cut_light(Cut { least: 1 << 12, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
        (8, BASE.with_pool_from(Some(96000)).with_pool_from64(Some(64512)).with_wide(Some(8388607)).with_chunk_from(Some(1 << 17)).with_cut_light(Cut { least: 1 << 13, count: 4 }).with_cut_stage(Cut { least: 1 << 12, count: 1 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 13, count: 8 })),
    ];
}
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
pub(crate) use aarch64_generic::*;

// An Intel Core i7-8750H (AVX2; six cores, twelve threads; Linux), 2026-11-30. The 60-bit tier is in
// AVX2's four lanes.
#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::{Costs, Cut, Points, ReorderWork, Tuning};

    // The M1's but where the i7 measured otherwise: where the load joins the first layer, the
    // reordering's line (64 bytes, as its cache's), and on its GPU (an Intel UHD Graphics 630) a
    // 30-bit workgroup of 128 threads and a 60-bit word as two 32-bit ones.
    pub(crate) const BASE: Tuning = super::m1::BASE
        .with_load_top_from(Some(1 << 10))
        .with_line(64)
        .with_device_group(128)
        .with_device_native64(0);

    // The cuts of four, six and twelve threads.
    const CUTS: Tuning = BASE
        .with_cut_light(Cut { least: 1 << 12, count: 4 })
        .with_cut_stage(Cut { least: 1 << 12, count: 1 })
        .with_cut_crt(Cut { least: 1 << 10, count: 4 })
        .with_cut_last(Cut { least: 1 << 13, count: 8 });

    // Each floor is the higher of two `tune --only pool` readings under graduated `pool_budget_for`
    // and 30-bit CRT work accounting, nudged up where cold `product`/`order` calls needed clearance
    // (2026-12-14). `trip` pays from four threads here, from blocks of 2^20 points
    // (`docs/design/cpu.md` 3.9); on the M1 nowhere. `wide` is the 60-bit tier, with that trip,
    // where it wins by 5%: on one thread at no size the pool reaches (level at 2^23 limbs).
    pub(crate) const PRESETS: &[(usize, Tuning)] = &[
        (1, BASE),
        (2, BASE.with_pool_from(Some(73728)).with_pool_from64(Some(25920)).with_wide(Some(16777215)).with_cut_light(Cut { least: 1 << 10, count: 8 }).with_cut_crt(Cut { least: 1 << 10, count: 4 }).with_cut_last(Cut { least: 1 << 10, count: 8 })),
        (4, CUTS.with_pool_from(Some(73728)).with_pool_from64(Some(25920)).with_wide(Some(8388607)).with_trip(Some(1 << 20))),
        (6, CUTS.with_pool_from(Some(61440)).with_pool_from64(Some(25920)).with_wide(Some(4194303)).with_trip(Some(1 << 20))),
        (12, CUTS.with_pool_from(Some(73728)).with_pool_from64(Some(30720)).with_wide(Some(4194303)).with_trip(Some(1 << 20)).with_split_from(Some(1 << 13))),
    ];

    // The least of five runs of `profile_costs`.
    pub(crate) const NTT_COSTS: Costs = [
        [6297, 6297, 4925, 3405, 1692, 1143, 945, 899, 891, 975, 1024, 1119, 1188, 1301, 1406, 1517, 1622, 1732, 1845, 2013, 2240, 2485, 2723, 2941, 3164], // 1 2^k
        [10124, 7992, 5088, 2599, 1579, 1231, 1034, 1008, 1029, 1115, 1163, 1268, 1369, 1470, 1597, 1694, 1798, 1975, 2147, 2364, 2620, 2812, 3019, 3236, 3455], // 3 2^k
        [9359, 6671, 4073, 2065, 1518, 1256, 1110, 1109, 1161, 1238, 1331, 1410, 1518, 1635, 1771, 1895, 1994, 2224, 2351, 2627, 2799, 2982, 3168, 3357, 3538], // 5 2^k
        [7024, 4586, 2897, 1616, 1326, 1175, 1087, 1136, 1196, 1268, 1355, 1453, 1554, 1646, 1763, 1933, 2059, 2285, 2516, 2704, 2887, 3079, 3263, 3450, 3636], // 9 2^k
        [6209, 4812, 2879, 1447, 1320, 1213, 1174, 1243, 1304, 1417, 1511, 1591, 1692, 1792, 1938, 2099, 2288, 2492, 2796, 2999, 3223, 3440, 3665, 3879, 4099], // 15 2^k
        [4351, 3346, 2376, 1291, 1281, 1242, 1222, 1284, 1368, 1448, 1540, 1621, 1747, 1865, 1997, 2144, 2363, 2644, 2839, 3042, 3259, 3469, 3675, 3884, 4094], // 27 2^k
    ];
    // Under this table the pool's worst transform is 1.21 of the least (the M1's is 1.26).
    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (5, 4);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 5;

    // The same line as the M1's and further over it at its worst: six primes at 128 points for 65
    // coefficients.
    pub(crate) const POINTS32: Points = (8, 248);
    // Serial 30-bit scratch with one shared second buffer stays within `5 n + 123`.
    pub(crate) const TURN_POINTS32: Points = (5, 123);

    // Under the M1's count a reordering went to the pool where it lost to one thread with the calls
    // apart: 9 to 41% at 147,456 to 262,144 32-bit words, 14 to 19% at 262,144 64-bit words on six
    // and twelve threads. On the pool it gains from about 245,760 words (a mixed size) and 2^19.
    pub(crate) const REORDER_WORK: ReorderWork = [(4, 6), (4, 9)];

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(target_arch = "x86_64")]
pub(crate) use x86_64::*;

#[cfg(target_arch = "wasm32")]
mod wasm32 {
    pub(crate) use super::m1::*;
    use super::{Costs, Points, Tuning};

    pub(crate) const BASE: Tuning = super::m1::BASE.with_line(64);
    pub(crate) const PRESETS: &[(usize, Tuning)] = &[(1, BASE)];

    pub(crate) const NTT_COSTS: Costs = [
        [6545, 6545, 3973, 3047, 1883, 1332, 1191, 1004, 973, 960, 1024, 1052, 1140, 1207, 1267, 1313, 1402, 1449, 1536, 1662, 1914, 1971, 2042, 2167, 2293], // 1 2^k
        [7731, 5513, 2809, 2184, 1544, 1315, 1159, 1152, 1156, 1221, 1257, 1366, 1392, 1477, 1518, 1622, 1653, 1793, 1993, 2105, 2155, 2279, 2401, 2503, 2602], // 3 2^k
        [6150, 4199, 2337, 2025, 1622, 1509, 1404, 1426, 1444, 1512, 1565, 1650, 1686, 1772, 1816, 1907, 2006, 2261, 2397, 2474, 2615, 2768, 2882, 2997, 3128], // 5 2^k
        [4901, 3190, 1826, 1649, 1399, 1360, 1291, 1324, 1353, 1435, 1482, 1569, 1607, 1690, 1731, 1843, 1923, 2145, 2200, 2318, 2436, 2562, 2663, 2779, 2894], // 9 2^k
        [4261, 2910, 1782, 1782, 1622, 1622, 1572, 1616, 1645, 1740, 1768, 1869, 1909, 1989, 2026, 2163, 2344, 2686, 2700, 2866, 3039, 3195, 3323, 3478, 3631], // 15 2^k
        // Not measured: dear enough that no 27 size is chosen.
        [1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000], // 27 2^k
    ];
    // With no 27 size the six cheapest primes come to 8.4 n (just past 5 2^21), so the line is 9 n.
    pub(crate) const POINTS32: Points = (9, 39);
    // Serial 30-bit scratch with one shared second buffer stays within `6 n + 10`.
    pub(crate) const TURN_POINTS32: Points = (6, 10);

    #[cfg(test)]
    pub(crate) const POOL_COST_BOUND: (u64, u64) = (13, 10);
    #[cfg(test)]
    pub(crate) const POOL_SIX_PRIME_LENGTHS: usize = 5;

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(target_arch = "wasm32")]
pub(crate) use wasm32::*;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "wasm32")))]
mod other {
    pub(crate) use super::m1::*;

    pub(crate) const QUOTIENT_STEP: bool = false;
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "wasm32")))]
pub(crate) use other::*;

const _: () = {
    assert!(!PRESETS.is_empty() && PRESETS[0].0 == 1);
    assert!(PRESETS[0].1.pool_from.is_none() && PRESETS[0].1.pool_from64.is_none());
    let mut at = 1;
    while at < PRESETS.len() {
        assert!(PRESETS[at - 1].0 < PRESETS[at].0);
        at += 1;
    }
};
