//! Either tier's products on a GPU, through wgpu (`docs/ntt-gpu.md` sections 3 and 4): every prime's
//! convolution and the CRT on the device, one upload of the operands and one download of the limbs.
//! The 30-bit tier's kernels (`gpu.wgsl`) are the CPU's `Lazy` steps, so they leave the words the
//! CPU's kernels leave where its policy is Shoup's, and the same residues everywhere. The 60-bit
//! tier's (`gpu64.wgsl`, over a word from `gpu64_native.wgsl` or `gpu64_pairs.wgsl`) run the CPU's
//! own steps as `steps64` lists them, and leave its words on every host; its items carry a `64`.
//!
//! The device is the process's, found at the first product that asks for it. What it builds it keeps
//! for the process, as the twiddle caches do: each prime's tables as far as any product has needed
//! them (8 bytes a point, 16 on the 60-bit tier), and buffers as large as any product has needed.
//! One product is on it at a time. Where there is no device, or it declines a product (its limits,
//! its memory, an error), the product runs on the CPU: `ntt_product` makes that choice, and none of
//! it is an error to a caller.

#[cfg(target_endian = "big")]
compile_error!("the `wgpu` feature takes little-endian targets: limbs cross to the device as bytes");

use super::crt::{ScaledCrt32, ScaledCrt64, CRT32, CRT64, CRT_K, CRT_K_SHOUP, CRT_PRODUCTS};
use super::field::{shoup_of64, shoup_pre, with_ntt_prime, Lazy, Montgomery, NTTPrime32, NTTPrime64, NTTPrimeFn, Red, Reduce, NTT_POOL_CNT, NTT_PRIMES64, Q1, Q2, Q3, QUOTIENT_STEP};
use super::size::{NttSizes, NTT_MAX_PRIMES};
use super::transform::{frequency, loaded_under, stage_twists64, steps64, Step64};
use super::twiddles::{core_kind, core_steps64, dyn_ntt_table32, factors, layer_roots64, legs, stages, times_steps64, Tables32};
use super::Tuning;
use std::collections::HashMap;
use std::fmt::Write;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};

const SHADER: &str = include_str!("gpu.wgsl");

// The 60-bit tier's (`docs/ntt-gpu.md` section 4): its steps, written over a word, and the word in
// either form, the device's 64-bit integers or pairs of 32-bit ones (`Tuning::device_native64`).
// After them each module names its `settled`, the host's (`QUOTIENT_STEP`), so the device leaves the
// host's words on every target.
const SHADER64: &str = include_str!("gpu64.wgsl");
const NATIVE64: &str = include_str!("gpu64_native.wgsl");
const PAIRS64: &str = include_str!("gpu64_pairs.wgsl");
// The word's library in either form: the pairs' with its `mul32`.
fn word64(native: bool) -> String {
    if native { NATIVE64.to_string() } else { format!("{PAIRS64}\n{MUL32_HALVES}") }
}

const SETTLED64: &str = if QUOTIENT_STEP {
    "fn settled(v: W) -> W {\n    return settled_step(v);\n}\n"
} else {
    "fn settled(v: W) -> W {\n    return settled_subtracts(v);\n}\n"
};

// `mul32`, a b as its (low, high) words: from four 16-bit products, or one 64-bit product where the
// device has 64-bit integers and the tuning asks for them (`Tuning::device_int64`). The two give the
// same words. `gpu.wgsl` takes either, and the 60-bit tier's pairs of words the first.
const MUL32_HALVES: &str = r"fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
";
const MUL32_WIDE: &str = "fn mul32(a: u32, b: u32) -> vec2<u32> {\n    let t = u64(a) * u64(b);\n    return vec2<u32>(u32(t), u32(t >> 32u));\n}\n";

// The kernels `gpu.wgsl` leaves out are written for each pipeline, with no loop: naga gives every
// loop a counter (wgpu's runtime checks), and with it Metal keeps the loops and holds a pass's
// points in memory rather than registers, at twice the time of these (the CRT four times).

// `layers` layers of the core on thread g: the 2^layers points at + i q, at = j plus the start of g's
// block of q 2^layers (q = 2^len, j = g mod q), from one read to one write. Forward goes from the
// widest layer (`gs`), backward from the narrowest (`ct`). The pair i of half-size s q takes the
// twiddle at [s q + j + i q] of the core's table, and half-size 1 folds.
fn core_kernel(out: &mut String, key: &Key) {
    let layers = key.layers;
    let m = 1usize << layers;
    let (bfly, unit) = if key.kernel == Kernel::CoreBwd { ("ct", "ct_unit") } else { ("gs", "gs_unit") };
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let g = index(id);\n    if (g >= pr.count) {\n        return;\n    }\n");
    out.push_str("    let p = pr.p;\n    let p2 = pr.p2;\n    let lq = pr.len;\n    let q = 1u << lq;\n    let j = g & (q - 1u);\n");
    let _ = writeln!(out, "    let at = ((g >> lq) << (lq + {layers}u)) + j;");
    for i in 0..m {
        let _ = writeln!(out, "    var v{i} = x[at + {i}u * q];");
    }
    let mut halves: Vec<usize> = (1..=layers).map(|t| m >> t).collect();
    if key.kernel == Kernel::CoreBwd {
        halves.reverse();
    }
    for s in halves {
        let layer = |out: &mut String, twiddled: bool| {
            for b in (0..m).step_by(2 * s) {
                for i in 0..s {
                    let (a, c) = (b + i, b + i + s);
                    let _ = if twiddled {
                        writeln!(out, "        {{ let k = {s}u * q + j + {i}u * q; let y = {bfly}(v{a}, v{c}, src[k], src[pr.half + k], p, p2); v{a} = y.x; v{c} = y.y; }}")
                    } else {
                        writeln!(out, "        {{ let y = {unit}(v{a}, v{c}, p2); v{a} = y.x; v{c} = y.y; }}")
                    };
                }
            }
        };
        // Only the half-size-1 layer can have the twiddle 1, and only where q is 1.
        if s == 1 {
            out.push_str("    if (q == 1u) {\n");
            layer(out, false);
            out.push_str("    } else {\n");
            layer(out, true);
            out.push_str("    }\n");
        } else {
            out.push_str("    {\n");
            layer(out, true);
            out.push_str("    }\n");
        }
    }
    for i in 0..m {
        let _ = writeln!(out, "    x[at + {i}u * q] = v{i};");
    }
    out.push_str("}\n\n");
}

// The words of a tile of 2^t points in workgroup memory: one more each 32, so that the threads of a
// contiguous pass's narrowest phase, which read words 2^regs apart, meet in distinct banks.
fn tile_words(t: u32) -> usize {
    padded_words(t, 5)
}

// A tile of 2^t points with a word of padding each 2^pad.
fn padded_words(t: u32, pad: u32) -> usize {
    (1usize << t) + ((1usize << t) >> pad)
}

// The places of a phase of a tile pass, in a tile of 2^t points whose rows start at bit a: the bits
// of a point's place each thread holds (the phase's layers, a + e0 to a + e1, then the tile's
// highest other bits, `bits` of them in all) and the bits the thread's index is spread over.
fn phase_places(t: u32, a: u32, (e0, e1): (u32, u32), bits: u32) -> (Vec<u32>, Vec<u32>) {
    let mut held: Vec<u32> = (a + e0..a + e1).collect();
    let mut extra = Vec::new();
    let mut bit = t;
    while held.len() + extra.len() < bits as usize {
        bit -= 1;
        if !held.contains(&bit) {
            extra.push(bit);
        }
    }
    extra.reverse();
    held.extend(extra);
    let threads = (0..t).filter(|bit| !held.contains(bit)).collect();
    (held, threads)
}

// A phase's thread's places as WGSL: `tu` in the tile, `at` in the buffer (a strided pass's rows
// 2^`lq` apart, from bit a of the tile).
fn phase_base(out: &mut String, pad: &str, threads: &[u32], a: u32, strided: bool) {
    let _ = writeln!(out, "{pad}let tu = {};", deposit("li", threads));
    if strided {
        let _ = writeln!(out, "{pad}let at = base + (tu & {}u) + ((tu >> {a}u) << lq);", (1u32 << a) - 1);
    } else {
        let _ = writeln!(out, "{pad}let at = base + tu;");
    }
}

// The places of the thread's point r, held at the bits `held` says: `at{r}` in the buffer and
// `u{r}` in the tile.
fn phase_point(out: &mut String, pad: &str, r: usize, held: &[u32], a: u32, strided: bool) {
    let off: u32 = held.iter().enumerate().map(|(i, &bit)| ((r as u32 >> i) & 1) << bit).sum();
    if strided {
        let _ = writeln!(out, "{pad}let at{r} = at + {}u + ({}u << lq);", off & ((1u32 << a) - 1), off >> a);
    } else {
        let _ = writeln!(out, "{pad}let at{r} = at + {off}u;");
    }
    let _ = writeln!(out, "{pad}let u{r} = tu + {off}u;");
}

// The sum of the bits of `index` placed at `at`, in order, as WGSL: a term for each run of places.
fn deposit(index: &str, at: &[u32]) -> String {
    let mut terms = Vec::new();
    let mut i = 0;
    while i < at.len() {
        let mut run = 1;
        while i + run < at.len() && at[i + run] == at[i] + run as u32 {
            run += 1;
        }
        let bits = if i == 0 { index.to_string() } else { format!("({index} >> {i}u)") };
        terms.push(format!("(({bits} & {}u) << {}u)", (1u32 << run) - 1, at[i]));
        i += run;
    }
    if terms.is_empty() {
        "0u".to_string()
    } else {
        terms.join(" + ")
    }
}

// `layers` layers of the core a workgroup's tile at a time: the 2^t points of a tile (t = the
// threads' log and `regs`) in workgroup memory, `regs` layers between one exchange and the next, each
// thread holding 2^regs points in registers. A tile's index u has the pass's rows at bits [a, a +
// layers) and below them the a bits of its columns.
//
// A strided pass (quarter q = 2^len, at least 2^a) takes 2^a adjacent columns j of a block of q
// 2^layers points, its rows j + i q: point base + col + (row << len). A contiguous one (q = 1) takes
// 2^(t - layers) whole blocks one after another: point base + u. A thread holds the rows a phase
// works on and, where the phase has fewer than `regs`, the tile's highest other bits; the rest of u
// comes from its index, the lowest first, so a SIMD group's reads run along a row. Forward runs the
// phases and their layers from the widest (`gs`), backward from the narrowest (`ct`). A butterfly
// on the points at and at + h takes the twiddle at [h + at mod h] of the core's table, and h = 1
// folds: the same steps as a pass in registers, on the same words.
//
// Paired (`key.pair`, forward), it is both operands' pass of a product in one dispatch: y at binding
// 3 and its own tile, each twiddle read once for the two, and loading, the second operand's limbs
// at binding 5 after the first's at 4.
fn tile_kernel(out: &mut String, key: &Key) {
    let (load, pair) = (key.load, key.pair);
    if pair {
        out.push_str("@group(0) @binding(3) var<storage, read_write> ys: array<u32>;\n");
        let _ = writeln!(out, "var<workgroup> tile2: array<u32, {}>;\n", tile_words(key.tile().0));
    }
    if load {
        operand(out, if pair { 4 } else { 3 }, false);
        if pair {
            operand(out, 5, true);
        }
    }
    tile_head(out, key);
    let x = ("v", if load { End::Limbs("load_slot") } else { End::Buffer("x") }, End::Buffer("x"), "tile");
    let y = ("w", if load { End::Limbs("load_slot2") } else { End::Buffer("ys") }, End::Buffer("ys"), "tile2");
    let lanes = if pair { vec![x, y] } else { vec![x] };
    registers(out, key.regs, &lanes);
    tile_runs(out, key, key.kernel == Kernel::TileBwd, &lanes);
    out.push_str("}\n\n");
}

// The pass on either side of a convolution's pointwise product, and the product, in one kernel:
// the core's last forward pass on y's tile (where there is a y) and on x's, x times y (or x
// squared), and the same layers backward on x. The forward pass's last phase and the backward one's
// first hold the same points in the same registers, so the product is taken where they are.
fn tile_mul_kernel(out: &mut String, key: &Key) {
    let pair = key.kernel == Kernel::TileMul;
    if pair {
        out.push_str("@group(0) @binding(3) var<storage, read> ys: array<u32>;\n\n");
    }
    tile_head(out, key);
    let x = ("v", End::Buffer("x"), End::Registers, "tile");
    let y = ("w", End::Buffer("ys"), End::Registers, "tile");
    let lanes = if pair { vec![x, y] } else { vec![x] };
    registers(out, key.regs, &lanes);
    if pair {
        tile_runs(out, key, false, &[y]);
        // x's first phase writes the tile y's last one read.
        out.push_str("    workgroupBarrier();\n");
    }
    tile_runs(out, key, false, &[x]);
    for r in 0..1usize << key.regs {
        let _ = writeln!(out, "    v{r} = mont(v{r}, {}{r}, p, pr.pinv);", if pair { "w" } else { "v" });
    }
    tile_runs(out, key, true, &[("v", End::Registers, End::Buffer("x"), "tile")]);
    out.push_str("}\n\n");
}

// Where a run of a tile's phases takes its points from and leaves them: a buffer of the kernel's,
// the registers the run before left them in (the run after takes them from there), or, to start, an
// operand's limbs (`load_slot`).
#[derive(Clone, Copy)]
enum End {
    Buffer(&'static str),
    Registers,
    // By the function named.
    Limbs(&'static str),
}

// A run's registers, `{v}0` to `{v}(2^regs - 1)` for each of the lanes, declared.
fn registers(out: &mut String, regs: u32, lanes: &[(&str, End, End, &str)]) {
    for r in 0..1usize << regs {
        for &(v, ..) in lanes {
            let _ = writeln!(out, "    var {v}{r} = 0u;");
        }
    }
}

// The point slot s of a transform of `pr.n` points takes from an operand's limbs in `ops` (`count`
// of them): limb (n - s) mod n's residue, or 0 past the operand (`load32`). Named `load_slot`, and a
// pair's second operand's `load_slot2`.
fn load_slot(out: &mut String, ops: &str, count: &str, second: bool) {
    let tail = if second { "2" } else { "" };
    let _ = writeln!(out, "fn load_slot{tail}(s: u32) -> u32 {{\n    let i = select(pr.n - s, 0u, s == 0u);\n    var v = 0u;");
    let _ = writeln!(out, "    if (i < pr.{count}) {{\n        v = load_residue({ops}[2u * i], {ops}[2u * i + 1u], pr.p, pr.p2, pr.r, pr.rp);\n    }}\n    return v;\n}}\n");
}

// An operand's limbs at `binding` (`ops`, its count `pr.limbs`; a pair's second operand's `ops2` and
// `pr.limbs2`), and the `load_slot` that takes from them.
fn operand(out: &mut String, binding: u32, second: bool) {
    let tail = if second { "2" } else { "" };
    let _ = writeln!(out, "@group(0) @binding({binding}) var<storage, read> ops{tail}: array<u32>;\n");
    load_slot(out, &format!("ops{tail}"), &format!("limbs{tail}"), second);
}

// The load as a pass of its own, where no first pass takes the limbs: slot s from `src`.
fn load_kernel(out: &mut String, key: &Key) {
    load_slot(out, "src", "limbs", false);
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let s = index(id);\n    if (s >= pr.count) {\n        return;\n    }\n    x[s] = load_slot(s);\n}\n\n");
}

// A tile kernel's head: the tile in workgroup memory, the entry point, and the tile's place (`base`;
// strided, the quarter's log `lq` too).
fn tile_head(out: &mut String, key: &Key) {
    let (layers, group) = (key.layers, key.group);
    let (t, a) = key.tile();
    let _ = writeln!(out, "var<workgroup> tile: array<u32, {}>;\n", tile_words(t));
    let _ = writeln!(out, "@compute @workgroup_size({group})\nfn {}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{", key.entry());
    let _ = writeln!(out, "    let tau = wid.x + wid.y * (pr.row / {group}u);\n    if (tau * {group}u >= pr.count) {{\n        return;\n    }}");
    out.push_str("    let p = pr.p;\n    let p2 = pr.p2;\n");
    if key.strided {
        out.push_str("    let lq = pr.len;\n");
        let _ = writeln!(out, "    let cb = lq - {a}u;\n    let base = ((tau & ((1u << cb) - 1u)) << {a}u) + ((tau >> cb) << (lq + {layers}u));");
    } else {
        let _ = writeln!(out, "    let base = tau << {t}u;");
    }
}

// The phases of a tile pass, forward or backward, on one operand or several at once (its registers,
// where from, where to, the tile it exchanges through), each butterfly's twiddle read once for all.
fn tile_runs(out: &mut String, key: &Key, inv: bool, lanes: &[(&str, End, End, &str)]) {
    let (layers, regs, strided) = (key.layers, key.regs, key.strided);
    let (t, a) = key.tile();
    let m = 1usize << regs;
    let bfly = if inv { "ct" } else { "gs" };
    let unit = if inv { "ct_unit" } else { "gs_unit" };
    let mut phases = Vec::new();
    let mut top = layers;
    while top > 0 {
        let low = top.saturating_sub(regs);
        phases.push((low, top));
        top = low;
    }
    if inv {
        phases.reverse();
    }
    for (f, &(e0, e1)) in phases.iter().enumerate() {
        let (first, last) = (f == 0, f + 1 == phases.len());
        let (held, threads) = phase_places(t, a, (e0, e1), regs);
        out.push_str("    {\n");
        phase_base(out, "        ", &threads, a, strided);
        for r in 0..m {
            phase_point(out, "        ", r, &held[..regs as usize], a, strided);
            for &(v, from, _, tile) in lanes {
                match (first, from) {
                    (true, End::Buffer(buffer)) => {
                        let _ = writeln!(out, "        {v}{r} = {buffer}[at{r}];");
                    }
                    (true, End::Limbs(slot)) => {
                        let _ = writeln!(out, "        {v}{r} = {slot}(at{r});");
                    }
                    (true, End::Registers) => {}
                    (false, _) => {
                        let _ = writeln!(out, "        {v}{r} = {tile}[u{r} + (u{r} >> 5u)];");
                    }
                }
            }
        }
        let mut rows: Vec<u32> = (e0..e1).collect();
        if !inv {
            rows.reverse();
        }
        for e in rows {
            let s = 1usize << (e - e0);
            let twiddled = strided || e > 0;
            if strided {
                let _ = writeln!(out, "        {{\n            let h = 1u << (lq + {e}u);");
            } else if twiddled {
                let _ = writeln!(out, "        {{\n            let h = {}u;", 1u32 << e);
            } else {
                out.push_str("        {\n");
            }
            for r in (0..m).filter(|r| r & s == 0) {
                let c = r | s;
                if twiddled {
                    let _ = writeln!(out, "            {{ let k = h + (at{r} & (h - 1u)); let wt = src[k]; let wq = src[pr.half + k];");
                    for &(v, ..) in lanes {
                        let _ = writeln!(out, "              {{ let y = {bfly}({v}{r}, {v}{c}, wt, wq, p, p2); {v}{r} = y.x; {v}{c} = y.y; }}");
                    }
                    out.push_str("            }\n");
                } else {
                    for &(v, ..) in lanes {
                        let _ = writeln!(out, "            {{ let y = {unit}({v}{r}, {v}{c}, p2); {v}{r} = y.x; {v}{c} = y.y; }}");
                    }
                }
            }
            out.push_str("        }\n");
        }
        for r in 0..m {
            for &(v, _, to, tile) in lanes {
                match (last, to) {
                    (true, End::Buffer(buffer)) => {
                        let _ = writeln!(out, "        {buffer}[at{r}] = {v}{r};");
                    }
                    (true, End::Registers | End::Limbs(_)) => {}
                    (false, _) => {
                        let _ = writeln!(out, "        {tile}[u{r} + (u{r} >> 5u)] = {v}{r};");
                    }
                }
            }
        }
        out.push_str("    }\n");
        if !last {
            out.push_str("    workgroupBarrier();\n");
        }
    }
}

// A size's outer stages in one trip over its points (one, two or three: 3, 5, 9, 15 and 27 times a
// power of two): thread j < q = n / odd holds the points j + m q (m < odd), runs the outermost
// stage's butterflies on them, then each of its blocks' next stage, and so on; backward the stages
// the other way. Stage s, of radix r, has legs of D q points (D the odd part the stages after it
// leave) and reads its table as its own pass does, w at [(l - 1) leg + js] and their second words
// half after: the same steps as the stages' passes, on the same words.
fn trip_kernel(out: &mut String, key: &Key) {
    let odd = key.odd as usize;
    let inv = key.kernel == Kernel::TripBwd;
    // In the order the host's tables are laid out by.
    let radices: Vec<usize> = stages(odd).0.iter().map(|&(radix, _)| radix).filter(|&radix| radix != 0).collect();
    let tables = ["src", "tw2", "tw3"];
    for (s, name) in tables.iter().enumerate().take(radices.len()).skip(1) {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> {name}: array<u32>;", s + 2);
    }
    // Paired (a product's two operands, loading), y at 5 and the limbs at 6 and 7.
    let lanes: &[&str] = if key.pair { &["v", "w"] } else { &["v"] };
    if key.pair {
        out.push_str("@group(0) @binding(5) var<storage, read_write> ys: array<u32>;\n");
        operand(out, 6, false);
        operand(out, 7, true);
    } else if key.load {
        operand(out, 5, false);
    }
    let _ = writeln!(out, "\n@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let j = index(id);\n    if (j >= pr.count) {\n        return;\n    }\n");
    out.push_str("    let p = pr.p;\n    let p2 = pr.p2;\n    let q = pr.len;\n");
    for m in 0..odd {
        let _ = match (key.load, key.pair) {
            (true, true) => writeln!(out, "    var v{m} = load_slot(j + {m}u * q);\n    var w{m} = load_slot2(j + {m}u * q);"),
            (true, false) => writeln!(out, "    var v{m} = load_slot(j + {m}u * q);"),
            _ => writeln!(out, "    var v{m} = x[j + {m}u * q];"),
        };
    }
    let order: Vec<usize> = if inv { (0..radices.len()).rev().collect() } else { (0..radices.len()).collect() };
    for s in order {
        let (radix, name) = (radices[s], tables[s]);
        let blocks: usize = radices[..s].iter().product();
        let wide = odd / blocks;
        let d = wide / radix;
        let _ = writeln!(out, "    {{\n        let leg = {d}u * q;\n        let half = {}u * leg;", radix - 1);
        // Butterfly i of every block reads the same twiddles.
        for i in 0..d {
            let _ = writeln!(out, "        {{\n            let js = j + {i}u * q;");
            for l in 1..radix {
                let _ = writeln!(out, "            let t{l} = vec2<u32>({name}[{}u * leg + js], {name}[half + {}u * leg + js]);", l - 1, l - 1);
            }
            for b in 0..blocks {
                let legs: Vec<usize> = (0..radix).map(|l| b * wide + i + l * d).collect();
                for v in lanes {
                    if radix == 3 {
                        let _ = writeln!(
                            out,
                            "            {{\n                let y = {}({v}{}, {v}{}, {v}{}, t1, t2, vec2<u32>(pr.g3, pr.g3p), p, p2);\n                {v}{} = y.x;\n                {v}{} = y.y;\n                {v}{} = y.z;\n            }}",
                            if inv { "dit3" } else { "dif3" },
                            legs[0], legs[1], legs[2], legs[0], legs[1], legs[2]
                        );
                    } else {
                        let vs: Vec<String> = legs.iter().map(|m| format!("{v}{m}")).collect();
                        let _ = writeln!(out, "            {{\n                let y = {}(array<u32, 5>({}), array<vec2<u32>, 4>(t1, t2, t3, t4), p, p2);", if inv { "dit5" } else { "dif5" }, vs.join(", "));
                        for (l, m) in legs.iter().enumerate() {
                            let _ = writeln!(out, "                {v}{m} = y[{l}];");
                        }
                        out.push_str("            }\n");
                    }
                }
            }
            out.push_str("        }\n");
        }
        out.push_str("    }\n");
    }
    for m in 0..odd {
        let _ = writeln!(out, "    x[j + {m}u * q] = v{m};");
        if key.pair {
            let _ = writeln!(out, "    ys[j + {m}u * q] = w{m};");
        }
    }
    out.push_str("}\n\n");
}

// A core's passes, each (layers, log of its quarter, None for a pass in registers or Some(strided)
// for one a tile at a time), from the widest (`schedule`).
pub(crate) type Passes = Vec<(u32, u32, Option<bool>)>;

// The core's passes for blocks of 2^k points from the widest, each (layers, log of its quarter,
// None for a pass in registers or Some(strided) for one a tile at a time). Tiles are 2^t points, t
// the threads' log and `regs`: where a block holds a tile and the device's workgroup memory does,
// every pass but the last strides over at least `columns` columns (so at most t less their log
// layers) and the last takes up to t layers whole, the fewest passes with the layers spread as
// evenly as that leaves. Elsewhere the passes are `regs` layers in registers, the last fewer.
fn schedule(k: u32, regs: u32, group: u32, columns: u32, storage: u32) -> Passes {
    let t = group.trailing_zeros() + regs;
    let mut passes = Vec::new();
    if t > regs && k >= t && 4 * tile_words(t) as u64 <= storage as u64 {
        let wide = t - columns.trailing_zeros().min(t - 1);
        let count = if k <= t { 1 } else { 1 + (k - t).div_ceil(wide) };
        let mut rest = k;
        for left in (1..=count).rev() {
            let layers = (if left == 1 { t } else { wide }).min(rest.div_ceil(left));
            // A strided pass's quarter holds its columns: the layers left before it are at least t.
            debug_assert!(left == 1 || rest >= t);
            rest -= layers;
            passes.push((layers, rest, Some(left > 1)));
        }
        debug_assert!(rest == 0);
    } else {
        let mut top = k;
        while top > 0 {
            let layers = top.min(regs);
            top -= layers;
            passes.push((layers, top, None));
        }
    }
    passes
}

// Coefficient t's three limbs from `primes` residues: Garner's digits under `Lazy` (`digits`), then
// the digits times the products of the primes before them, summed by columns of 32 bits, lo[k] the
// low halves of column k's products and hi[k] the high halves of the column below
// (`assemble_words`).
fn crt_kernel(out: &mut String, key: &Key) {
    let primes = key.primes as usize;
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let t = id.x + id.y * crt.row;\n    let n = crt.count;\n    if (t >= n) {\n        return;\n    }\n");
    for j in 0..primes {
        let tri = j * (j + 1) / 2;
        let (k, kp) = (CRT_K + tri, CRT_K_SHOUP + tri);
        let _ = writeln!(out, "    let p{j} = crt_word({j}u);\n    let q{j} = 2u * p{j};");
        let _ = writeln!(out, "    var e{j} = mul_shoup(r{j}[t], crt_word({}u), crt_word({}u), p{j});", k + j, kp + j);
        for i in 0..j {
            let _ = writeln!(out, "    e{j} = fold(e{j} + q{j} - mul_shoup(d{i}, crt_word({}u), crt_word({}u), p{j}), q{j});", k + i, kp + i);
        }
        let _ = writeln!(out, "    let d{j} = min(e{j}, e{j} - p{j});");
    }
    out.push_str("    var lo0 = vec2<u32>(d0, 0u);\n");
    for k in 1..6 {
        let _ = writeln!(out, "    var lo{k} = vec2<u32>(0u, 0u);");
    }
    for k in 0..6 {
        let _ = writeln!(out, "    var hi{k} = vec2<u32>(0u, 0u);");
    }
    for j in 1..primes {
        for k in 0..j {
            let _ = writeln!(out, "    {{ let prod = mul32(d{j}, crt_word({}u)); lo{k} = add_word(lo{k}, prod.x); hi{k} = add_word(hi{k}, prod.y); }}", CRT_PRODUCTS + 5 * j + k);
        }
    }
    out.push_str("    var carry = 0u;\n");
    for k in 0..6 {
        let _ = writeln!(out, "    var sum{k} = add_word(lo{k}, carry);");
        if k > 0 {
            let _ = writeln!(out, "    sum{k} = add_pair(sum{k}, hi{});", k - 1);
        }
        let _ = writeln!(out, "    carry = sum{k}.y;");
    }
    out.push_str("    limbs[2u * t] = sum0.x;\n    limbs[2u * t + 1u] = sum1.x;\n");
    out.push_str("    limbs[2u * (n + t)] = sum2.x;\n    limbs[2u * (n + t) + 1u] = sum3.x;\n");
    out.push_str("    limbs[2u * (2u * n + t)] = sum4.x;\n    limbs[2u * (2u * n + t) + 1u] = sum5.x;\n}\n\n");
}

// The 60-bit tier's kernels (`gpu64.wgsl`), written out for each pipeline with no loop as the 30-bit
// tier's are. Each runs some of the steps of `steps64`, the CPU's own butterflies with the CPU's
// flags, so the device leaves the CPU's words however the steps are grouped: an outer stage's legs
// in a trip, a core's layers in a pass in registers or a tile in workgroup memory.

// A step's butterflies on the registers `legs` (a block's halves, quarters or eighths, in the CPU's
// order), on the roots of the block the point `at` (the first leg's) is in at depth `depth` of its
// core: forward the step, backward its transpose.
fn step_code64(out: &mut String, step: Step64, inv: bool, legs: &[String], at: &str, depth: &str) {
    let array = |legs: &[String]| format!("array<W, {}>({})", legs.len(), legs.join(", "));
    let take = |out: &mut String, legs: &[String]| {
        for (i, leg) in legs.iter().enumerate() {
            let _ = writeln!(out, "        {leg} = y[{i}];");
        }
    };
    out.push_str("    {\n");
    match step {
        Step64::Pass4 { fold } | Step64::Pass2 { fold } => {
            let _ = writeln!(out, "        let base = base_of({at});\n        let rel = rel_of({at}, {depth});");
            let call = match (step, inv) {
                (Step64::Pass4 { .. }, false) => format!("pass4_fwd({}, root(base + rel), root(base + 2u * rel), root(base + 2u * rel + 1u), {fold})", array(legs)),
                (Step64::Pass4 { .. }, true) => format!("pass4_bwd({}, root(base + rel), root(base + 2u * rel), root(base + 2u * rel + 1u))", array(legs)),
                (_, false) => format!("pass2_fwd({}, {}, root(base + rel), {fold})", legs[0], legs[1]),
                (_, true) => format!("pass2_bwd({}, {}, root(base + rel))", legs[0], legs[1]),
            };
            let _ = writeln!(out, "        let y = {call};");
            take(out, legs);
        }
        Step64::Pass4Unit { fold } => {
            let call = if inv { format!("pass4_bwd_unit({}, root(word(T0) + 3u))", array(legs)) } else { format!("pass4_fwd_unit({}, root(word(T0) + 3u), {fold})", array(legs)) };
            let _ = writeln!(out, "        let y = {call};");
            take(out, legs);
        }
        Step64::Pass2Unit { fold } => {
            let call = if inv { format!("pass2_bwd_unit({}, {})", legs[0], legs[1]) } else { format!("pass2_fwd_unit({}, {}, {fold})", legs[0], legs[1]) };
            let _ = writeln!(out, "        let y = {call};");
            take(out, legs);
        }
        // The top layer on four pairs of eighths, then the first half's two layers on roots of one
        // and the second half's on the layer of two's second block (`top8_fwd`); backward the
        // other way about.
        Step64::Top8 { fold } => {
            out.push_str("        let r3 = root(word(T0) + 3u);\n        let r6 = root(word(T0) + 6u);\n        let r7 = root(word(T0) + 7u);\n");
            let pairs = |out: &mut String| {
                for k in 0..4 {
                    let pair = [legs[k].clone(), legs[k + 4].clone()];
                    let call = if inv { format!("top2_bwd({}, {})", pair[0], pair[1]) } else { format!("top2_fwd({}, {}, {fold})", pair[0], pair[1]) };
                    let _ = writeln!(out, "        {{\n        let y = {call};");
                    take(out, &pair);
                    out.push_str("        }\n");
                }
            };
            let halves = |out: &mut String| {
                let (first, second) = (&legs[..4], &legs[4..]);
                let one = if inv { format!("pass4_bwd_unit({}, r3)", array(first)) } else { format!("pass4_fwd_unit({}, r3, false)", array(first)) };
                let two = if inv { format!("pass4_bwd({}, r3, r6, r7)", array(second)) } else { format!("pass4_fwd({}, r3, r6, r7, false)", array(second)) };
                for (call, half) in [(one, first), (two, second)] {
                    let _ = writeln!(out, "        {{\n        let y = {call};");
                    take(out, half);
                    out.push_str("        }\n");
                }
            };
            if inv {
                halves(out);
                pairs(out);
            } else {
                pairs(out);
                halves(out);
            }
        }
        Step64::Stage { .. } => unreachable!("a stage runs in a trip"),
    }
    out.push_str("    }\n");
}

// A pass's steps, top first, each with the pass's layer its lowest is (0 the pass's narrowest).
fn placed64(steps: &[Step64]) -> Vec<(Step64, u32)> {
    let mut top: u32 = steps.iter().map(|step| step.layers()).sum();
    steps
        .iter()
        .map(|&step| {
            top -= step.layers();
            (step, top)
        })
        .collect()
}

// A pass's steps on a thread's 2^`bits` registers (named by `reg`), the pass's layer e (from `e0`)
// at bit e - e0 of a register's index: each step's legs are the registers that differ only in its
// layers' bits, its roots those of the first leg's point (`at`). Forward from the top step, backward
// from the bottom one.
#[allow(clippy::too_many_arguments)]
fn steps_code64(out: &mut String, placed: &[(Step64, u32)], inv: bool, e0: u32, bits: u32, at: impl Fn(usize) -> String, depth: impl Fn(u32) -> String, reg: &impl Fn(usize) -> String) {
    let order: Vec<&(Step64, u32)> = if inv { placed.iter().rev().collect() } else { placed.iter().collect() };
    for &(step, low) in order {
        let (shift, l) = (low - e0, step.layers());
        for base in (0..1usize << bits).filter(|r| (r >> shift) & ((1 << l) - 1) == 0) {
            let legs: Vec<String> = (0..1usize << l).map(|k| reg(base | (k << shift))).collect();
            step_code64(out, step, inv, &legs, &at(base), &depth(low + l));
        }
    }
}

// A pass of the core in registers: thread g holds the 2^layers points at + i q of a block of q
// 2^layers points (q = 2^`LQ`), from one read to one write, and runs the pass's steps on them.
fn core_kernel64(out: &mut String, key: &Key64) {
    let placed = placed64(&key.steps);
    let layers: u32 = key.steps.iter().map(|step| step.layers()).sum();
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let g = index(id);\n    if (g >= word(COUNT)) {\n        return;\n    }\n");
    let _ = writeln!(out, "    let lq = word(LQ);\n    let q = 1u << lq;\n    let at = ((g >> lq) << (lq + {layers}u)) + (g & (q - 1u));\n    let d0 = word(K) - lq - {layers}u;");
    for i in 0..1usize << layers {
        let _ = writeln!(out, "    var v{i} = {};", load_code64(key, &format!("(at + {i}u * q)")));
    }
    // A step whose top layer is `top` (of the pass's, 0 the narrowest) is layers - top into it.
    steps_code64(out, &placed, key.inv, 0, layers, |r| format!("(at + {r}u * q)"), |top| format!("d0 + {}u", layers - top), &|r| format!("v{r}"));
    for i in 0..1usize << layers {
        let _ = writeln!(out, "    x[at + {i}u * q] = v{i};");
    }
    out.push_str("}\n\n");
}

// The words of a tile of 2^t points of the 60-bit tier in workgroup memory: one more each 16, so
// the threads of a contiguous pass's narrowest phase, which read words 2^regs apart, meet distinct
// banks.
const TILE_PAD64: u32 = 4;

fn tile_words64(t: u32) -> usize {
    padded_words(t, TILE_PAD64)
}

// A pass of the core a workgroup's tile at a time: the 2^t points of a tile (t = the threads' log
// and `regs`) in workgroup memory, its steps in phases of whole steps of at most `regs` layers, a
// thread holding 2^regs points of a phase in registers between one exchange and the next (a step of
// more, a whole transform's top three layers, holds 2^3 on half the threads or fewer). A strided
// pass (quarter q = 2^`LQ`, at least 2^a) takes 2^a adjacent columns of a block of q 2^layers
// points, its rows j + i q; a contiguous one (q = 1) whole blocks one after another. As the 30-bit
// tier's `tile_runs`, but for the steps.
fn tile_kernel64(out: &mut String, key: &Key64) {
    tile_head64(out, key, key.strided);
    registers64(out, key, &["v"]);
    let placed = placed64(&key.steps);
    let from = if key.load.is_some() { End64::Limbs } else { End64::Buffer("x") };
    tile_runs64(out, key, &placed, key.inv, key.strided, "v", from, End64::Buffer("x"));
    out.push_str("}\n\n");
}

// The pass on either side of a convolution's pointwise product, and the product, in one kernel
// (`Kernel64::TileMul`, or `TileSqr` for a square): the core's last forward pass, contiguous, on y's
// tile (at binding 3) and then on x's, x times y (or x by itself) where the last phase leaves them,
// and the same steps backward on x (`back`). The forward run's last phase and the backward run's
// first hold the same points in the same registers.
fn tile_mul_kernel64(out: &mut String, key: &Key64) {
    let pair = key.kernel == Kernel64::TileMul;
    if pair {
        out.push_str("@group(0) @binding(3) var<storage, read> ys: array<W>;\n\n");
    }
    tile_head64(out, key, false);
    registers64(out, key, if pair { &["v", "w"] } else { &["v"] });
    let (forward, back) = (placed64(&key.steps), placed64(&key.back));
    if pair {
        tile_runs64(out, key, &forward, false, false, "w", End64::Buffer("ys"), End64::Registers);
        // x's first phase writes where y's last one read.
        out.push_str("    workgroupBarrier();\n");
    }
    tile_runs64(out, key, &forward, false, false, "v", End64::Buffer("x"), End64::Registers);
    let bits = phases64(&forward, key.regs).last().map_or(key.regs, |phase| phase_bits64(phase, key.regs));
    for r in 0..1usize << bits {
        let _ = writeln!(out, "    v{r} = point(v{r}, {}{r});", if pair { "w" } else { "v" });
    }
    tile_runs64(out, key, &back, true, false, "v", End64::Registers, End64::Buffer("x"));
    out.push_str("}\n\n");
}

// Where a run of a tile's phases takes its points from and leaves them: a buffer of the kernel's,
// the registers the run before left them in (the run after takes them from there), or, to start, an
// operand's limbs (`load_slot`).
#[derive(Clone, Copy)]
enum End64 {
    Buffer(&'static str),
    Registers,
    Limbs,
}

// A tile kernel's head: the tile in workgroup memory, the entry point, the tile's place (`base`) and
// the depth of the pass's top in its core (`d0`).
fn tile_head64(out: &mut String, key: &Key64, strided: bool) {
    let group = key.group;
    let layers: u32 = key.steps.iter().map(|step| step.layers()).sum();
    let t = group.trailing_zeros() + key.regs;
    let a = if strided { t - layers } else { 0 };
    let _ = writeln!(out, "var<workgroup> tile: array<W, {}>;\n", tile_words64(t));
    let _ = writeln!(out, "@compute @workgroup_size({group})\nfn {}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{", key.entry());
    let _ = writeln!(out, "    let tau = wid.x + wid.y * (word(ROW) / {group}u);\n    if (tau * {group}u >= word(COUNT)) {{\n        return;\n    }}");
    if strided {
        let _ = writeln!(out, "    let lq = word(LQ);\n    let cb = lq - {a}u;\n    let base = ((tau & ((1u << cb) - 1u)) << {a}u) + ((tau >> cb) << (lq + {layers}u));");
    } else {
        let _ = writeln!(out, "    let lq = 0u;\n    let base = tau << {t}u;");
    }
    let _ = writeln!(out, "    let d0 = word(K) - lq - {layers}u;");
}

// A tile pass's phases from the top: runs of whole steps within `regs` layers, a longer step alone.
fn phases64(placed: &[(Step64, u32)], regs: u32) -> Vec<Vec<(Step64, u32)>> {
    let mut phases: Vec<Vec<(Step64, u32)>> = Vec::new();
    for &(step, low) in placed {
        match phases.last_mut() {
            Some(phase) if phase.iter().map(|(step, _)| step.layers()).sum::<u32>() + step.layers() <= regs => phase.push((step, low)),
            _ => phases.push(vec![(step, low)]),
        }
    }
    phases
}

// The bits of a tile a phase's thread holds in registers: its layers, or `regs` where they are fewer.
fn phase_bits64(phase: &[(Step64, u32)], regs: u32) -> u32 {
    phase.iter().map(|(step, _)| step.layers()).sum::<u32>().max(regs)
}

// A tile kernel's registers, `{v}0` up for each of `lanes`, as many as its widest phase holds.
fn registers64(out: &mut String, key: &Key64, lanes: &[&str]) {
    let most = [&key.steps, &key.back].into_iter().flat_map(|steps| phases64(&placed64(steps), key.regs)).map(|phase| phase_bits64(&phase, key.regs)).max().unwrap_or(key.regs);
    for r in 0..1usize << most.max(key.regs) {
        for v in lanes {
            let _ = writeln!(out, "    var {v}{r} = w_of(0u, 0u);");
        }
    }
}

// The phases of a tile pass on one operand's registers (`v`), forward from the top phase or
// backward from the bottom one, from `from` to `to`, exchanging through the tile between phases.
#[allow(clippy::too_many_arguments)]
fn tile_runs64(out: &mut String, key: &Key64, placed: &[(Step64, u32)], inv: bool, strided: bool, v: &str, from: End64, to: End64) {
    let (regs, group) = (key.regs, key.group);
    let layers: u32 = placed.iter().map(|(step, _)| step.layers()).sum();
    let t = group.trailing_zeros() + regs;
    let a = if strided { t - layers } else { 0 };
    let mut phases = phases64(placed, regs);
    if inv {
        phases.reverse();
    }
    for (f, phase) in phases.iter().enumerate() {
        let (first, last) = (f == 0, f + 1 == phases.len());
        let e0 = phase.last().map_or(0, |&(_, low)| low);
        let e1 = phase.first().map_or(0, |&(step, low)| low + step.layers());
        let bits = phase_bits64(phase, regs);
        let (held, threads) = phase_places(t, a, (e0, e1), bits);
        // A phase holding more than `regs` bits runs on the threads that have work in it.
        let active = 1u32 << threads.len();
        if active < group {
            let _ = writeln!(out, "    if (li < {active}u) {{");
        } else {
            out.push_str("    {\n");
        }
        phase_base(out, "    ", &threads, a, strided);
        for r in 0..1usize << bits {
            phase_point(out, "    ", r, &held, a, strided);
            match (first, from) {
                (true, End64::Buffer(buffer)) => {
                    let _ = writeln!(out, "    {v}{r} = {buffer}[at{r}];");
                }
                (true, End64::Limbs) => {
                    let _ = writeln!(out, "    {v}{r} = load_slot(at{r});");
                }
                (true, End64::Registers) => {}
                (false, _) => {
                    let _ = writeln!(out, "    {v}{r} = tile[u{r} + (u{r} >> {TILE_PAD64}u)];");
                }
            }
        }
        let rename = |r: usize| format!("{v}{r}");
        steps_code64(out, phase, inv, e0, bits, |r| format!("at{r}"), |top| format!("d0 + {}u", layers - top), &rename);
        for r in 0..1usize << bits {
            match (last, to) {
                (true, End64::Buffer(buffer)) => {
                    let _ = writeln!(out, "    {buffer}[at{r}] = {v}{r};");
                }
                (true, End64::Registers | End64::Limbs) => {}
                (false, _) => {
                    let _ = writeln!(out, "    tile[u{r} + (u{r} >> {TILE_PAD64}u)] = {v}{r};");
                }
            }
        }
        out.push_str("    }\n");
        if !last {
            out.push_str("    workgroupBarrier();\n");
        }
    }
}

// How the first step of a kernel that loads takes point `at`'s value: an operand's limb (`load_slot`),
// or the buffer's.
fn load_code64(key: &Key64, at: &str) -> String {
    match key.load {
        Some(_) => format!("load_slot({at})"),
        None => format!("x[{at}]"),
    }
}

// Slot s of a transform of `N` points takes limb (N - s) mod N of an operand's `LIMBS` (a word a
// limb, at binding 3, or at 2 as `tw` where `third` is false), brought under 4p or 2p (`loaded64`),
// or 0 past the operand: `load_slots`. A batch of a split transform's columns (`batch`) is sent the
// limbs of its slots from `SENT` on, in its slots' order (`Rows64::chunk`); under that a slot is 0
// but slot 0 where `FIRST` says it is in the batch, whose limb is `LIMB0`.
fn load_slot64(out: &mut String, two: bool, third: bool, batch: bool) {
    let ops = if third {
        out.push_str("@group(0) @binding(3) var<storage, read> ops: array<W>;\n\n");
        "ops"
    } else {
        "tw"
    };
    if batch {
        let _ = writeln!(
            out,
            "fn load_slot(s: u32) -> W {{\n    let sent = word({SENT64}u);\n    if (s >= sent) {{\n        return loaded({ops}[s - sent], {two});\n    }}\n    if (s == 0u && word({FIRST64}u) != 0u) {{\n        return loaded(cw({LIMB0_64}u), {two});\n    }}\n    return w_of(0u, 0u);\n}}\n"
        );
        return;
    }
    out.push_str("fn load_slot(s: u32) -> W {\n    let i = select(word(N) - s, 0u, s == 0u);\n");
    let _ = writeln!(out, "    if (i < word(LIMBS)) {{\n        return loaded({ops}[i], {two});\n    }}\n    return w_of(0u, 0u);\n}}\n");
}

// A kernel a thread a point: the pointwise product of x and y (`tw`'s binding), x squared, or an
// operand's limbs loaded (`load_slot`).
fn point_kernel64(out: &mut String, key: &Key64) {
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= word(COUNT)) {\n        return;\n    }\n");
    out.push_str(match key.kernel {
        Kernel64::Pointwise => "    x[i] = point(x[i], tw[i]);\n",
        Kernel64::Square => "    let v = x[i];\n    x[i] = point(v, v);\n",
        _ => "    x[i] = load_slot(i);\n",
    });
    out.push_str("}\n\n");
}

// A trip over consecutive outer stages: thread j of block b (of the blocks above the trip's first
// stage, on the grid's z) holds the points b `LEN` + j + m `LEG` (m under the stages' product,
// `LEG` = `LEN` over it) and runs each stage's butterflies on them, forward the outermost first.
// Sub-block s of a stage (of those the trip's earlier stages leave in b) is block b B + s of its
// level, B their count, and its legs are twisted by that block's roots in the stage's level of the
// twist table (`offsets`); the whole transform's stages (`unit`) are not twisted.
fn trip_kernel64(out: &mut String, key: &Key64) {
    let radices: Vec<usize> = key.steps.iter().map(|step| step.radix().expect("a trip's steps are stages") as usize).collect();
    let points: usize = radices.iter().product();
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let j = index(id);\n    if (j >= word(COUNT)) {\n        return;\n    }\n    let b = id.z;\n");
    out.push_str("    let leg = word(LEG);\n    let at = b * word(LEN) + j;\n");
    for m in 0..points {
        let _ = writeln!(out, "    var v{m} = {};", load_code64(key, &format!("(at + {m}u * leg)")));
    }
    let order: Vec<usize> = if key.inv { (0..radices.len()).rev().collect() } else { (0..radices.len()).collect() };
    for s in order {
        let (radix, step, offset) = (radices[s], key.steps[s], key.offsets[s]);
        let Step64::Stage { fold, unit, .. } = step else { unreachable!() };
        let blocks: usize = radices[..s].iter().product();
        let (wide, d) = (points / blocks, points / blocks / radix);
        for sub in 0..blocks {
            out.push_str("    {\n");
            let twist = |l: usize| if unit { "croot(W3)".to_string() } else { format!("root({offset}u + (b * {blocks}u + {sub}u) * {}u + {}u)", radix - 1, l - 1) };
            for l in 1..radix {
                let _ = writeln!(out, "        let t{l} = {};", twist(l));
            }
            for i in 0..d {
                let legs: Vec<String> = (0..radix).map(|l| format!("v{}", sub * wide + l * d + i)).collect();
                let call = match (radix, key.inv) {
                    (3, false) => format!("stage3_fwd({}, {}, {}, t1, t2, {fold}, {unit})", legs[0], legs[1], legs[2]),
                    (3, true) => format!("stage3_bwd({}, {}, {}, t1, t2, {unit})", legs[0], legs[1], legs[2]),
                    (5, false) => format!("stage5_fwd(array<W, 5>({}), array<Root, 4>(t1, t2, t3, t4), {fold}, {unit})", legs.join(", ")),
                    (5, true) => format!("stage5_bwd(array<W, 5>({}), array<Root, 4>(t1, t2, t3, t4), {unit})", legs.join(", ")),
                    (_, false) => format!("stage7_fwd(array<W, 7>({}), {fold}, {unit})", legs.join(", ")),
                    (_, true) => format!("stage7_bwd(array<W, 7>({}))", legs.join(", ")),
                };
                let _ = writeln!(out, "        {{\n        let y = {call};");
                for (k, leg) in legs.iter().enumerate() {
                    let _ = writeln!(out, "        {leg} = y[{k}];");
                }
                out.push_str("        }\n");
            }
            out.push_str("    }\n");
        }
    }
    for m in 0..points {
        let _ = writeln!(out, "    x[at + {m}u * leg] = v{m};");
    }
    out.push_str("}\n\n");
}

// Coefficient t's three limbs from the three primes' residues (`tw`'s binding, then 3 and 4, each
// from its place 3), any words: Garner's digits multiplied out, lazy until each is brought under its prime, then the
// digits times the products of the primes before them, summed with their carries
// (`ScaledCrt64::digits` and `assemble`). The limbs out are lo, mid and hi, `LEN` each, one after
// another. Its numbers (`crt_words64`) are its own from 16.
fn crt_kernel64(out: &mut String, key: &Key64) {
    out.push_str("@group(0) @binding(3) var<storage, read> r1: array<W>;\n@group(0) @binding(4) var<storage, read> r2: array<W>;\n\n");
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str(
        "    let t = index(id);
    if (t >= word(COUNT)) {
        return;
    }
    let len = word(2u);
    let at = word(3u) + t;
    let p0 = cw(16u);
    let p1 = cw(18u);
    let p2 = cw(20u);
    let h0 = word(22u);
    let h1 = word(23u);
    let h2 = word(24u);
    let x0 = under(shoup(tw[at], croot(32u), h0), p0);
    var x1 = sub(add(shoup(r1[at], croot(40u), h1), cw(26u)), shoup(x0, croot(36u), h1));
    x1 = under(under(x1, cw(26u)), p1);
    var x2 = add(shoup(r2[at], croot(52u), h2), cw(30u));
    x2 = sub(sub(x2, shoup(x0, croot(44u), h2)), shoup(x1, croot(48u), h2));
    x2 = under(under(under(x2, cw(30u)), cw(28u)), p2);
    // x0 + x1 p0 under 2^120, and x2 (p0 p1) under 2^180, by their 64-bit words.
    let low = add(mul_lo_p(x1, h0), x0);
    let high = add(mul_hi_p(x1, h0), w_of(u32(less(low, x0)), 0u));
    let top0 = mul_lo(x2, cw(56u));
    let top1 = mul_hi(x2, cw(56u));
    let top2 = mul_lo(x2, cw(58u));
    let top3 = mul_hi(x2, cw(58u));
    let c0 = add(low, top0);
    let s1 = add(high, w_of(u32(less(c0, low)), 0u));
    let s2 = add(s1, top1);
    let c1 = add(s2, top2);
    let carry = u32(less(s1, high)) + u32(less(s2, s1)) + u32(less(c1, s2));
    x[t] = c0;
    x[len + t] = c1;
    x[2u * len + t] = add(top3, w_of(carry, 0u));
}

",
    );
}

// A table's core roots on the device (`Kernel64::Roots`, `TableSpec64`): entry e of the `COUNT`
// from root `T0` of the table is root i = e mod 2^`CS` of block e >> `CS`'s core table, which is the
// first root of i's layer (the block's twist at that depth, from root `CS` of `tw`) times the step
// of each bit of i under the layer's (`tw`'s first `CS` roots), each product brought under p, as
// `fill_core64` makes it. So the residues are the CPU's table's, and their second words too.
fn roots_kernel64(out: &mut String, key: &Key64) {
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str(
        "    let e = index(id);
    if (e >= word(COUNT)) {
        return;
    }
    let cs = word(CS);
    let i = e & ((1u << cs) - 1u);
    var w = w_of(0u, 0u);
    if (i != 0u) {
        let d = firstLeadingBit(i);
        w = tw[2u * (cs + (e >> cs) * cs + d)];
        var rest = i ^ (1u << d);
        loop {
            if (rest == 0u) {
                break;
            }
            w = under(mulr(w, root(countTrailingZeros(rest))), cw(P));
            rest = rest & (rest - 1u);
        }
    }
    let at = 2u * (word(T0) + e);
    x[at] = w;
    x[at + 1u] = second(w);
}

",
    );
}

// The CRT's numbers (`crt_kernel64`): at 2 the coefficients and at 3 where they start in the
// residues, from 16 the three primes and their high
// halves, 2 p1, 2 p2 and 4 p2, the six k[j][i] with their second words, and p0 p1.
fn crt_words64(len: usize, at: usize, crt: &ScaledCrt64) -> [u32; WORDS64] {
    let mut words = [0u32; WORDS64];
    let p = NTT_PRIMES64;
    words[2] = len as u32;
    words[3] = at as u32;
    for (j, &p) in p.iter().enumerate() {
        put64(&mut words, 16 + 2 * j, p);
        words[22 + j] = (p >> 32) as u32;
    }
    put64(&mut words, 26, 2 * p[1]);
    put64(&mut words, 28, 2 * p[2]);
    put64(&mut words, 30, 4 * p[2]);
    let (k, two) = crt.parts();
    for (at, (j, i)) in [(32, (0, 0)), (36, (1, 0)), (40, (1, 1)), (44, (2, 0)), (48, (2, 1)), (52, (2, 2))] {
        put_root64(&mut words, at, k[j][i]);
    }
    put64(&mut words, 56, two.0);
    put64(&mut words, 58, two.1);
    words
}

// A 60-bit core's passes from the widest, for its steps (forward's, top first) over the top layers of
// a core of 2^k points whose last `below0` layers they leave (a batch of a transform's columns):
// each pass a run of whole steps with its layers, the layers under it, and None for a pass in
// registers or Some(strided) for one a tile at a time. Where a block holds a tile (2^t points) and
// the tile fits the device's workgroup memory, a pass strides over at least `columns` columns and
// takes at most t less their log layers, and the last, where nothing lies under it, is contiguous
// and takes at most t: the fewest passes, the strided ones with their layers spread as evenly as
// whole steps let. Elsewhere passes in registers of at most `regs` layers (a longer step alone).
//
// Of the schedules with the fewest passes, the last pass keeps the fewest layers: it is the one
// bound by its arithmetic (it is the fused product's, which runs each layer three times), where a
// strided pass waits on memory and takes more layers for little.
pub(crate) type Passes64 = Vec<(std::ops::Range<usize>, u32, u32, Option<bool>)>;

// How a view's steps run on the device (`Job::schedule64`): its trips over the outer stages, the
// count of those, and the core's passes.
struct Schedule64 {
    trips: Vec<std::ops::Range<usize>>,
    stages: usize,
    passes: Passes64,
}

impl Schedule64 {
    // The steps of the core's last pass where it is a contiguous tile pass, which the pointwise
    // product fuses with (`tile_mul_kernel64`).
    fn fused(&self) -> Option<std::ops::Range<usize>> {
        self.passes.last().filter(|pass| pass.3 == Some(false)).map(|pass| pass.0.clone())
    }
}

// The outer stages at the front of a transform's steps.
fn stages64(steps: &[Step64]) -> usize {
    steps.iter().take_while(|step| step.radix().is_some()).count()
}

fn schedule64(steps: &[Step64], below0: u32, regs: u32, group: u32, columns: u32, storage: u32) -> Passes64 {
    let layers: Vec<u32> = steps.iter().map(|step| step.layers()).collect();
    let k = layers.iter().sum::<u32>() + below0;
    let t = group.trailing_zeros() + regs;
    let wide = t.saturating_sub(columns.trailing_zeros()).max(1);
    let tiles = group > 1 && k >= t && 8 * tile_words64(t) as u64 <= storage as u64;
    // The last pass at its most: the bottom steps within t layers, where nothing lies under them.
    let mut end = steps.len();
    if tiles && below0 == 0 {
        let mut sum = 0;
        while end > 0 && sum + layers[end - 1] <= t {
            sum += layers[end - 1];
            end -= 1;
        }
    }
    let shape = |end: usize| passes_to64(&layers, end, k, t, wide, regs, tiles);
    let registers = |passes: &Passes64| passes.iter().filter(|pass| pass.3.is_none()).count();
    let mut best = shape(end);
    if end < steps.len() {
        for end in end + 1..steps.len() {
            let passes = shape(end);
            if (passes.len(), registers(&passes)) <= (best.len(), registers(&best)) {
                best = passes;
            }
        }
    }
    best
}

// How many passes the greedy cut of `layers` into runs of at most `cap` takes: the fewest there are.
fn runs64(layers: &[u32], cap: u32) -> usize {
    let (mut count, mut sum) = (0, cap);
    for &l in layers {
        if sum + l > cap {
            count += 1;
            sum = 0;
        }
        sum += l;
    }
    count
}

// `schedule64`'s passes with the last pass from step `end` (none where `end` is every step).
fn passes_to64(layers: &[u32], end: usize, k: u32, t: u32, wide: u32, regs: u32, tiles: bool) -> Passes64 {
    // From the top: a strided tile pass where its step fits one and its block holds a tile (the
    // layers from its top down are at least t), in registers otherwise.
    let (mut passes, mut at, mut below) = (Vec::new(), 0, k);
    while at < end {
        if tiles && layers[at] <= wide && below >= t {
            // As many as the strided passes left need, spread evenly: the least cap that cuts
            // them into that many.
            let mut i = at;
            while i < end && layers[i] <= wide {
                i += 1;
            }
            let count = runs64(&layers[at..i], wide);
            let rest: u32 = layers[at..i].iter().sum();
            let cap = (rest.div_ceil(count as u32).max(layers[at])..wide).find(|&cap| runs64(&layers[at..i], cap) == count).unwrap_or(wide);
            let (mut stop, mut sum) = (at, 0);
            while stop < end && layers[stop] <= wide && sum + layers[stop] <= cap {
                sum += layers[stop];
                stop += 1;
            }
            below -= sum;
            passes.push((at..stop, sum, below, Some(true)));
            at = stop;
        } else {
            let (mut stop, mut sum) = (at, 0);
            while stop < end && (stop == at || sum + layers[stop] <= regs) {
                sum += layers[stop];
                stop += 1;
            }
            below -= sum;
            passes.push((at..stop, sum, below, None));
            at = stop;
        }
    }
    if end < layers.len() {
        passes.push((end..layers.len(), below, 0, Some(false)));
    }
    passes
}

// What a job runs of a 60-bit transform (`Job::run64`): some of its steps, in the forward network's
// order with the flags of the direction they run in, on a buffer of `points` points whose blocks
// are cores of 2^k (which the steps' core layers are the top of), on `table`. The whole transform,
// a batch of its columns (the top levels of a transform of shorter rows) and a row (a block at its
// depth, as a transform of its own on its own table) are views.
struct View64<'a> {
    steps: &'a [Step64],
    points: usize,
    k: u32,
    table: &'a Table64,
}

/// Why the device did not run something; a product it declines runs on the CPU, and the tests
/// print the reason.
#[derive(Debug)]
pub(crate) struct Declined {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) reason: String,
    // Too large for the device as it was held (out of its memory, or past a limit on a buffer or a
    // grid), which a smaller way of holding it answers (`product64`). Anything else is a fault.
    too_large: bool,
}

fn declined(why: impl Into<String>) -> Declined {
    Declined { reason: why.into(), too_large: false }
}

fn too_large(why: impl Into<String>) -> Declined {
    Declined { reason: why.into(), too_large: true }
}

// An error of the device's, with what it says of itself.
fn described(error: wgpu::Error) -> Declined {
    match error {
        wgpu::Error::OutOfMemory { .. } => too_large("the device is out of memory"),
        wgpu::Error::Validation { description, .. } | wgpu::Error::Internal { description, .. } => declined(description),
    }
}

// A kernel, by its entry point (`gpu.wgsl`'s, or one written for its pipeline).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kernel {
    Load,
    CoreFwd,
    CoreBwd,
    TileFwd,
    TileBwd,
    TileMul,
    TileSqr,
    TripFwd,
    TripBwd,
    Pointwise,
    Square,
    Crt,
    #[cfg(test)]
    Probe,
}

impl Kernel {
    fn entry(self) -> &'static str {
        match self {
            Kernel::Load => "load",
            Kernel::CoreFwd => "core_fwd",
            Kernel::CoreBwd => "core_bwd",
            Kernel::TileFwd => "tile_fwd",
            Kernel::TileBwd => "tile_bwd",
            Kernel::TileMul => "tile_mul",
            Kernel::TileSqr => "tile_sqr",
            Kernel::TripFwd => "trip_fwd",
            Kernel::TripBwd => "trip_bwd",
            Kernel::Pointwise => "pointwise",
            Kernel::Square => "square",
            Kernel::Crt => "crt_limbs",
            #[cfg(test)]
            Kernel::Probe => "probe",
        }
    }

}

// What each pipeline binds after its numbers at 0, from binding 1 in order, `w` for a buffer it writes
// and `r` for one it reads: what the bind group layouts are made from (`Key::access`). The CRT's are
// its own, `CRT_ACCESS`.
const ACCESS: [&str; 8] = ["wr", "w", "wrr", "wrrr", "wrrrr", "wrw", "wrwrr", "wrrrwrr"];
const CRT_ACCESS: &str = "crt";

// A pipeline: a kernel, what its code is written for (a core pass's layers, a tile's layers in
// registers and its shape, a trip's odd part, the CRT's primes), the threads a workgroup, and
// whether its products are 64-bit.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    kernel: Kernel,
    layers: u32,
    regs: u32,
    strided: bool,
    odd: u32,
    // Whether the pass, a transform's first, loads an operand's limbs (`load_slot`).
    load: bool,
    // Whether it is both operands' forward pass of a product at once.
    pair: bool,
    primes: u32,
    group: u32,
    wide: bool,
}

impl Key {
    // What the pipeline binds (`ACCESS`): the points, then a table or the second operand's spectrum
    // or a stage's tables, then a pair's second operand's points, then the operands' limbs where the
    // pass loads them.
    fn access(&self) -> &'static str {
        match (self.kernel, self.load, self.pair) {
            (Kernel::Crt, ..) => CRT_ACCESS,
            (Kernel::Square, ..) => "w",
            (Kernel::TileMul, ..) | (Kernel::TileFwd, true, false) => "wrr",
            (Kernel::TripFwd | Kernel::TripBwd, false, _) => "wrrr",
            (Kernel::TripFwd, true, false) => "wrrrr",
            (Kernel::TileFwd, false, true) => "wrw",
            (Kernel::TileFwd, true, true) => "wrwrr",
            (Kernel::TripFwd, true, true) => "wrrrwrr",
            _ => "wr",
        }
    }

    // A tile pass's tile: its points' log (the threads' and `regs`), and the bits of its columns
    // (a strided pass's; 0 for a contiguous one).
    fn tile(&self) -> (u32, u32) {
        let t = self.group.trailing_zeros() + self.regs;
        (t, if self.strided { t - self.layers } else { 0 })
    }

    fn entry(&self) -> String {
        match self.kernel {
            Kernel::CoreFwd | Kernel::CoreBwd => format!("{}{}", self.kernel.entry(), self.layers),
            Kernel::TileFwd | Kernel::TileBwd => format!("{}{}{}_{}{}_{}", self.kernel.entry(), if self.load { "_load" } else { "" }, if self.pair { "_pair" } else { "" }, if self.strided { "s" } else { "c" }, self.layers, self.regs),
            Kernel::TileMul | Kernel::TileSqr => format!("{}{}_{}", self.kernel.entry(), self.layers, self.regs),
            Kernel::TripFwd | Kernel::TripBwd => format!("{}{}{}{}", self.kernel.entry(), if self.load { "_load" } else { "" }, if self.pair { "_pair" } else { "" }, self.odd),
            Kernel::Crt => format!("{}{}", self.kernel.entry(), self.primes),
            _ => self.kernel.entry().to_string(),
        }
    }
}

// A pipeline of either tier.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Pipe {
    Pool(Key),
    Wide(Key64),
}

impl Pipe {
    fn group(&self) -> u32 {
        match self {
            Pipe::Pool(key) => key.group,
            Pipe::Wide(key) => key.group,
        }
    }

    fn entry(&self) -> String {
        match self {
            Pipe::Pool(key) => key.entry(),
            Pipe::Wide(key) => key.entry(),
        }
    }

    fn access(&self) -> &'static str {
        match self {
            Pipe::Pool(key) => key.access(),
            Pipe::Wide(key) => key.access(),
        }
    }

    // The module the pipeline is made from.
    fn source(&self) -> String {
        match self {
            Pipe::Pool(key) => Gpu::source(key),
            Pipe::Wide(key) => key.source(),
        }
    }
}

// A 60-bit kernel, by its entry point.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kernel64 {
    // A trip over outer stages, a pass of the core in registers, a pass of the core a tile at a time.
    Trip,
    Core,
    Tile,
    // A convolution's last forward pass, pointwise product and first backward pass in one, of two
    // operands or a square's one.
    TileMul,
    TileSqr,
    // The pointwise product alone, of two spectra or of one with itself.
    Pointwise,
    Square,
    // An operand's limbs into its points, where no first pass takes them.
    Load,
    // Every coefficient's three limbs from the three primes' residues.
    Crt,
    // A table's core roots, from a twist a block and depth (`roots_kernel64`).
    Roots,
    #[cfg(test)]
    Probe,
}

// A 60-bit pipeline: its kernel, whether its words are the device's 64-bit integers or pairs, the
// threads a workgroup, and what its code is written for: the steps it runs (in the forward
// network's order, with the flags of the direction it runs them in), a tile pass's registers
// between exchanges and whether it strides, a trip's stages' places in the twist table, and whether
// its first step loads an operand's limbs (Some(true) under 2p, a mixed size, Some(false) under 4p).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Key64 {
    kernel: Kernel64,
    native: bool,
    group: u32,
    steps: Vec<Step64>,
    // A fused pass's steps backward, with that direction's flags.
    back: Vec<Step64>,
    inv: bool,
    regs: u32,
    strided: bool,
    offsets: Vec<u32>,
    load: Option<bool>,
    // Whether what it loads is a batch's of a split transform's columns (`Rows64::chunk`).
    batch: bool,
}

impl Key64 {
    // What it binds after its numbers (`ACCESS`): the points and the table, then the operand's limbs
    // where it loads them.
    fn access(&self) -> &'static str {
        match (self.kernel, self.load) {
            (Kernel64::Trip | Kernel64::Core | Kernel64::Tile, None) => "wr",
            (Kernel64::Trip | Kernel64::Core | Kernel64::Tile, Some(_)) => "wrr",
            // x and the table, and y's points.
            (Kernel64::TileMul, _) => "wrr",
            (Kernel64::TileSqr, _) => "wr",
            // x, and y's points or the limbs as the second binding.
            (Kernel64::Pointwise | Kernel64::Load, _) => "wr",
            (Kernel64::Square, _) => "w",
            // The limbs out, then each prime's residues.
            (Kernel64::Crt, _) => "wrrr",
            // The table, and the steps and twists it is made from.
            (Kernel64::Roots, _) => "wr",
            #[cfg(test)]
            (Kernel64::Probe, _) => "wr",
        }
    }

    // Each pipeline is a module of its own, so its entry point's name need only say what it is.
    fn entry(&self) -> String {
        match self.kernel {
            Kernel64::Trip => "trip64",
            Kernel64::Core => "core64",
            Kernel64::Tile => "tile64",
            Kernel64::TileMul => "tile_mul64",
            Kernel64::TileSqr => "tile_sqr64",
            Kernel64::Pointwise => "pointwise64",
            Kernel64::Square => "square64",
            Kernel64::Load => "load64",
            Kernel64::Crt => "crt64",
            Kernel64::Roots => "roots64",
            #[cfg(test)]
            Kernel64::Probe => "probe",
        }
        .to_string()
    }

    // Its module: the word's form, the tier's steps, the host's `settled`, and the kernel written
    // for the pipeline.
    fn source(&self) -> String {
        let mut text = format!("{}\n{SHADER64}\n{SETTLED64}\n", word64(self.native));
        if let Some(two) = self.load {
            // The load alone takes the limbs as its second binding; a first pass that loads, as its third.
            load_slot64(&mut text, two, self.kernel != Kernel64::Load, self.batch);
        }
        match self.kernel {
            Kernel64::Trip => trip_kernel64(&mut text, self),
            Kernel64::Core => core_kernel64(&mut text, self),
            Kernel64::Tile => tile_kernel64(&mut text, self),
            Kernel64::TileMul | Kernel64::TileSqr => tile_mul_kernel64(&mut text, self),
            Kernel64::Pointwise | Kernel64::Square | Kernel64::Load => point_kernel64(&mut text, self),
            Kernel64::Crt => crt_kernel64(&mut text, self),
            Kernel64::Roots => roots_kernel64(&mut text, self),
            #[cfg(test)]
            Kernel64::Probe => {}
        }
        text
    }
}

// The words of a 60-bit dispatch's numbers (`gpu64.wgsl`'s `pr`): its own at [0, 16), its count
// and row at 0 and 1 (`Job::push`), then its prime's constants.
const WORDS64: usize = 96;
#[cfg(test)]
const OP64: usize = 2;
// A transform's own words (`gpu64.wgsl`'s `K` to `LIMBS`): its core's log, a pass's quarter's log,
// where the core tables start and their stride's log, a trip's legs and blocks, its points, and an
// operand's limbs. The CRT's coefficients and where they start are at 2 and 3 (`crt_words64`).
const K64: usize = 3;
const LQ64: usize = 4;
const T0_64: usize = 5;
const CS64: usize = 6;
const LEG64: usize = 7;
const LEN64: usize = 8;
const N64: usize = 9;
const LIMBS64: usize = 10;
// A batch's load's (`load_slot64`): the first of its slots it is sent limbs for, whether slot 0 is
// in it and not sent, and that slot's limb.
const SENT64: usize = 11;
const FIRST64: usize = 12;
const LIMB0_64: usize = 13;

// A word into a dispatch's numbers at `at`, low half first.
fn put64(words: &mut [u32], at: usize, v: u64) {
    words[at] = v as u32;
    words[at + 1] = (v >> 32) as u32;
}

// A root and its second word at `at`.
fn put_root64(words: &mut [u32], at: usize, [w, q]: [u64; 2]) {
    put64(words, at, w);
    put64(words, at + 2, q);
}

// A 60-bit prime's constants at their places in a dispatch's numbers (`gpu64.wgsl`'s `P` to `K7`):
// p and its multiples, p's inverse mod 2^64, p's high half (p is 1 mod 2^32), floor(2^72 / p), the
// primitive cube root, `K5`, `K7` and floor(2^123 / p).
fn prime_words64<Q: NTTPrime64>() -> [u32; WORDS64] {
    let mut words = [0u32; WORDS64];
    let p = Q::P;
    for (at, k) in [(16, 1), (18, 2), (20, 4), (22, 6), (24, 8), (26, 16)] {
        put64(&mut words, at, k * p);
    }
    put64(&mut words, 28, Q::P_INV);
    debug_assert!(p as u32 == 1 && Q::M52 < 1 << 32);
    words[30] = (p >> 32) as u32;
    words[31] = Q::M52 as u32;
    put_root64(&mut words, 32, Q::W135[45]);
    for (i, &k) in Q::K5.iter().enumerate() {
        put_root64(&mut words, 36 + 4 * i, k);
    }
    for (i, &k) in Q::K7.iter().enumerate() {
        put_root64(&mut words, 56 + 4 * i, k);
    }
    put64(&mut words, 88, Q::F);
    words
}

// What a pass binds: its numbers (`words` of the uniforms at binding `at`), then each buffer with
// the bytes of it the pass reads or writes, from binding `at + 1` in order, as `access` says.
struct Binds {
    access: &'static str,
    at: u32,
    words: usize,
    bounds: Vec<Bound>,
}

type Bound = (wgpu::Buffer, u64);

// One dispatch: its pipeline, what it binds, where its numbers are in the uniforms, and its grid.
struct Step {
    key: Pipe,
    binds: usize,
    offset: u32,
    grid: [u32; 3],
}

// The process's device, and what it has built.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    limits: wgpu::Limits,
    // Whether the device was made with 64-bit integers in its shaders.
    int64: bool,
    // Why the shader did not compile, where it did not: every product is then declined with it.
    broken: Option<String>,
    // The same for the 60-bit tier's, its pairs' form and its native one.
    broken64: [Option<String>; 2],
    // Errors no scope caught (a lost device): the product they come in is declined.
    stray: Arc<Mutex<Option<Declined>>>,
    // Whether the device shares the host's memory, where the limbs out are mapped where the CRT
    // wrote them rather than copied to a buffer that can be.
    shared: bool,
    // Each `ACCESS` (and `CRT_ACCESS`)'s bind group layout and pipeline layout.
    layouts: HashMap<&'static str, (wgpu::BindGroupLayout, wgpu::PipelineLayout)>,
    // The bytes between two dispatches' numbers in the uniforms.
    stride: u64,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    pipelines: HashMap<Pipe, wgpu::ComputePipeline>,
    tables: [Tables; NTT_POOL_CNT],
    // Each 60-bit prime's, by odd part.
    tables64: [HashMap<usize, Table64>; 3],
    // A whole transform's tables where they are not kept (`Mode64::OneTable`).
    table64: Option<wgpu::Buffer>,
    // A split 60-bit product's (`Rows64`): each prime's column table, the row tables, out of core a
    // row of x and of y; for each of two sets in flight, a batch of each prime's columns, the limbs a
    // batch loads and a batch's limbs out.
    column_tables64: [Option<wgpu::Buffer>; 3],
    row_tables64: [Option<wgpu::Buffer>; 2],
    // The steps and twists a table is made from on the device (`TableSpec64`), a row's for each of
    // the two in flight out of core.
    aux64: Option<wgpu::Buffer>,
    row_aux64: [Option<wgpu::Buffer>; 2],
    row64: [Option<wgpu::Buffer>; 4],
    batches64: [Option<wgpu::Buffer>; 6],
    chunks64: [Option<wgpu::Buffer>; 2],
    batch_out64: [Option<wgpu::Buffer>; 2],
    // Out of core the mappable copies of what comes back, a set each.
    staging64: [Option<wgpu::Buffer>; 2],
    // The operands' limbs, each prime's result, the second operand's points (one prime's at a time),
    // the limbs out, and their copy to map where the limbs out cannot be mapped themselves.
    limbs: [Option<wgpu::Buffer>; 2],
    points: [Option<wgpu::Buffer>; NTT_MAX_PRIMES],
    second: Option<wgpu::Buffer>,
    out: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    uniforms: Option<wgpu::Buffer>,
}

// A prime's tables on the device, each its w then their second words (Shoup's): the core as far as
// any transform has needed it, and every outer stage one has run.
#[derive(Default)]
struct Tables {
    core: Option<(wgpu::Buffer, usize)>,
    stages: Vec<((usize, usize), wgpu::Buffer)>,
}

// A 60-bit prime's tables on the device for one odd part: the stages' twists (`stage_twists64`, each
// level from its place in `levels`), then the odd blocks' core tables, block b's 2^cs roots from t0 +
// b 2^cs (`base_of`), each from the process's cache. A core shorter than 2^cs reads the front of
// each.
#[derive(Clone)]
struct Table64 {
    buffer: wgpu::Buffer,
    t0: usize,
    cs: u32,
    levels: Vec<usize>,
}

// A transform's tables: the core's and its length, and each outer stage's radix, length and table,
// outermost first.
struct Have {
    core: Option<(wgpu::Buffer, usize)>,
    outer: Vec<(usize, usize, wgpu::Buffer)>,
}

// An outer stage's table, bound: its w and their second words, a leg's of each leg but one.
fn stage_bound((radix, len, table): &(usize, usize, wgpu::Buffer)) -> Bound {
    (table.clone(), 8 * legs(*radix, *len) as u64)
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

fn gpu() -> Option<&'static Gpu> {
    GPU.get_or_init(open).as_ref()
}

/// The device's adapter and backend, where there is one: what the tests and the tuner say they
/// ran on (`dev::gpu_adapter`).
pub fn adapter() -> Option<&'static str> {
    gpu().map(|gpu| gpu.name.as_str())
}

// The high-performance adapter, with every limit it has: the default limits stop a binding at 128
// MiB, which the top of the tier passes.
fn open() -> Option<Gpu> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
    let adapter = pollster::block_on(instance.request_adapter(&options)).ok()?;
    let limits = adapter.limits();
    let info = adapter.get_info();
    // A buffer the kernels write and the host maps is a feature, and worth it only where the two
    // share memory: elsewhere the host would read it across the bus.
    let mappable = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    let shared = info.device_type == wgpu::DeviceType::IntegratedGpu && adapter.features().contains(mappable);
    let int64 = adapter.features().contains(wgpu::Features::SHADER_INT64);
    let mut required_features = if shared { mappable } else { wgpu::Features::empty() };
    if int64 {
        required_features |= wgpu::Features::SHADER_INT64;
    }
    let desc = wgpu::DeviceDescriptor { label: Some("bigbits-ntt"), required_features, required_limits: limits.clone(), ..Default::default() };
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).ok()?;
    let name = format!("{} ({:?})", info.name, info.backend);

    let stray = Arc::new(Mutex::new(None));
    let noted = Arc::clone(&stray);
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        *noted.lock().unwrap_or_else(|e| e.into_inner()) = Some(described(error));
    }));

    // `gpu.wgsl` as every pipeline's module starts. A kernel written for a pipeline that does not
    // compile declines the products that ask for it, by the error scope it is made in.
    let compiled = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let source = format!("{SHADER}\n{MUL32_HALVES}");
    let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let broken = pollster::block_on(compiled.pop()).map(|error| format!("gpu.wgsl does not compile: {error}"));
    // The 60-bit tier's the same way, in each form of its word the device can take.
    let compile64 = |library: &str, form: &str| {
        let compiled = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let source = format!("{library}\n{SHADER64}\n{SETTLED64}\n");
        let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu64.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        pollster::block_on(compiled.pop()).map(|error| format!("gpu64.wgsl does not compile with {form}: {error}"))
    };
    let broken64 = [compile64(&word64(false), "pairs of 32-bit words"), if int64 { compile64(&word64(true), "64-bit integers") } else { None }];

    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: ty == wgpu::BufferBindingType::Uniform, min_binding_size: None },
        count: None,
    };
    let (uniform, read, write) = (
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    );
    let layout = |entries: Vec<wgpu::BindGroupLayoutEntry>| {
        let bind = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bind)], immediate_size: 0 });
        (bind, pipeline)
    };
    let mut layouts: HashMap<&'static str, _> = ACCESS
        .iter()
        .map(|&access| {
            let after = access.bytes().zip(1..).map(|(kind, at)| entry(at, if kind == b'w' { write } else { read }));
            (access, layout(std::iter::once(entry(0, uniform)).chain(after).collect()))
        })
        .collect();
    layouts.insert(CRT_ACCESS, layout(std::iter::once(entry(8, uniform)).chain((9..15).map(|at| entry(at, read))).chain([entry(15, write)]).collect()));
    let align = limits.min_uniform_buffer_offset_alignment.max(4) as u64;
    let stride = (4 * CRT_WORDS.max(WORDS64) as u64).div_ceil(align) * align;
    Some(Gpu { device, queue, name, limits, int64, broken, broken64, stray, shared, layouts, stride, state: Mutex::new(State::default()) })
}

// The words of a dispatch's `Params` and of the CRT's `Crt` (`gpu.wgsl`): where `Job::push` puts a
// dispatch's count and row in a `Params`, and where a loading pass's operands' limb counts go.
const PARAM_WORDS: usize = 24;
const CRT_WORDS: usize = 84;
const COUNT: usize = 16;
const LIMBS: usize = 20;

// A buffer the kernels read and write, which the host writes and copies out of.
const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

// A prime's constants as the kernels take them, each multiplier with its second word for Shoup's
// multiply (this target's policy may hold the rounded one).
#[derive(Clone, Copy)]
struct Prime {
    p: u32,
    pinv: u32,
    r: (u32, u32),
    g3: (u32, u32),
    w5: [(u32, u32); 4],
}

impl Prime {
    fn of<P: NTTPrime32>() -> Prime {
        let shoup = |w: u32| (w, shoup_pre(w, P::P));
        let (r, rp) = Montgomery::<P>::SHOUP_R;
        Prime {
            p: P::P,
            pinv: P::P_INV.wrapping_neg(),
            r: (r, rp),
            g3: shoup(Montgomery::<P>::W3.w),
            w5: Montgomery::<P>::W5.map(|k| shoup(k.w)),
        }
    }

    // A dispatch's numbers but for its count and row, which `Job::push` sets.
    fn params(&self, half: usize, n: usize, len: usize) -> [u32; PARAM_WORDS] {
        let [(al, alp), (be, bep), (ga, gap), (de, dep)] = self.w5;
        let (p, (r, rp), (g3, g3p)) = (self.p, self.r, self.g3);
        [p, 2 * p, self.pinv, half as u32, r, rp, g3, g3p, al, alp, be, bep, ga, gap, de, dep, 0, 0, n as u32, len as u32, 0, 0, 0, 0]
    }
}

// The bytes of plain words, which have no padding and take any bit pattern: what crosses to the
// device.
trait Word: Copy {}
impl Word for u32 {}
impl Word for u64 {}

fn as_bytes<T: Word>(words: &[T]) -> &[u8] {
    // SAFETY: a word's bytes are all initialized, and u8 has no alignment.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, std::mem::size_of_val(words)) }
}

fn as_bytes_mut<T: Word>(words: &mut [T]) -> &mut [u8] {
    // SAFETY: as `as_bytes`, and any bytes are a word.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, std::mem::size_of_val(words)) }
}

impl Gpu {
    // The most bytes a buffer may have, and a storage binding.
    fn most(&self, storage: bool) -> u64 {
        let buffer = self.limits.max_buffer_size;
        if storage {
            buffer.min(self.limits.max_storage_buffer_binding_size)
        } else {
            buffer
        }
    }

    // The buffer in `slot` where it holds `bytes` and has `usage`, or a new one in its place.
    fn ensure(&self, slot: &mut Option<wgpu::Buffer>, bytes: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, Declined> {
        if let Some(buffer) = slot.as_ref().filter(|buffer| buffer.size() >= bytes && buffer.usage().contains(usage)) {
            return Ok(buffer.clone());
        }
        let size = bytes.max(1).next_multiple_of(256);
        if size > self.most(usage.contains(wgpu::BufferUsages::STORAGE)) {
            return Err(too_large(format!("{bytes} bytes are past the device's limits")));
        }
        // The old one goes first, which is less memory at once.
        *slot = None;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        *slot = Some(buffer.clone());
        Ok(buffer)
    }

    // `words` written into the buffer in `slot`, made at least `bytes` where it is shorter. Where the
    // device shares the host's memory they are written where the kernels read them, one copy; a
    // write through the queue is two (into a staging buffer it makes, then from it on the device).
    fn upload<T: Word>(&self, slot: &mut Option<wgpu::Buffer>, words: &[T], bytes: u64) -> Result<wgpu::Buffer, Declined> {
        let data = as_bytes(words);
        let size = bytes.max(data.len() as u64);
        if !self.shared {
            let buffer = self.ensure(slot, size, USAGE)?;
            self.queue.write_buffer(&buffer, 0, data);
            return Ok(buffer);
        }
        let buffer = self.ensure(slot, size, USAGE | wgpu::BufferUsages::MAP_WRITE)?;
        if data.is_empty() {
            return Ok(buffer);
        }
        // Nothing the device runs holds it: every product waits for its work before it lets go of
        // the state.
        let range = buffer.slice(..data.len() as u64);
        let (sent, mapped) = std::sync::mpsc::channel();
        range.map_async(wgpu::MapMode::Write, move |result| {
            let _ = sent.send(result);
        });
        self.waited(&buffer, wgpu::PollType::wait_indefinitely(), &mapped)?;
        let got = range.get_mapped_range_mut().map(|mut view| view.copy_from_slice(data));
        buffer.unmap();
        got.map(|()| buffer).map_err(|error| declined(error.to_string()))
    }

    // `buffer`'s map once the device has done its work to `till`: a map pending or failed is let
    // go, so the next product can use the buffer.
    fn waited(&self, buffer: &wgpu::Buffer, till: wgpu::PollType, mapped: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) -> Result<(), Declined> {
        let why = match (self.device.poll(till), mapped.try_recv()) {
            (Ok(_), Ok(Ok(()))) => return Ok(()),
            (Err(error), _) => error.to_string(),
            (_, Ok(Err(error))) => error.to_string(),
            (_, Err(_)) => "the device's work was waited for and the map did not come".to_string(),
        };
        buffer.unmap();
        Err(declined(why))
    }

    // `f` with every error of the device caught, which declines: what the scopes caught is the cause
    // of anything `f` then failed on. Where `f` made something and they caught an error, `undo` is
    // handed it.
    fn scoped<R>(&self, f: impl FnOnce() -> Result<R, Declined>, undo: impl FnOnce(R)) -> Result<R, Declined> {
        if let Some(why) = &self.broken {
            return Err(declined(why.clone()));
        }
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let got = f();
        let caught = (pollster::block_on(valid.pop()), pollster::block_on(memory.pop()));
        let stray = self.stray.lock().unwrap_or_else(|e| e.into_inner()).take();
        match (got, popped(caught).or(stray)) {
            (got, None) => got,
            (Ok(made), Some(why)) => {
                undo(made);
                Err(why)
            }
            (Err(_), Some(why)) => Err(why),
        }
    }

    // A table on the device: its w, then their second words for Shoup's multiply.
    fn table<P: NTTPrime32>(&self, w: &[u32], wp: &[u32]) -> Result<wgpu::Buffer, Declined> {
        let half = 4 * w.len() as u64;
        let buffer = self.ensure(&mut None, 2 * half, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        self.queue.write_buffer(&buffer, 0, as_bytes(w));
        if <Red as Reduce>::ROUNDED {
            // The cache holds the rounded multiply's: Shoup's are built from the first words.
            let mut shoup = vec![0u32; w.len()];
            factors::<Lazy, P>(w, &mut shoup);
            self.queue.write_buffer(&buffer, half, as_bytes(&shoup));
        } else {
            self.queue.write_buffer(&buffer, half, as_bytes(wp));
        }
        Ok(buffer)
    }

    // A transform of n points' tables on the device, uploaded from the process's cache where the
    // device has none yet, with the prime's constants.
    fn tables<P: NTTPrime32>(&self, have: &mut Tables, n: usize) -> Result<(Prime, Have), Declined> {
        let (outer, core) = stages(n);
        let core_short = core >= 2 && have.core.as_ref().is_none_or(|&(_, len)| len < core);
        let missing = |have: &Tables, (radix, len): (usize, usize)| radix != 0 && have.stages.iter().all(|(at, _)| *at != (radix, len));
        if core_short || outer.iter().any(|&stage| missing(have, stage)) {
            let tw = dyn_ntt_table32::<P>(n);
            if core_short {
                let (w, wp) = tw.core();
                have.core = None;
                have.core = Some((self.table::<P>(&w[..core], &wp[..core])?, core));
            }
            for stage in outer {
                if missing(have, stage) {
                    let (w, wp) = tw.stage(stage.0, stage.1);
                    have.stages.push((stage, self.table::<P>(w, wp)?));
                }
            }
        }
        let table = |&(radix, len): &(usize, usize)| Some((radix, len, have.stages.iter().find(|(at, _)| *at == (radix, len))?.1.clone()));
        let core = if core >= 2 { have.core.clone() } else { None };
        Ok((Prime::of::<P>(), Have { core, outer: outer.iter().filter_map(table).collect() }))
    }

    // The module `key`'s pipeline is made from: `gpu.wgsl`, its `mul32`, and its kernel where that is
    // written for it.
    fn source(key: &Key) -> String {
        let mut text = format!("{SHADER}\n{}\n", if key.wide { MUL32_WIDE } else { MUL32_HALVES });
        match key.kernel {
            Kernel::Load => load_kernel(&mut text, key),
            Kernel::CoreFwd | Kernel::CoreBwd => core_kernel(&mut text, key),
            Kernel::TileFwd | Kernel::TileBwd => tile_kernel(&mut text, key),
            Kernel::TileMul | Kernel::TileSqr => tile_mul_kernel(&mut text, key),
            Kernel::TripFwd | Kernel::TripBwd => trip_kernel(&mut text, key),
            Kernel::Crt => crt_kernel(&mut text, key),
            _ => {}
        }
        text
    }

    // The pipeline for `key`, made the first time it is asked for.
    fn pipeline<'s>(&self, pipelines: &'s mut HashMap<Pipe, wgpu::ComputePipeline>, key: &Pipe) -> &'s wgpu::ComputePipeline {
        pipelines.entry(key.clone()).or_insert_with(|| {
            let constants = [("GROUP", key.group() as f64)];
            let entry = key.entry();
            let source = wgpu::ShaderSource::Wgsl(key.source().into());
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&entry), source });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&entry),
                layout: Some(&self.layouts[key.access()].1),
                module: &module,
                entry_point: Some(&entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false },
                cache: None,
            })
        })
    }
}

// The passes of one submission, with what each binds and the numbers each is told.
struct Job<'g> {
    gpu: &'g Gpu,
    group: u32,
    layers: u32,
    columns: u32,
    wide: bool,
    // The 60-bit tier's workgroup, and whether its words are the device's 64-bit integers; the rest
    // of its shape it reads from the tuning.
    group64: u32,
    native: bool,
    t: Tuning,
    binds: Vec<Binds>,
    steps: Vec<Step>,
    uniforms: Vec<u32>,
    // Copies between buffers, each before the step at its index (after them all at `steps.len()`).
    copies: Vec<(usize, Copy64)>,
}

// A copy of `bytes` from one buffer at an offset to another at an offset.
struct Copy64 {
    from: wgpu::Buffer,
    at: u64,
    to: wgpu::Buffer,
    into: u64,
    bytes: u64,
}

impl<'g> Job<'g> {
    fn new(gpu: &'g Gpu, t: &Tuning) -> Self {
        // The tuning's workgroups, powers of two, under the greatest the device takes.
        let most = gpu.limits.max_compute_invocations_per_workgroup.min(gpu.limits.max_compute_workgroup_size_x).max(1);
        let most = 1 << (31 - most.leading_zeros());
        let (group, wide) = (t.device_group.min(most), t.device_int64 != 0 && gpu.int64);
        let (group64, native) = (t.device_group64.min(most), t.device_native64 != 0 && gpu.int64);
        Job { gpu, group, layers: t.device_layers, columns: t.device_columns, wide, group64, native, t: *t, binds: Vec::new(), steps: Vec::new(), uniforms: Vec::new(), copies: Vec::new() }
    }

    // A copy after the steps so far.
    fn copy64(&mut self, from: &wgpu::Buffer, at: u64, to: &wgpu::Buffer, into: u64, bytes: u64) {
        if bytes > 0 {
            self.copies.push((self.steps.len(), Copy64 { from: from.clone(), at, to: to.clone(), into, bytes }));
        }
    }

    // A 60-bit kernel's pipeline under this job's workgroups and words.
    fn key64(&self, kernel: Kernel64) -> Key64 {
        Key64 { kernel, native: self.native, group: self.group64, steps: Vec::new(), back: Vec::new(), inv: false, regs: 0, strided: false, offsets: Vec::new(), load: None, batch: false }
    }

    // A 60-bit dispatch of `key`'s pipeline binding `bounds` in the order its `access` says, its
    // numbers `words` (its count and row put in by `push`). Declined where the tier's module does
    // not compile in this form.
    fn pass64(&mut self, key: Key64, bounds: Vec<Bound>, words: [u32; WORDS64], shape: (usize, usize)) -> Result<(), Declined> {
        if let Some(why) = &self.gpu.broken64[key.native as usize] {
            return Err(declined(why.clone()));
        }
        let access = key.access();
        debug_assert!(bounds.len() == access.len(), "{key:?} binds {} buffers, not {}", bounds.len(), access.len());
        self.push(Pipe::Wide(key), Binds { access, at: 0, words: WORDS64, bounds }, words.to_vec(), 0, shape)
    }

    // `kernel`'s pipeline under this job's workgroups and products, for a kernel whose code is
    // written for nothing more.
    fn key(&self, kernel: Kernel) -> Key {
        Key { kernel, layers: 0, regs: 0, strided: false, odd: 0, load: false, pair: false, primes: 0, group: self.group, wide: self.wide }
    }


    // A dispatch of `count` threads a block, over `blocks` blocks, told `words` with its count and
    // row at `at`. Nothing where there is nothing to do.
    fn push(&mut self, key: Pipe, binds: Binds, mut words: Vec<u32>, at: usize, (count, blocks): (usize, usize)) -> Result<(), Declined> {
        if count == 0 || blocks == 0 {
            return Ok(());
        }
        // The pipeline's own workgroup: each tier has its own.
        let group = key.group() as usize;
        let most = self.gpu.limits.max_compute_workgroups_per_dimension.max(1) as usize;
        let groups = count.div_ceil(group);
        let x = groups.min(most);
        let y = groups.div_ceil(x);
        if y > most || blocks > most {
            return Err(too_large(format!("a pass of {count} threads is past the device's grid")));
        }
        words[at] = count as u32;
        words[at + 1] = (x * group) as u32;
        let offset = (self.steps.len() as u64 * self.gpu.stride) as u32;
        words.resize((self.gpu.stride / 4) as usize, 0);
        self.uniforms.extend(words);
        self.binds.push(binds);
        self.steps.push(Step { key, binds: self.binds.len() - 1, offset, grid: [x as u32, y as u32, blocks as u32] });
        Ok(())
    }

    // A dispatch of `key`'s pipeline binding `bounds` in the order its `access` says.
    fn pass(&mut self, key: Key, bounds: Vec<Bound>, words: [u32; PARAM_WORDS], shape: (usize, usize)) -> Result<(), Declined> {
        let access = key.access();
        debug_assert!(bounds.len() == access.len(), "{key:?} binds {} buffers, not {}", bounds.len(), access.len());
        self.push(Pipe::Pool(key), Binds { access, at: 0, words: PARAM_WORDS, bounds }, words.to_vec(), COUNT, shape)
    }

    // An operand's limbs into a transform of n points: limb j at slot (n - j) mod n.
    fn load(&mut self, x: &Bound, n: usize, (limbs, len): &(Bound, usize), prime: &Prime) -> Result<(), Declined> {
        let mut words = prime.params(0, n, 0);
        words[LIMBS] = *len as u32;
        self.pass(self.key(Kernel::Load), vec![x.clone(), limbs.clone()], words, (n, 1))
    }

    // How `steps` (a transform's or a view's, over the top layers of cores of 2^k points) run: their
    // trips over the outer stages, runs of whole stages outermost first while their radices multiply
    // to at most `device_trip64`, then the core's passes (`schedule64`).
    fn schedule64(&self, steps: &[Step64], k: u32) -> Schedule64 {
        let stages = stages64(steps);
        let radix = |at: usize| steps[at].radix().unwrap_or(1) as usize;
        let (mut trips, mut at) = (Vec::new(), 0);
        while at < stages {
            let (mut stop, mut points) = (at, 1);
            while stop < stages && (stop == at || points * radix(stop) <= self.t.device_trip64) {
                points *= radix(stop);
                stop += 1;
            }
            trips.push(at..stop);
            at = stop;
        }
        let core = &steps[stages..];
        let below0 = k - core.iter().map(|step| step.layers()).sum::<u32>();
        let passes = schedule64(core, below0, self.t.device_layers64, self.group64, self.t.device_columns64, self.gpu.limits.max_compute_workgroup_storage_size);
        Schedule64 { trips, stages, passes }
    }

    // The 60-bit lazy network of n points in place on the points `x` (`transform64`, the tests'),
    // forward from values under `takes` p's (`run64`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn network64(&mut self, x: &Bound, n: usize, prime: &[u32; WORDS64], table: &Table64, inv: bool, takes: u64, limbs: Option<&Load64>, fused: bool) -> Result<(), Declined> {
        if n < 2 {
            return Ok(());
        }
        let steps = steps64(n, takes, inv, &self.t);
        self.run64(x, &View64 { steps: &steps, points: n, k: n.trailing_zeros(), table }, prime, inv, limbs, fused)
    }

    // A view's steps in place on the points `x`: the trips over its outer stages, then its core's
    // passes; backward the other way about. Forward its first step loads `limbs` where it is given
    // them. Where `fused`, without the core's last pass forward (its first backward): the pass
    // `tile_mul64` takes.
    fn run64(&mut self, x: &Bound, view: &View64, prime: &[u32; WORDS64], inv: bool, limbs: Option<&Load64>, fused: bool) -> Result<(), Declined> {
        let (steps, n, table) = (view.steps, view.points, view.table);
        let Schedule64 { trips, stages, mut passes } = self.schedule64(steps, view.k);
        if fused {
            passes.pop();
        }
        let mut words = Self::words64(n, prime, table);
        words[K64] = view.k;
        let tables = (table.buffer.clone(), table.buffer.size());
        // Only the first dispatch forward loads.
        let mut load = if inv { None } else { limbs };
        let loads = |load: &mut Option<&Load64>, words: &mut [u32; WORDS64], bounds: &mut Vec<Bound>| {
            load.take().map(|load| {
                for &(at, v) in &load.words {
                    words[at] = v;
                }
                bounds.push(load.ops.clone());
                (load.two, load.batch)
            })
        };
        let radix = |s: &Step64| if let Step64::Stage { radix, .. } = *s { radix as usize } else { 0 };
        let trip = |job: &mut Self, range: std::ops::Range<usize>, load: &mut Option<&Load64>| -> Result<(), Declined> {
            let blocks: usize = steps[..range.start].iter().map(radix).product();
            let points: usize = steps[range.clone()].iter().map(radix).product();
            let mut words = words;
            words[LEN64] = (n / blocks) as u32;
            words[LEG64] = (n / blocks / points) as u32;
            let mut bounds = vec![x.clone(), tables.clone()];
            let (load, batch) = loads(load, &mut words, &mut bounds).map_or((None, false), |(two, batch)| (Some(two), batch));
            let offsets = range.clone().map(|s| table.levels[s] as u32).collect();
            let key = Key64 { steps: steps[range].to_vec(), inv, offsets, load, batch, ..job.key64(Kernel64::Trip) };
            job.pass64(key, bounds, words, (n / blocks / points, blocks))
        };
        let pass = |job: &mut Self, (range, layers, lq, shape): (std::ops::Range<usize>, u32, u32, Option<bool>), load: &mut Option<&Load64>| -> Result<(), Declined> {
            let mut words = words;
            words[LQ64] = lq;
            let mut bounds = vec![x.clone(), tables.clone()];
            let (load, batch) = loads(load, &mut words, &mut bounds).map_or((None, false), |(two, batch)| (Some(two), batch));
            let core = steps[stages + range.start..stages + range.end].to_vec();
            match shape {
                None => {
                    let key = Key64 { steps: core, inv, load, batch, ..job.key64(Kernel64::Core) };
                    job.pass64(key, bounds, words, (n >> layers, 1))
                }
                Some(strided) => {
                    let regs = job.t.device_layers64;
                    let key = Key64 { steps: core, inv, regs, strided, load, batch, ..job.key64(Kernel64::Tile) };
                    job.pass64(key, bounds, words, (n >> regs, 1))
                }
            }
        };
        if inv {
            for p in passes.into_iter().rev() {
                pass(self, p, &mut load)?;
            }
            for range in trips.into_iter().rev() {
                trip(self, range, &mut load)?;
            }
        } else {
            for range in trips {
                trip(self, range, &mut load)?;
            }
            for p in passes {
                pass(self, p, &mut load)?;
            }
        }
        Ok(())
    }

    // A transform's numbers: its prime's, then its core and tables.
    fn words64(n: usize, prime: &[u32; WORDS64], table: &Table64) -> [u32; WORDS64] {
        let mut words = *prime;
        words[K64] = n.trailing_zeros();
        words[T0_64] = table.t0 as u32;
        words[CS64] = table.cs;
        words[N64] = n as u32;
        words
    }

    // One 60-bit prime's convolution into x of the limbs of a and of b into y (a squared where there
    // is no b): the loads and forward transforms, the pointwise product, the backward transform. Where
    // the core's last pass is a contiguous tile pass, the forward transforms leave it out, and it,
    // the product and the first backward pass are one kernel (`tile_mul_kernel64`). The limbs load
    // in the first pass of each forward transform, or in a pass of their own where the fused one
    // would be the first.
    #[allow(clippy::type_complexity)]
    fn convolution64(&mut self, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize, prime: &[u32; WORDS64], table: &Table64) -> Result<(), Declined> {
        let (takes, k) = (loaded_under(n), n.trailing_zeros());
        let (steps, back) = (steps64(n, takes, false, &self.t), steps64(n, 4, true, &self.t));
        let schedule = self.schedule64(&steps, k);
        let first_loads = !schedule.trips.is_empty() || schedule.passes.len() > schedule.fused().is_some() as usize;
        let points = |buffer: &wgpu::Buffer| (buffer.clone(), 8 * n as u64);
        let limbs = |buffer: &wgpu::Buffer, len: usize| ((buffer.clone(), 8 * len.max(1) as u64), len);
        let (x, y) = (points(x), b.map(|(y, ..)| points(y)));
        let mut operands = vec![(x.clone(), limbs(a.0, a.1))];
        if let (Some(y), Some((_, limbs_b, len))) = (&y, b) {
            operands.push((y.clone(), limbs(limbs_b, len)));
        }
        let mut loads = Vec::new();
        for (points, (ops, len)) in &operands {
            if first_loads {
                loads.push(Some(Load64 { ops: ops.clone(), words: vec![(LIMBS64, *len as u32)], batch: false, two: takes == 2 }));
            } else {
                let mut words = Self::words64(n, prime, table);
                words[LIMBS64] = *len as u32;
                let key = Key64 { load: Some(takes == 2), ..self.key64(Kernel64::Load) };
                self.pass64(key, vec![points.clone(), ops.clone()], words, (n, 1))?;
                loads.push(None);
            }
        }
        let view = |steps| View64 { steps, points: n, k, table };
        self.convolve64(&x, y.as_ref(), (&view(&steps), &view(&back)), prime, [loads[0].as_ref(), loads.get(1).and_then(Option::as_ref)])
    }

    // A convolution's steps on a view (a transform's or a row's) of x and y (x squared with no y),
    // `views` with each direction's flags: each forward, its first step loading the limbs `loads`
    // gives it where it gives some, their pointwise product, fused with the core's last pass where
    // that is a contiguous tile pass (`product_step64`), and x backward.
    fn convolve64(&mut self, x: &Bound, y: Option<&Bound>, (forward, back): (&View64, &View64), prime: &[u32; WORDS64], loads: [Option<&Load64>; 2]) -> Result<(), Declined> {
        let last = self.schedule64(forward.steps, forward.k).fused();
        let fused = last.is_some();
        self.run64(x, forward, prime, false, loads[0], fused)?;
        if let Some(y) = y {
            self.run64(y, forward, prime, false, loads[1], fused)?;
        }
        self.product_step64(x, y, forward, back, prime, last)?;
        self.run64(x, back, prime, true, None, fused)
    }

    // The pointwise product of a view's spectra x and y (x by itself with no y), fused with the
    // view's core's last forward pass and its first backward pass where `last` names that pass's
    // steps (`tile_mul_kernel64`), and alone otherwise. `forward` and `back` are the view with each
    // direction's flags.
    fn product_step64(&mut self, x: &Bound, y: Option<&Bound>, forward: &View64, back: &View64, prime: &[u32; WORDS64], last: Option<std::ops::Range<usize>>) -> Result<(), Declined> {
        let n = forward.points;
        let mut words = Self::words64(n, prime, forward.table);
        words[K64] = forward.k;
        let stages = stages64(forward.steps);
        match last {
            Some(range) => {
                let regs = self.t.device_layers64;
                let kernel = if y.is_some() { Kernel64::TileMul } else { Kernel64::TileSqr };
                let core = |steps: &[Step64]| steps[stages + range.start..stages + range.end].to_vec();
                let key = Key64 { steps: core(forward.steps), back: core(back.steps), regs, ..self.key64(kernel) };
                let tables = (forward.table.buffer.clone(), forward.table.buffer.size());
                let bounds = [x.clone(), tables].into_iter().chain(y.cloned()).collect();
                self.pass64(key, bounds, words, (n >> regs, 1))
            }
            None => {
                let kernel = if y.is_some() { Kernel64::Pointwise } else { Kernel64::Square };
                let bounds = std::iter::once(x.clone()).chain(y.cloned()).collect();
                self.pass64(self.key64(kernel), bounds, words, (n, 1))
            }
        }
    }

    // The limbs of `len` coefficients from the three primes' residues, each from its place `at` of
    // its buffer of n points, into `out`: lo, mid, hi.
    #[allow(clippy::too_many_arguments)]
    fn crt64(&mut self, res: &[wgpu::Buffer], out: &wgpu::Buffer, len: usize, at: usize, n: usize, crt: &ScaledCrt64) -> Result<(), Declined> {
        let mut bounds = vec![(out.clone(), 24 * len as u64)];
        bounds.extend(res.iter().map(|buffer| (buffer.clone(), 8 * n as u64)));
        self.pass64(self.key64(Kernel64::Crt), bounds, crt_words64(len, at, crt), (len, 1))
    }

    // The core's passes for n points under this job (`schedule`).
    fn passes(&self, n: usize) -> Passes {
        schedule(n.trailing_zeros(), self.layers, self.group, self.columns, self.gpu.limits.max_compute_workgroup_storage_size)
    }

    // One prime's convolution into x of the limbs of a and of b into y (a squared where there is no
    // b): the loads and forward transforms, the pointwise product, the backward transform. Where the
    // core's last pass is a contiguous tile pass, the forward transforms leave it out, and it, the
    // product and the first backward pass are one kernel (`tile_mul_kernel`).
    fn convolution(&mut self, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize, prime: &Prime, have: &Have) -> Result<(), Declined> {
        let last = self.passes(n).last().copied().filter(|&(_, lq, tile)| have.core.is_some() && lq == 0 && tile == Some(false));
        let fused = last.is_some();
        let points = |buffer: &wgpu::Buffer| (buffer.clone(), 4 * n as u64);
        let limbs = |buffer: &wgpu::Buffer, len: usize| ((buffer.clone(), 8 * len as u64), len);
        let (x, y) = (points(x), b.map(|(y, ..)| points(y)));
        let mut operands = vec![(x.clone(), limbs(a.0, a.1))];
        if let (Some(y), Some((_, limbs_b, len))) = (&y, b) {
            operands.push((y.clone(), limbs(limbs_b, len)));
        }
        self.forward(&operands, n, prime, have, fused)?;
        match last {
            Some((layers, _, _)) => self.tile_mul(&x, y.as_ref(), n, layers, prime, have)?,
            None => self.pointwise(&x, y.as_ref(), n, prime)?,
        }
        self.network(&x, n, prime, have, true, fused)
    }

    // Operands' limbs into their points and their forward transforms (but for the fused pass, as
    // `network`), each pass on both of a product's operands at once where it can be, each twiddle
    // read once for the two. The first pass loads the limbs where it can: the outer stages' trip, or
    // a strided tile pass. Elsewhere the load is a pass of its own.
    fn forward(&mut self, operands: &[(Bound, (Bound, usize))], n: usize, prime: &Prime, have: &Have, fused: bool) -> Result<(), Declined> {
        let points: Vec<Bound> = operands.iter().map(|(points, _)| points.clone()).collect();
        let limbs: Vec<(Bound, usize)> = operands.iter().map(|(_, limbs)| limbs.clone()).collect();
        if !have.outer.is_empty() {
            // A pair's trip holds twice its odd part in registers (27's two would pass them) and binds
            // seven buffers.
            let odd = n >> n.trailing_zeros();
            if points.len() == 1 || (odd <= 15 && self.gpu.limits.max_storage_buffers_per_shader_stage >= 7) {
                self.trip(&points, n, prime, have, false, &limbs)?;
            } else {
                for (x, limbs) in points.iter().zip(&limbs) {
                    self.trip(std::slice::from_ref(x), n, prime, have, false, std::slice::from_ref(limbs))?;
                }
            }
            return self.core(&points, n, prime, have, false, fused, &[]);
        }
        if have.core.is_some() && self.passes(n).first().is_some_and(|pass| pass.2 == Some(true)) {
            return self.core(&points, n, prime, have, false, fused, &limbs);
        }
        for (x, limbs) in operands {
            self.load(x, n, limbs, prime)?;
            self.network(x, n, prime, have, false, fused)?;
        }
        Ok(())
    }

    // The lazy network of n points in place: forward the outer stages outermost first and then the
    // core, backward the reverse (`transform32`).
    #[cfg(test)]
    fn transform(&mut self, x: &wgpu::Buffer, n: usize, prime: &Prime, have: &Have, inv: bool) -> Result<(), Declined> {
        self.network(&(x.clone(), 4 * n as u64), n, prime, have, inv, false)
    }

    // `transform`, but without the core's last pass forward (its first backward) where `fused`: the
    // pass `tile_mul` takes.
    fn network(&mut self, x: &Bound, n: usize, prime: &Prime, have: &Have, inv: bool, fused: bool) -> Result<(), Declined> {
        let points = std::slice::from_ref(x);
        if inv {
            self.core(points, n, prime, have, true, fused, &[])?;
        }
        if !have.outer.is_empty() {
            self.trip(points, n, prime, have, inv, &[])?;
        }
        if !inv {
            self.core(points, n, prime, have, false, fused, &[])?;
        }
        Ok(())
    }

    // A size's outer stages in one trip (`trip_kernel`) on one operand or a product's two, loading
    // their limbs where it is given them (forward).
    fn trip(&mut self, points: &[Bound], n: usize, prime: &Prime, have: &Have, inv: bool, limbs: &[(Bound, usize)]) -> Result<(), Declined> {
        let odd = n >> n.trailing_zeros();
        let q = n / odd;
        let mut words = prime.params(0, n, q);
        // The points, three tables (the last again where there are fewer), the second operand's
        // points, the limbs.
        let mut bounds = vec![points[0].clone()];
        bounds.extend((0..3).map(|at| stage_bound(&have.outer[at.min(have.outer.len() - 1)])));
        bounds.extend(points[1..].iter().cloned());
        for (at, (ops, len)) in limbs.iter().enumerate() {
            words[LIMBS + at] = *len as u32;
            bounds.push(ops.clone());
        }
        let kernel = if inv { Kernel::TripBwd } else { Kernel::TripFwd };
        let key = Key { odd: odd as u32, load: !limbs.is_empty(), pair: points.len() == 2, ..self.key(kernel) };
        self.pass(key, bounds, words, (q, 1))
    }

    // The core's layers over every block at once, in the passes `schedule` gives from the widest (all
    // but the last where `fused`), backward the same passes the other way, on one operand or a
    // product's two: a tile pass on both at once, a pass in registers on each alone. A forward core's
    // first pass, a strided tile pass, loads the operands' limbs where it is given them.
    #[allow(clippy::too_many_arguments)]
    fn core(&mut self, points: &[Bound], n: usize, prime: &Prime, have: &Have, inv: bool, fused: bool, limbs: &[(Bound, usize)]) -> Result<(), Declined> {
        let Some((table, half)) = &have.core else {
            return Ok(());
        };
        let tw = (table.clone(), 8 * *half as u64);
        let mut passes = self.passes(n);
        if fused {
            passes.pop();
        }
        if inv {
            passes.reverse();
        }
        let mut limbs = limbs;
        for (layers, lq, tile) in passes {
            let mut words = prime.params(*half, n, lq as usize);
            match tile {
                Some(strided) => {
                    // The points, the table, the second operand's points, the limbs.
                    let mut bounds = vec![points[0].clone(), tw.clone()];
                    bounds.extend(points[1..].iter().cloned());
                    for (at, (ops, len)) in limbs.iter().enumerate() {
                        words[LIMBS + at] = *len as u32;
                        bounds.push(ops.clone());
                    }
                    let kernel = if inv { Kernel::TileBwd } else { Kernel::TileFwd };
                    let key = Key { layers, regs: self.layers, strided, load: !limbs.is_empty(), pair: points.len() == 2, ..self.key(kernel) };
                    limbs = &[];
                    self.pass(key, bounds, words, (n >> self.layers, 1))?;
                }
                None => {
                    let kernel = if inv { Kernel::CoreBwd } else { Kernel::CoreFwd };
                    for x in points {
                        self.pass(Key { layers, ..self.key(kernel) }, vec![x.clone(), tw.clone()], words, (n >> layers, 1))?;
                    }
                }
            }
        }
        Ok(())
    }

    // The core's last forward pass (of `layers` layers, contiguous) on x and y, x[i] = x[i] y[i] / 2^32
    // (or x[i]^2 / 2^32 with no y), and the same pass backward on x.
    fn tile_mul(&mut self, x: &Bound, y: Option<&Bound>, n: usize, layers: u32, prime: &Prime, have: &Have) -> Result<(), Declined> {
        let Some((table, half)) = &have.core else {
            return Err(declined("a fused pass with no core"));
        };
        let kernel = if y.is_some() { Kernel::TileMul } else { Kernel::TileSqr };
        let bounds = [x.clone(), (table.clone(), 8 * *half as u64)].into_iter().chain(y.cloned()).collect();
        let key = Key { layers, regs: self.layers, ..self.key(kernel) };
        self.pass(key, bounds, prime.params(*half, n, 0), (n >> self.layers, 1))
    }

    // x[i] = x[i] y[i] / 2^32, or x[i]^2 / 2^32 with no y.
    fn pointwise(&mut self, x: &Bound, y: Option<&Bound>, n: usize, prime: &Prime) -> Result<(), Declined> {
        let kernel = if y.is_some() { Kernel::Pointwise } else { Kernel::Square };
        let bounds = std::iter::once(x.clone()).chain(y.cloned()).collect();
        self.pass(self.key(kernel), bounds, prime.params(0, n, 0), (n, 1))
    }

    // The limbs of `len` coefficients from every prime's convolution, into `out`: lo, mid, hi.
    fn crt(&mut self, res: &[(wgpu::Buffer, usize)], out: &wgpu::Buffer, len: usize, crt: &ScaledCrt32) -> Result<(), Declined> {
        // Every prime's residues (five primes bind the first again in the sixth's place), then the
        // limbs.
        let mut bounds: Vec<Bound> = (0..NTT_MAX_PRIMES).map(|at| res.get(at).unwrap_or(&res[0])).map(|(buffer, n)| (buffer.clone(), 4 * *n as u64)).collect();
        bounds.push((out.clone(), 24 * len as u64));
        let binds = Binds { access: CRT_ACCESS, at: 8, words: CRT_WORDS, bounds };
        let mut words = vec![0u32; CRT_WORDS];
        words[4..].copy_from_slice(&crt.device_words());
        self.push(Pipe::Pool(Key { primes: crt.primes() as u32, ..self.key(Kernel::Crt) }), binds, words, 0, (len, 1))
    }

    // The passes submitted, then `bytes` of `from` mapped: `from` itself where it can be, or else its
    // copy in the staging buffer. The caller reads the buffer returned where no error came of this.
    fn submit(self, state: &mut State, from: &wgpu::Buffer, bytes: u64) -> Result<wgpu::Buffer, Declined> {
        let gpu = self.gpu;
        let mut encoder = self.encode(state)?;
        // As large as `from`, which is as large as any product has needed.
        let staging = if from.usage().contains(wgpu::BufferUsages::MAP_READ) {
            from.clone()
        } else {
            let staging = gpu.ensure(&mut state.staging, from.size(), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
            encoder.copy_buffer_to_buffer(from, 0, &staging, 0, bytes);
            staging
        };
        gpu.queue.submit([encoder.finish()]);
        let (sent, mapped) = std::sync::mpsc::channel();
        staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sent.send(result);
        });
        gpu.waited(&staging, wgpu::PollType::wait_indefinitely(), &mapped)?;
        Ok(staging)
    }

    // The passes submitted with the bytes of `from` (each buffer's first, one after another) to be
    // mapped, in `staging` where they are not one buffer that can be, not waited for: the host does
    // other work until they land (`InFlight64::land`).
    fn launch(self, state: &mut State, from: &[Bound], staging: usize) -> Result<InFlight64, Declined> {
        let gpu = self.gpu;
        let mut encoder = self.encode(state)?;
        let bytes = from.iter().map(|(_, bytes)| bytes).sum();
        let mapped = match from {
            [(only, _)] if only.usage().contains(wgpu::BufferUsages::MAP_READ) => only.clone(),
            _ => {
                let mapped = gpu.ensure(&mut state.staging64[staging], bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
                let mut at = 0;
                for (from, bytes) in from {
                    encoder.copy_buffer_to_buffer(from, 0, &mapped, at, *bytes);
                    at += bytes;
                }
                mapped
            }
        };
        let index = gpu.queue.submit([encoder.finish()]);
        let (sent, got) = std::sync::mpsc::channel();
        mapped.slice(..bytes).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sent.send(result);
        });
        Ok(InFlight64 { mapped, bytes, index, got })
    }

    // The passes submitted and waited for, with nothing to read.
    fn submit_wait(self, state: &mut State) -> Result<(), Declined> {
        let gpu = self.gpu;
        let encoder = self.encode(state)?;
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|error| declined(error.to_string()))
    }

    // The passes and copies encoded, with their numbers written.
    fn encode(self, state: &mut State) -> Result<wgpu::CommandEncoder, Declined> {
        let gpu = self.gpu;
        let uniforms = gpu.ensure(&mut state.uniforms, 4 * self.uniforms.len() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
        gpu.queue.write_buffer(&uniforms, 0, as_bytes(&self.uniforms));
        let params = |binding: u32, words: usize| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &uniforms, offset: 0, size: NonZeroU64::new(4 * words as u64) }),
        };
        fn at(binding: u32, (buffer, bytes): &Bound) -> wgpu::BindGroupEntry<'_> {
            let resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: NonZeroU64::new(*bytes) });
            wgpu::BindGroupEntry { binding, resource }
        }
        let groups: Vec<wgpu::BindGroup> = self
            .binds
            .iter()
            .map(|binds| {
                let Binds { access, at: first, words, bounds } = binds;
                let entries: Vec<_> = std::iter::once(params(*first, *words)).chain(bounds.iter().zip(first + 1..).map(|(bound, binding)| at(binding, bound))).collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &gpu.layouts[*access].0, entries: &entries })
            })
            .collect();
        for step in &self.steps {
            gpu.pipeline(&mut state.pipelines, &step.key);
        }
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // The steps in compute passes, broken where a copy comes between them.
        let (mut at, mut copies) = (0, self.copies.iter().peekable());
        loop {
            while let Some((_, copy)) = copies.next_if(|(before, _)| *before == at) {
                encoder.copy_buffer_to_buffer(&copy.from, copy.at, &copy.to, copy.into, copy.bytes);
            }
            if at == self.steps.len() {
                break;
            }
            let stop = copies.peek().map_or(self.steps.len(), |(before, _)| *before);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for step in &self.steps[at..stop] {
                pass.set_pipeline(&state.pipelines[&step.key]);
                pass.set_bind_group(0, &groups[step.binds], &[step.offset]);
                pass.dispatch_workgroups(step.grid[0], step.grid[1], step.grid[2]);
            }
            at = stop;
        }
        Ok(encoder)
    }
}

// A submission the host has not waited for, and the bytes of a buffer it maps (`Job::launch`).
struct InFlight64 {
    mapped: wgpu::Buffer,
    bytes: u64,
    index: wgpu::SubmissionIndex,
    got: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl InFlight64 {
    // Waited for, and its bytes read by `f`.
    fn land(self, gpu: &Gpu, f: impl FnOnce(&[u8])) -> Result<(), Declined> {
        gpu.waited(&self.mapped, wgpu::PollType::Wait { submission_index: Some(self.index), timeout: None }, &self.got)?;
        read(&self.mapped, self.bytes, f)
    }
}

// The bytes of a mapped buffer.
fn read(staging: &wgpu::Buffer, bytes: u64, f: impl FnOnce(&[u8])) -> Result<(), Declined> {
    let got = staging.slice(..bytes).get_mapped_range().map(|view| f(&view[..]));
    staging.unmap();
    got.map_err(|error| declined(error.to_string()))
}

#[cfg(test)]
thread_local! {
    // Whether this thread's products are declined, for the tests of the way back to the CPU.
    pub(crate) static DECLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // How many of this thread's next ways of holding a 60-bit product are taken to have run out of
    // the device's memory, for the tests of the way down (`product64`).
    pub(crate) static OOM64: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    // Which ways through a split 60-bit product this thread's products took (`Reached64`), for the
    // tests to say their sizes reach.
    pub(crate) static REACHED64: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    // The largest piece of the split 60-bit product this thread ran last (`Rows64::piece`).
    pub(crate) static PIECE64: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// The ways through a split product the tests must reach, as bits of `REACHED64`: the forward column
// levels of the three primes from one sending of the limbs, and a prime's alone out of core; a
// batch whose limbs start in row 0, one whose slot 0 is told and not sent, one sent no row; the
// one row that is the whole transform loading the limbs itself.
#[cfg(test)]
pub(crate) mod reached64 {
    pub(crate) const THREE: u32 = 1;
    pub(crate) const ONE_OUT: u32 = 2;
    pub(crate) const ROW0: u32 = 4;
    pub(crate) const FIRST: u32 = 8;
    pub(crate) const NONE: u32 = 16;
    pub(crate) const WHOLE_ROW: u32 = 32;
}

#[cfg(test)]
fn reach64(bit: u32) {
    REACHED64.set(REACHED64.get() | bit);
}

// What a product's two error scopes caught, running out of memory first: a buffer the device could
// not make is invalid, and what then uses it fails validation, which is not the cause.
fn popped((valid, memory): (Option<wgpu::Error>, Option<wgpu::Error>)) -> Option<Declined> {
    memory.or(valid).map(described)
}

// The device's `work` under its error scopes, where it makes its submissions and reads what they
// leave itself (`Job::submit_wait`, `Job::submit` and `read`), all under the state's lock.
fn stream(work: impl FnOnce(&Gpu, &mut State) -> Result<(), Declined>) -> Result<(), Declined> {
    let gpu = gpu().ok_or_else(|| declined("no adapter"))?;
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    gpu.scoped(|| work(gpu, &mut state), |()| ())
}

// The device's `work` under its error scopes, one submission, and `bytes` of the buffer it leaves
// read by `read_out`, all under the state's lock: held until that buffer is read, or another thread
// would write into it while it is mapped.
fn run(t: &Tuning, bytes: u64, work: impl FnOnce(&Gpu, &mut State, &mut Job) -> Result<wgpu::Buffer, Declined>, read_out: impl FnOnce(&[u8])) -> Result<(), Declined> {
    let gpu = gpu().ok_or_else(|| declined("no adapter"))?;
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    let state = &mut *state;
    let mapped = gpu.scoped(
        || {
            let mut job = Job::new(gpu, t);
            let from = work(gpu, state, &mut job)?;
            job.submit(state, &from, bytes)
        },
        |mapped| mapped.unmap(),
    )?;
    read(&mapped, bytes, read_out)
}

/// The product of `a` and `b` (a squared with no b) on the device, on the pool's primes at the sizes
/// `sizes` gives, as `ntt_product` leaves it: coefficient k is `lo[k] + mid[k] 2^64 + hi[k] 2^128`.
/// The outputs are untouched where it is declined.
pub(crate) fn product(sizes: &NttSizes, a: &[u64], b: Option<&[u64]>, [lo, mid, hi]: [&mut [u64]; 3], t: &Tuning) -> Result<(), Declined> {
    #[cfg(test)]
    if DECLINE.get() {
        return Err(declined("the test asked"));
    }
    let len = lo.len();
    debug_assert!(mid.len() == len && hi.len() == len && len == a.len() + b.unwrap_or(a).len() - 1);
    let crt = CRT32.scaled(sizes);
    // The buffers that follow the limbs are made as large as the longest transform, so that a run of
    // products each a little longer makes them again only as the sizes grow.
    let most = sizes.sizes().iter().copied().max().unwrap_or(1) as u64;
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let ops = Operands::up(gpu, state, a, b, 8 * most, 4 * most)?;
        let mut res = Vec::new();
        for (slot, (&idx, &n)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
            let (prime, have) = with_ntt_prime(idx, Upload { gpu, have: &mut state.tables[idx], n })?;
            let x = gpu.ensure(&mut state.points[slot], 4 * n as u64, USAGE)?;
            job.convolution(&x, (&ops.a, a.len()), ops.b(), n, &prime, &have)?;
            res.push((x, n));
        }
        let out = limbs_out(gpu, state, most as usize)?;
        job.crt(&res, &out, len, &crt)?;
        Ok(out)
    };
    run(t, 24 * len as u64, work, |limbs| spread(limbs, [lo, mid, hi]))
}

// A product's operands on the device (`Gpu::upload`): a's limbs and, where there is a b, b's and a
// buffer of `y` bytes for its points; the limbs' buffers at least `room` bytes, so that a run of
// products each a little longer makes them again only as the sizes grow.
struct Operands {
    a: wgpu::Buffer,
    b: Option<(wgpu::Buffer, wgpu::Buffer, usize)>,
}

impl Operands {
    fn up(gpu: &Gpu, state: &mut State, a: &[u64], b: Option<&[u64]>, room: u64, y: u64) -> Result<Operands, Declined> {
        let first = gpu.upload(&mut state.limbs[0], a, room)?;
        let second = match b {
            Some(b) => Some((gpu.ensure(&mut state.second, y, USAGE)?, gpu.upload(&mut state.limbs[1], b, room)?, b.len())),
            None => None,
        };
        Ok(Operands { a: first, b: second })
    }

    // b as a convolution takes it: its points' buffer, its limbs and their count.
    fn b(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, usize)> {
        self.b.as_ref().map(|(y, limbs, len)| (y, limbs, *len))
    }
}

/// The product of `a` and `b` (a squared with no b) on the device's 60-bit tier at n points
/// (`ntt_size64`'s), as `ntt_product` leaves it: coefficient k is `lo[k] + mid[k] 2^64 + hi[k]
/// 2^128`. It is held in the first way that fits the tuning's `device_memory64` and the device's
/// buffers (`Mode64`), and a way too large for the device (its memory or its limits) is let go for
/// the next, with the buffers the device keeps freed. The last way, out of core in `scratch`, which
/// every product's holds, is tried again on pieces of half the size until halving makes none
/// smaller (about the square root of n points). So the product is declined only for a fault, and
/// then the CPU writes every output.
pub(crate) fn product64(n: usize, a: &[u64], b: Option<&[u64]>, [lo, mid, hi]: [&mut [u64]; 3], scratch: &mut [u64], t: &Tuning) -> Result<(), Declined> {
    #[cfg(test)]
    if DECLINE.get() {
        return Err(declined("the test asked"));
    }
    let gpu = gpu().ok_or_else(|| declined("no adapter"))?;
    let len = lo.len();
    debug_assert!(mid.len() == len && hi.len() == len && len == a.len() + b.unwrap_or(a).len() - 1 && len <= n);
    let (la, lb) = (a.len(), b.map_or(0, |b| b.len()));
    // The points a buffer holds, and the bytes the product may.
    let most = ((gpu.most(true) / 8) as usize).min(t.device_chunk64);
    let budget = t.device_memory64 as u64;
    let y = if b.is_some() { n } else { 0 };
    // Every array whole: three results, y, the limbs, the limbs out, and three primes' tables or one
    // (two words a root, and the twists beside them).
    let whole = |tables: usize| 8 * (3 * n + y + la + lb + 3 * len + tables * (2 * n + 2 * 135)) as u64;
    let fits = 2 * n + 2 * 135 <= most && 3 * len <= most && la.max(lb) <= most;
    let mut ladder = Vec::new();
    if fits && whole(3) <= budget {
        ladder.push(Mode64::Kept);
    }
    if fits && whole(1) <= budget {
        ladder.push(Mode64::OneTable);
    }
    if whole(1) <= budget {
        ladder.push(Mode64::Rows(Rows64::new(n, t, most)));
    }
    // Out of core the rows are kept in the scratch (`test_every_products_scratch_holds_the_device_out_of_core`).
    assert!(scratch.len() >= 3 * n + y, "a 60-bit product's scratch is too short to hold it out of core");
    // Out of core a row's job (x's, y's and the row's table, four words a point) and a batch fit in
    // the budget's sixteenth each, and then on pieces of half the size again for as long as that
    // makes them smaller.
    let out = Rows64::new(n, t, most.min((budget / 64).min(usize::MAX as u64) as usize));
    let halved = std::iter::successors(Some(out), |rows| Some(Rows64::new(n, t, rows.piece() / 2)).filter(|half| half.piece() < rows.piece()));
    let mut why = None;
    for mode in ladder.into_iter().chain(halved.map(Mode64::Out)) {
        let out = [&mut *lo, &mut *mid, &mut *hi];
        let got = match &mode {
            #[cfg(test)]
            _ if OOM64.get() > 0 => {
                OOM64.set(OOM64.get() - 1);
                Err(too_large("the device is out of memory (the test asked)"))
            }
            Mode64::Kept => whole_product64(n, a, b, out, t),
            Mode64::OneTable => one_table_product64(n, a, b, out, t),
            Mode64::Rows(rows) => product_rows64(rows, a, b, out, None),
            Mode64::Out(rows) => product_rows64(rows, a, b, out, Some(&mut *scratch)),
        };
        match got {
            Err(declined) if declined.too_large => {
                free64(gpu);
                why = Some(declined);
            }
            got => return got,
        }
    }
    Err(why.expect("out of core is always tried"))
}

// How a 60-bit product is held on the device, in the order they are tried: every array whole with
// each prime's tables kept for the process, then with one prime's tables at a time (built for each
// product), then as rows on the device (`Rows64`), then out of core in the caller's scratch, on
// pieces halved for as long as that makes them smaller.
enum Mode64 {
    Kept,
    OneTable,
    Rows(Rows64),
    Out(Rows64),
}

// The buffers and tables the device keeps for the process let go, for a product it ran out of
// memory on.
fn free64(gpu: &Gpu) {
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    // Every buffer and table but the pipelines and the numbers' buffer, which are small.
    let (pipelines, uniforms) = (std::mem::take(&mut state.pipelines), state.uniforms.take());
    *state = State { pipelines, uniforms, ..Default::default() };
}

// A 60-bit transform of n points' tables on the device (`Table64`), kept for the process by odd
// part. Where the device has none long enough, made there (`TableSpec64`) in a submission of its
// own, so a table it keeps is always one it has made.
fn tables64<Q: NTTPrime64>(gpu: &Gpu, state: &mut State, n: usize, t: &Tuning) -> Result<Table64, Declined> {
    let core = 1usize << n.max(1).trailing_zeros();
    let odd = n.max(1) / core;
    if let Some(table) = state.tables64[Q::IDX].get(&odd).filter(|table| core <= 1 << table.cs) {
        return Ok(table.clone());
    }
    // The old one goes first, which is less memory at once.
    state.tables64[Q::IDX].remove(&odd);
    let mut job = Job::new(gpu, t);
    let table = TableSpec64::whole::<Q>(n, usize::MAX, core.trailing_zeros()).make::<Q>(&mut job, &mut None, &mut state.aux64)?;
    job.submit_wait(state)?;
    state.tables64[Q::IDX].insert(odd, table.clone());
    Ok(table)
}

// The product with every array whole and each prime's tables kept: one submission.
fn whole_product64(n: usize, a: &[u64], b: Option<&[u64]>, [lo, mid, hi]: [&mut [u64]; 3], t: &Tuning) -> Result<(), Declined> {
    let len = lo.len();
    let crt = CRT64.scaled(n);
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let ops = Operands::up(gpu, state, a, b, 8 * n as u64, 8 * n as u64)?;
        let (first, b) = ((&ops.a, a.len()), ops.b());
        let res = [prime64::<Q1>(gpu, state, job, first, b, n)?, prime64::<Q2>(gpu, state, job, first, b, n)?, prime64::<Q3>(gpu, state, job, first, b, n)?];
        let out = limbs_out(gpu, state, n)?;
        job.crt64(&res, &out, len, 0, n, &crt)?;
        Ok(out)
    };
    run(t, 24 * len as u64, work, |limbs| spread(limbs, [lo, mid, hi]))
}

// The product with every array whole and one prime's tables at a time: a submission a prime, each
// prime's tables built for it in one buffer, then the CRT's.
fn one_table_product64(n: usize, a: &[u64], b: Option<&[u64]>, out: [&mut [u64]; 3], t: &Tuning) -> Result<(), Declined> {
    let len = out[0].len();
    stream(|gpu, state| {
        let ops = Operands::up(gpu, state, a, b, 8 * n as u64, 8 * n as u64)?;
        let (first, b) = ((&ops.a, a.len()), ops.b());
        // The kept tables are let go: this way is for a product they and it do not fit together.
        state.tables64 = Default::default();
        let mut res = Vec::new();
        for idx in 0..3 {
            let mut job = Job::new(gpu, t);
            let x = gpu.ensure(&mut state.points[idx], 8 * n as u64, USAGE)?;
            match idx {
                0 => one_prime64::<Q1>(state, &mut job, &x, first, b, n)?,
                1 => one_prime64::<Q2>(state, &mut job, &x, first, b, n)?,
                _ => one_prime64::<Q3>(state, &mut job, &x, first, b, n)?,
            }
            job.submit_wait(state)?;
            res.push(x);
        }
        let out_buffer = limbs_out(gpu, state, n)?;
        let mut job = Job::new(gpu, t);
        job.crt64(&res, &out_buffer, len, 0, n, &CRT64.scaled(n))?;
        let mapped = job.submit(state, &out_buffer, 24 * len as u64)?;
        read(&mapped, 24 * len as u64, |limbs| spread(limbs, out))
    })
}

// One prime's convolution on tables built for it in the one buffer every prime uses in turn.
#[allow(clippy::type_complexity)]
fn one_prime64<Q: NTTPrime64>(state: &mut State, job: &mut Job, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize) -> Result<(), Declined> {
    let table = TableSpec64::whole::<Q>(n, usize::MAX, n.max(1).trailing_zeros()).make::<Q>(job, &mut state.table64, &mut state.aux64)?;
    job.convolution64(x, a, b, n, &prime_words64::<Q>(), &table)
}

// The buffer the CRT leaves a product's limbs in: one the host maps where it shares the device's
// memory.
fn limbs_out(gpu: &Gpu, state: &mut State, n: usize) -> Result<wgpu::Buffer, Declined> {
    let read = if gpu.shared { wgpu::BufferUsages::MAP_READ } else { wgpu::BufferUsages::COPY_SRC };
    gpu.ensure(&mut state.out, 24 * n as u64, wgpu::BufferUsages::STORAGE | read)
}

// The limbs out as the CRT leaves them (lo, mid, hi one after another) into the caller's.
fn spread(limbs: &[u8], out: [&mut [u64]; 3]) {
    let ends = 8 * out[0].len();
    for (k, limb) in out.into_iter().enumerate() {
        as_bytes_mut(limb).copy_from_slice(&limbs[k * ends..(k + 1) * ends]);
    }
}

// One 60-bit prime's convolution of a product into its own buffer of points, the second operand's
// points (one buffer for every prime in turn) and its limbs where there is a b.
#[allow(clippy::type_complexity)]
fn prime64<Q: NTTPrime64>(gpu: &Gpu, state: &mut State, job: &mut Job, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize) -> Result<wgpu::Buffer, Declined> {
    let table = tables64::<Q>(gpu, state, n, &job.t)?;
    let x = gpu.ensure(&mut state.points[Q::IDX], 8 * n as u64, USAGE)?;
    job.convolution64(&x, a, b, n, &prime_words64::<Q>(), &table)?;
    Ok(x)
}

// A 60-bit product's arrays held as rows (`docs/ntt-gpu.md` section 4): the blocks the first `d`
// steps of its transform leave, `rows` of `len` points, `dc` of those steps' layers its core's. The
// column levels, [0, d), run on batches of the rows' columns, the row levels on each row alone, the
// same steps as the transform's, so the words are the CPU's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Split64 {
    pub(crate) d: usize,
    pub(crate) rows: usize,
    pub(crate) len: usize,
    pub(crate) dc: u32,
}

// The least depth of `steps` (a transform of n points) whose blocks hold at most `most` points.
fn split64(steps: &[Step64], n: usize, most: usize) -> Split64 {
    let (mut d, mut rows, mut dc) = (0, 1usize, 0);
    while n / rows > most.max(1) && d < steps.len() {
        match steps[d] {
            Step64::Stage { radix, .. } => rows *= radix as usize,
            step => {
                rows <<= step.layers();
                dc += step.layers();
            }
        }
        d += 1;
    }
    Split64 { d, rows, len: n / rows, dc }
}

// A 60-bit table as `Table64` lays it out, to be made on the device: its stages' twists (`levels`,
// which the host writes, at most a few hundred roots), then `blocks` core tables of 2^`cs` roots,
// which `roots_kernel64` makes from each block's first root at each depth (`twists`, block b's at
// depth d at b cs + d). So the host builds and holds none of the CPU's tables for the device, which
// are 16 bytes a point a prime, and a split product's row tables do not cross to it.
struct TableSpec64 {
    levels: Vec<Vec<[u64; 2]>>,
    blocks: usize,
    cs: u32,
    twists: Vec<[u64; 2]>,
}

impl TableSpec64 {
    // A whole transform of n points': its first `levels` stages' twists, then each outer block's core
    // table to 2^cs roots (all its core's, or the front of each for a split transform's columns).
    fn whole<Q: NTTPrime64>(n: usize, levels: usize, cs: u32) -> TableSpec64 {
        let n = n.max(1);
        let odd = n >> n.trailing_zeros();
        let twists = (0..odd).flat_map(|block| layer_roots64::<Q>(core_kind(odd, frequency(odd, block)), cs).into_iter().map(shoup_of64::<Q>));
        TableSpec64 { levels: stage_twists64::<Q>(n).into_iter().take(levels).collect(), blocks: odd, cs, twists: twists.collect() }
    }

    // Row r of a split transform's, as a transform of its own reads one. Split inside the stages, a
    // row holds whole cores and its blocks' share of each later stage's twists. Split inside the
    // core, it is a block of one: its root m + i is root (m 2^dc) + at m + i of its outer block's
    // core table (at its place among the 2^dc blocks there), which is that root at i = 0 times the
    // steps of i's bits, any table's. So one twist a depth makes it.
    fn row<Q: NTTPrime64>(n: usize, split: &Split64, r: usize) -> TableSpec64 {
        let k = n.trailing_zeros();
        let odd = n >> k;
        let twists = stage_twists64::<Q>(n);
        if split.d < twists.len() {
            let blocks = odd / split.rows;
            let levels = twists[split.d..].iter().map(|level| {
                let share = level.len() / split.rows;
                level[r * share..(r + 1) * share].to_vec()
            });
            let twists = (r * blocks..(r + 1) * blocks).flat_map(|block| layer_roots64::<Q>(core_kind(odd, frequency(odd, block)), k).into_iter().map(shoup_of64::<Q>));
            TableSpec64 { levels: levels.collect(), blocks, cs: k, twists: twists.collect() }
        } else {
            let per = split.rows / odd;
            let (kind, at) = (core_kind(odd, frequency(odd, r / per)), r % per);
            let (cs, dc) = (split.len.trailing_zeros(), split.dc);
            // Root (2^d 2^dc) + (at 2^d) of the outer block's table, from its layer's first.
            let (firsts, steps) = (layer_roots64::<Q>(kind, cs + dc), core_steps64::<Q>(cs + dc));
            let twists = (0..cs).map(|d| shoup_of64::<Q>(times_steps64::<Q>(firsts[(d + dc) as usize], at << d, &steps))).collect();
            TableSpec64 { levels: Vec::new(), blocks: 1, cs, twists }
        }
    }

    // On the device in the buffer in `slot`, made by a dispatch of `job` (the steps and twists it is
    // made from in the buffer in `aux`), which the job's later passes read.
    fn make<Q: NTTPrime64>(&self, job: &mut Job, slot: &mut Option<wgpu::Buffer>, aux: &mut Option<wgpu::Buffer>) -> Result<Table64, Declined> {
        debug_assert!(self.cs < 32 && self.twists.len() == self.blocks * self.cs as usize);
        let gpu = job.gpu;
        let (mut levels, mut t0) = (Vec::new(), 0);
        for level in &self.levels {
            levels.push(t0);
            t0 += level.len();
        }
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buffer = gpu.ensure(slot, 16 * (t0 + (self.blocks << self.cs)) as u64, usage)?;
        for (level, &at) in self.levels.iter().zip(&levels) {
            gpu.queue.write_buffer(&buffer, 16 * at as u64, as_bytes(level.as_flattened()));
        }
        // A step for each bit of an index under the top layer's, then the twists (and a root more,
        // so that the binding is never empty).
        let mut roots = core_steps64::<Q>(self.cs.saturating_sub(1));
        roots.resize(self.cs as usize, [0, 0]);
        roots.extend_from_slice(&self.twists);
        roots.push([0, 0]);
        let aux = gpu.ensure(aux, 16 * roots.len() as u64, usage)?;
        gpu.queue.write_buffer(&aux, 0, as_bytes(roots.as_flattened()));
        let mut words = prime_words64::<Q>();
        words[T0_64] = t0 as u32;
        words[CS64] = self.cs;
        let bounds = vec![(buffer.clone(), buffer.size()), (aux.clone(), aux.size())];
        job.pass64(job.key64(Kernel64::Roots), bounds, words, (self.blocks << self.cs, 1))?;
        Ok(Table64 { buffer, t0, cs: self.cs, levels })
    }
}

// Where a split product keeps an array's rows: a buffer of the device's a row, or the host's memory
// (out of core), the array's n words in order.
enum Store64<'a> {
    Device(Vec<wgpu::Buffer>),
    Host(&'a mut [u64]),
}

// A batch of columns from j0 put back into the rows it was gathered from, on the host.
fn scatter64(words: &mut [u64], got: &[u8], rows: usize, len: usize, j0: usize, b: usize) {
    for r in 0..rows {
        as_bytes_mut(&mut words[r * len + j0..r * len + j0 + b]).copy_from_slice(&got[8 * r * b..8 * (r + 1) * b]);
    }
}

// What a transform's first pass loads (`Job::run64`): an operand's limbs (`ops`), the words that say
// which of them each slot takes (at their places in the dispatch's numbers), whether the slots are a
// batch's of a split transform's columns (`Rows64::chunk`) and not a whole transform's, and whether
// a limb is brought under 2p (a mixed size) or 4p.
struct Load64 {
    ops: Bound,
    words: Vec<(usize, u32)>,
    batch: bool,
    two: bool,
}

// An operand's limbs on the device and their count, a row's to load where its one row is the whole
// transform: a's, and b's.
type RowLimbs64 = ((wgpu::Buffer, usize), Option<(wgpu::Buffer, usize)>);

// A split product's shape: its transform's steps each way (in the forward order), the split, and
// the columns a batch takes (a power of two that divides a row).
struct Rows64 {
    t: Tuning,
    n: usize,
    split: Split64,
    batch: usize,
    forward: Vec<Step64>,
    back: Vec<Step64>,
}

impl Rows64 {
    // A transform of n points split into rows of at most `cap` points (`split64`), its batches as
    // many columns as `device_batch64` says, a power of two that divides a row, held to `cap` too.
    fn new(n: usize, t: &Tuning, cap: usize) -> Rows64 {
        let (forward, back) = (steps64(n, loaded_under(n), false, t), steps64(n, 4, true, t));
        let split = split64(&forward, n, cap);
        // The largest power of two dividing a row, the batch's most, and the cap's share of the rows.
        let most = (1usize << split.len.trailing_zeros()).min(t.device_batch64).min((cap / split.rows).max(1));
        let batch = 1usize << (usize::BITS - 1 - most.max(1).leading_zeros());
        Rows64 { t: *t, n, split, batch, forward, back }
    }

    // The most points a piece of the product holds on the device, a row or a batch of every row's
    // columns: out of core the device holds a few of each at a time, so this is what to halve where
    // they do not fit. A smaller cap shrinks it until the rows outnumber the cap, where a batch of one
    // column is every row's point.
    fn piece(&self) -> usize {
        self.split.len.max(self.split.rows * self.batch)
    }

    // The columns a batch takes in a loop over every prime at once (`forward` of all three, `finish`):
    // a quarter of `batch`, so that its buffers for three primes, two sets in flight, hold no more
    // than one prime's batches did.
    fn narrow(&self) -> usize {
        (self.batch / 4).max(1)
    }

    // The log of the cores a row's blocks are: a row's own, or whole cores where it was split
    // inside the stages.
    fn row_k(&self) -> u32 {
        if self.split.d >= stages64(&self.forward) {
            self.split.len.trailing_zeros()
        } else {
            self.n.trailing_zeros()
        }
    }

    // Prime Q's columns' table (a whole transform's to the split's depth), in its place `p`, made in
    // a submission of its own and kept for the product. None where the split has no column levels.
    fn column_table<Q: NTTPrime64>(&self, gpu: &Gpu, state: &mut State, p: usize) -> Result<Option<Table64>, Declined> {
        if self.split.d == 0 {
            return Ok(None);
        }
        let mut job = Job::new(gpu, &self.t);
        let table = TableSpec64::whole::<Q>(self.n, self.split.d, self.split.dc).make::<Q>(&mut job, &mut state.column_tables64[p], &mut state.aux64)?;
        job.submit_wait(state)?;
        Ok(Some(table))
    }

    // A batch's view: the column levels each way on rows of b columns, on a columns' table.
    fn batch_view<'a>(&'a self, inv: bool, b: usize, table: &'a Table64) -> View64<'a> {
        let Split64 { d, rows, dc, .. } = self.split;
        View64 { steps: if inv { &self.back[..d] } else { &self.forward[..d] }, points: rows * b, k: dc + b.trailing_zeros(), table }
    }

    // What the batch of b columns from j0 loads of an operand's limbs: its slot r b + j (row r,
    // column j) is slot s = r len + j0 + j, which takes limb (n - s) mod n as a whole transform's load
    // does, or 0 past the operand. Only the rows from the first with a limb in the batch are sent, b
    // words a row (a run of the limbs turned about); under them a slot is 0 but slot 0, whose limb
    // the words tell where it is in the batch and not sent. In a balanced product that is half the
    // rows, the limbs and no more.
    fn chunk(&self, limbs: &[u64], j0: usize, b: usize, chunk: &mut Vec<u64>) -> Vec<(usize, u32)> {
        let Split64 { rows, len, .. } = self.split;
        let (n, la) = (self.n, limbs.len());
        // Row r's least limb in the batch is n - r len - j0 - (b - 1), which falls as r grows.
        let first = (0..rows).find(|&r| n - r * len - j0 - (b - 1) < la).unwrap_or(rows);
        chunk.clear();
        chunk.resize((rows - first) * b, 0);
        for (r, run) in (first..rows).zip(chunk.chunks_mut(b)) {
            // Slot r len + j0 + j takes limb top - j, where top is n itself only for slot 0's limb 0.
            let top = n - r * len - j0;
            let skip = (top + 1).saturating_sub(la);
            if top == n {
                run[0] = limbs[0];
            }
            let from = skip.max((top == n) as usize);
            if from < b {
                let (low, high) = (top + 1 - b, top + 1 - from);
                for (word, &limb) in run[from..].iter_mut().zip(limbs[low..high].iter().rev()) {
                    *word = limb;
                }
            }
        }
        let first_slot = j0 == 0 && first > 0;
        #[cfg(test)]
        reach64(if first == 0 { reached64::ROW0 } else { 0 } | if first_slot { reached64::FIRST } else { 0 } | if first == rows { reached64::NONE } else { 0 });
        vec![(SENT64, (first * b) as u32), (FIRST64, first_slot as u32), (LIMB0_64, limbs[0] as u32), (LIMB0_64 + 1, (limbs[0] >> 32) as u32)]
    }

    // The forward column levels of an operand's limbs on each of `primes` (its words and its columns'
    // table) into its array (`dests`, in turn), b columns a batch: each batch's limbs sent once
    // (`chunk`) and loaded by each prime's first pass. On the device the batches are put into the
    // arrays' rows by copies; out of core they are brought down into the host's rows, two batches in
    // flight, each on its own set of buffers.
    fn forward(&self, gpu: &Gpu, state: &mut State, limbs: &[u64], primes: &[([u32; WORDS64], &Table64)], dests: &mut [Store64], b: usize) -> Result<(), Declined> {
        let Split64 { rows, len, .. } = self.split;
        let bytes = 8 * (rows * b) as u64;
        let host = matches!(dests[0], Store64::Host(_));
        #[cfg(test)]
        reach64(if primes.len() == 3 { reached64::THREE } else if host { reached64::ONE_OUT } else { 0 });
        let put = |dests: &mut [Store64], got: &[u8], j0: usize| {
            for (p, dest) in dests.iter_mut().enumerate() {
                if let Store64::Host(words) = dest {
                    scatter64(words, &got[p * bytes as usize..(p + 1) * bytes as usize], rows, len, j0, b);
                }
            }
        };
        let (mut flight, mut chunk) = (None, Vec::new());
        for (i, j0) in (0..len).step_by(b).enumerate() {
            let set = if host { i % 2 } else { 0 };
            let words = self.chunk(limbs, j0, b, &mut chunk);
            let sent = 8 * chunk.len().max(1) as u64;
            let ops = gpu.ensure(&mut state.chunks64[set], sent, USAGE)?;
            gpu.queue.write_buffer(&ops, 0, as_bytes(&chunk));
            let load = Load64 { ops: (ops, sent), words, batch: true, two: loaded_under(self.n) == 2 };
            let mut job = Job::new(gpu, &self.t);
            let mut batches = Vec::new();
            for (p, ((prime, table), dest)) in primes.iter().zip(dests.iter()).enumerate() {
                let batch = gpu.ensure(&mut state.batches64[3 * set + p], bytes, USAGE)?;
                job.run64(&(batch.clone(), bytes), &self.batch_view(false, b, table), prime, false, Some(&load), false)?;
                if let Store64::Device(row) = dest {
                    for (r, row) in row.iter().enumerate() {
                        job.copy64(&batch, 8 * (r * b) as u64, row, 8 * j0 as u64, 8 * b as u64);
                    }
                }
                batches.push((batch, bytes));
            }
            if !host {
                job.submit_wait(state)?;
                continue;
            }
            let next = job.launch(state, &batches, set)?;
            hand64(&mut flight, Some((next, j0)), gpu, |got, at| put(dests, got, at))?;
        }
        hand64(&mut flight, None, gpu, |got, at| put(dests, got, at))
    }

    // Row r's levels of a convolution on its points `xr` and `yr` (x squared with no y): x's and y's
    // forward, their pointwise product, x's backward, on the row's own table (made in `set`'s
    // buffers). Where the split has no column levels the one row is the whole transform, and its
    // first passes load the limbs (`limbs`).
    #[allow(clippy::too_many_arguments)]
    fn row_job<'g, Q: NTTPrime64>(&self, gpu: &'g Gpu, state: &mut State, xr: &Bound, yr: Option<&Bound>, prime: &[u32; WORDS64], r: usize, set: usize, limbs: Option<&RowLimbs64>) -> Result<Job<'g>, Declined> {
        let Split64 { d, len, .. } = self.split;
        let mut job = Job::new(gpu, &self.t);
        let table = TableSpec64::row::<Q>(self.n, &self.split, r).make::<Q>(&mut job, &mut state.row_tables64[set], &mut state.row_aux64[set])?;
        if let Some((a, b)) = limbs {
            let b = match (b, yr) {
                (Some((limbs, len)), Some((y, _))) => Some((y, limbs, *len)),
                _ => None,
            };
            job.convolution64(&xr.0, (&a.0, a.1), b, self.n, prime, &table)?;
            return Ok(job);
        }
        let k = self.row_k();
        let (forward, back) = (View64 { steps: &self.forward[d..], points: len, k, table: &table }, View64 { steps: &self.back[d..], points: len, k, table: &table });
        job.convolve64(xr, yr, (&forward, &back), prime, [None, None])?;
        Ok(job)
    }

    // Prime Q's row levels of a product on its array x and y's (x squared with no y), each row on its
    // own (`row_job`): on the device a row at a time, out of core each row's x and y sent up and its
    // x brought down, two rows in flight. With no column levels the one row loads the limbs a and b.
    #[allow(clippy::too_many_arguments)]
    fn rows<Q: NTTPrime64>(&self, gpu: &Gpu, state: &mut State, x: &mut Store64, y: Option<&Store64>, limbs: Option<&RowLimbs64>) -> Result<(), Declined> {
        let prime = prime_words64::<Q>();
        let (rows, len) = (self.split.rows, self.split.len);
        let bytes = 8 * len as u64;
        match x {
            Store64::Device(xs) => {
                let ys = y.map(|y| if let Store64::Device(ys) = y { ys } else { unreachable!("every array of a product is kept alike") });
                for r in 0..rows {
                    let yr = ys.map(|ys| (ys[r].clone(), bytes));
                    self.row_job::<Q>(gpu, state, &(xs[r].clone(), bytes), yr.as_ref(), &prime, r, 0, limbs)?.submit_wait(state)?;
                }
                Ok(())
            }
            Store64::Host(xs) => {
                let ys = y.map(|y| if let Store64::Host(ys) = y { &**ys } else { unreachable!("every array of a product is kept alike") });
                let put = |xs: &mut [u64], got: &[u8], r: usize| as_bytes_mut(&mut xs[r * len..(r + 1) * len]).copy_from_slice(got);
                let mut flight = None;
                for r in 0..rows {
                    let set = r % 2;
                    let xr = gpu.ensure(&mut state.row64[2 * set], bytes, USAGE)?;
                    if limbs.is_none() {
                        gpu.queue.write_buffer(&xr, 0, as_bytes(&xs[r * len..(r + 1) * len]));
                    }
                    let yr = match ys {
                        Some(ys) => {
                            let yr = gpu.ensure(&mut state.row64[2 * set + 1], bytes, USAGE)?;
                            if limbs.is_none() {
                                gpu.queue.write_buffer(&yr, 0, as_bytes(&ys[r * len..(r + 1) * len]));
                            }
                            Some((yr, bytes))
                        }
                        None => None,
                    };
                    let job = self.row_job::<Q>(gpu, state, &(xr.clone(), bytes), yr.as_ref(), &prime, r, set, limbs)?;
                    let next = job.launch(state, &[(xr, bytes)], set)?;
                    hand64(&mut flight, Some((next, r)), gpu, |got, at| put(xs, got, at))?;
                }
                hand64(&mut flight, None, gpu, |got, at| put(xs, got, at))
            }
        }
    }

    // Every prime's backward column levels and the CRT, a batch of every row's columns at a time
    // (`narrow`): the three primes' batches (gathered from their rows on the device, sent up out of
    // core), each's levels on its columns' table, then the limbs of the batch's coefficients from
    // the three, brought down into lo, mid and hi, a row's run at a time (out of core two batches in
    // flight). So no prime's result comes down, and none goes up again for the CRT.
    #[allow(clippy::type_complexity)]
    fn finish(&self, gpu: &Gpu, state: &mut State, res: [&Store64; 3], columns: [Option<([u32; WORDS64], &Table64)>; 3], [lo, mid, hi]: [&mut [u64]; 3]) -> Result<(), Declined> {
        let Split64 { rows, len, .. } = self.split;
        let b = self.narrow();
        let (points, bytes) = (rows * b, 8 * (rows * b) as u64);
        let crt = CRT64.scaled(self.n);
        let total = lo.len();
        let mut put = |j0: usize, got: &[u8]| {
            for (k, limb) in [&mut *lo, &mut *mid, &mut *hi].into_iter().enumerate() {
                for r in 0..rows {
                    let c0 = r * len + j0;
                    if c0 >= total {
                        break;
                    }
                    let (count, from) = (b.min(total - c0), 8 * (k * points + r * b));
                    as_bytes_mut(&mut limb[c0..c0 + count]).copy_from_slice(&got[from..from + 8 * count]);
                }
            }
        };
        let host = matches!(res[0], Store64::Host(_));
        let (mut flight, mut gathered) = (None, Vec::with_capacity(if host { points } else { 0 }));
        for (i, j0) in (0..len).step_by(b).enumerate() {
            let set = if host { i % 2 } else { 0 };
            let mut job = Job::new(gpu, &self.t);
            let mut batches = Vec::new();
            for (p, (store, column)) in res.iter().zip(columns).enumerate() {
                let batch = gpu.ensure(&mut state.batches64[3 * set + p], bytes, USAGE)?;
                match store {
                    Store64::Device(row) => {
                        for (r, row) in row.iter().enumerate() {
                            job.copy64(row, 8 * j0 as u64, &batch, 8 * (r * b) as u64, 8 * b as u64);
                        }
                    }
                    Store64::Host(words) => {
                        gathered.clear();
                        for r in 0..rows {
                            gathered.extend_from_slice(&words[r * len + j0..r * len + j0 + b]);
                        }
                        gpu.queue.write_buffer(&batch, 0, as_bytes(&gathered));
                    }
                }
                if let Some((prime, table)) = column {
                    job.run64(&(batch.clone(), bytes), &self.batch_view(true, b, table), &prime, true, None, false)?;
                }
                batches.push(batch);
            }
            let out = gpu.ensure(&mut state.batch_out64[set], 3 * bytes, USAGE)?;
            job.crt64(&batches, &out, points, 0, points, &crt)?;
            if !host {
                let mapped = job.submit(state, &out, 3 * bytes)?;
                read(&mapped, 3 * bytes, |got| put(j0, got))?;
                continue;
            }
            let next = job.launch(state, &[(out, 3 * bytes)], set)?;
            hand64(&mut flight, Some((next, j0)), gpu, |got, at| put(at, got))?;
        }
        hand64(&mut flight, None, gpu, |got, at| put(at, got))
    }
}

// Out of core, two sets of buffers in turn: `next` (launched, with where its bytes go) takes the
// place of the one in flight before it, which lands by `put`. With no `next`, the last lands.
fn hand64<T>(flight: &mut Option<(InFlight64, T)>, next: Option<(InFlight64, T)>, gpu: &Gpu, put: impl FnOnce(&[u8], T)) -> Result<(), Declined> {
    match std::mem::replace(flight, next) {
        Some((landing, at)) => landing.land(gpu, |got| put(got, at)),
        None => Ok(()),
    }
}

// Prime p's rows (`Rows64::rows` for Q1, Q2 or Q3).
#[allow(clippy::too_many_arguments)]
fn rows_of64(rows: &Rows64, p: usize, gpu: &Gpu, state: &mut State, x: &mut Store64, y: Option<&Store64>, limbs: Option<&RowLimbs64>) -> Result<(), Declined> {
    match p {
        0 => rows.rows::<Q1>(gpu, state, x, y, limbs),
        1 => rows.rows::<Q2>(gpu, state, x, y, limbs),
        _ => rows.rows::<Q3>(gpu, state, x, y, limbs),
    }
}

// A 60-bit product on rows (`Rows64`), kept on the device or out of core in `scratch`. Each prime's
// columns' table is made first and kept for `finish`. Forward, an operand's limbs go up a batch at a
// time and load in the batch's first pass: out of core, where the scratch holds every prime's x and
// y at once (6n words, 3n for a square), the three primes' batches from one sending of them, and
// else a prime at a time, one y for the three in turn (4n words). With no column levels the one row
// loads the limbs, which go up once. Then each prime's rows, then every prime's backward column
// levels and the CRT together (`finish`).
fn product_rows64(rows: &Rows64, a: &[u64], b: Option<&[u64]>, out: [&mut [u64]; 3], scratch: Option<&mut [u64]>) -> Result<(), Declined> {
    #[cfg(test)]
    PIECE64.set(rows.piece());
    let n = rows.n;
    stream(|gpu, state| {
        let tables = [rows.column_table::<Q1>(gpu, state, 0)?, rows.column_table::<Q2>(gpu, state, 1)?, rows.column_table::<Q3>(gpu, state, 2)?];
        let words = [prime_words64::<Q1>(), prime_words64::<Q2>(), prime_words64::<Q3>()];
        let column = |p: usize| tables[p].as_ref().map(|table| (words[p], table));
        let (mut xs, mut ys, together) = match scratch {
            None => {
                let device = || -> Result<Store64<'static>, Declined> {
                    let buffers = (0..rows.split.rows).map(|_| gpu.ensure(&mut None, 8 * rows.split.len as u64, USAGE)).collect::<Result<_, _>>()?;
                    Ok(Store64::Device(buffers))
                };
                let ys = if b.is_some() { vec![device()?] } else { Vec::new() };
                ([device()?, device()?, device()?], ys, false)
            }
            Some(scratch) => {
                let together = scratch.len() >= if b.is_some() { 6 * n } else { 3 * n };
                let (x1, rest) = scratch.split_at_mut(n);
                let (x2, rest) = rest.split_at_mut(n);
                let (x3, rest) = rest.split_at_mut(n);
                let ys = match b {
                    Some(_) if together => {
                        let (y1, rest) = rest.split_at_mut(n);
                        let (y2, rest) = rest.split_at_mut(n);
                        vec![Store64::Host(y1), Store64::Host(y2), Store64::Host(&mut rest[..n])]
                    }
                    Some(_) => vec![Store64::Host(&mut rest[..n])],
                    None => Vec::new(),
                };
                ([Store64::Host(x1), Store64::Host(x2), Store64::Host(x3)], ys, together)
            }
        };
        if together {
            let three: Vec<_> = (0..3).filter_map(column).collect();
            if !three.is_empty() {
                rows.forward(gpu, state, a, &three, &mut xs, rows.narrow())?;
                if let Some(b) = b {
                    rows.forward(gpu, state, b, &three, &mut ys, rows.narrow())?;
                }
            }
        }
        let limbs = if rows.split.d == 0 {
            #[cfg(test)]
            reach64(reached64::WHOLE_ROW);
            let first = (gpu.upload(&mut state.limbs[0], a, 8)?, a.len());
            let second = match b {
                Some(b) => Some((gpu.upload(&mut state.limbs[1], b, 8)?, b.len())),
                None => None,
            };
            Some((first, second))
        } else {
            None
        };
        for (p, x) in xs.iter_mut().enumerate() {
            if let (false, Some(one)) = (together, column(p)) {
                rows.forward(gpu, state, a, &[one], std::slice::from_mut(x), rows.batch)?;
                if let (Some(y), Some(b)) = (ys.first_mut(), b) {
                    rows.forward(gpu, state, b, &[one], std::slice::from_mut(y), rows.batch)?;
                }
            }
            let y = if together { ys.get(p) } else { ys.first() };
            rows_of64(rows, p, gpu, state, x, y, limbs.as_ref())?;
        }
        rows.finish(gpu, state, [&xs[0], &xs[1], &xs[2]], [column(0), column(1), column(2)], out)
    })
}

// A prime's tables on the device for a transform of n points, by its place in the pool.
struct Upload<'a> {
    gpu: &'a Gpu,
    have: &'a mut Tables,
    n: usize,
}

impl NTTPrimeFn for Upload<'_> {
    type Out = Result<(Prime, Have), Declined>;
    fn call<P: NTTPrime32>(self) -> Self::Out {
        self.gpu.tables::<P>(self.have, self.n)
    }
}

// The tests' ways into the device: one prime's transform, one prime's convolution, and the
// arithmetic on cases of the test's.

/// `transform32` of `buf` on the device, mod P.
#[cfg(test)]
pub(crate) fn transform<P: NTTPrime32, D: super::twiddles::NTTDir>(buf: &mut [u32], t: &Tuning) -> Result<(), Declined> {
    let n = buf.len();
    let input = buf.to_vec();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let (prime, have) = gpu.tables::<P>(&mut state.tables[P::IDX], n)?;
        let x = gpu.upload(&mut state.points[0], &input, 0)?;
        job.transform(&x, n, &prime, &have, D::INV)?;
        Ok(x)
    };
    run(t, 4 * n as u64, work, |words| as_bytes_mut(buf).copy_from_slice(words))
}

/// `ntt_convolution32` (or its square, with no b) into `res` on the device, mod P.
#[cfg(test)]
pub(crate) fn convolution<P: NTTPrime32>(a: &[u64], b: Option<&[u64]>, res: &mut [u32], t: &Tuning) -> Result<(), Declined> {
    let n = res.len();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let (prime, have) = gpu.tables::<P>(&mut state.tables[P::IDX], n)?;
        let x = gpu.ensure(&mut state.points[0], 4 * n as u64, USAGE)?;
        let ops = Operands::up(gpu, state, a, b, 0, 4 * n as u64)?;
        job.convolution(&x, (&ops.a, a.len()), ops.b(), n, &prime, &have)?;
        Ok(x)
    };
    run(t, 4 * n as u64, work, |words| as_bytes_mut(res).copy_from_slice(words))
}

/// Operation `op` of the probe (`gpu.wgsl`) on each case of four words, mod P: two words a case,
/// under `mul32` from 64-bit products where `wide` and the device has them.
#[cfg(test)]
pub(crate) fn probe<P: NTTPrime32>(op: u32, cases: &[u32], wide: bool) -> Result<Vec<u32>, Declined> {
    let count = cases.len() / 4;
    let mut out = vec![0u32; 2 * count];
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let x = gpu.ensure(&mut state.points[0], 8 * count as u64, USAGE)?;
        let input = gpu.upload(&mut state.limbs[0], &cases[..4 * count], 0)?;
        let bounds = vec![(x.clone(), 8 * count as u64), (input, 16 * count as u64)];
        job.pass(job.key(Kernel::Probe), bounds, Prime::of::<P>().params(0, 0, op as usize), (count, 1))?;
        Ok(x)
    };
    run(&Tuning::preset(1).with_device_int64(wide as u32), 8 * count as u64, work, |words| as_bytes_mut(&mut out).copy_from_slice(words))?;
    Ok(out)
}

/// Operation `op` of the 60-bit probe (`gpu64.wgsl`) on each case of sixteen words (eight points,
/// then four roots of two), mod Q: eight words a case, in the device's 64-bit integers where
/// `native` and the device has them, else in pairs of 32-bit words. Also whether they were native.
#[cfg(test)]
pub(crate) fn probe64<Q: NTTPrime64>(op: u32, cases: &[u64], native: bool) -> Result<(Vec<u64>, bool), Declined> {
    let count = cases.len() / 16;
    let mut out = vec![0u64; 8 * count];
    let mut was = false;
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let x = gpu.ensure(&mut state.points[0], 64 * count as u64, USAGE)?;
        let input = gpu.upload(&mut state.limbs[0], &cases[..16 * count], 0)?;
        let bounds = vec![(x.clone(), 64 * count as u64), (input, 128 * count as u64)];
        let mut words = prime_words64::<Q>();
        words[OP64] = op;
        was = job.native;
        job.pass64(job.key64(Kernel64::Probe), bounds, words, (count, 1))?;
        Ok(x)
    };
    run(&Tuning::preset(1).with_device_native64(native as u32), 64 * count as u64, work, |words| as_bytes_mut(&mut out).copy_from_slice(words))?;
    Ok((out, was))
}

/// `transform64` of `buf` on the device, mod Q: forward from values under `takes` p's, or backward.
#[cfg(test)]
pub(crate) fn transform64<Q: NTTPrime64, D: super::twiddles::NTTDir>(buf: &mut [u64], takes: u64, t: &Tuning) -> Result<(), Declined> {
    let n = buf.len();
    let input = buf.to_vec();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let table = tables64::<Q>(gpu, state, n, t)?;
        let x = gpu.upload(&mut state.points[0], &input, 0)?;
        job.network64(&(x.clone(), 8 * n as u64), n, &prime_words64::<Q>(), &table, D::INV, takes, None, false)?;
        Ok(x)
    };
    run(t, 8 * n as u64, work, |words| as_bytes_mut(buf).copy_from_slice(words))
}

/// `ntt_convolution64` (or its square, with no b) into `res` on the device, mod Q.
#[cfg(test)]
pub(crate) fn convolution64<Q: NTTPrime64>(a: &[u64], b: Option<&[u64]>, res: &mut [u64], t: &Tuning) -> Result<(), Declined> {
    let n = res.len();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let table = tables64::<Q>(gpu, state, n, t)?;
        let x = gpu.ensure(&mut state.points[0], 8 * n as u64, USAGE)?;
        let ops = Operands::up(gpu, state, a, b, 0, 8 * n as u64)?;
        job.convolution64(&x, (&ops.a, a.len()), ops.b(), n, &prime_words64::<Q>(), &table)?;
        Ok(x)
    };
    run(t, 8 * n as u64, work, |words| as_bytes_mut(res).copy_from_slice(words))
}

/// A table the device makes for a transform of n points under `t` (`TableSpec64`), read back with
/// where its core tables start: the whole transform's, or, split into rows of at most `most` points
/// (the split returned), the columns' (`row` None) or row r's.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn table64<Q: NTTPrime64>(n: usize, split: Option<(usize, Option<usize>)>, t: &Tuning) -> Result<(Vec<[u64; 2]>, usize, Option<Split64>), Declined> {
    let (spec, split) = match split {
        None => (TableSpec64::whole::<Q>(n, usize::MAX, n.trailing_zeros()), None),
        Some((most, row)) => {
            let split = split64(&steps64(n, loaded_under(n), false, t), n, most);
            let spec = match row {
                None => TableSpec64::whole::<Q>(n, split.d, split.dc),
                Some(r) => TableSpec64::row::<Q>(n, &split, r),
            };
            (spec, Some(split))
        }
    };
    let t0: usize = spec.levels.iter().map(|level| level.len()).sum();
    let roots = t0 + (spec.blocks << spec.cs);
    let mut got = vec![[0u64; 2]; roots];
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        // A buffer the host can copy out of, which `make` takes as it is.
        gpu.ensure(&mut state.table64, 16 * roots as u64, USAGE)?;
        Ok(spec.make::<Q>(job, &mut state.table64, &mut state.aux64)?.buffer)
    };
    run(t, 16 * roots as u64, work, |words| as_bytes_mut(got.as_flattened_mut()).copy_from_slice(words))?;
    Ok((got, t0, split))
}

/// What a 60-bit transform of n points runs on this device under `t`: each trip's points, then its
/// core's passes (`schedule64`), and whether its words are the device's 64-bit integers. None with
/// no device.
#[cfg(test)]
pub(crate) fn passes64(n: usize, t: &Tuning) -> Option<(Vec<usize>, Passes64, bool)> {
    let job = Job::new(gpu()?, t);
    let steps = steps64(n, 16, false, &job.t);
    let Schedule64 { trips, passes, .. } = job.schedule64(&steps, n.trailing_zeros());
    let points = trips.iter().map(|trip| steps[trip.clone()].iter().map(|step| step.radix().unwrap_or(1) as usize).product()).collect();
    Some((points, passes, job.native))
}

/// The core passes of a transform of n points under `t` on this device (`schedule`), and whether
/// its products are 64-bit: what a test asks of its sizes. None with no device.
#[cfg(test)]
pub(crate) fn core_passes(n: usize, t: &Tuning) -> Option<(Passes, bool)> {
    let job = Job::new(gpu()?, t);
    Some((job.passes(n), job.wide))
}
