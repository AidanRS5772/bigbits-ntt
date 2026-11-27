//! The 30-bit tier's products on a GPU, through wgpu (`docs/ntt-gpu.md` section 3): every prime's
//! convolution and the CRT on the device, one upload of the operands and one download of the limbs.
//! The kernels (`gpu.wgsl`) are the CPU's `Lazy` steps, so they leave the words the CPU's kernels
//! leave where its policy is Shoup's, and the same residues everywhere.
//!
//! The device is the process's, found at the first product that asks for it. What it builds it keeps
//! for the process, as the twiddle caches do: each prime's tables as far as any product has needed
//! them (8 bytes a point), and buffers as large as any product has needed. One product is on it at a
//! time. Where there is no device, or it declines a product (its limits, its memory, an error), the
//! product runs on the CPU: `ntt_product` makes that choice, and none of it is an error to a caller.

#[cfg(target_endian = "big")]
compile_error!("the `wgpu` feature takes little-endian targets: limbs cross to the device as bytes");

use super::crt::{ScaledCrt32, CRT32, CRT_K, CRT_K_SHOUP, CRT_PRODUCTS};
use super::field::{shoup_pre, with_ntt_prime, Lazy, Montgomery, NTTPrime32, NTTPrimeFn, Red, Reduce, NTT_POOL_CNT};
use super::size::{NttSizes, NTT_MAX_PRIMES};
use super::twiddles::{dyn_ntt_table32, factors, legs, stages, Tables32};
use super::Tuning;
use std::collections::HashMap;
use std::fmt::Write;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};

const SHADER: &str = include_str!("gpu.wgsl");

// `mul32` of `gpu.wgsl`: from 16-bit halves, or one 64-bit product where the device has 64-bit
// integers and the tuning asks for them (`Tuning::device_int64`). The two give the same words.
const MUL32_HALVES: &str = "fn mul32(a: u32, b: u32) -> vec2<u32> {\n    return mul32_halves(a, b);\n}\n";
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
    let points = 1usize << t;
    points + points / 32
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
    let amask = (1u32 << a) - 1;
    for (f, &(e0, e1)) in phases.iter().enumerate() {
        let (first, last) = (f == 0, f + 1 == phases.len());
        let mut held: Vec<u32> = (a + e0..a + e1).collect();
        let mut extra = Vec::new();
        let mut bit = t;
        while held.len() + extra.len() < regs as usize {
            bit -= 1;
            if !held.contains(&bit) {
                extra.push(bit);
            }
        }
        extra.reverse();
        held.extend(extra);
        let threads: Vec<u32> = (0..t).filter(|bit| !held.contains(bit)).collect();
        out.push_str("    {\n");
        let _ = writeln!(out, "        let tu = {};", deposit("li", &threads));
        if strided {
            let _ = writeln!(out, "        let at = base + (tu & {amask}u) + ((tu >> {a}u) << lq);");
        } else {
            out.push_str("        let at = base + tu;\n");
        }
        for r in 0..m {
            let off: u32 = (0..regs).map(|i| ((r as u32 >> i) & 1) << held[i as usize]).sum();
            if strided {
                let _ = writeln!(out, "        let at{r} = at + {}u + ({}u << lq);", off & amask, off >> a);
            } else {
                let _ = writeln!(out, "        let at{r} = at + {off}u;");
            }
            let _ = writeln!(out, "        let u{r} = tu + {off}u;");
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

/// Why the device did not run something; a product it declines runs on the CPU, and the tests
/// print the reason.
#[derive(Debug)]
pub(crate) struct Declined(#[cfg_attr(not(test), allow(dead_code))] pub(crate) String);

fn declined(why: impl Into<String>) -> Declined {
    Declined(why.into())
}

// An error of the device's, with what it says of itself.
fn described(error: wgpu::Error) -> String {
    match error {
        wgpu::Error::OutOfMemory { .. } => "the device is out of memory".to_string(),
        wgpu::Error::Validation { description, .. } | wgpu::Error::Internal { description, .. } => description,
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
    key: Key,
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
    // Errors no scope caught (a lost device): the product they come in is declined.
    stray: Arc<Mutex<Option<String>>>,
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
    pipelines: HashMap<Key, wgpu::ComputePipeline>,
    tables: [Tables; NTT_POOL_CNT],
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
    let stride = (4 * CRT_WORDS as u64).div_ceil(align) * align;
    Some(Gpu { device, queue, name, limits, int64, broken, stray, shared, layouts, stride, state: Mutex::new(State::default()) })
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

    // The buffer in `slot` where it holds `bytes`, or a new one in its place.
    fn ensure(&self, slot: &mut Option<wgpu::Buffer>, bytes: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, Declined> {
        if let Some(buffer) = slot.as_ref().filter(|buffer| buffer.size() >= bytes) {
            return Ok(buffer.clone());
        }
        let size = bytes.max(1).next_multiple_of(256);
        if size > self.most(usage.contains(wgpu::BufferUsages::STORAGE)) {
            return Err(declined(format!("{bytes} bytes are past the device's limits")));
        }
        // The old one goes first, which is less memory at once.
        *slot = None;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        *slot = Some(buffer.clone());
        Ok(buffer)
    }

    // `words` written into the buffer in `slot`, made at least `bytes` where it is shorter.
    fn upload<T: Word>(&self, slot: &mut Option<wgpu::Buffer>, words: &[T], bytes: u64) -> Result<wgpu::Buffer, Declined> {
        let buffer = self.ensure(slot, bytes.max(std::mem::size_of_val(words) as u64), USAGE)?;
        self.queue.write_buffer(&buffer, 0, as_bytes(words));
        Ok(buffer)
    }

    // `f` with every error of the device caught: one declines. `f` leaves the buffer it mapped.
    fn scoped(&self, f: impl FnOnce() -> Result<wgpu::Buffer, Declined>) -> Result<wgpu::Buffer, Declined> {
        if let Some(why) = &self.broken {
            return Err(declined(why.clone()));
        }
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let got = f();
        let errors = [pollster::block_on(valid.pop()), pollster::block_on(memory.pop())];
        let stray = self.stray.lock().unwrap_or_else(|e| e.into_inner()).take();
        let error = errors.into_iter().flatten().map(described).next().or(stray);
        match (got, error) {
            (Ok(mapped), None) => Ok(mapped),
            (Ok(mapped), Some(why)) => {
                mapped.unmap();
                Err(declined(why))
            }
            (Err(why), _) => Err(why),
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
    fn pipeline<'s>(&self, pipelines: &'s mut HashMap<Key, wgpu::ComputePipeline>, key: Key) -> &'s wgpu::ComputePipeline {
        pipelines.entry(key).or_insert_with(|| {
            let constants = [("GROUP", key.group as f64)];
            let entry = key.entry();
            let source = wgpu::ShaderSource::Wgsl(Gpu::source(&key).into());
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
    binds: Vec<Binds>,
    steps: Vec<Step>,
    uniforms: Vec<u32>,
}

impl<'g> Job<'g> {
    fn new(gpu: &'g Gpu, t: &Tuning) -> Self {
        // The tuning's workgroup, a power of two, under what the device takes.
        let most = gpu.limits.max_compute_invocations_per_workgroup.min(gpu.limits.max_compute_workgroup_size_x).max(1);
        let group = t.device_group.min(1 << (31 - most.leading_zeros()));
        let wide = t.device_int64 != 0 && gpu.int64;
        Job { gpu, group, layers: t.device_layers, columns: t.device_columns, wide, binds: Vec::new(), steps: Vec::new(), uniforms: Vec::new() }
    }

    // `kernel`'s pipeline under this job's workgroups and products, for a kernel whose code is
    // written for nothing more.
    fn key(&self, kernel: Kernel) -> Key {
        Key { kernel, layers: 0, regs: 0, strided: false, odd: 0, load: false, pair: false, primes: 0, group: self.group, wide: self.wide }
    }


    // A dispatch of `count` threads a block, over `blocks` blocks, told `words` with its count and
    // row at `at`. Nothing where there is nothing to do.
    fn push(&mut self, key: Key, binds: Binds, mut words: Vec<u32>, at: usize, (count, blocks): (usize, usize)) -> Result<(), Declined> {
        if count == 0 || blocks == 0 {
            return Ok(());
        }
        let most = self.gpu.limits.max_compute_workgroups_per_dimension.max(1) as usize;
        let groups = count.div_ceil(self.group as usize);
        let x = groups.min(most);
        let y = groups.div_ceil(x);
        if y > most || blocks > most {
            return Err(declined(format!("a pass of {count} threads is past the device's grid")));
        }
        words[at] = count as u32;
        words[at + 1] = (x * self.group as usize) as u32;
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
        self.push(key, Binds { access, at: 0, words: PARAM_WORDS, bounds }, words.to_vec(), COUNT, shape)
    }

    // An operand's limbs into a transform of n points: limb j at slot (n - j) mod n.
    fn load(&mut self, x: &Bound, n: usize, (limbs, len): &(Bound, usize), prime: &Prime) -> Result<(), Declined> {
        let mut words = prime.params(0, n, 0);
        words[LIMBS] = *len as u32;
        self.pass(self.key(Kernel::Load), vec![x.clone(), limbs.clone()], words, (n, 1))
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
        self.push(Key { primes: crt.primes() as u32, ..self.key(Kernel::Crt) }, binds, words, 0, (len, 1))
    }

    // The passes submitted, then `bytes` of `from` mapped: `from` itself where it can be, or else its
    // copy in the staging buffer. The caller reads the buffer returned where no error came of this.
    fn submit(self, state: &mut State, from: &wgpu::Buffer, bytes: u64) -> Result<wgpu::Buffer, Declined> {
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
            gpu.pipeline(&mut state.pipelines, step.key);
        }
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for step in &self.steps {
                pass.set_pipeline(&state.pipelines[&step.key]);
                pass.set_bind_group(0, &groups[step.binds], &[step.offset]);
                pass.dispatch_workgroups(step.grid[0], step.grid[1], step.grid[2]);
            }
        }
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
        let waited = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let why = match (waited, mapped.try_recv()) {
            (Ok(_), Ok(Ok(()))) => return Ok(staging),
            (Err(error), _) => error.to_string(),
            (_, Ok(Err(error))) => error.to_string(),
            (_, Err(_)) => "the device's work was waited for and the map did not come".to_string(),
        };
        // A map that is pending or failed is let go, so the next product can copy into it.
        staging.unmap();
        Err(declined(why))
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
}

// The device's `work` under its error scopes, one submission, and `bytes` of the buffer it leaves
// read by `read_out`, all under the state's lock: held until that buffer is read, or another thread
// would write into it while it is mapped.
fn run(t: &Tuning, bytes: u64, work: impl FnOnce(&Gpu, &mut State, &mut Job) -> Result<wgpu::Buffer, Declined>, read_out: impl FnOnce(&[u8])) -> Result<(), Declined> {
    let gpu = gpu().ok_or_else(|| declined("no adapter"))?;
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    let state = &mut *state;
    let mapped = gpu.scoped(|| {
        let mut job = Job::new(gpu, t);
        let from = work(gpu, state, &mut job)?;
        job.submit(state, &from, bytes)
    })?;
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
        let first = gpu.upload(&mut state.limbs[0], a, 8 * most)?;
        let second = match b {
            Some(b) => Some((gpu.upload(&mut state.limbs[1], b, 8 * most)?, gpu.ensure(&mut state.second, 4 * most, USAGE)?, b.len())),
            None => None,
        };
        let mut res = Vec::new();
        for (slot, (&idx, &n)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
            let (prime, have) = with_ntt_prime(idx, Upload { gpu, have: &mut state.tables[idx], n })?;
            let x = gpu.ensure(&mut state.points[slot], 4 * n as u64, USAGE)?;
            let b = second.as_ref().map(|(limbs, y, len)| (y, limbs, *len));
            job.convolution(&x, (&first, a.len()), b, n, &prime, &have)?;
            res.push((x, n));
        }
        let read = if gpu.shared { wgpu::BufferUsages::MAP_READ } else { wgpu::BufferUsages::COPY_SRC };
        let out = gpu.ensure(&mut state.out, 24 * most, wgpu::BufferUsages::STORAGE | read)?;
        job.crt(&res, &out, len, &crt)?;
        Ok(out)
    };
    run(t, 24 * len as u64, work, |limbs| {
        let (ends, at) = (8 * len, [&mut *lo, &mut *mid, &mut *hi]);
        for (k, limb) in at.into_iter().enumerate() {
            as_bytes_mut(limb).copy_from_slice(&limbs[k * ends..(k + 1) * ends]);
        }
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
        let first = gpu.upload(&mut state.limbs[0], a, 0)?;
        let second = match b {
            Some(b) => Some((gpu.ensure(&mut state.second, 4 * n as u64, USAGE)?, gpu.upload(&mut state.limbs[1], b, 0)?, b.len())),
            None => None,
        };
        job.convolution(&x, (&first, a.len()), second.as_ref().map(|(y, limbs, len)| (y, limbs, *len)), n, &prime, &have)?;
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

/// The core passes of a transform of n points under `t` on this device (`schedule`), and whether
/// its products are 64-bit: what a test asks of its sizes. None with no device.
#[cfg(test)]
pub(crate) fn core_passes(n: usize, t: &Tuning) -> Option<(Passes, bool)> {
    let job = Job::new(gpu()?, t);
    Some((job.passes(n), job.wide))
}
