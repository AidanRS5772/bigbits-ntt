//! Either tier's products and spectra on a GPU, through wgpu. The kernels run the CPU's steps
//! (`Lazy`'s on the pool's tier, `steps64` on the 60-bit), so they leave the CPU's words. The device
//! and what it builds are kept for the process; a missing or declining device sends `ntt_product` to
//! the CPU.

#[cfg(target_endian = "big")]
compile_error!("the `wgpu` feature takes little-endian targets: limbs cross to the device as bytes");

use super::convolution::Out;
use super::crt::{Carry, ScaledCrt32, ScaledCrt64, CRT32, CRT64, CRT_BIAS, CRT_DEVICE_WORDS, CRT_K, CRT_K_SHOUP, CRT_OFFSET, CRT_PRODUCTS};
use super::field::{mod_mul32, shoup_of64, shoup_pre, with_ntt_prime, Montgomery, NTTPrime32, NTTPrime64, NTTPrimeFn, NTT_POOL_CNT, NTT_PRIMES64, Q1, Q2, Q3, QUOTIENT_STEP};
use super::size::{NttSizes, NTT_MAX_PRIMES};
use super::transform::{frequency, loaded_under, stage_twists64, steps64, Step64};
use super::twiddles::{core_kind, core_steps64, layer_roots64, legs, ntt_root32, stages, times_steps64};
use super::{capped, Tuning};
use std::collections::HashMap;
use std::fmt::Write;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};

const SHADER: &str = include_str!("gpu.wgsl");

// The 60-bit tier's steps over a word, and the word as native 64-bit integers or pairs of u32
// (`device_native64`). Each module then names the host's `settled` (`QUOTIENT_STEP`), so the device
// leaves the host's words.
const SHADER64: &str = include_str!("gpu64.wgsl");
const NATIVE64: &str = include_str!("gpu64_native.wgsl");
const PAIRS64: &str = include_str!("gpu64_pairs.wgsl");
fn word64(native: bool) -> String {
    if native { NATIVE64.to_string() } else { format!("{PAIRS64}\n{MUL32_HALVES}") }
}

const SETTLED64: &str = if QUOTIENT_STEP {
    "fn settled(v: W) -> W {\n    return settled_step(v);\n}\n"
} else {
    "fn settled(v: W) -> W {\n    return settled_subtracts(v);\n}\n"
};

// `mul32`: a b as (low, high), from four 16-bit products or one 64-bit product (`device_int64`): the
// same words.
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

// Kernels written out per pipeline with no loop: with naga's loop counters Metal kept loops and spilled
// the points to memory, at twice the time.

// `layers` core layers on thread g: the 2^layers points at + i q (q = 2^len), one read to one write.
// Forward widest first (`gs`), backward narrowest first (`ct`); pair i of half-size s q takes twiddle
// [s q + j + i q], half-size 1 folds.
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
        // Only half-size 1 can have twiddle 1, and only where q is 1.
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

// Words of a 2^t tile in workgroup memory: one pad word each 32, so a contiguous pass's narrowest phase
// hits distinct banks.
fn tile_words(t: u32) -> usize {
    padded_words(t, 5)
}

fn padded_words(t: u32, pad: u32) -> usize {
    (1usize << t) + ((1usize << t) >> pad)
}

// A tile pass phase's places: the point bits each thread holds (the phase's layers, then the tile's
// highest other bits) and the bits its index is spread over.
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

fn phase_base(out: &mut String, pad: &str, threads: &[u32], a: u32, strided: bool) {
    let _ = writeln!(out, "{pad}let tu = {};", deposit("li", threads));
    if strided {
        let _ = writeln!(out, "{pad}let at = base + (tu & {}u) + ((tu >> {a}u) << lq);", (1u32 << a) - 1);
    } else {
        let _ = writeln!(out, "{pad}let at = base + tu;");
    }
}

fn phase_point(out: &mut String, pad: &str, r: usize, held: &[u32], a: u32, strided: bool) {
    let off: u32 = held.iter().enumerate().map(|(i, &bit)| ((r as u32 >> i) & 1) << bit).sum();
    if strided {
        let _ = writeln!(out, "{pad}let at{r} = at + {}u + ({}u << lq);", off & ((1u32 << a) - 1), off >> a);
    } else {
        let _ = writeln!(out, "{pad}let at{r} = at + {off}u;");
    }
    let _ = writeln!(out, "{pad}let u{r} = tu + {off}u;");
}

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

// `layers` core layers a tile at a time: 2^t points in workgroup memory, `regs` layers between
// exchanges, 2^regs points a thread. A strided pass (q = 2^len) takes 2^a adjacent columns of a block,
// rows j + i q; a contiguous one (q = 1) whole blocks. A thread's remaining tile bits come from its
// index, lowest first, so reads run along rows. The same steps as a pass in registers, on the same
// words. Paired (`key.pair`): both operands' forward pass, each twiddle read once (y at 3, limbs at 4
// and 5).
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

// The passes either side of the pointwise product and the product in one kernel: the forward run's last
// phase and the backward run's first hold the same registers.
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
        out.push_str("    workgroupBarrier();\n");
    }
    tile_runs(out, key, false, &[x]);
    for r in 0..1usize << key.regs {
        let _ = writeln!(out, "    v{r} = mont(v{r}, {}{r}, p, pr.pinv);", if pair { "w" } else { "v" });
    }
    tile_runs(out, key, true, &[("v", End::Registers, End::Buffer("x"), "tile")]);
    out.push_str("}\n\n");
}

// Where a run of phases reads and writes: a buffer, the registers of the run before/after, or an
// operand's limbs.
#[derive(Clone, Copy)]
enum End {
    Buffer(&'static str),
    Registers,
    Limbs(&'static str),
}

fn registers(out: &mut String, regs: u32, lanes: &[(&str, End, End, &str)]) {
    for r in 0..1usize << regs {
        for &(v, ..) in lanes {
            let _ = writeln!(out, "    var {v}{r} = 0u;");
        }
    }
}

// `load_slot`: slot s takes limb (n - s) mod n's residue, or 0 past the operand (`load32`);
// `load_slot2` for a pair's second operand.
fn load_slot(out: &mut String, ops: &str, count: &str, second: bool) {
    let tail = if second { "2" } else { "" };
    let _ = writeln!(out, "fn load_slot{tail}(s: u32) -> u32 {{\n    let i = select(pr.n - s, 0u, s == 0u);\n    var v = 0u;");
    let _ = writeln!(out, "    if (i < pr.{count}) {{\n        v = load_residue({ops}[2u * i], {ops}[2u * i + 1u], pr.p, pr.p2, pr.r, pr.rp);\n    }}\n    return v;\n}}\n");
}

fn operand(out: &mut String, binding: u32, second: bool) {
    let tail = if second { "2" } else { "" };
    let _ = writeln!(out, "@group(0) @binding({binding}) var<storage, read> ops{tail}: array<u32>;\n");
    load_slot(out, &format!("ops{tail}"), &format!("limbs{tail}"), second);
}

fn load_kernel(out: &mut String, key: &Key) {
    load_slot(out, "src", "limbs", false);
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let s = index(id);\n    if (s >= pr.count) {\n        return;\n    }\n    x[s] = load_slot(s);\n}\n\n");
}

// A 30-bit table's roots and `Lazy` Shoup second words on the device: core (`pr.len == 0`,
// `fill_core32`) or an outer stage (`pr.len == len / radix`, `fill_stage`), each built from
// `O(log n)` step roots in `src` without populating the host twiddle cache.
fn roots_kernel32(out: &mut String, key: &Key) {
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str(
        "    let e = index(id);
    if (e >= pr.count) {
        return;
    }
    let p = pr.p;
    var w = 1u;
    if (pr.len == 0u) {
        if (e > 1u) {
            let d = firstLeadingBit(e);
            var rest = e ^ (1u << d);
            if (rest != 0u) {
                let top = d + 1u;
                let t0 = countTrailingZeros(rest);
                w = src[2u * (top - t0)];
                rest = rest & (rest - 1u);
                loop {
                    if (rest == 0u) {
                        break;
                    }
                    let t = countTrailingZeros(rest);
                    let m = top - t;
                    let r = mul_shoup(w, src[2u * m], src[2u * m + 1u], p);
                    w = min(r, r - p);
                    rest = rest & (rest - 1u);
                }
            }
        }
    } else {
        let m = pr.len;
        var q = 1u;
        var j = e;
        loop {
            if (j < m) {
                break;
            }
            j -= m;
            q += 1u;
        }
        var rest = q * j;
        if (rest != 0u) {
            let t0 = countTrailingZeros(rest);
            w = src[2u * t0];
            rest = rest & (rest - 1u);
            loop {
                if (rest == 0u) {
                    break;
                }
                let t = countTrailingZeros(rest);
                let r = mul_shoup(w, src[2u * t], src[2u * t + 1u], p);
                w = min(r, r - p);
                rest = rest & (rest - 1u);
            }
        }
    }
    let x4 = w << 2u;
    let qu = x4 + mulhi(x4, pr.limbs);
    let left = 0u - qu * p;
    let wp = qu + u32(left >= p);
    x[e] = w;
    x[pr.half + e] = wp;
}

",
    );
}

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

// A tile pass's phases on one or several operands, each twiddle read once for all.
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

// A size's outer stages in one trip: thread j < q = n / odd holds points j + m q and runs every stage
// on them, the same steps on the same words as the stages' passes.
fn trip_kernel(out: &mut String, key: &Key) {
    let odd = key.odd as usize;
    let inv = key.kernel == Kernel::TripBwd;
    // In the host tables' order.
    let radices: Vec<usize> = stages(odd).0.iter().map(|&(radix, _)| radix).filter(|&radix| radix != 0).collect();
    let tables = ["src", "tw2", "tw3"];
    for (s, name) in tables.iter().enumerate().take(radices.len()).skip(1) {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> {name}: array<u32>;", s + 2);
    }
    // Paired: y at 5, limbs at 6 and 7.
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

// A core's passes, widest first: (layers, quarter's log, None in registers or Some(strided) in tiles).
pub(crate) type Passes = Vec<(u32, u32, Option<bool>)>;

// The core's passes for 2^k-point blocks. Where a block and workgroup memory hold a tile of 2^t, every
// pass but the last strides over at least `columns` columns and the last takes up to t layers: the
// fewest passes, layers spread evenly. Elsewhere passes of `regs` layers in registers.
fn tile_workgroup_bytes(t: u32) -> u64 {
    (4 * tile_words(t) as u64).next_multiple_of(16)
}

fn schedule(k: u32, regs: u32, group: u32, columns: u32, storage: u32) -> Passes {
    let t = group.trailing_zeros() + regs;
    let mut passes = Vec::new();
    if t > regs && k >= t && tile_workgroup_bytes(t) <= storage as u64 {
        let wide = t - columns.trailing_zeros().min(t - 1);
        let count = if k <= t { 1 } else { 1 + (k - t).div_ceil(wide) };
        let mut rest = k;
        for left in (1..=count).rev() {
            let layers = (if left == 1 { t } else { wide }).min(rest.div_ceil(left));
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

// Coefficient t's limbs: Garner's digits under `Lazy`, then summed in 32-bit columns
// (`assemble_words`). With `CARRY`, each workgroup carries its limbs in shared memory and writes
// one limb a coefficient plus its two-limb carry tail at `[n..]`.
fn crt_kernel(out: &mut String, key: &Key) {
    let primes = key.primes as usize;
    let signed = key.flags & SIGNED != 0;
    let carry = key.flags & CARRY != 0;
    let group = key.group;
    if carry {
        let _ = writeln!(out, "var<workgroup> sh_c1: array<vec2<u32>, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_c2: array<vec2<u32>, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_k: array<u32, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_gp0: array<u32, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_gp1: array<u32, {group}u>;\n");
    }
    if carry {
        let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {{", key.entry());
        out.push_str("    let t = id.x + id.y * crt.row;\n    let n = crt.count;\n    let lid = local.x;\n    let wg = t / GROUP;\n");
        out.push_str("    var c0 = vec2<u32>(0u, 0u);\n    var c1 = vec2<u32>(0u, 0u);\n    var c2 = vec2<u32>(0u, 0u);\n    if (t < n) {\n    let s = crt.at + t;\n");
    } else {
        let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
        out.push_str("    let t = id.x + id.y * crt.row;\n    let n = crt.count;\n    if (t >= n) {\n        return;\n    }\n    let s = crt.at + t;\n");
    }
    for j in 0..primes {
        let tri = j * (j + 1) / 2;
        let (k, kp) = (CRT_K + tri, CRT_K_SHOUP + tri);
        let _ = writeln!(out, "    let p{j} = crt_word({j}u);\n    let q{j} = 2u * p{j};");
        let _ = writeln!(out, "    var e{j} = mul_shoup(r{j}[s], crt_word({}u), crt_word({}u), p{j});", k + j, kp + j);
        // Signed: 2^bits's share of digit j's term.
        if signed {
            let _ = writeln!(out, "    e{j} = fold(e{j} + crt_word({}u), q{j});", CRT_BIAS + j);
        }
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
    // Signed: 2^bits off the 192-bit value.
    if signed {
        out.push_str("    var borrow = 0u;\n");
        for k in 0..6 {
            let _ = writeln!(out, "    {{ let o = crt_word({}u); let d = sum{k}.x - o; let b = u32(sum{k}.x < o) | u32(d < borrow); sum{k}.x = d - borrow; borrow = b; }}", CRT_OFFSET + k);
        }
    }
    if carry {
        out.push_str("    c0 = vec2<u32>(sum0.x, sum1.x);\n    c1 = vec2<u32>(sum2.x, sum3.x);\n    c2 = vec2<u32>(sum4.x, sum5.x);\n    }\n");
        out.push_str(
            "    sh_c1[lid] = c1;
    sh_c2[lid] = c2;
    workgroupBarrier();
    var b = vec2<u32>(0u, 0u);
    if (lid >= 1u) { b = sh_c1[lid - 1u]; }
    var c = vec2<u32>(0u, 0u);
    if (lid >= 2u) { c = sh_c2[lid - 2u]; }
    let ab = add64_c(c0, b);
    let abc = add64_c(ab.xy, c);
    let sv = abc.xy;
    sh_k[lid] = ab.z + abc.z;
    workgroupBarrier();
    var kin = 0u;
    if (lid >= 1u) { kin = sh_k[lid - 1u]; }
    let vg = add64_c(sv, vec2<u32>(kin, 0u));
    let v = vg.xy;
    let pv = u32(v.x == 0xffffffffu && v.y == 0xffffffffu);
    var gp = vg.z | (pv << 1u);
    sh_gp0[lid] = gp;
    workgroupBarrier();
",
        );
        let steps = group.trailing_zeros();
        for s in 0..steps {
            let d = 1u32 << s;
            let (src, dst) = if s % 2 == 0 { ("sh_gp0", "sh_gp1") } else { ("sh_gp1", "sh_gp0") };
            let _ = writeln!(
                out,
                "    {{ var prev = 0u; if (lid >= {d}u) {{ prev = {src}[lid - {d}u]; }} gp = (gp & 1u) | ((gp >> 1u) & (prev & 1u)) | ((gp & prev) & 2u); {dst}[lid] = gp; workgroupBarrier(); }}"
            );
        }
        let fin = if steps.is_multiple_of(2) { "sh_gp0" } else { "sh_gp1" };
        let _ = writeln!(
            out,
            "    var cin = 0u;
    if (lid >= 1u) {{ cin = {fin}[lid - 1u] & 1u; }}
    let out_l = add64_c(v, vec2<u32>(cin, 0u)).xy;
    if (t < n) {{
        limbs[2u * t] = out_l.x;
        limbs[2u * t + 1u] = out_l.y;
    }}
    if (wg * GROUP < n && lid == min(GROUP, n - wg * GROUP) - 1u) {{
        var tc2 = vec2<u32>(0u, 0u);
        if (lid >= 1u) {{ tc2 = sh_c2[lid - 1u]; }}
        let s0 = add64_c(sh_c1[lid], tc2);
        let s1 = add64_c(s0.xy, vec2<u32>(sh_k[lid] + ({fin}[lid] & 1u), 0u));
        let tail1 = add64_c(sh_c2[lid], vec2<u32>(s0.z + s1.z, 0u)).xy;
        let base = 2u * n + 4u * wg;
        limbs[base] = s1.x;
        limbs[base + 1u] = s1.y;
        limbs[base + 2u] = tail1.x;
        limbs[base + 3u] = tail1.y;
    }}
}}
"
        );
    } else {
        out.push_str("    limbs[2u * t] = sum0.x;\n    limbs[2u * t + 1u] = sum1.x;\n");
        out.push_str("    limbs[2u * (n + t)] = sum2.x;\n    limbs[2u * (n + t) + 1u] = sum3.x;\n");
        out.push_str("    limbs[2u * (2u * n + t)] = sum4.x;\n    limbs[2u * (2u * n + t) + 1u] = sum5.x;\n}\n\n");
    }
}

// A term's flags: `FRESH` writes the sum, `MINUS` subtracts, `TWISTED` multiplies by the run's table
// entry and constant, `PLAIN` by nothing, `WIDE` reduces an incoming 60-bit forward accumulator from
// [0, 16p) to [0, 4p). CRT: `SIGNED`, `CARRY`.
const FRESH: u32 = 1;
const MINUS: u32 = 2;
const TWISTED: u32 = 4;
const PLAIN: u32 = 8;
const SIGNED: u32 = 16;
const CARRY: u32 = 32;
const WIDE: u32 = 64;

fn scale_kernel(out: &mut String, key: &Key) {
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= pr.count) {\n        return;\n    }\n    x[i] = mul_shoup(x[i], pr.limbs2, pr.kp, pr.p);\n}\n\n");
}

// A term into `x` on one prime, kept narrow: `add_range`, `twisted_range` and `settle` under `Lazy`,
// flags as literals.
fn term_kernel(out: &mut String, key: &Key) {
    let flags = key.flags;
    out.push_str("@group(0) @binding(3) var<storage, read> ys: array<u32>;\n");
    if flags & TWISTED != 0 {
        out.push_str("@group(0) @binding(4) var<storage, read> twist: array<u32>;\n@group(0) @binding(5) var<storage, read> runs: array<u32>;\n");
    }
    let _ = writeln!(out, "\n@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= pr.count) {\n        return;\n    }\n    let prod = mont(src[i], ys[i], pr.p, pr.pinv);\n");
    if flags & TWISTED != 0 {
        // The run's table at `len` (w, then second words), its constants at `limbs`.
        out.push_str("    let run = 1u << pr.n;\n    let l = pr.len + (i & (run - 1u));\n    let g = pr.limbs + 2u * (i >> pr.n);\n");
        out.push_str("    let t = mul_shoup(mul_shoup(prod, twist[l], twist[l + run], pr.p), runs[g], runs[g + 1u], pr.p);\n");
    } else if flags & PLAIN != 0 {
        out.push_str("    let t = prod;\n");
    } else {
        out.push_str("    let t = mul_shoup(prod, pr.limbs2, pr.kp, pr.p);\n");
    }
    out.push_str(if flags & FRESH != 0 { "    let before = 0u;\n" } else { "    let before = x[i];\n" });
    out.push_str(if flags & MINUS != 0 { "    x[i] = fold(before + pr.p2 - t, pr.p2);\n}\n\n" } else { "    x[i] = fold(before + t, pr.p2);\n}\n\n" });
}

// Fused terms into `x` on one 30-bit prime: loads each distinct operand once, accumulates all terms
// in a register, and writes `x[i]` once. Per-term parameters live at `meta[pr.len + 4 * j ..]`.
fn terms_kernel(out: &mut String, key: &Key) {
    let ops = key.ops as usize;
    let count = key.terms_len as usize;
    let fresh = key.flags & FRESH != 0;
    let twisted = key.flags & TWISTED != 0;
    for op in 1..ops {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> op{op}: array<u32>;", 2 + op);
    }
    let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> tinfo: array<u32>;", 2 + ops);
    if twisted {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> twist: array<u32>;", 3 + ops);
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> runs: array<u32>;", 4 + ops);
    }
    let _ = writeln!(out, "\n@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= pr.count) {\n        return;\n    }\n");
    out.push_str("    let v0 = src[i];\n");
    for op in 1..ops {
        let _ = writeln!(out, "    let v{op} = op{op}[i];");
    }
    out.push_str(if fresh { "    var acc_v = 0u;\n" } else { "    var acc_v = x[i];\n" });
    for j in 0..count {
        let op = key.terms[j];
        let tf = op.flags as u32;
        let _ = writeln!(out, "    {{\n        let prod = mont(v{}, v{}, pr.p, pr.pinv);", op.x, op.y);
        if tf & TWISTED != 0 {
            let _ = writeln!(out, "        let m = pr.len + {}u;", 4 * j);
            out.push_str("        let log_run = tinfo[m];\n        let run = 1u << log_run;\n");
            out.push_str("        let l = tinfo[m + 1u] + (i & (run - 1u));\n        let g = tinfo[m + 2u] + 2u * (i >> log_run);\n");
            out.push_str("        let t = mul_shoup(mul_shoup(prod, twist[l], twist[l + run], pr.p), runs[g], runs[g + 1u], pr.p);\n");
        } else if tf & PLAIN != 0 {
            out.push_str("        let t = prod;\n");
        } else {
            let _ = writeln!(out, "        let m = pr.len + {}u;", 4 * j);
            out.push_str("        let t = mul_shoup(prod, tinfo[m], tinfo[m + 1u], pr.p);\n");
        }
        let first_fresh = fresh && j == 0;
        let minus = tf & MINUS != 0;
        out.push_str(match (first_fresh, minus) {
            (true, false) => "        acc_v = t;\n    }\n",
            (true, true) => "        acc_v = fold(pr.p2 - t, pr.p2);\n    }\n",
            (false, false) => "        acc_v = fold(acc_v + t, pr.p2);\n    }\n",
            (false, true) => "        acc_v = fold(acc_v + pr.p2 - t, pr.p2);\n    }\n",
        });
    }
    out.push_str("    x[i] = acc_v;\n}\n\n");
}

// The 60-bit tier's kernels, loop-free, each running steps of `steps64` with the CPU's butterflies and
// flags, so the device leaves the CPU's words.

// A step's butterflies on the registers `legs`, on the roots of the block `at` is in at `depth`:
// forward, or the transpose.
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
        // Top layer on four pairs of eighths, then each half's two layers (`top8_fwd`); backward the
        // other way.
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

// A pass's steps, top first, each with its lowest layer.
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

// A pass's steps on 2^`bits` registers: layer e at bit e - e0 of a register's index; each step's legs
// differ only in its layers' bits.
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

// A core pass in registers: thread g holds the 2^layers points at + i q.
fn core_kernel64(out: &mut String, key: &Key64) {
    let placed = placed64(&key.steps);
    let layers: u32 = key.steps.iter().map(|step| step.layers()).sum();
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let g = index(id);\n    if (g >= word(COUNT)) {\n        return;\n    }\n");
    let _ = writeln!(out, "    let lq = word(LQ);\n    let q = 1u << lq;\n    let at = ((g >> lq) << (lq + {layers}u)) + (g & (q - 1u));\n    let d0 = word(K) - lq - {layers}u;");
    for i in 0..1usize << layers {
        let _ = writeln!(out, "    var v{i} = {};", load_code64(key, &format!("(at + {i}u * q)")));
    }
    steps_code64(out, &placed, key.inv, 0, layers, |r| format!("(at + {r}u * q)"), |top| format!("d0 + {}u", layers - top), &|r| format!("v{r}"));
    for i in 0..1usize << layers {
        let _ = writeln!(out, "    x[at + {i}u * q] = v{i};");
    }
    out.push_str("}\n\n");
}

// As `tile_words`: a pad word each 16.
const TILE_PAD64: u32 = 4;

fn tile_words64(t: u32) -> usize {
    padded_words(t, TILE_PAD64)
}

// A core pass a tile at a time, its steps in phases of whole steps of at most `regs` layers (a longer
// step, the top three layers, on half the threads). Strided or contiguous as the 30-bit `tile_runs`.
fn tile_kernel64(out: &mut String, key: &Key64) {
    tile_head64(out, key, key.strided);
    registers64(out, key, &["v"]);
    let placed = placed64(&key.steps);
    let from = if key.load.is_some() { End64::Limbs } else { End64::Buffer("x") };
    tile_runs64(out, key, &placed, key.inv, key.strided, "v", from, End64::Buffer("x"));
    out.push_str("}\n\n");
}

// The passes either side of the pointwise product and the product in one kernel (`TileMul`, `TileSqr`):
// y at 3, then x, then x backward (`back`).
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

#[derive(Clone, Copy)]
enum End64 {
    Buffer(&'static str),
    Registers,
    Limbs,
}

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

// A tile pass's phases: runs of whole steps within `regs` layers, a longer step alone.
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

fn phase_bits64(phase: &[(Step64, u32)], regs: u32) -> u32 {
    phase.iter().map(|(step, _)| step.layers()).sum::<u32>().max(regs)
}

fn registers64(out: &mut String, key: &Key64, lanes: &[&str]) {
    let most = [&key.steps, &key.back].into_iter().flat_map(|steps| phases64(&placed64(steps), key.regs)).map(|phase| phase_bits64(&phase, key.regs)).max().unwrap_or(key.regs);
    for r in 0..1usize << most.max(key.regs) {
        for v in lanes {
            let _ = writeln!(out, "    var {v}{r} = w_of(0u, 0u);");
        }
    }
}

// A tile pass's phases on registers `v`, exchanging through the tile between phases.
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
        // A phase of more than `regs` bits runs on the threads with work in it.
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

fn load_code64(key: &Key64, at: &str) -> String {
    match key.load {
        Some(_) => format!("load_slot({at})"),
        None => format!("x[{at}]"),
    }
}

// Slot s takes limb (N - s) mod N of `LIMBS` (binding 3, or 2 without `third`) under 4p or 2p, or 0
// past the operand. A batch (`batch`) is sent its slots' limbs from `SENT`; under that a slot is 0 but
// slot 0 where `FIRST` (limb `LIMB0`).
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

// A thread a point: the pointwise product, a square, or a load.
fn point_kernel64(out: &mut String, key: &Key64) {
    let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= word(COUNT)) {\n        return;\n    }\n");
    out.push_str(match key.kernel {
        Kernel64::Pointwise => "    x[i] = point(x[i], tw[i]);\n",
        Kernel64::Square => "    let v = x[i];\n    x[i] = point(v, v);\n",
        // From under 16p to the residue (`Reduced`).
        Kernel64::Reduce => "    x[i] = under(under(under(under(x[i], cw(P8)), cw(P4)), cw(P2)), cw(P));\n",
        Kernel64::Scale => "    x[i] = mulr(x[i], croot(6u));\n",
        _ => "    x[i] = load_slot(i);\n",
    });
    out.push_str("}\n\n");
}

// A term into `x` on a 60-bit prime, kept under 4p (`add64_on`, `twisted64_on`, `settle64`). Words: the
// run's log at 3, the prime's table and runs' starts at 4 and 5, the scale at 6.
fn term_kernel64(out: &mut String, key: &Key64) {
    let flags = key.flags;
    out.push_str("@group(0) @binding(3) var<storage, read> ys: array<W>;\n");
    if flags & TWISTED != 0 {
        out.push_str("@group(0) @binding(4) var<storage, read> twist: array<W>;\n@group(0) @binding(5) var<storage, read> runs: array<W>;\n");
    }
    let _ = writeln!(out, "\n@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= word(COUNT)) {\n        return;\n    }\n");
    if flags & TWISTED != 0 {
        out.push_str("    let l = word(4u) + (i & ((1u << word(3u)) - 1u));\n    let g = word(5u) + (i >> word(3u));\n");
        out.push_str("    let xr = mulr(tw[i], Root(runs[2u * g], runs[2u * g + 1u]));\n");
        out.push_str("    let yt = mulr(ys[i], Root(twist[2u * l], twist[2u * l + 1u]));\n");
        out.push_str("    let t = point_settled(xr, yt);\n");
    } else if flags & PLAIN != 0 {
        out.push_str("    let t = point(tw[i], ys[i]);\n");
    } else {
        out.push_str("    let t = point_settled(tw[i], mulr(ys[i], croot(6u)));\n");
    }
    let fresh = flags & FRESH != 0;
    let minus = flags & MINUS != 0;
    let wide = !fresh && flags & WIDE != 0;
    if fresh {
        out.push_str(if minus {
            "    x[i] = sub(add(cw(P), cw(P2)), t);\n}\n\n"
        } else {
            "    x[i] = t;\n}\n\n"
        });
    } else {
        out.push_str(if wide {
            "    let cur = under(under(x[i], cw(P8)), cw(P4));\n"
        } else {
            "    let cur = x[i];\n"
        });
        out.push_str(if minus {
            "    x[i] = under(sub(add(cur, add(cw(P), cw(P2))), t), cw(P4));\n}\n\n"
        } else {
            "    x[i] = under(add(cur, t), cw(P4));\n}\n\n"
        });
    }
}

// Fused terms into `x` on a 60-bit prime, kept under 4p with the CPU's words. Per-term parameters
// live at `meta[word(3u) + 4 * j ..]`.
fn terms_kernel64(out: &mut String, key: &Key64) {
    let ops = key.ops as usize;
    let count = key.terms_len as usize;
    let fresh = key.flags & FRESH != 0;
    let wide = !fresh && key.flags & WIDE != 0;
    let twisted = key.flags & TWISTED != 0;
    for op in 1..ops {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> op{op}: array<W>;", 2 + op);
    }
    let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> tinfo: array<u32>;", 2 + ops);
    if twisted {
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> twist: array<W>;", 3 + ops);
        let _ = writeln!(out, "@group(0) @binding({}) var<storage, read> runs: array<W>;", 4 + ops);
    }
    let _ = writeln!(out, "\n@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>) {{", key.entry());
    out.push_str("    let i = index(id);\n    if (i >= word(COUNT)) {\n        return;\n    }\n");
    out.push_str("    let v0 = tw[i];\n");
    for op in 1..ops {
        let _ = writeln!(out, "    let v{op} = op{op}[i];");
    }
    out.push_str(if fresh {
        "    var acc_v = w_of(0u, 0u);\n"
    } else if wide {
        "    var acc_v = under(under(x[i], cw(P8)), cw(P4));\n"
    } else {
        "    var acc_v = x[i];\n"
    });
    for j in 0..count {
        let op = key.terms[j];
        let tf = op.flags as u32;
        out.push_str("    {\n");
        if tf & TWISTED != 0 {
            let _ = writeln!(out, "        let m = word(3u) + {}u;", 4 * j);
            out.push_str("        let log_run = tinfo[m];\n");
            out.push_str("        let l = tinfo[m + 1u] + (i & ((1u << log_run) - 1u));\n        let g = tinfo[m + 2u] + (i >> log_run);\n");
            let _ = writeln!(out, "        let xr = mulr(v{}, Root(runs[2u * g], runs[2u * g + 1u]));", op.x);
            let _ = writeln!(out, "        let yt = mulr(v{}, Root(twist[2u * l], twist[2u * l + 1u]));", op.y);
            out.push_str("        let t = point_settled(xr, yt);\n");
        } else if tf & PLAIN != 0 {
            let _ = writeln!(out, "        let t = point(v{}, v{});", op.x, op.y);
        } else {
            let _ = writeln!(out, "        let m = word(3u) + {}u;", 4 * j);
            out.push_str("        let k = Root(w_of(tinfo[m], tinfo[m + 1u]), w_of(tinfo[m + 2u], tinfo[m + 3u]));\n");
            let _ = writeln!(out, "        let t = point_settled(v{}, mulr(v{}, k));", op.x, op.y);
        }
        let first_fresh = fresh && j == 0;
        let minus = tf & MINUS != 0;
        out.push_str(match (first_fresh, minus) {
            (true, false) => "        acc_v = t;\n    }\n",
            (true, true) => "        acc_v = sub(add(cw(P), cw(P2)), t);\n    }\n",
            (false, false) => "        acc_v = under(add(acc_v, t), cw(P4));\n    }\n",
            (false, true) => "        acc_v = under(sub(add(acc_v, add(cw(P), cw(P2))), t), cw(P4));\n    }\n",
        });
    }
    out.push_str("    x[i] = acc_v;\n}\n\n");
}

// A trip over consecutive outer stages: thread j of block b holds points b `LEN` + j + m `LEG` and runs
// each stage on them. Sub-block s is block b B + s of its level, twisted by that block's roots
// (`offsets`); the whole transform's stages are not twisted.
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

// Coefficient t's limbs from the three residues: Garner's digits multiplied out (`ScaledCrt64::digits`,
// `assemble`). Out: lo, mid, hi, `LEN` each (or with `CARRY`, carried limbs in `[0..LEN)` and each
// workgroup's two-limb carry tail in `[LEN..]`). Its words from 16 (`crt_words64`).
fn crt_kernel64(out: &mut String, key: &Key64) {
    let signed = key.flags & SIGNED != 0;
    let carry = key.flags & CARRY != 0;
    let group = key.group;
    let bias = |out: &mut String, line: &str| {
        if signed {
            out.push_str(line);
        }
    };
    out.push_str("@group(0) @binding(3) var<storage, read> r1: array<W>;\n@group(0) @binding(4) var<storage, read> r2: array<W>;\n\n");
    if carry {
        let _ = writeln!(out, "var<workgroup> sh_c1: array<W, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_c2: array<W, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_k: array<u32, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_gp0: array<u32, {group}u>;");
        let _ = writeln!(out, "var<workgroup> sh_gp1: array<u32, {group}u>;\n");
        let _ = writeln!(out, "@compute @workgroup_size(GROUP)\nfn {}(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {{", key.entry());
        out.push_str(
            "    let t = index(id);
    let len = word(2u);
    let lid = local.x;
    let wg = t / GROUP;
    var c0 = w_of(0u, 0u);
    var c1 = w_of(0u, 0u);
    var c2 = w_of(0u, 0u);
    if (t < word(COUNT)) {
    let at = word(3u) + t;
    let p0 = cw(16u);
    let p1 = cw(18u);
    let p2 = cw(20u);
    let h0 = word(22u);
    let h1 = word(23u);
    let h2 = word(24u);
    var x0 = shoup(tw[at], croot(32u), h0);
",
        );
    } else {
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
    var x0 = shoup(tw[at], croot(32u), h0);
",
        );
    }
    bias(out, "    x0 = under(add(x0, cw(64u)), cw(60u));\n");
    out.push_str("    x0 = under(x0, p0);\n    var x1 = sub(add(shoup(r1[at], croot(40u), h1), cw(26u)), shoup(x0, croot(36u), h1));\n");
    bias(out, "    x1 = under(add(x1, cw(66u)), cw(62u));\n");
    out.push_str("    x1 = under(under(x1, cw(26u)), p1);\n    var x2 = add(shoup(r2[at], croot(52u), h2), cw(30u));\n    x2 = sub(sub(x2, shoup(x0, croot(44u), h2)), shoup(x1, croot(48u), h2));\n");
    bias(out, "    x2 = add(x2, cw(68u));\n");
    out.push_str(
        "    x2 = under(under(under(x2, cw(30u)), cw(28u)), p2);
    let low = add(mul_lo_p(x1, h0), x0);
    let high = add(mul_hi_p(x1, h0), w_of(u32(less(low, x0)), 0u));
    let top0 = mul_lo(x2, cw(56u));
    let top1 = mul_hi(x2, cw(56u));
    let top2 = mul_lo(x2, cw(58u));
    let top3 = mul_hi(x2, cw(58u));
    let l0 = add(low, top0);
    let s1 = add(high, w_of(u32(less(l0, low)), 0u));
    let s2 = add(s1, top1);
    let l1 = add(s2, top2);
    let lcarry = u32(less(s1, high)) + u32(less(s2, s1)) + u32(less(l1, s2));
    var l2 = add(top3, w_of(lcarry, 0u));
",
    );
    if carry {
        out.push_str("    c0 = l0;\n    c1 = l1;\n    c2 = l2;\n    }\n");
        out.push_str(
            "    sh_c1[lid] = c1;
    sh_c2[lid] = c2;
    workgroupBarrier();
    var b = w_of(0u, 0u);
    if (lid >= 1u) { b = sh_c1[lid - 1u]; }
    var c = w_of(0u, 0u);
    if (lid >= 2u) { c = sh_c2[lid - 2u]; }
    let ab = add(c0, b);
    let cab = u32(less(ab, c0));
    let sv = add(ab, c);
    sh_k[lid] = cab + u32(less(sv, ab));
    workgroupBarrier();
    var kin = 0u;
    if (lid >= 1u) { kin = sh_k[lid - 1u]; }
    let v = add(sv, w_of(kin, 0u));
    let gv = u32(less(v, sv));
    let pv = u32(w_lo(v) == 0xffffffffu && w_hi(v) == 0xffffffffu);
    var gp = gv | (pv << 1u);
    sh_gp0[lid] = gp;
    workgroupBarrier();
",
        );
        let steps = group.trailing_zeros();
        for s in 0..steps {
            let d = 1u32 << s;
            let (src, dst) = if s % 2 == 0 { ("sh_gp0", "sh_gp1") } else { ("sh_gp1", "sh_gp0") };
            let _ = writeln!(
                out,
                "    {{ var prev = 0u; if (lid >= {d}u) {{ prev = {src}[lid - {d}u]; }} gp = (gp & 1u) | ((gp >> 1u) & (prev & 1u)) | ((gp & prev) & 2u); {dst}[lid] = gp; workgroupBarrier(); }}"
            );
        }
        let fin = if steps.is_multiple_of(2) { "sh_gp0" } else { "sh_gp1" };
        let _ = writeln!(
            out,
            "    var cin = 0u;
    if (lid >= 1u) {{ cin = {fin}[lid - 1u] & 1u; }}
    let out_l = add(v, w_of(cin, 0u));
    if (t < word(COUNT)) {{
        x[t] = out_l;
    }}
    let n = word(COUNT);
    if (wg * GROUP < n && lid == min(GROUP, n - wg * GROUP) - 1u) {{
        var tc2 = w_of(0u, 0u);
        if (lid >= 1u) {{ tc2 = sh_c2[lid - 1u]; }}
        let s0 = add(sh_c1[lid], tc2);
        let cs0 = u32(less(s0, tc2));
        let tail0 = add(s0, w_of(sh_k[lid] + ({fin}[lid] & 1u), 0u));
        let cs1 = u32(less(tail0, s0));
        let tail1 = add(sh_c2[lid], w_of(cs0 + cs1, 0u));
        let base = len + 2u * wg;
        x[base] = tail0;
        x[base + 1u] = tail1;
    }}
}}
"
        );
    } else if signed {
        out.push_str(
            "    let o0 = cw(70u);
    let o1 = cw(72u);
    let b0 = u32(less(l0, o0));
    let d1 = sub(l1, o1);
    let b1 = u32(less(l1, o1)) | u32(less(d1, w_of(b0, 0u)));
    l2 = sub(sub(l2, cw(74u)), w_of(b1, 0u));
    x[t] = sub(l0, o0);
    x[len + t] = sub(d1, w_of(b0, 0u));
    x[2u * len + t] = l2;
}

",
        );
    } else {
        out.push_str("    x[t] = l0;\n    x[len + t] = l1;\n    x[2u * len + t] = l2;\n}\n\n");
    }
}

// A table's core roots on the device (`TableSpec64`): entry e is root e mod 2^`CS` of block e >> `CS`,
// the layer's first root times the steps of its index bits, each under p, as `fill_core64` makes it.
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

// The CRT's words: coefficients at 2, start at 3, from 16 the primes, their multiples, the k[j][i] with
// second words, and p0 p1.
fn crt_words64(len: u32, at: u32, crt: &ScaledCrt64) -> [u32; WORDS64] {
    let mut words = [0u32; WORDS64];
    let p = NTT_PRIMES64;
    words[2] = len;
    words[3] = at;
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
    if let Some((bias, offset)) = crt.signed_parts() {
        put64(&mut words, 60, 2 * p[0]);
        put64(&mut words, 62, 4 * p[1]);
        for j in 0..3 {
            put64(&mut words, 64 + 2 * j, bias[j]);
            put64(&mut words, 70 + 2 * j, offset[j]);
        }
    }
    words
}

// A 60-bit core's passes, widest first, over the top layers of a 2^k core leaving its last `below0`
// layers: each a run of whole steps, with its layers, the layers under it, and None (registers) or
// Some(strided). Where a block and workgroup memory hold a tile, strided passes take at most t less
// log(columns) layers and the last contiguous pass at most t; else passes of at most `regs` layers. Of
// the fewest passes, the last (the fused product's, bound by arithmetic) keeps the fewest layers.
pub(crate) type Passes64 = Vec<(std::ops::Range<usize>, u32, u32, Option<bool>)>;

struct Schedule64 {
    trips: Vec<std::ops::Range<usize>>,
    stages: usize,
    passes: Passes64,
}

impl Schedule64 {
    // The core's last pass where it is contiguous: the pointwise product fuses with it.
    fn fused(&self) -> Option<std::ops::Range<usize>> {
        self.passes.last().filter(|pass| pass.3 == Some(false)).map(|pass| pass.0.clone())
    }
}

fn stages64(steps: &[Step64]) -> usize {
    steps.iter().take_while(|step| step.radix().is_some()).count()
}

fn schedule64(steps: &[Step64], below0: u32, regs: u32, group: u32, columns: u32, storage: u32) -> Passes64 {
    let layers: Vec<u32> = steps.iter().map(|step| step.layers()).collect();
    let k = layers.iter().sum::<u32>() + below0;
    let t = group.trailing_zeros() + regs;
    let wide = t.saturating_sub(columns.trailing_zeros()).max(1);
    let tiles = group > 1 && k >= t && (8 * tile_words64(t) as u64).next_multiple_of(16) <= storage as u64;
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

fn passes_to64(layers: &[u32], end: usize, k: u32, t: u32, wide: u32, regs: u32, tiles: bool) -> Passes64 {
    // Strided where a step fits a tile and the block holds one; in registers otherwise.
    let (mut passes, mut at, mut below) = (Vec::new(), 0, k);
    while at < end {
        if tiles && layers[at] <= wide && below >= t {
            // The least cap that cuts the strided layers into as many passes as needed.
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

// Part of a 60-bit transform's steps on a buffer of `points` points in 2^k cores: a whole transform, a
// batch of its columns, or a row on its own table.
struct View64<'a> {
    steps: &'a [Step64],
    points: usize,
    k: u32,
    table: &'a Table64,
}

/// Why the device did not run something; a product it declines runs on the CPU, and the tests
/// print the reason. A strict call (`Convolution::gpu32`, `gpu64`) returns it as its error.
#[derive(Debug)]
pub(crate) struct Declined {
    pub(crate) reason: String,
    // Too large as held (memory, or a buffer or grid limit): a smaller way answers it. Anything else is
    // a fault.
    pub(crate) too_large: bool,
    no_adapter: bool,
}

fn declined(why: impl Into<String>) -> Declined {
    Declined { reason: why.into(), too_large: false, no_adapter: false }
}

fn too_large(why: impl Into<String>) -> Declined {
    Declined { reason: why.into(), too_large: true, no_adapter: false }
}

fn no_adapter() -> Declined {
    Declined { reason: "no adapter".into(), too_large: false, no_adapter: true }
}

impl From<Declined> for super::size::NttError {
    fn from(declined: Declined) -> Self {
        if declined.no_adapter {
            return super::size::NttError::NoDevice;
        }
        super::size::NttError::Device(declined.reason)
    }
}

fn described(error: wgpu::Error) -> Declined {
    match error {
        wgpu::Error::OutOfMemory { .. } => too_large("the device is out of memory"),
        wgpu::Error::Validation { description, .. } | wgpu::Error::Internal { description, .. } => declined(description),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kernel {
    Load,
    Roots,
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
    Scale,
    Term,
    Terms,
    Crt,
    #[cfg(test)]
    Probe,
}

impl Kernel {
    fn entry(self) -> &'static str {
        match self {
            Kernel::Load => "load",
            Kernel::Roots => "roots",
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
            Kernel::Scale => "scale",
            Kernel::Term => "term",
            Kernel::Terms => "terms",
            Kernel::Crt => "crt_limbs",
            #[cfg(test)]
            Kernel::Probe => "probe",
        }
    }
}

// What each pipeline binds from 1: `w` written, `r` read. The CRT's are `CRT_ACCESS`.
const READ_ACCESS: [&str; 12] = [
    "w",
    "wr",
    "wrr",
    "wrrr",
    "wrrrr",
    "wrrrrr",
    "wrrrrrr",
    "wrrrrrrr",
    "wrrrrrrrr",
    "wrrrrrrrrr",
    "wrrrrrrrrrr",
    "wrrrrrrrrrrr",
];
const ACCESS: [&str; 15] = [
    "wr", "w", "wrr", "wrrr", "wrrrr", "wrrrrr", "wrrrrrr", "wrrrrrrr", "wrrrrrrrr", "wrrrrrrrrr", "wrrrrrrrrrr", "wrrrrrrrrrrr", "wrw", "wrwrr", "wrrrwrr",
];
const CRT_ACCESS: &str = "crt";

const MAX_FUSED_TERMS: usize = 8;
const MAX_FUSED_OPS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
struct TermOp {
    x: u8,
    y: u8,
    flags: u8,
}

// A pipeline: its kernel, what its code is written for, its workgroup size, its product width.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    kernel: Kernel,
    layers: u32,
    regs: u32,
    strided: bool,
    odd: u32,
    // Whether the pass, a transform's first, loads an operand's limbs.
    load: bool,
    // Whether it is both operands' forward pass at once.
    pair: bool,
    primes: u32,
    group: u32,
    wide: bool,
    flags: u32,
    ops: u8,
    terms_len: u8,
    terms: [TermOp; MAX_FUSED_TERMS],
}

impl Key {
    fn access(&self) -> &'static str {
        match (self.kernel, self.load, self.pair) {
            (Kernel::Crt, ..) => CRT_ACCESS,
            (Kernel::Square | Kernel::Scale, ..) => "w",
            (Kernel::Term, ..) if self.flags & TWISTED != 0 => "wrrrr",
            (Kernel::Term, ..) => "wrr",
            (Kernel::Terms, ..) => READ_ACCESS[self.ops as usize + 1 + if self.flags & TWISTED != 0 { 2 } else { 0 }],
            (Kernel::TileMul, ..) | (Kernel::TileFwd, true, false) => "wrr",
            (Kernel::TripFwd | Kernel::TripBwd, false, _) => "wrrr",
            (Kernel::TripFwd, true, false) => "wrrrr",
            (Kernel::TileFwd, false, true) => "wrw",
            (Kernel::TileFwd, true, true) => "wrwrr",
            (Kernel::TripFwd, true, true) => "wrrrwrr",
            _ => "wr",
        }
    }

    // A tile's points' log and its columns' bits (0 contiguous).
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
            Kernel::Crt => format!(
                "{}{}{}{}",
                self.kernel.entry(),
                self.primes,
                if self.flags & SIGNED != 0 { "_signed" } else { "" },
                if self.flags & CARRY != 0 { "_carry" } else { "" }
            ),
            Kernel::Term => format!("{}{}", self.kernel.entry(), self.flags),
            _ => self.kernel.entry().to_string(),
        }
    }
}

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

    fn source(&self) -> String {
        match self {
            Pipe::Pool(key) => Gpu::source(key),
            Pipe::Wide(key) => key.source(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kernel64 {
    Trip,
    Core,
    Tile,
    TileMul,
    TileSqr,
    Pointwise,
    Square,
    Load,
    Crt,
    Roots,
    Term,
    Terms,
    Reduce,
    Scale,
    #[cfg(test)]
    Probe,
}

// A 60-bit pipeline: its kernel, word form, workgroup, and what its code is written for: its steps
// (forward order, with its direction's flags), registers between exchanges, whether it strides, a
// trip's twist offsets, and whether its first step loads (Some(true): under 2p).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Key64 {
    kernel: Kernel64,
    native: bool,
    group: u32,
    steps: Vec<Step64>,
    back: Vec<Step64>,
    inv: bool,
    regs: u32,
    strided: bool,
    offsets: Vec<u32>,
    load: Option<bool>,
    batch: bool,
    flags: u32,
    ops: u8,
    terms_len: u8,
    terms: [TermOp; MAX_FUSED_TERMS],
}

impl Key64 {
    fn access(&self) -> &'static str {
        match (self.kernel, self.load) {
            (Kernel64::Trip | Kernel64::Core | Kernel64::Tile, None) => "wr",
            (Kernel64::Trip | Kernel64::Core | Kernel64::Tile, Some(_)) => "wrr",
            (Kernel64::TileMul, _) => "wrr",
            (Kernel64::TileSqr, _) => "wr",
            (Kernel64::Pointwise | Kernel64::Load, _) => "wr",
            (Kernel64::Square, _) => "w",
            (Kernel64::Crt, _) => "wrrr",
            (Kernel64::Roots, _) => "wr",
            (Kernel64::Term, _) if self.flags & TWISTED != 0 => "wrrrr",
            (Kernel64::Term, _) => "wrr",
            (Kernel64::Terms, _) => READ_ACCESS[self.ops as usize + 1 + if self.flags & TWISTED != 0 { 2 } else { 0 }],
            (Kernel64::Reduce | Kernel64::Scale, _) => "w",
            #[cfg(test)]
            (Kernel64::Probe, _) => "wr",
        }
    }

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
            Kernel64::Crt if self.flags & SIGNED != 0 => "crt64_signed",
            Kernel64::Crt if self.flags & CARRY != 0 => "crt64_carry",
            Kernel64::Crt => "crt64",
            Kernel64::Roots => "roots64",
            Kernel64::Term => "term64",
            Kernel64::Terms => "terms64",
            Kernel64::Reduce => "reduce64",
            Kernel64::Scale => "scale64",
            #[cfg(test)]
            Kernel64::Probe => "probe",
        }
        .to_string()
    }

    fn source(&self) -> String {
        let mut text = format!("{}\n{SHADER64}\n{SETTLED64}\n", word64(self.native));
        if let Some(two) = self.load {
            // The load alone takes the limbs as its second binding; a first pass that loads, as its
            // third.
            load_slot64(&mut text, two, self.kernel != Kernel64::Load, self.batch);
        }
        match self.kernel {
            Kernel64::Trip => trip_kernel64(&mut text, self),
            Kernel64::Core => core_kernel64(&mut text, self),
            Kernel64::Tile => tile_kernel64(&mut text, self),
            Kernel64::TileMul | Kernel64::TileSqr => tile_mul_kernel64(&mut text, self),
            Kernel64::Pointwise | Kernel64::Square | Kernel64::Load | Kernel64::Reduce | Kernel64::Scale => point_kernel64(&mut text, self),
            Kernel64::Term => term_kernel64(&mut text, self),
            Kernel64::Terms => terms_kernel64(&mut text, self),
            Kernel64::Crt => crt_kernel64(&mut text, self),
            Kernel64::Roots => roots_kernel64(&mut text, self),
            #[cfg(test)]
            Kernel64::Probe => {}
        }
        text
    }
}

// A 60-bit dispatch's words (`gpu64.wgsl`'s `pr`): its own at [0, 16), count and row at 0 and 1, then
// its prime's constants.
const WORDS64: usize = 96;
#[cfg(test)]
const OP64: usize = 2;
// A transform's own words (`K` to `LIMBS`). The CRT's coefficients and start are at 2 and 3.
const K64: usize = 3;
const LQ64: usize = 4;
const T0_64: usize = 5;
const CS64: usize = 6;
const LEG64: usize = 7;
const LEN64: usize = 8;
const N64: usize = 9;
const LIMBS64: usize = 10;
// A batch load's: its first sent slot, whether slot 0 is in it unsent, and that slot's limb.
const SENT64: usize = 11;
const FIRST64: usize = 12;
const LIMB0_64: usize = 13;

fn put64(words: &mut [u32], at: usize, v: u64) {
    words[at] = v as u32;
    words[at + 1] = (v >> 32) as u32;
}

fn put_root64(words: &mut [u32], at: usize, [w, q]: [u64; 2]) {
    put64(words, at, w);
    put64(words, at + 2, q);
}

// A 60-bit prime's constants (`gpu64.wgsl`'s `P` to `K7`).
fn primes_words64() -> [[u32; WORDS64]; 3] {
    [prime_words64::<Q1>(), prime_words64::<Q2>(), prime_words64::<Q3>()]
}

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

// What a pass binds: its words at binding `at`, then each buffer slice in `access` order.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Binds {
    access: &'static str,
    at: u32,
    words: usize,
    bounds: Vec<Bound>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Bound {
    buffer: wgpu::Buffer,
    offset: u64,
    bytes: u64,
}

impl Bound {
    fn whole(buffer: wgpu::Buffer, bytes: u64) -> Self {
        Self { buffer, offset: 0, bytes }
    }

    fn slice(buffer: wgpu::Buffer, offset: u64, bytes: u64) -> Self {
        Self { buffer, offset, bytes }
    }
}

struct Step {
    key: Pipe,
    binds: usize,
    offset: u32,
    grid: [u32; 3],
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    limits: wgpu::Limits,
    int64: bool,
    // Why the shader did not compile: every product is then declined with it.
    broken: Option<String>,
    broken64: [Option<String>; 2],
    // Errors no scope caught (a lost device): the product they come in is declined.
    stray: Arc<Mutex<Option<Declined>>>,
    // Whether the device shares host memory: the limbs out are then mapped where the CRT wrote them.
    shared: bool,
    layouts: HashMap<&'static str, (wgpu::BindGroupLayout, wgpu::PipelineLayout)>,
    stride: u64,
    // Leaf cache of `(uniforms, Binds) -> BindGroup`; never locks `state` while held.
    bind_groups: Mutex<HashMap<(wgpu::Buffer, Binds), wgpu::BindGroup>>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    pipelines: HashMap<Pipe, wgpu::ComputePipeline>,
    // Pipelines inserted during the current error scope; removed if the scope catches an error.
    pending_pipelines: Vec<Pipe>,
    tables: [Tables; NTT_POOL_CNT],
    // Previous 30-bit `tables` state for entries mutated in the current error scope; restored if
    // the scope catches an error so unpopulated/OOM buffers never poison cache.
    pending_tables: Vec<Table32Undo>,
    tables64: [HashMap<usize, Table64>; 3],
    table64: Option<wgpu::Buffer>,
    // A split 60-bit product's: column tables, row tables, out-of-core rows; for each of two sets in
    // flight, batches, their limbs and limbs out.
    column_tables64: [Option<wgpu::Buffer>; 3],
    row_tables64: [Option<wgpu::Buffer>; 2],
    aux64: Option<wgpu::Buffer>,
    row_aux64: [Option<wgpu::Buffer>; 2],
    row64: [Option<wgpu::Buffer>; 4],
    batches64: [Option<wgpu::Buffer>; 6],
    chunks64: [Option<wgpu::Buffer>; 2],
    batch_out64: [Option<wgpu::Buffer>; 2],
    staging64: [Option<wgpu::Buffer>; 2],
    limbs: [Option<wgpu::Buffer>; 2],
    points: [Option<wgpu::Buffer>; NTT_MAX_PRIMES],
    b_points: [Option<wgpu::Buffer>; NTT_MAX_PRIMES],
    second: Option<wgpu::Buffer>,
    out: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    uniforms: Option<wgpu::Buffer>,
    twist: [Option<wgpu::Buffer>; 2],
    terms_meta: Option<wgpu::Buffer>,
    // A spectrum forward's limbs, two buffers in turn, so a forward waits only for the one two before
    // it.
    spectrum_limbs: [Option<wgpu::Buffer>; 2],
    spectrum_used: [Option<wgpu::SubmissionIndex>; 2],
    spectrum_turn: usize,
}

// A prime's tables on the device, w then Shoup's second words.
#[derive(Default)]
struct Tables {
    core: Option<(wgpu::Buffer, usize)>,
    stages: Vec<((usize, usize), wgpu::Buffer)>,
}

struct Table32Undo {
    idx: usize,
    prev_core: Option<(wgpu::Buffer, usize)>,
    prev_stages: usize,
}

// A 60-bit prime's tables for one odd part: the stages' twists, then each block's core table of 2^cs
// roots from t0 + b 2^cs.
#[derive(Clone)]
struct Table64 {
    buffer: wgpu::Buffer,
    t0: usize,
    cs: u32,
    levels: Vec<usize>,
}

struct Have {
    core: Option<(wgpu::Buffer, usize)>,
    outer: Vec<(usize, usize, wgpu::Buffer)>,
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

fn gpu() -> Option<&'static Gpu> {
    #[cfg(test)]
    if NO_DEVICE.get() {
        return None;
    }
    GPU.get_or_init(open).as_ref()
}

/// The device's adapter and backend, where there is one: what the tests and the tuner say they
/// ran on (`dev::gpu_adapter`).
pub fn adapter() -> Option<&'static str> {
    gpu().map(|gpu| gpu.name.as_str())
}

// The high-performance adapter with all its limits: the defaults stop a binding at 128 MiB.
fn open() -> Option<Gpu> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
    let adapter = pollster::block_on(instance.request_adapter(&options)).ok()?;
    let limits = adapter.limits();
    let info = adapter.get_info();
    // Mappable kernel buffers only where host and device share memory.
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

    // A pipeline that fails to compile declines the products that ask for it.
    let compiled = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let source = format!("{SHADER}\n{MUL32_HALVES}");
    let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let broken = pollster::block_on(compiled.pop()).map(|error| format!("gpu.wgsl does not compile: {error}"));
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
    let max_storage = limits.max_storage_buffers_per_shader_stage as usize;
    let mut layouts: HashMap<&'static str, _> = ACCESS
        .iter()
        .filter(|access| access.len() <= max_storage)
        .map(|&access| {
            let after = access.bytes().zip(1..).map(|(kind, at)| entry(at, if kind == b'w' { write } else { read }));
            (access, layout(std::iter::once(entry(0, uniform)).chain(after).collect()))
        })
        .collect();
    if max_storage >= 7 {
        layouts.insert(CRT_ACCESS, layout(std::iter::once(entry(8, uniform)).chain((9..15).map(|at| entry(at, read))).chain([entry(15, write)]).collect()));
    }
    let align = limits.min_uniform_buffer_offset_alignment.max(4) as u64;
    let stride = (4 * CRT_WORDS.max(WORDS64) as u64).div_ceil(align) * align;
    Some(Gpu {
        device,
        queue,
        name,
        limits,
        int64,
        broken,
        broken64,
        stray,
        shared,
        layouts,
        stride,
        bind_groups: Mutex::new(HashMap::new()),
        state: Mutex::new(State::default()),
    })
}

const PARAM_WORDS: usize = 24;
const CRT_WORDS: usize = 4 + CRT_DEVICE_WORDS;
const COUNT: usize = 16;
const LIMBS: usize = 20;

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

// A prime's constants as the kernels take them, multipliers with Shoup's second words.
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

    fn params_checked(&self, half: usize, n: usize, len: usize) -> Result<[u32; PARAM_WORDS], Declined> {
        let half = u32::try_from(half).map_err(|_| too_large(format!("30-bit half-table {half} exceeds u32")))?;
        let n = u32::try_from(n).map_err(|_| too_large(format!("30-bit size {n} exceeds u32")))?;
        let len = u32::try_from(len).map_err(|_| too_large(format!("30-bit pass length {len} exceeds u32")))?;
        let [(al, alp), (be, bep), (ga, gap), (de, dep)] = self.w5;
        let (p, (r, rp), (g3, g3p)) = (self.p, self.r, self.g3);
        Ok([p, 2 * p, self.pinv, half, r, rp, g3, g3p, al, alp, be, bep, ga, gap, de, dep, 0, 0, n, len, 0, 0, 0, 0])
    }
}

// Plain words: no padding, any bit pattern.
trait Word: Copy {}
impl Word for u32 {}
impl Word for u64 {}

fn as_bytes<T: Word>(words: &[T]) -> &[u8] {
    // SAFETY: initialized bytes; u8 has no alignment.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, std::mem::size_of_val(words)) }
}

fn as_bytes_mut<T: Word>(words: &mut [T]) -> &mut [u8] {
    // SAFETY: as `as_bytes`; any bytes are a word.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, std::mem::size_of_val(words)) }
}

impl Gpu {
    const BIND_GROUP_CAP: usize = 512;

    fn clear_bind_groups(&self) {
        self.bind_groups.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    fn evict_bind_groups(&self, buffer: &wgpu::Buffer) {
        let mut cache = self.bind_groups.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(uniforms, binds), _| uniforms != buffer && binds.bounds.iter().all(|b| &b.buffer != buffer));
    }

    fn most(&self, storage: bool) -> u64 {
        let buffer = self.limits.max_buffer_size;
        if storage {
            buffer.min(self.limits.max_storage_buffer_binding_size)
        } else {
            buffer
        }
    }

    fn ensure(&self, slot: &mut Option<wgpu::Buffer>, bytes: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, Declined> {
        if let Some(buffer) = slot.as_ref().filter(|buffer| buffer.size() >= bytes && buffer.usage().contains(usage)) {
            return Ok(buffer.clone());
        }
        let size = bytes.max(1).next_multiple_of(256);
        if size > self.most(usage.contains(wgpu::BufferUsages::STORAGE)) {
            return Err(too_large(format!("{bytes} bytes are past the device's limits")));
        }
        if let Some(old) = slot.take() {
            self.evict_bind_groups(&old);
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        *slot = Some(buffer.clone());
        Ok(buffer)
    }

    // `words` into the buffer in `slot`, at least `bytes`. On shared memory written where the kernels
    // read them: one copy, where the queue makes two.
    fn upload<T: Word>(&self, slot: &mut Option<wgpu::Buffer>, words: &[T], bytes: u64) -> Result<wgpu::Buffer, Declined> {
        self.upload_till(slot, words, bytes, wgpu::PollType::wait_indefinitely())
    }

    // `upload`, its map waited for `till` (the submission that last used the buffer) rather than the
    // whole queue.
    fn upload_till<T: Word>(&self, slot: &mut Option<wgpu::Buffer>, words: &[T], bytes: u64, till: wgpu::PollType) -> Result<wgpu::Buffer, Declined> {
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
        let range = buffer.slice(..data.len() as u64);
        let (sent, mapped) = std::sync::mpsc::channel();
        range.map_async(wgpu::MapMode::Write, move |result| {
            let _ = sent.send(result);
        });
        self.waited(&buffer, till, &mapped)?;
        let got = range.get_mapped_range_mut().map(|mut view| view.copy_from_slice(data));
        buffer.unmap();
        got.map(|()| buffer).map_err(|error| declined(error.to_string()))
    }

    // Upload multiple limb slices into `slot` at pre-aligned byte offsets, allocating at least
    // `total_bytes`. On shared memory maps once; on discrete GPUs writes each slice via the queue.
    fn upload_chunks(&self, slot: &mut Option<wgpu::Buffer>, chunks: &[(&[u64], u64)], total_bytes: u64) -> Result<wgpu::Buffer, Declined> {
        if !self.shared {
            let buffer = self.ensure(slot, total_bytes, USAGE)?;
            for &(words, offset) in chunks {
                let data = as_bytes(words);
                if !data.is_empty() {
                    self.queue.write_buffer(&buffer, offset, data);
                }
            }
            return Ok(buffer);
        }
        let buffer = self.ensure(slot, total_bytes, USAGE | wgpu::BufferUsages::MAP_WRITE)?;
        if total_bytes == 0 {
            return Ok(buffer);
        }
        let _ = usize::try_from(total_bytes).map_err(|_| too_large("chunk batch input exceeds host address space"))?;
        let range = buffer.slice(..total_bytes);
        let (sent, mapped) = std::sync::mpsc::channel();
        range.map_async(wgpu::MapMode::Write, move |result| {
            let _ = sent.send(result);
        });
        self.waited(&buffer, wgpu::PollType::wait_indefinitely(), &mapped)?;
        let got = range.get_mapped_range_mut().map(|mut view| {
            for &(words, offset) in chunks {
                let data = as_bytes(words);
                let off = offset as usize;
                view.slice(off..off + data.len()).copy_from_slice(data);
            }
        });
        buffer.unmap();
        got.map(|()| buffer).map_err(|error| declined(error.to_string()))
    }

    // Through the queue with no map: waits for nothing. For a little data.
    fn write<T: Word>(&self, slot: &mut Option<wgpu::Buffer>, words: &[T]) -> Result<wgpu::Buffer, Declined> {
        let buffer = self.ensure(slot, as_bytes(words).len() as u64, USAGE)?;
        self.queue.write_buffer(&buffer, 0, as_bytes(words));
        Ok(buffer)
    }

    // `buffer`'s map once the device reaches `till`; a pending or failed map is let go.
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

    // `f` with every device error caught; a caught error is the cause of anything `f` failed on,
    // `undo` gets what `f` made, and any pipelines or 30-bit tables added in this scope are rolled
    // back on error.
    fn scoped<R>(&self, state: &mut State, f: impl FnOnce(&mut State) -> Result<R, Declined>, undo: impl FnOnce(R)) -> Result<R, Declined> {
        state.pending_pipelines.clear();
        state.pending_tables.clear();
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let got = f(state);
        let (valid, memory) = (pollster::block_on(valid.pop()), pollster::block_on(memory.pop()));
        let stray = self.stray.lock().unwrap_or_else(|e| e.into_inner()).take();
        // Out of memory first: an invalid buffer then fails validation, which is not the cause.
        let result = match (got, memory.or(valid).map(described).or(stray)) {
            (got, None) => got,
            (Ok(made), Some(why)) => {
                undo(made);
                Err(why)
            }
            (Err(_), Some(why)) => Err(why),
        };
        if result.is_err() {
            for key in state.pending_pipelines.drain(..) {
                state.pipelines.remove(&key);
            }
            for Table32Undo { idx, prev_core, prev_stages } in state.pending_tables.drain(..).rev() {
                state.tables[idx].core = prev_core;
                state.tables[idx].stages.truncate(prev_stages);
            }
            self.clear_bind_groups();
        } else {
            state.pending_pipelines.clear();
            state.pending_tables.clear();
        }
        result
    }

    fn source(key: &Key) -> String {
        let mut text = format!("{SHADER}\n{}\n", if key.wide { MUL32_WIDE } else { MUL32_HALVES });
        match key.kernel {
            Kernel::Load => load_kernel(&mut text, key),
            Kernel::Roots => roots_kernel32(&mut text, key),
            Kernel::CoreFwd | Kernel::CoreBwd => core_kernel(&mut text, key),
            Kernel::TileFwd | Kernel::TileBwd => tile_kernel(&mut text, key),
            Kernel::TileMul | Kernel::TileSqr => tile_mul_kernel(&mut text, key),
            Kernel::TripFwd | Kernel::TripBwd => trip_kernel(&mut text, key),
            Kernel::Crt => crt_kernel(&mut text, key),
            Kernel::Scale => scale_kernel(&mut text, key),
            Kernel::Term => term_kernel(&mut text, key),
            Kernel::Terms => terms_kernel(&mut text, key),
            _ => {}
        }
        text
    }

    fn ensure_pipeline(&self, state: &mut State, key: &Pipe) {
        if state.pipelines.contains_key(key) {
            return;
        }
        let constants = [("GROUP", key.group() as f64)];
        let entry = key.entry();
        let source = wgpu::ShaderSource::Wgsl(key.source().into());
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&entry), source });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&entry),
            layout: Some(&self.layouts[key.access()].1),
            module: &module,
            entry_point: Some(&entry),
            compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false },
            cache: None,
        });
        state.pipelines.insert(key.clone(), pipeline);
        state.pending_pipelines.push(key.clone());
    }
}

struct Job<'g> {
    gpu: &'g Gpu,
    group: u32,
    layers: u32,
    columns: u32,
    wide: bool,
    group64: u32,
    native: bool,
    t: Tuning,
    binds: Vec<Binds>,
    bind_index: HashMap<Binds, usize>,
    steps: Vec<Step>,
    uniforms: Vec<u32>,
    // Copies between buffers, each before the step at its index.
    copies: Vec<(usize, Copy64)>,
}

struct Copy64 {
    from: wgpu::Buffer,
    at: u64,
    to: wgpu::Buffer,
    into: u64,
    bytes: u64,
}

fn max_group(gpu: &Gpu) -> u32 {
    let most = gpu.limits.max_compute_invocations_per_workgroup.min(gpu.limits.max_compute_workgroup_size_x).max(1);
    1 << (31 - most.leading_zeros())
}

// Whether paired 30-bit `TileFwd` fits both workgroup storage (two 16-byte-aligned padded tiles)
// and storage-buffer bindings (3 without loading limbs, 5 with loading limbs).
pub(crate) fn tile_pair_fits(points_len: usize, has_limbs: bool, t: u32, max_storage_buffers: u32, max_workgroup_storage: u32) -> bool {
    let need_storage = if has_limbs { 5 } else { 3 };
    points_len == 2
        && max_storage_buffers as usize >= need_storage
        && 2 * tile_workgroup_bytes(t) <= max_workgroup_storage as u64
}

// Largest power-of-two workgroup <= `requested` whose carrying-CRT shared memory (five workgroup
// arrays, each rounded up to 16 bytes per WebGPU's `maxComputeWorkgroupStorageSize` rule) fits in
// `max_workgroup_storage`.
pub(crate) fn carry_group(requested: u32, max_workgroup_storage: u32) -> Option<u32> {
    if requested == 0 {
        return None;
    }
    let mut g = 1u32 << (31 - requested.leading_zeros());
    while g >= 1 {
        let bytes = 2 * (8 * g as u64).next_multiple_of(16) + 3 * (4 * g as u64).next_multiple_of(16);
        if bytes <= max_workgroup_storage as u64 {
            return Some(g);
        }
        g >>= 1;
    }
    None
}

// Checked grid and per-dispatch u32 parameters for `Job::push`.
pub(crate) fn check_grid_indices(
    count: usize,
    group: usize,
    most: usize,
    blocks: usize,
    steps_len: usize,
    stride: u64,
) -> Result<(u32, u32, u32, [u32; 3]), Declined> {
    let groups = count.div_ceil(group);
    let x = groups.min(most);
    let y = groups.div_ceil(x);
    if y > most || blocks > most {
        return Err(too_large(format!("a pass of {count} threads is past the device's grid")));
    }
    let count_u32 = u32::try_from(count).map_err(|_| too_large(format!("a pass of {count} threads exceeds u32")))?;
    let row = x.checked_mul(group).ok_or_else(|| too_large("a pass row stride overflows usize"))?;
    let row_u32 = u32::try_from(row).map_err(|_| too_large(format!("a pass row stride {row} exceeds u32")))?;
    let max_id = y
        .checked_mul(row)
        .and_then(|tot| tot.checked_sub(1))
        .ok_or_else(|| too_large("a pass invocation index overflows usize"))?;
    u32::try_from(max_id).map_err(|_| too_large(format!("a pass max invocation index {max_id} exceeds u32")))?;
    let offset = (steps_len as u64)
        .checked_mul(stride)
        .and_then(|off| u32::try_from(off).ok())
        .ok_or_else(|| too_large("uniform buffer dynamic offset exceeds u32"))?;
    let x_u32 = u32::try_from(x).map_err(|_| too_large("grid x exceeds u32"))?;
    let y_u32 = u32::try_from(y).map_err(|_| too_large("grid y exceeds u32"))?;
    let blocks_u32 = u32::try_from(blocks).map_err(|_| too_large("grid z exceeds u32"))?;
    Ok((count_u32, row_u32, offset, [x_u32, y_u32, blocks_u32]))
}

pub(crate) fn check_crt32_indices(len: usize, at: usize, carry: bool, group: u32) -> Result<u32, Declined> {
    let max_in = at.checked_add(len).ok_or_else(|| too_large("30-bit CRT input range overflows usize"))?;
    if max_in > 0 {
        u32::try_from(max_in - 1).map_err(|_| too_large("30-bit CRT input index exceeds u32"))?;
    }
    let at_u32 = u32::try_from(at).map_err(|_| too_large("30-bit CRT offset exceeds u32"))?;
    let max_out = if carry {
        let groups = len.div_ceil(group as usize);
        (len as u64).checked_mul(2).and_then(|a| (groups as u64).checked_mul(4).and_then(|b| a.checked_add(b)))
    } else {
        (len as u64).checked_mul(6)
    };
    match max_out {
        Some(0) => Ok(at_u32),
        Some(m) if m - 1 <= u32::MAX as u64 => Ok(at_u32),
        _ => Err(too_large(format!("30-bit CRT output index for {len} coefficients exceeds u32"))),
    }
}

pub(crate) fn check_crt64_indices(len: usize, at: usize, carry: bool, group: u32) -> Result<(u32, u32), Declined> {
    let max_in = at.checked_add(len).ok_or_else(|| too_large("60-bit CRT input range overflows usize"))?;
    if max_in > 0 {
        u32::try_from(max_in - 1).map_err(|_| too_large("60-bit CRT input index exceeds u32"))?;
    }
    let len_u32 = u32::try_from(len).map_err(|_| too_large("60-bit CRT length exceeds u32"))?;
    let at_u32 = u32::try_from(at).map_err(|_| too_large("60-bit CRT offset exceeds u32"))?;
    let max_out = if carry {
        let groups = len.div_ceil(group as usize);
        (len as u64).checked_add((groups as u64).saturating_mul(2))
    } else {
        (len as u64).checked_mul(3)
    };
    match max_out {
        Some(0) => Ok((len_u32, at_u32)),
        Some(m) if m - 1 <= u32::MAX as u64 => Ok((len_u32, at_u32)),
        _ => Err(too_large(format!("60-bit CRT output index for {len} coefficients exceeds u32"))),
    }
}

pub(crate) fn check_table64_indices(t0: usize, blocks: usize, cs: u32, twists_len: usize) -> Result<(u32, usize), Declined> {
    if cs >= 32 {
        return Err(too_large(format!("a 60-bit core table of 2^{cs} roots exceeds u32 shift width")));
    }
    let entries = blocks.checked_shl(cs).ok_or_else(|| too_large("60-bit core table size overflows usize"))?;
    let total_roots = t0.checked_add(entries).ok_or_else(|| too_large("60-bit table size overflows usize"))?;
    // roots_kernel64 indexes x[2u * (t0 + e) + 1u] and tw[2u * (cs + block * cs + d)] in u32.
    if total_roots > 0 {
        let max_idx = (total_roots as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| too_large("60-bit table index overflows u64"))?;
        if max_idx > u32::MAX as u64 {
            return Err(too_large("60-bit table index exceeds u32"));
        }
    }
    let aux_roots = (cs as u64)
        .checked_add(twists_len as u64)
        .ok_or_else(|| too_large("60-bit aux table size overflows u64"))?;
    if aux_roots > 0 {
        let max_aux = aux_roots
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| too_large("60-bit aux index overflows u64"))?;
        if max_aux > u32::MAX as u64 {
            return Err(too_large("60-bit aux root index exceeds u32"));
        }
    }
    let t0_u32 = u32::try_from(t0).map_err(|_| too_large("60-bit table offset exceeds u32"))?;
    Ok((t0_u32, entries))
}

pub(crate) fn check_terms_indices(table_len: usize, runs_len: usize, meta_len: usize) -> Result<(), Declined> {
    u32::try_from(table_len).map_err(|_| too_large("spectrum twist table exceeds u32"))?;
    u32::try_from(runs_len).map_err(|_| too_large("spectrum twist runs exceed u32"))?;
    u32::try_from(meta_len).map_err(|_| too_large("spectrum term metadata exceeds u32"))?;
    Ok(())
}

fn carried_bytes(len: usize, group: u32) -> u64 {
    8 * (len + 2 * len.div_ceil(group as usize)) as u64
}

// Maximum byte size for a chunked batch's input or output buffer (bounds staging/VRAM footprint).
const CHUNK_BATCH_BUF_BYTES: u64 = 64 << 20;
// Maximum chunks per GPU submission (bounds uniform buffer size and per-submit encoder length).
const MAX_BATCH_CHUNKS: usize = 64;

fn storage_align(gpu: &Gpu) -> u64 {
    let a = (gpu.limits.min_storage_buffer_offset_alignment as u64).max(8);
    if a.is_multiple_of(8) {
        a
    } else {
        a * (8 >> a.trailing_zeros().min(3))
    }
}

fn max_batch_chunks() -> usize {
    #[cfg(test)]
    {
        MAX_BATCH_CHUNKS.min(CHUNK_BATCH_CAP.get()).max(1)
    }
    #[cfg(not(test))]
    {
        MAX_BATCH_CHUNKS
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkSlot {
    pub(crate) base: usize,
    pub(crate) ci: usize,
    pub(crate) mi: usize,
    pub(crate) in_offset: u64,
    pub(crate) out_offset: u64,
    pub(crate) out_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkBatch {
    pub(crate) slots: Vec<ChunkSlot>,
    pub(crate) in_bytes: u64,
    pub(crate) out_bytes: u64,
}

// Group chunks of `long` (`l` limbs) against `short` (`s` limbs) into batches whose packed input
// and output buffers respect `align` (multiple of `min_storage_buffer_offset_alignment` and 8),
// `per_buf_cap`, `max_io_total`, and `max_chunks`. Each batch always holds at least one chunk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_chunk_batches(
    l: usize,
    s: usize,
    chunk_len: usize,
    group: u32,
    align: u64,
    per_buf_cap: u64,
    max_io_total: u64,
    max_chunks: usize,
) -> Vec<ChunkBatch> {
    let align = align.max(8);
    let max_chunks = max_chunks.max(1);
    let mut batches = Vec::new();
    let mut slots: Vec<ChunkSlot> = Vec::new();
    let (mut in_bytes, mut out_bytes) = (0u64, 0u64);
    let mut base = 0usize;
    while base < l {
        let ci = (l - base).min(chunk_len);
        let mi = ci + s - 1;
        let in_len = 8 * ci as u64;
        let out_len = carried_bytes(mi, group);
        let fits = if slots.is_empty() {
            Some((0u64, 0u64, in_len, out_len))
        } else if slots.len() >= max_chunks {
            None
        } else {
            in_bytes
                .checked_next_multiple_of(align)
                .zip(out_bytes.checked_next_multiple_of(align))
                .and_then(|(in_off, out_off)| Some((in_off, out_off, in_off.checked_add(in_len)?, out_off.checked_add(out_len)?)))
                .filter(|&(_, _, in_end, out_end)| {
                    let Some(in_alloc) = in_end.checked_next_multiple_of(256) else {
                        return false;
                    };
                    let Some(out_alloc) = out_end.checked_next_multiple_of(256) else {
                        return false;
                    };
                    in_alloc <= per_buf_cap
                        && out_alloc <= per_buf_cap
                        && in_alloc.saturating_add(out_alloc) <= max_io_total
                        && usize::try_from(in_end).is_ok()
                        && usize::try_from(out_end).is_ok()
                })
        };
        if let Some((in_offset, out_offset, in_end, out_end)) = fits {
            slots.push(ChunkSlot { base, ci, mi, in_offset, out_offset, out_bytes: out_len });
            in_bytes = in_end;
            out_bytes = out_end;
            base += ci;
        } else {
            batches.push(ChunkBatch { slots: std::mem::take(&mut slots), in_bytes, out_bytes });
            in_bytes = 0;
            out_bytes = 0;
        }
    }
    if !slots.is_empty() {
        batches.push(ChunkBatch { slots, in_bytes, out_bytes });
    }
    batches
}

impl<'g> Job<'g> {
    fn new(gpu: &'g Gpu, t: &Tuning) -> Self {
        let most = max_group(gpu);
        let (group, wide) = (t.device_group.min(most), t.device_int64 != 0 && gpu.int64);
        let (group64, native) = (t.device_group64.min(most), t.device_native64 != 0 && gpu.int64);
        Job {
            gpu,
            group,
            layers: t.device_layers,
            columns: t.device_columns,
            wide,
            group64,
            native,
            t: *t,
            binds: Vec::new(),
            bind_index: HashMap::new(),
            steps: Vec::new(),
            uniforms: Vec::new(),
            copies: Vec::new(),
        }
    }

    fn copy64(&mut self, from: &wgpu::Buffer, at: u64, to: &wgpu::Buffer, into: u64, bytes: u64) {
        if bytes > 0 {
            self.copies.push((self.steps.len(), Copy64 { from: from.clone(), at, to: to.clone(), into, bytes }));
        }
    }

    fn key64(&self, kernel: Kernel64) -> Key64 {
        Key64 {
            kernel,
            native: self.native,
            group: self.group64,
            steps: Vec::new(),
            back: Vec::new(),
            inv: false,
            regs: 0,
            strided: false,
            offsets: Vec::new(),
            load: None,
            batch: false,
            flags: 0,
            ops: 0,
            terms_len: 0,
            terms: [TermOp::default(); MAX_FUSED_TERMS],
        }
    }

    // A 60-bit dispatch binding `bounds` in `access` order; declined where the module does not compile
    // in this form.
    fn pass64(&mut self, key: Key64, bounds: Vec<Bound>, words: [u32; WORDS64], shape: (usize, usize)) -> Result<(), Declined> {
        if let Some(why) = &self.gpu.broken64[key.native as usize] {
            return Err(declined(why.clone()));
        }
        let access = key.access();
        debug_assert!(bounds.len() == access.len(), "{key:?} binds {} buffers, not {}", bounds.len(), access.len());
        self.push(Pipe::Wide(key), Binds { access, at: 0, words: WORDS64, bounds }, words.to_vec(), 0, shape)
    }

    fn key(&self, kernel: Kernel) -> Key {
        Key {
            kernel,
            layers: 0,
            regs: 0,
            strided: false,
            odd: 0,
            load: false,
            pair: false,
            primes: 0,
            group: self.group,
            wide: self.wide,
            flags: 0,
            ops: 0,
            terms_len: 0,
            terms: [TermOp::default(); MAX_FUSED_TERMS],
        }
    }

    fn push(&mut self, key: Pipe, binds: Binds, mut words: Vec<u32>, at: usize, (count, blocks): (usize, usize)) -> Result<(), Declined> {
        if matches!(key, Pipe::Pool(_)) {
            if let Some(why) = &self.gpu.broken {
                return Err(declined(why.clone()));
            }
        }
        if !self.gpu.layouts.contains_key(binds.access) {
            return Err(declined(format!(
                "pipeline '{}' needs layout '{}' which exceeds the device's storage-buffer limit ({})",
                key.entry(),
                binds.access,
                self.gpu.limits.max_storage_buffers_per_shader_stage
            )));
        }
        if count == 0 || blocks == 0 {
            return Ok(());
        }
        // Each tier has its own workgroup.
        let group = key.group() as usize;
        let most = self.gpu.limits.max_compute_workgroups_per_dimension.max(1) as usize;
        let (count_u32, row_u32, offset, grid) = check_grid_indices(count, group, most, blocks, self.steps.len(), self.gpu.stride)?;
        words[at] = count_u32;
        words[at + 1] = row_u32;
        words.resize((self.gpu.stride / 4) as usize, 0);
        self.uniforms.extend(words);
        let binds_idx = if let Some(&idx) = self.bind_index.get(&binds) {
            idx
        } else {
            let idx = self.binds.len();
            self.bind_index.insert(binds.clone(), idx);
            self.binds.push(binds);
            idx
        };
        self.steps.push(Step { key, binds: binds_idx, offset, grid });
        Ok(())
    }

    fn pass(&mut self, key: Key, bounds: Vec<Bound>, words: [u32; PARAM_WORDS], shape: (usize, usize)) -> Result<(), Declined> {
        let access = key.access();
        debug_assert!(bounds.len() == access.len(), "{key:?} binds {} buffers, not {}", bounds.len(), access.len());
        self.push(Pipe::Pool(key), Binds { access, at: 0, words: PARAM_WORDS, bounds }, words.to_vec(), COUNT, shape)
    }

    fn load(&mut self, x: &Bound, n: usize, (limbs, len): &(Bound, usize), prime: &Prime) -> Result<(), Declined> {
        let mut words = prime.params_checked(0, n, 0)?;
        let len_u32 = u32::try_from(*len).map_err(|_| too_large(format!("operand length {len} exceeds u32")))?;
        if *len > 0 {
            u32::try_from(len.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                .map_err(|_| too_large(format!("operand u32 index for {len} limbs exceeds u32")))?;
        }
        words[LIMBS] = len_u32;
        self.pass(self.key(Kernel::Load), vec![x.clone(), limbs.clone()], words, (n, 1))
    }

    // How `steps` run: trips over runs of outer stages whose radices multiply to at most
    // `device_trip64`, then the core's passes.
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

    // The 60-bit lazy network in place (the tests', and a spectrum's way back).
    #[allow(clippy::too_many_arguments)]
    fn network64(&mut self, x: &Bound, n: usize, prime: &[u32; WORDS64], table: &Table64, inv: bool, takes: u64, limbs: Option<&Load64>, fused: bool) -> Result<(), Declined> {
        if n < 2 {
            return Ok(());
        }
        let steps = steps64(n, takes, inv, &self.t);
        self.run64(x, &View64 { steps: &steps, points: n, k: n.trailing_zeros(), table }, prime, inv, limbs, fused)
    }

    // A view's steps in place: trips, then the core's passes; backward the reverse. Forward its first
    // step loads `limbs`. Where `fused`, the core's last forward pass is left to `tile_mul64`.
    fn run64(&mut self, x: &Bound, view: &View64, prime: &[u32; WORDS64], inv: bool, limbs: Option<&Load64>, fused: bool) -> Result<(), Declined> {
        let (steps, n, table) = (view.steps, view.points, view.table);
        if view.k >= 32 || table.cs >= 32 {
            return Err(too_large(format!("60-bit view shift ({}, {}) exceeds u32 shift width", view.k, table.cs)));
        }
        let Schedule64 { trips, stages, mut passes } = self.schedule64(steps, view.k);
        if fused {
            passes.pop();
        }
        let mut words = Self::words64(n, prime, table)?;
        words[K64] = view.k;
        let tables = Bound::whole(table.buffer.clone(), table.buffer.size());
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
            words[LEN64] = u32::try_from(n / blocks).map_err(|_| too_large("60-bit trip block length exceeds u32"))?;
            words[LEG64] = u32::try_from(n / blocks / points).map_err(|_| too_large("60-bit trip leg length exceeds u32"))?;
            let mut bounds = vec![x.clone(), tables.clone()];
            let (load, batch) = loads(load, &mut words, &mut bounds).map_or((None, false), |(two, batch)| (Some(two), batch));
            let offsets = range
                .clone()
                .map(|s| u32::try_from(table.levels[s]).map_err(|_| too_large("60-bit stage offset exceeds u32")))
                .collect::<Result<Vec<_>, _>>()?;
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

    fn words64(n: usize, prime: &[u32; WORDS64], table: &Table64) -> Result<[u32; WORDS64], Declined> {
        let mut words = *prime;
        let k = n.trailing_zeros();
        if k >= 32 || table.cs >= 32 {
            return Err(too_large(format!("60-bit shift ({k}, {}) exceeds u32 shift width", table.cs)));
        }
        words[K64] = k;
        words[T0_64] = u32::try_from(table.t0).map_err(|_| too_large("60-bit table offset exceeds u32"))?;
        words[CS64] = table.cs;
        words[N64] = u32::try_from(n).map_err(|_| too_large(format!("60-bit transform size {n} exceeds u32")))?;
        Ok(words)
    }

    // One 60-bit prime's convolution: loads and forward transforms, the pointwise product (fused with
    // the last forward and first backward pass where that is a contiguous tile pass), the backward
    // transform.
    #[allow(clippy::type_complexity)]
    fn convolution64(&mut self, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize, prime: &[u32; WORDS64], table: &Table64) -> Result<(), Declined> {
        let (takes, k) = (loaded_under(n), n.trailing_zeros());
        let (steps, back) = (steps64(n, takes, false, &self.t), steps64(n, 4, true, &self.t));
        let schedule = self.schedule64(&steps, k);
        let first_loads = !schedule.trips.is_empty() || schedule.passes.len() > schedule.fused().is_some() as usize;
        let points = |buffer: &wgpu::Buffer| Bound::whole(buffer.clone(), 8 * n as u64);
        let limbs = |buffer: &wgpu::Buffer, len: usize| (Bound::whole(buffer.clone(), 8 * len.max(1) as u64), len);
        let (x, y) = (points(x), b.map(|(y, ..)| points(y)));
        let mut operands = vec![(x.clone(), limbs(a.0, a.1))];
        if let (Some(y), Some((_, limbs_b, len))) = (&y, b) {
            operands.push((y.clone(), limbs(limbs_b, len)));
        }
        let mut loads = Vec::new();
        for (points, (ops, len)) in &operands {
            let len_u32 = u32::try_from(*len).map_err(|_| too_large(format!("operand length {len} exceeds u32")))?;
            if first_loads {
                loads.push(Some(Load64 { ops: ops.clone(), words: vec![(LIMBS64, len_u32)], batch: false, two: takes == 2 }));
            } else {
                let mut words = Self::words64(n, prime, table)?;
                words[LIMBS64] = len_u32;
                let key = Key64 { load: Some(takes == 2), ..self.key64(Kernel64::Load) };
                self.pass64(key, vec![points.clone(), ops.clone()], words, (n, 1))?;
                loads.push(None);
            }
        }
        let view = |steps| View64 { steps, points: n, k, table };
        self.convolve64(&x, y.as_ref(), (&view(&steps), &view(&back)), prime, [loads[0].as_ref(), loads.get(1).and_then(Option::as_ref)])
    }

    // One operand's limbs into x and their forward transform (a spectrum's).
    fn forward64(&mut self, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), n: usize, prime: &[u32; WORDS64], table: &Table64) -> Result<(), Declined> {
        let (takes, k) = (loaded_under(n), n.trailing_zeros());
        let steps = steps64(n, takes, false, &self.t);
        let schedule = self.schedule64(&steps, k);
        let points = Bound::whole(x.clone(), 8 * n as u64);
        let ops = Bound::whole(a.0.clone(), 8 * a.1.max(1) as u64);
        let len_u32 = u32::try_from(a.1).map_err(|_| too_large(format!("operand length {} exceeds u32", a.1)))?;
        let load = if !schedule.trips.is_empty() || !schedule.passes.is_empty() {
            Some(Load64 { ops, words: vec![(LIMBS64, len_u32)], batch: false, two: takes == 2 })
        } else {
            let mut words = Self::words64(n, prime, table)?;
            words[LIMBS64] = len_u32;
            let key = Key64 { load: Some(takes == 2), ..self.key64(Kernel64::Load) };
            self.pass64(key, vec![points.clone(), ops], words, (n, 1))?;
            None
        };
        self.run64(&points, &View64 { steps: &steps, points: n, k, table }, prime, false, load.as_ref(), false)
    }

    // A convolution's steps on a view of x and y: each forward, the product (`product_step64`), x
    // backward.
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

    // The pointwise product, fused with the core's last forward and first backward pass where `last`
    // names it.
    fn product_step64(&mut self, x: &Bound, y: Option<&Bound>, forward: &View64, back: &View64, prime: &[u32; WORDS64], last: Option<std::ops::Range<usize>>) -> Result<(), Declined> {
        let n = forward.points;
        if forward.k >= 32 || forward.table.cs >= 32 {
            return Err(too_large(format!("60-bit product shift ({}, {}) exceeds u32 shift width", forward.k, forward.table.cs)));
        }
        let mut words = Self::words64(n, prime, forward.table)?;
        words[K64] = forward.k;
        let stages = stages64(forward.steps);
        match last {
            Some(range) => {
                let regs = self.t.device_layers64;
                let kernel = if y.is_some() { Kernel64::TileMul } else { Kernel64::TileSqr };
                let core = |steps: &[Step64]| steps[stages + range.start..stages + range.end].to_vec();
                let key = Key64 { steps: core(forward.steps), back: core(back.steps), regs, ..self.key64(kernel) };
                let tables = Bound::whole(forward.table.buffer.clone(), forward.table.buffer.size());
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

    #[allow(clippy::too_many_arguments)]
    fn crt64(&mut self, res: &[wgpu::Buffer], out: &wgpu::Buffer, len: usize, at: usize, n: usize, crt: &ScaledCrt64, carry: bool, group: u32) -> Result<(), Declined> {
        self.crt64_at(res, out, 0, len, at, n, crt, carry, group)
    }

    #[allow(clippy::too_many_arguments)]
    fn crt64_at(&mut self, res: &[wgpu::Buffer], out: &wgpu::Buffer, out_offset: u64, len: usize, at: usize, n: usize, crt: &ScaledCrt64, carry: bool, group: u32) -> Result<(), Declined> {
        let (len_u32, at_u32) = check_crt64_indices(len, at, carry, group)?;
        let out_bytes = if carry { carried_bytes(len, group) } else { 24 * len as u64 };
        let mut bounds = vec![Bound::slice(out.clone(), out_offset, out_bytes)];
        bounds.extend(res.iter().map(|buffer| Bound::whole(buffer.clone(), 8 * n as u64)));
        let flags = if crt.signed_parts().is_some() { SIGNED } else { 0 } | if carry { CARRY } else { 0 };
        self.pass64(Key64 { flags, group, ..self.key64(Kernel64::Crt) }, bounds, crt_words64(len_u32, at_u32, crt), (len, 1))
    }

    fn roots32<P: NTTPrime32>(&mut self, half: usize, m: usize, aux_words: &[u32]) -> Result<wgpu::Buffer, Declined> {
        if half > 0 {
            u32::try_from(half.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                .map_err(|_| too_large(format!("30-bit table of {half} entries exceeds u32")))?;
        }
        let bytes = 8 * half as u64;
        let buffer = self.gpu.ensure(&mut None, bytes, USAGE)?;
        let aux = self.gpu.write(&mut None, aux_words)?;
        let prime = Prime::of::<P>();
        let mut params = prime.params_checked(half, 0, m)?;
        params[LIMBS] = ((1u64 << 62) / P::P as u64) as u32;
        let bounds = vec![Bound::whole(buffer.clone(), bytes), Bound::whole(aux, as_bytes(aux_words).len() as u64)];
        self.pass(self.key(Kernel::Roots), bounds, params, (half, 1))?;
        Ok(buffer)
    }

    fn passes(&self, n: usize) -> Passes {
        schedule(n.trailing_zeros(), self.layers, self.group, self.columns, self.gpu.limits.max_compute_workgroup_storage_size)
    }

    // One prime's convolution: loads and forward transforms, the product (fused where the core's last
    // pass is a contiguous tile pass), backward.
    fn convolution(&mut self, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize, prime: &Prime, have: &Have) -> Result<(), Declined> {
        let last = self.passes(n).last().copied().filter(|&(_, lq, tile)| have.core.is_some() && lq == 0 && tile == Some(false));
        let fused = last.is_some();
        let points = |buffer: &wgpu::Buffer| Bound::whole(buffer.clone(), 4 * n as u64);
        let limbs = |buffer: &wgpu::Buffer, len: usize| (Bound::whole(buffer.clone(), 8 * len as u64), len);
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

    // Operands' limbs into their points and forward transforms, both operands of a product in each pass
    // where it can. The first pass (the trip, or a strided tile pass) loads the limbs; elsewhere the
    // load is its own pass.
    fn forward(&mut self, operands: &[(Bound, (Bound, usize))], n: usize, prime: &Prime, have: &Have, fused: bool) -> Result<(), Declined> {
        let points: Vec<Bound> = operands.iter().map(|(points, _)| points.clone()).collect();
        let limbs: Vec<(Bound, usize)> = operands.iter().map(|(_, limbs)| limbs.clone()).collect();
        if !have.outer.is_empty() {
            // A pair's trip holds twice its odd part in registers (too many for 27) and binds seven
            // buffers.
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

    #[cfg(test)]
    fn transform(&mut self, x: &wgpu::Buffer, n: usize, prime: &Prime, have: &Have, inv: bool) -> Result<(), Declined> {
        self.network(&Bound::whole(x.clone(), 4 * n as u64), n, prime, have, inv, false)
    }

    // `transform` without the core's last forward pass where `fused`.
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

    fn trip(&mut self, points: &[Bound], n: usize, prime: &Prime, have: &Have, inv: bool, limbs: &[(Bound, usize)]) -> Result<(), Declined> {
        let odd = n >> n.trailing_zeros();
        let q = n / odd;
        let mut words = prime.params_checked(0, n, q)?;
        // The points, three tables (the last again where fewer), the second operand's points, the
        // limbs.
        let mut bounds = vec![points[0].clone()];
        bounds.extend((0..3).map(|at| {
            let (radix, len, table) = &have.outer[at.min(have.outer.len() - 1)];
            Bound::whole(table.clone(), 8 * legs(*radix, *len) as u64)
        }));
        bounds.extend(points[1..].iter().cloned());
        for (at, (ops, len)) in limbs.iter().enumerate() {
            let len_u32 = u32::try_from(*len).map_err(|_| too_large(format!("operand length {len} exceeds u32")))?;
            if *len > 0 {
                u32::try_from(len.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                    .map_err(|_| too_large(format!("operand u32 index for {len} limbs exceeds u32")))?;
            }
            words[LIMBS + at] = len_u32;
            bounds.push(ops.clone());
        }
        let kernel = if inv { Kernel::TripBwd } else { Kernel::TripFwd };
        let key = Key { odd: odd as u32, load: !limbs.is_empty(), pair: points.len() == 2, ..self.key(kernel) };
        self.pass(key, bounds, words, (q, 1))
    }

    // The core's layers over every block, in `schedule`'s passes; a tile pass on both operands at once
    // when workgroup storage and storage-buffer limits allow, otherwise one operand at a time. A
    // forward core's first (strided) pass loads limbs where given.
    #[allow(clippy::too_many_arguments)]
    fn core(&mut self, points: &[Bound], n: usize, prime: &Prime, have: &Have, inv: bool, fused: bool, limbs: &[(Bound, usize)]) -> Result<(), Declined> {
        let Some((table, half)) = &have.core else {
            return Ok(());
        };
        if *half > 0 {
            u32::try_from(half.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                .map_err(|_| too_large(format!("30-bit core table of {half} entries exceeds u32")))?;
        }
        let tw = Bound::whole(table.clone(), 8 * *half as u64);
        let mut passes = self.passes(n);
        if fused {
            passes.pop();
        }
        if inv {
            passes.reverse();
        }
        let t = self.group.trailing_zeros() + self.layers;
        let mut limbs = limbs;
        for (layers, lq, tile) in passes {
            let words = prime.params_checked(*half, n, lq as usize)?;
            match tile {
                Some(strided) => {
                    let kernel = if inv { Kernel::TileBwd } else { Kernel::TileFwd };
                    let pair = tile_pair_fits(
                        points.len(),
                        !limbs.is_empty(),
                        t,
                        self.gpu.limits.max_storage_buffers_per_shader_stage,
                        self.gpu.limits.max_compute_workgroup_storage_size,
                    );
                    let first_limbs = limbs;
                    limbs = &[];
                    if pair {
                        let mut w = words;
                        let mut bounds = vec![points[0].clone(), tw.clone(), points[1].clone()];
                        for (at, (ops, len)) in first_limbs.iter().enumerate() {
                            let len_u32 = u32::try_from(*len).map_err(|_| too_large(format!("operand length {len} exceeds u32")))?;
                            if *len > 0 {
                                u32::try_from(len.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                                    .map_err(|_| too_large(format!("operand u32 index for {len} limbs exceeds u32")))?;
                            }
                            w[LIMBS + at] = len_u32;
                            bounds.push(ops.clone());
                        }
                        let key = Key { layers, regs: self.layers, strided, load: !first_limbs.is_empty(), pair: true, ..self.key(kernel) };
                        self.pass(key, bounds, w, (n >> self.layers, 1))?;
                    } else {
                        for (idx, x) in points.iter().enumerate() {
                            let mut w = words;
                            let mut bounds = vec![x.clone(), tw.clone()];
                            let has_load = if let Some((ops, len)) = first_limbs.get(idx) {
                                let len_u32 = u32::try_from(*len).map_err(|_| too_large(format!("operand length {len} exceeds u32")))?;
                                if *len > 0 {
                                    u32::try_from(len.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                                        .map_err(|_| too_large(format!("operand u32 index for {len} limbs exceeds u32")))?;
                                }
                                w[LIMBS] = len_u32;
                                bounds.push(ops.clone());
                                true
                            } else {
                                false
                            };
                            let key = Key { layers, regs: self.layers, strided, load: has_load, pair: false, ..self.key(kernel) };
                            self.pass(key, bounds, w, (n >> self.layers, 1))?;
                        }
                    }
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

    // The core's last forward pass on x and y, the product, and the pass backward on x.
    fn tile_mul(&mut self, x: &Bound, y: Option<&Bound>, n: usize, layers: u32, prime: &Prime, have: &Have) -> Result<(), Declined> {
        let Some((table, half)) = &have.core else {
            return Err(declined("a fused pass with no core"));
        };
        if *half > 0 {
            u32::try_from(half.checked_mul(2).and_then(|v| v.checked_sub(1)).unwrap_or(usize::MAX))
                .map_err(|_| too_large(format!("30-bit core table of {half} entries exceeds u32")))?;
        }
        let kernel = if y.is_some() { Kernel::TileMul } else { Kernel::TileSqr };
        let bounds = [x.clone(), Bound::whole(table.clone(), 8 * *half as u64)].into_iter().chain(y.cloned()).collect();
        let key = Key { layers, regs: self.layers, ..self.key(kernel) };
        self.pass(key, bounds, prime.params_checked(*half, n, 0)?, (n >> self.layers, 1))
    }

    fn pointwise(&mut self, x: &Bound, y: Option<&Bound>, n: usize, prime: &Prime) -> Result<(), Declined> {
        let kernel = if y.is_some() { Kernel::Pointwise } else { Kernel::Square };
        let bounds = std::iter::once(x.clone()).chain(y.cloned()).collect();
        self.pass(self.key(kernel), bounds, prime.params_checked(0, n, 0)?, (n, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn crt(&mut self, res: &[(wgpu::Buffer, usize)], out: &wgpu::Buffer, len: usize, at: usize, crt: &ScaledCrt32, carry: bool, group: u32) -> Result<(), Declined> {
        self.crt_at(res, out, 0, len, at, crt, carry, group)
    }

    #[allow(clippy::too_many_arguments)]
    fn crt_at(&mut self, res: &[(wgpu::Buffer, usize)], out: &wgpu::Buffer, out_offset: u64, len: usize, at: usize, crt: &ScaledCrt32, carry: bool, group: u32) -> Result<(), Declined> {
        let at_u32 = check_crt32_indices(len, at, carry, group)?;
        // Every prime's residues (five primes bind the first again as the sixth), then the limbs.
        let mut bounds: Vec<Bound> = (0..NTT_MAX_PRIMES).map(|at| res.get(at).unwrap_or(&res[0])).map(|(buffer, n)| Bound::whole(buffer.clone(), 4 * *n as u64)).collect();
        let out_bytes = if carry { carried_bytes(len, group) } else { 24 * len as u64 };
        bounds.push(Bound::slice(out.clone(), out_offset, out_bytes));
        let binds = Binds { access: CRT_ACCESS, at: 8, words: CRT_WORDS, bounds };
        let mut words = vec![0u32; CRT_WORDS];
        words[2] = at_u32;
        words[4..].copy_from_slice(&crt.device_words());
        let flags = if crt.is_signed() { SIGNED } else { 0 } | if carry { CARRY } else { 0 };
        self.push(Pipe::Pool(Key { primes: crt.primes() as u32, flags, group, ..self.key(Kernel::Crt) }), binds, words, 0, (len, 1))
    }

    // Submitted, then `bytes` of `from` mapped: `from` itself where it can be, or its staging copy.
    fn submit(self, state: &mut State, from: &wgpu::Buffer, bytes: u64) -> Result<wgpu::Buffer, Declined> {
        let gpu = self.gpu;
        let mut encoder = self.encode(state)?;
        let staging = if from.usage().contains(wgpu::BufferUsages::MAP_READ) {
            from.clone()
        } else {
            let staging = gpu.ensure(&mut state.staging, bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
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

    // Submitted with `from`'s bytes to be mapped, not waited for (`InFlight64::land`).
    fn launch(self, state: &mut State, from: &[Bound], staging: usize) -> Result<InFlight64, Declined> {
        let gpu = self.gpu;
        let mut encoder = self.encode(state)?;
        let bytes = from.iter().map(|bound| bound.bytes).sum();
        let mapped = match from {
            [only] if only.offset == 0 && only.buffer.usage().contains(wgpu::BufferUsages::MAP_READ) => only.buffer.clone(),
            _ => {
                let mapped = gpu.ensure(&mut state.staging64[staging], bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
                let mut at = 0;
                for bound in from {
                    encoder.copy_buffer_to_buffer(&bound.buffer, bound.offset, &mapped, at, bound.bytes);
                    at += bound.bytes;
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

    // Submitted and not waited for: the queue keeps calls in order.
    fn send(self, state: &mut State) -> Result<wgpu::SubmissionIndex, Declined> {
        let gpu = self.gpu;
        let encoder = self.encode(state)?;
        Ok(gpu.queue.submit([encoder.finish()]))
    }

    fn submit_wait(self, state: &mut State) -> Result<(), Declined> {
        let gpu = self.gpu;
        let encoder = self.encode(state)?;
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|error| declined(error.to_string()))
    }

    fn encode(self, state: &mut State) -> Result<wgpu::CommandEncoder, Declined> {
        let gpu = self.gpu;
        let uniforms = gpu.ensure(&mut state.uniforms, 4 * self.uniforms.len() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
        gpu.queue.write_buffer(&uniforms, 0, as_bytes(&self.uniforms));
        let params = |binding: u32, words: usize| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &uniforms, offset: 0, size: NonZeroU64::new(4 * words as u64) }),
        };
        fn at(binding: u32, bound: &Bound) -> wgpu::BindGroupEntry<'_> {
            let resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &bound.buffer,
                offset: bound.offset,
                size: NonZeroU64::new(bound.bytes),
            });
            wgpu::BindGroupEntry { binding, resource }
        }
        let keys: Vec<(wgpu::Buffer, Binds)> = self.binds.into_iter().map(|binds| (uniforms.clone(), binds)).collect();
        for step in &self.steps {
            gpu.ensure_pipeline(state, &step.key);
        }
        let mut cache = gpu.bind_groups.lock().unwrap_or_else(|e| e.into_inner());
        let misses = keys.iter().filter(|key| !cache.contains_key(*key)).count();
        if misses > 0 && cache.len() + misses > Gpu::BIND_GROUP_CAP {
            cache.clear();
        }
        for key in &keys {
            if !cache.contains_key(key) {
                let Binds { access, at: first, words, bounds } = &key.1;
                let entries: Vec<_> = std::iter::once(params(*first, *words)).chain(bounds.iter().zip(first + 1..).map(|(bound, binding)| at(binding, bound))).collect();
                let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &gpu.layouts[*access].0, entries: &entries });
                cache.insert(key.clone(), group);
            }
        }
        let groups: Vec<&wgpu::BindGroup> = keys.iter().map(|key| &cache[key]).collect();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Compute passes, broken where a copy comes between them.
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
                pass.set_bind_group(0, groups[step.binds], &[step.offset]);
                pass.dispatch_workgroups(step.grid[0], step.grid[1], step.grid[2]);
            }
            at = stop;
        }
        Ok(encoder)
    }
}

struct InFlight64 {
    mapped: wgpu::Buffer,
    bytes: u64,
    index: wgpu::SubmissionIndex,
    got: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl InFlight64 {
    fn land(self, gpu: &Gpu, f: impl FnOnce(&[u8])) -> Result<(), Declined> {
        gpu.waited(&self.mapped, wgpu::PollType::Wait { submission_index: Some(self.index), timeout: None }, &self.got)?;
        read(&self.mapped, self.bytes, f)
    }
}

fn read(staging: &wgpu::Buffer, bytes: u64, f: impl FnOnce(&[u8])) -> Result<(), Declined> {
    let got = staging.slice(..bytes).get_mapped_range().map(|view| f(&view[..]));
    staging.unmap();
    got.map_err(|error| declined(error.to_string()))
}

#[cfg(test)]
thread_local! {
    // Test hooks: decline this thread's products; find no device; run out of memory on the next ways of
    // holding a 60-bit product; and record the ways, mode and piece a 60-bit product took, and how many
    // of a caller's products the device ran.
    pub(crate) static DECLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static PRODUCTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static NO_DEVICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static OOM64: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(crate) static REACHED64: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(crate) static MODE64: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
    pub(crate) static PIECE64: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Storage buffers a fused terms pass may bind, under the device's own limit.
    pub(crate) static TERMS_CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    // Count of chunked GPU products executed via `product_chunked32` / `product_chunked64`.
    pub(crate) static CHUNKED_PRODUCTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Cap on chunks per GPU batch in `product_chunked32` / `product_chunked64` (tests multi-batch).
    pub(crate) static CHUNK_BATCH_CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

// Storage buffers a fused terms pass may bind.
fn terms_storage(gpu: &Gpu) -> usize {
    let most = gpu.limits.max_storage_buffers_per_shader_stage as usize;
    #[cfg(test)]
    let most = most.min(TERMS_CAP.get());
    most
}

// Ways through a split product the tests must reach, as bits of `REACHED64`.
#[cfg(test)]
pub(crate) mod reached64 {
    pub(crate) const THREE: u32 = 1;
    pub(crate) const ONE_OUT: u32 = 2;
    pub(crate) const ROW0: u32 = 4;
    pub(crate) const FIRST: u32 = 8;
    pub(crate) const NONE: u32 = 16;
    pub(crate) const WHOLE_ROW: u32 = 32;
    pub(crate) const CARRY_ROWS: u32 = 64;
    pub(crate) const CARRY_OUT: u32 = 128;
    pub(crate) const CARRY_STRADDLE: u32 = 256;
    pub(crate) const CARRY_FALLBACK: u32 = 512;
}

#[cfg(test)]
fn reach64(bit: u32) {
    REACHED64.set(REACHED64.get() | bit);
}

// The device for a call, or why not; where a test's `DECLINE` acts.
fn device() -> Result<&'static Gpu, Declined> {
    #[cfg(test)]
    if DECLINE.get() {
        return Err(declined("the test asked"));
    }
    gpu().ok_or_else(no_adapter)
}

// `work` under the error scopes and the state's lock.
fn stream(work: impl FnOnce(&Gpu, &mut State) -> Result<(), Declined>) -> Result<(), Declined> {
    let gpu = device()?;
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    gpu.scoped(&mut state, |state| work(gpu, state), |()| ())
}

// `work` under the error scopes, one submission, `bytes` of its result read by `read_out`, all under
// the state's lock, held until the buffer is read.
fn run(t: &Tuning, bytes: u64, work: impl FnOnce(&Gpu, &mut State, &mut Job) -> Result<wgpu::Buffer, Declined>, read_out: impl FnOnce(&[u8])) -> Result<(), Declined> {
    let gpu = device()?;
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    let state = &mut *state;
    let mapped = gpu.scoped(
        state,
        |state| {
            let mut job = Job::new(gpu, t);
            let from = work(gpu, state, &mut job)?;
            job.submit(state, &from, bytes)
        },
        |mapped| mapped.unmap(),
    )?;
    read(&mapped, bytes, read_out)
}

/// a b (a squared) on the device's pool tier at `sizes`, into `out`; untouched where declined.
pub(crate) fn product(sizes: &NttSizes, a: &[u64], b: Option<&[u64]>, out: Out<'_>, t: &Tuning) -> Result<(), Declined> {
    let gpu = device()?;
    let len = out.coefficients();
    debug_assert!(sizes.sizes().iter().all(|&n| len <= n));
    let carry = matches!(out, Out::Carried(..));
    let base_group = t.device_group.min(max_group(gpu));
    let group = if carry {
        carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size)
            .ok_or_else(|| declined("carrying CRT exceeds the device's workgroup storage"))?
    } else {
        base_group
    };
    let bytes = if carry { carried_bytes(len, group) } else { 24 * len as u64 };
    let crt = CRT32.scaled(sizes);
    // Buffers sized by the longest transform, so growing products remake them only as sizes grow.
    let most = sizes.sizes().iter().copied().max().unwrap_or(1) as u64;
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let tables = ensure_tables32(gpu, state, t, sizes)?;
        let ops = Operands::up(gpu, state, a, b, 8 * most, 4 * most)?;
        let mut res = Vec::new();
        for (slot, ((prime, have), &n)) in tables.into_iter().zip(sizes.sizes()).enumerate() {
            let x = gpu.ensure(&mut state.points[slot], 4 * n as u64, USAGE)?;
            job.convolution(&x, (&ops.a, a.len()), ops.b(), n, &prime, &have)?;
            res.push((x, n));
        }
        let limbs = limbs_out(gpu, state, most as usize)?;
        job.crt(&res, &limbs, len, 0, &crt, carry, group)?;
        Ok(limbs)
    };
    let threads = read_threads(gpu, t.pool_from);
    run(t, bytes, work, |limbs| land(limbs, out, group as usize, threads))
}

/// 1D overlap-add chunked product on the device's 30-bit pool tier: uploads `short` once and
/// transforms it into `b_points` on VRAM (merged into batch 0, paired with chunk 0's forward
/// passes), then executes batches of chunks in a single command encoder + submit + read per batch.
pub(crate) fn product_chunked32(
    sizes: &NttSizes,
    chunk_len: usize,
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    top: &mut u64,
    t: &Tuning,
) -> Result<(), Declined> {
    let (l, s) = (long.len(), short.len());
    let least = l + s - 1;
    let max_ci = chunk_len.min(l);
    let max_mi = max_ci + s - 1;
    debug_assert!(l > 0 && s > 0 && chunk_len > 0 && out.len() == least && sizes.sizes().iter().all(|&n| max_mi <= n));
    let crt = CRT32.scaled(sizes);
    let gpu = device()?;
    let res = stream(|gpu, state| {
        let base_group = t.device_group.min(max_group(gpu));
        let group = carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size)
            .ok_or_else(|| declined("carrying CRT exceeds the device's workgroup storage"))?;
        let tables = ensure_tables32(gpu, state, t, sizes)?;
        let primes: Vec<(usize, (Prime, Have))> = sizes.sizes().iter().copied().zip(tables).collect();

        // Upload `short` once; its forward spectrum is built into `b_points` during batch 0
        // (paired with chunk 0's forward passes to read twiddles once) and reused across all chunks.
        let b_limbs = gpu.upload(&mut state.limbs[1], short, 8 * s as u64)?;
        let b_limbs_bound = Bound::whole(b_limbs, 8 * s as u64);
        let mut b_bufs = Vec::with_capacity(sizes.cnt);
        let mut x_bufs = Vec::with_capacity(sizes.cnt);
        for (slot, &(n, _)) in primes.iter().enumerate() {
            b_bufs.push(gpu.ensure(&mut state.b_points[slot], 4 * n as u64, USAGE)?);
            x_bufs.push(gpu.ensure(&mut state.points[slot], 4 * n as u64, USAGE)?);
        }
        let res: Vec<(wgpu::Buffer, usize)> = x_bufs.iter().zip(primes.iter()).map(|(x, &(n, _))| (x.clone(), n)).collect();

        let align = storage_align(gpu);
        let per_buf_cap = CHUNK_BATCH_BUF_BYTES.min(gpu.most(true));
        let batches = plan_chunk_batches(l, s, chunk_len, group, align, per_buf_cap, u64::MAX, max_batch_chunks());

        let mut pending_top = 0u64;
        let mut b_ready = false;
        let mut in_slices = Vec::new();
        for batch in &batches {
            in_slices.clear();
            in_slices.extend(batch.slots.iter().map(|slot| (&long[slot.base..slot.base + slot.ci], slot.in_offset)));
            let a_limbs = gpu.upload_chunks(&mut state.limbs[0], &in_slices, batch.in_bytes)?;
            let out_buf = limbs_out_bytes(gpu, state, batch.out_bytes)?;

            let mut job = Job::new(gpu, t);
            let last_passes: Vec<_> = primes
                .iter()
                .map(|&(n, (_, ref have))| job.passes(n).last().copied().filter(|&(_, lq, tile)| have.core.is_some() && lq == 0 && tile == Some(false)))
                .collect();

            for slot in &batch.slots {
                let a_bound = Bound::slice(a_limbs.clone(), slot.in_offset, 8 * slot.ci as u64);
                let pair_b = !b_ready;
                b_ready = true;
                for (p, &(n, (ref prime, ref have))) in primes.iter().enumerate() {
                    let x_bound = Bound::whole(x_bufs[p].clone(), 4 * n as u64);
                    let b_bound = Bound::whole(b_bufs[p].clone(), 4 * n as u64);
                    let last = last_passes[p];
                    if pair_b {
                        job.forward(
                            &[(x_bound.clone(), (a_bound.clone(), slot.ci)), (b_bound.clone(), (b_limbs_bound.clone(), s))],
                            n,
                            prime,
                            have,
                            last.is_some(),
                        )?;
                    } else {
                        job.forward(&[(x_bound.clone(), (a_bound.clone(), slot.ci))], n, prime, have, last.is_some())?;
                    }
                    match last {
                        Some((layers, _, _)) => job.tile_mul(&x_bound, Some(&b_bound), n, layers, prime, have)?,
                        None => job.pointwise(&x_bound, Some(&b_bound), n, prime)?,
                    }
                    job.network(&x_bound, n, prime, have, true, last.is_some())?;
                }
                job.crt_at(&res, &out_buf, slot.out_offset, slot.mi, 0, &crt, true, group)?;
            }

            let mapped = job.submit(state, &out_buf, batch.out_bytes)?;
            let threads = read_threads(gpu, t.pool_from);
            read(&mapped, batch.out_bytes, |bytes| {
                for slot in &batch.slots {
                    let start = slot.out_offset as usize;
                    let end = start + slot.out_bytes as usize;
                    let overlap = if slot.base == 0 { 0 } else { s };
                    land_chunk_with(&bytes[start..end], &mut out[slot.base..slot.base + slot.mi], overlap, &mut pending_top, group as usize, threads);
                }
            })?;
        }
        *top = pending_top;
        #[cfg(test)]
        CHUNKED_PRODUCTS.set(CHUNKED_PRODUCTS.get() + 1);
        Ok(())
    });
    if res.as_ref().is_err_and(|e| e.too_large) {
        clear_state_buffers(gpu);
    }
    res
}

/// 1D overlap-add chunked product on the device's 60-bit tier: keeps `b_spec` and all three prime
/// tables resident on VRAM (`Mode64::Kept` footprint) and executes batches of chunks within the
/// device memory budget in a single command encoder + submit + read per batch.
pub(crate) fn product_chunked64(
    n: usize,
    chunk_len: usize,
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    top: &mut u64,
    t: &Tuning,
) -> Result<(), Declined> {
    let (l, s) = (long.len(), short.len());
    let least = l + s - 1;
    let max_ci = chunk_len.min(l);
    let max_mi = max_ci + s - 1;
    debug_assert!(l > 0 && s > 0 && chunk_len > 0 && out.len() == least && max_mi <= n);
    let gpu = device()?;
    let most = capped((gpu.most(true) / 8) as usize, t.device_chunk64);
    let budget = t.device_memory64.map_or(u64::MAX, |most| most as u64);
    let fits = 2 * n + 2 * 135 <= most && 3 * max_mi <= most && max_ci.max(s) <= most;
    let fixed_bytes = 8u64.saturating_mul((6 * n + s + 3 * (2 * n + 2 * 135)) as u64);
    let whole_bytes = fixed_bytes.saturating_add(8u64.saturating_mul((max_ci + 3 * max_mi) as u64));
    if !fits || whole_bytes > budget {
        return Err(too_large("60-bit chunked product exceeds device memory budget"));
    }
    let crt = CRT64.scaled(n);
    let words = primes_words64();
    let (takes, k) = (loaded_under(n), n.trailing_zeros());
    let (steps, back) = (steps64(n, takes, false, t), steps64(n, 4, true, t));
    let res = stream(|gpu, state| {
        let base_group = t.device_group64.min(max_group(gpu));
        let group = carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size)
            .ok_or_else(|| declined("60-bit carrying CRT exceeds the device's workgroup storage"))?;
        let tables = [tables64::<Q1>(gpu, state, n, t)?, tables64::<Q2>(gpu, state, n, t)?, tables64::<Q3>(gpu, state, n, t)?];

        let b_limbs = gpu.upload(&mut state.limbs[1], short, 8 * s as u64)?;
        let s_u32 = u32::try_from(s).map_err(|_| too_large(format!("operand length {s} exceeds u32")))?;
        let mut b_bufs = Vec::with_capacity(3);
        let mut x_bufs = Vec::with_capacity(3);
        for p in 0..3 {
            b_bufs.push(gpu.ensure(&mut state.b_points[p], 8 * n as u64, USAGE)?);
            x_bufs.push(gpu.ensure(&mut state.points[p], 8 * n as u64, USAGE)?);
        }

        let align = storage_align(gpu);
        let per_buf_cap = CHUNK_BATCH_BUF_BYTES.min(gpu.most(true)).min(8u64.saturating_mul(most as u64));
        let max_io_total = budget.saturating_sub(fixed_bytes);
        let batches = plan_chunk_batches(l, s, chunk_len, group, align, per_buf_cap, max_io_total, max_batch_chunks());

        let mut pending_top = 0u64;
        let mut b_ready = false;
        let mut in_slices = Vec::new();
        for batch in &batches {
            in_slices.clear();
            in_slices.extend(batch.slots.iter().map(|slot| (&long[slot.base..slot.base + slot.ci], slot.in_offset)));
            let a_limbs = gpu.upload_chunks(&mut state.limbs[0], &in_slices, batch.in_bytes)?;
            let out_buf = limbs_out_bytes(gpu, state, batch.out_bytes)?;

            let mut job = Job::new(gpu, t);
            let schedule = job.schedule64(&steps, k);
            let last = schedule.fused();
            let fused = last.is_some();
            let first_loads = !schedule.trips.is_empty() || schedule.passes.len() > fused as usize;

            if !b_ready {
                b_ready = true;
                let b_ops = Bound::whole(b_limbs.clone(), 8 * s as u64);
                for p in 0..3 {
                    let b_bound = Bound::whole(b_bufs[p].clone(), 8 * n as u64);
                    let fwd_view = View64 { steps: &steps, points: n, k, table: &tables[p] };
                    let load = if first_loads {
                        Some(Load64 { ops: b_ops.clone(), words: vec![(LIMBS64, s_u32)], batch: false, two: takes == 2 })
                    } else {
                        let mut w = Job::words64(n, &words[p], &tables[p])?;
                        w[LIMBS64] = s_u32;
                        let key = Key64 { load: Some(takes == 2), ..job.key64(Kernel64::Load) };
                        job.pass64(key, vec![b_bound.clone(), b_ops.clone()], w, (n, 1))?;
                        None
                    };
                    job.run64(&b_bound, &fwd_view, &words[p], false, load.as_ref(), fused)?;
                }
            }

            for slot in &batch.slots {
                let ci_u32 = u32::try_from(slot.ci).map_err(|_| too_large(format!("operand length {} exceeds u32", slot.ci)))?;
                let a_ops = Bound::slice(a_limbs.clone(), slot.in_offset, 8 * slot.ci as u64);
                for p in 0..3 {
                    let x_bound = Bound::whole(x_bufs[p].clone(), 8 * n as u64);
                    let b_bound = Bound::whole(b_bufs[p].clone(), 8 * n as u64);
                    let fwd_view = View64 { steps: &steps, points: n, k, table: &tables[p] };
                    let bwd_view = View64 { steps: &back, points: n, k, table: &tables[p] };
                    let load = if first_loads {
                        Some(Load64 { ops: a_ops.clone(), words: vec![(LIMBS64, ci_u32)], batch: false, two: takes == 2 })
                    } else {
                        let mut w = Job::words64(n, &words[p], &tables[p])?;
                        w[LIMBS64] = ci_u32;
                        let key = Key64 { load: Some(takes == 2), ..job.key64(Kernel64::Load) };
                        job.pass64(key, vec![x_bound.clone(), a_ops.clone()], w, (n, 1))?;
                        None
                    };
                    job.run64(&x_bound, &fwd_view, &words[p], false, load.as_ref(), fused)?;
                    job.product_step64(&x_bound, Some(&b_bound), &fwd_view, &bwd_view, &words[p], last.clone())?;
                    job.run64(&x_bound, &bwd_view, &words[p], true, None, fused)?;
                }
                job.crt64_at(&x_bufs, &out_buf, slot.out_offset, slot.mi, 0, n, &crt, true, group)?;
            }

            let mapped = job.submit(state, &out_buf, batch.out_bytes)?;
            let threads = read_threads(gpu, t.pool_from64);
            read(&mapped, batch.out_bytes, |bytes| {
                for slot in &batch.slots {
                    let start = slot.out_offset as usize;
                    let end = start + slot.out_bytes as usize;
                    let overlap = if slot.base == 0 { 0 } else { s };
                    land_chunk_with(&bytes[start..end], &mut out[slot.base..slot.base + slot.mi], overlap, &mut pending_top, group as usize, threads);
                }
            })?;
        }
        *top = pending_top;
        #[cfg(test)]
        CHUNKED_PRODUCTS.set(CHUNKED_PRODUCTS.get() + 1);
        Ok(())
    });
    if res.as_ref().is_err_and(|e| e.too_large) {
        clear_state_buffers(gpu);
    }
    res
}

// Free all cached device buffers except compiled pipelines and the uniform buffer.
fn clear_state_buffers(gpu: &Gpu) {
    let mut state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    let (pipelines, uniforms) = (std::mem::take(&mut state.pipelines), state.uniforms.take());
    *state = State { pipelines, uniforms, ..Default::default() };
    gpu.clear_bind_groups();
}

pub(crate) fn release_buffers() {
    if let Some(gpu) = gpu() {
        clear_state_buffers(gpu);
    }
}

/// Direct 60-bit `Mode64::Kept` product on the device (zero host scratch), declining with
/// `too_large` if it does not fit `device_memory64` or the device's buffer limits.
pub(crate) fn product64_whole(n: usize, a: &[u64], b: Option<&[u64]>, out: Out<'_>, t: &Tuning) -> Result<(), Declined> {
    let gpu = device()?;
    let len = out.coefficients();
    let (la, lb) = (a.len(), b.map_or(0, |b| b.len()));
    let most = capped((gpu.most(true) / 8) as usize, t.device_chunk64);
    let budget = t.device_memory64.map_or(u64::MAX, |most| most as u64);
    let y = if b.is_some() { n } else { 0 };
    // `whole_product64` allocates `limbs_out(n)` (`3 * n` u64 words) and `Operands::up(..., 8 * n)`.
    let whole_bytes = 8u64.saturating_mul((3 * n + y + la + lb + 3 * len + 3 * (2 * n + 2 * 135)) as u64);
    let fits = 2 * n + 2 * 135 <= most && 3 * n <= most && la.max(lb) <= most;
    if !fits || whole_bytes > budget {
        return Err(too_large("60-bit direct product exceeds device memory budget"));
    }
    let res = whole_product64(n, a, b, out, t);
    if res.as_ref().is_err_and(|e| e.too_large) {
        clear_state_buffers(gpu);
    }
    res
}

// A product's operands on the device: a's limbs, and b's with a buffer of `y` bytes for its points.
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

    fn b(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, usize)> {
        self.b.as_ref().map(|(y, limbs, len)| (y, limbs, *len))
    }
}

/// a b (a squared) on the device's 60-bit tier at n points, held the first way (`Mode64`) that fits
/// `device_memory64` and the device; out of core on ever smaller pieces last. Declined only for a
/// fault.
pub(crate) fn product64(n: usize, a: &[u64], b: Option<&[u64]>, mut limbs: Out<'_>, scratch: &mut [u64], t: &Tuning) -> Result<(), Declined> {
    let gpu = device()?;
    let len = limbs.coefficients();
    debug_assert!(len <= n && a.len() <= n && b.is_none_or(|b| b.len() <= n));
    let (la, lb) = (a.len(), b.map_or(0, |b| b.len()));
    let most = capped((gpu.most(true) / 8) as usize, t.device_chunk64);
    let budget = t.device_memory64.map_or(u64::MAX, |most| most as u64);
    let y = if b.is_some() { n } else { 0 };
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
    // Out of core a row's job and a batch each fit a sixteenth of the budget, then pieces halve while
    // that shrinks them; skipped when the caller's scratch is too short (e.g. a 30-bit plan or
    // square falling over to 60-bit on the GPU), so VRAM modes still run and CPU fallback stays clean.
    let out_modes = (scratch.len() >= 3 * n + y).then(|| {
        let out = Rows64::new(n, t, most.min((budget / 64).min(usize::MAX as u64) as usize));
        std::iter::successors(Some(out), |rows| Some(Rows64::new(n, t, rows.piece() / 2)).filter(|half| half.piece() < rows.piece()))
    });
    let mut why = None;
    for mode in ladder.into_iter().chain(out_modes.into_iter().flatten().map(Mode64::Out)) {
        let out = limbs.reborrow();
        let got = match &mode {
            #[cfg(test)]
            _ if OOM64.get() > 0 => {
                OOM64.set(OOM64.get() - 1);
                Err(too_large("the device is out of memory (the test asked)"))
            }
            Mode64::Kept => whole_product64(n, a, b, out, t),
            Mode64::OneTable => one_table_product64(n, a, b, out, t),
            Mode64::Rows(rows) => product_rows64(rows, a, b, out, &mut *scratch, false),
            Mode64::Out(rows) => product_rows64(rows, a, b, out, &mut *scratch, true),
        };
        match got {
            Err(declined) if declined.too_large => {
                // Free all but the pipelines and the numbers' buffer.
                clear_state_buffers(gpu);
                why = Some(declined);
            }
            got => {
                #[cfg(test)]
                MODE64.set(mode.rank());
                return got;
            }
        }
    }
    Err(why.unwrap_or_else(|| too_large("a 60-bit product's scratch is too short to hold it out of core")))
}

// How a 60-bit product is held, in the order tried: whole with tables kept, whole with one prime's
// tables at a time, as rows on the device, out of core in the caller's scratch.
enum Mode64 {
    Kept,
    OneTable,
    Rows(Rows64),
    Out(Rows64),
}

#[cfg(test)]
impl Mode64 {
    fn rank(&self) -> u32 {
        match self {
            Mode64::Kept => 0,
            Mode64::OneTable => 1,
            Mode64::Rows(_) => 2,
            Mode64::Out(_) => 3,
        }
    }
}

// A 60-bit transform's tables on the device, kept by odd part; made there where none is long enough.
fn tables64<Q: NTTPrime64>(gpu: &Gpu, state: &mut State, n: usize, t: &Tuning) -> Result<Table64, Declined> {
    let core = 1usize << n.max(1).trailing_zeros();
    let odd = n.max(1) / core;
    if let Some(table) = state.tables64[Q::IDX].get(&odd).filter(|table| core <= 1 << table.cs) {
        return Ok(table.clone());
    }
    if let Some(old) = state.tables64[Q::IDX].remove(&odd) {
        gpu.evict_bind_groups(&old.buffer);
    }
    let mut job = Job::new(gpu, t);
    let table = TableSpec64::whole::<Q>(n, usize::MAX, core.trailing_zeros()).make::<Q>(&mut job, &mut None, &mut state.aux64)?;
    job.submit_wait(state)?;
    state.tables64[Q::IDX].insert(odd, table.clone());
    Ok(table)
}

fn whole_product64(n: usize, a: &[u64], b: Option<&[u64]>, out: Out<'_>, t: &Tuning) -> Result<(), Declined> {
    let gpu = device()?;
    let len = out.coefficients();
    let carry = matches!(out, Out::Carried(..));
    let base_group = t.device_group64.min(max_group(gpu));
    let group = if carry {
        carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size)
            .ok_or_else(|| declined("60-bit carrying CRT exceeds the device's workgroup storage"))?
    } else {
        base_group
    };
    let bytes = if carry { carried_bytes(len, group) } else { 24 * len as u64 };
    let crt = CRT64.scaled(n);
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let ops = Operands::up(gpu, state, a, b, 8 * n as u64, 8 * n as u64)?;
        let (first, b) = ((&ops.a, a.len()), ops.b());
        let res = [prime64::<Q1>(gpu, state, job, first, b, n)?, prime64::<Q2>(gpu, state, job, first, b, n)?, prime64::<Q3>(gpu, state, job, first, b, n)?];
        let limbs = limbs_out(gpu, state, n)?;
        job.crt64(&res, &limbs, len, 0, n, &crt, carry, group)?;
        Ok(limbs)
    };
    let threads = read_threads(gpu, t.pool_from64);
    run(t, bytes, work, |limbs| land(limbs, out, group as usize, threads))
}

fn one_table_product64(n: usize, a: &[u64], b: Option<&[u64]>, out: Out<'_>, t: &Tuning) -> Result<(), Declined> {
    let len = out.coefficients();
    let carry = matches!(out, Out::Carried(..));
    stream(|gpu, state| {
        let base_group = t.device_group64.min(max_group(gpu));
        let group = if carry {
            carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size)
                .ok_or_else(|| declined("60-bit carrying CRT exceeds the device's workgroup storage"))?
        } else {
            base_group
        };
        let bytes = if carry { carried_bytes(len, group) } else { 24 * len as u64 };
        let ops = Operands::up(gpu, state, a, b, 8 * n as u64, 8 * n as u64)?;
        let (first, b) = ((&ops.a, a.len()), ops.b());
        state.tables64 = Default::default();
        gpu.clear_bind_groups();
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
        job.crt64(&res, &out_buffer, len, 0, n, &CRT64.scaled(n), carry, group)?;
        let mapped = job.submit(state, &out_buffer, bytes)?;
        let threads = read_threads(gpu, t.pool_from64);
        read(&mapped, bytes, |limbs| land(limbs, out, group as usize, threads))
    })
}

#[allow(clippy::type_complexity)]
fn one_prime64<Q: NTTPrime64>(state: &mut State, job: &mut Job, x: &wgpu::Buffer, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize) -> Result<(), Declined> {
    let table = TableSpec64::whole::<Q>(n, usize::MAX, n.max(1).trailing_zeros()).make::<Q>(job, &mut state.table64, &mut state.aux64)?;
    job.convolution64(x, a, b, n, &prime_words64::<Q>(), &table)
}

// The CRT's output buffer: mappable where memory is shared.
fn limbs_out(gpu: &Gpu, state: &mut State, n: usize) -> Result<wgpu::Buffer, Declined> {
    limbs_out_bytes(gpu, state, 24 * n as u64)
}

fn limbs_out_bytes(gpu: &Gpu, state: &mut State, bytes: u64) -> Result<wgpu::Buffer, Declined> {
    let read = if gpu.shared { wgpu::BufferUsages::MAP_READ } else { wgpu::BufferUsages::COPY_SRC };
    gpu.ensure(&mut state.out, bytes, wgpu::BufferUsages::STORAGE | read)
}

const PARALLEL_READ_MIN_BYTES: usize = 4 << 20;

// Threads for copying out of a discrete GPU's mapped readback buffer. Unified/shared memory
// (`gpu.shared`) and single-thread tunings (`pool.is_none()`) stay on the caller's thread.
fn read_threads(gpu: &Gpu, pool: Option<usize>) -> usize {
    if gpu.shared || pool.is_none() {
        1
    } else {
        rayon::current_num_threads().clamp(1, 4)
    }
}

// Copy `src` into `dst`, fanning across `threads` OS threads via `std::thread::scope` when
// `threads > 1` and the buffer is large enough to amortize thread wakeup (never via rayon, so a
// caller holding `gpu.state` cannot deadlock by stealing another device call).
fn copy_bytes(dst: &mut [u8], src: &[u8], threads: usize) {
    debug_assert_eq!(dst.len(), src.len());
    if threads <= 1 || dst.len() < PARALLEL_READ_MIN_BYTES {
        dst.copy_from_slice(src);
        return;
    }
    let chunk = dst.len().div_ceil(threads).next_multiple_of(4096);
    std::thread::scope(|scope| {
        let mut dst_rest = dst;
        let mut src_rest = src;
        while dst_rest.len() > chunk {
            let (d, dr) = dst_rest.split_at_mut(chunk);
            let (s, sr) = src_rest.split_at(chunk);
            scope.spawn(move || d.copy_from_slice(s));
            dst_rest = dr;
            src_rest = sr;
        }
        dst_rest.copy_from_slice(src_rest);
    });
}

fn spread(limbs: &[u8], out: [&mut [u64]; 3], threads: usize) {
    let ends = 8 * out[0].len();
    if threads <= 1 || 3 * ends < PARALLEL_READ_MIN_BYTES {
        for (k, limb) in out.into_iter().enumerate() {
            as_bytes_mut(limb).copy_from_slice(&limbs[k * ends..(k + 1) * ends]);
        }
        return;
    }
    let chunk = ends.div_ceil(threads).next_multiple_of(4096);
    let [lo, mid, hi] = out;
    let (mut d0, mut d1, mut d2) = (as_bytes_mut(lo), as_bytes_mut(mid), as_bytes_mut(hi));
    let (s0, rest) = limbs[..3 * ends].split_at(ends);
    let (s1, s2) = rest.split_at(ends);
    let (mut s0, mut s1, mut s2) = (s0, s1, s2);
    std::thread::scope(|scope| {
        while d0.len() > chunk {
            let (a0, r0) = d0.split_at_mut(chunk);
            let (a1, r1) = d1.split_at_mut(chunk);
            let (a2, r2) = d2.split_at_mut(chunk);
            let (b0, sr0) = s0.split_at(chunk);
            let (b1, sr1) = s1.split_at(chunk);
            let (b2, sr2) = s2.split_at(chunk);
            scope.spawn(move || {
                a0.copy_from_slice(b0);
                a1.copy_from_slice(b1);
                a2.copy_from_slice(b2);
            });
            (d0, d1, d2) = (r0, r1, r2);
            (s0, s1, s2) = (sr0, sr1, sr2);
        }
        d0.copy_from_slice(s0);
        d1.copy_from_slice(s1);
        d2.copy_from_slice(s2);
    });
}

// Apply each workgroup's two-limb carry tail from a device carrying CRT pass into `out` and `top`.
fn apply_carry_tails_from(out: &mut [u64], top: &mut u64, group: usize, tail: impl Fn(usize) -> (u64, u64)) {
    let len = out.len();
    let groups = len.div_ceil(group);
    let mut add_limb = |idx: usize, v: u64| -> bool {
        if idx < len {
            let (s, c) = out[idx].overflowing_add(v);
            out[idx] = s;
            c
        } else {
            debug_assert!(idx == len, "a product carried past its limbs");
            let (s, c) = (*top).overflowing_add(v);
            *top = s;
            debug_assert!(!c, "a product carried past its limbs");
            c
        }
    };
    for g in 0..groups {
        let (t0, t1) = tail(g);
        let mut i = ((g + 1) * group).min(len);
        let mut carry = add_limb(i, t0) as u64;
        if t1 != 0 || carry != 0 {
            i += 1;
            if i <= len {
                let c1 = add_limb(i, t1);
                let c2 = add_limb(i, carry);
                carry = (c1 | c2) as u64;
                while carry != 0 {
                    i += 1;
                    debug_assert!(i <= len, "a product carried past its limbs");
                    carry = add_limb(i, 1) as u64;
                }
            } else {
                debug_assert!(t1 == 0 && carry == 0, "a product carried past its limbs");
            }
        }
    }
}

fn apply_carry_tails(out: &mut [u64], top: &mut u64, tails: &[[u8; 8]], group: usize) {
    apply_carry_tails_from(out, top, group, |g| (u64::from_le_bytes(tails[2 * g]), u64::from_le_bytes(tails[2 * g + 1])));
}

// The CRT's limbs into `out`: apart (lo, mid, hi in turn), or carried on the device (one limb a
// coefficient, then each workgroup's two-limb carry tail).
fn land(limbs: &[u8], out: Out<'_>, group: usize, threads: usize) {
    match out {
        Out::Split(out) => spread(limbs, out, threads),
        Out::Carried(out, top) => {
            let len = out.len();
            let groups = len.div_ceil(group);
            copy_bytes(as_bytes_mut(out), &limbs[..8 * len], threads);
            *top = 0;
            let tails = limbs[8 * len..8 * (len + 2 * groups)].as_chunks::<8>().0;
            apply_carry_tails(out, top, tails, group);
        }
    }
}

// Land one GPU chunk's carrying-CRT output directly into `out_dst` (`mi` limbs), overlap-adding
// `overlap` (`0` for chunk 0, `s` for chunks >= 1) limbs including the prior chunk's `pending_top`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn land_chunk(limbs: &[u8], out_dst: &mut [u64], overlap: usize, pending_top: &mut u64, group: usize) {
    land_chunk_with(limbs, out_dst, overlap, pending_top, group, 1);
}

fn land_chunk_with(limbs: &[u8], out_dst: &mut [u64], overlap: usize, pending_top: &mut u64, group: usize, threads: usize) {
    let mi = out_dst.len();
    let groups = mi.div_ceil(group);
    let tails = limbs[8 * mi..8 * (mi + 2 * groups)].as_chunks::<8>().0;
    if overlap == 0 {
        copy_bytes(as_bytes_mut(out_dst), &limbs[..8 * mi], threads);
        *pending_top = 0;
        apply_carry_tails(out_dst, pending_top, tails, group);
        return;
    }
    debug_assert!(overlap <= mi);
    out_dst[overlap - 1] = *pending_top;
    let raw = limbs[..8 * mi].as_chunks::<8>().0;
    let mut carry = 0u64;
    for j in 0..overlap {
        let v = u64::from_le_bytes(raw[j]);
        let (s0, c0) = out_dst[j].overflowing_add(v);
        let (s1, c1) = s0.overflowing_add(carry);
        out_dst[j] = s1;
        carry = (c0 | c1) as u64;
    }
    let mut at = overlap;
    while at < mi && carry != 0 {
        let v = u64::from_le_bytes(raw[at]);
        let (s0, c0) = v.overflowing_add(carry);
        out_dst[at] = s0;
        carry = c0 as u64;
        at += 1;
    }
    if at < mi {
        copy_bytes(as_bytes_mut(&mut out_dst[at..mi]), &limbs[8 * at..8 * mi], threads);
    }
    let mut top = carry;
    apply_carry_tails(out_dst, &mut top, tails, group);
    *pending_top = top;
}

#[allow(clippy::type_complexity)]
fn prime64<Q: NTTPrime64>(gpu: &Gpu, state: &mut State, job: &mut Job, a: (&wgpu::Buffer, usize), b: Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>, n: usize) -> Result<wgpu::Buffer, Declined> {
    let table = tables64::<Q>(gpu, state, n, &job.t)?;
    let x = gpu.ensure(&mut state.points[Q::IDX], 8 * n as u64, USAGE)?;
    job.convolution64(&x, a, b, n, &prime_words64::<Q>(), &table)?;
    Ok(x)
}

// A 60-bit product held as rows: the blocks the first `d` steps leave, `rows` of `len` points, `dc` of
// those steps' layers its core's. Column levels run on batches of columns, row levels on each row, the
// CPU's steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Split64 {
    pub(crate) d: usize,
    pub(crate) rows: usize,
    pub(crate) len: usize,
    pub(crate) dc: u32,
}

// The least depth whose blocks hold at most `most` points.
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

// A 60-bit table as `Table64` lays it out, made on the device: its stages' twists, then `blocks` core
// tables of 2^`cs` roots made by `roots_kernel64` from each block's first root at each depth.
struct TableSpec64 {
    levels: Vec<Vec<[u64; 2]>>,
    blocks: usize,
    cs: u32,
    twists: Vec<[u64; 2]>,
}

impl TableSpec64 {
    fn whole<Q: NTTPrime64>(n: usize, levels: usize, cs: u32) -> TableSpec64 {
        let n = n.max(1);
        let odd = n >> n.trailing_zeros();
        let twists = (0..odd).flat_map(|block| layer_roots64::<Q>(core_kind(odd, frequency(odd, block)), cs).into_iter().map(shoup_of64::<Q>));
        TableSpec64 { levels: stage_twists64::<Q>(n).into_iter().take(levels).collect(), blocks: odd, cs, twists: twists.collect() }
    }

    // Row r's table, as its own transform reads it: split in the stages, whole cores and its share of
    // later twists; split in the core, a block of one, its roots from one twist a depth.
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
            let (firsts, steps) = (layer_roots64::<Q>(kind, cs + dc), core_steps64::<Q>(cs + dc));
            let twists = (0..cs).map(|d| shoup_of64::<Q>(times_steps64::<Q>(firsts[(d + dc) as usize], at << d, &steps))).collect();
            TableSpec64 { levels: Vec::new(), blocks: 1, cs, twists }
        }
    }

    fn make<Q: NTTPrime64>(&self, job: &mut Job, slot: &mut Option<wgpu::Buffer>, aux: &mut Option<wgpu::Buffer>) -> Result<Table64, Declined> {
        debug_assert!(self.twists.len() == self.blocks * self.cs as usize);
        let gpu = job.gpu;
        let (mut levels, mut t0) = (Vec::new(), 0usize);
        for level in &self.levels {
            levels.push(t0);
            t0 = t0.checked_add(level.len()).ok_or_else(|| too_large("60-bit table size overflows usize"))?;
        }
        let (t0_u32, entries) = check_table64_indices(t0, self.blocks, self.cs, self.twists.len())?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buffer = gpu.ensure(slot, 16 * (t0 + entries) as u64, usage)?;
        for (level, &at) in self.levels.iter().zip(&levels) {
            gpu.queue.write_buffer(&buffer, 16 * at as u64, as_bytes(level.as_flattened()));
        }
        // A step for each index bit under the top layer's, then the twists (and one more root, so the
        // binding is never empty).
        let mut roots = core_steps64::<Q>(self.cs.saturating_sub(1));
        roots.resize(self.cs as usize, [0, 0]);
        roots.extend_from_slice(&self.twists);
        roots.push([0, 0]);
        let aux = gpu.ensure(aux, 16 * roots.len() as u64, usage)?;
        gpu.queue.write_buffer(&aux, 0, as_bytes(roots.as_flattened()));
        let mut words = prime_words64::<Q>();
        words[T0_64] = t0_u32;
        words[CS64] = self.cs;
        let bounds = vec![Bound::whole(buffer.clone(), buffer.size()), Bound::whole(aux.clone(), aux.size())];
        job.pass64(job.key64(Kernel64::Roots), bounds, words, (entries, 1))?;
        Ok(Table64 { buffer, t0, cs: self.cs, levels })
    }
}

enum Store64<'a> {
    Device(Vec<wgpu::Buffer>),
    Host(&'a mut [u64]),
}

fn scatter64(words: &mut [u64], got: &[u8], rows: usize, len: usize, j0: usize, b: usize) {
    for r in 0..rows {
        as_bytes_mut(&mut words[r * len + j0..r * len + j0 + b]).copy_from_slice(&got[8 * r * b..8 * (r + 1) * b]);
    }
}

// What a transform's first pass loads: the limbs, the words saying which each slot takes, whether it is
// a batch, and whether limbs go under 2p or 4p.
struct Load64 {
    ops: Bound,
    words: Vec<(usize, u32)>,
    batch: bool,
    two: bool,
}

type RowLimbs64 = ((wgpu::Buffer, usize), Option<(wgpu::Buffer, usize)>);

struct Rows64 {
    t: Tuning,
    n: usize,
    split: Split64,
    batch: usize,
    forward: Vec<Step64>,
    back: Vec<Step64>,
}

impl Rows64 {
    fn new(n: usize, t: &Tuning, cap: usize) -> Rows64 {
        let (forward, back) = (steps64(n, loaded_under(n), false, t), steps64(n, 4, true, t));
        let split = split64(&forward, n, cap);
        let most = capped(1usize << split.len.trailing_zeros(), t.device_batch64).min((cap / split.rows).max(1));
        let batch = 1usize << (usize::BITS - 1 - most.max(1).leading_zeros());
        Rows64 { t: *t, n, split, batch, forward, back }
    }

    // The most points a piece holds on the device, a row or a batch of every row's columns: what to
    // halve where they do not fit.
    fn piece(&self) -> usize {
        self.split.len.max(self.split.rows * self.batch)
    }

    // Columns a batch takes for all three primes at once: a quarter of `batch`.
    fn narrow(&self) -> usize {
        (self.batch / 4).max(1)
    }

    // Prime Q's column table, made in its own submission and kept for the product; None without column
    // levels.
    fn column_table<Q: NTTPrime64>(&self, gpu: &Gpu, state: &mut State, p: usize) -> Result<Option<Table64>, Declined> {
        if self.split.d == 0 {
            return Ok(None);
        }
        let mut job = Job::new(gpu, &self.t);
        let table = TableSpec64::whole::<Q>(self.n, self.split.d, self.split.dc).make::<Q>(&mut job, &mut state.column_tables64[p], &mut state.aux64)?;
        job.submit_wait(state)?;
        Ok(Some(table))
    }

    fn batch_view<'a>(&'a self, inv: bool, b: usize, table: &'a Table64) -> View64<'a> {
        let Split64 { d, rows, dc, .. } = self.split;
        View64 { steps: if inv { &self.back[..d] } else { &self.forward[..d] }, points: rows * b, k: dc + b.trailing_zeros(), table }
    }

    // What a batch of b columns from j0 loads: slot r b + j is slot r len + j0 + j, taking limb (n - s)
    // mod n or 0. Only rows from the first with a limb are sent, b words a row; under them slot 0's
    // limb is sent as a word.
    fn chunk(&self, limbs: &[u64], j0: usize, b: usize, chunk: &mut Vec<u64>) -> Result<Vec<(usize, u32)>, Declined> {
        let Split64 { rows, len, .. } = self.split;
        let (n, la) = (self.n, limbs.len());
        if la == 0 {
            chunk.clear();
            #[cfg(test)]
            reach64(reached64::NONE);
            let sent = rows
                .checked_mul(b)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| too_large("60-bit batch slot offset exceeds u32"))?;
            return Ok(vec![(SENT64, sent), (FIRST64, 0), (LIMB0_64, 0), (LIMB0_64 + 1, 0)]);
        }
        // Row r's least limb in the batch falls as r grows.
        let first = (0..rows).find(|&r| n - r * len - j0 - (b - 1) < la).unwrap_or(rows);
        chunk.clear();
        chunk.resize((rows - first) * b, 0);
        for (r, run) in (first..rows).zip(chunk.chunks_mut(b)) {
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
        let sent = first
            .checked_mul(b)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| too_large("60-bit batch slot offset exceeds u32"))?;
        Ok(vec![(SENT64, sent), (FIRST64, first_slot as u32), (LIMB0_64, limbs[0] as u32), (LIMB0_64 + 1, (limbs[0] >> 32) as u32)])
    }

    // The forward column levels of an operand on each of `primes`, b columns a batch, each batch's
    // limbs sent once. Out of core the batches come back into the host's rows, two in flight.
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
            let words = self.chunk(limbs, j0, b, &mut chunk)?;
            let sent = 8 * chunk.len().max(1) as u64;
            let ops = gpu.ensure(&mut state.chunks64[set], sent, USAGE)?;
            gpu.queue.write_buffer(&ops, 0, as_bytes(&chunk));
            let load = Load64 { ops: Bound::whole(ops, sent), words, batch: true, two: loaded_under(self.n) == 2 };
            let mut job = Job::new(gpu, &self.t);
            let mut batches = Vec::new();
            for (p, ((prime, table), dest)) in primes.iter().zip(dests.iter()).enumerate() {
                let batch = gpu.ensure(&mut state.batches64[3 * set + p], bytes, USAGE)?;
                job.run64(&Bound::whole(batch.clone(), bytes), &self.batch_view(false, b, table), prime, false, Some(&load), false)?;
                if let Store64::Device(row) = dest {
                    for (r, row) in row.iter().enumerate() {
                        job.copy64(&batch, 8 * (r * b) as u64, row, 8 * j0 as u64, 8 * b as u64);
                    }
                }
                batches.push(Bound::whole(batch, bytes));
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

    // Row r's levels of a convolution on its own table: forwards, product, backward. With no column
    // levels the one row loads the limbs.
    #[allow(clippy::too_many_arguments)]
    fn row_job<'g, Q: NTTPrime64>(&self, gpu: &'g Gpu, state: &mut State, xr: &Bound, yr: Option<&Bound>, prime: &[u32; WORDS64], r: usize, set: usize, limbs: Option<&RowLimbs64>) -> Result<Job<'g>, Declined> {
        let Split64 { d, len, .. } = self.split;
        let mut job = Job::new(gpu, &self.t);
        let table = TableSpec64::row::<Q>(self.n, &self.split, r).make::<Q>(&mut job, &mut state.row_tables64[set], &mut state.row_aux64[set])?;
        if let Some((a, b)) = limbs {
            let b = match (b, yr) {
                (Some((limbs, len)), Some(y)) => Some((&y.buffer, limbs, *len)),
                _ => None,
            };
            job.convolution64(&xr.buffer, (&a.0, a.1), b, self.n, prime, &table)?;
            return Ok(job);
        }
        let k = if self.split.d >= stages64(&self.forward) { self.split.len } else { self.n }.trailing_zeros();
        let (forward, back) = (View64 { steps: &self.forward[d..], points: len, k, table: &table }, View64 { steps: &self.back[d..], points: len, k, table: &table });
        job.convolve64(xr, yr, (&forward, &back), prime, [None, None])?;
        Ok(job)
    }

    // Prime Q's row levels, each row alone: on the device a row at a time, out of core two rows in
    // flight.
    fn rows<Q: NTTPrime64>(&self, gpu: &Gpu, state: &mut State, x: &mut Store64, y: Option<&Store64>, limbs: Option<&RowLimbs64>) -> Result<(), Declined> {
        let prime = prime_words64::<Q>();
        let (rows, len) = (self.split.rows, self.split.len);
        let bytes = 8 * len as u64;
        match x {
            Store64::Device(xs) => {
                let ys = y.map(|y| if let Store64::Device(ys) = y { ys } else { unreachable!("every array of a product is kept alike") });
                for r in 0..rows {
                    let yr = ys.map(|ys| Bound::whole(ys[r].clone(), bytes));
                    self.row_job::<Q>(gpu, state, &Bound::whole(xs[r].clone(), bytes), yr.as_ref(), &prime, r, 0, limbs)?.submit_wait(state)?;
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
                            Some(Bound::whole(yr, bytes))
                        }
                        None => None,
                    };
                    let job = self.row_job::<Q>(gpu, state, &Bound::whole(xr.clone(), bytes), yr.as_ref(), &prime, r, set, limbs)?;
                    let next = job.launch(state, &[Bound::whole(xr, bytes)], set)?;
                    hand64(&mut flight, Some((next, r)), gpu, |got, at| put(xs, got, at))?;
                }
                hand64(&mut flight, None, gpu, |got, at| put(xs, got, at))
            }
        }
    }

    // Every prime's backward column levels and the CRT, a batch of every row's columns at a time: no
    // prime's result comes down or goes back up.
    #[allow(clippy::type_complexity)]
    fn finish(&self, gpu: &Gpu, state: &mut State, res: &mut [Store64; 3], columns: [Option<([u32; WORDS64], &Table64)>; 3], mut landing: Landing<'_>) -> Result<(), Declined> {
        let Split64 { rows, len, .. } = self.split;
        let b = self.narrow();
        let (points, bytes) = (rows * b, 8 * (rows * b) as u64);
        let crt = CRT64.scaled(self.n);
        let total = landing.coefficients();
        let carry_group = match &landing {
            Landing::Carried { group, .. } => Some(*group as u32),
            _ => None,
        };
        let out_bytes = match carry_group {
            Some(group) => carried_bytes(points, group),
            None => 3 * bytes,
        };
        let shape = BatchShape { rows, len, b, total };
        let put = |landing: &mut Landing<'_>, res: &mut [Store64; 3], j0: usize, got: &[u8]| landing.put(res, shape, j0, got);
        let host = matches!(res[0], Store64::Host(_));
        let (mut flight, mut gathered) = (None, Vec::with_capacity(if host { points } else { 0 }));
        for (i, j0) in (0..len).step_by(b).enumerate() {
            if j0 >= total {
                break;
            }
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
                    job.run64(&Bound::whole(batch.clone(), bytes), &self.batch_view(true, b, table), &prime, true, None, false)?;
                }
                batches.push(batch);
            }
            let out = gpu.ensure(&mut state.batch_out64[set], out_bytes, USAGE)?;
            let (carry, crt_group) = match carry_group {
                Some(group) => (true, group),
                None => (false, job.group64),
            };
            job.crt64(&batches, &out, points, 0, points, &crt, carry, crt_group)?;
            if !host {
                let mapped = job.submit(state, &out, out_bytes)?;
                read(&mapped, out_bytes, |got| put(&mut landing, res, j0, got))?;
                continue;
            }
            let next = job.launch(state, &[Bound::whole(out, out_bytes)], set)?;
            hand64(&mut flight, Some((next, j0)), gpu, |got, at| put(&mut landing, res, at, got))?;
        }
        hand64(&mut flight, None, gpu, |got, at| put(&mut landing, res, at, got))?;
        if let Landing::Carried { out, top, group, tails } = landing {
            *top = 0;
            apply_carry_tails_from(out, top, group, |g| (tails[g][0], tails[g][1]));
        }
        Ok(())
    }
}

// Where `finish` leaves each batch's limbs: apart, lo into the product's limbs with mid and hi
// over the first two primes' residues out of core (each batch writes only words it read), or
// carried directly on the device with per-workgroup two-limb tails stitched after all batches land.
enum Landing<'a> {
    Apart([&'a mut [u64]; 3]),
    Over(&'a mut [u64]),
    Carried {
        out: &'a mut [u64],
        top: &'a mut u64,
        group: usize,
        tails: Vec<[u64; 2]>,
    },
}

#[derive(Clone, Copy)]
struct BatchShape {
    rows: usize,
    len: usize,
    b: usize,
    total: usize,
}

impl Landing<'_> {
    fn coefficients(&self) -> usize {
        match self {
            Landing::Apart([lo, ..]) | Landing::Over(lo) => lo.len(),
            Landing::Carried { out, .. } => out.len(),
        }
    }

    fn put(&mut self, res: &mut [Store64; 3], BatchShape { rows, len, b, total }: BatchShape, j0: usize, got: &[u8]) {
        let points = rows * b;
        if let Landing::Carried { out, group, tails, .. } = self {
            let group = *group;
            debug_assert!(b >= group && b.is_multiple_of(group));
            debug_assert!(len.is_multiple_of(group) && j0.is_multiple_of(group));
            let wgs_per_row = b / group;
            let raw = got[..8 * points].as_chunks::<8>().0;
            let batch_tails = got[8 * points..8 * (points + 2 * (points / group))].as_chunks::<8>().0;
            for r in 0..rows {
                let row_c0 = r * len + j0;
                if row_c0 >= total {
                    break;
                }
                let row_count = b.min(total - row_c0);
                let row_base = r * b;
                as_bytes_mut(&mut out[row_c0..row_c0 + row_count]).copy_from_slice(&got[8 * row_base..8 * (row_base + row_count)]);
                let full_wgs = row_count / group;
                let wg0 = r * wgs_per_row;
                let gw0 = row_c0 / group;
                for w in 0..full_wgs {
                    let wg = wg0 + w;
                    tails[gw0 + w] = [u64::from_le_bytes(batch_tails[2 * wg]), u64::from_le_bytes(batch_tails[2 * wg + 1])];
                }
                let rem = row_count - full_wgs * group;
                if rem > 0 {
                    #[cfg(test)]
                    reach64(reached64::CARRY_STRADDLE);
                    let wg = wg0 + full_wgs;
                    let base = wg * group;
                    let carry0 = u64::from_le_bytes(raw[base + rem]);
                    let carry1 = if rem + 1 < group {
                        u64::from_le_bytes(raw[base + rem + 1])
                    } else {
                        u64::from_le_bytes(batch_tails[2 * wg])
                    };
                    tails[gw0 + full_wgs] = [carry0, carry1];
                }
            }
            return;
        }
        for k in 0..3 {
            let limb: &mut [u64] = match (&mut *self, k) {
                (Landing::Apart(limbs), k) => limbs[k],
                (Landing::Over(lo), 0) => lo,
                (Landing::Over(_), k) => match &mut res[k - 1] {
                    Store64::Host(words) => words,
                    Store64::Device(_) => unreachable!("limbs over residues the host does not hold"),
                },
                (Landing::Carried { .. }, _) => unreachable!(),
            };
            for r in 0..rows {
                let c0 = r * len + j0;
                if c0 >= total {
                    break;
                }
                let (count, from) = (b.min(total - c0), 8 * (k * points + r * b));
                as_bytes_mut(&mut limb[c0..c0 + count]).copy_from_slice(&got[from..from + 8 * count]);
            }
        }
    }
}

// Out of core two sets of buffers in turn: `next` replaces the one in flight, which lands by `put`;
// with no `next`, the last lands.
fn hand64<T>(flight: &mut Option<(InFlight64, T)>, next: Option<(InFlight64, T)>, gpu: &Gpu, put: impl FnOnce(&[u8], T)) -> Result<(), Declined> {
    match std::mem::replace(flight, next) {
        Some((landing, at)) => landing.land(gpu, |got| put(got, at)),
        None => Ok(()),
    }
}

// A 60-bit product on rows, on the device or out of core in `scratch`. Limbs go up a batch at a time
// and load in the batch's first pass (out of core with 6n words of scratch, once for all three primes).
// Then each prime's rows, then `finish`. Carried products run carrying CRT directly on the device
// whenever a batch's per-row width is a multiple of the carrying CRT workgroup; otherwise mid and hi
// wait in the scratch for the host carry.
fn product_rows64(rows: &Rows64, a: &[u64], b: Option<&[u64]>, mut out: Out<'_>, scratch: &mut [u64], out_of_core: bool) -> Result<(), Declined> {
    #[cfg(test)]
    PIECE64.set(rows.piece());
    let n = rows.n;
    let len = out.coefficients();
    let hi_at = if out_of_core { n } else { len };
    let mut carried = false;
    stream(|gpu, state| {
        let b_cols = rows.narrow();
        let base_group = rows.t.device_group64.min(max_group(gpu));
        let carry_g = matches!(out, Out::Carried(..))
            .then(|| carry_group(base_group, gpu.limits.max_compute_workgroup_storage_size))
            .flatten()
            .filter(|&g| b_cols >= g as usize && b_cols.is_multiple_of(g as usize));
        if out_of_core {
            assert!(scratch.len() >= 3 * n + if b.is_some() { n } else { 0 }, "a 60-bit product's scratch is too short to hold it out of core");
        } else if matches!(out, Out::Carried(..)) && carry_g.is_none() {
            assert!(scratch.len() >= 2 * len, "a 60-bit product's scratch is too short for its limbs");
        }
        let tables = [rows.column_table::<Q1>(gpu, state, 0)?, rows.column_table::<Q2>(gpu, state, 1)?, rows.column_table::<Q3>(gpu, state, 2)?];
        let words = primes_words64();
        let column = |p: usize| tables[p].as_ref().map(|table| (words[p], table));
        let (mut xs, mut ys, together, spare) = match out_of_core {
            false => {
                let device = || -> Result<Store64<'static>, Declined> {
                    let buffers = (0..rows.split.rows).map(|_| gpu.ensure(&mut None, 8 * rows.split.len as u64, USAGE)).collect::<Result<_, _>>()?;
                    Ok(Store64::Device(buffers))
                };
                let ys = if b.is_some() { vec![device()?] } else { Vec::new() };
                ([device()?, device()?, device()?], ys, false, Some(&mut *scratch))
            }
            true => {
                let scratch = &mut *scratch;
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
                ([Store64::Host(x1), Store64::Host(x2), Store64::Host(x3)], ys, together, None)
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
            let limbs = limbs.as_ref();
            match p {
                0 => rows.rows::<Q1>(gpu, state, x, y, limbs),
                1 => rows.rows::<Q2>(gpu, state, x, y, limbs),
                _ => rows.rows::<Q3>(gpu, state, x, y, limbs),
            }?;
        }
        let landing = match (&mut out, carry_g, spare) {
            (Out::Split([lo, mid, hi]), ..) => Landing::Apart([&mut **lo, &mut **mid, &mut **hi]),
            (Out::Carried(limbs, top), Some(group), _) => {
                #[cfg(test)]
                reach64(if out_of_core { reached64::CARRY_OUT } else { reached64::CARRY_ROWS });
                carried = true;
                let group = group as usize;
                Landing::Carried { out: &mut limbs[..len], top, group, tails: vec![[0; 2]; len.div_ceil(group)] }
            }
            (Out::Carried(limbs, _), None, Some(spare)) => {
                #[cfg(test)]
                reach64(reached64::CARRY_FALLBACK);
                let (mid, rest) = spare.split_at_mut(len);
                Landing::Apart([&mut limbs[..len], mid, &mut rest[..len]])
            }
            (Out::Carried(limbs, _), None, None) => {
                #[cfg(test)]
                reach64(reached64::CARRY_FALLBACK);
                Landing::Over(&mut limbs[..len])
            }
        };
        rows.finish(gpu, state, &mut xs, [column(0), column(1), column(2)], landing)
    })?;
    if !carried {
        if let Out::Carried(limbs, top) = out {
            let (mut carry, mid, hi) = (Carry::default(), &scratch[..len], &scratch[hi_at..hi_at + len]);
            for (limb, (&mid, &hi)) in limbs.iter_mut().zip(mid.iter().zip(hi)) {
                *limb = carry.step([*limb, mid, hi]);
            }
            *top = carry.top();
        }
    }
    Ok(())
}

struct PendingTable32 {
    idx: usize,
    core: Option<(wgpu::Buffer, usize)>,
    stages: Vec<((usize, usize), wgpu::Buffer)>,
}

fn have_tables32(have: &Tables, n: usize) -> Option<Have> {
    let (outer, core) = stages(n);
    if core >= 2 && have.core.as_ref().is_none_or(|&(_, len)| len < core) {
        return None;
    }
    let mut stage_bufs = Vec::new();
    for &(radix, len) in &outer {
        if radix != 0 {
            let (_, buf) = have.stages.iter().find(|(at, _)| *at == (radix, len))?;
            stage_bufs.push((radix, len, buf.clone()));
        }
    }
    let core = if core >= 2 { have.core.clone() } else { None };
    Some(Have { core, outer: stage_bufs })
}

fn plan_table32<P: NTTPrime32>(job: &mut Job, have: &Tables, n: usize) -> Result<PendingTable32, Declined> {
    let (outer, core) = stages(n);
    let new_core = if core >= 2 && have.core.as_ref().is_none_or(|&(_, len)| len < core) {
        let k = core.trailing_zeros() as usize;
        let mut aux = Vec::with_capacity(2 * (k + 1));
        for m in 0..=k {
            let r = ntt_root32::<P>(1usize << m);
            aux.push(r);
            aux.push(shoup_pre(r, P::P));
        }
        Some((job.roots32::<P>(core, 0, &aux)?, core))
    } else {
        None
    };
    let mut new_stages = Vec::new();
    for (radix, len) in outer {
        if radix != 0 && have.stages.iter().all(|(at, _)| *at != (radix, len)) && new_stages.iter().all(|(at, _)| *at != (radix, len)) {
            let m = len / radix;
            let count = legs(radix, len);
            let max_exp = (radix - 1) * m.saturating_sub(1);
            let bits = if max_exp == 0 { 1 } else { (usize::BITS - max_exp.leading_zeros()) as usize };
            let mut aux = Vec::with_capacity(2 * bits);
            let mut sq = ntt_root32::<P>(len);
            for _ in 0..bits {
                aux.push(sq);
                aux.push(shoup_pre(sq, P::P));
                sq = mod_mul32(sq, sq, P::P);
            }
            new_stages.push(((radix, len), job.roots32::<P>(count, m, &aux)?));
        }
    }
    Ok(PendingTable32 { idx: P::IDX, core: new_core, stages: new_stages })
}

struct PlanTable<'a, 'g> {
    job: &'a mut Job<'g>,
    have: &'a Tables,
    n: usize,
}

impl NTTPrimeFn for PlanTable<'_, '_> {
    type Out = Result<PendingTable32, Declined>;
    fn call<P: NTTPrime32>(self) -> Self::Out {
        plan_table32::<P>(self.job, self.have, self.n)
    }
}

fn commit_table32(gpu: &Gpu, state: &mut State, built: PendingTable32) {
    if built.core.is_none() && built.stages.is_empty() {
        return;
    }
    let slot = &mut state.tables[built.idx];
    let prev_stages = slot.stages.len();
    let prev_core = if let Some(core) = built.core {
        let old = slot.core.replace(core);
        if let Some((old_buf, _)) = &old {
            gpu.evict_bind_groups(old_buf);
        }
        old
    } else {
        slot.core.clone()
    };
    state.pending_tables.push(Table32Undo { idx: built.idx, prev_core, prev_stages });
    slot.stages.extend(built.stages);
}

fn ensure_tables32(gpu: &Gpu, state: &mut State, t: &Tuning, sizes: &NttSizes) -> Result<Vec<(Prime, Have)>, Declined> {
    let all_cached = sizes.primes().iter().zip(sizes.sizes()).all(|(&idx, &n)| have_tables32(&state.tables[idx], n).is_some());
    if !all_cached {
        let mut job = Job::new(gpu, t);
        let mut pending = Vec::new();
        for (&idx, &n) in sizes.primes().iter().zip(sizes.sizes()) {
            if have_tables32(&state.tables[idx], n).is_none() {
                pending.push(with_ntt_prime(idx, PlanTable { job: &mut job, have: &state.tables[idx], n })?);
            }
        }
        if !job.steps.is_empty() {
            job.send(state)?;
        }
        for built in pending {
            commit_table32(gpu, state, built);
        }
    }
    Ok(sizes
        .primes()
        .iter()
        .zip(sizes.sizes())
        .map(|(&idx, &n)| (with_ntt_prime(idx, PrimeOf), have_tables32(&state.tables[idx], n).expect("tables were just built")))
        .collect())
}

#[cfg(test)]
fn ensure_table32<P: NTTPrime32>(gpu: &Gpu, state: &mut State, t: &Tuning, n: usize) -> Result<(Prime, Have), Declined> {
    if let Some(have) = have_tables32(&state.tables[P::IDX], n) {
        return Ok((Prime::of::<P>(), have));
    }
    let mut job = Job::new(gpu, t);
    let built = plan_table32::<P>(&mut job, &state.tables[P::IDX], n)?;
    if !job.steps.is_empty() {
        job.send(state)?;
    }
    commit_table32(gpu, state, built);
    Ok((Prime::of::<P>(), have_tables32(&state.tables[P::IDX], n).expect("table was just built")))
}

// Spectra on the device: buffers the caller holds, and each call one submission the host does not wait
// for, but the way back. The steps are the CPU's under `Lazy`.

/// One spectrum's points on the device, a buffer a prime: four bytes a point on the pool's tier,
/// eight on the 60-bit.
pub(crate) struct DeviceSpectrum {
    buffers: Vec<wgpu::Buffer>,
}

impl Drop for DeviceSpectrum {
    fn drop(&mut self) {
        if self.buffers.is_empty() {
            return;
        }
        if let Some(gpu) = GPU.get().and_then(|g| g.as_ref()) {
            let mut cache = gpu.bind_groups.lock().unwrap_or_else(|e| e.into_inner());
            cache.retain(|(_, binds), _| !binds.bounds.iter().any(|b| self.buffers.contains(&b.buffer)));
        }
    }
}

impl std::fmt::Debug for DeviceSpectrum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceSpectrum {{ bytes: {:?} }}", self.buffers.iter().map(|buffer| buffer.size()).collect::<Vec<_>>())
    }
}

// A forward's limbs in the next of two buffers, once the submission that last read it is done.
fn spectrum_limbs(gpu: &Gpu, state: &mut State, x: &[u64], room: u64) -> Result<(usize, wgpu::Buffer), Declined> {
    let turn = state.spectrum_turn;
    state.spectrum_turn ^= 1;
    let till = match state.spectrum_used[turn].take() {
        Some(index) => wgpu::PollType::Wait { submission_index: Some(index), timeout: None },
        None => wgpu::PollType::Poll,
    };
    Ok((turn, gpu.upload_till(&mut state.spectrum_limbs[turn], x, room, till)?))
}

pub(crate) fn device_spectrum(points: &[usize], word: u64) -> Result<DeviceSpectrum, Declined> {
    let mut made = None;
    stream(|gpu, _| {
        let buffers = points.iter().map(|&n| gpu.ensure(&mut None, word * n as u64, USAGE)).collect::<Result<_, _>>()?;
        made = Some(DeviceSpectrum { buffers });
        Ok(())
    })?;
    Ok(made.expect("the stream ran"))
}

struct PrimeOf;

impl NTTPrimeFn for PrimeOf {
    type Out = Prime;
    fn call<P: NTTPrime32>(self) -> Prime {
        Prime::of::<P>()
    }
}

/// x's limbs into each prime's points of `s` and their forward transforms, on the pool's primes at
/// the sizes `sizes` gives.
pub(crate) fn spectrum_forward32(sizes: &NttSizes, x: &[u64], s: &DeviceSpectrum, t: &Tuning) -> Result<(), Declined> {
    let most = sizes.sizes().iter().copied().max().unwrap_or(1) as u64;
    stream(|gpu, state| {
        let tables = ensure_tables32(gpu, state, t, sizes)?;
        let (turn, limbs) = spectrum_limbs(gpu, state, x, 8 * most)?;
        let mut job = Job::new(gpu, t);
        for (buffer, ((prime, have), &n)) in s.buffers.iter().zip(tables.into_iter().zip(sizes.sizes())) {
            let limbs = (Bound::whole(limbs.clone(), 8 * x.len() as u64), x.len());
            job.forward(&[(Bound::whole(buffer.clone(), 4 * n as u64), limbs)], n, &prime, &have, false)?;
        }
        state.spectrum_used[turn] = Some(job.send(state)?);
        Ok(())
    })
}

/// The same on the three 60-bit primes, each at n points.
pub(crate) fn spectrum_forward64(n: usize, x: &[u64], s: &DeviceSpectrum, t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let tables = [tables64::<Q1>(gpu, state, n, t)?, tables64::<Q2>(gpu, state, n, t)?, tables64::<Q3>(gpu, state, n, t)?];
        let (turn, limbs) = spectrum_limbs(gpu, state, x, 8 * n as u64)?;
        let words = primes_words64();
        let mut job = Job::new(gpu, t);
        for ((buffer, words), table) in s.buffers.iter().zip(&words).zip(&tables) {
            job.forward64(buffer, (&limbs, x.len()), n, words, table)?;
        }
        state.spectrum_used[turn] = Some(job.send(state)?);
        Ok(())
    })
}

/// A term on one prime: its flags, its scale (`None` for one), and where shifted the run's table, the
/// runs' constants and the run's log, with `Lazy`'s second words.
pub(crate) struct DeviceTerm<T> {
    pub(crate) fresh: bool,
    pub(crate) minus: bool,
    pub(crate) scale: Option<[T; 2]>,
    pub(crate) twist: Option<(Vec<T>, Vec<T>, u32)>,
}

impl<T> DeviceTerm<T> {
    fn flags(&self) -> u32 {
        let kind = match (&self.twist, &self.scale) {
            (Some(_), _) => TWISTED,
            (None, None) => PLAIN,
            (None, Some(_)) => 0,
        };
        kind | if self.fresh { FRESH } else { 0 } | if self.minus { MINUS } else { 0 }
    }
}

// Every prime's twist tables and run constants of a term in one write each; returns the buffers and
// each prime's starts.
#[allow(clippy::type_complexity)]
fn twists_up<T: Word>(gpu: &Gpu, state: &mut State, terms: &[DeviceTerm<T>]) -> Result<(Option<[Bound; 2]>, Vec<(usize, usize)>), Declined> {
    let (mut table, mut runs, mut at) = (Vec::new(), Vec::new(), Vec::new());
    for term in terms {
        at.push((table.len(), runs.len()));
        if let Some((w, r, _)) = &term.twist {
            table.extend_from_slice(w);
            runs.extend_from_slice(r);
        }
    }
    if table.is_empty() {
        return Ok((None, at));
    }
    check_terms_indices(table.len(), runs.len(), 0)?;
    let [w, r] = &mut state.twist;
    let up = [Bound::whole(gpu.write(w, &table)?, size_of_val(&table[..]) as u64), Bound::whole(gpu.write(r, &runs)?, size_of_val(&runs[..]) as u64)];
    Ok((Some(up), at))
}

/// acc ±= x y, each prime's term as `terms` gives it, on the pool's primes at their sizes.
pub(crate) fn spectrum_term32(sizes: &NttSizes, acc: &DeviceSpectrum, x: &DeviceSpectrum, y: &DeviceSpectrum, terms: &[DeviceTerm<u32>], t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let (twist, at) = twists_up(gpu, state, terms)?;
        let mut job = Job::new(gpu, t);
        for (slot, ((&idx, &n), term)) in sizes.primes().iter().zip(sizes.sizes()).zip(terms).enumerate() {
            let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[slot].clone(), 4 * n as u64);
            let mut bounds = vec![points(acc), points(x), points(y)];
            let mut log = 0;
            if let (Some((_, _, l)), Some([table, runs])) = (&term.twist, &twist) {
                bounds.extend([table.clone(), runs.clone()]);
                log = *l;
            }
            let mut params = with_ntt_prime(idx, PrimeOf).params_checked(0, log as usize, at[slot].0)?;
            params[LIMBS] = u32::try_from(at[slot].1).map_err(|_| too_large("spectrum twist run offset exceeds u32"))?;
            if let Some([k, kp]) = term.scale {
                (params[LIMBS + 1], params[LIMBS + 2]) = (k, kp);
            }
            job.pass(Key { flags: term.flags(), ..job.key(Kernel::Term) }, bounds, params, (n, 1))?;
        }
        job.send(state).map(|_| ())
    })
}

/// The same on the three 60-bit primes at n points.
pub(crate) fn spectrum_term64(n: usize, acc: &DeviceSpectrum, x: &DeviceSpectrum, y: &DeviceSpectrum, terms: &[DeviceTerm<u64>; 3], wide: bool, t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let (twist, at) = twists_up(gpu, state, terms)?;
        let mut job = Job::new(gpu, t);
        let words = primes_words64();
        for (p, (term, mut words)) in terms.iter().zip(words).enumerate() {
            let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[p].clone(), 8 * n as u64);
            let mut bounds = vec![points(acc), points(x), points(y)];
            if let (Some((_, _, log)), Some([table, runs])) = (&term.twist, &twist) {
                bounds.extend([table.clone(), runs.clone()]);
                words[3] = *log;
            }
            words[4] = u32::try_from(at[p].0 / 2).map_err(|_| too_large("60-bit spectrum twist table offset exceeds u32"))?;
            words[5] = u32::try_from(at[p].1 / 2).map_err(|_| too_large("60-bit spectrum twist run offset exceeds u32"))?;
            if let Some(k) = term.scale {
                put_root64(&mut words, 6, k);
            }
            let flags = term.flags() | if wide && !term.fresh { WIDE } else { 0 };
            job.pass64(Key64 { flags, ..job.key64(Kernel64::Term) }, bounds, words, (n, 1))?;
        }
        job.send(state).map(|_| ())
    })
}

pub(crate) enum TermsChunk<Op> {
    Fused {
        ops: Vec<Op>,
        terms: Vec<(usize, u8, u8)>,
        fresh: bool,
        wide: bool,
    },
    Single {
        ti: usize,
        fresh: bool,
        wide: bool,
    },
}

pub(crate) fn plan_term_chunks<Op: Copy + PartialEq>(items: &[(Op, Op, bool)], fresh: bool, wide: bool, max_storage: usize) -> Vec<TermsChunk<Op>> {
    let limit = max_storage.min(READ_ACCESS.len());
    let mut chunks = Vec::new();
    let mut ops: Vec<Op> = Vec::new();
    let mut terms: Vec<(usize, u8, u8)> = Vec::new();
    let mut twisted = false;
    let mut chunk_fresh = fresh;
    let mut chunk_wide = wide && !fresh;
    for (ti, &(x, y, item_twisted)) in items.iter().enumerate() {
        let single_ops = if x == y { 1 } else { 2 };
        let single_needed = 1 + single_ops + 1 + if item_twisted { 2 } else { 0 };
        if single_needed > limit {
            if !terms.is_empty() {
                chunks.push(TermsChunk::Fused {
                    ops: std::mem::take(&mut ops),
                    terms: std::mem::take(&mut terms),
                    fresh: chunk_fresh,
                    wide: chunk_wide,
                });
                twisted = false;
                chunk_fresh = false;
                chunk_wide = false;
            }
            chunks.push(TermsChunk::Single { ti, fresh: chunk_fresh, wide: chunk_wide });
            chunk_fresh = false;
            chunk_wide = false;
            continue;
        }
        let find = |ops: &[Op], s: Op| ops.iter().position(|&o| o == s);
        let xi_cur = find(&ops, x);
        let yi_cur = find(&ops, y);
        let added = xi_cur.is_none() as usize + (yi_cur.is_none() && x != y) as usize;
        let new_ops = ops.len() + added;
        let new_twisted = twisted || item_twisted;
        let needed = 1 + new_ops + 1 + if new_twisted { 2 } else { 0 };
        if !terms.is_empty() && (terms.len() == MAX_FUSED_TERMS || new_ops > MAX_FUSED_OPS || needed > limit) {
            chunks.push(TermsChunk::Fused {
                ops: std::mem::take(&mut ops),
                terms: std::mem::take(&mut terms),
                fresh: chunk_fresh,
                wide: chunk_wide,
            });
            twisted = false;
            chunk_fresh = false;
            chunk_wide = false;
        }
        let mut idx = |s: Op| -> u8 {
            if let Some(i) = find(&ops, s) {
                i as u8
            } else {
                ops.push(s);
                (ops.len() - 1) as u8
            }
        };
        let xi = idx(x);
        let yi = idx(y);
        terms.push((ti, xi, yi));
        twisted |= item_twisted;
    }
    if !terms.is_empty() {
        chunks.push(TermsChunk::Fused { ops, terms, fresh: chunk_fresh, wide: chunk_wide });
    }
    chunks
}

fn chunk_terms<'a, T>(
    items: &[(&'a DeviceSpectrum, &'a DeviceSpectrum, &[DeviceTerm<T>])],
    fresh: bool,
    wide: bool,
    max_storage: usize,
) -> Vec<TermsChunk<*const DeviceSpectrum>> {
    let summary: Vec<(*const DeviceSpectrum, *const DeviceSpectrum, bool)> = items
        .iter()
        .map(|&(x, y, per)| (x as *const DeviceSpectrum, y as *const DeviceSpectrum, per.iter().any(|t| t.twist.is_some())))
        .collect();
    plan_term_chunks(&summary, fresh, wide, max_storage)
}

/// acc ±= sum_j x_j y_j in fused passes over `acc`, deduplicating shared operands within the
/// device's storage-buffer limit (and falling back to single-term dispatches when a term needs fewer
/// bindings than the fused pass).
pub(crate) fn spectrum_terms32(
    sizes: &NttSizes,
    acc: &DeviceSpectrum,
    items: &[(&DeviceSpectrum, &DeviceSpectrum, Vec<DeviceTerm<u32>>)],
    fresh: bool,
    t: &Tuning,
) -> Result<(), Declined> {
    stream(|gpu, state| {
        let refs: Vec<(&DeviceSpectrum, &DeviceSpectrum, &[DeviceTerm<u32>])> = items.iter().map(|(x, y, v)| (*x, *y, v.as_slice())).collect();
        let chunks = chunk_terms(&refs, fresh, false, terms_storage(gpu));
        let (mut meta, mut table, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let mut meta_offs = Vec::new();
        let mut single_offs = Vec::new();
        for chunk in &chunks {
            match chunk {
                TermsChunk::Fused { terms, .. } => {
                    for slot in 0..sizes.cnt {
                        meta_offs.push(meta.len());
                        for &(ti, ..) in terms {
                            let term = &items[ti].2[slot];
                            if let Some((w, r, log)) = &term.twist {
                                let t_off = u32::try_from(table.len()).map_err(|_| too_large("spectrum twist table exceeds u32"))?;
                                let r_off = u32::try_from(runs.len()).map_err(|_| too_large("spectrum twist runs exceed u32"))?;
                                meta.extend_from_slice(&[*log, t_off, r_off, 0]);
                                table.extend_from_slice(w);
                                runs.extend_from_slice(r);
                            } else if let Some([k, kp]) = term.scale {
                                meta.extend_from_slice(&[k, kp, 0, 0]);
                            } else {
                                meta.extend_from_slice(&[0, 0, 0, 0]);
                            }
                        }
                    }
                }
                TermsChunk::Single { ti, .. } => {
                    for slot in 0..sizes.cnt {
                        single_offs.push((table.len(), runs.len()));
                        if let Some((w, r, _)) = &items[*ti].2[slot].twist {
                            table.extend_from_slice(w);
                            runs.extend_from_slice(r);
                        }
                    }
                }
            }
        }
        check_terms_indices(table.len(), runs.len(), meta.len())?;
        let meta_buf = if meta.is_empty() {
            None
        } else {
            Some(Bound::whole(gpu.write(&mut state.terms_meta, &meta)?, size_of_val(&meta[..]) as u64))
        };
        let twist = if table.is_empty() {
            None
        } else {
            let [w, r] = &mut state.twist;
            Some([Bound::whole(gpu.write(w, &table)?, size_of_val(&table[..]) as u64), Bound::whole(gpu.write(r, &runs)?, size_of_val(&runs[..]) as u64)])
        };
        let mut job = Job::new(gpu, t);
        let (mut off_i, mut single_i) = (0, 0);
        for chunk in &chunks {
            match chunk {
                TermsChunk::Fused { ops, terms, fresh, .. } => {
                    let meta_buf = meta_buf.as_ref().expect("fused chunk writes term metadata");
                    for (slot, (&idx, &n)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
                        let meta_at = meta_offs[off_i];
                        off_i += 1;
                        let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[slot].clone(), 4 * n as u64);
                        let mut term_ops = [TermOp::default(); MAX_FUSED_TERMS];
                        let mut slot_twisted = false;
                        for (j, &(ti, xi, yi)) in terms.iter().enumerate() {
                            let tf = items[ti].2[slot].flags();
                            slot_twisted |= tf & TWISTED != 0;
                            term_ops[j] = TermOp { x: xi, y: yi, flags: (tf & !FRESH) as u8 };
                        }
                        let mut bounds = Vec::with_capacity(2 + ops.len() + if slot_twisted { 2 } else { 0 });
                        bounds.push(points(acc));
                        // SAFETY: every pointer in `ops` borrows from `items` for the duration of this call.
                        bounds.extend(ops.iter().map(|&s| points(unsafe { &*s })));
                        bounds.push(meta_buf.clone());
                        if slot_twisted {
                            let [tb, rb] = twist.as_ref().unwrap();
                            bounds.extend([tb.clone(), rb.clone()]);
                        }
                        let flags = if *fresh { FRESH } else { 0 } | if slot_twisted { TWISTED } else { 0 };
                        let key = Key { flags, ops: ops.len() as u8, terms_len: terms.len() as u8, terms: term_ops, ..job.key(Kernel::Terms) };
                        let params = with_ntt_prime(idx, PrimeOf).params_checked(0, 0, meta_at)?;
                        job.pass(key, bounds, params, (n, 1))?;
                    }
                }
                TermsChunk::Single { ti, fresh, .. } => {
                    let (x, y, per) = &items[*ti];
                    for (slot, (&idx, &n)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
                        let (table_off, runs_off) = single_offs[single_i];
                        single_i += 1;
                        let term = &per[slot];
                        let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[slot].clone(), 4 * n as u64);
                        let mut bounds = vec![points(acc), points(x), points(y)];
                        let mut log = 0;
                        if let (Some((_, _, l)), Some([tb, rb])) = (&term.twist, &twist) {
                            bounds.extend([tb.clone(), rb.clone()]);
                            log = *l;
                        }
                        let mut params = with_ntt_prime(idx, PrimeOf).params_checked(0, log as usize, table_off)?;
                        params[LIMBS] = u32::try_from(runs_off).map_err(|_| too_large("spectrum twist run offset exceeds u32"))?;
                        if let Some([k, kp]) = term.scale {
                            (params[LIMBS + 1], params[LIMBS + 2]) = (k, kp);
                        }
                        let flags = (term.flags() & !FRESH) | if *fresh { FRESH } else { 0 };
                        job.pass(Key { flags, ..job.key(Kernel::Term) }, bounds, params, (n, 1))?;
                    }
                }
            }
        }
        job.send(state).map(|_| ())
    })
}

/// The same on the three 60-bit primes at n points.
pub(crate) fn spectrum_terms64(
    n: usize,
    acc: &DeviceSpectrum,
    items: &[(&DeviceSpectrum, &DeviceSpectrum, [DeviceTerm<u64>; 3])],
    fresh: bool,
    wide: bool,
    t: &Tuning,
) -> Result<(), Declined> {
    stream(|gpu, state| {
        let refs: Vec<(&DeviceSpectrum, &DeviceSpectrum, &[DeviceTerm<u64>])> = items.iter().map(|(x, y, v)| (*x, *y, v.as_slice())).collect();
        let chunks = chunk_terms(&refs, fresh, wide, terms_storage(gpu));
        let (mut meta, mut table, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let mut meta_offs = Vec::new();
        let mut single_offs = Vec::new();
        for chunk in &chunks {
            match chunk {
                TermsChunk::Fused { terms, .. } => {
                    for p in 0..3 {
                        meta_offs.push(meta.len());
                        for &(ti, ..) in terms {
                            let term = &items[ti].2[p];
                            if let Some((w, r, log)) = &term.twist {
                                let t_off = u32::try_from(table.len() / 2).map_err(|_| too_large("60-bit spectrum twist table exceeds u32"))?;
                                let r_off = u32::try_from(runs.len() / 2).map_err(|_| too_large("60-bit spectrum twist runs exceed u32"))?;
                                meta.extend_from_slice(&[*log, t_off, r_off, 0]);
                                table.extend_from_slice(w);
                                runs.extend_from_slice(r);
                            } else if let Some([w, q]) = term.scale {
                                meta.extend_from_slice(&[w as u32, (w >> 32) as u32, q as u32, (q >> 32) as u32]);
                            } else {
                                meta.extend_from_slice(&[0, 0, 0, 0]);
                            }
                        }
                    }
                }
                TermsChunk::Single { ti, .. } => {
                    for p in 0..3 {
                        single_offs.push((table.len(), runs.len()));
                        if let Some((w, r, _)) = &items[*ti].2[p].twist {
                            table.extend_from_slice(w);
                            runs.extend_from_slice(r);
                        }
                    }
                }
            }
        }
        check_terms_indices(table.len(), runs.len(), meta.len())?;
        let meta_buf = if meta.is_empty() {
            None
        } else {
            Some(Bound::whole(gpu.write(&mut state.terms_meta, &meta)?, size_of_val(&meta[..]) as u64))
        };
        let twist = if table.is_empty() {
            None
        } else {
            let [w, r] = &mut state.twist;
            Some([Bound::whole(gpu.write(w, &table)?, size_of_val(&table[..]) as u64), Bound::whole(gpu.write(r, &runs)?, size_of_val(&runs[..]) as u64)])
        };
        let mut job = Job::new(gpu, t);
        let base_words = primes_words64();
        let (mut off_i, mut single_i) = (0, 0);
        for chunk in &chunks {
            match chunk {
                TermsChunk::Fused { ops, terms, fresh, wide } => {
                    let meta_buf = meta_buf.as_ref().expect("fused chunk writes term metadata");
                    for (p, &base) in base_words.iter().enumerate() {
                        let meta_at = meta_offs[off_i];
                        off_i += 1;
                        let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[p].clone(), 8 * n as u64);
                        let mut term_ops = [TermOp::default(); MAX_FUSED_TERMS];
                        let mut slot_twisted = false;
                        for (j, &(ti, xi, yi)) in terms.iter().enumerate() {
                            let tf = items[ti].2[p].flags();
                            slot_twisted |= tf & TWISTED != 0;
                            term_ops[j] = TermOp { x: xi, y: yi, flags: (tf & !FRESH) as u8 };
                        }
                        let mut bounds = Vec::with_capacity(2 + ops.len() + if slot_twisted { 2 } else { 0 });
                        bounds.push(points(acc));
                        // SAFETY: every pointer in `ops` borrows from `items` for the duration of this call.
                        bounds.extend(ops.iter().map(|&s| points(unsafe { &*s })));
                        bounds.push(meta_buf.clone());
                        if slot_twisted {
                            let [tb, rb] = twist.as_ref().unwrap();
                            bounds.extend([tb.clone(), rb.clone()]);
                        }
                        let flags = if *fresh { FRESH } else { 0 } | if *wide && !*fresh { WIDE } else { 0 } | if slot_twisted { TWISTED } else { 0 };
                        let key = Key64 { flags, ops: ops.len() as u8, terms_len: terms.len() as u8, terms: term_ops, ..job.key64(Kernel64::Terms) };
                        let mut words = base;
                        words[3] = u32::try_from(meta_at).map_err(|_| too_large("60-bit spectrum metadata offset exceeds u32"))?;
                        job.pass64(key, bounds, words, (n, 1))?;
                    }
                }
                TermsChunk::Single { ti, fresh, wide } => {
                    let (x, y, per) = &items[*ti];
                    for (p, &base) in base_words.iter().enumerate() {
                        let (table_off, runs_off) = single_offs[single_i];
                        single_i += 1;
                        let term = &per[p];
                        let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[p].clone(), 8 * n as u64);
                        let mut bounds = vec![points(acc), points(x), points(y)];
                        let mut words = base;
                        if let (Some((_, _, log)), Some([tb, rb])) = (&term.twist, &twist) {
                            bounds.extend([tb.clone(), rb.clone()]);
                            words[3] = *log;
                        }
                        words[4] = u32::try_from(table_off / 2).map_err(|_| too_large("60-bit spectrum twist table offset exceeds u32"))?;
                        words[5] = u32::try_from(runs_off / 2).map_err(|_| too_large("60-bit spectrum twist run offset exceeds u32"))?;
                        if let Some(k) = term.scale {
                            put_root64(&mut words, 6, k);
                        }
                        let flags = (term.flags() & !FRESH) | if *fresh { FRESH } else { 0 } | if *wide && !*fresh { WIDE } else { 0 };
                        job.pass64(Key64 { flags, ..job.key64(Kernel64::Term) }, bounds, words, (n, 1))?;
                    }
                }
            }
        }
        job.send(state).map(|_| ())
    })
}

/// acc *= scales[slot] mod P on the pool's primes at their sizes.
pub(crate) fn spectrum_scale32(sizes: &NttSizes, acc: &DeviceSpectrum, scales: &[[u32; 2]], t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let mut job = Job::new(gpu, t);
        for (slot, ((&idx, &n), &[k, kp])) in sizes.primes().iter().zip(sizes.sizes()).zip(scales).enumerate() {
            if k == 1 {
                continue;
            }
            let mut params = with_ntt_prime(idx, PrimeOf).params_checked(0, n, 0)?;
            (params[LIMBS + 1], params[LIMBS + 2]) = (k, kp);
            job.pass(job.key(Kernel::Scale), vec![Bound::whole(acc.buffers[slot].clone(), 4 * n as u64)], params, (n, 1))?;
        }
        if job.steps.is_empty() {
            return Ok(());
        }
        job.send(state).map(|_| ())
    })
}

/// acc *= scales[p] mod Q on the three 60-bit primes at n points.
pub(crate) fn spectrum_scale64(n: usize, acc: &DeviceSpectrum, scales: &[[u64; 2]; 3], t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let mut job = Job::new(gpu, t);
        let words = primes_words64();
        for (p, (mut words, &scale)) in words.into_iter().zip(scales).enumerate() {
            if scale[0] == 1 {
                continue;
            }
            put_root64(&mut words, 6, scale);
            job.pass64(job.key64(Kernel64::Scale), vec![Bound::whole(acc.buffers[p].clone(), 8 * n as u64)], words, (n, 1))?;
        }
        if job.steps.is_empty() {
            return Ok(());
        }
        job.send(state).map(|_| ())
    })
}

/// acc = acc y, or acc squared with no y, on the pool's primes at their sizes.
pub(crate) fn spectrum_times32(sizes: &NttSizes, acc: &DeviceSpectrum, y: Option<&DeviceSpectrum>, t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let mut job = Job::new(gpu, t);
        for (slot, (&idx, &n)) in sizes.primes().iter().zip(sizes.sizes()).enumerate() {
            let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[slot].clone(), 4 * n as u64);
            job.pointwise(&points(acc), y.map(points).as_ref(), n, &with_ntt_prime(idx, PrimeOf))?;
        }
        job.send(state).map(|_| ())
    })
}

/// The same on the three 60-bit primes at n points.
pub(crate) fn spectrum_times64(n: usize, acc: &DeviceSpectrum, y: Option<&DeviceSpectrum>, t: &Tuning) -> Result<(), Declined> {
    stream(|gpu, state| {
        let mut job = Job::new(gpu, t);
        let words = primes_words64();
        for (p, words) in words.into_iter().enumerate() {
            let points = |s: &DeviceSpectrum| Bound::whole(s.buffers[p].clone(), 8 * n as u64);
            let kernel = if y.is_some() { Kernel64::Pointwise } else { Kernel64::Square };
            let bounds = std::iter::once(points(acc)).chain(y.map(points)).collect();
            job.pass64(job.key64(kernel), bounds, words, (n, 1))?;
        }
        job.send(state).map(|_| ())
    })
}

/// The coefficients of spectrum `s` from `from` on, as many as `lo` holds, into lo, mid and hi:
/// each prime's backward transform in place, then the CRT `crt` (its factors, its sign) on the
/// band (not empty), on the pool's primes at their sizes. The host waits for this one.
pub(crate) fn spectrum_invert32(sizes: &NttSizes, s: &DeviceSpectrum, crt: &ScaledCrt32, from: usize, out: [&mut [u64]; 3], t: &Tuning) -> Result<(), Declined> {
    let len = out[0].len();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let tables = ensure_tables32(gpu, state, t, sizes)?;
        let mut res = Vec::new();
        for (buffer, ((prime, have), &n)) in s.buffers.iter().zip(tables.into_iter().zip(sizes.sizes())) {
            job.network(&Bound::whole(buffer.clone(), 4 * n as u64), n, &prime, &have, true, false)?;
            res.push((buffer.clone(), n));
        }
        let limbs = limbs_out(gpu, state, len)?;
        let crt_group = job.group;
        job.crt(&res, &limbs, len, from, crt, false, crt_group)?;
        Ok(limbs)
    };
    let gpu = device()?;
    let threads = read_threads(gpu, t.pool_from);
    run(t, 24 * len as u64, work, |limbs| spread(limbs, out, threads))
}

/// The same on the three 60-bit primes at n points, first brought under p where a forward transform
/// left them (`wide`).
pub(crate) fn spectrum_invert64(n: usize, s: &DeviceSpectrum, wide: bool, crt: &ScaledCrt64, from: usize, out: [&mut [u64]; 3], t: &Tuning) -> Result<(), Declined> {
    let len = out[0].len();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let tables = [tables64::<Q1>(gpu, state, n, t)?, tables64::<Q2>(gpu, state, n, t)?, tables64::<Q3>(gpu, state, n, t)?];
        let words = primes_words64();
        for ((buffer, words), table) in s.buffers.iter().zip(&words).zip(&tables) {
            let points = Bound::whole(buffer.clone(), 8 * n as u64);
            if wide {
                job.pass64(job.key64(Kernel64::Reduce), vec![points.clone()], *words, (n, 1))?;
            }
            job.network64(&points, n, words, table, true, 4, None, false)?;
        }
        let limbs = limbs_out(gpu, state, len)?;
        let crt_group = job.group64;
        job.crt64(&s.buffers, &limbs, len, from, n, crt, false, crt_group)?;
        Ok(limbs)
    };
    let gpu = device()?;
    let threads = read_threads(gpu, t.pool_from64);
    run(t, 24 * len as u64, work, |limbs| spread(limbs, out, threads))
}

/// Every submission done: for the profiles, which time calls the host does not wait for (a
/// spectrum's).
#[cfg(test)]
pub(crate) fn wait() {
    if let Some(gpu) = gpu() {
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

/// A spectrum's words as the device holds them, a prime's buffer each (its bytes, padded), for the
/// tests to hold to the CPU's.
#[cfg(test)]
pub(crate) fn spectrum_bytes(s: &DeviceSpectrum, t: &Tuning) -> Result<Vec<Vec<u8>>, Declined> {
    s.buffers
        .iter()
        .map(|buffer| {
            let mut got = Vec::new();
            run(t, buffer.size(), |_, _, _| Ok(buffer.clone()), |bytes| got = bytes.to_vec())?;
            Ok(got)
        })
        .collect()
}

// The tests' ways into the device.

/// `transform32` of `buf` on the device, mod P.
#[cfg(test)]
pub(crate) fn transform<P: NTTPrime32, D: super::twiddles::NTTDir>(buf: &mut [u32], t: &Tuning) -> Result<(), Declined> {
    let n = buf.len();
    let input = buf.to_vec();
    let work = |gpu: &Gpu, state: &mut State, job: &mut Job| {
        let (prime, have) = ensure_table32::<P>(gpu, state, t, n)?;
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
        let (prime, have) = ensure_table32::<P>(gpu, state, t, n)?;
        let x = gpu.ensure(&mut state.points[0], 4 * n as u64, USAGE)?;
        let ops = Operands::up(gpu, state, a, b, 0, 4 * n as u64)?;
        job.convolution(&x, (&ops.a, a.len()), ops.b(), n, &prime, &have)?;
        Ok(x)
    };
    run(t, 4 * n as u64, work, |words| as_bytes_mut(res).copy_from_slice(words))
}

/// Build fresh 30-bit core and outer stage tables on the device (`roots_kernel32`) for `n` points
/// mod P, returning `(core_words, outer_stage_words)` with `[w..., wp...]` per table.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn table32<P: NTTPrime32>(n: usize, t: &Tuning) -> Result<(Option<Vec<u32>>, Vec<((usize, usize), Vec<u32>)>), Declined> {
    let mut core_out = None;
    let mut stages_out = Vec::new();
    stream(|gpu, state| {
        let empty = Tables::default();
        let mut job = Job::new(gpu, t);
        let built = plan_table32::<P>(&mut job, &empty, n)?;
        if !job.steps.is_empty() {
            job.submit_wait(state)?;
        }
        let mut read_buf = |buf: &wgpu::Buffer, words: usize| -> Result<Vec<u32>, Declined> {
            let bytes = 4 * words as u64;
            let mut got = vec![0u32; words];
            let staging = gpu.ensure(&mut state.staging, bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
            gpu.queue.submit([encoder.finish()]);
            let (sent, mapped) = std::sync::mpsc::channel();
            staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
                let _ = sent.send(r);
            });
            gpu.waited(&staging, wgpu::PollType::wait_indefinitely(), &mapped)?;
            read(&staging, bytes, |bytes| as_bytes_mut(&mut got).copy_from_slice(bytes))?;
            Ok(got)
        };
        if let Some((buf, core)) = built.core {
            core_out = Some(read_buf(&buf, 2 * core)?);
        }
        for (stage, buf) in built.stages {
            let count = legs(stage.0, stage.1);
            stages_out.push((stage, read_buf(&buf, 2 * count)?));
        }
        Ok(())
    })?;
    Ok((core_out, stages_out))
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
        let bounds = vec![Bound::whole(x.clone(), 8 * count as u64), Bound::whole(input, 16 * count as u64)];
        job.pass(job.key(Kernel::Probe), bounds, Prime::of::<P>().params_checked(0, 0, op as usize)?, (count, 1))?;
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
        let bounds = vec![Bound::whole(x.clone(), 64 * count as u64), Bound::whole(input, 128 * count as u64)];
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
        job.network64(&Bound::whole(x.clone(), 8 * n as u64), n, &prime_words64::<Q>(), &table, D::INV, takes, None, false)?;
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

#[cfg(test)]
pub(crate) fn rows64_chunk_empty_check(n: usize, most: usize, t: &Tuning) -> Result<(usize, usize, [u32; 4]), Declined> {
    let rows = Rows64::new(n, t, most);
    let mut chunk = vec![0xdead_beefu64; 4];
    let words = rows.chunk(&[], 0, rows.batch, &mut chunk)?;
    assert!(chunk.is_empty(), "empty operand chunk must be empty");
    assert_eq!(words.len(), 4);
    assert_eq!([words[0].0, words[1].0, words[2].0, words[3].0], [SENT64, FIRST64, LIMB0_64, LIMB0_64 + 1]);
    Ok((rows.split.rows, rows.batch, [words[0].1, words[1].1, words[2].1, words[3].1]))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_rows64_direct(n: usize, cap: usize, a: &[u64], b: Option<&[u64]>, out: &mut [u64], top: &mut u64, scratch: &mut [u64], out_of_core: bool, t: &Tuning) -> Result<(), Declined> {
    let rows = Rows64::new(n, t, cap);
    product_rows64(&rows, a, b, Out::Carried(out, top), scratch, out_of_core)
}

#[cfg(test)]
pub(crate) fn tables32_rollback_check(sizes: &NttSizes, t: &Tuning) -> Result<(usize, bool), Declined> {
    type Table32Snap = Vec<(Option<usize>, Vec<(usize, usize)>)>;
    let gpu = device()?;
    let snap = |state: &State| -> Table32Snap {
        state
            .tables
            .iter()
            .map(|tbl| (tbl.core.as_ref().map(|&(_, len)| len), tbl.stages.iter().map(|&(k, _)| k).collect()))
            .collect()
    };
    let before = snap(&gpu.state.lock().unwrap_or_else(|e| e.into_inner()));
    let mut mutated = 0usize;
    let err = stream(|gpu, state| {
        let _ = ensure_tables32(gpu, state, t, sizes)?;
        mutated = state.pending_tables.len();
        Err(declined("simulated scope failure after ensure_tables32"))
    });
    assert!(err.is_err(), "simulated scope failure must decline");
    let state = gpu.state.lock().unwrap_or_else(|e| e.into_inner());
    let restored = snap(&state) == before && state.pending_tables.is_empty();
    Ok((mutated, restored))
}
