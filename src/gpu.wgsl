// The pool's tier on a GPU: `field.rs`'s `Lazy` arithmetic and `transform.rs`'s butterflies, step for
// step, so a pass leaves the CPU's words where its policy is Shoup's. `gpu.rs` appends `mul32` and the
// loop-free kernels written per pipeline.

override GROUP: u32 = 256u;

struct Params {
    p: u32,
    p2: u32,
    // p's inverse mod 2^32 (`P_INV` is minus it).
    pinv: u32,
    // The table's w at [0, half), second words at [half, 2 half).
    half: u32,
    // 2^32 mod p and its second word.
    r: u32,
    rp: u32,
    g3: u32,
    g3p: u32,
    al: u32,
    alp: u32,
    be: u32,
    bep: u32,
    ga: u32,
    gap: u32,
    de: u32,
    dep: u32,
    count: u32,
    row: u32,
    // The kernel's own: points, then a quarter or a log, the probe's op, or a term's run log and table
    // start.
    n: u32,
    len: u32,
    // An operand's limbs (`load_slot`); a term's run constants' start.
    limbs: u32,
    // A pair's second operand's limbs; a term's scale and its second word.
    limbs2: u32,
    kp: u32,
    unused2: u32,
}

@group(0) @binding(0) var<uniform> pr: Params;
@group(0) @binding(1) var<storage, read_write> x: array<u32>;
// A table, an operand's limbs (two words a limb), a second spectrum, or the probe's cases.
@group(0) @binding(2) var<storage, read> src: array<u32>;

fn mulhi(a: u32, b: u32) -> u32 {
    return mul32(a, b).y;
}

// w v in [0, 2p) for any v: `mul_shoup`.
fn mul_shoup(v: u32, w: u32, wp: u32, p: u32) -> u32 {
    return w * v - mulhi(v, wp) * p;
}

fn fold(v: u32, p2: u32) -> u32 {
    return min(v, v - p2);
}

fn narrow(v: u32, p2: u32) -> u32 {
    let u = min(v, v - 2u * p2);
    return min(u, u - p2);
}

fn gs(a: u32, b: u32, w: u32, wp: u32, p: u32, p2: u32) -> vec2<u32> {
    return vec2<u32>(fold(a + b, p2), mul_shoup(a + p2 - b, w, wp, p));
}

fn ct(a: u32, b: u32, w: u32, wp: u32, p: u32, p2: u32) -> vec2<u32> {
    let s = fold(a, p2);
    let t = mul_shoup(b, w, wp, p);
    return vec2<u32>(s + t, s + p2 - t);
}

fn gs_unit(a: u32, b: u32, p2: u32) -> vec2<u32> {
    return vec2<u32>(fold(a + b, p2), fold(a + p2 - b, p2));
}

fn ct_unit(a: u32, b: u32, p2: u32) -> vec2<u32> {
    let s = fold(a, p2);
    let t = fold(b, p2);
    return vec2<u32>(s + t, s + p2 - t);
}

// a b / 2^32 in (0, 2p): `Lazy::pointwise`.
fn mont(a: u32, b: u32, p: u32, pinv: u32) -> u32 {
    let t = mul32(a, b);
    return t.y - mulhi(t.x * pinv, p) + p;
}

fn load_residue(lo: u32, hi: u32, p: u32, p2: u32, r: u32, rp: u32) -> u32 {
    return fold(narrow(lo, p2) + mul_shoup(hi, r, rp, p), p2);
}

fn dif3(x0: u32, x1: u32, x2: u32, t1: vec2<u32>, t2: vec2<u32>, g: vec2<u32>, p: u32, p2: u32) -> vec3<u32> {
    let sum = fold(x1 + x2, p2);
    let diff = mul_shoup(x1 + p2 - x2, g.x, g.y, p);
    let e1 = fold(x0 + p2 - x2, p2);
    let e2 = fold(x0 + p2 - x1, p2);
    return vec3<u32>(fold(x0 + sum, p2), mul_shoup(e1 + diff, t1.x, t1.y, p), mul_shoup(e2 + p2 - diff, t2.x, t2.y, p));
}

fn dit3(x0: u32, x1: u32, x2: u32, t1: vec2<u32>, t2: vec2<u32>, g: vec2<u32>, p: u32, p2: u32) -> vec3<u32> {
    let a = fold(x0, p2);
    let b = mul_shoup(x1, t1.x, t1.y, p);
    let c = mul_shoup(x2, t2.x, t2.y, p);
    let sum = fold(b + c, p2);
    let diff = mul_shoup(b + p2 - c, g.x, g.y, p);
    let e1 = fold(a + p2 - c, p2);
    let e2 = fold(a + p2 - b, p2);
    return vec3<u32>(a + sum, e1 + diff, e2 + p2 - diff);
}

fn radix5_core(v: array<u32, 5>, p: u32, p2: u32) -> array<u32, 5> {
    let a = v[0];
    let b = v[1];
    let c = v[2];
    let d = v[3];
    let e = v[4];
    let s1 = fold(b + e, p2);
    let s2 = fold(c + d, p2);
    let y0 = fold(a + fold(s1 + s2, p2), p2);

    let as1 = mul_shoup(b + e, pr.al, pr.alp, p);
    let bs2 = mul_shoup(c + d, pr.be, pr.bep, p);
    let gd1 = mul_shoup(b + p2 - e, pr.ga, pr.gap, p);
    let dd2 = mul_shoup(c + p2 - d, pr.de, pr.dep, p);
    let u1 = fold(a + fold(as1 + bs2, p2), p2);
    let v1 = fold(gd1 + dd2, p2);

    let bs1 = mul_shoup(b + e, pr.be, pr.bep, p);
    let as2 = mul_shoup(c + d, pr.al, pr.alp, p);
    let dd1 = mul_shoup(b + p2 - e, pr.de, pr.dep, p);
    let gd2 = mul_shoup(c + p2 - d, pr.ga, pr.gap, p);
    let u2 = fold(a + fold(bs1 + as2, p2), p2);
    let v2 = fold(dd1 + p2 - gd2, p2);
    return array<u32, 5>(y0, u1, v1, u2, v2);
}

fn dif5(v: array<u32, 5>, t: array<vec2<u32>, 4>, p: u32, p2: u32) -> array<u32, 5> {
    let y = radix5_core(v, p, p2);
    return array<u32, 5>(
        y[0],
        mul_shoup(y[1] + y[2], t[0].x, t[0].y, p),
        mul_shoup(y[3] + y[4], t[1].x, t[1].y, p),
        mul_shoup(y[3] + p2 - y[4], t[2].x, t[2].y, p),
        mul_shoup(y[1] + p2 - y[2], t[3].x, t[3].y, p),
    );
}

fn dit5(v: array<u32, 5>, t: array<vec2<u32>, 4>, p: u32, p2: u32) -> array<u32, 5> {
    let u = array<u32, 5>(
        fold(v[0], p2),
        mul_shoup(v[1], t[0].x, t[0].y, p),
        mul_shoup(v[2], t[1].x, t[1].y, p),
        mul_shoup(v[3], t[2].x, t[2].y, p),
        mul_shoup(v[4], t[3].x, t[3].y, p),
    );
    let y = radix5_core(u, p, p2);
    return array<u32, 5>(y[0], y[1] + y[2], y[3] + y[4], y[3] + p2 - y[4], y[1] + p2 - y[2]);
}

fn index(id: vec3<u32>) -> u32 {
    return id.x + id.y * pr.row;
}

@compute @workgroup_size(GROUP)
fn pointwise(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = index(id);
    if (i >= pr.count) {
        return;
    }
    x[i] = mont(x[i], src[i], pr.p, pr.pinv);
}

// A square: one buffer cannot be bound twice where one is written.
@compute @workgroup_size(GROUP)
fn square(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = index(id);
    if (i >= pr.count) {
        return;
    }
    let v = x[i];
    x[i] = mont(v, v, pr.p, pr.pinv);
}

// The arithmetic on each case, for the tests: (a, b, w, wp) in, two words out.
@compute @workgroup_size(GROUP)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = index(id);
    if (c >= pr.count) {
        return;
    }
    let a = src[4u * c];
    let b = src[4u * c + 1u];
    let w = src[4u * c + 2u];
    let wp = src[4u * c + 3u];
    let p = pr.p;
    let p2 = pr.p2;
    var y = vec2<u32>(0u, 0u);
    switch pr.len {
        case 0u: {
            y = mul32(a, b);
        }
        case 1u: {
            y.x = mul_shoup(a, w, wp, p);
        }
        case 2u: {
            y.x = fold(a, p2);
        }
        case 3u: {
            y.x = narrow(a, p2);
        }
        case 4u: {
            y = gs(a, b, w, wp, p, p2);
        }
        case 5u: {
            y = ct(a, b, w, wp, p, p2);
        }
        case 6u: {
            y.x = mont(a, b, p, pr.pinv);
        }
        case 7u: {
            y.x = load_residue(a, b, p, p2, pr.r, pr.rp);
        }
        case 8u: {
            y = gs_unit(a, b, p2);
        }
        default: {
            y = ct_unit(a, b, p2);
        }
    }
    x[2u * c] = y.x;
    x[2u * c + 1u] = y.y;
}

struct Crt {
    count: u32,
    row: u32,
    // A band's first coefficient among the residues.
    at: u32,
    unused1: u32,
    // `ScaledCrt32::device_words`.
    c: array<vec4<u32>, 23>,
}

@group(0) @binding(8) var<uniform> crt: Crt;
@group(0) @binding(9) var<storage, read> r0: array<u32>;
@group(0) @binding(10) var<storage, read> r1: array<u32>;
@group(0) @binding(11) var<storage, read> r2: array<u32>;
@group(0) @binding(12) var<storage, read> r3: array<u32>;
@group(0) @binding(13) var<storage, read> r4: array<u32>;
@group(0) @binding(14) var<storage, read> r5: array<u32>;
@group(0) @binding(15) var<storage, read_write> limbs: array<u32>;

fn crt_word(i: u32) -> u32 {
    return crt.c[i >> 2u][i & 3u];
}

fn add_word(a: vec2<u32>, b: u32) -> vec2<u32> {
    let s = a.x + b;
    return vec2<u32>(s, a.y + u32(s < b));
}

fn add_pair(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let s = a.x + b.x;
    return vec2<u32>(s, a.y + b.y + u32(s < b.x));
}

// 64-bit sum as (lo, hi, carry).
fn add64_c(a: vec2<u32>, b: vec2<u32>) -> vec3<u32> {
    let lo = a.x + b.x;
    let c0 = u32(lo < a.x);
    let s1 = a.y + b.y;
    let hi = s1 + c0;
    return vec3<u32>(lo, hi, u32(s1 < a.y) | u32(hi < s1));
}
