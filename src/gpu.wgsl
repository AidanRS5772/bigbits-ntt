// The pool's tier on a GPU (`docs/ntt-gpu.md` section 3): `field.rs`'s arithmetic under `Lazy`
// and `transform.rs`'s butterflies, step for step, so that a pass leaves the words the CPU's kernels
// leave where their policy is Shoup's. WGSL has no high half of a product, and 64-bit integers
// only where a device has them: a product's high half is made of 16-bit halves or of a 64-bit
// product (`mul32`).
//
// Every kernel is one dispatch over a grid the host lays out: a thread's index is `id.x + id.y
// row`, and a thread past the kernel's count does nothing. The helpers take what they need as
// arguments, so the CRT, which binds other things, can call them too.
//
// What is not here `gpu.rs` adds to each pipeline's module (`Gpu::source`): `mul32`, which is
// `mul32_halves` or a 64-bit product where the device has 64-bit integers (`Tuning::device_int64`),
// and the kernels written for a pipeline: the load, the outer stages' trips, the core's passes, the
// fused pointwise product and the CRT. Those are written out with no loop (`load_kernel`,
// `trip_kernel`, `core_kernel`, `tile_kernel`, `tile_mul_kernel`, `crt_kernel`): naga gives every
// loop a counter, and with it Metal keeps the loops, and the points a pass indexes by them in
// memory rather than registers.

// Threads a workgroup (`Tuning::device_group`), set when a pipeline is made.
override GROUP: u32 = 256u;

// What a dispatch is told: its prime's constants, then its own numbers.
struct Params {
    p: u32,
    p2: u32,
    // p's inverse mod 2^32 (`P_INV` is minus it), for the pointwise product.
    pinv: u32,
    // The bound table's half: its w at [0, half), their second words at [half, 2 half).
    half: u32,
    // 2^32 mod p and its second word: the weight of a limb's high half.
    r: u32,
    rp: u32,
    // The radix-3 butterfly's constant and the radix-5 one's four, each with its second word.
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
    // The threads with work, and the threads a row of the grid.
    count: u32,
    row: u32,
    // The kernel's own. A load: the transform's points. A trip: the points and their quarter q =
    // n / odd. A core pass: the points and the log of its quarter. The probe: what to run.
    n: u32,
    len: u32,
    // The operand's limbs, for a first pass that loads them (`load_slot`, which `gpu.rs` writes).
    limbs: u32,
    // A pair's second operand's limbs (`load_slot2`).
    limbs2: u32,
    unused1: u32,
    unused2: u32,
}

@group(0) @binding(0) var<uniform> pr: Params;
// The points a kernel works on, in place.
@group(0) @binding(1) var<storage, read_write> x: array<u32>;
// What it reads beside them: a table, an operand's limbs (two words a limb, low first), the
// second operand's spectrum, or the probe's cases.
@group(0) @binding(2) var<storage, read> src: array<u32>;

// a b as its (low, high) words, from four 16-bit products: `mul32` where the device has no 64-bit
// integers, or where the tuning does not ask for them.
fn mul32_halves(a: u32, b: u32) -> vec2<u32> {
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

fn mulhi(a: u32, b: u32) -> u32 {
    return mul32(a, b).y;
}

// w v mod p in [0, 2p), for any v and wp = floor(w 2^32 / p): `mul_shoup`.
fn mul_shoup(v: u32, w: u32, wp: u32, p: u32) -> u32 {
    return w * v - mulhi(v, wp) * p;
}

// Under 4p to under 2p: `Reduce::fold`.
fn fold(v: u32, p2: u32) -> u32 {
    return min(v, v - p2);
}

// Any word to under 2p, by 4p and then by 2p: `Reduce::narrow`.
fn narrow(v: u32, p2: u32) -> u32 {
    let u = min(v, v - 2u * p2);
    return min(u, u - p2);
}

// Forward's radix-2 butterfly, narrow to narrow: (a + b, (a - b) w).
fn gs(a: u32, b: u32, w: u32, wp: u32, p: u32, p2: u32) -> vec2<u32> {
    return vec2<u32>(fold(a + b, p2), mul_shoup(a + p2 - b, w, wp, p));
}

// Backward's, wide to wide: (a + b w, a - b w).
fn ct(a: u32, b: u32, w: u32, wp: u32, p: u32, p2: u32) -> vec2<u32> {
    let s = fold(a, p2);
    let t = mul_shoup(b, w, wp, p);
    return vec2<u32>(s + t, s + p2 - t);
}

// Half-size 1, whose twiddle is 1: a fold stands in for the multiply (`dif2_unit`, `dit2_unit`).
fn gs_unit(a: u32, b: u32, p2: u32) -> vec2<u32> {
    return vec2<u32>(fold(a + b, p2), fold(a + p2 - b, p2));
}

fn ct_unit(a: u32, b: u32, p2: u32) -> vec2<u32> {
    let s = fold(a, p2);
    let t = fold(b, p2);
    return vec2<u32>(s + t, s + p2 - t);
}

// a b / 2^32 in (0, 2p), for a and b under 2p: Montgomery's reduction without its last subtraction
// (`Lazy::pointwise`).
fn mont(a: u32, b: u32, p: u32, pinv: u32) -> u32 {
    let t = mul32(a, b);
    return t.y - mulhi(t.x * pinv, p) + p;
}

// A limb's residue in [0, 2p) from its halves: `load_residue`.
fn load_residue(lo: u32, hi: u32, p: u32, p2: u32, r: u32, rp: u32) -> u32 {
    return fold(narrow(lo, p2) + mul_shoup(hi, r, rp, p), p2);
}

// The radix-3 butterflies (`dif3`, `dit3`), g a primitive cube root, t1 and t2 the leg twiddles.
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

// The radix-5 butterfly's core for both directions (`radix5_core`): y0, u1, v1, u2, v2, narrow
// from narrow points, with the constants al, be, ga, de of `Montgomery::W5`.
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

// The radix-5 butterflies (`dif5`, `dit5`) on legs v with the leg twiddles t of legs 1 to 4:
// forward the core and then the twiddles, backward the twiddles and then the core.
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

// A thread's index in the grid.
fn index(id: vec3<u32>) -> u32 {
    return id.x + id.y * pr.row;
}

// The pointwise product of two spectra, into the first.
@compute @workgroup_size(GROUP)
fn pointwise(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = index(id);
    if (i >= pr.count) {
        return;
    }
    x[i] = mont(x[i], src[i], pr.p, pr.pinv);
}

// A spectrum by itself: a square's (one buffer cannot be bound twice where one is written).
@compute @workgroup_size(GROUP)
fn square(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = index(id);
    if (i >= pr.count) {
        return;
    }
    let v = x[i];
    x[i] = mont(v, v, pr.p, pr.pinv);
}

// One function of the arithmetic on each case, for the tests: four words a case in (a, b, w, wp),
// two out.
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

// The CRT: its own bindings, so it can take every prime's residues at once.
struct Crt {
    count: u32,
    row: u32,
    unused0: u32,
    unused1: u32,
    // `ScaledCrt32::device_words`: prime j at [j], k[j][i] at [6 + j (j + 1) / 2 + i] and its second
    // word at [27 + j (j + 1) / 2 + i], the product of the primes before j in 32-bit words at [48 + 5
    // j + t].
    c: array<vec4<u32>, 20>,
}

@group(0) @binding(8) var<uniform> crt: Crt;
@group(0) @binding(9) var<storage, read> r0: array<u32>;
@group(0) @binding(10) var<storage, read> r1: array<u32>;
@group(0) @binding(11) var<storage, read> r2: array<u32>;
@group(0) @binding(12) var<storage, read> r3: array<u32>;
@group(0) @binding(13) var<storage, read> r4: array<u32>;
@group(0) @binding(14) var<storage, read> r5: array<u32>;
// lo, mid and hi, two words a limb, low first, one after the other.
@group(0) @binding(15) var<storage, read_write> limbs: array<u32>;

fn crt_word(i: u32) -> u32 {
    return crt.c[i >> 2u][i & 3u];
}

// (low, high) plus a word, and plus another pair.
fn add_word(a: vec2<u32>, b: u32) -> vec2<u32> {
    let s = a.x + b;
    return vec2<u32>(s, a.y + u32(s < b));
}

fn add_pair(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let s = a.x + b.x;
    return vec2<u32>(s, a.y + b.y + u32(s < b.x));
}
