// The 60-bit tier on a GPU: the CPU's steps word for word, over a word `W` from `gpu64_native.wgsl` or
// `gpu64_pairs.wgsl`. `gpu.rs` adds `settled` and the loop-free kernels.

override GROUP: u32 = 256u;

// A dispatch's 96 words: its own at [0, 16), then its prime's constants. A `W` is two words, a root
// four.
@group(0) @binding(0) var<uniform> pr: array<vec4<u32>, 24>;
@group(0) @binding(1) var<storage, read_write> x: array<W>;
@group(0) @binding(2) var<storage, read> tw: array<W>;

const COUNT: u32 = 0u;
const ROW: u32 = 1u;
// The kernel's own words are 2 to 15; the probe's op is the first.
const OP: u32 = 2u;
// A transform's: core log `K`, quarter log `LQ`, core tables' start `T0` and log `CS`, a trip's `LEG`
// and `LEN`, points `N`, limbs `LIMBS`.
const K: u32 = 3u;
const LQ: u32 = 4u;
const T0: u32 = 5u;
const CS: u32 = 6u;
const LEG: u32 = 7u;
const LEN: u32 = 8u;
const N: u32 = 9u;
const LIMBS: u32 = 10u;
// The prime's: multiples of p, p's inverse mod 2^64, ph (p = 1 + ph 2^32), floor(2^72 / p), the cube
// root, `K5`, `K7`, floor(2^123 / p).
const P: u32 = 16u;
const P2: u32 = 18u;
const P4: u32 = 20u;
const P6: u32 = 22u;
const P8: u32 = 24u;
const P16: u32 = 26u;
const PINV: u32 = 28u;
const PH: u32 = 30u;
const M52: u32 = 31u;
const W3: u32 = 32u;
const K5: u32 = 36u;
const K7: u32 = 56u;
const F: u32 = 88u;

struct Root {
    w: W,
    q: W,
}

fn word(i: u32) -> u32 {
    return pr[i >> 2u][i & 3u];
}

fn cw(i: u32) -> W {
    return w_of(word(i), word(i + 1u));
}

fn croot(i: u32) -> Root {
    return Root(cw(i), cw(i + 2u));
}

fn root(k: u32) -> Root {
    return Root(tw[2u * k], tw[2u * k + 1u]);
}

// x w in [0, 2p) for any x: `mul_shoup64`.
fn shoup(v: W, r: Root, ph: u32) -> W {
    return sub(mul_lo(v, r.w), mul_lo_p(mul_hi(v, r.q), ph));
}

fn mulr(v: W, r: Root) -> W {
    return shoup(v, r, word(PH));
}

// A root's second word without division (`shoup_of64`).
fn second(w: W) -> W {
    let f = cw(F);
    let h = mul_hi(w, f);
    let l = mul_lo(w, f);
    let q = w_of((w_lo(h) << 5u) | (w_hi(l) >> 27u), (w_hi(h) << 5u) | (w_lo(h) >> 27u));
    let left = sub(w_of(0u, 0u), mul_lo_p(q, word(PH)));
    return add(q, w_of(u32(!less(left, cw(P))) + u32(!less(left, cw(P2))), 0u));
}

// Under 16p to under 2p (`Lanes64::settled`); `gpu.rs` names the host's form.
fn settled_subtracts(v: W) -> W {
    return under(under(under(v, cw(P8)), cw(P4)), cw(P2));
}

fn settled_step(v: W) -> W {
    let q = ((w_hi(v) >> 20u) * word(M52)) >> 20u;
    return sub(v, mul_lo_p(w_of(q, 0u), word(PH)));
}

fn loaded(limb: W, two: bool) -> W {
    let v = under(under(under(limb, cw(P16)), cw(P8)), cw(P4));
    if (two) {
        return under(v, cw(P2));
    }
    return v;
}

// a b / 2^64 for a under 16p and b under 2p: under 3p (`point_settled_on`).
fn point_settled(a: W, b: W) -> W {
    let m = mul_lo(mul_lo(a, b), cw(PINV));
    return add(sub(mul_hi(a, b), mul_hi_p(m, word(PH))), cw(P));
}

// a b / 2^64 for points under 16p: under 3p (`point_on`).
fn point(a: W, b: W) -> W {
    return point_settled(a, settled(b));
}

// The core's butterflies (`transform.rs`), flags as literals.

fn pass2_fwd(a: W, b: W, s: Root, fold: bool) -> array<W, 2> {
    var u = a;
    if (fold) {
        u = under(a, cw(P8));
    }
    let t = mulr(b, s);
    return array<W, 2>(add(u, t), sub(add(u, cw(P2)), t));
}

fn pass4_fwd(v: array<W, 4>, s: Root, u0: Root, u1: Root, fold: bool) -> array<W, 4> {
    let p2 = cw(P2);
    var xa = v[0];
    var xb = v[1];
    if (fold) {
        xa = under(xa, cw(P8));
        xb = under(xb, cw(P8));
    }
    let tc = mulr(v[2], s);
    let td = mulr(v[3], s);
    let a1 = add(xa, tc);
    let c1 = sub(add(xa, p2), tc);
    let b1 = add(xb, td);
    let d1 = sub(add(xb, p2), td);
    let tb = mulr(b1, u0);
    let te = mulr(d1, u1);
    return array<W, 4>(add(a1, tb), sub(add(a1, p2), tb), add(c1, te), sub(add(c1, p2), te));
}

fn pass4_fwd_unit(v: array<W, 4>, u1: Root, fold: bool) -> array<W, 4> {
    let p2 = cw(P2);
    let p4 = cw(P4);
    let p8 = cw(P8);
    var xa = v[0];
    var xb = v[1];
    var xc = v[2];
    var xd = v[3];
    if (fold) {
        xa = under(under(xa, p8), p4);
        xb = under(under(xb, p8), p4);
        xc = under(under(xc, p8), p4);
        xd = under(under(xd, p8), p4);
    }
    let a1 = add(xa, xc);
    let c1 = sub(add(xa, p4), xc);
    let b1 = add(xb, xd);
    let d1 = sub(add(xb, p4), xd);
    let t = mulr(d1, u1);
    return array<W, 4>(add(a1, b1), sub(add(a1, p8), b1), add(c1, t), sub(add(c1, p2), t));
}

fn pass2_fwd_unit(a: W, b: W, fold: bool) -> array<W, 2> {
    var u = a;
    var v = b;
    if (fold) {
        u = under(a, cw(P8));
        v = under(b, cw(P8));
    }
    return array<W, 2>(add(u, v), sub(add(u, cw(P8)), v));
}

fn top2_fwd(a: W, b: W, fold: bool) -> array<W, 2> {
    let p4 = cw(P4);
    var u = a;
    var v = b;
    if (fold) {
        u = under(under(a, cw(P8)), p4);
        v = under(under(b, cw(P8)), p4);
    }
    return array<W, 2>(under(add(u, v), p4), sub(add(u, p4), v));
}

fn pass2_bwd(u: W, v: W, s: Root) -> array<W, 2> {
    let p4 = cw(P4);
    return array<W, 2>(under(add(u, v), p4), mulr(sub(add(u, p4), v), s));
}

fn pass4_bwd(v: array<W, 4>, s: Root, u0: Root, u1: Root) -> array<W, 4> {
    let p2 = cw(P2);
    let p4 = cw(P4);
    let p8 = cw(P8);
    let a1 = add(v[0], v[1]);
    let b1 = mulr(sub(add(v[0], p4), v[1]), u0);
    let c1 = add(v[2], v[3]);
    let d1 = mulr(sub(add(v[2], p4), v[3]), u1);
    return array<W, 4>(under(under(add(a1, c1), p8), p4), add(b1, d1), mulr(sub(add(a1, p8), c1), s), mulr(sub(add(b1, p2), d1), s));
}

fn pass4_bwd_unit(v: array<W, 4>, u1: Root) -> array<W, 4> {
    let p2 = cw(P2);
    let p4 = cw(P4);
    let p8 = cw(P8);
    let a1 = add(v[0], v[1]);
    let b1 = sub(add(v[0], p4), v[1]);
    let c1 = add(v[2], v[3]);
    let d1 = mulr(sub(add(v[2], p4), v[3]), u1);
    return array<W, 4>(add(a1, c1), add(b1, d1), sub(add(a1, p8), c1), sub(add(b1, p2), d1));
}

fn pass2_bwd_unit(u: W, v: W) -> array<W, 2> {
    return array<W, 2>(add(u, v), sub(add(u, cw(P4)), v));
}

fn top2_bwd(u: W, v: W) -> array<W, 2> {
    let w = under(u, cw(P8));
    return array<W, 2>(add(w, v), sub(add(w, cw(P4)), v));
}

// The outer stages' butterflies (`transform.rs`).
fn dft3(x0: W, t1: W, t2: W, wider: bool) -> array<W, 3> {
    var one = cw(P2);
    var both = cw(P4);
    if (wider) {
        one = cw(P4);
        both = cw(P6);
    }
    let m = mulr(sub(add(t1, one), t2), croot(W3));
    return array<W, 3>(add(add(x0, t1), t2), add(sub(add(x0, one), t2), m), sub(sub(add(x0, both), t1), m));
}

fn stage3_fwd(x0: W, x1: W, x2: W, r1: Root, r2: Root, fold: bool, unit: bool) -> array<W, 3> {
    if (unit) {
        return dft3(x0, x1, x2, false);
    }
    var leg0 = x0;
    if (fold) {
        leg0 = under(x0, cw(P8));
    }
    return dft3(leg0, mulr(x1, r1), mulr(x2, r2), false);
}

fn stage3_bwd(x0: W, x1: W, x2: W, r1: Root, r2: Root, unit: bool) -> array<W, 3> {
    let p2 = cw(P2);
    if (unit) {
        return dft3(x0, under(x1, p2), under(x2, p2), false);
    }
    let z = dft3(x0, x1, x2, true);
    return array<W, 3>(under(under(z[0], cw(P8)), cw(P4)), mulr(z[1], r1), mulr(z[2], r2));
}

fn dft5(x0: W, t: array<W, 4>, wider: bool) -> array<W, 5> {
    let p2 = cw(P2);
    let p4 = cw(P4);
    let p8 = cw(P8);
    var one = p2;
    var two = p4;
    if (wider) {
        one = p4;
        two = p8;
    }
    let a1 = add(t[0], t[3]);
    let a2 = add(t[1], t[2]);
    let b1 = sub(add(t[0], one), t[3]);
    let b2 = sub(add(t[1], one), t[2]);
    var s = add(a1, a2);
    if (wider) {
        s = under(s, p8);
    }
    let u = add(x0, mulr(s, croot(K5)));
    let e = mulr(sub(add(a1, two), a2), croot(K5 + 4u));
    let v1 = add(u, e);
    let v2 = sub(add(u, p2), e);
    let g = mulr(add(b1, b2), croot(K5 + 8u));
    let h1 = mulr(b1, croot(K5 + 12u));
    let h2 = mulr(b2, croot(K5 + 16u));
    let q1 = add(g, h2);
    let q2 = sub(add(h1, p2), g);
    return array<W, 5>(add(x0, s), add(v1, q1), add(v2, q2), sub(add(v2, p4), q2), sub(add(v1, p4), q1));
}

fn stage5_fwd(v: array<W, 5>, r: array<Root, 4>, fold: bool, unit: bool) -> array<W, 5> {
    if (unit) {
        return dft5(v[0], array<W, 4>(v[1], v[2], v[3], v[4]), false);
    }
    var leg0 = v[0];
    if (fold) {
        leg0 = under(v[0], cw(P8));
    }
    return dft5(leg0, array<W, 4>(mulr(v[1], r[0]), mulr(v[2], r[1]), mulr(v[3], r[2]), mulr(v[4], r[3])), false);
}

fn stage5_bwd(v: array<W, 5>, r: array<Root, 4>, unit: bool) -> array<W, 5> {
    let z = dft5(v[0], array<W, 4>(v[1], v[2], v[3], v[4]), true);
    if (unit) {
        return z;
    }
    return array<W, 5>(under(under(z[0], cw(P8)), cw(P4)), mulr(z[1], r[0]), mulr(z[2], r[1]), mulr(z[3], r[2]), mulr(z[4], r[3]));
}

fn dft7(x0: W, t: array<W, 6>, wider: bool) -> array<W, 7> {
    let p2 = cw(P2);
    let p4 = cw(P4);
    let p6 = cw(P6);
    let p8 = cw(P8);
    var one = p2;
    var two = p4;
    if (wider) {
        one = p4;
        two = p8;
    }
    let a1 = add(t[0], t[5]);
    let a2 = add(t[1], t[4]);
    let a3 = add(t[2], t[3]);
    let b1 = sub(add(t[0], one), t[5]);
    let b2 = sub(add(t[1], one), t[4]);
    let b3 = sub(add(t[3], one), t[2]);
    var sum = add(add(a1, a2), a3);
    var dif = add(add(b1, b2), b3);
    if (wider) {
        sum = under(add(under(add(a1, a2), p8), a3), p8);
        dif = add(under(add(b1, b2), p8), b3);
    }
    let u = add(x0, mulr(sum, croot(K7)));
    let m13 = mulr(sub(add(a1, two), a3), croot(K7 + 4u));
    let m23 = mulr(sub(add(a2, two), a3), croot(K7 + 8u));
    let m12 = mulr(sub(add(a1, two), a2), croot(K7 + 12u));
    let g1 = add(add(u, m13), m23);
    let g2 = sub(sub(add(u, p4), m12), m13);
    let g3 = sub(add(add(u, m12), p2), m23);
    let w = mulr(dif, croot(K7 + 16u));
    let n13 = mulr(sub(add(b1, two), b3), croot(K7 + 20u));
    let n23 = mulr(sub(add(b2, two), b3), croot(K7 + 24u));
    let n12 = mulr(sub(add(b1, two), b2), croot(K7 + 28u));
    let v1 = add(add(w, n13), n23);
    let v2 = sub(sub(add(w, p4), n12), n13);
    let v3 = sub(add(add(w, n12), p2), n23);
    return array<W, 7>(add(x0, sum), add(g1, v1), add(g2, v2), sub(add(g3, p6), v3), add(g3, v3), sub(add(g2, p6), v2), sub(add(g1, p6), v1));
}

fn stage7_fwd(v: array<W, 7>, fold: bool, unit: bool) -> array<W, 7> {
    if (unit) {
        return dft7(v[0], array<W, 6>(v[1], v[2], v[3], v[4], v[5], v[6]), false);
    }
    var leg0 = v[0];
    if (fold) {
        leg0 = under(under(v[0], cw(P8)), cw(P4));
    }
    return dft7(leg0, array<W, 6>(settled(v[1]), settled(v[2]), settled(v[3]), settled(v[4]), settled(v[5]), settled(v[6])), false);
}

fn stage7_bwd(v: array<W, 7>) -> array<W, 7> {
    return dft7(v[0], array<W, 6>(v[1], v[2], v[3], v[4], v[5], v[6]), true);
}

fn index(id: vec3<u32>) -> u32 {
    return id.x + id.y * word(ROW);
}

// The core's roots for point g's block at depth d, as `roots4` reads them; mixed sizes' core tables lie
// 2^`CS` roots apart from `T0`.
fn rel_of(g: u32, d: u32) -> u32 {
    let k = word(K);
    return (1u << d) + ((g & ((1u << k) - 1u)) >> (k - d));
}

fn base_of(g: u32) -> u32 {
    return word(T0) + ((g >> word(K)) << word(CS));
}

// One function on each case, for the tests: `OP` picks it, 10 and up the butterflies.
@compute @workgroup_size(GROUP)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = index(id);
    if (c >= word(COUNT)) {
        return;
    }
    let at = 16u * c;
    let v0 = tw[at];
    let v1 = tw[at + 1u];
    let v2 = tw[at + 2u];
    let v3 = tw[at + 3u];
    let v4 = tw[at + 4u];
    let v5 = tw[at + 5u];
    let v6 = tw[at + 6u];
    let v7 = tw[at + 7u];
    let r0 = Root(tw[at + 8u], tw[at + 9u]);
    let r1 = Root(tw[at + 10u], tw[at + 11u]);
    let r2 = Root(tw[at + 12u], tw[at + 13u]);
    let r3 = Root(tw[at + 14u], tw[at + 15u]);
    let four = array<W, 4>(v0, v1, v2, v3);
    let five = array<W, 5>(v0, v1, v2, v3, v4);
    let seven = array<W, 7>(v0, v1, v2, v3, v4, v5, v6);
    let roots = array<Root, 4>(r0, r1, r2, r3);
    let zero = w_of(0u, 0u);
    var y = array<W, 8>(zero, zero, zero, zero, zero, zero, zero, zero);
    switch word(OP) {
        case 0u: {
            y[0] = mul_lo(v0, v1);
            y[1] = mul_hi(v0, v1);
        }
        case 1u: {
            y[0] = mulr(v0, r0);
        }
        case 2u: {
            y[0] = under(v0, v1);
        }
        case 3u: {
            y[0] = settled(v0);
        }
        case 4u: {
            y[0] = point(v0, v1);
        }
        case 5u: {
            y[0] = loaded(v0, false);
            y[1] = loaded(v0, true);
        }
        case 6u: {
            y[0] = mul_lo_p(v0, word(PH));
            y[1] = mul_hi_p(v0, word(PH));
        }
        case 7u: {
            y[0] = add(v0, v1);
            y[1] = sub(v0, v1);
            y[2] = w_of(u32(less(v0, v1)), 0u);
        }
        case 10u, 11u: {
            let z = pass2_fwd(v0, v1, r0, word(OP) == 11u);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 12u, 13u: {
            let z = pass4_fwd(four, r0, r1, r2, word(OP) == 13u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
        }
        case 14u, 15u: {
            let z = pass4_fwd_unit(four, r0, word(OP) == 15u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
        }
        case 16u, 17u: {
            let z = pass2_fwd_unit(v0, v1, word(OP) == 17u);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 18u, 19u: {
            let z = top2_fwd(v0, v1, word(OP) == 19u);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 20u: {
            let z = pass2_bwd(v0, v1, r0);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 21u: {
            let z = pass4_bwd(four, r0, r1, r2);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
        }
        case 22u: {
            let z = pass4_bwd_unit(four, r0);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
        }
        case 23u: {
            let z = pass2_bwd_unit(v0, v1);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 24u: {
            let z = top2_bwd(v0, v1);
            y[0] = z[0];
            y[1] = z[1];
        }
        case 30u, 31u, 32u, 33u: {
            let flags = word(OP) - 30u;
            let z = stage3_fwd(v0, v1, v2, r0, r1, (flags & 2u) != 0u, (flags & 1u) != 0u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
        }
        case 34u, 35u: {
            let z = stage3_bwd(v0, v1, v2, r0, r1, word(OP) == 35u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
        }
        case 36u, 37u, 38u, 39u: {
            let flags = word(OP) - 36u;
            let z = stage5_fwd(five, roots, (flags & 2u) != 0u, (flags & 1u) != 0u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
            y[4] = z[4];
        }
        case 40u, 41u: {
            let z = stage5_bwd(five, roots, word(OP) == 41u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
            y[4] = z[4];
        }
        case 42u, 43u, 44u, 45u: {
            let flags = word(OP) - 42u;
            let z = stage7_fwd(seven, (flags & 2u) != 0u, (flags & 1u) != 0u);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
            y[4] = z[4];
            y[5] = z[5];
            y[6] = z[6];
        }
        case 46u: {
            let z = stage7_bwd(seven);
            y[0] = z[0];
            y[1] = z[1];
            y[2] = z[2];
            y[3] = z[3];
            y[4] = z[4];
            y[5] = z[5];
            y[6] = z[6];
        }
        default: {}
    }
    let out = 8u * c;
    x[out] = y[0];
    x[out + 1u] = y[1];
    x[out + 2u] = y[2];
    x[out + 3u] = y[3];
    x[out + 4u] = y[4];
    x[out + 5u] = y[5];
    x[out + 6u] = y[6];
    x[out + 7u] = y[7];
}
