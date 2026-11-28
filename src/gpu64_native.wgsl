// The 60-bit tier's words as the device's own 64-bit integers (`docs/ntt-gpu.md` section 4), where
// it has them (`SHADER_INT64`) and `Tuning::device_native64` asks: every function on a word that
// the kernels use, so that they read the same whichever form `gpu.rs` puts before them
// (`gpu64_pairs.wgsl` is the other). The words are the CPU's, bit for bit.

alias W = u64;

fn w_of(lo: u32, hi: u32) -> W {
    return u64(lo) | (u64(hi) << 32u);
}

fn w_lo(x: W) -> u32 {
    return u32(x);
}

fn w_hi(x: W) -> u32 {
    return u32(x >> 32u);
}

// Sums and differences wrap, as the CPU's do.
fn add(a: W, b: W) -> W {
    return a + b;
}

fn sub(a: W, b: W) -> W {
    return a - b;
}

fn less(a: W, b: W) -> bool {
    return a < b;
}

// x under 2 kp brought under kp, for kp up to 2^63 (`under`).
fn under(x: W, kp: W) -> W {
    return min(x, x - kp);
}

// The low word of a b.
fn mul_lo(a: W, b: W) -> W {
    return a * b;
}

// The high word of a b, exact, from four products of 32 by 32 bits (`mul_hi_halves`).
fn mul_hi(a: W, b: W) -> W {
    let al = u64(u32(a));
    let ah = a >> 32u;
    let bl = u64(u32(b));
    let bh = b >> 32u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let mid = (ll >> 32u) + u64(u32(lh)) + u64(u32(hl));
    return ah * bh + (lh >> 32u) + (hl >> 32u) + (mid >> 32u);
}

// The low and the high word of x p, for p = 1 + ph 2^32 (every prime of the tier is 1 mod 2^32):
// x p = x + (x ph) 2^32, one product for the low word and two for the high.
fn mul_lo_p(x: W, ph: u32) -> W {
    return x + (u64(u32(x) * ph) << 32u);
}

fn mul_hi_p(x: W, ph: u32) -> W {
    let l = u64(u32(x)) * u64(ph);
    let s = x + (l << 32u);
    return (x >> 32u) * u64(ph) + (l >> 32u) + u64(u32(s < x));
}
