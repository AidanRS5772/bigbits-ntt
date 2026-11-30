// The 60-bit word as native 64-bit integers; `gpu64_pairs.wgsl` is the other form, with the same words.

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

fn add(a: W, b: W) -> W {
    return a + b;
}

fn sub(a: W, b: W) -> W {
    return a - b;
}

fn less(a: W, b: W) -> bool {
    return a < b;
}

fn under(x: W, kp: W) -> W {
    return min(x, x - kp);
}

fn mul_lo(a: W, b: W) -> W {
    return a * b;
}

// The high word of a b from four 32-bit products (`mul_hi_halves`).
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

// x p for p = 1 + ph 2^32: one product for the low word, two for the high.
fn mul_lo_p(x: W, ph: u32) -> W {
    return x + (u64(u32(x) * ph) << 32u);
}

fn mul_hi_p(x: W, ph: u32) -> W {
    let l = u64(u32(x)) * u64(ph);
    let s = x + (l << 32u);
    return (x >> 32u) * u64(ph) + (l >> 32u) + u64(u32(s < x));
}
