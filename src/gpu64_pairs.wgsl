// The 60-bit tier's words as pairs of 32-bit words, low first, for a device without 64-bit
// integers or a tuning that does not ask for them (`Tuning::device_native64`): the same functions
// as `gpu64_native.wgsl`, on the same values, with every product of 16-bit halves. A pair has the
// bytes of a `u64`, so buffers are the same in either form.

alias W = vec2<u32>;

fn w_of(lo: u32, hi: u32) -> W {
    return vec2<u32>(lo, hi);
}

fn w_lo(x: W) -> u32 {
    return x.x;
}

fn w_hi(x: W) -> u32 {
    return x.y;
}

fn add(a: W, b: W) -> W {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + u32(lo < a.x));
}

fn sub(a: W, b: W) -> W {
    return vec2<u32>(a.x - b.x, a.y - b.y - u32(a.x < b.x));
}

fn less(a: W, b: W) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// x under 2 kp brought under kp: the lesser of x and x - kp, which wraps past x where x < kp.
fn under(x: W, kp: W) -> W {
    let d = sub(x, kp);
    return select(x, d, less(d, x));
}

fn mul_lo(a: W, b: W) -> W {
    let ll = mul32(a.x, b.x);
    return vec2<u32>(ll.x, ll.y + a.x * b.y + a.y * b.x);
}

fn mul_hi(a: W, b: W) -> W {
    let ll = mul32(a.x, b.x);
    let lh = mul32(a.x, b.y);
    let hl = mul32(a.y, b.x);
    let hh = mul32(a.y, b.y);
    let s = ll.y + lh.x;
    let t = s + hl.x;
    // The middle column's carries, 0 to 2, go to the high word's low half with lh's and hl's.
    let carry = u32(s < ll.y) + u32(t < s);
    return add(add(add(hh, vec2<u32>(lh.y, 0u)), vec2<u32>(hl.y, 0u)), vec2<u32>(carry, 0u));
}

fn mul_lo_p(x: W, ph: u32) -> W {
    return vec2<u32>(x.x, x.y + x.x * ph);
}

fn mul_hi_p(x: W, ph: u32) -> W {
    let l = mul32(x.x, ph);
    let h = mul32(x.y, ph);
    let carry = u32(x.y + l.x < x.y);
    return add(h, vec2<u32>(l.y + carry, 0u));
}
