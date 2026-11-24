# BigBits NTT, tier 2: three 60-bit primes and lazy Montgomery

Status: design agreed 2026-11-19/20. Not built and not benchmarked. Operation counts are derived by hand, prime searches were run by script with deterministic Miller-Rabin, and the Rust code is an untested sketch. The GPU part of this design moved to `ntt-gpu.md` on 2026-11-23; this document is the tier on the CPU.

Companion documents: `ntt-30bit-simd.md` covers the tier below this one, and `ntt-gpu.md` covers running either tier on a GPU.

## 1. Role of this tier

- Covers balanced multiplies from about 32 MB per operand upward, with no practical ceiling.
- Runs on the CPU (scalar) and on the GPU (emulated 64-bit arithmetic, `ntt-gpu.md` section 4) with the same primes, so twiddles, CRT and tests are shared.
- Replaces the current three ~63-bit primes.

## 2. Coefficients and prime count

- Coefficients are whole 64-bit limbs.
- For a smaller operand of n limbs, each convolution coefficient is below `n * 2^128`.
- Three primes are always enough and always necessary: two 60-bit primes give under 120 bits, below the 128-bit minimum.
- Garner reconstruction is 3 mulmods per coefficient.

## 3. The primes

All three satisfy 45 * 2^48 | p - 1 and are 1 mod 2^32. The second property is for the GPU, where it takes a multiply out of each word of the reduction (`ntt-gpu.md` 4.2); nothing on the CPU uses it.

| Prime | p - 1 | log2 |
|---|---|---|
| 861313428734607361 | 17 * 2^50 * 3^2 * 5 | 59.58 |
| 937311672446484481 | 37 * 2^49 * 3^2 * 5 | 59.70 |
| 1076641785918259201 | 17 * 2^48 * 3^2 * 5^2 | 59.90 |

- Product is about 2^179.2, so the smaller operand can be about 2^51 limbs (roughly 16 petabytes). A terabyte is 2^37 limbs.
- Transform lengths `a * 2^k` with `a` in {1, 3, 5, 9, 15} are supported by all three, up to 15 * 2^48.
- All three share the same supported lengths, so per-prime padding is optional in this tier.
- No prime in (2^59, 2^60) has the literal form `a * 2^n + 1` for those `a`; the cofactors 17 and 37 are unavoidable.
- Alternatives if ever needed: 77 primes in the range have 45 * 2^44 | p - 1, 16 have 2^46, 4 have 2^48.

### Why 60 bits and not 62 or 63

Each bit taken off the prime doubles the headroom above p in a 64-bit word. Capacity only needs `128 + log2(n)` bits across three primes, so about 20 bits are spare. Section 5 shows that 60 bits is the point where a radix-5 layer needs no internal corrections.

## 4. Montgomery arithmetic with lazy output

With R = 2^64 and `pinv = p^-1 mod 2^64`:

```rust
#[inline(always)]
fn mont_mul_lazy(a: u64, b: u64, p: u64, pinv: u64) -> u64 {
    let t = a as u128 * b as u128;
    let m = (t as u64).wrapping_mul(pinv);
    let mp = ((m as u128 * p as u128) >> 64) as u64;
    ((t >> 64) as u64).wrapping_sub(mp).wrapping_add(p)
}
```

- For any a below 2^64 and b below p, the high half of t is below p and `mp` is below p, so the result is in (0, 2p).
- The key consequence: the multiplied input does not need to be reduced at all, and the output is always below 2p.
- Twiddles are stored in Montgomery form, as now.

## 5. Lazy reduction

### 5.1 Radix 2

```rust
#[inline(always)]
fn ct_bfly(x: &mut u64, y: &mut u64, w: u64, p: u64, pinv: u64) {
    let t = mont_mul_lazy(*y, w, p, pinv);
    let a = *x;
    *x = a + t;
    *y = a + 2 * p - t;
}
```

With no correction, both outputs are below `a + 2p`. So the bound grows by 2p per layer along the path of elements that are never multiplied, and every multiplied element resets to below 2p.

### 5.2 The schedule

Let the capacity be C*p, the largest multiple of p that fits in 64 bits. Let values sit at up to C/2 * p. A single conditional subtract of C/2 * p maps [0, C*p) back to [0, C/2 * p):

```rust
let half = (C / 2) * p;
let a = (*x).min(x.wrapping_sub(half));
```

| Prime size | Capacity | Radix-2 layers per conditional subtract |
|---|---|---|
| under 2^62 | 4p | 1 |
| under 2^61 | 8p | 2 |
| under 2^60 | 16p | 4 |
| under 2^59 | 32p | 8 |

- The subtract is applied to the x input only. The y input is about to be multiplied, which accepts anything below 2^64.
- At 60 bits: one conditional subtract of 8p on x every four radix-2 layers.
- This pairs well with a fused radix-16 or two fused radix-4 passes between corrections.

### 5.3 Direction

Use the Cooley-Tukey form for both forward and inverse transforms, with inverse twiddles (the existing `is_inverse` flag). The Gentleman-Sande form computes `x + y` on unmultiplied values, which doubles the bound each layer instead of adding 2p, so 16p of capacity would buy only three layers.

### 5.4 Radix 3

Assumed structure, with `t1 = x1 * w`, `t2 = x2 * w^2`, and one constant multiply:

```
m  = OMEGA_3 * (t1 - t2)
y0 = x0 + t1 + t2
y1 = x0 - t2 + m
y2 = x0 - t1 - m
```

- 3 multiplies, 7 additions or subtractions.
- Lazy bounds: t1, t2 and m are below 2p, so every output is below `x0 + 4p`. Growth is +4p per layer.
- At 60 bits: x0 sits at up to 8p, one layer takes it to 12p, a second to 16p. One correction of x0 every two radix-3 layers.

### 5.5 Radix 5

Assumed structure, with `t_i = x_i * w^i` and the existing constants (ALPHA = w5 + w5^4, BETA = w5^2 + w5^3, GAMMA = w5 - w5^4, DELTA = w5^2 - w5^3):

```
a1 = t1 + t4      a2 = t2 + t3
b1 = t1 - t4      b2 = t2 - t3
s  = a1 + a2
y0 = x0 + s
u  = x0 + (-1/4) * s
e  = ((ALPHA - BETA)/4) * (a1 - a2)
P1 = u + e        P2 = u - e
g  = (GAMMA/2) * (b1 + b2)
h1 = ((DELTA + GAMMA)/2) * b1
h2 = ((DELTA - GAMMA)/2) * b2
Q1 = g + h2       Q2 = h1 - g
y1 = P1 + Q1      y4 = P1 - Q1
y2 = P2 + Q2      y3 = P2 - Q2
```

- 4 twiddle multiplies plus 5 constant multiplies, 17 additions or subtractions.
- Lazy bounds: every product is below 2p; s is below 8p; P1, P2 are below `x0 + 4p`; Q1, Q2 are below 4p; every output is below `x0 + 8p`. Growth is +8p per layer.
- At 60 bits: x0 corrected to below 8p on entry, outputs below 16p. No internal corrections.
- At 61 bits three internal corrections are needed, and at 62 bits about ten. This is the concrete reason for choosing 60.

If the BigBits butterflies use a different number of constant multiplies, the counts below shift but the thresholds do not.

### 5.6 Subtraction offsets

Every lazy subtraction `a - b` is computed as `a + k*p - b`, where k*p is the bound on b. For the butterflies above the offsets are 2p (single product), 4p (sum of two products) or 8p.

### 5.7 Finishing

The n^-1 scaling multiply at the end of the inverse transform accepts any value below 2^64 and returns below 2p. One conditional subtract of p then gives the canonical residue for Garner.

## 6. Operation counts

Scalar x86-64, per butterfly. A reduced modmul is 3 multiplies plus 3 other operations; a lazy one is 3 plus 2. A reduced add or subtract is 3 operations; lazy, an add is 1 and a subtract is 2.

| Prime size | Radix 2 | Radix 3 | Radix 5 |
|---|---|---|---|
| under 2^63, fully reduced | 12 | 39 | 105 |
| under 2^62 | 10 | 33 | ~91 |
| under 2^61 | 9 | 27 | 77 |
| under 2^60 (chosen) | 8.5 | 26 | 71 |
| under 2^59 | 8.25 | 25.5 | 70 |
| limit | 8 | 25 | 69 |
| multiplies (fixed) | 3 | 9 | 27 |

Savings at 60 bits: 29%, 33% and 32% of operations.

Cost per element, per bit of transform length:

| | Radix 2 | Radix 3 | Radix 5 |
|---|---|---|---|
| Fully reduced | 6.0 | 8.2 | 9.0 |
| Lazy, 60-bit | 4.25 | 5.5 | 6.1 |
| Ratio to radix 2, lazy | 1.0 | 1.29 | 1.44 |

Caveat: operations saved is not time saved. On wide CPU cores 64-bit multiply throughput is about one per cycle, so three multiplies set a floor near 3 cycles per radix-2 butterfly and the scalar gain may be only a few percent. The savings are worth more on narrower cores, in the radix-3/5 kernels, and on the GPU.

## 7. Migration from the current primes

- The current primes with exponent structure (46, 3, 5) and similar are above 2^62 and cannot use the lazy scheme.
- Regenerate: Montgomery parameters, OMEGA_3, OMEGA_5, ALPHA_5 to DELTA_5 and the derived radix-5 constants, Garner constants, twiddle tables.
- 2-adicity goes from 46 to at least 48; a terabyte needs 38.
- The radix exponents drop to 3^2 and 5^1 (5^2 on one prime), matching the length rule.

## 8. Why not the alternatives

The choice of primes was made for the CPU and the GPU together, so two of these rows rest on the GPU's costs. Alternatives to the GPU design itself are in `ntt-gpu.md` section 5.

| Option | Outcome |
|---|---|
| Goldilocks (2^64 - 2^32 + 1) alone, 16-bit coefficients | Cheapest reduction, but 16*S of memory for one prime's two operands against 4*S (`ntt-gpu.md` 4.5), a ceiling near 4 GB operands, and on the GPU only 1.5x cheaper per multiply than these primes with their shortcut (`ntt-gpu.md` 4.2). Dropped. |
| Goldilocks plus one other 64-bit prime | Middle ground on memory, but needs a second kernel and a two-prime CRT. Not pursued. |
| Keeping the 63-bit primes | No lazy reduction, and one of them does not fit under 2^62. Replaced. |
| 62-bit or 61-bit primes | Radix 5 needs internal corrections. 60 chosen. |
| A fourth prime | Never needed: three 60-bit primes cover about 2^51 limbs. |

## 9. Open items

1. Measure the scalar gain from lazy reduction against the current fully reduced code.
2. Confirm the radix-3 and radix-5 multiply counts against the actual BigBits butterflies and derive the exact offsets.

The GPU's open items are in `ntt-gpu.md` section 6.

## 10. Build order

1. Swap in the three 60-bit primes and regenerate constants; keep the fully reduced butterflies and confirm correctness.
2. Add lazy reduction to the scalar radix-2, radix-3 and radix-5 butterflies with the 8p correction schedule.

The tier's GPU kernel is built on these two steps: `ntt-gpu.md` section 7, steps 6 to 9.
