# BigBits NTT, tier 2: three 60-bit primes and lazy Montgomery

Status: built on the CPU 2026-11-24, in the crate's existing modules with every item suffixed `64`; section 11 records what differs from this design and what was measured. The primes of section 3 were changed on 2026-11-25 for a radix-7 stage (11.9), and twice on 2026-11-26, for a radix-11 stage and composite odd parts (11.10) and then for the odd parts that won (11.11); the table there is the primes as they are now. What follows that sentence is the design as agreed 2026-11-19/20, before it was built. Operation counts are derived by hand, prime searches were run by script with deterministic Miller-Rabin, and the Rust code is an untested sketch. The GPU part of this design moved to `ntt-gpu.md` on 2026-11-23; this document is the tier on the CPU.

> **The public API changed on 2026-11-29.** The crate's public names are now two levels of plans (`Product`, then `Convolution` and `SpectrumPlan`: the README and CLAUDE.md's "The public API"; a third, one prime's transform, was built and removed the same day and is kept at `.prof-opt/2026-11-29-level3/`; `docs/api-later.md` lists what the change left for later). The names this document uses for what the crate exported before (`ntt_product`, `ntt32`, `ntt64`, `ntt_convolution32`, `ntt_sizes32`, `ntt_natural_order`, `NttSpectrum` and the rest) are now the crate's own, reached by its tools through the hidden `dev` module. What they say about the code under the plans is unchanged.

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

All three satisfy 4725 * 2^41 | p - 1 (4725 = 3^3 * 5^2 * 7, the least common multiple of the odd parts), lie between 2^59 and 2^60, and are 1 mod 2^32. The last property is for the GPU, where it takes a multiply out of each word of the reduction (`ntt-gpu.md` 4.2); nothing on the CPU uses it.

| Prime | p - 1 | log2 |
|---|---|---|
| 654594247596441601 | 4725 * 63 * 2^41 = 2^41 * 3^5 * 5^2 * 7^2 | 59.18 |
| 758498096421273601 | 4725 * 73 * 2^41 = 2^41 * 3^3 * 5^2 * 7 * 73 | 59.40 |
| 924744254541004801 | 4725 * 89 * 2^41 = 2^41 * 3^3 * 5^2 * 7 * 89 | 59.68 |

- Product is about 2^178.3, so the smaller operand can be about 2^50.26 limbs (roughly 10 petabytes). A terabyte is 2^37 limbs. A word holds 19.95p of the largest, so the schedule's 16p is all there is to spare.
- Transform lengths `a * 2^k` with `a` in {1, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135} are supported by all three, up to 135 * 2^41 (11.10, 11.11). 4725 would allow 35, 63, 75, 105, 175, 189, 225, 315 and more as well, none tried; 11 was built and timed under the primes before these and lost to padding.
- All three share the same supported lengths, so per-prime padding is optional in this tier.
- The three this replaced (2026-11-26, 11.10): 814346415164620801, 842919973591449601 and 871493532018278401, with 51975 * 2^38 | p - 1 (51975 = 3^3 * 5^2 * 7 * 11). The three before them (2026-11-25 to 26, 11.9): 1086141566382243841, 809064636182691841 and 964227717094440961, with 315 * 2^45 | p - 1 and lengths to 15 * 2^45. The three before those, as designed and first built: 861313428734607361, 937311672446484481 and 1076641785918259201, with 45 * 2^48 | p - 1 and lengths to 15 * 2^48.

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

The choice of primes was made for the CPU and the GPU together, so two of these rows rest on the GPU's costs. Alternatives to the GPU design itself are in `ntt-gpu.md` section 6.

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

The GPU's open items are in `ntt-gpu.md` section 7.

## 10. Build order

1. Swap in the three 60-bit primes and regenerate constants; keep the fully reduced butterflies and confirm correctness.
2. Add lazy reduction to the scalar radix-2, radix-3 and radix-5 butterflies with the 8p correction schedule.

The tier's GPU kernel is built on these two steps: `ntt-gpu.md` section 8, steps 6 to 9.

## 11. As built (2026-11-24)

Built on branch `60_bit_primes`, on top of the 30-bit tier, which had replaced the 63-bit code this document says to start from. So the tier was written fresh, as scalar kernels in the crate's existing modules, and then put through a profiling pass (11.5) that changed the multiply and added vector forms. Sections 2, 3, 5 to 5.2 and 5.4 to 5.6 went in as designed. Four things did not.

### 11.1 What differs

- **A twiddle a block, not a butterfly.** A block of m points is a polynomial mod z^m - c, and a stage splits it by c's roots: forward is Cooley-Tukey with one root for a whole block, (x, y) -> (x + s y, x - s y) for s = sqrt(c). The outermost stage has c = 1 and reads no table; a wide layer reads one word. The radix-3 and radix-5 forms of 5.4 and 5.5 are exactly a stage of this network (their `t_i = x_i w^i` is the twist by the block's root), with the 3 and 9 multiplies counted there.
- **Backward is the transpose, not Cooley-Tukey with inverse twiddles (5.3).** In place and with no reordering pass, Cooley-Tukey both ways needs a second table. The transpose runs on the same roots and gives n x[-j], which a negated-index load makes up for, as in the tier below. It is Gentleman-Sande, so its bound doubles a layer: values enter a two-layer pass under 4p, the one output in four that is a sum of sums reaches 16p, and two conditional subtracts bring it back. That is twice the forward's corrections and half of a fold a butterfly.
- **The scaling by 1/n (5.7) is in the CRT's constants**, with the pointwise product's 2^64: Garner's three digits multiplied out are six multiplies a coefficient and no scaling pass.
- **A product by a root is Shoup's, not Montgomery's (section 4).** Every product in a transform has one factor known ahead, and for those a second word wq = floor(w 2^64 / p) gives x w - hi(x wq) p in [0, 2p) for any x: three multiplies, where Montgomery's reduction of a product of two unknowns is four. The lazy range and the whole schedule of section 5 are unchanged (both leave [0, 2p)). The roots are plain residues and a table entry is two words. Only the pointwise product, whose factors are both unknown, is still `mont_mul_lazy`. This was the largest single gain of the pass: 1.28x on a transform.

Smaller things: the forward transform takes [0, 16p), not [0, 8p), and brings the points its first step does not multiply under 8p itself. Backward leaves [0, 16p): its last step keeps nothing in range, since the CRT takes any word. Under an outer stage every block has its own c, so the core's table exists in 21 kinds (the table for a power of two times a root of that c a layer), cached by kind. The tables are the process's; there are no lent tables at these sizes.

### 11.2 The open items

1. **The scalar gain from lazy reduction** (measured on an Apple M1, not the few percent guessed in section 6): the same two-layer passes with every product and sum fully reduced take 2.04 times as long, at every size from 4,096 to 2^22 points. On this core the multiplies are not the floor; the corrections and the chains they lengthen are.
2. **The multiply counts** are as assumed: 3 for radix 3, 9 for radix 5 (4 twists and 5 constants). The offsets are those of 5.6. One correction the transposed radix-5 stage was first given turned out to be unnecessary and was removed.

### 11.3 Measured

One prime, one thread, nanoseconds a point, against the 63-bit crate at `fe508c3`, after the pass of 11.5:

| Points | 63-bit forward | 60-bit forward | | 63-bit convolution | 60-bit convolution | |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 10.9 | 3.3 | 3.3x | 34.5 | 11.9 | 2.9x |
| 65,536 | 17.1 | 4.5 | 3.8x | 53.2 | 15.0 | 3.5x |
| 2^20 | 24.2 | 5.7 | 4.2x | 75.4 | 19.0 | 4.0x |
| 2^22 | 39.2 | 6.3 | 6.2x | 120.7 | 21.0 | 5.8x |
| 2^24 | 67.6 | 7.0 | 9.7x | 199.4 | 23.0 | 8.7x |

The gain grows with size because the 63-bit code's shuffles and strided table are passes over memory this network does not make. A forward transform costs 0.28 to 0.29 ns a point a layer at every one of those sizes: the tier is bound by its arithmetic out to 128 MB a buffer.

- **On the pool** (8 threads, every gate open, one convolution): 2.0x one thread at 65,536 points, 3.4x at 262,144, 4.1x at 2^20, 3.6x at 2^22, 3.4x at 2^24.
- **Mixed sizes** cost 2 to 9% more a point than a power of two (at a million points 19.0 ns for 2^20 against 19.3 to 19.7 for 3, 5 and 9 times a power of two, and 20.7 for 15 times). The least size at or above a length is the cheapest, by 8 to 30% over the next from 4,096 limbs an operand, but for 15 2^k, the one close call. `ntt_size64` takes the least, with no cost table, 15 2^k too.
- **15 2^k against 2^(k+4)**, a whole product of operands that just fit the first (`profile_sizes64`). On one thread it takes 17% longer at 480 limbs an operand, 5% at 30,720, 1.5 to 2% at 2^19 and 2^21 limbs and under 1% at 2^23. With every gate open it is the faster from 2^19 limbs on four and eight threads (1 to 5% there, 3 to 6% from 2^21) and from 2^21 on two (2 to 3%), since a pass is bound by memory there and it has 6% fewer points (and takes 6% less scratch and tables). So it stays, where in the tier below it loses at every k. Those figures are at an even k. At an odd one it is 2.5% slower on one thread and level to 3% slower on eight (with the same 6% less memory). Before 11.7 it read 1% faster and 7 to 16% faster there, which was no gain of its own: an odd count of layers cost a power of two a whole pass over the buffer for the one layer (a convolution 1.5 to 1.8 ns a point more than the even size below it, and 0.5 more again for the next), where 15 2^k pays for its lone layer a block of a fifteenth of the buffer at a time (1.3 and 0.8).
- **Against the tier below**, a whole product on cached tables, nanoseconds a limb of one operand. One thread: 110 against 61 at 65,536 limbs, 135 against 80 at 2^20, 146 against 123 at 2^22, 149 against 158 at 2^23. Eight threads: 38.7 against 30.1 at 2^20, 41.3 against 39.4 at 2^21, 46.7 against 52.2 at 2^22, 46.7 against 68.9 at 2^23. **This tier is now the faster one at the top of the pool's reach**, from about 2^23 limbs on one thread and 2^22 on eight; `ntt_product` still takes the pool wherever it has sizes.

### 11.4 Left

- BigBits' glue, dispatch and tuner.
- **The boundary between the tiers** is the tuning's `wide` since 11.8: the coefficients from which `ntt_product` takes this tier inside the pool's reach, a row a thread count in the presets.
- Timing on x86-64, of everything: the scalar kernels, and the vector ones of 11.5, none of which has been timed there. AVX-512 has not been run at all.
- A smaller table. A root is two words since 11.5, so a prime's tables are 2n words, as large as its share of the scratch. An entry is its leaf's root times a small table's entry, which would cut that to about n/150 for one more multiply a block.
- The GPU kernel (`ntt-gpu.md`). Its plan assumed Montgomery-form twiddles and was written before 11.5. **Built on 2026-11-27 against the roots as they are now** (`ntt-gpu.md` section 4): the device runs `transform.rs`'s steps, listed level by level (`steps64`), on Shoup's roots and the same lazy schedule, and leaves this tier's words exactly on every host.

### 11.5 The profiling pass (2026-11-24)

A profile of the tier as first built found it bound by its multiplies and nothing else: a two-layer pass was 47 instructions with 16 multiplies for four points, 1.6 multiplies a cycle, at the same cost a point a layer from 4,096 points to 2^24. What followed, with what each measured on one thread of an M1 (the pass's reports are in `.prof-opt/2026-11-24-60bit/`):

- **Shoup's product for roots** (11.1): 12 multiplies a pass for 16. A transform 1.28x, a whole product 1.21x.
- **Roots of one are not multiplied by.** The whole transform is mod z^n - 1, so the top pass of a power of two has one product in four points, and the outermost radix stage's twists are by one. A convolution 1.03 to 1.06x. Forward, a product is also what brings a point into range, so the load hands those passes limbs already under 4p (2p for a mixed size).
- **The CRT**: its six products in Shoup's form with lazy digits (the CRT 1.32x), and cut into stretches across the pool (a pooled product 1.20 to 1.28x, in the tier below too: it had been a quarter of one while it ran on one thread).
- **A leaf's passes walk their blocks and roots together**, with no lookup a block: a convolution 1.04 to 1.08x. The narrowest pass had been paying half as much again in setup as in arithmetic.
- **Tables**: the step roots of a table worked out once (a table of 4,096 roots in 14 µs for 73).
- **Vector kernels.** Every butterfly is written once over a trait of 64-bit lanes: a word, AVX2's four, AVX-512's eight, WebAssembly's two. None of the three has the high half of a 64 by 64 product, so each makes it of four 32 by 32 products. NEON has no 64-bit multiply at all, and AArch64 stays a word at a time. Under WebAssembly (Node, the same M1) the two lanes are 1.2 to 1.3x a word at a time on a transform, and the tier as a whole is 2.1 to 2.6x faster than before the pass. AVX2 runs under Rosetta and passes every test; AVX-512 compiles and has never run; neither has been timed.
- **Tried and dropped**: the load fused with the top pass, which is the tier below's gain. Here it was 3 to 7% slower: the tier is not waiting on memory, so a pass saved over the buffer buys little, and the fused loop's reversed, bounds-checked reads cost more. (That is one thread's answer. On the pool the first pass now takes its limbs a tile at a time: 11.7.)

Start to end, one thread: a transform 1.36 to 1.48x faster, a convolution or a whole product 1.31 to 1.36x (from 4,096 points; 1.06x at 64). On eight threads a whole product is 1.43 to 1.68x faster.

Section 6 expected little from laziness on a core with fast multiplies and 11.2 found 2.04x. The pass found the other half: once the corrections were lazy, what was left was multiply throughput, and counting multiplies predicted each gain to within a few percent.

### 11.6 What a caller is given (2026-11-24)

The lazy network (`transform64`) is what a convolution runs: values under 16p, and a backward that is the transpose, so that backward after forward is n x[-j]. The public `ntt64` is that and one more pass, as `ntt32` is in the tier below (`ntt-30bit-simd.md` 13.10): residues under p in and out, and backward the inverse.

- **Forward** brings each point under p from under 16p: four conditional subtracts, a pass of one leg through the same machinery as a butterfly's. Its input being residues, the transform is told so, and its top step brings nothing into range, as for a loaded operand.
- **Backward** turns the points about and scales them: the points j and n - j change places, each times 1/n (Shoup's, which takes any word) and brought under p. The lanes trait gains a reversal for it: one permute in AVX2 and in AVX-512 (by a table, as its other shuffles go), one shuffle in WebAssembly.
- **The spectrum's own order is asked for**, as in the tier below and by the same means, which take either tier's words: a frequency read where it lies (`NttSpectrum`), or all of them put in order (`ntt_natural_order`, and `ntt_transform_order` back); the root is `ntt_root64::<Q>(n)`.

On the M1, one thread, against the network alone: forward 9.0% slower at 4,096 points and 6.1% at 2^20 (11% at 64 points), backward 15% and 9.2% (24% at 64 points); 3 to 13% with every gate open. The backward pass is three multiplies a point, which is what it costs: 0.5 ns a point where a layer is 0.28. The reordering is 8% of the forward transform before it at 4,096 points, 10% at 2^20 and 13% at 2^24 (a mixed size 21 to 24%): a smaller share than in the tier below, as the transform is the dearer. A convolution is unchanged (0.990 and 0.999 of what it took).

### 11.7 The second profiling pass: the pool waits on memory (2026-11-24)

Artifacts are in `.prof-opt/2026-11-24-60bit-2/`. The first pass timed one thread and found the tier bound by its multiplies. This one timed each kind of pass by buffer length, on one thread and on eight (`profile_passes64`), and found the pool is not:

| Piece, ns a point | 32 KB, one thread | 64 MB, one thread | 64 MB, 8 threads |
|---|---:|---:|---:|
| A layer alone on roots of one (no product) | 0.102 | 0.265 | 0.251 |
| Two layers on roots of one | 0.241 | 0.314 | 0.253 |
| Two layers forward | 0.542 | 0.576 | 0.266 |
| A radix-5 stage, twisted | 0.977 | 0.974 | 0.283 |
| The leaves forward (six passes of 2^12 points) | 3.39 | 3.49 | 0.810 |
| Load | 0.411 | 0.419 | 0.343 |
| Pointwise product | 1.284 | 1.390 | 0.435 |

On eight threads every pass of a 64 MB buffer takes 0.25 to 0.28 ns a point whatever it computes: 16 bytes in 0.25 ns is 64 GB/s, the machine's bandwidth. The leaves gain 4.3x. So a pooled transform pays for its trips over the buffer (two or three of a dozen passes were 30 to 37% of it), and an odd count of layers spent a whole trip on one layer: a pooled product cost 32.9 ns a limb at 2^19 limbs, 39.9 at 2^20, 40.3 at 2^21 and 45.0 at 2^22.

- **An odd power of two's top three layers are one trip** from 2,048 points: the top layer on four pairs of eighths, then the pass on roots of one over the first half and the general pass over the second, a tile of 512 points of each eighth at a time, with the butterflies there were. Five products in eight points where the two passes it replaces did eight. A convolution 1.02 to 1.04x on one thread, a pooled product 1.07 to 1.08x (a pooled convolution to 1.15x). A butterfly of eight legs was tried first and was worse on one thread (27 live values in 29 registers, eight streams): 0.58 ns a point in the cache and 0.86 over 64 MB, where the tiled trip takes 0.53 and 0.61.
- **The pointwise product's second operand is brought under 2p by one step on its quotient** on AArch64 (its top twelve bits times floor(2^72 / p), over 2^20, is the word over p or one less): four instructions for the nine of three conditional subtracts. The pointwise product 1.28 to 1.06 ns a point, a convolution 1.01 to 1.02x to 65,536 points and under 1.01x above. The vector forms keep the subtracts, and so does the load, whose loop NEON runs.
- **Where the first pass is cut for the pool it takes the limbs itself**, each tile loaded and then swept: a pooled product 1.01 to 1.035x on eight threads from 2^19 points, a lone pooled convolution 1.02 to 1.05x. One thread keeps the load as a pass: by tiles it was up to 1% slower.
- **A block's pass and its quarters' in one trip** (sixteen legs by tiles). 5 to 11% of a pooled transform on eight threads from blocks of 2^22 points, nothing on four, and 3.5 to 7% slower on two, where the passes it joins are not waiting on memory. It was left out of this pass for that, and is the tuning's `trip` since 11.8: the least block that takes it, `usize::MAX` where it has not been measured to pay.
- Dropped on evidence: a smaller table for speed (reading the tables costs 0 to 5% of the leaves' time on the pool and nothing on one thread), asking for a tile ahead (a third slower on one thread), fewer multiplies a butterfly (a radix-4 butterfly saves none mod p).

Start to end of this pass: one thread, a convolution 1.03 to 1.05x at an odd count of layers and 1.00 to 1.02x elsewhere; eight threads, a whole product 1.09 to 1.13x at an odd count and 1.03 to 1.05x at an even one from 2^20 points. Under WebAssembly the odd sizes are 1.04 to 1.05x and the rest unchanged. Where `ntt_product` changes tier (11.4) and the trip above were the two things left for a tuner to set, which 11.8 gives it.

### 11.8 Every tunable is the caller's (2026-11-24)

`Gates` became `Tuning`: one struct, passed to every call, that holds every number changing speed and nothing else. The five gates, where a product changes tier (`wide`), the trip of 11.7 (`trip`), how a pass is cut for the pool, and the sizes the kernels go by (the leaves of both tiers, a tile's points, where an odd count of layers takes its top three in one trip, the CRT's block, the prefetch distances, and the most lanes this tier's kernels take). `Tuning::preset(threads)` is what a target has measured for a pool of that width, a row a thread count (`src/preset.rs`), and `examples/tune.rs` measures a machine's own. A field is set through a setter that brings it into its range, so every tuning gives the same results and no unchecked kernel sees a value it cannot take; `test_any_tuning_gives_the_same_results` holds each field to that at the ends of its range, outside it, and at random.

Two things stay a target's and are no part of a tuning: the cost table sizes are chosen by, and the quotient step of 11.7, which changes a convolution's lazy words.

Turning the constants into fields cost nothing that could be measured (the matrices of two builds in turn read 1.000 within their noise; a 64-point convolution on the pool's primes a nanosecond), with one exception that shaped the code: **the pool's CRT keeps its block a constant of the kernel**, a function a size. Its digits lie a block apart; that stride as a variable took a register a digit in a loop written to hold only its constants (11%), the digits spread to the largest block cost 4 to 9%, and all five sizes' kernels inlined into one function cost 9%.

**The rows, and what measuring them showed.** The M1's rows (`src/preset.rs`) were measured five times before they held, and each failure was the measuring's:

- **From inside the pool a split is nearly free, and from outside it is not.** The tuner first timed its calls on one of the pool's threads and put the gates 4 to 16 times lower than a caller on an ordinary thread can bear (a 512-point convolution at three times its time on one thread): that caller's first split hands its work to the pool and waits, 3 to 5 microseconds. A preset is for the caller outside; `tune --inside` measures the other.
- **A threshold is not swept.** Each of a few values against the one held, over a few sizes, cannot tell two values apart that have no sampled size between them. A gate is now settled a size at a time, at every size it can meet, the work with the gate just under that size against the gate shut, and goes where the sizes above it gain the most between them with none slower than one thread.
- **The gates are the tiers' both, and the tiers want different ones.** A 60-bit point is about twice the work of a pool point, so a split pays from about half as many of them: on eight threads a core of 65,536 points split is 35% faster on this tier and 10% slower on the pool's. One gate serves both, set where their sum is least.
- **One set of gates serves a call's first split and every split under it.** That is the limit the rows run into: on eight threads (four of them slow) the work under a product's primes wants gates several times lower than a lone convolution can bear, and the eight-thread row, held to one thread on every lone call, is up to 19% behind every gate open on products of a few thousand limbs.

What the rows give against one thread, by the tuner's measure: nothing slower but one reading at a gate, and from there 1.3 to 1.9 times on two threads, to 3.4 on four and 3.7 on eight. Where the tiers cross (11.4): operands of 2^23 limbs on one thread, 3 2^21 on two, 2^22 on four and eight. The trip of 11.7 is in no row: under these gates it read within 1% of nothing at every width.

**The inner gates** followed from the last of those, the same day: five more fields, the gates of work that is on the pool, and one rule for which set applies (`placed`). A call made from a thread outside the pool that passes one of its gates is taken to the pool whole, once, and goes by the inner gates from there; a call made from one of the pool's threads goes by them from the start. Against the rows before them: on four threads a product 1.35 times faster at 2,048 limbs an operand and 1.19 at 8,192, a convolution 1.2 to 1.6 times to 65,536 points; on eight a convolution 1.34 times at 65,536 points and a product 1.13 times at 8,192 limbs. The eight-thread row is now 6 to 9% behind every gate open on products of a few thousand limbs, where it was 14 to 19%.

On eight threads the inner gates came out no lower than the others: half the cores are slow, and a small piece a slow core takes is waited for. A gate a tier was not built. What it would recover is this tier's convolutions of 8,192 and 16,384 points on eight threads (9% and 24% behind every gate open), sizes a product never runs on this tier.

**One floor in place of the ten gates** (2026-11-25). The gates were each settled where a tight loop broke even, and a tight loop is the one place the pool's other threads are sure to be awake. With 200 microseconds of the caller's own work before each call they are asleep, and the same rows lost where they had been tuned to win: a 4,096-point convolution on two threads took 1.39 times its time on one, 8,192 points on four 1.53 times, a product of 512 limbs on four 1.81 times; a caller that is itself one of the pool's threads (as BigBits' `set_threads` makes it) is spared the hand-off and not the wake, and lost the same. And under a caller's own tasks, as many products at once as threads, the crate's splits gave nothing (0.99 to 1.03 of the time without them). So whether a split near break-even pays is a fact about the caller, and the crate stopped guessing: a call uses the pool only from `pool_from` of work, counted in the points its transforms go over, which the tuner puts where a convolution on each tier and a product gain both back to back and after the pause (a convolution of 10,240 points on two threads, 16,384 on four, 32,768 on eight), and the one-thread preset never. Under it the caller spreads its own calls. The pool's path stayed for what no caller can do: with a prime's convolution a task a large product gains 2.0 to 2.9 times on four threads, and split inside as well 2.6 to 3.5. On the pool whole transforms always run side by side (a product's primes, a convolution's two forward transforms), and one number, `split_from`, says how small a block of a transform is still split: 4,096 points at every width, found by a sweep over large calls after a size-at-a-time reading put it eighteen times too high on eight threads. `Tuning` went from 29 fields to 20, and a row from ten gates to one.

**What the floor had not been settled on** (2026-11-25, the profiling pass after it; `.prof-opt/2026-11-25-placing/`). The floor was measured on convolutions and products, and held for them: no row was slower than one thread in any way of calling. Read on everything else a caller can ask for, four things came out, and `Tuning` went from 20 fields to 22.

- *A reordering was counted as its points and costs a quarter of a transform of them.* So it reached the pool with a quarter of the work the floor stands for, and from outside the pool it took 1.2 to 1.6 times its time on one thread from the floor to four times it (32,768 words on two threads 1.38 back to back and 1.44 apart, 131,072 on eight 1.19 and 1.56). It is now counted as what it costs: three eighths of its points for a power of two and three quarters for a mixed size, at which a reordering of the least work on the pool takes what the least convolution there does. Those sizes read 1.00. (A lower count, a quarter and five eighths, kept off the pool every size whose worse reading was no gain, and with them 131,072 words on four threads, which gain 12 to 35% in three ways of calling and tie in the fourth: by the profiles' back-to-back measure that was 43% slower than before, so the count went to the one that is faithful to time. It leaves two sizes on the pool that lose there, as they did before: 262,144 words on eight threads, 1.05 to 1.25, and 73,728 64-bit words on four with the calls apart, 1.12.)
- *The 60-bit tier's calls shared the pool's tier's floor*, at three times the work a point. They have their own (`pool_from64`): 13,824, 27,648 and 73,728 points of work on two, four and eight threads, from the ladder `pool_from` came from, the same in two runs. Between the two floors that tier's convolutions take 0.56 to 0.99 of what they did, its squares 0.58 to 1.00 and its transforms 0.50 to 0.92, over the four ways of calling. A third of the pool's floor, the natural guess, is right on two threads and too low on eight (a convolution of 16,384 points 1.13 with the calls apart): a slow core holds a leaf.
- *The cuts had been settled back to back, on convolutions from 65,536 points.* Swept on the worse of two readings from each row's floor up, two threads kept every cut and the light cut moved on four and eight: a load and a pointwise product are cut from 16,384 points on four threads and from 32,768 on eight, not from 65,536, which is 2 to 23% on four threads' convolutions of 16,384 to 49,152 points and squares of 24,576 to 49,152 and 1 to 19% on eight's from 32,768 to 49,152, on both tiers; a square at its floor on eight threads, the one figure that had lost to one thread (1.09 with the calls apart), reads 1.03 there now and 0.86 to 0.96 the other three ways. It took a cut of its own for the pass a caller's transform ends in (`cut_last`): that pass is as light as a load and had shared its cut, but nothing follows it in the call, and cut as finely as a load gains by it made a transform at the floor 12 to 15% slower with the calls apart. Never cut at all it is 5 to 45% slower from 65,536 points, so it keeps the cut it had.
- *That pass's loop was at the mercy of where a build put it.* Forward it is a load, two operations and a store a vector, which with its branch is all a core does in a cycle; adding a field anywhere moved it and it took two (0.17 ns a point for 0.09, 4 to 7% of a caller's forward transform, with the instructions unchanged). Four vectors a turn it is 0.06 ns a point wherever it lands.

And one thing that is no field: on a machine whose cores are not alike the pool's width is worth more than any of this. On one tuning the M1's eight-thread pool is slower than its four-thread pool from the floor to about half a million points (a 65,536-point convolution 0.52 of its time on one thread against 0.33) and a few percent faster from a million, because a piece a slow core takes holds up what waits on it; and a caller that is one of the pool's own threads saves the 5 to 37 microseconds a call from outside spends being handed over.

### 11.9 Radix 7, and the primes for it (2026-11-25)

The primes of section 3 were changed so that all three have a 7 in p - 1, and the tier gained sizes of 7 2^k. Its odd parts are now 1, 3, 5, 7, 9 and 15; the pool's stay 1, 3, 5, 9 and 15.

**The primes.** 1086141566382243841, 809064636182691841 and 964227717094440961: all with 315 2^45 | p - 1, all 1 mod 2^32, all between 2^59 and 2^60. The longest size falls from 15 2^48 points to 15 2^45, and the terms a coefficient may sum stay about 2^51. 315 would also allow 21, 35, 45, 63, 105 and 315 as odd parts; only 7 was added, which keeps the network at two outer stages at most and makes the radix-7 stage always the outermost.

A first set of three under 2^59 was considered and dropped. Three things in the code rest on a prime being above 2^59, and none of them fails loudly: the constant floor(2^123 / p), from which every second word made at run time comes, must fit a word (under 2^59 it wraps); a limb must be under 32p for the load's conditional subtracts from 16p to reach; and the quotient step's bound of 65/64 p. The list now asserts the lower bound. (Under 2^59 a word would hold 32p, which would halve the folds of section 5.2; that was not what the change was for.)

**The butterfly.** With t_1 to t_6 the six legs past the first, a_j = t_j + t_(7-j) and b_j = t_j - t_(7-j), output k and output 7 - k are x_0 + U_k plus and minus V_k, where U is a 3 by 3 circulant of the constants C_m = (w^m + w^-m)/2 on (a_1, a_2, a_3), and V the same shape of S_m = (w^m - w^-m)/2 on (b_1, b_2, -b_3) with the third output negated. A circulant of three is its mean and a remainder whose constants sum to nothing, so it is one product (the inputs' sum by the mean) and three products on differences of the inputs:

```
U_1 = mu + E_1 (a_1 - a_3) + E_2 (a_2 - a_3)      mu = -(a_1 + a_2 + a_3) / 6
U_2 = mu - E_3 (a_1 - a_2) - E_1 (a_1 - a_3)      E_m = C_m + 1/6
U_3 = mu + E_3 (a_1 - a_2) - E_2 (a_2 - a_3)
```

Eight products for the two halves, where radix 5 has five, and with the six twists fourteen for seven points. Lazy bounds: every product is under 2p, so each half is under 6p and every output under x_0's bound plus 12p. From x_0 under 4p that is 16p with no correction inside, the same property 5.5 chose 60 bits for.

**It is never twisted.** 7 is the only odd part with a 7, so the stage is always the outermost, on the whole buffer mod z^n - 1, and the radix order is 7, then 5, then 3: the outermost stage is the one whose twists are by one, so the dearest radix goes there. Forward on a loaded operand (legs under 2p) it is the eight products alone and leaves under 14p; backward it is the last step. A twisted form, which a size of 21 or 35 would need, was not written. The six 7th roots that are not one each have a core table, so the kinds of table go from 21 to 27.

**Where its constants live.** As first written the loop took 1.007 ns a point in the cache, slow for its multiplies. A word at a time it has sixteen constant words and seven pointers for about twenty-eight registers, and with the constants named in the code the compiler built eleven of them again every turn, four instructions a word: 49 of 138 instructions. Carried in the butterfly as its own words they are loaded: 104 instructions, 0.860 ns a point forward (1.229 to 0.994 backward). The same done to the primes in the CRT made it 13% slower, since a prime of this form is a few set bits and is multiplied by more cheaply as a constant; so it is a measure for constants with no such shape, not a rule.

**Measured** (M1, `profile_passes64`, ns a point):

| Pass | 32 KB, one thread | 64 MB, one thread | 64 MB, 8 threads |
|---|---:|---:|---:|
| Two layers on roots of one | 0.241 | 0.322 | 0.278 |
| The top three layers in one trip | 0.528 | 0.618 | 0.305 |
| A radix-3 stage, untwisted | 0.387 | 0.457 | 0.269 |
| A radix-5 stage, untwisted | 0.627 | 0.639 | 0.266 |
| A radix-7 stage, untwisted | 0.860 | 0.866 | 0.273 |
| A radix-7 stage, backward | 0.994 | 0.996 | 0.274 |

On one thread the stage costs more than the layers it stands for (2.8 of them, where a power of two's top three are 0.53 to 0.62). On the pool, where a pass over a large buffer waits on memory (11.7), it is one trip like any other.

**7 2^k against the sizes above it** (`profile_sizes64`): a product of operands that just fit 7 2^(k+1) points, timed there, at 15 2^k and at 2^(k+4), as time over its time at its own size.

| Limbs an operand | 15 2^k, one thread | 2^(k+4), one thread | 15 2^k, 8 threads | 2^(k+4), 8 threads |
|---:|---:|---:|---:|---:|
| 28,672 | 1.052 | 1.025 | 1.040 | 0.994 |
| 57,344 | 1.091 | 1.053 | 1.012 | 0.972 |
| 458,752 | 1.059 | 1.047 | 1.076 | 1.093 |
| 917,504 | 1.076 | 1.052 | 1.176 | 1.163 |
| 1,835,008 | 1.055 | 1.043 | 1.098 | 1.168 |
| 3,670,016 | 1.085 | 1.062 | 1.122 | 1.107 |

On four threads the same from 458,752 limbs is 1.05 to 1.13 and 1.07 to 1.14, and on two from 917,504 it is 1.04 to 1.08 and 1.06 to 1.09. So the size is the cheapest for what just fits it on one thread at every length, and on the pool from about half a million limbs; under that on eight threads it is level with the power of two, at lengths this tier does not serve. `ntt_size64` still takes the least size, and no cost table was needed. A point at 7 2^k costs more than a point at either neighbour (operands that just fit 3 2^(k+1) take 1.18 to 1.23 times as long at 7 2^k, for 1.17 times the points); it wins by having fewer.

**What the change of primes moved.** Old build against new in paired runs, at sizes both have: convolutions 0.999 to 1.002 on one thread (1.009 at 4,096 points) and within 1% on eight; a whole product 0.3 to 0.4% slower on one thread and level on four and eight. That is the CRT, which reads 3.7% slower alone: its loop builds the primes' multiples each coefficient, and these primes take one more instruction each to build (88 instructions for 81).

**A profiling pass over the change, the same day** (`.prof-opt/2026-11-25-radix7/`). A sampling profile of a one-thread product at 7 2^20 points put the stage at 12.7% of it, the CRT at 9.1% and the core at the rest; three small things were kept, each measured against the build before it, and the table above is as the stage was before them:

- *The CRT's loop a word at a time checked three indices a coefficient.* With every slice cut to the limbs' length before the loop it is 77 instructions for 88: the CRT 1.020 to 1.032x faster, which is what the new primes had cost it.
- *Backward, the stage takes its legs under 4p as they come.* Only what is added to the first leg has to be brought back into range, so the pair sums' total is folded twice and the differences' once: three conditional subtracts for six, the stage 0.99 to 0.89 ns a point, a backward transform 1.012 to 1.025x faster.
- *Forward, 4p and 6p are the butterfly's words too.* As constants that loop built them and their sum again each turn (eight instructions); as words the stage is 0.860 to 0.807 ns a point and a caller's forward transform 1.007 to 1.011x faster. Backward they stay constants, where as words they read 0.2% slower.

Together, start against end in paired runs on one thread: a convolution at 7 2^k 1.010 to 1.013x faster (level at one size of five), a whole product 1.010 to 1.017x, a backward transform 1.012 to 1.025x. On two, four and eight threads nothing that can be told from the pool's noise; the forward change does not reach the tile-filled first pass the pool takes. The figures are in that directory's `final.md`. Not built: the stage and its blocks' top pass in one trip on the pool, whose nearest precedent (two passes a trip) did not pay under the presets on this machine.

**Left.** 21 and 35, which need the twisted stage above and a way to bring its first leg under 4p on the way in; whether they would pay is not measured. The stage has not been timed on x86-64 or in WebAssembly's lanes, where it has run and agrees with a word at a time.

### 11.10 Radix 11 and the composite odd parts (2026-11-26)

The primes of section 3 were changed again, to the user's 51975 · {57, 59, 61} · 2^38 + 1, for a radix-11 stage and five odd parts: 11, 21 = 7 · 3, 25 = 5 · 5, 45 = 5 · 3 · 3 and 135 = 5 · 3 · 3 · 3. Each composite runs the radices it is made of in turn, the largest prime first, so 7 stays the outermost stage wherever it is (21 is 7 and then a twisted 3, which answers 11.9's "left": no twisted radix 7 is needed). The size rule is unchanged: the least odd · 2^k at or above n. The question was the user's: does less padding pay for a dearer point? Of the five, **21, 25, 45 and 135 are sizes now, and 11 is not.**

**The primes alone** moved nothing that can be measured: against the three before, odd parts unchanged, one thread, paired runs, the CRT 1.001, convolutions 1.000 to 1.002, products 0.999 to 1.001. The longest size is 135 · 2^38 points, the terms a coefficient may sum about 2^50.6, and a word holds 21p of the largest prime (17p before; the schedule still goes by 16p). The 11 in p - 1 is unused once radix 11 is gone.

**The network** takes up to four outer stages now (`blocks64`, a recursion where there were two fixed levels). A block under the stages twists by the root of its *frequency*, not its place; the two agree under one stage and part at the third. The core tables are cached by the block's twist in lowest terms, which is 173 kinds for this list where there were 27.

**The radix-11 butterfly** was built and is recorded in `.prof-opt/2026-11-26-radix11/` (`radix11.rs.txt`, and `dft11_model.py`, which checks it against the transform and tracks every word's range):

- With w the eleventh root and the legs paired over the squares mod 11 by powers of 3 (m_u = 3^u: 1, 3, 9, 5, 4), a_u = t_m + t_-m and b_u = t_m - t_-m. Outputs m and 11 - m are x_0 + G ± H, with G_v = sum a_u C(m_u m_v) and H_v = sum b_u S(m_u m_v): two 5 by 5 circulants, as radix 7 has two of three.
- Each circulant is its mean on the inputs' sum, one product, and a remainder whose constants sum to nothing. That remainder is unmoved by taking the fifth input from all of them, so its first four outputs are a 4 by 4 matrix on four differences and the fifth is minus their sum. Turned about, the 4 by 4 matrix is Toeplitz, [[A, B], [C, A]], which Karatsuba's transpose does in nine products: [A (x + y) + (B - A) y; A (x + y) + (C - A) x], and each 2 by 2 block the same way. Every output is a sum of four products and no differences; no 1/5 appears anywhere.
- Twenty products for eleven points, Winograd's count. Every word stays under 16p, with eighteen conditional subtracts forward (outputs under x_0's bound plus 12p, as radix 7's).
- **1.60 ns a point forward and 1.78 backward** on one thread, in the cache and over 64 MB alike, against radix 7's 0.81 for 2.8 layers. With its constants as the butterfly's words the loop is 269 instructions (60 multiplies, 41 loads, 117 adds, 37 compares and selects). As code constants it was 414 and 1.98 ns, and a flag-setting conditional subtract made it 279. On eight threads it is 0.38, still bound by its arithmetic where every other pass waits on memory (0.25 to 0.29).
- A zero-sum 5 by 5 remainder cannot do with fewer than four products an output (its rows span four dimensions), so its sums have to be folded: the adds and folds are what this algorithm costs, not something left over.

**The twisted radix-5 stage**, which 25's second stage is the first size to run, carries its constants and p's multiples as words, as radix 7's untwisted stage does: forward 0.991 to 0.964 ns a point (96 instructions to 71), backward 1.130 to 1.017 (102 to 87). The untwisted forms keep code constants, which as words read 5% and 2.5% slower.

**The sizes** (`profile_sizes64`, raw figures and the full table in that directory's `results.md`): a product of operands that just fit the part's size, timed at it and at each larger size up to the next size the list had, as time there over time at its own. Operands from about 17,000 limbs to 6.5 million; one thread in three runs agreeing within a point or two; every gate open on two, four and eight threads; and the eight-thread preset.

| Part | Against (more points) | One thread | Two threads | Four | Eight | Eight, preset |
|---|---|---:|---:|---:|---:|---:|
| 25 | 7 2^(k+2) (12%) | 1.05 to 1.15 | 1.01 to 1.14 | 1.04 to 1.18 | 1.03 to 1.14 | 0.96 to 1.24 |
| 21 | 3 2^(k+3) (14%) | 1.04 to 1.10 | 1.02 to 1.14 | 1.01 to 1.21 | 1.05 to 1.26 | 1.15 to 1.61 |
| 11 | 3 2^(k+2) (9%) | 0.89 to 0.95 | 0.88 to 0.93 | 0.83 to 1.06 | 0.82 to 1.04 | 0.94 to 1.30 |
| 11 | 45 2^(k-2) (2%) | 0.90 to 0.95 | 0.86 to 0.97 | 0.86 to 1.07 | 0.88 to 1.01 | 0.95 to 1.10 |
| 45 | 3 2^(k+4) (6.7%) | 0.98 to 1.03 | 0.91 to 0.99 | 0.97 to 1.06 | 0.95 to 1.11 | 0.92 to 1.24 |
| 135 | 9 2^(k+4) (6.7%) | 0.95 to 1.03 | 0.94 to 1.01 | 0.97 to 1.08 | 0.89 to 1.11 | 0.91 to 1.16 |

- 25 and 21 are the cheapest sizes for what just fits them at every length and width (25 under the eight-thread preset only from 200,000 limbs), so they joined the list.
- 11 is slower than the size above it on one and two threads at every length, and against 45 on every width, so it left the list, and its code went with it (the user's rule for a losing candidate).
- 45 and 135 are level on one thread (2 to 5% behind under about 300,000 limbs), behind on two threads, and ahead on four and eight from 280,000 to 1.4 million limbs (45: 1.04 to 1.11 from 740,000 on eight; 135: 1.05 to 1.11 from 280,000). The user kept both, for the lengths where `ntt_product` takes this tier, millions of limbs, where they are level on one thread and faster on the pool.
- What makes a point of 45 or 135 dear is its twisted radix-3 stages: 0.55 ns a point forward and 0.73 backward, each standing for 1.58 layers, where the core does two layers a pass for 0.24 to 0.32. Two radix-3 stages fused into one trip over the buffer, as the core fuses two layers, is what would move them, and is not built.

**Left.** The radix-11 stage has not been timed on x86-64, where a product costs more against an add than here; neither have the composites. The `wide` boundaries of the M1's preset rows were settled against the old sizes and may move now that the tier pads less. Divisors of 51975 in the upper half of an octave (27 at 1.69, 105 at 1.64, 55 at 1.72, 99 at 1.55) were not tried; 27 = 3 · 3 · 3 would split the widest gap left (25 2^k to 7 2^(k+2), 12%) with the stages that exist.

### 11.11 The primes of 4725, the radix-9 trip, and 27 (2026-11-26)

With radix 11 gone (11.10), the user gave primes made of the kept odd parts alone: 4725 · {63, 73, 89} · 2^41 + 1, 4725 = 3^3 · 5^2 · 7 being the least common multiple of 3, 5, 7, 9, 15, 21, 25, 45 and 135. They have three more twos than the primes before (the longest size is 135 · 2^41) and the terms a coefficient may sum fall to about 2^50.26, which the test's 2^50 still holds. Against the primes before, odd parts unchanged, one thread, paired: the CRT 1.001, convolutions 0.997 to 1.001, products 0.999 to 1.000. Nothing moved. The user then asked for a fused radix-3 stage, a radix-9 stage, to cheapen the parts that run two radix-3 stages in turn (9, 45, 135), and for 27 to be tested with it. Figures in `.prof-opt/2026-11-26-radix9/results.md`.

**The radix-9 trip.** Where a block's radix is 3 and its thirds' too, the two stages run as one trip over the block, a tile of its ninths at a time, as `multi64` runs the core's passes: the block's stage on ninths (j, 3 + j, 6 + j), then each third's on (3j, 3j + 1, 3j + 2), backward the other way about. The steps and the words are the two passes' (a test holds them equal word for word), so nothing else about a size changes. A Winograd 9-point butterfly would save no products: untwisted it is about ten, which the trip is too (the multiply by one of the first third is what brings its legs under 2p, and costs what the fold it stands for would), and twisted eighteen either way. So what the trip can save is a trip over the buffer, which is what a pass on the pool waits for (11.7), and nothing on one thread.

- As first written its radix-3 butterflies read their `unit` and `fold` flags from fields. A pass's single loop is split on them by the compiler; the trip's six loops in one closure were not, so every loop tested them a point (36 instructions where a pass's loop is 30) and the trip took 13 to 35% longer than two passes on one thread. With the flags as types (`Stage3FwdAs<FOLD, UNIT>`, dispatched once a trip) it is level: 0.943 against 0.934 ns a point for the whole transform's two stages forward in the cache, 1.128 against 1.129 backward over 64 MB.
- On eight threads over 64 MB it is 0.30 to 0.37 ns a point where the two passes take 0.51 to 0.55: 1.47 to 1.71 times as fast.
- Whole calls, the trip on every block against off, paired: one thread 1.002 to 1.016 (about 1% slower); two and four threads level within the noise; eight threads 0.92 to 0.99 from about 4M points (a product at 9 · 2^19 points 0.932, at 45 · 2^17 0.977, at 135 · 2^15 0.990) and up to 1.11 slower on blocks under about 150,000 points. Two passes of a dozen are a small part of a call, even halved.
- It is a tuning field, `trip9`: the least block that takes it. The user chose to keep it on every width, and the M1's rows have it from blocks of 2^19 points, under which eight threads lost.

**27** = 3 · 3 · 3 (a trip, then a pass) splits the widest gap the list had, 25 · 2^k to 7 · 2^(k+2), at 1.6875 of the octave. Its competitor has only 3.7% more points, so a product that just fits it gains little: on one thread 0.93 to 1.01 to 110,592 limbs an operand and 1.013 to 1.026 from 221,184 to 7M (three runs agreeing); on two threads 1.02 to 1.03 from 221,184; on four 1.00 to 1.08; on eight with the trip 1.02 to 1.08 from 442,368; under the eight-thread preset 1.03 to 1.09 from 221,184. The user added it. 25 stays the cheapest for what fits it with 27 above it: 1.05 to 1.14 on one thread, 1.00 to 1.18 on the pool. It needs no tables of its own: its blocks' twists are 135th roots.

**45 and 135 with the trip.** On one thread the trip moves neither (45 against 3 · 2^(k+4): 0.96 to 1.02; 135 against 9 · 2^(k+4): 0.92 to 1.02, as before). On eight threads 45 still gains (1.06 to 1.11 from 737,280 limbs), but 135 no longer does (0.92 to 1.02, where without the trip it was 1.05 to 1.11): the trip gains more at 9 · 2^k, where it is the whole transform's and loads its operand as it goes, than at 135 · 2^k, where it is a block's. 135 still gains 1.03 to 1.04 on four threads, and the user kept it.

**A profiling pass over the day's changes** (`.prof-opt/2026-11-26-uncommitted/`, the report and `final.md` there). Against HEAD the sizes HEAD has read level on one thread but 9 2^17, 0.8% slower for the trip, and level on eight threads (a first reading of 2 to 3% did not survive nine pairs and a bisect over the day's snapshots). A one-thread product's samples put the composites' outer stages at a fifth to a third of it (135 2^14: radix 3 21.9%, radix 5 8.6%), every one bound by its instructions. Two changes were kept, each measured against the build before it: radix 3 and radix 5 backward take their legs under 4p as they come (`WIDE`, as radix 7's does since 11.9), so only what adds to leg 0 is brought into range. A twisted radix-3 stage backward 0.740 to 0.647 ns a point and radix 5's 1.017 to 0.926, its untwisted one 0.769 to 0.683; radix 3's untwisted last step kept its folds, which as fewer instructions read 9 to 16% slower. A caller's backward transform is 1.011 to 1.031x faster at every size with a 3 or a 5, a product 1.003 to 1.012x on one thread, level on eight.

**Left.** Neither the trip nor 27 has been timed on x86-64. The `wide` boundaries of the M1's rows were settled before any of 11.10 and 11.11. A trip of a block's radix-5 stage and its thirds' (45, 135) or of a radix-7 or radix-5 stage and a power of two's top pass is the same idea one level over and is not built.

### 11.12 Memory traffic past the cache (2026-11-27)

The I/O pass (`.prof-opt/2026-11-27-io/`) counted what a product moves through DRAM: at 2^30 limbs
about 126S, S one prime's array, for (18T + 36)S with T trips a transform. Of its CPU candidates:

- **Trips of six layers** (`multi64`, `trip_layers`): a block's pass and the four passes under it,
  64 legs a tile at a time, the same words. 1.024 to 1.028x over four at 2^23 limbs on eight
  threads, level at 2^21; eight layers lost 4 to 6% and ten overflowed a pool thread's stack. The
  run of a leg in a tile decides it: under 256 points a leg every depth lost.
- **The convolution fused below the cache** (each block's x and y forward, their product and x's
  backward while it is cached): the same words, and within 2% either way here. Reverted.
- **The primes in turn sharing one second buffer** (`turn64`): 4n words of scratch off the pool,
  at no cost there; on the pool 1.4 to 3.2% slower, so never there.
- **The leaves' own roots** (`leaf_roots64`, `ShortNTTTwidles64`): the tables to a 64th of a leaf
  from the top, each leaf's roots made in its thread's buffer, the same words. 12 to 18% slower
  (a root a point of a leaf at about 16 instructions, where a leaf does about 5 a point a layer),
  and a product of 2^24 limbs on one thread holds 2.18 GB where it held 3.77 (4.30 before the
  pass). With it the tier runs from files past memory: 2^26 limbs in 93 s, 111 MB of its own.

On the M1 a byte saved comes back as about a quarter of its share in time on eight threads, and
less on one, so the byte counts are what to carry to a machine with less bandwidth a core.

