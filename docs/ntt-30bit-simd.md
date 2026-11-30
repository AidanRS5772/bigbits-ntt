# BigBits NTT, tier 1: 30-bit primes, SIMD and Harvey butterflies

Status: design agreed 2026-11-19/20. Built in this crate on branch `new_ntt` (2026-11-23) for NEON, AVX2, AVX-512 and WebAssembly, replacing the 63-bit code in place; section 13 says what was built, what it measured and what is left. The text of sections 1 to 12 is the design as agreed: its operation counts are derived by hand, and its code is the sketch the implementation started from.

> **The public API changed on 2026-11-29.** The crate's public names are now two levels of plans (`Product`, then `Convolution` and `SpectrumPlan`: the README and CLAUDE.md's "The public API"; a third, one prime's transform, was built and removed the same day and is kept at `.prof-opt/2026-11-29-level3/`; `docs/api-later.md` lists what the change left for later). The names this document uses for what the crate exported before (`ntt_product`, `ntt32`, `ntt64`, `ntt_convolution32`, `ntt_sizes32`, `ntt_natural_order`, `NttSpectrum` and the rest) are now the crate's own, reached by its tools through the hidden `dev` module. What they say about the code under the plans is unchanged.

Companion documents: `ntt-60bit.md` covers the tier above this one, and `ntt-gpu.md` covers running either tier on a GPU.

## 1. Role of this tier

- Covers balanced multiplies from the NTT crossover up to about 32 MB per operand.
- Above that, three 60-bit primes take over. The tuner picks the exact boundary.
- Applies to both the dynamic path and the static (stack-only) path. No heap allocation is required by anything here.
- On the CPU, and on a GPU through wgpu behind the `wgpu` feature: `ntt-gpu.md` section 3 is that path's design, 3.9 is what was built (2026-11-26), and 3.10 and 3.11 the passes that made it 2.6 to 4.1 times as fast (2026-11-27).

## 2. Why 30-bit primes

The current NTT uses three ~63-bit primes with scalar Montgomery arithmetic. That design does not vectorize:

- AVX2 and NEON have no 64-bit vector multiply-high.
- AVX-512 has a 64-bit low multiply but still no high multiply.

With u32 lanes the multiply is available on every target: `vpmuludq` on x86, `umull`/`sqdmulh` on NEON, and the equivalent on WASM simd128. One AVX2 vector holds 8 butterflies.

Rough estimate against scalar 3x63, from operation counts:

| | Multiply-cycles for one multiplication |
|---|---|
| 3 x 63-bit, scalar | ~4.5 * n log n |
| 5 x 31-bit, AVX2 | ~1.25 * n log n |

Expected gain is 2-4x on AVX2, more on AVX-512, and about 1.5-2x on NEON (Apple cores have very fast scalar `mul`/`umulh`). All to be measured.

The primes are below 2^30, not 2^31, because the lazy butterflies keep values in [0, 4p) and that has to fit in a u32.

## 3. Coefficients and prime count

- Coefficients are whole 64-bit limbs, split into residues mod each prime.
- For a smaller operand of n limbs, each convolution coefficient is below `n * 2^128`, so the product of the primes must exceed that.
- Five primes (just under 150 bits) cover operands up to roughly 20 MB.
- Six primes are needed from there to 32 MB.
- Residue storage is 20 bytes per coefficient with five primes and 24 with six, against 24 for three 64-bit residues.
- Reconstruction is Garner CRT: 10 mulmods per coefficient with five primes, 15 with six. It is linear in n and vectorizable, but it is noticeable near the crossover from Toom/Karatsuba.

Keeping 64-bit coefficients with five primes is about optimal. Splitting to 32-bit coefficients with three primes doubles the length (6n element-transforms against 5n).

## 4. Transform lengths

- Lengths are `a * 2^k` with `a` in {1, 3, 5, 9, 15}.
- Multipliers within an octave: 1, 1.125, 1.25, 1.5, 1.875. Worst-case padding is 25%.
- 15 is required: without it nothing lies between 1.5 and 2, and some sizes have no length within 25%.
- Each prime is padded independently to its own length, so the primes used for one multiplication need not support the same `a`.
- **27 was added later** (2026-11-26), as three radix-3 stages: 27·2^k lies between 3·2^(k+3) and 15·2^(k+1), 10 to 16% fewer points than the sizes above it, and its point costs little more than 9's. Only `P6` and `P8` have 3^3 in p − 1, so a product runs at most two of its transforms there. CLAUDE.md ("27 on the pool") has what it was measured to give and why no other odd part followed it.

## 5. Shoup multiplication

Montgomery needs two high multiplies per modmul. When the multiplier is known in advance (a twiddle), Shoup's method needs one.

For a fixed w below p, precompute `w' = floor(w * 2^32 / p)`. Then for any x below 2^32:

- `q = floor(w' * x / 2^32)` is the true quotient `floor(w*x/p)` or one less,
- so `w*x - q*p` is congruent to `w*x` and lies in [0, 2p).

Only the low 32 bits of `w*x` and `q*p` are needed, because the true difference is below 2p < 2^32.

```rust
fn shoup_pre(w: u32, p: u32) -> u32 {
    (((w as u64) << 32) / p as u64) as u32
}

#[inline(always)]
fn mul_shoup(x: u32, w: u32, wp: u32, p: u32) -> u32 {
    let q = ((x as u64 * wp as u64) >> 32) as u32;
    w.wrapping_mul(x).wrapping_sub(q.wrapping_mul(p))
}
```

Properties that matter for the design:

- The input x does not need to be reduced. Any u32 works.
- The output is in [0, 2p), not [0, p). The butterflies are built around that.
- Twiddle tables store pairs (w, w'), so they are twice the size of a Montgomery table.
- It cannot be used for the pointwise products, where neither operand is known in advance. Those use Montgomery or Barrett.

## 6. Harvey's lazy butterflies

A fully reduced butterfly performs three conditional corrections: one after the multiply, one after the add, one after the subtract. Harvey's observation is that with two spare bits (p < 2^30 in a u32) values can stay partially reduced and one correction is enough.

### 6.1 Cooley-Tukey form, inputs and outputs in [0, 4p)

```rust
#[inline(always)]
fn ct_bfly(x: &mut u32, y: &mut u32, w: u32, wp: u32, p: u32) {
    let p2 = 2 * p;
    let a = (*x).min(x.wrapping_sub(p2));
    let t = mul_shoup(*y, w, wp, p);
    *x = a + t;
    *y = a + p2 - t;
}
```

Bound check: `a` is in [0, 2p) after the correction, `t` is in [0, 2p) from Shoup, so `a + t` is below 4p and `a + 2p - t` is in (0, 4p).

### 6.2 Gentleman-Sande form, inputs and outputs in [0, 2p)

```rust
#[inline(always)]
fn gs_bfly(x: &mut u32, y: &mut u32, w: u32, wp: u32, p: u32) {
    let p2 = 2 * p;
    let s = *x + *y;
    let d = *x + p2 - *y;
    *x = s.min(s.wrapping_sub(p2));
    *y = mul_shoup(d, w, wp, p);
}
```

### 6.3 The conditional subtract

`x.min(x.wrapping_sub(2p))` is branchless: when x is below 2p the subtraction wraps to a huge value and `min` keeps x; otherwise it keeps the difference. This only works while the values involved stay below 2^32, which is why 31-bit primes cannot use the lazy form (a sum can reach 4p > 2^32).

### 6.4 Finishing

Values leave the transform in [0, 4p) or [0, 2p). One normalization to [0, p) is needed at the end, and it can be folded into the n^-1 scaling of the inverse transform.

### 6.5 Radix 3 and radix 5

The same bound tracking applies, but the sums have more terms and grow faster (roughly +4p and +8p on the unmultiplied input, against +2p for radix 2). With only 4p of headroom in a u32, the radix-3 and radix-5 butterflies need corrections inside the butterfly. Since `a` is at most 3^2 and 5^1, there are at most three such stages per transform, so the cost is small.

## 7. SIMD vectorization

### 7.1 Building blocks (AVX2, 8 x u32)

`vpmuludq` multiplies the even 32-bit lanes of two vectors into 64-bit products. A full-width high multiply therefore takes two of them:

```rust
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mulhi_epu32(a: __m256i, b: __m256i) -> __m256i {
    let even = _mm256_mul_epu32(a, b);
    let odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0b1010_1010)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mul_shoup_avx2(x: __m256i, w: __m256i, wp: __m256i, p: __m256i) -> __m256i {
    let q = mulhi_epu32(x, wp);
    _mm256_sub_epi32(_mm256_mullo_epi32(w, x), _mm256_mullo_epi32(q, p))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ct_bfly_avx2(
    x: &mut __m256i, y: &mut __m256i,
    w: __m256i, wp: __m256i, p: __m256i, p2: __m256i,
) {
    let a = _mm256_min_epu32(*x, _mm256_sub_epi32(*x, p2));
    let t = mul_shoup_avx2(*y, w, wp, p);
    *x = _mm256_add_epi32(a, t);
    *y = _mm256_sub_epi32(_mm256_add_epi32(a, p2), t);
}
```

The shifted copy of `wp` for the odd lanes can be stored in the twiddle table or hoisted when the twiddle is constant across the vector.

### 7.2 Instruction counts per 8 butterflies

| Step | Fully reduced, p < 2^31 | Harvey, p < 2^30 |
|---|---|---|
| Correct x on entry | 0 | 2 |
| t = w * y | 8 + 2 | 8 |
| x' = x + t | 3 | 1 |
| y' = x - t | 3 | 2 |
| Total | 16 | 13 |

About 19% fewer instructions. Expected wall-time gain is 10-15%, since the multiplies dominate and do not change.

Shoup against vectorized Montgomery: about 8 instructions against 11. On Intel the multiplier-port load is the same (`vpmulld` is 2 uops), so the gain is the saved shuffles. On Zen, where `vpmulld` is 1 uop, Shoup is ahead on multiplier uops too.

### 7.3 Stage layout

- Large stages (stride of 8 or more): the j loop vectorizes directly. Load 8 consecutive x, 8 consecutive y, 8 consecutive twiddle pairs.
- Small stages (stride 4, 2, 1): partners sit inside the same vector. Process several blocks per vector with a fixed shuffle (unpack/permute) before and after the butterfly, and twiddle tables laid out for that order.
- Fused radix-4: two layers per pass over memory, halving memory traffic. This is the natural next step after the plain radix-2 kernel.
- Radix-3 and radix-5 stages: run them as the outermost stages, where the stride is large and each leg of the butterfly is a contiguous run that vectorizes across j.
- Bit reversal: a decimation-in-frequency forward transform followed by a decimation-in-time inverse needs no permutation pass for convolution.

### 7.4 Targets

- AVX2: as above.
- AVX-512: 16 lanes, same structure, with mask registers for the corrections.
- NEON: 4 lanes. Use the signed Montgomery trick built on `sqdmulh`, as in the post-quantum NEON implementations, or `umull`/`umull2` pairs for Shoup.
- WASM simd128: 4 lanes via `i64x2.extmul`.
- Dispatch: runtime CPU detection under `std`, compile-time features under `no_std`.
- Keep the butterfly generic over its reduction policy (lazy or fully reduced) so a 31-bit variant remains a small addition.

## 8. Prime supply

Search over (2^29, 2^30) for primes with a usable length `a * 2^k`, `a` in {1, 3, 5, 9, 15}, within 25% of the target, sampled at eight points per octave. Worst case within each octave:

| Operand size | Primes available | Primes needed | Result |
|---|---|---|---|
| 4-8 MB | 55 | 5 | fine |
| 8-16 MB | 27 | 5 | fine |
| 16-32 MB | 18 | 6 | fine |
| 32-64 MB | 5 | 6 | fails for operands of roughly 43-52 MB |
| 64-128 MB | 2 | 6 | fails for most of the octave |

- Dependable limit: about 32 MB per operand.
- The constraint is 2-adicity. A 30-bit prime has to fit the factor `a`, a power of two near the transform length, and a cofactor.
- Smaller primes do not help: the transform length must divide p - 1, so a smaller prime lowers the maximum length.
- Only three primes in the range support every `a` with 2-adicity of 20 or more:

| Prime | p - 1 |
|---|---|
| 754974721 | 2^24 * 3^2 * 5 |
| 943718401 | 2^22 * 3^2 * 5^2 |
| 802160641 | 17 * 2^20 * 3^2 * 5 |

For reference, the six primes usable at exactly 64 MB:

| Prime | p - 1 | Length used |
|---|---|---|
| 754974721 | 2^24 * 3^2 * 5 | 2^24 |
| 880803841 | 7 * 2^23 * 3 * 5 | 5 * 2^22 |
| 924844033 | 49 * 2^21 * 3^2 | 9 * 2^21 |
| 943718401 | 2^22 * 3^2 * 5^2 | 5 * 2^22 or 9 * 2^21 |
| 962592769 | 17 * 2^21 * 3^3 | 9 * 2^21 |
| 985661441 | 47 * 2^22 * 5 | 5 * 2^22 |

## 9. Prime pool

No single fixed set of five or six primes covers every size in the tier. The tier needs:

- a pool of primes, each with its own Shoup twiddle tables, radix-3/5 constants and Garner constants,
- a selection rule: for a given pair of operand sizes, pick five or six pool primes whose best length is within the padding bound,
- Garner constants for each combination actually used, or a Garner formulation that works for any ordered subset of the pool.

For the static path the pool has to be `const` data, so its size directly affects binary size. The minimal pool has not been computed yet.

## 10. Why not the alternatives

| Option | Outcome |
|---|---|
| 31-bit primes, fully reduced | Covers one more octave (to about 128 MB) but needs the 16-instruction kernel, a second prime set, and has thin supply. Dropped. |
| 30-bit tier up to 512 MB | Only possible with unlimited powers of 3 and 5 in the length. Rejected because radix 2 is the cheapest. |
| ~50-bit primes on FMA doubles | Possibly the fastest CPU path, with far more smoothness room, but shares nothing with a GPU kernel. Not pursued. |
| Looser padding (about 45%) | Would fill the 43-52 MB gap. Not needed if the tier ends at 32 MB. |

## 11. Open items

1. Benchmark one AVX2 Harvey butterfly kernel against the current scalar path before building the rest. *Done on NEON (13.2); AVX2 is built and tested but not yet timed on x86 hardware.*
2. Compute the minimal prime pool covering every size up to 32 MB, and decide the Garner formulation for subsets. *Done (13.3, 13.4).*
3. Decide the pool representation for the static path. *Done (13.3).*
4. Design the corrected radix-3 and radix-5 butterflies for 4p headroom. *Done (13.5).*
5. Measure the crossover against the 60-bit tier and against Toom/Karatsuba, and feed both to the tuner. *Open: BigBits' side.*
6. Differential tests: every SIMD backend against the scalar reference and a naive DFT. *Done (13.6).*

## 12. Build order

1. Scalar u32 reference: Shoup tables, Harvey radix-2, corrected radix-3/5, five-prime Garner. *Built.*
2. AVX2 large-stride kernel, then small-stride shuffled kernel, then fused radix-4. *Built, with NEON alongside.*
3. Prime pool and selection, tuner integration. *Pool and selection built; the tuner is BigBits' side.*
4. NEON, AVX-512, WASM. *All three built. AVX-512 has not been run yet (13.6).*

## 13. As built (2026-11-23)

Built in this crate on branch `new_ntt`, in place of the 63-bit code: the same six modules, rewritten. `README.md` has the calling contract and `CLAUDE.md` the internals. BigBits does not build against the branch yet.

### 13.1 What differs from the sketch above

- **One table for both directions, and no permutation.** The backward transform is the forward network transposed, on the same roots, not their inverses. That computes the inverse with its index negated, so a convolution loads limb j at slot (n - j) mod n and reads its result in order. There is no inverse table and no scratch.
- **The layer of two points uses no multiply.** Its twiddle is 1, so a correction stands in for Shoup's multiply, in every form of the kernel.
- **A limb's low half is reduced by two corrections**, not a multiply: it is under 2^32, which is under 8p.
- **Tables are contiguous per stage.** The radix-2 layers are one table shared by every length (the table for 2^k is the front of the table for 2^(k+1)); each radix-3 or radix-5 stage has its own. A transform's tables total n pairs, the same n limbs a table took before.
- **Depth first past 2^12 points**: a block's two widest layers in one fused pass, then each quarter to its end.
- **The CRT's digits are computed in lanes** across coefficients, a block of 256 coefficients at a time and one digit over the block at a time, so a pass holds only that digit's constants. The limbs are assembled from the digits in pairs with scalar 64-bit multiplies, or from 32-bit words where the target has no 64 by 64 multiply that keeps both halves (WebAssembly).
- **The NEON kernels multiply by a rounded form of Shoup's factor**, with `sqrdmulh`: one instruction for the high half, where the unsigned form takes two widening multiplies and a shuffle. It is not the Montgomery trick of 7.4. The factor is round(w 2^31 / p), the operand is first brought to a signed value of the same residue (which the lazy ranges make free: a difference of two values under 2p is one already), and the product comes out in (-p, p). The butterflies are written against a policy with the two multiplies as its two forms, and the tables' second words are made for whichever the target runs. 17% on a convolution over the `umull` form (13.8).
- **The load and the forward transform's widest layer are one pass.** An operand fills at most half the transform, so that layer's butterfly is a copy and a multiply.
- **A transform on one thread is one kernel call**, with the tables found and the lanes chosen once. Blocks shorter than two vectors under a radix stage have their layers run across all of them at once.
- **The table cache is one for the process**, behind a reader-writer lock, not one a thread: a product's primes run on whichever threads take them.
- **Sizes and primes are chosen by measured cost, not by length** (13.3).
- **AVX-512 corrects with an unsigned minimum**, as every other form does, not with mask registers (7.4): `vpminud` is in AVX-512F. Its shuffles for the layers narrower than a vector are one two-source permute each.
- **A process-wide cap on the lanes** (`set_ntt_lanes_cap`) lets a narrower form be timed or tested on a machine with a wider one. *(Since 2026-11-30 the lanes are the build's, chosen at compile time where the target fixes them, and the cap is a test build's alone, `cap_lanes`: CLAUDE.md's "Lanes".)*

### 13.2 Measured (open item 1)

Apple M1, one thread, NEON, `cargo bench --bench ntt`, after the pass of 13.8. A product is a convolution per prime and the CRT, against the same for the 63-bit crate at the commit BigBits pins.

| Limbs per operand | 3 x 63-bit | 30-bit | Primes | Gain | 30-bit before 13.8 |
|---|---|---|---|---|---|
| 2,048 | 471.3 µs | 97.63 µs | 5 | 4.8x | 116.4 µs |
| 8,192 | 2.167 ms | 444.1 µs | 5 | 4.9x | 519.3 µs |
| 32,768 | 11.23 ms | 2.032 ms | 5 | 5.5x | 2.333 ms |
| 49,152 | 16.81 ms | 3.296 ms | 5 | 5.1x | 3.664 ms |
| 61,440 | 22.03 ms | 4.250 ms | 5 | 5.2x | 5.046 ms |
| 131,072 | 53.04 ms | 9.161 ms | 5 | 5.8x | 10.58 ms |
| 524,288 | 248.5 ms | 42.16 ms | 5 | 5.9x | 49.33 ms |
| 2,097,152 | 1.586 s | 214.2 ms | 5 | 7.4x | 288.1 ms (6 primes) |

- Section 2 estimated 1.5-2x on NEON. The gain is larger because a 30-bit transform is 14 to 20 times faster a point than a 63-bit one (1.1 ns a point at 4,096 points, 2.6 ns at 4 million), which more than pays for five primes in place of three.
- The 63-bit column is the control: it is within 2% of the run taken before the pass (4.5% at the last row), so the two 30-bit columns compare. The benchmark shows the pass as 1.11-1.19x, and 1.35x at the last row; the same products timed inside the crate, two builds in turn, show 1.20x and 1.41x (13.8). The difference is not explained. The benchmark builds the kernels from another crate, as BigBits will, and reports a mean where the profile reports a least.
- The compiler vectorises the one-lane kernels' wide layers by itself on AArch64. The explicit NEON kernels are 1.7-2.4x ahead of that.
- The CRT is about 3.4 ns a coefficient for five primes, near a tenth of a product.
- **WebAssembly** (its SIMD, under V8 on the same machine) runs a product in 1.5 to 1.8 times the native time: 3.15 ms at 32,768 limbs.
- **AVX2 and AVX-512 are not timed.** AVX2 passes every test under Rosetta (which runs AVX2 when started with `ROSETTA_ADVERTISE_AVX=1`), but Rosetta's timings mean nothing. Run the same benchmark on x86 hardware: on a CPU with both it times AVX-512 and AVX2 side by side, which is how to tell whether sixteen lanes are a gain there.

### 13.3 The pool and the choice of sizes (open items 2 and 3)

Eight primes, found by `examples/pool_search.rs`:

| Prime | p - 1 |
|---|---|
| 754974721 | 2^24 * 3^2 * 5 |
| 880803841 | 7 * 2^23 * 3 * 5 |
| 943718401 | 2^22 * 3^2 * 5^2 |
| 802160641 | 17 * 2^20 * 3^2 * 5 |
| 975175681 | 31 * 2^21 * 3 * 5 |
| 1005060097 | 71 * 2^19 * 3^3 |
| 924844033 | 49 * 2^21 * 3^2 |
| 962592769 | 17 * 2^21 * 3^3 |

- **Cost, not padding.** Section 4 chose a transform's length as the least a * 2^k at or above the product's, and section 9 a pool by how much padding that leaves. Measured, the two part ways: a radix-3 or radix-5 stage costs more a point than the layers of the core it stands in for, and a small transform's fixed costs are spread over few points. 15 * 2^k costs more than 2^(k+4) at every k, and 60 points cost more than 64. So the crate keeps a measured table of a convolution's cost a point at every size (`NTT_COSTS`, from `profile_costs`), and a prime's size is the cheapest it has at or above the length.
- **Selection**: each prime at its cheapest size; the five cheapest if their product exceeds min(len_a, len_b) * 2^128; otherwise the least in all of every five that do and the cheapest six. A sixth transform is often more than a dearer size or two.
- **Eight is the minimum.** The search takes every prime in the range with 2^17 dividing p - 1 (395 of them) and shows by exhaustion that no five, six or seven of them give every length up to 2^23 coefficients its five cheapest primes (six where five do not hold a balanced product) each within 25% of the cheapest size there is. 663 pools of eight do, and this is the one whose selections cost the least: 1.1% over five transforms of the least cost, on average over the lengths. Its cheapest five or six are within 12.5% of the least at every length, half the bound.
- **The pool changed by one prime when cost replaced padding**: 1053818881 (67 * 2^20 * 3 * 5) gave way to 972029953 (103 * 2^20 * 3^2), which has 9 * 2^19 where the old one had only 5 * 2^20 for the lengths past 2^22.
- **It changed by one more when the search was made to take every pool of eight**: 972029953 gave way to 1005060097. The search had ended a pool where each length had its least count of usable primes, so seven such primes and any eighth were never tried together, and this pool is one of those (273 of the 663 are what it found before). The new prime is the pool's largest, so the five that hold the most hold a balanced product to 2,359,296 limbs an operand, the end of their size, where they held it to 2,340,327. By the search's measure, which takes each stretch of lengths at the most terms it can have, that is four lengths on six primes for five and 1.1% over the least for 1.3%. **By balanced products at their own terms it is far less**: 12% less work from 2,340,328 to 2,359,296 limbs an operand, 1-2% less on two stretches between 1.75 and 1.92 million limbs, and nothing elsewhere to 2^23 coefficients (0.02% on average over the lengths). The new prime has only 2^19, so past 2^23, from 8,388,609 to 9,437,184 coefficients, the six cost 1.26 of five transforms of the least cost for 1.20: 4.8% more, wherever a tuning's `wide` keeps the pool that far (one and two threads). Not timed: these are the cost table's figures.
- **The table is the target's.** It was measured on NEON, and x86-64 takes the same one until it is measured there. WebAssembly has its own (under V8 the stages cost relatively more), and under it this pool's worst transform is 28% over the least, not 25%.
- **Five primes carry balanced products up to 2,359,296 limbs an operand (18 MiB)** under this selection, six from there to the ceiling. (2,340,327 with 972029953 in the pool.)
- **Past 2^23 coefficients** the selection still answers while five or six primes have a size, at more cost, and stops where they do not.
- **Representation**: a type per prime, generated from one list by a macro, with the constants worked out at compile time. The const data is a few words a prime; the cost of a pool prime is its copy of the kernels. A selection made at run time reaches the typed kernels through one generated `match` on the prime's index.

### 13.4 Garner for a subset (open item 2)

A const table holds each pool prime's inverse mod each other, and each odd part's inverse mod each prime. For the primes a product chose, the constants of the multiplied-out form are built once a call from it: digit j is its residue times one constant, less each earlier digit times one. Each transform's 1/n and the pointwise product's 2^32 are folded into the residue's constant: n is an odd part times 2^k, so 2^32 / n is a shift and a constant, and building the constants takes about 55 ns. Fifteen Shoup multiplies for five primes and twenty-one for six, counting that scaling (section 3's ten and fifteen leave it out).

### 13.5 Radix 3 and radix 5 at 4p headroom (open item 4)

A value is narrow (under 2p) or wide (under 4p), and a butterfly is written in four steps only: add and subtract take two narrow values to a wide one, a correction takes wide to narrow, and a multiply takes anything to narrow. Written that way a butterfly cannot overflow, and a debug build asserts each step's range.

| Butterfly | Multiplies | Corrections |
|---|---|---|
| Radix 2, either direction | 1 | 1 |
| Radix 3, either direction | 3 | 4 |
| Radix 5, forward | 12 | 10 |
| Radix 5, backward | 12 | 11 |

Radix 5 is the crate's existing butterfly (four twiddles, eight constants). The nine-multiply form of `ntt-60bit.md` 5.5 was not used; with at most one radix-5 stage a transform it is a small saving left on the table.

### 13.6 Tests (open item 6)

In `src/tests.rs`, run in debug and release on NEON natively, on AVX2 and the x86-64 one-lane fallback under Rosetta, and on WebAssembly with and without its SIMD under Node's WASI.

**AVX-512 has not been run.** Nothing here can execute it. Its kernels are the same generic ones the other forms run, the x86-64 build compiles them and inlines every intrinsic, and the tables its shuffles go by are checked. What is unrun is its dozen one-line intrinsic wrappers, which the suite checks lane by lane as soon as it runs on a CPU with AVX-512F.

The tests:

- both transforms against the sum they stand for at every length to 600, with inputs at the top of each range,
- every kernel in the machine's lanes against the same kernel a lane at a time, to the bit,
- each vector primitive and shuffle against its meaning,
- convolutions against the cyclic sum at every length to 2,000 and at lengths that take the depth-first path,
- the CRT against a 192-bit reference, for five and six primes in several orders, by both ways of making the limbs,
- every step of the butterflies' policy under both multiplies, a lane at a time, on every target,
- a prime's size against every size it has (it is the cheapest), and the selection against every five and six of the pool by brute force (it costs the least of those that hold the coefficient),
- the pool's guarantee at every length to 2^23,
- whole products against schoolbook, and all-ones products at the edge of what five primes hold (2.3 million limbs an operand, and a lopsided product inside a stretch of lengths).

### 13.7 Left to do

- Run the suite on a CPU with AVX-512F: the first time that form executes.
- Time AVX2 and AVX-512 on x86 hardware. Measure the cost table there (`profile_costs`, `scripts/cost-table.py`) and rerun the pool search under it: x86-64 runs on NEON's table until then.
- Time WebAssembly on an x86 host. Every figure here is V8 on the M1, whose divider and multipliers are not an x86's.
- BigBits' glue, dispatch and tuner (open item 5).
- The tier above exists on the CPU since 2026-11-24 (`ntt-60bit.md` section 11). Placing the boundary between the two is BigBits' tuner's.
- A GPU form of this tier: built through wgpu on 2026-11-26 (`ntt-gpu.md` 3.9) and made 2.6 to 4.1 times as fast on 2026-11-27 (3.10, 3.11). On the M1 it wins against one thread from about 24,576 limbs an operand, taking a quarter to a half of its time from 262,144, and against all eight cores from about 393,216.

### 13.8 The optimisation pass (2026-11-23)

A profile of each phase and a reading of the generated code came first (`src/profile.rs`), then eight changes it pointed to. Each was measured as two builds of the crate run in turn on one figure, the median of the paired ratios: a shared machine moves a single timing by 10 to 30%, and this way it does not matter. Apple M1, NEON, one thread unless said. "x" is before over after.

| Change | Measured | Expected |
|---|---|---|
| Sizes and primes by cost (13.3), with two fixes found on the way (a power of two enters through the core's own kernel; the fused load starts at 512 points) | products on lent tables 1.12x on average from 8 to 1,024 limbs, 2.3x at 8 limbs; on cached tables 1.01x, and 1.18x at 2 million limbs, where five primes now do for six | every size of odd part 15 lost to the next power of two, by 4x at 60 points |
| The rounded multiply on NEON | forward 1.19-1.26x, backward 1.13-1.15x, a convolution 1.17x, the CRT 1.16x, a product 1.13-1.17x | 15% off a product |
| Table building: roots const, powers by doubling in lanes, second words with no division | a table 2.1x (a power of two) to 9x (a radix-5 stage of 245,760 points); a product on lent tables 2.9x at 16 limbs, 1.9x at 64, 1.1x at 1,024 | tables 3-5x, small products up to 2.5x |
| Small mixed sizes: the lent table keeps its layout, one kernel call a transform, short blocks' layers across all blocks | forward on a lent table 1.45x at 60 points and 1.24x at 240; then forward at 60 points 2.1x (201 ns to 95 ns), a convolution at 60 points 1.9x and at 240 points 1.15x | 60 points cost 4.7 times what 64 did |
| The CRT a digit at a time over a block, limbs from 32-bit words where there is no wide multiply | native 1.10x for five primes and 1.16x for six; WebAssembly 2.0x and 1.6x, its product 1.18-1.26x | WebAssembly's CRT 3-5x, its product 1.25x |
| The core split on the pool | a lone convolution with every gate open, 8 threads: 1.24x at 65,536 points, 2.0-2.1x from 262,144 | it gained 1.2-1.4x from 8 threads before |
| One table cache for the process | the first products at a new size, five primes on the pool: 4-14% faster. Each worker no longer builds and keeps its own copy | read from the code, not measured |
| Odd layer out on top | 2% at the sizes with one | 1-5% |
| The narrow layers in one pass in registers | native: nothing (within 1%). WebAssembly: 4-7% of a transform in cache | 1-5% |
| The load with the widest forward layer | a convolution 1-4% from 512 points, 5-7% at a million and up. Under 512 points it lost (13% at 64), so it is not used there | 1-5% |

Together, before the pass against after it:

| | Gain |
|---|---|
| A product on cached tables, 1,218 to 2,097,152 limbs an operand (44 lengths, four an octave) | 1.20x on average, 1.10x at the least, 1.41x at 2 million limbs |
| A product on lent tables, 8 to 1,024 limbs (56 lengths, eight an octave) | 2.29x on average: 4.9x at 8 limbs, 2.2x at 64, 1.3x at 1,024 |
| What a product does before its first transform (`ntt_sizes32`, `CRT32::scaled`) | 6.5 µs to 0.17 µs |
| A lone convolution of 2^20 points with every gate open, 8 threads | 2.2x |
| Five primes side by side on the pool, 2^18 to 2^20 points | 1.09-1.16x |
| WebAssembly (V8), a product on cached tables, 2,048 to 524,288 limbs | 1.22-1.28x |
| WebAssembly (V8), a product on lent tables, 8 to 1,024 limbs | 1.3-3.3x |

What the measurements turned over:

- **The size choice and the small-size overhead were one problem counted twice.** Sizes with a radix-5 stage looked several times dearer than the next power of two. Most of that was overhead a block that the fourth change removed, which left the choice by cost about a tenth to gain on small products and a hundredth on large ones.
- **The choice of primes mattered more than the choice of sizes at the top.** Taking the cheapest five and adding a sixth when they fall short is not the least work: a five with one dearer size often holds the coefficient. Choosing by total cost moved the last balanced length on five primes from 1,966,080 limbs to 2,340,327 (on the pool of that time: 13.3).
- **`ntt_sizes32` cost 5.7 µs a call**, as much as a whole product of 90 limbs takes now. No profile had it inside its timed part. It is 0.12 µs now, and the CRT's constants 0.06 µs where they were 0.8 µs (an inversion a prime, replaced by a shift and a constant).
- **A kernel that does everything is a dearer function to enter.** One kernel call a transform doubled the speed of small mixed sizes and cost transforms of a few dozen points 7 to 23%, until a power of two was sent to the core's own kernel again.
- **What wins in lanes on NEON can lose under WebAssembly.** The tables' second words in lanes were 1.7 times slower under V8 than one 64-bit product each. WebAssembly builds them the second way, which needs no division either, so it does not lean on the host's divider.
- **Fusing the narrow layers bought nothing on NEON.** The estimate came from WebAssembly, where it does pay.

Not measured: anything on x86-64. The CRT's block form and the tables' lanes were written with AVX2's register pressure and its slow divider in mind, and the cost table it chooses sizes by is NEON's.


### 13.9 The second pass (2026-11-23)

A second profile, taken after the first pass and the clean-up that followed it, put what was left in two places: a small product's fixed costs (tables it is lent and must fill, its setup, the CRT's block), and a few passes that ran slower than their instructions say they should. Nine changes came out of it. Six were kept, measured the same way as in 13.8 (two builds in turn on one figure, the median of the paired ratios; Apple M1, NEON, one thread unless said).

| Change | Measured | Expected |
|---|---|---|
| The core table's layers to 2^10 points as a constant a prime, copied not built (`CoreFront`; **taken out 2026-11-25**, as the crate is for operands of 2^14 limbs and up) | a table of 64 points 104 ns to 12 ns, of 1,024 points 686 ns to 110 ns; a product on lent tables 1.33x at 16 limbs, 1.25x at 64, 1.15x at 256, 1.05x at 1,024 | 1.25x at 16-64 limbs, 1.16x at 256, 1.06x at 1,024 |
| `ntt_sizes32` from a table of the cheapest five at each size (`CHEAPEST_FIVE`; **taken out 2026-11-25**, for the same reason) | setup 143 ns to 79 ns, a 16-limb product with it 1.07x. The CRT's constants a prime at a time were tried too and were 7% slower | 1.11x at 16 limbs: `CRT32::scaled` is 64 ns of the setup, and it stayed |
| The CRT's block not filled before it is written | `crt` over 16 coefficients 139 ns to 85 ns; a product 1.07x at 16 limbs, 1.02x at 64 | 1.06-1.08x and 1.02-1.03x |
| The pointwise product by NEON's doubling high multiply (`Reduce::pointwise`) | a convolution 1.03x at 256 points, 1.02x at 4,096, 1.01x from 65,536 | 1.02-1.03x at every size |
| A stage's butterflies, the loads and the pointwise product in stretches across the pool | a lone convolution with every gate open, 8 threads: 1.10x at 262,144 points, 1.14x at 2^20, 1.37x at 983,040; nothing at 65,536 or 2^22. Five primes side by side: unchanged | 1.17x |
| The radix-5 stage asks for its thirteen streams itself, from legs of 2^18 points | a convolution 1.04x at 1,310,720 points, 1.05-1.08x from 1,966,080 to 3,932,160 | unknown; 1.18x if the stage had reached half a nanosecond a point |

Together, the start of this pass against its end:

| | Gain |
|---|---|
| A product on lent tables, 8 to 1,024 limbs | 1.25x on average: 1.42x at 16 limbs, 1.30x at 64, 1.18x at 256, 1.08x at 1,024 |
| A product on cached tables, 16 to 1,024 limbs | 1.04x on average, 1.08x at 16 limbs; with its setup, 1.14x at 16 limbs (1,042 ns to 912 ns) |
| A product on cached tables, 2,048 to 2,097,152 limbs | 1.01x |
| What a product does before its first transform | 142 ns to 79 ns |
| A convolution with a radix-5 stage past a million points | 1.07x |
| A lone convolution with every gate open, 8 threads, 262,144 to 2^20 points | 1.12-1.44x |
| WebAssembly (V8), a product on lent tables, 16 to 256 limbs | 1.11-1.17x |

What the measurements turned over:

- **A small transform waits on its own arithmetic, not on getting into its kernel.** Entering one costs 4 to 6 ns. What is left of a 16-point transform is the chain from one layer's butterfly to the next, about 13 cycles a layer, which no shorter way in removes. Two forms of a cheaper entry measured nothing. The two forward transforms of a small convolution are independent chains, and running them interleaved is what would use that.
- **The backward butterfly's extra instruction is not where its time goes.** Giving it the forward's count changed nothing: the compiler had folded the constants already. It runs 13% over what its instructions allow and the cause is not known.
- **The radix-5 stage out of cache is limited by its streams.** Asking for them ahead took a tenth of its excess. It still costs about three times there what it costs in cache.
- **The core follows its ten streams by itself.** The same prefetch on its passes made a transform of 2^20 points 7% slower.
- **Two halves of a pass are not twice as fast on this machine.** A pass cut in two between a fast core and a slow one takes longer than on the fast one alone, and a task for a microsecond of work costs more than it saves. The light passes split only into eight stretches or more, of 2^15 points or more.
- **Where the code sits moves some figures as much as a change does.** Building a table of 65,536 points takes 3.9% longer after the prefetch change, which touches none of it: the instructions are the same and the function begins 12 bytes off a multiple of 16 where it began on one. A backward transform of exactly 64 points reads 47 ns in some builds and 68 ns in others the same way. A figure that moves with a change to other code is checked against the disassembly before it is believed.

Left from this pass: three layers a pass at the top of the core (4% at 2^22 points by the bytes moved, and 22 streams where 13 already overran the prefetcher); the two forward transforms of a small convolution interleaved; and everything on x86-64, where `Lazy` is the policy and the pointwise product, the prefetch and the stretches' sizes have not been timed.

### 13.10 What a caller is given (2026-11-24)

The transposed network of 13.1 is right for a convolution and wrong for anyone who calls a transform on its own: backward after forward leaves n x[-j], in [0, 4p). So the network keeps its shape under a name of the crate's (`transform32`), and the public `ntt32` is that and one more pass:

- **Forward**, each point is brought under p: one correction, in lanes.
- **Backward**, the points are turned about and scaled in one pass: the points j and n - j change places, each times 1/n by Shoup's multiply and brought under p. A vector from each end is stored where the other was with its lanes turned. 1/n is p - (p - 1)/n, as n divides p - 1.

Both passes are cut into stretches across the pool where a load is. On the M1, against the network alone: forward 8.5% slower at 4,096 points and 5.4% at 2^20 (18% at 64 points), backward 16% and 8.6%. A convolution is unchanged (0.997 and 0.988 of what it took, in paired runs): nothing inside the crate calls the public transform.

**The spectrum stays in the stages' order, and its own order is asked for**, in one of two ways. `NttSpectrum` reads the sum for a frequency where it lies and moves nothing: the block that holds the frequency mod the odd part, and in it the rest with its bits turned, 0.9 to 1.0 ns a read to 2^20 points. `ntt_natural_order` puts the whole spectrum in the frequencies' order in place, slot k holding frequency k, and `ntt_transform_order` puts it back; `ntt_root32::<P>(n)` gives the root. The view is the cheaper way to under a third or so of a spectrum, the reordering to all of it. The transform did this itself at first, and it was most of what the public transform then cost, for an order that pointwise work between two transforms never looks at. As a call of its own it costs, as a share of the forward transform before it, 24% at 4,096 points, 19% at 2^20, 23% at 2^24 and 47% at 64; a mixed size 62% at 3 2^10 points and 50% at 15 2^16.

How it is done, with no scratch and no allocation:

- **A power of two is a bit reversal.** Taken in the index's order it costs more than the transform (+79% at 4,096 points, +184% at 2^20): half its swaps mispredict, and past the first cache every one misses. So a small one pairs the points off with no test in the loop, and a large one goes by tiles through 4,096 points on the stack, which keeps every access to the buffer along a run of 64 points; past the caches the runs are asked for ahead (13 to 18% there).
- **A mixed size also has its blocks to lay a frequency apart**, which is a transposition of a 3, 5, 9 or 15 by 2^t matrix and no pairing. A short one goes through the stack, and a long one has its rows cut into chunks that are moved whole along the cycles of their permutation.

Left: the chunk step of a mixed size runs on one thread (sharing its cycles out measured 2 to 12% on the pool and was dropped), so with every gate open the reordering of 15 2^16 points is two thirds of the transform before it where a power of two's is 17 to 28%. And nothing here is timed on x86-64, where the prefetch is not given.
