# Proposed NTT features for polynomial arithmetic

> **Status, 2026-11-29.** Section 2's prepared operands are covered by the API's spectra
> (`SpectrumPlan`, `Spectrum::mul_assign`/`mul_add`), on the crate's own primes. Section 1's
> single-prime transform plan was built (`Ntt32<P>`, `Ntt64<Q>`, forms `Lazy`, `Reduced`,
> `Natural`) and taken out of the API the same day: on primes a caller cannot choose it had little
> use. It would come back with primes the caller supplies, and with the single-prime convolution
> mod p this document proposes; its code is kept at `.prof-opt/2026-11-29-level3/`. Sections 3 and
> 4 remain proposals.

Fast big-integer multiplication remains the priority for BigBits. Start with a
single-prime plan that lets polynomial callers use the existing SIMD kernels
directly, and ship it with prepared operands to make repeated products cheaper.
Application-selected primes and signed inputs can follow.

## 1. Single-prime polynomial API

Offer a reusable `NttPlan<P>` for a supported transform length. A caller
multiplying two polynomials over that field could pass ordinary `u32`
coefficients to `plan.convolve_into(a, b, out, scratch)` and receive the linear
product in ascending coefficient order, with each value in `[0, p)`. For
nonempty inputs, the plan needs at least `a.len() + b.len() - 1` points.

For callers working directly with transforms, expose natural-order forward
and normalized inverse operations so a round trip recovers the input. Today
the forward transform leaves points in stage order, and the convolution
returns scaled residues for the CRT. Put reordering and normalization at the
public boundary so BigBits can continue consuming the internal form directly.
[Transform conventions](../src/transform.rs) · [Convolution](../src/convolution.rs)

## 2. Prepared operands for repeated products

Let callers transform a fixed polynomial once and retain its spectrum in the
kernel's native order. If a caller computes ten products with the same right
operand, ten ordinary convolutions need twenty forward transforms. Preparing
that operand once reduces the count to eleven. Both paths still need ten
backward transforms. The prepared spectrum is reusable for products with the
same prime and transform length, including repeated limb products in BigBits
when their plans match. [Current product path](../src/convolution.rs)

## 3. Application-selected primes

Offer standalone transform primes in the range the current kernels support,
`2^29 < p < 2^30`. Start with `998244353`, a modulus already exposed by
AtCoder's Rust library. Since `p - 1 = 119 × 2^23`, this prime supports
power-of-two lengths through `2^23` with the current radices. Validate the
requested length when creating a plan. Keep the prime as a compile-time type
for kernel specialization, and give the BigBits CRT planner its own pool
membership so standalone primes can be added independently.
[Prime definitions](../src/field.rs) · [AtCoder modulus](https://docs.rs/ac-library-rs/latest/ac_library/modint/type.ModInt998244353.html)

## 4. Exact convolution for bounded signed coefficients

Support integer polynomial products and exact cross-correlation where inputs
can be negative. The existing planner budgets for sums of full-width `u64`
products and uses five or six primes. For signed inputs with known absolute
bounds, a safe output bound is
`B = min(a.len(), b.len()) × max_abs(a) × max_abs(b)`. Select enough supported
primes that their product exceeds `2B`. The residues then identify a unique
integer in `[-B, B]`. Small bounds can reduce the work to one or two primes.
[Size planner](../src/size.rs) · [CRT reconstruction](../src/crt.rs)

## Performance benchmarks

Measure these workloads separately at representative lengths on the same machine.

- **One-shot polynomial product.** Include plan setup and normalization to
  capture the cost of obtaining ordinary coefficients from a single call.
- **Repeated products with a fixed operand.** Report preparation time and time
  per subsequent product. Compare against ordinary convolution with the same
  plan and buffers to isolate the saved forward transform.
- **BigBits limb product.** Compare the existing multi-prime convolution and
  CRT path before and after the API changes. Include power-of-two and mixed-radix
  lengths to catch regressions in either path. [Existing benchmarks](../benches/ntt.rs)
