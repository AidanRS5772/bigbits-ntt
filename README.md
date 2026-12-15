# bigbits-ntt

Number-theoretic transforms modulo a pool of primes under 2^30, in SIMD lanes, and three primes
under 2^60, with the CRT that turns their residues back into integers: big-integer products,
exact integer convolutions, and batches of products kept as spectra, on the CPU or a GPU. It is
the transform core of BigBits, a big-integer library, split out as a crate of its own, and it is
made for large operands: about 2^14 limbs and up.

**Status.** The 12-type public API is settled (additive methods and constants only). The crate is
not on crates.io; BigBits, its one user, depends on it by git revision (`docs/plans/bigbits.md`).

## Two levels

Each level is a **plan**: made for a shape, it says at once what it cannot do (an `NttError`)
and how long every buffer is, and the caller lends every buffer. Each takes a `Tuning`
(`Tuning::default()` is one thread, the pool never touched). A plan is made once and kept: it
takes every length its transforms hold, not only those it was made for (`takes`).

| Level | Type | What it does | Chooses for you |
|---|---|---|---|
| 1 | `Product` | big integers' limbs in, their product's limbs out, carried | the primes, their sizes, the tier, the device |
| 2 | `Convolution` | two sequences of `u64`, each coefficient of their linear or cyclic convolution exact as three limbs | the primes and sizes on the tier you name |
| 2 | `SpectrumPlan` | operands kept as spectra on every prime, sums of shifted, signed products made there, one way back each | the same |

That is the whole public API, with `Shape`, `Bound`, `Sign`, `Spectrum`, `DeviceStorage`,
`SpectrumStorage`, `NttError`, `Tuning` and `Cut`. `cargo run --example api_tour` uses every
name once and checks every result.

### A product

```rust
use bigbits_ntt::{Product, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
    let product = Product::new(a.len(), b.len(), &Tuning::default())?;
    let mut out = vec![0u64; product.out_len()]; // a.len() + b.len() - 1
    let mut scratch = vec![0u64; product.scratch_len()];
    let top = product.mul(&a, &b, &mut out, &mut scratch);
    assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
    Ok(())
}
```

`out` is at least `a.len() + b.len() - 1` limbs (`out_len`, for the lengths the plan was made
for): all of the product but its top limb. Given just those, a call returns the top limb. Given
more, it writes the top limb after them and zeros after it, and returns 0, so `a.len() +
b.len()` limbs hold the whole product.

**A plan multiplies operands of every length its transforms hold**, and `product.takes(a, b)`
says which: the lengths it was made for, every pair with neither operand longer than its own,
and a little past them (a plan made for two operands of 17,000 limbs takes two of 18,432 on the
30-bit tier). So make one for the longest operands and keep it, with its scratch: only lengths
it does not take need another plan, and those panic in a call. A call costs what the plan's
transforms cost whatever its operands' lengths (that plan takes nearly as long over 1,800 limbs
as over 17,000, ten times what a plan made for 1,800 takes), so operands far under a plan's are
worth a plan of their own.

The pool of 30-bit primes runs it where it reaches and the 60-bit primes past it (or from
`Tuning::wide`). Built with the `wgpu` feature, a product of at least the tuning's
`device_from` coefficients runs on a GPU, and on the CPU where there is none or it declines:
the same limbs either way. `Product::new(n, n, ..)` and `sqr` (taking `sqr_scratch_len()` limbs
of scratch) square. `Product::new_in(a, b, &mut tables, ..)` builds its twiddle tables in memory
the caller lends (`Product::table_len(a, b, &tuning)`, `Product::scratch_len_for`, or
`Product::lens` for `(table_len, scratch_len)` in one pass; "Static callers" below).

### A convolution

```rust
use bigbits_ntt::{Convolution, Shape, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    let (x, y) = ([1u64, 2, 3, 4], [5u64, 6]);
    let conv = Convolution::cpu32(Shape::Linear { a: x.len(), b: y.len() }, &Tuning::default())?;
    let (mut lo, mut mid, mut hi) = (vec![0; conv.len()], vec![0; conv.len()], vec![0; conv.len()]);
    conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()])?;
    assert_eq!(lo, [5, 16, 27, 38, 24]); // coefficient k = lo[k] + mid[k] 2^64 + hi[k] 2^128
    Ok(())
}
```

- **The constructor names the primes and the device:** `cpu32`, `gpu32` (the pool of 30-bit
  primes: five or six of them, to about 9 2^21 coefficients of a balanced convolution) and
  `cpu64`, `gpu64` (the three 60-bit primes, to 135 2^41).
- **Nothing falls back.** Past a tier is `TooLarge`, a GPU that is not there `NoDevice`, a device
  that fails `Device`. The `gpu` constructors exist in every build.
- **`Shape::Cyclic { n }`** runs every prime at n points: mod z^n - 1. `cyclic_len32(min)` and
  `cyclic_len64(min)` give the least n a tier takes. On the pool five or six primes must share
  n, so 27 2^k, which two have, is no cyclic length there.
- **A plan takes shorter sequences than its shape's** (`conv.takes(x, y)`): at most n of each for
  a cyclic shape, and for a linear one any whose `x + y - 1` coefficients are within `len`. The
  outputs are `len` coefficients whatever the sequences, zeros past a linear shape's own.
- **`cpu32_in(shape, &mut tables, ..)` and `cpu64_in`** build their twiddle tables in memory the
  caller lends (`table_len32(shape)` or `table_len64(shape)` words) instead of the process's.

### Spectra: a batch of products

`SpectrumPlan` is what a batch of products that share operands runs on: each operand
transformed once on every prime, sums of their products made in the spectrum, and one inverse
each.

```rust
use bigbits_ntt::{Bound, Sign, SpectrumPlan, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    // x y - 2^64 y^2, for x = 3 + 2^64 and y = 5: coefficients 15 and 5 - 25 = -20.
    let (x, y) = ([3u64, 1], [5u64]);
    let plan = SpectrumPlan::cpu64(3, Bound::Signed(140), &Tuning::default())?;
    let mut store = vec![0u64; 3 * plan.spectrum_len()];
    let (xs, rest) = store.split_at_mut(plan.spectrum_len());
    let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
    let mut sum = plan.zeroed(acc);
    sum.mul_add(&sx, &sy);
    sum.mul_add_shifted(&sy, &sy, 64, Sign::Minus); // the shift in bits: 64 is a limb
    let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    assert_eq!((lo, mid, hi), ([15, (-20i64) as u64], [0, u64::MAX], [0, u64::MAX]));
    Ok(())
}
```

- **The plan.** `SpectrumPlan::cpu(len, bound, &tuning)` chooses 30-bit or 60-bit automatically
  from `tuning.wide()` and tier reach (or name `cpu32` / `cpu64` explicitly). A plan is made for
  the coefficients its results span (each prime runs at a size of at least that many) and what
  they are under (`Bound::Terms`, `Bits` or `Signed`), which sets how many primes it takes. A
  signed bound gives 192-bit two's complement. Exported capacity constants (`MAX_LEN32_FIVE`,
  `MAX_LEN32_SIX`, `MAX_LEN64`, `MAX_SIGNED_BITS32`, `MAX_SIGNED_BITS64`) give each tier's limits.
- **Sessions on the pool.** `plan.scope(ops, |scoped| ...)` runs a multi-call session (`ops`
  transform-equivalents) under one rayon pool hand-off when `ops * plan_points` reaches
  `pool_from`/`pool_from64`; outer and scoped spectra share the same plan identity and combine
  freely.
- **What is exact.** Both tiers hold a coefficient to 2^177 either side of zero. A result is exact
  where nothing wraps onto it, which `invert` and `invert_band` assert: `invert_band` reads
  from a coefficient on, as a middle product does.
- **What a spectrum is.** It is lazy and in the stages' order, on each prime at the plan's size
  for it, so only spectra of one plan combine. It lives in storage the caller lends.
  `mul_add_terms` combines several shifted, signed terms in one pass over the sum (keeping it
  and shared operands in cache on the CPU and reading them once per dispatch on a GPU);
  `mul_assign` and `square` take pointwise products of spectra.
- **On lent tables.** `SpectrumPlan::cpu32_in` and `cpu64_in` build the plan's twiddle tables in
  memory the caller lends (`table_len32`/`64`, `spectrum_len32`/`64`, `lens32`/`64`, plus `const
  fn` upper bounds `max_table_len32`/`64` and `max_spectrum_len32`/`64`).
- **On a GPU.** `SpectrumPlan::gpu32` and `gpu64` keep their spectra on the device, each in a
  `DeviceStorage` the caller makes of the plan and holds; every call runs there, and what crosses
  is the limbs each way and a shifted term's small tables. `Spectrum::error()` inspects any
  recorded device fault without consuming the spectrum, and `invert` returns the device's first
  fault in any call that made the spectrum (a CPU plan's is always `Ok`). On an M1 a batch like
  the one above, at 2^20 points, took 24 ms on the device against 79 on one thread and 32 on
  eight.

```rust
use bigbits_ntt::{Bound, NttError, SpectrumPlan, Tuning};

fn main() -> Result<(), NttError> {
    let plan = match SpectrumPlan::gpu64(3, Bound::Bits(70), &Tuning::default()) {
        Ok(plan) => plan,
        Err(NttError::NoDevice) => return Ok(()), // built without `wgpu`, or no GPU here
        Err(other) => return Err(other),
    };
    let (mut xs, mut ys, mut acc) = (plan.device_storage()?, plan.device_storage()?, plan.device_storage()?);
    let (x, y) = (plan.forward(&[3, 1], &mut xs), plan.forward(&[5], &mut ys));
    let mut sum = plan.zeroed(&mut acc);
    sum.mul_add(&x, &y);
    let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    assert_eq!(lo, [15, 5]);
    Ok(())
}
```

## Errors and panics

`NttError` is what a caller cannot know before asking:
- **`TooLarge`:** past a tier's sizes, or a bound its primes cannot hold.
- **`NotASize`:** a cyclic length too few of the tier's primes share.
- **`NoDevice`:** no GPU.
- **`Device`:** the GPU failed (in a build with `std`).
- **`Io`:** a file (in a build with `std`).

A buffer of the wrong length, spectra of two plans, or storage of the wrong kind (host words for a
GPU plan) is the caller's mistake and panics, in release builds too. The calls that can meet a
device's fault return it: `Convolution::mul` and `sqr`, and `SpectrumPlan::invert` and
`invert_band`.

## Features

- **`std`**, on by default: the standard library, and with it the heap and rayon's pool. The
  plans on the process's twiddle tables are its (`Product::new`, `Convolution::cpu32` and
  `cpu64`, `SpectrumPlan::cpu32` and `cpu64`), and so are calls spread over the pool, a spectrum
  in a `&mut Vec<u64>`, and the `Device` and `Io` errors. `wgpu` and `files` turn it on. Without
  it the crate is `no_std` ("Without `std`" below).
- **`wgpu`**: either tier on a GPU through Vulkan, Metal or DX12 ("On a GPU" below). Little-endian
  targets only.
- **`files`**: products and convolutions whose operands, output and scratch are files, each
  mapped so the kernels run on its words, for work past memory. `Product::mul_files(a, b, out,
  scratch, &tuning)` and `sqr_files(a, out, scratch, &tuning)`; `conv.mul_files(x, y, out,
  scratch)` and `sqr_files`, whose output is `lo`, then `mid`, then `hi`. A file is its words,
  little-endian; an output's length is reserved on the disk before it is written, so a full disk
  is an `Io` error; the scratch file is made new at the path given and removed on every exit.
  These calls hold the 60-bit tier's tables short (`leaf_roots64`, below) whatever the tuning;
  a `Convolution` made on lent tables keeps those, whole and in memory.
  Not on WebAssembly or big-endian targets. On an 8 GB M1 a product of 2^26 limbs an operand ran
  this way in 93 s on the CPU and 44 to 51 s on its GPU (`examples/out_of_ram.rs`).

## Memory

The caller lends every buffer a call writes, and the plans say how long. Beside those, the crate
keeps what it builds for the process, and nothing frees it:

- **Twiddle tables**, built on demand and cached: about 80 bytes a limb of the largest operand on
  the 30-bit tier and 96 on the 60-bit tier. Every plan has a form that builds its tables in
  memory you lend instead (`Product::new_in`, `cpu32_in`, `cpu64_in`: "Static callers" below),
  and then the cache is neither read nor grown. `Tuning::with_leaf_roots64(Some(0))` keeps a
  60-bit product's cached tables to about a 64th of that, for 12 to 18% of its time.
- **On a GPU**, the device's own: 8 bytes a point a prime of tables on the 30-bit tier and 16 on
  the 60-bit tier (made on the device, none on the host), and buffers as large as the largest
  product it has run. A 60-bit product too large for the device's memory is split into smaller
  pieces, down to about the square root of its length, with the rows held in the scratch the
  plan asked for.

## Static callers

A caller with no heap, or whose memory is sized when it is compiled, lends the twiddle tables
too. Every level has the form, on both tiers:

| Plan | On lent tables | Their length in words |
|---|---|---|
| `Product` | `Product::new_in(a, b, &mut tables, &tuning)` | `Product::table_len(a, b, &tuning)` |
| `Convolution` | `cpu32_in(shape, &mut tables, &tuning)`, `cpu64_in` | `table_len32(shape)`, `table_len64(shape)` |
| `SpectrumPlan` | `cpu32_in(len, bound, &mut tables, &tuning)`, `cpu64_in` | `table_len32(len, bound)`, `table_len64` |

The plan builds its tables there when it is made and borrows them while it lives. It is `Copy`,
and it takes every length those tables hold (`takes`): one plan made for the longest operands,
in one buffer, multiplies everything up to them, and nothing is built again. Tables are a
plan's own, so lengths it does not take need a plan made for them, in that buffer once the first
is dropped or in another: building one costs 5 to 9% of a product on it at most lengths (17% at
worst, at 17,280 limbs on the 60-bit tier). A call on such
a plan takes nothing from the heap where it stays on the CPU and off the pool: under
`Tuning::preset(1)` (or `Tuning::default()`), which never touches the pool, and with
`device_from` left at `None`, as every preset has it. `tests/no_heap.rs` counts the allocations
of every call on every level, and there are none. A plan with lent tables that the tuning sends
to the pool or to a GPU still runs there, as any other plan, and those allocate. Its tables are
built on the pool too, where the tuning's floor takes the build there (below).

**Every buffer is under a line in the plan's lengths**, at every length, so memory of the form
`K N + E` holds it. A slope counts the words a limb of each of two operands: for operands of at
most N limbs each, a buffer is at most `SLOPE * N + EXTRA` words, and each line is a pair of
constants of the plan's type. (Whatever the lengths, it is at most `SLOPE * L / 2 + EXTRA`, every
slope being even, with L = a + b for a product or a linear convolution, n for a cyclic one and
the plan's length for spectra: 2 N for a product of N-limb operands.)

| Buffer | Constants | AArch64 | x86-64 | WebAssembly |
|---|---|---|---|---|
| a `Product`'s tables, its scratch | `Product::TABLE_SLOPE`, `TABLE_EXTRA`; `SCRATCH_SLOPE`, `SCRATCH_EXTRA` | 16 N + 120 | 16 N + 248 | 18 N + 39 |
| a `Product`'s scratch with the primes in turn | `Product::SCRATCH_TURN_SLOPE`, `SCRATCH_TURN_EXTRA` | 10 N + 59 | 10 N + 123 | 12 N + 10 |
| 30-bit tables, a 30-bit convolution's scratch | `TABLE_SLOPE32`, `TABLE_EXTRA32`; `Convolution::SCRATCH_SLOPE32`, `SCRATCH_EXTRA32` | 16 N + 120 | 16 N + 248 | 18 N + 39 |
| a 30-bit convolution's scratch with the primes in turn | `Convolution::SCRATCH_TURN_SLOPE32`, `SCRATCH_TURN_EXTRA32` | 10 N + 59 | 10 N + 123 | 12 N + 10 |
| a 30-bit spectrum | `SpectrumPlan::SPECTRUM_SLOPE32`, `SPECTRUM_EXTRA32` | 8 N + 60 | 8 N + 124 | 10 N + 20 |
| 60-bit tables, a 60-bit convolution's scratch | `TABLE_SLOPE64`, `TABLE_EXTRA64`; `Convolution::SCRATCH_SLOPE64`, `SCRATCH_EXTRA64` | 14 N + 6 | 14 N + 6 | 14 N + 6 |
| the same scratch with the primes in turn | `Convolution::SCRATCH_TURN_SLOPE64`, `SCRATCH_TURN_EXTRA64` | 10 N + 4 | 10 N + 4 | 10 N + 4 |
| a 60-bit spectrum | `SpectrumPlan::SPECTRUM_SLOPE64`, `SPECTRUM_EXTRA64` | 8 N + 3 | 8 N + 3 | 8 N + 3 |

- **The 30-bit tier's numbers are the target's**, because each prime runs at the cheapest of its
  sizes by the target's cost table, which is often not the least. They are proved against that
  table when the crate is built: a table that breaks them does not compile. A target with no
  table of its own takes AArch64's.
- **The 60-bit tier's hold to 135 2^38 coefficients** (about 3.7 10^13); its sizes are further
  apart past that.
- **The primes run in turn**, sharing one second buffer, where a call does not reach the pool
  (`pool_from` and `pool_from64` are `None` in `Tuning::preset(1)` and `Tuning::default()`), or on
  the 60-bit tier where `turn64` is `Some(0)`. Squaring (`sqr`) needs no second buffer at all on
  direct plans (including every square plan `Product::new(n, n, ..)`), `Convolution`, and normal
  chunked plans (`sqr_scratch_len`, within the spectrum line; always at most `scratch_len`).
- **The lines are the worst case.** A plan says what it really takes (`table_len`, `scratch_len`,
  `sqr_scratch_len`, `spectrum_len`), which is less at most lengths: about 12 N words of tables
  and 7 N words of serial scratch on the 30-bit tier, against the lines' 16 N and 10 N. Tables,
  scratch and spectrum storage may be longer than asked, and so may a product's limbs (its top
  limb then goes in them); a convolution's coefficients are exactly `len`, so slice those.

Where N is a const generic, an array's length cannot be worked out from it, but a count of rows
that does not depend on N can be. So the constants size a buffer as `SLOPE` rows of N words and
`EXTRA` more:

```rust
use bigbits_ntt::{NttError, Product, Tuning};

/// K rows of N words and E more, one after another: K N + E words.
#[repr(C)]
struct Words<const N: usize, const K: usize, const E: usize> {
    rows: [[u64; N]; K],
    extra: [u64; E],
}

impl<const N: usize, const K: usize, const E: usize> Words<N, K, E> {
    const fn new() -> Self {
        Words { rows: [[0; N]; K], extra: [0; E] }
    }

    fn words(&mut self) -> &mut [u64] {
        // SAFETY: `repr(C)` over nothing but `u64`s, so K N + E of them with no padding.
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast(), K * N + E) }
    }
}

/// a b for two N-limb integers, with every buffer on the stack.
fn mul<const N: usize>(a: &[u64; N], b: &[u64; N]) -> Result<[[u64; N]; 2], NttError> {
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_TURN_SLOPE }, { Product::SCRATCH_TURN_EXTRA }>::new();
    let mut out = [[0u64; N]; 2];
    let product = Product::new_in(N, N, tables.words(), &Tuning::preset(1))?;
    product.mul(a, b, out.as_flattened_mut(), scratch.words());
    Ok(out)
}

fn main() -> Result<(), NttError> {
    // (2^128 - 1)^2 = 2^256 - 2^129 + 1.
    assert_eq!(mul(&[u64::MAX; 2], &[u64::MAX; 2])?, [[1, 0], [u64::MAX - 1, u64::MAX]]);
    Ok(())
}
```

Building a plan's tables is part of making it. On one thread of the i7 that is 0.55 ns a point a
prime on the 30-bit tier, 5 to 6% of a convolution there from 2^14 points, and 2.1 to 2.9 ns on
the 60-bit tier, 6 to 10% of one; a plan kept for many calls pays it once. Under a tuning that
uses the pool, a build over the tier's floor is spread over it as a call is, the primes side by
side and the 60-bit tier's tables in pieces: on the i7's presets, with the calls apart, 1.15 to
3.1 times faster on the 60-bit tier and 1.1 to 1.5 on the 30-bit tier, less once the tables are
past the cache (1.3 to 1.8, and at most 1.15), where memory bounds a build.

The pool is rayon's, and so is what it takes from the heap: its threads when it starts, and a
1,520-byte block of its queue every 63 calls handed in from a thread outside it. From one of the
pool's own threads a lent plan's calls took nothing (2,000 products of 2^16 limbs on each tier,
counted over every thread, rayon 1.12). That is a measurement of rayon, not a promise of this
crate's: a caller that must stay off the heap stays off the pool.

## Without `std`

```toml
[dependencies]
bigbits-ntt = { git = "https://github.com/AidanRS5772/bigbits-ntt", rev = "<a commit>", default-features = false }
```

With `default-features = false` the crate is `#![no_std]`: it has no dependency, takes nothing
from a heap, and links into a program with no standard library. All three levels are there, on
twiddle tables the caller lends ("Static callers" above sizes them):

| | Without `std` |
|---|---|
| There | `Product::new_in`; `Convolution::cpu32_in` and `cpu64_in`; `SpectrumPlan::cpu32_in` and `cpu64_in`, their spectra in `&mut [u64]` or `&mut [u64; N]`, and `scope` (runs inline); every static sizing query (`table_len*`, `scratch_len_for`, `lens*`, `spectrum_len*`, `max_*_len*`), constant, and call of a plan (`sqr_scratch_len`, `Spectrum::error`); `Tuning` (including `min_preset_pool_from*` and clamp constants), `Bound`, `NttError` |
| Not there | the plans on the process's tables (`Product::new`, `Convolution::cpu32`/`cpu64`, `SpectrumPlan::cpu`/`cpu32`/`cpu64`: with no heap there is no process's table); `Tuning::preset_for_pool`; a spectrum in a `&mut Vec<u64>`; `NttError::Device` and `Io`; the `wgpu` and `files` features. The `gpu` constructors are there and say `NoDevice` |

- **The plan is what is kept.** Nothing shares tables between plans, so make a plan once, for the
  longest operands, and keep it or copy it: it takes every length its tables hold
  (`product.takes(a, b)`, "A product" above). On a `static` buffer it is a `Product<'static>`,
  which is `Copy`, `Send` and `Sync`.
- **Every call runs where it is made.** There is no pool, so a tuning's thresholds and cuts for
  it change nothing but one length: under a tuning that would take a 60-bit plan to the pool,
  `scratch_len` is the longer one its primes side by side take. `Tuning::preset(1)` (or
  `Tuning::default()`) is the tuning to give.
- **Internal stack footprint.** Even when caller buffers live off the stack, the kernels allocate
  fixed stack scratch:
  - 30-bit CRT (`crt_on`): 5–6 KiB digit buffer (~8 KiB total frame on AArch64) at the presets'
    default `crt_block = 256` (up to 24 KiB buffer / ~26.5 KiB frame at `1024`). 60-bit CRT uses
    < 1 KiB.
  - Plain (`shift == 0`) `Spectrum::mul_add` and unshifted `mul_add_terms` batches: < 1 KiB (zero
    `Twist` tables on the stack).
  - Single shifted term (`mul_add_shifted`): ~9.2 KiB frame (~10.1 KiB peak with `Twist32::init`)
    on 30-bit, ~18.2 KiB (~19.9 KiB peak with `Twist64::init`) on 60-bit.
  - Shifted `mul_add_terms` batches: capped at 4 concurrent 30-bit twists or 2 concurrent 60-bit
    twists (~37–39 KiB peak on either tier).
- **The lanes are the build's, as in any build**: NEON on AArch64 (when `target_feature = "neon"`
  is enabled; scalar otherwise), `simd128` on WebAssembly, and
  on x86-64 AVX2 or AVX-512 compiled in or found by asking the CPU, which needs nothing of `std`.
- **A wrong length panics**, as in any build, so the program brings its `#[panic_handler]`.
- **The same words.** `tests/no_std.rs` runs every level on both tiers against the crate built
  without `std` and holds every word it writes, by a digest, to the build with it; a `no_std`
  static library with its own panic handler links against it.

Not run: a target with no operating system. AArch64 softfloat targets without NEON
(`-C target-feature=-neon`) compile on the scalar backend. `x86_64-unknown-none` has no SSE unless
the build turns it on; AVX2 there is `-C target-feature=+avx2`.

## The primes

The primes are the crate's own: a caller never names one, and none is exported.

- **A pool of eight primes** between 2^29 and 2^30, so four times a prime fits a 32-bit lane:

  | | p | p − 1 |
  |---|---|---|
  | `P1` | 754974721 | 2^24 · 3^2 · 5 |
  | `P2` | 880803841 | 7 · 2^23 · 3 · 5 |
  | `P3` | 943718401 | 2^22 · 3^2 · 5^2 |
  | `P4` | 802160641 | 17 · 2^20 · 3^2 · 5 |
  | `P5` | 975175681 | 31 · 2^21 · 3 · 5 |
  | `P6` | 1005060097 | 71 · 2^19 · 3^3 |
  | `P7` | 924844033 | 49 · 2^21 · 3^2 |
  | `P8` | 962592769 | 17 · 2^21 · 3^3 |

  - A product runs on five or six of them, each at the cheapest of its sizes of 1, 3, 5, 9, 15
    or 27 times a power of two (by measured cost, which is often not the least size).
  - Eight is the fewest that give every product up to 2^23 coefficients that many transforms,
    each close to the cheapest size there is: `examples/pool_search.rs` searches every candidate
    and proves no seven do.
- **Three 60-bit primes**, `Q1`, `Q2`, `Q3`: 4725·{63, 73, 89}·2^41 + 1, all at one size, with
  whole 64-bit limbs as coefficients.
  - Their sizes are 1, 3, 5, 7, 9, 15, 21, 25, 27, 45 or 135 times a power of two, to 135 2^41
    points.
  - It is slower than the pool up to a few million limbs an operand and faster at the top of the
    pool's reach. On an M1 they cross near 2^23 limbs on one thread and near 2^22 on eight; on
    the i7 they are level at 2^23 on one thread, and the 60-bit tier takes a product from 2^23
    limbs on two threads, 2^22 on four and 2^21 on six and twelve. `Tuning::wide` is where a
    product changes tier.

`docs/design/cpu.md` is how both tiers work and why they were built that way.

## Targets

The 30-bit kernels are NEON on AArch64, WebAssembly's SIMD with `simd128`, and AVX-512 or AVX2 on
x86-64, all to the same words. The form is the build's, chosen at compile time: build with
`RUSTFLAGS="-C target-cpu=native"` (or `-C target-feature=+avx2`) to fix AVX2 or AVX-512 in; a
generic x86-64 build asks the CPU and takes the widest it has; one lane at a time elsewhere. The
60-bit tier runs a word at a time on AArch64 (NEON has no 64-bit multiply) and in 64-bit lanes on
x86-64 and WebAssembly.

Two machines have been timed: an Apple M1, whose presets and cost table AArch64 takes, and an
Intel Core i7-8750H (AVX2, six cores and twelve threads), whose x86-64 takes. AVX-512 has not run
at all; an AVX-512 machine runs the i7's presets, in its wider lanes.

## Tuning

Every number in the crate that changes speed and nothing else, and that differs from one
machine to another, is a field of `Tuning`, which each call takes. Nothing has to be set: `Tuning::preset(threads)` is what this target has
measured for a pool of that many threads, the row for the greatest thread count measured at
or under the one asked for (`threads <= 1`, including `0`, selects the one-thread serial preset;
use `Tuning::preset_for_pool()` to match the active rayon pool). `Tuning::min_preset_pool_from()`
and `min_preset_pool_from64()` give the lowest multi-thread pool floors across this target's
presets, and `TRIP_MIN`, `CUT_MIN`, `LOAD_TOP_FROM_MIN`, `LINE_RANGE` and `DEVICE_GROUP_RANGE`
export the public setter clamp bounds. A preset is right on any machine and tuned on the one it was
measured on.

```rust
use bigbits_ntt::{Cut, Tuning};

// This pool's preset, then two fields of our own.
let tuning = Tuning::preset_for_pool()
    .with_pool_from(Some(1 << 18))
    .with_cut_light(Cut { least: 1 << 13, count: 2 });
// No preset sends a product to a GPU, and one thread's (or `preset(0)`) never touches the pool.
assert_eq!((tuning.device_from(), Tuning::preset(0).pool_from()), (None, None));
// By name, for a tuner or a tuning kept as text.
let tuning = tuning.with_named("trip", Some(1 << 20)).unwrap();
println!("{tuning:?}"); // the preset it comes from and the calls that change it
```

A field is changed through its setter (`with_<field>`), which brings what it is given into
the field's range, so every tuning there can be gives the same results: the kernels under a
tuning do not check, and a field is not public for that reason. Each field's range is in its
rustdoc.

**A field that says from what size something is done, or the most of something, is an
`Option<usize>`: `None` is never (or no limit), `Some(0)` always.** Eleven of the fifteen are:
every one in the table but `cut_light`, `line`, `device_group` and `device_native64`. By name
(`with_named`, `named`) those take and give `None` too, and a plain number refuses it.

| Fields | What they are |
|---|---|
| `pool_from` | The work from which a call runs on rayon's pool, in the points its transforms go over (a transform of n points is n, a convolution 3 n, a square 2 n, a 30-bit product its primes' convolutions plus 3/8 of a forward transform for its multi-prime CRT pass, a spectrum's term a fraction of its primes' points, a plan's tables built in lent memory a fraction of their roots). Past the floor, active worker count graduates with `work / floor` up to the pool width. `None`, which the one-thread preset has: never. |
| `pool_from64` | The same for the 60-bit tier's calls, in its points. A 60-bit point is about three times the work, so this is the lower of the two. |
| `split_from` | In a call that is on the pool, the points from which a block of one transform is split into pieces that run side by side. (Whole transforms need no number: on the pool a product's primes run side by side, and so do a convolution's two forward transforms.) |
| `wide` | Coefficients from which a `Product` takes the 60-bit tier where the pool of 30-bit primes would also reach (`None`: only past its reach). Its tables are twice the pool's. |
| `trip` | The least block of the 60-bit core whose pass and the passes under it are one trip over it. It pays on a wide pool, where a pass waits on memory: the x86-64 presets from four threads have it, the M1's none. |
| `cut_light` | How a load or a pointwise product is cut into stretches for the pool (`Cut`: the points of a stretch, the fewest stretches a pass), and a 60-bit plan's tables as they are built in lent memory there. |
| `load_top_from` | Points from which a 30-bit convolution's load joins its first layer (`None`: never). |
| `line` | The bytes of a cache line, how far apart a spectrum's reordering into frequency order asks ahead. Only the crate's own tools reorder. |
| `turn64` | Points a prime from which a 60-bit product's primes run in turn on the pool, sharing one buffer for the second operand: its scratch is then 4 words a point where it is 6. Off the pool they always run in turn. For a caller short of memory; `None` in every preset. |
| `leaf_roots64` | Points of a 60-bit product's core from which its leaves make their own roots, so that its tables hold only the layers above them: about a 64th of their memory, for 12 to 18% of the time. For a caller short of memory; `None` in every preset. |
| `device_from`, `device_group` | Built with `wgpu`: the coefficients from which a `Product` runs on a GPU (`None`, which every preset has: never), and the threads of a workgroup of the 30-bit tier there. |
| `device_wide`, `device_native64` | The 60-bit tier on a GPU: the coefficients from which a product on the device takes that tier where the 30-bit one also reaches (`None` in every preset: only past its reach), and whether it holds a word as one of the device's 64-bit integers or as two 32-bit ones. |
| `device_memory64` | The most bytes a 60-bit product may hold on a GPU: past it, one prime's tables at a time, then rows out of core in the scratch. `None`: what the device has. |

Everything else the crate's speed turns on (its leaves and tiles, how its other passes are cut,
the CRT's block, when the radix-5 stage asks ahead, the GPU's other shapes) measured the same on
both machines timed, an Apple M1 and an Intel i7, and is the crate's own: no setter, the same in
every preset of a width.

**The crate is on one thread unless you say otherwise, call by call.** `Tuning::preset(1)`
never touches rayon's pool. A wider preset uses it for a call with at least `pool_from` of
work and for nothing smaller, and that threshold is high on purpose: about a hundred
microseconds of work. Which preset to pass is yours to decide, because it turns on what the
crate cannot see:

- **Whether your own threads are already busy.** If you run several products side by side
  yourself, the pool is full and a split inside one of them gains nothing (measured: within
  3% either way). Pass `preset(1)` there, or leave the wider preset: it costs little.
- **Whether the pool is awake.** A split near break-even is a gain when the pool's other
  threads are awake and a loss when they have gone to sleep, which they do within a few
  dozen microseconds of your doing something else. With 200 microseconds between calls, a
  4,096-point convolution split across two threads took 1.39 times its time on one. So the
  crate does not split there at all: `pool_from` sits where a call gains either way, and
  smaller work is spread by running your own calls side by side.
- **Whether there is anything wider than this call.** For one large product there is not,
  and the splits inside it are something only the crate can do: with a prime's convolution
  a task, which is all a caller can arrange, a large product gains 2.0 to 2.9 times on four
  threads where the crate gains 2.6 to 3.5.

A call over `pool_from` made from a thread that is not one of rayon's is taken to the pool
whole, once; made from one of the pool's threads (inside a `rayon::scope`, a parallel
iterator, a `join`) it runs where it is, and its splits are taken by whatever threads are
idle. The crate finds out which; you pass the same tuning either way.

Two things about the pool are yours and are worth more than any field of a tuning:

- **How wide it is, where the cores are not alike.** A piece of a call that a slow core
  takes holds up everything that waits on it. On an M1 (four fast cores and four slow) the
  same tuning on a pool of eight threads is slower than on a pool of four from the floor
  to about half a million points: a convolution of 65,536 points takes 0.52 of its time on
  one thread on eight and 0.33 on four, and from a million points eight are level or a few
  percent ahead. If your work is mostly under that, make the pool the fast cores'
  (`rayon::ThreadPoolBuilder::num_threads`) and pass that width's preset.
- **Whether your calling thread is one of the pool's.** From outside, each call over the
  floor is handed to the pool and waited for: 5 to 37 microseconds a call on that machine,
  which is a tenth to a third of a call near the floor. A thread that is a member
  (`ThreadPoolBuilder::use_current_thread`, or any call made from inside a task) runs the
  call where it is.

The M1's rows put `pool_from` at 36,864 on two threads, 49,152 on four and 96,000 on eight (a
single-prime convolution of 12,288, 16,384 and 32,768 points, or a 30-bit product square from 4,096
limbs on eight threads), and `pool_from64` at 19,200, 27,648 and 64,512. From that floor a
convolution takes 0.72 to 0.79 of its time on one thread with the calls back to back and 0.89 to
0.96 with 200 microseconds between them; from 262,144 points it gains 1.8 to 1.9 times on two
threads, 3.2 to 3.5 on four and 3.2 to 3.8 on eight, and a product of 32,768 limbs an operand 1.9,
3.3 and 3.3 times. Nothing a plan does reads slower than on one thread in any way of calling.

The i7's rows (x86-64) put `pool_from` at 73,728 on two, four and twelve threads and 61,440 on six
(a single-prime 30-bit convolution of 24,576 and 20,480 points, about 300 to 350 microseconds on
one thread at base clock), and `pool_from64` at 25,920 on two, four and six threads and 30,720 on
twelve. Just over that floor a convolution takes 0.47 to 0.72 of its time on one thread with the
calls back to back and 0.65 to 1.00 with 200 microseconds between them; from 262,144 points it gains
1.8 times on two threads, 3.1 to 3.4 on four, 4.0 to 4.3 on six and 4.5 to 4.9 on twelve (up to 5.6
times on 60-bit), and a product of 32,768 limbs an operand 1.8, 3.1 to 3.4, 3.7 to 4.3 and 4.6 to
5.0 times.

To measure a machine, the tuner times each field's values in pairs taken in turn and prints
the tuning as the calls that make it:

```bash
cargo run --release --example tune                   # the pool's three fields and the tier boundary
cargo run --release --example tune -- --all          # every field
cargo run --release --example tune -- --all --threads 1,2,4,8 --rows   # a preset's rows
cargo run --release --example tune -- --compare "pool_from=65536" "" --pause 200   # two tunings
```

Two things a target fixes are no part of a tuning, because one is a table and the other
changes arithmetic: what a convolution costs at each size (by which sizes are chosen), and
how a word is brought under 2p on the 60-bit tier.

## On a GPU

Built with the `wgpu` feature, a product of either tier can run on a GPU, whole: every
prime's convolution and the CRT on the device, through Vulkan, Metal or DX12. **You opt in,
call by call, with `Tuning::with_device_from`**: every preset has it at `None`, never, so no
product goes there (or allocates what a device needs) unless you say. From that
many coefficients a `Product` takes the device, whichever tier it would take on the CPU.
On the device it runs the pool of 30-bit primes where that has sizes, and the three 60-bit
primes past the pool's reach (or from `with_device_wide`). Where there is no device or it fails
(an error, a lost device), the product runs on the CPU. The limbs are the same either way, and
so is the scratch it asks for: the device carries its coefficients into the product's own limbs.

That is a `Product`'s way, which hides the device. A `Convolution` made by `gpu32` or `gpu64`
runs there or not at all: no device is `NoDevice` when the plan is made, and a device that fails
is the call's `Device` error. A `SpectrumPlan` made by `gpu32` or `gpu64` keeps its spectra on
the device ("Spectra" above).

```rust
use bigbits_ntt::Tuning;

// A caller on one thread: the device from operands of about 24,576 limbs, where an M1's GPU
// measured faster than one of its cores.
let tuning = Tuning::preset(1).with_device_from(Some(49_151));
```

On an M1, through Metal:

- **Against one thread** the GPU is faster from about 24,576 limbs an operand, which is the
  value above. From 262,144 limbs it takes about a quarter of the time: 19.5 ms for a product
  of 2^20 limbs an operand, against 86.
- **Against all eight cores (intermittent calls)** it is faster from about 393,216 limbs an operand
  (`with_device_from(Some(786_431))`), where Metal DVFS ramp-up after idle pauses is amortized,
  taking 13 to 35% less time from there to 4M limbs; under that the cores are the faster.
- **Against all eight cores (sustained batches)** once the GPU stays hot (81–92% device
  utilization without idle gaps), it crosses earlier, at about 131,072 to 196,608 limbs an operand
  (`with_device_from(Some(262_143))` to `Some(393_215)`), taking 20 to 38% less time at 262K to
  1M limbs.
- **The 60-bit tier on the device** takes a fifth of one thread's time on that tier, and 0.63
  to 0.76 of all eight cores' from 262,144 limbs an operand.

`cargo run --release --features wgpu --example tune -- --only device --threads 1,8` measures a
machine's crossover and the device's other fields. `docs/design/gpu.md` is how the path works
and what it measured.

## Not done

- Nothing has been timed on a discrete GPU, and AVX-512 has never run.
- On a GPU: a spectrum past the device's memory (it is a `Device` error from `device_storage`),
  and lent tables (the device makes and keeps its own, so a GPU call allocates).
- A short form of the 60-bit tier's lent tables (what `leaf_roots64` is to the cached ones): a
  lent plan's are whole, 48 bytes a point.
- The build without `std` has run only where `std` exists: no target with no operating system
  has been built ("Without `std`" above).
- A CUDA backend is planned and not built (`docs/plans/cubecl.md`, `docs/plans/cuda.md`).
- A single-prime level (one prime's transform or convolution, on primes a caller chooses) was
  built and removed: on the crate's own primes it had little use.

`docs/plans/open.md` is the whole list.

## Using it

It is not on crates.io, so name a commit of this repository:

```toml
[dependencies]
bigbits-ntt = { git = "https://github.com/AidanRS5772/bigbits-ntt", rev = "<a commit>" }
```

It depends on `rayon` alone (with `wgpu` on `wgpu` and `pollster`, with `files` on `memmap2` and
`libc`; without `std`, on nothing), and is developed on Rust 1.95. The primes' constants (a generator, its roots of unity)
are worked out at compile time.

## Building and testing

```bash
cargo build
cargo test
cargo test --release
cargo test --no-default-features --test no_std  # the crate without `std`, held to the build with it
cargo test --features files                   # the calls on files
cargo test --features wgpu                    # the GPU path; its tests say if there is no device
cargo test --doc                              # the rustdoc examples and this README's
cargo run --example api_tour                  # every public name, each used once and checked
cargo bench --bench ntt                       # against the 63-bit crate this replaced
cargo run --release --example pool_search     # how the pool was chosen
```

For WebAssembly, build with `RUSTFLAGS="-C target-feature=+simd128"` for the SIMD kernels and
give cargo a WASI runtime to run the tests under (`scripts/wasi-run.mjs` uses Node's):

```bash
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```

The benchmark's other side is this repository at an earlier commit, fetched as a dev-dependency,
so its first build needs the network.

## Documents

`docs/README.md` lists them all.

- `docs/design/`: how the crate works and why (`cpu.md`, `gpu.md`), and how it got here
  (`history.md`: the decisions, and what was tried and dropped).
- `docs/guides/`: working on the code: testing, measuring, tuning.
- `docs/plans/`: work not done: moving BigBits over, x86-64's presets and cost table, the GPU
  kernels on CubeCL, a CUDA backend, and the smaller gaps (`open.md`).
- `CLAUDE.md`: the guide to working on the code, in short.
