# bigbits-ntt

Number-theoretic transforms modulo a pool of primes under 2^30, in SIMD lanes, with the CRT that
turns their residues back into integers. It is the transform core of BigBits, a big-integer
library, split out as a crate of its own.

**Status: early and unstable.** This branch replaces the crate's three 63-bit primes with the
30-bit design in `docs/ntt-30bit-simd.md`. Every signature here should be expected to change,
and BigBits does not build against it yet. It is not on crates.io.

## What is in it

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

  A product runs on five or six of them. They are the fewest that give every product up to
  2^23 coefficients (two operands of 32 MB) that many transforms, each costing within a
  quarter of the cheapest size of 1, 3, 5, 9 or 15 times a power of two: `examples/pool_search.rs`
  finds them and proves no seven do. `P6` and `P8` also run 27 times a power of two, where it is
  the cheapest.
- **Transforms of 1, 3, 5, 9, 15 or 27 times a power of two points** (`ntt32`): radix 3 and 5 as the
  outer stages (up to three of them), a power-of-two core under them, all in place and with no scratch. Multiplying
  by a twiddle is Shoup's method (one high multiply), or on AArch64 a rounded form of it that
  NEON has an instruction for, and the butterflies are Harvey's lazy ones, which keep values
  under 4p and correct once where full reduction corrects three times. A caller's transform
  takes residues and leaves residues, and backward is the inverse; the lazy networks under
  it are what a convolution runs.
- **SIMD kernels**: NEON on AArch64, AVX-512 or AVX2 on x86-64 where the CPU has them (asked
  at run time), WebAssembly's SIMD where the module is built with `simd128`, and one lane at a
  time anywhere else. `ntt_lanes()` says which. They are one set of kernels written over a
  small vector trait, and every form gives the same values to the bit. The AVX-512 form has
  not been run yet: no machine it was written on has it.
- **Twiddle tables**, either built in a buffer the caller lends (`SliceNTTTwidles`) or kept
  for the process and shared by its threads (`dyn_ntt_table32`). One table serves both
  directions.
- **Cyclic convolutions** mod one prime: `ntt_convolution32` of two sequences, and
  `ntt_sqr_convolution32` of one with itself on a single forward transform.
- **Size and prime selection** (`ntt_sizes32`), by measured cost: each prime at the cheapest of
  its sizes for a product, which is often not the least, and the five or six primes that
  hold a coefficient and cost the least together.
- **The CRT** (`CRT32`, `ScaledCrt32`): a coefficient's five or six residues to its three limbs, in
  lanes, with each transform's scale folded into the constants.

## Past the pool's reach: the 60-bit tier

The pool's guarantee stops at 2^23 coefficients. Past that a product runs on three primes
under 2^60 (`Q1`, `Q2`, `Q3`), with whole 64-bit limbs as coefficients and all three at one
size. All three have 4725 2^41 (3^3 5^2 7 2^41) in p - 1, and the tier's sizes are 1, 3, 5, 7,
9, 15, 21, 25, 27, 45 or 135 times a power of two: the pool's, 7 2^k, whose radix-7 stage is
the outermost and is eight multiplies for seven points, and composites that run those radices
in turn, the largest prime first (two radix-3 stages in turn can share one pass over the
buffer, `Tuning::with_trip9`). On an M1 a product that just fits 7 2^k is 4 to 6% faster
there than at the power of two above on one thread (from 57,000 limbs an operand), and 7 to
17% on four and eight threads from half a million; one that just fits 25 2^k or 21 2^k is 4
to 15% faster than at the size above it on one thread and on the pool (25 2^k from 200,000
limbs under the eight-thread preset); 27 2^k 1 to 3% on one thread and 2 to 8% on the pool
from about 220,000 limbs; and 45 2^k and 135 2^k are level on one thread and up to 4 to 11%
faster on four and eight threads from about a million limbs. It runs a word at a time on AArch64 (NEON has no 64-bit multiply) and in vectors of
64-bit lanes with AVX2, AVX-512 or WebAssembly's SIMD. It is slower than the pool up to a few
million limbs an operand and faster at the top of the pool's reach (on an M1 they cross near
2^23 limbs on one thread and near 2^22 on eight); `ntt_product` takes the pool wherever it has
sizes all the same. Its items are the same ones suffixed `64`:

`ntt_size64(n, terms)` gives the size, the least of those at or above n, or
`Err(NttTooLarge)` where no size reaches n (the longest is 135 2^41 points) or a coefficient
has more terms than the three primes hold (`NTT_MAX_TERMS64`, about 2^50.3). The example below
runs a product on either tier.

A convolution leaves each coefficient times n over 2^64, anywhere in [0, 16p);
`CRT64::scaled` undoes both. The tables are the process's (two words a root, about 2n words a
prime). The design
and what was measured are in `docs/ntt-60bit.md`.

## How it is called

- **It takes no memory of its own** beyond the process's twiddle cache. The caller passes
  every buffer: a transform of n points is n `u32`s, a convolution takes a second buffer of
  the same, and a lent twiddle table is n `u64`s. Buffers are written before they are read, so
  they need not be zeroed.
- **Threads are the caller's choice, call by call, and so is every number that only changes
  speed.** Each call takes a `Tuning`. Under `Tuning::preset(1)` the crate is on one thread
  and never touches rayon's pool: pass that wherever your own threads are already at work.
  Under a wider preset a call with enough work (`pool_from`, or `pool_from64` for the
  60-bit tier's own calls: about a hundred microseconds of it) runs on the pool, split as
  far down as `split_from`: pass that where the call is the widest thing running. The rest of a tuning is how a pass is cut for the pool, where a
  product changes tier, and the sizes the kernels go by. See "Tuning" below.
- **Operands are plain `u64` limbs** of any value; they are reduced mod each prime on the way in.
- **A convolution leaves each coefficient times the transform's length, over 2^32, anywhere in
  [0, 4p).** The CRT takes that scale off and brings the value into range.
- **A transform on its own keeps the usual contract** (`ntt32`, `ntt64`): residues under p in,
  residues under p out, and backward after forward is the input, the 1/n included. Forward
  leaves the sums of x[j] w^(j k), for the root w = `ntt_root32::<P>(n)`, in the order its
  stages make, which backward takes back. That is all pointwise work needs.
- **The frequencies' own order is asked for**, in one of two ways. `NttSpectrum::new(&buf)[k]`
  reads the sum for frequency k where it lies, moving nothing: about a nanosecond a read.
  `ntt_natural_order` moves the whole spectrum there, in place, so that slot k holds
  frequency k, and `ntt_transform_order` puts it back for a backward transform. That is a
  fifth to two thirds of a transform on the pool's primes, which is why a transform does
  not do it unasked.
- **A convolution pays for none of this.** It runs the lazy transforms underneath, whose scale
  and order it makes up for in its load and its CRT.
- **A prime is a type** (`P1` to `P8`, each an `NTTPrime32`), and a product picks its primes at
  run time by their place in the pool. `with_ntt_prime` goes from one to the other: it calls an
  `NTTPrimeFn` with the type of the prime at an index.
- **Past 2^23 coefficients** `ntt_sizes32` still answers while enough primes have a size, at more
  cost, and returns `None` once they do not.

It is not a big-integer multiplier: nothing here carries from one coefficient into the next.
That, the scratch and the choice of thresholds are BigBits' side. Nor is it a transform over a
modulus of your choosing: the pool is fixed.

## Example

A whole product is one call, and it is the one call that chooses its tier: the pool of 30-bit
primes where that reaches, the three 60-bit primes past it. The caller lends the scratch and
sums the result's three limbs a coefficient into the product.

```rust
use bigbits_ntt::{ntt_product, ntt_product_scratch_len, NttTooLarge, Tuning};

fn main() -> Result<(), NttTooLarge> {
    let a = [3, u64::MAX, 7];
    let b = [u64::MAX, 2, 5, 11];
    let len = a.len() + b.len() - 1;
    // This call is all the program does, so it may use the pool: what this target has
    // measured for one this wide. `Tuning::preset(1)` never touches the pool.
    let tuning = Tuning::preset(rayon::current_num_threads());

    // Each coefficient of a times b as three limbs. The crate picks the tier: the pool of
    // 30-bit primes where it reaches, the three 60-bit primes past it (or from where the
    // tuning says, `Tuning::wide`).
    let mut scratch = vec![0u64; ntt_product_scratch_len(a.len(), b.len(), &tuning)?];
    let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
    ntt_product(&a, Some(&b), &mut lo, &mut mid, &mut hi, &mut scratch, &tuning)?;
    for k in 0..len {
        println!("c[{k}] = {:#x} {:016x} {:016x}", hi[k], mid[k], lo[k]);
    }

    // The product's own limbs are those summed a limb apart, which is the caller's to do.
    let mut product = vec![0u64; len + 2];
    let mut carry = 0u128;
    for k in 0..len + 2 {
        let at = |limbs: &[u64], back: usize| k.checked_sub(back).and_then(|i| limbs.get(i)).copied().unwrap_or(0);
        carry += at(&lo, 0) as u128 + at(&mid, 1) as u128 + at(&hi, 2) as u128;
        product[k] = carry as u64;
        carry >>= 64;
    }
    println!("a b = {product:x?}");

    // A product too large for either tier is an error, not a panic.
    println!("{:?}", ntt_product_scratch_len(1 << 60, 1 << 60, &Tuning::preset(1)));
    Ok(())
}
```

It prints the six coefficients, the first as `c[0] = 0x0 0000000000000002 fffffffffffffffd`
(3 times 2^64 - 1), then the product `[fffffffffffffffd, 9, 4, 34, 1d, 58, 0, 0]`, then the
error for the product that is too large. A product with enough work for the pool
(`Tuning::pool_from`) runs its primes' convolutions side by side there.

## The tiers' own calls

Everything under a product is a tier's own, and carries its tier in its name: `...32` on the
pool, `...64` on the 60-bit primes. A caller that wants its own buffers, tables or threading
drives a tier itself. `ntt_sizes32` returns `Err(NttTooLarge)` for a product past the pool's
reach, which is how to tell which tier a product is for. This is what `ntt_product` does:

```rust
use bigbits_ntt::*;

// One thread: the preset that splits nothing.
const TUNING: Tuning = Tuning::preset(1);

// One prime's cyclic convolution of a and b at n points. A product picks its primes at run
// time, by their place in the pool, and `with_ntt_prime` calls this with the prime's type.
struct Residues<'a> {
    a: &'a [u64],
    b: &'a [u64],
    n: usize,
}

impl NTTPrimeFn for Residues<'_> {
    type Out = Vec<u32>;
    fn call<P: NTTPrime32>(self) -> Vec<u32> {
        let tw = dyn_ntt_table32::<P>(self.n);
        let (mut res, mut second) = (vec![0u32; self.n], vec![0u32; self.n]);
        ntt_convolution32::<P>(self.a, self.b, &mut res, &tw, &mut second, &TUNING);
        res
    }
}

type Limbs = (Vec<u64>, Vec<u64>, Vec<u64>);

// On the pool of 30-bit primes: five or six of them, each at a size of its own.
fn product32(a: &[u64], b: &[u64], sizes: &NttSizes) -> Limbs {
    let len = a.len() + b.len() - 1;
    let res: Vec<Vec<u32>> = sizes
        .primes()
        .iter()
        .zip(sizes.sizes())
        .map(|(&prime, &n)| with_ntt_prime(prime, Residues { a, b, n }))
        .collect();
    let res: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT32.scaled(sizes).crt(&res, &mut lo, &mut mid, &mut hi, &TUNING);
    (lo, mid, hi)
}

// On the three 60-bit primes, all at the one size n.
fn product64(a: &[u64], b: &[u64], n: usize) -> Limbs {
    let len = a.len() + b.len() - 1;
    let (mut r1, mut r2, mut r3) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
    let mut second = vec![0u64; n];
    ntt_convolution64::<Q1>(a, b, &mut r1, &dyn_ntt_table64(n), &mut second, &TUNING);
    ntt_convolution64::<Q2>(a, b, &mut r2, &dyn_ntt_table64(n), &mut second, &TUNING);
    ntt_convolution64::<Q3>(a, b, &mut r3, &dyn_ntt_table64(n), &mut second, &TUNING);
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT64.scaled(n).crt([&r1, &r2, &r3], &mut lo, &mut mid, &mut hi, &TUNING);
    (lo, mid, hi)
}

// Each coefficient of a times b as three limbs. The pool where it reaches, the 60-bit tier
// past it, and that tier's error for what is past both.
fn product(a: &[u64], b: &[u64]) -> Result<Limbs, NttTooLarge> {
    let (len, terms) = (a.len() + b.len() - 1, a.len().min(b.len()));
    match ntt_sizes32(len, terms) {
        Ok(sizes) => Ok(product32(a, b, &sizes)),
        Err(_) => Ok(product64(a, b, ntt_size64(len, terms)?)),
    }
}

fn main() {
    let a = [3, u64::MAX, 7];
    let b = [u64::MAX, 2, 5, 11];
    let (lo, mid, hi) = product(&a, &b).unwrap();
    for k in 0..lo.len() {
        println!("c[{k}] = {:#x} {:016x} {:016x}", hi[k], mid[k], lo[k]);
    }
    // The same on the other tier, to the same limbs.
    let n = ntt_size64(a.len() + b.len() - 1, a.len()).unwrap();
    println!("the 60-bit tier agrees: {}", product64(&a, &b, n) == (lo, mid, hi));
    // What a request too large for the pool gets.
    println!("{:?}", ntt_sizes32(20_000_000, 1000));
    println!("{}", ntt_sizes32(20_000_000, 1000).unwrap_err());
    println!("{:?}", ntt_size64(20_000_000, 1000));
}
```

On the pool a caller can also lend the tables' memory instead of using the process's cache
(`SliceNTTTwidles::build` over n limbs of its own scratch).

## A transform on its own

`ntt32` and `ntt64` are transforms as a caller expects them: residues both ways, and a
backward transform that undoes the forward one. The spectrum is in the order the stages
leave. A caller who reads it either looks a frequency up where it lies (`NttSpectrum`) or
has it all put in the frequencies' own order (`ntt_natural_order`).

```rust
use bigbits_ntt::*;

fn main() {
    let (n, p) = (12, P1::P as u64); // 3 times 2^2 points: one of P1's sizes
    let x: Vec<u32> = (1..=n as u32).collect();
    let tw = dyn_ntt_table32::<P1>(n);
    let tuning = Tuning::preset(1); // one thread

    // Forward, a pointwise step, and back: the spectrum's order does not matter here.
    let mut buf = x.clone();
    ntt32::<P1, NTTForward>(&mut buf, &tw, &tuning);
    let spectrum = buf.clone();
    ntt32::<P1, NTTBackward>(&mut buf, &tw, &tuning);
    assert_eq!(buf, x); // backward is the inverse, 1 / n and all

    // To read some of the spectrum, look a frequency up where it lies: read[k] is the sum of
    // x[j] w^(j k), for the root w that `ntt_root32` gives, and nothing is moved.
    let read = NttSpectrum::new(&spectrum);
    // To have all of it in order, put it there: natural[k] is then the same sum.
    let mut natural = spectrum.clone();
    ntt_natural_order(&mut natural, &tuning);
    let w = ntt_root32::<P1>(n) as u64;
    let mut wk = 1; // w^k
    for k in 0..n {
        let (mut sum, mut pow) = (0, 1); // pow runs over w^(j k)
        for j in 0..n {
            sum = (sum + x[j] as u64 * pow) % p;
            pow = pow * wk % p;
        }
        assert_eq!(read[k] as u64, sum);
        assert_eq!(natural[k] as u64, sum);
        wk = wk * w % p;
    }

    // And back to the order a transform takes.
    ntt_transform_order(&mut natural, &tuning);
    assert_eq!(natural, spectrum);

    // The same on a prime of the 60-bit tier.
    let y: Vec<u64> = (1..=n as u64).collect();
    let tw = dyn_ntt_table64::<Q1>(n);
    let mut buf = y.clone();
    ntt64::<Q1, NTTForward>(&mut buf, &tw, &tuning);
    assert_eq!(buf[0], y.iter().sum::<u64>()); // frequency 0 is at slot 0 in either order
    ntt64::<Q1, NTTBackward>(&mut buf, &tw, &tuning);
    assert_eq!(buf, y);
    println!("backward after forward gives the input back, on both tiers");
}
```

What each costs, on an M1 and one thread. The residues and the inverse are one pass after a
transform; against the lazy transform alone:

| | 4,096 points | 2^20 | 2^24 |
|---|---:|---:|---:|
| `ntt32` forward | +9% | +5% | +6 to 12% |
| `ntt32` backward | +16% | +9% | +6% |
| `ntt64` forward | +9% | +6% | +5% |
| `ntt64` backward | +15% | +9% | +7% |

(More of a short one: 11 to 24% at 64 points.) The frequencies' order is a pass of moves that
no vector helps; as a share of the forward transform before it:

| `ntt_natural_order` | 64 points | 4,096 | 3 · 2^10 | 2^20 | 15 · 2^16 | 2^24 |
|---|---:|---:|---:|---:|---:|---:|
| after `ntt32` | 47% | 24% | 62% | 19% | 50% | 23% |
| after `ntt64` | 14% | 8% | 21% | 10% | 24% | 13% |

`ntt_transform_order` costs the same. A size with an odd part costs more, as its blocks have
to be laid a frequency apart as well.

A read through `NttSpectrum` is 0.9 to 1.0 ns to 2^20 points (6 ns at 2^24, where each one
misses the cache), against 0.3 to 0.7 ns a point for the reordering. So it is the cheaper
way to anything under a third or so of a spectrum, and the reordering the cheaper way to all
of it. A caller that only multiplies should call a convolution, which does without any of
this.

## Tuning

Every number in the crate that changes speed and nothing else is a field of `Tuning`, which
each call takes. Nothing has to be set: `Tuning::preset(threads)` is what this target has
measured for a pool of that many threads, the row for the greatest thread count measured at
or under the one asked for. So far that is an Apple M1's, for aarch64; x86-64 and every other
target take the M1's rows until they have been measured themselves (`docs/tuning-x86.md`). A
preset is right on any machine and tuned on the one it was measured on.

```rust
use bigbits_ntt::{Cut, Tuning};

// This pool's preset, then two fields of our own.
let tuning = Tuning::preset(rayon::current_num_threads())
    .with_pool_from(1 << 18)
    .with_cut_core(Cut { least: 1 << 13, count: 2 });
// By name, for a tuner or a tuning kept as text.
let tuning = tuning.with_named("leaf64", 1 << 10).unwrap();
println!("{tuning:?}"); // the calls that make it, from the one-thread preset
```

A field is changed through its setter (`with_<field>`), which brings what it is given into
the field's range, so every tuning there can be gives the same results: the kernels under a
tuning do not check, and a field is not public for that reason.

| Fields | What they are |
|---|---|
| `pool_from` | The work from which a call runs on rayon's pool, in the points its transforms go over (a transform of n points is n, a convolution 3 n, a square 2 n, a product its primes' convolutions together, and a spectrum's reordering what a transform of as long would be: three eighths of its points for a power of two, three quarters for any other size). `usize::MAX`, which the one-thread preset has: never. |
| `pool_from64` | The same for the 60-bit tier's calls (`ntt64`, its convolutions, a product on that tier), in its points. A 60-bit point is three times the work, so this is the lower of the two. |
| `split_from` | In a call that is on the pool, the points from which a block of one transform is split into pieces that run side by side: a radix stage's sub-transforms, the core's quarters. (Whole transforms need no number: on the pool a product's primes run side by side, and so do a convolution's two forward transforms.) |
| `wide` | Coefficients from which `ntt_product` takes the 60-bit tier where the pool of 30-bit primes would also reach. Its tables are twice the pool's. |
| `trip`, `trip_layers` | The least block of the 60-bit core whose pass and the passes under it are one trip over it, and how many layers that trip takes (4: its pass and its quarters'; or 6). It pays on a wide pool, where a pass waits on memory, and costs on a narrow one. |
| `turn64` | Points a prime from which a 60-bit product's primes run in turn on the pool, sharing one buffer for the second operand: its scratch is then 4 words a point where it is 6. Off the pool they always run in turn. |
| `cut_light`, `cut_stage`, `cut_core`, `cut_crt`, `cut_last` | How a pass over a piece that splits is cut into stretches for the pool (`Cut`: the points of a stretch, the fewest stretches a pass): a load or a pointwise product, a radix stage, the core's widest layers, a product's CRT, and the pass a caller's own transform ends in. |
| `leaf_log`, `load_top_from`, `prefetch_from`, `prefetch_ahead`, `crt_block` | The 30-bit tier's sizes: its leaf, where the load joins the first layer, when and how far the radix-5 stage asks ahead, the CRT's block. |
| `leaf64`, `tile64`, `top8_min`, `lanes64` | The 60-bit tier's: its leaf, a tile's points where several passes share a trip, where an odd count of layers takes its top three in one, and the most lanes its kernels take of those the machine has. |
| `leaf_roots64` | Points of a 60-bit product's core from which its leaves make their own roots, so that its tables hold only the layers above them: about a 64th of their 16 bytes a point a prime, for 12 to 18% of the time on the M1. For a caller short of memory; never in every preset. |
| `tile_ahead`, `tile_ask_from`, `line` | A spectrum's reordering: how far ahead it asks, from what buffer, and a cache line's bytes. |
| `device_from`, `device_layers`, `device_group`, `device_columns`, `device_int64` | Built with the `wgpu` feature: the coefficients from which `ntt_product` runs on a GPU (`usize::MAX`, which every preset has: never), the core's layers a thread holds in registers there, the threads a workgroup (a workgroup's tile in workgroup memory is their points), the least columns of a strided tile, and whether products are 64-bit where the device has 64-bit integers. See "On a GPU" below. |
| `device_wide`, `device_layers64`, `device_group64`, `device_columns64`, `device_native64`, `device_trip64` | The 60-bit tier on a GPU: the coefficients from which a product on the device takes that tier where the 30-bit one also reaches (never, in every preset), and its own shape: the core's layers a thread holds, the threads a workgroup, the least columns of a strided tile, whether a word is the device's 64-bit integer or two 32-bit ones, and the most points a thread holds in a trip over the outer stages. |
| `device_chunk64`, `device_batch64`, `device_memory64` | How the 60-bit tier holds a product on a GPU: the most points of an array in one buffer (past it, rows), the columns of every row a pass over rows takes, and the most bytes a product may hold there (past it, one prime's tables at a time, then rows out of core in the scratch). |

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
  one thread on eight and 0.33 on four, one of 262,144 points 0.32 and 0.29, and from a
  million points eight are level or a few percent ahead. If your work is mostly under
  that, make the pool the fast cores' (`rayon::ThreadPoolBuilder::num_threads`) and pass
  that width's preset.
- **Whether your calling thread is one of the pool's.** From outside, each call over the
  floor is handed to the pool and waited for: 5 to 37 microseconds a call on that machine,
  which is a tenth to a third of a call near the floor. A thread that is a member
  (`ThreadPoolBuilder::use_current_thread`, or any call made from inside a task) runs the
  call where it is.

To measure a machine, the tuner times each field's values in pairs taken in turn and prints
the tuning as the calls that make it. `pool_from` it reads twice a size, with the calls back
to back and with your own work between them, and puts where both gain:

```bash
cargo run --release --example tune                   # the pool's three fields and the tier boundary
cargo run --release --example tune -- --all          # every field
cargo run --release --example tune -- --all --threads 1,2,4,8 --rows   # a preset's rows
cargo run --release --example tune -- --compare "pool_from=65536" "" --pause 200   # two tunings
```

What the M1's rows are: `pool_from` at a convolution of 10,240 points on two threads, 16,384
on four and 32,768 on eight (45, 73 and 156 microseconds on one thread), `pool_from64` at
the 60-bit tier's convolution of 4,608, 9,216 and 24,576 points, and `split_from` at
4,096 points on all three. Against the pool unused no convolution, square, product or
transform reads slower in any way of calling (two sizes of a spectrum's reordering do:
262,144 words on eight threads, and 73,728 64-bit words on four with the calls apart),
and from the floor a convolution takes 0.75 to 0.78 of its time on one thread back
to back and 0.88 to 0.95 with 200 microseconds between calls. From 262,144 points a
convolution gains 1.8 to 1.9 times on two threads, 3.2 to 3.5 on four and 3.2 to 3.8 on
eight (four of whose cores are slow), and a product of 32,768 limbs an operand 1.9, 3.3 and
3.3 times.

Two things a target fixes are no part of a tuning, because one is a table and the other
changes arithmetic: what a convolution costs at each size (by which sizes are chosen), and
how a word is brought under 2p on the 60-bit tier.

## On a GPU

Built with the `wgpu` feature, a product of either tier can run on a GPU, whole: every
prime's convolution and the CRT on the device, through Vulkan, Metal or DX12. **You opt in,
call by call, with `Tuning::with_device_from`**: no preset sends a product there. From that
many coefficients `ntt_product` takes the device, whichever tier it would take on the CPU.
On the device it runs the pool of 30-bit primes where that has sizes, and the three 60-bit
primes past the pool's reach (or from `with_device_wide`, which no preset sets). On the 60-bit
primes a product too large for the device's memory is split into smaller pieces until it fits,
down to about the square root of its length, with the rows kept in the scratch you pass. Where
there is no device or it fails (an error, a lost device), the product runs on the CPU. The limbs
are the same either way, and so is the scratch it asks for.

```rust
use bigbits_ntt::Tuning;

// A caller on one thread: the device from operands of about 24,576 limbs, where an M1's GPU
// measured faster than one of its cores.
let tuning = Tuning::preset(1).with_device_from(49_151);
```

On an M1, through Metal:

- **Against one thread** the GPU is faster from about 24,576 limbs an operand, which is the
  value above. From 262,144 limbs it takes about a quarter of the time: 19.5 ms for a product
  of 2^20 limbs an operand, against 86.
- **Against all eight cores** it is faster from about 393,216 limbs an operand
  (`with_device_from(786_431)`), taking 13 to 35% less time from there to 4M limbs; under
  that the cores are the faster.
- **The 60-bit tier on the device** takes a fifth of one thread's time on that tier, and 0.63
  to 0.76 of all eight cores' from 262,144 limbs an operand (26 ms at 2^20 limbs against 137
  and 38). Inside the pool's reach the device's 30-bit tier is the faster to 2M limbs (by 8%
  there) and the 60-bit tier at 4M (by 10%); the device takes the 60-bit tier only past the
  pool's reach, a field (`device_wide`) not yet settled again for that.
- A product past what the device holds is held as rows across buffers, then out of core in the
  scratch `ntt_product` asks for anyway (`device_chunk64`, `device_memory64`). Its words are the
  CPU's in every way. Out of core it holds no table on the host and sends no row's table, so a
  caller can hand it slices mapped from files: on an 8 GB M1 a product of 2^26 limbs an operand
  (10 GiB of operands, limbs and scratch) ran that way in 44 to 51 s (`examples/out_of_ram.rs`).
- The device keeps what it builds for the process, as the twiddle caches do: each prime's
  tables (8 bytes a point, 16 on the 60-bit tier) and buffers as large as the largest product
  it has run.

`cargo run --release --features wgpu --example tune -- --only device --threads 1,8` measures
a machine's crossover and the device's other fields, each tier's. `docs/ntt-gpu.md` sections
3.9 to 3.11, 4.7 and 4.12 have the figures, and section 4 the 60-bit tier as built.

## Using it

It is not on crates.io, so name a commit of this repository:

```toml
[dependencies]
bigbits-ntt = { git = "https://github.com/AidanRS5772/bigbits-ntt", rev = "<a commit>" }
```

## Building

```
cargo build
cargo test
cargo bench --bench ntt                       # against the 63-bit crate it replaces
cargo run --release --example pool_search     # how the pool was chosen
cargo test --features wgpu                    # with the GPU path; its tests say if there is no device
```

For WebAssembly, build with `RUSTFLAGS="-C target-feature=+simd128"` to get the SIMD kernels,
and give cargo a WASI runtime to run the tests under (`scripts/wasi-run.mjs` uses Node's).

It depends on `rayon` alone (and with the `wgpu` feature on `wgpu` and `pollster`), and is developed on Rust 1.95. The primes' constants (a generator,
its roots of unity) are worked out at compile time. The benchmark's other side is this
repository at an earlier commit, fetched as a dev-dependency.
