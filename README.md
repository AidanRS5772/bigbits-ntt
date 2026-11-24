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
  | `P6` | 972029953 | 103 · 2^20 · 3^2 |
  | `P7` | 924844033 | 49 · 2^21 · 3^2 |
  | `P8` | 962592769 | 17 · 2^21 · 3^3 |

  A product runs on five or six of them. They are the fewest that give every product up to
  2^23 coefficients (two operands of 32 MB) that many transforms, each costing within a
  quarter of the cheapest size there is for it: `examples/pool_search.rs` finds them and
  proves no seven do.
- **Transforms of 1, 3, 5, 9 or 15 times a power of two points** (`ntt`): radix 3 and 5 as the
  outer stages, a power-of-two core under them, all in place and with no scratch. Multiplying
  by a twiddle is Shoup's method (one high multiply), or on AArch64 a rounded form of it that
  NEON has an instruction for, and the butterflies are Harvey's lazy ones, which keep values
  under 4p and correct once where full reduction corrects three times.
- **SIMD kernels**: NEON on AArch64, AVX-512 or AVX2 on x86-64 where the CPU has them (asked
  at run time), WebAssembly's SIMD where the module is built with `simd128`, and one lane at a
  time anywhere else. `ntt_lanes()` says which. They are one set of kernels written over a
  small vector trait, and every form gives the same values to the bit. The AVX-512 form has
  not been run yet: no machine it was written on has it.
- **Twiddle tables**, either built in a buffer the caller lends (`SliceNTTTwidles`) or kept
  for the process and shared by its threads (`dyn_ntt_table`). One table serves both
  directions.
- **Cyclic convolutions** mod one prime: `ntt_convolution` of two sequences, and
  `ntt_sqr_convolution` of one with itself on a single forward transform.
- **Size and prime selection** (`ntt_sizes`), by measured cost: each prime at the cheapest of
  its sizes for a product, which is often not the least, and the five or six primes that
  hold a coefficient and cost the least together.
- **The CRT** (`CRT`, `ScaledCrt`): a coefficient's five or six residues to its three limbs, in
  lanes, with each transform's scale folded into the constants.

## How it is called

- **It takes no memory of its own** beyond the process's twiddle cache. The caller passes
  every buffer: a transform of n points is n `u32`s, a convolution takes a second buffer of
  the same, and a lent twiddle table is n `u64`s. Buffers are written before they are read, so
  they need not be zeroed.
- **Threads are the caller's choice.** Work is split on rayon's global pool only past the
  lengths set in a `Gates` value: a convolution's two forward transforms, a radix stage's
  blocks, and the power-of-two core itself. `Gates::SERIAL` never splits.
- **Operands are plain `u64` limbs** of any value; they are reduced mod each prime on the way in.
- **A convolution leaves each coefficient times the transform's length, over 2^32, anywhere in
  [0, 4p).** The CRT takes that scale off and brings the value into range.
- **A prime is a type** (`P1` to `P8`, each an `NTTPrime`), and a product picks its primes at
  run time by their place in the pool. `with_ntt_prime` goes from one to the other: it calls an
  `NTTPrimeFn` with the type of the prime at an index.
- **Past 2^23 coefficients** `ntt_sizes` still answers while enough primes have a size, at more
  cost, and returns `None` once they do not.

It is not a big-integer multiplier: nothing here carries from one coefficient into the next.
That, the scratch and the choice of thresholds are BigBits' side. Nor is it a transform over a
modulus of your choosing: the pool is fixed.

## Example

The exact convolution of two `u64` sequences: one cyclic convolution per prime, at a length long
enough that nothing wraps, then the CRT.

```rust
use bigbits_ntt::{
    ntt_convolution, ntt_sizes, with_ntt_prime, Gates, NTTPrime, NTTPrimeFn, SliceNTTTwidles, CRT,
};

// One prime's cyclic convolution of a and b at n points. A product picks its primes at run
// time, by their place in the pool, and `with_ntt_prime` calls this with the prime's type.
struct Residues<'a> {
    a: &'a [u64],
    b: &'a [u64],
    n: usize,
}

impl NTTPrimeFn for Residues<'_> {
    type Out = Vec<u32>;
    fn call<P: NTTPrime>(self) -> Vec<u32> {
        let mut table = vec![0u64; self.n];
        let tw = SliceNTTTwidles::<P>::build(&mut table);
        let (mut res, mut second) = (vec![0u32; self.n], vec![0u32; self.n]);
        ntt_convolution::<P>(self.a, self.b, &mut res, &tw, &mut second, Gates::SERIAL);
        res
    }
}

fn main() {
    let a = [3, u64::MAX, 7];
    let b = [u64::MAX, 2, 5, 11];
    let len = a.len() + b.len() - 1;

    // Five or six of the pool's primes, each with a size of its own of at least `len` points,
    // so nothing wraps.
    let sizes = ntt_sizes(len, a.len().min(b.len())).expect("past the pool's reach");
    let res: Vec<Vec<u32>> = sizes
        .primes()
        .iter()
        .zip(sizes.sizes())
        .map(|(&prime, &n)| with_ntt_prime(prime, Residues { a: &a, b: &b, n }))
        .collect();
    let res: Vec<&[u32]> = res.iter().map(|r| &r[..]).collect();

    // The CRT takes off each transform's scale and returns a coefficient as three limbs.
    let (mut lo, mut mid, mut hi) = (vec![0; len], vec![0; len], vec![0; len]);
    CRT.scaled(&sizes).crt(&res, &mut lo, &mut mid, &mut hi);
    for k in 0..len {
        println!("c[{k}] = {:#x} {:016x} {:016x}", hi[k], mid[k], lo[k]);
    }
}
```

The first line it prints is `c[0] = 0x0 0000000000000002 fffffffffffffffd`, which is
3 · (2^64 − 1).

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
```

For WebAssembly, build with `RUSTFLAGS="-C target-feature=+simd128"` to get the SIMD kernels,
and give cargo a WASI runtime to run the tests under (`scripts/wasi-run.mjs` uses Node's).

It depends on `rayon` alone and is developed on Rust 1.95. The primes' constants (a generator,
its roots of unity) are worked out at compile time. The benchmark's other side is this
repository at an earlier commit, fetched as a dev-dependency.
