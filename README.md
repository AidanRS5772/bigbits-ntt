# bigbits-ntt

Number-theoretic transforms modulo three 63-bit primes, at any 5-smooth length, with the CRT that
turns their residues back into integers. It is the transform core of BigBits, a big-integer
library, split out as a crate of its own.

**Status: early and unstable.** This is BigBits' internal code made public as it stood. It is
being reworked, and every signature here should be expected to change. It is not on crates.io.

## What is in it

- **Three primes** whose p − 1 has a large 5-smooth factor, so each has transforms of many
  lengths:

  | | p | p − 1 |
  |---|---|---|
  | `P1` | 5937362789990400001 | 2^46 · 3^3 · 5^5 |
  | `P2` | 8122312296706867201 | 19 · 2^46 · 3^5 · 5^2 |
  | `P3` | 7552325468867788801 | 53 · 2^46 · 3^4 · 5^2 |

  Their product is a little under 2^188. A convolution of `u64` sequences sums products below
  2^128, so more than 2^59 of them fit in one coefficient before the result stops being exact.
- **Montgomery arithmetic** mod each prime (`Montgomery<P>`), with the reductions in inline
  assembly on x86-64 and AArch64 and in portable Rust elsewhere.
- **Transforms of any 5-smooth length** (`ntt`): radix 2 in place, radix 3 and 5 by a shuffle and
  a recursion. `find_ntt_size` gives the least length a prime has at or above a target, so a
  transform is seldom much longer than its data.
- **Twiddle tables**, either built in a buffer the caller lends (`SliceNTTTwidles`) or kept per
  thread and grown as larger sizes are asked for (`dyn_ntt_table`).
- **Cyclic convolutions** mod one prime: `ntt_convolution` of two sequences, and
  `ntt_sqr_convolution` of one with itself on a single forward transform.
- **The CRT** over the three primes (`CRT`, `ScaledCrt`): a coefficient's three residues to its
  three limbs in six Montgomery reductions, with each transform's scale folded into the
  constants.

## How it is called

- **It takes no memory of its own** beyond the per-thread twiddle cache. The caller passes every
  buffer, sized by `ntt_scratch_len` and `ntt_convolution_scratch_len`. Scratch is written before
  it is read, so it need not be zeroed.
- **Threads are the caller's choice.** Work is split on rayon's global pool only past the lengths
  set in a `Gates` value; `Gates::SERIAL` never splits. A step that splits gives each part
  scratch of its own, so the same `Gates` goes to the transform and to the function that sizes
  its scratch.
- **Operands are plain `u64` values** of any size; they are reduced mod each prime on the way in.
- **A convolution leaves each coefficient times the transform's length, in Montgomery form.** The
  CRT takes that scale off.

It is not a big-integer multiplier: nothing here carries from one coefficient into the next.
That, the scratch and the choice of thresholds are BigBits' side. Nor is it a transform over a
modulus of your choosing: the three primes are fixed.

## Example

The exact convolution of two `u64` sequences: one cyclic convolution per prime, at a length long
enough that nothing wraps, then the CRT.

```rust
use bigbits_ntt::{
    ntt_convolution, ntt_convolution_scratch_len, ntt_sizes, Gates, NTTPrime, SliceNTTTwidles,
    CRT, P1, P2, P3,
};

// One prime's cyclic convolution of a and b at n points.
fn residues<P: NTTPrime>(a: &[u64], b: &[u64], n: usize, gates: Gates) -> Vec<u64> {
    let mut table = vec![0; n];
    let tw = SliceNTTTwidles::<P>::build(&mut table);
    let (mut res, mut second) = (vec![0; n], vec![0; n]);
    let mut scratch = vec![0; ntt_convolution_scratch_len(n, gates)];
    ntt_convolution::<P>(a, b, &mut res, &tw, &mut second, &mut scratch, gates);
    res
}

fn main() {
    let a = [3, u64::MAX, 7];
    let b = [u64::MAX, 2, 5, 11];
    let len = a.len() + b.len() - 1;
    let gates = Gates::SERIAL;

    // Each prime takes its own 5-smooth size of at least `len` points, so nothing wraps.
    let [n1, n2, n3] = ntt_sizes(len);
    let r1 = residues::<P1>(&a, &b, n1, gates);
    let r2 = residues::<P2>(&a, &b, n2, gates);
    let r3 = residues::<P3>(&a, &b, n3, gates);

    // The CRT takes off each transform's scale and returns a coefficient as three limbs.
    let crt = CRT.scaled(n1, n2, n3);
    for k in 0..len {
        let [lo, mid, hi] = crt.limbs(r1[k], r2[k], r3[k]);
        println!("c[{k}] = {hi:#x} {mid:016x} {lo:016x}");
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
```

It depends on `rayon` alone and is developed on Rust 1.95. The primes' constants (a generator and
its powers) are worked out at compile time.
