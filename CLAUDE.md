# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`bigbits-ntt` is the transform core of BigBits (a big-integer library), split out as its own
crate: number-theoretic transforms mod three fixed 63-bit primes at any 5-smooth length, one
prime's cyclic convolution, and the CRT that turns three residues into three limbs. It carries
nothing of a big integer (no carries between coefficients, no thresholds, no scratch of its own).
The README states the calling contract and has a worked example.

## Commands

```bash
cargo build
cargo test                                         # one in-crate module, src/tests.rs
cargo test test_ntt_crt_returns_the_coefficient    # one test (tests::<name>)
cargo test --target x86_64-apple-darwin            # the x86-64 asm kernels, under Rosetta on Apple silicon
cargo test --release                               # no debug_asserts: see "Unchecked code" below
```

- Developed on Rust 1.95; there is no `rust-toolchain` file.
- `cargo fmt --check` and `cargo clippy` both report on the tree as it stands (it came over from
  BigBits as it was). Neither is a gate, so don't run `cargo fmt` over the crate inside an
  unrelated change.
- The README's example is not a doctest (`cargo test` runs none). When a signature in it changes,
  update it by hand.

## The consumer: BigBits

BigBits (checkout at `../BigBits`, repository github.com/AidanRS5772/BigBits) is the crate's one
user, and it shapes what can change here.

- It depends on this crate by `git` + `rev`, so cargo there builds its own fetched copy, never
  this checkout. A change reaches it in three steps: commit and push here, move the `rev` in
  `../BigBits/Cargo.toml`, build. To build BigBits against this checkout before that, from there:

  ```bash
  cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
  ```

  That override rewrites BigBits' `Cargo.lock`; it is never committed
  (`../BigBits/docs/mul.md`, "The NTT").
- `../BigBits/src/utils/mul.rs` does `use bigbits_ntt::*`, and `lib.rs` here re-exports every
  module flat, so **every `pub` item is in BigBits' namespace**. A new public name can collide
  there and a renamed one breaks it at the next `rev`. That includes the spelling `Twidles` in
  `NTTTwidles`, `SliceNTTTwidles`, `DynNTTTwidles` and `twidles_iter` (beside `TwiddleIter`): it
  is the API, not a typo to fix in passing.
- This crate's tests are the field's, the CRT's, the size search's, and each prime's
  convolutions against the cyclic sum. The transforms' structured-operand tests are BigBits'
  (`src/tests/test_mul.rs`), so a change to a transform should also be run through its suite
  with the override above.
- `rayon` is kept at the version BigBits uses so both run on one global pool.

## Architecture

Six modules, one flow: `field` (arithmetic) → `twiddles` (root-of-unity tables) → `transform`
(`ntt`) → `convolution` (forward, pointwise product, backward) → `crt`, with `size` choosing
each prime's length.

**The field (`field.rs`).** A prime is a unit struct implementing `NTTPrime` with `P` alone;
everything else (`EXP`, `MAX_SIZE`, `R`, `P_INV`, `R_SQR`, `R_CUB`, and `Montgomery::G`, `G3`,
`G5`, `HALF`) is an associated const worked out at compile time, which is why `lib.rs` allows
`long_running_const_eval`. So the arithmetic exists in up to four forms that must agree: the
x86-64 asm, the AArch64 asm, the portable `*_no_asm` (picked by the `by_arch!` macro), and the
`const fn` path (`split_mul`, `mod_mul`, `const_reduce`, `const_pow`), since asm cannot run in
const eval. `P_INV` is the *negative* inverse of P mod 2^64.

`Montgomery<P>` is `#[repr(transparent)]` over `u64`. The rest of the crate depends on that:
callers' `&mut [u64]` buffers are `transmute`d to `&mut [Montgomery<P>]` and converted in place
(`to_mut`), never copied into a second type.

**Twiddles (`twiddles.rs`).** A table is all n powers of one primitive n-th root, and a
`TwiddleIter` walks it at a stride. Each recursion level multiplies the stride, so one table
serves every level, and the direction is a type parameter (`NTTForward`/`NTTBackward`) that only
changes whether the index steps up or down mod n: there is no inverse table. Two tables implement
`NTTTwidles<P>`:

- `SliceNTTTwidles`: built over a `&mut [u64]` the caller lends. It must be exactly the
  transform's length: nothing checks that, and a longer table gives wrong residues silently.
- `DynNTTTwidles`: an `Arc<Vec>` from a thread-local cache (`DYN_NTT_CACHE_P1..3`, via
  `dyn_ntt_table`) keyed by n's **odd part**, grown by powers of two and read at
  `max_n / n` for a smaller n. `dyn_ntt_table` hands back a clone and drops the `RefCell` borrow
  before returning, because a thread blocked in a rayon join can run another transform that
  needs the same cache. Never hold that borrow across a transform.

**Transforms (`transform.rs`).** `ntt` picks by length: a factor of 5 first, then 3, then the
power-of-two core. Radix 2 is iterative and in place. Radix 3 and 5 `shuffle` the buffer into r
blocks through scratch, recurse on each at `stride * r`, then run one butterfly pass.
`ntt_scratch_len` mirrors that recursion exactly, including the `Gates`: a step past its gate
runs its sub-transforms on rayon and gives each its own scratch. Change how the recursion uses
scratch and `ntt_scratch_len` changes with it, and a caller must size scratch with the same
`Gates` it transforms with.

The crate's private `join` (`lib.rs`) is `rayon::join`, except on a one-thread pool, where it
runs the two closures in turn.

**The scale convention.** Transforms are unnormalised: backward leaves every element times n.
So a convolution's output is each coefficient times n, still in Montgomery form, and
`CRT.scaled(n1, n2, n3)` folds each 1/n and the Montgomery factor into its constants. Anything
reading a convolution's result without the CRT has to undo both (see `read` in `tests.rs`).

**Convolution (`convolution.rs`).** `res.len()` is the transform length; the operands may be
shorter and hold any `u64` (reduced on the way in). The second operand's buffer doubles as the
backward transform's scratch, which works because `ntt_scratch_len(n, _) < n` always.

**Sizes (`size.rs`).** `find_ntt_size::<P>` is the least 2^a·3^b·5^c at or above a target,
within the powers dividing P − 1. Those differ by prime (3^3·5^5, 3^5·5^2, 3^4·5^2), so the three
primes usually transform at **different lengths** for the same data, which is why `ntt_sizes`
returns three and `CRT::scaled` takes three.

**CRT (`crt.rs`).** `CRT` is a `LazyLock` static of prime inverses; `scaled` builds a `ScaledCrt`
of six constants (Garner's digits, multiplied out), and `limbs` is six Montgomery reductions.
The rule for a constant's form is in the comment in `scaled`: a residue arrives in Montgomery
form so its constant is plain (`.from()`), a digit is plain so its constant stays Montgomery
(`.val`). Inside these impls the generic parameters are named `P1`, `P2`, `P3` and shadow the
concrete primes.

## Unchecked code

The hot loops index without bounds checks (`get_disjoint_unchecked_mut`, `get_unchecked`,
`unwrap_unchecked`, raw-pointer `split`), and the preconditions (a 5-smooth length, a stride
that fits the table, enough scratch) are `debug_assert!`s only. Break one and a debug build
panics where a release build can read or write out of bounds, so judge a change to them in a
debug build first.
