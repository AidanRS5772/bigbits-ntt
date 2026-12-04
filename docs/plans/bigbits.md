# Moving BigBits onto this crate

BigBits (`../BigBits`, github.com/AidanRS5772/BigBits) is the crate's one user, and **it does not
build against this crate yet.** It depends on it by `git` + `rev`, pinned to `fe508c3` (the first
crate: three 63-bit primes), and its glue (`src/utils/mul.rs`, `verify.rs`) is written for that.
Moving it over is its own piece of work.

## What has to change there

- `mul.rs` does `use bigbits_ntt::*` and reached into what is now private. Under the glob its own
  `Shape` would shadow the crate's.
- `verify.rs` reads the crate's primes, which are no longer public: it should check mod primes of
  its own.
- Its multiplications take an output of at least a + b - 1 limbs and return the overflow limb,
  or write it into a longer output, zeros after it, and return 0. `Product::mul` and `sqr` are
  the same (the user's change, 2026-12-03), so the glue hands its output straight on: no spare
  limbs for a product a limb longer than its output, and no row for them in the static scratch.
  `out_len` is a + b - 1, where it was a + b.
- Its batch multiplier is what `SpectrumPlan` is shaped for. Its batch bound falls from 2^186 to
  2^176 under the crate's 2^177 (accepted over more primes).
- Its static integers (N limbs by N limbs, memory of the form `K N + E` on the stack) call
  `Product::new_in` with tables and scratch of `SLOPE` rows of N words and `EXTRA` more, by
  `Product`'s constants (the README's "Static callers" has the struct). Their tuning leaves
  `device_from` at `None` and never reaches the pool (`Tuning::preset(1)`, or `pool_from` and
  `pool_from64` at `None`), which is what keeps a call off the heap; the dynamic integers keep
  the cached tables, the pool and the device. The slope is the target's (16, or 18 on
  WebAssembly), so the static code reads the constants and writes no number of its own. A plan
  builds its tables when it is made and takes every pair of lengths they hold (`takes`: its own,
  and every pair no longer), so static code makes one plan for its N limbs, keeps it (it is
  `Copy`, and `'static` on a `static` buffer), and multiplies every shorter operand on it with
  no build. A call costs the plan's transforms whatever its operands' lengths, so operands far
  under N are worth a plan of their own. Static code that may use the pool gets the build spread over it by its tuning,
  as the product is; what that takes from the heap is rayon's (nothing from one of the pool's
  own threads, a small block every 63 calls from outside it, as counted: the README's "Static
  callers").

## Without `std`

BigBits builds without `std`, so it takes this crate with `default-features = false`: `no_std`,
no dependency, and every plan on lent tables (the root README's "Without `std`" lists what is
and is not there). What that asks of the glue:

- No `Product::new`: its plans are `Product::new_in` on memory BigBits owns, static or the
  stack's. Nothing shares tables between plans, so the glue keeps the plan (above): one made for
  the longest operands serves every shorter pair, and `takes` says when another is needed.
- No pool: a call runs where it is made, whatever the tuning. `Tuning::preset(1)` is the tuning
  to give, and with it a 60-bit plan's scratch is the shorter one (its primes in turn).
- `NttError` has no `Device` or `Io` there; it is `#[non_exhaustive]` in every build, so a match
  on it has its wildcard already.
- Where BigBits is built with `std` it turns this crate's `std` on through a feature of its own
  (`std = ["bigbits-ntt/std"]`), and has the cached constructors, the pool and the GPU again.

Not run on a target with no operating system (the README's "Without `std`" has what is known).

## Building it against this checkout

Cargo in BigBits builds a fetched copy of the pinned commit. To build it against this checkout
instead, from `../BigBits`:

```bash
cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
```

The override rewrites BigBits' `Cargo.lock`: never commit that.

## What this crate keeps for it

- `rayon` at the version BigBits uses, so both run on one global pool.
- Until it moves, BigBits' structured-operand tests do not run against this crate, so
  `src/tests.rs` carries the whole weight (`guides/testing.md`).
