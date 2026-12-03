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
- Its batch multiplier is what `SpectrumPlan` is shaped for. Its batch bound falls from 2^186 to
  2^176 under the crate's 2^177 (accepted over more primes).
- Its static integers (N limbs by N limbs, memory of the form `K N + E` on the stack) call
  `Product::new_in` with tables and scratch of `2 * SLOPE` rows of N words and `EXTRA` more, by
  `Product`'s constants (the README's "Static callers" has the struct). Their tuning leaves
  `device_from` at `None` and never reaches the pool (`Tuning::preset(1)`, or `pool_from` and
  `pool_from64` at `None`), which is what keeps a call off the heap; the dynamic integers keep
  the cached tables, the pool and the device. The slope is the target's (8, or 9 on
  WebAssembly), so the static code reads the constants and writes no number of its own. A plan
  builds its tables when it is made, so a static product pays the build each call unless the
  plan is kept. Static code that may use the pool gets the build spread over it by its tuning,
  as the product is; what that takes from the heap is rayon's (nothing from one of the pool's
  own threads, a small block every 63 calls from outside it, as counted: the README's "Static
  callers").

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
