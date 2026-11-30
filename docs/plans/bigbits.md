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
