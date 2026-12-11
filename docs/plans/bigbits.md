# BigBits integration (`../BigBits`)

BigBits (`../BigBits`, github.com/AidanRS5772/BigBits) is the crate's one user. It has already
migrated onto this crate's 12-type public API and `no_std` support (`default-features = false`
since 2026-12-03), currently pinned by `git` + `rev` to `ce3e1e2` (just before `mul_add_terms`,
Phase 1 correctness fixes, and Phase 2 additive API ergonomics).

## Follow-up integration opportunities (next BigBits pin bump)

Once BigBits bumps its `bigbits-ntt` pin past Phase 2, its glue (`src/utils/mod.rs`,
`src/utils/mul.rs`, `src/tuning/schema.rs`) can simplify and speed up by adopting:

- **`Spectrum::mul_add_terms`**: fuse multi-term batch outputs (`ntt_batch_output`) in one pass
  over the accumulator. Phase 2 splits unshifted `AddTerms32/64` onto a `< 1 KiB` stack path and
  caps shifted batches to `~37–39 KiB` (and shrinks 30-bit CRT stack at default `crt_block = 256`
  from `24 KiB` to `5–6 KiB` buffer / `~8 KiB` frame), keeping `no_std` static batch stacks safe.
- **`SpectrumPlan::cpu` & `SpectrumPlan::scope`**: replace BigBits' manual `ntt_spectrum_plan`
  tier switch and `utils::on_pool` / `ntt_spectra_pooled` rayon hand-off glue with `plan.scope(ops, ...)`,
  which counts a multi-call session's total transform work against `pool_from`/`pool_from64` and
  keeps outer/inner spectra interoperable.
- **Exact static sizing (`Product::lens`, `Product::scratch_len_for`, `SpectrumPlan::lens32/64`,
  `SpectrumPlan::spectrum_len32/64`, `const fn max_table_len32/64`, `max_spectrum_len32/64`)**:
  drop hardcoded `tables.div_ceil(2)` spectrum-word formulas, worst-case `ntt_static` scratch
  splits, and manual `TABLE_SLOPE32 / 2` divisions.
- **`Tuning::min_preset_pool_from()` & public clamp constants (`TRIP_MIN`, `CUT_MIN`,
  `LOAD_TOP_FROM_MIN`, `LINE_RANGE`, `DEVICE_GROUP_RANGE`)**: replace BigBits' 1,023-iteration
  `const` `NTT_POOL_LEAST` scan and duplicated schema clamp bounds.
- **Tier capacity constants (`SpectrumPlan::MAX_LEN32_FIVE`, `MAX_LEN32_SIX`, `MAX_LEN64`,
  `MAX_SIGNED_BITS32`, `MAX_SIGNED_BITS64`)**: replace mirrored `NTT_BATCH_MAX_SIZE` and
  `NTT_COEF_ROOM` constants with target-accurate crate constants (including `21 << 21` on 32-bit
  targets).
- **`Product::sqr_scratch_len` & `Convolution::sqr_scratch_len`**: prepare callers for Phase 4's
  halved squaring scratch (`OPT-02`) and serial 30-bit shared second-buffer (`OPT-03`).

## Without `std`

BigBits builds without `std`, taking this crate with `default-features = false`: `no_std`, no
dependency, and every plan on lent tables (`README.md`'s "Without `std`" lists every item and its
internal stack footprint):

- Plans use `Product::new_in`, `Convolution::cpu32_in`/`cpu64_in`, and
  `SpectrumPlan::cpu32_in`/`cpu64_in` on caller-owned memory (`static` or stack). One plan made
  for the longest operands serves every shorter pair (`takes`).
- Every call runs where it is made (`Tuning::preset(1)` keeps 60-bit scratch in turn;
  `SpectrumPlan::scope` runs inline without `std`).
- `NttError` is `#[non_exhaustive]` in every build (omitting `Device` and `Io` without `std`).
- With BigBits' `std` feature (`std = ["bigbits-ntt/std"]`), the cached constructors, rayon pool,
  and GPU paths are enabled.

## Building BigBits against this checkout

Cargo in BigBits builds a fetched copy of its pinned commit. To test against this checkout instead,
from `../BigBits`:

```bash
cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
```

The override rewrites BigBits' `Cargo.lock`: never commit that.

## What this crate keeps for it

- `rayon` at the version BigBits uses, so both run on one global pool.
- `src/tests.rs` carries full standalone coverage (`docs/guides/testing.md`) independent of BigBits'
  own test suite.
