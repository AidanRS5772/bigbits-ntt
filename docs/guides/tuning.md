# Tuning

How `Tuning` is kept, how a target's presets and cost table are measured, and how the pool of
primes is changed. `examples/tune.rs`'s header is the tuner's own account of its method; this is
the part a change to the crate has to keep.

## The rules

- **Every number that changes speed and nothing else is a field of `Tuning`** (40 of them), not
  a `const` of the crate's (the user's rule). A new speed-only number is a new field.
- **The setters are the only way in** (`with_<field>`, `with_named`), each bringing its value
  into the range the kernels take, so no tuning can break an unchecked kernel. A field's range is
  in its doc in the `tuning!` list (`lib.rs`).
- **Every tuning gives the same residues and limbs**, and
  `test_any_tuning_gives_the_same_results` holds the crate to it. **A new field goes in that
  test's `ends`.**
- **Two things a target fixes are consts, not fields**, both in `preset.rs`: `NTT_COSTS` (with the
  pool search's two figures) and `QUOTIENT_STEP` (it changes lazy words).

## Presets

`preset(threads)` (`preset.rs`) is the row of the greatest thread count at or under it, built
from `Tuning::FLOOR` by the setters. `m1` holds the M1's rows (1, 2, 4, 8) over one `BASE`;
aarch64 is `m1`, and x86-64, WebAssembly and other targets start from `m1` and shadow what they
have measured (`plans/tuning-x86.md` is x86-64's run). Row 1 never touches the pool (asserted at
compile time). `device_from`, `device_wide`, `trip` and `leaf_roots64` are never in any row: a
caller opts in.

## The tuner

```bash
cargo run --release --example tune                           # the pool's fields and the tier boundary
cargo run --release --example tune -- --all                  # every field
cargo run --release --example tune -- --all --threads 1,2,4,8 --rows   # a preset's rows
cargo run --release --example tune -- --compare "split_from=8192" "" --threads 8   # two tunings
cargo run --release --features wgpu --example tune -- --only device --threads 1,8  # the GPU's fields
```

How it settles a field:

- **A size or a cut by a sweep**, on pairs timed in turn.
- **A threshold** (`pool_from`, `pool_from64`, `wide`) **a size at a time** over every size a
  transform has, never by a sweep.
- **`pool_from` and the cuts on the worse of two readings**: back to back, and 200 µs of the
  caller's own work apart (`--pause 200`).
- **`wide` only where the 60-bit tier wins by 5%.**

**Read a finished row on all kinds of work**: `--compare` with
`--work conv,product,transform,back,square,order,spectrum`, all four ways (from outside the pool
and `--inside` it, back to back and `--pause 200`). Then read it through the profiles with
`scripts/preset-check.sh` (after `scripts/snap.sh <build>`): rows have passed on convolutions
while a reordering lost.

**A new kind of call needs its count measured**, not assumed. `placed` weighs a call's work in
points against the tier's floor, and a new kind's count is what it costs against a transform:
time it on the pool against off it at every size, back to back and with `--pause 200`:

```bash
cargo run --release --example tune -- --compare "pool_from=18446744073709551615" "pool_from=1" --work <kind>
```

## The cost table and the pool

The 30-bit tier chooses sizes and primes by `NTT_COSTS`, a measured table per target
(`design/cpu.md` 2.2). To measure it again: three runs of the cost profile, the table made from
them, then the pool search, then the tests.

```bash
NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored --nocapture > costs_1.txt   # and _2, _3
python3 scripts/cost-table.py costs_*.txt
cargo run --release --example pool_search          # `-- crate`: the crate's pool alone
```

The pool depends on the table. To change it, edit `ntt_pool!` (`field.rs`), rerun `pool_search`,
and fix `test_ntt_sizes`, `POOL_COST_BOUND` and `POOL_SIX_PRIME_LENGTHS`. The search has the
selection written a second time and checks it against `ntt_sizes32` each run.

Since 27 became a size the search no longer picks the crate's pool (run 2026-11-30): the crate's
worst transform is 1.26 of the least, past the search's 1.25, and another pool of eight ranks
first by 0.04% of mean work. The test bound is 63/50 for that; the pool was kept.
