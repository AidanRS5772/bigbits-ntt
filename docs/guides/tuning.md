# Tuning

How `Tuning` is kept, how a target's presets and cost table are measured, and how the pool of
primes is changed. `examples/tune.rs`'s header is the tuner's own account of its method; this is
the part a change to the crate has to keep.

## The rules

- **Every number that changes speed and nothing else is a field of `Tuning`** (40 of them), not
  a `const` of the crate's (the user's rule). A new speed-only number is a new field.
- **A field is public only if it differs by machine** (the user's rule, 2026-12-01). `tuning!`
  has two groups. `pub`: the 15 whose best value differed between the M1 and the i7, and the
  caller's switches no preset turns on (`device_from`, `device_wide`, `turn64`, `leaf_roots64`,
  `device_memory64`); these have public getters and setters and are in `NAMES`, `with_named` and
  `named`. `crate`: the 25 whose best value was the same on both, with crate-private accessors.
  The presets set them, the tests vary them (`ALL_NAMES`, `with_any_named`), and the profiles'
  `NTT_TUNE` reaches them, but the tuner, being outside the crate, cannot. A new field starts in
  `crate`. One moves to `pub` when a machine measures a different best value for it, which is
  read with `scripts/ab.py` and `NTT_TUNE`. `history.md` (2026-12-01) has each field's evidence.
- **The setters are the only way in** (`with_<field>`, `with_named`), each bringing its value
  into the range the kernels take, so no tuning can break an unchecked kernel. A field's range is
  in its doc in the `tuning!` list (`lib.rs`).
- **A field that can be off is an `Option<usize>`, and `None` is never** (the user's rule,
  2026-12-02, replacing `usize::MAX` for never): the 14 thresholds ("from n points") and the 3
  limits ("the most"), 11 of them public. Code reads one through `reaches(from, n)` or
  `capped(n, most)` (`lib.rs`), never by comparing. By name a value is an `Option<usize>` too:
  `with_named(name, None)` is refused by a plain number, which is how the tuner tells the two
  kinds apart, and as text (`NTT_TUNE`, the tuner's `--compare` and `--from`, `out_of_ram`'s
  `--tune`) `None` is `never`. A new field that can be off is an `Option` from the start.
- **Every tuning gives the same residues and limbs**, and
  `test_any_tuning_gives_the_same_results` holds the crate to it. **A new field goes in that
  test's `ends`.**
- **Three things a target fixes are consts, not fields**, all in `preset.rs`: `NTT_COSTS` (with the
  pool search's two figures), `REORDER_WORK` (what a spectrum's reordering counts for `placed`,
  which the M1's and the i7's pools reward differently) and `QUOTIENT_STEP` (it changes lazy words).

## Presets

`preset(threads)` (`preset.rs`) is the row of the greatest thread count at or under it, built
from `Tuning::FLOOR` by the setters. `m1` holds the M1's rows (1, 2, 4, 8) over one `BASE`, and
`x86_64` the i7's (1, 2, 4, 6, 12: its cores and its threads) over a `BASE` of its own.
`aarch64-apple-darwin` takes `m1`; generic non-macOS `aarch64` (`aarch64_generic`) and `wasm32`
start from `m1` with 64-byte cache lines (`line = 64`), and `x86_64` takes `x86_64`. Row 1 never
touches the pool (asserted at compile time). `device_from`,
`device_wide` and `leaf_roots64` are never in any row: a caller opts in. `trip` is in a row only
where it was measured to pay, which is the i7's rows from four threads (`design/cpu.md` 3.9) and
no row of the M1's.

## The tuner

```bash
cargo run --release --example tune                           # the pool's fields and the tier boundary
cargo run --release --example tune -- --all                  # every public field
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
`--work conv,product,transform,back,square,order,spectrum,tables`, all four ways (from outside the pool
and `--inside` it, back to back and `--pause 200`). Then read it through the profiles with
`scripts/preset-check.sh` (after `scripts/snap.sh <build>`): rows have passed on convolutions
while a reordering lost.

**A new kind of call needs its count measured**, not assumed. `placed` weighs a call's work in
points against the tier's floor (assigning a graduated worker budget from `work / floor`,
`design/cpu.md` 5; 30-bit multi-prime products and convolutions also count `3/8` of a forward
transform for their CRT pass), and a new kind's count is what it costs against a transform:
time it on the pool against off it at every size, back to back and with `--pause 200`:

```bash
cargo run --release --example tune -- --compare "pool_from=never" "pool_from=1" --work <kind>
```

A count can be right on one target and not another. A spectrum's reordering only moves memory,
and on the i7, whose pool is slow to wake, it lost to one thread just past the floor with the
calls apart (9 to 41%) under the M1's count, so its count is the target's (`REORDER_WORK`): on the
i7 a third lower, and half again for 32-bit words, with which every reordering on the pool gains.

A plan's lent tables are built as a call is placed, their roots over `TABLES32` (5) or `TABLES64`
(4) against the tier's floor (`convolution.rs`; `--work tables` is a cyclic plan made on lent
tables at each size). On the i7 with the calls apart the 30-bit build breaks even at 4.0 to 4.4
roots a point of the floor on two, six and twelve threads, so 5 is where it gains; the 60-bit
build breaks even at 2 to 4 by the row, and 4 is the least count with which no size on any row
is slower (at 3 the two-thread row loses about 5% at 32,768 points). Back to back both gain from far
lower, which is the reading the floor is not set by. **The M1's counts are not measured**: run
the same there, and make the count the target's, as `REORDER_WORK` is, if it differs.

## The cost table and the pool

The 30-bit tier chooses sizes and primes by `NTT_COSTS`, a measured table per target
(`design/cpu.md` 2.2). To measure it again: three to five runs of the cost profile (a run takes
under a minute; on the i7 one run read 7 to 10% high on every odd row, and five moved single
entries by 3% against three), the table made from them, then the pool search, then the tests.

```bash
NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored --nocapture > costs_1.txt   # and _2 ...
python3 scripts/cost-table.py costs_*.txt          # each entry the least of the runs
cargo run --release --example pool_search          # `-- crate`: the crate's pool alone
```

The pool depends on the table. To change it, edit `ntt_pool!` (`field.rs`), rerun `pool_search`,
and fix `test_ntt_sizes`, `POOL_COST_BOUND` and `POOL_SIX_PRIME_LENGTHS`. The search has the
selection written a second time and checks it against `ntt_sizes32` each run.

**`POINTS32` goes with the table.** It is the line a plan's points are under (slope, extra),
beside each target's `NTT_COSTS`, and the public bounds a caller sizes memory by are made from
it, with twice its slope (`design/cpu.md` 2.2). The build proves it against the table and the pool, so a new table or
pool that breaks it fails to compile on that target (`cargo check --target
aarch64-unknown-linux-gnu` proves the M1's from the i7). Then set it to the least that passes:
keep the slope where one lower would take an extra of millions of words, and take the extra
`test_plans_are_within_their_linear_bounds` names (it asserts the constant is the least). Both
numbers are what callers see, in the README's table and the constants' docs: a change there is
a change to the API, and the user's to make.

Since 27 became a size the search no longer picks the crate's pool (run 2026-11-30): under the
M1's table the crate's worst transform is 1.26 of the least, past the search's 1.25, and another
pool of eight ranks first by 0.04% of mean work. The test bound is 63/50 for that; the pool was
kept. The pool is every target's and the table each target's own, so a new table is checked
against the pool, not the other way: under the i7's the worst is 1.21 (bound 5/4), and if a
table put the pool well past its bound that would be said, not acted on.

## Measuring a target

What gave AArch64 the M1's rows and x86-64 the i7's (2026-11-30). Close what else is running, plug
the machine in, and keep every step's raw output in `.prof-opt/<date>-<target>-presets/raw/`.

1. **The suite natively, every way into the kernels** (`testing.md`): a vector form's first run
   on a target is a correctness run before it is a timing.
2. **What the code lacks there, before any number.** The table and the rows are measured on the
   code that ships, so a form or a hint the target has not had is settled first with
   `scripts/ab.py`: on the i7 that was `ahead`'s `prefetcht0` (kept, `design/cpu.md` 2.4) and
   AVX2's 64-bit lanes against a word (`NTT_LANES_CAP=1` in the test binary: kept,
   `design/cpu.md` 3.7), judged on whole products at every width and not on one kind of call.
3. **The cost table and the pool** (above): paste the rows as the target's `NTT_COSTS` in
   `preset.rs`, with `POOL_COST_BOUND` and `POOL_SIX_PRIME_LENGTHS` from the search, and
   `POINTS32` as the build and the bounds test say.
4. **The rows**: `tune -- --all --thorough --rows --threads 1,2,4,<cores>,<threads> --max-limbs
   4194304`, every width a process of its own. `--max-limbs` bounds the products it times, so the
   tier boundary cannot be found past it; give a product twice the memory it asks for (2^23 limbs
   takes 3 GB) or settle `wide` with `scripts/ab.py`, a process a side. `pool_from` moves a step or
   two of its ladder between runs: run the pool's part again (`--only pool`) and take a value every
   run was at or under. The cuts are refused on one noisy figure by design, so read each row's
   cuts against its neighbours' with `--compare` before settling them.
5. **The check**, against the pool unused (`never`), four ways and through the
   profiles. No line may read slower than the tie band (2%) in any: a row that loses to one
   thread has its floor too low.

   ```bash
   scripts/snap.sh x86                                   # the tree with the new block
   scripts/preset-check.sh x86 2 4 <cores> <threads>
   # `wide`: a product under the row no slower than on the pool's tier alone
   scripts/ab.py x86 x86 ntt_product_gated 1048576,4194304 --threads <threads> \
       --a-env NTT_GATES=preset --a-env NTT_TUNE=wide=never --b-env NTT_GATES=preset
   ALL=conv,product,square,transform,back,order,spectrum,tables
   cargo run --release --example tune -- --threads 2,4,<cores>,<threads> --work $ALL --compare "pool_from=never,pool_from64=never" ""
   # and with --pause 200, and with --pause 200 --inside
   ```

   `--work` matters: without it the spread is convolutions and products, and on the M1 rows
   passed that while a reordering took 1.4 to 1.6 times its time on one thread.
6. **The suite again**, then the block committed with a comment naming the machine and the date.
