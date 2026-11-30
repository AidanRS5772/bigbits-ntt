# Measuring x86-64

What to run on the i7 to give x86-64 its own presets. Until it is run, x86-64 takes the M1's
rows and the M1's cost table (`src/preset.rs`: the `x86_64` block starts from `m1` and names
only what it has measured for itself). Nothing here can be done under Rosetta: it runs AVX2
for correctness and its timings mean nothing.

Close what else is running, and plug the machine in. Each step says what it produces and
where that goes. Keep the raw output of every step (`tune.txt`, the cost runs, the checks):
`.prof-opt/<date>-x86-presets/raw/` is git-ignored and is where the M1's runs were kept.

## 0. What the machine is

```bash
lscpu | head -30                      # model, cores and threads, caches
grep -o 'avx2\|avx512f\|avx512dq' /proc/cpuinfo | sort -u
rustc --version
```

Record the model, the cores and threads, the cache sizes and whether it has AVX-512 (F and
DQ). The pool's widths to measure are 1, 2, 4 and the whole pool (its threads, and its cores
too where those differ).

## 1. The suite, natively

This is the first real run of the AVX2 kernels, and of the AVX-512 ones if the CPU has them.

```bash
cargo test                      # debug: the kernels' range and precondition assertions
cargo test --release
NTT_FUZZ=3000 cargo test --release test_any_tuning     # every field at random
NTT_FUZZ=300 cargo test test_any_tuning                # and with the assertions on
```

`test_vector_lanes_agree_with_one` and `test_kernels_agree_with_one_lane` print what was
**not** checked: on a CPU with AVX-512 nothing should be. The second holds every vector form
the machine has to a lane at a time and names the one that differs.

**The lanes are the build's.** A build with `RUSTFLAGS="-C target-cpu=native"` (or
`-C target-feature=+avx2`, `+avx512f,+avx512dq`) runs that form with no check at run time; a build
without them asks the CPU at each kernel call and takes the widest it has. Run the suite both
ways: they are two ways into the kernels. If a test fails here that passes on the M1 and under
Rosetta, it is a vector kernel, and a build with `-C target-feature=+avx2` alone (AVX2 even on
an AVX-512 CPU) says which width.

## 2. The cost table

Sizes are chosen by `NTT_COSTS`, a target's measured table. x86-64 has the M1's.

```bash
for i in 1 2 3; do
  NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored --nocapture > costs_$i.txt
done
python3 scripts/cost-table.py costs_*.txt        # the rows
cargo run --release --example pool_search -- crate   # the pool's two figures under them
```

Paste the rows as `NTT_COSTS` in the `x86_64` block of `src/preset.rs`, with
`POOL_COST_BOUND` and `POOL_SIX_PRIME_LENGTHS` from what the search prints (the tests hold
the crate to them). The pool of primes itself was chosen for the M1's table, under which its
worst transform is 1.26 of the least (`docs/design/cpu.md` 2.2); if this table puts it well past
that, say so rather than changing the pool.

## 3. The tuning

```bash
cargo run --release --example tune -- --all --thorough --rows \
    --threads 1,2,4,<cores>,<threads> --max-limbs 4194304 | tee tune.txt
```

On the M1 the sizes take ten minutes and a pool's three fields a few minutes a width; the
cuts and the tier boundary are the long part. It measures the sizes on one thread, then for
each pool (a process of its own a width) how small a block of a transform on the pool is
still split (`split_from`), the work from which a call uses the pool at all (`pool_from`,
and `pool_from64` for the 60-bit tier's own calls), how a pass is cut under them, those
again, where a product changes tier and whether the 60-bit tier's passes go two a trip. All of it is timed from the tuner's own thread, which
is outside the pool, as a caller's is.

`split_from` is a sweep of powers of two over large calls. On the M1 it is 4,096 points at
every width, and flat for an octave either side on two and four threads; on eight, where
half the cores are slow, coarser is much worse (32,768 is 10% behind and no split at all a
half), so look at the whole list and not only the value chosen.

`pool_from` is not swept: at each size a transform has, a convolution on the pool's tier
and a product are timed with the field at that size against the field shut, and the field
goes where the sizes above it gain the most between them with none of them slower. **It is
read twice a size**, the calls back to back and the calls with 200 microseconds of the
caller's own work between them (`--pause`), by which the pool's other threads are asleep,
and it goes where both gain in both: a caller is in either, and the crate cannot tell which.
`pool_from64` is the same ladder on the 60-bit tier's convolution, square and transform; on
the M1 it is 13,824, 27,648 and 73,728 points of work on two, four and eight threads, the
same in two runs. The
output shows every size's two readings, which is the thing to read before trusting a row:
`pool_from` should sit just above where the second reading of any of the three turns from a
loss to a gain. It moves by a step or two of the ladder between runs, so run the pool's
part two or three times (`--only pool`, a few minutes) and take a value that all of them
were at or under. On the M1 that is 30,720 points of work on two threads (a convolution of
10,240 points), 49,152 on four and 98,304 on eight; a machine whose cores are all alike
should not need eight's to be twice four's.

**The cuts are swept on the worse of the same two readings**, over the work each touches
from the row's floor up (squares for the light cut, a caller's own transforms for
`cut_last`), and a value that leaves any figure slower by that reading does not take the
field. That is a strict rule on purpose, and the price is that it can refuse a real gain on
one noisy figure: the calls-apart readings of the same code move by 5 to 7% a figure. On
the M1 it moved one field (four threads' light cut, 8,192 to 4,096 points a stretch) and
refused the count that goes with it, and eight threads' count, which `--compare` read all
four ways (step 4's commands, the row before as A) then showed to gain 5 to 20% more on
four and 1 to 19% on eight and lose nothing. So after
the sweep, read each row's cuts against its neighbours that way before settling them.
It ends with the rows for `src/preset.rs`: paste `BASE` and `PRESETS` into the `x86_64`
block, with a comment naming the machine and the date. `--max-limbs` bounds the products it
times, and the tier boundary cannot be found past it: on the M1 the boundary is at 2^23
limbs an operand on one thread and 2^22 on four and eight. A product of 2^23 limbs takes
3 GB with both tiers' tables in the one process, and on the M1's 8 GB a reading there was
once 35% out, so give it twice the memory it asks for or settle the last step with
`scripts/ab.py` (a process a side), as the M1's one-thread row was.

Two fields to look at by hand in its output:

- **The 60-bit tier's lanes** (no longer a field: the form is the build's). AVX2's four lanes
  take ten 32-bit multiplies for a product that a word does in three 64-bit ones, so a word at
  a time may win. Time `convolution64` at 2^12, 2^16 and 2^20 points with and without
  `NTT_LANES_CAP=1` in the test binary (`scripts/ab.py x86 x86 convolution64 ... --b-env
  NTT_LANES_CAP=1`); where a word wins, `Vector64` (`field.rs`) is to take `u64` on that build.
- **`prefetch_from`, `tile_ask_from`**: they will read "kept" whatever their value, because
  only AArch64 asks ahead (`Lanes::prefetch` and `ahead` are empty elsewhere). To find out
  whether asking pays here, those two need an x86 form first (`_mm_prefetch`); that is a
  change to the code and not to a preset.

## 4. What a preset must show before it goes in

```bash
scripts/snap.sh x86                                   # the tree with the new block
scripts/preset-check.sh x86 2 4 <cores> <threads>     # each row against the pool unused, and all of it
scripts/ab.py x86 x86 ntt_product_gated 1048576,4194304 --threads <threads> \
    --a-env NTT_GATES=preset --a-env NTT_TUNE=wide=18446744073709551615 --b-env NTT_GATES=preset
```

```bash
M=18446744073709551615
ALL=conv,product,square,transform,back,order,spectrum
cargo run --release --example tune -- --threads 2,4,<threads> --work $ALL --compare "pool_from=$M,pool_from64=$M" ""
cargo run --release --example tune -- --threads 2,4,<threads> --work $ALL --compare "pool_from=$M,pool_from64=$M" "" --pause 200
cargo run --release --example tune -- --threads 2,4,<threads> --work $ALL --compare "pool_from=$M,pool_from64=$M" "" --pause 200 --inside
```

`--work` matters: without it the spread is convolutions and products, and on the M1 the
rows passed that while a spectrum's reordering took 1.4 to 1.6 times its time on one
thread, because a reordering was counted as work it does not have.

Two measures, because they differ: the check goes through the profiles, whose figure is the
least of many samples of calls back to back, and `--compare` is the tuner's own, a sample's
mean, which can also put the caller's own work between the calls (`--pause`) and call from
one of the pool's threads (`--inside`). **Against the pool unused no line should read slower
by more than the tie band (2%) in any of them**: a row that loses to one thread has
`pool_from` (or `pool_from64`) too low, and with the calls apart is where it shows. Under
its floor every line is the same code on both sides and reads 1.00.
`ntt_product` under a row should be no slower than the pool tier alone at any size. On the
M1 this check found two mistakes in how the tuner measured that the tuner's own output did
not show, so do not skip it. Then all the test commands of step 1 again, and commit the
block, and keep `tune.txt` and the cost runs with the other raw output.

## 5. What stays the M1's

`QUOTIENT_STEP` is false off AArch64 and is not a measurement: the vector forms bring a word
under 2p by conditional subtracts. The 30-bit tier's vector width is the build's (`NTT_LANES_CAP`
times a narrower one in the test binary); if AVX2 beats AVX-512 on this CPU for that tier, the
answer is a build with `+avx2` alone.
