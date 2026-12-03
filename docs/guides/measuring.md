# Measuring

Speed is judged and reported from operands of 2^14 limbs up. Every profiling pass's report, raw
output and patches are in `.prof-opt/<date>-<topic>/` (git-ignored, the development machine
only): read the relevant one before redoing a measurement.

## Before timing

- **Check the machine is idle** (`ps -Ao pcpu,comm | sort -nr | head`): other sessions run
  BigBits' tuner and tests on this M1.
- **The M1 is fanless, with 8 GB.** Once warm it runs 10 to 25% slower, and on the pool a single
  run moves 2 to 8%, so two versions are compared in pairs (below), never by one run of each. A
  60-bit product of 2^23 limbs is past what it times cleanly.
- **The i7** (a Core i7-8750H laptop: six cores and twelve threads, 16 GB, Linux, `powersave`
  governor with turbo) is timed on mains power with the desktop left running (its compositor
  takes under a tenth of a core). The tuner's figures read against themselves within 0.5 to 2%
  on one thread and 1 to 3% on a pool, but whole runs move: one of five runs of `profile_costs`
  read 7 to 10% high on every odd row and level on 2^k. So it too is compared in pairs. Its `.prof-opt/` holds
  only its own passes (`2026-11-30-x86-presets/`); the earlier ones are on the M1.
- **Rosetta's timings mean nothing**: it is for correctness only. Under Node add `--no-liftoff`
  to the runner.

## The profiles

`src/profile.rs` (test-only) holds the timings, all `#[ignore]`d. A figure is the least of many
samples.

```bash
cargo test --release profile_ -- --ignored --nocapture --test-threads=1
```

`profile_phases`, `profile_layers`, `profile_memory`, `profile_tables`, `profile_crt`,
`profile_small`, `profile_threads`, `profile_sweep`, `profile_cache`, `profile_costs` (the table
`NTT_COSTS` is made from; `tuning.md`), `profile_sizes64` (reads `NTT_FROM`, `NTT_TO`,
`NTT_OCTAVE`, `NTT_FITS`, `NTT_STOPS`) and `profile_passes64`.

**`profile_one`** prints one figure: `NTT_ONE` names it (its `match` in `profile.rs` lists every
kind: transforms, convolutions, products, CRTs, reorderings, spectrum calls, the device's) and
`NTT_N` its size.

```bash
NTT_ONE=convolution64 NTT_N=1048576 cargo test --release profile_one -- --ignored --nocapture
NTT_ONE=device_product NTT_N=1048576 cargo test --release --features wgpu profile_one -- --ignored --nocapture
```

- `NTT_GATES=preset` (the preset of the pool's width) or `NTT_GATED=1` (every call on the pool,
  pieces split from 2^14 points); without either, the one-thread preset.
- `NTT_TUNE="leaf64=1024,cut_core.least=8192"`: any fields by name, the crate's own too, so one
  build compares two values of a field. A field that can be off takes `never`
  (`NTT_TUNE=wide=never`).
- `NTT_LANES_CAP=1`: a lane (a word) at a time, so one build compares two forms.
- The lazy networks' kinds (`forward`, `backward` and their `64`s) are called directly from the
  test thread. `forward64` hands the network values under 16p, so a change to the stage a product
  runs shows in `convolution64` and `ntt_forward64`, not there.

## Other timings

```bash
cargo bench --bench ntt          # against the 63-bit crate this replaced
cargo run --release --features files,wgpu --example out_of_ram -- --limbs 67108864 --dir DIR
```

The benchmark's other side is `bigbits-ntt-old`, this repository at `fe508c3`, a dev-dependency
fetched by git (its first build needs the network); it and criterion are dev-dependencies
everywhere but WebAssembly. `out_of_ram` runs a product past memory from files in `DIR`: at 2^26
limbs that is about 10 GiB on disk (`design/gpu.md` 4), so check the free space first.

## Comparing two versions

`scripts/snap.sh <name>` saves the tree as a build of its own (its own target directory), and
`scripts/ab.py A B <kind> <sizes>` runs two builds, or one under two environments (`--a-env`,
`--b-env`), in turn, and prints the median of the paired ratios with its quartiles. `@one` and
`@pool` are its matrices. Pairing takes the machine's warmth and noise out of the ratios, not out
of the times.

```bash
scripts/snap.sh base                         # before the change
scripts/snap.sh new                          # after it
scripts/ab.py base new @one                  # the one-thread matrix
scripts/ab.py base base convolution64 65536,1048576 --b-env NTT_TUNE=leaf64=1024   # one build, two values
```

## Two measures of one call

A profile's figure is the least of many samples, its calls back to back, so the pool is awake for
them: the pool at its best. The tuner's (`tune --compare`) is a sample's mean, what a caller
typically pays; with `--pause 200` the calls have 200 µs of the caller's own work between them,
by which the pool's threads are asleep. Where calls are placed the two can disagree, so read a
change to placement by both.

## Reading a loop's code

- **A loop as short as `reduce_range`'s** (a load, two operations, a store) is unrolled to four
  vectors a turn, because where a build put it decided whether it took one cycle or two. A
  one-thread figure that moves with an unrelated change is first held against the code (the
  functions' instructions), then against a program of its own built on each tree
  (`.prof-opt/2026-11-25-placing/small.rs`).
- **Constants rebuilt every turn**: where a loop has more constant words than registers, LLVM
  rebuilds code constants each turn (`mov`/`movk`). Count them in a hot loop with
  `.prof-opt/2026-11-26-radix11/loops.py`, on a test binary built with
  `-C symbol-mangling-version=v0`. That is why radix 7's and the twisted radix 5's constants are
  the butterfly's own words, and not a rule for every constant: `ScaledCrt64`'s primes are
  cheaper as code constants (13% of the CRT).
- **Flags left as values**: after adding a kernel, run `.prof-opt/2026-11-30-api/flags.py` on a
  release build's disassembly to see that no loop tests a flag.
