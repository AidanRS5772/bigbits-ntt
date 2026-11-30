# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`bigbits-ntt` is the transform core of BigBits (a big-integer library), split out as its own
crate: number-theoretic transforms mod a pool of eight primes under 2^30 in SIMD lanes, and mod
three primes under 2^60 on whole 64-bit limbs, with the CRT, behind two levels of plans
(`Product`; `Convolution` and `SpectrumPlan`). Either tier also runs on a GPU through wgpu (the
`wgpu` feature), and from files past memory (the `files` feature). The caller lends every buffer.

**The API and the feature set are final for now** (the user's word, 2026-11-30): nothing a
caller sees should change for a while. The internals are not frozen: kernels, backends and
code structure still change, the GPU path's move to CubeCL among them (`docs/cubecl-plan.md`).

Where things are written down:

- `README.md`: the calling contract, with worked examples that are doctests.
- `docs/design.md`: how both CPU tiers work, why, what they measured, what was tried and dropped.
- `docs/gpu.md`: the wgpu path. `docs/cuda-plan.md`: a CUDA backend, planned, never built.
  `docs/cubecl-plan.md`: the GPU kernels moved to CubeCL, which would also give CUDA; planned,
  with a probe of CubeCL 0.11.4 on the M1 (`.prof-opt/2026-11-30-cubecl/`).
- `docs/tuning-x86.md`: the run that would give x86-64 its own presets and cost table.
- This file: commands, the code's map, the rules the code keeps, and how to measure and test.
- `.prof-opt/` (git-ignored, this machine only): every profiling pass's report, raw output and
  patches by date. Read the relevant one before redoing a measurement.

## What it is optimized for

**Large inputs: operands of about 2^14 limbs and up** (the user's number). That is around where
FFT methods begin to fail, so it is where this crate is the one in use. Some inefficiency under
that is fine.

- Do not add a cache, a table or a fast path whose gain is only at small sizes, and do not chase
  a slowdown of a 16- or 64-point call. Judge and report speed from 2^14 limbs up.
- The twiddle caches are built on demand and kept for the process: 80 bytes a limb of the largest
  operand on the 30-bit tier, 96 on the 60-bit tier. Nothing frees them. `leaf_roots64` keeps
  about a 64th of the 60-bit tier's, 12 to 18% slower. A GPU keeps its own tables (8 bytes a
  point a prime, 16 on the 60-bit tier, made on the device) and buffers as large as the largest
  product it has run.

## Commands

```bash
cargo build
cargo test                                         # in-crate, src/tests.rs; NEON on Apple silicon
cargo test test_ntt_crt_returns_the_coefficient    # one test (tests::<name>)
cargo test --release                               # no debug_asserts: see "Unchecked code"
cargo test --features files                        # the calls on files (tests::files)
cargo test --doc                                   # the plans' rustdoc examples and the README's
cargo run --example api_tour                       # every public name used once and checked
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin   # the AVX2 kernels, asked of the CPU
RUSTFLAGS="-C target-feature=+avx2" cargo test --target x86_64-apple-darwin   # AVX2 fixed at compile time
cargo test --target x86_64-apple-darwin            # x86-64 with no AVX2: one lane at a time
NTT_FUZZ=3000 cargo test --release test_any_tuning      # every field of a tuning at random
cargo bench --bench ntt                            # against the 63-bit crate this replaced
cargo run --release --example pool_search          # how the pool was chosen (`-- crate`: ours alone)
cargo run --release --example tune                 # a `Tuning` for this machine (`-- --all`: every field)
cargo run --release --example tune -- --compare "split_from=8192" "" --threads 8   # two tunings, typical time
cargo test --release profile_ -- --ignored --nocapture --test-threads=1   # where the time goes
scripts/snap.sh base && scripts/ab.py base base @one    # two builds (or settings) timed in turn
scripts/snap.sh rows && scripts/preset-check.sh rows    # what a preset's rows must show

# WebAssembly, with its SIMD kernels, under Node's WASI (drop RUSTFLAGS for the one-lane build)
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib

# The GPU path (the `wgpu` feature): Metal on the M1. Under Rosetta, where the CPU's policy is
# Shoup's, the 30-bit device is held to the CPU's words with ==.
cargo test --features wgpu device                  # tests::device, both tiers
cargo test --features wgpu device64                # the 60-bit tier's alone
cargo test --target x86_64-apple-darwin --features wgpu device
cargo run --release --features wgpu --example tune -- --only device --threads 1,8
NTT_ONE=device_product NTT_N=1048576 cargo test --release --features wgpu profile_one -- --ignored --nocapture
cargo run --release --features files,wgpu --example out_of_ram -- --limbs 67108864 --dir DIR   # past memory, from files
```

- Rosetta runs AVX2 but only reports it with `ROSETTA_ADVERTISE_AVX=1`. Without it a generic
  x86-64 build takes the one-lane fallback, and `test_vector_lanes_agree_with_one` prints that
  the AVX2 lanes were not checked. Run both x86-64 forms above: they are two ways into the
  kernels. Rosetta is for correctness only: its timings mean nothing.
- **AVX-512 cannot be run on this machine** and has never run, in either tier. Its kernels are
  the generic ones, the x86-64 build compiles them, and `test_shuffle_tables` checks the tables
  its shuffles go by. Everything else about it is first exercised on a CPU with AVX-512F (and
  DQ, for the 60-bit lanes).
- WebAssembly needs `rustup target add wasm32-wasip1`. Bun's WASI crashes partway through the
  suite; Node's and wasmtime's run it. `usize` is 32 bits there: a shift on a `usize` must stay
  under 32.
- Developed on Rust 1.95; there is no `rust-toolchain` file.
- `cargo clippy` reports nothing on any target or feature set (aarch64 with and without
  `files,wgpu`, x86-64, wasm32 with and without `simd128`): where a lint's rewrite changed a
  kernel's code it is kept with an `#[allow]` that says what was measured. Keep it clean.
  `cargo fmt --check` is not clean and not a gate: don't run `cargo fmt` over the crate inside an
  unrelated change.
- The README's Rust examples are doctests (`ReadmeDoctests` in `lib.rs`). A fence that is not
  Rust needs its language (`bash`, `toml`), or rustdoc takes it for Rust.
- `benches/ntt.rs` measures against `bigbits-ntt-old`, a dev-dependency on this repository at
  `fe508c3` (three 63-bit primes), fetched by git: the first bench build needs the network. It
  and criterion are dev-dependencies everywhere but WebAssembly.

## The code's map

| File | What it holds |
|---|---|
| `src/lib.rs` | the public names; `Tuning` (the `tuning!` list: each field's doc, range, getter and setter); `placed`, where a call is put on the pool or not; the crate's `join` |
| `src/field.rs` | the primes (`ntt_pool!`, `P1`..`P8`, `Q1`..`Q3`), their const-evaluated constants, the 30-bit policy (`Reduce`, `Lazy`, `Rounded`, `Red`), `Lanes` and `Lanes64` with every backend, `by_arch!`, `on_lanes64`, `Flag`/`typed!` |
| `src/twiddles.rs` | tables and the process's caches, both tiers |
| `src/transform.rs` | the networks (`transform32`, `transform64`), every kernel, `stretches`, `steps64`, the reduced transforms and reorderings for the tools |
| `src/convolution.rs` | load, forward, pointwise, backward; `Product`, `Convolution`, `Shape`, `plan`, `product_on` |
| `src/spectrum.rs` | `SpectrumPlan`, `Spectrum`, the storage kinds, the shift's twist |
| `src/size.rs` | sizes, `ntt_sizes32`, `cyclic32`/`64`, `Bound`, `NttError` |
| `src/crt.rs` | `CRT32`, `CRT64` and their scaled, signed forms |
| `src/preset.rs` | each target's preset rows, cost table and `QUOTIENT_STEP` |
| `src/gpu.rs` + `src/*.wgsl` | the `wgpu` path, both tiers; the kernels are generated here |
| `src/files.rs` | the `files` feature |
| `src/tests.rs`, `src/profile.rs` | the tests; the timings (`#[ignore]`d) |
| `examples/` | `api_tour`, `tune`, `pool_search`, `out_of_ram` |
| `scripts/` | `snap.sh`, `ab.py`, `preset-check.sh`, `cost-table.py`, `wasi-run.mjs` |

One flow: `field` → `twiddles` → `transform` → `convolution` → `crt`, with `size` choosing primes
and lengths. Every 60-bit item is suffixed `64` and lives in the same modules. A name the tiers
share carries `32` or `64` (`cpu32`/`gpu64`, `NTTPrime32`/`64`, `ntt_convolution32`/`64`); a
public name over both carries none (`Product`, `Convolution`, `SpectrumPlan`); a name only one
tier has keeps its own (`NttSizes`, `P1`). The user kept that rule over one generic type.

## The public API

- **`lib.rs` lists the public API by name, and that list is all of it**: 12 names. `Product`;
  `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`, `Bound`, `Sign`, `DeviceStorage`,
  `SpectrumStorage`; `NttError`, `Tuning`, `Cut`. The modules are private, so a `pub` item inside
  one is the crate's own unless `lib.rs` names it. Adding to the API is adding to that list, on
  purpose.
- **`dev` is exported but hidden** from the docs, for the benchmark, the tuner, the pool search
  and the profiles, and is not API: the old per-prime calls (`ntt_product`, the convolutions,
  `ntt32`/`ntt64`, the reorderings, `NttSpectrum`, the CRTs, the tables, the primes and their
  traits, `gpu_adapter`).
- **No prime is public.** `NTTPrime32`/`NTTPrime64` are sealed, each a name over a supertrait that
  is not exported (`Prime32`, `Prime64`).
- A plan fails at once with an `NttError` and states every buffer's length. **Lengths assert in
  release too**: those checks guard the kernels' raw pointers. Words outside a range are
  `debug_assert`s only, and no public call takes a lazy word from a caller.
- **The caller lends all memory**: scratch, spectrum storage, the 32-bit tables of `cpu32_in`,
  scratch files. Do not add allocating forms without asking.
- The spelling `Twidles` in the table names is the name, not a typo to fix in passing.
- A single-prime level (`Ntt32`, `Ntt64`) was built and removed on 2026-11-29; its code is at
  `.prof-opt/2026-11-29-level3/`.

## The consumer: BigBits

BigBits (checkout at `../BigBits`, github.com/AidanRS5772/BigBits) is the crate's one user.

- **It does not build against this crate yet.** It is pinned to `fe508c3`, the 63-bit crate, and
  its glue (`src/utils/mul.rs`, `verify.rs`) is written for that. Moving it over is its own piece
  of work: `mul.rs` does `use bigbits_ntt::*` and reached into what is now private, its own
  `Shape` would shadow the crate's under the glob, and `verify.rs` reads primes that are not
  public (it should check mod primes of its own).
- It depends on this crate by `git` + `rev`, so cargo there builds a fetched copy. To build it
  against this checkout, from there (the override rewrites its `Cargo.lock`; never commit that):

  ```bash
  cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
  ```
- `rayon` is kept at the version BigBits uses so both run on one global pool.
- BigBits' batch multiplier is what `SpectrumPlan` is shaped for; its batch bound falls from
  2^186 to 2^176 under the crate's 2^177 (the user accepted that over more primes).

## Rules the code keeps

### Arithmetic

- **The 30-bit tier's multiply by a known factor is the target's**, by one `cfg`: `Red` is
  `Rounded` on AArch64 and `Lazy` (Shoup's) elsewhere. Everything else goes by the policy's
  `Reduce::ROUNDED`. A table's second word comes from `factor`, `factors_on` or `factor_of`
  only; don't build one any other way. (`load_residue` and `scale_on` use Shoup's everywhere.)
- **Every butterfly is written in the policy's steps** (`add`, `sub`, `fold`, `narrow`, the
  products, `gs`, `ct`), each asserting its range in a debug build. `P_INV` is the *negative*
  inverse on the 30-bit tier and the *positive* one on the 60-bit tier.
- **Every form of a kernel does the same steps on the same values**, so one lane and every
  vector form agree to the bit, lazy excess included, and `test_kernels_agree_with_one_lane`
  holds them with `==`. A kernel change that reorders or replaces a step must do so in every
  form, the GPU's included.
- **The 60-bit primes must stay above 2^59** (the list asserts it): F = floor(2^123 / p) must
  fit a word, a limb must be under 32p for the load, and the quotient step's bound is 65/64 p.
  A word holds 19.95p of the largest, so 16p is all the lazy schedule has.
- **Two things a target fixes are consts, not fields**: `NTT_COSTS` (with the pool search's two
  figures) and `QUOTIENT_STEP` (it changes lazy words). Both in `preset.rs`.
- **The 60-bit stages' bounds sit at the edge**: a fold left out of a backward radix-3, 5 or 7
  stage fails the release tests too; `dft7`'s fold from 16p is held only by its debug
  assertion.
- **Constants in a 60-bit butterfly**: where a loop has more constant words than registers, LLVM
  rebuilds code constants every turn (`mov`/`movk`), so radix 7's and the twisted radix 5's are
  the butterfly's own words. Not a rule for every constant: the primes in `ScaledCrt64` are
  cheaper as code constants (13% of the CRT). Find such loops by counting `mov`/`movk` in the
  hot loop (`.prof-opt/2026-11-26-radix11/loops.py`, on a test binary built with
  `-C symbol-mangling-version=v0`).

### Lanes, inlining and flags

- **The lanes are the build's**: `Vector` and `Vector64` are `cfg` aliases (NEON, `Wasm`,
  `Avx512`/`Avx2`, one lane). `by_arch!` and `on_lanes64` run a kernel in them with nothing
  decided at run time, except on **x86-64 built without AVX2**, which asks the CPU
  (`is_x86_feature_detected!`) and runs AVX-512 or AVX2 in `#[target_feature]` wrappers, and in
  **test builds**, where `cap_lanes` (process-wide) runs a narrower form. There is no lane cap
  in the library a caller builds.
- Because a generic x86-64 build compiles only what inlines into a wrapper for AVX2:
  - a kernel and everything it calls is `#[inline(always)]`, with no closures holding vector
    work (`Kernel64::run` and everything under it too);
  - anything hot that does not go through `by_arch!`/`on_lanes64` is baseline x86-64;
  - `Avx2` and `Avx512` exist only inside their wrappers, or in a build that enables them.
- A new backend is an impl of `Lanes` (or `Lanes64`) and the target's alias.
- **Flags are types.** No kernel's loop tests a flag it was given: a flag is `On`/`Off` (`Flag`)
  or a const generic, turned from a value once by `typed!` (the user's rule; as types a 30-bit
  spectrum's terms ran 1.15 to 1.39 times as fast on one thread). After adding a kernel, run `.prof-opt/2026-11-30-api/flags.py` on a release
  build's disassembly. The one measured exception: the reordering's `interleave` keeps `turn`
  and `back` as values.

### Transforms

- **Backward is the forward network transposed on the same roots**, so backward after forward is
  n·x[−j]; a convolution loads limb j at slot (n − j) mod n. There is no inverse table, no
  scratch, no bit reversal.
- **Never call `ntt32` or `ntt64` from a convolution or a product.** They are `transform32`/`64`
  and one more pass (residues in and out, backward the inverse), for the tools; the pass is 5 to
  16% of a transform.
- **The spectrum stays in the stages' order.** The reordering (`ntt_natural_order`) and the view
  (`NttSpectrum`) are the tools'. Do not fold either back into a transform.
- **The 60-bit network and `steps64` change together.** `steps64` lists the CPU's network for the
  GPU; `test_steps64_are_the_network` holds them together with no device.
- **A loop as short as `reduce_range`'s** (a load, two operations, a store) is unrolled to four
  vectors a turn, because where a build put it decided whether it took one cycle or two. A
  one-thread figure that moves with an unrelated change is first held against the code (the
  functions' instructions), then against a program of its own built on each tree
  (`.prof-opt/2026-11-25-placing/small.rs`).

### Tables and caches

- One cache a prime for the process (`RwLock`): a call finds its tables under the read lock or
  builds what is missing under the write lock, and holds no lock once it returns. **Never hold
  one across a transform**: a thread blocked in a rayon join can run another transform that
  needs the same cache.
- No table, cache or constant for small sizes (see above): each prime's core twiddles to 2^10
  points as a constant and a table of every length's cheapest primes were taken out for that.

### Threads

- **One function decides where a call runs** (`placed`, `lib.rs`), for every call that can split.
  Each call hands it its work in points (a transform n, a convolution 3n, a square 2n, a product
  its primes' convolutions; a reordering `reorder_work`; a spectrum's term its points over
  `SHIFTED32`/`PLAIN32` or `SHIFTED64`/`PLAIN64`) against its tier's floor (`pool_from`,
  `pool_from64`). Under it the call runs where it is and nothing splits; over it the call gets
  `Tuning::pooled` and runs on the pool (taken there once from outside it).
- **A new kind of call needs its count measured**, not assumed: time it on the pool against off
  it at every size (`tune --compare "pool_from=18446744073709551615" "pool_from=1" --work ...`,
  back to back and with `--pause 200`).
- **Do not bring back a threshold that is right only in a tight loop.** Whether a split near
  break-even pays depends on whether the pool is awake, which only the caller knows; so there is
  one high floor, and smaller work is the caller's to spread (the user's decision, replacing ten
  gates). `docs/design.md` section 5 has the measurements.
- On the pool, whole transforms always run side by side (a product's primes, a convolution's two
  forward transforms); a block splits from `split_from` (`Tuning::splits`, `core_splits`, never a
  core under 256 points); a pass that is not a transform is cut by `stretches` with a `Cut`
  (`cut_light`, `cut_stage`, `cut_core`, `cut_crt`, `cut_last`). `cut_last` stays separate from
  `cut_light`: nothing follows that pass, and cut as finely as a load it was 12 to 15% slower.
- The crate asks rayon four things, all in `lib.rs`: `join`, `scope`, whether the calling thread
  is a pool's, whether the pool is one thread. A caller-supplied pool would replace exactly these.
- **Code under a public call is handed a tuning and splits by it**, so a test or profile that
  calls `transform32`, `transform64` or the like directly passes the pooled form (`SPLIT`).

### Tuning

- **Every number that changes speed and nothing else is a field of `Tuning`** (40 of them), not a
  `const` of the crate's (the user's rule). A new speed-only number is a new field.
- **The setters are the only way in** (`with_<field>`, `with_named`), each bringing its value
  into the range the kernels take, so no tuning can break an unchecked kernel. A field's range
  is in its doc in the `tuning!` list.
- **Every tuning gives the same residues and limbs**, and `test_any_tuning_gives_the_same_results`
  holds the crate to it (each field at its ends, outside them, and at random). **A new field goes
  in that test's `ends`.**
- **Presets** (`preset.rs`): `preset(threads)` is the row of the greatest thread count at or under
  it, built from `Tuning::FLOOR` by the setters. `m1` holds the M1's rows (1, 2, 4, 8) over one
  `BASE`; aarch64 is `m1`, and x86-64, WebAssembly and other targets start from `m1` and shadow
  what they have measured. Row 1 never touches the pool (asserted at compile time).
  `device_from`, `device_wide`, `trip` and `leaf_roots64` are never in any row: a caller opts in.
- **How the tuner settles a field** (`examples/tune.rs`): a size or a cut by a sweep, on pairs
  timed in turn; a threshold (`pool_from`, `pool_from64`, `wide`) a size at a time over every
  size a transform has, never by a sweep; `pool_from` and the cuts on the worse of two readings
  (back to back, and 200 µs of the caller's own work apart); `wide` only where the 60-bit tier
  wins by 5%. **Read a finished row on all kinds of work** (`--work
  conv,product,transform,back,square,order,spectrum`, all four ways: from outside and `--inside`,
  back to back and `--pause 200`), then through the profiles (`scripts/preset-check.sh`):
  rows have passed on convolutions while a reordering lost.
- **A profile's figure and the tuner's are two measures**: the least of many samples (the pool at
  its best) against a sample's mean (what a caller typically pays). Where calls are placed they
  can disagree; read a change to placement by both.

### Sizes and the pool

- The 30-bit tier chooses sizes and primes by `NTT_COSTS`, a measured table per target. To
  measure it again: three runs of `NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored
  --nocapture > costs_N.txt`, then `python3 scripts/cost-table.py costs_*.txt`, then the pool
  search, then the tests.
- The pool depends on the table. To change it, edit `ntt_pool!`, rerun `pool_search` (`-- crate`
  prints the crate's figures), and fix `test_ntt_sizes`, `POOL_COST_BOUND` and
  `POOL_SIX_PRIME_LENGTHS`. The search has the selection written a second time and checks it
  against `ntt_sizes32` each run.
- **Since 27 became a size the search no longer picks the crate's pool** (run 2026-11-30): the
  crate's worst transform is 1.26 of the least, past the search's 1.25, and another pool of eight
  ranks first by 0.04% of mean work. The test bound is 63/50 for that; the pool was kept.
- `NTT_MAX_LEN` (2^23) is the pool's guarantee. Past its reach `ntt_sizes32` returns
  `NttTooLarge`, and the 60-bit tier is the one there is. **The two tiers stay separate calls.**

### The GPU path

- **The kernels are the CPU's steps, word for word** (`Lazy`'s on the 30-bit tier, the 60-bit
  tier's own on every host). The tests hold the device to the CPU with `==` where the CPU's
  policy is Shoup's and on the 60-bit tier everywhere, by residue and range on AArch64's 30-bit
  tier. Run the x86-64 build under Rosetta (which has Metal) for `==` on the 30-bit tier.
- **No loop in a kernel that indexes registers by it**: naga's loop counter makes Metal keep
  the loop and spill what it indexes. `gpu.rs` writes every such kernel out for its pipeline;
  a new one is written the same way.
- **What a pipeline binds is one string** (`Key::access`, one of `ACCESS`; the CRT's
  `CRT_ACCESS`). A new kernel is one more string, or an existing one.
- **A grid is sized by its own pipeline's workgroup** (`Job::push` reads `key.group()`). Sizing
  by the other tier's once made whole tiles wrong at random.
- **One device for the process, behind one lock. Hold the lock until the mapped buffer is
  read**, or another thread writes into it while it is mapped (the suite once failed one run in
  three that way).
- **The 60-bit tier declines only for a fault.** Too large is held a smaller way (`Mode64`:
  whole, one prime's tables, rows, out of core, then out of core on halved pieces). Out of memory
  is told before validation errors (`scoped`), or a shortage would decline. A decline partway
  leaves outputs written, and the CPU writes them all again.
- **Spectra on the device wait only for the way back.** Nothing else may wait on the queue: a
  mapped upload waits for its buffer's last user, so a forward's limbs go through two buffers in
  turn (`upload_till`) and a term's twist through the queue's own write (`Gpu::write`).
- `Product` on the device carries into its own limbs in every way it holds a product, so its
  scratch is the plan's alone with or without `wgpu`.

### Files

Every file call runs `leaf_roots64 = 0` on top of the caller's tuning (`Convolution::lean`: a call
past memory must not hold 96 bytes a limb of tables). Outputs are preallocated (`F_PREALLOCATE`,
`posix_fallocate`) so a full disk is an `Io` error and not a SIGBUS in a mapped write; a scratch
file is `create_new` and removed on every exit. Not on WebAssembly or big-endian targets.

## Unchecked code

The kernels work on raw pointers with no bounds checks, and their preconditions (a valid length,
tables that reach it, ranges a whole number of vectors) are `debug_assert!`s only, as are the
lazy forms' value ranges. Break one and a debug build panics where a release build reads or
writes out of bounds, or silently wraps a lane. Judge a change to them in a debug build first,
then run the release and x86-64 configurations. A tuning cannot break one: its setters keep every
field in range.

## Measuring

`src/profile.rs` (test-only) holds timings, all `#[ignore]`d: `profile_phases`, `profile_layers`,
`profile_memory`, `profile_tables`, `profile_crt`, `profile_small`, `profile_threads`,
`profile_sweep`, `profile_cache`, `profile_costs` (the table `NTT_COSTS` is made from),
`profile_sizes64` (`NTT_FROM`, `NTT_TO`, `NTT_OCTAVE`, `NTT_FITS`, `NTT_STOPS`) and
`profile_passes64`. A figure is the least of many samples.

**`profile_one`** prints one figure: `NTT_ONE` names it (its `match` in `profile.rs` lists every
kind: transforms, convolutions, products, CRTs, reorderings, spectrum calls, the device's) and
`NTT_N` its size. The settings it reads:

- `NTT_GATES=preset` (the preset of the pool's width) or `NTT_GATED=1` (every call on the pool,
  pieces split from 2^14 points); without either, the one-thread preset.
- `NTT_TUNE="leaf64=1024,cut_core.least=8192"`: any fields by name, so one build compares two
  values of a field.
- `NTT_LANES_CAP=1`: a lane (a word) at a time, so one build compares two forms.
- The lazy networks' kinds (`forward`, `backward` and their `64`s) are called directly from the
  test thread. `forward64` hands the network values under 16p, so a change to the stage a product
  runs shows in `convolution64` and `ntt_forward64`, not there.

**To compare two versions**, one run of each is not enough: `scripts/snap.sh <name>` saves the
tree as a build of its own (its own target directory), and `scripts/ab.py A B <kind> <sizes>`
runs two builds, or one under two environments (`--a-env`, `--b-env`), in turn and prints the
median of the paired ratios with its quartiles. `@one` and `@pool` are its matrices. On the pool
a single run moves 2 to 8%, and this fanless M1 runs 10 to 25% slower once warm, which pairing
takes out of the ratios and not out of the times.

- Check the machine is idle first (`ps -Ao pcpu,comm | sort -nr | head`): other sessions run
  BigBits' tuner and tests here.
- A profile's calls are back to back, so the pool is awake for them; what a tuning does for a
  caller with work between calls is `tune --compare ... --pause 200`.
- A 60-bit product of 2^23 limbs is past what this 8 GB machine times cleanly.
- Under Node, add `--no-liftoff` to the runner. Rosetta's timings mean nothing.

## Tests

`src/tests.rs` checks against ground truth (the sums the transforms stand for, the cyclic sum,
schoolbook products, a 192-bit CRT reference, a signed 256-bit schoolbook for spectra) and
against the one-lane form. BigBits' structured-operand tests do not run against this crate, so
this file carries the whole weight.

- **The tests run under tunings of their own**, never a preset: `SERIAL` (the pool never used),
  `ON_POOL` (every call on the pool, every piece split) and `SPLIT` (`ON_POOL.pooled()`, for
  code called below a public call), and `DEVICE` for the GPU. **`ON_POOL` has every floor at 0**:
  a floor added for a new kind of call must be opened there, or that call's tests stop reaching
  the pool without failing.
- **A test that must reach a path asserts that it does** (`SPLIT.cut_stage.grain`, `pool_grain`,
  `fills64`, `gpu::core_passes`, `gpu::REACHED64`, `gpu::MODE64`, `gpu::PIECE64`), so a
  threshold or a tile shape that moves fails there instead of leaving the path unrun. After
  changing one, break the path on purpose and see a test fail.
- **Keep ground-truth tests dense.** A reference with a mostly-zero result cannot see a butterfly
  that was skipped (`dense_convolution_matches`).
- **The differential test cannot see a mistake every form shares**: the depth-first schedule is
  covered only by `test_large_convolutions_match_the_cyclic_sum`.
- **Sizes that reach a path are listed by hand** where a list would not: past a leaf
  (`SHORT_LEAF` for the composites in debug builds), each stage cut fine (`FINE`), the radix-9
  trip (`TRIP9`, held word for word to two passes by `test_radix9_trips_leave_the_same_words`),
  the 7·2^k and composite sizes in every list that walks the 60-bit sizes.
- **The size and pool tests are properties**, not lists: they hold for any cost table but for the
  search's two figures.
- **The GPU's tests** print "NOT checked" with no adapter, never pass in silence. The test hooks
  are thread-local (`gpu::NO_DEVICE`, `DECLINE`, `OOM64`). Planted faults each fail two or three
  of them.
- `works()` lists every public entry for the any-tuning test; a new entry goes there.
- The any-tuning test runs half its random tunings inside a `rayon::scope`. Under WebAssembly
  rayon makes the calling thread its one worker, so every call is "on the pool" and every join
  runs in turn.
- After restoring a file a planted fault changed, `touch` it: a restored backup has an old mtime
  and cargo keeps the faulted build.

## Tried and dropped

Each lost a measurement and was removed with the code only it reached (the user's rule: a losing
candidate is not kept dormant). Don't bring one back without a new reason.

- Ten placement gates tuned in a tight loop (one floor instead); a run-time lane cap
  (`set_ntt_lanes_cap`) and `Tuning::lanes64` (the lanes are the build's).
- Small-size constants: each prime's core twiddles to 2^10 points (`CoreFront`) and a table of
  every length's cheapest five primes (`CHEAPEST_FIVE`).
- Radix 11 on the 60-bit tier (code in `.prof-opt/2026-11-26-radix11/`); 31-bit primes;
  Goldilocks; Montgomery's product for the 60-bit roots.
- On the 60-bit tier: the load fused with the top pass on one thread, a butterfly of eight legs,
  trips of eight or ten layers, a convolution fused below the cache, asking for a tile ahead.
- Prefetching the 30-bit core's passes; sharing a mixed size's reordering cycles across the pool;
  the reordering's `turn`/`back` as const generics.
- On the GPU: turning naga's loop counter off instead of writing kernels out; a workgroup of its
  own for the 60-bit strided passes; reading the CRT's limbs back while it runs; pairing the
  60-bit tier's forward passes (nothing to share).
- The single-prime API level (`.prof-opt/2026-11-29-level3/`, with the 53-name API tour it
  replaced).
