# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`bigbits-ntt` is the transform core of BigBits (a big-integer library), split out as its own
crate: number-theoretic transforms mod a pool of eight primes under 2^30, in SIMD lanes, at 1, 3,
5, 9, 15 or 27 times a power of two points, one prime's cyclic convolution, the choice of primes and
sizes for a product, and the CRT that turns five or six residues into three limbs. Its public API
is two levels of plans (a product, carried into limbs; a convolution or spectra, exact as three
limbs a coefficient: "The public API" below), and the caller lends every
buffer; it keeps no thresholds of a big integer's. The README states the calling contract and has
worked examples. The design is `docs/ntt-30bit-simd.md`.

Above the pool's reach there is a second tier in the same modules, every item of it suffixed
`64`: three primes under 2^60 on whole 64-bit limbs, at the pool's sizes and at 7, 21, 25, 27,
45 and 135 times a power of two, a word at a time on AArch64 and in vectors of 64-bit lanes on x86-64 and WebAssembly
(`docs/ntt-60bit.md`, built on the CPU; see "The 60-bit tier" below). `docs/ntt-gpu.md` is the plan for running either tier on a
GPU. Of it, both tiers through wgpu are built, behind the `wgpu` feature (`src/gpu.rs`,
`src/gpu.wgsl`, `src/gpu64*.wgsl`; see "The GPU path" below). CUDA is not.

## What it is optimized for

**Large inputs: operands of about 2^14 limbs and up** (the user's number, 2026-11-25). That is
around where FFT methods begin to fail, so it is where this crate is the one in use. Some
inefficiency under that is fine.

- Do not add a cache, a table or a fast path whose gain is only at small sizes, and do not
  chase a slowdown of a 16- or 64-point call. Judge and report speed from 2^14 limbs up.
- Two such things were taken out on those grounds: a table of every product's primes (they
  are chosen at each call, about 150 ns) and each prime's core twiddles to 2^10 points as a
  constant (they are built when a table is). Together they were 130 KB. A 16-limb product
  is 18% slower for it and one on lent tables 41%; from 4,096 limbs the cost is 1% or
  less, and at 16,384 nothing that can be measured.
- The twiddle caches are built on demand and kept for the process: 80 bytes a limb of the
  largest operand on the pool's tier, 96 on the 60-bit tier. Nothing frees them. A 60-bit
  product whose leaves make their own roots (`leaf_roots64`, a caller's choice where memory
  is short: 12 to 18% slower) keeps about a 64th of that. A GPU (the `wgpu` feature) keeps its
  own beside them: 8 bytes a point a prime of tables on the pool's tier and 16 on the 60-bit
  tier, made on the device and none on the host for that tier, and buffers as large as the
  largest product it has run (the 60-bit tier lets them go where a product runs out of the
  device's memory).

## Commands

```bash
cargo build
cargo test                                         # in-crate, src/tests.rs; NEON on Apple silicon
cargo test test_ntt_crt_returns_the_coefficient    # one test (tests::<name>)
cargo test --release                               # no debug_asserts: see "Unchecked code" below
cargo test --features files                        # the calls on files (tests::files), memmap2's
cargo run --example api_tour                       # every public name used once and checked
cargo test --doc                                   # the plans' rustdoc examples
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin   # the AVX2 kernels, under Rosetta (asked of the CPU)
RUSTFLAGS="-C target-feature=+avx2" cargo test --target x86_64-apple-darwin   # AVX2 fixed at compile time
cargo test --target x86_64-apple-darwin            # x86-64 with no AVX2: one lane at a time
cargo bench --bench ntt                            # against the 63-bit crate this replaced
cargo run --release --example pool_search          # how the pool was chosen (`-- crate`: ours alone)
cargo run --release --example tune                 # a `Tuning` for this machine (`-- --all`: every field)
cargo run --release --example tune -- --compare "split_from=8192" "" --threads 8   # two tunings, typical time
scripts/snap.sh rows && scripts/preset-check.sh rows    # what a preset's rows must show
cargo test --release profile_ -- --ignored --nocapture --test-threads=1   # where the time goes
scripts/snap.sh base && scripts/ab.py base base @one    # two builds (or settings) timed in turn
NTT_FUZZ=3000 cargo test --release test_any_tuning      # every field of a tuning at random

# WebAssembly, with its SIMD kernels, under Node's WASI (drop RUSTFLAGS for the one-lane build)
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib

# The GPU path (the `wgpu` feature): Metal on the M1. As x86-64 under Rosetta, where the CPU's
# policy is Shoup's, the device is held to the CPU's words with ==.
cargo test --features wgpu device                         # tests::device, both tiers; the any-tuning test reaches it too
cargo test --features wgpu device64                       # the 60-bit tier's alone (test_device64_*)
cargo test --target x86_64-apple-darwin --features wgpu device
cargo run --release --features wgpu --example tune -- --only device --threads 1,8   # its fields and crossover
NTT_ONE=device_product NTT_N=1048576 cargo test --release --features wgpu profile_one -- --ignored --nocapture
NTT_ONE=device_product64 NTT_N=1048576 cargo test --release --features wgpu profile_one -- --ignored --nocapture   # the 60-bit tier there
cargo run --release --features files,wgpu --example out_of_ram -- --limbs 67108864 --dir DIR   # a product past memory, from files
cargo run --release --features files --example out_of_ram -- --limbs 16777216 --cpu --ram-only   # the CPU's, in memory
```

- Rosetta runs AVX2 but only reports it with `ROSETTA_ADVERTISE_AVX=1`. Without it a generic
  x86-64 build (which asks the CPU) takes the one-lane fallback, and
  `test_vector_lanes_agree_with_one` prints that the AVX2 lanes were not checked. A build with
  `RUSTFLAGS="-C target-feature=+avx2"` fixes AVX2 at compile time and runs it under Rosetta
  either way: run both, as they are two ways into the kernels ("Lanes"). Rosetta is for
  correctness only: its timings mean nothing.
- **AVX-512 cannot be run on this machine** (Rosetta stops at AVX2), and has not been run
  anywhere yet, in either tier. Its kernels are the same generic ones, the x86-64 build
  compiles and inlines them, and `test_shuffle_tables` checks the tables its shuffles go by.
  Everything else about it is first exercised when the suite runs on a CPU with AVX-512F
  (and DQ, for the 60-bit tier's lanes), where a generic build's `by_arch!` and `on_lanes64`
  pick it (or a build with `+avx512f`, `+avx512dq` fixes it) and
  `test_vector_lanes_agree_with_one` checks its lanes (it prints "NOT checked" elsewhere).
- The WebAssembly target needs `rustup target add wasm32-wasip1`. Bun's WASI crashes partway
  through the suite; Node's and wasmtime's run it. `usize` is 32 bits there: every size fits,
  but a shift count on a `usize` must stay under 32.
- Developed on Rust 1.95; there is no `rust-toolchain` file.
- `cargo clippy` reports nothing on any target or feature set as of 2026-11-30 (aarch64 with and
  without `files,wgpu`, x86-64, wasm32 with and without `simd128`): every lint was fixed or, where
  the rewrite changed a kernel's code, kept with an `#[allow]` that says what it measured. It is
  not a gate, but keep it clean. `cargo fmt --check` reports on the tree as it stands and is not a
  gate either, so don't run `cargo fmt` over the crate inside an unrelated change.
- The README's Rust examples are doctests (`ReadmeDoctests` in `lib.rs`, under `cfg(doctest)`),
  so `cargo test --doc` compiles and runs them beside the plans' rustdoc examples. A fence that
  is not Rust needs its language (`bash`, `toml`), or rustdoc takes it for Rust.
- `benches/ntt.rs` measures against `bigbits-ntt-old`, a dev-dependency on this repository at
  `fe508c3` (three 63-bit primes). It is fetched by git, so the first bench build needs the
  network. It and criterion are dev-dependencies everywhere but WebAssembly, where criterion
  does not build. On a CPU with both AVX-512 and AVX2 the benchmark times each.

## The consumer: BigBits

BigBits (checkout at `../BigBits`, repository github.com/AidanRS5772/BigBits) is the crate's one
user.

- **It does not build against this branch.** It is pinned to `fe508c3`, the 63-bit crate, and
  its glue in `src/utils/mul.rs` and `verify.rs` is written for that: three primes typed
  `P1..P3` over `u64`, `Montgomery<P>` buffers, transform scratch, `CRT32::scaled(n1, n2, n3)`,
  `reduce_mont` and `mod_mul32` on `u64`, `twidles_iter`. All of those changed or went here.
  Moving BigBits over is its own piece of work.
- It depends on this crate by `git` + `rev`, so cargo there builds its own fetched copy, never
  this checkout. To build it against this checkout, from there:

  ```bash
  cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
  ```

  That override rewrites BigBits' `Cargo.lock`; it is never committed.
- **`lib.rs` lists the public API by name**, and that list is all of it (12 names, the two
  levels of "The public API": `Product`; `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`,
  `Bound`, `Sign`, and for a GPU's spectra `DeviceStorage` and `SpectrumStorage` (2026-11-30);
  and `NttError`, the `Tuning` every call takes, its `Cut`). The user chose this
  on 2026-11-29 in place of 53 names that exposed every piece under a product, and the same day
  took out a third level, one prime's transform (`Ntt32`, `Ntt64`, `Form` and the primes with
  them): on primes a caller cannot choose it had little use. Its code and tests are kept at
  `.prof-opt/2026-11-29-level3/` (git-ignored, so on this machine only). The
  modules are private, so a `pub` item inside one is the crate's own unless `lib.rs` names it.
  Adding to the API is adding to that list, on purpose. No prime is public: the prime traits
  (`NTTPrime32`, `NTTPrime64`, now `dev`'s) are sealed, each a name over a supertrait that is not
  exported (`Prime32`, `Prime64`), which holds the constants and the cache.
  - **`dev` is exported but hidden from the docs,** for the benchmark, the tuner, the pool search
    and the timings, and is not API. It holds every old public name (`ntt_product`, the per-prime
    convolutions, `CRT32`/`CRT64`, `ntt_sizes32`, the tables, `ntt32`/`ntt64`, the reorderings,
    `NttSpectrum`, `with_ntt_prime`, the lazy `transform32`, `ntt_lanes`, `ntt_lanes64`, the
    primes and their traits, and under the `wgpu` feature `gpu_adapter`).
  - **BigBits will need repair:** its `mul.rs` does `use bigbits_ntt::*` and reached into much of
    what is now private. Its own `Shape` would also shadow the crate's under the glob,
    so it should import by name. Its `verify.rs` reads the old primes' constants, which are not
    public now; it should check mod primes of its own.
  - The spelling `Twidles` in the table names (now `dev`'s) is the name, not a typo to fix in
    passing.
- `rayon` is kept at the version BigBits uses so both run on one global pool.

## Architecture

Six modules, one flow: `field` (primes, arithmetic, lanes) → `twiddles` (tables) → `transform`
(`transform32`, and `ntt32` over it) → `convolution` (load, forward, pointwise product, backward) → `crt`, with `size`
choosing the primes and each one's length. Beside them, `lib.rs` holds the `Tuning` every call
takes and `preset` what each target has measured ("Tuning" below). Behind the `wgpu` feature a
seventh, `gpu`, runs a product of either tier on a GPU ("The GPU path").

**The pool and its types (`field.rs`).** The primes are one list, in `ntt_pool!`, which hands it
to whatever macro asks: `pool_primes!` makes each a unit struct implementing `NTTPrime32` (`P1` to
`P8`), with `NTT_POOL`, `NTT_POOL_EXP` and `with_ntt_prime`; `pool_caches!` in `twiddles.rs`
makes each one's table cache, a static. `NTTPrime32` is `P`, `IDX` and `cache()` alone; the rest
(`EXP`, `MAX_SIZE`, `R`, `P_INV`, `R_SQR`, `R_CUB`, and `Montgomery::G`, `G3`, `G5`, `W3`, `W5`,
`ROOTS`) is const-evaluated, which is why `lib.rs` allows `long_running_const_eval`.

A product picks primes at run time by index, and kernels are generic over the prime's type.
`with_ntt_prime(idx, f)` joins the two: `f` is an `NTTPrimeFn`, a struct with a generic `call`.

**Four kinds of arithmetic, all in `field.rs`.**

- `Montgomery<P>`, `#[repr(transparent)]` over `u32`, fully reduced: for constants, table
  building and tests. The hot paths do not hold their data in it.
- A multiply by a factor known ahead, of which there are two. Shoup's (`mul_shoup`): any x
  times w into [0, 2p), from the high half of x times w' = floor(w 2^32 / p). The rounded one
  (`mul_rounded`): a *signed* d times w into (-p, p), from the rounded high half of d times
  f = round(w 2^31 / p), which NEON has as one instruction (`vqrdmulhq_s32`) where Shoup's
  high half takes two widening multiplies and a shuffle.
- **Which multiply runs is the target's**, and one `cfg` says which: `Red` is `Rounded` on
  AArch64 and `Lazy` (Shoup's) everywhere else. Everything else goes by the policy's
  `Reduce::ROUNDED`: `factor(w, p)`, the second word every table and every `Shoup` constant
  holds, and the table builders (`factors_on`, `factor_of`), which work second words out
  without the division `factor` takes and are generic over the policy so the tests can hold
  both policies' to it. Don't build a second word any other way. (`load_residue` and `scale_on`
  use Shoup's on every target, with factors they make themselves.)
- The lazy forms, behind the `Reduce` policy. A value is **narrow** ([0, 2p)) or **wide**
  ([0, 4p)). The sums are the same under both policies: `add`, `sub` (narrow, narrow → wide),
  `fold` (wide → narrow), `narrow` (any lane → narrow, no multiply). The products are the
  policy's, each naming what it takes because the rounded multiply wants a signed operand:
  `mul_diff` and `mul_sum` (of two narrow values), `mul_wide`, `sub_mul` (the CRT's step), and
  the radix-2 butterflies whole (`gs`, narrow to narrow; `ct`, wide to wide). Every butterfly is
  written in those steps only, and each asserts its precondition in debug builds, so a
  butterfly that breaks a range fails there. The tests run both policies a lane at a time on
  every target. A fully-reduced policy for 31-bit primes would be a third impl.
- The pointwise product, a·b/2^32, is the policy's too (`Reduce::pointwise`): Montgomery's
  reduction under `Lazy` (two unsigned high multiplies, into (0, 2p)), and under `Rounded` the
  same reduction on NEON's signed doubling high multiply (six instructions for ten, into
  [0, 4p), which the backward transform takes). `P_INV` is the *negative* inverse of P mod
  2^32; both take the positive one.

**Lanes (`field.rs`).** `Lanes` is the vector trait the kernels are written over: `u32` (one
lane), `Neon` and `Wasm` (four), `Avx2` (eight), `Avx512` (sixteen). `mul_hi_rd`, the rounding
high multiply, is on `u32` and `Neon` only: the others' policy never calls it.
`FACTORS_IN_LANES` says whether a table's second words are built in those lanes: not in
WebAssembly's, where an engine makes a slow high multiply of two widening ones and a shuffle,
nor a lane at a time, where one 64-bit product a word does it. `mul_hi_dbl` and `half_sub`
(the rounded policy's pointwise product) are on `u32` and `Neon` only, as `mul_hi_rd` is, and
`prefetch` is a hint only `Neon` gives.

**The lanes are the build's, a type the target fixes at compile time** (the user's design of
2026-11-30, in place of a choice at each call and two caps): `Vector` for the 30-bit tier and
`Vector64` for the 60-bit, each a `cfg` alias. NEON on AArch64; `Wasm` and `Wasm64` where the
crate is built with `simd128`; `Avx512` and `Avx512x64` (with DQ) or `Avx2` and `Avx2x64` on
x86-64 where the build enables them (`-C target-cpu=native`, `-C target-feature=+avx2`); one
lane otherwise. `by_arch!` declares a function that runs a kernel in `Vector`: it takes `fn
name<generics>(args) => kernel`, where the kernel is an `#[inline(always)] unsafe fn` whose
first type parameter is the lanes, and calls `kernel::<Vector, ..>` with nothing decided at run
time. `on_lanes64` does the same with `Vector64`.

- **Two builds still choose at run time, by `ntt_lanes()`**, and the macro writes that path out
  under `cfg(any(test, all(target_arch = "x86_64", not(target_feature = "avx2"))))`:
  - **x86-64 built without AVX2** asks the CPU (`is_x86_feature_detected!`) and runs AVX-512 or
    AVX2 in `#[target_feature]` wrappers where it has them, so one generic binary keeps its
    SIMD (the user's choice: compile-time where the build says, detection where it does not).
  - **A test build** may run a narrower form than the build's: `cap_lanes(cap)` (`cfg(test)`,
    process-wide, in the 30-bit tier's lanes, which also say the 60-bit form) is how
    `test_kernels_agree_with_one_lane` holds every form to one lane and `profile_one`'s
    `NTT_LANES_CAP` times one. Every form gives the same values, so a test beside it is not
    changed. It does not exist in the library a caller builds.
- **What went:** `set_ntt_lanes_cap` (public in `dev`) and `Tuning::lanes64` (the most 64-bit
  lanes the 60-bit kernels took, 41 fields to 40). So a CPU where AVX2's 64-bit lanes lose to a
  word at a time is answered by the build (without `+avx2`, or a `cfg` in `Vector64`), not by
  a field. The benchmark times the build's form and `ntt_one_lane` only.
- The choice was never a cost a point: one atomic load and a branch a kernel call. What moved
  speed was the flags kernels tested a point, which are types now too ("Flags as types").

`Avx512` shuffles by one two-source permute on tables (`split_lanes`, `join_lanes`); the other
backends use their own fixed shuffles.

Three rules follow from how that inlining works on a build that asks the CPU:

- A kernel and everything it calls must be `#[inline(always)]` with no closures holding vector
  work. Only what inlines into the wrapper is compiled for AVX2; anything else would call each
  intrinsic out of line.
- Anything hot that does not go through `by_arch!` is compiled for baseline x86-64, with no
  AVX2 even from the autovectoriser.
- `Avx2` and `Avx512` must only exist inside their wrappers, or in a build that enables them
  (where they are `Vector`). Nothing checks this but the macro.

A build that enables AVX2 or AVX-512 has none of those limits: the whole crate is compiled for
them. Such a build leaves the forms it never runs unused (`Avx512` in an AVX2 build, `Avx2` in an
AVX-512 one): they carry `cfg_attr(.., allow(dead_code))` for those builds alone, outside tests.

A new backend is an impl of `Lanes` and the target's `Vector` alias, which `ntt_lanes` and
`by_arch!` go by. `MAX_LANES` (16) sizes the kernels' small stack arrays, and `narrow_tail` names
each half-size a vector can be wider than.

**Flags as types.** No kernel's loop tests a flag it was given: a flag is a type, `On` or `Off`
(`Flag`, `field.rs`), or a const generic, and the call that has it as a value turns it into
one once (`typed!(F = fresh, M = minus => body)`, a copy of `body` a combination). The user's
rule of 2026-11-30, with the lanes' ("Lanes"). The prof-opt pass of that day found the rule
broken where it cost most, a spectrum's terms (`fresh`, `minus`, and `plain` for no scale, all
read a vector: 6 to 8 of 30 to 35 instructions a NEON vector, and a branch around the sum's
load):

- As types the 30-bit shifted term is 1.24 to 1.29 times as fast on one thread, the plain one
  1.15 to 1.39, the 60-bit 1.09 to 1.11 and 1.04 to 1.06; a BigBits-shaped batch 1.05 to 1.07
  (30-bit) and 1.02 (60-bit). On eight threads, 1.04 to 1.24 in the cache (2^16 points) and
  level past it, where a term runs at the memory's bandwidth. The estimate was 1.05 to 1.15: the
  branches split the loop into blocks, and `minus` made it compute both sum and difference.
- The scan that finds such loops is `.prof-opt/2026-11-30-api/flags.py` (an innermost loop
  doing arithmetic that tests a register it never writes); run it on a release build's
  disassembly after adding a kernel. Its hits that are not flags: a one-lane core's trip count
  (`core_2`, `core_par`), setup loops over the primes.
- **One exception, measured:** the reordering's `interleave` keeps `turn` and `back` as values.
  As const generics it read 0.8 to 2.6% slower at 3,072 to 3,840 points and level from 61,440
  (no faster anywhere); that reordering moves 1 to 2% with unrelated changes.

**Twiddles (`twiddles.rs`).** SIMD loads cannot stride, so tables are contiguous per stage, as
parallel arrays of w and its second word (`factor`). A transform of n = a·2^k points has up to
three outer stages (radix 5, then 3s: 27 has three, `MAX_STAGES32`) and the power-of-two core. Each outer stage has its own
table, keyed by (radix, length). The core's layers are one table shared by every length:
`[h + j]` holds w^j for w a primitive 2h-th root, so the table for 2^k is the front of the table
for 2^(k+1).

Every root is a power of the one generator, read from `Montgomery::ROOTS` (const, a root for
each odd part and power of two), and **there is no inverse table**: see "Direction".

A table is built when it is needed and nothing is made ahead of time. `powers` goes by
doubling: each stretch is the powers before it times the base to their number, so no power
waits on the last one and a vector takes several at once. The second words are made from
the first with no division (`factors_on`). The table for 2^k is the front of the table for
2^(k+1), so the cache's core grows by working out only the layers past what it has
(`fill_core32`). (Each prime once had its layers to 2^10 points as a constant; it went with
the small-size machinery, "What it is optimized for".)

- `SliceNTTTwidles`: built over a `&mut [u64]` the caller lends. It must be exactly the
  transform's length in limbs (the stages' tables add up to exactly that; a debug build
  asserts it). It keeps where each stage's table sits.
- `DynNTTTwidles32`: handles (`Arc`s) cloned out of the prime's cache by `dyn_ntt_table32::<P>(n)`.
  **The cache is one for the process** (`DYN_NTT_CACHE_P1` to `P8`, an `RwLock` each), not one
  a thread: a product's primes run on whichever of the pool's threads take them. A call finds
  its tables under the read lock, or builds what is missing under the write lock, where a
  second thread wanting the same table waits for it. No lock is held once it returns. Never
  hold one across a transform: a thread blocked in a rayon join can run another transform
  that needs the same cache.

**Transforms (`transform.rs`).** `transform32` picks by length: a factor of 5 first, then 3, then the
core (`ntt_radix`, which the tables' layout follows too). Forward runs a radix stage's
butterflies and then goes on to its contiguous blocks; backward does the blocks first.
Everything is in place: no scratch, no shuffle, no bit reversal.

**The crate is on one thread unless a caller says otherwise, call by call**, and `placed`
(`lib.rs`) is where that is decided, for every call that can split: the plans' (`Product`,
`Convolution` and `SpectrumPlan`'s calls) and `dev`'s (`ntt_product`, the per-prime
convolutions, `ntt32`, `ntt64` and the reorderings). Each hands it its work, counted in the
points its transforms go over (a transform of n points is n, a convolution 3 n, a square 2 n,
a product its primes' convolutions together), against its tier's floor: `pool_from` for
the pool's tier and a product on it, `pool_from64` for the 60-bit tier's calls (each call
hands `placed` its floor),
whose point is three times the work. **A reordering is counted as what it costs**, in the
points of a transform that takes as long (`reorder_work`: three eighths of its points for
a power of two, three quarters for a mixed size), against `pool_from`: counted as its
points it reached the pool with a quarter of the work the floor stands for, and 32,768
words on two threads took 1.4 times their time on one. At those two numbers a reordering
of the least work on the pool takes what the least convolution there does, on each width.
A lower count (a quarter, five eighths) was tried first, to keep off the pool every size
whose worse reading was no gain; it also took off 131,072 words on four threads, which
gain 12 to 35% in three ways of calling and tie in the fourth, and by the profiles' least
of samples read 43% slower than before. What the count leaves on the pool that loses
there, both as before it: 262,144 words on eight threads (1.05 back to back and 1.17 to
1.25 apart on 32-bit words) and 73,728 64-bit words on four (1.12 apart). **A new kind of
call needs its count measured**, not assumed: time it on the pool against off it at every size (`tune --compare
"pool_from=18446744073709551615" "pool_from=1" --work ...`, back to back and `--pause 200`).

- **Under its floor** the call runs where it is, on the tuning as the caller
  passed it, **under which nothing splits**. That is one comparison, all a small call pays,
  and both floors are `usize::MAX` in every one-thread preset: such a caller's calls never
  touch rayon.
- **Over it**, the call is handed the tuning as work on the pool reads it (`Tuning::pooled`).
  From one of the pool's threads (a caller's own task)
  it runs where it is; a split there is a push on a queue, which an idle thread takes and a
  busy pool leaves. From any other thread, where a split would hand its work to the pool and
  wait for it (3 to 15 microseconds each time), the whole call is taken to the pool once
  (`rayon::scope`).
- **What the code under a public call reads is one private thing `pooled` sets**, and no
  field: whether the call is on the pool (`Tuning::on_pool`). From it and `split_from` comes
  whether a block of a transform splits (`Tuning::splits(n)`: from `split_from` points on
  the pool, never off it, as in every tuning a caller holds).
  - **Whole transforms need no number.** On the pool a product's primes always run side by
    side, and so do a convolution's two forward transforms: the least convolution that can
    be on the pool is a prime's of a product at the floor, some thousands of points, and
    the gate the forward pair had when it had one sat under that at every width (320,
    3,840 and 9,216 points). Held to `split_from` instead, a product of 8,192 limbs on
    eight threads took 1.11 times as long.
  - **`split_from` is for the blocks of one transform**: a radix stage's sub-transforms, the
    core's quarters (`core_splits`, which also keeps a core of under 256 points whole, for
    the kernels' sake).

  So `transform32`, `transform64` and everything else inside are handed a tuning and split
  by it or not, and **a test or a profile that calls one of those directly passes the
  pooled form** (`SPLIT` in the tests), and splits from its own thread, a hand-off a split.
- A product hands its primes' convolutions the tuning it was handed: none of them has more
  work than all of it.
- The crate asks rayon four things, all in `lib.rs`: `join` (every split is two-way and goes
  through the one function, which runs in turn on a pool of one thread), `scope`, whether
  the calling thread is a pool's, and whether the pool is one thread. A caller-supplied
  pool (a trait with those) would replace exactly these.

**Why there is one threshold and it is high.** A split near break-even is a gain when the
pool's other threads are awake and a loss when they are asleep, and which it is depends on
what the caller did in the last hundred microseconds ("Tuning" has the figures: a
4,096-point convolution on two threads level back to back and 1.39 times its time on one
thread after 200 microseconds of the caller's own work). The crate cannot know, so it does
not guess: it stays off the pool until a call has about a hundred microseconds of work,
where both gain, and a caller with smaller work to spread runs its own calls side by side.
The ten gates this replaced (five for a call from outside the pool, five for work on it)
were each settled to where a tight loop broke even.

There are two ways through a transform:

- **On one thread** (nothing in it splits, which `splits` decides), a transform is one kernel call.
  `ntt_serial` finds the tables once (`Tables`), chooses the lanes once, and runs every stage
  over every block (`ntt_on`). A power of two goes to `core_2` instead: the smaller function
  to enter, which is most of what a transform of a few dozen points costs.
- **On the pool**, `ntt_outer` runs a radix stage's butterflies and then its blocks, each a
  transform of its own, side by side where a piece of the stage's length splits
  (`each_block`). `core_par` is the core's: a block's two widest layers in one pass cut into
  stretches across the pool (`stretches`), then its four quarters side by side, down to the
  tuning's `split_from` and never under 256 points (`core_splits`).
- **A pass that is not a transform is one function with a grain**: the loads, the pointwise
  product, a stage's own butterflies and the core's two widest layers each run through
  `stretches(len, grain, f)`, which calls `f` once over the whole pass where the grain is as
  long as the pass (`usize::MAX`) and otherwise cuts it into stretches across the pool. How
  a pass is cut is one rule, `Cut` (stretches of `least` points, and only where that makes
  `count` of them), with a field of the tuning a kind of pass:
  `cut_light` (on the M1 eight stretches of 2^15 points: a load, a pointwise product),
  `cut_stage` (four of 2^12), `cut_core`, `cut_crt` and `cut_last` (the pass a caller's
  own transform ends in, below).
  A task for a microsecond of work costs more than it saves, and a pass halved between a
  fast core and a slow one takes longer than on the fast one alone. `load`, `load_top` and
  `pointwise` are thin fronts over a `by_arch!` kernel that takes a range (`*_stretch`).
  The first two are inlined into `forward`; `pointwise` is kept out of line so that
  `ntt_convolution32` stays small enough to inline where it is called (it is `#[inline]`;
  without that a small convolution pays one more call).

The core (`core_2_on`) has three kinds of layer:

- **Wide** (half-size at least a vector): two layers at once in `pass_4`. Where their count is
  odd the single one (`pass_2`) is the widest.
- **Narrow** (half-size under a vector): all of them in one pass (`narrow_run`), two vectors
  of points held in registers from one load to one store, each layer shuffling its halves
  apart with `Lanes::split`, running the butterflies, and shuffling back with `join`.
- **Unit** (half-size 1): its twiddle is 1, so a `fold` stands in for the multiply. This is so
  in every form, including one lane.

Past the tuning's leaf (`leaf_log`, 2^12 points on the M1) it goes depth first: a block's two
widest layers in one pass, then each quarter to its end. The kernels take what they read of
a tuning as arguments (`Knobs32`: the leaf, and when a radix-5 stage asks ahead).

The radix-5 stage reads five streams of points and eight of twiddles, more than the M1's
prefetcher follows, and out of cache it runs at a third of its speed in it. From legs of 2^18
points `pass_5` asks for each stream itself (`Lanes::prefetch`), which is worth 4-8% of a
convolution there and costs 5% where the stage is in cache. The core's passes read ten
streams and are slower with it.

Under a radix stage the blocks can be shorter than two vectors. Those are not done one by
one, a lane at a time: all their layers are narrow, and a narrow layer runs across block ends
as readily as within one, so `cores_on` takes each layer over all the blocks at once.

**Every form of a kernel does the same steps on the same values**, so one lane and every
vector form agree to the bit, lazy excess included. `test_kernels_agree_with_one_lane` holds them to it
with `==`. Keep that property: a kernel change that reorders or replaces a step must do so in
every form.

**Direction.** Forward is the DIF network with root w. Backward is its transpose with the same
w, not w's inverse, so backward-after-forward gives n·x[−j]: the inverse with its index
negated. `convolution.rs` makes up for that on the way in: it loads limb j at slot (n − j) mod
n. A convolution's result is then in natural order. `NTTForward`/`NTTBackward` pick the network
and nothing else.

**The reduced transforms are not what a convolution runs.** `transform32` and `transform64` are
the lazy networks above: lazy ranges, and a backward that is the transpose, not the inverse.
Everything inside the crate calls those. `ntt32` and `ntt64` (`dev`'s, once the public
transforms; the crate's tools are their only callers now) are each one of them and one more
pass, which gives the contract a caller of a transform expects: residues under p in and out,
and backward after forward is the input. **Never call `ntt32` or `ntt64` from a
convolution or a product**: the pass is 5-16% of a transform, and a convolution makes up for
the scale and the order for nothing (the negated load, the CRT's constants).

- Forward, the pass brings each point under p (`reduce_stretch`; the 60-bit tier's is
  `Reduced`, a butterfly of one leg through `pass64`). `ntt64` forward also tells
  `transform64` its input is residues, as a loaded operand's is.
- Backward, it turns the points about and scales them: the points j and n - j change places,
  each times 1/n and brought under p, in one pass. `about_zero` takes the buffer apart (the
  first point and an even count's middle one stay where they are), `each_facing` cuts the two
  stretches that face each other across the pool, and the kernel (`mirror`; `Mirror` in the
  60-bit tier) takes a vector from each, multiplies, and stores each where the other was with
  its lanes turned (`reverse`). 1/n is p - (p - 1)/n, since n divides p - 1.
- Both passes are cut by `cut_last`, a cut of their own, which in the tests'
  tunings is a load's: from 2^18 points on the pool. **They do not share `cut_light`**,
  though they are as light as a load. A load has the rest of a convolution after it, and
  stretches that keep the pool's threads at work through it are worth more than their own
  work; nothing follows this pass, and cut as finely as a load gains by on four threads it
  made a transform at the floor 12 to 15% slower with the calls apart. Never cut at all
  it is 5 to 45% slower from 65,536 points.
- **The forward pass takes four vectors a turn** (`reduce_range`). A vector a turn is a
  load, two operations, a store and a taken branch, all a core does in a cycle, and
  where a build put that loop it took two: adding a field to `Tuning` made a caller's
  forward transform 4 to 7% slower with not an instruction of it changed. So a loop that
  short is unrolled, and **a one-thread figure that moves with an unrelated change is
  first held against the code** (the functions' instructions with offsets taken out), then
  against a program of its own built on each tree (`.prof-opt/2026-11-25-placing/small.rs`):
  `profile_one`'s 16-point convolution reads 72 or 82 ns by where the test binary lands
  and 70 ns in such a program either way.
- `ntt_root32::<P>(n)` and `ntt_root64::<Q>(n)` give the root, so the sums can be named.
- Measured on the M1, one thread, against the lazy network alone: forward 5-6% slower from
  4,096 points (13% at 64 points on the pool, 11% in the 60-bit tier), backward 6-16% (24% at
  64 points in the 60-bit tier), and 3-18% with every gate open.

**The spectrum stays in the stages' order unless a caller asks**, and there are two ways to
ask, both for either tier's word:

- `NttSpectrum::new(&buf)[k]` reads the sum for frequency k where it lies and moves nothing
  (`slot(k)` gives the place, for a caller who writes one). It is the block that holds k mod
  the odd part (`RESIDUE_BLOCKS`) and, in it, k over the odd part with its bits turned: 0.9
  to 1.0 ns a read to 2^20 points, 6 ns at 2^24 where each read misses the cache.
- `ntt_natural_order` puts the whole spectrum in the frequencies' own order, slot k holding
  frequency k, and `ntt_transform_order` puts it back for a backward transform; both are
  `reorder`, in place and on the stack alone.

A transform did the reordering itself for a while, and it was most of what the public
transform cost (a fifth to two thirds of a pool transform, a tenth to a quarter of a 60-bit
one), for an order that pointwise work between two transforms never looks at. So it is the
caller's to ask for. Do not fold it back into `ntt32`. The view is the cheaper way to under
a third or so of a spectrum (reading all of one through it is 1.3 to 3.4 times the
reordering for a power of two in the cache, and 9 times at 2^24), the reordering to all of
it.

- Of n = a 2^t points, block d of 2^t holds the frequencies that are `BLOCK_RESIDUES[a][d]`
  mod a, the one that is a q + that at the bit reversal of q. So each block is put in q's
  order and the a blocks are then laid a frequency apart; back is the same steps the other
  way about.
- `bit_reverse` does a block. To 2^13 points the points change places where they lie, pair
  by pair with no test in the loop (taken in the index's order, half the swaps mispredict:
  +79% of a transform at 4,096 points where this is +24%). Past that the cache is the cost
  (+184% at 2^20), so it goes by tiles (`tiles`): the points of one middle part of the index
  are a square of runs, which changes places with the tile of the middle turned through
  4,096 points on the stack, so that every read and write of the buffer is along a run. Past
  8 MB it asks for the runs ahead (`ahead`, AArch64 only, as only that is measured: 13-18%
  of a transform there). The tiles are shared across the pool.
- `interleave` lays a mixed size's blocks a frequency apart, which is a transposition and no
  pairing. A matrix of up to 3,840 points goes through the stack (a transform that short
  does its bit reversal on the same trip). A longer one has its rows cut into chunks, the
  chunks moved whole by following the cycles of their permutation, and the matrices that
  leaves done the same way. The chunk step runs on one thread: sharing its cycles out was
  2-12% on the pool and not worth the table of chunk counts it needed.
- Measured on the M1, one thread, as a share of the public forward transform before it: on
  the pool's words 24% at 4,096 points, 19% at 2^20, 23% at 2^24 and 47% at 64; on the
  60-bit tier's 8%, 10%, 13% and 14%. A mixed size is dearer: 62% and 21% at 3 2^10 points,
  50% and 24% at 15 2^16. With every gate open, 17-28% and 15-18% for a power of two, 67%
  and 42% at 15 2^16.

**The load and the first layer are one pass** where they can be (`forward` and `load_top` in
`convolution.rs`): a power of two of n >= 512 points and an operand of at most n/2 + 1 limbs,
which is every operand of a product that does not wrap but a lopsided one's long side. All
but the first point of the lower half is then zero, so the widest layer's butterfly is a copy
and a multiply, done as the residue is loaded. The two halves are cores of their own after
that (`core_halves`), side by side where a core of their size splits.

**Ranges and scale.**

The lazy networks' (`dev`'s `ntt32` takes and leaves [0, p), with no scale):

| Where | Range | Value |
|---|---|---|
| loaded operand, forward in and out | [0, 2p) | the residue; the spectrum, in the stages' order |
| pointwise product | [0, 4p) under `Rounded`, (0, 2p) under `Lazy` | a·b / 2^32 |
| backward in and out, convolution result | [0, 4p) | coefficient · n / 2^32 |

`CRT32::scaled` folds each prime's n and the 2^32 into its first constant. Anything reading a
convolution's result without the CRT has to undo both (see `read` in `tests.rs`).

**Sizes (`size.rs`).** A size is a·2^k with a in {1, 3, 5, 9, 15, 27}, within the powers dividing
P − 1 (so 25 and 45 are never sizes, nor is 7 on the pool, which is the 60-bit tier's; 27 is
P6's and P8's alone, "27 on the pool" below). **Sizes and primes are chosen by cost, not length.**
`NTT_COSTS` is a measured table of what a convolution costs a point at each size, and
`ntt_cost(size)` reads it. The least size at or above a target is often not the cheapest: a
radix-3 or radix-5 stage costs more a point than the core's layers it stands in for (15·2^k
costs more than 2^(k+4) at every k), and a small mixed size costs more than the power of two
above it.

- `find_ntt_size::<P>(n)`: the cheapest of P's sizes at or above n.
- `ntt_sizes32(n, terms)`: each prime at its cheapest size (the primes differ in which sizes
  they have, so a product's primes usually run at **different lengths**), then the cheapest
  five if their product holds a coefficient of `terms` limb products. Where it does not, the
  least in all of every five that do hold it and the cheapest six: a sixth transform is often
  more than a dearer size or two. It is worked out at each call, about 150 ns.
- `NTT_MAX_LEN` (2^23) is how far the pool's guarantee goes. A balanced product's reach ends at
  9·2^21 coefficients, the longest size six of its primes have; one of few terms, which five
  primes hold, goes on to 15·2^21, the longest five have (P8's 27·2^20 the fifth). Past that `ntt_sizes32` returns
  `Err(NttTooLarge)` carrying the request, and so does `find_ntt_size::<P>`: the product is
  the 60-bit tier's. **The two tiers stay separate
  calls.** A name the tiers share carries `32` or `64` (the constructors `cpu32`/`gpu64` and
  `cyclic_len32`/`64`, and inside the crate `NTTPrime32`/`64`, `ntt32`/`ntt64`,
  `ntt_convolution32`/`64`, `dyn_ntt_table32`/`64`, `CRT32`/`CRT64`, `ntt_sizes32`/`ntt_size64`,
  `mod_mul32`/`64`); a public name over both tiers carries none (`Product`, `Convolution`,
  `SpectrumPlan`, `NttError`); what only one tier has keeps its name (`NttSizes`,
  `SliceNTTTwidles`, `with_ntt_prime`, `P1`..`P8`, `Q1`..`Q3`). The user kept the rule on
  2026-11-29 over one generic `Ntt<P>` (for the transform plans, since removed).

The table is the target's: one measured on NEON, which x86-64 takes too until its own is
measured (a third `cfg` then), and one for WebAssembly. To measure it again:

```bash
for i in 1 2 3; do
  NTT_ROUNDS=30 cargo test --release profile_costs -- --ignored --nocapture > costs_$i.txt
done
python3 scripts/cost-table.py costs_*.txt    # the rows to paste over NTT_COSTS
```

The script takes each entry's least and makes each row fall to its minimum and rise from it,
as a convolution's cost a point does. Then rerun the pool search, because the pool depends on
the table, and the tests, which hold for any table but for the search's two figures.

**The pool.** Eight primes is the minimum for this guarantee: at every length to 2^23, the five
primes whose sizes cost the least (six where those five do not hold a balanced product's
coefficient) each cost within a quarter of the cheapest size there is. (So it was, when the
search chose them. With 27 a size, the cheapest is a 27 where only P6 and P8 have one, and the
pool reads 1.2599 against it on the M1, so the test's bound there is 63/50: "27 on the pool".) `ntt_sizes32` never
chooses anything dearer than those together. `examples/pool_search.rs` proves the minimum by
exhaustion and ranks the pools of eight by the work `ntt_sizes32` would choose from them; the
crate's is the cheapest (1.1% over five transforms of the least cost, on average over the
lengths). `test_the_pool_covers_every_length` checks the guarantee and the search's count of
six-prime lengths.

- The search runs on the cost table of the target it is built for. The pool is the answer for
  AArch64's table. Under WebAssembly's the same pool's worst transform is 1.28 of the least,
  so the test's bound there is 1.3 (`POOL_COST_BOUND`).
- To change the pool, edit the list in `ntt_pool!`, rerun the search (`-- crate` prints the
  crate's pool by its measures and stops), and fix the tests that name a prime's properties
  (`test_ntt_sizes`) or the search's figures (`POOL_COST_BOUND`, `POOL_SIX_PRIME_LENGTHS`,
  which sit beside each cost table in `preset.rs`).
- The search has the selection written a second time, to run it on any pool. It checks that
  copy against `ntt_sizes32` on the crate's pool each time it runs.
- **The search's first test of a pool is a least need, not the bound**: seven primes can meet
  it and fail the bound, and any eighth then make a pool that keeps it. `fill` brings each
  choice the search ends early up to eight primes every way. Before it those pools were
  never tried, and `P6` (1005060097, the pool's largest prime and the one with only 2^19)
  is from one of them.
- **The search's measure takes each stretch of lengths at the most terms it can have**, so it
  overstates what a larger prime gains. By it this pool is 1.1% over the least where the one
  with 972029953 was 1.3%. On balanced products at their own terms the two are within 0.05%:
  12% less work for operands of 2,340,328 to 2,359,296 limbs (five primes for six) and 4.8%
  more past 2^23, from 8,388,609 to 9,437,184 coefficients, where the new prime has no size.

**CRT (`crt.rs`).** `CRT32` is a const table of the pool's pairwise inverses and of each odd
part's inverse mod each prime. `scaled(&sizes)` builds a `ScaledCrt32` for the chosen primes:
Garner's digits multiplied out, so digit j is one multiply of its residue by a constant and
one of each earlier digit (fifteen for five primes, twenty-one for six). A size's inverse
times 2^32 is a shift and the odd part's constant, so the sizes must be real sizes.

`crt` is the bulk form, a block of 256 coefficients at a time: each digit over the whole
block (`digit_range`), then each coefficient's limbs. A digit at a time, a pass holds only
that digit's constants in registers. The block is not filled first (every entry read was
written in the same block): filling it cost a short call more than its coefficients. The
limbs are made from the digits with 128-bit
products on 64-bit targets (`assemble_wide`) and from 32-bit words on the others
(`assemble_words`); the tests run both everywhere. `limbs` is one coefficient.

**A product's fixed costs** are `ntt_sizes32` (about 150 ns) and `CRT32::scaled` (about
50 ns), paid at each call: nothing beside a product of the sizes the crate is for.

## The public API

Two levels, the user's design of 2026-11-29 (this section and the README are its record; the
plan was `~/.claude/plans/so-i-think-there-glowing-dewdrop-*.md`). Its third level, one prime's
transform, was built and removed the same day (kept at `.prof-opt/2026-11-29-level3/`);
`docs/api-later.md` has what the change left for later. Each is a **plan** made for a shape, which fails at once with an `NttError` (`TooLarge`,
`NotASize`, `NoDevice`, `Device`, `Io`) and states every buffer's length. **The caller lends
everything**: scratch, a spectrum's storage, a scratch file's path, and on the 32-bit primes
optionally the twiddle tables (`_in` constructors, built in that memory at construction, never
the cache). A plan keeps a copy of the tuning it was made under.

- **Lengths assert, in release too.** A buffer, operand or table of the wrong length, spectra of
  two plans, or a band past the rule below, panics with both lengths: those checks guard the
  kernels' raw pointers, so they cannot be `debug_assert`s. Words outside a form's input range
  are `debug_assert`s only (a lane wraps, nothing is read out of bounds). No public call takes
  a lazy word from the caller, so none of those can be reached through the API.
- **Level 1, `Product`** (`convolution.rs`): `new(la, lb, &t)`, `out_len` (la + lb),
  `scratch_len`, `mul`, `sqr` (on a plan of one length twice). Tier and device are the crate's,
  the device's silent fallback as `ntt_product`'s. An empty operand gives zeros. Its scratch is
  the plan's alone, the same with or without `wgpu`: the device carries into the product's own
  limbs ("The device carry").
- **Level 2, `Convolution`** (`convolution.rs`): `cpu32`/`cpu64`/`gpu32`/`gpu64(Shape, &t)`, strict.
  - **Shapes.** `Shape::Linear { a, b }` (each tier's selection as a product's of those lengths)
    or `Shape::Cyclic { n }`: every prime at n (`cyclic32`/`cyclic64` in `size.rs`, the five or
    six largest pool primes that have n, `NotASize` otherwise; 27 2^k never, 5 and 15 2^k only
    P1..P5). `cyclic_len32/64` give the least valid n.
  - **Lent tables.** `cpu32_in` and `table_len32` (Σ n_p words), through `LentTables32`
    (`twiddles.rs`, a `SliceNTTTwidles` with its prime's type left off).
  - **The GPU constructors** exist in every build and are `NoDevice` where there is none.
- **Level 2 beside it, `SpectrumPlan`** (`spectrum.rs`): `cpu32`/`cpu64`/`cpu32_in`/`gpu32`/`gpu64(min_len,
  Bound, &t)`.
  - **The calls.** `forward(x, storage)` gives a `Spectrum`, `zeroed(storage)` an empty one,
    then `mul_add`, `mul_add_shifted(x, y, shift_bits, Sign)`, `mul_assign`, `square`, then
    `invert` or `invert_band(s, from, lo, mid, hi)`, which return `Result<(), NttError>`: a GPU
    plan's device fault (as `Convolution::mul` does; a CPU plan's is always `Ok`).
  - **Storage** is anything `SpectrumStorage` (sealed): host words for a CPU plan (`&mut [u64]`,
    `&mut Vec<u64>`, `&mut [u64; N]`), a `DeviceStorage` for a GPU plan. The wrong kind panics. A
    `&mut DeviceStorage` the caller holds by reference is passed as `&mut *store` (a generic
    argument is moved, not reborrowed).
  - **`Bound`** is `Terms(t)` (under t 2^128), `Bits(b)` or `Signed(b)` (two's complement out);
    `Need` is `Bound::need`/`held_by` in `size.rs`. Both tiers hold 2^177 either side of zero
    (six pool primes are 2^178.2 to 2^178.9, the three 60-bit 2^178.3). The user accepted that
    room over adding primes, so BigBits' batch bound falls from 2^186 to 2^176.
  - **On a GPU** (`gpu32`, `gpu64`; built 2026-11-30, the user's choice of a device store the
    caller holds over host storage uploaded each call or an arena the plan owns):
    - **The storage.** `plan.device_storage()` makes one spectrum's room on the process's device,
      a buffer a prime (`gpu::DeviceSpectrum`), which the caller holds and drops; `Device` where
      the device cannot make it. It records its plan's `Plan`, and a plan takes only its own.
    - **Every call runs on the device**, and only limbs and a term's twist cross: a forward transform (`Job::forward`
      on the pool's tier, `Job::forward64` on the 60-bit: the limbs load in its first pass), a
      term (`term_kernel`, `term_kernel64`), a pointwise product (the products' own `pointwise` and
      `square` kernels) and the way back (the 60-bit tier's `Reduce` pass where `wide`, each
      prime's backward network in place, the CRT on the band, signed where the bound is).
    - **A term's twist is made on the host** by `Twist32`/`Twist64`'s own code (`Twist32::new` is
      generic over the policy: the device takes `Lazy`'s second words) and sent up each term,
      every prime's run table and runs' constants in one buffer each (n/L + L pairs a prime).
    - **The host waits only for the way back.** Each call is one submission (`Job::send`), not
      waited for: the queue keeps them in order. So a call cannot return the device's fault: a
      spectrum carries the first one (its operands' too), and `invert` returns it.
      - **Nothing else may wait for the queue.** A mapped upload waits for whatever last used its
        buffer, and the products' (`Gpu::upload`) wait for every submission: a batch of 2^16 points
        took 4.45 ms that way, a round trip of the device (about 240 µs on the M1) each forward and
        each shifted term. So a forward's limbs go up in two buffers of their own taken in turn,
        each waiting only for the submission that last read it (`spectrum_limbs`,
        `Gpu::upload_till`), and a term's twist goes through the queue's own write, which waits for
        nothing (`Gpu::write`, a little data). The batch then took 1.81 ms.
    - **The words are the CPU's**: on the 60-bit tier on every host, on the pool's where the
      CPU's policy is Shoup's (x86-64), and by residue and range on AArch64.
    - **The CRT on the device** reads from a band's start (the pool's `Crt.at`, the 60-bit tier's
      `at`) and is signed by a key flag (`SIGNED`): a bias a digit, and 2^bits off the limbs, as
      `digit_range` and `ScaledCrt64::digits` do.
    - **Not done:** a spectrum past the device's memory (it is `Device` from `device_storage`, not
      held as rows); lent tables (`cpu32_in` has no GPU form).
    - **Measured on the M1 through Metal** (`profile_one`'s `device_spectrum_*` kinds against the
      CPU's `spectrum_*`, the presets' device fields). A batch as BigBits runs one (three operands
      forward, six shifted signed terms, one way back: `spectrum_batch`), in ms:

      | Points | Device, pool's | One thread | Eight | Device, 60-bit | One thread | Eight |
      |---:|---:|---:|---:|---:|---:|---:|
      | 16,384 | 1.44 | 0.92 | | 1.34 | 1.57 | |
      | 65,536 | 1.81 | 4.04 | 1.70 | 2.00 | 6.65 | 2.68 |
      | 262,144 | 6.49 | 18.9 | | 6.75 | 28.6 | |
      | 2^20 | 23.8 | 78.6 | 31.8 | 25.7 | 123 | 35.2 |
      | 2^22 | 119 | 380 | 169 | 118 | 524 | 155 |

      A call alone, waited for: a forward transform at 2^22 points 18.9 ms against 30.6 on eight
      threads (pool's tier) and 23.2 (60-bit); a shifted term 7.2 to 7.7 ms against 7.6 to 8.1,
      level, as a pass over memory is on either. A call's fixed cost on the device is about 240 µs
      where it is waited for (a plain term of 4,096 points).
- **What a spectrum holds** (private): `deg`, the factors of 2^-32 (or 2^-64) its words carry a
  coefficient (each pointwise product one more; `invert` takes them off through
  `CRT32::scaled_by(sizes, deg)` / `CRT64::scaled_by(n, deg)`, and a term of another count gets
  R^Δ folded into its constant); `wide` (a 60-bit forward's words are under 16p, everything else
  under 4p, and `invert` reduces first); `reach`, the coefficients its terms span; `fresh`
  (`zeroed` touches nothing until its first term, which is written, not added). 32-bit sums are
  kept narrow (two 4p words overflow a lane).
- **The band rule.** A band [from, from + len) is exact if and only if from + len ≤ min_len and
  from + min_len ≥ reach: each prime's size is at least min_len, so what wraps lands under
  reach - n_p ≤ from. It is what BigBits' middle product reads (from s - 3 at 2s + 1 points).
- **The shift twist** (`Twist32`, `Twist64`). The load puts limb j at slot n - j, so a spectrum is
  of x(w^-f), and shifting a product up by d limbs is multiplying slot s by W^f(s) with W =
  w^(n-d), f = `frequency`.
  - **How it is made.** Slot s = b 2^t + q holds f = e_b + a rev_t(q) (`BLOCK_RESIDUES`), and
    with q = h L + l, W^f(s) = T[l] R(b, h). T is a table of a run's L points built by doubling
    with Shoup multiplies, and R is one constant a run (popcount(h) multiplies, the term's 2^rho
    folded in).
  - **L is the tuning's `twist_run`,** a power of two from 16 to 1,024 (a table that long on the
    stack). The preset is 1,024: against 256, 8 to 14% faster a term on the pool's tier and 1 to
    2% on the 60-bit; 16 took 2.5 and 1.4 times as long. Building T by `mod_mul` (a remainder an
    entry) was a fifth of a term at 65,536 points.
- **The signed CRT** (`ScaledCrt32::signed`, `ScaledCrt64::signed`, a `Flag` type of the kernels,
  `G`, as `Block` is): residue j's term gets (2^bits mod p_j) times the primes before it
  inverted, in the residue domain, and 2^bits comes off the 192-bit value after `assemble`.
- **Files** (`files.rs`, the off-by-default `files` feature: memmap2 and libc).
  - **The calls:** `Product::mul_files`/`sqr_files(a, b, out, scratch, &t)` (lengths from the
    files), `Convolution::mul_files`/`sqr_files(&self, x, y, out, scratch)` (lengths checked
    against the plan; out is lo | mid | hi).
  - **Every file call runs `leaf_roots64 = 0`** on top of the tuning (the user's choice: a call
    past memory must not hold 96 bytes a limb of tables).
  - **The files.** Inputs are mapped read-only, and a part of a word is `InvalidData`. Outputs
    are preallocated (`F_PREALLOCATE` on Apple, `posix_fallocate` on Linux), so a full disk is an
    `Io` error and not a SIGBUS in a mapped write. A scratch file is `create_new` at the
    caller's path and removed on every exit, and every path written must be its own.
  - **Where it runs.** Not on WebAssembly or big-endian targets (`compile_error!`).
- **The plans' work counts for `placed`** (measured 2026-11-29 on the M1).
  - **A spectrum's forward** is its primes' points, as a transform's (3n on the 60-bit tier).
  - **A term** is those over `SHIFTED32` = 3 (shifted) or `PLAIN32` = 5 (plain, and a pointwise
    product) on the pool's tier, and over `SHIFTED64` = 2 or `PLAIN64` = 3 on the 60-bit. Those
    are a term's time as a share of a forward on one thread (shifted 0.29 to 0.38 and 0.43 to
    0.55, plain 0.17 to 0.25 and 0.26 to 0.33).
  - **What the tuner read** (`tune --compare` on `--work spectrum`, eight and four threads, back
    to back and 200 µs apart): every term under the floor 0.99 to 1.016 of the pool unused, and
    over it 1.2 to 3.8 times faster. Nothing loses.
  - **`Product` and `Convolution`** count their primes' convolutions (`plan.work`).

## A whole product

`Product` (`convolution.rs`) is level 1 ("The public API"): `Product::new(la, lb, &t)` is
`plan`, and `mul`/`sqr` are `product_on` with the CRT's `Carry` sink, so a call leaves the
product's own limbs. `ntt_product` (now `dev`'s) is the same with the coefficients' three limbs
apart (`Out::Split`), and `convolve_on` the same for a length of coefficients other than a
product's (a cyclic `Convolution`) and for lent tables. What follows is `ntt_product`'s path, which
`Product` runs.

`ntt_product(a, b, lo, mid, hi, scratch, tuning)` is the one call
that is not a tier's own: it picks the tier (`plan`: the pool where `ntt_sizes32` has an
answer and the product is under the tuning's `wide`, the 60-bit tier from there and past the
pool's reach, `Err(NttTooLarge)` past both), runs every prime's convolution on the process's
tables in the caller's scratch (`ntt_product_scratch_len`, which takes the tuning because
the tier decides it: a result and a second buffer a prime, two 32-bit points a limb on the
pool; on the 60-bit tier, where its primes run in turn, off the pool or on it from `turn64`,
one second buffer they share, 4n words for 6n), then the CRT. The primes run in turn, or on the pool side by side (a product is a
piece of all its convolutions' points, which splits as any piece does), where the CRT is cut
into stretches across the pool too (`cut_crt`, `crt32_stretches`, `crt64_stretches`: it was
a quarter of a pooled product while it ran on one thread), and all of it in the one trip to
the pool. It leaves three limbs a
coefficient (`Product` carries them: "The carry"). **Everything under it stays per tier**, and
that is on purpose: below a product every buffer is a prime's word (`u32` or `u64`) and
every call is generic over a `P` or a `Q`. `product_on` takes the plan, which is how the tests
reach the 60-bit tier at small sizes.

## The GPU path (the `wgpu` feature)

Built with `--features wgpu`, a product of either tier can run on a GPU, whole: every
prime's convolution and the CRT on the device, one upload of the limbs and one download of
the three limbs a coefficient. It uses wgpu 30 (Vulkan, Metal, DX12) and `pollster` to block
on wgpu's futures. `docs/ntt-gpu.md` section 3 is the pool's tier: its design, 3.9 what was
built (2026-11-26), and 3.10 the profiling pass that rewrote its kernels (2026-11-27). Section 4
is the 60-bit tier as built (2026-11-27; "The 60-bit tier on the device" below). Without the
feature the crate depends on rayon alone, and the fourteen `device_*` fields are there and do
nothing.

- **The ways in.** `Product` (and `ntt_product`) go by `on_device` in `convolution.rs`: where a
  product has at least the tuning's `device_from` coefficients, it runs on the device, whichever
  tier the CPU would have taken (`plan` is asked first, for its error), and falls back to the
  CPU in silence.
  - **The device carry** (2026-11-30, api-later's old section 4; every way the device holds a
    product, the user's choice). `Product` hands the device `Out::Carried(out)` and the plan's
    scratch, and the device leaves the product's own limbs, carried on the host from wherever its
    coefficients' three limbs are:
    - **Held whole** (the pool's tier always; the 60-bit tier's `Kept` and `OneTable`): straight
      from the mapped bytes into `out` (`land`), one pass where a copy of 24 bytes a coefficient
      and a carry were two. `Product` on the device took 0.92 to 0.95 of its time at 2^20 and
      2^21 limbs on both tiers.
    - **As rows on the device** (`Mode64::Rows`, which leaves the scratch unused): mid and hi land
      at the scratch's start (`Landing::Apart`), and `carry_split` carries.
    - **Out of core**: each batch of `Rows64::finish` writes the limbs of exactly the
      coefficients whose residues it was gathered from, so mid and hi land over Q1's and Q2's
      residues at the same places (`Landing::Over`), even with the next batch gathered first.
    - So `Product::scratch_len` is the plan's alone, the same with or without `wgpu` and
      whatever `device_from` says. `ntt_product` and `Convolution::gpu*` keep the split form.
  - **The strict ways** are `Convolution::gpu32`/`gpu64`, which run `gpu::product`/`product64` on
    the plan's sizes, cyclic ones too (the asserts take len ≤ n). Where they run no fallback is
    taken: `Declined` becomes the call's error (`NoDevice` where it has
    `no_adapter`, else `Device(reason)`). The tests reach `NoDevice` through the thread-local
    `gpu::NO_DEVICE`.
  - **Which tier there is the device's own** (`device_wide`): `gpu::product`, the pool's
    tier, where `ntt_sizes32` has sizes and the product is under `device_wide`, and
    `gpu::product64`, the 60-bit tier, from it and past the pool's reach.
  - **No preset sends a product there**: `device_from` is `usize::MAX` in every row, and the
    caller opts in, as for the pool (the user's choice, 2026-11-26). `device_wide` is never
    in every row too (4.7 of the doc).
  - Nothing of it goes through `placed`.
- **A device that is missing or declines is not an error.** `gpu::product` returns
  `Declined` before the caller's outputs are touched, and the CPU runs the product in the
  scratch it was given. It declines for no adapter, a buffer past the device's limits, an
  error the device reported in the product's error scopes, or a map that failed. **The 60-bit
  tier declines only for a fault** (no adapter, a shader that does not compile, a validation
  error, a lost device, a failed map): a product too large for the device as it holds it is
  held a smaller way, down to pieces about the square root of its length ("The 60-bit tier on
  the device"). The 30-bit tier is not split: its sizes end at the pool's reach, past which the
  60-bit tier is the one there is (the user's call, 2026-11-28). Both paths assert the same
  lengths and scratch, so a caller's program is the same with or without a device.
- **One device for the process** (`GPU`, a `OnceLock`): the high-performance adapter, made
  with the adapter's own limits (the defaults stop a binding at 128 MiB, which the top of
  the tier passes), with 64-bit integers in shaders where it has them (`SHADER_INT64`), and
  on a GPU that shares the host's memory (`DeviceType::IntegratedGpu`, Metal's
  `hasUnifiedMemory`) with buffers the kernels write and the host maps
  (`MAPPABLE_PRIMARY_BUFFERS`). Behind one `Mutex`, so that one product runs at a time:
  - the pipelines, made on first use for each `Key` (the kernel, what its code is written
    for, the workgroup size, the form of its products), each from a module of its own;
  - each prime's tables;
  - the buffers, each as large as any product has needed. The operands' limbs and the limbs
    out are made as large as a product's longest transform, so a run of products each a
    little longer makes them again only as the sizes grow; one second-operand buffer serves
    every prime in turn.

  All are kept for the process, as the caches are. **Hold the lock until the mapped buffer
  is read** (the limbs out themselves where memory is shared, else the staging buffer).
  Otherwise another thread writes into it while it is mapped: the tests' hooks once let go
  first, and the suite failed one run in three.
- **The kernels are the CPU's `Lazy` steps, word for word** (`gpu.wgsl`). WGSL has no high
  half, so `mul32` is four 16-bit products (`MUL32_HALVES`, which the 60-bit tier's pairs of
  words use too) or, where the device has 64-bit
  integers and `device_int64` asks, one 64-bit product: the same words. On that sit
  `mul_shoup`, the folds, `gs`, `ct`, the unit layer's fold, `mont` (`Lazy::pointwise`),
  `load_residue`, the radix-3 and radix-5 butterflies, `digits` and `assemble_words`. So the
  device leaves the CPU's lazy words where `Red` is `Lazy`, and the same residues
  everywhere. **A kernel change must keep that**, as a vector form's must.
- **No loop in a kernel that indexes registers by it.** naga gives every loop a 64-bit
  counter (wgpu's runtime checks, `force_loop_bounding`), and with it Metal keeps the loop
  and holds what it indexes in memory: the looped core passes took twice the time of
  straight-line ones and the looped CRT 4.7 times. So `gpu.rs` writes the core's passes, the
  trips, the fused product and the CRT out for each pipeline (`core_kernel`, `tile_kernel`,
  `trip_kernel`, `tile_mul_kernel`, `crt_kernel`, `load_kernel`, appended to `gpu.wgsl` by
  `Gpu::source`), and **a new kernel of that kind is written the same way**.
- **What a pipeline binds is one string** (`Key::access`, one of `ACCESS`): after the numbers
  at 0, a `w` or an `r` a binding from 1, in the order the generator declares them (the
  points, a table or tables, a pair's second operand's points, the operands' limbs). The bind
  group layouts are made from those strings, `Job::pass` takes its buffers in that order and
  checks their count in a debug build, and the CRT's are its own (`CRT_ACCESS`). A new kernel
  is one more string, or an existing one.
  Turning the counter off takes `create_shader_module_trusted` (`unsafe`) and reached 125 ms
  where the loop-free kernels take 88.7; the bounds checks cost nothing once the loops are
  gone (`.prof-opt/2026-11-27-gpu/`).
- **A convolution's passes** (`Job::convolution`), one dispatch each. A product's two
  operands share their forward passes (`forward_pair`); a square runs one (`forward`):
  - **The first forward pass loads the limbs** (`load_slot`, `load32`'s mapping: slot s takes
    limb (n - s) mod n, or 0 past the operand). Where a size has outer stages, that is the
    trip. For a power of two, it is the first strided tile pass. Only a core of a tile or
    less keeps a load pass of its own (`load`).
  - **A size's outer stages run in one trip** (`trip_kernel`), one stage or three, forward
    and backward: thread j holds the odd points j + m n/odd and runs every stage on them,
    each stage's table bound beside the points. Its radices are `twiddles::stages`', the
    order the tables are laid out by.
  - **The core**, a mixed size's blocks all in one dispatch, backward the same passes the
    other way (`schedule`):
    - **In tiles of workgroup memory** where a block holds one: a workgroup's tile is its
      threads' points, `device_group` times 2^`device_layers`, exchanged through workgroup
      memory every `device_layers` layers. There is one barrier a phase, and a word of
      padding each 32 so that a narrow phase's reads meet distinct banks. Every pass but the
      last strides over at least `device_columns` adjacent columns, so a row's reads are
      whole cache lines, and takes up to the tile's layers less their log. The last is
      contiguous and takes up to all of them. The schedule is the fewest such passes, the
      layers spread as evenly as the caps let: 2^22 points with tiles of 2^11 and 32 columns
      are 6, 6 and 10 layers.
    - **In registers** under that (`core_kernel`): `device_layers` layers a pass, the last
      fewer.
  - **Pairs:** a product's forward tile passes and its trips up to an odd part of 15 hold
    both operands, each in its own tile, and read a butterfly's twiddle once for the two
    (`tile_runs`). Twice 27 points would pass the registers, so 27's trips run one operand
    at a time.
  - **The last forward pass, the pointwise product and the first backward pass are one
    kernel** (`tile_mul_kernel`) where the core's last pass is a contiguous tile pass. The
    forward run's last phase and the backward run's first hold the same points in the same
    registers, so the product is taken there. Elsewhere `pointwise`, and `square`, since
    one buffer cannot be bound read and read-write at once.
  - **The CRT**, whose limbs are mapped where it wrote them on shared memory (else copied to
    the staging buffer).

  A dispatch's index is spread over x and y, so no dimension passes 65,535 workgroups.
  Each dispatch's numbers are a block of one uniform buffer, at a dynamic offset.
- **Tables.** The first words come from the process's cache (`dyn_ntt_table32`). The second
  words are Shoup's: the cache's where `Red` is `Lazy`, built by `factors::<Lazy, P>` where
  it is `Rounded` (AArch64). The CRT's constants are `ScaledCrt32::device_words`, with
  `shoup_pre` second words. **The CRT binds one output buffer** (lo, mid, hi in turn), so
  six residues and the output are seven storage buffers, inside the default eight.
- **Measured on the M1 through Metal** (`.prof-opt/2026-11-27-gpu/`, the tuner's `--only
  device`, which sweeps the four shape fields and the crossover; `docs/ntt-gpu.md` 3.10 and
  3.11):
  - **The fields:**
    - Three layers in registers (tiles of 2,048 points). Four are 60 to 65% slower and two
      level to 5%.
    - Workgroups of 256. 64 and 128 are about 7% slower.
    - Strided tiles of 32 columns. 16 is 3 to 8% slower.
    - 64-bit products. 16-bit halves are 19 to 24% slower.
  - **A product of 2^20 limbs an operand takes 19.5 ms, and 2^21 takes 48.4.** The build of
    2026-11-26 took 87 and 191. The two rounds of 2026-11-27 made it 2.6 to 4.1 times as fast
    at every size from 4,096 limbs, and the operands written straight into mapped buffers
    (below) 1.06 to 1.14 times again.
  - **On shared memory the operands are written where the kernels read them** (`Gpu::upload`:
    the buffer `MAP_WRITE`, mapped, written, unmapped), one copy where the queue's write is two,
    the first into a staging buffer wgpu makes fresh at about 9 GB/s. Preparing a product of 2^21
    limbs went from 3.7 ms to 1.2. `Gpu::ensure` keeps a buffer only where it has the usage
    asked for: a slot one path makes plain and another maps would otherwise decline a map.
  - **Against one thread** the crossover is `device_from` = 49,151 coefficients (operands of
    24,576 limbs, 11.6% faster there). From 262,144 limbs the device takes a quarter to a half
    of the CPU's time.
  - **Against eight threads it wins from operands of 393,216 limbs** (`device_from` =
    786,431), taking 13 to 35% less time from there to 4M. No row takes it: the user's
    choice of 2026-11-26 was made when the device never won there.
  - **Where the time goes at 2^21 limbs** (before the mapped writes): the dispatches are 42.6
    of the 52.4 ms, in 32.
    - The paired forward passes are 48%, the backward 29%, the fused product passes 16% and
      the CRT 7%.
    - The host's writes, encoding and read were about 10 ms, a fifth of the product.
  - **The next things to try, in order:**
    1. the twiddles of the first backward pass and of the first forward pass after a trip;
    2. the CRT.
    - The readback overlapped with the device's work was built for the 60-bit tier and read
      level (`device_pieces64`, reverted): on shared memory the copy out and the CRT each fill
      the bus alone (58 and 59 GB/s), so at once they take as long as in turn.

### The 60-bit tier on the device

Built on 2026-11-27, the user's ask: the 60-bit tier through wgpu, no CUDA, at the 30-bit tier's
final quality from its first version (`docs/ntt-gpu.md` section 4). In `gpu.rs` beside the
pool's, every item suffixed `64`, with its WGSL in `gpu64.wgsl` (the steps) and
`gpu64_native.wgsl` or `gpu64_pairs.wgsl` (the word).

- **The device leaves the CPU's words exactly, on every host**, so the tests hold it to the
  CPU with `==`, natively on the M1 and under Rosetta (the user's choice).
  - The 60-bit tier has no policy that differs by target but `QUOTIENT_STEP`, and each
    module names the host's `settled` (`SETTLED64`).
  - **It runs the CPU's network as `steps64` lists it** (`transform.rs`, beside `blocks64`):
    every level's butterfly and flags.
  - **A change to the CPU's network** (a fold, a top form, a stage's flags in `blocks64`,
    `core64_fwd`, `block64_fwd`, `grows`) **must change `steps64` with it**. The two are held
    together by `test_steps64_are_the_network`, which needs no device; the device's tests fail
    after it.
  - A kernel change must keep the CPU's steps, as a vector form's must.
- **A word has two forms behind one set of functions**: the device's `u64` (where it has
  `SHADER_INT64` and `device_native64` asks; pairs 57% slower) or a pair of `u32`. Every kernel
  is written over the word functions alone, and both forms run in the tests.
- **The kernels are generated with no loop**, as the pool's are:
  - trips over the outer stages, as many whole stages as fit `device_trip64` points;
  - the core's tile passes, a phase a run of whole steps within `device_layers64` layers, so
    a pass is cut only between steps. **Of the schedules with the fewest passes, the last (the
    fused product's) keeps the fewest layers** (`schedule64`): it is bound by its arithmetic,
    running each layer three times, where a strided pass waits on memory and takes two more
    layers for 0.19 ms at 2^22 points;
  - register passes, a load pass, the fused product (`tile_mul_kernel64`), pointwise and
    square, the CRT.
  - A root's index is `base_of` + `rel_of`: the block's place at its depth, from the core
    tables at 2^`CS` apart.
- **A grid is sized by its own pipeline's workgroup** (`Job::push` reads `key.group()`). It
  once used the 30-bit tier's, and under a tuning whose two workgroups differed two
  workgroups took the same tile: whole tiles wrong at random. That is what such a bug looks
  like.
- **Four ways to hold a product** (`Mode64`), the first that fits `device_memory64` and the
  device's buffers:
  1. whole, the tables kept;
  2. whole, one prime's tables at a time;
  3. as rows on the device (`Rows64`, from `device_chunk64` or the device's limits);
  4. out of core, the rows in the caller's scratch (4n words, or 6n to hold every prime's x and
     y at once), two batches in flight.
  - **The rows** are the blocks the first d steps leave (`split64`). The column levels run on
    batches of `device_batch64` columns, as a transform of shorter rows. The row levels run on
    each row alone, on a table of its own, so no kernel index passes 2^32.
  - **What crosses to the device** (the I/O pass of 2026-11-27, `.prof-opt/2026-11-27-io/`;
    counted at 2^21 limbs in S, one prime's array):
    - **Every table is made on the device** (`TableSpec64`, `roots_kernel64`): the host sends a
      table's stages' twists and one root a block and depth, and the device makes each root as
      `fill_core64` does, its second word from floor(2^123 / p). No device path builds the CPU's
      tables, which were 96 bytes a limb of host memory in every way of holding a product.
      `test_device64_tables_are_the_cpus` reads every kind of table back against the CPU's.
    - **A forward column batch loads the limbs** in its first pass (`Load64`'s batch form,
      `Rows64::chunk`): the rows of the batch from the first with a limb, b limbs a row turned
      about; slot 0's limb is a word of the dispatch. A product that fits one row loads them in
      the row's own first pass.
    - **Every prime's backward column levels and the CRT are one batch loop** (`Rows64::finish`):
      no prime's result comes down, and none goes back up for the CRT.
    - **Out of core, where the scratch holds every prime's x and y** (6n words, the CPU's 60-bit
      scratch on the pool), each forward batch's limbs go up once for the three primes.
    - So out of core moves 22S across the link where it moved 39S (24S with 4n of scratch), and
      rows send 3S up where they sent 12S. At 2^21 limbs out of core is 323 ms to 165 ms (154 where
      the scratch is 6n, which a one-thread caller's 4n is not since `turn64`), and 148 after the
      simplify pass of 2026-11-28 (the host's gathers into buffers made once, the row tables' roots
      by squaring; `.prof-opt/2026-11-28-simplify/`), and rows 249 to 124 (whole: 52, level). Peak memory out of core 1,524 MB to 541, whole 1,073 to 671.
    - **A product past this machine's memory runs from files** (`examples/out_of_ram.rs`, its
      slices mapped from files): 2^26 limbs an operand, 10 GiB of files on 8 GB, in 44 to 51 s,
      22 GiB of disk traffic, checked at random points. Before the pass the host's tables alone
      were 6 GiB there; at 2^25 limbs it took 46 s and 25 GiB of disk against 13.4 s and 7.5.
    - Rows read without the copies that gather and scatter their batches would be at most 1.07x
      at 2^21 limbs (the copies skipped, timed); not built.
  - **Too large for the device in one way** (out of its memory, or past a limit on a buffer or a
    grid: `Declined::too_large`) frees the kept buffers and takes the next (`gpu::OOM64` forces
    it in the tests). Out of core, the last, is tried again on pieces of half the size
    (`Rows64::piece`, a row or a batch of every row's columns) for as long as that makes the
    largest piece smaller, which stops at about the square root of n points, where the rows
    outnumber a batch's cap (a product of 5,120 points: seven tries, pieces of 5,120 to 80). The
    scratch always holds it: on the pool's plan five primes or six at sizes of at least the
    product's length against four of a 60-bit size under 9/8 of it
    (`test_every_products_scratch_holds_the_device_out_of_core`). So only a fault declines a
    product the tuning sends to this tier (the user's ask, 2026-11-28).
  - **Out of memory is told before the validation errors it causes** (`popped`): a buffer the
    device could not make is invalid, and what uses it then fails validation. With the
    validation error first, as before, a real shortage of memory declined the product instead of
    taking the next way. The tests force the shortage by `OOM64`, past the error scopes, so
    this order is not exercised by them.
  - **A decline partway** leaves outputs and scratch written, and the CPU writes them all.
- **Measured on the M1** (`.prof-opt/2026-11-27-gpu64/`, the build of the profiling pass,
  `impl/final_ab.txt`; `BASE`: two layers, workgroups of 128, strided tiles of 8 columns, trips
  to 27, native words).

  | Limbs an operand | Device | Against the CPU's 60-bit tier, one thread | Eight threads | Against the device's 30-bit tier |
  |---:|---:|---:|---:|---:|
  | 262,144 | 6.08 ms | 0.20 | 0.76 | 1.34 |
  | 1M | 25.8 ms | 0.19 | 0.68 | 1.32 |
  | 2M | 52.2 ms | 0.18 | 0.63 | 1.08 |
  | 4M | 111 ms | 0.19 | 0.65 | 0.90 |

  - **Strided tiles of 8 columns** take six layers a pass where 16 let them take four: 2^21 limbs
    take 27 trips over the buffer where they took 36, 1.12 to 1.16 times as fast from 2^21
    limbs and at three of four mixed sizes, level at 2^20 (the tuner's sizes, which stopped
    there; its 60-bit shape sweeps now run to 2^22).
  - **`device_wide` is still never, and no longer right at 4M limbs**, where the 60-bit tier is
    now 10% faster than the 30-bit one on the device (it was 5% slower before the pass). It has
    not been settled again (`tune --only device`).
  - A workgroup of its own for the strided passes (512 threads, tiles of 2,048 points) was
    built and read 1.04x at 2^20 limbs and 2 to 10% slower at 2^22: a strided pass of eight
    layers no longer waits on memory alone (1.67 ms at 40 GB/s). Removed.
- **The tests** (`tests::device`, `test_device64_*`, under `DEVICE64`):
  - the arithmetic and every butterfly against the CPU's (`probe_butterfly64`);
  - transforms and convolutions at every size to 2,000 points and larger under twelve
    shapes, each asserting which passes its sizes reach;
  - products against schoolbook, the CPU's 60-bit limbs and the device's 30-bit tier;
  - every table the device makes, read back against the CPU's (`test_device64_tables_are_the_cpus`);
  - rows and out of core in 6n and 4n words of scratch and a lopsided product, asserting the ways
    through a split product they reach (`gpu::REACHED64`), the way down and its halved pieces
    (`gpu::PIECE64`, the piece a split product ran on), a decline;
  - each stage's planted faults, listed in the doc's 4.6.

## The 60-bit tier

`Q1`, `Q2`, `Q3` (`NTTPrime64`): 4725·{63, 73, 89}·2^41 + 1 (4725 = 3^3·5^2·7, the least
common multiple of the odd parts), all between 2^59 and 2^60 and 1 mod 2^32, the user's primes
of 2026-11-26. A product runs all three at **one size** (they share their sizes), on whole limbs
as coefficients, for a shorter operand of up to `NTT_MAX_TERMS64` limbs (about 2^50.26; the
test asks for more than 2^50). It shares no kernel with the 30-bit tier. What
it reuses is the size rule (`ntt_radix`, `frequency`), the tests of what splits
(`Tuning::splits`, `core_splits`, `Cut`), the cache's shape and the tests' references.

- **Its sizes are 1, 3, 5, 7, 9, 15, 21, 25, 27, 45 and 135 times a power of two**
  (`NTT_ODD_PARTS64`, `size_parts64`), to 135·2^41 points. A composite runs the radices it is
  made of in turn, the largest prime first (21 = 7 then 3, 25 = 5 then 5, 27 = 3, 3, 3, 45 = 5,
  3, 3 and 135 = 5, 3, 3, 3), so 7 is only ever the outermost stage; two radix-3 stages in turn
  may share one trip over the buffer (`trip9`, "The radix-9 trip"). The pool's list
  (`NTT_ODD_PARTS`, `size_parts`) is its own and has 27 but none of 7, 21, 25, 45, 135, though some
  pool primes hold them. What takes either tier's word (the reordering, `NttSpectrum`) goes by the wider list.
  - **How the list was settled** (2026-11-26, the user's question: is less padding worth a
    dearer point?): the primes were chosen for a radix-11 stage and the odd parts 11, 21,
    25, 45 and 135, each of which was built and timed against padding to the sizes above it.
    21 and 25 won everywhere, 45 and 135 won on the pool and were kept for it (see "Sizes"),
    and **11 lost and was removed**, with its butterfly (see "Radix 11, built and dropped").
    The user then gave primes of 4725 = the kept parts' least common multiple, with 2^41, and
    asked for the radix-9 trip and 27 (`.prof-opt/2026-11-26-radix9/results.md`): 27 gains
    1 to 3% on one thread from about 220,000 limbs and 2 to 8% on the pool, and was added.
  - The primes before: 814346415164620801, 842919973591449601 and 871493532018278401
    (51975·{57, 59, 61}·2^38 + 1, for radix 11, the morning of 2026-11-26); before them
    1086141566382243841, 809064636182691841 and 964227717094440961 (315·2^45 | p − 1, the odd
    parts of 2026-11-25: 1, 3, 5, 7, 9, 15); and before those three with 45·2^48. Neither change
    moved anything that can be measured on one thread (`raw/primes_vs_*_1t.txt` in each of the
    two `.prof-opt/2026-11-26-*` directories: the CRT, convolutions and products within 0.3%).
- **The primes must stay above 2^59**, which the list asserts. Three things rest on it and
  none of them says so where it fails: `F` = floor(2^123 / p) must fit a word (under 2^59 it
  wraps, and every second word made at run time is wrong), a limb must be under 32p for the
  load's subtracts from 16p to reach, and the quotient step's bound (65/64 p). A first set of
  primes for the 7, under 2^59, was dropped for these. A word holds 19.95p of these primes'
  largest (924744254541004801), so 16p, which the lazy schedule goes by, is all there is to
  spare: a radix that needed more (radix 11 kept to 16p too) has no room.
- **The generator** (`Prime64::G`) is the least g whose order holds all of p − 1's twos and
  its 3s, 5s and 7s (`ROOT_PRIMES64`), so every root of every size is a power of it. A
  composite part adds nothing to check, but a prime must be listed: a 25th root is primitive
  only because 5's whole power is in g's order.

- **Arithmetic.** A product by a root is Shoup's: a root is a pair `[w, wq]`, wq =
  floor(w 2^64 / p), and `mul_shoup64(x, [w, wq])` = x·w − hi(x·wq)·p is in [0, 2p) for *any*
  x. Three multiplies where Montgomery's product of two unknowns is four, which is 1.28x on
  a transform here. The roots are plain residues, not Montgomery's. A second word made at run
  time comes from one wide multiply by `Prime64::F` = floor(2^123 / p), with no division
  (`shoup_of64`). The pointwise product is the one product of two unknowns: Montgomery's
  reduction without its last subtraction (`point_on`; `mont_mul_lazy64` is what the tests
  hold it to), so `P_INV` here is the *positive* inverse of p mod 2^64. Its second operand
  comes under 2p first (`Lanes64::settled`), and **how is the target's**, one const saying
  which (`QUOTIENT_STEP`): on AArch64 one step on the word's quotient (`quotient_step64`:
  its top twelve bits times floor(2^72 / p), four instructions for nine, a fifth off the
  pointwise product), elsewhere three conditional subtracts, which a vector does in two or
  three operations each. Every form on a target does the one. The load keeps the
  subtracts everywhere: its loop runs them in NEON's lanes, and the step there was slower.
- **A twiddle a block, not a butterfly.** A block of m points is a polynomial mod z^m − c. It
  starts as the whole buffer with c = 1, and each stage splits a block by c's roots: up to
  four outer stages (twist leg i by rho^i, then a length-r transform on constants), then the
  core's halvings ((x, y) → (x + s·y, x − s·y) for s = √c). A wide layer reads one root for a
  whole block. Backward is the transpose on the same roots, so backward after forward is
  n·x[−j] and a convolution loads limb j at slot (n − j) mod n, as the tier below does. The
  spectrum's order is the tier below's (`spectrum_order` in the tests).
  - **The stages are a recursion** (`network64` for the outermost, `blocks64` under it, and
    `reduced64` in the reference): a block at place `at` of the `blocks` the stages above it
    leave runs its own stage, then each of its blocks at `at·radix + i`, down to a core that
    reads `tw.core(at)`. Its c is w_blocks^f with f = `frequency(blocks, at)`, not `at`:
    the two agree under one stage, which is all there was before 45 and 135, and differ from
    the third (a test that twists by `at` fails only at 45 and 135). `frequency` of a prefix
    of the stages is right because `ntt_radix` takes the largest prime first, so the first
    few stages of a size are the stages of their product.
  - `twiddles::stages` (at most two) is the pool's alone now; the 60-bit tier never calls it.
- **The radix-9 trip** (`trip9_64`, `nine64`; the user's ask of 2026-11-26, a fused radix-3
  stage): where a block's radix is 3, its thirds' is 3 too and the block has at least the
  tuning's `trip9` points, its stage and its thirds' run as one trip over it, a tile of its
  ninths at a time (`tiles64`, as `multi64` does the core's passes). The block's stage
  meets ninths (j, 3 + j, 6 + j) and each third's meets (3j, 3j + 1, 3j + 2); backward the
  thirds' go first. **The steps and the words are the two passes'**, folds included (two
  `grows` in turn), so `test_radix9_trips_leave_the_same_words` holds them equal word for
  word, and nothing else about a size changes (its order, its kinds of table, its spectrum).
  Pairs fuse from the outermost: 9 is one trip, 27 a trip and a pass, 45 a pass and a trip,
  135 a pass, a trip and a pass. A Winograd 9-point would save no products: untwisted it is
  about 10, as the trip is (the multiply by one of the first third is what brings its legs
  under 2p), and twisted 18 either way.
  - **Its radix-3 butterflies carry their flags as types** (`Stage3Fwd<FOLD, UNIT>`,
    `Stage3Bwd<UNIT>`, dispatched once a trip by `nine_fwd`/`nine_bwd`). Six loops in one
    tile's closure are not split by the compiler on a field, and as fields every loop tested
    them a point: 36 instructions where a pass's loop is 30, and the trip 13 to 35% slower than
    two passes on one thread. Since 2026-11-30 every stage's flags are types, the trip's and the
    passes' one type ("Flags as types").
  - Measured on the M1 (`.prof-opt/2026-11-26-radix9/results.md`), ns a point: on one thread
    the trip is level with two passes (0.94 against 0.93 for the whole transform's forward in
    the cache, 1.13 against 1.13 over 64 MB backward); on eight threads over 64 MB it is 0.30
    to 0.37 against 0.51 to 0.55, a trip saved where a pass waits on memory. Whole calls with
    it from every block against without: one thread 1.002 to 1.016 (about 1% slower), two and
    four threads level within the noise, eight threads 0.92 to 0.99 from about 4M points
    (a product at 9·2^19 points 0.932, 45·2^17 0.977, 135·2^15 0.990) and up to 1.11 on blocks
    under about 150,000 points. **`BASE` has it from blocks of 2^19 points**, so every row runs
    it on large blocks (the user's choice: keep it on every width) and none on the blocks where
    eight threads lost.
- **The radix-7 stage** (`dft7`, `Stage7Fwd`, `Stage7Bwd`) is the length-7 transform across
  seven legs in **eight products by constants** (`Prime64::K7`), where radix 5 takes five.
  The six legs' sums by pairs meet three constants as a 3 by 3 circulant, and so do their
  differences; a circulant of three is its mean (one product) and three products on
  differences of its inputs, since the constants less their mean sum to nothing. Nothing is
  brought back into range inside: from leg 0 under 4p and the others under 2p every output
  is under 16p (leg 0's bound and 12p).
  - **It is only ever the outermost stage** (7 and 21 are the odd parts with a 7, and the
    largest prime goes first), on the whole buffer mod z^n − 1, so its legs are never twisted and it carries no roots: forward on a
    loaded operand it is `dft7` alone, 8 products in 7 points, and backward it is the last
    step. From values under 16p (`takes` of 16: tests and the lazy profiles) the six legs
    are brought under 2p (`settled`) and leg 0 under 4p, which is `grows`' fold for a step
    that adds twelve.
  - **Backward takes its legs under 4p as they come** (`dft7`'s `WIDE` form, the flag its
    type as `FOLD` is a pass's). A product takes any word, so only what is added to leg 0
    has to come back into range: the pair sums' total is folded twice to stay under 8p and
    the differences' once to stay under 16p. Three conditional subtracts where bringing
    each leg under 2p first was six: the loop 119 instructions to 107, the stage 0.99 to
    0.89 ns a point, a backward transform 1.2 to 2.5% faster. Its bounds sit at the edge,
    so a fold left out fails the tests in a release build too.
  - `ntt_radix` takes 7 before 5 before 3: the outermost stage is the one that is not
    twisted, so the dearest radix goes there.
  - **A twisted form is not written**, because nothing would reach it: 21 runs 7 first and
    then a twisted 3. A part with a 7 under another stage (35, 105) would need one (a `rho` of
    six roots, as `Stage5Fwd` has four, and a way to bring leg 0 under 4p on the way in).
  - **Its constants are the butterfly's own words** (`Stage7Fwd::k`, a copy of `K7`), not
    `Q::K7` named where they are used. A word at a time the loop has sixteen constant words
    and seven pointers for some twenty-eight registers, and as constants of the code LLVM
    built eleven of them again every turn, four instructions a word: 49 of the loop's 138
    instructions. As words it loads them: 104 instructions, 1.007 to 0.860 ns a point forward
    and 1.229 to 0.994 backward. Forward, **4p and 6p are words too** (`Stage7Fwd::m`): as
    constants that loop built them and their sum again each turn, eight instructions, and
    as words it is 0.860 to 0.807. Backward they stay constants: that loop built neither,
    and as words it read 0.2% slower. (The gain is the plain pass's. Where the first pass
    takes the limbs a tile at a time, on the pool, the same change reads level: 1.000 to
    1.001 on a pool of one thread, which is how that path is read without the pool's
    noise, `gated64` with `--threads 1`.) **None of this is a rule for every constant**: the
    same done to the primes in `ScaledCrt64` made the CRT 13% slower, because a prime here
    is a few set bits and the compiler multiplies by it more cheaply as a constant than as
    a word. Roots, their second words and multiples that are only added have no such
    shape. (The core's loops build none: 41 instructions, 12 of them multiplies.) **Look for
    it by counting `mov` and `movk` inside a hot loop's assembly**, which is how each of
    these was found (`.prof-opt/2026-11-26-radix11/loops.py` counts a kernel's loops in a
    test binary built with `-C symbol-mangling-version=v0`, which keeps the generic
    arguments in the names).
  - **The twisted radix-5 stage carries its constants as words too** (`Stage5Fwd::k`, `::m`:
    `K5` and p, 2p, 4p, 8p). 25's second stage is the first size to run it. Forward its loop
    went from 96 instructions to 71 and 0.991 to 0.964 ns a point, backward from 102 (12 of
    them `movk`) to 87 and 1.130 to 1.017. **The untwisted forms keep code constants**
    (`unit` takes `&Q::K5` and `multiples`): as words the untwisted forward read 0.626 to
    0.658 and the untwisted backward 0.769 to 0.788. The twisted radix-3 loops build nothing
    again (30 and 36 instructions).
  - **Radix 3 and radix 5 backward take their legs under 4p as they come** (`dft3` and
    `dft5`'s `WIDE`, as `dft7`'s; the prof-opt pass of 2026-11-26,
    `.prof-opt/2026-11-26-uncommitted/`). A product takes any word, so only what adds to leg
    0 needs range. Radix 3: from x0 under 4p every output is under 12p, so a twisted stage
    brings leg 0 back by two folds where it was three, 36 instructions to 33 and 0.740 to
    0.647 ns a point (0.743 to 0.668 over 64 MB; the trip's backward 1.502 to 1.344). **Its
    untwisted last step keeps its folds**: without them it was 21 instructions for 27 and read
    9 to 16% slower, as fast as the untwisted forward loop of the same 21. Radix 5: the pair
    sums' total is folded once to 8p for leg 0, one fold where there were four, in both forms
    (84 to 75 instructions, 1.017 to 0.926 twisted; 63 to 57, 0.769 to 0.683 untwisted). A
    caller's backward transform is 1.011 to 1.031x faster at every size with a 3 or a 5, a
    convolution 1.002 to 1.012x, a product 1.003 to 1.012x (one thread; level on eight). Both
    sets of bounds sit at the edge: a fold left out fails the release tests.
  - Measured on the M1 (`profile_passes64`), ns a point: on one thread 0.81 forward and 0.89
    backward, in the cache and over 64 MB alike, where radix 5 untwisted is 0.63, a power of
    two's top two layers 0.24 to 0.32 and its top three in one trip 0.53 to 0.62. So on one
    thread the stage is dearer than the layers it stands for (2.8 of them). On eight threads
    over 64 MB it is 0.27, as every pass is there: one trip over the buffer for 2.8 layers.
    In a one-thread product at 7·2^20 points the stage was 12.7% of the time before those
    two changes (a sampling profile, `.prof-opt/2026-11-25-radix7/`), the CRT 9.1% and the
    core the rest.
- **Radix 11, built and dropped** (2026-11-26; the code is in
  `.prof-opt/2026-11-26-radix11/radix11.rs.txt`, its derivation and bounds in
  `dft11_model.py` there). Twenty products for eleven points, Winograd's count: the legs paired
  over the squares mod 11 (m_u = 3^u), so outputs m and 11 − m are x_0 + G ± H with G and H
  5 by 5 circulants of the C's and S's. Each was its mean (one product) and a zero-sum
  remainder in nine, the first four inputs less the fifth into a 4 by 4 Toeplitz matrix done
  by Karatsuba's transpose, so each output was a sum of four products with no differences
  (and the fifth minus their sum). Every word stayed under 16p, eighteen conditional
  subtracts forward. As the butterfly's words its loop was 269 instructions (60 multiplies)
  and **1.60 ns a point forward, 1.78 backward** (1.98 with code constants, 414 instructions),
  against radix 7's 0.81 for 2.8 layers; on eight threads 0.38, still bound by its
  arithmetic where other passes wait on memory. Products at 11·2^k took 1.05 to 1.12 times
  their time at 3·2^(k+2) on one thread and 45·2^(k−2) on every width, so 11 left the list
  and the code went (the user's rule: a candidate that loses is removed). Each output of a
  zero-sum 5 by 5 remainder needs four products (its rows span four dimensions), so the
  folds are not what to cut; a flag-setting conditional subtract made the loop longer (279).
- **Roots of one are not multiplied by.** The whole transform's block is mod z^n − 1, so the
  top pass of a power of two has one product in four points (`Pass4FwdUnit` and its
  transpose), and the outermost radix stage does not twist its legs (`unit`). With an odd
  count of layers the top *three* are one trip over the buffer from 2,048 points
  (`top8_fwd`, `top8_bwd`, the tuning's `top8_min`): the top layer on four pairs of eighths (`Top2Fwd`, no
  product), then the unit pass on the first half and the general pass on the second, five
  products in eight points, a tile at a time (see "Passes"). A shorter transform keeps the
  top layer as a pass of its own (`Pass2FwdUnit`).
  Forward, a product is also what brings a point under 2p, so those forms need their input
  in range: `forward64` loads a limb under 4p for a power of two and under 2p for a mixed
  size, and `transform64` is told what its input is under (`takes`): 16 where nothing is
  known, and what a loaded operand's would be from `ntt64`, whose input is residues.
- **Tables.** An outer stage's twiddles are constants (`W135`, `W25`, `W21`, `K5`, `K7`,
  pairs; every odd part divides one of the first three, and `unit_root64` reads whichever).
  The core's are `T[m + i]` = the root of block i of the layer with m blocks: the roots in
  bit-reversed order, one table a prime for every power of two, the table for 2^k being the
  front of the table for 2^(k+1). Under an outer stage each block has a c of its own, so its
  table is T times a root of that c a layer (`fill_core64`, whose step roots are worked out
  once a table). They are cached by kind of block, a `BTreeMap` keyed by the block's twist in
  lowest terms (`core_kind(odd, frequency(odd, block))` = (num, den)), so blocks of
  different sizes with one twist share a table: 173 kinds in all (the 135th, 25th and 21st
  roots of one together), 135 of them under 135·2^k. Two words a root, so about 2n words a
  prime for one size; a process that runs many sizes keeps a table a kind at the longest
  core that kind has run. There are no lent tables.
- **The lazy schedule** (the doc's section 5). A word holds sixteen of a prime. Forward
  (Cooley-Tukey) takes and leaves [0, 16p): a step adds to the bound of the points it does
  not multiply (2p a layer, 4p a radix-3 stage, 8p a radix-5 one, 12p a radix-7 one:
  `stage_adds`), and `grows` brings those points back under 8p where the bound would pass
  16p, which is every four layers of the core (under 4p before a radix-7 stage). Backward (the transpose) takes [0, 4p) and keeps to it between passes (a sum of sums
  reaches 16p in a two-layer pass and is brought back by two steps), but **leaves [0, 16p)**:
  its last step has nothing after it to keep in range, and the CRT takes any word. Each
  butterfly asserts its ranges in a debug build. The pointwise product takes two spectra
  under 16p, brings one under 2p, and leaves under 3p.
- **Lanes (`Lanes64`, `field.rs`).** The tier's vector trait: `u64` (one), `Wasm64` (two),
  `Avx2x64` (four), `Avx512x64` (eight; F and DQ, for the one-instruction low multiply).
  **There is no NEON form**: NEON has no 64-bit multiply, so AArch64 runs a word at a time.
  None of the three vector sets has the high half of a 64 by 64 product; each makes it of
  four 32 by 32 products (`mul_hi`), as a word does where a 128-bit product would be a call
  (`mul_hi_halves`, every target without 64-bit registers). `under` is a conditional subtract
  defined for kp to 2^63, which is what lets AVX2 and WebAssembly do it by the difference's
  sign (neither has an unsigned 64-bit compare). `load2`, `load4` and `store4` take words
  that lie in turn apart by twos and fours; AVX-512's go by plain tables (`PICK64`) that
  `test_shuffle_tables` follows on any machine. `reverse` turns a vector's lanes about,
  for `ntt64`'s backward pass. A kernel runs in the build's form, `Vector64` ("Lanes" above),
  and `ntt_lanes64()` is its count (on a generic x86-64 build, the CPU's).
- **Kernels.** A butterfly is a struct implementing `Butterfly64<N>`: `on` takes a word of
  each of N legs or a vector of each, and is written once. `sweep_on` runs one over a pass's
  legs: in vectors, then what a vector leaves in `Lanes64::Narrow` (AVX-512's is AVX2's),
  then a word at a time. A `Kernel64` is a struct of arguments with a generic `run`, and
  `on_lanes64(kernel)` runs it in the build's lanes; on a generic x86-64 build that is inside a
  `#[target_feature]` function, so **`run` and everything under it is `#[inline(always)]`
  with no closures holding vector work**, the same rule as `by_arch!`. The kernels are
  `Sweep` (a pass or a stage over a stretch, through `pass64`), `LeafFwd` and `LeafBwd` (a
  block of at most the tuning's `leaf64` points, every pass), `Pointwise`, the CRT's, and `Mirror` (what
  `ntt64` adds to a backward transform). Every form does
  the same steps on the same values, so they agree to the bit.
  - **A flag a loop would test a point is the butterfly's type**: `Pass4Fwd<FOLD>`,
    `Pass2Fwd<FOLD>`, and the stages' (`Stage3Fwd<FOLD, UNIT>`, `Stage5Fwd`, `Stage7Fwd`,
    `Stage3Bwd<UNIT>`, `Stage5Bwd`). Read from a field inside the generic loop, `fold` compiled
    to two selects a point where a scalar loop had a predicted branch, 8% of a forward
    transform. The stages' fields were still tested a point on this build (radix 5's `fold` a
    select, radix 7's a branch, radix 3's where the first pass loads); as types they read level
    on one thread (±0.3%) and 1.2 to 2.0% faster on eight, within the pool's noise.
  - **A leaf's pass walks its blocks and their roots together** (`leaf_pass`): they lie in
    order, so there is no lookup a block. Blocks of four points, a point a leg, run across
    the lanes instead of along a leg (`quads_on`: `load4` takes the blocks apart, a vector a
    leg, and the roots a vector a word; `Pass4::each` is the butterfly on roots that differ
    by lane).
- **Passes.** Two layers a pass, depth first above `leaf64` points and a pass at a time
  across a leaf. `pass64` takes a block's legs as an array of slices (`legs64`), so
  `each_stretch` can cut a pass into stretches across the pool with safe splits, and
  `each_indexed` runs blocks side by side with the index their roots go by.
  `ntt64_reduced` is the same network a layer at a time on residues under p: the reference
  the lazy kernels are tested against, not a path a product takes.
  - **Several passes in one trip go by tiles** (`tiles64`): the same run of 512 points of
    every leg, which stays in the cache while each pass is swept over it (`sweep64`, the
    butterflies there are, in loops of two to five legs). That is how three layers share
    a trip without a butterfly of eight legs, which was tried: its loop held 27 values in 29
    registers and took 0.58 ns a point in the cache where the tiled trip takes 0.53, and 0.86
    over 64 MB where the tiled trip takes 0.61. **A tile asks for nothing ahead**: asking
    for the next tile's lines at once took a third longer on one thread.
  - **Where the first pass is cut for the pool it takes the limbs itself** (`fills64`,
    `transform64_of`, `load_slots` in `convolution.rs`): each tile is loaded and then swept,
    so the buffer is gone over once for the load and that pass. Only where the load would be
    a pass cut for the pool (`pool_grain`), which is where it waits on memory: on one thread
    it cost up to 1%, as the fused load before it did (3-7%).
- **CRT.** `CRT64.scaled(n)`: Garner's three digits multiplied out, six Shoup products a
  coefficient with the size and the 2^64 in each prime's first constant, the digits lazy
  until each is brought under its prime (`digits`, in lanes), then three limbs from them a
  word at a time (`assemble`: sums with carries). **Its speed moves with the primes' bits**:
  the loop builds their multiples each coefficient, and the primes of 2026-11-25 take a
  `movk` more each than the ones before (88 instructions for 81), which was 3.7% of the CRT
  and 0.3 to 0.4% of a product on one thread, the only thing the change of primes moved
  (convolutions at the sizes there were read 0.999 to 1.002, 1.009 at 4,096 points). The
  loop a word at a time then lost its three bounds checks a coefficient (every slice cut to
  the limbs' length before it: 88 instructions to 77), which gave the 3.7% back (2.0 to
  3.2% of the CRT).
- **Sizes.** `ntt_size64(n, terms)` is the least size at or above n, or `Err(NttTooLarge)`
  where there is none or `terms` passes `NTT_MAX_TERMS64`. A mixed size costs 2-9% more a
  point than a power of two, so the least is the cheapest (by 8-30% over the next, from
  4,096 limbs an operand) but for 15·2^k, the one close call. **It stays, unlike in the tier
  below**: `profile_sizes64` times a product whose operands just fit a size at that size and
  at each above it, and on the M1, 15·2^k against 2^(k+4):
  - One thread: 17% longer at 480 limbs an operand, 5% at 30,720, then 1.5-2% at 2^19 and
    2^21 limbs and under 1% at 2^23.
  - Every gate open: the faster from 2^19 limbs on four and eight threads (1-5% there, 3-6%
    from 2^21) and from 2^21 on two (2-3%). A pass is bound by memory there and it has 6%
    fewer points (and 6% less scratch and tables).
  - Those are even k. At an odd k it is 2.5% slower on one thread and level to 3% slower
    on eight (2^17 and 2^19 limbs), with the same 6% less memory. Before the trip of three
    layers it read 1% faster and 7-16% faster there, which was never 15's gain: **an odd
    count of layers used to cost a power of two a whole pass over the buffer for one layer**
    (a convolution 1.5-1.8 ns a point more than the even size below it and 0.5 more again
    for the next), where 15·2^k pays its lone layer a block at a time (1.3 and 0.8, still).
  - Under 2^16 limbs padding is the faster on one thread, but the tier below is the one to
    run there (61 ns a limb against 110 at 65,536), so `ntt_size64` has no threshold for it.
  - **21, 25, 45 and 135** (2026-11-26; `.prof-opt/2026-11-26-radix11/results.md`, by
    `profile_sizes64` with `NTT_OCTAVE=128,135,144,160,168,176,180,192,200,224,240,256
    NTT_FITS=135,168,176,180,200 NTT_STOPS=144,160,192,224,240,256`, k = 8 to 16): a product
    of operands that just fit the part's size, at each larger size up to the next size the
    list had, as time there over time at its own.
    - **25·2^k against 7·2^(k+2)** (12% more points): one thread 1.05 to 1.15 at every length
      from 25,600 limbs to 6.5M, three runs agreeing; every gate open 1.01 to 1.18 on two,
      four and eight threads; the eight-thread preset 0.96 to 0.99 under 200,000 limbs and
      1.10 to 1.24 above.
    - **21·2^k against 3·2^(k+3)** (14% more): one thread 1.04 to 1.10, and 1.06 to 1.11
      against 45·2^(k−1), the size above it now; the pool 1.01 to 1.26, the preset to 1.6.
    - **45·2^k against 3·2^(k+4)** (6.7% more): one thread level (0.975 to 1.028, 2% behind
      under 200,000 limbs); two threads 0.91 to 0.99; four 1.05 to 1.06 from 1.4M limbs;
      eight 1.04 to 1.11 from 740,000; the preset 1.12 to 1.24 from 370,000.
    - **135·2^k against 9·2^(k+4)** (6.7% more): one thread 0.95 to 0.98 under 300,000 limbs
      and level above (to 1.03 at 4.4M); two threads 0.94 to 1.01; four 1.03 to 1.08 from
      550,000; eight 1.05 to 1.11 from 280,000; the preset 1.14 to 1.16 from 550,000.
    - **45 and 135 are kept for the pool**, the user's decision on the split: where
      `ntt_product` takes this tier (millions of limbs) they are level on one thread and
      faster on four and eight. Their cost a point is the twisted radix-3 stages (0.55 ns
      forward, 0.73 backward, against two core layers in a pass at 0.24 to 0.32). The radix-9
      trip built for them saves trips, not arithmetic, so on one thread it moved neither
      (45: 0.96 to 1.02 against 3·2^(k+4); 135: 0.92 to 1.02 against 9·2^(k+4)).
    - **With the trip on eight threads, 135 lost its lead there** (0.92 to 1.02 against
      9·2^(k+4), where without the trip it was 1.05 to 1.11): the trip gains more at 9·2^k,
      whose trip is the whole transform's and loads as it goes. On four threads (no trip
      measured) it gained 1.03 to 1.04 from 550,000 limbs. The user kept it. 45 still gains
      1.06 to 1.11 on eight threads from 737,280 limbs, the trip on both sides.
  - **27·2^k against 7·2^(k+2)** (2026-11-26, 3.7% more points; `.prof-opt/2026-11-26-radix9/`,
    `profile_sizes64` with 216 in the octave on 128): one thread 0.93 to 1.01 to 110,592 limbs
    an operand and 1.013 to 1.026 from 221,184 to 7M, three runs agreeing; two threads 1.02 to
    1.03 from 221,184; four 1.00 to 1.08; eight with the trip 1.02 to 1.08 from 442,368; the
    preset 1.03 to 1.09 from 221,184. Added, the user's decision on a small gain where the
    tier runs. **25 stays the cheapest for what fits it** with 27 above it: 1.05 to 1.14 on one
    thread, 1.00 to 1.18 on the pool.
  - **7·2^k is the cheapest size for what just fits it**, so the least-size rule holds with 7
    in the list (2026-11-25, `NTT_OCTAVE=12,14,15,16`; a product of operands that just fit
    7·2^(k+1) points, at 2^(k+4) and at 15·2^k, as time over its own):
    - One thread: 1.025 and 1.05 at 28,672 limbs an operand, then 1.04 to 1.06 and 1.05 to
      1.09 at every length from 57,344 limbs to 3,670,016.
    - Every gate open, from 458,752 limbs to 3,670,016: 1.07 to 1.14 and 1.05 to 1.13 on four
      threads, 1.09 to 1.17 and 1.08 to 1.18 on eight; on two, from 917,504, 1.06 to 1.09 and
      1.04 to 1.08.
    - On eight threads under that it is level with the power of two (0.99 at 28,672 limbs,
      0.97 at 57,344), lengths this tier does not serve.
    - A point of it costs more than a point of either neighbour (operands that just fit
      3·2^(k+1) take 1.18 to 1.23 times as long at 7·2^k, for 1.17 times the points); it
      wins by having 7% and 14% fewer of them.
- **What has run where.** AArch64 (a word at a time) and WebAssembly (both forms) are run
  and timed here. AVX2 runs under Rosetta, for correctness only. AVX-512 has never run.
  **Nothing on x86-64 has been timed**: AVX2's four lanes take ten 32-bit multiplies for a
  product a word does in three 64-bit ones, so whether they beat a word at a time on a given
  CPU is to be measured there (`profile_one` with `NTT_LANES_CAP=1` against without, in a test
  build, `docs/tuning-x86.md`). Since 2026-11-30 the form is the build's, so where they lose
  the answer is a build (or a `cfg` in `Vector64`), not a tuning.

Measured on the M1, one thread: a transform is 3.3x (4,096 points) to 9.7x (2^24) faster than
the 63-bit crate's, a convolution 2.9x to 8.7x. It costs 0.28-0.29 ns a point a layer at
every size from 4,096 points to 2^24: bound by its arithmetic, not by memory, which is why
fusing the load with the top pass (the tier below's gain) made it slower here. A lone
convolution with every gate open is 3.4-4.1x one thread from 262,144 points. Under Node on
the same machine WebAssembly's transform takes 4.5 times native's time, and its two lanes are
1.2-1.3x a word at a time.

**On the pool a pass over a large buffer waits on memory, not on arithmetic**
(`profile_passes64`). On eight threads every pass of a 64 MB buffer takes 0.25-0.28 ns a
point whatever it computes, a layer with no product or a radix-5 stage with nine in five
points: 16 bytes in 0.25 ns is 64 GB/s, the M1's bandwidth. The leaves, in the cache, gain
4.0-4.6x from the eight (an efficiency core is 4-7x slower than the others), a two-layer
pass 2.2x, a lone layer nothing. So a pooled transform pays for its trips over the buffer:
two or three of its dozen passes were 30-37% of it. That is what the trip of three layers
and the first pass's load are for (a pooled product 1.09-1.13x at an odd count of layers,
1.03-1.05x at an even one from 2^20 points), and they are worth less or nothing on one
thread (1.03x and 1.00).

- **A block's pass and the passes under it in one trip** (`multi64`: 4^levels legs by tiles,
  the passes a trip each would make, so the words are the same) is the tuning's `trip`, the
  least block that takes it where the core splits, and `trip_layers` how many layers: 4 (its
  pass and its quarters', 16 legs) or 6 (64 legs). When it was built (transforms alone,
  every gate open, the core's at 2^14) it was 5-11% of a pooled transform on eight threads
  from blocks of 2^22 points, nothing on four, and 3.5-7% slower on two. **No row of the
  M1's has it**: under the presets' gates the tuner's convolutions read it within 1% of
  nothing on two, four and eight threads, and paired runs on eight read 4% at 2^24 points
  from blocks of 2^22 and nothing at 2^22. It stays a field, `usize::MAX` (never) wherever
  it has not been measured to pay.
  - **Six layers** (the I/O pass, `.prof-opt/2026-11-27-io/impl/log.md`) are 1.024 to 1.028 times
    as fast as four at 2^23 limbs on eight threads and level at 2^21; under the preset either is
    2.3% slower than none at 2^22 limbs, so `trip` stays never. Eight layers were 4 to 6% slower
    than four and ten overflowed a pool thread's stack (arrays of 1,024 slices held through the
    pool's recursion), so both were dropped. **A leg's run is what decides it**: tiles of fewer
    points a leg as the legs grow (64 and fewer) lost at every depth, from 2% to twice the time.
  - A convolution fused below the cache (x's forward transform of each block, y's, their product
    and x's backward while it is cached) was built word for word and read within 2% either way
    on one thread and eight: reverted (`.prof-opt/2026-11-27-io/patches/c2-fused-convolution.patch`),
    with the cut of each transform's recursion into its levels' own passes that it needed.
- Reading the tables costs nothing that can be measured (the leaves on their own roots
  against roots that stay in the cache: 0-1% on one thread, 0-5% on the pool), so a smaller
  table is a memory measure and not a speed one. **`leaf_roots64`** is that measure: a
  product's tables stop a 64th of a leaf from the top (`ShortNTTTwidles64`), and each leaf makes
  its roots in its thread's buffer (`LeafRoots64::leaf`: the layer's first root, from a root a
  layer and the steps of the block's bits, times a leaf's table of the untwisted kind), the
  table's words. It is 12 to 18% slower (a root a point of a leaf, about 16 instructions, where
  the leaf does about 5 a point a layer), and a product of 2^24 limbs on one thread holds 2.18
  GB where it held 3.77, so no row takes it: it is for a caller short of memory, and what lets
  the CPU's tier run from files past memory (2^26 limbs in 93 s, 111 MB of its own memory).

**The tiers cross inside the pool's reach**, and where is the tuning's `wide`: the
coefficients from which `plan` takes the 60-bit tier. It moves with the thread count, so it
is a row's. On the M1, by limbs of one operand, the 60-bit tier's time against the pool's:

- **One thread**: 14% faster at 2^23 limbs and 2% slower at 2^22, in paired runs of two
  processes. At 3 2^21 one paired run read it 8% faster and the tuner, with both tiers'
  tables in one process, from 4% faster to 10% slower, so the row's boundary is 2^23.
- **Two**: 9-12% faster at 3 2^21, level at 2^22, 6-11% slower at 3 2^20.
- **Four**: 13% faster at 2^22 and 26% at 3 2^21, level at 3 2^20, 11% slower at 2^21.
- **Eight**: 20-22% faster at 2^22 and 27% at 3 2^21, level at 3 2^20 (the row keeps the
  pool there: a tie goes to half the tables), 7-15% slower at 2^21.

The 60-bit tier's tables are twice the pool's, which a caller short of memory answers with
`with_wide(usize::MAX)`. **A product of 2^23 limbs is past what this machine times
cleanly** (8 GB): one of the tuner's readings there was 35% out, with nothing changed.

## Tuning

**Every number that changes speed and nothing else is a field of `Tuning`** (`lib.rs`), which
every call takes by reference, 40 of them: whether a call uses the pool and how small a piece
of it is split there (`pool_from`, `pool_from64`, `split_from`), where a product changes tier
(`wide`), the trip of several passes (`trip`, `trip_layers`) and the radix-9 one (`trip9`),
where a 60-bit product's primes run in turn (`turn64`), how a pass is cut for the pool (`cut_*`, five), the
sizes the kernels
go by (`leaf_log`, `load_top_from`, the prefetch distances, `crt_block`, `twist_run`, `leaf64`,
`leaf_roots64`, `tile64`, `top8_min`, the reordering's three), and the GPU's fourteen: the pool's tier's five
(`device_from`, `device_layers`, `device_group`, `device_columns`, `device_int64`) and the 60-bit
tier's nine (`device_wide`, `device_layers64`, `device_group64`, `device_columns64`,
`device_native64`, `device_trip64`, `device_chunk64`, `device_batch64`, `device_memory64`; "The
GPU path"). The user asked for this shape on 2026-11-24,
in place of a split between knobs a caller owns and constants the crate keeps: **nothing in
the crate decides speed from a constant of its own**. A new speed-only number is a new
field, not a `const`. What the crate asks rayon is not a number: whether the calling thread
is one of a pool's, and whether the pool is one thread (`placed`).

- **The caller decides whether a call uses the pool, not the crate** (the user's decision,
  2026-11-25, in place of ten gates the crate held: five for a call from outside the pool
  and five for work on it, a row a thread count). `Tuning::preset(1)` never touches the
  pool; a wider preset uses it from `pool_from` of work, which is set high. Three
  measurements are behind that, all on the M1 (`.prof-opt/2026-11-24-presets/results.md`):
  - **Near break-even a split's worth is the pool's state, which only the caller knows.**
    The gates were settled in a tight loop, where the pool's other threads are awake. With
    200 microseconds of the caller's own work before each call they are asleep, and the
    same rows read, as a call's time over its time on one thread: a 4,096-point convolution
    on two threads 1.00 back to back and 1.39 apart, 8,192 points on four 0.94 and 1.53, a
    product of 512 limbs on four 1.08 and 1.81; and from one of the pool's own threads
    (BigBits' `set_threads` makes its caller one) 1,024 points on two 0.83 and 1.20, a
    product of 128 limbs on four 1.09 and 1.75. Being a member of the pool saves the
    hand-off and not the wake.
  - **Under a caller's own tasks the crate's splits give nothing, and cost little.** K
    products of 32,768 to 262,144 limbs an operand at once, each a task of the caller's, a
    batch's time with the crate splitting over its time without: 0.29-0.36 for one, 0.50-0.64
    for two, and 0.99-1.03 with as many as threads on four (0.91-1.01 on eight). A split
    offered on a busy pool is a push and a pop; on a pool with idle threads it is what uses
    them.
  - **Only the crate can split inside one call.** A caller can run a prime's convolution a
    task and no more: a product of 32,768 to 524,288 limbs then gains 1.5-1.65x on two
    threads, 2.0-2.9x on four and 2.4-2.9x on eight, where the crate splitting inside gains
    1.7-1.9x, 2.6-3.5x and 2.8-3.7x, and can never gain more than its count of primes. That
    is why the pool's path stayed and a crate on one thread alone was not chosen.

  So there is one threshold for getting onto the pool, where a call gains whether the pool
  was awake or asleep, and everything smaller is the caller's to spread: its own calls side
  by side, each under `preset(1)`. **Do not bring back a threshold that is right only in a
  tight loop.**
- **The setters are the only way in** (`with_<field>`, `with_named`), and each brings its
  value into the field's range. That is what keeps an unchecked kernel safe under any
  tuning, so the fields are not public and a preset is built from `Tuning::FLOOR` by the
  setters too. A field's range is written in its doc in the `tuning!` list, which is also
  where its getter, setter, name and place in `Debug` come from. (`Tuning::on_pool`, which
  the code under a call reads, is no field: `pooled` sets it and no setter does.)
- **Every tuning gives the same results**, and `test_any_tuning_gives_the_same_results`
  holds the crate to it: each field at the ends of its range and at numbers outside it, and
  tunings with every field at random (`NTT_FUZZ=3000` for more, in release and in debug,
  where the kernels' assertions are on). On its first run it found a fill told to happen in
  a pass that does not fill. Residues and limbs are what must not change; a lazy word may
  (where a pass folds, how a top is taken). **A new field goes in that test's `ends`.**
- **Presets** (`preset.rs`): `Tuning::preset(threads)` is the row of the greatest thread
  count at or under `threads`. `m1` holds the M1's rows (1, 2, 4, 8 threads) from one `BASE`
  of the fields no pool changes; aarch64 is `m1`; x86-64, WebAssembly and any other target
  start from `m1` and name what they have measured, which shadows the M1's of that name.
  The tests do not run on presets: `SERIAL`, `ON_POOL` and `SPLIT` in `tests.rs` are written
  out, so a preset measured again cannot stop a test from reaching its path. The one-thread
  row has a tier boundary, so `preset(1)` is not `BASE`; a wider row has the two floors,
  its cuts and its own boundary.
- **Two things a target fixes are not fields**: `NTT_COSTS` (a table, with the pool
  search's two figures) and `QUOTIENT_STEP` (arithmetic: it changes a convolution's lazy
  words, and a vector form would have to do the same step). Both are consts in `preset.rs`.
- **The tuner** (`examples/tune.rs`, public API only) settles a field one of two ways, both
  on pairs timed in turn (a size's figure is the median of the pairs' ratios), a pool's
  width a process (the calls reach rayon's global pool).
  - **A cut, by a sweep on the worse of two readings** (`sweep`'s `apart`): the calls back
    to back and the calls 200 microseconds apart, over the work the cut touches from the
    row's floor up (squares for `cut_light`, `ntt32`/`ntt64` each way for
    `cut_last`), and a value under which any figure reads slower by 2.5 bands does not take
    the field. The cuts were first swept back to back on convolutions from 65,536 points,
    which left four threads' loads whole under that. The rule is strict on purpose and can
    refuse a real gain on one noisy figure (the same code reads up to 7% apart in the
    calls-apart columns), so **a row's cuts are then read against their neighbours all four
    ways by `--compare`** before they are settled: that is where four threads' count came
    from.
  - **A size, by a sweep**: each of a few values against the one held, over a few
    sizes. A value takes the field if it is faster by the tie band (2%, or twice what the
    figures read against themselves) and wins again on twice the pairs.
  - **`split_from` is a sweep too, over calls of 32,768 points and more**, though it reads
    like a threshold. A large transform has blocks of every size under it, so every value
    moves every figure. Settled a size at a time instead (a convolution of the size, its
    transforms split once against whole), it reads what a split is worth to a call of that
    size and not to a block of a larger one: on eight threads of which four are slow that
    put it at 73,728 points, where 4,096 is 20% faster over the sizes (four quarters wait
    on the slowest core, and sixty-four do not).
  - **A threshold, a size at a time** (`threshold`: `pool_from`, `pool_from64` and `wide`): at
    each size of a ladder, the work of that size with the field at it against the field
    shut. With the field at a size, that size and all above it are open, so the field goes
    where the readings from the top down to it sum to the least, under a size where opening
    wins by the band, and above every size where any work read slower than with the field
    shut. What it took the rows going wrong to learn, each still in the code:
    - **A step is every kind of work the field touches at that size**: for `pool_from` a
      convolution on the pool's tier and a product (`product_of`: the product whose primes'
      convolutions come to that many points), for `pool_from64` the 60-bit tier's
      convolution, and its square and an `ntt64` of the same count where those
      are sizes. Judged on the pool's convolutions alone a threshold came out four times
      too high for the 60-bit tier's, which is why that tier now has its own.
    - **The ladder is every size a transform has** (all five odd parts, and 7 on the 60-bit
      tier's), so the size the field lands on is one that was timed. On powers of two alone
      a gate sat an octave under its least win, and 20,480 points fell in between.
    - **The sum, not the first loss from the top.** A split's gain can turn at the top:
      stopping at the first loss shut a gate that gained 12 to 30% under it.
    - **`pool_from` is settled on the worse of two readings**, the calls back to back and
      the calls with the caller's own work between them (`--pause`, 200 microseconds, a
      spin: a sleep would also slow the caller's own core), and it stays above every size
      at which any work's worse reading is no gain at all, since a tie after that pause is
      a loss after a longer one. It is timed from the tuner's own thread, which is outside
      the pool: the dearer way in.

    **Do not sweep a threshold.** A sweep cannot tell two values apart that have no sampled
    size between them, and took the lower: `scripts/preset-check.sh` read the rows it made
    as an 8,192-point convolution at 1.8 times its time on one thread.

    `wide` opens only from a product the 60-bit tier takes by 5%, not by the band: its
    tables are twice the pool's, and the step under each row's boundary read within 3%
    run after run.
  - `--all --threads 1,2,4,8 --rows` prints a preset's rows. `--compare A B` times two
    tunings over a spread of work by the same measure, which is how a finished row is read:
    from the tuner's thread or with `--inside` from one of the pool's, back to back or with
    `--pause`. Its spread is convolutions and products unless `--work` says more
    (`conv,product,transform,back,square,order`: a caller's own transforms each way,
    squares and reorderings), and `--sizes LEAST,MOST` bounds it. **Read a row on all of
    it**: the rows passed on convolutions and products while a reordering took 1.6 times
    its time on one thread. `.prof-opt/2026-11-25-placing/run4.sh` runs the four ways and
    `table.py` puts runs side by side. `docs/tuning-x86.md` is the run for the i7.
- **What the M1's rows are, and were held to.** `split_from` is 4,096 points at every
  width (in `BASE`: over large calls it reads within a point or two of the best from 2,048
  to 8,192 on two and four threads and is the best on eight). `pool_from` is 30,720, 49,152
  and 98,304 points of work on two, four and eight threads: a convolution of 10,240, 16,384
  and 32,768 points, which is 45, 73 and 156 microseconds of the pool's tier on one thread.
  Three runs put it within a step or two of those. Each row against the pool unused, from
  the tuner's thread back to back, the same with 200 microseconds between the calls, and
  with that from one of the pool's threads (`tune --compare "pool_from=..." ""`,
  `raw/compare_floor.txt`):
  - **Nothing is slower than one thread in any of the three** (2.6% at the most, among
    readings of the same code on both sides, which is what everything under the floor is).
    That was convolutions and products. Read since on every kind of work a caller has
    (`--work conv,product,square,transform,back,order`, 207 figures a width, the fourth way
    too, a pool thread back to back: `raw/end_rows_table.txt` and `raw/o1b_after_*.txt` in
    `.prof-opt/2026-11-25-placing/`), what loses to one thread is two reorderings, both as
    they were before that pass: 262,144 words on eight threads (1.05 back to back, 1.17 to
    1.25 apart on 32-bit words) and 73,728 64-bit words on four with the calls apart
    (1.12). One count on one floor does not take the first off the pool without taking
    131,072 words on four threads with it, which gain there.
  - **From the floor up everything gains in all three.** At the floor a convolution takes
    0.75 of its time on one thread on two and four threads and 0.78 on eight back to back,
    and 0.88, 0.95 and 0.90 with the calls apart (the 60-bit tier's at its own floor 0.77,
    0.81 and 0.92, and 0.99, 0.94 and 0.96 apart). From 262,144 points a convolution gains 1.8-1.9x on
    two threads, 3.2-3.5x on four and 3.2-3.8x on eight; a product of 32,768 limbs an
    operand 1.9x, 3.3x and 3.3x, and one of 8,192 limbs 1.9x, 2.6x and 2.5x.
  - **Against the ten gates these replaced**, each build under its own rows through the
    profiles (`raw/gates10_vs_final.txt`), from 65,536 points and 2,048 limbs up: level on
    two threads (within 2%) and on four (within 4%), and on eight level or ahead (a
    convolution of 65,536 points and a product of 8,192 limbs 1.25x faster, the 60-bit
    tier's convolution of 262,144 points 4% slower). **What was given up is what the gates
    gained in a tight loop under the floor**: 1.2 to 1.5 times on convolutions from about
    6,144 points to the floor on two and four threads and from 20,480 on eight, and
    products from 512 limbs an operand to about 1,000. Those are a caller's to have by
    running its own calls side by side.
  - **The 60-bit tier's floor is its own** (`pool_from64`: 13,824, 27,648 and 73,728 points
    of work on two, four and eight threads, the same in two runs of the ladder; its
    convolution of 4,608, 9,216 and 24,576 points). While it shared `pool_from`, at three
    times the work a point, its calls between the two stayed on one thread; there its
    convolutions now take 0.56 to 0.99 of that, its squares 0.58 to 1.00 and a caller's
    transforms 0.50 to 0.92, over the four ways of calling. **No one weight for a 60-bit
    point does for every width**: a third of the pool's floor is right on two threads and
    too low on eight (a convolution of 16,384 points 1.13 with the calls apart), where a
    slow core holds a leaf of 4,096 points.
  - **The cuts** (`.prof-opt/2026-11-25-placing/results.md`): swept on the worse reading,
    two threads kept every one, and the light cut moved on four and eight, where a load
    and a pointwise product had been whole under 65,536 points. Four threads' went from
    eight stretches of 8,192 points to four of 4,096 (cut from 16,384 points): 2 to 23% on
    convolutions of 16,384 to 49,152 points and squares of 24,576 to 49,152 on both tiers,
    in both runs of 137 figures. Eight threads' went from eight stretches to four of the
    same 8,192 (cut from 32,768 points): 1 to 19% on nine figures from 32,768 to 49,152
    points in both runs of 197, and the one figure a row lost to one thread on, a square
    at its floor with the calls apart (1.09), is a tie there now (1.03) and 0.86 to 0.96
    the other three ways. Nothing is slower past the noise under either.
  - **Eight threads against four, and the caller's place.** Rows 4 and 8 differ in their
    floors alone, and on that one tuning the eight-thread pool is the slower from its
    floor to about half a million points: a 65,536-point convolution 0.52 of its time on
    one thread against 0.33, 131,072 points 0.37 against 0.30, a million 0.30 against
    0.31. Four of the eight are slow, a piece one of them takes holds up what waits on
    it, and no cut closes it (every cut finer read 0.86 to 1.05 of the row). And a call
    from outside the pool pays 5 to 37 microseconds over the same call from one of its
    threads, each time. Both are the caller's to choose and are said in `Tuning::preset`'s
    doc and the README; neither is a field.
- **What turning a constant into a field can cost**, each measured when the fields were
  made (`scripts/ab.py base tuning @one`):
  - A field read in a kernel is an argument of the kernel (`Knobs32`; the 60-bit tier
    carries `&Tuning` where it carried the core's gate), read once a pass. That cost
    nothing measurable but a nanosecond on a 64-point convolution.
  - **The pool's CRT keeps its block a constant of the kernel**, a function a size
    (`crt_any::<B>`, `B64` to `B1024`, which is why `crt_block` is one of five powers of
    two). The digits lie a block apart: that stride as a variable took a register a digit
    (11% of the CRT), the digits spread to the largest block cost 4-9%, and all five sizes'
    kernels inlined into one function cost 9%.

## Unchecked code

The kernels work on raw pointers with no bounds checks, and their preconditions (a valid
length, tables that reach it, ranges a whole number of vectors) are `debug_assert!`s only, as
are the lazy forms' value ranges. Break one and a debug build panics where a release build
reads or writes out of bounds, or silently wraps a lane. Judge a change to them in a debug
build first, then run the release and AVX2 configurations above. A tuning cannot break
one: its setters keep every field in the range the kernels take ("Tuning").

## Profiles

`src/profile.rs` (a test-only module) holds timings, not tests: `profile_phases` (a product's
phases by size), `profile_layers` (each kind of layer and stage, a butterfly), `profile_memory`
(the core by size, in and out of the cache), `profile_tables`, `profile_crt`, `profile_small`,
`profile_threads`, `profile_sweep` (whole products by operand length), `profile_cache` (cold
tables on the pool), `profile_costs` (the table `NTT_COSTS` is made from) and
`profile_sizes64` (the 60-bit tier's products at each size of an octave and at the sizes
above it; `NTT_FROM`, `NTT_TO` and `NTT_OCTAVE=15,16` choose what, and its top octave at
`NTT_TO=20` takes 3 GB) and `profile_passes64` (each kind of the 60-bit tier's passes, its
leaves, load and pointwise product, by buffer length, on one thread and across the pool,
through two test-only probes in `transform.rs`). All are
`#[ignore]`d, print tables, and time each vector width the machine has and one lane. They
reach the kernels through `by_arch!` probes, so they are right on x86-64 too. A figure is the
least of many samples.

- Check the machine is idle first (`ps -Ao pcpu,comm | sort -nr | head`). Another process's
  noise mostly falls out of a minimum, but its use of the caches does not.
- Under Node, add `--no-liftoff` to the runner (`node --no-warnings --no-liftoff
  scripts/wasi-run.mjs`). Without it V8 times some functions in its baseline compiler. The
  runner passes the environment through, which is how a profile gets its settings there.
- Rosetta's timings mean nothing: profile x86-64 on x86-64.

**To compare two versions of the code**, one run of each is not enough on a machine that is
doing anything else. `profile_one` prints one figure and nothing else: `NTT_ONE` names it
(`forward`, `backward`, `convolution`, `gated`, `slice_forward`, `build`, `static_convolution`,
`crt5`, `crt6`, `product`, `static_product`, `setup`, `five_wide`, `cold_five_wide`,
`pool_product`, `pool_product_gated`; for the 60-bit tier `forward64`, `backward64`,
`reduced64`, `convolution64`, `gated64`, `product64`, `crt64`, `tables64`, `wide_product`,
`wide_product_gated`; for the transforms as a caller has them `ntt_forward`, `ntt_backward`,
`ntt_forward64`, `ntt_backward64`, a spectrum's reordering `order`, `order_back`, `order64`,
`order_back64`, and every frequency of one read where it lies `spectrum`; a spectrum plan's calls
`spectrum_forward`, `spectrum_term`, `spectrum_plain` (each with `64`) and a whole batch
`spectrum_batch(64)`; under the `wgpu` feature the same on a GPU's spectra, each call waited for
(`device_spectrum_forward`, `_term`, `_plain`, `_batch`, each with `64`), and `Product` on the
device (`device_carried`, `device_carried64`) beside `ntt_product` there (`device_product(64)`); and
for the 63-bit crate `old_forward`, `old_convolution`)
and `NTT_N` is its size. `forward` and `backward` (and their `64`s) are the lazy networks;
`NTT_GATED=1` opens every gate for those and for a caller's. **`forward64` hands the network
values under 16p**, so at a mixed size it times the outermost stage's form for those (legs
twisted by one, or for radix 7 brought into range), which no product runs: a change to the
stage a product runs shows in `convolution64` and `ntt_forward64`, not there. `NTT_LANES_CAP`
caps the lanes (1: a lane at a time; the test build's `cap_lanes`, the 60-bit tier's too), which
is how two forms are compared in one build. (`product` leaves out what a product does before its first transform;
`setup` is that alone.) `pool_product` is `ntt_product` kept on the pool's tier and
`ntt_product` the same on whichever tier the tuning sends it to (each with `_gated`).

**The profiles run under two tunings**: this target's one-thread preset, and for the pool
the same with every call on the pool and its pieces split from 2^14 points ("every gate
open" in the older figures here), or with `NTT_GATES=preset` the preset of the pool's width.
The kinds that call a public function (`gated`, `gated64`, the products, `ntt_forward`) are
placed as a caller's call is; the lazy networks' (`forward`, `backward` and their `64`s) are
called directly from the test thread, so with `NTT_GATED=1` each of their splits is a
hand-off, and under `NTT_GATES=preset` they are on one thread, since nothing has put them on
the pool. `NTT_TUNE="leaf64=1024,cut_core.least=8192"` then sets any fields by name, which
is how one field's values are compared in one build. **A profile's calls are back to back**,
so the pool is awake for them: what a tuning does for a caller with its own work between
calls is the tuner's `--compare ... --pause 200`.

**A profile's figure and the tuner's are two measures, and where a call is placed they can
disagree.** A profile's is the least of many samples, the pool at its best; `tune
--compare`'s is a sample's mean, what a caller typically pays. On eight threads one call's
least time and its typical time are far apart (a 65,536-point convolution: least 111
microseconds, median 177), and a reordering of 131,072 64-bit words read 15% faster on the
pool by the first and level to 60% slower by the second. So a change to where calls are
placed is read by both: `--compare` all four ways for what it does, and the build before
against the build after through the profiles under each preset (`scripts/ab.py A B <kind>
<sizes> --threads N` with `NTT_GATES=preset` and `NTT_GATED=1` on both sides;
`.prof-opt/2026-11-25-placing/start_vs_end.sh`) for what got slower than it was. The first
count tried for a reordering passed the first and failed the second by 43%.

`scripts/snap.sh <name>` saves the tree as a build of its own (its own target directory: a
shared one hands back another build's binary) and `scripts/ab.py A B <kind> <sizes>` runs two
of them, or one under two environments (`--a-env`, `--b-env`), in turn and prints the median
of the paired ratios with its quartiles. `@one` and `@pool` are the matrices. One run of each
is not a comparison, and on the pool it is not one at all: 2 to 8% a run on the M1, about 2%
in a paired median, and a machine with no fan runs 10 to 25% slower once it is warm, which
pairing takes out of the ratios and not out of the times.

## Tests

`src/tests.rs` checks against ground truth (the sums the transforms stand for, the cyclic sum,
schoolbook products, a 192-bit CRT reference) and against the one-lane form.

- **The public API's tests** (2026-11-29):
  - **Level 1.** `test_products_carry_into_their_limbs` holds `Product` to schoolbook, and
    `test_products_carry_across_stretches` covers the carry from one CRT stretch through every
    later one, at one coefficient a stretch.
  - **Level 2.**
    - `test_convolutions_are_their_sums` tests linear and cyclic shapes on both tiers against a
      192-bit schoolbook (`coefficient_sums`), lent tables, and the strict errors.
    - `test_six_prime_convolutions_match_the_60_bit_tier` covers the switch from five primes to
      six.
    - `test_cyclic_convolutions_take_primes_that_share_their_size` and
      `test_bounds_need_what_they_allow` hold the size selectors to brute force.
  - **Spectra.**
    - `test_spectra_sum_shifted_signed_terms` runs batches against a signed 256-bit schoolbook
      (`batch_sums`, `run_batch`).
    - `test_spectra_carry_their_factors_and_bands` covers products of products, mixed factors,
      the middle product's band and empty operands.
    - `test_spectra_split_across_the_pool` (release) runs terms whose runs cross stretches past
      2^18 points.
    - Two `should_panic` tests refuse a band past the rule and spectra of mixed plans.
  - **Across levels.**
    - `spectra_leave` puts the spectrum kernels into `test_kernels_agree_with_one_lane`, both
      tiers.
    - `works()` runs every new entry for the any-tuning test.
    - `test_a_call_is_placed_by_its_work` runs the plans at every floor.
    - `tests::files` holds the calls on files to the calls in memory.
    - `test_device_strict_entries_match_the_cpu` holds the strict GPU entries and `Product` on
      the device to the CPU (with `==` under Rosetta), its scratch the CPU's.
    - `test_device_products_carry_in_every_way` runs `Product` on the device's 60-bit tier in each
      way it holds a product (`gpu::MODE64` says which ran), on 60-bit and pool plans' scratch, with
      all-ones products whose carry crosses every row and batch.
    - `test_device_spectra_match_the_cpu` holds a GPU's spectra to the CPU plan's: batches at every
      odd part (and to schoolbook), the words after each kind of call (`device_bytes`;
      `spectrum_words_match`, against a CPU plan without its fused load, whose words differ from
      a load and a pass: 0 where they leave p), products of products, the band, empty operands, a fault carried to
      `invert`, and storage of the wrong kind refused. Planted faults (a run's constant one run
      off, the sign, the bias, the band's start) each fail it.

- **The tests run under tunings of their own**, written out in `tests.rs` and no preset:
  `SERIAL` (the pool never used), `ON_POOL` (what a caller passes to have every call on the
  pool and every piece split) and `SPLIT`, which is `ON_POOL` as the code under a public call
  is handed it (`Tuning::pooled`), for the tests that call that code directly. A test that
  asserts it reaches a path (`SPLIT.cut_stage.grain`, `pool_grain`, `fills64`) must still
  reach it when a preset is measured again. `test_any_tuning_gives_the_same_results`,
  `test_presets_names_and_ranges` and `test_the_tier_boundary_is_the_tunings` are the
  tuning's own ("Tuning").
- **Where a call runs is tested as what it is** (`test_a_call_is_placed_by_its_work`): the
  thread and the tuning `placed` hands a call under its `pool_from` and over it, from
  outside the pool and from one of the pool's threads, `Tuning::pooled`, and each tier's
  calls going by their own floor (`pool_from64`). **`ON_POOL` has both floors
  at nothing**: a floor added for some kind of call must be opened there, or that kind's
  tests stop reaching the pool without failing. A test thread
  is outside the pool, so a test that calls a public function under `ON_POOL` or `SPLIT`
  goes to the pool, and one that calls `transform64` and its like directly under `SPLIT`
  splits from its own thread. The any-tuning test runs half its random tunings from inside
  a `rayon::scope`. Under WebAssembly rayon makes the calling thread its one worker, so
  there every call is "on the pool" and every join runs in turn.

- A reference with a mostly-zero result cannot see a butterfly that was skipped, because its
  points were zero going in. `dense_convolution_matches` exists for that: keep new
  ground-truth tests dense.
- The differential test cannot see a mistake every form shares. The depth-first schedule is one
  such place, and only `test_large_convolutions_match_the_cyclic_sum` covers it.
- **A pass cut into stretches on the pool is only tested past its threshold.** With everything
  split (`SPLIT`) a stage's butterflies split from legs of 2^14 points and the loads and the
  pointwise product from 2^18; under that the pass runs whole and a test shows nothing of the
  stretches. That test's sizes are chosen to reach each one, and it asserts that they do
  (`SPLIT.cut_stage.grain`, `pool_grain`), so a threshold that moves (`cut_light`, `cut_stage`) fails there
  instead of leaving the stretches unrun. `kernels_agree` also runs each of those passes
  whole and cut at a small grain, on every prime. After changing either, break a stretch on
  purpose and see a test fail.
- The size and pool tests are properties, not lists: a prime's size is the cheapest it has,
  `ntt_sizes32` costs the least of every five and six that hold the coefficient (by brute
  force), and the pool keeps its guarantee. They hold for any cost table, so a new table
  needs only the two figures the search prints. What `candidates` relies on of a table is
  checked when it is compiled.
- BigBits' structured-operand tests do not run against this branch, so this file carries the
  whole weight.
- **The GPU path's tests** (`tests::device`, under the feature) run under a tuning of their
  own, `DEVICE`: `SERIAL` with `device_from(0)`, four layers, 256 threads, 32 columns and
  64-bit products. `SERIAL`'s own one-thread workgroups would be correct and far too slow.
  What they hold:
  - The probe: each arithmetic function on 4,096 cases a prime, against `Lazy`'s word for
    word, on every target, under both forms of `mul32`.
  - Transforms at every size of every prime to 2,000 points and at larger ones, and on P1
    under each `device_layers`, columns 1 and 256, workgroups of 64 and 16-bit products.
    **They assert that their sizes reach a strided and a contiguous tile pass and a pass of
    three exchanges** (`gpu::core_passes`): a tile shape that moves must move a size. A
    twiddle one place off in tile passes only, and a missing barrier, each fail three tests.
  - Convolutions and products, which go through `Job::convolution`, so through the trips, the
    loading first passes, the pairs and the fused product. The convolutions assert that their
    sizes reach a fused pass and a strided pass that loads. Squares at the large sizes are of
    32 scattered limbs: the cyclic sum skips the zero limbs of its second operand, and a dense
    square made it quadratic (the suite hung at 2^18 points). Planted faults each fail two or
    three tests: a trip's twiddles swapped (radix 3) or reversed (radix 5), a load one limb
    off, the fused product against the wrong register, a pair loading the first operand
    twice, a paired trip storing x's points as y's.
  - Convolutions against the cyclic sum and the CPU's words. The CPU's runs without its
    fused load, which leaves 0 where the plain path leaves p.
  - Products against schoolbook and the CPU's limbs, and the all-ones products at the switch
    from five primes to six (release).
  - A forced decline (`gpu::DECLINE`, thread-local).

  **Where the CPU's policy is the rounded multiply's (AArch64), transforms and convolutions
  are held by residue and range.** Run the x86-64 build under Rosetta, which runs Metal, for
  `==`. The any-tuning test has the five fields in its `ends`, so its products reach the
  device too. With no adapter each test prints "NOT checked", and with no 64-bit integers the
  transforms say their products were not checked.
- **The reduced transforms** (`ntt32`, `ntt64`, `dev`'s) are held to the sums themselves
  (`caller_transforms_match`, and the same in `transforms64_match`): forward against the sum
  at each frequency on the root `ntt_root32` gives, in the stages' order and in the
  frequencies' own after `ntt_natural_order`; backward after forward against the input; and
  backward of any spectrum, brought back by `ntt_transform_order`, against the inverse's
  sum. Their passes are also held to the lazy networks' residues a lane at a time
  (`kernels_agree`, `kernels64_leave`), which is what reaches a vector form's remainders.
  `test_points_go_to_their_frequencies` holds `reorder` alone to `spectrum_order`, both
  ways, and `NttSpectrum`'s places with it, at sizes chosen to reach each way through it (the comment there names them: move a
  threshold and move a size). On the pool the passes are cut from 2^18 points only, which
  `test_split_caller_transforms_match` reaches and asserts.
- **The 60-bit tier's tests** follow the same lines (`test_*64*`): the primes and the
  multiply at the ends of their ranges, both transforms against the sums they stand for, the
  lazy kernels against `ntt64_reduced` from values at the top of each range, convolutions
  against the cyclic sum, the CRT against the 192-bit reference, and whole products against
  schoolbook **and against the 30-bit tier**, which shares no kernel with it. Its pool splits
  are reached from legs of 2^14 points; the sizes that reach them assert it. The trip of
  three layers is in stretches from 2^17 points and past one tile from 2^13 (both are in
  `test_split_transforms64_match` and the products' test). **The first pass that loads is
  only reached from 2^18 points with every gate open**, so
  `test_convolutions64_match_the_cyclic_sum` has one size for each kind of first pass (2^18,
  2^19, 3·2^17, 5·2^16, 7·2^16), asserts that each fills (`fills64`), gives it operands that
  end in each half of the transform, and hands it buffers full of what a load must overwrite.
  **The 7·2^k sizes are in every list that walks the tier's sizes** (`sizes64`, from
  `all_sizes64`) and by hand where a list reaches a path (past a leaf, the stage in stretches
  at 7·2^14, the reordering's seven rows through the stack and in chunks). The radix-7
  stage's fold from 16p is held by `dft7`'s assertion alone: random values almost never
  reach its bound, so a release build passes with the fold left at 8p and a debug build
  does not.
  **The composites (21, 25, 27, 45, 135) are in the same lists**, and by hand: past a leaf of
  64 points in `lazy64_matches_reduced` (`SHORT_LEAF`: their own sizes past the usual leaf are
  too slow in a debug build), every nested stage cut into stretches and its blocks side by
  side in `test_split_transforms64_match` (`FINE`, stages cut from 256 points), the
  reordering's 21 to 135 rows through the stack and in chunks (135 twice), a product length
  each against the tier below, the CRT and `works()`. Twisting a block by its place rather
  than its frequency fails seven tests, which is what reaches the third stage.
  **The radix-9 trip is held to the two passes word for word**
  (`test_radix9_trips_leave_the_same_words`: 9, 27, 45 and 135 sizes, forward from 16p and
  from a loaded operand's range, backward, on one thread and with every gate open and stages
  cut fine), and it loads as it goes at 9·2^15 and 27·2^14 in the convolutions' `filled`
  sizes (`TRIP9`). `SERIAL` and `SPLIT` leave it off, so the other tests run the passes; the
  any-tuning test takes `trip9` at its ends and at random. Swapping two thirds' twists inside
  the trip fails three tests, the cyclic sum among them.
- **The 60-bit tier's lanes.** `lanes64_agree_with` holds every operation of a `Lanes64` form
  to a word's (and the two products the kernels are made of to their scalar forms), for each
  form the machine can run. The kernels have no one-lane entry of their own, so
  `test_kernels_agree_with_one_lane` takes what they leave capped to one lane (`cap_lanes(1)`,
  the test build's cap, as for the tier below; `kernels64_leave`: transforms, a convolution, a
  square, at every size to 300 points and past a leaf) and holds every vector form to the same
  words. Under Rosetta with `ROSETTA_ADVERTISE_AVX=1` (or a `+avx2` build) and under
  WebAssembly with `simd128`, every other 60-bit test runs the vector kernels too. What a
  vector leaves of a pass (the narrower lanes) is only reached at sizes whose legs are not a
  whole number of vectors, which the sizes to 300 points are for. The third step of that
  (a word at a time after AVX2's lanes after AVX-512's) runs only on AVX-512.
