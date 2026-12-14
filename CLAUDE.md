# CLAUDE.md

`bigbits-ntt` is the transform core of BigBits (a big-integer library): NTTs mod a pool of eight
primes under 2^30 in SIMD lanes and mod three primes under 2^60 on whole 64-bit limbs, with the
CRT, behind two levels of plans (`Product`; `Convolution` and `SpectrumPlan`). Either tier also
runs on a GPU (`wgpu` feature) and from files past memory (`files` feature). The caller lends
every buffer. Without the default `std` feature the crate is `no_std`, with no dependency: plans
on lent tables, every call where it is made.

**The 12-type public API and feature set are settled** (the user's word, 2026-11-30; strictly
additive ergonomic methods/constants approved in Phase 2 of the 2026-12-11 audit): nothing breaks a
caller (2026-12-01: `Tuning`'s public fields narrowed to the 15 that differ by machine; 2026-12-02:
lent tables on every level and tier, every buffer's linear bound as constants, `Option` thresholds;
2026-12-03: the public slopes doubled, a limb of each of two operands, a `Product`'s limbs at least
a + b - 1 with its top limb returned, a plan taking every length its transforms hold, and the `std`
feature, without which the crate is `no_std`; 2026-12-11: additive sizing queries
`Product::{scratch_len_for, lens, sqr_scratch_len}`, `Convolution::sqr_scratch_len`,
`SpectrumPlan::{cpu, scope, spectrum_len32/64, lens32/64, max_table_len32/64, max_spectrum_len32/64,
MAX_LEN*, MAX_SIGNED_BITS*}`, `Spectrum::error`, `Tuning::{preset_for_pool, min_preset_pool_from*,
TRIP_MIN, CUT_MIN, LOAD_TOP_FROM_MIN, LINE_RANGE, DEVICE_GROUP_RANGE}`). Internals still change:
kernels, backends, structure, the GPU's move to CubeCL.

## Where the detail is

This file keeps each rule in a line. The why, the measurements and the procedures are in
`docs/`, indexed by `docs/README.md`. **Before changing an area, read its document:**

| Before you | Read |
|---|---|
| change a kernel, a network, the arithmetic, tables, the CRT, spectra or threads | `docs/design/cpu.md` |
| change `gpu.rs` or its WGSL | `docs/design/gpu.md` (section 9 is its rules) |
| propose a size, radix, fused pass, gate, cache or knob | `docs/design/history.md`: the decisions, and what was tried and dropped |
| add or change a test, or check a change on every target | `docs/guides/testing.md` |
| time anything or compare two versions | `docs/guides/measuring.md` |
| touch `Tuning`, a preset, the cost table or the pool | `docs/guides/tuning.md` |
| work on something not built | `docs/plans/`: `open.md`, `bigbits.md`, `cubecl.md`, `cuda.md` |
| change what a caller sees | `README.md`, the calling contract (its examples are doctests) |

`.prof-opt/` (git-ignored, this machine only) holds every profiling pass by date: read the
relevant one before redoing a measurement. **Docs describe the code as it is**: a change that
makes one wrong updates it, and a plan that is done is deleted.

## Optimized for large inputs

**Operands of about 2^14 limbs and up** (the user's number); inefficiency below is fine. Judge and
report speed from 2^14 up. Add no cache, table or fast path whose gain is only at small sizes, and
don't chase a slow 16- or 64-point call.

## Commands

```bash
cargo test                                         # src/tests.rs; NEON on the M1, AVX2 (detected) on the i7
cargo test --release                               # no debug_asserts
cargo test --test no_heap                          # lent plans allocate nothing (in `cargo test` too)
cargo test --no-default-features --test no_std     # the crate `no_std`, held to the build with `std`
cargo test --features files                        # tests::files
cargo test --features wgpu device                  # the GPU, both tiers
cargo test --doc                                   # rustdoc and README examples
cargo run --example api_tour                       # every public name, used and checked
NTT_FUZZ=3000 cargo test --release test_any_tuning # every field at random
# on the i7: AVX2 compiled in, in a target directory of its own
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test
# on the M1, x86-64 under Rosetta
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin               # AVX2, detected
RUSTFLAGS="-C target-feature=+avx2" cargo test --target x86_64-apple-darwin   # AVX2, compiled in
cargo test --target x86_64-apple-darwin            # x86-64, one lane
```

WebAssembly, the profiles, `profile_one`, A/B comparisons and the tuner are in the guides.

- Two development machines: an M1 (macOS, 8 GB) and an i7-8750H (Linux, AVX2, 6 cores and 12
  threads, 16 GB, a UHD 630 under Vulkan). Rosetta is for correctness only, and reports AVX2 only
  with `ROSETTA_ADVERTISE_AVX=1`. **AVX-512 has never run** (neither machine has it). On wasm32
  `usize` is 32 bits: shifts stay under 32.
- Rust 1.95 (the i7 has 1.99, whose clippy is clean too), no `rust-toolchain`. **`cargo clippy` is
  clean on every target and feature set**
  (aarch64 ± `files,wgpu`, x86-64, wasm32 ± `simd128`, each with and without `std`:
  `--no-default-features`); keep it so. Where a lint's rewrite slowed a
  kernel, an `#[allow]` says what was measured. `cargo fmt` is not a gate: don't run it over the
  crate in an unrelated change.
- README examples are doctests (`ReadmeDoctests` in `lib.rs`): a non-Rust fence needs its language.
- The benchmark's other side is this repo at `fe508c3`, fetched by git: its first build needs the
  network.

## Code map

| `src/` | Holds |
|---|---|
| `lib.rs` | the public names; `Tuning` (`tuning!`: each field's doc, range, getter, setter, `pub` or the crate's own); `placed`; `join` |
| `field.rs` | primes (`ntt_pool!`, `P1`..`P8`, `Q1`..`Q3`) and their constants; the 30-bit policy (`Reduce`, `Lazy`, `Rounded`, `Red`); `Lanes`/`Lanes64` backends; `by_arch!`, `on_lanes64`, `cpu` (what an x86-64 CPU has, asked of it); `Flag`/`typed!` |
| `twiddles.rs` | tables: the process's caches, and those built in lent memory (`SliceNTTTwidles`, `SliceNTTTwidles64`, `Lent`) |
| `transform.rs` | `transform32`/`64`, every kernel, `stretches`, `steps64`, the tools' reduced transforms and reorderings |
| `convolution.rs` | load, forward, pointwise, backward; `Product`, `Convolution`, `Shape`, `plan`, `product_on` |
| `spectrum.rs` | `SpectrumPlan`, `Spectrum`, the storage kinds, the shift's twist |
| `size.rs` | `ntt_sizes32`, `cyclic32`/`64`, `Bound`, `NttError`; the plans' linear bounds, proved in `const` blocks |
| `crt.rs` | `CRT32`, `CRT64`, their scaled and signed forms |
| `preset.rs` | each target's preset rows, `NTT_COSTS`, `POINTS32`, `REORDER_WORK`, `QUOTIENT_STEP` |
| `gpu.rs`, `*.wgsl` | the `wgpu` path; the kernels are generated here |
| `files.rs` | the `files` feature |
| `tests.rs`, `profile.rs` | the tests; the `#[ignore]`d timings |

`examples/`: `api_tour`, `tune`, `pool_search`, `out_of_ram`. `tests/no_heap.rs`: a binary of
its own for its counting allocator. `tests/no_std.rs`: the public names a build without `std`
has, run against either build. `scripts/`: `snap.sh`, `ab.py`,
`preset-check.sh`, `cost-table.py`, `wasi-run.mjs`.

Flow: `field` → `twiddles` → `transform` → `convolution` → `crt`, with `size` choosing primes and
lengths. **Naming** (kept by the user over one generic type): 60-bit items end in `64`, in the
same modules; a name both tiers share carries `32`/`64` (`cpu32`, `NTTPrime64`); a public name over
both carries none (`Product`); a name one tier alone has keeps its own (`NttSizes`, `P1`).

## Public API

- **The 12 names `lib.rs` lists are all of it**: `Product`; `Convolution`, `Shape`, `SpectrumPlan`,
  `Spectrum`, `Bound`, `Sign`, `DeviceStorage`, `SpectrumStorage`; `NttError`, `Tuning`, `Cut`.
  Modules are private, so `pub` inside one is the crate's own. Adding to the API is adding to that
  list, on purpose.
- `dev` is exported, hidden and not API: per-prime calls, `ntt32`/`ntt64`, reorderings,
  `NttSpectrum`, CRTs, tables, primes, `gpu_adapter`, for the bench, tuner, pool search, profiles.
- **No prime is public**: `NTTPrime32`/`64` are sealed over unexported `Prime32`/`Prime64`.
- A plan fails at once with an `NttError` and states every buffer's length. **Lengths assert in
  release too** (they guard raw pointers); value ranges are `debug_assert`s, and no public call
  takes a lazy word.
- **The caller lends all memory** (scratch, spectrum storage, scratch files). No allocating forms
  without asking.
- **A plan takes every length its transforms hold, not only those it was made for** (the user's
  choice, 2026-12-03, over a cache for a caller without `std`: the plan is what is kept and
  passed on). `Plan::holds` is the whole rule (no coefficient wraps in the least transform, and
  the primes hold the shorter operand's terms), `Product::takes` and `Convolution::takes` say it,
  and every call asserts it in release. Tables and scratch are the plan's whatever the operands;
  a linear `Convolution` keeps its `len` outputs, zeros past the call's own. A new plan or call
  takes lengths by this rule, and no cache or table-sharing goes in for a caller who can keep
  the plan.
- **A `Product`'s `out` is at least a + b - 1 limbs of the call's own operands** (the user's
  choice, 2026-12-03: BigBits' own contract; `out_len` is that for the lengths the plan was made
  for). Given just those, `mul` and `sqr` return the top limb; given more, they
  write it after them, zeros after it, and return 0. Inside, the top limb is apart from the
  limbs (`Out::Carried`'s second) on the CPU and the GPU. The file calls write a + b words.
- **Every level and both tiers have a form on lent twiddle tables** (the user's rule, 2026-12-02,
  for callers with only the stack): `Product::new_in`, `Convolution::cpu32_in`/`cpu64_in`,
  `SpectrumPlan::cpu32_in`/`cpu64_in`, each with its `table_len`. A new plan or tier gets one.
  **A call on a lent plan that stays on the CPU and off the pool allocates nothing and never
  touches the caches**: no `Vec`, `Box` or cache fetch on such a path (`tests/no_heap.rs`,
  `CACHE_FETCHES`). The GPU and the pool may allocate; a lent `Product` still honours
  `device_from`. A 60-bit lent table is whole (`leaf_roots64` is ignored). **A lent plan's
  tables are built as a call is placed** (`Plan::lend`): where it is under the tier's floor, and
  across the pool over it (primes, the 60-bit blocks, a block's table in two).
- **Every buffer a public call takes is under a line in the plan's lengths, at every length**,
  published as `*_SLOPE`/`*_EXTRA` associated constants (flat names, the user's choice), so
  `K N + E` words hold it. **A public slope counts a limb of each of two operands** (the user's
  choice, 2026-12-03): `SLOPE * N + EXTRA` words for operands of N limbs, so every public slope is
  twice its line's in L = a + b (n of a cyclic shape, a spectrum plan's length), and even. The
  lines: the 30-bit tier's are the target's (`POINTS32` beside its `NTT_COSTS`:
  8 L + 120 on AArch64, 8 L + 248 on x86-64, 9 L + 39 on wasm32), the 60-bit tier's every
  target's (7 L + 6, 5 L + 4 in turn, 4 L + 3 a spectrum, to 135 2^38 coefficients). **They are
  proved when the crate is built** (`size.rs`'s `const` blocks, on the `const fn`s the size choice
  itself runs: keep those one implementation), and are what a caller sees: changing a number is
  the user's. A new buffer gets its pair, its row in `test_plans_are_within_their_linear_bounds`
  and in the README's table.
- **Without `std` the crate is `no_std`** (the user's requirement, 2026-12-03, for BigBits: not
  only no heap). `std` is a default feature; `wgpu` and `files` turn it on; without it there is
  no dependency. What is `std`'s, each behind `#[cfg(feature = "std")]`: the process's caches
  and the constructors on them (`Product::new`, `cpu32`, `cpu64`: the `_in` forms go through
  `Product::made` and `on`, never through those), rayon (`placed_past` and `join` run where they
  are without it), `NttError::Device` and `Io`, a spectrum in a `Vec`, the short 60-bit tables'
  buffer (`LEAF_ROOTS`), `dev`'s cached names, the unit tests, `tests/no_heap.rs`, the examples
  and the bench (a test is gated in its own file, not the manifest: `scripts/snap.sh` copies no
  `tests/`). **Code outside those names `core::`, never `std::`**, and takes no `Vec`, `String`
  or `Box`: a path a lent plan runs is the same code in both builds. `tests/no_std.rs` holds the two builds to one
  digest of every word; **a call a lent plan can make goes there too**. The doc examples are the
  build with `std`'s (`cargo test --no-default-features` fails in them: run `--test no_std`).
- `Twidles` in table names is the name, not a typo.

**BigBits** (`../BigBits`) is the one user and already builds against this crate (including
`no_std`), pinned to `ce3e1e2`. Follow-up adoption of Phase 1–2 improvements and local path-patch
testing are in `docs/plans/bigbits.md`. Keep `rayon` at BigBits' version so both share one global
pool.

## Rules

### Arithmetic (`docs/design/cpu.md` 2.3, 3.2 to 3.4)

- **The 30-bit multiply by a known factor is the target's**, by one `cfg`: `Red` is `Rounded` on
  AArch64, `Lazy` (Shoup's) elsewhere; all else goes by `Reduce::ROUNDED`. A table's second word
  comes only from `factor`, `factors_on` or `factor_of`. (`load_residue` and `scale_on` use
  Shoup's everywhere.)
- **Butterflies are written in the policy's steps** (`add`, `sub`, `fold`, `narrow`, the products,
  `gs`, `ct`), each range-asserted in debug. `P_INV` is the *negative* inverse on the 30-bit tier,
  the *positive* one on the 60-bit tier.
- **Every form of a kernel does the same steps on the same values**: one lane, every vector form
  and the GPU agree to the bit, lazy excess included. Reorder or replace a step in every form or
  none.
- **60-bit primes stay above 2^59** (asserted; `cpu.md` 3.1 says what breaks under it).
- **The 60-bit stages' bounds are at the edge**: a fold left out of a backward radix-3, 5 or 7
  stage fails the release tests too; `dft7`'s fold from 16p is held only by its debug assertion.
- **Radix 7's and the twisted radix 5's constants are the butterfly's own words**, not code
  constants (LLVM rebuilds those each turn); `ScaledCrt64`'s primes are the opposite case
  (`docs/guides/measuring.md`, "Reading a loop's code").

### Unchecked code

Kernels work on raw pointers; their preconditions (a valid length, tables that reach it, ranges a
whole number of vectors) and the lazy forms' value ranges are `debug_assert!`s only. Break one and
debug panics where release reads or writes out of bounds or silently wraps a lane. **Judge a
kernel change in debug first**, then release and the x86-64 configurations. No tuning can break
one.

### Lanes, inlining, flags (`docs/design/cpu.md` 2.7, 3.7)

- **Lanes are the build's**: `Vector`/`Vector64` are `cfg` aliases (NEON, `Wasm`,
  `Avx512`/`Avx2`, one lane), and `by_arch!`/`on_lanes64` decide nothing at run time, except on
  x86-64 built without AVX2 (`field::cpu`, `#[target_feature]` wrappers) and in test builds
  (`cap_lanes`). No lane cap in a caller's build.
- **A generic x86-64 build asks the CPU by `core` alone** (the user's change, 2026-12-03, for a
  build without `std`): `field::cpu` reads CPUID and XCR0 once, bit for bit what `std`'s
  `is_x86_feature_detected!` reads, and the wrappers are sound by what it finds. A feature a
  wrapper enables is asked for there with all `#[target_feature]` takes it to bring (AVX-512F
  with FMA and F16C), and `test_the_cpu_is_asked_as_std_asks` holds the answers to `std`'s.
- Generic x86-64 compiles only what inlines into a wrapper, so: a kernel and all it calls is
  `#[inline(always)]`, with no closures holding vector work (`Kernel64::run` and below too); hot
  code outside `by_arch!`/`on_lanes64` is baseline x86-64; `Avx2`/`Avx512` exist only in their
  wrappers or builds that enable them.
- A new backend is an impl of `Lanes`/`Lanes64` plus the target's alias.
- **Flags are types** (the user's rule): no kernel's loop tests a flag it was given; a flag is
  `On`/`Off` (`Flag`) or a const generic, turned from a value once by `typed!`. After adding a
  kernel, check its disassembly (`docs/guides/measuring.md`). The one exception: `interleave`
  keeps `turn` and `back` as values.

### Transforms (`docs/design/cpu.md` 2.4, 3.3)

- **Backward is forward transposed on the same roots**: backward after forward is n·x[−j], so a
  convolution loads limb j at slot (n − j) mod n. No inverse table, no scratch, no bit reversal.
- **Never call `ntt32`/`ntt64` from a convolution or product**: they are `transform32`/`64` plus a
  pass for the tools (5 to 16% of a transform).
- **The spectrum stays in the stages' order**; `ntt_natural_order` and `NttSpectrum` are the
  tools'. Don't fold either into a transform.
- **The 60-bit network and `steps64` (the GPU's list of it) change together**.
- **A loop as short as `reduce_range`'s is unrolled to four vectors a turn**; a one-thread figure
  that moves with an unrelated change is read as `docs/guides/measuring.md` says.

### Tables and caches (`docs/design/cpu.md` 2.5, 3.5)

In a build with `std`, one `RwLock` cache a prime for the process: find tables under the read lock, build what is
missing under the write lock, hold no lock on return. **Never hold one across a transform**: a
thread blocked in a rayon join can run another transform that needs the same cache. So the
cache's own build is never joined (`fill_core64`); only a lent plan's is (`fill_core64_cut`). Caches are
never freed (80 bytes a limb of the largest operand on the 30-bit tier, 96 on the 60-bit).

### Threads (`docs/design/cpu.md` 5)

- **`placed` (`lib.rs`) alone decides where a splittable call runs and its active worker budget**:
  the call's work in points (a transform n, a convolution 3n, a square 2n, a 30-bit product its
  primes' convolutions plus 3/8 of a forward transform for its multi-prime CRT pass, a 60-bit
  product its primes' convolutions, a reordering `reorder_work` by its target's `REORDER_WORK`, a
  spectrum's term its points over `SHIFTED32`/`PLAIN32` or `SHIFTED64`/`PLAIN64`, a plan's lent
  tables their roots over `TABLES32`/`TABLES64`) against its tier's floor (`pool_from`,
  `pool_from64`). Under it the call runs where it is and nothing splits (`pool_budget = 1`); over
  it `pool_budget_for` assigns a crate-private graduated worker budget (`(work * 4) / floor`,
  capped at the pool width and promoting to `usize::MAX` for full-pool work-stealing once saturated;
  on heterogeneous CPUs with `pool > fast_cores()` — detected once with zero heap via macOS
  `sysctlbyname`, x86-64 CPUID `HYBRID` + Linux `/sys/devices/cpu_core/cpus`, or Linux ARM
  `cpu_capacity` — multiplied by `STEAL_OVER = 4` so slow E/LITTLE cores never stall fast cores on
  indivisible quarters) and runs the call on the pool.
- **A new kind of call needs its count measured**, not assumed (`docs/guides/tuning.md`).
- **No threshold that is right only in a tight loop**: one high floor, and smaller work is the
  caller's to spread (the user's decision, replacing ten gates).
- On the pool, prime fan-out (`primes32`, `primes32_sqr`, `join3`), transform block splits
  (`split_from`, `Tuning::splits`, `core_splits`, no core under 256 points), and pass stretches
  (`stretches` / `halves`, `each_stretch`, `each_facing`, `carry_stretches` with `cut_light`,
  `cut_stage`, `cut_core`, `cut_crt`, `cut_last`) split `pool_budget` proportionally and stop
  splitting once `budget <= 1` (`usize::MAX` stays unbounded down to the cut/split floor).
  `cut_last` stays apart from `cut_light`: nothing follows it, and cut as finely as a load it was
  12 to 15% slower.
- Rayon is asked four things, all in `lib.rs` and all behind `std`: `join`, `scope`, whether this
  is a pool thread, and the active pool thread count (`current_num_threads`). A caller-supplied
  pool would replace exactly these. Without `std` nothing is asked: every call runs where it is,
  unsplit.
- **Code under a public call splits by the tuning it is handed** (tests calling it directly pass
  `SPLIT`).

### Tuning, sizes and the pool (`docs/guides/tuning.md`)

- **Every speed-only number is a `Tuning` field**, never a crate `const` (the user's rule); the
  three a target fixes, `NTT_COSTS`, `REORDER_WORK` and `QUOTIENT_STEP`, are consts in `preset.rs`
  (with `POINTS32`, which is no speed number: the bound its `NTT_COSTS` gives).
- **A field that can be off is an `Option<usize>`: `None` is never, or no limit** (the user's
  rule, 2026-12-02; no `usize::MAX` sentinel). 17 are, read only through `reaches` and `capped`
  (`lib.rs`), by name too (`with_named(name, None)`, refused by a plain field), `never` in text.
- **A field is public only if it differs by machine** (or is a caller's switch no preset turns
  on), the user's rule of 2026-12-01: 15 are (`NAMES`). The other 25 measured the same on the M1
  and the i7 and are the crate's own, in `tuning!`'s `crate` group: crate-private getter and
  setter, set by the presets, varied by the tests (`ALL_NAMES`, `with_any_named`) and by
  `NTT_TUNE`. A field moves between the groups on a measurement (`docs/guides/tuning.md`).
- **The setters are the only way in**, each clamping to the range the kernels take.
- **Every tuning gives the same residues and limbs**: a new field goes in
  `test_any_tuning_gives_the_same_results`'s `ends`.
- Row 1 of a preset never touches the pool; `device_from`, `device_wide` and `leaf_roots64` are in
  no row, and `trip` only where it was measured to pay (the i7's rows from four threads, 2026-11-30;
  no M1 row). A finished row is read on every kind of work before it goes in.
- Changing the pool or a cost table means rerunning `pool_search` and fixing three tests' figures
  (the guide lists them), and `POINTS32` where the build's proof no longer passes. `NTT_MAX_LEN`
  (2^23) is the pool's reach: past it `ntt_sizes32` returns `NttTooLarge`.
  **The two tiers stay separate calls.**

### GPU (`docs/design/gpu.md` 9)

- **Kernels are the CPU's steps word for word**; a CPU kernel change is made there too.
- **No loop in a kernel that indexes registers by it**: write kernels out, as `gpu.rs` does.
- **What a pipeline binds is one string** (`Key::access`, `ACCESS`, `CRT_ACCESS`).
- **A grid is sized by its own pipeline's workgroup** (`Job::push` reads `key.group()`).
- **One device, one lock, held until the mapped buffer is read.**
- **The 60-bit tier declines only for a fault**; out of memory is told before validation errors.
- **Spectra on the device wait only for the way back**; nothing else waits on the queue.

### Files

Every file call runs `leaf_roots64 = 0` over the caller's tuning (`Convolution::lean`; a plan on
lent tables keeps them, whole and in memory). Outputs are
preallocated (`F_PREALLOCATE`, `posix_fallocate`) so a full disk is an `Io` error, not a SIGBUS in
a mapped write; a scratch file is `create_new` and removed on every exit. Not on WebAssembly or
big-endian targets.

## Measuring (`docs/guides/measuring.md`)

- **Check the machine is idle first** (`ps -Ao pcpu,comm | sort -nr | head`): other sessions run
  BigBits' tuner and tests on the M1.
- **Compare two versions in pairs** (`scripts/snap.sh`, `scripts/ab.py`), never one run each: the
  fanless 8 GB M1 runs 10 to 25% slower warm, and a pool run moves 2 to 8%; the i7 is a laptop
  whose turbo moves whole runs (`docs/guides/measuring.md`).
- A profile's figure (least of samples) and the tuner's (a mean) can disagree on placement; read a
  placement change by both. Rosetta's timings mean nothing.

## Tests (`docs/guides/testing.md`)

- **Tests run under their own tunings** (`SERIAL`, `ON_POOL`, `SPLIT`, `DEVICE`), never a preset.
  **`ON_POOL` has every floor at 0**: open a new floor there, or its call's tests silently stop
  reaching the pool.
- **A test that must reach a path asserts that it does.** After moving a threshold or a tile
  shape, break the path on purpose and see a test fail.
- **Keep ground-truth tests dense**: a mostly-zero result cannot see a skipped butterfly.
- **Sizes that reach a path are listed by hand** (`SHORT_LEAF`, `FINE`, `TRIP9`, the 7·2^k and
  composite sizes).
- A new public entry goes in `works()`; a call a lent plan can make goes in `tests/no_heap.rs`
  and `tests/no_std.rs` too. GPU tests print "NOT checked" with no adapter.
- After restoring a file a planted fault changed, `touch` it, or cargo keeps the faulted build.

## Tried and dropped (`docs/design/history.md`)

Each lost a measurement and was removed with the code only it reached (the user's rule: no
dormant losers). Don't bring one back without a new reason. In short: ten placement gates, a
run-time lane cap, `Tuning::lanes64`; small-size constants (`CoreFront`, `CHEAPEST_FIVE`); 31-bit
primes, Goldilocks, Montgomery for 60-bit roots, radix 11; on the 60-bit tier the fused load and
top pass, an eight-leg butterfly, trips of eight or ten layers, a convolution fused below the
cache, asking for a tile ahead; prefetching the 30-bit core, sharing reordering cycles, `turn` and
`back` as const generics; on the GPU naga's loop counter off, a 60-bit strided workgroup, reading
the CRT back while it runs, pairing 60-bit forward passes, building the host's tables there; the
single-prime API level.
