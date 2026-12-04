# Testing

`src/tests.rs` checks the crate against ground truth (the sums the transforms stand for, the
cyclic sum, schoolbook products, a 192-bit CRT reference, a signed 256-bit schoolbook for
spectra) and against the one-lane form. BigBits' structured-operand tests do not run against this
crate, so this file carries the whole weight.

## What to run

```bash
cargo test                                         # NEON on the M1; AVX2, asked of the CPU, on the i7
cargo test test_ntt_crt_returns_the_coefficient    # one test (tests::<name>)
cargo test --release                               # no debug_asserts
cargo test --test no_heap                          # lent plans take nothing from the heap (in `cargo test` too)
cargo test --no-default-features --test no_std     # the crate built `no_std`, held to the build with `std`
cargo clippy --no-default-features --all-targets   # and on each target: the build without `std` is clean too
cargo test --features files                        # the calls on files (tests::files)
cargo test --features wgpu device                  # the GPU, both tiers (device64: the 60-bit tier's)
cargo test --doc                                   # the plans' rustdoc examples and the README's
cargo run --example api_tour                       # every public name used once and checked
NTT_FUZZ=3000 cargo test --release test_any_tuning # every field of a tuning at random

# x86-64 on the i7 (Linux): the plain commands above ask the CPU (AVX2); then compiled in, in
# a target directory of its own so the two builds do not displace each other
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test           # and --release
CARGO_TARGET_DIR=target/avx2 RUSTFLAGS="-C target-feature=+avx2" cargo test --release

# x86-64 under Rosetta on the M1: three ways into the kernels
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin               # AVX2, asked of the CPU
RUSTFLAGS="-C target-feature=+avx2" cargo test --target x86_64-apple-darwin   # AVX2, compiled in
cargo test --target x86_64-apple-darwin                                       # one lane
cargo test --target x86_64-apple-darwin --features wgpu device                # 30-bit device held with ==

# WebAssembly under Node's WASI (drop RUSTFLAGS for the one-lane build)
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```

A change to a kernel is judged in a debug build first (its preconditions and lazy ranges are
`debug_assert!`s, which release does not check), then in release and the x86-64 configurations.

- **The i7** (a Core i7-8750H: AVX2, no AVX-512) runs the AVX2 kernels of both tiers natively,
  both ways into them: a generic build asks the CPU, and a build with `+avx2` or
  `target-cpu=native` has them compiled in. Both are needed. What the generic build finds asking
  (`field::cpu`, by `core` alone) is held to what `std` finds by
  `test_the_cpu_is_asked_as_std_asks`, which a build with AVX2 compiled in does not have: it asks
  nothing. The whole suite a lane at a time is Rosetta's (below) or WebAssembly's without
  `simd128`; here the one-lane form is held to the vector forms by
  `test_kernels_agree_with_one_lane` and `test_vector_lanes_agree_with_one`. Its GPU is an Intel
  UHD Graphics 630 under Mesa's Vulkan, where the 30-bit device is held to the CPU's Shoup words
  with `==`. `files` runs there on Linux's `posix_fallocate`.
- **Rosetta** runs AVX2 but reports it only with `ROSETTA_ADVERTISE_AVX=1`. Without it a generic
  x86-64 build takes the one-lane fallback, and `test_vector_lanes_agree_with_one` prints that
  the AVX2 lanes were not checked. Rosetta also has Metal, and there the 30-bit device is held to
  the CPU's Shoup words with `==`.
- **AVX-512 has never run**, in either tier: neither machine has it. Its kernels are the generic
  ones, the x86-64 build compiles them, and `test_shuffle_tables` checks the tables its shuffles
  go by. Everything else about it is first exercised on a CPU with AVX-512F (and DQ for the 60-bit
  lanes), where `test_vector_lanes_agree_with_one` should print nothing "NOT checked". The crate's
  asking for it is held to `std`'s only at "not found" until then.
- **WebAssembly** needs `rustup target add wasm32-wasip1`. Node's (18 and later) and wasmtime's
  WASI run the suite; Bun's crashes partway. `usize` is 32 bits there: a shift on a `usize` stays under 32.
  A panic ends the process there, so the harness leaves `should_panic` tests out, and a check
  that catches one (`catch_unwind`) runs only under `cfg!(panic = "unwind")`.

## The rules the suite keeps

- **The tests run under tunings of their own**, never a preset: `SERIAL` (the pool never used),
  `ON_POOL` (every call on the pool, every piece split), `SPLIT` (`ON_POOL.pooled()`, for code
  called below a public call) and `DEVICE` for the GPU. **`ON_POOL` has every floor at 0**: a
  floor added for a new kind of call must be opened there, or that call's tests stop reaching the
  pool without failing.
- **Code under a public call splits by the tuning it is handed**, so a test that calls
  `transform32`, `transform64` or the like directly passes `SPLIT`.
- **A test that must reach a path asserts that it does** (`SPLIT.cut_stage.grain`, `pool_grain`,
  `fills64`, and the GPU's in `design/gpu.md` 9), so a threshold or a tile shape that moves fails
  there instead of leaving the path unrun. After changing one, break the path on purpose and see a
  test fail.
- **Keep ground-truth tests dense.** A reference with a mostly-zero result cannot see a butterfly
  that was skipped (`dense_convolution_matches`).
- **The differential test cannot see a mistake every form shares**: the depth-first schedule is
  covered only by `test_large_convolutions_match_the_cyclic_sum`.
- **Every form of a kernel agrees to the bit** with the one-lane form, lazy excess included
  (`test_kernels_agree_with_one_lane`, `==`).
- **Sizes that reach a path are listed by hand** where a list would not: past a leaf
  (`SHORT_LEAF`, for the composites in debug builds), each stage cut fine (`FINE`), the radix-9
  trip (`TRIP9`, held word for word to two passes by `test_radix9_trips_leave_the_same_words`),
  and the 7·2^k and composite sizes in every list that walks the 60-bit sizes.
- **The size and pool tests are properties**, not lists: they hold for any cost table but for the
  pool search's two figures.
- **Every tuning gives the same residues and limbs.** `test_any_tuning_gives_the_same_results`
  puts each field at its ends, outside them, and at random: **a new field goes in its `ends`**, and
  `works()` lists every public entry for it, so **a new entry goes there**. It runs half its
  random tunings inside a `rayon::scope`; under WebAssembly rayon makes the calling thread its one
  worker, so every call is "on the pool" and every join runs in turn.
- **A plan on lent tables is held three ways.** Its tables are the cache's word for word
  (`test_cached_tables64_match_built_ones`, with a transform on each under every regrouping);
  it takes nothing from the caches (`test_plans_on_lent_tables_leave_the_caches_alone`, by
  `CACHE_FETCHES`, a count of this thread's fetches under `cfg(test)`: under `SERIAL` every call
  runs on the thread that counts, and the cached plan beside it must move the count); and it
  takes nothing from the heap (`tests/no_heap.rs`, a binary of its own with a counting
  allocator, through the public names on `Tuning::preset(1)`: every call of every level on both
  tiers, and each plan with its buffers on the stack as `K N + E` words sized by its constants).
  **A new call a lent plan can make goes in `tests/no_heap.rs`**, and a new lent form in
  `works()` too.
- **The build without `std` is held to the build with it** (`tests/no_std.rs`, through the public
  names a build without `std` has). The unit tests need the process's tables and the pool, so
  they are the build with `std`'s (`cargo test --no-default-features` has none, and its doc
  examples, written for that build, do not compile: run `--test no_std`). This test runs under
  either: every level on lent tables on both tiers, under one thread's preset and under a preset
  that asks for the pool, against schoolbook, the sums and all ones' closed form, and every word
  it writes goes into a digest that must be the same constant in both builds (`WORDS`, and
  `LARGE` for products from 2^14 limbs in a release build). So what the unit tests hold of the
  one build holds of the other. It prints which build it ran against. A fault in a kernel fails
  it in both builds; changing what it calls changes the constants, which are then read off the
  build with `std` and must hold without it. **A new call a lent plan can make goes there**, as
  in `tests/no_heap.rs`. That the build is `no_std` in fact (nothing of `std` named, no
  dependency) is the compiler's to say: `cargo build --no-default-features`, and
  `cargo tree --no-default-features -e normal` shows the crate alone.
- **A plan is held on lengths it was not made for** (`test_a_plan_takes_every_length_it_holds`):
  against schoolbook on its own lengths, shorter ones, an empty operand and the last coefficient
  its least transform holds cut four ways, random limbs and all ones, on the process's tables
  and lent ones, both tiers, on and off the pool, with `takes` held to the plan's sizes either
  side of each edge. It asserts that plans held more than they were made for and that squares
  ran on a product's plan. The edge in terms, where five primes stop holding the shorter
  operand, is asked of `takes` there and multiplied, all ones, in
  `test_all_ones_products_at_the_six_prime_switch` (release). A linear convolution's are in
  `test_convolutions_are_their_sums`; the device's in its product and strict-entry tests
  (`shorter_on_the_device` counts that the call reached it); `works()` and `tests/no_heap.rs`
  each call a plan on shorter operands.
- **Lent tables built across the pool are the ones built in turn**, word for word
  (`test_lent_tables_are_built_across_the_pool`): both tiers under `SERIAL` and `SPLIT`, and the
  60-bit tier with its blocks and tables cut from 64 roots, at every size to 2^13 points. Both
  builds share their code a prime, so what holds the words themselves is the cache's
  (`test_cached_tables64_match_built_ones`) and the sums. The test counts the build's joins
  (`TABLE_JOINS`, this thread's, under `cfg(test)`: between primes, between blocks, inside a
  table) from one of the pool's threads, where the first of each kind is that thread's own: a
  build in turn makes none, and a build through a plan makes them from its floor and not under
  it.
- **Every buffer's linear bound is held to the real plans**
  (`test_plans_are_within_their_linear_bounds`): at each size, either side of it and at none,
  under every kind of bound, on and off the pool. The build proves the lines against the size
  choice (`design/cpu.md` 2.2); this holds the lengths the plans report to them, and asserts each
  target's extra is the least its slope takes and each public slope twice its line's.
- **The GPU's tests** print "NOT checked" with no adapter, never pass in silence. What they cover
  is `design/gpu.md` 8. A product on a plan with lent tables must reach the device
  (`gpu::PRODUCTS` counts) and, declined, run on its lent tables.

## Planted faults

A fault put in on purpose (a twiddle one place off, a fold left out, a path's threshold moved)
must fail a test; if none fails, the suite has a gap. The GPU's each fail two or three
(`design/gpu.md` 8). After restoring the file, `touch` it: a restored backup has an old mtime,
and cargo keeps the faulted build.

For the lent tables: the lent arm of `with_tables64!` dropped (the fetch count fails), a block
built with the next block's twist (the composite sizes fail), a `Vec` on a path a lent plan runs
(`no_heap` fails), and a target's `POINTS32` lowered by one (that target does not build). For
their build on the pool, each failing `test_lent_tables_are_built_across_the_pool`: the far half
of a prime's blocks built from the near half's first block, a table's top layer from the next
layer's root, `Plan::lend` not placed, either tier's primes left in turn, and the block's or the
table's cut never taken. Wrong primes for half a plan fail the sums, not that test: both builds
share it.

For the lengths a plan takes, each failing `test_a_plan_takes_every_length_it_holds`: a
coefficient past the least transform taken (either tier), the primes' terms not asked, the plan's
own `out_len` asked of a shorter call, and an empty operand sent to the transforms. A linear
convolution taking a coefficient past its `len` fails
`test_a_linear_convolution_refuses_coefficients_past_its_own` and the sums.

For the build without `std`, each failing `tests/no_std.rs` run against it
(`--no-default-features`): a 60-bit prime handed the next prime's lent tables, and a lent 30-bit
core table with its two words changed over. That build has no arithmetic of its own to plant a
fault in: what differs from the build with `std` is what is left out.

For the asking of the CPU, each failing `test_the_cpu_is_asked_as_std_asks` on the i7: AVX2's
bit read a place off, AVX2 counted only where the system keeps AVX-512's registers, and OSXSAVE's
bit read a place off. A fault in what AVX-512 takes cannot fail there, where neither side finds
it.
