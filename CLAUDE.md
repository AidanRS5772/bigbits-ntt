# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`bigbits-ntt` is the transform core of BigBits (a big-integer library), split out as its own
crate: number-theoretic transforms mod a pool of eight primes under 2^30, in SIMD lanes, at 1, 3,
5, 9 or 15 times a power of two points, one prime's cyclic convolution, the choice of primes and
sizes for a product, and the CRT that turns five or six residues into three limbs. It carries
nothing of a big integer (no carries between coefficients, no thresholds, no scratch of its own).
The README states the calling contract and has a worked example. The design is
`docs/ntt-30bit-simd.md`. `docs/ntt-60bit.md` is the tier above it, and `docs/ntt-gpu.md` the
plan for running either tier on a GPU; neither is built.

## Commands

```bash
cargo build
cargo test                                         # in-crate, src/tests.rs; NEON on Apple silicon
cargo test test_ntt_crt_returns_the_coefficient    # one test (tests::<name>)
cargo test --release                               # no debug_asserts: see "Unchecked code" below
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin   # the AVX2 kernels, under Rosetta
cargo test --target x86_64-apple-darwin            # x86-64 with no AVX2: one lane at a time
cargo bench --bench ntt                            # against the 63-bit crate this replaced
cargo run --release --example pool_search          # how the pool was chosen (`-- crate`: ours alone)
cargo test --release profile_ -- --ignored --nocapture --test-threads=1   # where the time goes

# WebAssembly, with its SIMD kernels, under Node's WASI (drop RUSTFLAGS for the one-lane build)
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```

- Rosetta runs AVX2 but only reports it with `ROSETTA_ADVERTISE_AVX=1`. Without it the x86-64
  run takes the one-lane fallback, and `test_vector_lanes_agree_with_one` prints that the AVX2
  lanes were not checked. Rosetta is for correctness only: its timings mean nothing.
- **AVX-512 cannot be run on this machine** (Rosetta stops at AVX2), and has not been run
  anywhere yet. Its kernels are the same generic ones, the x86-64 build compiles and inlines
  them, and `test_shuffle_tables` checks the tables its shuffles go by. Everything else about
  it is first exercised when the suite runs on a CPU with AVX-512F, where `by_arch!` picks it
  and `test_vector_lanes_agree_with_one` checks its lanes (it prints "NOT checked" elsewhere).
- The WebAssembly target needs `rustup target add wasm32-wasip1`. Bun's WASI crashes partway
  through the suite; Node's and wasmtime's run it. `usize` is 32 bits there: every size fits,
  but a shift count on a `usize` must stay under 32.
- Developed on Rust 1.95; there is no `rust-toolchain` file.
- `cargo fmt --check` and `cargo clippy` both report on the tree as it stands. Neither is a
  gate, so don't run `cargo fmt` over the crate inside an unrelated change.
- The README's example is not a doctest (`cargo test` runs none). When a signature in it
  changes, update it by hand and run it once as a scratch example.
- `benches/ntt.rs` measures against `bigbits-ntt-old`, a dev-dependency on this repository at
  `fe508c3` (three 63-bit primes). It is fetched by git, so the first bench build needs the
  network. It and criterion are dev-dependencies everywhere but WebAssembly, where criterion
  does not build. On a CPU with both AVX-512 and AVX2 the benchmark times each.

## The consumer: BigBits

BigBits (checkout at `../BigBits`, repository github.com/AidanRS5772/BigBits) is the crate's one
user.

- **It does not build against this branch.** It is pinned to `fe508c3`, the 63-bit crate, and
  its glue in `src/utils/mul.rs` and `verify.rs` is written for that: three primes typed
  `P1..P3` over `u64`, `Montgomery<P>` buffers, transform scratch, `CRT::scaled(n1, n2, n3)`,
  `reduce_mont` and `mod_mul` on `u64`, `twidles_iter`. All of those changed or went here.
  Moving BigBits over is its own piece of work.
- It depends on this crate by `git` + `rev`, so cargo there builds its own fetched copy, never
  this checkout. To build it against this checkout, from there:

  ```bash
  cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'
  ```

  That override rewrites BigBits' `Cargo.lock`; it is never committed.
- `mul.rs` there does `use bigbits_ntt::*`, and `lib.rs` here re-exports every module flat, so
  **every `pub` item is in BigBits' namespace**. Kernel internals are `pub(crate)` for that
  reason (`Lanes`, `Reduce`, `Lazy`, `Rounded`, `Modulus`, the `*_on` kernels). The spelling
  `Twidles` in `NTTTwidles`, `SliceNTTTwidles` and `DynNTTTwidles` is the API, not a typo to
  fix in passing.
- `rayon` is kept at the version BigBits uses so both run on one global pool.

## Architecture

Six modules, one flow: `field` (primes, arithmetic, lanes) → `twiddles` (tables) → `transform`
(`ntt`) → `convolution` (load, forward, pointwise product, backward) → `crt`, with `size`
choosing the primes and each one's length.

**The pool and its types (`field.rs`).** The primes are one list, in `ntt_pool!`, which hands it
to whatever macro asks: `pool_primes!` makes each a unit struct implementing `NTTPrime` (`P1` to
`P8`), with `NTT_POOL`, `NTT_POOL_EXP` and `with_ntt_prime`; `pool_caches!` in `twiddles.rs`
makes each one's table cache, a static. `NTTPrime` is `P`, `IDX` and `cache()` alone; the rest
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
`prefetch` is a hint only `Neon` gives. `by_arch!` declares a
function that runs a kernel on the machine's widest: it takes `fn name<generics>(args) =>
kernel`, where the kernel is an `#[inline(always)] unsafe fn` whose first type parameter is
the lanes. `ntt_lanes()` makes the choice. On x86-64 it asks the CPU at each call, and the
macro wraps the AVX-512 and AVX2 instances in `#[target_feature]` functions. NEON is always
there on AArch64. WebAssembly has nothing to ask at run time: `Wasm` exists when the crate is
built with `simd128`.

`set_ntt_lanes_cap` (doc-hidden) caps that choice for the whole process, to time or test a
narrower form on a machine with a wider one. Every form gives the same values, so it changes
nothing but the time.

`Avx512` shuffles by one two-source permute on tables (`split_lanes`, `join_lanes`); the other
backends use their own fixed shuffles.

Three rules follow from how that inlining works:

- A kernel and everything it calls must be `#[inline(always)]` with no closures holding vector
  work. Only what inlines into the wrapper is compiled for AVX2; anything else would call each
  intrinsic out of line.
- Anything hot that does not go through `by_arch!` is compiled for baseline x86-64, with no
  AVX2 even from the autovectoriser.
- `Avx2` and `Avx512` must only exist inside their wrappers. Nothing checks this but the macro.

A new backend is an impl of `Lanes` and the target's `Vector` alias, which `ntt_lanes` and
`by_arch!` go by everywhere but x86-64 (whose two forms are chosen at run time: a width in
`ntt_lanes` and a branch in `by_arch!` each). `MAX_LANES` (16) sizes the kernels' small stack
arrays, and `narrow_tail` names each half-size a vector can be wider than.

**Twiddles (`twiddles.rs`).** SIMD loads cannot stride, so tables are contiguous per stage, as
parallel arrays of w and its second word (`factor`). A transform of n = a·2^k points has up to
two outer stages (radix 5, then 3) and the power-of-two core. Each outer stage has its own
table, keyed by (radix, length). The core's layers are one table shared by every length:
`[h + j]` holds w^j for w a primitive 2h-th root, so the table for 2^k is the front of the table
for 2^(k+1).

Every root is a power of the one generator, read from `Montgomery::ROOTS` (const, a root for
each odd part and power of two), and **there is no inverse table**: see "Direction".

Building a table is a large part of a small product on lent tables, so it does as little as
it can. `powers` goes by doubling: each stretch is the powers before it times the base to
their number, so no power waits on the last one and a vector takes several at once. The
second words are made from the first with no division (`factors_on`). And the core's layers
to 2^10 points are not built at all: each prime has them as a constant (`CoreFront`, 8 KB a
prime). A lent table whose core is within it reads the constant where it stands
(`SliceNTTTwidles::core`; the limbs lent for the core go unused), and the cache's table
starts as a copy of it (`fill_core`), working out only the layers past it. The table for 2^k
is the front of the table for 2^(k+1), so the one constant serves every size.

- `SliceNTTTwidles`: built over a `&mut [u64]` the caller lends. It must be exactly the
  transform's length in limbs (the stages' tables add up to exactly that; a debug build
  asserts it). It keeps where each stage's table sits.
- `DynNTTTwidles`: handles (`Arc`s) cloned out of the prime's cache by `dyn_ntt_table::<P>(n)`.
  **The cache is one for the process** (`DYN_NTT_CACHE_P1` to `P8`, an `RwLock` each), not one
  a thread: a product's primes run on whichever of the pool's threads take them. A call finds
  its tables under the read lock, or builds what is missing under the write lock, where a
  second thread wanting the same table waits for it. No lock is held once it returns. Never
  hold one across a transform: a thread blocked in a rayon join can run another transform
  that needs the same cache.

**Transforms (`transform.rs`).** `ntt` picks by length: a factor of 5 first, then 3, then the
core (`ntt_radix`, which the tables' layout follows too). Forward runs a radix stage's
butterflies and then goes on to its contiguous blocks; backward does the blocks first.
Everything is in place: no scratch, no shuffle, no bit reversal.

There are two ways through it:

- **On one thread** (no gate passed, which `splits` decides), a transform is one kernel call.
  `ntt_serial` finds the tables once (`Tables`), chooses the lanes once, and runs every stage
  over every block (`ntt_on`). A power of two goes to `core_2` instead: the smaller function
  to enter, which is most of what a transform of a few dozen points costs.
- **Past a gate**, `ntt_outer` runs a radix stage's butterflies and then its blocks, each a
  transform of its own, side by side past the stage's gate (`each_block`). `core_par` is the
  core's: a block's two widest layers in one pass cut into stretches across the pool
  (`stretches`), then its four quarters side by side, down to `gates.par_core`. Nothing
  smaller than `PAR_CORE_MIN` splits. Each gate's test is written once (`stage_gate`,
  `core_splits`) and `splits` asks them all.
- **A pass that is not a transform is one function with a grain**: the loads, the pointwise
  product, a stage's own butterflies and the core's two widest layers each run through
  `stretches(len, grain, f)`, which calls `f` once over the whole pass where the grain is as
  long as the pass (`usize::MAX`) and otherwise cuts it into stretches across the pool. How
  a pass is cut is one rule, `Cut` (a quarter of its gate, no shorter than `least`, and only
  where that makes `count` stretches), with a constant a kind of pass: `LIGHT` (eight
  stretches of 2^15 points: a load, a pointwise product), `STAGE` (four of 2^12) and `CORE`.
  A task for a microsecond of work costs more than it saves, and a pass halved between a
  fast core and a slow one takes longer than on the fast one alone. `load`, `load_top` and
  `pointwise` are thin fronts over a `by_arch!` kernel that takes a range (`*_stretch`).
  The first two are inlined into `forward`; `pointwise` is kept out of line so that
  `ntt_convolution` stays small enough to inline where it is called (it is `#[inline]`;
  without that a small convolution pays one more call).

The core (`core_2_on`) has three kinds of layer:

- **Wide** (half-size at least a vector): two layers at once in `pass_4`. Where their count is
  odd the single one (`pass_2`) is the widest.
- **Narrow** (half-size under a vector): all of them in one pass (`narrow_run`), two vectors
  of points held in registers from one load to one store, each layer shuffling its halves
  apart with `Lanes::split`, running the butterflies, and shuffling back with `join`.
- **Unit** (half-size 1): its twiddle is 1, so a `fold` stands in for the multiply. This is so
  in every form, including one lane.

Past 2^12 points (`LEAF_LOG`) it goes depth first: a block's two widest layers in one pass,
then each quarter to its end.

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

**The load and the first layer are one pass** where they can be (`forward` and `load_top` in
`convolution.rs`): a power of two of n >= 512 points and an operand of at most n/2 + 1 limbs,
which is every operand of a product that does not wrap but a lopsided one's long side. All
but the first point of the lower half is then zero, so the widest layer's butterfly is a copy
and a multiply, done as the residue is loaded. The two halves are cores of their own after
that (`core_halves`), side by side where a core of their size splits.

**Ranges and scale.**

| Where | Range | Value |
|---|---|---|
| loaded operand, forward in and out | [0, 2p) | the residue; the spectrum, in the stages' order |
| pointwise product | [0, 4p) under `Rounded`, (0, 2p) under `Lazy` | a·b / 2^32 |
| backward in and out, convolution result | [0, 4p) | coefficient · n / 2^32 |

`CRT::scaled` folds each prime's n and the 2^32 into its first constant. Anything reading a
convolution's result without the CRT has to undo both (see `read` in `tests.rs`).

**Sizes (`size.rs`).** A size is a·2^k with a in {1, 3, 5, 9, 15}, within the powers dividing
P − 1 (so 25, 27 and 45 are never sizes). **Sizes and primes are chosen by cost, not length.**
`NTT_COSTS` is a measured table of what a convolution costs a point at each size, and
`ntt_cost(size)` reads it. The least size at or above a target is often not the cheapest: a
radix-3 or radix-5 stage costs more a point than the core's layers it stands in for (15·2^k
costs more than 2^(k+4) at every k), and a small mixed size costs more than the power of two
above it.

- `find_ntt_size::<P>(n)`: the cheapest of P's sizes at or above n.
- `ntt_sizes(n, terms)`: each prime at its cheapest size (the primes differ in which sizes
  they have, so a product's primes usually run at **different lengths**), then the cheapest
  five if their product holds a coefficient of `terms` limb products. Where it does not, the
  least in all of every five that do hold it and the cheapest six: a sixth transform is often
  more than a dearer size or two. The sizes change only where n passes a size, so the answer
  for every product five primes hold is read from a table built once (`CHEAPEST_FIVE`).
- `NTT_MAX_LEN` (2^23) is how far the pool's guarantee goes.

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
coefficient) each cost within a quarter of the cheapest size there is. `ntt_sizes` never
chooses anything dearer than those together. `examples/pool_search.rs` proves the minimum by
exhaustion and ranks the pools of eight by the work `ntt_sizes` would choose from them; the
crate's is the cheapest (1.3% over five transforms of the least cost, on average over the
lengths). `test_the_pool_covers_every_length` checks the guarantee and the search's count of
six-prime lengths.

- The search runs on the cost table of the target it is built for. The pool is the answer for
  AArch64's table. Under WebAssembly's the same pool's worst transform is 1.28 of the least,
  so the test's bound there is 1.3 (`POOL_COST_BOUND`).
- To change the pool, edit the list in `ntt_pool!`, rerun the search (`-- crate` prints the
  crate's pool by its measures and stops), and fix the tests that name a prime's properties
  (`test_ntt_sizes`) or the search's figures (`POOL_COST_BOUND`, `POOL_SIX_PRIME_LENGTHS`,
  which sit beside each cost table in `size.rs`).
- The search has the selection written a second time, to run it on any pool. It checks that
  copy against `ntt_sizes` on the crate's pool each time it runs.

**CRT (`crt.rs`).** `CRT` is a const table of the pool's pairwise inverses and of each odd
part's inverse mod each prime. `scaled(&sizes)` builds a `ScaledCrt` for the chosen primes:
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

**A product's fixed costs** are `ntt_sizes` (about 15 ns, from its table) and `CRT::scaled`
(about 65 ns). Keep them there: a product of 16 limbs is under a microsecond.

## Unchecked code

The kernels work on raw pointers with no bounds checks, and their preconditions (a valid
length, tables that reach it, ranges a whole number of vectors) are `debug_assert!`s only, as
are the lazy forms' value ranges. Break one and a debug build panics where a release build
reads or writes out of bounds, or silently wraps a lane. Judge a change to them in a debug
build first, then run the release and AVX2 configurations above.

## Profiles

`src/profile.rs` (a test-only module) holds timings, not tests: `profile_phases` (a product's
phases by size), `profile_layers` (each kind of layer and stage, a butterfly), `profile_memory`
(the core by size, in and out of the cache), `profile_tables`, `profile_crt`, `profile_small`,
`profile_threads`, `profile_sweep` (whole products by operand length), `profile_cache` (cold
tables on the pool) and `profile_costs` (the table `NTT_COSTS` is made from). All are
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
`crt5`, `crt6`, `product`, `static_product`, `setup`, `five_wide`, `cold_five_wide`) and
`NTT_N` is its size. (`product` leaves out what a product does before its first transform;
`setup` is that alone.) Build each version's test binary in a tree and target directory of its own (a shared
target directory hands back the other version's binary), run the two in turn several times,
and take the median of the paired ratios.

## Tests

`src/tests.rs` checks against ground truth (the sums the transforms stand for, the cyclic sum,
schoolbook products, a 192-bit CRT reference) and against the one-lane form.

- A reference with a mostly-zero result cannot see a butterfly that was skipped, because its
  points were zero going in. `dense_convolution_matches` exists for that: keep new
  ground-truth tests dense.
- The differential test cannot see a mistake every form shares. The depth-first schedule is one
  such place, and only `test_large_convolutions_match_the_cyclic_sum` covers it.
- **A pass cut into stretches on the pool is only tested past its threshold.** With every gate
  open (`SPLIT`) a stage's butterflies split from legs of 2^14 points and the loads and the
  pointwise product from 2^18; under that the pass runs whole and a test shows nothing of the
  stretches. That test's sizes are chosen to reach each one, and it asserts that they do
  (`STAGE.grain`, `pool_grain`), so a threshold that moves (`LIGHT`, `STAGE`) fails there
  instead of leaving the stretches unrun. `kernels_agree` also runs each of those passes
  whole and cut at a small grain, on every prime. After changing either, break a stretch on
  purpose and see a test fail.
- `tables_hold_powers` runs to 2^12 points so that it reaches the core's layers past the
  constant front (`CORE_FRONT`). Move one and move the other.
- The size and pool tests are properties, not lists: a prime's size is the cheapest it has,
  `ntt_sizes` costs the least of every five and six that hold the coefficient (by brute
  force), and the pool keeps its guarantee. They hold for any cost table, so a new table
  needs only the two figures the search prints. What `candidates` relies on of a table is
  checked when it is compiled.
- BigBits' structured-operand tests do not run against this branch, so this file carries the
  whole weight.
