# How bigbits-ntt got here

The decisions that shaped the crate, which a change should not quietly undo, and everything that
was built or worked out, measured, and dropped. How each part works now is in `cpu.md` and
`gpu.md`.

## Decisions

- **From one tier of 63-bit primes to two.** The crate began on three 63-bit primes with scalar
  Montgomery arithmetic, which does not vectorise (`cpu.md` 2.1). It became a pool of eight 30-bit
  primes in SIMD lanes and three 60-bit primes on whole words (`cpu.md` 3.1). That first crate is
  commit `fe508c3`: the benchmark's other side, and what BigBits is still pinned to.
- **Built for operands of about 2^14 limbs and up.** Tables and fast paths whose gain was only
  under that were taken out (below), and speed is judged from there up.
- **The caller decides parallelism.** Ten placement gates tuned in a tight loop were replaced by
  one high floor a tier (`pool_from`, `pool_from64`): whether a split near break-even pays
  depends on whether the pool is awake, which only the caller knows (`cpu.md` 5).
- **Every number that changes speed and nothing else is a field of `Tuning`**, with presets by
  target and thread count. The crate keeps no knob of its own.
- **The caller lends all memory**: scratch, spectrum storage, scratch files, and the twiddle
  tables where it asks, on every level and both tiers (2026-12-02, below).
- **The lanes are the build's.** A run-time lane cap and a lanes field in `Tuning` were removed;
  only a generic x86-64 build asks the CPU.
- **Flags are types**, turned from values once by `typed!`: a 30-bit spectrum's terms ran 1.15
  to 1.39 times as fast on one thread that way.
- **Names carry `32` or `64`** where both tiers have the item, kept over one generic type.
- **The two tiers stay separate calls.** Past the pool's reach the 60-bit tier is the one there is.
- **A losing candidate is removed** with the code only it reached, not kept dormant.
- **2026-11-29: the single-prime level of the API was removed** (`Ntt32`, `Ntt64`): on primes a
  caller cannot choose it had little use. Its code, and the 53-name API tour it replaced, are at
  `.prof-opt/2026-11-29-level3/`. The API is 12 names.
- **`SpectrumPlan` holds 2^177 either side of zero**, which takes BigBits' batch bound from
  2^186 to 2^176; accepted over more primes.
- **2026-11-30: the pool was kept** after 27 became a size, though the pool search now ranks
  another pool of eight first (`cpu.md` 2.2).
- **2026-11-30: the API and the feature set are final for now.** Internals (kernels, backends,
  code structure) still change.
- **2026-12-01: `Tuning`'s public fields are the 15 that differ by machine** (the user's rule,
  narrowing the API frozen the day before). Every field was measured on the i7 against the M1's
  value. A field whose best value differed stayed public: `pool_from`, `pool_from64`,
  `split_from`, `wide`, `trip`, `cut_light`, `load_top_from`, `line` (64 bytes against 128: 8 to
  22% on reorderings from 2M words), `device_group` (128 against 256: 10 to 17% on the UHD 630)
  and `device_native64` (two 32-bit words against one 64-bit: 31% from 2^20 limbs). So did the
  caller's switches, which no preset turns on: `device_from`, `device_wide`, `turn64`,
  `leaf_roots64` and `device_memory64`. The 25 whose best value was the M1's are the crate's own,
  fields still (the presets set them, the tests vary them, `NTT_TUNE` reaches them) but with no
  public getter, setter or name: `trip_layers`, `trip9`, `cut_stage`, `cut_core`, `cut_crt`,
  `cut_last`, `leaf_log`, `prefetch_from`, `prefetch_ahead`, `crt_block`, `twist_run`,
  `tile_ahead`, `tile_ask_from`, `leaf64`, `tile64`, `top8_min`, and on the GPU `device_layers`,
  `device_columns`, `device_int64`, `device_layers64`, `device_group64`, `device_columns64`,
  `device_trip64`, `device_chunk64` (rows 59 to 73% slower than one buffer) and `device_batch64`
  (a pass of 8,192 columns 2.3 times every column's time). `cut_light` and `split_from` differ only
  on twelve threads, each by under 1%. Raw output at `.prof-opt/2026-12-01-universal/` on the i7.
- **2026-12-02: every level and both tiers take lent tables, and every buffer has a linear
  bound** (the user's decisions, widening the API frozen on 2026-11-30). `Product` always took
  its tables from the process's caches and the 60-bit tier had no lent form, so a caller with
  only the stack could not use the crate: BigBits' static integers, N limbs by N, whose memory is
  `K N + E` words for const generics and literals. Nor could such a caller size a buffer: stable
  Rust takes no `const fn` of a generic N as an array's length. So `Product::new_in`,
  `Convolution::cpu64_in` and `SpectrumPlan::cpu64_in` joined the two `cpu32_in`s, and each
  buffer's line in the plan's lengths is a pair of flat named constants (`TABLE_SLOPE32`,
  `SCRATCH_EXTRA`, ...). Settled with it:
  - **The bounds hold at every length**, not from some least N, and are **constants, not a
    function**: a count of rows that does not depend on N is what an array of `[u64; N]` can
    take.
  - **The 30-bit slope is the target's**: 8 on AArch64 and x86-64, 9 on WebAssembly, each with
    the least extra its cost table takes, proved when the crate is built (`cpu.md` 2.2). One
    slope of 9 everywhere was the other choice. A figure of 8.13 worked out by hand before the
    proof existed was wrong; the proof has the last word.
  - **Not keyed by thread count** (asked, as a `THREAD1` set). Only the 60-bit scratch differs
    with it, 4 words a point with the primes in turn against 6 side by side, and that got a pair
    of its own (`SCRATCH_TURN_SLOPE64`).
  - **A 60-bit lent table is whole**: `leaf_roots64` is the cached tables' switch, and a lent
    plan ignores it.
  - **The GPU may allocate.** A lent `Product` goes to the device where `device_from` says, as
    any other, on the device's own tables; static code stays on the CPU by leaving it at `None`.
- **2026-12-02: a threshold that can be off is an `Option`** (the user's rule: `usize::MAX` for
  "never" read as a number). 17 of `Tuning`'s 40 fields, 11 of them public: `None` is never, or
  no limit, by name too (`with_named(name, None)`, which a plain field refuses) and as `never`
  in `NTT_TUNE` and the tuner's text. They are read only through `reaches` and `capped`. `Tuning`
  grew by 136 bytes and no figure moved, in pairs over both of `scripts/ab.py`'s matrices on the
  i7 (the two rows that read 1.8 and 2.0% slower in seven pairs read as the same build against
  itself in fifteen).
- **2026-12-02: a plan's lent tables are built on the pool** where the tuning takes the build
  there (asked for by the user the day the lent forms went in; they had been built where the
  plan was made, a prime after another). `placed` weighs the build as it does a call, its roots
  over `TABLES32` (5) or `TABLES64` (4) against the tier's floor, so `Tuning::preset(1)` still
  builds where it is and takes nothing from the heap. On the pool the 30-bit primes are built
  side by side; the 60-bit primes too, each prime's blocks side by side and a block's table in
  two. On the i7 with the calls apart, each preset against the pool unused: the 60-bit build is
  1.15 to 3.1 times faster from its floor (1.3 to 1.8 past the cache, where the build is bound
  by memory at about 10 GB/s written), the 30-bit build 1.1 to 1.5 times from 98,304 to 262,144
  points a prime and level to 1.15 past the cache. Two threads give the 30-bit build nothing
  just past its floor (level within 7%) and a tenth from 196,608 points. From one of the pool's
  own threads, with nothing to hand over, both gain more (1.4 to 2.0 and 1.6 to 3.4 in the
  cache), and no size on any row is slower any of the four ways. Settled with it:
  - **A block's table is cut once**, its top layer beside the layers under it, which are as many
    roots. Without it a power of two's three tables gained 1.0 to 1.7 from 65,536 to 262,144
    points where a composite size's gained 2 to 3, and lost 4% on two threads at 65,536; with it
    they gain 1.4 to 1.9.
    Cutting the layers under the top one again gave nothing in the cache (the top layer bounds
    the time) and 5 to 10% less past it.
  - **The counts are the i7's.** The M1's are not measured (`plans/open.md`).
  - **A caller that must stay off the heap stays off the pool**, which is rayon's to allocate
    for: counted over every thread, 2,000 lent products from a thread outside the pool took 63
    blocks of 1,520 bytes (rayon's queue of work handed in, a block every 63 entries, two entries
    a product), and from one of the pool's own threads none.
- **2026-12-03: a public slope counts a limb of each of two operands** (the user's change). The
  constants of 2026-12-02 were the lines' own slopes, a word a limb of L = a + b, and a static
  caller of N limbs by N wrote `2 * SLOPE` rows of N words at every use. Every public slope is
  now twice its line's (16 for the 30-bit tier's tables on AArch64 and x86-64 and 18 on
  WebAssembly; 14, 10 and 8 on the 60-bit tier), so `SLOPE * N + EXTRA` words hold a buffer for
  operands of at most N limbs and a slope is the count of rows. The extras, the lines the build
  proves (`POINTS32` and the 60-bit tier's, still in L) and every length a plan reports are as
  they were. The two spectrum slopes that were a half rounded up (3.5 on the 60-bit tier, 4.5 on
  WebAssembly's 30-bit tier) were doubled as they stood, to 8 and 10, where 7 and 9 would hold.
- **2026-12-03: a product's limbs are at least a + b - 1, and its top limb is returned** (the
  user's change, for BigBits, whose own multiplications are written so). `Product::mul` and
  `sqr` took exactly a + b limbs and returned nothing, so BigBits' glue, handed an output a
  limb short of the product, ran the product into spare limbs and copied all but the top one
  back. Now `out_len` is a + b - 1 (0 where an operand is empty), `out` is at least that, and a
  call returns the top limb where `out` is just that long; where it is longer the top limb is
  written after the others, zeros after it, and 0 is returned. So a + b limbs still hold the
  whole product, as every caller sized by a slope's rows has them. Inside, the top limb left the
  carried limbs (`Out::Carried`'s second), on the CPU and in each way the device holds a
  product. `mul_files` and `sqr_files` return nothing and write the whole product, a + b words.
- **2026-12-03: the crate builds without `std`** (the user's requirement, for BigBits: `no_std`,
  not only no heap). It did not compile so: 97 errors of six causes. `std::` paths that are
  `core`'s (46 places) were renamed. The rest became the `std` feature's, on by default and
  turned on by `wgpu` and `files`: rayon (`placed_past`, `join`: without it every call runs
  where it is), the process's caches and the constructors on them, the short 60-bit tables'
  thread-local buffer, `NttError::Device` and `Io`, a spectrum in a `Vec`. A tuning's `Debug`
  wrote through `String`s and now writes to the formatter. The `_in` constructors went through
  the cached ones and now go through a private one (`Product::made`, `on`). What a caller
  without `std` keeps in the cache's place is the plan (the entry below). The build without
  `std` has no dependency, gives the build with `std`'s words (`tests/no_std.rs`, one digest in
  both, debug and release) and its time on one thread (`cpu.md` 5), and links into a `no_std`
  static library with a panic handler of its own. The build with `std` is level with the one
  before this and the entry below, in pairs on the i7: medians of 0.98 to 1.03 over the
  one-thread matrix; on the pool 0.98 to 1.03 over seven pairs, where five rows read 2 to 3%
  slower and, over fifteen pairs each, 0.98 to 1.00 with every row's quartiles either side of 1
  (`join` was put back word for word between the two readings, so they do not say which it
  was). Left: the doc examples are the build with
  `std`'s, so `cargo test --no-default-features` fails in them and the command is `--test
  no_std`; and no bare-metal target has been built (`plans/open.md`).
- **2026-12-03: a plan takes every length its transforms hold** (the user's choice, for a caller
  without `std`). `Product::mul` and `sqr` and a linear `Convolution` took only the lengths the
  plan was made for, so a caller without the process's cache built a plan's tables again at every
  new pair of lengths: 5 to 7% of a product on the 30-bit tier and 5 to 9% on the 60-bit tier at
  24 lengths from 2^14 to 135 2^13 limbs, but for 17% at 17,280 limbs there (135 2^8 points). The cached constructors on `alloc` alone were what
  was first asked for, and a copy of the crate had them (a spin lock where `std` has `RwLock`,
  about 110 lines). What the cache shares between plans was counted before building it: N-by-N
  products from 2^14 to 2^20 limbs have 7 sets of tables a doubling of N on the 30-bit tier and
  12 on the 60-bit tier (each serves a band of lengths 7 to 20% wide on the 30-bit tier, 4 to
  11% on the 60-bit); the next set up keeps 12% of its words (3 primes of 30 keep their size);
  and a plan of twice the length shares no stage table and only the fronts of the core tables,
  half its words at powers of two and 10 to 17% at the other sizes tried. So the cache is mostly
  the same tables found again, and a plan that is kept is those tables. Only the public asserts
  held the lengths (a product already ran from its operands' own, as a cyclic convolution and a
  spectrum plan's `forward` always took shorter ones), so the asserts became the plan's own rule
  (`Plan::holds`, `takes`: `cpu.md` 1) and nothing else moved. A call costs the plan's
  transforms whatever the operands: on a plan made for 17,000 limbs twice, 1.9 ms at 18,432
  limbs and 1.7 ms at 1,843, against 0.15 ms on a plan of their own (the i7, one thread, the
  30-bit tier; 3.8, 3.5 and 0.35 ms on the 60-bit). Not built: turning a plan's tables into
  another plan's (a plan that rewrites its tables is their one holder, so no longer `Copy`, and
  the fronts it could keep are a fraction of that build), and the cache on `alloc`.
- **2026-12-03: a generic x86-64 build asks the CPU by `core` alone** (the user's change, the
  first step toward a build without `std`). `std`'s `is_x86_feature_detected!` did the asking, and
  a generic x86-64 build without `std` would have had nothing to ask with: a copy of the crate
  built so ran a lane at a time unless AVX2 was compiled in, the 30-bit tier about 3 times slower
  (4.7 ms against 1.5 for a product of 2^14 limbs on the i7, 42 against 15 at 2^17; the 60-bit
  tier level). `field::cpu` reads CPUID and XCR0 itself, bit for bit what `std` reads (`cpu.md`
  2.7), and a test holds its answers to `std`'s. On one thread the build is level with the one
  before it: the paired ratios' medians are 0.98 to 1.02 over the one-thread matrix on the i7, no
  row's quartiles wholly above 1, and the three rows furthest out at 1.002 to 1.004 over 15 to 21
  pairs. Not run: x86-64 under Rosetta on the M1, and AVX-512 anywhere.
- **2026-11-30: x86-64 has its own presets and cost table**, measured on an Intel Core i7-8750H
  (AVX2; six cores, twelve threads; Linux) and kept at `.prof-opt/2026-11-30-x86-presets/` there.
  Asking ahead got an x86 form (`prefetcht0`), which pays (`cpu.md` 2.4), and the 60-bit tier kept
  AVX2's lanes (`cpu.md` 3.7). Its 30-bit floor is 83,000 to 111,000 points of work at every width
  (the M1's rises from 30,720 on two threads to 98,304 on eight), and the 60-bit tier takes no
  product on one thread (`cpu.md` 3.10). Two rules moved for it: `trip` is in a row where it was
  measured to pay (the i7's from four threads, `cpu.md` 3.9), and a spectrum's reordering counts
  for `placed` by the target's `REORDER_WORK`, as under the M1's count the i7's pool lost on it.
  The pool of primes, every target's, was kept.

## Tried and dropped

Each lost its measurement. Don't bring one back without a new reason.

**Primes and arithmetic**

- **31-bit primes, fully reduced.** One more octave of reach, but a 16-instruction butterfly for
  13, a second prime set, and thin supply.
- **Goldilocks (2^64 − 2^32 + 1)** for the upper tier: the cheapest reduction, but 16-bit
  coefficients (four times the memory for one prime's two operands) and a ceiling near 4 GB
  operands. **Primes over 2^60**: radix 5 needs corrections inside.
- **Montgomery's product for the 60-bit tier's roots.** Shoup's is three multiplies for four.
- **Radix 11** on the 60-bit tier: twenty products for eleven points (Winograd's count), 1.60 ns
  a point forward against radix 7's 0.81 for 2.8 layers, and products at 11·2^k 5 to 12% slower
  than padding on one thread and every width. Code at `.prof-opt/2026-11-26-radix11/`.

**The 60-bit schedule**

- **The load fused with the top pass**, the 30-bit tier's gain: 3 to 7% slower on one thread,
  where the tier is not waiting on memory.
- **A butterfly of eight legs**: slower, with 27 live values in 29 registers.
- **Trips of eight or ten layers** (4 to 6% slower than four; ten overflowed a pool thread's
  stack), and **a convolution fused below the cache** (within 2% either way).
- **Asking for a tile ahead**: a third slower on one thread.
- **`trip` from blocks of 2^18 points** on the i7: the tuner's choice over convolutions from 2^20
  points, but a transform whose top block is 2^18 points is 10 to 22% slower with it; from 2^20
  that size is level and the large ones gain as much (`cpu.md` 3.9).

**Small sizes**

- Each prime's core twiddles to 2^10 points as a constant (`CoreFront`), and a table of every
  length's cheapest five primes (`CHEAPEST_FIVE`): 130 KB for gains under 4,096 limbs, which this
  crate is not for.

**The 30-bit core and the reordering**

- **Prefetching the core's passes**: 7% slower at 2^20 points.
- **Sharing a mixed size's reordering cycles across the pool**: 2 to 12%, not worth its table.
- **The reordering's `turn` and `back` as const generics**: the one measured exception to flags
  as types; `interleave` keeps them as values.

**Placement and lanes**

- **Ten placement gates** tuned in a tight loop: right only there (above, and `cpu.md` 5).
- **A run-time lane cap** (`set_ntt_lanes_cap`) and **`Tuning::lanes64`**: the lanes are the
  build's.
- **The 60-bit tier a word at a time on x86-64**, in place of AVX2's four lanes: level on products
  from one thread to six and 2 to 3% behind on twelve, though 4 to 5% ahead on a power-of-two
  convolution; the CRT is 18% faster in lanes (`cpu.md` 3.7).

**The GPU**

- **Turning naga's loop counter off** (`create_shader_module_trusted`) instead of writing the
  kernels out: slower than the written-out kernels (`gpu.md` 2).
- **A workgroup of its own for the 60-bit strided passes.**
- **Reading the CRT's limbs back while it runs**: level, since on shared memory each fills the
  bus alone (`gpu.md` 7).
- **Pairing the 60-bit tier's forward passes**, as the 30-bit tier pairs a product's operands:
  nothing to share.
- **The host's tables built on the device** (asked on 2026-12-02, for lent and cached tables
  alike). Timed with what exists, the device's own 60-bit table made and read back
  (`gpu::table64`) against one thread's build on the i7's UHD 630: 0.49 ms against 0.036 at 2^14
  points, 1.0 against 0.15 at 2^16, 4.0 against 0.56 at 2^18, 15 against 3.9 at 2^20, 95 against
  10 at 2^22, so 4 to 13 times slower, on shared memory where reading back costs least. No
  device could win much: the table ends in a copy into the host's memory, which is itself a
  third to a half of one thread's build (1.1 ms of 3.9 at 2^20, 4.8 of 10 at 2^22), and the
  pool's build is already bound by memory. Nothing was built. The device's own tables are
  another matter: the 60-bit tier's are made there already (`gpu.md` 4), and the 30-bit tier's
  are the host's cache's, sent once a size (`gpu.md` 3, `plans/open.md`).

**The API**

- **The single-prime level** (above).
