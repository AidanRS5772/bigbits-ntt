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
- **The caller lends all memory**: scratch, spectrum storage, the 32-bit tables of `cpu32_in`,
  scratch files.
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

**The API**

- **The single-prime level** (above).
