# bigbits-ntt

Number-theoretic transforms modulo a pool of primes under 2^30, in SIMD lanes, and three primes
under 2^60, with the CRT that turns their residues back into integers. It is the transform core
of BigBits, a big-integer library, split out as a crate of its own.

**Status: early and unstable.** Every signature here should be expected to change, and BigBits
does not build against this branch yet. It is not on crates.io.

## Two levels

Each level is a **plan**: made for a shape, it says at once what it cannot do (an `NttError`)
and how long every buffer is, and the caller lends every buffer. Each takes a `Tuning`
(`Tuning::default()` is one thread, the pool never touched).

| Level | Type | What it does | Chooses for you |
|---|---|---|---|
| 1 | `Product` | big integers' limbs in, their product's limbs out, carried | the primes, their sizes, the tier, the device |
| 2 | `Convolution` | two sequences of `u64`, each coefficient of their linear or cyclic convolution exact as three limbs | the primes and sizes on the tier you name |
| 2 | `SpectrumPlan` | operands kept as spectra on every prime, sums of shifted, signed products made there, one way back each | the same |

### A product

```rust
use bigbits_ntt::{Product, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, 11]);
    let product = Product::new(a.len(), b.len(), &Tuning::default())?;
    let mut out = vec![0u64; product.out_len()]; // a.len() + b.len()
    let mut scratch = vec![0u64; product.scratch_len()];
    product.mul(&a, &b, &mut out, &mut scratch);
    assert_eq!(out, [0xffff_ffff_ffff_fffd, 9, 4, 0x34, 0x1d, 0x58, 0]);
    Ok(())
}
```

The pool of 30-bit primes runs it where it reaches and the 60-bit primes past it (or from
`Tuning::wide`). Built with the `wgpu` feature, a product of at least the tuning's
`device_from` coefficients runs on a GPU, and on the CPU where there is none or it declines:
the same limbs either way. `Product::new(n, n, ..)` and `sqr` square. Built with `files`,
`Product::mul_files(a, b, out, scratch, &tuning)` runs it from files past memory.

### A convolution

```rust
use bigbits_ntt::{Convolution, Shape, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    let (x, y) = ([1u64, 2, 3, 4], [5u64, 6]);
    let conv = Convolution::cpu32(Shape::Linear { a: x.len(), b: y.len() }, &Tuning::default())?;
    let (mut lo, mut mid, mut hi) = (vec![0; conv.len()], vec![0; conv.len()], vec![0; conv.len()]);
    conv.mul(&x, &y, &mut lo, &mut mid, &mut hi, &mut vec![0; conv.scratch_len()])?;
    assert_eq!(lo, [5, 16, 27, 38, 24]); // coefficient k = lo[k] + mid[k] 2^64 + hi[k] 2^128
    Ok(())
}
```

- **The constructor names the primes and the device:** `cpu32`, `gpu32` (the pool of 30-bit
  primes: five or six of them, to about 9 2^21 coefficients of a balanced convolution) and
  `cpu64`, `gpu64` (the three 60-bit primes, to 135 2^41).
- **Nothing falls back.** Past a tier is `TooLarge`, a GPU that is not there `NoDevice`, a device
  that fails `Device`. The `gpu` constructors exist in every build.
- **`Shape::Cyclic { n }`** runs every prime at n points: mod z^n - 1. `cyclic_len32(min)` and
  `cyclic_len64(min)` give the least n a tier takes. On the pool five or six primes must share
  n, so 27 2^k, which two have, is no cyclic length there.
- **`cpu32_in(shape, &mut tables, ..)`** builds its twiddle tables in memory the caller lends
  (`table_len32(shape)` words) instead of the process's.
- Built with `files`, `conv.mul_files(x, y, out, scratch)` takes files; the output is `lo`, then
  `mid`, then `hi`.

### Spectra: a batch of products

`SpectrumPlan` is what a batch of products that share operands runs on: each operand
transformed once on every prime, sums of their products made in the spectrum, and one inverse
each.

```rust
use bigbits_ntt::{Bound, Sign, SpectrumPlan, Tuning};

fn main() -> Result<(), bigbits_ntt::NttError> {
    // x y - 2^64 y^2, for x = 3 + 2^64 and y = 5: coefficients 15 and 5 - 25 = -20.
    let (x, y) = ([3u64, 1], [5u64]);
    let plan = SpectrumPlan::cpu64(3, Bound::Signed(140), &Tuning::default())?;
    let mut store = vec![0u64; 3 * plan.spectrum_len()];
    let (xs, rest) = store.split_at_mut(plan.spectrum_len());
    let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
    let mut sum = plan.zeroed(acc);
    sum.mul_add(&sx, &sy);
    sum.mul_add_shifted(&sy, &sy, 64, Sign::Minus); // the shift in bits: 64 is a limb
    let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    assert_eq!((lo, mid, hi), ([15, (-20i64) as u64], [0, u64::MAX], [0, u64::MAX]));
    Ok(())
}
```

- **The plan.** A plan is made for the coefficients its results span (each prime runs at a size
  of at least that many) and what they are under (`Bound::Terms`, `Bits` or `Signed`), which
  sets how many primes it takes. A signed bound gives 192-bit two's complement.
- **What is exact.** Both tiers hold a coefficient to 2^177 either side of zero. A result is exact
  where nothing wraps onto it, which `invert` and `invert_band` assert: `invert_band` reads
  from a coefficient on, as a middle product does.
- **What a spectrum is.** It is lazy and in the stages' order, on each prime at the plan's size
  for it, so only spectra of one plan combine. It lives in storage the caller lends.
  `mul_assign` and `square` take pointwise products of spectra.
- **On a GPU.** `SpectrumPlan::gpu32` and `gpu64` keep their spectra on the device, each in a
  `DeviceStorage` the caller makes of the plan and holds; every call runs there, and what crosses
  is the limbs each way and a shifted term's small tables. `invert` returns the device's first fault in any call that made the spectrum (a CPU
  plan's is always `Ok`). On an M1 a batch like the one above, at 2^20 points, took 24 ms on the
  device against 79 on one thread and 32 on eight.

```rust
use bigbits_ntt::{Bound, NttError, SpectrumPlan, Tuning};

fn main() -> Result<(), NttError> {
    let plan = match SpectrumPlan::gpu64(3, Bound::Bits(70), &Tuning::default()) {
        Ok(plan) => plan,
        Err(NttError::NoDevice) => return Ok(()), // built without `wgpu`, or no GPU here
        Err(other) => return Err(other),
    };
    let (mut xs, mut ys, mut acc) = (plan.device_storage()?, plan.device_storage()?, plan.device_storage()?);
    let (x, y) = (plan.forward(&[3, 1], &mut xs), plan.forward(&[5], &mut ys));
    let mut sum = plan.zeroed(&mut acc);
    sum.mul_add(&x, &y);
    let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    assert_eq!(lo, [15, 5]);
    Ok(())
}
```

## Errors and panics

`NttError` is what a caller cannot know before asking:
- **`TooLarge`:** past a tier's sizes, or a bound its primes cannot hold.
- **`NotASize`:** a cyclic length too few of the tier's primes share.
- **`NoDevice`:** no GPU.
- **`Device`:** the GPU failed.
- **`Io`:** a file.

A buffer of the wrong length, spectra of two plans, or storage of the wrong kind (host words for a
GPU plan) is the caller's mistake and panics, in release builds too. The calls that can meet a
device's fault return it: `Convolution::mul` and `sqr`, and `SpectrumPlan::invert` and
`invert_band`.

## The primes

The primes are the crate's own: a caller never names one, and none is exported.


- **A pool of eight primes** between 2^29 and 2^30, so four times a prime fits a 32-bit lane:

  | | p | p − 1 |
  |---|---|---|
  | `P1` | 754974721 | 2^24 · 3^2 · 5 |
  | `P2` | 880803841 | 7 · 2^23 · 3 · 5 |
  | `P3` | 943718401 | 2^22 · 3^2 · 5^2 |
  | `P4` | 802160641 | 17 · 2^20 · 3^2 · 5 |
  | `P5` | 975175681 | 31 · 2^21 · 3 · 5 |
  | `P6` | 1005060097 | 71 · 2^19 · 3^3 |
  | `P7` | 924844033 | 49 · 2^21 · 3^2 |
  | `P8` | 962592769 | 17 · 2^21 · 3^3 |

  - A product runs on five or six of them, each at the cheapest of its sizes of 1, 3, 5, 9, 15
    or 27 times a power of two (by measured cost, which is often not the least size).
  - They are the fewest that give every product up to 2^23 coefficients that many transforms,
    each within a quarter of the cheapest size: `examples/pool_search.rs` finds them and proves
    no seven do.
  - The kernels are NEON on AArch64, WebAssembly's SIMD with `simd128`, and AVX-512 or AVX2 on
    x86-64, all to the same words: the build's form, chosen at compile time. Build with
    `RUSTFLAGS="-C target-cpu=native"` (or `-C target-feature=+avx2`) to fix AVX2 or AVX-512
    in; a generic x86-64 build asks the CPU instead and takes the widest it has. One lane at a
    time elsewhere. The AVX-512 form has not been run yet.
- **Three 60-bit primes**, `Q1`, `Q2`, `Q3`: 4725·{63, 73, 89}·2^41 + 1, all at one size, with
  whole 64-bit limbs as coefficients.
  - Their sizes are 1, 3, 5, 7, 9, 15, 21, 25, 27, 45 or 135 times a power of two, to 135 2^41
    points. The design is in `docs/ntt-60bit.md`.
  - It is slower than the pool up to a few million limbs an operand and faster at the top of the
    pool's reach. On an M1 they cross near 2^23 limbs on one thread and near 2^22 on eight, and
    `Tuning::wide` is where a product changes tier.

## Tuning

Every number in the crate that changes speed and nothing else is a field of `Tuning`, which
each call takes. Nothing has to be set: `Tuning::preset(threads)` is what this target has
measured for a pool of that many threads, the row for the greatest thread count measured at
or under the one asked for. So far that is an Apple M1's, for aarch64; x86-64 and every other
target take the M1's rows until they have been measured themselves (`docs/tuning-x86.md`). A
preset is right on any machine and tuned on the one it was measured on.

```rust
use bigbits_ntt::{Cut, Tuning};

// This pool's preset, then two fields of our own.
let tuning = Tuning::preset(rayon::current_num_threads())
    .with_pool_from(1 << 18)
    .with_cut_core(Cut { least: 1 << 13, count: 2 });
// By name, for a tuner or a tuning kept as text.
let tuning = tuning.with_named("leaf64", 1 << 10).unwrap();
println!("{tuning:?}"); // the calls that make it, from the one-thread preset
```

A field is changed through its setter (`with_<field>`), which brings what it is given into
the field's range, so every tuning there can be gives the same results: the kernels under a
tuning do not check, and a field is not public for that reason.

| Fields | What they are |
|---|---|
| `pool_from` | The work from which a call runs on rayon's pool, in the points its transforms go over (a transform of n points is n, a convolution 3 n, a square 2 n, a product its primes' convolutions together, a spectrum's pointwise term a fraction of its primes' points). `usize::MAX`, which the one-thread preset has: never. |
| `pool_from64` | The same for the 60-bit tier's calls (a 64-bit convolution or spectrum, a product on that tier), in its points. A 60-bit point is three times the work, so this is the lower of the two. |
| `split_from` | In a call that is on the pool, the points from which a block of one transform is split into pieces that run side by side: a radix stage's sub-transforms, the core's quarters. (Whole transforms need no number: on the pool a product's primes run side by side, and so do a convolution's two forward transforms.) |
| `wide` | Coefficients from which a `Product` takes the 60-bit tier where the pool of 30-bit primes would also reach. Its tables are twice the pool's. |
| `trip`, `trip_layers` | The least block of the 60-bit core whose pass and the passes under it are one trip over it, and how many layers that trip takes (4: its pass and its quarters'; or 6). It pays on a wide pool, where a pass waits on memory, and costs on a narrow one. |
| `turn64` | Points a prime from which a 60-bit product's primes run in turn on the pool, sharing one buffer for the second operand: its scratch is then 4 words a point where it is 6. Off the pool they always run in turn. |
| `cut_light`, `cut_stage`, `cut_core`, `cut_crt`, `cut_last` | How a pass over a piece that splits is cut into stretches for the pool (`Cut`: the points of a stretch, the fewest stretches a pass): a load or a pointwise product, a radix stage, the core's widest layers, a product's CRT, and the last pass of a reduced transform (which only the crate's own tools run). |
| `leaf_log`, `load_top_from`, `prefetch_from`, `prefetch_ahead`, `crt_block` | The 30-bit tier's sizes: its leaf, where the load joins the first layer, when and how far the radix-5 stage asks ahead, the CRT's block. |
| `twist_run` | The points a spectrum's shifted term goes over on one table of its twist (`SpectrumPlan`). |
| `leaf64`, `tile64`, `top8_min` | The 60-bit tier's: its leaf, a tile's points where several passes share a trip, and where an odd count of layers takes its top three in one. |
| `leaf_roots64` | Points of a 60-bit product's core from which its leaves make their own roots, so that its tables hold only the layers above them: about a 64th of their 16 bytes a point a prime, for 12 to 18% of the time on the M1. For a caller short of memory; never in every preset. |
| `tile_ahead`, `tile_ask_from`, `line` | A transform's reordering into frequency order (which only the crate's own tools run): how far ahead it asks, from what buffer, and a cache line's bytes. |
| `device_from`, `device_layers`, `device_group`, `device_columns`, `device_int64` | Built with the `wgpu` feature: the coefficients from which a `Product` runs on a GPU (`usize::MAX`, which every preset has: never), the core's layers a thread holds in registers there, the threads a workgroup (a workgroup's tile in workgroup memory is their points), the least columns of a strided tile, and whether products are 64-bit where the device has 64-bit integers. See "On a GPU" below. |
| `device_wide`, `device_layers64`, `device_group64`, `device_columns64`, `device_native64`, `device_trip64` | The 60-bit tier on a GPU: the coefficients from which a product on the device takes that tier where the 30-bit one also reaches (never, in every preset), and its own shape: the core's layers a thread holds, the threads a workgroup, the least columns of a strided tile, whether a word is the device's 64-bit integer or two 32-bit ones, and the most points a thread holds in a trip over the outer stages. |
| `device_chunk64`, `device_batch64`, `device_memory64` | How the 60-bit tier holds a product on a GPU: the most points of an array in one buffer (past it, rows), the columns of every row a pass over rows takes, and the most bytes a product may hold there (past it, one prime's tables at a time, then rows out of core in the scratch). |

**The crate is on one thread unless you say otherwise, call by call.** `Tuning::preset(1)`
never touches rayon's pool. A wider preset uses it for a call with at least `pool_from` of
work and for nothing smaller, and that threshold is high on purpose: about a hundred
microseconds of work. Which preset to pass is yours to decide, because it turns on what the
crate cannot see:

- **Whether your own threads are already busy.** If you run several products side by side
  yourself, the pool is full and a split inside one of them gains nothing (measured: within
  3% either way). Pass `preset(1)` there, or leave the wider preset: it costs little.
- **Whether the pool is awake.** A split near break-even is a gain when the pool's other
  threads are awake and a loss when they have gone to sleep, which they do within a few
  dozen microseconds of your doing something else. With 200 microseconds between calls, a
  4,096-point convolution split across two threads took 1.39 times its time on one. So the
  crate does not split there at all: `pool_from` sits where a call gains either way, and
  smaller work is spread by running your own calls side by side.
- **Whether there is anything wider than this call.** For one large product there is not,
  and the splits inside it are something only the crate can do: with a prime's convolution
  a task, which is all a caller can arrange, a large product gains 2.0 to 2.9 times on four
  threads where the crate gains 2.6 to 3.5.

A call over `pool_from` made from a thread that is not one of rayon's is taken to the pool
whole, once; made from one of the pool's threads (inside a `rayon::scope`, a parallel
iterator, a `join`) it runs where it is, and its splits are taken by whatever threads are
idle. The crate finds out which; you pass the same tuning either way.

Two things about the pool are yours and are worth more than any field of a tuning:

- **How wide it is, where the cores are not alike.** A piece of a call that a slow core
  takes holds up everything that waits on it. On an M1 (four fast cores and four slow) the
  same tuning on a pool of eight threads is slower than on a pool of four from the floor
  to about half a million points: a convolution of 65,536 points takes 0.52 of its time on
  one thread on eight and 0.33 on four, one of 262,144 points 0.32 and 0.29, and from a
  million points eight are level or a few percent ahead. If your work is mostly under
  that, make the pool the fast cores' (`rayon::ThreadPoolBuilder::num_threads`) and pass
  that width's preset.
- **Whether your calling thread is one of the pool's.** From outside, each call over the
  floor is handed to the pool and waited for: 5 to 37 microseconds a call on that machine,
  which is a tenth to a third of a call near the floor. A thread that is a member
  (`ThreadPoolBuilder::use_current_thread`, or any call made from inside a task) runs the
  call where it is.

To measure a machine, the tuner times each field's values in pairs taken in turn and prints
the tuning as the calls that make it. `pool_from` it reads twice a size, with the calls back
to back and with your own work between them, and puts where both gain:

```bash
cargo run --release --example tune                   # the pool's three fields and the tier boundary
cargo run --release --example tune -- --all          # every field
cargo run --release --example tune -- --all --threads 1,2,4,8 --rows   # a preset's rows
cargo run --release --example tune -- --compare "pool_from=65536" "" --pause 200   # two tunings
```

What the M1's rows are: `pool_from` at a convolution of 10,240 points on two threads, 16,384
on four and 32,768 on eight (45, 73 and 156 microseconds on one thread), `pool_from64` at
the 60-bit tier's convolution of 4,608, 9,216 and 24,576 points, and `split_from` at
4,096 points on all three. Against the pool unused no convolution, square, product, spectrum term or
transform reads slower in any way of calling (two sizes of the crate's own reordering do:
262,144 words on eight threads, and 73,728 64-bit words on four with the calls apart),
and from the floor a convolution takes 0.75 to 0.78 of its time on one thread back
to back and 0.88 to 0.95 with 200 microseconds between calls. From 262,144 points a
convolution gains 1.8 to 1.9 times on two threads, 3.2 to 3.5 on four and 3.2 to 3.8 on
eight (four of whose cores are slow), and a product of 32,768 limbs an operand 1.9, 3.3 and
3.3 times.

Two things a target fixes are no part of a tuning, because one is a table and the other
changes arithmetic: what a convolution costs at each size (by which sizes are chosen), and
how a word is brought under 2p on the 60-bit tier.

## On a GPU

Built with the `wgpu` feature, a product of either tier can run on a GPU, whole: every
prime's convolution and the CRT on the device, through Vulkan, Metal or DX12. **You opt in,
call by call, with `Tuning::with_device_from`**: no preset sends a product there. From that
many coefficients a `Product` takes the device, whichever tier it would take on the CPU.
On the device it runs the pool of 30-bit primes where that has sizes, and the three 60-bit
primes past the pool's reach (or from `with_device_wide`, which no preset sets). On the 60-bit
primes a product too large for the device's memory is split into smaller pieces until it fits,
down to about the square root of its length, with the rows kept in the scratch you pass. Where
there is no device or it fails (an error, a lost device), the product runs on the CPU. The limbs
are the same either way, and so is the scratch it asks for: the device carries its coefficients
into the product's own limbs.

That is a `Product`'s way, which hides the device. A `Convolution` made by `gpu32` or `gpu64`
runs there or not at all: no device is `NoDevice` when the plan is made, and a device that fails
is the call's `Device` error. A convolution of the 60-bit primes too large for the device's memory
is held out of core, as a product is. A `SpectrumPlan` made by `gpu32` or `gpu64` keeps its
spectra on the device (see "Spectra" above).

```rust
use bigbits_ntt::Tuning;

// A caller on one thread: the device from operands of about 24,576 limbs, where an M1's GPU
// measured faster than one of its cores.
let tuning = Tuning::preset(1).with_device_from(49_151);
```

On an M1, through Metal:

- **Against one thread** the GPU is faster from about 24,576 limbs an operand, which is the
  value above. From 262,144 limbs it takes about a quarter of the time: 19.5 ms for a product
  of 2^20 limbs an operand, against 86.
- **Against all eight cores** it is faster from about 393,216 limbs an operand
  (`with_device_from(786_431)`), taking 13 to 35% less time from there to 4M limbs; under
  that the cores are the faster.
- **The 60-bit tier on the device** takes a fifth of one thread's time on that tier, and 0.63
  to 0.76 of all eight cores' from 262,144 limbs an operand (26 ms at 2^20 limbs against 137
  and 38). Inside the pool's reach the device's 30-bit tier is the faster to 2M limbs (by 8%
  there) and the 60-bit tier at 4M (by 10%); the device takes the 60-bit tier only past the
  pool's reach, a field (`device_wide`) not yet settled again for that.
- A product past what the device holds is held as rows across buffers, then out of core in the
  scratch a `Product` asks for anyway (`device_chunk64`, `device_memory64`). Its words are the
  CPU's in every way. Out of core it holds no table on the host and sends no row's table, so a
  caller can hand it slices mapped from files: on an 8 GB M1 a product of 2^26 limbs an operand
  (10 GiB of operands, limbs and scratch) ran that way in 44 to 51 s (`examples/out_of_ram.rs`).
- The device keeps what it builds for the process, as the twiddle caches do: each prime's
  tables (8 bytes a point, 16 on the 60-bit tier) and buffers as large as the largest product
  it has run.

`cargo run --release --features wgpu --example tune -- --only device --threads 1,8` measures
a machine's crossover and the device's other fields, each tier's. `docs/ntt-gpu.md` sections
3.9 to 3.11, 4.7 and 4.12 have the figures, and section 4 the 60-bit tier as built.

## Using it

It is not on crates.io, so name a commit of this repository:

```toml
[dependencies]
bigbits-ntt = { git = "https://github.com/AidanRS5772/bigbits-ntt", rev = "<a commit>" }
```

## Building

```bash
cargo build
cargo test
cargo test --features files                   # products and convolutions from files
cargo test --features wgpu                    # with the GPU path; its tests say if there is no device
cargo run --example api_tour                  # every name, each used once and checked
cargo bench --bench ntt                       # against the 63-bit crate it replaces
cargo run --release --example pool_search     # how the pool was chosen
```

For WebAssembly, build with `RUSTFLAGS="-C target-feature=+simd128"` to get the SIMD kernels,
and give cargo a WASI runtime to run the tests under (`scripts/wasi-run.mjs` uses Node's). The
`files` feature is not for WebAssembly.

It depends on `rayon` alone (with the `wgpu` feature on `wgpu` and `pollster`, with `files` on
`memmap2` and `libc`), and is developed on Rust 1.95. The primes' constants (a generator, its
roots of unity) are worked out at compile time. The benchmark's other side is this repository
at an earlier commit, fetched as a dev-dependency.
