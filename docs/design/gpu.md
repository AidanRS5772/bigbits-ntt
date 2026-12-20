# bigbits-ntt on a GPU

Built with the `wgpu` feature, either tier runs on a GPU through wgpu (Vulkan, Metal, DX12):
products, convolutions and spectra, every prime's transforms and the CRT on the device. This is
how that path works as built (`src/gpu.rs` and its WGSL: `gpu.wgsl` for the 30-bit tier,
`gpu64.wgsl` with `gpu64_native.wgsl` or `gpu64_pairs.wgsl` for the 60-bit one). `cpu.md`
is what each tier computes; this document assumes it. Shared-memory figures are from an Apple M1's
GPU through Metal (and Intel UHD 630 under Vulkan); discrete-GPU figures (2026-12-19) are from an
NVIDIA L4 (24 GB GDDR6, PCIe Gen 3 x16) under Vulkan. A CUDA backend is a plan and nothing more
(`docs/plans/cuda.md`, evaluated quantitatively in `.prof-opt/2026-12-19-avx512-nvidia/final.md`),
and so is moving these kernels to CubeCL, which would reach CUDA from the same source
(`docs/plans/cubecl.md`). What the path does not do yet is in `docs/plans/open.md`.

## 1. The ways in

- **`Product`**: from the tuning's `device_from` coefficients a product runs on the device,
  whichever tier the CPU would take (the 30-bit tier where it has sizes and the product is under
  `device_wide`, the 60-bit tier otherwise). No preset sets `device_from`: a caller opts in. A
  missing device, or one that declines (no adapter, a shader that does not compile, a validation
  error, a lost device, a failed map), is not an error: the product runs on the CPU in the same
  scratch and gives the same limbs. The device carries the product into its own limbs, so
  `Product::scratch_len` is the same with or without a device.
- **`Convolution::gpu32` and `gpu64`**: strict. No device is `NoDevice` when the plan is made and
  a device that fails is the call's `Device` error. Nothing falls back.
- **`SpectrumPlan::gpu32` and `gpu64`**: spectra kept on the device, each in a `DeviceStorage` the
  caller makes of the plan (`device_storage`) and holds (section 6).

**One device for the process**: the high-performance adapter, made with the adapter's own limits
(the defaults stop a binding at 128 MiB), with 64-bit integers in shaders where it has them
(`SHADER_INT64`), and on a GPU that shares the host's memory with buffers the kernels write and
the host maps (`MAPPABLE_PRIMARY_BUFFERS`). The pipelines, each prime's tables and the buffers are
kept for the process behind one lock, so one product runs at a time; the buffers are as large as
the largest product run so far. Bind groups are cached in a leaf mutex (`Gpu::bind_groups`, capped
at 512 entries, evicted immediately on buffer replacement, error rollback, `release_buffers`, and
`DeviceSpectrum::drop`). Nothing of it goes through rayon's pool; on a discrete card
(`!gpu.shared`), large readback copies (`>= 4 MiB`) fan across up to 4 OS threads via
`std::thread::scope` when the caller's `Tuning` already allows multi-threading (`pool_from` /
`pool_from64` is `Some` and `rayon::current_num_threads() > 1`), while `Tuning::preset(1)` stays
single-threaded.

## 2. The device's words

WGSL has wrapping `u32` arithmetic and no widening multiply. A 32 by 32 product is four 16-bit
products (`mul32`), or one 64-bit product where the device has `SHADER_INT64` and the tuning asks
(`device_int64`, and `device_native64` for the 60-bit tier's word). The two forms give the same
words.

**The kernels are the CPU's steps, word for word.** The 30-bit tier's are the `Lazy` policy's
(Shoup's product by a twiddle, the folds, the butterflies, Montgomery's pointwise product, the
load, the CRT's digits and its limbs from 32-bit words). So the device leaves the CPU's lazy
words where the CPU's policy is Shoup's (x86-64), and the same residues everywhere: on AArch64
the CPU runs the rounded multiply, and the tests there compare residues and ranges. The 60-bit
tier has no policy that differs by target but the quotient step, which each module names, so its
device words are the CPU's exactly on every host.

**No loop in a kernel indexes registers by its counter.** naga gives every loop a 64-bit counter
(wgpu's check against loops that never end), and with it Metal keeps the loop and holds what it
indexes in memory. The looped core passes took twice the time of straight-line ones and the
looped CRT 4.7 times. So `gpu.rs` writes every kernel out for its pipeline, and appends it to the
WGSL. Turning the counter off instead (`create_shader_module_trusted`) was slower than the
written-out kernels.

## 3. The 30-bit tier

A product runs each prime's convolution and then the CRT, one dispatch a pass, in one submission:

- **The first forward pass loads the limbs** (slot s takes limb (n − s) mod n). Where a size has
  outer stages that pass is the trip, for a power of two the first strided tile pass; only a core
  of a tile or less has a load pass of its own.
- **A size's outer stages run in one trip**: thread j holds the odd points j + m·n/odd and runs
  every outer stage on them.
- **The core runs in tiles of workgroup memory** where a block holds one. A workgroup's tile is
  its threads' points, `device_group` (256) times 2^`device_layers` (8), exchanged every
  `device_layers` layers with one barrier a phase, and a word of padding every 32 so a narrow
  phase meets distinct banks. Every pass but the last strides over at least `device_columns` (32)
  adjacent columns, so a row's reads are whole cache lines; the last is contiguous. 2^22 points
  are three passes (6, 6 and 10 layers). Under a tile, passes in registers.
- **A product's two operands share their forward passes**, each in its own tile, reading a
  twiddle once for both (not 27's trips, which would pass the registers).
- **The last forward pass, the pointwise product and the first backward pass are one kernel**
  where the core's last pass is a contiguous tile: the forward run's last phase and the backward
  run's first hold the same points in the same registers.
- **The CRT** binds one output buffer for lo, mid and hi, so six residues and the output are
  seven storage buffers, under the default eight. On shared memory its output is mapped where it
  was written.

Tables: the first words from the process's cache, the second words Shoup's (the cache's on
x86-64, built for the device on AArch64). 8 bytes a point a prime, kept for the process.

## 4. The 60-bit tier

**The network as a list.** `steps64` (`transform.rs`) lists the passes the CPU's 60-bit network
makes, a level at a time, with each one's flags; the device runs those steps grouped into
kernels. A test holds the list to the CPU's transform with no device, so a change to the CPU's
network that is not made to the list fails at once.

- **Trips** over the outer stages: consecutive stages whose radices multiply to at most
  `device_trip64` (27), a thread holding that many points.
- **Tile passes** as in the 30-bit tier, cut only between whole steps, with the fused product's
  pass keeping the fewest layers (it alone is bound by its arithmetic). `device_layers64` (2),
  `device_group64` (128), `device_columns64` (8).
- **Register passes**, the load in the first pass, the fused product, the CRT.

**Tables are made on the device**: the host sends a table's stages' twists and one root a block
and depth, and the device makes each root as the CPU does, its second word from
floor(2^123 / p). The host keeps none of the 60-bit tier's tables for the device. 16 bytes a
point a prime.

**Four ways to hold a product**, the first that fits `device_memory64` and the device's buffers:

1. Whole, every prime's tables kept.
2. Whole, one prime's tables at a time.
3. As rows on the device: an array of more than `device_chunk64` points, or more than a buffer
   holds, is split into the blocks its first levels leave. The column levels run on batches of
   `device_batch64` columns gathered from every row; the row levels run on each row as a
   transform of its own, on a table of its own, so no index passes 2^32.
4. Out of core: the rows in the caller's scratch (4n words, or 6n to hold every prime's operands
   at once), two batches in flight. The first forward column batch loads the limbs, and every
   prime's backward column levels and the CRT are one loop over batches.

A way too large for the device (its memory, or a limit on a buffer or a grid) frees what the
device keeps and takes the next. Out of core is tried again on pieces of half the size for as
long as that makes the largest piece smaller, which stops at about the square root of n points.
Every product's scratch holds out of core's need, so only a fault declines a product. Out of
memory is told apart from the validation errors it causes, so a real shortage takes the next way
and does not decline.

Because out of core keeps no table on the host and sends no row's table, its slices can be
mapped from files: a product of 2^26 limbs an operand (10 GiB of operands, product and scratch)
ran from files on an 8 GB M1 in 44 to 51 s (`examples/out_of_ram.rs`).

## 5. The carry

`Product` hands the device its own limbs and the plan's scratch, and the device leaves the product
carried in every way it holds one: where it is held whole (either tier), the CRT carries each
workgroup in shared memory (a Kogge-Stone carry lookahead) and lands one carried limb a
coefficient plus each workgroup's two-limb tail, which the host resolves in a short pass over the
workgroup boundaries; from mid and hi landed at the scratch's start where it is held as rows; and
out of core from each batch's limbs, written over the residues it was gathered from. The limb owed
past the last coefficient's, the product's top, is handed back beside the limbs in each of the
three, as the CPU's is: where it goes is `Product`'s (returned, or written where its caller lent
the room).

## 6. Spectra on the device

A `DeviceStorage` is one spectrum's room, a buffer a prime, made by a plan and taken only by that
plan. Every call runs there: a forward transform (its limbs loaded in the first pass), a term (the
pointwise product, then the scale or the shift's twist, added or taken from the sum) or a fused
batch of terms (`mul_add_terms`, deduplicating shared operands within the device's storage-buffer
limit), a pointwise product, and the way back (each prime's backward transform and the CRT on the
band, signed where the bound is). Only limbs and a shifted term's twist cross: the twist's run
table and run constants are made on the host, a few kilobytes a term.

**Only the way back is waited for.** Every other call is a submission the host does not wait on,
so a call cannot return the device's fault: a spectrum carries the first one, and `invert`
returns it. Nothing else may wait on the queue: a forward's limbs go up through two buffers taken
in turn, each waiting only for the submission that last read it, and a term's twist through the
queue's own write. Waiting on every upload made a batch of 2^16 points 4.45 ms, where it takes
1.81.

## 7. Measured on the M1

**A product**, by limbs of one operand (least of samples):

| Limbs an operand | 30-bit tier, device | 60-bit tier, device | CPU 30-bit, one thread | CPU 30-bit, eight threads |
|---:|---:|---:|---:|---:|
| 262,144 | 4.55 ms | 6.08 ms | 18.4 ms | 5.85 ms |
| 1,048,576 | 19.5 ms | 25.8 ms | 85.5 ms | 31.7 ms |
| 2,097,152 | 48.4 ms | 52.2 ms | 203 ms | 84.3 ms |
| 4,194,304 | 123 ms | 111 ms | | |

- Against one thread the device is faster from operands of about 24,576 limbs
  (`device_from` = 49,151), and from 262,144 limbs takes about a quarter of the time.
- Against all eight cores it is faster from about 393,216 limbs (`device_from` = 786,431), 13 to
  35% less time from there to 4M limbs.
- The 60-bit tier on the device takes about a fifth of one thread's time on the CPU's 60-bit tier
  and 0.63 to 0.76 of eight threads'. Inside the pool's reach the device's 30-bit tier is the
  faster to 2M limbs and the 60-bit tier at 4M; `device_wide` is never in every preset, which
  was settled before the 60-bit tier's last pass and wants settling again.

**A batch of spectra** as BigBits runs one (three operands forward, six shifted signed terms, one
way back), in ms, against the CPU's spectra:

| Points | Device, 30-bit | One thread | Eight | Device, 60-bit | One thread | Eight |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 1.44 | 0.92 | | 1.34 | 1.57 | |
| 65,536 | 1.81 | 4.04 | 1.70 | 2.00 | 6.65 | 2.68 |
| 2^20 | 23.8 | 78.6 | 31.8 | 25.7 | 123 | 35.2 |
| 2^22 | 119 | 380 | 169 | 118 | 524 | 155 |

A call's fixed cost on the device is about 240 µs where it is waited for.

**The fields** (`BASE` in `src/preset.rs`, from `tune --only device`), on the M1 and on the i7's
Intel UHD Graphics 630 under Vulkan (2026-12-01). Only `device_group` and `device_native64`
differ, so only they are public; the rest are the crate's own (`history.md`, 2026-12-01).

| Field | M1 | Against the others there | UHD 630 |
|---|---|---|---|
| `device_layers` | 3 (tiles of 2,048 points) | 4 is 60 to 65% slower, 2 within 5% | 3 |
| `device_group` | 256 | 64 and 128 about 7% slower | **128**: 10 to 17% faster than 256 |
| `device_columns` | 32 | 16 is 3 to 8% slower | 32 |
| `device_int64` | 1 | 16-bit halves 19 to 24% slower | 1 |
| `device_native64` | 1 | pairs of 32-bit words 57% slower | **0**: 31% faster from 2^20 limbs, 22% slower at 2^18 |
| `device_layers64` | 2 | 3 is 41% slower, 4 is 25% | 2 (3 and 4 twice the time) |
| `device_group64` | 128 | 256 is 3.9% slower | 128 |
| `device_columns64` | 8 | 1.12 to 1.16 times 16 from 2^21 limbs | 8 |
| `device_trip64` | 27 | 15 won once and not again | 27 |
| `device_chunk64` | `None` (what a buffer holds) | | `None`: rows from 2^20 points 59 to 73% slower |
| `device_batch64` | `None` (every column) | | `None`: 8,192 a pass 2.3 times the time |

On the UHD 630 the device beats one thread's product from about 32,768 limbs an operand (by
about half from there) and never beats twelve threads'.

**On a discrete NVIDIA L4** (24 GB GDDR6, PCIe Gen 3 x16, Vulkan `1.4.312`, 2026-12-19): raw
`wgpu` VRAM copy hits 231 GB/s (of 300 GB/s spec), D2H PCIe DMA hits 13.17 GB/s (99% of Gen 3
x16), and the NTT passes already sustain 220–246 GB/s on GDDR6 and 565–960 GB/s in L4's 48 MiB L2.
With bind-group caching and 4-thread discrete `MAP_READ` copy (multi-thread tuning), `carried@1M`
takes 6.48 ms (30-bit) and 7.95 ms (60-bit under `x86_64::BASE`), dropping to **6.27 ms** at 1M,
14.37 ms at 2M, and 31.45 ms at 4M with `device_native64 = 1, device_group64 = 256` (1.67x faster
60-bit compute on L4; left off in `x86_64::BASE` because UHD 630 prefers `device_native64 = 0`).
Because Vulkan compute and DMA already sit near hardware ceilings, a dedicated CUDA backend is not
warranted for workloads up to ~2M limbs (~1.05–1.21x theoretical headroom at 1M) and would only
pay on >=4M–64M+ limb workloads needing 99 KiB opt-in shared memory, >2 GiB flat buffers, async
stream overlap, or headless CUDA-only containers without Vulkan ICDs.

**Where the time goes** in a 30-bit product of 2^21 limbs: 42.6 ms of dispatches in 32, of which
the paired forward passes are 48%, the backward 29%, the fused product passes 16% and the CRT 7%;
the host's writes, encoding and read are about a fifth of the product. On shared memory a pass
runs at 58 to 63 GB/s, near the bus. Reading the limbs back while the CRT runs was built and read
level: on shared memory each fills the bus alone.

## 8. Tests

`tests::device` (and `test_device64_*`) run under their own tuning, `DEVICE`, and each prints
that it was NOT checked where there is no adapter.

- The arithmetic on 4,096 cases a prime against the CPU's, under both forms of the word.
- Transforms at every size of every prime to 2,000 points and larger ones under several shapes of
  the fields, asserting that their sizes reach each kind of pass (a strided and a contiguous tile
  pass, trips of each radix, a pass of three exchanges).
- Convolutions against the cyclic sum and the CPU's words; products against schoolbook, the CPU's
  limbs and, for the 60-bit tier, the device's 30-bit tier; all-ones products where five primes
  give way to six.
- Every kind of 60-bit table read back against the CPU's; rows and out of core in 6n and 4n words
  of scratch, the way down and its halved pieces, a forced decline; `Product` on the device in
  each way it holds a product; spectra against the CPU's, word for word where the policy allows.
- Planted faults (a twiddle one place off, a missing barrier, a load a limb off, the fused product
  against the wrong register, a row's roots its core's first row's, and many more) each fail two
  or three tests.

An x86-64 build holds the 30-bit tier's device to the CPU's lazy words with `==`: on an M1 under
Rosetta on Metal, natively on the i7's Intel UHD Graphics 630 under Mesa's Vulkan (2026-11-30,
about 12 minutes on that device), and on an NVIDIA L4 under NVIDIA's Vulkan driver (2026-12-19, all
23 `tests::device` passing including `test_device_parallel_readback_matches_cpu` at `>= 4 MiB`).

## 9. Rules the code keeps

What a change to `gpu.rs` or its WGSL must not break. CLAUDE.md lists these in a line each.

- **The kernels are the CPU's steps, word for word** (section 2). A kernel change on the CPU that
  reorders or replaces a step is made here too, and the tests hold the two with `==` wherever the
  policies agree.
- **No loop in a kernel that indexes registers by it** (section 2): `gpu.rs` writes every such
  kernel out for its pipeline, and a new one is written the same way.
- **What a pipeline binds is one string**: `Key::access`, one of `ACCESS` (the CRT's are
  `CRT_ACCESS`). A new kernel is one more string, or an existing one.
- **A grid is sized by its own pipeline's workgroup** (`Job::push` reads `key.group()`). Sizing
  one by the other tier's workgroup once made whole tiles wrong at random.
- **One device for the process, behind one lock, held until the mapped buffer is read.** Let go
  sooner and another thread writes into the buffer while it is mapped: the suite once failed one
  run in three that way.
- **`steps64` and the CPU's 60-bit network change together** (section 4);
  `test_steps64_are_the_network` holds them with no device.
- **The 60-bit tier declines only for a fault** (section 4). Out of memory is told before the
  validation errors it causes (`scoped`), or a shortage would decline. A decline partway leaves
  outputs written, and the CPU writes them all again.
- **Spectra on the device wait only for the way back** (section 6). Nothing else may wait on the
  queue: a mapped upload waits for its buffer's last user, so a forward's limbs go through two
  buffers in turn (`upload_till`) and a term's twist through the queue's own write (`Gpu::write`).
- **`Product` carries into its own limbs in every way it holds a product** (section 5), so its
  scratch is the plan's alone with or without `wgpu`.
- **The tests' hooks are thread-local** (`gpu::NO_DEVICE`, `DECLINE`, `OOM64`), and a test that
  must reach a way of holding a product or a kind of pass asserts that it did (`gpu::core_passes`,
  `REACHED64`, `MODE64`, `PIECE64`), so a field or a tile shape that moves fails there instead of
  leaving the path unrun.
