# Moving the GPU path to CubeCL: the plan

**Not built.** A plan for rewriting the device side of the `wgpu` feature in
[CubeCL](https://github.com/tracel-ai/cubecl) (kernels as Rust functions, compiled at run time
for Metal, Vulkan, DX12, WebGPU, CUDA and ROCm), written 2026-11-30 from CubeCL 0.11.4's source
and a probe run on the M1. The API and the features callers see do not change; what changes is
`src/gpu.rs` and the four WGSL files. `docs/design/gpu.md` is the path as it stands, and this
assumes it. The probe and its output are kept at `.prof-opt/2026-11-30-cubecl/` (this machine only).

## 1. Why

The GPU path today is about 4,600 lines: `gpu.rs` (host side, and the generator that writes each
kernel out as WGSL text for its pipeline) and 930 lines of WGSL holding the arithmetic. Two
things about it are bespoke:

- **The arithmetic is written twice**, in Rust for the CPU and in WGSL for the device, held equal
  only by the tests.
- **The kernels are built as strings**, because through wgpu's own translator (naga) Metal kept
  every loop and spilled the registers it indexed (`docs/design/gpu.md` section 2). The generator,
  the `Key` that names each pipeline, and the `ACCESS` strings that describe its bindings all exist
  for that.

CubeCL answers the second and half of the first:

- **Kernels are Rust functions** (`#[cube]`), type-checked by rustc, with compile-time parameters
  (`#[comptime]`) and loops unrolled at expansion (`#[unroll]`). A kernel specialised per size and
  shape is a function of its comptime arguments, compiled and cached per combination: what the
  generator and `Key` do by hand.
- **On Metal it writes MSL itself, and on Vulkan SPIR-V**, and hands either to wgpu as a
  passthrough module, so naga's loop counter never sees them. WGSL remains for DX12 and WebGPU,
  with wgpu's loop bounding off in unchecked mode.
- **One source reaches CUDA and ROCm too**, which would retire `docs/plans/cuda.md`'s second set of
  kernels in C.
- **It builds on stable Rust** (1.95, this crate's) from crates.io, and 0.11.4 takes wgpu 30, as
  this crate does.

What it does not do: share code with the CPU kernels. Those are SIMD code over `Lanes`, and a
`#[cube]` function, though it compiles as host Rust, panics on the host as soon as it reaches a
CubeCL intrinsic (`mul_hi`: "Unexpanded Cube functions should not be called"). The arithmetic is
still written twice, but the second copy is Rust beside the first, with the same names.

## 2. What the probe showed

`cubecl = "=0.11.4"`, features `std` and `wgpu-msl`, on the M1 through Metal (`wgpu<msl>`), three
runs:

| Question | Answer |
|---|---|
| Exact 32- and 64-bit integer arithmetic | 0 wrong of 65,536 cases each: Shoup's product on `u32` (with `mul_hi`), the high half of a `u64` product (`mul_hi`), a wrapping `u64` product. The ends of the ranges included. |
| A tile through registers, shared memory and a barrier | 0 wrong of 131,072 words: 8 points a unit in a local `Array`, a layer of the crate's `gs` butterflies, an exchange through 2,048 words of `Shared` memory across `sync_cube()`, a second layer, against the same steps on the CPU. |
| Loops in the generated code | None: every `#[unroll]` loop is straight-line MSL, and the local array is indexed by constants only, which Metal keeps in registers. |
| The high halves | `u32`: one 64-bit product, as `device_int64` does now. `u64`: four 32-bit products, as `gpu64_native.wgsl` does now. CubeCL does not use Metal's own `mulhi`. |
| A kernel's first launch, with its compile | 20 to 120 ms. A second launch with its readback: about 0.5 ms. |
| Bounds checks | The safe `launch` compiles them in (`mode: Checked`); `launch_unchecked` does not. Every kernel here is the unchecked kind. |
| Build | 193 crates where the `wgpu` feature has 65; about two minutes for a clean release build of the probe. |

## 3. What maps onto what

| Today | Under CubeCL |
|---|---|
| `gpu.wgsl`: `mul32`, `mul_shoup`, `fold`, `gs`, `ct`, `mont`, `load_residue`, radix 3 and 5, `digits`, `assemble_words` | `#[cube]` functions of the same names in a module of their own beside `gpu.rs` |
| `gpu64.wgsl` over a word `W` from `gpu64_native.wgsl` or `gpu64_pairs.wgsl` | `#[cube]` functions generic over a word type with two impls (`u64`, and a pair of `u32`), chosen by `device_native64` |
| `device_int64` (`mul32` as one 64-bit product or four 16-bit ones) | a comptime choice between two `mul32` bodies |
| The generators (`core_kernel`, `tile_kernel`, `trip_kernel`, `tile_mul_kernel`, `crt_kernel`, `load_kernel`, and their `64` forms, `roots_kernel64`, `term_kernel`) | `#[cube(launch_unchecked)]` kernels with the shape as `#[comptime]` arguments (layers, group, columns, the stages' radices, the steps of `steps64`) and `#[unroll]` over them |
| `Key` (a pipeline's identity) | the kernel's comptime arguments; CubeCL caches a compiled kernel per combination |
| `Key::access`, `ACCESS`, `CRT_ACCESS`, bind group layouts | the kernel's signature: CubeCL makes the bindings |
| Numbers in one uniform buffer at dynamic offsets | scalar arguments of the launch |
| `Job`, `Job::send`, submissions | `launch_unchecked` calls on a `Client`; CubeCL batches them into submissions (32 tasks by default) |
| Buffers kept as large as the largest product | handles from CubeCL's memory pools (`client.empty`, `create_from_slice`, persistent allocations) |
| Error scopes and `Declined` | `ServerError` from `read`, `sync` or `check`; out of memory as `IoError::OutOfMemory` |
| `DeviceStorage` | a handle a prime |
| `steps64`, `TableSpec64`, `Twist32`/`Twist64`, `ScaledCrt*::device_words`, sizes, the CPU reference | unchanged: host-side planning stays the crate's |

Every tuning field keeps its meaning, so the API does not move.

## 4. The switch-over

Both paths live side by side until the new one has matched the old in every test and every
timing; the WGSL path is removed only at the end.

1. **Add CubeCL under the existing `wgpu` feature**, pinned exactly (`=0.11.4`,
   `default-features = false`, `std` plus `wgpu-msl` on macOS and `wgpu-spirv` elsewhere). Callers
   keep the feature name. A device made by CubeCL (`Device::metal_msl`, `Device::vulkan`, or
   `Device::wgpu` to let it choose), its client kept for the process as `GPU` is now.
2. **The arithmetic first.** Each function of the WGSL files as a `#[cube]` function, run through
   a probe kernel on the cases the device tests already use (4,096 a prime, the ends of every
   range, both forms of each word) and held to the CPU's `Lazy` steps with `==`. Nothing else
   starts until this passes on Metal and as an x86-64 build: under Rosetta on the M1, and on the
   i7's Vulkan (an Intel UHD Graphics 630).
3. **Kernels one kind at a time**, each behind a test-only switch that picks the old or the new,
   in this order: the load, the register passes, the strided and contiguous tile passes, the
   trips, the fused product, pointwise and square, the CRT; then the 60-bit tier's, the roots
   kernel, the rows' batches; then the spectra's terms. Each kind is held **to the WGSL path's
   words with `==` on every host** (both are `Lazy`'s steps, so this is the strongest check there
   is, and it needs no CPU reference), and its planted faults are planted again in the new code.
4. **The host side**: `Job` and its submissions become launches; `Mode64`'s four ways, the rows
   and out of core, the carry and its landings, `Declined` and the way down are rewritten on
   handles and `ServerError`. The test hooks (`NO_DEVICE`, `DECLINE`, `OOM64`, `PIECE64`,
   `MODE64`, `REACHED64`) keep their meaning.
5. **Measure** old against new, paired (`scripts/ab.py`, a snapshot of each tree): `device_product`
   and `device_product64`, `device_carried` and `device_carried64`, `device_spectrum_batch` and
   its `64`, from 2^14 to 2^22 limbs; then `tune --only device` again for the fields. The bar is
   no size from 2^14 limbs up slower than the WGSL path beyond the pairs' noise, or a slowdown
   that is understood and accepted (section 5.1 is the likely one).
6. **Remove** the WGSL files and the generators, and rewrite `docs/design/gpu.md` (its section 9,
   the rules, among it) and CLAUDE.md's GPU lines (the no-loop rule becomes "unroll at
   comptime"; the access strings go).
7. **CUDA** is then a backend of the same kernels: CubeCL's `cuda` feature, exposed as a new
   feature of this crate (a decision about the API, so the user's), run on a rented machine with
   the device tests unchanged.

## 5. Problems foreseen

### 5.1 Transfers on shared memory lose their mapped path

CubeCL requests every feature the adapter has except `MAPPABLE_PRIMARY_BUFFERS`, on every
backend. It writes straight into host-visible memory only on Vulkan with unified memory, and only
when the queue is idle; on Metal an upload goes through the queue's staging copy, and a read
returns an owned copy of the bytes. On the M1 the crate's mapped paths are worth:

- the operands written where the kernels read them: 1.06 to 1.09 times on the 60-bit tier and
  1.09 to 1.24 on the 30-bit tier;
- the CRT's limbs mapped where they were written: 1.03 to 1.08 times;
- the carry made straight from those mapped bytes (`land`): 0.92 to 0.95 of the time of landing
  and carrying after.

So on the M1 a product is likely to be about 1.1 to 1.3 times slower until this is answered (an
estimate from those figures, not measured). The
ways to answer it, cheapest first:

1. Measure it first (step 5). Spectra, whose data stays on the device, lose little.
2. Make the device ourselves with `MAPPABLE_PRIMARY_BUFFERS` and the passthrough features (as
   `cubecl_wgpu::metal::try_request_metal_device` does, one feature more), hand it to CubeCL
   (`init_device_with_api` with a `WgpuSetup`), and move data between our mapped buffers and its
   handles with device copies (`client.get_resource` gives a handle's buffer and offset). That is
   a copy on the device where the staging path has a copy on the host and one on the device, and
   it orders our copies against CubeCL's submissions by hand: test it hard.
3. Ask upstream for Metal's mapped writes, which its Vulkan backend already has.

### 5.2 Ordering: CubeCL's streams are per thread

A client sends each call on the calling thread's stream by default. The spectra depend on one
queue's order ("only the way back is waited for"), and a plan's calls can come from any of rayon's
threads. Each plan's client is to be pinned to one stream (`Client::set_stream`, `unsafe`, which
CubeCL's docs say "should probably only be used by the CubeCL/Burn projects for now"), or the
crate's one lock kept around every device call, as now. The lock is the simpler start.

### 5.3 Errors, declines and out of memory

`Product` must fall back to the CPU in silence and the 60-bit tier must take the next way when the
device runs short. Under CubeCL a launch returns nothing and its failure surfaces on the buffers
it should have written (`ServerError::Unwritten` names the root cause), which suits a spectrum
carrying its first fault. Three things are to be checked, not assumed:

- that a real shortage on Metal arrives as `IoError::OutOfMemory`, not as a validation error, a
  sticky `DevicePoisoned`, or a panic;
- that every call used is the `try_` kind (`try_init_device`, `read`, not `read_one_unchecked`):
  several of CubeCL's conveniences `expect`;
- what a poisoned device means for the process, against today's "a broken device declines every
  product from then on".

### 5.4 Memory

CubeCL allocates from pools of pages and keeps them, where today each buffer is kept at the
largest size a product has needed. The 60-bit tier's budget (`device_memory64`), its "too large"
test, and the rows' sizing against the device's binding limits (`device_chunk64`) have to be
re-expressed in pool terms (`MemoryConfiguration`, persistent or dedicated allocations,
`memory_report`, `memory_cleanup`). The figure the README gives for what the device keeps changes
with it. The out-of-core run past host memory (`examples/out_of_ram.rs`, 2^26 limbs) is the test
that the pools do not hold twice what is needed.

### 5.5 64-bit words where WGSL is the only way in

On DX12 compiled through FXC, and on WebGPU, the device may have no 64-bit integers. CubeCL lowers
a 32-bit `mul_hi` without them, but whether it accepts `u64` at all there was not checked. If not,
the 60-bit tier keeps its pair-of-`u32` word as a type of its own, which section 3 plans for
anyway.

### 5.6 Speed of the generated code

Everything the kernels do by hand is expressible (padding every 32 words of shared memory, strided
columns, pairs reading a twiddle once, fused passes), but the code CubeCL generates around it may
cost: reads of its metadata buffer, 32-bit index arithmetic it inserts, register pressure. Only
the paired timings of step 5 settle it. The bar is the current kernels at 58 to 63 GB/s on the
M1's memory.

### 5.7 First launches

A kernel compiles at its first launch, 20 to 120 ms on the probe. A product of six primes at
different sizes needs dozens of variants, so the first product of a new size could take a second
or more. The current path compiles at first use too (naga and then Metal's compiler), so compare
the two first-launch costs; CubeCL's `persistence` feature keeps compiled kernels between runs.

### 5.8 A pre-1.0 dependency

CubeCL calls itself alpha and expects breaking changes between minor versions. 0.12.0-pre.3 came
out the day this was written, and the way to get a device's client had already moved between
releases (the probe's first build used the old one). And each CubeCL release fixes a wgpu major
version this crate must then share. So: pin it exactly, upgrade on purpose, and run the device tests on
every upgrade.

### 5.9 Build cost

193 crates where the `wgpu` feature has 65 today. CubeCL's CUDA backend always depends on its LLVM
bundle, which its build script downloads from GitHub (LLVM 23.1), and so does its CPU runtime. The
`cuda` feature therefore needs the network on its first build and a large download. That is fine
for an opt-in feature but worth stating in the README when it exists.

### 5.10 Testing without a GPU

CubeCL's CPU runtime runs kernels on the host, which would let the device's kernels be tested on
any machine (CI, a server with no card). It needs the LLVM bundle, and its results are not
guaranteed to be bit-identical to a GPU's; integer arithmetic should be. Worth a dev-only feature
later, not part of the switch.

## 6. Settle first

A short spike, in this order, before committing to the switch:

1. **The 30-bit tile pass** (strided and contiguous) in CubeCL, held to the WGSL pass with `==`
   and timed against it at 2^20 to 2^22 points. This settles section 5.6.
2. **A whole 30-bit product's transfers** on a CubeCL device against today's mapped path (section
   5.1), and whether the device-copy workaround recovers them.
3. **A forced shortage on Metal** through CubeCL, and what error comes back (section 5.3).
4. **`u64` on a WGSL-only device** (section 5.5), from DX12 or under a build that forces WGSL.

If 1 is level and 2 has an answer, the rest is the switch-over of section 4.
