# BigBits NTT on the GPU: both tiers

Status: the 30-bit tier's path through wgpu (sections 2 and 3, build-order steps 1 to 5 of section 8) was built on 2026-11-26 and runs on the M1 through Metal: 3.9 is what was built and measured, 3.10 the profiling pass of 2026-11-27 that made it 2.3 to 3.2 times as fast (kernels with no loop, the core in tiles of workgroup memory, 64-bit products, the limbs mapped where they are written), and 3.11 its second round, 1.1 to 1.6 times again (fused, loading and paired passes, the outer stages in one trip): 2.6 to 4.1 times 3.9's build in all. The rest is a plan, and nothing else of it has run on a GPU. The 60-bit part (section 4) is the design agreed 2026-11-19/20, moved here from the tier-2 document. The 30-bit part (section 3) was added 2026-11-23, after the SIMD tier was built and measured. The WGSL is a sketch that no shader compiler has seen. Its arithmetic (`mul32`, `mulhi`, `mul_shoup`, the butterflies, `mulhi_p`, both Montgomery products, `add64`, `sub64`, `mul64`, `redc`) was checked on 2026-11-23 in a script that emulates u32 wraparound, against the crate's formulas written out in exact integers, at boundary and random values. wgpu's features and limits are as its documentation gives them for version 30. The CUDA part (section 5) was added 2026-11-25. Nothing of it has run on an NVIDIA device; what was checked without one is at its head. Section 4, and sections 3, 6 and 8 where they speak of the 60-bit tier's CPU form as still to be written, predate that tier being built on the CPU (2026-11-24, with Shoup's product for its roots where section 4 assumes Montgomery form). `ntt-60bit.md` 11.4 lists section 4 as to be read again; section 5 is written against the tier as built.

Companion documents: `ntt-30bit-simd.md` (tier 1, built) and `ntt-60bit.md` (tier 2, built on the CPU 2026-11-24) are the transforms themselves. This one is how each runs on a GPU.

## 1. Role

- A GPU form of a whole product, for operands large enough that a transform's passes fill a device and the transfer is small beside the compute.
- Two kernels, one for each tier, because the tiers differ in their primes and their word: the pool of 30-bit primes for operands up to about 32 MB (section 3), and the three 60-bit primes above that (section 4).
- Each kernel runs its tier's primes, sizes, tables and CRT. The tier's CPU form is what it is tested against, and what runs where there is no device.
- Dynamic-path only, and needs `std`.
- Behind a cargo feature. Without it the crate keeps its one dependency, rayon.
- The 30-bit kernel is built first (section 8): its CPU form exists to check it against, and it needs none of the out-of-core machinery.

## 2. What the two kernels share

### 2.1 When the GPU is used

- Expected to beat the CPU from somewhere in the tens of megabytes. This is an estimate: transfer is negligible there (16 MB crosses PCIe in about a millisecond) and ZK provers see GPU NTT wins from 2^18-2^20 elements. Measure it.
- That estimate was made against the scalar 63-bit code, and two things have moved since. The SIMD tier measured about 5 to 7 times faster than that code (`ntt-30bit-simd.md` 13.2), which raises the crossover. A 30-bit kernel on the GPU takes under half the native multiplies per butterfly that the 60-bit one does (3.1), which lowers it. Whether it lands inside the 30-bit tier is not known.
- f64 FFT is weak on consumer GPUs, so an integer NTT is the right GPU algorithm.
- The choice between the CPU and the device for a product is the tuner's, like every other threshold: BigBits' side.

### 2.2 WGSL's integers

WGSL has `u32` and `i32`, whose arithmetic wraps. It has no 64-bit integers, no carry flag and no widening multiply. Both kernels build what they need from two functions:

```wgsl
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1;
    let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn adc(a: u32, b: u32, c: u32) -> vec2<u32> {
    let s = a + b;
    let r = s + c;
    return vec2<u32>(r, u32(s < a) + u32(r < s));
}
```

- A 32x32 to 64 product is four native 16x16 multiplies. It comes back as (lo, hi).
- wgpu offers 64-bit integers in shaders as a native-only feature, `SHADER_INT64`: Vulkan, DX12 (with DXC) and Metal. It is not in WebGPU itself. With it a 32x32 to 64 product is one multiply.
- So the emulation is the form that runs everywhere and the one to write first. Hide `mul32`/`mul64` behind a backend trait so native 64-bit paths (CUDA, Metal, wgpu with 64-bit integers) can replace the emulation.

### 2.3 A product stays on the device

- Forward transforms, pointwise multiply, inverse transform and Garner all run on the device: one upload and one download per multiplication.
- Carry propagation after Garner is the only sequential step. Either a parallel prefix scan on the device or a linear pass on the CPU after download.
- High-radix passes: each compute pass is a full sweep over memory, so do radix 8 or 16 in registers per thread.
- Radix-3 and radix-5 as the outermost stages, with a power-of-two core.
- Twiddles in device buffers.
- This is a new way into the crate. Today it is called one prime at a time (`ntt_convolution32`), and the caller puts a product together from `ntt_sizes32`, a convolution per prime and the CRT. The device takes the product whole, as one call: a round trip per prime would carry every residue array across the bus in both directions and leave the CRT on the host.

### 2.4 Buffers and limits

- wgpu's default limits are 256 MiB for a buffer, 128 MiB for a storage binding, and eight storage buffers per shader stage (four on downlevel devices). Adapters often cap near 2-4 GB. Ask the adapter for its limits instead of taking the defaults.
- A pass works in place. Each invocation reads a group of points and writes the same ones back, and no two groups share a point, so one read-write binding holds the transform.
- The 30-bit tier fits the default limits at every size it has (3.6). The 60-bit tier does not (4.5).

### 2.5 Backends

- wgpu first: Vulkan, Metal and DX12 from one codebase.
- CUDA beside it, behind a feature of its own, for the cards a server has (section 5). No machine this crate is developed on can run it.

### 2.6 Tests

- Each kernel is tested against its tier's CPU form, on downloaded results: the arithmetic functions first, at boundary values, then transforms, convolutions and whole products.
- Keep the inputs dense, as in `src/tests.rs`: a mostly-zero operand cannot show a butterfly that was skipped.
- A test that finds no adapter says so in its output, as the AVX-512 check does on a CPU without AVX-512. It must not pass silently.

## 3. The 30-bit tier on the GPU

### 3.1 Why this tier gets a kernel

The plan before 2026-11-23 had one GPU kernel, on the 60-bit primes, and left this tier on the CPU. It rested on the crossover estimate of 2.1, which put the GPU's range above the pool's reach. That estimate is unmeasured, and there are reasons to build this kernel whatever it turns out to be:

- **u32 is the device's own word.** A twiddle multiply here is 6 native multiplies; the 60-bit tier's is 24 (4.2). A product runs five primes where that tier runs three, so each butterfly of each layer costs 30 native multiplies across the primes (36 with six) against 72.
- **Less memory.** 20 bytes of residues a coefficient with five primes, against 24.
- **The lazy forms need no schedule.** Every butterfly leaves its values in the range it found them in, so any number of layers fuse in registers (3.2). The 60-bit kernel has a correction every four layers to keep track of.
- **Everything fits the default limits.** The largest array at the top of the tier is 64 MiB (3.6). There is no transform across several buffers and no six-step.
- **Its CPU form exists.** The SIMD tier is built and tested, with every kernel held to the one-lane form to the bit. The 60-bit tier's CPU form has yet to be written.
- **The plumbing is shared.** The device, the buffers, the dispatch and `mul32` are the same for both kernels, so the 60-bit kernel starts from them.

What it has to beat is the SIMD tier as measured (`ntt-30bit-simd.md` 13.2): on one thread of an M1, 2.0 ms for a product of 32,768 limbs an operand and 214 ms at 2 million. On every core it is faster again. A product on the device is about a hundred dispatches at the top of the tier (3.3), and their fixed cost sets how small a product the device can win.

The kernel stops where the tier does. The pool has no five or six primes with a transform past 2^23 points at a fair cost, and no device changes that (section 6).

### 3.2 Arithmetic

**The multiply by a known factor is Shoup's**, on every host. Its high half is `mul32`'s second word:

```wgsl
fn mulhi(a: u32, b: u32) -> u32 {
    return mul32(a, b).y;
}

// w x mod p in [0, 2p), for any x. wp = floor(w 2^32 / p).
fn mul_shoup(x: u32, w: u32, wp: u32, p: u32) -> u32 {
    return w * x - mulhi(x, wp) * p;
}
```

- This is `mul_shoup` in `field.rs` step for step, so it gives the same value, not only the same residue.
- It is not the rounded multiply the AArch64 kernels use. That one wants a signed, rounded high half, which is one instruction on NEON and more work than this on a device. One shader serves every host.

**The lazy forms are the `Reduce` policy's**, under its `Lazy` implementation. A value is narrow ([0, 2p)) or wide ([0, 4p)), and 4p fits a u32:

```wgsl
// Wide to narrow.
fn fold(x: u32, p2: u32) -> u32 {
    return min(x, x - p2);
}

// Forward: (x, y) -> (x + y, (x - y) w), narrow to narrow.
fn gs(x: u32, y: u32, w: u32, wp: u32, p: u32) -> vec2<u32> {
    let p2 = 2u * p;
    return vec2<u32>(fold(x + y, p2), mul_shoup(x + p2 - y, w, wp, p));
}

// Backward: (x, y) -> (x + y w, x - y w), wide to wide.
fn ct(x: u32, y: u32, w: u32, wp: u32, p: u32) -> vec2<u32> {
    let p2 = 2u * p;
    let a = fold(x, p2);
    let b = mul_shoup(y, w, wp, p);
    return vec2<u32>(a + b, a + p2 - b);
}
```

- Forward takes narrow values to narrow ones and backward wide to wide, in every layer. A pass can fuse as many layers as it likes with nothing to count.
- The layer of two points a block has the twiddle 1, and every CPU form runs it with a `fold` in place of the multiply. The device does the same, or its values differ from the CPU's by a multiple of p.
- Radix 3 and radix 5 are the crate's butterflies (`dif3`, `dit3`, `dif5`, `dit5` in `transform.rs`), which are written in the policy's steps only: `add`, `sub`, `fold` and the products. They port a step at a time. Radix 3 is 3 multiplies and 4 corrections; radix 5 is 12 multiplies and 10 or 11 corrections.

**The pointwise product is Montgomery's**, as `Lazy::pointwise` in `field.rs`:

```wgsl
// a b / 2^32 mod p in (0, 2p), for a and b under 2p. pinv is p's inverse mod 2^32.
fn mont_mul_lazy(a: u32, b: u32, p: u32, pinv: u32) -> u32 {
    let t = mul32(a, b);
    let mp = mulhi(t.x * pinv, p);
    return t.y - mp + p;
}
```

Every prime in the pool is 1 mod 2^20, so p = ph * 2^16 + 1 with ph under 2^14, and m * p = m + (m * ph) * 2^16. The high half of m * p then takes two native multiplies, not four:

```wgsl
// The high half of m p, for p = ph 2^16 + 1.
fn mulhi_p(m: u32, ph: u32) -> u32 {
    let lo = (m & 0xffffu) * ph;
    let hi = (m >> 16u) * ph;
    let s = (lo << 16u) + m;
    return hi + (lo >> 16u) + u32(s < m);
}
```

It is the same high half exactly, so `mont_mul_lazy` gives the same value with it.

**The load** is `load_residue`: a limb's high half times 2^32 mod p by `mul_shoup`, its low half brought narrow by two corrections, their sum folded.

Cost per product, in native multiplies:

| | Emulated | With 64-bit integers |
|---|---|---|
| A twiddle multiply (`mul_shoup`) | 6 | 3 |
| The pointwise product (`mont_mul_lazy`) | 9, or 7 with `mulhi_p` | 3 |
| For comparison: the 60-bit tier's `mont_mul` (4.2) | 24 | 6 |

### 3.3 Passes

A transform of n = a * 2^k points is the stages `transform32` runs (the lazy network under `ntt32`), in its order: forward, a radix-5 stage, then radix 3, then the core; backward, the same from the core out. Each is one or more compute passes over the whole array.

- **A radix stage is one pass.** An invocation takes one butterfly: the 3 or 5 points a leg apart and the 2 or 4 twiddles at its place in each leg of the stage's table.
- **The core is four layers a pass.** For the layers of half-sizes 8q, 4q, 2q and q, an invocation takes the sixteen points j, j + q, ..., j + 15q of a block and runs all four layers on them in registers: 32 butterflies on 15 twiddles, read from the core's table at `[8q + j + iq]`, `[4q + j + iq]`, `[2q + j + iq]` and `[q + j]`. Where the layers are not a multiple of four, one pass is shorter.
- **Every block at once.** Under a radix stage the core has 3, 5, 9 or 15 blocks. A pass runs a layer over all of them, as `cores_on` does on the CPU for short blocks.
- **Regrouping the layers changes no value.** The network is the same butterflies whichever pass holds them, so the device's results equal the one-lane form's whatever radix the passes use.
- **None of the CPU's layer kinds carry over.** Wide and narrow layers, the shuffles between them (`split`, `join`) and the depth-first order past 2^12 points are all there for a vector's width and a cache's size. The device has neither concern: every layer is the same pass at a different stride.
- **One table serves both directions.** Backward is the forward network transposed on the same roots, and the operands are loaded with limb j at slot (n - j) mod n to make up for it, as `convolution.rs` does. The load is a pass of its own: one invocation a limb, and zeros in the slots no limb reaches.
- **Each prime runs at its own length.** `ntt_sizes32` gives a product's primes different sizes more often than not, so each prime's transforms are dispatches of their own. The primes share nothing, so all of a product's passes can be queued in one submission.
- **About a hundred dispatches** for a product at the top of the tier: a core of 2^23 points is six passes, and five primes are fifteen transforms, ten loads, five pointwise products and the CRT.

The CPU's fused load (`load_top`: the load and the widest layer in one pass, on a power of two) would fold the load's pass into the first of the core's. It is not in the first version.

### 3.4 Tables

- **The layout is the CPU's.** Tables are contiguous per stage, with w and its second word as parallel arrays, which is what a pass wants to read.
- **The core's table is one for every length.** At `[h + j]` it holds w^j for w a primitive 2h-th root, so the table for 2^k points is the front of the table for 2^(k+1). The device keeps one a prime, as long as any product has needed, and one for each radix stage it has run.
- **The first words come from the host's cache** (`dyn_ntt_table32`). They are uploaded, not built on the device.
- **The second words are Shoup's**, floor(w 2^32 / p). A host whose own policy is Shoup's (every target but AArch64) uploads its cache's second words as they are. On AArch64 the cache holds the rounded multiply's, round(w 2^31 / p), and Shoup's cannot be had from those: the rounding dropped a bit. There the host builds the device's second words with `factors_on`, which is generic over the policy and takes no division.
- A prime's tables are 8 bytes a point on the device.

### 3.5 The CRT

- **The digits** are `digits` in `crt.rs`: Garner's, multiplied out, in the policy's steps (`mul_wide`, `sub_mul`, `fold`). Fifteen `mul_shoup`s a coefficient for five primes and twenty-one for six.
- **The constants** are `CRT32::scaled`'s, built on the host as now and passed in a uniform buffer. Each transform's 1/n and the pointwise product's 2^32 are already folded into them. Their second words must be Shoup's too: on AArch64 `ScaledCrt32` holds the rounded ones.
- **The limbs** are made as `assemble_words` makes them. It was written for a target with no product wider than 64 bits; the device has none wider than 32, and makes each 64-bit product with `mul32` and each column's sum with `adc`.
- **The output** is three limbs a coefficient in three arrays, as `ScaledCrt32::crt` writes `lo`, `mid` and `hi`.
- **Bindings.** Five or six residue arrays in and three limb arrays out is eight or nine storage buffers, and wgpu's default limit is eight. Ask the adapter for more. Where it has no more, the CRT runs as a pass that turns the residues into digits in place and then a pass for each limb.

### 3.6 Memory

For operands of S bytes each, a transform is about S / 4 points, more by whatever the size chosen adds.

| | Size | At the top of the tier (S = 32 MiB) |
|---|---|---|
| An operand's limbs | S | 32 MiB |
| A residue array | S | 32 MiB |
| A prime's tables: the first words, and the second | S each | 32 MiB each |
| One limb array of the CRT's output | 2 * S | 64 MiB |
| Everything at once, five primes: both operands, two residue arrays and the tables for each prime, the output | 28 * S | 896 MiB |
| The same for six primes | 32 * S | 1 GiB |

- No array passes 64 MiB, under the default limits of 128 MiB a binding and 256 MiB a buffer.
- So this kernel needs none of 4.5 to 4.7: no transform across several buffers, no prime at a time, no six-step.
- A device with less memory than the last two rows can free a prime's second residue array and its tables before the next prime starts. That is not in the first version.

### 3.7 What it takes from the crate, and what it adds

Taken as they are:

- `ntt_sizes32`, for the primes and each one's size.
- The tables' first words, from the process's cache.
- `CRT32::scaled`, and the primes' constants (R mod p with its second word, p's inverse mod 2^32, the radix-3 and radix-5 constants).

Added:

- A module behind the feature, holding the shaders and the device's state: the adapter, the pipelines, and the tables it has uploaded.
- One entry that takes a product whole: the two operands' limbs and an `NttSizes` in, three limbs a coefficient out.
- A cost table of the device's own, later. `NTT_COSTS` is measured per target, and a device is another target: a radix stage is one pass and four of the core's layers are one pass, so the sizes' costs will not stand in the host's proportions. Any table gives a correct product, so the first version chooses by the host's.

Not touched:

- `Lanes` and `by_arch!`. A lane type is a vector the CPU kernels hold in registers, chosen by the CPU's features. The device is not one of them.
- The pool's fields of `Tuning` (its gates and cuts). Nothing on the device splits on the pool.

### 3.8 Tests

- **To the bit, where the host's policy is Shoup's.** The device then does the same steps on the same values as the host's kernels, so a transform's output equals `ntt_one_lane`'s with `==`, lazy excess included. That is the test the vector forms already pass (`test_kernels_agree_with_one_lane`).
- **To the residue, on AArch64.** The host's kernels are written against `Red`, which is the rounded multiply there, so their values differ from the device's by multiples of p. The comparison is of residues, each side reduced below p. Making the one-lane kernels generic over the policy would give AArch64 a Shoup form to compare with `==` (open item 4). It matters because the machine this crate is developed on is an M1.
- **The same ground truths as the CPU.** Transforms against the sums they stand for, convolutions against the cyclic sum, products against schoolbook, and all-ones products at the edge of what five primes hold.

### 3.9 As built (2026-11-26)

Build-order steps 1 to 5 of section 8, through wgpu 30.0.2, behind the cargo feature `wgpu` (with `pollster` to block on wgpu's futures). The host side is `src/gpu.rs` and the kernels are `src/gpu.wgsl`. It runs on the M1 through Metal, and under Rosetta as an x86-64 program, which also has Metal.

**The way in is `ntt_product`** (5.6's design, taken for wgpu). Where a product has at least the tuning's `device_from` coefficients and `ntt_sizes32` has sizes for it, it runs on the device, whichever tier the CPU would have taken. Where there is no device, or the device declines (a buffer past its limits, an error it reports, a map that fails), the product runs on the CPU. Both paths ask for the same scratch. Two more fields shape the passes: `device_layers` (the core's layers a pass, 1 to 4) and `device_group` (threads a workgroup). **No preset sends a product to the device**: `device_from` is `usize::MAX` in every row, and the caller opts in, as for the pool.

What differs from 3.2 to 3.8:

- **Arithmetic: 3.2's, with what it left out.** Added beside it are `add`, `sub`, `narrow`, the unit layer's two butterflies, `load_residue`, the radix-3 and radix-5 butterflies, and the CRT's `digits` and `assemble_words`, all ported a step at a time. `mulhi_p` is not used: the pointwise product is `Lazy::pointwise` as it stands.
- **Passes.**
  - The core runs in passes of `device_layers` layers, the last shorter. A thread holds 2^L points in a `array<u32, 16>`, and L is an `override` constant (3.3). Every block of a mixed size runs in one dispatch. (3.10 replaced these with kernels written out with no loop, and the core with tiles in workgroup memory.)
  - A radix stage is one pass over every block of it, with the block on the grid's z.
  - The load is a pass of its own: the fused load is not built.
  - A square has its own entry point, because WebGPU will not bind one buffer as both read and read-write in a dispatch.
  - A dispatch's index is spread over x and y, so that no dimension passes 65,535 workgroups (a load at 3·2^24 points would need 196,608 along one).
- **Limits.** The device is made with the adapter's own limits. A product whose buffers pass them is declined, and runs on the CPU.
- **The CRT's bindings (open item 5): closed without a second form.** The three limb arrays are regions of one output buffer, so six residue bindings and the output are seven storage buffers, under the default eight.
- **Tables (3.4 as written).** The first words come from the host's cache. The second words are the cache's where `Red` is `Lazy`, and built by `factors::<Lazy, P>` on AArch64. The CRT's constants are `ScaledCrt32::device_words`, whose second words are `shoup_pre`'s.
- **Errors.** Every product's work runs inside an out-of-memory error scope and a validation one. Any error declines the product before the caller's outputs are written.

**Tests (3.8): `tests::device`.**

- **The arithmetic, word for word on every target.** Each function runs on 4,096 cases a prime, through a `probe` entry point, against `field.rs`'s `Lazy` forms.
- **Transforms and convolutions against the CPU.**
  - They are held to the CPU's words where `Red` is `Lazy`, and by residue and range on AArch64.
  - **The x86-64 build under Rosetta runs Metal, and there the device leaves the CPU's words exactly**, lazy excess included. So open item 4 is not needed on this machine.
  - The CPU's reference convolution runs without the fused load, which leaves 0 where the plain path leaves p.
- **Products** against schoolbook, against the CPU's limbs to 2^18 limbs, and the all-ones products at the switch from five primes to six.
- **The way back to the CPU**, by a forced decline.
- **Faults put in on purpose.** A twiddle index without its i q term failed on residues, and a backward difference reaching 6p failed on its range.

**Measured on the M1 (its GPU through Metal), 2026-11-26.**

A product of two operands, one CPU thread beside it, by `profile_one`'s least of samples:

| Limbs an operand | Device | CPU, one thread | Device / CPU |
|---|---|---|---|
| 4,096 | 1.58 ms | 0.20 ms | 7.84 |
| 16,384 | 2.10 ms | 0.90 ms | 2.34 |
| 65,536 | 5.40 ms | 4.01 ms | 1.35 |
| 262,144 | 19.9 ms | 18.3 ms | 1.09 |
| 1,048,576 | 87.0 ms | 88.2 ms | 0.99 |
| 2,097,152 | 201 ms | 210 ms | 0.96 |

The tuner's `--only device` section (`.prof-opt/2026-11-26-gpu/raw/tune_device.txt`), on pairs timed in turn:

- **Four layers a pass**, at both widths. Three layers are 5% slower, two are 19 to 23% slower, and one was 1.7 times as slow by hand.
- **Workgroups of 256 are kept.** 32, 64 and 128 read within the noise of it.
- **Against one thread, the device wins from products of about 1.5 million limbs an operand.** Its crossover is `device_from` = 3,145,727 coefficients.
  - From 1,572,864 limbs to 4,194,304 it is 5 to 15% faster.
  - From 786,432 to 1,048,576 it is level.
  - Under 524,288 it is 2 to 11% slower.
- **Against the pool of eight threads it never wins.** It takes 1.94 times the CPU's time at 3,145,728 limbs and 2.58 times at 4,194,304.

**Where the time goes, at 2^21 limbs.**

- The device's own work is 184 ms of the 201.
- The host's planning and the limbs' upload take 10.7 ms, and reading the limbs back takes 7.3 ms.
- So unified memory makes the transfers small, and the kernels are what to speed up. A pass waits on memory:
  - A transform of 2^22 points is six passes.
  - Each pass is a trip over the points and about as much again of twiddles.
  - Fifteen transforms are some 6 GB through a memory of about 60 GB/s.

**What would make it faster, in the order to try:** this list was taken up by 3.10, which found a larger cause first.

1. **The tile form of 5.3, in workgroup memory.** A transform becomes two or three trips over its points, not six. Built in 3.10.
2. **Twiddles made on the way, or a smaller table** (open item 13). Half of a pass's traffic is its table.
3. **`SHADER_INT64`** (open item 3). Metal has it, and a high half would be one multiply where it is four. Built in 3.10.
4. **The fused load.**

### 3.10 The profiling pass (2026-11-27)

A pass over 3.9's build (`.prof-opt/2026-11-27-gpu/`: `report.md` is the evidence and the candidates, `results.md` each change measured). Each dispatch was timed by itself by wgpu's timestamps. Apple GPUs give them only at a pass's ends, and run independent passes at once, so each dispatch was submitted alone. Four changes were made, in this order, and each was measured against the build before it.

**1. No loop in the core's passes or the CRT: 1.77 to 2.58 times as fast.**

- **The cause.** naga (wgpu's shader translator) gives every loop a 64-bit counter. That is wgpu's runtime check against a loop that never ends (`force_loop_bounding`). With it, Metal keeps the loops of 3.3's passes, and so the `array<u32, 16>` they index stays in memory, not registers.
- **The evidence.** A 4-layer pass took 1.56 ms at 2^22 points whatever its twiddles, 0.57 ms plus 0.25 ms a layer: the arithmetic was not hidden under the memory.
- **The change.** `gpu.rs` writes the passes and the CRT out with no loop, the same butterflies in the same order, for each pipeline (`core_kernel`, `crt_kernel`).
  - The device's work for a product of 2^21 limbs went from 172.6 to 88.7 ms.
  - A 4-layer pass went from 1.67 to 0.71 ms, and the CRT from 14.4 to 3.0 ms.
- **What it did not take.** Turning the counter off (`create_shader_module_trusted`, `unsafe`) reached 125 ms. The bounds checks cost 1.6% before the change and nothing after it.

**2. The limbs out mapped where the CRT writes them: 1.03 to 1.08 times.**

- On a GPU that shares the host's memory (an integrated GPU, which wgpu takes from Metal's `hasUnifiedMemory`), the device is made with `MAPPABLE_PRIMARY_BUFFERS`.
- The output buffer is then `STORAGE | MAP_READ`, and the host maps it in place. There is no 96 MB copy at 2^21 limbs, and no staging buffer.
- A discrete GPU keeps the copy.

**3. The core in tiles of workgroup memory, with 64-bit products: 1.30 to 1.36 times from 2^20 limbs.**

- **What the first change left.** The device then waited on memory. Every core pass ran at 60 to 63 GB/s, about 90% of the bus: 0.53 to 0.56 ms for 32 MB. So the gain was in fewer trips.
- **The tile.** A workgroup's tile is the points its threads hold, `device_group` times 2^`device_layers`, in workgroup memory. The threads exchange it every `device_layers` layers, with one barrier a phase.
  - A word of padding every 32 lets the threads of a narrow phase, which read words 2^`device_layers` apart, meet distinct banks.
- **The passes** (`schedule`):
  - Every pass but the last strides over at least `device_columns` adjacent columns, so a row's reads are whole cache lines. It takes up to the tile's layers less their log.
  - The last pass is contiguous and takes up to all of the tile's layers.
  - The fewest such passes, the layers spread as evenly as the caps let.
  - A core smaller than a tile keeps the register passes.
- **The words are the same,** because the butterflies are the same, in the same order.
- **64-bit products.**
  - A tile pass does 6 to 10 layers of arithmetic, which then weighs more than its memory. A 4-layer pass's arithmetic alone was 0.30 ms with 16-bit products and 0.20 ms with 64-bit ones.
  - So `mul32` is one 64-bit product where the device has `SHADER_INT64` and `device_int64` asks, and otherwise the four 16-bit products (`mul32_halves`).
  - Before the tiles the 64-bit form changed nothing (0.998 to 1.001), since the passes waited on memory. After them it is worth 11 to 13%.
- **Modules.** Each pipeline has a module of its own: `gpu.wgsl`, its `mul32`, and its kernel.

**4. Retuned** (the tuner's `--only device`, which now sweeps all four shape fields; `raw/tune_device.txt`):

- `device_layers` 3, tiles of 2,048 points. Four were 9 to 12% slower over products of 65,536 to 2^20 limbs.
- `device_group` 256. 64 and 128 were 5 to 9% slower.
- `device_columns` 32. 16 and 64 were within the band.
- `device_int64` 1.

**Measured on the M1, start against end, paired:**

| Limbs an operand | 3.9's build | Now | Speedup |
|---|---|---|---|
| 4,096 | 1.46 ms | 0.57 ms | 2.26x |
| 16,384 | 2.09 ms | 0.74 ms | 2.69x |
| 65,536 | 5.37 ms | 1.57 ms | 3.01x |
| 262,144 | 19.8 ms | 6.25 ms | 3.19x |
| 1,048,576 | 86.4 ms | 28.1 ms | 3.12x |
| 1,572,864 | 131 ms | 53.4 ms | 2.46x |
| 2,097,152 | 193 ms | 79.2 ms | 2.44x |

The geometric mean is 2.7x.

**Against the CPU**, least of samples. The eight threads are the eight-thread preset, every call on the pool:

| Limbs an operand | Device | CPU, one thread | CPU, eight threads | Device / one | Device / eight |
|---|---|---|---|---|---|
| 4,096 | 0.57 ms | 0.20 ms | 0.11 ms | 2.82 | 5.19 |
| 16,384 | 0.74 ms | 0.89 ms | 0.31 ms | 0.83 | 2.38 |
| 65,536 | 1.57 ms | 4.02 ms | 1.09 ms | 0.39 | 1.44 |
| 262,144 | 6.25 ms | 18.4 ms | 5.85 ms | 0.34 | 1.07 |
| 1,048,576 | 28.1 ms | 85.5 ms | 31.7 ms | 0.33 | 0.89 |
| 1,572,864 | 53.4 ms | 141 ms | 54.9 ms | 0.38 | 0.97 |
| 2,097,152 | 79.2 ms | 203 ms | 84.3 ms | 0.39 | 0.94 |

- **Against one thread** the tuner's crossover is `device_from` = 65,535 coefficients, operands of 32,768 limbs. It was 3,145,727.
  - At 32,768 limbs the device takes 10% less time, and at 65,536 31% less.
  - From 262,144 to 4M limbs it takes 47 to 63% less.
  - At 24,576 limbs it is 17.5% slower.
- **Against eight threads the device is about level**, where it was twice as slow.
  - The least of samples puts it 3 to 11% ahead from 2^20 limbs.
  - The tuner, which reads a call's typical time, puts it from 12% ahead to 22% behind a step, and keeps `device_from` at never.
- **No preset sends a product to the device**, as before.

**Where the time goes now, at 2^21 limbs.** The device's dispatches add to 67.5 ms of the product's 79 ms (`raw/steps_final_2p21_by_kind.txt`).

| What | Share | Notes |
|---|---|---|
| Core passes | 52% | 36 passes, where there were 81 |
| ↳ the first pass of each transform | 13% | about 1.15 ms each, against 0.55 to 0.60 for the others: it reads its twiddles beside its points |
| Radix-3 stages | 28% | three of the five primes run 9·2^19 points |
| Loads | 9% | |
| Pointwise products | 6.8% | |
| CRT | 4.5% | |

**What would make it faster now, in the order to try** (the report's O3 to O6, which were not taken): all four were built in 3.11.

1. **A size's outer stages in one trip** (radix 9, 15, 27, as the 60-bit tier's `trip9`).
2. **The pointwise product in the same kernel as the last forward and first backward passes.**
3. **The limbs loaded by the first pass.**
4. **Both operands' forward passes in one dispatch,** each twiddle read once.
5. **The first pass's twiddles made on the way** (open item 13).

### 3.11 The second round (2026-11-27)

The four candidates 3.10 left, in the order of their expected gain where they overlap. Each was measured against the build before it and kept only where it measured faster. All four were (`.prof-opt/2026-11-27-gpu/results.md`).

| Change | What it does | Measured |
|---|---|---|
| **The pointwise product fused** (`tile_mul_kernel`) | The core's last forward pass on y's tile and x's, the product in the registers the last phase leaves, and the same layers backward on x, in one kernel. The forward run's last phase and the backward run's first hold the same points in the same registers. | 1.10 to 1.12x from 2^20 limbs, 1.02 to 1.06x under |
| **The outer stages in one trip** (`trip_kernel`) | Thread j holds the odd points j + m n/odd and runs every outer stage on them, each stage's table bound beside the points. It is used for 9, 15 and 27 times a power of two (and, since the clean-up that followed, for one stage too: the stage passes it did the work of are gone). | 1.04 to 1.19x where it applies (all five primes at 9·2^18 from operands of 1,052,672 limbs: 1.19x); level elsewhere |
| **The limbs loaded by the first pass** (`load_slot`) | The trip loads where a size has outer stages, including 3 and 5 as a trip of one stage. For a power of two, the first strided tile pass loads. Only a core of a tile or less keeps a load pass. | 1.10 to 1.11x from 786,432 limbs, 1.04 to 1.06x under |
| **Both operands' forward passes paired** (`forward_pair`, `tile_runs`) | A product's forward tile passes, and its trips up to an odd part of 15, hold both operands, each in its own tile, and read a butterfly's twiddle once for the two. 27's trips stay single, because twice 27 points would pass the registers. | 1.04 to 1.09x from 65,536 limbs, level under |

Each is the same steps on the same words, held by the device tests and by `==` under Rosetta. Each test was also given a fault on purpose, and two or three tests failed for each.

**The tuner again** (`raw/tune_device_round2.txt`):

- **Every shape field is kept.** Four layers in registers are now 60 to 65% slower, and 16-bit products 19 to 24% slower.
- **Against one thread** the crossover is `device_from` = 49,151 (operands of 24,576 limbs: 11.6% faster there, 34% faster at 65,536). From 262,144 limbs the device takes a quarter to a half of the CPU's time.
- **Against eight threads the device now wins**: `device_from` = 786,431, operands of 393,216 limbs. It takes 13 to 35% less time from there to 4M limbs, and is 10 to 12% slower at 196,608 to 262,144.
- **Still no preset sends a product to the device.** That was the user's choice of 2026-11-26, made when the device never won against eight threads.

**Measured on the M1, paired, least of samples:**

| Limbs an operand | 3.9's build | 3.10's | Now | Now / 3.9 |
|---|---|---|---|---|
| 4,096 | 1.43 ms | 0.57 ms | 0.54 ms | 2.56x |
| 16,384 | 2.09 ms | 0.97 ms | 0.63 ms | 2.82x |
| 65,536 | 5.36 ms | 1.81 ms | 1.46 ms | 3.44x |
| 262,144 | 19.9 ms | 6.27 ms | 5.11 ms | 3.88x |
| 1,048,576 | 87.3 ms | 27.9 ms | 21.5 ms | 4.11x |
| 1,572,864 | 131 ms | 53.4 ms | 40.1 ms | 3.25x |
| 2,097,152 | 191 ms | 78.4 ms | 52.4 ms | 3.62x |

The geometric mean over 3.9's build is 3.34x. Against 3.10's it is 1.32x, over the nine sizes of `raw/round2_o8_vs_o5.txt`.

**Against the CPU**, least of samples, the CPU's figures as in 3.10:

| Limbs an operand | Device | Device / one thread | Device / eight threads |
|---|---|---|---|
| 4,096 | 0.54 ms | 2.67 | 4.90 |
| 16,384 | 0.63 ms | 0.70 | 2.02 |
| 65,536 | 1.46 ms | 0.36 | 1.34 |
| 262,144 | 5.11 ms | 0.28 | 0.87 |
| 1,048,576 | 21.5 ms | 0.25 | 0.68 |
| 1,572,864 | 40.1 ms | 0.28 | 0.73 |
| 2,097,152 | 52.4 ms | 0.26 | 0.62 |

**Where the time goes now, at 2^21 limbs.** The dispatches are 42.6 ms of the product's 52.4 ms, in 32 dispatches, where there were 79 (`raw/steps_final2_2p21_by_kind.txt`).

| What | Share | Notes |
|---|---|---|
| Paired forward passes | 48% | the first core pass after the trip and the loading strided pass at about 1.85 ms for two operands, against a 1.16 ms floor |
| Backward passes | 29% | the first backward core pass of each transform reads its twiddles at about 1.19 ms, against 0.58 |
| Fused product passes | 16% | 1.53 ms at 2^22, bound by their arithmetic |
| CRT | 7% | |

Outside the dispatches, about 10 ms is the host's: writing the limbs (about 4 ms), encoding, and reading the limbs back (3.6 ms). That is now a fifth of the product.

**What would make it faster now, in the order to try:**

1. **The host's part**, which is a fifth of the product:
   - the operands written straight into mapped storage buffers on shared memory, which wgpu's write path copies twice;
   - the readback cut into pieces that overlap the device's work.
2. **The twiddles of the first backward pass and of the first forward pass after a trip**, made on the way or read for both transforms of a prime at once (open item 13).
3. **The CRT,** limited by its arithmetic: 3 ms a product at 2^21.

## 4. The 60-bit tier on the GPU

The primes, the lazy schedule and the CPU form are in `ntt-60bit.md`. `mul32` and `adc` are in 2.2.

### 4.1 Emulating 64-bit arithmetic

A value is a `vec2<u32>` holding (lo, hi).

```wgsl
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + u32(lo < a.x));
}

fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec3<u32> {
    let lo = a.x - b.x;
    let h = a.y - b.y;
    let bw = u32(a.x < b.x);
    return vec3<u32>(lo, h - bw, u32(a.y < b.y) | u32(h < bw));
}

fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let ll = mul32(a.x, b.x); let lh = mul32(a.x, b.y);
    let hl = mul32(a.y, b.x); let hh = mul32(a.y, b.y);
    var s = adc(ll.y, lh.x, 0u); var c = s.y;
    s = adc(s.x, hl.x, 0u); c += s.y;
    let t1 = s.x;
    s = adc(lh.y, hl.y, c); c = s.y;
    s = adc(s.x, hh.x, 0u); c += s.y;
    return vec4<u32>(ll.x, t1, s.x, hh.y + c);
}
```

A 64x64 to 128 product is four `mul32` calls, each four native 16x16 multiplies.

### 4.2 Montgomery reduction with the p = 1 mod 2^32 shortcut

Word-serial Montgomery with 32-bit words needs, per word, `m = t0 * (-p^-1 mod 2^32)` and then `t += m * p`.

Because every prime here is 1 mod 2^32:

- p in 32-bit words is (1, ph),
- `-p^-1 mod 2^32` is -1, so `m = -t0`: a negation, no multiply,
- `m * p = m + (m * ph) << 32`: one 32x32 product,
- `t0 + m` is exactly 2^32 (or 0 when t0 is 0), so the low word cancels with a known carry.

```wgsl
fn redc(t: vec4<u32>, ph: u32) -> vec2<u32> {
    var q = mul32(0u - t.x, ph);
    var s = adc(t.y, q.x, u32(t.x != 0u));
    let u1 = s.x;
    s = adc(t.z, q.y, s.y);
    let u2 = s.x;
    let u3 = t.w + s.y;
    q = mul32(0u - u1, ph);
    s = adc(u2, q.x, u32(u1 != 0u));
    let r0 = s.x;
    s = adc(u3, q.y, s.y);
    return vec2<u32>(r0, s.x);
}

fn mont_mul(a: vec2<u32>, b: vec2<u32>, ph: u32) -> vec2<u32> {
    return redc(mul64(a, b), ph);
}
```

- Two rounds divide by 2^64. The result is below `a*b/2^64 + p`, so below 2p for any a below 2^64 and b below p. That is the same lazy contract as the CPU `mont_mul_lazy` (`ntt-60bit.md` section 4).
- With p below 2^60 the intermediate after round one is below 2^93 and fits three words, and the final value is below 2^61, so the dropped carries are safe by this argument. Still test it exhaustively at the boundaries. In the emulation of the status line it held, for the three primes, at the boundary values and about a million random pairs a prime.

Cost per modmul:

| | 32x32 products | Native multiplies |
|---|---|---|
| These primes | 6 | 24 |
| General 64-bit prime | 8 + 2 low | ~34 |
| Goldilocks (rejected) | 4 | 16 |

### 4.3 Butterflies on the GPU

The lazy schedule from `ntt-60bit.md` section 5 carries over unchanged: add with `add64`, subtract as `a + k*p - b`, conditional subtract with `sub64` and a select on the borrow. Each conditional subtract is 6-8 native operations here, so removing them matters more than on the CPU.

### 4.4 Kernel structure

The shape of 2.3, with this tier's particulars:

- Radix 16 lines up with the four-layer correction interval.
- Twiddles in Montgomery form.

### 4.5 Memory

For operands of S bytes each, one residue array (length 2S/8 elements of 8 bytes) is 2*S, and both operands for one prime take 4*S.

| Mode | Peak VRAM | Largest operand on a 24 GB card |
|---|---|---|
| All three primes resident | 12 * S | about 2 GB |
| One prime at a time | 4 * S | about 6 GB |
| Six-step out-of-core | chosen batch size | limited by host RAM or disk |

This tier starts at 32 MB operands, where a residue array is already 64 MB, and the limits of 2.4 are a few hundred MB by default and often 2-4 GB at most. So a transform must be able to span several buffers from the first version.

### 4.6 Out-of-core: six-step

A contiguous chunk cannot be transformed on its own in the early stages, because each butterfly pairs elements half a transform apart. Bailey's six-step restructures the transform so every element crosses the bus twice.

Treat the length-L array as an R x C matrix, L = R * C:

1. Column pass: a length-R transform down every column. The host gathers a batch of columns into a contiguous buffer, uploads, the GPU transforms the batch, the host scatters the results.
2. Twiddle scaling: multiply element (r, c) by w^(r*c). Fold into either pass on the device.
3. Row pass: each row is a contiguous length-C transform. Upload batches of rows, transform, download.

Notes:

- Works for lengths up to roughly M^2 for M elements of VRAM.
- Put the factors of 3 and 5 in R, so the row pass is pure radix 2.
- The column gather is strided and cache-hostile on the host. Use a blocked transpose.
- Double-buffer so the upload of batch k+1 overlaps the compute of batch k.
- A multiplication is three transforms per prime, each two passes, each an upload and a download. On a discrete GPU the transfer can exceed compute time. On unified memory it is free.
- The pointwise multiply is elementwise and streams in chunks with no structure.

### 4.7 Terabyte scale

- Arithmetic is fine: 2^37 limbs against a limit near 2^51, transform length 2^38 against 2^48.
- Each residue array is 2 TB, six of them for the two operands across three primes. The host side is disk-backed, and the six-step passes become sequential disk streams feeding the GPU.
- The same design also works CPU-only at that scale.

## 5. CUDA

Status (2026-11-25): a plan, as the rest is, and nothing of it has run on an NVIDIA device. No machine this crate is developed on has one (no Mac has had CUDA since toolkit 10.2), so this backend is written here and run on a rented server (5.8). What could be checked without a device was, on the M1:

- **The C of 5.2 and 5.3 ran as host code.** Every function against the crate's formulas in exact integers, at boundary values and a million random ones a prime, for the eight pool primes and the three 60-bit ones. The kernels' bodies a thread at a time: forward against the sums a transform stands for at 2 to 2,048 points, in passes of one to four layers (every grouping gave the same words); backward after forward against n x[-j]; a whole convolution (the negated load, two forwards, the pointwise product, backward) against the cyclic sum; and the 60-bit two-layer pass down a whole transform to 1,024 points. Seven faults were put in on purpose and the check found six. The seventh, a multiply by the table's 1 where the unit layer folds, moves a word by a multiple of p and changes no residue: only the comparison with the CPU's own words sees it (5.7).
- **The same source compiled to PTX**, with clang 22's NVPTX backend and no CUDA headers (`-x cuda --cuda-device-only -nocudainc -nocudalib`): twelve kernels, each with its points in registers. That is not NVIDIA's compiler, which has not seen the source.
- **The host's side builds and runs with no CUDA present.** A scratch program on `cudarc` 0.19.10 (a context, NVRTC's compile of the embedded source, a launch, the download held to the host's words) builds for AArch64 and x86-64 with no toolkit installed. Run here it reports that there is no CUDA and stops.

### 5.1 Why a second backend

wgpu reaches an NVIDIA card through Vulkan, so CUDA is not what makes one usable. What it adds:

- **The device's own integers.** u32 and u64 with the high half of a product (`__umulhi`, `__umul64hi`), and no feature to ask an adapter for. The 30-bit tier's products are the right-hand column of 3.2's table, and the 60-bit tier can run the CPU's arithmetic on the CPU's tables (5.2).
- **No limit on a buffer.** An allocation is as large as the card's free memory, and a kernel's arguments are plain pointers, as many as it needs. 2.4's limits do not apply, nor 3.5's bindings, nor the transform across several buffers that 4.5 needs from its first version.
- **The transfers in the host's hands.** Page-locked buffers, and copies queued on a stream beside the launches. On a discrete card the transfers are of the same order as the compute (5.4).
- **It is where the large cards are.** A rented server is an NVIDIA card on NVIDIA's driver, often headless in a container, where Vulkan may not be set up.

What it costs is a second source of the kernels: CUDA C beside WGSL, with nothing to hold one to the other but the CPU form each is tested against. The host's side is shared: the plan, the sizes, the tables and the order they are uploaded in, the CRT's constants, the tests' ground truths.

### 5.2 Arithmetic

One header, in C the host's compiler takes too, which is what 5.7's first two steps rest on. It names no header, and of CUDA only the two high halves and the mark on a device's function:

```c
typedef unsigned int u32;
typedef unsigned long long u64;

#if defined(__CUDACC__) && !defined(__clang__)
// nvcc and NVRTC: the device's own high halves.
#define DEV __device__ __forceinline__
#define mulhi32(a, b) __umulhi(a, b)
#define mulhi64(a, b) __umul64hi(a, b)
#else
// The host's compiler, and clang's NVPTX backend with no CUDA headers.
#if defined(__CUDA__)
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define DEV __device__ inline __attribute__((always_inline))
#else
#define DEV static inline
#endif
#define mulhi32(a, b) ((u32)(((u64)(a) * (b)) >> 32))
#define mulhi64(a, b) ((u64)(((unsigned __int128)(a) * (b)) >> 64))
#endif

// The 30-bit tier: `field.rs` under the `Lazy` policy, step for step.

// w x mod p in [0, 2p), for any x. wp = floor(w 2^32 / p).
DEV u32 mul_shoup(u32 x, u32 w, u32 wp, u32 p) { return w * x - mulhi32(x, wp) * p; }

// Wide to narrow.
DEV u32 fold(u32 x, u32 p2) {
    u32 y = x - p2;
    return x < y ? x : y;
}

// Forward: (x, y) -> (x + y, (x - y) w), narrow to narrow.
DEV void gs(u32 &x, u32 &y, u32 w, u32 wp, u32 p) {
    u32 p2 = 2 * p, s = fold(x + y, p2);
    y = mul_shoup(x + p2 - y, w, wp, p);
    x = s;
}

// Backward: (x, y) -> (x + y w, x - y w), wide to wide.
DEV void ct(u32 &x, u32 &y, u32 w, u32 wp, u32 p) {
    u32 p2 = 2 * p, a = fold(x, p2), b = mul_shoup(y, w, wp, p);
    x = a + b;
    y = a + p2 - b;
}

// a b / 2^32 mod p in (0, 2p), for a and b under 2p. pinv is p's inverse mod 2^32.
DEV u32 mont_mul_lazy(u32 a, u32 b, u32 p, u32 pinv) {
    u64 t = (u64)a * b;
    return (u32)(t >> 32) - mulhi32((u32)t * pinv, p) + p;
}

// The 60-bit tier: `mul_shoup64`, `under` and `point_on` (with the conditional subtracts).

// x w mod p in [0, 2p), for any x. wq = floor(w 2^64 / p).
DEV u64 mul_shoup64(u64 x, u64 w, u64 wq, u64 p) { return x * w - mulhi64(x, wq) * p; }

// x under 2 kp, brought under kp.
DEV u64 under(u64 x, u64 kp) {
    u64 y = x - kp;
    return x < y ? x : y;
}

// a b / 2^64 mod p under 3p, for a and b under 16p. pinv is p's inverse mod 2^64.
DEV u64 point64(u64 a, u64 b, u64 p, u64 pinv) {
    b = under(under(under(b, 8 * p), 4 * p), 2 * p);
    return mulhi64(a, b) - mulhi64(a * b * pinv, p) + p;
}
```

Beside these the header has the unit layer's two butterflies (a `fold` for the multiply, as 3.2 says), `load_residue`, and `pass4_fwd`, which is `Pass4Fwd::each` of `transform.rs` with a word for a vector.

- **The 30-bit tier's arithmetic is 3.2's** with the high half native: three multiplies a twiddle product and three a pointwise product, and no `mulhi_p`.
- **The 60-bit tier's is the CPU's as built** (`ntt-60bit.md` 11.1), not 4.2's. A root is a plain residue with its second word, so the device reads the host's tables as they are, on every host (that tier has no policy to differ by), and every butterfly of `transform.rs` ports a step at a time.
- **Whether that is the cheapest on a card is not known.** `mul_shoup64` is three multiply instructions in the PTX clang emits (two low halves and a `mul.hi.u64`). What the machine does with a 64-bit one is the card's: on Maxwell and Pascal cards the multiplier took 16-bit operands (a thread on NVIDIA's developer forum, 2017), and nothing read for this section says what later ones have. If a 64-bit product is made of 32 by 32 ones, which is how 4.2 counts, the count turns over:

| | Multiply instructions in that PTX | As 32 by 32 products |
|---|---|---|
| 30-bit: a twiddle product, the pointwise product | 3 | 3 |
| 60-bit: `mul_shoup64` | 3 | 10, or 8 with q p written as q + (q ph) 2^32 |
| 60-bit: `point64` | 4 | 11 to 14 |
| 60-bit: 4.2's `mont_mul`, for either | by 32-bit words | 6 |

- **So 4.2's product stays a candidate**, for the reason the primes are 1 mod 2^32. It has `mul_shoup64`'s contract (any x and a root under p, into [0, 2p)), so the lazy schedule is the same under it, and its root is one word in Montgomery form: half the tables' memory and half their traffic, on a device whose passes wait on memory (5.3). Against it: the device then builds its own tables. The butterflies are written over one `mul(x, root)`, as the CPU's are over `shoup_on`, Shoup's goes in first because nothing about it is new, and which stays is settled on the card (5.8).

### 5.3 Passes

**A pass is a launch**: a grid of thread blocks, a thread a group of points, the thread's index saying which. 3.3's passes carry over as they are. A radix stage is one launch with a thread a butterfly, the core is four layers a launch in registers, every block at once, each prime at its own length, about a hundred launches for a product at the top of the tier. They are queued on one stream without waiting, and the host waits once, at the download.

```c
// L layers of the 30-bit core forward, of half-sizes q 2^(L-1) down to q = 2^lq, on group g: the
// 2^L points j + i q of a block of q 2^L, held in registers from one read to one write.
template <int L> DEV void core_fwd32(u64 g, u32 *x, const u32 *w, const u32 *wp, u32 p, u32 lq) {
    u64 q = 1ull << lq, j = g & (q - 1);
    u32 *at = x + ((g >> lq) << (lq + L)) + j;
    u32 v[1 << L];
    for (int i = 0; i < 1 << L; i++) v[i] = at[i * q];
    for (int s = 1 << (L - 1); s > 0; s >>= 1) {
        // Half-size s q: the twiddle of the pair i of a block is at [s q + j + i q].
        const u32 *tw = w + s * q + j, *tp = wp + s * q + j;
        for (int b = 0; b < 1 << L; b += 2 * s)
            for (int i = 0; i < s; i++)
                if (s * q == 1) gs_unit(v[b + i], v[b + i + s], p);
                else gs(v[b + i], v[b + i + s], tw[i * q], tp[i * q], p);
    }
    for (int i = 0; i < 1 << L; i++) at[i * q] = v[i];
}

// A pass is one launch: a thread a group, n >> L groups.
extern "C" __global__ void core_fwd32_4(u32 *x, const u32 *w, const u32 *wp, u32 p, u32 lq, u64 groups) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) core_fwd32<4>(g, x, w, wp, p, lq);
}
```

- **The count of layers is the kernel's type**, a kernel each for one to four. As a template's argument the loops unroll and the sixteen points stay in registers (the PTX has no local memory in any of the twelve).
- **A grid is a whole number of thread blocks**, so every kernel tests its index against the count.
- **Neighbouring threads take neighbouring j**, so a warp's reads of each of its sixteen streams are words that lie in turn.
- **The body is a function of the group's index**, with the launch a wrapper of three lines. That is what the host runs a thread at a time (5.7). Under clang the wrapper took the thread's place from the backend's registers; the form above is NVIDIA's and no compiler here has seen it.

**What is known of the shape.** Kim, Jung, Park and Ahn (IISWC 2020, arXiv 2012.01968) measured an NTT on one card (a Titan V) with 64-bit words, primes between 2^59 and 2^60 as tier 2's are, 2^14 to 2^17 points, and many primes at once. What they report:

- The transform is bound by the card's memory bandwidth, not by its arithmetic. Word size was worth about 5% once it was.
- Of the forms that hold a group in registers, radix 16 was the fastest: 2.41 times radix 2. Radix 32 read less and ran slower, with fewer threads resident for its registers.
- A form that holds a thread block's points in shared memory, with a barrier between layers, read the buffer from global memory twice for a whole transform, and with twiddles made on the way was 3.8 to 4.7 times radix 2.

**So the second form of a pass is the crate's own tile.** `tiles64` is there because a pooled pass on the CPU waits on memory and not on arithmetic (`ntt-60bit.md` 11.7), which is what the paper found of a card. A thread block takes a tile into its shared memory (48 KB a block without asking for more; 4,096 of the pool's points are 16 KB, 2,048 60-bit ones the same), runs every layer that fits with a barrier between them, and writes it back once. For the layers whose blocks fit a tile, that is a leaf: a run of the buffer. For the wide ones a tile is the same run of every leg, as in `tiles64`. A transform of 2^23 points is then two or three trips over its buffer for six. It is built after the register form and held to it with `==`, as a vector form is to one lane: regrouping the layers changes no value.

**The 60-bit tier's passes are `transform.rs`'s**: a root a block, not a butterfly.

- A two-layer pass is a launch, a thread a point of a quarter, the block's three roots read once a thread (`pass4_fwd` above, which the host check ran down a whole transform). Four layers a thread is `double64`'s grouping, sixteen points on fifteen roots.
- A wide layer's blocks are few and long, so a warp reads the same roots. A narrow one's roots lie in order beside their blocks, as `leaf_pass` walks them.
- The host works out where the passes fold (`grows`) and hands each launch its answer.
- The forms with no product for a root of one (`Pass4FwdUnit`, the trip of three layers) are the same saving here and come later. The general pass on a root of one gives the same residues.
- An outer stage's constants (`W15`, `W9`, `K5`) are a small buffer a prime.
- **Its lazy words are not held to the CPU's.** A tuning changes them on the CPU too (where a pass folds, how a top is taken). Residues and limbs are what the device is held to (5.7).

### 5.4 Memory and transfers

The 30-bit tier is 3.6's table as it stands: 1 GiB at the most, on any card. The 60-bit tier's, for operands of S bytes each (S / 4 points of 8 bytes):

| | Size |
|---|---|
| Both operands' limbs | 2 * S |
| A prime's two residue arrays | 4 * S |
| A prime's tables, two words a root | 4 * S |
| The output, three limbs a coefficient | 6 * S |
| All three primes resident | 32 * S |
| One prime at a time, the earlier primes' results kept | 14 * S |

- 4.5's figures (12 * S and 4 * S) count the residue arrays alone, and were written when a root was one word.
- The largest operand is then about 0.5 GB with every prime resident and 1.1 GB a prime at a time on a 16 GB card, 0.75 and 1.7 GB on 24 GB, 2.5 and 5.7 GB on 80 GB.
- Where the tier begins (operands of 32 to 64 MB) everything is resident on any card. So the build order's transforms across several buffers are wgpu's alone, and CUDA goes from a prime at a time to the six-step (4.6).
- Tables of one word (5.2's Montgomery roots) make those 26 * S and 12 * S. The smaller table of `ntt-60bit.md` 11.4 (a leaf's root times a small table's entry) takes the tables out of the count nearly whole: 20 * S and 10 * S. On the CPU it was a memory measure and not a speed one; here memory is what bounds the operand.

**The bus.** At the top of the 30-bit tier a product uploads 64 MiB of limbs and downloads 192 MiB, three limbs a coefficient.

- That is 17 ms at PCIe 3.0's nominal rate on sixteen lanes (15.75 GB/s) and 8.5 ms at 4.0's, at best, and three quarters of it is the download.
- A pass over a residue array there reads and writes 64 MiB and reads up to as much again of twiddles, and a product is about a hundred passes: some 10 GiB through the card's memory, which at the few hundred GB/s to a terabyte a second of a card's data sheet is 10 to 40 ms if the passes are bound by memory, as the paper's were.
- So the transfers are of the same order as the compute. Both figures are estimates, and 2.1's "negligible" was against the CPU's time, not the device's. Measure them apart (5.8).
- **Page-locked memory.** A copy from ordinary memory goes through the driver's own page-locked staging. From a page-locked buffer it goes straight and can be queued on the stream with the launches. The caller's limbs are ordinary memory, so the choice is a copy into the crate's page-locked staging first, or the driver's. Not known which is faster; the staging is kept for the process either way.

### 5.5 The CRT, and where a product ends

- **The CRT is one launch**, a thread a coefficient. The pool's digits are `digits` in `crt.rs` as 3.5 has them, and the limbs are `assemble_wide`'s, not `assemble_words`': the device has 64-bit words and the high half of their product. The 60-bit tier's is `ScaledCrt64`'s `digits` and `assemble`.
- **Five or six residue arrays and three limb arrays are eight or nine pointers**, arguments of the kernel. The constants (`CRT32::scaled`'s, `CRT64.scaled`'s) are a small buffer.
- **The download is the largest transfer** (5.4), which bears on open item 2. Beside its two ways there is a third: the device adds the three arrays at their places (limb j is `lo[j] + mid[j - 1] + hi[j - 2]`) and downloads each sum's low word and its carry, which is 0, 1 or 2. That is 8 bytes and two bits a coefficient for 24, with no scan on the device, and it leaves the host one linear pass. It is another contract than three limbs a coefficient, so it is BigBits' to ask for.

### 5.6 In the crate

- **A feature of its own, `cuda`**, beside wgpu's. It adds `cudarc` (the driver's API and NVRTC, loaded at run time) and through it `libloading`. Loaded at run time, the libraries are not needed to build: `CUDARC_CUDA_VERSION=13000 cargo check --features cuda` is the M1's check, and on a machine with the toolkit the bindings take the version they find.
- **The kernels are source in the crate, compiled where they run.** `src/cuda/` holds the header and a file a tier, taken in with `include_str!`. NVRTC compiles them at the first product, for the card the context finds, and the module is kept for the process as a prime's tables are. NVRTC comes with the toolkit and not with the driver, so a machine that runs the backend has the toolkit's libraries.
- **No CUDA is not an error.** `cudarc` panics when a library it loads is not there, so the crate asks first (`is_culib_present`, for the driver's and for NVRTC's) and then for a device. Where any is missing there is no device and a product runs on the CPU.
- **One device state for the process**, as the caches are: the context, the module, each prime's tables as far as a product has needed (a longer core table replaces a shorter one, which is its front), the product's buffers as large as any has needed (an allocation is slow, so they are kept), and the staging. It is behind a lock: one product on the device at a time.
- **The way in is `ntt_product`.** It is the one call that takes a product whole, which 3.7 asks for and was written before there was one, and `plan` already picks a tier by a field of the tuning. The device is a third way, by a field of its own (`device_from`, say: the coefficients from which a product goes to the device, `usize::MAX` in every preset until a card has been measured). A caller who does not ask gets what it has now. On the device the pool's tier runs wherever it has sizes (3.1) and the 60-bit tier past them, until a card says otherwise.
- **A device's failure is not the product's.** No device, no memory for this product, an error from the driver: the product runs on the CPU, in the scratch it was given (`ntt_product_scratch_len` stays the CPU's). Every way gives the same limbs, so `test_any_tuning_gives_the_same_results` holds with the new field among its `ends`.
- **Nothing of it goes to the pool.** The host's work in a device's product is queuing launches and waiting, which `placed` has nothing to split.
- **What it reads of the crate**, from inside it: for the pool's tier what 3.4, 3.5 and 3.7 list, with Shoup's second words as the cache has them on an x86-64 host and built by `factors_on` on an AArch64 one. For the 60-bit tier `dyn_ntt_table64`'s cores, two words a root, and `CRT64.scaled`'s constants, both as they are on every host.

### 5.7 Tests

Three steps, the first two on the M1, so that a rented hour is spent on what only a device can answer.

1. **The kernels' bodies on the host.** The source compiled for the host and run a thread at a time, through a build script and `cc` behind a feature of its own (`cuda-host`, which no user of the crate turns on).
   - The arithmetic against `field.rs` word for word: `Lazy` is compiled for the tests on every target.
   - The pool's transforms against `transform32` with `==` under the x86-64 target, where `Red` is `Lazy`. This machine runs that under Rosetta. On AArch64 the comparison is of residues (3.8).
   - The 60-bit tier's transforms against `ntt64_reduced`, by residue.
   - Convolutions against the cyclic sum, and whole products against `ntt_product` with `==`: the limbs have one value.
   - What it cannot see: a launch's geometry, two threads writing one point (it runs them in turn), a barrier that is missing, and whatever NVIDIA's compiler does that the host's does not.
2. **The source through clang's NVPTX backend**, which the M1 has in Homebrew's LLVM (`/opt/homebrew/opt/llvm@22/bin/clang++ -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -Xclang -target-feature -Xclang +ptx63 -include <the header> -O3 -S`; without the PTX version it stops at one too old for the card named). It shows that the device code compiles, that a kernel's points are in registers, and how many multiplies a butterfly is. It is not NVIDIA's compiler.
3. **The same tests through the device**, on the server: the kernels' outputs downloaded and held to the host's with `==` where step 1 has `==`.
   - Sizes that reach a last thread block that is not full, each count of layers a pass, each radix stage, every prime, a grid of many blocks, and products at the edge of what five primes hold.
   - A test that finds no CUDA prints that the device was NOT checked, as 2.6 asks. It does not pass in silence.
   - A CUDA host is x86-64 or AArch64. On the second the pool's comparison is of residues, as in 3.8, until open item 4 gives it a Shoup form.

### 5.8 The run on a rented server

Correctness wants any NVIDIA card with a current driver and the toolkit, so the cheapest. The timings want the card and the bus a product would run on, with the host's CPU written down: it is the other side of the crossover.

0. **What the machine is**: `nvidia-smi` for the card, its memory and the driver, `nvidia-smi -q` for the bus's generation and width, the toolkit's version, and `lscpu` with the AVX-512 flags.
1. **The CPU's suite first, natively** (`docs/tuning-x86.md`, step 1). The device is held to the host's kernels, and on such a machine those are AVX2 or AVX-512 forms that have never run natively themselves, AVX-512 never at all. A disagreement has to name its side. If the CPU has AVX-512 this is that backend's first run, whatever comes of the card.
2. **`cargo test --features cuda`**, debug and release. The first thing it settles is whether NVRTC takes the source, and in particular whether `__umulhi` and `__umul64hi` are declared with no header. If they are not, the host's forms are the fallback (`__int128` needs `--device-int128` there). The tests print the card they ran on.
3. **The machine code.** `cuobjdump -sass` on a `.cubin` of the same source (`nvcc -cubin`), and the instructions of one butterfly of each tier counted, for 5.2's table. Then 4.2's product beside Shoup's, a pass of each.
4. **Timings**, each with the stream waited for before the clock is read, since a launch returns at once.
   - An empty launch: a product is a hundred of them, and their fixed cost is the least product the device can win (3.1).
   - Each kind of pass by size, in nanoseconds a point and against the card's bandwidth.
   - The transfers each way, from ordinary memory and from page-locked.
   - NVRTC's compile and the first launch, apart from everything after them.
   - Whole products by size against `ntt_product` on the same machine at each width of the pool. That is `device_from`.
5. **Keep the raw output** (`.prof-opt/<date>-cuda/raw/`). The machine is gone when the hour is.

## 6. Why not the alternatives

The choice of the 60-bit primes over Goldilocks is in `ntt-60bit.md` section 8.

| Option | Outcome |
|---|---|
| One GPU kernel, on the 60-bit primes alone | The plan before 2026-11-23. It leaves the 30-bit tier on the CPU on the strength of an unmeasured crossover, and builds first the kernel that costs more per butterfly and has no CPU form to check against. Kept for the sizes past the pool's reach; no longer the only kernel. |
| u32 primes on the GPU at large sizes | Transform length must divide p - 1; supply collapses under the radix caps beyond about 32 MB. Dropped: the 30-bit kernel stops where its tier does. |
| The rounded multiply on the device, so AArch64 hosts share their tables' second words | Its high half is signed and rounded: one instruction on NEON, more work than Shoup's on a device, and a second shader to keep. Dropped for Shoup's on every host. |
| A device round trip for each prime, behind `ntt_convolution32` as it is | Every residue array crosses the bus in both directions and the CRT stays on the host. Dropped for one call a product (2.3). |
| An f64 FFT | Weak on consumer GPUs (2.1). |
| CUDA alone, with no wgpu | Nothing of it runs on the machines the crate is developed on, nor on a card that is not NVIDIA's. Kept as the second backend (5.1). |
| CUDA's kernels in Rust (the `nvptx64-nvidia-cuda` target, or Rust-CUDA's code generator) | Both want a nightly compiler, and the crate builds on stable. Dropped for CUDA C kept in the crate. |
| The kernels compiled when the crate is (`nvcc` from a build script), or their PTX kept in the repository | The first needs the toolkit wherever the crate is built. The second is a generated file no machine here can make again. Dropped for NVRTC where the kernels run (5.6). |

## 7. Open items

Both kernels:

1. Measure the CPU/GPU crossover and feed it to the tuner. For the 30-bit tier the CPU side is the SIMD kernels on every core, and the question is whether the crossover is inside the tier at all. **On the M1, for the kernel as built (3.9): inside the tier against one thread (from about 1.5 million limbs an operand), and nowhere against eight.** After 3.10: from 32,768 limbs against one thread, and about level against eight. After 3.11: from 24,576 limbs against one thread, and from 393,216 against eight. The tuner reads it (`--only device`) and prints it, and no preset takes it.
2. Decide where the device's product ends. Three limbs a coefficient is this crate's contract, and 24 bytes a coefficient to download. The carried product is 8 bytes a coefficient, but carrying is BigBits' side: a parallel prefix scan on the device, or a linear pass on the host after download.
3. Confirm `SHADER_INT64` on each adapter it is meant for, and measure what the native product gains over `mul32`. **On the M1 (Metal): it is there, and from the tiles of 3.10 it is 11 to 13% of a product** (nothing before them, where the passes waited on memory). It is a field (`device_int64`), so another adapter's tuner run decides it there.

The 30-bit kernel:

4. Decide whether the one-lane kernels become generic over the policy, so an AArch64 host has a Shoup form to hold the device to with `==` (3.8). **Not needed on the M1**: the x86-64 build under Rosetta runs Metal, and holds the device to the CPU's words there (3.9).
5. The CRT's bindings where an adapter stops at eight storage buffers (3.5). **Closed**: the three limb arrays are one output buffer, seven storage buffers in all (3.9).
6. Measure a cost table for the device, and see whether `ntt_sizes32` chooses differently by it (3.7).
7. The passes' radix (16, or 8 where registers run short), and whether the fused load is worth its pass (3.3). **The radix is a field now** (`device_layers`), four layers a pass on the M1 (3.9). Since 3.10 it is the layers between two exchanges of a tile, three on the M1, and a pass takes 6 to 10 layers. The fused load is not built.

The 60-bit kernel:

8. Test `redc` and `mul64` in WGSL against the CPU Montgomery, including boundary values. The emulation passed (4.2); a shader has not run.
9. Prototype six-step with a blocked transpose and measure transfer against compute.

The CUDA backend:

10. Whether NVRTC takes the source as it stands (5.8, step 2).
11. What a 64-bit product costs the card, and with it Shoup's product against 4.2's for the 60-bit tier's roots and its pointwise product (5.2). The second also halves that tier's tables.
12. The second form of a pass, a tile in a thread block's shared memory, against four layers in registers; and the threads a block (5.3).
13. Twiddles made on the way and not read. The paper of 5.3 cut its memory traffic by a quarter that way and its time by 9%. Here it also changes a transform's lazy words, so it comes after the forms that are held to the CPU's with `==`.
14. The transfers: the crate's page-locked staging against the driver's (5.4), and whether the sums and carries of 5.5 are worth a second contract (with item 2).
15. `device_from`, and whether the device wants a tier boundary of its own (5.6).
16. Several cards. A server often has more than one, and the 60-bit tier's three primes share nothing. Not planned.

## 8. Build order

The 30-bit kernel first, then the 60-bit one on the same plumbing. Steps 1 to 5 were built on 2026-11-26 (3.9), with the passes of step 3 at one to four layers from the first, not radix 2 before radix 16.

1. The device's plumbing in wgpu, and `mul32`, `mulhi`, `mul_shoup` and `mont_mul_lazy` as shaders, validated against `field.rs` at boundary values.
2. 30-bit: the load, the core in radix-2 passes, the pointwise product and the backward transform. One prime's convolution on a power of two, in device memory, validated against `ntt_convolution32`.
3. 30-bit: the radix-3 and radix-5 stages, fused radix-16 passes, and every size the pool has.
4. 30-bit: all of a product's primes, the CRT on the device, and the one call a product. Validated against schoolbook and the CPU's products.
5. Measure the crossover against the SIMD tier (open item 1).
6. 60-bit, once `ntt-60bit.md`'s build order has given it a CPU form: `mul64`, `redc` and a radix-2 kernel, in-VRAM only, validated against the CPU.
7. 60-bit: fused high-radix passes, radix-3/5 outer stages, on-device pointwise and Garner.
8. 60-bit: one prime at a time, multi-buffer transforms.
9. 60-bit: six-step out-of-core.

CUDA, beside these. Each step says where it is checked, since only a rented machine has a device (5.7). The first run comes early and small: an hour on the cheapest card settles what everything after it is built on.

1. The header and the 30-bit kernels (the load, the core's passes of one to four layers, both radix stages, the pointwise product, the CRT), with the host's build of them. Checked on the M1, to the bit under the x86-64 target, and compiled to PTX there.
2. The host's side behind the `cuda` feature: the device's state, the tables' upload, a product's launches, the fall back to the CPU, `device_from`. Built on the M1, where its tests report no CUDA.
3. The first rented run (5.8): the CPU's suite, the device's tests, the machine code, the timings.
4. 60-bit: its passes on the CPU's tables, the stages, the pointwise product and the CRT, by the same three steps. All three primes resident, then a prime at a time.
5. What the timings ask for: the tile in shared memory, 4.2's product, the transfers (open items 11 to 14).
6. 60-bit: the six-step, with wgpu's (step 9 above).
