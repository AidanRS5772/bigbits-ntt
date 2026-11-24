# BigBits NTT on the GPU: both tiers

Status: a plan. Nothing here is built and nothing has run on a GPU. The 60-bit part (section 4) is the design agreed 2026-11-19/20, moved here from the tier-2 document. The 30-bit part (section 3) was added 2026-11-23, after the SIMD tier was built and measured. The WGSL is a sketch that no shader compiler has seen. Its arithmetic (`mul32`, `mulhi`, `mul_shoup`, the butterflies, `mulhi_p`, both Montgomery products, `add64`, `sub64`, `mul64`, `redc`) was checked on 2026-11-23 in a script that emulates u32 wraparound, against the crate's formulas written out in exact integers, at boundary and random values. wgpu's features and limits are as its documentation gives them for version 30.

Companion documents: `ntt-30bit-simd.md` (tier 1, built) and `ntt-60bit.md` (tier 2, not built) are the transforms themselves. This one is how each runs on a GPU.

## 1. Role

- A GPU form of a whole product, for operands large enough that a transform's passes fill a device and the transfer is small beside the compute.
- Two kernels, one for each tier, because the tiers differ in their primes and their word: the pool of 30-bit primes for operands up to about 32 MB (section 3), and the three 60-bit primes above that (section 4).
- Each kernel runs its tier's primes, sizes, tables and CRT. The tier's CPU form is what it is tested against, and what runs where there is no device.
- Dynamic-path only, and needs `std`.
- Behind a cargo feature. Without it the crate keeps its one dependency, rayon.
- The 30-bit kernel is built first (section 7): its CPU form exists to check it against, and it needs none of the out-of-core machinery.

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
- This is a new way into the crate. Today it is called one prime at a time (`ntt_convolution`), and the caller puts a product together from `ntt_sizes`, a convolution per prime and the CRT. The device takes the product whole, as one call: a round trip per prime would carry every residue array across the bus in both directions and leave the CRT on the host.

### 2.4 Buffers and limits

- wgpu's default limits are 256 MiB for a buffer, 128 MiB for a storage binding, and eight storage buffers per shader stage (four on downlevel devices). Adapters often cap near 2-4 GB. Ask the adapter for its limits instead of taking the defaults.
- A pass works in place. Each invocation reads a group of points and writes the same ones back, and no two groups share a point, so one read-write binding holds the transform.
- The 30-bit tier fits the default limits at every size it has (3.6). The 60-bit tier does not (4.5).

### 2.5 Backends

- wgpu first: Vulkan, Metal and DX12 from one codebase.
- CUDA as an optional later backend.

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

The kernel stops where the tier does. The pool has no five or six primes with a transform past 2^23 points at a fair cost, and no device changes that (section 5).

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

A transform of n = a * 2^k points is the stages `ntt` runs, in its order: forward, a radix-5 stage, then radix 3, then the core; backward, the same from the core out. Each is one or more compute passes over the whole array.

- **A radix stage is one pass.** An invocation takes one butterfly: the 3 or 5 points a leg apart and the 2 or 4 twiddles at its place in each leg of the stage's table.
- **The core is four layers a pass.** For the layers of half-sizes 8q, 4q, 2q and q, an invocation takes the sixteen points j, j + q, ..., j + 15q of a block and runs all four layers on them in registers: 32 butterflies on 15 twiddles, read from the core's table at `[8q + j + iq]`, `[4q + j + iq]`, `[2q + j + iq]` and `[q + j]`. Where the layers are not a multiple of four, one pass is shorter.
- **Every block at once.** Under a radix stage the core has 3, 5, 9 or 15 blocks. A pass runs a layer over all of them, as `cores_on` does on the CPU for short blocks.
- **Regrouping the layers changes no value.** The network is the same butterflies whichever pass holds them, so the device's results equal the one-lane form's whatever radix the passes use.
- **None of the CPU's layer kinds carry over.** Wide and narrow layers, the shuffles between them (`split`, `join`) and the depth-first order past 2^12 points are all there for a vector's width and a cache's size. The device has neither concern: every layer is the same pass at a different stride.
- **One table serves both directions.** Backward is the forward network transposed on the same roots, and the operands are loaded with limb j at slot (n - j) mod n to make up for it, as `convolution.rs` does. The load is a pass of its own: one invocation a limb, and zeros in the slots no limb reaches.
- **Each prime runs at its own length.** `ntt_sizes` gives a product's primes different sizes more often than not, so each prime's transforms are dispatches of their own. The primes share nothing, so all of a product's passes can be queued in one submission.
- **About a hundred dispatches** for a product at the top of the tier: a core of 2^23 points is six passes, and five primes are fifteen transforms, ten loads, five pointwise products and the CRT.

The CPU's fused load (`load_top`: the load and the widest layer in one pass, on a power of two) would fold the load's pass into the first of the core's. It is not in the first version.

### 3.4 Tables

- **The layout is the CPU's.** Tables are contiguous per stage, with w and its second word as parallel arrays, which is what a pass wants to read.
- **The core's table is one for every length.** At `[h + j]` it holds w^j for w a primitive 2h-th root, so the table for 2^k points is the front of the table for 2^(k+1). The device keeps one a prime, as long as any product has needed, and one for each radix stage it has run.
- **The first words come from the host's cache** (`dyn_ntt_table`). They are uploaded, not built on the device.
- **The second words are Shoup's**, floor(w 2^32 / p). A host whose own policy is Shoup's (every target but AArch64) uploads its cache's second words as they are. On AArch64 the cache holds the rounded multiply's, round(w 2^31 / p), and Shoup's cannot be had from those: the rounding dropped a bit. There the host builds the device's second words with `factors_on`, which is generic over the policy and takes no division.
- A prime's tables are 8 bytes a point on the device.

### 3.5 The CRT

- **The digits** are `digits` in `crt.rs`: Garner's, multiplied out, in the policy's steps (`mul_wide`, `sub_mul`, `fold`). Fifteen `mul_shoup`s a coefficient for five primes and twenty-one for six.
- **The constants** are `CRT::scaled`'s, built on the host as now and passed in a uniform buffer. Each transform's 1/n and the pointwise product's 2^32 are already folded into them. Their second words must be Shoup's too: on AArch64 `ScaledCrt` holds the rounded ones.
- **The limbs** are made as `assemble_words` makes them. It was written for a target with no product wider than 64 bits; the device has none wider than 32, and makes each 64-bit product with `mul32` and each column's sum with `adc`.
- **The output** is three limbs a coefficient in three arrays, as `ScaledCrt::crt` writes `lo`, `mid` and `hi`.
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

- `ntt_sizes`, for the primes and each one's size.
- The tables' first words, from the process's cache.
- `CRT::scaled`, and the primes' constants (R mod p with its second word, p's inverse mod 2^32, the radix-3 and radix-5 constants).

Added:

- A module behind the feature, holding the shaders and the device's state: the adapter, the pipelines, and the tables it has uploaded.
- One entry that takes a product whole: the two operands' limbs and an `NttSizes` in, three limbs a coefficient out.
- A cost table of the device's own, later. `NTT_COSTS` is measured per target, and a device is another target: a radix stage is one pass and four of the core's layers are one pass, so the sizes' costs will not stand in the host's proportions. Any table gives a correct product, so the first version chooses by the host's.

Not touched:

- `Lanes` and `by_arch!`. A lane type is a vector the CPU kernels hold in registers, chosen by the CPU's features. The device is not one of them.
- `Gates`. Nothing on the device splits on the pool.

### 3.8 Tests

- **To the bit, where the host's policy is Shoup's.** The device then does the same steps on the same values as the host's kernels, so a transform's output equals `ntt_one_lane`'s with `==`, lazy excess included. That is the test the vector forms already pass (`test_kernels_agree_with_one_lane`).
- **To the residue, on AArch64.** The host's kernels are written against `Red`, which is the rounded multiply there, so their values differ from the device's by multiples of p. The comparison is of residues, each side reduced below p. Making the one-lane kernels generic over the policy would give AArch64 a Shoup form to compare with `==` (open item 3). It matters because the machine this crate is developed on is an M1.
- **The same ground truths as the CPU.** Transforms against the sums they stand for, convolutions against the cyclic sum, products against schoolbook, and all-ones products at the edge of what five primes hold.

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

## 5. Why not the alternatives

The choice of the 60-bit primes over Goldilocks is in `ntt-60bit.md` section 8.

| Option | Outcome |
|---|---|
| One GPU kernel, on the 60-bit primes alone | The plan before 2026-11-23. It leaves the 30-bit tier on the CPU on the strength of an unmeasured crossover, and builds first the kernel that costs more per butterfly and has no CPU form to check against. Kept for the sizes past the pool's reach; no longer the only kernel. |
| u32 primes on the GPU at large sizes | Transform length must divide p - 1; supply collapses under the radix caps beyond about 32 MB. Dropped: the 30-bit kernel stops where its tier does. |
| The rounded multiply on the device, so AArch64 hosts share their tables' second words | Its high half is signed and rounded: one instruction on NEON, more work than Shoup's on a device, and a second shader to keep. Dropped for Shoup's on every host. |
| A device round trip for each prime, behind `ntt_convolution` as it is | Every residue array crosses the bus in both directions and the CRT stays on the host. Dropped for one call a product (2.3). |
| An f64 FFT | Weak on consumer GPUs (2.1). |

## 6. Open items

Both kernels:

1. Measure the CPU/GPU crossover and feed it to the tuner. For the 30-bit tier the CPU side is the SIMD kernels on every core, and the question is whether the crossover is inside the tier at all.
2. Decide where the device's product ends. Three limbs a coefficient is this crate's contract, and 24 bytes a coefficient to download. The carried product is 8 bytes a coefficient, but carrying is BigBits' side: a parallel prefix scan on the device, or a linear pass on the host after download.
3. Confirm `SHADER_INT64` on each adapter it is meant for, and measure what the native product gains over `mul32`.

The 30-bit kernel:

4. Decide whether the one-lane kernels become generic over the policy, so an AArch64 host has a Shoup form to hold the device to with `==` (3.8).
5. The CRT's bindings where an adapter stops at eight storage buffers (3.5).
6. Measure a cost table for the device, and see whether `ntt_sizes` chooses differently by it (3.7).
7. The passes' radix (16, or 8 where registers run short), and whether the fused load is worth its pass (3.3).

The 60-bit kernel:

8. Test `redc` and `mul64` in WGSL against the CPU Montgomery, including boundary values. The emulation passed (4.2); a shader has not run.
9. Prototype six-step with a blocked transpose and measure transfer against compute.

## 7. Build order

The 30-bit kernel first, then the 60-bit one on the same plumbing.

1. The device's plumbing in wgpu, and `mul32`, `mulhi`, `mul_shoup` and `mont_mul_lazy` as shaders, validated against `field.rs` at boundary values.
2. 30-bit: the load, the core in radix-2 passes, the pointwise product and the backward transform. One prime's convolution on a power of two, in device memory, validated against `ntt_convolution`.
3. 30-bit: the radix-3 and radix-5 stages, fused radix-16 passes, and every size the pool has.
4. 30-bit: all of a product's primes, the CRT on the device, and the one call a product. Validated against schoolbook and the CPU's products.
5. Measure the crossover against the SIMD tier (open item 1).
6. 60-bit, once `ntt-60bit.md`'s build order has given it a CPU form: `mul64`, `redc` and a radix-2 kernel, in-VRAM only, validated against the CPU.
7. 60-bit: fused high-radix passes, radix-3/5 outer stages, on-device pointwise and Garner.
8. 60-bit: one prime at a time, multi-buffer transforms.
9. 60-bit: six-step out-of-core.
