# A CUDA backend: the plan

**Not built.** This is a plan for a second GPU backend beside wgpu, written 2026-11-25 against
the crate as it then stood and corrected since only where it named what has changed. Nothing of
it has run on an NVIDIA device: no machine the crate is developed on has one (no Mac has had
CUDA since toolkit 10.2), so it is written to be run on a rented server (section 8). The wgpu
path it would sit beside is `docs/design/gpu.md`. Moving the GPU kernels to CubeCL
(`docs/plans/cubecl.md`) would reach CUDA from the same Rust source and replace this plan.

What could be checked without a device was, on the M1:

- **The C of sections 2 and 3 ran as host code.** Every function against the crate's formulas in exact integers, at boundary values and a million random ones a prime, for the eight pool primes and the three 60-bit ones. The kernels' bodies a thread at a time: forward against the sums a transform stands for at 2 to 2,048 points, in passes of one to four layers (every grouping gave the same words); backward after forward against n x[-j]; a whole convolution (the negated load, two forwards, the pointwise product, backward) against the cyclic sum; and the 60-bit two-layer pass down a whole transform to 1,024 points. Seven faults were put in on purpose and the check found six. The seventh, a multiply by the table's 1 where the unit layer folds, moves a word by a multiple of p and changes no residue: only the comparison with the CPU's own words sees it (section 7).
- **The same source compiled to PTX**, with clang 22's NVPTX backend and no CUDA headers (`-x cuda --cuda-device-only -nocudainc -nocudalib`): twelve kernels, each with its points in registers. That is not NVIDIA's compiler, which has not seen the source.
- **The host's side builds and runs with no CUDA present.** A scratch program on `cudarc` 0.19.10 (a context, NVRTC's compile of the embedded source, a launch, the download held to the host's words) builds for AArch64 and x86-64 with no toolkit installed. Run here it reports that there is no CUDA and stops.

## 1. Why a second backend

wgpu reaches an NVIDIA card through Vulkan, so CUDA is not what makes one usable. What it adds:

- **The device's own integers.** u32 and u64 with the high half of a product (`__umulhi`, `__umul64hi`), and no feature to ask an adapter for. The 30-bit tier's products are then three native multiplies each, where wgpu's emulated form takes six to nine, and the 60-bit tier can run the CPU's arithmetic on the CPU's tables (section 2).
- **No limit on a buffer.** An allocation is as large as the card's free memory, and a kernel's arguments are plain pointers, as many as it needs. wgpu's limits on a buffer and a binding do not apply, nor its eight storage buffers a shader, nor the rows across buffers that the wgpu form of the 60-bit tier has (`docs/design/gpu.md` section 4).
- **The transfers in the host's hands.** Page-locked buffers, and copies queued on a stream beside the launches. On a discrete card the transfers are of the same order as the compute (section 4).
- **It is where the large cards are.** A rented server is an NVIDIA card on NVIDIA's driver, often headless in a container, where Vulkan may not be set up.

What it costs is a second source of the kernels: CUDA C beside WGSL, with nothing to hold one to the other but the CPU form each is tested against. The host's side is shared: the plan, the sizes, the tables and the order they are uploaded in, the CRT's constants, the tests' ground truths.

## 2. Arithmetic

One header, in C the host's compiler takes too, which is what the first two steps of section 7 rest on. It names no header, and of CUDA only the two high halves and the mark on a device's function:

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

Beside these the header has the unit layer's two butterflies (a `fold` for the multiply, as every CPU form has), `load_residue`, and `pass4_fwd`, which is `Pass4Fwd::each` of `transform.rs` with a word for a vector.

- **The 30-bit tier's arithmetic is the wgpu kernels'** with the high half native: three multiplies a twiddle product and three a pointwise product.
- **The 60-bit tier's is the CPU's** (`docs/design/cpu.md` 3.2), not Montgomery's on one-word roots. A root is a plain residue with its second word, so the device reads the host's tables as they are, on every host (that tier has no policy to differ by), and every butterfly of `transform.rs` ports a step at a time.
- **Whether that is the cheapest on a card is not known.** `mul_shoup64` is three multiply instructions in the PTX clang emits (two low halves and a `mul.hi.u64`). What the machine does with a 64-bit one is the card's: on Maxwell and Pascal cards the multiplier took 16-bit operands (a thread on NVIDIA's developer forum, 2017), and nothing read for this section says what later ones have. If a 64-bit product is made of 32 by 32 ones, the count turns over:

| | Multiply instructions in that PTX | As 32 by 32 products |
|---|---|---|
| 30-bit: a twiddle product, the pointwise product | 3 | 3 |
| 60-bit: `mul_shoup64` | 3 | 10, or 8 with q p written as q + (q ph) 2^32 |
| 60-bit: `point64` | 4 | 11 to 14 |
| 60-bit: Montgomery's `mont_mul` on one-word roots (p = 1 mod 2^32), for either | by 32-bit words | 6 |

- **So Montgomery's product stays a candidate**, for the reason the primes are 1 mod 2^32. It has `mul_shoup64`'s contract (any x and a root under p, into [0, 2p)), so the lazy schedule is the same under it, and its root is one word in Montgomery form: half the tables' memory and half their traffic, on a device whose passes wait on memory (section 3). Against it: the device then builds its own tables. The butterflies are written over one `mul(x, root)`, as the CPU's are over `shoup_on`, Shoup's goes in first because nothing about it is new, and which stays is settled on the card (section 8).

## 3. Passes

**A pass is a launch**: a grid of thread blocks, a thread a group of points, the thread's index saying which. A radix stage is one launch with a thread a butterfly, the core is four layers a launch in registers, every block at once, each prime at its own length, about a hundred launches for a product at the top of the tier. They are queued on one stream without waiting, and the host waits once, at the download.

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
- **The body is a function of the group's index**, with the launch a wrapper of three lines. That is what the host runs a thread at a time (section 7). Under clang the wrapper took the thread's place from the backend's registers; the form above is NVIDIA's and no compiler here has seen it.

**What is known of the shape.** Kim, Jung, Park and Ahn (IISWC 2020, arXiv 2012.01968) measured an NTT on one card (a Titan V) with 64-bit words, primes between 2^59 and 2^60 as tier 2's are, 2^14 to 2^17 points, and many primes at once. What they report:

- The transform is bound by the card's memory bandwidth, not by its arithmetic. Word size was worth about 5% once it was.
- Of the forms that hold a group in registers, radix 16 was the fastest: 2.41 times radix 2. Radix 32 read less and ran slower, with fewer threads resident for its registers.
- A form that holds a thread block's points in shared memory, with a barrier between layers, read the buffer from global memory twice for a whole transform, and with twiddles made on the way was 3.8 to 4.7 times radix 2.

**So the second form of a pass is the crate's own tile.** `tiles64` is there because a pooled pass on the CPU waits on memory and not on arithmetic (`docs/design/cpu.md` 3.9), which is what the paper found of a card. A thread block takes a tile into its shared memory (48 KB a block without asking for more; 4,096 of the pool's points are 16 KB, 2,048 60-bit ones the same), runs every layer that fits with a barrier between them, and writes it back once. For the layers whose blocks fit a tile, that is a leaf: a run of the buffer. For the wide ones a tile is the same run of every leg, as in `tiles64`. A transform of 2^23 points is then two or three trips over its buffer for six. It is built after the register form and held to it with `==`, as a vector form is to one lane: regrouping the layers changes no value.

**The 60-bit tier's passes are `transform.rs`'s**: a root a block, not a butterfly.

- A two-layer pass is a launch, a thread a point of a quarter, the block's three roots read once a thread (`pass4_fwd` above, which the host check ran down a whole transform). Four layers a thread are sixteen points on fifteen roots.
- A wide layer's blocks are few and long, so a warp reads the same roots. A narrow one's roots lie in order beside their blocks, as `leaf_pass` walks them.
- The host works out where the passes fold (`grows`) and hands each launch its answer.
- The forms with no product for a root of one (`Pass4FwdUnit`, the trip of three layers) are the same saving here and come later. The general pass on a root of one gives the same residues.
- An outer stage's constants (`W135`, `W25`, `W21`, `K5`, `K7`) are a small buffer a prime.
- **Its lazy words are not held to the CPU's.** A tuning changes them on the CPU too (where a pass folds, how a top is taken). Residues and limbs are what the device is held to (section 7).

## 4. Memory and transfers

The 30-bit tier needs 28 S for five primes and 32 S for six, operands of S bytes each, held whole: 1 GiB at the most, on any card. The 60-bit tier's, for operands of S bytes each (S / 4 points of 8 bytes):

| | Size |
|---|---|
| Both operands' limbs | 2 * S |
| A prime's two residue arrays | 4 * S |
| A prime's tables, two words a root | 4 * S |
| The output, three limbs a coefficient | 6 * S |
| All three primes resident | 32 * S |
| One prime at a time, the earlier primes' results kept | 14 * S |

- The sketch's figures of 2026-11-19 (12 * S and 4 * S, all primes resident and one at a time) counted the residue arrays alone, and were written when a root was one word.
- The largest operand is then about 0.5 GB with every prime resident and 1.1 GB a prime at a time on a 16 GB card, 0.75 and 1.7 GB on 24 GB, 2.5 and 5.7 GB on 80 GB.
- Where the tier begins (operands of 32 to 64 MB) everything is resident on any card. So transforms across several buffers are wgpu's alone, and CUDA goes from a prime at a time to the six-step (the wgpu path's rows out of core, `docs/design/gpu.md` section 4).
- Tables of one word (section 2's Montgomery roots) make those 26 * S and 12 * S. Leaves that make their own roots (the CPU's `leaf_roots64`) take the tables out of the count nearly whole: 20 * S and 10 * S. On the CPU it was a memory measure and not a speed one; here memory is what bounds the operand.

**The bus.** At the top of the 30-bit tier a product uploads 64 MiB of limbs and downloads 192 MiB, three limbs a coefficient.

- That is 17 ms at PCIe 3.0's nominal rate on sixteen lanes (15.75 GB/s) and 8.5 ms at 4.0's, at best, and three quarters of it is the download.
- A pass over a residue array there reads and writes 64 MiB and reads up to as much again of twiddles, and a product is about a hundred passes: some 10 GiB through the card's memory, which at the few hundred GB/s to a terabyte a second of a card's data sheet is 10 to 40 ms if the passes are bound by memory, as the paper's were.
- So the transfers are of the same order as the compute. Both figures are estimates. Measure them apart (section 8).
- **Page-locked memory.** A copy from ordinary memory goes through the driver's own page-locked staging. From a page-locked buffer it goes straight and can be queued on the stream with the launches. The caller's limbs are ordinary memory, so the choice is a copy into the crate's page-locked staging first, or the driver's. Not known which is faster; the staging is kept for the process either way.

## 5. The CRT, and where a product ends

- **The CRT is one launch**, a thread a coefficient. The pool's digits are `digits` in `crt.rs`, and the limbs are `assemble_wide`'s, not `assemble_words`': the device has 64-bit words and the high half of their product. The 60-bit tier's is `ScaledCrt64`'s `digits` and `assemble`.
- **Five or six residue arrays and three limb arrays are eight or nine pointers**, arguments of the kernel. The constants (`CRT32::scaled`'s, `CRT64.scaled`'s) are a small buffer.
- **The download is the largest transfer** (section 4). Beside its two ways there is a third: the device adds the three arrays at their places (limb j is `lo[j] + mid[j - 1] + hi[j - 2]`) and downloads each sum's low word and its carry, which is 0, 1 or 2. That is 8 bytes and two bits a coefficient for 24, with no scan on the device, and it leaves the host one linear pass. It is another contract than three limbs a coefficient, so it is BigBits' to ask for.

## 6. In the crate

- **A feature of its own, `cuda`**, beside wgpu's. It adds `cudarc` (the driver's API and NVRTC, loaded at run time) and through it `libloading`. Loaded at run time, the libraries are not needed to build: `CUDARC_CUDA_VERSION=13000 cargo check --features cuda` is the M1's check, and on a machine with the toolkit the bindings take the version they find.
- **The kernels are source in the crate, compiled where they run.** `src/cuda/` holds the header and a file a tier, taken in with `include_str!`. NVRTC compiles them at the first product, for the card the context finds, and the module is kept for the process as a prime's tables are. NVRTC comes with the toolkit and not with the driver, so a machine that runs the backend has the toolkit's libraries.
- **No CUDA is not an error.** `cudarc` panics when a library it loads is not there, so the crate asks first (`is_culib_present`, for the driver's and for NVRTC's) and then for a device. Where any is missing there is no device and a product runs on the CPU.
- **One device state for the process**, as the caches are: the context, the module, each prime's tables as far as a product has needed (a longer core table replaces a shorter one, which is its front), the product's buffers as large as any has needed (an allocation is slow, so they are kept), and the staging. It is behind a lock: one product on the device at a time.
- **The ways in are the wgpu path's**: `Product` from the tuning's `device_from`, and the strict `Convolution::gpu32`/`gpu64` and `SpectrumPlan::gpu32`/`gpu64`. Which device takes them where both backends are built is not decided. On the device the pool's tier runs wherever it has sizes and the 60-bit tier past them (`device_wide`), until a card says otherwise.
- **A device's failure is not the product's.** No device, no memory for this product, an error from the driver: a `Product` runs on the CPU, in the scratch it was given (`Product::scratch_len` stays the CPU's). Every way gives the same limbs, so `test_any_tuning_gives_the_same_results` holds with the new field among its `ends`.
- **Nothing of it goes to the pool.** The host's work in a device's product is queuing launches and waiting, which `placed` has nothing to split.
- **What it reads of the crate**, from inside it: for the pool's tier `ntt_sizes32`, the tables' first words from the process's cache with Shoup's second words (the cache's on an x86-64 host, built by `factors_on` on an AArch64 one), and `CRT32::scaled`'s constants. For the 60-bit tier `dyn_ntt_table64`'s cores, two words a root, and `CRT64.scaled`'s constants, both as they are on every host.

## 7. Tests

Three steps, the first two on the M1, so that a rented hour is spent on what only a device can answer.

1. **The kernels' bodies on the host.** The source compiled for the host and run a thread at a time, through a build script and `cc` behind a feature of its own (`cuda-host`, which no user of the crate turns on).
   - The arithmetic against `field.rs` word for word: `Lazy` is compiled for the tests on every target.
   - The pool's transforms against `transform32` with `==` under the x86-64 target, where `Red` is `Lazy`. This machine runs that under Rosetta. On AArch64 the comparison is of residues, as the wgpu path's tests do.
   - The 60-bit tier's transforms against `ntt64_reduced`, by residue.
   - Convolutions against the cyclic sum, and whole products against `ntt_product` with `==`: the limbs have one value.
   - What it cannot see: a launch's geometry, two threads writing one point (it runs them in turn), a barrier that is missing, and whatever NVIDIA's compiler does that the host's does not.
2. **The source through clang's NVPTX backend**, which the M1 has in Homebrew's LLVM (`/opt/homebrew/opt/llvm@22/bin/clang++ -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -Xclang -target-feature -Xclang +ptx63 -include <the header> -O3 -S`; without the PTX version it stops at one too old for the card named). It shows that the device code compiles, that a kernel's points are in registers, and how many multiplies a butterfly is. It is not NVIDIA's compiler.
3. **The same tests through the device**, on the server: the kernels' outputs downloaded and held to the host's with `==` where step 1 has `==`.
   - Sizes that reach a last thread block that is not full, each count of layers a pass, each radix stage, every prime, a grid of many blocks, and products at the edge of what five primes hold.
   - A test that finds no CUDA prints that the device was NOT checked. It does not pass in silence.
   - A CUDA host is x86-64 or AArch64. On the second the pool's comparison is of residues.

## 8. The run on a rented server

Correctness wants any NVIDIA card with a current driver and the toolkit, so the cheapest. The timings want the card and the bus a product would run on, with the host's CPU written down: it is the other side of the crossover.

0. **What the machine is**: `nvidia-smi` for the card, its memory and the driver, `nvidia-smi -q` for the bus's generation and width, the toolkit's version, and `lscpu` with the AVX-512 flags.
1. **The CPU's suite first, natively** (`docs/guides/testing.md`: the plain commands, then with `-C target-cpu=native`). The device is held to the host's kernels, and on such a machine those are AVX2 forms (run natively on the i7) or AVX-512 forms, which have never run at all. A disagreement has to name its side. If the CPU has AVX-512 this is that backend's first run, whatever comes of the card.
2. **`cargo test --features cuda`**, debug and release. The first thing it settles is whether NVRTC takes the source, and in particular whether `__umulhi` and `__umul64hi` are declared with no header. If they are not, the host's forms are the fallback (`__int128` needs `--device-int128` there). The tests print the card they ran on.
3. **The machine code.** `cuobjdump -sass` on a `.cubin` of the same source (`nvcc -cubin`), and the instructions of one butterfly of each tier counted, for section 2's table. Then Montgomery's product beside Shoup's, a pass of each.
4. **Timings**, each with the stream waited for before the clock is read, since a launch returns at once.
   - An empty launch: a product is a hundred of them, and their fixed cost is the least product the device can win.
   - Each kind of pass by size, in nanoseconds a point and against the card's bandwidth.
   - The transfers each way, from ordinary memory and from page-locked.
   - NVRTC's compile and the first launch, apart from everything after them.
   - Whole products by size against `ntt_product` on the same machine at each width of the pool. That is `device_from`.
5. **Keep the raw output.** The machine is gone when the hour is.

## 9. Why this shape

| Option | Outcome |
|---|---|
| CUDA alone, with no wgpu | Nothing of it runs on the machines the crate is developed on, nor on a card that is not NVIDIA's. A second backend, not a replacement. |
| CUDA's kernels in Rust (the `nvptx64-nvidia-cuda` target, or Rust-CUDA's code generator) | Both want a nightly compiler, and the crate builds on stable. CUDA C kept in the crate instead. |
| The kernels compiled when the crate is (`nvcc` from a build script), or their PTX kept in the repository | The first needs the toolkit wherever the crate is built. The second is a generated file no machine here can make again. NVRTC where the kernels run instead (section 6). |

## 10. Open questions

1. Whether NVRTC takes the source as it stands (section 8, step 2).
2. What a 64-bit product costs the card, and with it Shoup's product against Montgomery's for the 60-bit tier's roots and its pointwise product (section 2). The second also halves that tier's tables.
3. The second form of a pass, a tile in a thread block's shared memory, against four layers in registers; and the threads a block (section 3).
4. Twiddles made on the way and not read. The paper of section 3 cut its memory traffic by a quarter that way and its time by 9%. Here it also changes a transform's lazy words, so it comes after the forms that are held to the CPU's with `==`.
5. The transfers: the crate's page-locked staging against the driver's (section 4), and whether the sums and carries of section 5 are worth a second contract.
6. Several cards. A server often has more than one, and the 60-bit tier's three primes share nothing. Not planned.

## 11. Build order

Each step says where it is checked, since only a rented machine has a device (section 7). The first run comes early and small: an hour on the cheapest card settles what everything after it is built on.

1. The header and the 30-bit kernels (the load, the core's passes of one to four layers, both radix stages, the pointwise product, the CRT), with the host's build of them. Checked on the M1, to the bit under the x86-64 target, and compiled to PTX there.
2. The host's side behind the `cuda` feature: the device's state, the tables' upload, a product's launches, the fall back to the CPU, `device_from`. Built on the M1, where its tests report no CUDA.
3. The first rented run (section 8): the CPU's suite, the device's tests, the machine code, the timings.
4. 60-bit: its passes on the CPU's tables, the stages, the pointwise product and the CRT, by the same three steps. All three primes resident, then a prime at a time.
5. What the timings ask for: the tile in shared memory, Montgomery's product, the transfers (open questions 2 to 5).
6. 60-bit: the six-step, as the wgpu path's rows out of core.
