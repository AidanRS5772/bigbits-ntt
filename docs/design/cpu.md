# How bigbits-ntt works

This is the design of the crate as it is: what each tier computes, how, and why it was built
that way rather than another. The README is how to call it, `gpu.md` is the GPU path,
`history.md` is what was decided and what was tried and dropped, and `CLAUDE.md` (with
`docs/guides/`) is the guide to working on the code. Figures are from an Apple M1 (NEON, the
60-bit tier a word at a time) unless they name the i7, an Intel Core i7-8750H (AVX2 in both
tiers; six cores, twelve threads), from which x86-64's presets and cost table come.

## 1. A product, end to end

A product of two operands of 64-bit limbs runs the same steps on each of its primes:

1. **Load.** Each limb is brought to a residue, and limb j goes to slot (n − j) mod n of the
   prime's buffer of n points (zeros past the operand).
2. **Forward transform** of each operand, in place.
3. **Pointwise product** of the two spectra.
4. **Backward transform**, in place. It is the forward network transposed on the same roots,
   which computes n·x[−j]; the negated load in step 1 makes up for the negation, so the result
   is in natural order with no reordering pass.
5. **CRT** across the primes: Garner's digits multiplied out, with each prime's 1/n and the
   pointwise product's 2^-32 (or 2^-64) folded into its constants. Three limbs a coefficient.
6. **Carry** (`Product` only): coefficient k is lo + mid 2^64 + hi 2^128, added in at limb k.
   The a + b - 1 coefficients leave one limb owed past the last, the product's top. It is kept
   apart from the limbs (`Out::Carried`'s second): `Product` returns it to a caller whose limbs
   are just the coefficients', and writes it after them, with zeros after it, where the caller
   lent more.

Two tiers run those steps on different primes and words:

| | The 30-bit tier | The 60-bit tier |
|---|---|---|
| Primes | five or six of a pool of eight, between 2^29 and 2^30 | three, between 2^59 and 2^60 |
| Word | `u32`, in SIMD lanes | `u64`, a word at a time on AArch64, in lanes elsewhere |
| Sizes | a·2^k, a in {1, 3, 5, 9, 15, 27}, each prime at its own | a·2^k, a in {1, 3, 5, 7, 9, 15, 21, 25, 27, 45, 135}, all three at one |
| Chosen by | measured cost a point | least size at or above the length |
| Reach | 9·2^21 coefficients balanced, 15·2^21 for few terms | 135·2^41 points, a shorter operand to about 2^50 limbs |
| Coefficient held | 2^177 either side of zero (six primes) | the same |

A `Product` takes the 30-bit tier where it has sizes and the product is under the tuning's
`wide`, and the 60-bit tier past either. A `Convolution` or `SpectrumPlan` names its tier.

**A plan's lengths are its transforms'.** The lengths a plan is made for only choose its primes
and sizes. Nothing after that reads them: the load takes each operand's own length, and the
scratch, the tables and the CRT's constants are the sizes'. So a plan takes every pair of
lengths it holds (`Plan::holds`): the a + b - 1 coefficients within the least of its primes'
transforms, so none wraps, and the shorter operand's length within the products of two limbs
its primes hold in a coefficient (five of the pool's hold about 2^21, so a plan made for a
short second operand refuses two long ones; six, and the 60-bit tier's three, hold every length
they reach). `Product::takes` and `Convolution::takes` are that rule and every call asserts it,
in release too; a linear `Convolution` keeps as well to the `len` coefficients its three outputs
are, zeros past the call's own, as a cyclic one always has. That takes in the lengths the plan
was made for, every pair no longer in either operand, and the few percent past them to the next
size (a plan made for 17,000 limbs twice runs at 36,864 points on the 30-bit tier and takes
18,432 twice). An empty operand never reaches a transform: its product is zeros.

A call costs the plan's transforms whatever its operands' lengths. On a plan made for 17,000
limbs twice, on the i7's one thread: 1.9 ms on operands of 18,432 limbs and 1.7 ms on operands
of 1,843, which take 0.15 ms on a plan of their own (3.8, 3.5 and 0.35 ms on the 60-bit tier).
So the plan is what a caller keeps, where a cache would have kept its tables: across N-by-N
products from 2^14 to 2^20 limbs there are 7 sets of tables a doubling of N on the 30-bit tier
and 12 on the 60-bit tier, a kept plan serves all the lengths of its own set and below, and what
the cache adds between two sets is little (`history.md`, 2026-12-03).

## 2. The 30-bit tier

### 2.1 Why 30-bit primes

The crate began on three 63-bit primes with scalar Montgomery arithmetic, which does not
vectorise: AVX2 and NEON have no 64-bit vector multiply-high, and AVX-512 has a 64-bit low
multiply but no high one. With 32-bit lanes the multiply is everywhere (`vpmuludq`, `umull` and
`sqrdmulh`, WebAssembly's `extmul`). The primes are under 2^30, not 2^31, because the lazy
butterflies keep values under 4p, which must fit a `u32`.

Coefficients stay whole 64-bit limbs. A coefficient of a product whose shorter operand has n
limbs is under n·2^128, so the primes' product must pass that: five pool primes are 2^148 to
2^149, six 2^178 to 2^179. Splitting limbs to 32 bits with three primes would double the length for less
saving (6n element-transforms against 5n).

### 2.2 The pool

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

No fixed five or six primes cover every length: a 30-bit prime must fit the odd part, a power of
two near the length and a cofactor, and the transform's length must divide p − 1, so a pool is
needed and each product chooses from it (`ntt_sizes32`, at each call, about 150 ns):

- each prime at the cheapest of its sizes at or above the length, by a measured table of what a
  convolution costs a point at each size (`NTT_COSTS`, `src/preset.rs`);
- the cheapest five, if their product holds the coefficient;
- otherwise the cheaper of the least five that hold it and the cheapest six. A sixth transform
  often costs more than a dearer size or two.

So a product's primes usually run at different lengths. Choosing by cost and not by length
matters: a radix-3 or radix-5 stage costs more a point than the core layers it stands for, and a
small transform's fixed costs are spread over few points, so 15·2^k costs more than 2^(k+4) at
every k and 60 points cost more than 64.

**How the pool was chosen.** `examples/pool_search.rs` takes every prime in range with 2^17
dividing p − 1 (395 of them) and proves by exhaustion that no five, six or seven give every
length to 2^23 coefficients its five cheapest primes (six where five do not hold a balanced
product) each within a quarter of the cheapest size there is. The crate's pool was the
cheapest of the pools of eight that do, by the work `ntt_sizes32` would choose from them: 1.1%
over five transforms of the least cost on average.

That was before 27 became a size. Only `P6` and `P8` have 3^3, and with 27·2^k the cheapest
size at some lengths, the crate's pool's worst transform is 1.26 of the least (its test bound is
63/50). Run again (2026-11-30) the search still finds no pool of seven, and ranks another pool
of eight first: mean work 1.0172 against the crate's 1.0176, taking 637009921 (3^5) and
998244353. The crate's pool is unchanged. The cost table is the target's, and the pool is
everyone's. Under WebAssembly's the pool's worst transform is 1.28 of the least and no 27 size is
chosen. Under x86-64's (the i7, 2026-11-30) it is 1.21, within the search's quarter (the test
bound is 5/4 there), with the same five lengths on six primes. Under that table the search does
find pools of seven within its quarter (24 of them), but the best has a mean work of 1.0249
against the crate's 1.0200: the pool of eight does less work and was kept.

**Reach.** Five primes hold balanced products to 2,359,296 limbs an operand, six from there. A
balanced product ends at 9·2^21 coefficients, the longest size six primes have; one with few
terms, which five hold, goes to 15·2^21. Past that the 60-bit tier takes it.

**A plan's points are under a line.** A caller whose memory is sized when it is compiled (BigBits'
static integers) needs every buffer bounded by a line in its lengths, and sizes chosen by cost
have no such line by construction: a prime may run well past the length. So the line is proved.
A plan for n coefficients, whatever its bound, has at most `POINTS32.0 · n + POINTS32.1` points
in all: 8n + 120 under the M1's table, 8n + 248 under the i7's, 9n + 39 under WebAssembly's,
each extra the least its slope takes. (One slope lower is no line: 7 takes an extra of
15,728,633 under the i7's table, and 8 one of 4,194,296 under WebAssembly's, whose 27-sizes are
priced out.) `POINTS32` sits beside each target's `NTT_COSTS` in `preset.rs`, and `size.rs`
proves it when the crate is built:

- the size choice is `const fn`s (`candidates`, `size_among`, `found32`), the ones `ntt_sizes32`
  runs, so the proof and the choice cannot differ;
- a prime's size changes only where n passes one of the pool's 150 sizes, and a line is
  tightest at the first n past one, so those n, with none and one, are all there is to try;
- a plan is some five of the primes or the six cheapest, so at each n the five largest sizes
  and the six cheapest are tried, which covers every bound without the bound's logic;
- a cyclic plan has five or six primes at n, under the slope.

A cost table that breaks its constants does not compile. Tables and scratch are a word a point
and a spectrum half, which is what the public constants say (`TABLE_SLOPE32`, `SCRATCH_SLOPE32`,
`SPECTRUM_SLOPE32`), with the slope doubled: **a public slope counts a limb of each of two
operands** (the user's choice, 2026-12-03), so operands of N limbs, whose n is 2 N, take
`SLOPE * N + EXTRA` words (16 N + 248 for the i7's tables) and a slope is the rows of N words a
static caller declares. `test_plans_are_within_their_linear_bounds` holds the plans' real lengths
to them. Most plans are well under: over every N by N product to 2^22 limbs under the i7's
table the tables take at most 7.25 words a limb of a + b, and 5.95 on average.

### 2.3 Arithmetic

**A product by a known factor** (a twiddle, a CRT constant) is one of two forms, and which is
the target's (`Red` in `field.rs`, one `cfg`):

- **Shoup's** (`Lazy`, every target but AArch64): w' = floor(w 2^32 / p), and
  x·w − hi(x·w')·p lies in [0, 2p) for any `u32` x. One high multiply where Montgomery's takes
  two.
- **The rounded one** (`Rounded`, AArch64): f = round(w 2^31 / p), the operand a signed value of
  the same residue (which the lazy ranges make free: a difference of two values under 2p is
  one), and the product in (−p, p) from NEON's rounding doubling high multiply, one
  instruction (`sqrdmulh`) where Shoup's high half takes two widening multiplies and a shuffle.
  17% of a convolution.

Every table holds w and its second word for the target's form (`factor`). The second words are
built without a division (`factors_on`).

**The lazy ranges.** A value is narrow ([0, 2p)) or wide ([0, 4p)). Every butterfly is written in
a few steps: `add` and `sub` take two narrow values to a wide one, `fold` takes wide to narrow
(`min(x, x − 2p)`, branchless), and the products take anything to narrow. Forward is
Gentleman-Sande, narrow to narrow; backward is Cooley-Tukey, wide to wide; so any number of
layers chain with nothing to count. A debug build asserts each step's range.

| Butterfly | Multiplies | Corrections |
|---|---|---|
| Radix 2 | 1 | 1 |
| Radix 3 | 3 | 4 |
| Radix 5, forward | 12 | 10 |
| Radix 5, backward | 12 | 11 |

The layer whose twiddle is 1 runs a `fold` in place of its multiply, in every form.

**The pointwise product** is a·b/2^32: Montgomery's reduction into (0, 2p) under Shoup's form,
and on AArch64 the same reduction on NEON's doubling high multiply, into [0, 4p), which the
backward transform takes.

| Where | Range | Value |
|---|---|---|
| loaded operand, forward in and out | [0, 2p) | the residue; the spectrum in the stages' order |
| pointwise product | [0, 4p) on AArch64, (0, 2p) elsewhere | a·b / 2^32 |
| backward out, a convolution's result | [0, 4p) | coefficient · n / 2^32 |

### 2.4 The network

A transform of n = a·2^k points runs up to three outer stages (a radix 5, then radix 3s: 27 has
three) and then the power-of-two core over the blocks they leave. Forward runs a stage's
butterflies and then its blocks; backward the blocks first. Everything is in place: no scratch,
no bit reversal, no inverse table.

The core has three kinds of layer:

- **Wide** (half-size at least a vector): two layers a pass. An odd count leaves the widest
  alone.
- **Narrow** (half-size under a vector): all in one pass, two vectors of points held in
  registers, each layer shuffling its halves apart and back.
- **Unit** (half-size 1): a fold for its multiply.

Past the tuning's `leaf_log` (2^12 points) the core goes depth first: a block's two widest layers
in one pass, then each quarter to its end. Under a radix stage, blocks shorter than two vectors
run each narrow layer across all the blocks at once.

**The load and the first layer are one pass** for a power of two of at least `load_top_from`
points (512) and an operand of at most n/2 + 1 limbs: the lower half is zero, so the widest
layer's butterfly is a copy and a multiply. A convolution 1 to 7% faster.

**The radix-5 stage** reads thirteen streams, more than the M1's prefetcher follows, and out of
cache runs at a third of its in-cache speed. From legs of `prefetch_from` points (2^18) it asks
for its streams itself: 4 to 8% of a convolution there, and 2 to 4% on the i7 (`prefetcht0`, from
the same 2^18; opened from 2^14 it costs 3% at 5·2^14 points). A spectrum's reordering asks for
its runs ahead the same way past `tile_ask_from` (8 MB): 12 to 25% faster on the i7 from 2^20
points. The core's passes, which read ten
streams, are slower with it.

### 2.5 Tables

A stage's table holds w and its second word as parallel arrays, contiguous, since a vector load
cannot stride. Each outer stage has its own, by radix and length. The core's layers are one
table for every length: `[h + j]` holds w^j for w a primitive 2h-th root, so the table for 2^k
is the front of the table for 2^(k+1). A table for n points is n pairs.

Tables are built when first needed, by doubling (each stretch of powers is the stretch before
times the base, so a vector takes several at once), and kept for the process in one cache a
prime behind a reader-writer lock: a product's primes run on whichever threads take them. The
caches are a build with `std`'s (a lock, `Arc` and `Vec`), with the constructors that read them;
a build without it has the lent form below alone, and the same kernels on it.

Every plan has a form on tables built in memory the caller lends instead (`Product::new_in`,
`Convolution::cpu32_in`, `SpectrumPlan::cpu32_in`): a prime's table is its transform's length
in words (`SliceNTTTwidles`), one prime's after another's, built when the plan is made. The plan
carries them untyped (`Lent::Pool`) and each prime's call takes its own; nothing shares them
between plans, and what a caller keeps to save the build is the plan, which takes every length
its tables hold (section 1). The cache is neither
read nor grown (`test_plans_on_lent_tables_leave_the_caches_alone` counts the fetches), and off
the pool nothing is allocated (`tests/no_heap.rs`). The build is 0.54 to 0.59 ns a point on the
i7 from 2^12 points, against a convolution's 8.5 to 12: 5 to 6% of a plan used once
(`profile_tables`), where a fetch from the cache is 35 to 63 ns. It is placed as a call is
(section 5): where it is, a prime after another, or on the pool with the primes side by side
(`build32`), which gains 1.1 to 1.5 times while the tables are in the cache and at most 1.15
past it, where five or six threads writing at once are bound by memory.

### 2.6 The CRT

`CRT32` is a const table of the pool's pairwise inverses and each odd part's inverse mod each
prime. For the primes a product chose, `CRT32::scaled` builds Garner's digits multiplied out:
digit j is its residue times one constant less each earlier digit times one, fifteen Shoup
products a coefficient for five primes and twenty-one for six, with each 1/n and the 2^-32 in
the first constant (a size's inverse is a shift and its odd part's constant, about 50 ns). The
digits are made in lanes over a block of `crt_block` coefficients (256), a digit at a time, so a
pass holds only that digit's constants; the limbs are made from them with 128-bit products on
64-bit targets (vectorized 8-wide in pure AVX-512F via `Avx512::assemble_wide8`, ~5.2 ns a
coefficient on Cascade Lake Xeon) and from 32-bit words elsewhere. About 3.4 ns a coefficient for
five primes on the M1, near a tenth of a product.

The signed form (`Bound::Signed`, for spectra) adds 2^bits mod each prime before the digits and
takes 2^bits off the 192-bit value after, so a negative coefficient comes out as two's
complement.

### 2.7 Lanes

The kernels are written once over a vector trait (`Lanes`): one lane, NEON and WebAssembly's
`simd128` (four), AVX2 (eight), AVX-512 (sixteen). The form is the build's, fixed at compile
time: NEON on AArch64, `simd128` where the build enables it, AVX-512 or AVX2 where the build does
(`-C target-cpu=native`, `-C target-feature=+avx2`). A generic x86-64 build asks the CPU and runs
the widest it has. Every form does the same steps on the same values, so they agree to the bit,
lazy excess included, and the tests hold them to the one-lane form with `==`.

The asking is the crate's own (`field::cpu`), by CPUID and XCR0 in `core` alone, so it needs
nothing of `std`: once, the answer kept in a byte that every later call loads. It reads bit for
bit what `std`'s `is_x86_feature_detected!` reads, and a test holds the two to each other. A wider
register counts only where the system keeps it across a switch: OSXSAVE, then XCR0's SSE and AVX
bits for AVX2, and its opmask and two ZMM bits as well for AVX-512. AVX-512 counts only with FMA
and F16C too, which `#[target_feature]` takes AVX-512F to bring and no CPU has to have with it.
Under SGX nothing is asked (CPUID faults in an enclave) and the kernels run a lane at a time. The
`#[target_feature]` wrappers are sound by what this finds, so a feature a wrapper enables is
asked for here with everything it brings.

AVX2 runs natively on the i7 (a Core i7-8750H), both asked of the CPU and compiled in, and agrees
with the one-lane form there. AVX-512 (F and DQ) was verified and benchmarked on a Cascade Lake
Xeon (2026-12-19, full suite + 500-case `test_any_tuning` + runtime `generic` dispatch): at 1M
limbs, AVX-512 is 1.23x faster than AVX2 on 30-bit `pool_product` (1t) and 1.19x faster on 60-bit
`wide_product` (1t, 1.16–1.19x at 8t).

### 2.8 Measured

A product on one thread, the 30-bit tier against the 63-bit crate it replaced (`cargo bench`,
2026-11-23):

| Limbs an operand | 3 × 63-bit | 30-bit | Primes | Gain |
|---|---|---|---|---|
| 2,048 | 471 µs | 97.6 µs | 5 | 4.8x |
| 32,768 | 11.2 ms | 2.03 ms | 5 | 5.5x |
| 131,072 | 53.0 ms | 9.16 ms | 5 | 5.8x |
| 524,288 | 249 ms | 42.2 ms | 5 | 5.9x |
| 2,097,152 | 1.59 s | 214 ms | 5 | 7.4x |

A 30-bit transform is 14 to 20 times faster a point than a 63-bit one, which more than pays for
five primes in place of three. The explicit NEON kernels are 1.7 to 2.4 times what the compiler
makes of the one-lane form. WebAssembly's `simd128` under V8 on the same machine runs a product
in 1.5 to 1.8 times native.

## 3. The 60-bit tier

### 3.1 The primes, and why 60 bits

| | p | p − 1 | log2 |
|---|---|---|---|
| `Q1` | 654594247596441601 | 4725 · 63 · 2^41 | 59.18 |
| `Q2` | 758498096421273601 | 4725 · 73 · 2^41 | 59.40 |
| `Q3` | 924744254541004801 | 4725 · 89 · 2^41 | 59.68 |

4725 = 3^3 · 5^2 · 7 is the least common multiple of the odd parts, so all three share every
size. Three are always enough and always needed: their product is about 2^178.3, so a shorter
operand can have about 2^50.26 limbs, and two would be under 2^120. All are 1 mod 2^32, which
the GPU uses to save a multiply.

Each bit taken off a prime doubles the room above it in a 64-bit word, and 60 bits is where a
radix-5 stage needs no correction inside:

| Prime under | A word holds | Radix-2 layers a correction |
|---|---|---|
| 2^62 | 4p | 1 |
| 2^61 | 8p | 2 |
| 2^60 | 16p | 4 |

**They must stay above 2^59**, which the list asserts, though nothing else fails loudly under it:
F = floor(2^123 / p), from which every second word made at run time comes, must fit a word; a
limb must be under 32p for the load's conditional subtracts from 16p to reach; and the quotient
step's bound (below) is 65/64 p. A word holds 19.95p of `Q3`, so the schedule's 16p is all
there is to spare.

### 3.2 Arithmetic

- **A product by a root is Shoup's**: a root is the pair [w, wq], wq = floor(w 2^64 / p), and
  x·w − hi(x·wq)·p lies in [0, 2p) for any x. Three multiplies where Montgomery's product of two
  unknowns is four: 1.28x on a transform. Second words made at run time take one wide multiply
  by F, with no division.
- **The pointwise product**, the one product of two unknowns, is Montgomery's reduction without
  its last subtraction. Its second operand is first brought under 2p: on AArch64 by one step on
  its quotient (the word's top twelve bits times floor(2^72 / p), four instructions for nine, a
  fifth off the pointwise product), elsewhere by three conditional subtracts, which vectors do
  cheaply. This is the one thing the tier does differently by target (`QUOTIENT_STEP`), and it
  changes lazy words, not residues.
- Laziness pays here too: the same passes fully reduced take 2.04 times as long.

### 3.3 The network

**A twiddle a block, not a butterfly.** A block of m points is a polynomial mod z^m − c. The
whole buffer starts as c = 1, and each stage splits a block by c's roots: an outer stage of radix
r twists leg i by ρ^i and runs a length-r transform on constants; a core layer maps (x, y) to
(x + s·y, x − s·y) for s = √c. A wide layer reads one root for a whole block.

- **Outer stages**, up to four, the largest prime first: 21 is 7 then 3, 25 is 5 then 5, 27 is 3,
  3, 3, 45 is 5, 3, 3 and 135 is 5, 3, 3, 3. A block under the stages twists by the root of its
  *frequency*, not its place; the two agree under one stage and part at the third.
- **Backward is the transpose** on the same roots, as in the 30-bit tier: n·x[−j], made up for by
  the negated load. Its bound doubles a layer, so a two-layer pass brings its one sum of sums
  back from 16p with two conditional subtracts.
- **Roots of one are not multiplied by.** The outermost stage is untwisted, and a power of two's
  top pass has one product in four points. Forward, a product is also what brings a point into
  range, so the load hands those passes limbs already under 4p (2p for a mixed size).
- **An odd count of layers takes its top three in one trip** from `top8_min` points (2,048): five
  products in eight points, a tile at a time, where a pass for the lone layer cost a whole trip
  over the buffer.
- **The radix-9 trip** (`trip9`, from blocks of 2^19 points): where a block's stage and its
  thirds' are both radix 3, they run as one trip over the block, a tile of its ninths at a time.
  The same steps and words as two passes. It saves a trip, which a pass on a wide pool waits for,
  and nothing on one thread.

**The radix-7 stage** takes eight products by constants for seven points (radix 5 takes five):
the six legs' pair sums and differences each meet a 3 by 3 circulant, done as its mean (one
product) and three products on differences. It is only ever outermost (7 and 21 are the parts
with a 7), so it is never twisted; the dearest radix goes where the twists are by one. From leg 0
under 4p every output is under 16p with no correction inside.

**Backward stages take their legs under 4p as they come** (radix 3, 5 and 7): a product takes any
word, so only what is added to leg 0 has to come back into range. Their bounds sit at the edge,
so a fold left out fails the release tests too.

### 3.4 The lazy schedule

Forward takes and leaves [0, 16p). A step adds to the bound of the points it does not multiply
(2p a layer, 4p a radix-3 stage, 8p radix 5, 12p radix 7), and those points are brought back
under 8p where the bound would pass 16p: every four layers of the core, and under 4p before a
radix-7 stage. Backward takes [0, 4p), keeps to it between passes, and leaves [0, 16p): its last
step has nothing after it, and the CRT takes any word. The pointwise product takes two spectra
under 16p and leaves under 3p.

### 3.5 Tables

An outer stage's twiddles are constants. The core's table holds `T[m + i]`, the root of block i
of the layer with m blocks (the roots in bit-reversed order), and the table for 2^k is the front
of the table for 2^(k+1). Under an outer stage each block has its own c, so its table is T times
a root of c a layer. Tables are cached by the block's twist in lowest terms, so blocks of
different sizes with one twist share one: 173 kinds in all. Two words a root, so about 2n words
a prime for one size: 96 bytes a limb of the largest operand, for the process.

**`leaf_roots64`** is for a caller short of memory: the tables stop a 64th of a leaf from the top,
and each leaf makes its own roots in its thread's buffer. The same words, 12 to 18% slower (a
root a point at about 16 instructions, where a leaf does about 5 a point a layer); a product of
2^24 limbs on one thread holds 2.18 GB where it held 3.77. Calls on files always run with it.

**Lent tables** (`Product::new_in`, `Convolution::cpu64_in`, `SpectrumPlan::cpu64_in`). A
transform of n = odd·2^k points has `odd` blocks under its outer stage, each with its own twist
and so its own table, and no pass reads past a block's 2^k roots. So a prime's lent tables are
exactly n roots, block i's at `[i·2^k..][..2^k]` (`SliceNTTTwidles64`): 2n words a prime and 6n a
plan, with no map and nothing shared between sizes. Each is filled as the cache's is
(`fill_core64`, with its roots a layer on the stack, not in a `Vec`). They are whole whatever
`leaf_roots64`: `with_tables64!` takes a lent table before it asks about short ones, so a lent
plan touches neither the cache nor a thread's leaf buffer. A short lent form is not built
(`plans/open.md`). The build is 2.1 to 2.9 ns a point on the i7, against a convolution's 27 to
38 from 2^14 points: 6 to 10% of a plan used once (`profile_tables`). The cache's fetch is a
lookup a block, so 62 ns at a power of two and 12.5 µs at 135·2^11, still under a thousandth of
that convolution.

On the pool (section 5) the three primes' tables are built side by side, each prime's blocks
side by side while a run of them is over a light pass's grain (`cut_light`, `fill_blocks64`),
and a block's table over that grain in two: its top layer beside the layers under it, which are
as many roots (`fill_core64_cut`). A layer is not cut further, since each half of one is made
from the half before it. The cut inside a table is what a power of two has, being one block: its
build gains 1.4 to 1.9 times with it where the three primes alone gave 1.0 to 1.7. On the i7
each preset's build is 1.15 to 3.1 times faster than one thread's from its floor with the calls
apart, most at composite sizes in the cache (3.1 at 15·2^13 points on twelve threads), and 1.3
to 1.8 past the cache, where the build writes at about 10 GB/s and memory bounds it. The cache's
own build (`fill_core64`) is never joined: it runs under the cache's lock.

### 3.6 Sizes

`ntt_size64` takes the least size at or above the length, with no cost table: a mixed size costs
2 to 9% more a point than a power of two, and the least size is the cheapest for what just fits
it at every length this tier serves.

The least size is within a ninth of the length (the widest gap is 9·2^k to 10·2^k), so this
tier's buffers are under lines too, the same on every target: for n coefficients, tables and
scratch side by side (6 words a point) under 7n + 6, scratch with the primes in turn (4) under
5n + 4, a spectrum (3) under 4n + 3. They hold to 135·2^38 coefficients, where the sizes thin
out (the primes share only 2^41, and the next size is 21·2^41), and are proved when the crate is
built as the pool's are (`size.rs`, `POINTS64_REACH`). The public slopes are twice these, a limb
of each of two operands as the pool's are: 14, 10 and 8.

Each odd part beyond 1, 3, 5, 9 and 15 was built and timed against padding to the sizes above it
(`profile_sizes64`):

- **7**: 2.5 to 9% faster than either neighbour on one thread, 4 to 18% on the pool from about
  half a million limbs.
- **21** and **25**: 4 to 15% faster on one thread at every length, and 1 to 26% on the pool.
- **45** and **135**: level on one thread where this tier runs (millions of limbs); faster on
  four and eight threads, where a pass waits on memory and they have 6.7% fewer points.
- **27**: 1 to 3% on one thread from about 220,000 limbs, 2 to 8% on the pool.
- **15**: the one close call. On one thread it is 1.5 to 2.5% slower than 2^(k+4) where this
  tier runs; on four and eight threads it is 1 to 6% faster at an even k and level to 3% slower
  at an odd one, with 6% less memory either way.
- **11** lost to the size above it everywhere and was removed (`history.md`).

### 3.7 Lanes and kernels

`Lanes64` is the tier's vector trait: one word, WebAssembly's two, AVX2's four, AVX-512's eight
(F and DQ). NEON has no 64-bit multiply, so AArch64 runs a word at a time. None of the vector
sets has the high half of a 64 by 64 product, so each makes it of four 32 by 32 products
(`Avx2x64` and `Avx512x64` use `vpshufd $0xF5` with an overflow-free carry reduction so LLVM keeps
splat-multiplier `mul_hi` vectorized rather than scalarizing to `mulq`, and override `mul_lo_p` /
`sub_mul_lo_p` / `sub_mul_hi_p` for `p = 1 + ph·2^32`). Under WebAssembly the two lanes are 1.2 to
1.3 times a word at a time.

On the i7 (2026-11-30) AVX2's four lanes and a word at a time are level on what a caller runs, and
AVX2 stays the build's form. A whole 60-bit product of 32,768 to 2^21 limbs is within 1% either way
on one thread and on two and four; a word is 1 to 2% ahead on six threads and AVX2 2 to 3% ahead on
twelve, where two threads share a core's scalar multiplier. The pieces differ more: a word is 4 to
5% faster on a power-of-two convolution and level at odd sizes, a forward transform is 2 to 9%
faster in lanes and a backward one 3 to 4% slower, and the CRT is 18% faster in lanes, which pays
for the convolutions in a product.

A butterfly is written once over N legs and swept over a pass by `sweep_on` (vectors, then what a
vector leaves, then words). Several passes share one trip over a buffer by tiles of 512 points of
every leg, which stays in the cache while each pass is swept over it. A butterfly of eight legs
was tried instead and was slower (27 live values in 29 registers).

### 3.8 The CRT

`CRT64::scaled(n)`: Garner's three digits multiplied out, six Shoup products a coefficient with
1/n and 2^-64 in each prime's first constant, the digits lazy until each is brought under its
prime, then three limbs by sums with carries. The primes are kept as code constants: each is a
few set bits, which the compiler multiplies by more cheaply than a word.

### 3.9 On the pool the tier waits on memory

On one thread a transform is bound by its arithmetic: 0.28 to 0.29 ns a point a layer at every
size from 4,096 points to 2^24. On eight threads every pass over a 64 MB buffer takes 0.25 to 0.28
ns a point whatever it computes, which is 64 GB/s, the M1's bandwidth. So a pooled transform pays
for its trips over the buffer, which is what the trips above save, and why the first pass takes
the limbs itself where it is cut for the pool (each tile loaded and then swept).

A block's pass and the passes under it can also share one trip (`trip`, `trip_layers`: 4 or 6
layers). On the M1 it was 5 to 11% of a transform on eight threads from blocks of 2^22 points,
nothing on four and 3.5 to 7% slower on two, and under the presets it reads within 1% of nothing,
so no M1 row has it. On the i7 it pays from four threads, and its rows for four, six and twelve
have it from blocks of 2^20 points: under them a 60-bit convolution of 2^22 points is 11, 13 and
18% faster, one of 2^23 points 6, 10 and 16%, and a product of 2^22 limbs an operand 3, 8 and 13%;
from 2^18 to 2^21 points it is level. On two threads it is level everywhere. The tuner's sweep, on
convolutions from 2^20 points, chose 2^18, but a transform whose top block is 2^18 points is 10 to
22% slower with it, so it was read again from 2^18 up.

### 3.10 Measured

One prime, one thread, nanoseconds a point, against the 63-bit crate:

| Points | 63-bit forward | 60-bit forward | | 63-bit convolution | 60-bit convolution | |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 10.9 | 3.3 | 3.3x | 34.5 | 11.9 | 2.9x |
| 65,536 | 17.1 | 4.5 | 3.8x | 53.2 | 15.0 | 3.5x |
| 2^20 | 24.2 | 5.7 | 4.2x | 75.4 | 19.0 | 4.0x |
| 2^24 | 67.6 | 7.0 | 9.7x | 199.4 | 23.0 | 8.7x |

**Where the tiers cross** (`wide` in each preset row), by limbs of one operand, the 60-bit tier's
product against the pool's: on one thread 14% faster at 2^23 and 2% slower at 2^22; on two
level at 2^22 and faster at 3·2^21; on four and eight 13 to 22% faster at 2^22 and level at
3·2^20. The 60-bit tier's tables are twice the pool's, so a tie goes to the pool. Smaller
products are the pool's by far: at 65,536 limbs it takes 61 ns a limb against 110.

On the i7, where the pool's tier has AVX2's eight lanes and the 60-bit tier four, the pool holds
out longer: on one thread the two are level at 2^23 limbs (0.7%) and the pool is 18% faster at
3·2^21, so the one-thread row never changes tier; on two threads the 60-bit tier is 12% faster at
2^23 and 3% slower at 3·2^21. From four threads the rows have `trip` (3.9), which is the 60-bit
tier's alone: with it, on four threads that tier is 20% faster at 2^22 and 2 to 4% at 3·2^20 and
2^21 (under the 5% it must win by); on six and twelve 14 to 22% faster from 2^21 to 3·2^20 and
level to 3% at 3·2^19, so those rows change tier from 2^21 limbs.

## 4. Spectra

A `SpectrumPlan` keeps operands transformed on every prime of a plan, so a batch of products
that share operands transforms each once and inverts each result once. Under it:

- **What a spectrum holds.** `deg`, the factors of 2^-32 (2^-64) its words carry a coefficient:
  each pointwise product adds one, a term of another count gets R^Δ folded into its constant, and
  `invert` takes them off in the CRT's constants. `wide`, whether a 60-bit forward left words
  under 16p, which `invert` reduces first. `reach`, the coefficients its terms span. `fresh`: a
  zeroed spectrum is written by its first term, not added to. 32-bit sums are kept narrow, since
  two 4p words would overflow a lane.
- **The shift.** The load puts limb j at slot n − j, so a spectrum is of x(w^−f), and shifting a
  product up by d limbs multiplies slot s by W^f(s) with W = w^(n−d). With slot s = b 2^t + q and
  q = h·L + l, that is T[l]·R(b, h): a table of L points (the tuning's `twist_run`, 1,024 on the
  M1) built by doubling, and one constant a run. A shift of a part of a limb folds its 2^ρ into
  R.
- **The band rule.** A band [from, from + len) is exact if and only if from + len ≤ min_len and
  from + min_len ≥ reach: each prime's size is at least min_len, so what wraps lands under
  reach − n_p ≤ from. It is what a middle product reads.
- **Bounds.** `Bound::Terms`, `Bits` or `Signed` sets the primes: five or six of the pool, or the
  three 60-bit ones. Both tiers hold 2^177 either side of zero.

A spectrum's forward transform counts its primes' points as work for the pool's floor; a term
counts those over 3 (shifted) or 5 (plain) on the 30-bit tier and over 2 or 3 on the 60-bit,
which is a term's time against a forward transform's.

## 5. Threads

The crate runs on the calling thread unless the tuning says otherwise, call by call, and one
function decides (`placed` in `lib.rs`). Each call hands it its work in the points its transforms
go over: a transform of n points is n, a convolution 3n, a square 2n, a 30-bit product its primes'
convolutions plus 3/8 of a forward transform for its multi-prime CRT pass, a 60-bit product its
primes' convolutions, and building a plan's lent tables their roots over `TABLES32` (5) or
`TABLES64` (4), counts measured on the i7 (`guides/tuning.md`). Under the tier's floor
(`pool_from`, `pool_from64`) the call runs where it is and nothing splits (`pool_budget = 1`). Over
it the call runs on rayon's pool: taken there once from a thread outside it, or run in place from
one of its threads, with a crate-private graduated worker budget (`pool_budget_for` in `lib.rs`).

`pool_budget_for` scales logical workers from `work / floor` (`(work * 6) / floor`, clamped to
`[2, pool_threads()]`) and multiplies by `STEAL_OVER = 4`, promoting to `usize::MAX` for full-pool
work-stealing once `w >= pool` or `tasks >= 2 * pool`. Opening at `6 * 4 = 24` stealable tasks
divides evenly across both 3-prime (`(8, 8, 8)`) and 6-prime (`(4, 4, 4, 4, 4, 4)`) plans as well
as 2-way convolution pairs, promoting `2–12`-thread pools (homogeneous SMT and heterogeneous P+E
alike) to full work-stealing right at `1× floor` while still bounding wide `16–64+`-thread servers
smoothly with work without waking idle threads or requiring platform-specific topology probing.
Sub-pool budgets partition proportionally across prime fan-out (`primes32`, `primes32_sqr`,
`join3`), transform block splits (`each_block`, `core_halves`), and linear stretches (`halves`,
`each_stretch`, `each_facing`, `carry_stretches`), stopping once `budget <= 1` so outer prime
concurrency is preferred before inner splits.

Rayon is the `std` feature's. A build without it has no pool: `placed` runs every call where it
is with the tuning it was given, so nothing below it splits, and `join` runs its two sides in
turn. Nothing else differs between the two builds on a path a lent plan runs
(`tests/no_std.rs` holds them to one digest of every word), and one thread's product takes the
same time in both: over four pairs of runs on the i7 the build without `std` took 0.98 to 1.04
times the other's, 2^14 to 2^20 limbs on both tiers, but for one pair at 1.06 to 1.09 on the
60-bit rows.

On the pool a product's primes and a convolution's two forward transforms split first (consuming
`pool_budget` proportionally); a block of one transform splits from `split_from` points (4,096)
while budget remains; and passes that are not transforms (loads, pointwise products, a stage's
butterflies, the core's widest layers, the CRT) are cut into stretches by a `Cut` a kind of pass
capped by the remaining budget.

The floor is high on purpose, about a hundred microseconds of work. A split near break-even is a
gain when the pool's other threads are awake and a loss when they have gone to sleep, which they
do within microseconds of the caller doing something else: with 200 microseconds of the caller's
own work before each call, a 4,096-point convolution on two threads took 1.39 times its time on
one. The crate cannot see which it is, so it stays off the pool until a call gains either way.
Under a caller's own tasks, as many products at once as threads, the crate's splits give nothing
(0.99 to 1.03), and cost little. What only the crate can do is split inside one large call: a
product gains 2.6 to 3.5 times on four threads that way, where a prime's convolution a task gains
2.0 to 2.9.

On the M1, whose four slow cores hold up what waits on them, a pool of eight threads is slower
than a pool of four from the floor to about half a million points, and a call from outside the
pool pays 5 to 37 microseconds to be handed over. Both are the caller's choice; the README says
how. With the 30-bit CRT pass counted in `Plan::work` and `STEAL_OVER = 4` active on `8t`, the M1
rows sit at `pool_from = 36,864 / 49,152 / 96,000` and `pool_from64 = 19,200 / 27,648 / 64,512`
for 2 / 4 / 8 threads, eliminating the 4,096-limb `Product::sqr` `4t → 8t` serial-fallback cliff
while keeping every work kind free of regressions against one thread.

On the i7 (six cores, twelve threads, all alike) the floors are higher and nearly flat across
widths: `pool_from` sits at 73,728 points of work on two, four and twelve threads and 61,440 on
six, and `pool_from64` at 25,920 on two, four and six threads and 30,720 on twelve (against the
M1's 36,864 to 96,000 / 19,200 to 64,512). With the calls apart, the M1's pool gains from about a
12,000 to 32,000-point convolution, where the i7's gains from a 20,480 to 24,576-point convolution,
about 300 to 350 microseconds on one thread at base clock: its sleeping threads are slower to wake.
Over the floor it gains more, having more cores: a 30-bit convolution of 262,144 points gains 1.8
times on two threads, 3.1 to 3.4 on four, 4.0 to 4.3 on six and 4.5 to 4.9 on twelve (both ways of
calling, and up to 5.6 times on 60-bit). Twelve threads lead six cleanly from medium sizes up, and
they split blocks from 8,192 points where the others split from 4,096. A reordering gains less than
its time says (`REORDER_WORK`, `guides/tuning.md`).
