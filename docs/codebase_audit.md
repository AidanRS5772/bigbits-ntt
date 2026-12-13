# Engineering audit of `bigbits-ntt` and its BigBits integration

> **Audit Metadata**
> - **Target Crate:** `bigbits-ntt` (`HEAD` `ad3ab35`, Rust edition 2021, tested with Rust 1.95.0)
> - **Consumer Audited:** `../BigBits` (`big_bits` v0.1.0, currently pinned to `bigbits-ntt` rev `ce3e1e22cac487e746c3c26490effaa23690f89f`)
> - **Review scope** covers the source at `ad3ab35`, the local BigBits consumer, the original audit’s proposed fixes, and its performance estimates. The test matrix distinguishes the original runs from the follow-up checks.

---

## 1. Executive Summary & Coverage Map

### High-Level Health Assessment
The highest-priority findings are the missing release checks on safe, low-level transform calls (`COR-15`), the file mapping contract (`COR-09`), and incorrect 60-bit spectrum results (`COR-01`). A four-coefficient calculation through the public API produced a wrong result in an optimized build. The high-level CPU plan constructors and the hidden `dev` entry points have different validation paths.

### Follow-up findings

| Finding | What the review established |
|---|---|
| `COR-01`, `COR-04` | Native debug and release probes confirmed the forward-accumulator and degree failures. Repeatedly squaring the one-limb value 1 gives a wrong result on the 33rd square in release. |
| `COR-05` | The empty-input defect also affects both CPU tiers. A nonempty linear plan accepts an empty input paired with an operand longer than its transform, then passes the longer operand to the loader. |
| `COR-15` | Safe functions in `dev` can pass incompatible twiddle tables to unchecked loads in release. Validate the table and transform together before entering the kernels. |
| `COR-16` | A 65-coefficient 30-bit spectrum plan returned `TooLarge` for a bound that six available primes hold. The search tries only one six-prime combination. |
| `COR-17` | On wasm32, a valid batch panicked while *estimating work* for pool placement. Its plans and buffers fit. The fix for `COR-03` alone would leave this failure in place. |
| Section 6, Part B | Chunking is a design proposal. Plan reuse, last-chunk padding, parallel tail writes, and the device scratch budget affect both correctness and the cost model. The cited NTT speedups require measurement. |

The repository’s published API is frozen pending a maintainer decision (`CLAUDE.md`, “Public API”). The API and integration sections describe proposals. The existing timing report measures workloads inside this crate. BigBits end-to-end performance and stack savings still need consumer measurements.

### Live Verification & Multi-Target Test Matrix
Executed on Apple M1 (`aarch64-apple-darwin`, Rust 1.95.0, Node v26.13.1 for WASI):

| Command | Result | Key Observation |
|---|---|---|
| `cargo test --lib` (`aarch64-apple-darwin`) | **PASS** (`54 passed, 16 ignored`) | Full CPU NEON 30-bit + 60-bit suite passes |
| `cargo test --test no_heap` | **PASS** (`5 passed`) | Zero heap allocations on lent plans |
| `cargo test --no-default-features --test no_std` | **PASS** (`2 passed`) | `no_std` digest agrees with `std` |
| `cargo test --features files --lib -- file` | **PASS** (`1 passed`) | File mmap multiplication passes |
| `cargo test --doc` | **PASS** (`19 passed`) | All rustdoc & README doctests pass |
| `cargo test --features wgpu --lib -- device` | **PASS** (`18 passed`, no GPU adapter in sandbox) | Mock / `NO_DEVICE` paths only; hardware shader run needed outside sandbox |
| `cargo clippy --all-targets --all-features -- -D warnings` | **PASS** (0 warnings) | Host target, all Cargo target kinds, with all features enabled |
| `cargo check --no-default-features --target wasm32-wasip1` (`±simd128`) | **PASS** | Compiles cleanly |
| `cargo test --target x86_64-apple-darwin --lib -- test_the_cpu_is_asked_as_std_asks test_vector_lanes_agree_with_one` (`±ROSETTA_ADVERTISE_AVX=1`) | **PASS** (`2 passed` each) | Scalar and AVX2 SIMD lane parity verified under Rosetta |
| `wasm32-wasip1` (`+simd128`): `test_ntt_size64`, `test_vector_lanes_agree_with_one` | **PASS** | WASM SIMD128 30-bit and 60-bit lanes verified |
| `wasm32-wasip1` (`+simd128`, debug): `test_plans_are_within_their_linear_bounds` | **FAIL (LIVE PANIC)** | **`src/convolution.rs:412:30: attempt to multiply with overflow`** (`COR-03`) |
**Follow-up checks on the same revision**

- `cargo test --offline --features files,wgpu --lib` passed 72 tests with 16 ignored inside the sandbox. Hardware cases that reported “no adapter” returned early. A separate run on Apple M1 Metal passed `test_device_products_match_schoolbook`.
- `cargo test --offline --no-default-features --test no_std` passed both tests. The wasm32 SIMD debug linear-bounds test failed again. A separate wasm32 debug program reproduced the placement-counter overflow in `COR-17`.
- Temporary callers exercised the public CPU constructors and arithmetic in debug and release. Relevant inputs and outputs appear with the findings. The new `dev` table and file mapping findings came from tracing preconditions in source.
### Evidence review at `ad3ab35`

The runtime observations below come from the runs recorded above. This comparison adds source and test analysis only.

| Findings | Supported conclusion and limits |
|---|---|
| COR-01, COR-04 | Native release callers returned wrong coefficients for accumulation into a forward 60-bit spectrum and for the 33rd square of one. The fused parity test initializes both accumulators with `zeroed()` (`src/tests.rs:2085`). GPU and per-SIMD failures remain unverified. Band and reach additions are unchecked. The scale helpers already widen the degree operands to signed `i64` before subtraction (`src/spectrum.rs:820–827`). |
| COR-02, COR-03, COR-17 | Product length overflow produced a bogus release plan. Explicit-tier convolution rejected the oversized request with an inaccurate coefficient count. The two wasm32 debug panics occurred in different calculations. COR-03 concerns buffer sizing. COR-17 concerns pool placement for a batch that fits. Its release arithmetic can change scheduling, with no recorded coefficient error. |
| COR-05, COR-06, COR-07 | The accepted empty-factor call panicked on both CPU convolution tiers in debug. The GPU64 empty read is specific to column loading. Equal physical layouts allow cross-plan use, but the COR-06 example gives no incorrect coefficient. The rejection test uses different physical lengths (`src/tests.rs:2243`). COR-07 establishes a zero-length plan contract mismatch. |
| COR-08, COR-12, COR-13 | Missing binding layouts, double workgroup storage for a paired tile, and narrowing per-dispatch indices are source-supported concerns. Immediate initialization panic, failure of every multiplication, and index wrap from host length alone exceed the evidence. One M1 Metal schoolbook run passed. Sandbox hardware tests could return early. |
| COR-09, COR-15 | Path checks cannot ensure stable file mappings throughout a call. The safe low-level transform checks table coverage only in debug before an unchecked kernel. Both findings rest on source traces. No specific crash outcome or ordinary high-level plan failure was demonstrated. |
| COR-10, COR-11, COR-14 | A one-worker pool can take the pooled path when a placement threshold is reached. Elapsed-time impact is unmeasured. The inconsistent x86 feature mask is hypothetical. Signed CRT construction is crate-private. The soft-float limitation is documented and the GPU fault-scope and caching concerns are source-based. |
| COR-16 | A feasible six-prime plan was rejected on AArch64. The search checks one six-prime combination. The linear-bounds test examines only successful 30-bit searches (`src/tests.rs:3174`). |
| OPT, API and INT estimates | The 21–32% batch gain was measured within this crate. BigBits throughput, compiled stack high-water marks, and the proposed chunking crossover still require measurements. The cited BigBits accumulator starts zeroed. |

### Additional correctness concerns

- **Large shifts on 32-bit hosts (source finding).** A whole-limb shift is clamped to `usize::MAX` before reduction modulo the transform length. This can change the cyclic position independently of reach overflow. An observable wrong coefficient through an accepted inversion band remains unverified (`src/spectrum.rs:516, 829–831`).
- **Existing output on file-operation failure (source finding).** Even with distinct paths, output creation truncates an existing destination before reservation and mapping finish. Cleanup removes the destination unless the final flush succeeds. The file tests cover preservation of an existing scratch file (`src/files.rs:57–75, 90–104`, `src/tests.rs:4782–4786`).
- **Dropped GPU `fault` on `fresh` short-circuits in `Spectrum` (source finding).** If a GPU `forward()` fails (`x.fault = Some(err)`) and `x.mul_assign(&zero)` sets `x.fresh = true` while preserving `x.fault` (`src/spectrum.rs:704–708`), passing `x` into `acc.mul_add(&x, &y)` (`src/spectrum.rs:513`) or `acc.mul_add_terms(...)` (`src/spectrum.rs:675`) short-circuits on `x.fresh` and drops `x.fault`; similarly `zero.mul_assign(&faulted_y)` (`src/spectrum.rs:701`) drops `y.fault`. Tracked alongside GPU fault-handling fixes in `COR-14`.
- **Chunked plan reuse (proposal updated inline).** Section 6 Part B.2 has been updated inline to guard `la == 0 || lb == 0` before `short - 1` in `takes()`, compute `call_lanes` from the actual call's chunk count, bound last-chunk padding in Part B.3, and reconcile `src/gpu.rs:2998`'s `3 * n + y` scratch constraint.

### Full Codebase Coverage Map

| Repository | Files Audited | Coverage Notes |
|---|---|---|
| `bigbits-ntt` — Core Library | `Cargo.toml`, `src/lib.rs`, `src/preset.rs`, `src/size.rs`, `src/field.rs`, `src/twiddles.rs`, `src/transform.rs`, `src/crt.rs`, `src/convolution.rs`, `src/spectrum.rs`, `src/files.rs` | 100% read line-by-line, including all `unsafe` SIMD blocks, `no_std` gates, `dev` exports, and `const` proofs |
| `bigbits-ntt` — GPU & Shaders | `src/gpu.rs`, `src/gpu.wgsl`, `src/gpu64.wgsl`, `src/gpu64_native.wgsl`, `src/gpu64_pairs.wgsl` | 100% read: bind layouts, workgroup storage schedules, WGSL codegen, `Mode64::Kept`/`Rows`/`Out`, carrying CRT, spectrum ops |
| `bigbits-ntt` — Tests, Benches, Examples, Docs | `src/tests.rs`, `src/profile.rs`, `tests/no_heap.rs`, `tests/no_std.rs`, `benches/ntt.rs`, `examples/{api_tour,out_of_ram,pool_search,tune}.rs`, `README.md`, `CLAUDE.md`, `docs/design/{cpu,gpu,history}.md`, `docs/plans/{bigbits,open,cubecl,cuda}.md`, `.prof-opt/2026-12-04-public-api/final.md` | Full coverage of test invariants, profiling baselines, historical rejected ideas, and open plans |
| `../BigBits` — Consumer Call Sites | `Cargo.toml`, `src/utils/mod.rs` (`NTT_ONE`, `NTT_POOL_LEAST`, `ntt_calm_under`, `on_pool`, `ntt_tuning`, `ntt_off_pool`), `src/utils/mul.rs` (`ntt_spectrum_plan`, `ntt_spectrum_words`, `ntt_entry_dyn*`, `ntt_entry_static*`, `dyn_large_priced`, `ntt_mid_mul_*`, `ntt_batch_*`), `src/tuning/schema.rs` (`ntt` section), `src/tuning/tuner/sections/ntt.rs`, `src/tests/test_tuning.rs`, `src/tests/test_batch.rs`, `tests/{no_std,static_no_pool}.rs`, `docs/{ntt_integration,mul}.md` | Every `bigbits_ntt::*` import, tuning mirror, static scratch bound, and dispatch site verified directly |

---

## 2. Master Findings Index

| ID | Axis | Title | Severity / Impact | Confidence | Status | Target Phase |
|---|---|---|---|---|---|---|
| `COR-01` | Correctness | Silent 60-bit `Spectrum` corruption & underflow after `mul_add*` on `forward()` (CPU & GPU) | **Critical** | High | Modified | Phase 1 |
| `COR-02` | Correctness | Unchecked `len_a + len_b - 1` wraparound in `plan()` / `Product::new` and `plan_of()` | **Critical** | High | Accepted | Phase 1 |
| `COR-03` | Correctness | 32-bit (`wasm32`) `usize` overflow in 60-bit `least_size64` / `cyclic64` (live test panic) | **High** | High | Modified | Phase 1 |
| `COR-04` | Correctness | Unchecked `from + len`, `reach`, and `deg: u32` overflow in `Spectrum` | **High** | High | Modified | Phase 1 |
| `COR-05` | Correctness | Empty-slice panics in CPU32/CPU64 linear convolutions and GPU64 `Rows64::chunk` | **High** | High | Modified | Phase 1 |
| `COR-06` | Correctness | `SpectrumPlan` identity check omits `min_len` & `bound`, mixing incompatible plans | **Medium** | High | Accepted | Phase 1 |
| `COR-07` | Correctness | `SpectrumPlan::forward` accepts 1-limb input on `min_len == 0` plan | **Medium** | High | Accepted | Phase 1 |
| `COR-08` | Correctness | GPU `open()` & `chunk_terms()` leave missing bind layouts when `max_storage_buffers_per_shader_stage < 7` | Conditional | High | Modified | Phase 1 |
| `COR-09` | Soundness | `files.rs` `memmap2` file-lifetime soundness, hard-link aliasing in `apart()`, destructive truncation & `off_t` cast | **High** | High | Modified | Phase 1 |
| `COR-10` | Performance | `placed_past` sets `on_pool = true` inside 1-thread rayon pool (`BigBits::set_threads(1)`) | **Low** | High | Modified | Phase 1 |
| `COR-11` | Correctness | x86 `cpu::features` missing AVX/AVX2 gates; `ScaledCrt*::limbs` ignores signed bias | **Low** | High | Modified | Phase 1 |
| `COR-12` | Correctness | 30-bit GPU paired `TileFwd` (`pair = true`) exceeds `max_compute_workgroup_storage_size` | **High** | High | Accepted | Phase 1 |
| `COR-13` | Correctness | Per-dispatch WGSL index and uniform-offset limits in GPU `crt_kernel64` / `Job::push` / `TableSpec64` / `spectrum_terms*` | Conditional | Source review | Narrowed | Phase 1 |
| `COR-14` | Correctness | `aarch64-unknown-none-softfloat` build break; `cyclic32/64` error precedence; `Gpu::scoped`/`pipeline` & `Spectrum` `fresh` fault drops | **Low** | High | Modified | Phase 1 |
| `COR-15` | Soundness | Safe `dev` transforms, convolutions & table builders omit release size/table/buffer validation | **High** | Source trace | Expanded | Phase 1 |
| `COR-16` | Correctness | Feasible six-prime spectrum plan rejected | **Medium** | Reproduced | Added | Phase 1 |
| `COR-17` | Correctness | Batch work estimate overflows on wasm32 | **Medium** | Reproduced | Added | Phase 1 |
| `OPT-01` | Optimization | 1D overlap-add chunked multiplication in `Product` (`l >> s` & tier/VRAM boundaries) | **High** | High | Accepted | Phase 3 |
| `OPT-02` | Optimization | Halve scratch footprint & compact cache layout for squaring (`Product::sqr` / `Convolution::sqr`) | **High** (mem) / **Medium** (speed) | High | Accepted | Phase 4 |
| `OPT-03` | Optimization | Serial 30-bit shared second-buffer (~40% scratch cut); optional prime-sequential `mul_low_mem` | **High** (mem) | High | Modified | Phase 4 / 5 |
| `OPT-04` | Optimization | GPU 60-bit carrying CRT in `Mode64::Rows` and `Mode64::Out` | **Medium** | High | Accepted | Phase 4 |
| `OPT-05` | Optimization | Drop redundant `fold` in GPU 30-bit `term_kernel` / `terms_kernel` | **Low** | High | Accepted | Phase 4 |
| `OPT-06` | Optimization | Early empty-slice short-circuit in `Convolution::run` (paired with `COR-05`) | **Low** | High | Accepted | Phase 1 |
| `OPT-07` | Optimization | SIMD `load64` (NEON `u64x2`/AVX2/AVX-512/WASM) & `fill_layer64` | **Low** (cached) / **Medium** (lent) | Medium | Modified | Phase 4 |
| `OPT-08` | Optimization | `shr1` optimization in `factors_on` for `aarch64` (`Rounded`) | **Low** | High | Modified | Phase 4 |
| `OPT-09` | Optimization | Device-side 30-bit twiddle generation (`roots_kernel32`) | **Medium** | High | Accepted | Phase 4 |
| `OPT-10` | Optimization | GPU 1-word Montgomery twiddles / on-the-fly core roots (CubeCL/CUDA-aligned) | **High** | Medium | Accepted | Phase 5 |
| `OPT-11` | Optimization | GPU-specific 30-bit `NTT_COSTS_GPU` cost table | **Medium** | Medium | Modified | Phase 5 |
| `OPT-12` | Optimization | Refresh 30-bit prime pool & separate x86-64 cost table | — | — | **Rejected** | — |
| `OPT-13` | Optimization | Fuse GPU 30-bit load+first-pass & last-pass+pointwise | — | — | **Rejected** | — |
| `OPT-14` | Optimization | Register-accumulating fused 60-bit CPU `mul_add_terms` with operand deduplication | **Medium** | Medium | Modified | Phase 4 |
| `OPT-15` | Optimization | AVX-512 IFMA (`vpmadd52`) 60-bit kernels & NEON `u64x2` non-multiplying helpers | **Medium** | Low | Modified | Phase 5 |
| `OPT-16` | Optimization | Hoist `narrow_tw` vector construction across leaves in 30-bit `core_2` | **Low** | Low | Accepted | Phase 5 |
| `OPT-17` | Optimization | Multi-core chunk-level parallelism in chunked `Product` | **High** | High | Accepted | Phase 3 |
| `OPT-18` | Optimization | Double-buffered async staging for GPU 30-bit multi-prime transforms | — | — | **Rejected** | — |
| `OPT-19` | Optimization | Exploit `Q::P = 1 + ph * 2^32` (`mul_lo_p` / `mul_hi_p`) on CPU `Avx2x64`/`Avx512x64`/`Wasm64` | **High** | High | Accepted | Phase 4 |
| `OPT-20` | Optimization | Drop redundant `Red::fold` on `Lazy` CPU targets (`x86_64`, `wasm32`) in `spectrum::add_range` | **Low** | High | Accepted | Phase 4 |
| `API-01` | API/Ergonomics | Static sizing queries: `SpectrumPlan::spectrum_len32/64`, `lens32/64`, `Product::scratch_len_for`, `lens` | **High** | High | Accepted | Phase 2 |
| `API-02` | API/Ergonomics | Export `Tuning::min_preset_pool_from()/64` & public knob clamp range constants | **Medium** | High | Modified | Phase 2 |
| `API-03` | API/Ergonomics | Export tier capacity constants (`MAX_LEN32_FIVE`, `MAX_LEN32_SIX`, `MAX_LEN64`, `MAX_SIGNED_BITS*`) | **Medium** | High | Modified | Phase 2 |
| `API-04` | API/Ergonomics | Auto-tier `SpectrumPlan::cpu` & single-handoff `SpectrumPlan::scope` | **High** | High | Accepted | Phase 2 |
| `API-05` | API/Ergonomics | Deferred GPU fault inspection (`Spectrum::error(&self)`) | **Medium** | High | Accepted | Phase 2 |
| `API-06` | API/Ergonomics | Add `Product::sqr_scratch_len` & `Convolution::sqr_scratch_len` | **Medium** | High | Accepted | Phase 2 |
| `API-07` | API/Ergonomics | Document `Tuning::preset(0)` explicitly & add `Tuning::preset_for_pool()` | **Low** | High | Accepted | Phase 2 |
| `API-08` | API/Ergonomics | Document internal stack footprint (`crt_on`, `Twist32/64`, `AddTerms32/64`) & shrink unshifted `AddTerms` stack | **Medium** | High | Modified | Phase 2 |
| `API-09` | API/Ergonomics | Halve `TABLE_SLOPE` / `SCRATCH_SLOPE` to per-coefficient convention | — | — | **Rejected** | — |
| `API-10` | API/Ergonomics | `dev` `Twidles` typo aliases | — | — | **Rejected** | — |
| `INT-01` | Integration | Replace `BigBits`'s 1023-iteration `const` `NTT_POOL_LEAST` scan with `Tuning::min_preset_pool_from()` | **Medium** | High | Accepted | Phase 2 |
| `INT-02` | Integration | Replace hardcoded `ntt_spectrum_words = tables.div_ceil(2)` with `SpectrumPlan::spectrum_len32/64` | **Medium** | High | Accepted | Phase 2 |
| `INT-03` | Integration | Replace mirrored `NTT_BATCH_MAX_SIZE` / `NTT_COEF_ROOM` constants with exported crate constants | **Medium** | High | Accepted | Phase 2 |
| `INT-04` | Integration | Bump `BigBits` pin past `ad3ab35` & migrate `ntt_batch_output` to `Spectrum::mul_add_terms` | **High** | High | Accepted | Phase 2 |
| `INT-05` | Integration | Replace `BigBits` `utils::on_pool` + `ntt_spectra_pooled` glue with `SpectrumPlan::scope` | **Medium** | High | Accepted | Phase 2 |
| `INT-06` | Integration | Shrink `BigBits` static `NttScratch<N>` (`16.6N` → `~13.5N`) via `OPT-03` Part 1 & `OPT-02` | **High** | High | Accepted | Phase 4 |
| `INT-07` | Integration | Eliminate `ntt_static` worst-case scratch split, tuner `Load::work` fragility, & duplicated knob clamps | **Medium** | High | Accepted | Phase 2 |
| `INT-08` | Integration | Replace `BigBits`'s manual `ntt_spectrum_plan` tier switch with `SpectrumPlan::cpu` | **Low** | High | Accepted | Phase 2 |
| `INT-09` | Integration | Update stale `docs/plans/bigbits.md` & add `const fn` per-coefficient sizing helpers | **Low** | High | Accepted | Phase 2 |

---

## 3. Correctness & Soundness Findings (`COR-*`)

### `COR-01`: Silent 60-bit `Spectrum` corruption & `u64` underflow/overflow after `mul_add*` on `forward()` (CPU & GPU)
- **Location:** `src/spectrum.rs:539-554` (`Spectrum::mul_add_shifted`), `src/spectrum.rs:639-696` (`Spectrum::mul_add_terms`), `src/spectrum.rs:1390-1399` (`settle64`), `src/field.rs:1657-1659` (`Q1..Q3`), `src/field.rs:1857-1863` (`Avx2x64::under`), `src/field.rs:2085-2089` (`Wasm64::under`), `src/gpu.rs:1009-1014` (`term_kernel64`), `src/gpu.rs:1059-1065` (`terms_kernel64`), `src/transform.rs:2333-2378` (`Pass4Bwd` / `Pass2Bwd`).
- **Severity / Impact & Confidence:** **Critical** | **High**
- **Problem / Opportunity:**
  - **Exact trigger:** Create any 60-bit `SpectrumPlan` (`cpu64`, `cpu64_in`, or `gpu64`), transform an operand with `let mut acc = plan.forward(x, buf)` (which sets `acc.wide = true`, `acc.fresh = false`, with residues in `[0, 16p)`), then call `acc.mul_add(&a, &b)`, `acc.mul_add_shifted(&a, &b, shift, sign)`, or `acc.mul_add_terms(...)` (computing e.g. `x + a*b` or `x - a*b`), and finally `plan.invert(acc, ...)`.
  - **Violated invariant:** `settle64` (CPU) and `term_kernel64`/`terms_kernel64` (GPU) require the incoming accumulator `acc` to satisfy `acc < 4p` so that adding `term < 3p` yields `sum < 7p` (or `acc + 3p - term < 7p` for `Sign::Minus`) and a single `under(sum, 4p)` brings it back into `[0, 4p)`.
  - **Native release observation.** With `Tuning::preset(1)` and `SpectrumPlan::cpu64(4, Bound::Signed(70), &t)`, forward-transform `[15876095352130372701, 2944169571029966613, 17629792459525306603, 5341755297032657242]` into the accumulator. Subtract the product of two spectra for `[1]` at shift zero. Only coefficient 0 should change. At coefficient 1, `invert` returned low limb `14953268564571145992` and nonzero upper limbs. Debug runs also reached the backward butterfly’s range assertion at `src/transform.rs:2355`.
  - With a forward accumulator below `16p` and a term below `3p`, one subtraction of `4p` permits an output as large as `15p - 1`. Clearing `wide` then skips the inverse’s reduction at `src/spectrum.rs:935`. The generated GPU term and inverse take the corresponding path at `src/gpu.rs:1012` and `4120`.
  - AVX2 and SIMD128 additionally implement `under` using the sign bit of the difference. A sum at or above `4p + 2^63` falls outside that implementation’s valid comparison range. These interval bounds establish a missing precondition. They do not determine the first failing input or operation count for each vector backend.
- **Proposed Change:**
  Fold `Wide: Flag` into the first accumulator load of 60-bit `settle64` (`add64_on`, `twisted64_on`, `AddTerms64`) and GPU `term_kernel64`/`terms_kernel64` (guarded by `self.wide && !self.fresh`):
  ```rust
  let mut cur = V::load(acc.add(i));
  if W::ON {
      // Brings [0, 16p) into [0, 4p) with zero sign-bit hazard (8p < 2^63 for Q1..Q3).
      cur = cur.under(V::splat(8 * Q::P)).under(four);
  }
  ```
  Verify sign-bit safety on AVX2/WASM: for `x < 16 * Q3 ≈ 14.80e18`, `x - 8 * Q3 < 8 * Q3 ≈ 7.40e18 < 2^63 ≈ 9.22e18`, so `under(8p)` and `under(4p)` both have exact sign bits! In `mul_add_terms`, apply `W = On` only on the first active term of the first batch (`self.wide && !self.fresh && is_first`), then clear `self.wide = false`. Mirror the identical `WIDE` flag in `gpu.rs`'s `term_kernel64` and `terms_kernel64` (`under(under(acc_v, cw(P8)), cw(P4))`).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero extra memory passes and zero overhead on `zeroed()` spectra (`W = Off`). Adds 2 `under` instructions only when accumulating into a `forward()` spectrum.
  - **Verification:** Add unit tests across all 60-bit CPU backends (scalar, NEON, AVX2, AVX-512, WASM SIMD128) and GPU computing `let mut s = plan.forward(x, ...); s.mul_add(&a, &b); s.mul_add_shifted(&c, &d, 64, Sign::Minus); s.mul_add_terms(&[...]); plan.invert(s, ...)` with all-`u64::MAX` operands across `Q1..Q3` in both debug and release.

---

### `COR-02`: Unchecked `len_a + len_b - 1` wraparound in `plan()` / `Product::new` and `plan_of()`
- **Location:** `src/convolution.rs:370-380` (`plan`), `src/convolution.rs:978-993` (`plan_of`).
- **Severity / Impact & Confidence:** **Critical** | **High**
- **Problem / Opportunity:**
  - **Exact trigger:** `Product::new(usize::MAX, 2, &Tuning::default())`, `Product::table_len(usize::MAX, 2, &t)`, `ntt_product_scratch_len(usize::MAX, 2, &t)`, or `Convolution::cpu32(Shape::Linear { a: usize::MAX, b: 2 }, &t)`.
  - **Violated contract:** Public constructors document returning `Err(NttError::TooLarge { .. })` for inputs exceeding both tiers.
  - **Concrete mechanism:**
    1. `plan()` (`src/convolution.rs:372`) computes `let (len, terms) = (len_a + len_b - 1, len_a.min(len_b));` unchecked. In debug builds this panics with arithmetic overflow instead of returning `Err(NttError::TooLarge)`. In **release builds**, `usize::MAX + 2 - 1` wraps to **`0`**, `ntt_sizes32(0, 2)` succeeds (returning a 1-point `Plan::Pool`), and `Product::new` silently returns **`Ok(Product)`** whose `out_len()` (`len_a + len_b - 1` at `src/convolution.rs:647`) also wraps to `0`!
    2. `plan_of()` (`src/convolution.rs:984`) computes `let len = a.saturating_add(b) - 1;`, which silently saturates `(usize::MAX, 1)` to `coefficients: usize::MAX - 1` instead of `usize::MAX` (and for `(usize::MAX, 2)` reports `usize::MAX - 1` rather than overflowing cleanly to `usize::MAX`).
  - **Impact:** Panic in debug or silent bogus `Ok(Product)` plan construction in release for caller-supplied lengths.
- **Proposed Change:**
  - **Impact.** For `Product::new(usize::MAX, 2, &t)`, the native debug probe panicked and release returned a plan with `out_len() == 0`. The explicit-tier convolution constructor already rejects those lengths and can report an off-by-one coefficient count. `Product::takes` separately checks actual call lengths at `src/convolution.rs:635`.
  ```rust
  let terms = len_a.min(len_b);
  let Some(len) = len_a.checked_add(len_b - 1) else {
      return Err(NttTooLarge { coefficients: usize::MAX, terms });
  };
  ```
  And in `plan_of()` (`src/convolution.rs:984`):
  ```rust
  let bound = Bound::Terms(a.min(b) as u64);
  let Some(len) = a.checked_add(b - 1) else {
      return Err(NttError::TooLarge { coefficients: usize::MAX, bound });
  };
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero measurable overhead (one branch during planning).
  - **Verification:** Add unit tests calling `Product::new`, `Product::table_len`, `Convolution::cpu32/64`, and `ntt_product_scratch_len` with `(usize::MAX, 1)`, `(usize::MAX, 2)`, and `(usize::MAX / 2 + 2, usize::MAX / 2 + 2)` in both debug and `--release`, asserting `Err(NttError::TooLarge { .. })`.

---

### `COR-03`: 32-bit (`wasm32`) `usize` overflow in 60-bit `least_size64` / `cyclic64` (**Live Test Panic Verified**)
- **Location:** `src/size.rs:556-572` (`least_size64`), `src/size.rs:629-638` (`cyclic64`), `src/convolution.rs:390` (`Plan::scratch_len`), `src/convolution.rs:412` (`Plan::table_len`), `src/spectrum.rs:199` (`SpectrumPlan::spectrum_len`).
- **Severity / Impact & Confidence:** **High** | **High**
- **Problem / Opportunity:**
  - **Exact trigger (verified live):**
    ```bash
    CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
      RUSTFLAGS="-C target-feature=+simd128" \
      cargo test --target wasm32-wasip1 --lib -- test_plans_are_within_their_linear_bounds --nocapture
    ```
    **Immediately panics:** `src/convolution.rs:412:30: attempt to multiply with overflow` when `n = 45 << 24 = 754_974_720` (`6 * n = 4_529_848_320 > u32::MAX`).
  - **Violated contract:** Every size accepted by `least_size64` and `cyclic64` must have non-overflowing `table_len()` (`6 * n`), `scratch_len()` (`4 * n` / `6 * n`), `spectrum_len()` (`3 * n`), and slice byte size (`<= isize::MAX`).
  - **Concrete mechanism:**
    1. `within64` (`src/size.rs:592-606`) evaluates `words as u64 * size as u64` in `u64`, so the compile-time proof succeeds on 32-bit targets even when `6 * n > u32::MAX`.
    2. At runtime on `wasm32` (32-bit `usize`), `least_size64` accepts sizes up to `27 << 27 = 3_623_878_656` and `cyclic64` accepts any `size_parts64(n)` fitting `usize`. In debug builds `6 * n` panics; in `--release` (as `README.md:614` tests `wasm32`), BOTH `6 * n` and `2 * (3 * n)` silently wrap mod `2^32` to the identical bogus value `234_881_024`, passing `test_plans_are_within_their_linear_bounds` (`src/tests.rs:3183`) while returning fatally undersized table/scratch lengths!
    3. Moreover, Rust forbids any `&[u64]` slice exceeding `isize::MAX` bytes (`isize::MAX as usize / 8 = 268_435_455` `u64` words on 32-bit), so no 60-bit plan with `6 * n > isize::MAX / 8` (`n > 44_739_242`) can even have a valid table slice in memory.
  - **Impact:** Live panic in debug and silent buffer-size wraparound in release on 32-bit targets (`wasm32`, 32-bit ARM/x86).
- **Proposed Change:**
  Define a target-width cap in `src/size.rs`:
  ```rust
  // Every 60-bit plan's tables (6 * n u64 words) must fit in one Rust slice (<= isize::MAX bytes).
  pub(crate) const MAX_SIZE64: usize = (isize::MAX as usize) / (6 * core::mem::size_of::<u64>());
  ```
  - On 64-bit targets: `MAX_SIZE64 ≈ 1.92e17 > 135 << 41 ≈ 2.97e14` (zero change).
  - On 32-bit targets: `MAX_SIZE64 = 44_739_242` (`6 * n * 8 <= isize::MAX`), guaranteeing `6 * n`, `4 * n`, `3 * n`, and byte lengths never overflow `usize` or `isize`.
  - Enforce `size <= MAX_SIZE64` inside **both** `least_size64` (`src/size.rs:561`) **and** `cyclic64` (`src/size.rs:634`, returning `Err(NttError::TooLarge { coefficients: n, bound })` when `n > MAX_SIZE64`).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero runtime cost (compile-time constant comparison); preserves `within64` `const` proof on both 32-bit and 64-bit.
  - **Verification:** Run `cargo test --target wasm32-wasip1 --lib` in **both debug and `--release`**, plus add explicit tests for `ntt_size64(50_000_000, 1)` and `Convolution::cpu64(Shape::Cyclic { n: 45 << 24 }, &t)` returning `Err(TooLarge)` on 32-bit.

---

### `COR-04`: Unchecked `from + len`, `reach`, and `deg: u32` overflow in `Spectrum`
- **Location:** `src/spectrum.rs:258-264` (`SpectrumPlan::invert_band`), `src/spectrum.rs:517, 523` (`Spectrum::mul_add_shifted`), `src/spectrum.rs:600, 689` (`Spectrum::mul_add_terms`), `src/spectrum.rs:747, 749` (`Spectrum::pointwise`), `src/spectrum.rs:810, 814` (`Term::new`).
- **Severity / Impact & Confidence:** **High** | **High**
- **Problem / Opportunity:**
  Three distinct integer-overflow bugs in `Spectrum` metadata tracking:
  1. **`invert_band` wraparound (`src/spectrum.rs:258-264`):** `assert!(from + len <= self.min_len)` and `assert!(s.fresh || from + self.min_len >= s.reach)` use unchecked addition. Calling `plan.invert_band(s, usize::MAX, &mut [0], &mut [0], &mut [0])` wraps `from + 1` to `0 <= self.min_len` in release, bypassing the band assertion and slicing `&rest[usize::MAX..n]` (panic) or silently skipping wrap-around detection!
  2. **`reach` overflow (`src/spectrum.rs:523, 689, 749, 814`):** Although `limbs` is added via `.saturating_add(limbs)`, the inner `(x.reach + y.reach - 1)` (and `self.reach + reach - 1` in `pointwise`) is unchecked! Concrete trigger: calling `a.mul_add_shifted(&x, &y, u64::MAX, Sign::Plus)` sets `a.reach` to `usize::MAX` (on 32-bit) or `~2^58` (on 64-bit); a subsequent `a.square()` (1× on 32-bit, 6× on 64-bit) or `mul_add_shifted(&a, &b, ...)` panics in debug or wraps `reach` to a tiny value in release, defeating `invert()`'s wrap-around guard!
  3. **`deg: u32` overflow on valid repeated `square()` (`src/spectrum.rs:517, 600, 747, 810`):** Every `square()` updates `self.deg = 2 * self.deg + 1` (unchecked `u32`). Calling `s.square()` **33 times** on `x = [1]` (where `1^(2^33) == 1`, `reach == 1`, 100% mathematically valid under `Bound::Bits(2)`) overflows `u32` (`2^33 - 1 > u32::MAX`), panicking in debug or silently wrapping `deg` in release and applying the wrong `R^(deg)` scale factor during `invert()`!
- **Proposed Change:**
  1. In `invert_band`:
     ```rust
     assert!(from.checked_add(len).is_some_and(|end| end <= self.min_len), ...);
     assert!(s.fresh || from.saturating_add(self.min_len) >= s.reach, ...);
     ```
  2. Replace `(x.reach + y.reach - 1).saturating_add(limbs)` and `self.reach + reach - 1` with `x.reach.saturating_add(y.reach.saturating_sub(1)).saturating_add(limbs)`.
  3. **Renormalize `deg` instead of panicking:** Whenever `self.deg` (or `x.deg + y.deg + 1`) would exceed a safe threshold (e.g., `u32::MAX / 2`), renormalize the spectrum in-place by multiplying by `R^(self.deg)` mod each prime (`scale_on` / GPU scale kernel) and resetting `self.deg = 0` (keeping `deg` bounded forever for valid repeated squaring). Keep the existing signed widening in `Term::scale32` and `scale64` so negative degree differences remain representable.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero overhead for normal `deg < 2^31`; rare renormalization makes unbounded `square()` chains exact instead of crashing.
  - **Verification:** Add unit tests for `invert_band(s, usize::MAX, ...)`, `mul_add_shifted(..., u64::MAX, ...)` followed by `square()`, and 35× `s.square()` on `[1]` in both debug and `--release`.

---

### `COR-05` Empty operands can panic in CPU linear convolutions and GPU64 row loading

**High.** A nonempty linear shape accepts either empty operand, regardless of its partner’s length (`src/convolution.rs:921–925`). `Convolution::run` checks the output and scratch lengths and dispatches both operands (`src/convolution.rs:944–955`).

- **Reproduced on CPU32 and CPU64.** With `Shape::Linear { a: 1, b: 1 }`, both plans return `true` from `takes(0, 2)`. Calling `mul` with `[]` and `[3, 4]`, three one-word outputs, and the requested scratch panics in debug at `src/convolution.rs:34` and `219`, respectively. The loaders still require the two-limb partner to fit the one-point transform. This valid call should write three zeros.
- **GPU64 source path.** A split with column passes reaches `Rows64::chunk`, which reads `limbs[0]` when constructing its uniforms even when the operand is empty (`src/gpu.rs:3362–3386, 3645–3671`). A whole row uses a different load path. Cyclic shapes separately require both operand lengths to be at most `n`.

After the existing output and scratch checks, zero all three outputs and return on an empty factor. Cover both input orders, a long partner on a linear plan, empty squares, dirty output buffers, and forced GPU column passes.

---

### `COR-06`: `SpectrumPlan` identity check omits `min_len` and `bound`, silently mixing incompatible plans
- **Location:** `src/spectrum.rs:257` (`SpectrumPlan::invert_band`), `src/spectrum.rs:772-781` (`Spectrum::same`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  - **Exact trigger:**
    ```rust
    let p1 = SpectrumPlan::cpu32(100, Bound::Bits(100), &t)?;
    let p2 = SpectrumPlan::cpu32(120, Bound::Signed(140), &t)?;
    // Both pick the exact same 5-prime sizes (e.g., 128 points each)!
    let s = p1.forward(&x, &mut buf);
    p2.invert(s, &mut lo, &mut mid, &mut hi)?; // DOES NOT PANIC!
    ```
  - The source compares prime/size selection and device. The README describes combining spectra of one plan (`README.md:128–130`). On AArch64 the two example plans do choose the same five 128-point transforms. Their common transform size makes the example band mathematically valid. Every unsigned value below `2^100` also fits the stated signed range, so this example demonstrates acceptance across plans, without demonstrating a wrong coefficient.
  - A consumer can still select the wrong CRT interpretation by mixing plans with incompatible value promises. Decide whether compatibility includes the logical length and bound, or whether reinterpretation is supported provided the destination’s bound and wrap checks hold. Test the chosen contract with a nontrivial signed value.
- **Proposed Change:**
  Compare `(plan, device, min_len, bound)` in both `SpectrumPlan::invert_band` (`src/spectrum.rs:257`) and `Spectrum::same` (`src/spectrum.rs:774`) (extracting a small `#[derive(PartialEq, Eq)]` helper method `fn key(&self) -> (Plan, Device, usize, Bound)` on `SpectrumPlan`, staying `Copy` and `no_std`).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Negligible (two extra word comparisons on assertion path).
  - **Verification:** Add `#[should_panic]` tests mixing spectra from two `SpectrumPlan`s with identical prime sizes but differing `min_len` or `Bound::Bits` vs `Bound::Signed`.

---

### `COR-07`: `SpectrumPlan::forward` accepts 1-limb input when `min_len == 0`
- **Location:** `src/spectrum.rs:214-215` (`SpectrumPlan::forward`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  - **Exact trigger:** `let p = SpectrumPlan::cpu32(0, Bound::Bits(64), &t)?; let s = p.forward(&[42], &mut buf);`
  - **Violated contract:** Docstring (`src/spectrum.rs:211`) states: *"The spectrum of `x` (at most `len` limbs, of any value)"*.
  - **Concrete mechanism:** Line 215 asserts `x.len() <= self.min_len.max(1)` instead of `x.len() <= self.min_len`, allowing a 1-limb input into a 0-coefficient plan and producing a spectrum with `reach = 1 > min_len = 0`.
  - **Impact:** Violates documented precondition and breaks the `s.reach <= plan.len()` invariant for `forward()`.
- **Proposed Change:** Change `src/spectrum.rs:215` to `assert!(x.len() <= self.min_len, ...)`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** None; `&[]` continues to succeed on `min_len == 0` plans.
  - **Verification:** Add a `#[should_panic]` unit test calling `SpectrumPlan::cpu32(0, ...).forward(&[1], &mut buf)` and a passing test for `forward(&[], &mut buf)`.

---

### `COR-08` Low binding limits can leave GPU operations without a usable layout

**Conditional on adapter limits.** `open` filters general layouts by the adapter’s storage-buffer count, then creates a seven-storage-buffer CRT layout unconditionally (`src/gpu.rs:1982–1998`). It has already installed an uncaptured-error handler that records validation errors (`src/gpu.rs:1952–1956`). `Gpu::scoped` consumes that error on a later call (`src/gpu.rs:2135–2149`). The original assertion of an immediate initialization panic was unsupported.

A separate Rust panic is possible if a dispatch indexes an omitted layout (`src/gpu.rs:2212, 2803–2807`). A single fused, twisted term with two distinct operands needs six storage bindings. The split at `src/gpu.rs:3899–3904` only flushes a nonempty chunk and can still emit that term on a lower limit.

Check CRT and per-dispatch layout availability separately. Decline unsupported dispatches through the existing error path. Test distinct operands and identical operands at limits of four, five, six, and seven.
---

### `COR-09`: `files.rs` hard-link aliasing UB in `apart()` & unchecked `libc::off_t` cast in `reserve()`
- **Location:** `src/files.rs:117` & `src/files.rs:135` (`reserve`), `src/files.rs:161-170` (`apart`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  1. **Hard-link aliasing UB (`src/files.rs:161-170`):** `apart()` checks path distinctness solely via `std::fs::canonicalize`. Two distinct directory entries hard-linked to the same inode (`ln a out`) have distinct canonical paths, so `apart()` succeeds. `Input::open(a)` mmaps the inode as `&[u64]`, then `Output::create(out)` truncates the same inode and mmaps it as `&mut [u64]`—simultaneously aliasing `&[u64]` and `&mut [u64]` over the same physical pages (**Rust aliasing UB** + truncating input `a` before reading it, risking `SIGBUS` or corrupted reads!).
  2. **Unchecked `libc::off_t` cast (`src/files.rs:117, 135`):** Although `Output::sized` (`src/files.rs:70`) already checks `(words as u64).checked_mul(8)`, `reserve()` casts `bytes as libc::off_t` unchecked—wrapping negative when `bytes > libc::off_t::MAX as u64` (e.g., 32-bit `off_t` platforms or values `>= 2^63`).
- **Proposed Change:**
  1. On `#[cfg(unix)]`, compare `(meta.dev(), meta.ino())` via `std::os::unix::fs::MetadataExt` in `apart()` for any existing paths, and re-verify against the opened input `File` handles before truncating/mapping `Output`. (On Windows, compare `volume_serial_number` + `file_index` or open inputs with exclusive-write share mode.)
  2. Replace `bytes as libc::off_t` with:
     ```rust
     let len = libc::off_t::try_from(bytes)
         .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file length exceeds off_t"))?;
     ```
- **Trade-offs & Verification / Benchmark Plan:**
  3. **A broader soundness issue remains even with inode checks.** `Input::open` and `Output::sized` create file-backed mappings and expose ordinary Rust slices (`src/files.rs:21–42, 67–85`). The public file calls are safe and accept paths. Another handle can change or truncate a backing file while slices are live, including a mapping of the output or scratch. A check at open time cannot ensure stability for the lifetime of the mapping. Either enforce stable backing storage for the whole call, use owned buffers and explicit file I/O, or expose an unsafe contract that states the caller’s obligations. The last option changes the public API. [memmap2 file mapping safety](https://docs.rs/memmap2/0.9.12/memmap2/struct.MmapOptions.html#safety)
  4. `reserve` also ignores reservation errors other than `ENOSPC` and falls through to `set_len` (`src/files.rs:120–140`). An unsupported preallocation call or quota failure can leave a sparse output, so a later mapped write may still fail. Specify the fallback and distinguish unsupported allocation from a real I/O failure.
  - **Verification:** Add a `#[cfg(unix)]` test creating a hard link `std::fs::hard_link(a, out)` and verifying `Product::mul_files` returns `Err(NttError::Io(InvalidInput))` without truncating `a`.

---

### `COR-10`: `placed_past` sets `on_pool = true` inside a 1-thread rayon pool (`BigBits::set_threads(1)`)
- **Location:** `src/lib.rs:659-671` (`placed_past`).
- **Severity / Impact & Confidence:** **Low** (Performance) | **High**
- **Problem / Opportunity:**
  - **Exact trigger:** Calling any `Product`, `Convolution`, or `SpectrumPlan` operation from inside a 1-thread rayon pool (`ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global()`, the exact configuration of `BigBits::set_threads(1)` at `BigBits/src/utils/mod.rs:248-256`) with a preset override or custom `Tuning` whose `pool_from` floor is `Some(...)` and reached (ordinary `Tuning::preset(1)` leaves both floors `None`).
  - **Concrete mechanism:** `placed_past` (`src/lib.rs:662-668`) checks `if rayon::current_thread_index().is_some()` **before** checking `if rayon::current_num_threads() > 1`. Consequently, on a 1-thread pool whose calling thread is a pool member, `placed_past` passes `pooled` (`on_pool = true`) into `call`. While `join()` (`src/lib.rs:682`) avoids spawning tasks, `on_pool = true` still activates `Cut::grain` stretch splitting (redundant `Carry` chunking + `add_owed` stitching in `carried()`), takes recursive `splits()` transform branches instead of tight serial loops, and skips serial-only optimizations.
  - **Impact:** Extra splitting overhead on a one-worker pool when a floor is active; elapsed-time impact is unmeasured and requires a benchmark.
- **Proposed Change:**
  Check `rayon::current_num_threads() > 1` before setting `on_pool = true`:
  ```rust
  #[cfg(feature = "std")]
  if rayon::current_num_threads() > 1 {
      let pooled = tuning.pooled();
      if rayon::current_thread_index().is_some() {
          return call(&pooled);
      }
      return rayon::scope(|_| call(&pooled));
  }
  call(tuning)
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero overhead; strictly faster on 1-thread rayon pools.
  - **Verification:** Add a unit test inside a local `ThreadPoolBuilder::new().num_threads(1).build()` verifying `placed(Some(0), 1, &t, |t| t.on_pool)` is `false`.

---

### `COR-11`: x86 `cpu::features` missing AVX/AVX2 gates; `ScaledCrt*::limbs` ignores signed bias
- **Location:** `src/field.rs:425-454` (`cpu::features`), `src/crt.rs:427-439` (`ScaledCrt32::limbs`), `src/crt.rs:609-611` (`ScaledCrt64::limbs`).
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:**
  1. **`cpu::features` (`src/field.rs:425-454`):** Sets `AVX2` from leaf 7 EBX bit 5 without checking leaf 1 ECX bit 28 (`AVX`), and sets `AVX512F`/`AVX512DQ` without checking `(found & AVX2) != 0`. Because Rust's `#[target_feature(enable = "avx2")]` implies `avx` and `avx512f` implies `avx2`, a misconfigured VM/hypervisor CPUID mask could enter SIMD wrappers unsafely.
  2. `ScaledCrt32::limbs` and `ScaledCrt64::limbs` reconstruct unsigned coefficients. The signed builders are crate-private (`src/crt.rs:388, 554`) and public spectrum inversion uses the signed bulk CRT. An external safe caller cannot obtain the signed receiver through the published constructors. This is an internal consistency concern. `dev` is an always-exported, doc-hidden module (`src/lib.rs:62–68`), with no Cargo feature of that name.
- **Proposed Change:**
  1. In `cpu::features`: check `let avx = one & (1 << 28) != 0;` before setting `AVX2`, and gate `AVX512F`/`AVX512DQ` on `(found & AVX2) != 0`.
  2. In `ScaledCrt32::limbs` / `ScaledCrt64::limbs`: honor `self.is_signed()` (applying `bias` and `sub192(..., self.offset)` when signed).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero hot-path impact (`cpu::features` runs once; `limbs()` is `dev`-only).
  - **Verification:** Verify `test_the_cpu_is_asked_as_std_asks` on x86-64 and add a `dev` unit test for signed `ScaledCrt32::limbs` / `ScaledCrt64::limbs`.

---

### `COR-12`: 30-bit GPU paired `TileFwd` (`pair = true`) exceeds `max_compute_workgroup_storage_size`
- **Location:** `src/gpu.rs:181-200` (`tile_kernel`), `src/gpu.rs:263-276` (`tile_head`), `src/gpu.rs:448-471` (`schedule`), `src/gpu.rs:2659-2696` (`Job::core`).
- **Severity / Impact & Confidence:** **High** | **High**
- **Problem / Opportunity:**
  - **Exact trigger:** Any 30-bit GPU multiplication (`points.len() == 2`, `pair = true`) where `max_compute_workgroup_storage_size` falls in `[4 * tile_words(t), 8 * tile_words(t))`:
    - **16 KiB WebGPU/Vulkan/DX12 GPUs under default tuning** (`device_layers = 3, device_group = 256` → `t = 11`, `tile_words(11) = 2112`): `schedule()` checks `4 * 2112 = 8,448 <= 16,384` (PASS), then `tile_kernel` emits BOTH `tile` and `tile2` = **`16,896 > 16,384` bytes**!
    - **32 KiB GPUs under `device_layers = 4, device_group = 256`** (`t = 12`, `tile_words(12) = 4224`, used in `tests::device::DEVICE`): `schedule()` checks `4 * 4224 = 16,896 <= 32,768` (PASS), then `tile_kernel` emits `tile` + `tile2` = **`33,792 > 32,768` bytes**!
  - **Concrete mechanism:** `schedule()` (`src/gpu.rs:451`) verifies only **one** workgroup array (`4 * tile_words(t) <= storage`), whereas `tile_kernel()` (`src/gpu.rs:185, 266`) declares **two** workgroup arrays (`tile` and `tile2`, `8 * tile_words(t)` bytes total) whenever `key.pair == true` (`Job::core` at `src/gpu.rs:2683`). On GPUs strictly enforcing workgroup memory limits, `create_compute_pipeline` fails validation—causing `Convolution::gpu32` to fail with `NttError::Device` and `Product` to decline to CPU on every 30-bit multiply! (`tile_mul_kernel` and `tile_kernel64` allocate only one `tile` array and are unaffected.)
  - **Impact:** Pipeline creation failure on all 16 KiB GPUs under default tuning and on 32 KiB GPUs under `device_layers = 4`. *(Note: the follow-up pass of `test_device_products_match_schoolbook` on Apple M1 Metal used default `device_layers = 3`, where `8 * tile_words(11) = 16,896 B <= 32,768 B`, so it does not contradict this finding; exercising `device_layers = 4` as in `tests::device::DEVICE` on 32 KiB Metal or default `device_layers = 3` on a 16 KiB adapter is required to test the overflow directly.)*
- **Proposed Change:**
  In `Job::core` (`src/gpu.rs:2675-2686`), gate `pair` on double-tile shared memory capacity:
  ```rust
  let t = self.group.trailing_zeros() + self.layers;
  let pair = points.len() == 2
      && 8 * tile_words(t) as u64 <= self.gpu.limits.max_compute_workgroup_storage_size as u64;
  ```
  When `!pair && points.len() == 2`, dispatch `TileFwd` once per operand with `pair = false` (matching how `Job::forward` already falls back for `trip` at `src/gpu.rs:2596-2601`).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero cost on GPUs with ample workgroup memory; graceful 1-operand-at-a-time tiled execution instead of pipeline failure on 16 KiB/32 KiB GPUs.
  - **Verification:** Add a unit test checking `pair` gating at `storage = 16_384` (`t = 11`) and `storage = 32_768` (`t = 12`), and test live on Metal/Vulkan hardware outside the sandbox.

---

### `COR-13` Check the index range of each GPU dispatch

**Conditional, established by source review.** `Job::push` checks the grid dimensions, then narrows the count, row stride and dynamic uniform offset to `u32` (`src/gpu.rs:2319–2338`). The split CRT’s last output index is `3 * len - 1` (`src/gpu.rs:1266–1272`). The first length at which that index wraps is 1,431,655,766. Here `len` means the length passed to **that dispatch**.

- Whole-device modes check `3 * len <= most` where `most` incorporates the actual binding limit in words (`src/gpu.rs:2055–2072, 2983–2994`). The split CRT at the claimed threshold would need a single output binding larger than 32 GiB. Total host memory or aggregate VRAM alone does not establish reachability.
- Row and out-of-core products dispatch the CRT on `points = rows * b` at `src/gpu.rs:3503–3507, 3536–3538`. Large host inputs are a reason to preserve this batching. A blanket limit on the host product length would reject valid work.
- The shift at `src/gpu64.wgsl:364` has a runtime `u32` count. WGSL reduces that count modulo 32. A count of 32 can therefore compute an unintended index. A count of 31 is defined and representable. [WGSL shift expressions](https://www.w3.org/TR/WGSL/#shift-expr)
- Large twisted GPU spectrum batches in `spectrum_terms32` (`src/gpu.rs:3944, 3986`) and `spectrum_terms64` (`src/gpu.rs:4013`) also narrow `table.len()`, `runs.len()`, and `meta_at` to `u32` without checking, and `terms_kernel64` (`src/gpu.rs:1047–1048`) indexes `runs[2u * g]` and `twist[2u * l]` in `u32`.

Check actual dispatch counts, maximum indices (including the table’s two words per root and fused-term `table`/`runs`/`meta` offsets), uniform offsets and binding sizes with wide host arithmetic before narrowing. Test the last representable value and one past it using the host-side calculations. A failing giant hardware dispatch remains unverified.

### `COR-14`: Minor portability & fault-handling bugs (`aarch64-unknown-none-softfloat`, `cyclic32/64` error precedence, `Gpu::scoped`/`pipeline`, `Spectrum` `fresh` fault drops)
- **Location:** `src/field.rs:362, 566, 1269`, `src/size.rs:493-507` (`cyclic32`), `src/size.rs:629-638` (`cyclic64`), `src/gpu.rs:2130-2133` (`Gpu::scoped`), `src/gpu.rs:2204-2219` (`Gpu::pipeline`), `src/spectrum.rs:513-515, 675-680, 701-708` (`Spectrum::mul_add_shifted`, `mul_add_terms`, `mul_assign`).
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:**
  1. **Bare-metal AArch64 softfloat (`src/field.rs:362, 566, 1269`):** `Neon` and `Red = Rounded` are gated on `#[cfg(target_arch = "aarch64")]` without `target_feature = "neon"`, breaking `aarch64-unknown-none-softfloat` builds (noted in `README.md:354` and `docs/plans/open.md:19-20`).
  2. **`cyclic32` vs `cyclic64` error precedence (`src/size.rs:503-506` vs `630-636`):** When `n` is not a valid cyclic size AND `bound` exceeds the tier's modulus (e.g., `n = 11, Bound::Bits(190)`), `cyclic32` returns `Err(TooLarge)` while `cyclic64` returns `Err(NotASize)`.
  3. **Cross-tier fault & failed-pipeline caching (`src/gpu.rs:2131, 2205`):** `Gpu::scoped` blocks *all* GPU calls (including 60-bit) if only 30-bit `self.broken` was set during `open()`, and `Gpu::pipeline` inserts newly created pipelines into `state.pipelines` before the error scope verifies compilation succeeded (retaining invalid pipelines across OOM clears at line 3021).
  4. **Dropped GPU `fault` on `fresh` short-circuits (`src/spectrum.rs:513, 675, 701`):** If a GPU `forward()` records `x.fault = Some(err)` and `x.mul_assign(&zero)` sets `x.fresh = true` (leaving `x.fault` intact), passing `x` into `acc.mul_add(&x, &y)` or `acc.mul_add_terms(...)` returns early on `x.fresh` and silently drops `x.fault`; likewise `zero.mul_assign(&faulted_y)` returns early on `self.fresh` without propagating `y.fault`.
- **Proposed Change:**
  1. Gate AArch64 NEON / `Rounded` on `all(target_arch = "aarch64", target_feature = "neon")`.
  2. Align `cyclic32` and `cyclic64` error precedence (check `NotASize` first consistently in both, or `TooLarge` first consistently in both).
  3. Check `self.broken` only in 30-bit `Job::pass` (mirroring `self.broken64` in `Job::pass64`), and roll back newly inserted `state.pipelines` entries inside `Gpu::scoped`'s `undo` closure on validation failure.
  4. Propagate `x.fault` / `y.fault` into `self.fault` before taking `fresh` short-circuits in `mul_add_shifted`, `mul_add_terms`, and `mul_assign`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Trivial diff; enables `aarch64-unknown-none-softfloat` out of the box, prevents stale broken pipelines, and preserves first-fault semantics across all `Spectrum` combinators.
  - **Verification:** `cargo check --no-default-features --target aarch64-unknown-none-softfloat` (if toolchain installed), plus unit tests for `cyclic32`/`cyclic64` error parity and GPU fault propagation through `fresh` operands.

---

### `COR-15` Safe `dev` transforms, convolutions, and table builders omit release validation (OOB UB & silent corruption)

**High, source trace.** `pub mod dev` is an always-exported, doc-hidden module (`src/lib.rs:63–84`) containing safe public functions whose preconditions are checked only with `debug_assert!` before entering `unsafe` SIMD kernels or corrupting global state in release:

1. **Short twiddle tables in 30-bit transforms & convolutions:** `dev::ntt32`, `dev::transform32`, `dev::ntt_one_lane`, `dev::ntt_convolution32`, and `dev::ntt_sqr_convolution32` take the data slice and `tw: &impl NTTTwidles32<P>` separately (`src/transform.rs:18–25, 345–352, 1181–1187`, `src/convolution.rs:182–197`). `core_2_on` (`src/transform.rs:910–912`), `core_par` (`src/transform.rs:1145`), and `load_top_head` (`src/convolution.rs:124`) check `w.len()` / `wp.len()` only via `debug_assert!` before passing raw pointers into `unsafe` SIMD loops (`core_block`, `load_top_range` at `src/convolution.rs:113`), causing out-of-bounds reads in release.
2. **Non-smooth & radix-7 lengths in `dev::ntt32` / `transform32` / `ntt_one_lane`:** Even with an oversized valid table, `ntt_radix(n)` (`src/transform.rs:417–427`) falls back to `2` for any `n` not divisible by 3, 5, or 7 (e.g., `buf.len() == 11`), sending a non-power-of-two slice straight into `core_2_on` → `unsafe core_block` (**OOB read/write UB on `buf` itself** in release!). For `n` divisible by 7 (e.g., `buf.len() == 14`), `ntt_radix` returns `7` and `stage_on` (`src/transform.rs:1007`) silently treats `radix != 3` as radix `5` (`n / 5`).
3. **Unvalidated sizes in table builders (`SliceNTTTwidles::build`, `dyn_ntt_table64`):** `stages()` (`src/twiddles.rs:214`) and `fill_core32()` (`src/twiddles.rs:185`) only `debug_assert!(n.is_power_of_two())`, and `dyn_ntt_table64` (`src/twiddles.rs:919`) only `debug_assert!(size_parts64(n.max(1)).is_some())`—allowing a release caller (`dyn_ntt_table64(11)`) to poison the global `DynNTTCache64` with bogus roots.
4. **`dev::ntt_convolution64` silent truncation & `dev::ntt_product` unchecked slices:** `forward64` (`src/convolution.rs:219`) checks `src.len() <= n` only with `debug_assert!`; when `fills64` is active, `load_slots` (`src/convolution.rs:244`) silently truncates oversized `src` via `src.len().min(n + 1 - from)` instead of panicking in release. `dev::ntt_product` (`src/convolution.rs:463–475`) passes empty slices straight to `plan()` (underflowing `0 + 0 - 1` at `src/convolution.rs:1067` in release) and lets oversized `lo`/`mid`/`hi` slices read past `len` in `crt32_stretches`.

**Proposed Change:** Validate supported transform sizes (`size_parts`/`size_parts64` and divisibility of `P::P - 1`), table coverage (`w.len() >= core`, stage lengths, 60-bit block counts), and input/output/scratch slice lengths with runtime `assert!` at every safe `dev` entry point before crossing into `unsafe` kernels or mutating global caches. Keep unchecked inner loops behind the validated boundary. Add debug and release regression tests verifying clean panics/errors for short tables, `buf.len() == 11`/`14`, `dyn_ntt_table64(11)`, oversized `a_buf` under `fills64`, and empty/oversized slices in `dev::ntt_product`.

### `COR-16` The 30-bit planner rejects a feasible six-prime bound

**Medium, reproduced on AArch64.** `SpectrumPlan::cpu32(65, Bound::Terms(2_131_415_722_463_294), &Tuning::preset(1))` returns `TooLarge`. The same request at 2,048 succeeds. All six largest primes admit 128 points, so all six can serve a length of 65. Their product divided by `2^128` and rounded down is exactly the requested term count (`src/field.rs:143–150`, `src/size.rs:231–244`).

`sizes32_holding` tries the cheapest six once, then enumerates only masks with five primes (`src/size.rs:459–475`). If the cheapest six have insufficient modulus, a more expensive six can still succeed. Search the remaining six-prime subsets when needed. Update `most_points32` and its compile-time proof together, since they explicitly assume the six cheapest (`src/size.rs:140–170`). Check the published bounds on each target before accepting a larger working set.

### `COR-17` Pool placement arithmetic can abort an otherwise valid spectrum batch on wasm32

**Medium, reproduced on wasm32-wasip1 in debug.** On a 65,536-point CPU64 plan with `Bound::Bits(25)` and `Tuning::preset(1)`, summing 65,536 copies of the plain `[1] * [1]` term into a zeroed spectrum panicked at `src/spectrum.rs:644`. The answer is 65,536. All buffers and the coefficient bound fit. The placement estimate adds 65,536 per term until it reaches `2^32`. This happens even with the pool disabled. Release wraps the estimate, which can change placement when a floor is enabled.

Both CPU tiers sum work using ordinary addition (`src/spectrum.rs:608–615, 640–647`). Saturate the placement estimate on both paths, following the work calculation in `src/convolution.rs:439–442`. Cover this independently of plan-size arithmetic in `COR-03`.

### Scope of the existing verification

The lane parity and carry tests provide coverage for the inputs and backends they execute. The low-level buffer preconditions above, adversarial file lifetimes, unexecuted vector backends, and arbitrarily large GPU dispatches require separate evidence. The 60-bit out-of-core multiplication scratch assertion at `src/gpu.rs:2998` is a constraint on future memory optimizations.

## 4. Optimization Opportunities (`OPT-*`)

> Every optimization candidate below was cross-checked against `docs/design/history.md`, `CLAUDE.md:331-341`, and `.prof-opt/2026-12-04-public-api/final.md` to ensure previously measured regressions are not re-proposed.

### `OPT-01`: 1D Overlap-Add Chunked Multiplication in `Product` (Unbalanced `l >> s` & Tier/VRAM Boundaries)
- **Location:** `src/convolution.rs:365-707` (`Plan`, `Product`), `src/files.rs:189-198` (`Product::mul_files`).
- **Severity / Impact & Confidence:** **High** (`1.25–2.5×` speedup for `l >= 8s`; `1.5–2×` across the 30→60-bit tier boundary; `4–16×` less scratch) | **High**
- **Problem / Opportunity:** When `l >> s`, direct `Product` pads the short operand `b` to `l + s - 1` (paying full `O((l+s) log(l+s))` transforms on `b`, blowing L2/L3 cache, and forcing 60-bit or out-of-core GPU paths as soon as `l + s - 1 > 15 << 21`).
- **Proposed Change:** Introduce `ProductMode::Chunked` inside `Product` that transforms `b` once (`b_spec`), streams chunks of `a` of length `c = min_size(inner) - s + 1` via 2 NTTs/chunk + streaming `AddCarry` overlap-add directly into `out`, and keeps unbalanced `l > 31.4M` products inside the fast 30-bit 5-prime tier. See **Section 6, Part B** for the complete implementation-ready design.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero overhead on `ProductMode::Direct`; preserves `TABLE_SLOPE`/`SCRATCH_SLOPE`.
  - **Benchmark:** Sweep `s ∈ {256, 1K, 4K, 16K, 64K, 256K}` × `l/s ∈ {3, 4, 5, 6, 8, 12, 16, 32, 64}` on 1t and multi-core in `examples/tune.rs` and `benches/ntt.rs`.

---

### `OPT-02`: Halve Scratch Footprint & Compact Cache Layout for Squaring (`Product::sqr` / `Convolution::sqr`)
- **Location:** `src/convolution.rs:385-393` (`Plan::scratch_len`), `src/convolution.rs:653-685` (`Product::sqr`), `src/convolution.rs:912-942` (`Convolution::sqr`), `src/convolution.rs:1094-1180` (`convolve_on`).
- **Severity / Impact & Confidence:** **High** (50% less scratch on 30-bit; 25–50% less on 60-bit) / **Medium** (3–8% runtime on L2/L3-bound sizes) | **High**
- **Problem / Opportunity:** `Plan::scratch_len` reserves a second-operand buffer for every prime even though `sqr` (`b == None`) never uses it. On 30-bit, prime outputs are strided by `2 * n_j` `u32`s with half the buffer untouched—halving cache density during CRT reads.
- **Proposed Change:** Add `Plan::sqr_scratch_len(&self)` (30-bit: `sizes.points().div_ceil(2)` `u64`s; 60-bit: `3 * n` `u64`s), expose `Product::sqr_scratch_len` / `Convolution::sqr_scratch_len` (`API-06`), and pack prime results contiguously in `convolve_on` when `b.is_none()`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Strictly non-breaking (`scratch.len() >= sqr_scratch_len()` still accepts `scratch_len()`). Verified compatible with GPU 60-bit out-of-core scratch check `scratch.len() >= 3 * n + y` (`src/gpu.rs:2998`), since `y == 0` when `b.is_none()`.
  - **Benchmark:** Benchmark `Product::sqr` across `N ∈ [2^14..2^21]` on 1t and multi-thread, comparing runtime and cache misses.

---

### `OPT-03`: Serial 30-bit Shared Second-Buffer (Part 1) & Optional Prime-Sequential `mul_low_mem` (Part 2)
- **Location:** `src/convolution.rs:385-393` (`Plan::scratch_len`), `src/convolution.rs:1094-1180` (`convolve_on`).
- **Severity / Impact & Confidence:** **High** (~40% scratch reduction for `no_std` / `Tuning::preset(1)`) | **High**
- **Problem / Opportunity:** 60-bit already uses a shared second buffer (`in_turn64`: `4 * n` instead of `6 * n` `u64`s) when primes run sequentially, whereas 30-bit always allocates `sizes.points()` `u64`s (one full second buffer per prime) even when `!reaches(floor, work)` (always true in `no_std` and `Tuning::preset(1)`). This inflates `BigBits`'s static stack frame (`NttScratch<N>` = `16.6N` limbs).
- **Proposed Change:**
  - **Part 1 (Phase 4 — zero compute overhead):** When `!reaches(floor, work)` on 30-bit, run primes sequentially using `sum(n_j)` `u32`s for prime results plus **one shared `max(n_j)` `u32` second buffer** (`(sizes.points() + max_n).div_ceil(2)` `u64`s — **~40% less scratch** and hotter L2/L3 reuse of the second buffer!). Export `SCRATCH_TURN_SLOPE32` / `EXTRA32` proved in `const` (shrinking `BigBits::NttScratch<N>` from `16.6N` to **`~13.5N`**!).
  - **Part 2 (Phase 5 — opt-in only if still needed):** Prime-sequential one-shot `mul_low_mem` building one prime's table at a time (~`6–8N` total stack), deferred until after Part 1 + `OPT-02` are measured in `BigBits`. *(Note: if ever implemented for 60-bit, `mul_low_mem` must stay CPU-only because GPU `product64` requires `scratch.len() >= 3 * n + y` at `src/gpu.rs:2998`.)*
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Part 1 has zero throughput loss on multi-core (pooled presets keep per-prime parallel buffers) and improves cache locality on serial builds.
  - **Benchmark:** Verify `BigBits` static frame reduction (`scratch.md` probe) and benchmark 1t `Product::mul` at `N ∈ [2^10..2^20]`.

---

### `OPT-04`: GPU 60-bit Carrying CRT in `Mode64::Rows` and `Mode64::Out`
- **Location:** `src/gpu.rs:3139-3183`, `src/gpu.rs:3340-3470`, `src/gpu.rs:3681-3698`.
- **Severity / Impact & Confidence:** **Medium** (~3× less device-to-host CRT transfer bandwidth on large split 60-bit GPU products) | **High**
- **Problem / Opportunity:** Whole-product GPU paths already use shared-memory Kogge-Stone carrying CRT (downloading `8` bytes/coeff + tiny tails instead of `24` bytes/coeff), whereas `Mode64::Rows` and `Mode64::Out` still land split `lo/mid/hi` (`24` bytes/coeff) and carry on the CPU (`docs/design/gpu.md:131-133`, `src/gpu.rs:3691-3695`).
- **Proposed Change:** Extend the `CARRY` CRT shader path to `Rows64::finish` batches, stitching per-batch carry tails into the host output slice on landing.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Moderate carry-stitch state across batches; removes `2 * len` host scratch read/write traffic during `Out::Carried`.
  - **Benchmark:** Benchmark `examples/out_of_ram.rs` and `profile_device64` under forced `device_chunk64` / `device_memory64`.

---

### `OPT-05`: Drop Redundant `fold` in GPU 30-bit `term_kernel` / `terms_kernel`
- **Location:** `src/gpu.rs:626-628` (`term_kernel`), `src/gpu.rs:667-670` (`terms_kernel`).
- **Severity / Impact & Confidence:** **Low** (1–3% on plain GPU 30-bit spectrum terms) | **High**
- **Problem / Opportunity:** `mont(a, b, p, pinv)` in `src/gpu.wgsl` already returns residues in `[0, 2p)` (narrow under `Lazy`). Line 627 (`let t = fold(prod, pr.p2);`) and the corresponding plain branch in `terms_kernel` perform a redundant branch/subtraction on values already `< 2p`.
- **Proposed Change:** Replace `let t = fold(prod, pr.p2);` with `let t = prod;` for `PLAIN` terms in `term_kernel` and `terms_kernel`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Bit-identical output (`fold` on `< 2p` is a no-op).
  - **Benchmark:** Verify bit-exact parity via GPU spectrum tests and time `profile_device_spectra`.

---

### `OPT-06`: Early Empty-Slice Short-Circuit in `Convolution::run`
- **Location:** `src/convolution.rs:944-957` (`Convolution::run`).
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:** Calling `Convolution::mul`/`sqr` with an empty slice executes full zero NTTs across all primes on CPU and GPU32 (and panics on GPU64 `Rows64::chunk`, `COR-05`).
- **Proposed Change:** Fill `out` with zeros and return `Ok(())` immediately when `x.is_empty() || y.is_some_and(|y| y.is_empty())` (implemented as part of `COR-05` in Phase 1).
- **Trade-offs & Verification / Benchmark Plan:** Zero overhead (one branch per call); verified with `COR-05` regression tests.

---

### `OPT-07`: SIMD `load64` (NEON `u64x2` / AVX2 / AVX-512 / WASM) & `fill_layer64`
- **Location:** `src/convolution.rs:253-273` (`loaded64`, `load64`), `src/twiddles.rs:694-715` (`fill_layer64`).
- **Severity / Impact & Confidence:** **Low** (cached ~1% Amdahl: `load64` is 2.2% of `wide_carried` 1t per `.prof-opt/2026-12-04-public-api/final.md:146`) / **Medium** (5–10% on one-shot lent 60-bit `Product::new_in`) | **Medium**
- **Problem / Opportunity:** `load64` performs scalar `under(16p/8p/4p/2p)` per limb (requiring NO 64-bit multiplies, so it vectorizes even on AArch64 NEON via `uint64x2_t` as well as `Avx2x64`/`Avx512x64`/`Wasm64` with `.reverse()`), and `fill_layer64` builds lent 60-bit twiddle layers with scalar `mul_shoup64` instead of `Lanes64::shoup_on` (amplified by `OPT-19`).
- **Proposed Change:** Vectorize `load64` via `on_lanes64` (plus a 2-lane NEON `u64x2` specialization) and vectorize `fill_layer64` via `Lanes64` for `layer.len() >= 2 * V::N`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Small code footprint; note `fill_layer64` becomes memory-bandwidth-bound past L3 (`docs/plans/open.md:36-38`).
  - **Benchmark:** Benchmark `profile_tables` (60-bit lent) and `wide_carried` via `prof-opt`.

---

### `OPT-08`: `shr1` Optimization in `factors_on` for `aarch64` (`Rounded` Only)
- **Location:** `src/twiddles.rs:95-120` (`factors_on`), `src/field.rs:1269-1272` (`Red = Rounded`).
- **Severity / Impact & Confidence:** **Low** (lent 30-bit table build on AArch64) | **High**
- **Problem / Opportunity:** On `aarch64` (`Red = Rounded`), `factors_on` computes `round(w * 2^31 / p)` where `floor = floor(w * 2^32 / p) <= 2^32 - 5`. Computing `(floor + 1) >> 1` avoids extra rounding steps without `u32` overflow risk. (Note: `AVX-512` and `WASM` use `Lazy`, not `Rounded`, so this applies exclusively to AArch64.)
- **Proposed Change:** Simplify the `Rounded` branch in `factors_on` to use `(floor + 1) >> 1`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Tiny simplification; verify bit-exact equality with `test_tables_hold_the_powers_of_their_roots` on AArch64.

---

### `OPT-09`: Device-Side 30-bit Twiddle Generation (`roots_kernel32`)
- **Location:** `src/gpu.rs:2150-2186` (`Gpu::table`, `Gpu::tables`), `src/gpu.rs:3261-3289` (`TableSpec64::make`).
- **Severity / Impact & Confidence:** **Medium** (cuts cold GPU first-call latency & removes duplicate `~40–48n` bytes of permanent host RAM cache) | **High**
- **Problem / Opportunity:** 60-bit GPU already generates core twiddle tables directly on the device (`roots_kernel64`, `docs/design/gpu.md:97-100`), whereas 30-bit GPU calls `dyn_ntt_table32::<P>(n)` on the CPU (permanently allocating and caching full host tables, rebuilding Shoup factors on AArch64 at line 2156) and uploads them over PCIe.
- **Proposed Change:** Add `roots_kernel32` mirroring `roots_kernel64` so 30-bit GPU core tables are generated directly on the device from `O(log n)` step roots without populating the CPU table cache.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** ~60 lines WGSL + Rust; zero hot-path change once cached.
  - **Benchmark:** Measure cold first-call GPU 30-bit latency and peak host RSS at `n ∈ [1<<18..1<<23]`.

---

### `OPT-10`: GPU 1-Word Montgomery Twiddles / On-the-Fly Core Roots (CubeCL/CUDA-Aligned)
- **Location:** `src/gpu.rs:3222-3289`, `src/gpu64.wgsl`, `docs/plans/cuda.md:113-115`.
- **Severity / Impact & Confidence:** **High** (halves 60-bit GPU twiddle VRAM & global-memory read bandwidth) | **Medium**
- **Problem / Opportunity:** Every 60-bit GPU root currently occupies 16 bytes `(w, wq)` (`48n` bytes across 3 primes). Because `Q::P = 1 mod 2^32`, 1-word Montgomery roots (`8` bytes) halve twiddle VRAM and bandwidth (`6` 32-bit muls vs `8` for Shoup per `docs/plans/cuda.md:113`).
- **Proposed Change:** Adopt 1-word Montgomery roots during Phase 5's CubeCL/CUDA backend work so WGSL shaders are not rewritten twice.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Significant shader churn; best paired with the planned CubeCL backend (`docs/plans/cubecl.md`).
  - **Benchmark:** Compare VRAM footprint and throughput at `n ∈ [1<<20..1<<24]` on discrete & unified GPUs.

---

### `OPT-11`: GPU-Specific 30-bit `NTT_COSTS_GPU` Cost Table
- **Location:** `src/preset.rs:72-179` (`NTT_COSTS`), `src/size.rs:111`, `docs/plans/open.md:64`.
- **Severity / Impact & Confidence:** **Medium** | **Medium**
- **Problem / Opportunity:** `Convolution::gpu32`, `SpectrumPlan::gpu32`, and GPU `Product` currently select 30-bit prime sizes using CPU `NTT_COSTS`, even though GPU global-memory `Trip` passes vs shared-memory `Tile` passes have very different relative costs than CPU scalar/SIMD stages (explicitly open in `docs/plans/open.md:64`).
- **Proposed Change:** Measure GPU odd-radix vs power-of-two costs across Metal/Vulkan/CUDA and add `NTT_COSTS_GPU` for GPU plans. Note that `Product`'s host `scratch_len` invariant is unaffected because GPU `product()` does not use host `scratch`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Must be empirically calibrated across target GPUs (Phase 5).
  - **Benchmark:** Sweep 30-bit GPU sizes across odd parts `{1, 3, 5, 9, 15, 25, 27, 45}` and compare end-to-end throughput.

---

### `OPT-12` (**Rejected**): Refresh 30-bit Prime Pool & Separate x86-64 Cost Table
- **Location:** `src/preset.rs:72-179`, `examples/pool_search.rs:16-19`, `docs/design/cpu.md:115-124`.
- **Status:** **Rejected** — Three separate measured `NTT_COSTS` tables (`aarch64`, `x86_64` i7-8750H, `wasm32`) **already exist** in `src/preset.rs:72-179`, the 30-bit tier has no radix-7, and `examples/pool_search.rs` already re-ran the search with radix-27 on 2026-11-30 proving only a **0.04%** mean-work delta (`1.0172` vs `1.0176`).

---

### `OPT-13` (**Rejected**): Fuse GPU 30-bit Load+First-Pass & Last-Pass+Pointwise
- **Location:** `src/gpu.rs:181-224` (`tile_kernel`, `tile_mul_kernel`), `src/gpu.rs:2568-2613` (`Job::forward`).
- **Status:** **Rejected** — **Already implemented.** `TripFwd`/`TileFwd` (`load = true, pair = true`) already fuse operand loading for both inputs into the first forward pass, and `TileMul`/`TileSqr` already fuse the last forward tile + `mont` pointwise + first backward tile. Standalone `Kernel::Load` only runs for tiny single-tile sizes (`n <= 2048`), far below GPU thresholds.

---

### `OPT-14`: Register-Accumulating Fused 60-bit CPU `mul_add_terms` with Shared Operand Deduplication
- **Location:** `src/spectrum.rs:1238-1283` (`AddTerms64`).
- **Severity / Impact & Confidence:** **Medium** | **Medium**
- **Problem / Opportunity:** `AddTerms64` dispatches per 256–512 point block (`src/spectrum.rs:1263-1278`) rather than per point, but still iterates over `prepared` terms sequentially inside each block—loading and storing `acc` (and reloading shared `x`/`y` operands) from L1d on every term. Per `.prof-opt/2026-12-04-public-api/final.md:116`, this left 60-bit 1t `mul_add_terms` at `-0.8%` compared to 30-bit's `+21–32%` gain.
- **Proposed Change:** Add specialized 2–4 term fused inner loops (for plain/scaled and deduplicated shared operands) that hold `acc` and shared operand vectors in registers across all terms before storing `acc` once.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Moderate code-size growth (mitigate by specializing only common 2–4 term patterns, falling back to the generic block loop).
  - **Benchmark:** Benchmark `profile_spectra` 60-bit multi-term batches on M1 and x86-64 AVX2 (paired with `OPT-19`).

---

### `OPT-15`: AVX-512 IFMA (`vpmadd52`) 60-bit Kernels & AArch64 NEON `u64x2` Non-Multiplying Helpers
- **Location:** `src/field.rs:1650-2206`.
- **Severity / Impact & Confidence:** **Medium** (hardware-dependent) | **Low**
- **Problem / Opportunity:** On AVX-512 IFMA CPUs (Ice Lake/Zen 4+), `vpmadd52luq`/`huq` can accelerate 60×60→120 modular products; on AArch64 (which lacks 64×64 SIMD multiply), non-multiplying 60-bit passes (`Reduced`, `dif2_unit`/`dit2_unit`, `load64`) can still vectorize 2 lanes at a time using NEON `uint64x2_t`.
- **Proposed Change:** Gate AVX-512 IFMA behind runtime CPUID detection (`leaf 7 EBX bit 21`) in Phase 5 once testable on real IFMA silicon; prototype NEON `u64x2` helpers for `Reduced`/`load64` and keep only if `prof-opt` confirms speedup.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Hardware-gated; must never merge untested AVX-512 IFMA code (`CLAUDE.md:69`).
  - **Benchmark:** Benchmark 60-bit `transform` and `product` on Zen 4/Ice Lake and M1.

---

### `OPT-16`: Hoist `narrow_tw` Vector Construction Across Leaves in 30-bit `core_2`
- **Location:** `src/transform.rs:727-855` (`narrow_run`, `leaf`).
- **Severity / Impact & Confidence:** **Low** | **Low**
- **Problem / Opportunity:** `narrow_run()` reconstructs `t2`/`t4`/`t8` via `narrow_tw` inside every cache-sized leaf invocation (`n / leaf_len` times).
- **Proposed Change:** Inspect LLVM disassembly on AArch64 and AVX2 first; if LLVM does not already hoist these loop-invariant twiddle vectors out of the leaf loop, pre-build and pass them once per `core_2` call.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Minimal complexity; strictly disassembly- and benchmark-gated (Phase 5).
  - **Benchmark:** `profile_layers` (`leaves` / `whole core`) on M1 and x86-64.

---

### `OPT-17`: Multi-Core Chunk-Level Parallelism in Chunked `Product`
- **Location:** Part of `ProductMode::Chunked` in `src/convolution.rs` (see Section 6, Part B.2).
- **Severity / Impact & Confidence:** **High** (near-linear multi-core scaling with zero intra-transform fork/join overhead) | **High**
- **Problem / Opportunity:** When chunked multiplication runs with a read-only pre-transformed `b_spec`, chunks are embarrassingly parallel. Running serial L2-resident chunk NTTs across `lanes` threads avoids intra-transform rayon synchronization overhead entirely.
- **Proposed Change:** Partition the `k` chunks into `lanes` contiguous groups writing into strictly disjoint slices of `out` plus private `short_cap`-limb tail buffers, followed by one `O(lanes * s)` serial overlap stitch. Detailed in **Section 6, Part B.2**.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** `lanes` is strictly capped by both group span (`>= short_cap`) and `SCRATCH_SLOPE` budget so compile-time scratch bounds never regress.
  - **Benchmark:** 4t/8t/12t unbalanced sweeps in `examples/tune.rs`.

---

### `OPT-18` (**Rejected**): Double-Buffered Async Staging for GPU 30-bit Multi-Prime Transforms
- **Location:** `src/gpu.rs:2860-2960` (`product`).
- **Status:** **Rejected** — False premise: `gpu::product` already uploads both operands once and encodes all 5–6 primes plus CRT into a **single** `wgpu` command buffer submission with zero per-prime host synchronization.

---

### `OPT-19`: Exploit `Q::P = 1 + ph * 2^32` (`mul_lo_p` / `mul_hi_p`) on CPU `Avx2x64`, `Avx512x64`, and `Wasm64`
- **Location:** `src/field.rs:1680` (`Q::P % 2^32 == 1`), `src/field.rs:1753-1755` (`shoup_on`), `src/field.rs:1865-1885` (`Avx2x64::mul_lo`/`mul_hi`), `src/field.rs:1965-1980` (`Avx512x64::mul_hi`), `src/field.rs:2091-2105` (`Wasm64::mul_lo`/`mul_hi`), `src/convolution.rs:315-320` (`point_settled_on`), `src/gpu64_native.wgsl:50-59`.
- **Severity / Impact & Confidence:** **High** (`~10–18%` across the entire 60-bit tier on x86-64 AVX2 and `wasm32` SIMD128; `~3–6%` on AVX-512) | **High**
- **Problem / Opportunity:**
  Every 60-bit prime `Q1..Q3` satisfies `p = 1 + ph * 2^32` with `ph = p >> 32 < 2^28` (compile-time asserted at `src/field.rs:1680`). The GPU shaders (`src/gpu64_native.wgsl:50-59`, `src/gpu64_pairs.wgsl:53-62`) already exploit this special form, **but CPU `Lanes64` still executes general 64×64 multiplies** `q.mul_lo(p)` inside `shoup_on` (the single hottest operation of every 60-bit butterfly and CRT!) and general `m.mul_hi(p)` inside `point_settled_on`!
  - Algebraically, for any `x ∈ [0, 2^64)` and `p = 1 + ph * 2^32` with `ph < 2^31`:
    ```text
    x * p = x_lo + 2^32 * (x_hi + x_lo * ph) + 2^64 * (x_hi * ph)
    ```
    Since `x_hi + x_lo * ph <= (2^32 - 1) + (2^32 - 1) * (2^28 - 1) < 2^60 < 2^64`, writing `x_hi + x_lo * ph = q * 2^32 + r` (`r < 2^32`) gives `x_lo + 2^32 * r <= 2^64 - 1 < 2^64` (never carries into bit 64!). Therefore **both** halves collapse to exact, branchless, compare-free formulas:
    1. **`mul_lo_p(x, ph) = x + ((x_lo * ph) << 32)`:**
       - AVX2 / WASM: **1** `vpmuludq` + 1 shift + 1 add = **3 ops** (vs general `mul_lo`: 3 `vpmuludq` + 3 shifts + 2 adds = **8 ops**!).
       - Cuts `shoup_on` from 10 to **8 `vpmuludq`s (-20% multiply instructions across the whole 60-bit NTT!)** — directly breaking AVX2 60-bit's near-parity with scalar `u64` noted in `docs/design/cpu.md:474-480`.
    2. **`mul_hi_p(x, ph) = x_hi * ph + ((x_hi + x_lo * ph) >> 32)`:**
       - AVX2 / AVX-512 / WASM: **2** `vpmuludq` + 2 shifts + 2 adds = **6 ops, zero masks, zero compares** (vs general `mul_hi`: 4 `vpmuludq` + 2 masks + 5 shifts + 6 adds = **17 ops**!).
       - (Bonus: `src/gpu64_native.wgsl:55-59` can also adopt this simpler compare-free `mul_hi_p`!)
- **Proposed Change:**
  Add default methods to `Lanes64` in `src/field.rs`:
  ```rust
  #[inline(always)]
  fn mul_lo_p(self, p: Self, _ph: Self) -> Self { self.mul_lo(p) }
  #[inline(always)]
  fn mul_hi_p(self, p: Self, _ph: Self) -> Self { self.mul_hi(p) }
  ```
  Override `mul_lo_p` on `Avx2x64` and `Wasm64` (keep `vpmullq` on `Avx512x64`, which is already 1 op), override `mul_hi_p` on `Avx2x64`, `Avx512x64`, and `Wasm64`, and call them in `shoup_on` (`src/field.rs:1753`) and `point_settled_on` (`src/convolution.rs:319`).
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero precision/correctness change (algebraic identity for all `u64`); adds ~25 lines across 3 SIMD impls.
  - **Verification & Benchmark:** Verify bit-exact parity via `test_vector_lanes_agree_with_one` on Rosetta AVX2, native x86-64 AVX2, AVX-512, and `wasm32-wasip1` SIMD128; benchmark 60-bit `transform`, `conv`, and `product` on i7-8750H and `wasm32`.

---

### `OPT-20`: Drop Redundant `Red::fold` on `Lazy` CPU Targets in `spectrum::add_range`
- **Location:** `src/spectrum.rs:1072` (`add_range`).
- **Severity / Impact & Confidence:** **Low** (1–3% on plain 30-bit CPU spectrum terms on x86-64 and WASM) | **High**
- **Problem / Opportunity:** In `add_range` (`src/spectrum.rs:1072`), the plain branch executes `Red::fold(Red::pointwise(a, b, p_inv, &m), &m)`. Only `Rounded::pointwise` (AArch64) produces values in `[0, 4p)`; `Lazy::pointwise` (x86-64 AVX2/AVX-512, WASM, scalar) **already returns `< 2p`**, making the `Red::fold` redundant (exact CPU counterpart to `OPT-05`).
- **Proposed Change:** Gate the fold on compile-time constant `<Red as Reduce>::ROUNDED`:
  ```rust
  let pw = Red::pointwise(a, b, p_inv, &m);
  let term = if <Red as Reduce>::ROUNDED { Red::fold(pw, &m) } else { pw };
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Trade-offs:** Zero risk; bit-identical output (`debug_assert!(term.all_lt(2 * m.q))` at line 1055 verifies the invariant).
  - **Benchmark:** Verify with `test_spectra_sum_shifted_signed_terms` on x86-64/WASM and measure `profile_spectra`.

---

## 5. API & Ergonomics Improvements (`API-*`)

> **Design Philosophy:** Per `CLAUDE.md:10-15` and `CLAUDE.md:110-113`, `bigbits-ntt`'s 12-type public API is intentionally minimal and settled. Every accepted improvement below is **strictly additive (zero new public types, zero breaking changes)**, `no_std`-compatible, zero-cost, and directly resolves caller friction observed in `BigBits`.

### `API-01`: Static Sizing Queries (`SpectrumPlan::spectrum_len32/64`, `lens32/64`, `Product::scratch_len_for`, `lens`)
- **Location:** `src/spectrum.rs:110-121` (`SpectrumPlan::table_len32/64`), `src/convolution.rs:546-552` (`Product::table_len`).
- **Severity / Impact & Confidence:** **High** | **High**
- **Problem / Opportunity:**
  - `SpectrumPlan` provides `table_len32(min_len, bound)` and `table_len64(min_len, bound)` without corresponding `spectrum_len32` / `spectrum_len64`. Static (`no_std`) callers allocating both tables and spectra before constructing a plan must hardcode internal layout math (`BigBits/src/utils/mul.rs:3201-3212`):
    ```rust
    // Current workaround in BigBits:
    pub(crate) const fn ntt_spectrum_words(tables: usize) -> usize { tables.div_ceil(2) }
    // Plus runtime assertion + dedicated regression test!
    ```
  - Similarly, `Product` exposes `Product::table_len(len_a, len_b, tuning)` without `scratch_len_for`, forcing static callers (`BigBits/src/utils/mul.rs:3340-3347`) to over-allocate worst-case `Product::SCRATCH_SLOPE / 2 * (la + lb) + Product::SCRATCH_EXTRA` before constructing `Product::new_in`, and forcing callers that need exact `(tables, scratch)` to plan twice.
- **Proposed Change:**
  Add exact static sizing methods (and paired tuple queries that plan only once):
  ```rust
  impl SpectrumPlan<'static> {
      pub fn spectrum_len32(min_len: usize, bound: Bound) -> Result<usize, NttError>;
      pub fn spectrum_len64(min_len: usize, bound: Bound) -> Result<usize, NttError>;
      /// Returns `(table_len, spectrum_len)` in a single planning pass.
      pub fn lens32(min_len: usize, bound: Bound) -> Result<(usize, usize), NttError>;
      pub fn lens64(min_len: usize, bound: Bound) -> Result<(usize, usize), NttError>;
  }

  impl Product<'static> {
      pub fn scratch_len_for(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<usize, NttError>;
      /// Returns `(table_len, scratch_len)` in a single planning pass.
      pub fn lens(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<(usize, usize), NttError>;
  }
  ```
  **Before / After (`BigBits::ntt_static`):**
  ```rust
  // Before:
  let tables = Product::table_len(la, lb, t).expect(NTT_REACH);
  let work = Product::SCRATCH_SLOPE / 2 * (la + lb) + Product::SCRATCH_EXTRA;
  let [tables, scratch] = unsafe { guard.get_splits([tables, work]) };

  // After:
  let (tables, work) = Product::lens(la, lb, t).expect(NTT_REACH);
  let [tables, scratch] = unsafe { guard.get_splits([tables, work]) };
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None (purely additive, `no_std`-compatible).
  - **Ergonomics benefit:** Eliminates caller-side buffer-ratio assumptions and double-planning overhead.
  - **Verification:** Assert `SpectrumPlan::lens32(n, b) == Ok((p.table_len(), p.spectrum_len()))` and `Product::lens(a, b, t) == Ok((Product::table_len(a, b, t)?, p.scratch_len()))` across 30-bit, 60-bit, Direct, and Chunked plans.

---

### `API-02`: Export `Tuning::min_preset_pool_from()/64` & Public Knob Clamp Range Constants
- **Location:** `src/lib.rs:410-478` (`tuning! pub`), `src/lib.rs:564-589` (`Tuning::preset`), `src/preset.rs`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  1. Callers that want to avoid triggering rayon's global pool initialization on small inputs must scan `Tuning::preset(2..=1024)` in a 1,023-iteration `const` loop (`BigBits/src/utils/mod.rs:340-351`) because the crate exports neither its preset rows nor their minimum `pool_from`.
  2. External tuning schemas (`BigBits/src/tuning/schema.rs:84-125` + `BigBits/src/tests/test_tuning.rs:232-255`) must duplicate and test the clamp bounds of public `Tuning` setters (`trip >= 16`, `cut_light >= 1`, `load_top_from >= 2`, `line ∈ 8..=4096`, `device_group ∈ pow2(1..=256)`, `device_native64 ∈ 0..=1`). *(Note: `leaf_log` and `crt_block` are intentionally `pub(crate)` per `CLAUDE.md:273-277` and must NOT be exposed publicly.)*
- **Proposed Change:**
  ```rust
  impl Tuning {
      /// Minimum `pool_from` across all multi-thread rows of `Tuning::preset` on this target.
      pub const fn min_preset_pool_from() -> Option<usize>;
      /// Minimum `pool_from64` across all multi-thread rows of `Tuning::preset` on this target.
      pub const fn min_preset_pool_from64() -> Option<usize>;

      // Public clamp bounds (strictly for fields in `tuning! { pub { .. } }`):
      pub const TRIP_MIN: usize = 16;
      pub const CUT_MIN: usize = 1;
      pub const LOAD_TOP_FROM_MIN: usize = 2;
      pub const LINE_RANGE: (usize, usize) = (8, 4096);
      pub const DEVICE_GROUP_RANGE: (u32, u32) = (1, 256);
  }
  ```
  **Before / After (`BigBits/src/utils/mod.rs`):**
  ```rust
  // Before: 12-line const loop scanning Tuning::preset(2..=1024).
  // After:
  const NTT_POOL_LEAST: usize = match bigbits_ntt::Tuning::min_preset_pool_from() {
      Some(v) => v,
      None => usize::MAX,
  };
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None.
  - **Verification:** `const` assertions checking every exported constant matches `tuning!`'s actual clamp closures and that `min_preset_pool_from()` equals the minimum over `preset::PRESETS[1..]`.

---

### `API-03`: Export Tier Capacity & Signed Bound Constants
- **Location:** `src/size.rs:531-590`, `src/spectrum.rs:110-155`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** Callers computing soundness guards (such as `BigBits/src/utils/mul.rs:8160-8164` hardcoding `NTT_BATCH_MAX_SIZE = 135 << 41` and `NTT_COEF_ROOM = 1 << 48` under 177-bit signed headroom) must mirror internal tier ceilings and write parity tests to detect drift. Importantly, the 30-bit tier has **two** distinct length ceilings: `15 << 21` (`31_457_280`) for 5 primes (`P1, P2, P3, P5, P8`, up to ~2.35M terms / `Bound::Bits(145)`) and `9 << 21` (`18_874_368`) for 6 primes (verified in `docs/design/cpu.md:37, 126-128` and `src/field.rs:65-120`).
- **Proposed Change:**
  ```rust
  impl SpectrumPlan<'static> {
      /// Max coefficients held by 5 primes of the 30-bit pool (`15 << 21 = 31_457_280`).
      pub const MAX_LEN32_FIVE: usize = 15 << 21;
      /// Max coefficients held by 6 primes of the 30-bit pool (`9 << 21 = 18_874_368`).
      pub const MAX_LEN32_SIX: usize = 9 << 21;
      /// Max coefficients held by the 60-bit tier (`135 << 41` on 64-bit; `MAX_SIZE64` per COR-03 on 32-bit).
      pub const MAX_LEN64: usize = crate::size::MAX_LEN64;
      /// Max signed bit bound (`Bound::Signed(bits)`) held by 6 primes (30-bit) and 3 primes (60-bit).
      pub const MAX_SIGNED_BITS32: u32 = 177;
      pub const MAX_SIGNED_BITS64: u32 = 177;
  }
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None.
  - **Verification:** Add unit tests asserting `cpu32`/`cpu64` accept `MAX_LEN*` and reject `MAX_LEN* + 1` (and accept `Bound::Signed(177)`, reject `Bound::Signed(178)`).

---

### `API-04`: Auto-Tier `SpectrumPlan::cpu` & Single-Handoff `SpectrumPlan::scope`
- **Location:** `src/spectrum.rs:72-109` (`SpectrumPlan::cpu32/64`), `src/lib.rs:648-671` (`placed`).
- **Severity / Impact & Confidence:** **High** | **High**
- **Problem / Opportunity:**
  1. `Product::new` automatically selects 30-bit vs 60-bit using `tuning.wide` and tier reach, whereas `SpectrumPlan` only offers explicit `cpu32`/`cpu64`—forcing callers to reimplement tier selection (`BigBits/src/utils/mul.rs:3184-3195`).
  2. Multi-call spectrum sessions (e.g., middle products: 2 forwards + 1 multiply + 1 invert; batches: `I` forwards + `O` accumulates/inverts) suffer two penalties when called from outside rayon's pool: (a) each call past `pool_from` incurs its own ~12 µs rayon hand-off, and (b) each call is checked individually against `pool_from` rather than summing the session's `ops` transforms (unlike `Convolution`, which counts 3 transforms together). `BigBits` had to write `utils::on_pool` (`BigBits/src/utils/mod.rs:320-325`) and `ntt_spectra_pooled`/`ntt_placed` (`BigBits/src/utils/mul.rs:3218-3234`) to work around this.
- **Proposed Change:**
  ```rust
  impl SpectrumPlan<'static> {
      /// Chooses 30-bit or 60-bit automatically from `tuning.wide()` and tier reach, matching `Product::new`.
      #[cfg(feature = "std")]
      pub fn cpu(min_len: usize, bound: Bound, tuning: &Tuning) -> Result<Self, NttError>;
  }

  impl SpectrumPlan<'_> {
      /// Runs a multi-call session (`ops` transform-equivalents) under a single rayon pool hand-off
      /// when `ops * plan_points >= pool_from`, passing a scoped view whose `on_pool` is already active.
      #[cfg(feature = "std")]
      pub fn scope<R: Send>(&self, ops: usize, f: impl FnOnce(&Self) -> R + Send) -> R;
  }
  ```
  **Before / After (`BigBits::ntt_mid_mul_dyn_at`):**
  ```rust
  // Before:
  let (plan, wide) = ntt_spectrum_plan(len, bound, t)?;
  let words = plan.spectrum_len();
  ntt_placed(ntt_spectra_pooled(words, wide, t), || ntt_mid_band(&plan, ...));

  // After:
  let plan = SpectrumPlan::cpu(len, bound, t)?;
  plan.scope(3, |plan| ntt_mid_band(plan, ...));
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None.
  - **Ergonomics benefit:** Eliminates both tier-dispatch boilerplate and external rayon hand-off wrappers; fixes the middle-product pool threshold gap documented in `BigBits/docs/ntt_integration.md:96-116`.
  - **Verification:** Verify zero extra rayon hand-offs when called from outside the pool, and verify `scope` respects `COR-10` (stays serial on 1-thread pools).

---

### `API-05`: Deferred GPU Fault Inspection (`Spectrum::error(&self)`)
- **Location:** `src/spectrum.rs:480-782` (`Spectrum`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** On GPU plans, `forward`, `mul_add*`, `mul_assign`, and `square` do not return `Result`—they stash the first device fault in `self.fault` and only surface it when `plan.invert(s, ...)` consumes `s`. A caller assembling a large multi-term GPU batch cannot detect an early OOM/validation fault and fall back to CPU without discarding or inverting the spectrum.
- **Proposed Change:** Add a zero-cost non-consuming getter on `Spectrum<'_>`:
  ```rust
  impl Spectrum<'_> {
      /// The first device error recorded while building this spectrum, if any (always `None` on CPU plans).
      pub fn error(&self) -> Option<NttError> {
          self.fault.clone().map(device_error)
      }
  }
  ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None (`no_std`-compatible, returning `None` unconditionally when `wgpu` is disabled).
  - **Verification:** Unit test asserting `s.error().is_none()` on CPU and `s.error().is_some()` after a simulated GPU fault prior to `invert`.

---

### `API-06`: Add `Product::sqr_scratch_len(&self)` & `Convolution::sqr_scratch_len(&self)`
- **Location:** `src/convolution.rs:653-685` (`Product::scratch_len`, `Product::sqr`), `src/convolution.rs:912-942` (`Convolution::scratch_len`, `Convolution::sqr`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** Paired with `OPT-02`, squaring requires only half the 30-bit scratch (and `3 * n` instead of `4 * n`/`6 * n` on 60-bit), but `sqr()` currently asserts `scratch.len() >= self.scratch_len()`.
- **Proposed Change:** Expose `pub fn sqr_scratch_len(&self) -> usize` on both `Product` and `Convolution` (plus `Product::sqr_scratch_len_for(len, tuning)` if needed) and relax `sqr()`'s assertion to `scratch.len() >= self.sqr_scratch_len()`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None (`scratch_len() >= sqr_scratch_len()`, so existing callers passing `scratch_len()` continue to work unchanged).
  - **Verification:** Verify `sqr` passes with exact `sqr_scratch_len()` slices on 30-bit, 60-bit, CPU, GPU, and `tests/no_heap.rs`.

---

### `API-07`: Clarify `Tuning::preset(0)` & Add `Tuning::preset_for_pool()`
- **Location:** `src/lib.rs:564-588` (`Tuning::preset`).
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:** Unlike `rayon::ThreadPoolBuilder::num_threads(0)` and `BigBits::set_threads(0)` (where `0` means "use all available CPUs"), `Tuning::preset(0)` returns `PRESETS[0]` (the **1-thread serial** preset with `pool_from: None`!). A developer passing `0` expecting auto-parallelism silently gets single-threaded execution.
- **Proposed Change:**
  1. Document `threads == 0` explicitly in `Tuning::preset`'s rustdoc (*"`threads <= 1` selects the one-thread serial preset; use `Tuning::preset_for_pool()` to match the active rayon pool"*).
  2. Add:
     ```rust
     #[cfg(feature = "std")]
     pub fn preset_for_pool() -> Tuning {
         Self::preset(rayon::current_num_threads())
     }
     ```
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None; preserves `const fn` on `preset()`.
  - **Verification:** Doctest verifying `Tuning::preset(0) == Tuning::preset(1)` and `Tuning::preset_for_pool()`.

---

### `API-08`: Document Internal Stack Footprint (`no_std`) & Eliminate Unconditional 74–148 KiB Stack Allocation in `AddTerms32/64`
- **Location:** `src/crt.rs:338` (`crt_on`), `src/spectrum.rs:992, 1011, 1092, 1242, 1285` (`TERMS_BATCH`, `AddTerms32`, `AddTerms64`, `Twist32`, `Twist64`), `README.md:322-356`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  1. **Hidden 74–148 KiB stack spike in `Spectrum::mul_add_terms`:** `TERMS_BATCH = 8` (`src/spectrum.rs:992`). `Twist32` is **9,252 bytes (~9.0 KiB)** and `Twist64` is **18,496 bytes (~18.1 KiB)**. Both `AddTerms32::on` (`src/spectrum.rs:1011`) and `AddTerms64::on` (`src/spectrum.rs:1242`) unconditionally allocate `[MaybeUninit<Twist32/64>; 8]` on the stack—**~74 KiB** (30-bit) and **~148 KiB** (60-bit)—**even when zero terms are shifted (`shift == 0`)!** When `BigBits` adopts `mul_add_terms` in `ntt_batch_static<N, 2, 3>` (`no_std`, already using `28 * N` limbs on stack, ~1.84 MiB at `N = 8192`), an undocumented 74–148 KiB frame spike risks stack overflow on 1 MiB (Windows) or 2 MiB default thread stacks!
  2. **Other undocumented internal stack frames:** `crt_on` (`src/crt.rs:338`) unconditionally allocates `[[u32; BLOCK_MOST]; K]` = **24 KiB** on the stack regardless of `tuning.crt_block` (`BLOCK_MOST = 1024`, and note `with_crt_block` is `pub(crate)` so callers cannot shrink it); single-term `mul_add_shifted` allocates 1 `Twist32` (~9.0 KiB) or 1 `Twist64` (~18.1 KiB).
  *(Note: `NttError` already has `#[non_exhaustive]` at `src/size.rs:288`.)*
- **Proposed Change:**
  1. In `AddTerms32::on` / `AddTerms64::on`, split a `#[inline(never)]` fast path when **no** term in the batch requires a `Twist` (`shift == 0`), avoiding the 74–148 KiB `twists` array entirely for plain/scaled batches; and cap `TWISTS_BATCH` (or split batches whenever > 2–4 distinct shifted terms exist) to keep peak stack under ~36 KiB even for shifted batches.
  2. In `crt_on` (`src/crt.rs:338`), size the stack array to `B::N` (`[[u32; B::N]; K]` via `const B: usize` instead of `BLOCK_MOST`) or document the exact 24 KiB CRT frame alongside `Twist32`/`Twist64` and `AddTerms32/64` in `README.md`'s `"Without std"` section and `src/lib.rs` crate docs.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Breaking-change impact:** None; zero heap allocations (`no_heap` and `no_std` intact).
  - **Verification:** Measure stack high-water mark in `tests/no_std.rs` / `BigBits` static frame probes before and after adopting `mul_add_terms`.

---

### `API-09` (**Rejected**): Halve `TABLE_SLOPE` / `SCRATCH_SLOPE` to Per-Coefficient Convention
- **Location:** `src/convolution.rs:565-610`, `src/spectrum.rs:131-154`.
- **Status:** **Rejected** — Changing the numeric values of existing public `const`s while keeping their names and types is a **silent breaking change** (caller code like `BigBits`'s `Product::TABLE_SLOPE / 2` compiles without warning and panics at runtime with halved buffers!). Instead, add additive per-coefficient `const fn` sizing helpers (`INT-09`).

---

### `API-10` (**Rejected**): `dev` Feature `Twidles` Typo Aliases
- **Location:** `src/twiddles.rs:39`, `CLAUDE.md:168`.
- **Status:** **Rejected** — `CLAUDE.md:168` explicitly codifies: *"`Twidles` in table names is the name, not a typo."* Adding duplicate aliases under `dev` creates unnecessary naming divergence against the crate's stated convention.

---

## 6. `BigBits` Integration (`INT-*`) & `Product` API Chunking Design Plan

### Part A — `BigBits` Integration Audit (`INT-01`..`INT-09`)

`BigBits` (`../BigBits/Cargo.toml:14`) currently pins `bigbits-ntt` at commit `ce3e1e22cac487e746c3c26490effaa23690f89f`, behind `bigbits-ntt` `HEAD` (`ad3ab35`, which landed `Spectrum::mul_add_terms`, GPU carrying CRT, and `MulTerms` speedups). Below is every integration friction point audited across `../BigBits`:

#### `INT-01`: Replace 1,023-iteration `const` `NTT_POOL_LEAST` scan with `Tuning::min_preset_pool_from()`
- **Location:** `../BigBits/src/utils/mod.rs:340-351` (`NTT_POOL_LEAST`), `src/lib.rs:578-588` (`Tuning::preset`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** To avoid lazily initializing rayon's global thread pool on small dynamic products (`ntt_tuning` at `../BigBits/src/utils/mod.rs:428-432`), `BigBits` scans `Tuning::preset(2..=1024)` in a `const` loop and warns in comments that presets wider than 1024 threads would be missed.
- **Proposed Change:** Implement `API-02` (`Tuning::min_preset_pool_from()`), then replace lines 340–351 of `../BigBits/src/utils/mod.rs` with a 1-line call to `Tuning::min_preset_pool_from().unwrap_or(usize::MAX)`.
- **Trade-offs & Verification / Benchmark Plan:** Zero runtime cost; verified by `BigBits`'s `test_ntt_calm_calls_reach_no_pool_floor` (`../BigBits/src/tests/test_tuning.rs:262`) and `tests/static_no_pool.rs`.

---

#### `INT-02`: Replace hardcoded `ntt_spectrum_words = tables.div_ceil(2)` with `SpectrumPlan::spectrum_len32/64`
- **Location:** `../BigBits/src/utils/mul.rs:3201-3212` (`ntt_spectrum_words`, `ntt_spectrum_holds`), `../BigBits/src/utils/mul.rs:5212` (`static_mid_ntt_lens`), `../BigBits/src/utils/mul.rs:8461` (`ntt_batch_static`), `src/spectrum.rs:110-121`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** Static (`no_std`) middle products and batches must allocate table and spectrum buffers before constructing `SpectrumPlan::cpu32_in`. Because `bigbits-ntt` lacks `SpectrumPlan::spectrum_len32`, `BigBits` hardcodes `tables.div_ceil(2)`, adds a runtime `assert!(plan.spectrum_len() == words)` guard, and maintains `test_ntt_spectrum_words_are_the_plans`.
- **Proposed Change:** Implement `API-01` (`SpectrumPlan::lens32(len, bound)`), then delete `ntt_spectrum_words`, `ntt_spectrum_holds`, and the parity test in `BigBits`.
- **Trade-offs & Verification / Benchmark Plan:** Eliminates fragile coupling to internal 30-bit packing; avoids double planning in `static_mid_ntt_lens` and `ntt_batch_static`.

---

#### `INT-03`: Replace mirrored `NTT_BATCH_MAX_SIZE` & `NTT_COEF_ROOM` constants with crate constants
- **Location:** `../BigBits/src/utils/mul.rs:8160-8164` (`NTT_BATCH_MAX_SIZE`, `NTT_BATCH_WIDEST`), `../BigBits/src/utils/mod.rs:202` (`NTT_COEF_ROOM`), `src/size.rs:531-590`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** `BigBits` mirrors `135 << 41` and `177`-bit signed headroom (`128 + 48 < 177`) manually and maintains `test_ntt_batch_max_size_is_the_crates` to catch drift—and `135 << 41` is wrong on 32-bit targets once `COR-03` caps 60-bit sizes to `MAX_SIZE64`!
- **Proposed Change:** Implement `API-03` (`SpectrumPlan::MAX_LEN64`, `MAX_LEN32_FIVE`, `MAX_LEN32_SIX`, `MAX_SIGNED_BITS32/64`) and derive `NTT_BATCH_MAX_SIZE` and `NTT_COEF_ROOM` directly from them (`1 << (SpectrumPlan::MAX_SIGNED_BITS32 - 129)`).
- **Trade-offs & Verification / Benchmark Plan:** Single source of truth across 32-bit and 64-bit targets; verify with `BigBits`'s `test_batch.rs`.

---

#### `INT-04`: Bump `BigBits` pin past `ad3ab35` & migrate `ntt_batch_output` to `Spectrum::mul_add_terms`
- **Location:** `../BigBits/Cargo.toml:14`, `../BigBits/src/utils/mul.rs:8248-8255` (`ntt_batch_output`), `src/spectrum.rs:579-696` (`Spectrum::mul_add_terms`).
- **Severity / Impact & Confidence:** **High** (**+21–32%** measured 30-bit multi-term batch speedup per `.prof-opt/2026-12-04-public-api/final.md`) | **High**
- **Problem / Opportunity:** Because `BigBits` pins `ce3e1e2`, `ntt_batch_output` (`../BigBits/src/utils/mul.rs:8249-8252`) still loops over terms calling `fused.mul_add_shifted(of(a), of(b), rest, sign)` one term at a time—streaming the accumulator out of L1d/L2 and reloading shared operand spectra on every term:
  ```rust
  // Current BigBits/src/utils/mul.rs:8248-8252:
  let mut fused = plan.zeroed(sum);
  for (a, b, neg, rest) in batch_fused(shape, live, k) {
      let sign = if neg { Sign::Minus } else { Sign::Plus };
      fused.mul_add_shifted(of(a), of(b), rest, sign);
  }
  ```
- **Proposed Change:** After landing Phase 1 (`COR-01`, `COR-04`) and `API-08` (so `mul_add_terms` does not spike `ntt_batch_static`'s stack by 74 KiB!), bump `BigBits`'s git pin and collect up to `I*(I+1)/2` terms into a small stack array passed to `fused.mul_add_terms(&terms)`.
- **Trade-offs & Verification / Benchmark Plan:**
  - **Risk check:** Must land `API-08`'s stack reduction before adopting `mul_add_terms` in `ntt_batch_static` to protect `no_std`/1 MiB stack budgets!
  - **Benchmark:** Run `BigBits` batch benchmarks (`batch_mul_dyn`, `batch_mul_static`) before/after migration.

---

#### `INT-05`: Replace `BigBits` `utils::on_pool` & `ntt_spectra_pooled` glue with `SpectrumPlan::scope`
- **Location:** `../BigBits/src/utils/mod.rs:320-325` (`on_pool`), `../BigBits/src/utils/mul.rs:3218-3234` (`ntt_spectra_pooled`, `ntt_placed`), `../BigBits/src/utils/mul.rs:5184-5186` (`ntt_mid_mul_dyn_at`), `../BigBits/src/utils/mul.rs:8303-8308` (`ntt_batch_dyn`).
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:** `BigBits` manually replicates `bigbits-ntt`'s internal pool-work arithmetic (`2 * words >= pool_from` vs `words >= pool_from64`) and wraps middle-product / batch sessions in `utils::on_pool` (`rayon::scope`) to avoid paying ~12 µs per `forward`/`mul_add`/`invert` call. Even with `on_pool`, each individual call inside `ntt_mid_mul_dyn_at` is still compared alone against `pool_from` rather than counting all 3 transforms together (`../BigBits/docs/ntt_integration.md:96-116`).
- **Proposed Change:** Adopt `API-04` (`plan.scope(ops, |plan| ...)`), deleting `ntt_spectra_pooled`, `ntt_placed`, and `utils::on_pool` (if unused elsewhere).
- **Trade-offs & Verification / Benchmark Plan:** Eliminates duplicated work-threshold math; benchmark `ntt_mid_mul_dyn` at `s ∈ [3500..65536]` on 4–12 threads.

---

#### `INT-06`: Shrink `BigBits` static `NttScratch<N>` (`16.6N` → `~13.5N`) via `OPT-03` Part 1 & `OPT-02`
- **Location:** `../BigBits/src/utils/mul.rs:3299-3305` (`NTT_ROWS`, `NTT_EXTRA`, `NttScratch`), `../BigBits/docs/ntt_integration.md:65-78`, `src/convolution.rs:385-393`.
- **Severity / Impact & Confidence:** **High** (saves ~3.1N limbs ≈ 200 KiB stack at `N = 8192` in `no_std`) | **High**
- **Problem / Opportunity:** `BigBits`'s static `NttScratch<N>` reserves `Product::TABLE_SLOPE / 2 + Product::SCRATCH_SLOPE / 2` = `16N + 512` limbs on x86-64 (`18.6N` total in `mul_static`), even though static entries are **strictly single-threaded** (`ntt_off_pool`) and never run primes in parallel!
- **Proposed Change:** After landing `OPT-03` Part 1 (`SCRATCH_TURN_SLOPE32` / `SCRATCH_TURN_EXTRA32` using one shared second buffer when off-pool) and `OPT-02`/`API-06` (`sqr_scratch_len`), switch `BigBits`'s `NTT_ROWS` to use `Product::SCRATCH_TURN_SLOPE / 2` (~`13.5N` for `mul`, ~`12N` for `sqr`).
- **Trade-offs & Verification / Benchmark Plan:** Zero runtime penalty on static calls (often faster due to hotter L2/L3 second-buffer reuse); verify via `BigBits`'s stack-depth probe and `tests/no_std.rs`.

---

#### `INT-07`: Eliminate `ntt_static` worst-case scratch split, tuner `Load::work` fragility, & duplicated knob clamps
- **Location:** `../BigBits/src/utils/mul.rs:3340-3347` (`ntt_static`), `../BigBits/src/tuning/tuner/sections/ntt.rs:87-95` (`Load::work`), `../BigBits/src/tuning/schema.rs:84-125`, `../BigBits/src/tests/test_tuning.rs:232-255`.
- **Severity / Impact & Confidence:** **Medium** | **High**
- **Problem / Opportunity:**
  1. `ntt_static` (`../BigBits/src/utils/mul.rs:3340-3345`) requests exact `Product::table_len(la, lb, t)` but must request worst-case `Product::SCRATCH_SLOPE / 2 * (la + lb) + Product::SCRATCH_EXTRA` for `work` because `Product` has no static `scratch_len_for` / `lens` query.
  2. `Load::work` (`../BigBits/src/tuning/tuner/sections/ntt.rs:87-95`) reconstructs `bigbits-ntt`'s internal pool-work formula as `3 * Product::table_len(l, l, &NTT_ONE)` (Mul) and `2 * Product::table_len(l, l, &NTT_ONE)` (Sqr). This silently breaks if a tuned product crosses onto the 60-bit tier (`table_len == 6*n`, work == `3*n`) or uses `ProductMode::Chunked` (`table_len` is the inner chunk's table, not total work!).
  3. `schema.rs:111-123` duplicates `Tuning`'s public clamp floors (`1`, `2`), tested via `test_ntt_knob_ranges_are_the_crates_clamps`.
- **Proposed Change:**
  1. Use `API-01` (`Product::lens(la, lb, t)`) in `ntt_static`.
  2. Use `API-02` (`Tuning::CUT_MIN`, `Tuning::LOAD_TOP_FROM_MIN`) directly in `schema.rs`.
  3. Optionally expose `Product::work(&self) -> usize` (or document `table_len` vs `work`) if `BigBits`'s tuner extends to 60-bit or unbalanced chunked loads.
- **Trade-offs & Verification / Benchmark Plan:** Purely additive; verified by `test_ntt_knob_ranges_are_the_crates_clamps` and `BigBits` tuner smoke run.

---

#### `INT-08`: Replace `BigBits`'s manual `ntt_spectrum_plan` tier switch with `SpectrumPlan::cpu`
- **Location:** `../BigBits/src/utils/mul.rs:3184-3195` (`ntt_spectrum_plan`), `src/spectrum.rs:72-109`.
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:** `BigBits` manually duplicates `Product`'s 30-bit vs 60-bit fallback logic (`if !t.wide().is_some_and(|w| len >= w) { if let Ok(p) = SpectrumPlan::cpu32(...) ... } SpectrumPlan::cpu64(...)`).
- **Proposed Change:** Adopt `API-04` (`SpectrumPlan::cpu(len, bound, t)`) and delete `ntt_spectrum_plan` (returning `wide` is no longer needed once `SpectrumPlan::scope` handles pool-floor selection internally!).
- **Trade-offs & Verification / Benchmark Plan:** Deletes ~15 lines of glue; zero runtime change.

---

#### `INT-09`: Update stale `docs/plans/bigbits.md` & add `const fn` per-coefficient sizing helpers
- **Location:** `docs/plans/bigbits.md:1-70`, `src/spectrum.rs:131-154`, `src/convolution.rs:565-610`.
- **Severity / Impact & Confidence:** **Low** | **High**
- **Problem / Opportunity:**
  1. `docs/plans/bigbits.md` claims *"it does not build against this crate yet"* and *"pinned to `fe508c3`"*, which has been obsolete since `BigBits` moved to `ce3e1e2` and went `no_std` on 2026-12-03.
  2. `SpectrumPlan` callers (`../BigBits/src/utils/mul.rs:5195, 8411` and `../BigBits/src/utils/mod.rs:358`) repeatedly divide `SpectrumPlan::TABLE_SLOPE32 / 2` and `SPECTRUM_SLOPE32 / 2` because the slopes follow the 2-operand `Product` convention.
- **Proposed Change:** Update `docs/plans/bigbits.md` to reflect `BigBits`'s current `no_std` integration and pin state, and add additive `const fn max_table_len32(min_len: usize) -> usize` / `max_spectrum_len32(min_len: usize) -> usize` helpers on `SpectrumPlan` (without breaking `TABLE_SLOPE*`!).
- **Trade-offs & Verification / Benchmark Plan:** Zero breaking changes; verify `cargo test --doc`.

---

### Part B — Implementation-Ready Design Plan: Chunking Algorithm in the `Product` API

> **Strict Scope:** Scoped exclusively to `Product` (`src/convolution.rs` and `src/files.rs`). `Convolution` (un-carried three-limb polynomial convolution) and `SpectrumPlan` (explicit batch spectra) remain untouched.

#### B.1 Analysis of Existing & Historical Chunking in `BigBits`
- **Current Ground Truth:** `BigBits` has **zero** active NTT or FFT chunking. `ntt_entry_dyn_at` (`../BigBits/src/utils/mul.rs:3257-3276`) and `ntt_entry_static_at` (`../BigBits/src/utils/mul.rs:3315-3348`) pass `(a, b)` directly to `Product::new` / `Product::new_in`.
- **Historical Lessons (`../BigBits/docs/mul.md`):**
  - `BigBits` deleted `chunking_karatsuba` on 2026-12-04 in favor of recursive `split_mul` (`../BigBits/docs/mul.md:169-175`).
  - `BigBits` deleted its old static NTT transform-past-`N` chunking on 2026-11-17 (`8a5180b`, `../BigBits/docs/mul.md:1141-1142`).
  - An emulated FFT chunker benchmarked on 2026-11-12 won **1.1–1.6×** for unbalanced `l >= 8s` (`s >= 192`), breaking even around `l ≈ 4s..6s` and losing below `l < 4s` (`../BigBits/docs/mul.md:1176-1178`).
  - Today, `dyn_large_priced` (`../BigBits/src/utils/mul.rs:3587-3597`) falls back to Karatsuba on very unbalanced large products precisely because unchunked NTT pads the short operand `b` to `l + s - 1`.
- **Why 1D Overlap-Add Chunking Belongs Inside `bigbits-ntt::Product` (Not `BigBits`):**
  1. **Transform-once reuse of `b_spec` (-33% compute):** Transforming the short operand `b` once and reusing its residue spectrum across all `k` chunks drops per-chunk cost from 3 NTTs to **2 NTTs**. An external caller cannot do this through `Product` without re-transforming `b` every chunk or rebuilding `Product`'s carried CRT over `SpectrumPlan` (which cannot carry on-the-fly without 3× output memory!).
  2. **Zero-allocation streaming overlap-add (`AddCarry`):** Inside `Product`, each chunk's carried CRT adds directly into `out[base .. base + mi]` with `O(1)` carry state—zero temporary `O(c + s)` per-chunk product buffers, preserving `tests/no_heap.rs` and `no_std`.
  3. **Exact prime-size, cache, tier, and VRAM alignment:** Only `Product` sees `ntt_sizes32`/`ntt_size64` smooth sizes, the 5-prime vs 6-prime switch (`~2.36M` terms), the **5-prime 30-bit ceiling (`15 << 21 = 31_457_280`)**, L2/L3 cache ceilings, and GPU VRAM limits—aligning `chunk_len = inner.min_size() - s + 1` with **0% wasted transform padding**.

#### B.2 Architecture & API Integration in `Product`

##### 1. Internal Plan Representation (Zero Public API Breakage)
Replace `plan: Option<Plan>` in `Product<'t>` (`src/convolution.rs:524-529`) with `mode: Option<ProductMode>`:
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProductMode {
    /// Single full-length NTT (existing behavior, zero overhead).
    Direct(Plan),
    /// 1D overlap-add chunked multiplication over the longer operand.
    Chunked {
        /// Inner transform plan shared across all chunks (30-bit or 60-bit).
        inner: Plan,
        /// Exact limbs per chunk of the longer operand (>= 1).
        chunk_len: usize,
        /// Maximum shorter-operand length guaranteed by both `inner` and parallel tail scratch (>= 1).
        short_cap: usize,
        /// Concurrent chunk worker groups (>= 1; always 1 in `no_std`, serial presets, or tight scratch).
        lanes: usize,
    },
}
```
- **Zero breaking changes:** `Product::new`, `new_in`, `table_len`, `scratch_len`, `out_len`, `takes`, `mul`, `sqr`, `mul_files`, `sqr_files` keep their exact public signatures and contracts (including `Product: Copy`).
- **Exact, Symmetric `Product::takes(la, lb)` Invariant:**
  ```rust
  ProductMode::Chunked { inner, chunk_len, short_cap, lanes } => {
      if la == 0 || lb == 0 {
          return true;
      }
      let (long, short) = (la.max(lb), la.min(lb));
      long.checked_add(short - 1).is_some()
          && (lanes == 1 || short <= short_cap)
          && inner.holds(chunk_len.saturating_add(short - 1), chunk_len.min(short))
  }
  ```
  - **Key safety guarantee:** Because `lanes > 1` checks `short <= short_cap`, per-lane overlap tail buffers (sized to `short_cap` limbs) can **never** go out of bounds—even if `takes()` is reused with slightly larger `short` via smooth-number slack! Setting `short_cap = inner.min_size() - chunk_len + 1` (which equals `s` when exact-aligned!) matches smooth-number slack cleanly while strictly bounding every `tail_g` buffer.
  - **Edge cases handled seamlessly:**
    - Swapped operands `(lb, la)`: `(long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) }`.
    - Short reuse (`long <= chunk_len`): runs 1 direct chunk with zero overlap-add.
    - Empty operands (`la == 0 || lb == 0`): short-circuits identically to `Direct` (`out.fill(0); return 0`).
    - Squaring (`Product::new(n, n, &t)`): `l == s` always selects `Direct`. Calling `product.sqr(x, out, scratch)` on a `Chunked` plan where `product.takes(x.len(), x.len())` (i.e. `x.len() <= short_cap.min(chunk_len)`) executes a single direct square on `inner`.

##### 2. Buffer Layout & Rigorous `TABLE_SLOPE` / `SCRATCH_SLOPE` Guarantee
Let `spec_words(inner)` be the `u64` words required for one full residue spectrum across all primes of `inner`:
- 30-bit `Plan::Pool(sizes)`: `sizes.points().div_ceil(2)` `u64`s (each prime's `n_j` `u32`s packed contiguously).
- 60-bit `Plan::Wide(n)`: `3 * n` `u64`s.

**Exact Scratch Layout (`Product::scratch_len`):**
1. **`b_spec` (computed once, read-only across all chunks):** `spec_words(inner)` `u64`s.
2. **Per concurrent worker lane `g ∈ 0..lanes`:**
   - `work_g`: `spec_words(inner)` `u64`s (holds chunk `i`'s forward → pointwise with `b_spec` → backward residues across all primes).
   - `tail_g` (only when `lanes > 1`, for `g < lanes - 1`): `short_cap` `u64`s (holds the overlap limbs spilling past group `g`'s owned output slice).
- **Exact total scratch:**
  - Serial (`lanes == 1`): `2 * spec_words(inner)`.
  - Parallel (`lanes > 1`): `(1 + lanes) * spec_words(inner) + (lanes - 1) * short_cap`.

**Compile-Time `TABLE_SLOPE` / `SCRATCH_SLOPE` Proof (Zero Constant Regressions!):**
Define the existing compile-time budget guaranteed to `no_std` / static callers (`BigBits::NttScratch<N>`):
```rust
let direct_table_budget = (Product::TABLE_SLOPE / 2) * (len_a + len_b) + Product::TABLE_EXTRA;
let direct_scratch_budget = (Product::SCRATCH_SLOPE / 2) * (len_a + len_b) + Product::SCRATCH_EXTRA;
```
In `Product::made(len_a, len_b, tuning)`:
1. **Hard Budget Gate:** Commit `ProductMode::Chunked` **only if** `inner.table_len() <= direct_table_budget` **AND** `2 * spec_words(inner) <= direct_scratch_budget`; otherwise fall back to `ProductMode::Direct`. This directly enforces `TABLE_SLOPE` and `SCRATCH_SLOPE` for `lanes == 1` at every `(len_a, len_b)` without relying on approximate inequalities (note that `c <= l / 2` alone does NOT imply `c + s - 1 <= (l + s - 1) / 2` because `l / 2 + s - 1 > (l + s - 1) / 2` for all `s >= 2`, so explicit budget checking is essential!).
2. **Exact Parallel Lane Cap (`OPT-17`):**
   ```rust
   let num_chunks = long.div_ceil(chunk_len);
   // Every parallel group (except possibly the last) must span >= short_cap limbs
   // so its overlap tail lands strictly inside the immediately following group!
   let min_chunks_per_group = short_cap.div_ceil(chunk_len).max(1);
   let max_groups_by_span = (num_chunks / min_chunks_per_group).max(1);
   let per_extra_lane = spec_words + short_cap;
   let max_groups_by_scratch = 1 + direct_scratch_budget
       .saturating_sub(2 * spec_words)
       / per_extra_lane.max(1);
   let lanes = if reaches(floor, total_work) {
       pool_threads.min(max_groups_by_span).min(max_groups_by_scratch).max(1)
   } else {
       1
   };
   ```
   In `no_std` or `Tuning::preset(1)`, `lanes == 1` unconditionally—zero rayon calls, zero heap allocations.

##### 3. Exact Streaming Overlap-Add Algorithm (CPU Serial, CPU Parallel, GPU, & `files.rs`)
Let `(long, short)` be ordered with `l = long.len() >= s = short.len() >= 1`, `c = chunk_len`, `k = l.div_ceil(c)`, `least = l + s - 1`.

1. **Step 1 — Transform `short` Once into `b_spec`:**
   - Load `short` (zero-padded to each prime's `n_j`) and run forward NTT for every prime of `inner` into `b_spec` (parallel across primes when `lanes > 1` or `tuning.on_pool`).
2. **Step 2 — Serial Streaming Overlap-Add (`lanes == 1`, Zero Copies, Zero Pre-Zeroing of `out`):**
   - Maintain a single `pending_top: u64 = 0` holding the top carry limb from chunk `i - 1` (located at output index `i * c + s - 1`).
   - For each chunk `i = 0 .. k`:
     - `base = i * c`, `chunk = &long[base .. (base + c).min(l)]`, `ci = chunk.len() >= 1`, `mi = ci + s - 1`.
     - **Key invariant:** Since `ci >= 1`, `mi = ci + s - 1 >= s > s - 1` **always holds**—even on a 1-limb final remainder chunk!
     - For every prime of `inner`: load `chunk` → forward NTT → pointwise multiply with `b_spec` → backward NTT into `work`.
     - Stream carried CRT directly over `out[base .. base + mi]` using a specialized `AddCarry` `Sink` (parameterized by `Overlap: Flag` so `Direct`'s `Carry` sink keeps zero overhead!):
       - **Chunk `i == 0`:** Write carried limbs directly into `out[0 .. mi]`; record `pending_top = carry_out` (guaranteed `< 2^64`).
       - **Chunk `i >= 1`:**
         - For `j in 0 .. s - 1`: add existing `out[base + j]` into `Carry` together with `[lo_j, mid_j, hi_j]` and write back to `out[base + j]`.
         - At `j == s - 1`: add `pending_top` into `Carry` together with `[lo_j, mid_j, hi_j]` and write to `out[base + j]`.
         - For `j in s .. mi`: write carried limb directly (never reads `out`, so `out` needs no pre-zeroing!).
         - Update `pending_top = carry_out` (proof of no overflow past `u64`: the sum of chunk `i`'s `s` products plus the overlap limb `<= 2^64 - 1` is at most `s * (2^64 - 1)^2 + (2^64 - 1) < (s + 1) * 2^128`, whose top carry after `mi` limbs is strictly `< 2^64`).
   - After final chunk `k - 1`, `top = pending_top`! Handle `out[least..]` identically to `Direct` (if `out.len() > least`, write `top` to `out[least]`, zero-fill `out[least + 1..]`, return `0`; else return `top`).
3. **Step 3 — Multi-Core Chunk-Group Parallelism (`lanes > 1`, `OPT-17`):**
   - Compute the **actual call's** active lane count from the call's `l` and `s` (crucial when a `Chunked` plan is reused for shorter operands via `takes()`!):
     ```rust
     let min_chunks_per_group = s.div_ceil(c).max(1);
     let call_lanes = lanes.min(k / min_chunks_per_group).max(1);
     ```
     If `call_lanes == 1`, run Step 2 directly (zero parallel setup or tail buffers).
   - Otherwise partition chunks `0 .. k` into `call_lanes` contiguous groups `g = 0 .. call_lanes` with ranges `[c0_g .. c1_g)` where every group `g < call_lanes - 1` spans at least `min_chunks_per_group` chunks (`(c1_g - c0_g) * c >= s`, and `s <= short_cap` is guaranteed by `takes()`).
   - Split `&mut out[..least]` into **strictly disjoint** owned slices:
     - For `g < call_lanes - 1`: `out_g = &mut out[c0_g * c .. c1_g * c]` (length `(c1_g - c0_g) * c >= s`).
     - For `g == call_lanes - 1`: `out_g = &mut out[c0_g * c .. least]`.
   - Execute all `call_lanes` groups in parallel via recursive `join` (each group running serial, L2-resident chunk NTTs with `on_pool = false`!):
     - Every chunk strictly before a group's final chunk writes entirely within `out_g`.
     - Group `g`'s final chunk (`g < call_lanes - 1`) starts at `base = (c1_g - 1) * c` with `ci == c` (`c1_g < k`), so its first `c` limbs land cleanly in `out_g[out_g.len() - c..]` and its remaining `s - 1` overlap limbs plus `pending_top` (**exactly `s <= short_cap` limbs**) land in its private `tail_g[0..s]` buffer—never aliasing any other group's slice!
     - Group `call_lanes - 1` writes all the way to `least` and produces the final `top` limb directly.
   - After `join`, run one linear serial stitch loop over `g = 0 .. call_lanes - 1`: add `tail_g[0..s]` into `&mut out[c1_g * c .. least]` propagating any carry into `top` (`O(call_lanes * s)` additions — microseconds!).
4. **Step 4 — GPU `ProductMode::Chunked`:**
   - Upload `short` once and compute `b_spec` on VRAM once (30-bit or 60-bit).
   - Stream chunks `i = 0 .. k`: upload `chunk_i` → forward → pointwise with `b_spec` → backward → carrying CRT → download `mi` carried limbs + 2-limb workgroup tails → stitch into host `out` using the exact same `pending_top` overlap-add!
   - **Device scratch compatibility (`src/gpu.rs:2998`):** For 60-bit `inner` of `n_inner` points, serial `ProductMode::Chunked` already reserves `2 * (3 * n_inner) = 6 * n_inner >= 4 * n_inner = 3 * n_inner + y` host scratch words (strictly satisfying `src/gpu.rs:2998`'s out-of-core fallback assertion if a chunk ever drops from `Mode64::Kept` to `Mode64::Out`). And keeping each chunk within `Mode64::Kept` avoids dropping unbalanced GPU products to `Mode64::Rows`/`Out` in the first place.
5. **Step 5 — `files::mul_files`:**
   - Automatically inherits `ProductMode::Chunked` through `Product::new` with **zero changes** to `src/files.rs` (dramatically shrinking the temporary `scratch` file size and speeding up unbalanced disk-backed multiplies!).

#### B.3 Optimal Chunk Sizing Model
Given `(l, s)` with `l >= s >= 1`:
1. **Tier Selection for `inner`:**
   - **30-bit 5-prime reach:** Holds `s <= ~2_359_296` limbs (`terms`) and transform size up to **`MAX_LEN32_FIVE = 15 << 21 = 31_457_280`**!
   - **30-bit 6-prime reach:** Holds `s <= 9 << 20` limbs and transform size up to **`MAX_LEN32_SIX = 9 << 21 = 18_874_368`**.
   - Prefer 30-bit `inner` whenever `ntt_sizes32(2 * s, s).is_ok()` AND the chosen chunk size stays below `tuning.wide` (if set) and below the applicable 30-bit ceiling (`15 << 21` for 5 primes, `9 << 21` for 6 primes). This keeps unbalanced products with `l > 31.4M` and `s <= 2.35M` entirely inside the 2–3× faster 30-bit tier!
   - Select 60-bit `inner` (`ntt_size64`) when `s` exceeds 30-bit capacity or `tuning.wide` forces 60-bit, capping chunk size to L3/VRAM (`chunk_max64`).
2. **Analytical Optimal Chunk Length `c*` (Accounting for Discrete `ceil(l / c)` Last-Chunk Padding):**
   - Normalized work per point: 1 forward ≈ `1.0`, 1 backward + load + pointwise + carried CRT ≈ `1.45`.
   - Direct cost ≈ `3.45 * (l + s)` work units (2 forwards + 1 backward + load/pw/crt).
   - Because every chunk—including the final partial chunk of `l % c` limbs—pays the full inner transform size `N = c + s`, actual chunked work is discrete in `k = ceil(l / c)`:
     ```text
     W_chunked(c) ≈ (1.0 + 2.45 * ceil(l / c)) * N_inner(c + s - 1)
     ```
     Its continuous relaxation (`k ≈ l / c`) minimizes at `c* = sqrt(2.45 * l * s) ≈ 1.565 * sqrt(l * s)`, **but** discrete `ceil(l / c)` padding can waste up to one almost-empty chunk whenever `l` slightly exceeds a multiple of `c` (e.g., `k = 3` vs `k = 4` with a 1-limb tail).
   - Clamp `N_target = (c* + s - 1)` to `[2 * s, tier_max.min(chunk_max)]`, where `chunk_max` caps the working set to L2/L3 cache (e.g., `chunk_max = 1 << 19` points on 30-bit: 5 primes × 2 buffers × 4 bytes ≈ 20 MB; `chunk_max64 = 1 << 18` points on 60-bit: 3 primes × 2 buffers × 8 bytes ≈ 12 MB).
3. **Zero-Waste Smooth-Size & Discrete-Chunk Alignment:**
   - Rather than blindly taking `ceil(l / c*)`, evaluate candidate chunk counts `k ∈ {floor(l / c*).max(2), ceil(l / c*).max(2)}` (plus `k = ceil(l / (chunk_max - s + 1))` when cache-capped): for each `k`, compute balanced chunk length `c_k = l.div_ceil(k)`, plan `inner_k` at `c_k + s - 1`, and score `(1.0 + 2.45 * k as f64) * inner_k.cost()`—selecting the `(k, inner)` with minimum discrete cost (eliminating last-chunk padding waste!), then expanding `chunk_len = (inner.min_size() - s + 1).min(l.div_ceil(2)).max(1)` so all smooth-number slack goes into chunk capacity with zero wasted transform padding.
   - *(Note: all cited speedup factors in `OPT-01` and the worked examples below are analytical model estimates pending empirical benchmarking via `examples/tune.rs`.)*
   - **Worked examples:**
     - `s = 4_096, l = 65_536` (`l/s = 16`): `c* ≈ 25_644` → `N_target ≈ 29_739` → cheap smooth size `N = 32_768` (`1 << 15`) → **`chunk_len = 28_673`**, `k = 3` chunks, **0% wasted padding**, entire working set (~1.3 MB) fits in L2 cache!
     - `s = 16_384, l = 1_048_576` (`l/s = 64`): `c* ≈ 205_155` → `N_target ≈ 221_538` → cheap smooth size `N = 245_760` (`15 << 14`) → **`chunk_len = 229_377`**, `k = 5` chunks, fits in L3/SLC!
     - `s = 65_536, l = 40_000_000` (`l/s ≈ 610`, exceeds 30-bit ceiling `31.4M`): Direct would drop to 60-bit (`45 << 20 = 47.2M`); Chunked stays on **30-bit 5-prime** at `chunk_max = 1 << 19` (`524_288`) → `chunk_len = 458_753`, `k = 88` L3-resident chunks (~2× faster, ~16× less scratch)!

#### B.4 Optimal Chunking Dispatch ("When to Chunk")
`Product::made(len_a, len_b, tuning)` selects `ProductMode::Chunked` if and only if **all Hard Exclusions pass** AND **at least one Trigger fires**:

1. **Hard Exclusions (Always `Direct`):**
   - `len_a == 0 || len_b == 0`
   - `tuning.chunk_from.is_none()` (clean opt-out for A/B benchmarking)
   - `l < 2 * s` (near-balanced; `k >= 2` forces `c <= l / 2 < s`, >50% overlap overhead)
   - `inner.table_len() > direct_table_budget || 2 * spec_words(inner) > direct_scratch_budget` (compile-time `SLOPE` protection)
2. **Mandatory Boundary Triggers (Chunk at any `l >= 2 * s`):**
   - **30-bit Tier Preservation:** Direct `l + s - 1` would spill to 60-bit (past 30-bit reach or `tuning.wide`), while `2 * s` fits inside the 30-bit tier.
   - **GPU VRAM Preservation:** Under `device_from`, direct `l + s - 1` would drop 60-bit GPU from `Mode64::Kept` to `Mode64::Rows`/`Out` (or exceed `max_buffer_size`), while `chunk + s - 1` fits in `Kept`.
3. **Same-Tier Performance Crossover:**
   - Before log and cache bonuses, `W_chunked(c*) < 3.45(l + s)` solves to `l / s >= 4.9`; factoring in `log(l+s)/log(c+s)` (`1.08–1.20×`) and L2/L3 cache locality (`1.15–1.50×`), break-even lands at **`l / s ≈ 4..6`** for `l + s - 1 >= chunk_from` (matching `BigBits`'s empirical `4s..8s` FFT crossover).
   - Condition: `l + s - 1 >= chunk_from && s >= chunk_min_short && l >= chunk_ratio * s` (or `l + s - 1 > chunk_max && l >= 2 * s`).
4. **`Tuning` Parameterization (Aligned with `CLAUDE.md:273-277` & `BigBits` `test_ntt_knobs_cover_the_crates_fields`):**
   - **`pub` group (caller switch):** `chunk_from: Option<usize>` (default `Some(1 << 14)` = 16,384 coefficients; `None` disables chunking). Because `BigBits`'s `test_ntt_knobs_cover_the_crates_fields` (`../BigBits/src/tests/test_tuning.rs:188-209`) asserts every public `Tuning` name is listed in `NTT_SET` or `NTT_LEFT`, exposing only `chunk_from` publicly keeps `BigBits`'s contract minimal and clean.
   - **`crate` group (internal until M1 vs i7 sweeps prove machine divergence):** `chunk_ratio: usize` (default `5`, clamped `2..=64`), `chunk_max: usize` (default `1 << 19`), `chunk_max64: usize` (default `1 << 18`), `chunk_min_short: usize` (default `256`).
5. **Empirical Calibration Plan (`examples/tune.rs`):**
   - Add `Work::UnbalancedProduct { l, s }` sweeping `s ∈ {256, 1K, 4K, 16K, 64K, 256K}` × `l/s ∈ {3, 4, 5, 6, 8, 12, 16, 32, 64}` on 1t, 4t, 8t, 12t (awake and `--pause 200us`) using interleaved pair-median sweeps (2% tie band) on both Apple M1 and Intel i7-8750H to lock final preset values.

#### B.5 `BigBits` Migration & Verification Plan
- **What Simplifies / Changes in `BigBits`:**
  1. `ntt_entry_dyn` and `ntt_entry_static` inherit chunking automatically with **zero glue code**.
  2. Re-tune `dyn_large_priced` (`../BigBits/src/utils/mul.rs:3587-3597`) so large unbalanced shapes route to chunked NTT instead of falling back to Karatsuba.
  3. Add `"chunk_from"` to `NTT_LEFT` (or `NTT_SET` if tuned) in `../BigBits/src/tests/test_tuning.rs:163-181` so `test_ntt_knobs_cover_the_crates_fields` stays green.
  4. Delete the 6 workaround blocks identified in Part A (`INT-01`, `INT-02`, `INT-03`, `INT-05`, `INT-07`, `INT-08`) and switch `ntt_batch_output` to `mul_add_terms` (`INT-04`).
- **Exhaustive Chunking Verification Matrix:**
  - **Bit-exactness vs `Direct` (`chunk_from = None`) & schoolbook:** all-`u64::MAX` (`ones_product`, maximizing carry chains across every chunk boundary!), alternating `0`/`u64::MAX`, single-limb spikes at `i*c - 1`, `i*c`, `i*c + s - 1`, `i*c + s`, random operands.
  - **Geometry & edge cases:** both `(la >> lb)` and `(lb >> la)`; remainder `l % c ∈ {0, 1, c - 1}`; chunk counts `k ∈ {2, 3, 7, 17}`; worker lanes `lanes ∈ {1, 2, 4, 8}`.
  - **Output & dirty-buffer contracts:** `out.len() == la + lb - 1` (verifying returned `top`), `out.len() == la + lb` (verifying `out[least] == top` and return `0`), `out.len() == la + lb + 5` (verifying trailing zeros), pre-poisoned `out` & `scratch`.
  - **`takes()` reuse:** shorter inputs (`long <= chunk_len` → 1 chunk), swapped inputs, `long > long_max` with `short <= short_cap`, empty `(0, s)`, and `#[should_panic]` when `short > short_cap` with `lanes > 1`.
  - **All tiers & modes:** 30-bit serial/pooled, 60-bit (`wide = Some(0)`), 30-bit tier preservation (`l = 35_000_000, s = 1_000` in `--release`), GPU 30-bit & 60-bit, `files::mul_files`, `tests/no_heap.rs`, `tests/no_std.rs`, and `test_plans_are_within_their_linear_bounds` (proving `TABLE_SLOPE`/`SCRATCH_SLOPE` compliance).

---

## 7. Overseer Review

### Cross-Axis Conflict Resolutions

1. **`ProductMode::Chunked` (`OPT-01`/`OPT-17`) vs Compile-Time `TABLE_SLOPE`/`SCRATCH_SLOPE` & `takes()`:**
   - *Conflict:* Parallel chunk lanes (`(1 + lanes) * spec_words + (lanes - 1) * short_cap`) could exceed `Product::SCRATCH_SLOPE`, and smooth-number slack in `takes()` could allow `short > short_max`, overflowing parallel tail buffers.
   - *Resolution:* Enforce `inner.table_len() <= direct_table_budget` and `2 * spec_words(inner) <= direct_scratch_budget` directly in `Product::made`, cap `lanes` by `max_groups_by_scratch.min(max_groups_by_span)`, and set `short_cap = inner.min_size() - chunk_len + 1` checked in `takes()` whenever `lanes > 1`. Zero compile-time slope regressions and zero OOB risk.
2. **Chunking Knobs vs `CLAUDE.md:273-277` & `BigBits`'s `test_ntt_knobs_cover_the_crates_fields`:**
   - *Conflict:* Exposing 4 new public `Tuning` fields (`chunk_from`, `chunk_ratio`, `chunk_target`, `chunk_max`) violates `CLAUDE.md:273-277` (only machine-varying parameters or explicit caller switches are public) and breaks `BigBits`'s field-coverage test.
   - *Resolution:* Expose only `chunk_from: Option<usize>` publicly (the caller on/off switch), keep `chunk_ratio`/`chunk_max`/`chunk_max64`/`chunk_min_short` in `tuning!`'s `crate` group until cross-machine sweeps prove they vary across CPUs, and list `"chunk_from"` in `BigBits`'s `NTT_LEFT`.
3. **`INT-04` (`mul_add_terms` adoption in `BigBits`) vs `API-08` (74–148 KiB Stack Spike):**
   - *Conflict:* Migrating `BigBits`'s `ntt_batch_output` to `mul_add_terms` gives +21–32% throughput, but `AddTerms32::on` unconditionally allocates `[MaybeUninit<Twist32>; 8]` (~74 KiB) on the stack—threatening `ntt_batch_static<8192, 2, 3>` (`~1.84 MiB` stack) on 1–2 MiB stacks.
   - *Resolution:* Sequence `API-08`'s plain-batch fast path & `TWISTS_BATCH` cap in Phase 2 **before** `BigBits` switches `ntt_batch_static` to `mul_add_terms`.
4. **`OPT-03` Static Memory Shrink vs Multi-Core Throughput:**
   - *Conflict:* Prime-sequential table/scratch sharing shrinks `no_std` stack dramatically but would serialize multi-core pooled products if applied unconditionally.
   - *Resolution:* Split into **Part 1** (serial 30-bit shared second-buffer gated on `!reaches(floor, work)` — ~40% less scratch on `no_std`/`preset(1)`, zero impact on multi-core!) and **Part 2** (deferred opt-in `mul_low_mem` only if needed after Part 1 + `OPT-02`).
5. **GPU Optimizations (`OPT-10`, `OPT-11`) vs Planned CubeCL Backend (`docs/plans/cubecl.md`):**
   - *Conflict:* Rewriting all 60-bit WGSL shaders for 1-word Montgomery twiddles (`OPT-10`) right before a planned CubeCL rewrite duplicates effort.
   - *Resolution:* Land all GPU correctness fixes (`COR-01`, `COR-05`, `COR-08`, `COR-12`, `COR-13`, `COR-14`) and small-diff wins (`OPT-04`, `OPT-05`, `OPT-09`) in Phases 1 & 4; align `OPT-10` and `OPT-11` with Phase 5's CubeCL/CUDA work.

### Rejected or Substantially Modified Proposals (with Rationale)

| ID / Topic | Disposition | Concrete Code / Mathematical Rationale |
|---|---|---|
| `COR-01` | **Modified** | Initial hypothesis assumed `Q3 ≈ 2^60` so `19 * Q3 > 2^64`. Direct verification of `src/field.rs:1659` shows `Q3 = 924_744_254_541_004_801` (`19 * Q3 < 2^64`). Real bug is even broader: `settle64`/`term_kernel64` leave residues up to `15p` while clearing `self.wide = false` (causing `u64` underflow/overflow in backward NTT on **all** backends and `Q1..Q3`), plus sign-bit mis-reduction in `Avx2x64::under` & `Wasm64::under` at `>= 13.974 * Q3`. |
| `COR-03` | **Modified (Expanded)** | Live `wasm32-wasip1` test run reproduced the crash in `test_plans_are_within_their_linear_bounds`. Expanded fix to cap at `isize::MAX / 48` (`44_739_242`, Rust's slice byte cap) rather than `usize::MAX / 6`, AND enforce the cap in **both** `least_size64` and `cyclic64` (`src/size.rs:629`). |
| `COR-04` | **Modified** | Changing `deg` overflow from wrap to `checked_add` panic would still crash valid 33× `s.square()` calls on `[1]`. Modified to renormalize `self` by `R^(self.deg)` in-place when `deg` approaches overflow, keeping repeated squaring exact forever. |
| `COR-09` | **Modified** | Dropped false claim that `files.rs` lacks `words.checked_mul(8)` (`src/files.rs:70` already checks it); kept verified hard-link aliasing UB in `apart()` and unchecked `bytes as libc::off_t` in `reserve()`. |
| `OPT-03` | **Modified (Split)** | Split into zero-overhead Part 1 (serial 30-bit shared second buffer) in Phase 4 and optional opt-in Part 2 (`mul_low_mem`) in Phase 5. |
| `OPT-07`, `OPT-08`, `OPT-14` | **Modified** | Downgraded `OPT-07` cached impact to Low (`load64` is 2.2% of `wide_carried` 1t); corrected `OPT-08` target scope to `aarch64` only (`AVX-512` and `WASM` use `Lazy`, `src/field.rs:1269`); corrected `OPT-14` diagnosis (`AddTerms64` already dispatches per 256–512 block—real win is register-accumulating fused loops with operand deduplication). |
| `OPT-12` | **Rejected** | `src/preset.rs:136-143` already has a measured `x86_64` cost table, 30-bit has no radix-7, and `examples/pool_search.rs` already proved radix-27 pool re-search gains only **0.04%**. |
| `OPT-13` | **Rejected** | Already implemented: `TripFwd`/`TileFwd` (`load = true, pair = true`) and `TileMul`/`TileSqr` (`src/gpu.rs:181-224, 2568-2613`) already fuse both boundaries. |
| `OPT-18` | **Rejected** | False premise: `gpu::product` already uploads once and submits all primes + CRT in one `wgpu` command buffer with zero per-prime host sync. |
| `API-02`, `API-03`, `API-08` | **Modified** | Removed crate-private `leaf_log`/`crt_block` from `API-02`; distinguished `MAX_LEN32_FIVE = 15 << 21` from `MAX_LEN32_SIX = 9 << 21` in `API-03`; removed redundant `#[non_exhaustive]` claim (`NttError` already has it at `src/size.rs:288`) and added the verified 74–148 KiB `AddTerms32/64` stack-spike fix in `API-08`. |
| `API-09`, `API-10` | **Rejected** | `API-09` (halving `*_SLOPE`) is a silent breaking change; `API-10` (`Twidles` aliases) contradicts `CLAUDE.md:168`. |
| `INT-07` | **Modified** | Corrected misreading of `BigBits/src/tuning/tuner/sections/ntt.rs:87-95` (`3 * Product::table_len` computes pool work, not scratch); pinned actual scratch over-allocation to `BigBits/src/utils/mul.rs:3340-3345` (`ntt_static`) and flagged `Load::work`'s 60-bit/chunking fragility. |
| 2D Balanced Chunking & Schoolbook/Karatsuba in `bigbits-ntt` | **Rejected** | 2D balanced chunking is `O(k^2)` (strictly worse than single NTT / `files.rs` / `Mode64::Out`); schoolbook/Karatsuba belongs in `BigBits`, not in an NTT crate. |

### Dependency-Ordered Implementation Roadmap & Verification Strategy

| Phase | Scope & Parallelizable PRs | Breaking Changes | Dependencies | Exit Gate / Verification |
|---|---|---|---|---|
| **Phase 1: Correctness & Soundness** | **PR 1A (Spectrum):** `COR-01`, `COR-04`, `COR-06`, `COR-07`, `COR-17`<br>**PR 1B (Planning/32-bit/Pool/Portability):** `COR-02`, `COR-03`, `COR-10`, `COR-11`, `COR-14` (NEON/cyclic), `COR-15`, `COR-16`<br>**PR 1C (GPU & Files):** `COR-05`+`OPT-06`, `COR-08`, `COR-09`, `COR-12`, `COR-13`, `COR-14` (`Gpu::scoped`/`pipeline`)<br>*(PRs 1A, 1B, 1C can execute in parallel)* | **None** | None | All native (`aarch64` + `x86_64` scalar/AVX2), **`wasm32-wasip1` debug AND `--release`**, `no_heap`, `no_std`, `files`, live hardware `wgpu`, and `clippy --all-targets --all-features -- -D warnings` pass; dedicated regression tests for `COR-01..17`. |
| **Phase 2: Additive API Ergonomics & `BigBits` Pin Bump** | **PR 2A (`bigbits-ntt`):** `API-01`..`API-08`, `INT-09`<br>**PR 2B (`BigBits`):** Bump pin past Phase 1+2A, adopt `mul_add_terms` (`INT-04`), delete workarounds (`INT-01..03`, `INT-05`, `INT-07`, `INT-08`) | **None** | Phase 1 | `bigbits-ntt` full suite + `cargo test --doc`; `BigBits` full suite (`std` + `no_std` + `test_tuning` + `test_batch` + `static_no_pool`) + batch benchmark confirming +21–32% speedup and safe stack depth. |
| **Phase 3: `Product` API 1D Overlap-Add Chunking** | **PR 3A (`bigbits-ntt`):** `ProductMode::Chunked` (`OPT-01`), parallel group lanes (`OPT-17`), GPU chunking, `files::mul_files` coverage, `examples/tune.rs` `UnbalancedProduct` sweeps on M1 & i7-8750H<br>**PR 3B (`BigBits`):** Add `"chunk_from"` to `NTT_LEFT`; retune `dyn_large_priced` unbalanced dispatch | **None** (`BigBits` updates `NTT_LEFT` for new `chunk_from` knob) | Phase 1 & 2 | Complete Section 6 Part B.5 verification matrix (`ones_product`, dirty buffers, `lanes = 1..8`, 30-bit tier preservation at `l = 35M`, `no_heap`, `no_std`, `test_plans_are_within_their_linear_bounds`) + M1/i7 speedups verified. |
| **Phase 4: High-Confidence CPU & GPU Optimizations** | *(Can run in parallel with Phase 3; gate each item via `prof-opt`)*<br>1. **`OPT-19`** (CPU 60-bit `mul_lo_p`/`mul_hi_p` — top single-kernel ROI)<br>2. `OPT-02` (`sqr` scratch halving)<br>3. `OPT-03` Part 1 (serial 30-bit shared second buffer + `INT-06` in `BigBits`)<br>4. `OPT-04` (GPU 60-bit carrying CRT in `Rows`/`Out`)<br>5. `OPT-05` & `OPT-20` (drop redundant `fold`)<br>6. `OPT-07`, `OPT-08`, `OPT-09`, `OPT-14` | **None** | Phase 1 (and `API-06` for `OPT-02`) | Before/after `prof-opt` benchmark reports on M1, i7-8750H, and `wasm32`; bit-exact lane parity (`test_vector_lanes_agree_with_one`); `BigBits` static stack probe confirming `NttScratch<N>` drops to `~13.5N`. |
| **Phase 5: Hardware-Gated & CubeCL-Aligned Optimizations** | `OPT-10` (GPU 1-word Montgomery twiddles), `OPT-11` (`NTT_COSTS_GPU`), `OPT-15` (AVX-512 IFMA on real silicon & NEON `u64x2`), `OPT-16` (`narrow_tw` ASM check), optional `OPT-03` Part 2 (`mul_low_mem`) | **None** | Phase 4 + real AVX-512/GPU hardware | Hardware validation on AVX-512F+DQ+IFMA silicon and Metal/Vulkan/CUDA GPUs; keep only benchmark-verified wins. |

### Remaining Verification Gaps (Outside Local Audit Environment)
1. **Live Hardware GPU Execution (`wgpu`):** No GPU adapter was exposed inside the sandbox, so `tests::device::*` only ran `NO_DEVICE`/mock paths. **First action outside sandbox:** Run `cargo test --features wgpu -- --nocapture` on Apple M1 Metal (32 KiB workgroup storage limit) and a 16 KiB Vulkan/DX12 GPU to observe `COR-12` (`tile` + `tile2` = `33,792 > 32,768` under `tests::device::DEVICE`), `COR-01` (GPU), `COR-05`, and `COR-13` live.
2. **Real AVX-512 Silicon & Bare-Metal `no_std` Toolchains:** `Avx512` and `Avx512x64` have never executed on AVX-512 silicon (`CLAUDE.md:69`); verify both existing kernels and `OPT-19`/`OPT-15` on real AVX-512 hardware, and CI-check `aarch64-unknown-none-softfloat` / `x86_64-unknown-none` after `COR-14`.
3. **Full `wasm32-wasip1` Suite & Slow `#[ignore]` Release Tests:** After fixing `COR-03`, run the entire 54-test `wasm32-wasip1` suite in **debug** (not just `--release`) plus the 3 slow `#[ignore]` release tests (`test_all_ones_products_at_the_six_prime_switch`, `test_six_prime_convolutions_match_the_60_bit_tier`, `test_spectra_split_across_the_pool`).
4. **Empirical Chunking Threshold Calibration:** Sweep `ProductMode::Chunked` in `examples/tune.rs` on both M1 (asymmetric 4P+4E, large SLC) and i7-8750H (symmetric 6C/12T) before freezing `chunk_from`, `chunk_ratio`, and `chunk_max`.
5. **`BigBits` `div_dyn` / `div_rem_dyn` 1.06–1.15× Regression (`../BigBits/docs/ntt_integration.md:127-129`):** Out of scope for `bigbits-ntt` (no division code resides here); profile separately in `BigBits` after Phase 2.
