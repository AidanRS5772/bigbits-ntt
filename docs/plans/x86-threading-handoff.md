# x86-64 Threading Validation & Preset Handoff (`bigbits-ntt`)

> **Target commit:** `71b6337` (baseline prior to threading changes: `9226316`)
> **Target machine:** x86-64 Linux (Intel Core i7-8750H AVX2 6c/12t + UHD 630 Vulkan, or any x86-64 / hybrid Intel/AMD Linux box)
> **Scope:** Validate the graduated `pool_budget`, runtime heterogeneous-topology detection, 30-bit CRT work accounting, and `x86_64::PRESETS` implemented in `71b6337`. **Per `CLAUDE.md`, delete this file and remove its entry from `docs/README.md` once complete.**

---

## 1. Context & Non-Negotiable Constraints

Commit `71b6337` landed the following changes (already verified on Apple M1, Rosetta x86-64 scalar/`+avx2`, and WASI `+simd128`):

1. **Graduated `pool_budget` (`src/lib.rs`, `src/transform.rs`, `src/convolution.rs`, `src/spectrum.rs`, `src/twiddles.rs`):**
   - Replaced binary `Tuning::on_pool: bool` with crate-private `pool_budget: usize` (`1` = serial, `2..` = graduated task cap, `usize::MAX` = full-pool work-stealing).
   - `pool_budget_for_topology(floor, work, pool_max, fast_cores)` scales logical workers as `(work * 4) / floor` (clamped `[2, pool_max]`, promoting to `usize::MAX` once `w >= pool_max`).
   - On homogeneous x86-64 pools (`fast_cores() == usize::MAX`), `6t` opens at `4` workers at `1× floor` and saturates at `1.5× floor`; `12t` opens at `4` workers at `1× floor`, graduates through `6..11`, and saturates at `3× floor` (avoiding 12–64-thread wakeup storms on medium calls).
   - On hybrid x86-64 CPUs (`CPUID.(EAX=7, ECX=0):EDX[15]`, reading P-core threads from `/sys/devices/cpu_core/cpus` on Linux or defaulting to `4`), pools wider than `fast_cores()` multiply the task budget by `STEAL_OVER = 4` (promoting to `usize::MAX` at `tasks >= 2 * pool_max`) so slow E-cores never stall fast cores.
   - `pool_budget` partitions proportionally across prime fan-out (`primes32`, `primes32_sqr`, `join3`), transform splits (`each_block`, `core_halves`, `ntt_outer`, `blocks64`), linear stretches (`halves`, `each_stretch`, `each_facing`, `carry_stretches`), chunked products (`run_chunk_groups`), and lent table builds.
2. **30-bit CRT work accounting (`src/convolution.rs`):**
   - `Plan::work` for `Plan::Pool` now adds `sizes.points() * 3 / 8` (measured ~3/8 of a forward transform for the 5–6 prime CRT + carry pass). `Plan::scratch_len` reads the same `Plan::work`, keeping scratch sizing and pool placement in sync.
3. **Presets (`src/preset.rs`):**
   - Updated M1 rows (`2t: 36864/19200`, `4t: 49152/27648`, `8t: 96000/64512`), scoped `m1` (`line = 128`) to `aarch64-apple-darwin`, and added `aarch64_generic` (`line = 64`).
   - **`x86_64::PRESETS` (`src/preset.rs:135-141`) was intentionally left at its pre-graduation i7-8750H values** (`2t: 110592/32256`, `4t: 82944/30720`, `6t: 82944/32256`, `12t: 98304/46080`) pending native x86-64 measurement.

**Hard invariants (do NOT break — see `CLAUDE.md` and `docs/guides/tuning.md`):**
- **Zero public API or public `Tuning` field changes** (12 public types, 15 public `Tuning` fields).
- **Do NOT change `POINTS32` / `TURN_POINTS32` / `*_SLOPE` / `*_EXTRA`** without explicit user approval.
- **Keep `device_from: None`** in every preset row.
- **Do NOT run `cargo fmt`** over the crate (`CLAUDE.md` forbids unrelated reformatting).
- **Zero regressions > 2% vs. `1t`** on any work kind across all four calling modes (outside/inside pool × back-to-back/`--pause 200`).

---

## 2. Pre-Flight Check

Run from the `bigbits-ntt` repository root and confirm the machine is idle and plugged in:

```bash
git status
git log -n 2 --oneline
lscpu | head -n 25
ps -Ao pcpu,comm --sort=-pcpu | head -n 10
```

Confirm `HEAD` includes `71b6337` and no other heavy CPU process is running.

---

## 3. Step 1 — Native x86-64 Correctness, GPU & Fuzz Gate

```bash
# Debug (checks all debug_assert! value bounds & preconditions), release, no_heap, no_std, files, doctests
cargo test
cargo test --release
cargo test --test no_heap
cargo test --no-default-features --test no_std
cargo test --features files
cargo test --doc
cargo run --example api_tour

# Live Vulkan GPU device tests (both 30-bit and 60-bit tiers)
cargo test --release --features wgpu device -- --nocapture

# Random-tuning fuzz (3,000 random tunings including sub-pool budgets)
NTT_FUZZ=3000 cargo test --release test_any_tuning

# Compile-time AVX2 / native SIMD build
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test --release

# Clippy & rustdoc (-D warnings)
cargo clippy --all-targets -- -D warnings
cargo clippy --features files,wgpu --all-targets -- -D warnings
cargo clippy --no-default-features --lib --test no_std -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features files,wgpu
```

**Pass criterion:** Every command exits `0` with zero warnings and zero failures. Confirm `test_graduated_pool_budget_and_bit_identity` passes and the `wgpu` tests actually execute on the GPU (no `"NOT checked: no adapter"` lines if a GPU is present).

---

## 4. Step 2 — Check Current `x86_64::PRESETS` Under Graduated Budget + CRT Work

Because `Plan::work` now includes `3/8` CRT work on 30-bit multi-prime calls and `pool_budget_for` graduates `6t` and `12t` pools (`4 → 6 → 8 → 12`), test the shipped `x86_64::PRESETS` against serial (`1t`) across all 8 work kinds in both cold (`--pause 200`) and warm / `--inside` modes:

```bash
# A) Cold (--pause 200), from outside the pool — strictest regression check
for th in 2 4 6 12; do
  cargo run --release --example tune -- \
    --compare "pool_from=never,pool_from64=never" "" \
    --threads $th --pause 200 \
    --work conv,product,transform,back,square,order,spectrum,tables \
    --sizes 2048,262144 | tee /tmp/ntt-x86-cold-${th}t.txt
done

# Filter for any line > 2% slower than 1t:
grep -E " [0-9]+\.[0-9]+% slower" /tmp/ntt-x86-cold-*t.txt \
  | awk '{for(i=1;i<=NF;i++) if($i=="slower" && $(i-1)+0 >= 2.0) print}'

# B) Warm (back-to-back) and --inside --pause 200 on 6t and 12t
for th in 6 12; do
  cargo run --release --example tune -- \
    --compare "pool_from=never,pool_from64=never" "" \
    --threads $th \
    --work conv,product,transform,back,square,order,spectrum,tables \
    --sizes 2048,262144
  cargo run --release --example tune -- \
    --compare "pool_from=never,pool_from64=never" "" \
    --threads $th --inside --pause 200 \
    --work conv,product,transform,back,square,order,spectrum,tables \
    --sizes 2048,262144
done
```

---

## 5. Step 3 — Re-Tune `x86_64` Pool Floors & Cuts (Check Whether Rows Improve)

Run the pool tuner across `2, 4, 6, 12` threads (twice per `docs/guides/tuning.md` if any floor moves by 1–2 ladder steps):

```bash
cargo run --release --example tune -- --only pool --threads 2,4,6,12
```

*Note on interpreting `tune --only pool` on homogeneous `6t`/`12t`:* at each candidate ladder step `S`, `tune` sets `pool_from = Some(S)`, so `work == floor == S` runs with graduated `budget = 4` (on homogeneous CPUs where `fast_cores() == usize::MAX`). Unlike Apple M1's heterogeneous E-cores, 4 homogeneous cores should scale cleanly (~3.0–3.5×) and keep `pool_from` steady or lower on `6t`/`12t`.

Also check whether `12t`'s graduated budget (`4..12`) hurts any medium call (`work` in `[1× floor, 3× floor)`) compared to unbounded full-pool (`pool_from=0`, `budget = usize::MAX`):

```bash
cargo run --release --example tune -- \
  --compare "pool_from=0,pool_from64=0" "" \
  --threads 12 --pause 200 \
  --work conv,product,square,spectrum \
  --sizes 2048,262144
```

---

## 6. Decision Rules

1. **If Step 2 has zero lines `> 2%` slower than `1t` AND Step 3 floors are within 1 ladder step of current `x86_64::PRESETS`:**
   - Keep `x86_64::PRESETS` as-is (no churn needed).
2. **If Step 2 shows any real `> 2%` cold regression on `Product` (e.g., from the new `+3/8` CRT work count) OR Step 3 shows a clear improvement on `6t`/`12t`:**
   - Update `x86_64::PRESETS` in `src/preset.rs` (`pool_from`, `pool_from64`, `split_from`) using the higher/safer value across two runs of `tune --only pool --threads 2,4,6,12`.
   - Re-verify the updated rows with Step 2 (all 4 calling modes: outside/inside × warm/`--pause 200`) AND `scripts/preset-check.sh`:
     ```bash
     scripts/snap.sh x86-grad
     scripts/preset-check.sh x86-grad 2 4 6 12
     ```
   - Re-run Step 1 (tests + clippy + rustdoc) after any code edit.
3. **If `12t` shows a consistent `> 5%` regression specifically in the `[1× floor, 3× floor)` graduated band on homogeneous SMT:**
   - Record the exact sizes and ratios before changing `pool_budget_for_topology` (`src/lib.rs`), and verify any change keeps `test_graduated_pool_budget_and_bit_identity` and M1 behavior intact.

---

## 7. Completion & Cleanup

Once Steps 1–3 pass and any `x86_64::PRESETS` updates are verified:

1. If `x86_64::PRESETS` changed, update the i7 floor numbers in `README.md` and `docs/design/cpu.md` (§5 Threads) so docs describe the code as it is, then re-run `cargo test --doc`.
2. If `bigbits-fft` is also checked out alongside `bigbits-ntt`, tick the `bigbits-ntt` x86-64 checkboxes in `../bigbits-fft/docs/fft-vs-ntt-threading.md` §8 and record the i7 summary in §9.
3. **Delete this file (`docs/plans/x86-threading-handoff.md`)** and remove its bullet from `docs/README.md`, then commit.
