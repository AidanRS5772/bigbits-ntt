# Testing & Benchmarking `bigbits-ntt` on a GCP AVX-512 + NVIDIA GPU VM

This guide covers spinning up a Google Cloud Compute Engine VM with both **AVX-512** (`avx512f` +
`avx512dq`) and an **NVIDIA GPU**, installing everything `bigbits-ntt` needs (`scripts/gcp-setup.sh`),
and running the combined AVX-512 + NVIDIA GPU correctness, benchmark, and GPU utilization suite
(`scripts/avx512-gpu-bench.sh`).

### What `bigbits-ntt` requires from the hardware
- **AVX-512**: **`avx512f`** for the 30-bit tier's 16-lane kernels and **`avx512f` + `avx512dq`**
  for the 60-bit tier's 8-lane kernels (`src/field.rs`, `docs/guides/testing.md`).
- **NVIDIA GPU**: The current GPU backend (`--features wgpu`, `src/gpu.rs`) runs over **Vulkan** on
  Linux and opts into `SHADER_INT64` when the Vulkan adapter advertises it.
  - Because headless Ubuntu server driver packages (`nvidia-headless-*`) omit `libnvidia-gl-*` and
    `nvidia_icd.json`, `scripts/gcp-setup.sh` installs the **full non-headless NVIDIA driver** plus
    `libvulkan1` and `vulkan-tools` so `wgpu` binds the real NVIDIA Vulkan ICD instead of falling
    back to Mesa `llvmpipe` or finding no adapter.
  - The CUDA Toolkit (`nvcc` / NVRTC / `cuobjdump`) is **not** required for the `wgpu` backend; pass
    `--with-cuda` to `scripts/gcp-setup.sh` only if you also plan to work on `docs/plans/cuda.md`.

---

## 1. GCP Prerequisites (do this first)

1. **Request GPU quota**: New/default GCP projects have **`0` GPU quota**.
   - In GCP Console → **IAM & Admin → Quotas & System Limits**, request quota `>= 1` for both
     **`GPUS_ALL_REGIONS`** and your regional GPU quota (e.g. **`NVIDIA L4 GPUs`** in `us-central1`
     or `us-east4`).
   - Free-trial-only accounts often require upgrading to a paid billing account before GPU quota is
     granted. Approval takes anywhere from a few minutes to ~24 hours.
2. **Disk & Spot pricing**: Use a **Spot VM** (`--provisioning-model=SPOT`, ~60–70% cheaper) with an
   **80–100 GB** boot disk (`pd-balanced` or `pd-ssd`) to hold drivers, Rust, and multiple isolated
   `CARGO_TARGET_DIR` builds (`generic`, `avx2`, `avx512`, `native`, `wgpu`).

---

## 2. Choosing a GCP Machine Type

| Machine series | CPU architecture | AVX-512F + DQ | GPU | Best for |
|---|---|---|---|---|
| **`g2-standard-8`** | Intel Cascade Lake (8 vCPU, 32 GB) | Yes | 1× NVIDIA L4 (24 GB) | All-in-one AVX-512 + GPU testing & `@pool` (8t) runs |
| **`g2-standard-4`** | Intel Cascade Lake (4 vCPU, 16 GB) | Yes | 1× NVIDIA L4 (24 GB) | Cheapest all-in-one L4 + AVX-512 VM |
| **`n1-standard-4` + T4** | Requires `--min-cpu-platform="Intel Skylake"` | Only on Skylake | 1× NVIDIA T4 (16 GB) | Budget GPU testing (older PCIe Gen3 / Turing) |
| **`c4d-standard-8` / `c4-standard-8`** | AMD Zen 5 / Intel Emerald Rapids | Yes (no/minimal throttling) | None | Clean AVX-512 vs AVX2 CPU timing without Cascade Lake downclocking |

> **Cascade Lake downclocking note:** `g2-standard-*` validates AVX-512F + AVX-512DQ correctness and
> runs the NVIDIA L4 GPU on one box, but Cascade Lake drops clock frequency under sustained 512-bit
> instructions. If AVX-512 looks slower than AVX2 on `g2`, re-run CPU-only timings (`--only-cpu`) on
> a `c4d-standard-8` (Zen 5) or `c4-standard-8` (Emerald Rapids) before settling presets or `NTT_COSTS`.

Example VM creation command (`Ubuntu 24.04 LTS` ships a modern Vulkan loader compatible with recent
NVIDIA drivers):

```bash
gcloud compute instances create bigbits-ntt-gpu \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=80GB \
  --boot-disk-type=pd-balanced
```

SSH in (pass `-- -A` for SSH agent forwarding if your GitHub repo is private—note `Cargo.toml` also
fetches `bigbits-ntt-old` via git for dev-dependencies):

```bash
gcloud compute ssh bigbits-ntt-gpu --zone=us-central1-a -- -A
```

---

## 3. VM Bootstrap (`scripts/gcp-setup.sh`)

Clone the repo and run the setup script on the VM:

```bash
git clone https://github.com/AidanRS5772/bigbits-ntt.git
cd bigbits-ntt
./scripts/gcp-setup.sh
```

If `gcp-setup.sh` installed the NVIDIA driver for the first time, **reboot and re-run it once** so
it verifies the live kernel module, Vulkan ICD, and `shaderInt64`:

```bash
sudo reboot
# After reconnecting via SSH:
cd bigbits-ntt
./scripts/gcp-setup.sh
source "$HOME/.cargo/env"
```

What `scripts/gcp-setup.sh` installs and checks:
- System build/measurement packages: `build-essential`, `pkg-config`, `git`, `curl`,
  `ca-certificates`, `python3`, `rsync`, `pciutils`, `util-linux`, `linux-headers-$(uname -r)`.
- Vulkan loader & diagnostics: `libvulkan1`, `vulkan-tools`.
- Full **non-headless** NVIDIA driver (`nvidia-driver-*-open` / `nvidia-driver-*` so `libnvidia-gl-*`
  and `nvidia_icd.json` are present), plus optional `--with-cuda` for CUDA Toolkit (`nvcc`, `cuobjdump`).
- Latest stable Rust toolchain via `rustup` (with `clippy` and `rustfmt`), plus `cargo fetch`.
- Live hardware verification:
  - `avx512f` and `avx512dq` in `/proc/cpuinfo`
  - `nvidia-smi` reporting the attached GPU
  - `vulkaninfo --summary` confirming `DRIVER_ID_NVIDIA_PROPRIETARY` (not `llvmpipe`) and
    `shaderInt64 = true`

Flags:
- `--driver <pkg>` — override the NVIDIA driver apt package (e.g. `--driver nvidia-driver-570-open`)
- `--with-cuda` — also install CUDA Toolkit (`nvidia-cuda-toolkit`) for `docs/plans/cuda.md`
- `--skip-driver` — skip NVIDIA driver installation (useful on CPU-only AVX-512 VMs like `c4d`)
- `--skip-apt`, `--skip-rustup`, `--no-fetch`

---

## 4. Running Correctness, Benchmarks & GPU Utilization (`scripts/avx512-gpu-bench.sh`)

```bash
# Quick end-to-end smoke check (~3-6 min): AVX-512 + GPU correctness, core CPU & GPU timings + GPU telemetry
./scripts/avx512-gpu-bench.sh --quick

# Full suite: all AVX-512 & GPU correctness checks, paired AVX2 vs AVX-512 CPU benchmarks,
# Criterion baselines, GPU vs CPU crossover timings, 100 ms nvidia-smi utilization telemetry,
# and `examples/tune --only device`
./scripts/avx512-gpu-bench.sh
```

### What it tests for correctness
1. **AVX-512 runtime detection & lanes (generic build)**:
   - `test_the_cpu_is_asked_as_std_asks` (`field::cpu` matches `std` on `avx512f` and `avx512dq`).
   - `test_vector_lanes_agree_with_one -- --nocapture` — **fails if any `"NOT checked"` line appears**.
   - Full `cargo test` (debug `debug_assert!`s + `no_heap`), `cargo test --release`,
     `--no-default-features --test no_std`, `--features files`, and `NTT_FUZZ=3000` (`500` in `--quick`).
2. **AVX-512 compile-time builds**:
   - `-C target-feature=+avx512f,+avx512dq` (debug, release, `no_std`, and `clippy --features files,wgpu -D warnings`).
   - `-C target-cpu=native` (release) and `-C target-feature=+avx2` (release).
3. **NVIDIA GPU (`--features wgpu`)**:
   - `cargo test --release --features wgpu device -- --nocapture` (plus debug build in full mode) —
     **fails if any `"NOT checked"` line appears OR if the selected adapter is not NVIDIA** (catching
     accidental `llvmpipe` software Vulkan fallbacks).

### What it benchmarks and measures
1. **AVX-512 vs AVX2 vs Scalar CPU**:
   - Paired interleaved `scripts/ab.py` (`@one`, plus `@pool` in full mode) between isolated `avx2`,
     `avx512`, and `native` unit-test binaries.
   - Structured `profile_one` matrix (`scalar` via `NTT_LANES_CAP=1`, `avx2`, `avx512`, `native`) for
     30-bit and 60-bit transforms, convolutions, products, carried products, and CRTs → `cpu-benchmarks.csv`.
   - Criterion `cargo bench --bench ntt` saved into `<out>/criterion/` with `--save-baseline avx2`,
     `avx512`, and `native`.
2. **NVIDIA GPU benchmarks & utilization telemetry**:
   - Captures static card specs (`nvidia-smi -q` including PCIe gen/width, VRAM, clocks, power limit)
     and Vulkan limits (`vulkaninfo`).
   - Runs `nvidia-smi --loop-ms=100` in the background while executing `cold_device_product`,
     `device_product`, `device_product64`, `device_carried`, `device_carried64`, `device_unbalanced`,
     and `device_spectrum_batch*` (plus `device_int64=0/1` and `device_native64=0/1` comparisons).
   - Times matching CPU 1-thread and all-thread baselines on the same VM for a direct GPU-vs-CPU
     crossover table.
   - Summarizes overall and **per-workload** GPU compute utilization (`utilization.gpu %`), memory
     controller utilization (`utilization.memory %`), peak VRAM (MiB), SM/memory clocks, power (W),
     and temperature into `summary.md`—and **fails/warns if peak GPU utilization stays at 0%**.
   - Runs `examples/tune -- --only device --threads 1,<vcpus>` in full mode (with separate telemetry
     in `gpu-utilization-tune.csv`).

Useful flags:
- `--only-correctness` — run only AVX-512 + GPU correctness tests
- `--only-cpu` — run only AVX-512 correctness & CPU benchmarks (for CPU-only VMs like `c4d-standard-8`)
- `--only-gpu` — run only GPU correctness, GPU vs CPU benchmarks, and GPU utilization telemetry
- `--no-criterion` — skip `cargo bench --bench ntt` (keep `ab.py` and `profile_one`)
- `--no-tune-device` / `--tune-device` — control `examples/tune --only device`
- `--costs` — also run `NTT_ROUNDS=30` `profile_costs` on the AVX-512 build (`logs/costs-avx512.txt`)
- `--pairs <N>` — pairs per point for `scripts/ab.py` (default `5`, or `3` in `--quick`)
- `--out <dir>` — custom output directory (default: `target/gcp-run-<YYYYMMDD-HHMMSS>`)

---

## 5. Collecting Results & Cleaning Up

All outputs land in `target/gcp-run-<timestamp>/`:
- `summary.md` — full report: hardware specs, correctness scorecard, AVX-512 vs AVX2 tables, GPU
  utilization telemetry breakdown, and GPU-vs-CPU crossover table.
- `cpu-benchmarks.csv`, `gpu-benchmarks.csv` — structured timing data for later comparisons.
- `gpu-utilization.csv`, `gpu-phases.csv` (and `gpu-utilization-tune.csv`) — raw 100 ms `nvidia-smi`
  telemetry with per-workload phase timestamps.
- `criterion/` — saved Criterion baselines (`avx2`, `avx512`, `native`).
- `env.txt`, `gpu-info.txt`, `vulkan-info.txt`, `logs/` — raw diagnostic dumps and logs.

Copy the run folder off the VM before shutting down:

```bash
gcloud compute scp --recurse \
  bigbits-ntt-gpu:~/bigbits-ntt/target/gcp-run-* \
  ./.prof-opt/ \
  --zone=us-central1-a
```

Then **stop or delete** the VM so the GPU stops billing:

```bash
gcloud compute instances delete bigbits-ntt-gpu --zone=us-central1-a
```
