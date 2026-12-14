# Documents

The root `README.md` is the calling contract. `CLAUDE.md` is the short guide to working on the
code, and points here for the detail.

**`design/`**: how the crate works, why, what it measured, and how it got here.

- `cpu.md`: a product end to end, then both CPU tiers (primes, arithmetic, networks, tables, the
  CRT, lanes), spectra and threads, with their measurements.
- `gpu.md`: the wgpu path, both tiers, its measurements, and the rules its code keeps.
- `history.md`: the decisions that shaped the crate, and everything tried and dropped, with why.

**`guides/`**: how to work on the code.

- `testing.md`: what the suite checks against, every configuration to run, and the rules that keep
  the tests seeing what they are for.
- `measuring.md`: the profiles, `profile_one`, comparing two builds, reading a loop's code, and
  this machine's habits.
- `tuning.md`: `Tuning` and its rules, the presets, how the tuner settles a field, the cost table
  and the pool.
- `gcp-avx512-gpu.md`: GCP VM setup (`scripts/gcp-setup.sh`) and combined AVX-512 + NVIDIA Vulkan
  GPU correctness, benchmark, and GPU utilization runs (`scripts/avx512-gpu-bench.sh`).

**`plans/`**: work not done.

- `open.md`: the gaps with no plan of their own.
- `bigbits.md`: moving BigBits, the crate's one user, onto this crate.
- `cubecl.md`: the GPU kernels moved to CubeCL, which would also give CUDA.
- `cuda.md`: a CUDA backend written by hand, never built; `cubecl.md` would replace it.
- `x86-threading-handoff.md`: temporary x86-64 validation and preset re-check handoff for the graduated threading pass (delete once completed).

`.prof-opt/` at the root (git-ignored, on the development machine only) holds every profiling
pass's report, raw output and patches by date.
