# Open work

The gaps with no plan of their own. The larger pieces have theirs: `bigbits.md`, `cubecl.md`
and `cuda.md`. The root README's "Not done" is the caller's short form of this list. The API and
the feature set are final for now (2026-11-30, changed by the user on 2026-12-01, 2026-12-02 and
2026-12-03),
so anything here that a caller would see waits on that.

## Targets

- **AVX-512 presets and IFMA.** AVX-512F+DQ was verified, profiled, and optimized on Cascade Lake
  Xeon (2026-12-19, `.prof-opt/2026-12-19-avx512-nvidia/final.md`), beating AVX2 by 1.19–1.23x
  across both tiers; x86-64's presets and cost table are still the i7's (AVX2), and AVX-512 IFMA
  (`+avx512ifma`) on Ice Lake / Zen 4+ has not yet been timed.
- **WebAssembly is timed only under V8 on the M1.**
- **The build without `std` has run only on targets that have it** (x86-64 Linux, and checked
  for AArch64 and wasm32): no bare-metal target is installed on either machine. Known ahead:
  NEON is taken by `target_arch = "aarch64"` alone (18 places), so
  `aarch64-unknown-none-softfloat`, which has no NEON, does not build until those ask
  `target_feature = "neon"` too; and `x86_64-unknown-none` has no SSE unless the build turns it
  on, where the wrappers' `#[target_feature]` and what the CPU is asked (`field::cpu`) want a
  look on the first such build.

## The CPU tiers

- **A twisted radix-7 stage**, which odd parts 35 and 105 would need.
- **More trips**: a radix-5 stage and its thirds (45, 135), or a radix-7 stage and a top pass.
- **A short form of the 60-bit tier's lent tables**, as `leaf_roots64` is to the cached ones: a
  lent plan's tables are whole (48 bytes a point, against the 30-bit tier's 8 a point a prime),
  and a caller short of memory has only the cached short ones. It would need the leaves' roots
  made in memory the caller lends too, where today they are in a thread's buffer.
- **The lent tables' counts on the M1.** What a root of a plan's lent tables counts for against
  the pool's floor (`TABLES32`, `TABLES64`) was measured on the i7 alone
  (`guides/tuning.md`, `--work tables`).
- **Tables written past the cache.** A build past it is bound by memory, on the pool and nearly
  so on one thread (about 10 GB/s written on the i7, where a plain copy is 14): the pool gains
  at most 1.15 times on the 30-bit tier there and 1.3 to 1.8 on the 60-bit tier. Stores that
  skip the cache are untried; a 60-bit layer reads back the half it has just written.
- **A single-prime level of the API** (one prime's transform and convolution) on primes a caller
  chooses, and convolutions of small signed coefficients on fewer primes. A single-prime level on
  the crate's own primes was built and removed on 2026-11-29 (`design/history.md`).

## The GPU

- **Discrete-GPU preset split and large (`>64 MiB`) uploads.** An NVIDIA L4 (24 GB GDDR6, PCIe
  Gen 3 x16, Vulkan) was verified and profiled on 2026-12-19
  (`.prof-opt/2026-12-19-avx512-nvidia/final.md`): bind-group caching and 4-thread discrete
  `MAP_READ` copy landed, and Vulkan compute/DMA already nears hardware ceilings up to ~2M limbs.
  Remaining discrete-card items: deciding x86-64 defaults (`device_native64 = 1, device_group64 =
  256` wins 1.19–1.28x on L4 60-bit but regresses Intel UHD 630 iGPU), persistent `MAP_WRITE`
  upload staging past 64 MiB (where `queue.write_buffer` slows down), and timing row-split /
  out-of-core across the PCIe bus.
- **A spectrum past the device's memory** (held as rows, as a product is). Today
  `device_storage` is a `Device` error there.
- **Lent tables on the device.** The device makes and keeps its own, and its calls allocate: a
  plan with lent tables that the tuning sends there runs as any other (the user's decision,
  2026-12-02).
- **The 30-bit tier's device tables made on the device**, as the 60-bit tier's are. Today their
  first words are the host's cache's, built there once a size and sent (`design/gpu.md` 3). The
  other way round, the host's tables built on the device, was timed and dropped
  (`design/history.md`).
- **A carrying CRT for row-split and out-of-core products on the device** (whole products on both
  tiers already carry in workgroup shared memory).
- **Twiddles made on the way.** The first backward pass and the first forward pass after a trip
  read their twiddles at about twice the cost of the other passes. Making them on the way, or the
  60-bit tier's roots as one-word Montgomery values, would halve that traffic and the device's
  largest holding (48n bytes of tables for three primes), at the cost of the CPU's exact words.
- **A cost table for the device.** The 30-bit tier chooses its sizes by the host's.
- **`device_wide` settled again**: it was settled before the 60-bit tier's last pass
  (`design/gpu.md` 7).
