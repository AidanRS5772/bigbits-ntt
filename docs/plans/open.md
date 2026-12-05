# Open work

The gaps with no plan of their own. The larger pieces have theirs: `bigbits.md`, `cubecl.md`
and `cuda.md`. The root README's "Not done" is the caller's short form of this list. The API and
the feature set are final for now (2026-11-30), so anything here that a caller would see waits
on that.

## Targets

- **AVX-512 has never run**, in either tier: neither development machine has it. On the first
  CPU with AVX-512F (and DQ) the suite checks its lanes (`guides/testing.md`), and the 30-bit
  tier's sixteen lanes and the 60-bit tier's eight want timing against AVX2's (a build with
  `+avx2` alone is the answer where AVX2 wins). x86-64's presets and cost table are the i7's,
  an AVX2 machine.
- **WebAssembly is timed only under V8 on the M1.**

## The CPU tiers

- **A twisted radix-7 stage**, which odd parts 35 and 105 would need.
- **More trips**: a radix-5 stage and its thirds (45, 135), or a radix-7 stage and a top pass.
- **A single-prime level of the API** (one prime's transform and convolution) on primes a caller
  chooses, and convolutions of small signed coefficients on fewer primes. A single-prime level on
  the crate's own primes was built and removed on 2026-11-29 (`design/history.md`).

## The GPU

- **A discrete card.** Every figure is from shared memory, where transfers cost little; on a card
  with its own memory the bytes crossing the bus would be time, and rows and out of core have been
  tested but not timed against a bus.
- **A spectrum past the device's memory** (held as rows, as a product is). Today
  `device_storage` is a `Device` error there.
- **Lent tables on the device** (`cpu32_in` has no GPU form).
- **A carrying CRT for row-split and out-of-core products on the device** (whole products on both
  tiers already carry in workgroup shared memory).
- **Twiddles made on the way.** The first backward pass and the first forward pass after a trip
  read their twiddles at about twice the cost of the other passes. Making them on the way, or the
  60-bit tier's roots as one-word Montgomery values, would halve that traffic and the device's
  largest holding (48n bytes of tables for three primes), at the cost of the CPU's exact words.
- **A cost table for the device.** The 30-bit tier chooses its sizes by the host's.
- **`device_wide` settled again**: it was settled before the 60-bit tier's last pass
  (`design/gpu.md` 7).
