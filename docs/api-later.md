# The public API: what was left for later

The API change of 2026-11-29 replaced 53 public names with plans: `Product` (level 1) and
`Convolution` and `SpectrumPlan` (level 2). Its record is CLAUDE.md's "The public API" section
and the README. This file lists what that work set aside, each with why and what doing it would
take, so it can be picked up again. Sections 2 and 4 were built on 2026-11-30 and say what is left
of them.

## 2. Spectra on the GPU

**Built on 2026-11-30**, with a device store the caller holds (`DeviceStorage`, made by
`SpectrumPlan::device_storage`, lent through the sealed `SpectrumStorage`). The record is
CLAUDE.md's "The public API" and `docs/ntt-gpu.md` 4.13. `invert` and `invert_band` now return the
device's fault.

What is still left of it:

- a spectrum past the device's memory, held as rows as a product is (today `device_storage` is a
  `Device` error);
- lent tables on the device (`cpu32_in` has no GPU form).

## 3. The GPU's out-of-RAM standalone transform

This is moot while level 3 is out. If it comes back:

- **What exists:** the row machinery out of core (`Rows64`) is shaped for products.
  - `Rows64::forward` loads limbs by the negated index (`chunk`).
  - `Rows64::finish` always ends in the CRT.
- **What a standalone transform needs:**
  - residues loaded in plain order;
  - row passes that go one way only (forward only or backward only);
  - a finish with no CRT.

Until then, a device transform past the device's memory was a `Device` error.

## 4. The device carry for `Product`

**Built on 2026-11-30**, in every way the device holds a product, not only the whole ones: the
device writes the product's own limbs and `Product::scratch_len` lost its tail of 2·len words
(`docs/ntt-gpu.md` 4.13). A carrying CRT on the device, which would bring a third of the bytes
down, is still a candidate (4.12, and section 7 item 2 there).

## 7. Small things

- The 53-name API tour that `examples/api_tour.rs` replaced is kept at
  `.prof-opt/2026-11-29-level3/api_tour.53-names.rs`.
