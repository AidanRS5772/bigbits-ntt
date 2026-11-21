//! The transforms: radix 2 in place, radix 3 and 5 by a shuffle and a recursion.
use super::field::{Montgomery, NTTPrime};
use super::twiddles::{NTTDir, NTTTwidles};
use super::{join, Gates};

/// The transform of `buf` in place, forward or backward by `D`, on `tw`'s powers read at `stride`.
/// `scratch` holds `ntt_scratch_len(buf.len(), gates)` elements and is written before it is read.
/// A backward transform leaves each element times `buf.len()`.
pub fn ntt<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
    gates: Gates,
) {
    debug_assert!(scratch.len() >= ntt_scratch_len(buf.len(), gates));
    if buf.len() % 5 == 0 {
        ntt_5::<P, D>(buf, stride, tw, scratch, gates);
    } else if buf.len() % 3 == 0 {
        ntt_3::<P, D>(buf, stride, tw, scratch, gates);
    } else {
        ntt_2::<P, D>(buf, stride, tw, scratch);
    }
}

/// The scratch `ntt` needs for n points under `gates`: a step that splits on the pool gives each
/// sub-transform scratch of its own, so the length follows the gates the transform runs with.
pub fn ntt_scratch_len(n: usize, gates: Gates) -> usize {
    if n < 2 {
        return 0;
    }

    if n % 5 == 0 {
        ntt_radix_scratch_len(n, 5, gates.par_radix5, gates)
    } else if n % 3 == 0 {
        ntt_radix_scratch_len(n, 3, gates.par_radix3, gates)
    } else {
        0
    }
}

fn ntt_radix_scratch_len(n: usize, radix: usize, par_cutoff: usize, gates: Gates) -> usize {
    let m = n / radix;
    let shuffle_scratch = (radix - 1) * m;
    let child_scratch = ntt_scratch_len(m, gates);
    let recursive_scratch = if n > par_cutoff {
        radix * child_scratch
    } else {
        child_scratch
    };
    shuffle_scratch.max(recursive_scratch)
}

/// The transform scratch `ntt_convolution` takes to run its two forward transforms side by side
/// where `gates.par` has it do so.
pub fn ntt_convolution_scratch_len(n: usize, gates: Gates) -> usize {
    let ntt_scratch = ntt_scratch_len(n, gates);
    if n > gates.par {
        2 * ntt_scratch
    } else {
        ntt_scratch
    }
}

fn ntt_2<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    _scratch: &mut [Montgomery<P>],
) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    debug_assert!(n.is_power_of_two());

    let log_n = n.trailing_zeros();
    let shift = usize::BITS - log_n;
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut m_half = 1;
    while m_half < n {
        let m = m_half << 1;
        let stage_stride = stride * (n / m);
        let mut k = 0;
        while k < n {
            let [mut tw0] = tw.twidles_iter::<1, D>(stage_stride);
            for j in 0..m_half {
                let t = unsafe { tw0.next().unwrap_unchecked() };
                let [x0, x1] = unsafe { buf.get_disjoint_unchecked_mut([k + j, k + j + m_half]) };
                let u = *x0;
                let v = *x1 * t;
                *x0 = u + v;
                *x1 = u - v;
            }
            k += m;
        }
        m_half = m;
    }
}

fn split<const N: usize, P: NTTPrime>(buf: &mut [Montgomery<P>]) -> [&mut [Montgomery<P>]; N] {
    debug_assert!(
        buf.len() % N == 0,
        "length of buf must be evenly divided by N = {N}"
    );
    let m = buf.len() / N;
    let base = buf.as_mut_ptr();
    let mut offset = 0usize;
    std::array::from_fn(|_| unsafe {
        let s = std::slice::from_raw_parts_mut(base.add(offset), m);
        offset += m;
        s
    })
}

fn shuffle<const N: usize, P: NTTPrime>(buf: &mut [Montgomery<P>], scratch: &mut [Montgomery<P>]) {
    let m = buf.len() / N;
    debug_assert!(scratch.len() >= (N - 1) * m);
    for i in 0..m {
        buf[i] = buf[N * i];
        for j in 1..N {
            scratch[(j - 1) * m + i] = buf[N * i + j];
        }
    }
    for j in 1..N {
        let start = (j - 1) * m;
        buf[j * m..(j + 1) * m].copy_from_slice(&scratch[start..start + m]);
    }
}

fn ntt_3<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
    gates: Gates,
) {
    let n = buf.len();
    let m = buf.len() / 3;
    debug_assert!(scratch.len() >= ntt_scratch_len(n, gates));
    shuffle::<3, P>(buf, scratch);

    let new_stride = 3 * stride;
    {
        let [b0, b1, b2] = split(buf);
        let child_scratch_len = ntt_scratch_len(m, gates);
        if n > gates.par_radix3 {
            let (s0, rest) = scratch.split_at_mut(child_scratch_len);
            let (s1, rest) = rest.split_at_mut(child_scratch_len);
            let (s2, _) = rest.split_at_mut(child_scratch_len);
            let ntt0 = || ntt::<P, D>(b0, new_stride, tw, s0, gates);
            let ntt1 = || ntt::<P, D>(b1, new_stride, tw, s1, gates);
            let ntt2 = || ntt::<P, D>(b2, new_stride, tw, s2, gates);
            join(ntt0, || join(ntt1, ntt2));
        } else {
            let child_scratch = &mut scratch[..child_scratch_len];
            ntt::<P, D>(b0, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b1, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b2, new_stride, tw, child_scratch, gates);
        }
    }

    let g = if D::INV {
        Montgomery::INV_G3
    } else {
        Montgomery::G3
    };

    let [mut tw0, mut tw1] = tw.twidles_iter::<2, D>(stride);
    for i in 0..m {
        let [x0, x1, x2] = unsafe { buf.get_disjoint_unchecked_mut([i, i + m, i + 2 * m]) };
        let (t0, t1) = unsafe { (tw0.next().unwrap_unchecked(), tw1.next().unwrap_unchecked()) };
        let a = *x0;
        let b = *x1 * t0;
        let c = *x2 * t1;
        let diff = (b - c) * g;
        *x0 = a + b + c;
        *x1 = a - c + diff;
        *x2 = a - b - diff;
    }
}

fn ntt_5<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
    gates: Gates,
) {
    let n = buf.len();
    let m = buf.len() / 5;
    debug_assert!(scratch.len() >= ntt_scratch_len(n, gates));
    shuffle::<5, P>(buf, scratch);

    let new_stride = 5 * stride;
    {
        let [b0, b1, b2, b3, b4] = split(buf);
        let child_scratch_len = ntt_scratch_len(m, gates);
        if n > gates.par_radix5 {
            let (s0, rest) = scratch.split_at_mut(child_scratch_len);
            let (s1, rest) = rest.split_at_mut(child_scratch_len);
            let (s2, rest) = rest.split_at_mut(child_scratch_len);
            let (s3, rest) = rest.split_at_mut(child_scratch_len);
            let (s4, _) = rest.split_at_mut(child_scratch_len);
            let ntt0 = || ntt::<P, D>(b0, new_stride, tw, s0, gates);
            let ntt1 = || ntt::<P, D>(b1, new_stride, tw, s1, gates);
            let ntt2 = || ntt::<P, D>(b2, new_stride, tw, s2, gates);
            let ntt3 = || ntt::<P, D>(b3, new_stride, tw, s3, gates);
            let ntt4 = || ntt::<P, D>(b4, new_stride, tw, s4, gates);
            join(
                || join(ntt0, ntt1),
                || join(ntt2, || join(ntt3, ntt4)),
            );
        } else {
            let child_scratch = &mut scratch[..child_scratch_len];
            ntt::<P, D>(b0, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b1, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b2, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b3, new_stride, tw, child_scratch, gates);
            ntt::<P, D>(b4, new_stride, tw, child_scratch, gates);
        }
    }

    let g = if D::INV {
        Montgomery::INV_G5
    } else {
        Montgomery::G5
    };
    let g2 = g * g;
    let g3 = g2 * g;
    let g4 = g3 * g;
    let alpha = (g + g4) * Montgomery::HALF;
    let beta = (g2 + g3) * Montgomery::HALF;
    let gamma = (g - g4) * Montgomery::HALF;
    let delta = (g2 - g3) * Montgomery::HALF;

    let [mut tw0, mut tw1, mut tw2, mut tw3] = tw.twidles_iter::<4, D>(stride);
    for i in 0..m {
        let [x0, x1, x2, x3, x4] =
            unsafe { buf.get_disjoint_unchecked_mut([i, i + m, i + 2 * m, i + 3 * m, i + 4 * m]) };
        let (t0, t1, t2, t3) = unsafe {
            (
                tw0.next().unwrap_unchecked(),
                tw1.next().unwrap_unchecked(),
                tw2.next().unwrap_unchecked(),
                tw3.next().unwrap_unchecked(),
            )
        };
        let a = *x0;
        let b = *x1 * t0;
        let c = *x2 * t1;
        let d = *x3 * t2;
        let e = *x4 * t3;

        let sum1 = b + e;
        let dif1 = b - e;
        let sum2 = c + d;
        let dif2 = c - d;
        let as1 = alpha * sum1;
        let gd1 = gamma * dif1;
        let bs2 = beta * sum2;
        let dd2 = delta * dif2;
        let bs1 = beta * sum1;
        let dd1 = delta * dif1;
        let as2 = alpha * sum2;
        let gd2 = gamma * dif2;

        *x0 = a + sum1 + sum2;
        *x1 = a + (as1 + gd1) + (bs2 + dd2);
        *x2 = a + (bs1 + dd1) + (as2 - gd2);
        *x3 = a + (bs1 - dd1) + (as2 + gd2);
        *x4 = a + (as1 - gd1) + (bs2 - dd2);
    }
}
