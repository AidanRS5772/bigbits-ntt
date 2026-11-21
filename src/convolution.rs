//! One prime's cyclic convolution: forward transforms, a pointwise product, one inverse.
use super::field::{Montgomery, NTTPrime};
use super::transform::{ntt, ntt_scratch_len};
use super::twiddles::{NTTBackward, NTTForward, NTTTwidles};
use super::{join, Gates};

/// The cyclic convolution of `a_buf` and `b_buf` mod P at `res.len()` points, into `res`: each
/// coefficient times that size, in Montgomery form. `buf_scratch` holds a point's worth of limbs
/// for the second operand and `ntt_scratch` `ntt_scratch_len` limbs, or twice that
/// (`ntt_convolution_scratch_len`) for the two forward transforms to run side by side past
/// `gates.par`.
pub fn ntt_convolution<P: NTTPrime>(
    a_buf: &[u64],
    b_buf: &[u64],
    res: &mut [u64],
    tw: &impl NTTTwidles<P>,
    buf_scratch: &mut [u64],
    ntt_scratch: &mut [u64],
    gates: Gates,
) {
    let n = res.len();
    let ntt_scratch_len = ntt_scratch_len(n, gates);
    debug_assert!(buf_scratch.len() >= n);
    debug_assert!(ntt_scratch.len() >= ntt_scratch_len);

    res[..a_buf.len()].copy_from_slice(a_buf);
    res[a_buf.len()..].fill(0);
    buf_scratch[..b_buf.len()].copy_from_slice(b_buf);
    buf_scratch[b_buf.len()..].fill(0);

    {
        let (a, b) = (&mut *res, &mut *buf_scratch);

        let ntt_a = move || {
            let mont_a: &mut [Montgomery<P>] = unsafe { std::mem::transmute(a) };
            for a in mont_a.iter_mut().take(a_buf.len()) {
                a.to_mut();
            }
            mont_a
        };

        let ntt_b = move || {
            let mont_b: &mut [Montgomery<P>] = unsafe { std::mem::transmute(b) };
            for b in mont_b.iter_mut().take(b_buf.len()) {
                b.to_mut();
            }
            mont_b
        };

        if n > gates.par && ntt_scratch.len() >= 2 * ntt_scratch_len {
            let (a_ntt_scratch, b_ntt_scratch) = ntt_scratch.split_at_mut(ntt_scratch_len);
            let (mont_a, mont_b) = join(ntt_a, ntt_b);
            let mont_a_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(a_ntt_scratch) };
            let mont_b_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut b_ntt_scratch[..ntt_scratch_len]) };
            join(
                || ntt::<P, NTTForward>(mont_a, 1, tw, mont_a_scratch, gates),
                || ntt::<P, NTTForward>(mont_b, 1, tw, mont_b_scratch, gates),
            );
        } else {
            let mont_a = ntt_a();
            let mont_ntt_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut ntt_scratch[..ntt_scratch_len]) };
            ntt::<P, NTTForward>(mont_a, 1, tw, mont_ntt_scratch, gates);

            let mont_b = ntt_b();
            let mont_ntt_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut ntt_scratch[..ntt_scratch_len]) };
            ntt::<P, NTTForward>(mont_b, 1, tw, mont_ntt_scratch, gates);
        }
    }

    let mont_a: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    let mont_b: &mut [Montgomery<P>] = unsafe { std::mem::transmute(buf_scratch) };
    for (a, b) in mont_a.iter_mut().zip(mont_b.iter()) {
        *a *= *b;
    }

    ntt::<P, NTTBackward>(mont_a, 1, tw, mont_b, gates);
}

/// `ntt_convolution` of `buf` with itself, on one forward transform: `ntt_scratch` holds
/// `ntt_scratch_len` limbs.
pub fn ntt_sqr_convolution<P: NTTPrime>(
    buf: &[u64],
    res: &mut [u64],
    tw: &impl NTTTwidles<P>,
    ntt_scratch: &mut [u64],
    gates: Gates,
) {
    res[..buf.len()].copy_from_slice(buf);
    res[buf.len()..].fill(0);
    let mont_res: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    for elem in mont_res.iter_mut().take(buf.len()) {
        elem.to_mut();
    }
    let mont_scratch: &mut [Montgomery<P>] = unsafe { std::mem::transmute(ntt_scratch) };

    ntt::<P, NTTForward>(mont_res, 1, tw, mont_scratch, gates);

    for elem in mont_res.iter_mut() {
        *elem *= *elem;
    }

    ntt::<P, NTTBackward>(mont_res, 1, tw, mont_scratch, gates);
}

pub fn acc_convolution<P: NTTPrime, F>(a_buf: &[u64], b_buf: &[u64], res: &mut [u64], op: F)
where
    F: Fn(u64, u64) -> Montgomery<P>,
{
    let mont_res: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    for (i, &a) in a_buf.iter().enumerate() {
        for (j, &b) in b_buf.iter().enumerate() {
            mont_res[i + j] += op(a, b);
        }
    }
}
