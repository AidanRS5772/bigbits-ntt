//! The CRT over the three primes: a coefficient's residues to its three limbs.
use super::field::{mul_reduce_mont, sub_mod, Montgomery, NTTPrime, P1, P2, P3};
use std::marker::PhantomData;
use std::sync::LazyLock;

pub struct CRT<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> {
    inv_p1_p2: Montgomery<P2>,
    inv_p1_p3: Montgomery<P3>,
    inv_p2_p3: Montgomery<P3>,
    p1p2_lo: u64,
    p1p2_hi: u64,
    _phantom: PhantomData<P1>,
}

impl<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> CRT<P1, P2, P3> {
    fn new() -> Self {
        let inv_p1_p2 = Montgomery::<P2>::to(P1::P).pow(P2::P - 2);
        let inv_p1_p3 = Montgomery::<P3>::to(P1::P).pow(P3::P - 2);
        let inv_p2_p3 = Montgomery::<P3>::to(P2::P).pow(P3::P - 2);
        let p1p2 = (P1::P as u128) * (P2::P as u128);
        CRT {
            inv_p1_p2,
            inv_p1_p3,
            inv_p2_p3,
            p1p2_lo: p1p2 as u64,
            p1p2_hi: (p1p2 >> 64) as u64,
            _phantom: PhantomData,
        }
    }

    // The CRT for residues that carry their transforms' sizes: prime i's is its coefficient
    // times n_i, in Montgomery form, as a convolution leaves it.
    pub fn scaled(&self, n1: usize, n2: usize, n3: usize) -> ScaledCrt<P1, P2, P3> {
        let inv_n1 = Montgomery::<P1>::to(n1 as u64).pow(P1::P - 2);
        let inv_n2 = Montgomery::<P2>::to(n2 as u64).pow(P2::P - 2);
        let inv_n3 = Montgomery::<P3>::to(n3 as u64).pow(P3::P - 2);
        let inv_p1p2_p3 = self.inv_p1_p3 * self.inv_p2_p3;
        // A reduction divides by 2^64. A residue comes in Montgomery form, so its constant is
        // plain (`from`); a digit is plain, so its constant stays in Montgomery form (`val`).
        ScaledCrt {
            k1: inv_n1.from(),
            k2: [(inv_n2 * self.inv_p1_p2).from(), self.inv_p1_p2.val],
            k3: [
                (inv_n3 * inv_p1p2_p3).from(),
                inv_p1p2_p3.val,
                self.inv_p2_p3.val,
            ],
            p1p2: (self.p1p2_lo, self.p1p2_hi),
            _phantom: PhantomData,
        }
    }
}

// Garner's digits of a coefficient c from its three scaled residues, c = x1 + x2 P1 + x3 P1 P2:
//   x1 = c mod P1,  x2 = (c - x1) / P1 mod P2,  x3 = ((c - x1) / P1 - x2) / P2 mod P3.
// Multiplied out, each digit is a sum of products of a residue or an earlier digit with a
// constant: the sizes' inverses, the primes' and the Montgomery factor are folded into six
// constants, so a digit costs one reduction a term, six in all, and the residues' three don't
// wait on one another. A reduction's result is in [0, P), so the digits are the same numbers
// however the products are grouped.
pub struct ScaledCrt<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> {
    // x1 = r1 k1.
    k1: u64,
    // x2 = r2 k2[0] - x1 k2[1].
    k2: [u64; 2],
    // x3 = r3 k3[0] - x1 k3[1] - x2 k3[2].
    k3: [u64; 3],
    p1p2: (u64, u64),
    _phantom: PhantomData<(P1, P2, P3)>,
}

impl<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> ScaledCrt<P1, P2, P3> {
    // A coefficient's residues to its three limbs, low first, in place.
    #[inline(always)]
    pub fn crt(&self, r1: &mut u64, r2: &mut u64, r3: &mut u64) {
        [*r1, *r2, *r3] = self.limbs(*r1, *r2, *r3);
    }

    // A coefficient's three limbs, low first, from its residues.
    #[inline(always)]
    pub fn limbs(&self, r1: u64, r2: u64, r3: u64) -> [u64; 3] {
        let x1 = mul_reduce_mont(r1, self.k1, P1::P, P1::P_INV);

        let c2 = mul_reduce_mont(r2, self.k2[0], P2::P, P2::P_INV);
        let x2 = sub_mod(c2, mul_reduce_mont(x1, self.k2[1], P2::P, P2::P_INV), P2::P);

        let c3 = mul_reduce_mont(r3, self.k3[0], P3::P, P3::P_INV);
        let c3 = sub_mod(c3, mul_reduce_mont(x1, self.k3[1], P3::P, P3::P_INV), P3::P);
        let x3 = sub_mod(c3, mul_reduce_mont(x2, self.k3[2], P3::P, P3::P_INV), P3::P);

        let mask = u64::MAX as u128;

        let part1 = x1 as u128;

        let part2 = (x2 as u128) * (P1::P as u128);
        let part2_lo = part2 & mask;
        let part2_hi = part2 >> 64;

        let part3_bot = (x3 as u128) * (self.p1p2.0 as u128);
        let part3_top = (part3_bot >> 64) + (x3 as u128) * (self.p1p2.1 as u128);
        let part3_lo = part3_bot & mask;
        let part3_mid = part3_top & mask;
        let part3_hi = part3_top >> 64;

        let sum1 = part1 + part2_lo + part3_lo;
        let sum2 = (sum1 >> 64) + part2_hi + part3_mid;
        let sum3 = (sum2 >> 64) + part3_hi;

        [sum1 as u64, sum2 as u64, sum3 as u64]
    }
}

pub static CRT: LazyLock<CRT<P1, P2, P3>> = LazyLock::new(|| CRT::<P1, P2, P3>::new());

// The CRT's limbs for a coefficient given by its remainders mod the primes, each carried as a
// convolution of that size leaves it: for the tests.
#[cfg(test)]
pub(super) fn crt_limbs(rem: [u64; 3], sizes: [usize; 3]) -> [u64; 3] {
    fn carried<P: NTTPrime>(rem: u64, n: usize) -> u64 {
        (Montgomery::<P>::to(rem) * Montgomery::to(n as u64)).val
    }
    CRT.scaled(sizes[0], sizes[1], sizes[2]).limbs(
        carried::<P1>(rem[0], sizes[0]),
        carried::<P2>(rem[1], sizes[1]),
        carried::<P3>(rem[2], sizes[2]),
    )
}
