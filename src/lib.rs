//! Number-theoretic transforms mod three 63-bit primes, of any 5-smooth size: radix-2, -3 and -5
//! butterflies on Montgomery arithmetic, twiddle tables kept per thread, one prime's cyclic
//! convolution, and the CRT that turns a coefficient's three residues into its three limbs.
//!
//! Nothing here reads a tuning knob or takes scratch of its own: a caller passes the pool gates
//! ([`Gates`]) and the buffers.

// The primes' constants (a generator, its powers) are worked out at compile time.
#![allow(long_running_const_eval)]

mod convolution;
mod crt;
mod field;
mod size;
mod transform;
mod twiddles;

#[cfg(test)]
mod tests;

pub use convolution::*;
pub use crt::*;
pub use field::*;
pub use size::*;
pub use transform::*;
pub use twiddles::*;

/// The lengths past which a transform splits its work on rayon's pool. `ntt_scratch_len` reads
/// them too: a step that splits gives each part scratch of its own, so a transform and the
/// scratch sized for it must take the same gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gates {
    /// Points past which a convolution runs its two forward transforms side by side.
    pub par: usize,
    /// Points past which a radix-3 step runs its three sub-transforms side by side.
    pub par_radix3: usize,
    /// Points past which a radix-5 step runs its five.
    pub par_radix5: usize,
}

impl Gates {
    /// No split at any size.
    pub const SERIAL: Self = Gates {
        par: usize::MAX,
        par_radix3: usize::MAX,
        par_radix5: usize::MAX,
    };
}

// a and b side by side on rayon's pool. On a pool of one thread they run in turn where they are:
// rayon would hand a join started outside that pool to its lone worker and wait for it.
fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    if rayon::current_num_threads() == 1 {
        return (a(), b());
    }
    rayon::join(a, b)
}
