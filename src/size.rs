//! Transform sizes: the least 5-smooth size a prime has for a number of coefficients.
use super::field::{NTTPrime, NTT_RADIX, P1, P2, P3};

fn ntt_log_prime_search(
    init: usize,
    target: usize,
    primes: &[usize],
    max_exps: &[usize],
) -> Option<usize> {
    debug_assert_eq!(primes.len(), max_exps.len());
    if init >= target {
        return Some(init);
    }

    let Some((&p, rest_primes)) = primes.split_first() else {
        return None;
    };

    let (&max_exp, rest_exps) = max_exps.split_first().unwrap();
    let mut best: Option<usize> = None;
    let mut val = init;
    for exp in 0..=max_exp {
        let cur = ntt_log_prime_search(val, target, rest_primes, rest_exps);
        best = match (best, cur) {
            (Some(b), Some(c)) => Some(b.min(c)),
            (b, c) => b.or(c),
        };
        if best == Some(target) {
            return best;
        }
        if exp < max_exp {
            match val.checked_mul(p) {
                Some(next) if best.map_or(true, |b| next < b) => val = next,
                _ => break,
            }
        }
    }

    best
}

pub fn find_ntt_size<P: NTTPrime>(n: usize) -> usize {
    ntt_log_prime_search(1, n, &NTT_RADIX, &P::EXP).expect("Input Is too large for NTT")
}

// The three primes' transform sizes for n coefficients.
pub fn ntt_sizes(n: usize) -> [usize; 3] {
    [
        find_ntt_size::<P1>(n),
        find_ntt_size::<P2>(n),
        find_ntt_size::<P3>(n),
    ]
}

pub fn find_max_ntt_size(n: usize) -> usize {
    ntt_sizes(n).into_iter().max().unwrap()
}
