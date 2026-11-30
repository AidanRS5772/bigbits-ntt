//! Finds the prime pool: the fewest primes between 2^29 and 2^30 that give every product up to
//! `NTT_MAX_LEN` coefficients enough transforms at a cost within a quarter of the least there is.
//!
//!     cargo run --release --example pool_search              # the search
//!     cargo run --release --example pool_search -- crate     # the crate's pool by its measures
//!
//! A prime's size for a target of T coefficients is the cheapest of its sizes at or above T
//! (1, 3, 5, 9, 15 or 27 times a power of two dividing p - 1), by the crate's measured costs
//! (`ntt_cost`). The prime is usable for the target when that costs at most 1.25 times the
//! cheapest size any prime could have for it. A target needs its five cheapest primes usable,
//! or its six cheapest where those five do not hold a coefficient. The search proves the
//! least pool size by exhaustion, takes every pool of that size, and ranks them by the work
//! of what the crate would choose from them (`ntt_sizes32`: the five or six that hold the
//! coefficient and cost the least together, which is never more than those).
//!
//! It chose the crate's pool (`ntt_pool!` in src/field.rs) before 27 was a size. Only two of
//! the pool's primes have 27, so the crate's pool's worst transform is now 1.26 of the least,
//! outside the quarter, and the search ranks another pool of eight first, by 0.04% of mean
//! work; it says which when it ends. `test_the_pool_covers_every_length` holds the crate to its
//! own figures (`POOL_COST_BOUND`, `POOL_SIX_PRIME_LENGTHS` in src/preset.rs), which `crate`
//! prints.
//!
//! The costs are the target's this is built for, so the answer is that target's. The crate's
//! pool is the one for AArch64's costs, which x86-64 takes too until its own are measured.
// The crate's size rule, from its module for its own tools: not part of its API.
use bigbits_ntt::dev::{exp_cnt, mod_mul32, mod_pow32, ntt_cost, ntt_sizes32, odd_part_fits, NTT_MAX_LEN, NTT_ODD_PARTS, NTT_POOL};
use std::collections::{BTreeMap, BTreeSet};

// The most a transform may cost over the cheapest size there is for its target: five quarters.
const BOUND: (u64, u64) = (5, 4);

// Whether a transform of this cost is within the bound of the least there is for its target.
fn within_bound(cost: u64, ideal: u64) -> bool {
    BOUND.1 * cost <= BOUND.0 * ideal
}

// Miller-Rabin on the bases that decide every 32-bit number.
fn is_prime(n: u32) -> bool {
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    [2u32, 7, 61].iter().all(|&a| {
        let mut x = mod_pow32(a, d as u64, n);
        x == 1 || x == n - 1 || (1..s).any(|_| {
            x = mod_mul32(x, x, n);
            x == n - 1
        })
    })
}

struct Prime {
    p: u32,
    exp: [usize; 3],
    // Its sizes, least first.
    sizes: Vec<usize>,
}

// Every size there is, whatever prime has it: to 2^24 twos.
fn all_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> =
        NTT_ODD_PARTS.iter().flat_map(|&odd| (0..=24).map(move |k| odd << k)).collect();
    sizes.sort_unstable();
    sizes
}

// The cheapest of `sizes` at or above the target.
fn cheapest(sizes: &[usize], target: usize) -> Option<usize> {
    sizes.iter().copied().filter(|&n| n >= target).min_by_key(|&n| (ntt_cost(n), n))
}

impl Prime {
    fn new(p: u32) -> Self {
        let exp = exp_cnt(p as u64 - 1);
        let mut sizes: Vec<usize> = NTT_ODD_PARTS
            .iter()
            .filter(|&&odd| odd_part_fits(odd, exp))
            .flat_map(|&odd| (0..=exp[0]).map(move |k| odd << k))
            .collect();
        sizes.sort_unstable();
        Prime { p, exp, sizes }
    }

    fn size(&self, target: usize) -> Option<usize> {
        cheapest(&self.sizes, target)
    }

    // Whether its size for the target costs within a quarter of the least any size costs.
    fn usable(&self, target: usize, ideal: u64) -> bool {
        self.size(target).is_some_and(|n| within_bound(ntt_cost(n), ideal))
    }
}

// The targets worth checking, with the most terms a coefficient has before the next and the
// least a transform for the target can cost: a prime's size changes only past a size, so the
// worst case is one coefficient past each, and a balanced product of the last target before
// the next size has the most terms.
fn targets() -> Vec<(usize, usize, u64)> {
    let sizes = all_sizes();
    let mut starts = vec![1];
    starts.extend(sizes.iter().map(|&n| n + 1).filter(|&t| t <= NTT_MAX_LEN));
    starts
        .into_iter()
        .map(|t| {
            let end = sizes.iter().copied().find(|&n| n >= t).unwrap().min(NTT_MAX_LEN);
            (t, end.div_ceil(2), ntt_cost(cheapest(&sizes, t).unwrap()))
        })
        .collect()
}

// Whether the primes' product holds a coefficient of `terms` products of two limbs: it is
// under terms 2^128, which the product passes when its third limb is at least terms.
fn holds(primes: impl IntoIterator<Item = u32>, terms: usize) -> bool {
    let mut limbs = [1u64, 0, 0];
    for p in primes {
        let mut carry = 0u128;
        for limb in limbs.iter_mut() {
            let t = *limb as u128 * p as u128 + carry;
            *limb = t as u64;
            carry = t >> 64;
        }
    }
    limbs[2] as u128 >= terms as u128
}

// A prime of a pool with its size for a target.
type Sized<'a> = (&'a Prime, usize);

fn held(chosen: &[Sized], terms: usize) -> bool {
    holds(chosen.iter().map(|&(c, _)| c.p), terms)
}

// A pool's primes that have a size for the target, each at its cheapest, cheapest first and
// the larger prime first among equals: the order the crate's selection works in.
fn by_cost<'a>(pool: &[&'a Prime], target: usize) -> Vec<Sized<'a>> {
    let mut found: Vec<Sized> = pool.iter().filter_map(|&c| c.size(target).map(|n| (c, n))).collect();
    found.sort_by_key(|&(c, n)| (ntt_cost(n), std::cmp::Reverse(c.p)));
    found
}

// The crate's selection (`ntt_sizes32`) from a pool's primes by cost: the cheapest five where
// they hold the coefficient, and otherwise whichever costs less in all, the cheapest six or
// five that hold it (five at the same cost, and the first such five). It is the crate's rule
// written again, for any pool; `main` checks the two agree on the crate's own.
fn select_any<'a>(found: &[Sized<'a>], terms: usize) -> Option<Vec<Sized<'a>>> {
    let take = |mask: u32| -> (u64, Vec<Sized<'a>>) {
        let chosen: Vec<Sized> =
            found.iter().enumerate().filter(|&(at, _)| mask >> at & 1 == 1).map(|(_, &c)| c).collect();
        (chosen.iter().map(|&(_, n)| ntt_cost(n)).sum(), chosen)
    };
    if found.len() < 5 {
        return None;
    }
    let (_, five) = take(0b11111);
    if held(&five, terms) {
        return Some(five);
    }
    let mut best = Some(take(0b111111)).filter(|(_, six)| six.len() == 6 && held(six, terms));
    for mask in 0u32..1 << found.len() {
        if mask.count_ones() != 5 {
            continue;
        }
        let (total, five) = take(mask);
        let better = best.as_ref().is_none_or(|(least, kept)| (total, five.len()) < (*least, kept.len()));
        if better && held(&five, terms) {
            best = Some((total, five));
        }
    }
    best.map(|(_, chosen)| chosen)
}

// The primes the bound on cost is asked of: the first five by cost where they hold
// the coefficient, the first six otherwise. None where the pool has too few.
fn plain<'a, 'f>(found: &'f [Sized<'a>], terms: usize) -> Option<&'f [Sized<'a>]> {
    let five = found.get(..5)?;
    if held(five, terms) {
        return Some(five);
    }
    found.get(..6)
}

// A pool by the targets: the most any of its plain choice's transforms costs over the least
// there is and whether that is within the bound, the mean work of what the crate would choose
// (1 being five transforms of the least cost), and how many targets that runs on six primes.
// None where a target has too few primes.
fn cost(pool: &[&Prime], targets: &[(usize, usize, u64)]) -> Option<(f64, bool, f64, usize)> {
    let (mut worst, mut bounded, mut work, mut six) = (0u64, true, 0.0, 0);
    let mut worst_ideal = 1;
    for &(target, terms, ideal) in targets {
        let found = by_cost(pool, target);
        let most = plain(&found, terms)?.iter().map(|&(_, n)| ntt_cost(n)).max().unwrap();
        bounded &= within_bound(most, ideal);
        // most / ideal past worst / worst_ideal, in whole numbers.
        if most as u128 * worst_ideal as u128 > worst as u128 * ideal as u128 {
            (worst, worst_ideal) = (most, ideal);
        }
        let chosen = select_any(&found, terms)?;
        work += chosen.iter().map(|&(_, n)| ntt_cost(n) as f64).sum::<f64>() / (5 * ideal) as f64;
        six += (chosen.len() == 6) as usize;
    }
    Some((worst as f64 / worst_ideal as f64, bounded, work / targets.len() as f64, six))
}

// Every least way to take up to `limit` primes, by coverage pattern, so that each target has
// the primes it needs: at each step the target with the fewest patterns left, and each of
// those in turn, a pattern tried earlier being left out of the later branches. A choice ends
// where no target is short, which can be under `limit` primes (`fill`).
struct Search<'a> {
    masks: &'a [Vec<bool>],
    mult: &'a [usize],
    need: &'a [usize],
    limit: usize,
    cnt: Vec<usize>,
    used: Vec<usize>,
    found: Vec<Vec<usize>>,
}

impl Search<'_> {
    fn run(&mut self, taken: usize, banned: &[bool]) {
        let short: Vec<usize> =
            (0..self.need.len()).filter(|&t| self.cnt[t] < self.need[t]).collect();
        if short.is_empty() {
            return self.found.push(self.used.clone());
        }
        let left = self.limit - taken;
        if short.iter().any(|&t| self.need[t] - self.cnt[t] > left) {
            return;
        }
        let mut scarcest: Option<Vec<usize>> = None;
        for &t in &short {
            let options: Vec<usize> = (0..self.masks.len())
                .filter(|&a| self.masks[a][t] && self.used[a] < self.mult[a] && !banned[a])
                .collect();
            let supply: usize = options.iter().map(|&a| self.mult[a] - self.used[a]).sum();
            if supply < self.need[t] - self.cnt[t] {
                return;
            }
            if scarcest.as_ref().is_none_or(|s| options.len() < s.len()) {
                scarcest = Some(options);
            }
        }
        let mut banned = banned.to_vec();
        for a in scarcest.unwrap() {
            self.used[a] += 1;
            for t in 0..self.need.len() {
                self.cnt[t] += self.masks[a][t] as usize;
            }
            self.run(taken + 1, &banned);
            for t in 0..self.need.len() {
                self.cnt[t] -= self.masks[a][t] as usize;
            }
            self.used[a] -= 1;
            banned[a] = true;
        }
    }
}

// A choice of patterns brought up to `limit` primes every way, by patterns from `from` on. The
// search ends a choice where each target has its least need, and that need only stands under
// what the selection asks: seven primes can meet it and fail the bound, and an eighth of any
// pattern then make a pool that keeps it. So a pool of `limit` primes is a choice the search
// found or one of those with primes besides, and every such pool is one of these.
fn fill(used: &[usize], mult: &[usize], limit: usize, from: usize, out: &mut BTreeSet<Vec<usize>>) {
    if used.iter().sum::<usize>() == limit {
        out.insert(used.to_vec());
        return;
    }
    for a in from..used.len() {
        if used[a] < mult[a] {
            let mut more = used.to_vec();
            more[a] += 1;
            fill(&more, mult, limit, a, out);
        }
    }
}

// Every way to take `cnt` of `items`, in their order.
fn choose<'a>(items: &[&'a Prime], cnt: usize) -> Vec<Vec<&'a Prime>> {
    if cnt == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for (at, &item) in items.iter().enumerate() {
        if items.len() - at < cnt {
            break;
        }
        for mut rest in choose(&items[at + 1..], cnt - 1) {
            rest.insert(0, item);
            out.push(rest);
        }
    }
    out
}

fn main() {
    let targets = targets();

    // The crate's own pool by the search's measures. With the argument `crate`, that alone.
    let all: Vec<Prime> = NTT_POOL.iter().map(|&p| Prime::new(p)).collect();
    let ours: Vec<&Prime> = all.iter().collect();
    match cost(&ours, &targets) {
        Some((worst, _, work, six)) => println!(
            "the crate's pool: a transform costs at most {worst:.4} of the least there is, mean work {work:.4}, {six} targets on six primes"
        ),
        None => println!("the crate's pool has too few primes for a target"),
    }
    // The selection here is the crate's written again, so that it can be run on any pool: on
    // the crate's own the two must choose alike, or the search ranks pools by a rule the
    // crate does not follow.
    for &(target, terms, _) in &targets {
        let here = select_any(&by_cost(&ours, target), terms).map(|chosen| chosen.iter().map(|&(c, n)| (c.p, n)).collect());
        let theirs: Option<Vec<(u32, usize)>> = ntt_sizes32(target, terms)
            .ok()
            .map(|chosen| chosen.primes().iter().zip(chosen.sizes()).map(|(&idx, &n)| (NTT_POOL[idx], n)).collect());
        assert_eq!(here, theirs, "`select_any` is not `ntt_sizes32` at {target} coefficients of {terms} terms");
    }
    if std::env::args().nth(1).as_deref() == Some("crate") {
        return;
    }
    println!();

    // Candidates: 2^17 divides p - 1. A prime with fewer twos is usable at fewer targets than
    // one of these with the same threes and fives, and there are several of each kind here.
    let candidates: Vec<Prime> = ((1u32 << 29 >> 16)..(1 << 30 >> 16))
        .map(|m| (m << 16) + 1)
        .filter(|&p| is_prime(p))
        .map(Prime::new)
        .filter(|c| c.exp[0] >= 17)
        .collect();
    println!("{} primes between 2^29 and 2^30 with 2^17 dividing p - 1", candidates.len());
    println!("{} targets to {NTT_MAX_LEN} coefficients", targets.len());

    // The primes by the targets they are usable at, the larger first within a pattern.
    let mut patterns: BTreeMap<Vec<bool>, Vec<&Prime>> = BTreeMap::new();
    for c in &candidates {
        let mask: Vec<bool> = targets.iter().map(|&(t, _, ideal)| c.usable(t, ideal)).collect();
        patterns.entry(mask).or_default().push(c);
    }
    let mut patterns: Vec<(Vec<bool>, Vec<&Prime>)> = patterns.into_iter().collect();
    patterns.sort_by_key(|(mask, _)| std::cmp::Reverse(mask.iter().filter(|&&u| u).count()));
    for (_, primes) in patterns.iter_mut() {
        primes.sort_by_key(|c| std::cmp::Reverse(c.p));
    }
    let masks: Vec<Vec<bool>> = patterns.iter().map(|(mask, _)| mask.clone()).collect();
    let mult: Vec<usize> = patterns.iter().map(|(_, primes)| primes.len()).collect();

    // What a target needs at the least: five primes if the five largest usable candidates hold
    // its coefficient, six otherwise. A pool that fails this fails the selection too, so no
    // pool under the size found here exists.
    let need: Vec<usize> = targets
        .iter()
        .map(|&(target, terms, ideal)| {
            let mut usable: Vec<u32> =
                candidates.iter().filter(|c| c.usable(target, ideal)).map(|c| c.p).collect();
            usable.sort_unstable_by_key(|&p| std::cmp::Reverse(p));
            if usable.len() >= 5 && holds(usable[..5].iter().copied(), terms) { 5 } else { 6 }
        })
        .collect();

    // The least size at which some pool holds: a size's choices of pattern first (a pool that
    // fails the least need fails the selection too), then every choice of primes within the
    // patterns under the selection as the crate makes it.
    let mut ranked: Vec<((f64, usize), Vec<&Prime>)> = Vec::new();
    for limit in 5.. {
        let mut search = Search {
            masks: &masks,
            mult: &mult,
            need: &need,
            limit,
            cnt: vec![0; targets.len()],
            used: vec![0; masks.len()],
            found: Vec::new(),
        };
        search.run(0, &vec![false; masks.len()]);
        let mut choices = BTreeSet::new();
        for used in &search.found {
            fill(used, &mult, limit, 0, &mut choices);
        }
        let mut tried = 0usize;
        for used in &choices {
            // Every way to take `used[a]` primes of pattern a, for each pattern.
            let mut pools: Vec<Vec<&Prime>> = vec![Vec::new()];
            for (a, &cnt) in used.iter().enumerate() {
                let mut next = Vec::new();
                for pool in &pools {
                    for picked in choose(&patterns[a].1, cnt) {
                        next.push(pool.iter().copied().chain(picked).collect());
                    }
                }
                pools = next;
            }
            tried += pools.len();
            ranked.extend(pools.into_iter().filter_map(|pool| match cost(&pool, &targets) {
                Some((_, true, work, six)) => Some(((work, six), pool)),
                _ => None,
            }));
        }
        println!(
            "pools of {limit} primes: {} choices of pattern, {tried} of primes, {} within the bound",
            choices.len(),
            ranked.len()
        );
        if !ranked.is_empty() {
            break;
        }
    }
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then_with(|| {
        // Between equals, the larger primes: they hold more.
        let sum = |pool: &Vec<&Prime>| pool.iter().map(|c| c.p as u64).sum::<u64>();
        sum(&b.1).cmp(&sum(&a.1))
    }));
    println!("the best by mean work (1 = five transforms of the least cost), then targets on six primes:");
    for ((work, six), pool) in ranked.iter().take(8) {
        let mut primes: Vec<u32> = pool.iter().map(|c| c.p).collect();
        primes.sort_unstable();
        println!("  {work:.4} {six:3}  {primes:?}");
    }

    let Some((_, best)) = ranked.first() else {
        return println!("no pool holds");
    };
    println!("\nthe best, for ntt_pool! (the three usable at every target first):");
    let mut best = best.clone();
    best.sort_by_key(|c| (std::cmp::Reverse(targets.iter().filter(|&&(t, _, ideal)| c.usable(t, ideal)).count()), c.p));
    for c in &best {
        let cofactor = (c.p as u64 - 1) >> c.exp[0];
        let cofactor = cofactor / 3u64.pow(c.exp[1] as u32) / 5u64.pow(c.exp[2] as u32);
        println!("  {} // {} * 2^{} * 3^{} * 5^{} + 1", c.p, cofactor, c.exp[0], c.exp[1], c.exp[2]);
    }

    let mut ours: Vec<u32> = NTT_POOL.to_vec();
    let mut theirs: Vec<u32> = best.iter().map(|c| c.p).collect();
    ours.sort_unstable();
    theirs.sort_unstable();
    println!("\nthe crate's pool is {}", if ours == theirs { "this one" } else { "NOT this one" });
}
