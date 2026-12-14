//! Measures a `Tuning` for this machine.
//!
//!     cargo run --release --example tune                           # the pool's three fields and the tier boundary
//!     cargo run --release --example tune -- --all                  # every field
//!     cargo run --release --example tune -- --all --threads 1,2,4,8 --rows   # a preset's rows
//!     cargo run --release --example tune -- --only cuts,pool --thorough
//!     cargo run --release --example tune -- --compare "split_from=8192" "" --threads 8   # two tunings
//!     cargo run --release --features wgpu --example tune -- --only device --threads 1,8   # the GPU
//!
//! It prints what it measured and then the tuning as the calls that make it, to paste where a
//! `Tuning` is built. Nothing has to be tuned: `Tuning::preset(threads)` is what this target
//! has measured, and every tuning gives the same results. It measures the public fields alone:
//! the crate's own numbers (its leaves and tiles, the other passes' cuts, the GPU's other
//! shapes) measured the same on every machine timed, and are read again, where wanted, through
//! the profiles' `NTT_TUNE`.
//!
//! A size or a cut is settled by a sweep: each of a few values against the one it holds, over
//! a few sizes of the work the field touches. The two are timed **in turn**, pair after pair,
//! and a size's figure is the median of the pairs' ratios, so that whatever else the machine
//! is doing (and how warm it has become) falls on both sides alike. A value takes the field
//! only if it is faster by more than the tie band (2%, or twice what the figures read
//! against themselves), over all the sizes or at one of them with none slower by as much,
//! and is then faster again on twice the pairs. A tie keeps what was there.
//!
//! **How a load or a pointwise product is cut for a pool (`cut_light`) is swept on the worse
//! of two readings**, as the floor is settled (below): over the work it touches from the row's
//! floor up, squares among it, and a value that leaves any of it slower by that reading does
//! not take the field.
//!
//! **A threshold is settled a size at a time instead** (a pool's two floors, and where a product
//! changes tier): at each size of a ladder, the work with the threshold at it against the
//! threshold shut, and the threshold goes where the sizes above it gain the most between
//! them, under a size at which opening wins and above every size at which any work is
//! slower than shut. A sweep of values over a few sizes does not promise that.
//!
//! **A pool has three fields.** `split_from` is how small a block of a transform that is on the
//! pool is still split, and is a sweep over large calls, each of which has blocks of every
//! size under it. `pool_from` is the work from which a call uses the pool at all
//! (`pool_from64` for the 60-bit tier's calls, on that tier's own work), and is settled from
//! this thread, which is not the pool's, **on the worse of two readings**: calls back to
//! back, when the pool's other threads are awake, and calls with some of the caller's own
//! work between them (`--pause`, 200 microseconds), by which they are asleep and a split
//! has to wake them. Between the two a call near the threshold moves from a gain to a loss
//! of half its time, and a caller is in either without the crate knowing which; so the
//! threshold goes where every kind of work gains in both.
//!
//! The fields are taken in an order in which each sees the ones it depends on settled: the
//! sizes (which no pool changes), then a pool's three fields, how a pass is cut under them
//! and the three again, and where a product changes tier.
//!
//! `--threads` tunes the pool's fields for a pool of each width in turn, each in a process of
//! its own (rayon has one global pool a process, and that is the one a caller's calls reach).
//! `--max-limbs` (2^21 by default) bounds the operands of the products it times: a product of
//! 2^23 limbs takes 3 GB, and the tier boundary cannot be found past the largest it may time
//! (on an M1 it is at 2^23 limbs on one thread). `--compare A B` times two tunings against
//! each other over a spread of work, by the same measure, and settles nothing: from this
//! thread, or with `--inside` from one of the pool's, and with `--pause` the calls apart.
//! `--work conv,product,transform,back,square,order,spectrum,tables` chooses the spread (the first two unless
//! said): a caller's own transforms forward and backward, a square, a spectrum's reordering
//! and a plan's tables built in lent memory are each placed by a count of their own. `--sizes LEAST,MOST` keeps it to
//! the sizes between two (points; limbs an operand for a product).
//! Close what else is running: a tuning measured on a busy machine is that machine's while
//! busy.
// The pieces under the plans, from the crate's module for its own tools: not part of its API.
use bigbits_ntt::dev::{
    dyn_ntt_table32, dyn_ntt_table64, ntt32, ntt64, ntt_convolution32, ntt_convolution64, ntt_natural_order,
    ntt_product, ntt_product_scratch_len, ntt_sizes32, ntt_sqr_convolution32, ntt_sqr_convolution64, with_ntt_prime,
    NTTBackward, NTTForward, NTTPrime32, NTTPrimeFn, NTT_ODD_PARTS, NTT_ODD_PARTS64, NTT_POOL, NTT_PRIMES64, Q1,
};
use bigbits_ntt::{Bound, Convolution, Product, Shape, Sign, Spectrum, SpectrumPlan, Tuning};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen()).collect()
}

// A spectrum plan of n coefficients for the `spectrum` work, on one tier, under a tuning.
fn term_plan(n: usize, wide: bool, tuning: &Tuning) -> SpectrumPlan<'static> {
    let bound = Bound::Signed(170);
    if wide { SpectrumPlan::cpu64(n, bound, tuning) } else { SpectrumPlan::cpu32(n, bound, tuning) }.unwrap()
}

// A piece of work a field is judged by, with what it works on, made once.
enum Work {
    // A convolution on the pool of 30-bit primes, at n points on the first prime that has
    // the size.
    Conv32 { prime: usize, a: Vec<u64>, b: Vec<u64>, res: Vec<u32>, second: Vec<u32> },
    // A convolution on the first 60-bit prime.
    Conv64 { a: Vec<u64>, b: Vec<u64>, res: Vec<u64>, second: Vec<u64> },
    // A whole product of two operands of as many limbs, on the tier the tuning sends it to.
    Product { a: Vec<u64>, b: Vec<u64>, out: [Vec<u64>; 3], scratch: Vec<u64> },
    // An unbalanced carried `Product` of `l` by `s` limbs (exercises chunking vs direct).
    UnbalancedProduct { l: usize, s: usize, a: Vec<u64>, b: Vec<u64>, out: Vec<u64>, scratch: Vec<u64> },
    // A spectrum of as many 64-bit words put in the frequencies' order.
    Order { buf: Vec<u64> },
    // The same of the pool's words.
    Order32 { buf: Vec<u32> },
    // A caller's transform (`ntt32`, `ntt64`) of n residues, forward or `back`, which leaves
    // residues.
    Ntt32 { prime: usize, buf: Vec<u32>, back: bool },
    Ntt64 { buf: Vec<u64>, back: bool },
    // A square on the pool of 30-bit primes, at n points, and one on the first 60-bit prime.
    Sqr32 { prime: usize, a: Vec<u64>, res: Vec<u32> },
    Sqr64 { a: Vec<u64>, res: Vec<u64> },
    // A spectrum plan's shifted term into a sum (`Spectrum::mul_add_shifted`), on the pool's primes
    // or the 60-bit ones. A plan is a tuning's, so each tuning tried gets a plan and spectra of its
    // own, made the first time and kept (leaked) for the run: only the term is timed.
    Term { wide: bool, n: usize, made: Vec<(Tuning, [Spectrum<'static>; 3])> },
    // A plan's twiddle tables built in lent memory (`Convolution::cpu32_in`, `cpu64_in`): a cyclic
    // convolution's of n points, so every prime's table is n points.
    Tables { wide: bool, n: usize, buf: Vec<u64> },
}

struct Figure {
    name: String,
    work: Work,
    // The runs a sample takes, found on the tuning the sweep starts from.
    reps: usize,
    // How long those runs take, back to back.
    budget: Duration,
}

// One prime's convolution, by the prime's place in the pool.
struct Conv<'a> {
    a: &'a [u64],
    b: &'a [u64],
    res: &'a mut [u32],
    second: &'a mut [u32],
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Conv<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let tw = dyn_ntt_table32::<P>(self.res.len());
        ntt_convolution32::<P>(self.a, self.b, self.res, &tw, self.second, self.tuning)
    }
}

// One prime's transform as a caller has it, and one prime's square.
struct Transform<'a> {
    buf: &'a mut [u32],
    back: bool,
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Transform<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let tw = dyn_ntt_table32::<P>(self.buf.len());
        if self.back {
            ntt32::<P, NTTBackward>(self.buf, &tw, self.tuning)
        } else {
            ntt32::<P, NTTForward>(self.buf, &tw, self.tuning)
        }
    }
}

struct Sqr<'a> {
    a: &'a [u64],
    res: &'a mut [u32],
    tuning: &'a Tuning,
}

impl NTTPrimeFn for Sqr<'_> {
    type Out = ();
    fn call<P: NTTPrime32>(self) {
        let tw = dyn_ntt_table32::<P>(self.res.len());
        ntt_sqr_convolution32::<P>(self.a, self.res, &tw, self.tuning)
    }
}

impl Figure {
    fn of(name: String, work: Work) -> Option<Self> {
        Some(Figure { name, work, reps: 0, budget: Duration::ZERO })
    }

    fn ntt32(n: usize, back: bool) -> Option<Self> {
        let prime = prime_with(n)?;
        let mut rng = StdRng::seed_from_u64(5);
        let buf = (0..n).map(|_| rng.gen_range(0..NTT_POOL[prime])).collect();
        Self::of(format!("30-bit {} transform, {n} points", if back { "backward" } else { "forward" }), Work::Ntt32 { prime, buf, back })
    }

    fn ntt64(n: usize, back: bool) -> Option<Self> {
        if !sized(n, &NTT_ODD_PARTS64) {
            return None;
        }
        let mut rng = StdRng::seed_from_u64(6);
        let buf = (0..n).map(|_| rng.gen_range(0..NTT_PRIMES64[0])).collect();
        Self::of(format!("60-bit {} transform, {n} points", if back { "backward" } else { "forward" }), Work::Ntt64 { buf, back })
    }

    fn sqr32(n: usize) -> Option<Self> {
        let prime = prime_with(n)?;
        Self::of(format!("30-bit square, {n} points"), Work::Sqr32 { prime, a: limbs(n / 2, 1), res: vec![0; n] })
    }

    fn sqr64(n: usize) -> Option<Self> {
        if !sized(n, &NTT_ODD_PARTS64) {
            return None;
        }
        Self::of(format!("60-bit square, {n} points"), Work::Sqr64 { a: limbs(n / 2, 1), res: vec![0; n] })
    }

    fn order32(n: usize) -> Option<Self> {
        prime_with(n)?;
        let buf = limbs(n, 4).iter().map(|&l| l as u32).collect();
        Self::of(format!("a spectrum of {n} 32-bit words reordered"), Work::Order32 { buf })
    }

    fn conv32(n: usize) -> Option<Self> {
        let prime = prime_with(n)?;
        Self::of(format!("30-bit convolution, {n} points"), Work::Conv32 { prime, a: limbs(n / 2, 1), b: limbs(n / 2, 2), res: vec![0; n], second: vec![0; n] })
    }

    fn conv64(n: usize) -> Option<Self> {
        if !sized(n, &NTT_ODD_PARTS64) {
            return None;
        }
        Self::of(format!("60-bit convolution, {n} points"), Work::Conv64 { a: limbs(n / 2, 1), b: limbs(n / 2, 2), res: vec![0; n], second: vec![0; n] })
    }

    fn product(l: usize, max_limbs: usize) -> Option<Self> {
        if l > max_limbs {
            return None;
        }
        // Scratch for either tier, since the tuning being tried says which, and for the 60-bit tier
        // on the pool, whose primes side by side take 6 words a point where in turn they take 4.
        let one = Tuning::preset(1);
        let pooled32 = one.with_wide(None).with_pool_from(Some(0));
        let pooled64 = one.with_wide(Some(0)).with_pool_from64(Some(0));
        let either = [one.with_wide(Some(0)), one.with_wide(None), pooled32, pooled64]
            .iter()
            .filter_map(|t| ntt_product_scratch_len(l, l, t).ok())
            .max()?;
        let out = [vec![0; 2 * l - 1], vec![0; 2 * l - 1], vec![0; 2 * l - 1]];
        Self::of(format!("product, {l} limbs an operand"), Work::Product { a: limbs(l, 1), b: limbs(l, 2), out, scratch: vec![0; either] })
    }

    fn unbalanced_product(l: usize, s: usize, max_limbs: usize) -> Option<Self> {
        if l > max_limbs || s == 0 || l < s {
            return None;
        }
        let one = Tuning::preset(1);
        let pooled = Tuning::preset(rayon::current_num_threads()).with_pool_from(Some(0)).with_pool_from64(Some(0));
        let most = [
            one.with_chunk_from(None),
            one.with_chunk_from(Some(0)),
            one.with_wide(Some(0)).with_chunk_from(None),
            one.with_wide(Some(0)).with_chunk_from(Some(0)),
            pooled.with_chunk_from(None),
            pooled.with_chunk_from(Some(0)),
            pooled.with_wide(Some(0)).with_chunk_from(None),
            pooled.with_wide(Some(0)).with_chunk_from(Some(0)),
        ]
        .iter()
        .filter_map(|t| Product::scratch_len_for(l, s, t).ok())
        .max()?;
        Self::of(
            format!("unbalanced product, {l} by {s} limbs"),
            Work::UnbalancedProduct { l, s, a: limbs(l, 1), b: limbs(s, 2), out: vec![0; l + s], scratch: vec![0; most] },
        )
    }

    fn order(n: usize) -> Option<Self> {
        Self::of(format!("a spectrum of {n} words reordered"), Work::Order { buf: limbs(n, 4) })
    }

    fn term(n: usize, wide: bool) -> Option<Self> {
        Self::of(format!("a shifted term into a {}-bit spectrum, {n} points", if wide { 60 } else { 30 }), Work::Term { wide, n, made: Vec::new() })
    }

    fn tables(n: usize, wide: bool) -> Option<Self> {
        let shape = Shape::Cyclic { n };
        let words = if wide { Convolution::table_len64(shape) } else { Convolution::table_len32(shape) }.ok()?;
        Self::of(format!("a {}-bit plan's lent tables, {n} points", if wide { 60 } else { 30 }), Work::Tables { wide, n, buf: vec![0; words] })
    }

    fn run(&mut self, tuning: &Tuning) {
        match &mut self.work {
            Work::Tables { wide, n, buf } => {
                let shape = Shape::Cyclic { n: *n };
                black_box(if *wide { Convolution::cpu64_in(shape, black_box(buf), tuning) } else { Convolution::cpu32_in(shape, black_box(buf), tuning) }.unwrap());
            }
            Work::Conv32 { prime, a, b, res, second } => with_ntt_prime(*prime, Conv { a: black_box(a), b, res, second, tuning }),
            Work::Conv64 { a, b, res, second } => {
                let tw = dyn_ntt_table64::<Q1>(res.len());
                ntt_convolution64::<Q1>(black_box(a), b, res, &tw, second, tuning)
            }
            Work::Product { a, b, out: [lo, mid, hi], scratch } => ntt_product(black_box(a), Some(b), lo, mid, hi, scratch, tuning).unwrap(),
            Work::UnbalancedProduct { l, s, a, b, out, scratch } => {
                let product = Product::new(*l, *s, tuning).unwrap();
                let need = product.scratch_len();
                if scratch.len() < need {
                    scratch.resize(need, 0);
                }
                black_box(product.mul(black_box(a), b, out, scratch));
            }
            Work::Order { buf } => ntt_natural_order(black_box(&mut buf[..]), tuning),
            Work::Order32 { buf } => ntt_natural_order(black_box(&mut buf[..]), tuning),
            Work::Ntt32 { prime, buf, back } => with_ntt_prime(*prime, Transform { buf: black_box(buf), back: *back, tuning }),
            Work::Ntt64 { buf, back } => {
                let tw = dyn_ntt_table64::<Q1>(buf.len());
                if *back {
                    ntt64::<Q1, NTTBackward>(black_box(&mut buf[..]), &tw, tuning)
                } else {
                    ntt64::<Q1, NTTForward>(black_box(&mut buf[..]), &tw, tuning)
                }
            }
            Work::Sqr32 { prime, a, res } => with_ntt_prime(*prime, Sqr { a: black_box(a), res, tuning }),
            Work::Sqr64 { a, res } => {
                let tw = dyn_ntt_table64::<Q1>(res.len());
                ntt_sqr_convolution64::<Q1>(black_box(a), res, &tw, tuning)
            }
            Work::Term { wide, n, made } => {
                let at = match made.iter().position(|(t, _)| t == tuning) {
                    Some(at) => at,
                    None => {
                        let plan: &'static SpectrumPlan<'static> = Box::leak(Box::new(term_plan(*n, *wide, tuning)));
                        let store = |_| -> &'static mut [u64] { Box::leak(vec![0u64; plan.spectrum_len()].into_boxed_slice()) };
                        let (x, y) = (plan.forward(&limbs(*n / 2, 1), store(0)), plan.forward(&limbs(*n / 2, 2), store(1)));
                        let mut sum = plan.zeroed(store(2));
                        sum.mul_add(&x, &y);
                        made.push((*tuning, [x, y, sum]));
                        made.len() - 1
                    }
                };
                let [x, y, sum] = &mut made[at].1;
                sum.mul_add_shifted(black_box(x), y, 64 * 7 + 3, Sign::Plus);
            }
        }
    }

    // A sample: the mean of `reps` runs, in nanoseconds. With a pause (the caller's own work
    // before each run: a spin long enough for the pool's other threads to have gone to
    // sleep), of each run alone after the pause, and of as many runs as take the same time
    // in all: eight at the least, or all of `reps` where those are fewer.
    fn sample(&mut self, tuning: &Tuning, pause: Duration) -> f64 {
        if pause.is_zero() {
            let start = Instant::now();
            for _ in 0..self.reps {
                self.run(tuning);
            }
            return start.elapsed().as_nanos() as f64 / self.reps as f64;
        }
        let (mut spent, mut runs, mut total) = (Duration::ZERO, 0, Duration::ZERO);
        while runs < self.reps.min(8) || (runs < self.reps && spent < self.budget) {
            let from = Instant::now();
            while from.elapsed() < pause {
                std::hint::spin_loop();
            }
            let at = Instant::now();
            self.run(tuning);
            total += at.elapsed();
            spent += from.elapsed();
            runs += 1;
        }
        total.as_nanos() as f64 / runs as f64
    }

    // Enough runs a sample to pass `millis`, found on warm code and tables.
    fn calibrate(&mut self, tuning: &Tuning, millis: f64) {
        self.run(tuning);
        self.reps = 1;
        loop {
            let took = self.sample(tuning, Duration::ZERO) * self.reps as f64 / 1e6;
            if took >= millis || self.reps >= 1 << 20 {
                self.budget = Duration::from_secs_f64(took / 1e3);
                return;
            }
            self.reps = ((self.reps as f64 * 1.3 * millis / took.max(1e-3)) as usize).clamp(self.reps + 1, 1 << 20);
        }
    }

    // `b`'s time over `a`'s, the median of `pairs` pairs taken in turn, and `a`'s typical
    // sample in nanoseconds (the median of its own).
    fn timed(&mut self, a: &Tuning, b: &Tuning, pairs: usize, pause: Duration) -> (f64, f64) {
        let (mut ratios, mut times): (Vec<f64>, Vec<f64>) = (0..pairs)
            .map(|i| {
                // Each side goes first in half the pairs.
                let (ta, tb) = if i % 2 == 0 {
                    let ta = self.sample(a, pause);
                    (ta, self.sample(b, pause))
                } else {
                    let tb = self.sample(b, pause);
                    (self.sample(a, pause), tb)
                };
                (tb / ta, ta)
            })
            .unzip();
        ratios.sort_by(f64::total_cmp);
        times.sort_by(f64::total_cmp);
        (ratios[pairs / 2], times[pairs / 2])
    }

    fn ratio(&mut self, a: &Tuning, b: &Tuning, pairs: usize, pause: Duration) -> f64 {
        self.timed(a, b, pairs, pause).0
    }
}

// The first of the pool's primes with a transform of n points (never 7 times a power of two, which
// two of them have and no size of theirs does).
fn prime_with(n: usize) -> Option<usize> {
    if !sized(n, &NTT_ODD_PARTS) {
        return None;
    }
    NTT_POOL.iter().position(|&p| (p as usize - 1).is_multiple_of(n))
}

// Whether n is one of these odd parts times a power of two.
fn sized(n: usize, odds: &[usize]) -> bool {
    n > 0 && odds.contains(&(n >> n.trailing_zeros()))
}

// A logarithm of a ratio as percent slower.
fn pct(log: f64) -> f64 {
    (log.exp() - 1.0) * 100.0
}

// What a value read against the one a field holds, over a sweep's figures: the logarithms of
// its time over the held one's, their mean, the worst and the best.
struct Tried {
    value: Value,
    mean: f64,
    worst: f64,
    best: f64,
}

// A field's value by name: a number, or `None` where the field is off.
type Value = Option<usize>;

// Numbers as a sweep's values.
fn some(values: &[usize]) -> Vec<Value> {
    values.iter().copied().map(Some).collect()
}

// A value's place among others: never is past every number.
fn rank(value: Value) -> (bool, usize) {
    (value.is_none(), value.unwrap_or(0))
}

// A step of a threshold's ladder: its work, made when the step is reached.
type Step<'a> = Box<dyn Fn() -> Vec<Figure> + 'a>;

// The sizes a transform can have from 2^lo to 2^hi points with one of these odd parts.
fn sizes(odds: &[usize], lo: u32, hi: u32) -> Vec<usize> {
    let mut all: Vec<usize> = odds.iter().flat_map(|&odd| (0..=hi).map(move |k| odd << k)).filter(|&n| n >= 1 << lo && n <= 1 << hi).collect();
    all.sort_unstable();
    all
}

// A ladder over those sizes: a step's work is `figures` of its size, and the value that opens
// it is `opens` of the size (a threshold is "from": the size itself, in the field's count).
fn ladder<'a>(sizes: Vec<usize>, opens: impl Fn(usize) -> usize, figures: impl Fn(usize) -> Vec<Figure> + Copy + 'a) -> Vec<(usize, Step<'a>)> {
    sizes.into_iter().map(|n| (opens(n), Box::new(move || figures(n)) as Step)).collect()
}

// A product of the fewest limbs an operand whose primes' convolutions have `points` points
// between them or more, which is what `pool_from` counts of a product.
fn product_of(points: usize, max_limbs: usize) -> Option<Figure> {
    let has = |l: usize| ntt_sizes32(2 * l - 1, l).ok().map(|sizes| sizes.sizes().iter().sum::<usize>());
    // Five primes of a point a coefficient at the least, so 10 l - 5 points or more.
    let mut l = (points / 12).max(2);
    while has(l)? < points {
        l += (l / 32).max(1);
    }
    Figure::product(l, max_limbs)
}

struct Tuner {
    pairs: usize,
    millis: f64,
    // By how much a value must win over the sizes to take a field.
    tie: f64,
    max_limbs: usize,
    // The caller's own work between calls, for the readings taken with the pool asleep.
    pause: Duration,
}

impl Tuner {
    // `b`'s time over `a`'s at a figure, as a logarithm. `apart` takes it twice, the calls back
    // to back and the calls with the caller's own work between them, and gives the worse.
    fn read(&self, figure: &mut Figure, a: &Tuning, b: &Tuning, pairs: usize, apart: bool) -> f64 {
        self.pauses(apart).map(|pause| figure.ratio(a, b, pairs, pause).ln()).fold(f64::MIN, f64::max)
    }

    // The ways a reading is taken: the calls back to back, and with `apart` also with the
    // caller's own work between them.
    fn pauses(&self, apart: bool) -> impl Iterator<Item = Duration> {
        std::iter::once(Duration::ZERO).chain(apart.then_some(self.pause))
    }

    // One value of a field against the tuning that holds another, over the figures.
    fn tried(&self, figures: &mut [Figure], held: &Tuning, field: &str, value: Value, pairs: usize, apart: bool) -> Tried {
        let with = held.with_named(field, value).unwrap();
        let logs: Vec<f64> = figures.iter_mut().map(|figure| self.read(figure, held, &with, pairs, apart)).collect();
        let (worst, best) = (logs.iter().cloned().fold(f64::MIN, f64::max), logs.iter().cloned().fold(f64::MAX, f64::min));
        Tried { value, mean: logs.iter().sum::<f64>() / logs.len() as f64, worst, best }
    }

    // One field: each value against the one the tuning holds, over the figures. The value that
    // loses the least takes the field if it beats what was there by more than the tie band.
    //
    // `apart` is for a field that says how a call on the pool is cut: a figure's reading is
    // then the worse of two, the calls back to back and the calls with the caller's own work
    // between them, and a value that leaves any figure slower by that reading does not take
    // the field. A finer cut keeps the pool's threads awake through a call, which a tight
    // loop reads as a gain and a caller with work of its own between calls pays for in
    // wakes; back to back alone, the cuts came out finer than either gains by.
    fn sweep(&self, tuning: &mut Tuning, field: &str, values: &[Value], figures: Vec<Option<Figure>>, apart: bool) {
        let mut figures: Vec<Figure> = figures.into_iter().flatten().collect();
        let held = tuning.named(field).unwrap();
        let mut values: Vec<Value> = values.iter().map(|&v| tuning.with_named(field, v).unwrap().named(field).unwrap()).collect();
        values.sort_unstable_by_key(|&value| rank(value));
        values.dedup();
        values.retain(|&v| v != held);
        if figures.is_empty() || values.is_empty() {
            println!("{field:<16} {} (not measured here: nothing to time it by)", show(held));
            return;
        }
        for figure in &mut figures {
            figure.calibrate(tuning, self.millis);
        }
        // What the figures read against themselves is how far a ratio can be from one for no
        // reason: the median of them, and a value must clear twice that.
        let mut selves: Vec<f64> = figures.iter_mut().map(|figure| self.read(figure, tuning, tuning, self.pairs, apart).abs()).collect();
        selves.sort_by(f64::total_cmp);
        let noise = selves[selves.len() / 2];
        let band = self.tie.max(2.0 * noise);
        // Each value: its ratio to what is held at each figure, as logarithms.
        let tried: Vec<Tried> = values.iter().map(|&value| self.tried(&mut figures, tuning, field, value, self.pairs, apart)).collect();
        // A value wins by being faster over all the sizes by the band, or, where it moves only
        // some of them (a threshold leaves every size under it as it was), by being faster at
        // one by the band and slower at none by it. The least mean of those takes the field,
        // and of means that close the value nearest the one held. On the worse of two
        // readings no figure may be slower than it was: by `SLACK` bands, which is what the
        // worse of two noisy readings of several figures comes to with nothing changed.
        let slack = if apart { SLACK * band } else { f64::INFINITY };
        let wins = |t: &Tried| t.worst <= slack && (t.mean <= -band || (t.mean < 0.0 && t.best <= -band && t.worst <= band));
        let least = tried.iter().filter(|t| wins(t)).map(|t| t.mean).fold(f64::MAX, f64::min);
        let place = |value: Value| values.iter().filter(|&&other| (rank(other) < rank(value)) != (rank(other) < rank(held))).count();
        let won = tried.iter().filter(|t| wins(t) && t.mean <= least + 0.005).map(|t| t.value).min_by_key(|&value| place(value));
        // A pool's figures move by more than the band now and then for no reason, and with
        // several values at several sizes one of them will: the winner is measured again, on
        // twice the pairs, and must win again.
        let (mut chosen, mut why) = (held, "kept".to_string());
        if let Some(value) = won {
            let again = self.tried(&mut figures, tuning, field, value, 2 * self.pairs, apart);
            if wins(&again) {
                (chosen, why) = (value, format!("was {}", show(held)));
            } else {
                why = format!("kept: {} won once and not again, {:+.1}% over the sizes", show(value), pct(again.mean));
            }
        }
        let how = if apart { "; a figure's reading is the worse of back to back and apart" } else { "" };
        println!("{field:<16} {} ({why}; the figures against themselves read {:.1}%, so a value must clear {:.1}%{how})", show(chosen), pct(noise), pct(band));
        println!("    over: {}", figures.iter().map(|figure| figure.name.as_str()).collect::<Vec<_>>().join("; "));
        for t in tried {
            println!("    {:>12}: {:+6.1}% over the sizes, {:+6.1}% at the best, {:+6.1}% at the worst", show(t.value), pct(t.mean), pct(t.best), pct(t.worst));
        }
        *tuning = tuning.with_named(field, chosen).unwrap();
    }

    // A threshold is settled a size at a time. Each step of the ladder is the work of one
    // size (every kind the field touches there: both tiers' convolutions and a product) and
    // the field's value that opens it from that size and from nothing smaller. The work is
    // timed with the field there against the field shut (`None`), every other field
    // where the tuning has it, and a step's reading is the mean of its work's.
    //
    // With the field at a step, that step and every one above it are open, so what the field
    // is worth there is the sum of their readings. **The field goes where that sum is least**:
    // to the highest step within the tie band of the least, among steps where opening wins by
    // `win` (the band, for a pool's floors), and above every step where any work is slower
    // than with the field shut by the band. So a small loss further up is weighed against
    // what the rest gains, but nothing the field opens read slower than without it. Where no
    // sum wins by the band the field stays shut.
    //
    // `apart` takes each reading twice, the calls back to back and the calls with the
    // caller's own work between them, and keeps the worse: what a threshold must hold under
    // if it says whether a call wakes a pool. There the field also stays above every step
    // at which any work's worse reading is no gain at all: a tie after this pause is a loss
    // after a longer one.
    //
    // The steps are taken from the top down, to two running that lose outright (under them a
    // split only costs more). A reading near a line is taken again on twice the pairs. A
    // step's work is made when it is reached and dropped after it, so the ladder can go as
    // far as one step's memory does.
    //
    // (A sweep of values over a few sizes does not do for these. It cannot tell two values
    // apart that have no size between them, and it took the lower: a convolution of 8,192
    // points at 1.8 times its time on one thread.)
    fn threshold(&self, tuning: &mut Tuning, field: &str, win: f64, apart: bool, ladder: Vec<(usize, Step<'_>)>) {
        let held = tuning.named(field).unwrap();
        let shut = tuning.with_named(field, None).unwrap();
        // From the top step down: the field's value there, each piece of work's reading
        // against the field shut (the worse of them) with what each way of calling read,
        // and the mean of those readings.
        type Read = (Value, Vec<(f64, String)>, f64);
        let mut steps: Vec<Read> = Vec::new();
        let mut lost = 0;
        for (opens, figures) in ladder.into_iter().rev() {
            let mut figures = figures();
            if figures.is_empty() {
                continue;
            }
            let open = tuning.with_named(field, Some(opens)).unwrap();
            let reads: Vec<(f64, String)> = figures
                .iter_mut()
                .map(|figure| {
                    figure.calibrate(&shut, self.millis);
                    // The open side's tables, before anything is timed.
                    figure.run(&open);
                    let each: Vec<f64> = self
                        .pauses(apart)
                        .map(|pause| {
                            let read = figure.ratio(&shut, &open, self.pairs, pause).ln();
                            if read.abs() < 3.0 * self.tie { figure.ratio(&shut, &open, 2 * self.pairs, pause).ln() } else { read }
                        })
                        .collect();
                    let shown = if apart { format!("{:+6.1}% and apart {:+6.1}% {}", pct(each[0]), pct(each[1]), figure.name) } else { format!("{:+6.1}% {}", pct(each[0]), figure.name) };
                    (each.iter().cloned().fold(f64::MIN, f64::max), shown)
                })
                .collect();
            let mean = reads.iter().map(|&(read, _)| read).sum::<f64>() / reads.len() as f64;
            steps.push((open.named(field).unwrap(), reads, mean));
            lost = if mean >= 3.0 * self.tie { lost + 1 } else { 0 };
            if lost == 2 {
                break;
            }
        }
        if steps.is_empty() {
            println!("{field:<16} {} (not measured here: nothing to time it by)", show(held));
            return;
        }
        // What the field is worth at each step: the readings from the top down to it.
        let sums: Vec<f64> = steps.iter().scan(0.0, |sum, &(.., mean)| Some({ *sum += mean; *sum })).collect();
        // The field stays above the first step, from the top, where any work is slower than
        // with it shut by the band, and opens from a step that wins by it.
        let slow = if apart { 0.0 } else { self.tie };
        let limit = steps.iter().position(|(_, reads, _)| reads.iter().any(|&(read, _)| read >= slow)).unwrap_or(steps.len());
        let fits = |at: &usize| steps[*at].2 <= -win;
        let least = (0..limit).filter(fits).map(|at| sums[at]).fold(f64::INFINITY, f64::min);
        let at = (0..limit).filter(fits).find(|&at| least <= -self.tie && sums[at] <= least + self.tie);
        let chosen = at.and_then(|at| steps[at].0);
        let why = if chosen != held { format!("was {}", show(held)) } else { "kept".to_string() };
        println!("{field:<16} {} ({why}; open against shut a step{}: the field goes where the steps from the top down to it gain the most)", show(chosen), if apart { ", calls back to back and apart, the worse of which counts" } else { "" });
        for (k, (opens, reads, _)) in steps.iter().enumerate() {
            let each: Vec<&str> = reads.iter().map(|(_, shown)| shown.as_str()).collect();
            let mark = if Some(k) == at { "   <- the field" } else { "" };
            println!("    {:>12}: {}   (to here {:+.1}%){mark}", show(*opens), each.join(", "), sums[k] * 100.0);
        }
        *tuning = tuning.with_named(field, chosen).unwrap();
    }

    // Two tunings over a spread of work: what `b` takes of what `a` does, by the measure the
    // fields are settled by (the mean of a sample's runs, the median of pairs taken in turn).
    fn compare(&self, a: &Tuning, b: &Tuning, pause: Duration, work: &[String], (from, to): (usize, usize)) {
        let how = if pause.is_zero() { "calls back to back".to_string() } else { format!("{} us of the caller's own work before each call", pause.as_micros()) };
        println!("\n-- {} threads, {how}: B's time over A's\n   A: {a:?}\n   B: {b:?}", rayon::current_num_threads());
        // Each kind of work the spread can hold: its sizes (points, and limbs an operand for
        // a product) and what is timed at one of them. A transform counts its points once
        // and a square twice, and each tier has its floor, so the sizes are thick about where
        // a row begins to use the pool for that kind; a reordering's count is a part of its
        // points, so its sizes go further up.
        type Makes = fn(usize, usize) -> Vec<Option<Figure>>;
        const TRANSFORMS: &[usize] = &[1 << 13, 7 << 11, 15 << 10, 1 << 14, 9 << 11, 5 << 12, 3 << 13, 7 << 12, 15 << 11, 1 << 15, 9 << 12, 5 << 13, 3 << 14, 7 << 13, 15 << 12, 1 << 16, 9 << 13, 5 << 14, 3 << 15, 1 << 17, 1 << 18, 1 << 20, 1 << 22];
        const TERMS: &[usize] = &[1 << 12, 1 << 13, 3 << 12, 1 << 14, 3 << 13, 1 << 15, 3 << 14, 1 << 16, 3 << 15, 1 << 17, 1 << 18, 1 << 20];
        const UNBALANCED_SHORTS: &[usize] = &[256, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18];
        let kinds: [(&str, &[usize], Makes); 9] = [
            ("conv", &[1 << 10, 1 << 12, 9 << 9, 5 << 10, 3 << 11, 7 << 10, 1 << 13, 9 << 10, 5 << 11, 3 << 12, 7 << 11, 15 << 10, 1 << 14, 5 << 12, 3 << 13, 7 << 12, 15 << 11, 1 << 15, 3 << 14, 1 << 16, 1 << 17, 1 << 18, 15 << 16, 1 << 20], |n, _| vec![Figure::conv32(n), Figure::conv64(n)]),
            ("product", &[128, 512, 2048, 8192, 32768, 131072, 1 << 20], |l, max| vec![Figure::product(l, max)]),
            ("unbalanced", UNBALANCED_SHORTS, |_, _| Vec::new()),
            ("transform", TRANSFORMS, |n, _| vec![Figure::ntt32(n, false), Figure::ntt64(n, false)]),
            ("back", TRANSFORMS, |n, _| vec![Figure::ntt32(n, true), Figure::ntt64(n, true)]),
            ("square", &[1 << 12, 15 << 9, 1 << 13, 9 << 10, 3 << 12, 7 << 11, 15 << 10, 1 << 14, 9 << 11, 5 << 12, 3 << 13, 1 << 15, 9 << 12, 5 << 13, 3 << 14, 1 << 16, 1 << 18, 1 << 20], |n, _| vec![Figure::sqr32(n), Figure::sqr64(n)]),
            ("order", &[1 << 13, 1 << 14, 15 << 11, 1 << 15, 9 << 12, 5 << 13, 3 << 14, 7 << 13, 15 << 12, 1 << 16, 9 << 13, 5 << 14, 3 << 15, 1 << 17, 9 << 14, 5 << 15, 3 << 16, 15 << 14, 1 << 18, 3 << 17, 1 << 19, 1 << 20, 1 << 22], |n, _| vec![Figure::order32(n), Figure::order(n)]),
            ("spectrum", TERMS, |n, _| vec![Figure::term(n, false), Figure::term(n, true)]),
            ("tables", &[1 << 12, 1 << 13, 1 << 14, 3 << 13, 1 << 15, 3 << 14, 1 << 16, 3 << 15, 15 << 13, 1 << 17, 3 << 16, 1 << 18, 15 << 15, 1 << 19, 1 << 20, 15 << 17, 1 << 22], |n, _| vec![Figure::tables(n, false), Figure::tables(n, true)]),
        ];
        if let Some(name) = work.iter().find(|name| kinds.iter().all(|(kind, ..)| kind != name)) {
            panic!("--work takes {}, not {name:?}", kinds.map(|(kind, ..)| kind).join(","));
        }
        for (kind, sizes, makes) in kinds.iter().filter(|(kind, ..)| work.iter().any(|name| name == kind)) {
            // The sizes asked for (`--sizes`). A figure is made when it is timed and dropped
            // after, so only its own operands are in memory beside what is being measured.
            if *kind == "unbalanced" {
                for &s in *sizes {
                    for ratio in [3usize, 4, 5, 6, 8, 12, 16, 32, 64] {
                        let l = ratio * s;
                        if !(from..=to).contains(&l) {
                            continue;
                        }
                        if let Some(mut figure) = Figure::unbalanced_product(l, s, self.max_limbs) {
                            figure.calibrate(a, self.millis);
                            figure.run(b);
                            let (ratio, took) = figure.timed(a, b, 2 * self.pairs, pause);
                            let says = if ratio >= 1.0 { format!("{:.1}% slower", (ratio - 1.0) * 100.0) } else { format!("{:.3}x faster", 1.0 / ratio) };
                            println!("    {:<44} {ratio:.3}  {says}  ({:.1} us under A)", figure.name, took / 1e3);
                        }
                    }
                }
                continue;
            }
            for &n in sizes.iter().filter(|n| (from..=to).contains(n)) {
                for mut figure in makes(n, self.max_limbs).into_iter().flatten() {
                    figure.calibrate(a, self.millis);
                    figure.run(b);
                    let (ratio, took) = figure.timed(a, b, 2 * self.pairs, pause);
                    let says = if ratio >= 1.0 { format!("{:.1}% slower", (ratio - 1.0) * 100.0) } else { format!("{:.3}x faster", 1.0 / ratio) };
                    println!("    {:<44} {ratio:.3}  {says}  ({:.1} us under A)", figure.name, took / 1e3);
                }
            }
        }
    }

    // The fields no pool changes: the sizes the kernels go by, on one thread.
    fn sizes(&self, t: &mut Tuning) {
        println!("\n-- sizes (one thread)");
        let p2 = |logs: &[u32]| logs.iter().map(|&k| 1usize << k).collect::<Vec<_>>();
        let tops: Vec<Value> = some(&[2, 64, 128, 256, 512, 1024, 2048]).into_iter().chain([None]).collect();
        self.sweep(t, "load_top_from", &tops, p2(&[6, 7, 8, 9, 10, 11, 12]).into_iter().map(Figure::conv32).collect(), false);
        // A reordering asks ahead only past 8 MB.
        let orders = p2(&[20, 22, 24]).into_iter().flat_map(|n| [Figure::order32(n), Figure::order(n)]).collect();
        self.sweep(t, "line", &some(&[32, 64, 128, 256]), orders, false);
    }

    // How a load or a pointwise product is cut for this pool (`cut_light`; the other passes' cuts
    // measured the same on every machine timed and are the crate's). It is swept over the work it
    // touches **from the row's floor up**: a cut is first reached there, and just over the floor is
    // where a pass is short enough for the cut to say whether it is cut at all. And on the worse
    // of two readings (`sweep`'s `apart`), from this thread, as the floor itself is. Squares are
    // among its work: a square has no second forward transform to keep the pool busy around its
    // load.
    //
    // (The cuts were first settled on convolutions from 65,536 points, back to back. On four
    // threads that left a load and a pointwise product whole under 65,536 points, where a
    // square took 0.78 of its time on one thread and 0.37 at 65,536.)
    fn cuts(&self, t: &mut Tuning) {
        println!("\n-- cuts ({} threads)", rayon::current_num_threads());
        let Some(floor) = t.pool_from() else {
            println!("    not measured: no call uses this pool, so no pass is cut on it");
            return;
        };
        let at = |odd: usize, points: usize| (0..usize::BITS).map(|k| odd << k).find(|&n| n >= points).unwrap_or(odd << 22);
        let (conv, square) = (floor.div_ceil(3), floor.div_ceil(2));
        let floor64 = t.pool_from64().unwrap_or(floor);
        let (conv64, square64) = (floor64.div_ceil(3), floor64.div_ceil(2));
        let (least, count) = ([1 << 10, 1 << 12, 1 << 13, 1 << 14, 1 << 15, 1 << 16, 1 << 17], [1, 2, 4, 8, 16]);
        let convs = [at(1, conv), at(1, conv) << 1, at(1, conv) << 2, 1 << 18, 1 << 20, 1 << 22];
        let light = || -> Vec<Option<Figure>> {
            let wide = [at(1, conv64), at(1, conv64) << 1, at(1, conv64) << 2, 1 << 20].map(Figure::conv64);
            let squares = [at(1, square), at(3, square), at(1, square) << 1, at(1, square) << 2].map(Figure::sqr32).into_iter().chain([at(1, square64), at(1, square64) << 1].map(Figure::sqr64));
            convs.map(Figure::conv32).into_iter().chain(wide).chain(squares).collect()
        };
        self.sweep(t, "cut_light.least", &some(&least), light(), true);
        self.sweep(t, "cut_light.count", &some(&count), light(), true);
    }

    // How small a block of a transform on this pool is still split (`split_from`): a stage's
    // sub-transforms and the core's quarters go by the one number. It is a sweep, of powers
    // of two, over calls large enough to be on the pool whatever `pool_from` comes to: a
    // large transform has blocks of every size under it, so every value moves every figure,
    // which is what a sweep needs and a threshold for whole calls does not give it.
    //
    // (It was first settled a size at a time, as `pool_from` is: a convolution of the size
    // with its transforms split once against whole. That reads what a split is worth to a
    // call of that size and not to a block of a larger one, and on eight threads of which
    // four are slow it put the field at 73,728 points where 16,384 is 5 to 30% faster from
    // 49,152 points up: four quarters wait on the slowest core, and sixty-four do not.)
    fn split(&self, t: &mut Tuning) {
        println!("\n-- how small a block of a transform is split ({} threads)", rayon::current_num_threads());
        // Its figures are of both tiers, so both floors are opened for it.
        let (floor, floor64) = (t.pool_from(), t.pool_from64());
        *t = t.with_pool_from(Some(0)).with_pool_from64(Some(0));
        let values: Vec<Value> = (9..=17).map(|k| Some(1usize << k)).chain([None]).collect();
        let convs = [1usize << 15, 1 << 16, 1 << 17, 1 << 18, 15 << 14, 1 << 20];
        let figures = convs.iter().map(|&n| Figure::conv32(n)).chain([1usize << 15, 1 << 16, 1 << 18].iter().map(|&n| Figure::conv64(n)));
        let figures = figures.chain([8192usize, 32768].iter().map(|&l| Figure::product(l, self.max_limbs))).collect();
        self.sweep(t, "split_from", &values, figures, false);
        *t = t.with_pool_from(floor).with_pool_from64(floor64);
    }

    // The work from which a call uses this pool at all, from this thread, which is not the
    // pool's: a call over it is taken there whole. Each tier has its floor, since a 60-bit
    // point is three times the work of a 30-bit one and what that is worth on a pool
    // depends on the pool. A step of `pool_from` is a convolution of n points on the pool's
    // tier (three transforms: 3 n of work) and a product whose convolutions come to n
    // points between them; a step of `pool_from64` is the 60-bit tier's convolution of n
    // points, and its square and a caller's transform of the same work where those are
    // sizes. Each with the field at 3 n against the field shut, which is the call on one
    // thread, read with the calls back to back and with the caller's own work between
    // them, and the worse counts (`threshold`).
    fn floor(&self, t: &mut Tuning) {
        println!("\n-- the work a call uses the pool from, from a thread outside it ({} threads)", rayon::current_num_threads());
        let max = self.max_limbs;
        let work = move |n: usize| Figure::conv32(n).into_iter().chain(product_of(n, max)).collect::<Vec<_>>();
        self.threshold(t, "pool_from", self.tie, true, ladder(sizes(&NTT_ODD_PARTS, 9, 19), |n| 3 * n, work));
    }

    fn floor64(&self, t: &mut Tuning) {
        println!("\n-- the work a call of the 60-bit tier uses the pool from, from a thread outside it ({} threads)", rayon::current_num_threads());
        // A square and a transform of the same count, where those are sizes (the ladder's
        // are all even).
        let work = |n: usize| Figure::conv64(n).into_iter().chain(Figure::sqr64(3 * n / 2)).chain(Figure::ntt64(3 * n, false)).collect::<Vec<_>>();
        self.threshold(t, "pool_from64", self.tie, true, ladder(sizes(&NTT_ODD_PARTS64, 9, 19), |n| 3 * n, work));
    }

    // A threshold on products of operands of 2^k and 3 2^(k - 1) limbs from 2^`from` (both counts
    // of layers on the 60-bit side), the field taking a product only where it is the faster by five
    // percent, not by the tie band: from each of those products up, or from none of them.
    fn products_threshold(&self, t: &mut Tuning, field: &str, from: u32) {
        let max = self.max_limbs;
        let limbs: Vec<usize> = (from..=23).flat_map(|k| [1usize << k, 3 << (k - 1)]).filter(|&l| l <= max).collect();
        self.threshold(t, field, 2.5 * self.tie, false, ladder(limbs, |l| 2 * l - 1, move |l| Figure::product(l, max).into_iter().collect()));
    }

    // Where unbalanced products switch to 1D overlap-add chunking (`chunk_from`).
    fn chunk(&self, t: &mut Tuning) {
        println!("\n-- unbalanced product chunking ({} threads)", rayon::current_num_threads());
        let max = self.max_limbs;
        let shapes: Vec<(usize, usize)> = [
            (2048, 256),
            (4096, 512),
            (8192, 1024),
            (16384, 1024),
            (32768, 4096),
            (65536, 4096),
            (131072, 16384),
            (262144, 16384),
            (1048576, 65536),
        ]
        .into_iter()
        .filter(|&(l, _)| l <= max)
        .collect();
        let steps: Vec<(usize, Step<'_>)> = shapes
            .into_iter()
            .map(|(l, s)| {
                let opens = l + s - 1;
                (opens, Box::new(move || Figure::unbalanced_product(l, s, max).into_iter().collect()) as Step)
            })
            .collect();
        self.threshold(t, "chunk_from", self.tie, false, steps);
    }

    // Where a product changes tier, and whether the 60-bit core's passes go two a trip.
    fn tiers(&self, t: &mut Tuning) {
        println!("\n-- tiers ({} threads)", rayon::current_num_threads());
        // The 60-bit tier's tables are twice the pool's, so it takes a product only where it
        // is clearly the faster: by five percent, not by the tie band.
        self.products_threshold(t, "wide", 17);
        if rayon::current_num_threads() > 1 {
            let words: Vec<usize> = (20..=24).map(|k| 1usize << k).filter(|&n| n / 2 <= 2 * self.max_limbs).collect();
            let trips: Vec<Value> = some(&[1 << 18, 1 << 20, 1 << 22, 1 << 24]).into_iter().chain([None]).collect();
            self.sweep(t, "trip", &trips, words.into_iter().map(Figure::conv64).collect(), false);
        }
    }

    // The GPU (built with the `wgpu` feature): the 30-bit tier's workgroup and how the 60-bit tier
    // holds a word, on products sent there (the rest of each tier's shape measured the same on every
    // GPU timed and is the crate's), where the device changes tier, and the product from which the
    // device is the faster beside this pool. No preset sends a product to the device (the caller
    // opts in), so the crossover is printed for a caller to pass and the row keeps the field shut.
    #[cfg(feature = "wgpu")]
    fn device(&self, t: &mut Tuning) {
        let Some(name) = bigbits_ntt::dev::gpu_adapter() else {
            println!("\n-- the GPU: there is none here, so nothing to measure");
            return;
        };
        println!("\n-- the GPU, {name}, against {} threads", rayon::current_num_threads());
        let max = self.max_limbs;
        let large = || [1usize << 16, 1 << 18, 1 << 20].into_iter().map(|l| Figure::product(l, max)).collect::<Vec<_>>();
        let mut on = t.with_device_from(Some(0));
        self.sweep(&mut on, "device_group", &some(&[64, 128, 256]), large(), false);
        *t = t.with_device_group(on.device_group());
        // The 60-bit tier's word, on products every one of which it takes and of the sizes it is
        // the device's for; then the product from which it is the faster of the device's two tiers.
        let large64 = || [1usize << 18, 1 << 20, 1 << 21, 1 << 22].into_iter().map(|l| Figure::product(l, max)).collect::<Vec<_>>();
        let mut wide = t.with_device_from(Some(0)).with_device_wide(Some(0));
        self.sweep(&mut wide, "device_native64", &some(&[0, 1]), large64(), false);
        *t = t.with_device_native64(wide.device_native64());
        let mut tiers = t.with_device_from(Some(0));
        self.products_threshold(&mut tiers, "device_wide", 12);
        *t = t.with_device_wide(tiers.device_wide());
        let mut crossing = *t;
        // Its buffers and tables are memory beside the host's, so by five percent, as `wide`.
        self.products_threshold(&mut crossing, "device_from", 12);
        println!("    no row takes it: a caller opts in with `.with_device_from({})`", source(&crossing, "device_from"));
    }
}

// By how many tie bands a figure may read slower, on the worse of two readings, under a value
// that takes a field.
const SLACK: f64 = 2.5;

// The fields no pool changes, which `sizes` measures on one thread.
const SIZES: [&str; 2] = ["load_top_from", "line"];

fn show(value: Value) -> String {
    match value {
        None => "never".to_string(),
        Some(v) if v >= 1 << 10 && v.is_power_of_two() => format!("2^{}", v.trailing_zeros()),
        Some(v) => v.to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|arg| arg == name);
    let value = |name: &str| args.iter().position(|arg| arg == name).and_then(|at| args.get(at + 1)).cloned();
    if flag("--help") || flag("-h") {
        println!("tune [--all] [--only sizes,cuts,pool,pool64,tiers,chunk,device] [--threads 1,2,4,8] [--thorough] [--rows] [--max-limbs N] [--pause MICROSECONDS]");
        println!("tune --compare A B [--threads 8] [--inside] [--pause MICROSECONDS] [--work conv,product,unbalanced,transform,back,square,order,spectrum,tables] [--sizes LEAST,MOST]    two tunings, each a list name=value,.. set on the pool's preset (\"\" for the preset; `never` for a field that is off)");
        return;
    }
    let only: Vec<String> = match value("--only") {
        Some(list) => list.split(',').map(str::to_string).collect(),
        None if flag("--all") => ["sizes", "cuts", "pool", "tiers"].map(str::to_string).to_vec(),
        None => ["pool", "tiers"].map(str::to_string).to_vec(),
    };
    let thorough = flag("--thorough");
    let tuner = Tuner {
        pairs: if thorough { 9 } else { 5 },
        millis: if thorough { 40.0 } else { 15.0 },
        tie: 0.02,
        max_limbs: value("--max-limbs").map_or(1 << 21, |n| n.parse().expect("--max-limbs takes a number")),
        pause: Duration::from_micros(value("--pause").map_or(200, |us| us.parse().expect("--pause takes microseconds"))),
    };
    let wants = |section: &str| only.iter().any(|name| name == section);

    // One pool's fields, in a process whose global pool is that pool: `--pool` is how this
    // program calls itself, with the tuning to start from.
    if let Some(count) = value("--pool") {
        let count: usize = count.parse().expect("--pool takes a number");
        rayon::ThreadPoolBuilder::new().num_threads(count).build_global().expect("the global pool is this process's to build");
        let mut tuning = set(Tuning::preset(count), &value("--from").unwrap_or_default());
        if let Some(at) = args.iter().position(|arg| arg == "--compare") {
            let side = |k: usize| set(Tuning::preset(count), args.get(at + k).map_or("", |list| list.as_str()));
            let (a, b) = (side(1), side(2));
            // Back to back unless a pause is asked for.
            let pause = if flag("--pause") { tuner.pause } else { Duration::ZERO };
            let work: Vec<String> = value("--work").unwrap_or("conv,product".to_string()).split(',').map(str::to_string).collect();
            let sizes = value("--sizes").map_or((0, usize::MAX), |range| {
                let (least, most) = range.split_once(',').expect("--sizes takes LEAST,MOST");
                (least.parse().expect("a size"), most.parse().expect("a size"))
            });
            let compare = || tuner.compare(&a, &b, pause, &work, sizes);
            if flag("--inside") { rayon::scope(|_| compare()) } else { compare() }
            return;
        }
        // How small a block is split, the work a call uses the pool from, how a pass is cut
        // under them, and the two once more under those cuts: all from this thread, which
        // is not the pool's, as a caller's is.
        let pool = |tuning: &mut Tuning| {
            tuner.split(tuning);
            tuner.floor(tuning);
            tuner.floor64(tuning);
        };
        if count > 1 && wants("pool") {
            pool(&mut tuning);
        }
        // The 60-bit tier's floor alone.
        if count > 1 && wants("pool64") && !wants("pool") {
            tuner.floor64(&mut tuning);
        }
        if count > 1 && wants("cuts") {
            tuner.cuts(&mut tuning);
            if wants("pool") {
                pool(&mut tuning);
            }
        }
        if wants("tiers") {
            tuner.tiers(&mut tuning);
        }
        if wants("chunk") {
            tuner.chunk(&mut tuning);
        }
        if wants("device") {
            #[cfg(feature = "wgpu")]
            tuner.device(&mut tuning);
            #[cfg(not(feature = "wgpu"))]
            println!("\n-- the GPU: built without the `wgpu` feature, so nothing to measure");
        }
        println!("{ROW}{}", fields(&tuning));
        return;
    }

    let threads: Vec<usize> = match value("--threads") {
        Some(list) => list.split(',').map(|t| t.parse().expect("--threads takes numbers")).collect(),
        None => vec![rayon::current_num_threads()],
    };
    println!("tuning {only:?} for pools of {threads:?} threads; a value takes a field at {:.0}% or more", tuner.tie * 100.0);

    // The sizes first, on one thread (the one-thread preset never uses a pool): every
    // pool's row starts from them.
    let mut base = Tuning::preset(1);
    if wants("sizes") {
        tuner.sizes(&mut base);
    }
    let mut rows = Vec::new();
    for &count in &threads {
        // A pool's row: this target's preset for the width, with the sizes just measured.
        let mut start = Tuning::preset(count);
        if wants("sizes") {
            for name in SIZES {
                start = start.with_named(name, base.named(name).unwrap()).unwrap();
            }
        }
        let mut child = Command::new(std::env::current_exe().expect("this program's path"));
        child.args(["--pool", &count.to_string(), "--from", &fields(&start), "--only", &only.join(","), "--max-limbs", &tuner.max_limbs.to_string()]);
        child.args(["--inside", "--thorough"].into_iter().filter(|name| flag(name)));
        for name in ["--pause", "--work", "--sizes"] {
            if let Some(given) = value(name) {
                child.args([name, &given]);
            }
        }
        if let Some(at) = args.iter().position(|arg| arg == "--compare") {
            child.arg("--compare").args(args.iter().skip(at + 1).take(2));
        }
        let mut child = child.stdout(Stdio::piped()).spawn().expect("this program, for one pool");
        let mut tuning = None;
        for line in BufReader::new(child.stdout.take().unwrap()).lines() {
            let line = line.expect("the pool's output");
            match line.strip_prefix(ROW) {
                Some(row) => tuning = Some(set(Tuning::preset(count), row)),
                None => println!("{line}"),
            }
        }
        assert!(child.wait().expect("the pool's process").success(), "tuning a pool of {count} threads failed");
        if let Some(tuning) = tuning {
            rows.push((count, tuning));
        }
    }
    if flag("--compare") {
        return;
    }

    println!("\n-- the tunings, as the calls that make them");
    for (count, tuning) in &rows {
        println!("{count} threads:\n    {tuning:?}");
    }
    if flag("--rows") {
        // A preset's rows (`src/preset.rs`): what each differs by from `BASE` there, which is
        // the sizes with nothing of a pool or a tier.
        let base = base.with_wide(None).with_trip(None);
        println!("\n-- rows for src/preset.rs, from BASE = the sizes above, the pool unused, one tier a product and no trip");
        println!("    BASE: {base:?}");
        for (count, tuning) in &rows {
            let mut chain = String::new();
            for name in Tuning::NAMES {
                if tuning.named(name).is_some() {
                    if tuning.named(name) != base.named(name) {
                        chain += &format!(".with_{name}({})", source(tuning, name));
                    }
                } else {
                    let cut = |of: &Tuning| ["least", "count"].map(|part| of.named(&format!("{name}.{part}")).flatten().unwrap());
                    if cut(tuning) != cut(&base) {
                        let [least, count] = cut(tuning);
                        chain += &format!(".with_{name}(Cut {{ least: {}, count: {} }})", literal(least), literal(count));
                    }
                }
            }
            println!("    ({count}, BASE{chain}),");
        }
    }
}

// What a pool's process ends its output with: its tuning, every field by name.
const ROW: &str = "=row ";

// Every field of a tuning as `name=value`, a cut as its two parts.
fn fields(tuning: &Tuning) -> String {
    let mut pairs = Vec::new();
    for name in Tuning::NAMES {
        let text = |value: Value| value.map_or("never".to_string(), |number| number.to_string());
        match tuning.named(name) {
            Some(value) => pairs.push(format!("{name}={}", text(value))),
            None => {
                for part in ["least", "count"] {
                    pairs.push(format!("{name}.{part}={}", text(tuning.named(&format!("{name}.{part}")).unwrap())));
                }
            }
        }
    }
    pairs.join(",")
}

// A tuning with the fields a list of `name=value` names: a number, or `never` for a field that is
// off.
fn set(tuning: Tuning, pairs: &str) -> Tuning {
    pairs.split(',').filter(|pair| !pair.is_empty()).fold(tuning, |tuning, pair| {
        let (name, value) = pair.split_once('=').expect("name=value");
        let value = if value == "never" { None } else { Some(value.parse().expect("a number, or `never`")) };
        tuning.with_named(name, value).expect("a field of a tuning, and `never` only for one that can be off")
    })
}

// A field's value as its setter takes it: `Some(..)` or `None` where the field can be off (which
// is a field that takes `None` by name).
fn source(tuning: &Tuning, name: &str) -> String {
    let value = tuning.named(name).expect("a field of a tuning");
    match value {
        Some(number) if tuning.with_named(name, None).is_none() => literal(number),
        Some(number) => format!("Some({})", literal(number)),
        None => "None".to_string(),
    }
}

// A number as source: a power of two as a shift.
fn literal(value: usize) -> String {
    match value {
        usize::MAX => "usize::MAX".to_string(),
        v if v >= 1 << 10 && v.is_power_of_two() => format!("1 << {}", v.trailing_zeros()),
        v => v.to_string(),
    }
}
