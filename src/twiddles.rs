//! Twiddle tables: every power of a primitive root of unity for a size, and the iterators the
//! butterflies read them through.
use super::field::{add_mod, sub_mod, Montgomery, NTTPrime, P1, P2, P3};
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;
use std::thread::LocalKey;

// A shared table: a handle cloned out of the cache survives the cache growing it.
pub struct DynNTTTwidles<P: NTTPrime> {
    tw: Arc<Vec<Montgomery<P>>>,
    max_n: usize,
    n: usize,
}

impl<P: NTTPrime> Clone for DynNTTTwidles<P> {
    fn clone(&self) -> Self {
        DynNTTTwidles {
            tw: Arc::clone(&self.tw),
            max_n: self.max_n,
            n: self.n,
        }
    }
}

impl<P: NTTPrime> DynNTTTwidles<P> {
    fn build(n: usize) -> Self {
        let w = Montgomery::G.pow((P::P - 1) / (n as u64));
        let mut tw = Vec::<Montgomery<P>>::with_capacity(n);
        let mut acc = Montgomery::ONE;
        for _ in 0..n {
            tw.push(acc);
            acc *= w;
        }
        DynNTTTwidles {
            tw: Arc::new(tw),
            max_n: n,
            n: n,
        }
    }

    fn ensure(&mut self, new_n: usize) {
        if new_n > self.max_n {
            debug_assert!(new_n % self.max_n == 0);
            let growth = new_n / self.max_n;
            debug_assert!(growth.is_power_of_two());
            let mut new_tw = Vec::<Montgomery<P>>::with_capacity(new_n);
            let w = Montgomery::G.pow((P::P - 1) / (new_n as u64));
            for &tw in self.tw.iter() {
                let mut acc = tw;
                new_tw.push(acc);
                for _ in 1..growth {
                    acc *= w;
                    new_tw.push(acc);
                }
            }
            self.tw = Arc::new(new_tw);
            self.max_n = new_n;
        }
        self.n = new_n;
    }
}

// The static path's table: built for one convolution in limbs its scratch lends.
pub struct SliceNTTTwidles<'t, P: NTTPrime> {
    tw: &'t [Montgomery<P>],
}

impl<'t, P: NTTPrime> SliceNTTTwidles<'t, P> {
    // The powers of a primitive buf.len()-th root, written over all of buf.
    pub fn build(buf: &'t mut [u64]) -> Self {
        let n = buf.len();
        let tw: &mut [Montgomery<P>] = unsafe { std::mem::transmute(buf) };
        let w = Montgomery::G.pow((P::P - 1) / (n as u64));
        let mut acc = Montgomery::ONE;
        for t in tw.iter_mut() {
            *t = acc;
            acc *= w;
        }
        Self { tw }
    }
}

pub trait NTTDir {
    const INV: bool;
    fn advance(idx: usize, step: usize, len: usize) -> usize;
}

pub struct NTTForward {}

impl NTTDir for NTTForward {
    const INV: bool = false;
    fn advance(idx: usize, step: usize, len: usize) -> usize {
        add_mod(idx as u64, step as u64, len as u64) as usize
    }
}

pub struct NTTBackward {}

impl NTTDir for NTTBackward {
    const INV: bool = true;
    fn advance(idx: usize, step: usize, len: usize) -> usize {
        sub_mod(idx as u64, step as u64, len as u64) as usize
    }
}

pub struct TwiddleIter<'a, P: NTTPrime, D: NTTDir> {
    tw: &'a [Montgomery<P>],
    idx: usize,
    step: usize,
    len: usize,
    _dir: PhantomData<D>,
}

impl<'a, P: NTTPrime, D: NTTDir> Iterator for TwiddleIter<'a, P, D> {
    type Item = Montgomery<P>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        debug_assert!(self.idx < self.tw.len());
        debug_assert!(self.len <= self.tw.len());
        debug_assert!(self.step <= self.len);
        let x = unsafe { *self.tw.get_unchecked(self.idx) };
        self.idx = D::advance(self.idx, self.step, self.len);
        Some(x)
    }
}

pub trait NTTTwidles<P: NTTPrime>: Send + Sync {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R];
}

impl<P: NTTPrime> NTTTwidles<P> for SliceNTTTwidles<'_, P> {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R] {
        std::array::from_fn(|r| TwiddleIter {
            tw: self.tw,
            idx: 0,
            step: (r + 1) * stride,
            len: self.tw.len(),
            _dir: PhantomData,
        })
    }
}

impl<P: NTTPrime> NTTTwidles<P> for DynNTTTwidles<P> {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R] {
        let cache_stride = self.max_n / self.n;
        debug_assert_eq!(self.tw.len(), self.max_n);
        debug_assert_eq!(self.max_n % self.n, 0);
        std::array::from_fn(|r| {
            let step = (r + 1) * stride * cache_stride;
            debug_assert!(step <= self.max_n);
            TwiddleIter {
                tw: &self.tw,
                idx: 0,
                step,
                len: self.max_n,
                _dir: PhantomData,
            }
        })
    }
}

pub type DynNTTCache<P> = RefCell<HashMap<usize, DynNTTTwidles<P>>>;

thread_local! {
    pub static DYN_NTT_CACHE_P1: DynNTTCache<P1> = RefCell::new(HashMap::new());
    pub static DYN_NTT_CACHE_P2: DynNTTCache<P2> = RefCell::new(HashMap::new());
    pub static DYN_NTT_CACHE_P3: DynNTTCache<P3> = RefCell::new(HashMap::new());
}

// This thread's table for a transform of n points, kept by n's odd part and grown to n: a handle
// cloned out of the cache, which holds no borrow of it, as a thread blocked in a join may run
// another transform that needs the same cache.
pub fn dyn_ntt_table<P: NTTPrime>(
    cache: &'static LocalKey<DynNTTCache<P>>,
    n: usize,
) -> DynNTTTwidles<P> {
    cache.with(|cell| {
        let mut cache = cell.borrow_mut();
        let tw = cache
            .entry(n >> n.trailing_zeros())
            .or_insert_with(|| DynNTTTwidles::build(n));
        tw.ensure(n);
        tw.clone()
    })
}
