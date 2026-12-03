//! Products and convolutions of files (the `files` feature), mapped: each file is its `u64` words,
//! little-endian. Calls take short 60-bit tables (`leaf_roots64` 0), preallocate their outputs, and
//! need the files unchanged while they run.
#[cfg(target_endian = "big")]
compile_error!("the `files` feature reads files as little-endian words, which this target's are not");
#[cfg(target_arch = "wasm32")]
compile_error!("the `files` feature maps files, which WebAssembly cannot");

use super::convolution::{Convolution, Product, Shape};
use super::size::NttError;
use super::Tuning;
use memmap2::{Mmap, MmapMut};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

struct Input {
    map: Option<Mmap>,
}

impl Input {
    fn open(path: &Path) -> io::Result<Input> {
        let file = File::open(path)?;
        let bytes = file.metadata()?.len();
        if bytes % 8 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: {bytes} bytes is not a whole number of words", path.display())));
        }
        if bytes == 0 {
            return Ok(Input { map: None });
        }
        // SAFETY: the caller does not change the file during the call.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Input { map: Some(map) })
    }

    fn words(&self) -> &[u64] {
        match &self.map {
            Some(map) => {
                // SAFETY: any bytes are a word; a map is page-aligned.
                let (head, words, tail) = unsafe { map.align_to::<u64>() };
                assert!(head.is_empty() && tail.is_empty());
                words
            }
            None => &[],
        }
    }
}

// A file made at its length and mapped: an output kept on success, or a scratch file always removed.
struct Output {
    path: PathBuf,
    map: Option<MmapMut>,
    keep: bool,
}

impl Output {
    fn create(path: &Path, words: usize) -> io::Result<Output> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
        Output::sized(path, file, words)
    }

    fn scratch(path: &Path, words: usize) -> io::Result<Output> {
        let file = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
        Output::sized(path, file, words)
    }

    fn sized(path: &Path, file: File, words: usize) -> io::Result<Output> {
        // Removed if anything fails before it is mapped.
        let mut made = Output { path: path.to_path_buf(), map: None, keep: false };
        let bytes = (words as u64).checked_mul(8).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a file of more bytes than there are"))?;
        reserve(&file, bytes)?;
        if words > 0 {
            // SAFETY: made here, written only by this call.
            made.map = Some(unsafe { MmapMut::map_mut(&file)? });
        }
        Ok(made)
    }

    fn words(&mut self) -> &mut [u64] {
        match &mut self.map {
            Some(map) => {
                let (head, words, tail) = unsafe { map.align_to_mut::<u64>() };
                assert!(head.is_empty() && tail.is_empty());
                words
            }
            None => &mut [],
        }
    }

    fn done(mut self) -> io::Result<()> {
        if let Some(map) = &self.map {
            map.flush()?;
        }
        self.keep = true;
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.map = None;
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// Reserve the file's bytes now, so a full disk is an error here.
#[cfg(target_vendor = "apple")]
fn reserve(file: &File, bytes: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    if bytes > 0 {
        let mut store = libc::fstore_t {
            fst_flags: libc::F_ALLOCATEALL,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: bytes as libc::off_t,
            fst_bytesalloc: 0,
        };
        // SAFETY: a file this process opened.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) } == -1 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOSPC) {
                return Err(err);
            }
        }
    }
    file.set_len(bytes)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn reserve(file: &File, bytes: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    if bytes > 0 {
        let err = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, bytes as libc::off_t) };
        if err == libc::ENOSPC {
            return Err(io::Error::from_raw_os_error(err));
        }
    }
    file.set_len(bytes)
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn reserve(file: &File, bytes: u64) -> io::Result<()> {
    file.set_len(bytes)
}

// The file a path names, or where it would be made.
fn place(path: &Path) -> PathBuf {
    if let Ok(found) = std::fs::canonicalize(path) {
        return found;
    }
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
    match (std::fs::canonicalize(parent), path.file_name()) {
        (Ok(dir), Some(name)) => dir.join(name),
        _ => path.to_path_buf(),
    }
}

// Every written file is distinct from the others and from the inputs.
fn apart(written: &[&Path], read: &[&Path]) -> io::Result<()> {
    let places: Vec<PathBuf> = written.iter().map(|path| place(path)).collect();
    for (i, w) in places.iter().enumerate() {
        let clash = places[..i].contains(w) || read.iter().any(|r| place(r) == *w);
        if clash {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is written by the call and is another of its files", w.display())));
        }
    }
    Ok(())
}

fn mismatch(what: String) -> NttError {
    NttError::Io(io::Error::new(io::ErrorKind::InvalidInput, what))
}

impl Product<'static> {
    /// The product of the integers in files `a` and `b` into file `out`, as [`mul`](Self::mul)
    /// leaves it: `a`'s and `b`'s words long in all. `scratch` is a file this makes (it must not be
    /// there) and removes. Built with the `files` feature.
    ///
    /// ```no_run
    /// use bigbits_ntt::{Product, Tuning};
    /// use std::path::Path;
    ///
    /// let dir = Path::new("/big/disk");
    /// Product::mul_files(&dir.join("a"), &dir.join("b"), &dir.join("ab"), &dir.join("scratch"), &Tuning::default())?;
    /// # Ok::<(), bigbits_ntt::NttError>(())
    /// ```
    pub fn mul_files(a: &Path, b: &Path, out: &Path, scratch: &Path, tuning: &Tuning) -> Result<(), NttError> {
        apart(&[out, scratch], &[a, b])?;
        let (a, b) = (Input::open(a)?, Input::open(b)?);
        let product = Product::new(a.words().len(), b.words().len(), &tuning.with_leaf_roots64(Some(0)))?;
        let mut work = Output::scratch(scratch, product.scratch_len())?;
        let mut limbs = Output::create(out, product.out_len())?;
        product.mul(a.words(), b.words(), limbs.words(), work.words());
        Ok(limbs.done()?)
    }

    /// The square of the integer in file `a` into file `out`, as [`mul_files`](Self::mul_files).
    pub fn sqr_files(a: &Path, out: &Path, scratch: &Path, tuning: &Tuning) -> Result<(), NttError> {
        apart(&[out, scratch], &[a])?;
        let a = Input::open(a)?;
        let len = a.words().len();
        let product = Product::new(len, len, &tuning.with_leaf_roots64(Some(0)))?;
        let mut work = Output::scratch(scratch, product.scratch_len())?;
        let mut limbs = Output::create(out, product.out_len())?;
        product.sqr(a.words(), limbs.words(), work.words());
        Ok(limbs.done()?)
    }
}

impl Convolution<'_> {
    /// The convolution of the sequences in files `x` and `y` into file `out`: its
    /// [`len`](Self::len) words of `lo`, then of `mid`, then of `hi`. The files' lengths must be
    /// the shape's. `scratch` is a file this makes (it must not be there) and removes. Meant for the
    /// 64-bit primes, whose reach passes memory; built with the `files` feature.
    pub fn mul_files(&self, x: &Path, y: &Path, out: &Path, scratch: &Path) -> Result<(), NttError> {
        apart(&[out, scratch], &[x, y])?;
        let (x, y) = (Input::open(x)?, Input::open(y)?);
        let (lx, ly) = (x.words().len(), y.words().len());
        let fits = match self.shape() {
            Shape::Linear { a, b } => (lx, ly) == (a, b),
            Shape::Cyclic { n } => lx <= n && ly <= n,
        };
        if !fits {
            return Err(mismatch(format!("a convolution of {:?} was given files of {lx} and {ly} words", self.shape())));
        }
        self.lean().files(x.words(), Some(y.words()), out, scratch)
    }

    /// The convolution of the sequence in file `x` with itself, as [`mul_files`](Self::mul_files).
    pub fn sqr_files(&self, x: &Path, out: &Path, scratch: &Path) -> Result<(), NttError> {
        apart(&[out, scratch], &[x])?;
        let x = Input::open(x)?;
        let lx = x.words().len();
        let fits = match self.shape() {
            Shape::Linear { a, b } => (lx, lx) == (a, b),
            Shape::Cyclic { n } => lx <= n,
        };
        if !fits {
            return Err(mismatch(format!("a convolution of {:?} was given a square of a file of {lx} words", self.shape())));
        }
        self.lean().files(x.words(), None, out, scratch)
    }

    fn files(&self, x: &[u64], y: Option<&[u64]>, out: &Path, scratch: &Path) -> Result<(), NttError> {
        let len = self.len();
        let mut work = Output::scratch(scratch, self.scratch_len())?;
        let mut limbs = Output::create(out, 3 * len)?;
        let words = limbs.words();
        let (lo, rest) = words.split_at_mut(len);
        let (mid, hi) = rest.split_at_mut(len);
        match y {
            Some(y) => self.mul(x, y, lo, mid, hi, work.words())?,
            None => self.sqr(x, lo, mid, hi, work.words())?,
        }
        Ok(limbs.done()?)
    }
}
