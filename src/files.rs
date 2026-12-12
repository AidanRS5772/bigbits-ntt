//! Products and convolutions of files (the `files` feature), mapped: each file is its `u64` words,
//! little-endian. Calls take short 60-bit tables (`leaf_roots64` 0), preallocate their outputs into
//! a sibling temporary file and atomically rename it into place on success (leaving any existing
//! destination untouched on failure).
//!
//! Because inputs, scratch and staged outputs are memory-mapped into Rust slices for the duration
//! of each call, no other process or handle may modify or truncate those files while a call is
//! running; doing so can raise `SIGBUS` or violate Rust's slice aliasing/immutability guarantees.
#[cfg(target_endian = "big")]
compile_error!("the `files` feature reads files as little-endian words, which this target's are not");
#[cfg(target_arch = "wasm32")]
compile_error!("the `files` feature maps files, which WebAssembly cannot");

use super::convolution::{Convolution, Product};
use super::size::NttError;
use super::Tuning;
use memmap2::{Mmap, MmapMut};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn open_read(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ: allows concurrent readers (including `a == b`), blocks writers/deleters.
        opts.share_mode(1);
    }
    opts.open(path)
}

fn open_new_exclusive(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(0);
    }
    opts.open(path)
}

#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(unix)]
fn fd_id(file: &File) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata()?;
    Ok((m.dev(), m.ino()))
}

struct Input {
    _file: File,
    map: Option<Mmap>,
    #[cfg(unix)]
    id: (u64, u64),
}

impl Input {
    fn open(path: &Path) -> io::Result<Input> {
        let file = open_read(path)?;
        let meta = file.metadata()?;
        if meta.is_dir() {
            return Err(io::Error::new(io::ErrorKind::IsADirectory, format!("{} is a directory", path.display())));
        }
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        let bytes = meta.len();
        if bytes % 8 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: {bytes} bytes is not a whole number of words", path.display())));
        }
        if bytes == 0 {
            return Ok(Input {
                _file: file,
                map: None,
                #[cfg(unix)]
                id,
            });
        }
        // SAFETY: no other process or handle modifies or truncates the file while this call runs;
        // in-process aliasing with written outputs/scratch is rejected by path and `(dev, ino)` checks.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Input {
            _file: file,
            map: Some(map),
            #[cfg(unix)]
            id,
        })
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

// A file made at its length and mapped: either a staged output atomically renamed into `target` on
// success (removed on drop otherwise), or a scratch file always removed on drop.
struct Output {
    path: PathBuf,
    target: Option<PathBuf>,
    _file: Option<File>,
    map: Option<MmapMut>,
    keep: bool,
}

impl Output {
    fn create(target: &Path, words: usize, inputs: &[&Input]) -> io::Result<Output> {
        if target.file_name().is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} does not name a file", target.display())));
        }
        if let Ok(meta) = std::fs::metadata(target) {
            if meta.is_dir() {
                return Err(io::Error::new(io::ErrorKind::IsADirectory, format!("{} is a directory", target.display())));
            }
        }
        let dir = target.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let pid = std::process::id();
        loop {
            let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let tmp = dir.join(format!(".bigbits-ntt-tmp-{pid}-{seq}"));
            match open_new_exclusive(&tmp) {
                Ok(file) => return Output::sized(tmp, Some(target.to_path_buf()), file, words, inputs),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn scratch(path: &Path, words: usize, inputs: &[&Input]) -> io::Result<Output> {
        let file = open_new_exclusive(path)?;
        Output::sized(path.to_path_buf(), None, file, words, inputs)
    }

    fn sized(path: PathBuf, target: Option<PathBuf>, file: File, words: usize, inputs: &[&Input]) -> io::Result<Output> {
        // Hold `file` inside `made` immediately so `Drop` always closes it before `remove_file`.
        let mut made = Output { path, target, _file: Some(file), map: None, keep: false };
        let file = made._file.as_ref().unwrap();
        #[cfg(unix)]
        {
            let id = fd_id(file)?;
            if inputs.iter().any(|input| input.id == id) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} aliases an opened input file", made.path.display())));
            }
        }
        #[cfg(not(unix))]
        let _ = inputs;
        let bytes = (words as u64).checked_mul(8).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a file of more bytes than there are"))?;
        reserve(file, bytes)?;
        if words > 0 {
            // SAFETY: created exclusively with `create_new(true)` and verified distinct from all
            // opened inputs; written only by this call.
            made.map = Some(unsafe { MmapMut::map_mut(file)? });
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
        if let Some(map) = self.map.take() {
            map.flush()?;
            drop(map);
        }
        // Drop the open file handle before renaming (required on Windows).
        self._file = None;
        if let Some(target) = self.target.take() {
            std::fs::rename(&self.path, &target)?;
        }
        self.keep = true;
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.map = None;
        self._file = None;
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// Reserve the file's bytes now, so a full disk or quota failure is an error here rather than a
// fault during a mapped write. Fall back to `set_len` only when the filesystem does not support
// preallocation (`ENOTSUP` / `EOPNOTSUPP`).
#[cfg(target_vendor = "apple")]
fn reserve(file: &File, bytes: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    if bytes > 0 {
        let len = libc::off_t::try_from(bytes).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file length exceeds off_t"))?;
        let mut store = libc::fstore_t {
            fst_flags: libc::F_ALLOCATEALL,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: len,
            fst_bytesalloc: 0,
        };
        // SAFETY: a file this process opened.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) } == -1 {
            let err = io::Error::last_os_error();
            let raw = err.raw_os_error();
            if raw != Some(libc::ENOTSUP) && raw != Some(libc::EOPNOTSUPP) {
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
        let len = libc::off_t::try_from(bytes).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file length exceeds off_t"))?;
        let mut err = libc::EINTR;
        while err == libc::EINTR {
            // SAFETY: a file this process opened.
            err = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, len) };
        }
        if err != 0 && err != libc::ENOTSUP && err != libc::EOPNOTSUPP {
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

// Every written file is distinct from the others and from the inputs, by path and (on Unix) inode.
fn apart(written: &[&Path], read: &[&Path]) -> io::Result<()> {
    let places: Vec<PathBuf> = written.iter().map(|path| place(path)).collect();
    let read_places: Vec<PathBuf> = read.iter().map(|path| place(path)).collect();
    #[cfg(unix)]
    let written_ids: Vec<Option<(u64, u64)>> = written.iter().map(|path| file_id(path)).collect();
    #[cfg(unix)]
    let read_ids: Vec<Option<(u64, u64)>> = read.iter().map(|path| file_id(path)).collect();
    for (i, w) in places.iter().enumerate() {
        let mut clash = places[..i].contains(w) || read_places.contains(w);
        #[cfg(unix)]
        if let Some(id) = written_ids[i] {
            clash |= written_ids[..i].contains(&Some(id)) || read_ids.contains(&Some(id));
        }
        if clash {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is written by the call and is another of its files", w.display())));
        }
    }
    Ok(())
}

// Re-verify opened input inodes against written paths before creating outputs or scratch.
#[cfg(unix)]
fn apart_opened(written: &[&Path], inputs: &[&Input]) -> io::Result<()> {
    for path in written {
        if let Some(id) = file_id(path) {
            if inputs.iter().any(|input| input.id == id) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is written by the call and aliases an opened input file", path.display())));
            }
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn apart_opened(_written: &[&Path], _inputs: &[&Input]) -> io::Result<()> {
    Ok(())
}

fn mismatch(what: String) -> NttError {
    NttError::Io(io::Error::new(io::ErrorKind::InvalidInput, what))
}

impl Product<'static> {
    /// The product of the integers in files `a` and `b` into file `out`, whole: `a`'s and `b`'s
    /// words long in all, its top limb the last. `scratch` is a file this makes (it must not be
    /// there) and removes. Output is staged into a unique sibling temporary file and atomically
    /// renamed to `out` on success, leaving any existing `out` untouched on failure. Built with
    /// the `files` feature.
    ///
    /// **Precondition:** the files are memory-mapped while the call runs; no other process or
    /// handle may modify or truncate `a`, `b`, `scratch`, or the staged output file during the
    /// call.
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
        let inputs = [&a, &b];
        apart_opened(&[out, scratch], &inputs)?;
        let product = Product::new(a.words().len(), b.words().len(), &tuning.with_leaf_roots64(Some(0)))?;
        let mut work = Output::scratch(scratch, product.scratch_len(), &inputs)?;
        // A limb past `out_len`, so the top limb is written with the rest.
        let mut limbs = Output::create(out, a.words().len() + b.words().len(), &inputs)?;
        product.mul(a.words(), b.words(), limbs.words(), work.words());
        Ok(limbs.done()?)
    }

    /// The square of the integer in file `a` into file `out`, as [`mul_files`](Self::mul_files)
    /// (including atomic output staging and the requirement that no external process modify or
    /// truncate the mapped files while the call runs).
    pub fn sqr_files(a: &Path, out: &Path, scratch: &Path, tuning: &Tuning) -> Result<(), NttError> {
        apart(&[out, scratch], &[a])?;
        let a = Input::open(a)?;
        let inputs = [&a];
        apart_opened(&[out, scratch], &inputs)?;
        let len = a.words().len();
        let product = Product::new(len, len, &tuning.with_leaf_roots64(Some(0)))?;
        let mut work = Output::scratch(scratch, product.sqr_scratch_len(), &inputs)?;
        let mut limbs = Output::create(out, 2 * len, &inputs)?;
        product.sqr(a.words(), limbs.words(), work.words());
        Ok(limbs.done()?)
    }
}

impl Convolution<'_> {
    /// The convolution of the sequences in files `x` and `y` into file `out`: its
    /// [`len`](Self::len) words of `lo`, then of `mid`, then of `hi`. The files' lengths must be
    /// ones the plan [`takes`](Self::takes). `scratch` is a file this makes (it must not be there)
    /// and removes. Output is staged into a unique sibling temporary file and atomically renamed to
    /// `out` on success, leaving any existing `out` untouched on failure. Meant for the 64-bit
    /// primes, whose reach passes memory; built with the `files` feature.
    ///
    /// **Precondition:** the files are memory-mapped while the call runs; no other process or
    /// handle may modify or truncate `x`, `y`, `scratch`, or the staged output file during the
    /// call.
    pub fn mul_files(&self, x: &Path, y: &Path, out: &Path, scratch: &Path) -> Result<(), NttError> {
        apart(&[out, scratch], &[x, y])?;
        let (x, y) = (Input::open(x)?, Input::open(y)?);
        apart_opened(&[out, scratch], &[&x, &y])?;
        let (lx, ly) = (x.words().len(), y.words().len());
        if !self.takes(lx, ly) {
            return Err(mismatch(format!("a convolution of {:?} does not take files of {lx} and {ly} words", self.shape())));
        }
        self.lean().files(&x, Some(&y), out, scratch)
    }

    /// The convolution of the sequence in file `x` with itself, as [`mul_files`](Self::mul_files)
    /// (including atomic output staging and the requirement that no external process modify or
    /// truncate the mapped files while the call runs).
    pub fn sqr_files(&self, x: &Path, out: &Path, scratch: &Path) -> Result<(), NttError> {
        apart(&[out, scratch], &[x])?;
        let x = Input::open(x)?;
        apart_opened(&[out, scratch], &[&x])?;
        let lx = x.words().len();
        if !self.takes(lx, lx) {
            return Err(mismatch(format!("a convolution of {:?} does not take a square of a file of {lx} words", self.shape())));
        }
        self.lean().files(&x, None, out, scratch)
    }

    fn files(&self, x: &Input, y: Option<&Input>, out: &Path, scratch: &Path) -> Result<(), NttError> {
        let both = y.map(|y| [x, y]);
        let one = [x];
        let inputs: &[&Input] = match &both {
            Some(both) => both,
            None => &one,
        };
        let len = self.len();
        let need = if y.is_none() { self.sqr_scratch_len() } else { self.scratch_len() };
        let mut work = Output::scratch(scratch, need, inputs)?;
        let mut limbs = Output::create(out, 3 * len, inputs)?;
        let words = limbs.words();
        let (lo, rest) = words.split_at_mut(len);
        let (mid, hi) = rest.split_at_mut(len);
        match y {
            Some(y) => self.mul(x.words(), y.words(), lo, mid, hi, work.words())?,
            None => self.sqr(x.words(), lo, mid, hi, work.words())?,
        }
        Ok(limbs.done()?)
    }
}
