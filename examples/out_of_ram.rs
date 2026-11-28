//! A product too large for this machine's memory, run from files: its operands, its three limbs
//! out and its scratch each mapped from a file of their own, so the operating system's pager holds
//! what fits and the disk the rest (`docs/ntt-gpu.md` 4.12). It needs only `ntt_product`, which
//! takes the caller's slices.
//!
//!     cargo run --release --features wgpu --example out_of_ram -- --limbs 67108864 --dir /tmp/oor
//!     cargo run --release --features wgpu --example out_of_ram -- --limbs 1048576 --exact   # held to the product in memory
//!     cargo run --release --example out_of_ram -- --limbs 16777216 --cpu                    # the CPU's tier
//!
//! `--budget` is the device's (`device_memory64`, 1 GiB by default), which sends the product out of
//! core. The answer is checked at two random points mod 2^61 - 1: A(r) B(r) against the sum of the
//! limbs' coefficients times the powers of r, which a wrong coefficient anywhere fails but for a
//! chance of 2^-34 (`--flip` turns one bit of one limb first, to see it fail). `--exact` also runs
//! the product in memory and compares every limb; `--ram` times the same product on buffers in
//! memory first, and `--ram-only` that alone.
//!
//! The mapping is the one thing here that is not the crate's: a shared map of each file, read and
//! written through by the pager, which is what a caller with more data than memory would hand the
//! crate. Unix only.

use bigbits_ntt::{ntt_product, ntt_product_scratch_len, Tuning};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(unix)]
mod map {
    use std::os::raw::{c_int, c_void};

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn msync(addr: *mut c_void, len: usize, flags: c_int) -> c_int;
    }
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    #[cfg(target_os = "macos")]
    const MS_SYNC: c_int = 0x10;
    #[cfg(not(target_os = "macos"))]
    const MS_SYNC: c_int = 4;

    // A file's words, mapped shared: what is written reaches the file.
    pub struct Mapped {
        ptr: *mut u64,
        words: usize,
    }

    impl Mapped {
        pub fn new(fd: c_int, words: usize) -> Mapped {
            if words == 0 {
                return Mapped { ptr: std::ptr::NonNull::dangling().as_ptr(), words };
            }
            // SAFETY: a new map of a file this process opened read-write and sized to `words`; no
            // other map of it exists while this one does.
            let ptr = unsafe { mmap(std::ptr::null_mut(), 8 * words, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
            assert!(ptr as isize != -1, "mmap failed: {}", std::io::Error::last_os_error());
            Mapped { ptr: ptr as *mut u64, words }
        }

        pub fn words(&mut self) -> &mut [u64] {
            // SAFETY: the map is 8 `words` bytes, page-aligned, and lives as long as `self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.words) }
        }

        // Every written page to the file, waited for.
        pub fn sync(&mut self) {
            if self.words > 0 {
                // SAFETY: the map's own range.
                unsafe { msync(self.ptr as *mut c_void, 8 * self.words, MS_SYNC) };
            }
        }
    }

    impl Drop for Mapped {
        fn drop(&mut self) {
            if self.words > 0 {
                // SAFETY: the map's own range, unmapped once.
                unsafe { munmap(self.ptr as *mut c_void, 8 * self.words) };
            }
        }
    }
}

use map::Mapped;

// A file of `words` words, made anew: written with `fill` where it is given one, else left sparse
// (its pages are made as the product first writes them).
fn file(dir: &Path, name: &str, words: usize, fill: Option<u64>) -> (File, PathBuf) {
    let path = dir.join(name);
    let f = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
    match fill {
        Some(seed) => {
            let mut out = BufWriter::with_capacity(1 << 22, &f);
            let mut x = seed | 1;
            for _ in 0..words {
                // xorshift64*
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                out.write_all(&x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes()).unwrap();
            }
            out.flush().unwrap();
        }
        None => f.set_len(8 * words as u64).unwrap(),
    }
    (f, path)
}

const P61: u64 = (1 << 61) - 1;

fn mulm(a: u64, b: u64) -> u64 {
    let t = a as u128 * b as u128;
    let s = (t as u64 & P61) + (t >> 61) as u64;
    let s = (s & P61) + (s >> 61);
    if s >= P61 {
        s - P61
    } else {
        s
    }
}

fn addm(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P61 {
        s - P61
    } else {
        s
    }
}

// Sum of words[i] r^i mod 2^61 - 1, in one pass from the front.
fn eval(words: &[u64], r: u64) -> u64 {
    let (mut acc, mut pw) = (0, 1);
    for &w in words {
        acc = addm(acc, mulm(w % P61, pw));
        pw = mulm(pw, r);
    }
    acc
}

// The same of the coefficients lo + mid 2^64 + hi 2^128 (2^64 is 8 mod 2^61 - 1, 2^128 is 64).
fn eval_limbs(lo: &[u64], mid: &[u64], hi: &[u64], r: u64) -> u64 {
    let (mut acc, mut pw) = (0, 1);
    for ((&l, &m), &h) in lo.iter().zip(mid).zip(hi) {
        let c = addm(addm(l % P61, mulm(m % P61, 8)), mulm(h % P61, 64));
        acc = addm(acc, mulm(c, pw));
        pw = mulm(pw, r);
    }
    acc
}

// Each disk's bytes read and written so far, from the I/O Kit's statistics (macOS).
fn disk_bytes() -> Option<(u64, u64)> {
    let out = std::process::Command::new("ioreg").args(["-c", "IOBlockStorageDriver", "-r", "-w", "0", "-k", "Statistics"]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let field = |name: &str| -> u64 {
        text.match_indices(name)
            .filter_map(|(at, _)| {
                let rest = &text[at + name.len()..];
                let digits: String = rest.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
                digits.parse::<u64>().ok()
            })
            .sum()
    };
    Some((field("\"Bytes (Read)\""), field("\"Bytes (Write)\"")))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let has = |name: &str| args.iter().any(|a| a == name);
    let limbs: usize = value("--limbs").map_or(1 << 20, |v| v.parse().unwrap());
    let dir = PathBuf::from(value("--dir").unwrap_or_else(|| std::env::temp_dir().join("bigbits-oor").to_string_lossy().into_owned()));
    let budget: usize = value("--budget").map_or(1 << 30, |v| v.parse().unwrap());
    let cpu = has("--cpu");
    std::fs::create_dir_all(&dir).unwrap();

    // The 60-bit tier's plan (`wide` 0), on the device out of core unless `--cpu`.
    let mut t = Tuning::preset(1).with_wide(0);
    if !cpu {
        t = t.with_device_from(0).with_device_wide(0).with_device_memory64(budget);
    }
    if let Some(named) = value("--tune") {
        for kv in named.split(',').filter(|kv| !kv.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap();
            t = t.with_named(k, v.parse().unwrap()).unwrap_or_else(|| panic!("no field {k}"));
        }
    }
    let len = 2 * limbs - 1;
    let scratch_words = ntt_product_scratch_len(limbs, limbs, &t).unwrap();
    let gib = |words: usize| 8.0 * words as f64 / (1u64 << 30) as f64;
    println!(
        "{limbs} limbs an operand on {}: operands {:.2} GiB, limbs out {:.2} GiB, scratch {:.2} GiB, in {}",
        if cpu { "the CPU" } else { "the device" },
        gib(2 * limbs),
        gib(3 * len),
        gib(scratch_words),
        dir.display()
    );

    let made = Instant::now();
    let (fa, pa) = file(&dir, "a.bin", limbs, Some(0x9e37_79b9_7f4a_7c15));
    let (fb, pb) = file(&dir, "b.bin", limbs, Some(0xd1b5_4a32_d192_ed03));
    let (fl, pl) = file(&dir, "lo.bin", len, None);
    let (fm, pm) = file(&dir, "mid.bin", len, None);
    let (fh, ph) = file(&dir, "hi.bin", len, None);
    let (fs, ps) = file(&dir, "scratch.bin", scratch_words, None);
    let (mut a, mut b) = (Mapped::new(fa.as_raw_fd(), limbs), Mapped::new(fb.as_raw_fd(), limbs));
    let (mut lo, mut mid, mut hi) = (Mapped::new(fl.as_raw_fd(), len), Mapped::new(fm.as_raw_fd(), len), Mapped::new(fh.as_raw_fd(), len));
    let mut scratch = Mapped::new(fs.as_raw_fd(), scratch_words);
    println!("files made in {:.1} s", made.elapsed().as_secs_f64());

    // `--ram`: the same product on buffers in memory, for what the files cost.
    if has("--ram") || has("--ram-only") {
        let (av, bv) = (a.words().to_vec(), b.words().to_vec());
        let mut s = vec![0u64; scratch_words];
        let (mut l2, mut m2, mut h2) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        let start = Instant::now();
        ntt_product(&av, Some(&bv), &mut l2, &mut m2, &mut h2, &mut s, &t).unwrap();
        println!("in memory {:.2} s", start.elapsed().as_secs_f64());
        if has("--ram-only") {
            return;
        }
    }
    let disk0 = disk_bytes();
    let start = Instant::now();
    ntt_product(a.words(), Some(b.words()), lo.words(), mid.words(), hi.words(), scratch.words(), &t).unwrap();
    let product = start.elapsed().as_secs_f64();
    for out in [&mut lo, &mut mid, &mut hi] {
        out.sync();
    }
    let synced = start.elapsed().as_secs_f64();
    let disk1 = disk_bytes();
    println!("product {product:.2} s, limbs out on disk at {synced:.2} s");
    if let (Some((r0, w0)), Some((r1, w1))) = (disk0, disk1) {
        println!("disk: read {:.2} GiB, written {:.2} GiB (every disk, the whole machine)", (r1 - r0) as f64 / (1u64 << 30) as f64, (w1 - w0) as f64 / (1u64 << 30) as f64);
    }
    // SAFETY: getrusage writes the struct it is handed; the first two fields are timevals, the third
    // the largest resident set (bytes on macOS, kilobytes on Linux).
    let peak = {
        let mut usage = [0i64; 18];
        extern "C" {
            fn getrusage(who: i32, usage: *mut i64) -> i32;
        }
        unsafe { getrusage(0, usage.as_mut_ptr()) };
        usage[4]
    };
    println!("largest resident set {:.2} GiB", peak as f64 / if cfg!(target_os = "macos") { (1u64 << 30) as f64 } else { (1u64 << 20) as f64 });

    // `--flip`: one bit of one limb turned, to see the check fail.
    if has("--flip") {
        mid.words()[len / 3] ^= 1 << 17;
    }
    let checked = Instant::now();
    let mut seed = 0x1234_5678_9abc_def1u64 ^ limbs as u64;
    for _ in 0..2 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = 2 + (seed >> 4) % (P61 - 3);
        let want = mulm(eval(a.words(), r), eval(b.words(), r));
        let got = eval_limbs(lo.words(), mid.words(), hi.words(), r);
        assert!(got == want, "the product is wrong at r = {r}: {got} for {want}");
    }
    println!("checked at two points mod 2^61 - 1 in {:.1} s: right", checked.elapsed().as_secs_f64());

    if has("--exact") {
        let (av, bv) = (a.words().to_vec(), b.words().to_vec());
        let cpu_t = Tuning::preset(1).with_wide(0);
        let mut s = vec![0u64; ntt_product_scratch_len(limbs, limbs, &cpu_t).unwrap()];
        let (mut l2, mut m2, mut h2) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        ntt_product(&av, Some(&bv), &mut l2, &mut m2, &mut h2, &mut s, &cpu_t).unwrap();
        assert!(l2 == lo.words() && m2 == mid.words() && h2 == hi.words(), "the limbs differ from the CPU's in memory");
        println!("every limb the CPU's in memory");
    }

    drop((a, b, lo, mid, hi, scratch));
    if !has("--keep") {
        for path in [pa, pb, pl, pm, ph, ps] {
            let _ = std::fs::remove_file(path);
        }
    }
}
