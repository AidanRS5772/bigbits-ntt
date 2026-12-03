//! A product too large for this machine's memory, run from files: `Product::mul_files`, which maps
//! the operands, the product and its scratch, so the operating system's pager holds what fits and
//! the disk the rest (`docs/design/gpu.md` section 4). The crate's `files` feature.
//!
//!     cargo run --release --features files,wgpu --example out_of_ram -- --limbs 67108864 --dir /tmp/oor
//!     cargo run --release --features files,wgpu --example out_of_ram -- --limbs 1048576 --exact   # held to the product in memory
//!     cargo run --release --features files --example out_of_ram -- --limbs 16777216 --cpu        # the CPU's tier
//!
//! `--budget` is the device's (`device_memory64`, 1 GiB by default), which sends the product out of
//! core. The answer is checked mod 2^61 - 1, a prime: A B against the product, each a number at
//! 2^64 = 8 (`--flip` turns one bit of one limb first, to see it fail). `--exact` also runs the
//! product in memory and compares every limb; `--ram` times the same product on buffers in memory
//! first, and `--ram-only` that alone. File calls take the 60-bit tier's tables short
//! (`leaf_roots64` 0) on the CPU.

use bigbits_ntt::{Product, Tuning};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// A file of `words` pseudo-random words (xorshift64* from `seed`).
fn operand(path: &Path, words: usize, seed: u64) {
    let mut out = BufWriter::with_capacity(1 << 22, File::create(path).unwrap());
    let mut x = seed | 1;
    for _ in 0..words {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        out.write_all(&x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}

// A file's words, a buffer at a time, to `each`.
fn each_word(path: &Path, mut each: impl FnMut(u64)) {
    let mut input = BufReader::with_capacity(1 << 22, File::open(path).unwrap());
    let mut word = [0u8; 8];
    while input.read_exact(&mut word).is_ok() {
        each(u64::from_le_bytes(word));
    }
}

fn words_of(path: &Path) -> Vec<u64> {
    let mut words = Vec::new();
    each_word(path, |w| words.push(w));
    words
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

// A file's words as a number mod 2^61 - 1, 2^64 being 8 there, in one pass from the front.
fn residue(path: &Path) -> u64 {
    let r = 8;
    let (mut acc, mut pw) = (0, 1);
    each_word(path, |w| {
        acc = addm(acc, mulm(w % P61, pw));
        pw = mulm(pw, r);
    });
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
    let mut t = Tuning::preset(1).with_wide(Some(0));
    if !cpu {
        t = t.with_device_from(Some(0)).with_device_wide(Some(0)).with_device_memory64(Some(budget));
    }
    if let Some(named) = value("--tune") {
        for kv in named.split(',').filter(|kv| !kv.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap();
            let v = if v == "never" { None } else { Some(v.parse().unwrap()) };
            t = t.with_named(k, v).unwrap_or_else(|| panic!("no field {k} that takes {v:?}"));
        }
    }
    let plan = Product::new(limbs, limbs, &t).unwrap();
    let gib = |words: usize| 8.0 * words as f64 / (1u64 << 30) as f64;
    println!(
        "{limbs} limbs an operand on {}: operands {:.2} GiB, product {:.2} GiB, scratch {:.2} GiB, in {}",
        if cpu { "the CPU" } else { "the device" },
        gib(2 * limbs),
        gib(plan.out_len()),
        gib(plan.scratch_len()),
        dir.display()
    );

    let (pa, pb, pab, ps) = (dir.join("a.bin"), dir.join("b.bin"), dir.join("ab.bin"), dir.join("scratch.bin"));
    let made = Instant::now();
    operand(&pa, limbs, 0x9e37_79b9_7f4a_7c15);
    operand(&pb, limbs, 0xd1b5_4a32_d192_ed03);
    println!("operands written in {:.1} s", made.elapsed().as_secs_f64());

    // `--ram`: the same product on buffers in memory, for what the files cost.
    if has("--ram") || has("--ram-only") {
        let (av, bv) = (words_of(&pa), words_of(&pb));
        let mut s = vec![0u64; plan.scratch_len()];
        let mut out = vec![0u64; plan.out_len()];
        let start = Instant::now();
        plan.mul(&av, &bv, &mut out, &mut s);
        println!("in memory {:.2} s", start.elapsed().as_secs_f64());
        if has("--ram-only") {
            return;
        }
    }
    let disk0 = disk_bytes();
    let start = Instant::now();
    Product::mul_files(&pa, &pb, &pab, &ps, &t).unwrap();
    let product = start.elapsed().as_secs_f64();
    let disk1 = disk_bytes();
    println!("product {product:.2} s, on disk");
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
        let mut words = words_of(&pab);
        words[limbs / 3] ^= 1 << 17;
        let mut out = BufWriter::new(File::create(&pab).unwrap());
        for w in words {
            out.write_all(&w.to_le_bytes()).unwrap();
        }
    }
    let checked = Instant::now();
    let (want, got) = (mulm(residue(&pa), residue(&pb)), residue(&pab));
    assert!(got == want, "the product is wrong mod 2^61 - 1: {got} for {want}");
    println!("checked mod 2^61 - 1 in {:.1} s: right", checked.elapsed().as_secs_f64());

    if has("--exact") {
        let cpu_t = Tuning::preset(1).with_wide(Some(0));
        let exact = Product::new(limbs, limbs, &cpu_t).unwrap();
        let mut out = vec![0u64; exact.out_len()];
        exact.mul(&words_of(&pa), &words_of(&pb), &mut out, &mut vec![0u64; exact.scratch_len()]);
        assert!(out == words_of(&pab), "the limbs differ from the CPU's in memory");
        println!("every limb the CPU's in memory");
    }

    if !has("--keep") {
        for path in [pa, pb, pab] {
            let _ = std::fs::remove_file(path);
        }
    }
}
