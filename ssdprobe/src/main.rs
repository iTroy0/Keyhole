//! ssdprobe: how fast the engine's own store reads experts from the model file, under the
//! conditions the engine runs in. It only reads the model file, but for `write`, which copies a
//! span of it into a file of the caller's.
//!
//!   ssdprobe MODEL.gguf [--ram-gb G] [--secs S] [--span FROM:TO [--copy FILE]] PHASE...
//!
//! --span FROM:TO (GB, whole MiB): raw, scat and part read only the matrices wholly inside these
//! bytes of the file of the experts; with --copy FILE, from FILE instead, at their place in it, as
//! a copy of those bytes made by the phase `write` (in order, unbuffered, in writes of 64 MiB).
//!
//! Phases, in the order given, S seconds each (default 4):
//!   raw     8 threads of their own, as rigprobe does: random expert matrices, at their
//!           places in the file, each thread into a buffer of its own (rawN: N threads; rawNxK:
//!           each read K neighbouring matrices of one tensor at once, from a random first one)
//!   scat    rawNxK, each read's matrices each into a place of its own, as a store that read
//!           neighbours together would put them into their slots (`Scatter`, `pages_of`; scatNxK)
//!   part    raw, each read one of P pieces of a matrix's pages (partNxP: N threads)
//!   write   the span's bytes into the file --copy names (needs --span and --copy)
//!   grid    the same at rigprobe's places: anywhere in the file, a matrix's length apart (gridN)
//!   slices  raw, in turn on each eighth of the matrices by their place in the file
//!   winN    raw within a window of N GB of the matrices, a quarter into the file
//!   lat     4 KB reads one at a time, at random pages of the matrices: the drive's latency
//!   warm    raw, in turn on VRAM's hot set, RAM's first set (the experts every start reads)
//!           and the rest, as Model::open plans them from the warm-up --warm FILE
//!   line    the store at full depth: a layer's experts (Flash-Next's ten) at random
//!           read ahead at a time (`prefetch`), each such batch waited for (`get`) four batches later
//!   kernel  the same, and the CPU's experts computed six times on each batch once it is
//!           in: the engine's 12 threads at the speed of RAM beside the reads
//!   spin    the same as line, with 11 threads spinning beside it: the CPU busy, RAM not
//!   one     one expert at a time, waited for: what an exact token waits for
//!   eachN   N experts at a time, waited for (a layer of a token misses one to three)
//!   layer   a layer's experts at a time, waited for
//!   load    the fixed weights read through a buffered handle, as Model::open does, then closed
//!   open    64 MB read through a buffered handle that then stays open to the end
//!   faultcold  on Linux alone: 2 MiB from random places past the system's cache, by 1 and 8 threads, then the same through
//!           a mapped file whose cached pages were dropped, a fault a page
//!
//! MODEL is any of its files if it is split: the reads are of the file that holds the experts, the first
//! that does if several do. The phases that need the store (line, kernel, spin, one, eachN, layer) take a
//! qwen4exp alone, and `warm` its warm-up; the others any mixture of experts. The store (G GB of locked RAM, default 20 as in the engine) is made at the
//! first phase that needs it.

#![allow(dead_code)]
#[path = "../../engine/src/cpu.rs"]
mod cpu;
#[path = "../../engine/src/gguf.rs"]
mod gguf;
#[path = "../../engine/src/kquant_grids.rs"]
mod kquant_grids;
#[path = "../../engine/src/kquants.rs"]
mod kquants;
#[path = "../../engine/src/lora.rs"]
mod lora;
#[path = "../../engine/src/mxfp4.rs"]
mod mxfp4;
#[path = "../../engine/src/simd.rs"]
mod simd;
#[path = "../../engine/src/store.rs"]
mod store;
#[path = "../../engine/src/tiers.rs"]
mod tiers;

/// The engine's fence for host memory the GPU copies from (engine/src/gpu.rs): the probe has no GPU.
mod gpu {
    pub fn wrote_host() {}
}

/// The model's header as the store asks for it: the probe takes no table from a file of its own (engine/src/sources.rs).
mod sources {
    pub fn read_model(path: &std::path::Path) -> std::io::Result<crate::gguf::Gguf> {
        crate::gguf::read(path)
    }
}

/// The store's words for an architecture whose experts it does not find by itself (engine/src/server/format.rs has the
/// engine's), and the free-RAM check `store.rs` calls before touching pages ahead of a lock.
mod server {
    pub fn not_served(arch: Option<&str>) -> String {
        format!("the architecture is {}, and the probe opens the store of a qwen4exp file alone", arch.unwrap_or("not named"))
    }
    pub mod park {
        pub fn available() -> Option<u64> {
            None
        }
    }
}

/// What store.rs needs of the GPU's layout of K-quants, to copy an expert back from VRAM: the
/// probe makes no such copies (engine/src/kquant_kernels.rs has the real ones).
mod kquant_kernels {
    use crate::kquants::Kq;
    pub fn unpack_blocks(_: Kq, _: &[u8], _: usize, _: &mut [u8], _: std::ops::Range<usize>) {
        unreachable!("the probe copies no expert from VRAM")
    }
    pub fn vram_bytes(_: Kq, _: usize, _: usize) -> usize {
        unreachable!("the probe copies no expert from VRAM")
    }
    pub struct Layout {
        pub gate: usize,
    }
    impl Layout {
        pub fn new(_: usize, _: usize, _: [Kq; 3]) -> Layout {
            unreachable!("the probe copies no expert from VRAM")
        }
        pub fn two(_: usize, _: usize, _: [Kq; 2]) -> Layout {
            unreachable!("the probe copies no expert from VRAM")
        }
        pub fn bytes(&self) -> usize {
            unreachable!("the probe holds no expert in VRAM")
        }
    }
}

#[cfg(target_os = "linux")]
mod uring;

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use store::Store;

#[cfg(windows)]
const UNBUFFERED: u32 = 0x2000_0000;
#[cfg(target_os = "linux")]
const UNBUFFERED: i32 = libc::O_DIRECT;

#[cfg(target_os = "linux")]
trait SeekExtLinux: FileExt {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        self.read_at(buf, offset)
    }
    fn seek_write(&self, buf: &[u8], offset: u64) -> std::io::Result<usize> {
        self.write_at(buf, offset)
    }
}
#[cfg(target_os = "linux")]
impl SeekExtLinux for File {}

const PAGE: usize = 4096;

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
struct Page([u8; PAGE]);

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    load: u32,
    total: u64,
    avail: u64,
    rest: [u64; 5],
}

/// Windows' OVERLAPPED: where in the file a read starts, and the event its end sets.
#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: isize,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(m: *mut MemoryStatusEx) -> i32;
    fn ReadFileScatter(file: isize, pages: *const u64, bytes: u32, reserved: *mut u32, overlapped: *mut Overlapped) -> i32;
    fn GetOverlappedResult(file: isize, overlapped: *mut Overlapped, bytes: *mut u32, wait: i32) -> i32;
    fn CreateEventW(attributes: *mut u8, manual: i32, initial: i32, name: *const u16) -> isize;
    fn CloseHandle(handle: isize) -> i32;
}

/// A handle on the model file for reads of whole pages, each page into a place of its own anywhere
/// in memory (ReadFileScatter on Windows, preadv on Linux): unbuffered, so neighbouring matrices read
/// together go each into its own place, as a store that read them together would put them into their
/// slots, with no copy.
#[cfg(windows)]
struct Scatter {
    file: File,
    event: isize,
}

#[cfg(windows)]
impl Scatter {
    fn open(path: &Path) -> std::io::Result<Scatter> {
        let file = OpenOptions::new().read(true).custom_flags(0x2000_0000 | 0x4000_0000).open(path)?; // unbuffered, overlapped
        // Safety: an unnamed event that this Scatter owns, closed when it is dropped.
        let event = unsafe { CreateEventW(std::ptr::null_mut(), 1, 0, std::ptr::null()) };
        if event == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Scatter { file, event })
    }

    /// Reads the file's pages from `offset`, a whole page, one into each of `pages` (the address
    /// of a page-aligned page of memory that nothing else touches until this returns), and waits
    /// for them. Returns the bytes read.
    fn read(&self, offset: u64, pages: &mut Vec<u64>) -> std::io::Result<usize> {
        use std::os::windows::io::AsRawHandle;
        let (file, len) = (self.file.as_raw_handle() as isize, pages.len() * PAGE);
        pages.push(0); // the list ends with an empty element
        let mut place = Overlapped { internal: 0, internal_high: 0, offset: offset as u32, offset_high: (offset >> 32) as u32, event: self.event };
        let mut n = 0u32;
        // Safety: `pages` and `place` stay where they are, unchanged, until the read is over: it is
        // waited for below. The pages are the caller's, as promised.
        let done = unsafe {
            let started = ReadFileScatter(file, pages.as_ptr(), len as u32, std::ptr::null_mut(), &mut place) != 0;
            match started || std::io::Error::last_os_error().raw_os_error() == Some(997) {
                true => GetOverlappedResult(file, &mut place, &mut n, 1) != 0, // 997: ERROR_IO_PENDING
                false => false,
            }
        };
        let result = if done { Ok(n as usize) } else { Err(std::io::Error::last_os_error()) };
        pages.pop();
        result
    }
}

#[cfg(windows)]
impl Drop for Scatter {
    fn drop(&mut self) {
        // Safety: the event is this Scatter's, and no read through it is on its way (`read` waits).
        unsafe { CloseHandle(self.event) };
    }
}

#[cfg(target_os = "linux")]
struct Scatter {
    file: File,
}

#[cfg(target_os = "linux")]
impl Scatter {
    fn open(path: &Path) -> std::io::Result<Scatter> {
        let file = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path)?;
        Ok(Scatter { file })
    }

    fn read(&self, offset: u64, pages: &mut Vec<u64>) -> std::io::Result<usize> {
        use std::os::unix::io::AsRawFd;
        let iovs: Vec<libc::iovec> = pages.iter().map(|&p| libc::iovec { iov_base: p as *mut libc::c_void, iov_len: PAGE }).collect();
        let n = unsafe { libc::preadv(self.file.as_raw_fd(), iovs.as_ptr(), iovs.len() as libc::c_int, offset as libc::off_t) };
        if n < 0 { Err(std::io::Error::last_os_error()) } else { Ok(n as usize) }
    }
}

/// The pages of neighbouring reads, each (its first page in the file, its length in whole pages,
/// where its first page goes), in the file's order, each starting in the last page of the one
/// before or right after it, as one read (`Scatter::read`): every page into its own read's place,
/// but a page two of them share (the last of one, the first of the next) into the later one's
/// place only. Fills `pages` with the places, and returns (from, to) of each shared page: once the
/// read is over, a copy of it from the later place into the earlier one's last page gives every
/// read's place the very pages its own read would have put there.
fn pages_of(reads: &[(u64, usize, usize)], pages: &mut Vec<u64>) -> Vec<(usize, usize)> {
    pages.clear();
    let mut shared = vec![];
    for (k, &(offset, len, to)) in reads.iter().enumerate() {
        let next = reads.get(k + 1).map(|r| r.0);
        let last = offset + (len - PAGE) as u64;
        assert!(next.is_none_or(|n| n == last || n == last + PAGE as u64), "reads that are not neighbours in the file");
        let own = len / PAGE - (next == Some(last)) as usize;
        pages.extend((0..own).map(|p| (to + p * PAGE) as u64));
        if next == Some(last) {
            shared.push((reads[k + 1].2, to + len - PAGE));
        }
    }
    shared
}

#[cfg(windows)]
fn free_gb() -> f64 {
    let mut m = MemoryStatusEx { length: std::mem::size_of::<MemoryStatusEx>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
    unsafe { GlobalMemoryStatusEx(&mut m) };
    m.avail as f64 / 1e9
}

#[cfg(target_os = "linux")]
fn free_gb() -> f64 {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = text.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0);
    kb / 1e6
}

/// Drops the file's page cache and compares cold 2 MiB O_DIRECT blob reads against cold mmap faults: the drive's speed
/// apart from what the page cache and the faults cost.
#[cfg(target_os = "linux")]
fn faultcold(path: &Path, secs: f64) {
    use std::os::unix::io::AsRawFd;
    const BLOB: usize = 2 << 20;
    let size = std::fs::metadata(path).unwrap().len();
    let blobs = (size / BLOB as u64).max(1);
    let drop_cache = |f: &File| unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    };
    let buf_file = File::open(path).unwrap();
    drop_cache(&buf_file);
    drop(buf_file);
    for threads in [1u64, 8] {
        let bytes = AtomicU64::new(0);
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for t in 0..threads {
                let bytes = &bytes;
                s.spawn(move || {
                    let f = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path).expect("O_DIRECT open");
                    let mut pages = vec![Page([0; PAGE]); BLOB / PAGE];
                    let buf = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, BLOB) };
                    let mut rng = mix(100 + t);
                    while t0.elapsed().as_secs_f64() < secs {
                        rng = mix(rng);
                        let off = (rng % blobs) * BLOB as u64;
                        let n = f.seek_read(buf, off).expect("O_DIRECT read");
                        if n == BLOB {
                            bytes.fetch_add(BLOB as u64, Relaxed);
                        }
                    }
                });
            }
        });
        println!("  O_DIRECT 2 MiB random, {threads} thread(s): {:.2} GB/s", bytes.into_inner() as f64 / t0.elapsed().as_secs_f64() / 1e9);
    }
    let f = File::open(path).unwrap();
    drop_cache(&f);
    let map = unsafe { libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
    if map == libc::MAP_FAILED {
        println!("  mmap faultcold failed: {}", std::io::Error::last_os_error());
        return;
    }
    let mut rng = mix(777);
    let (t0, mut read) = (Instant::now(), 0u64);
    while t0.elapsed().as_secs_f64() < secs {
        rng = mix(rng);
        let off = ((rng % blobs) * BLOB as u64) as usize;
        for p in (off..off + BLOB).step_by(PAGE) {
            unsafe { black_box((map as *const u8).add(p).read_volatile()) };
        }
        read += BLOB as u64;
    }
    unsafe { libc::munmap(map, size as usize) };
    println!("  mmap cold random 2 MiB faults, 1 thread: {:.2} GB/s", read as f64 / t0.elapsed().as_secs_f64() / 1e9);
}

#[cfg(not(target_os = "linux"))]
fn faultcold(_path: &Path, _secs: f64) {
    println!("  faultcold is Linux only (uses posix_fadvise + O_DIRECT + mmap)");
}

/// splitmix64, as rigprobe.
fn mix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Each whole second's GB/s, from (seconds, bytes so far) samples.
fn per_second(samples: &[(f64, f64)]) -> String {
    let (mut t, mut b, mut out) = (0.0, 0.0, vec![]);
    for &(ts, bs) in samples {
        if ts >= t + 1.0 {
            out.push(format!("{:.2}", (bs - b) / (ts - t) / 1e9));
            (t, b) = (ts, bs);
        }
    }
    out.join(" ")
}

/// `n` random experts that RAM neither holds nor is reading.
fn missing(store: &Store, rng: &mut u64, n: usize) -> Vec<u32> {
    let mut ids = vec![];
    while ids.len() < n {
        *rng = mix(*rng);
        let id = (*rng % (store.layers * store.experts) as u64) as u32;
        if !store.holds(id) && !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// rigprobe's way, at the places of the experts' matrices: `threads` threads, each its own
/// handle, each read `run` neighbouring matrices of one tensor (`places` holds only first ones
/// whose run stays inside their tensor). With `scatter`, each matrix of a read into a place of its
/// own, as the store puts neighbours read together into their slots. With `grid`, at rigprobe's
/// places instead: anywhere in the file, on a grid of whole pages a matrix's length apart.
fn raw(path: &Path, places: &[u64], matrix: usize, secs: f64, threads: u64, grid: bool, run: usize, scatter: bool) -> (f64, String) {
    let bytes = AtomicU64::new(0);
    let size = std::fs::metadata(path).unwrap().len();
    let block = (matrix.div_ceil(PAGE) * PAGE) as u64; // rigprobe's "one matrix"
    let room = (matrix + PAGE - 1).div_ceil(PAGE) * PAGE; // a slot's room for a matrix, as store.rs sets it aside
    let t0 = Instant::now();
    let mut samples = vec![];
    std::thread::scope(|s| {
        for t in 0..threads {
            let bytes = &bytes;
            s.spawn(move || {
                let file = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path).expect("open the model file");
                let scattered = Scatter::open(path).expect("open the model file for scattered reads");
                // Room for one read in one piece, or for each matrix's place with a page between them.
                let mut pages = vec![Page([0; PAGE]); (run * matrix / PAGE + 2).max(run * (room / PAGE + 1))];
                let buf = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, pages.len() * PAGE) };
                let (mut rng, mut list) = (mix(t + 1), vec![]);
                while t0.elapsed().as_secs_f64() < secs {
                    rng = mix(rng);
                    let at = if grid { rng % (size / block) * block } else { places[(rng % places.len() as u64) as usize] };
                    let skew = (at % PAGE as u64) as usize;
                    if scatter {
                        let reads: Vec<(u64, usize, usize)> = (0..run)
                            .map(|k| {
                                let a = at + (k * matrix) as u64;
                                let skew = (a % PAGE as u64) as usize;
                                (a - skew as u64, (skew + matrix).div_ceil(PAGE) * PAGE, buf.as_ptr() as usize + k * (room + PAGE))
                            })
                            .collect();
                        let shared = pages_of(&reads, &mut list);
                        let n = scattered.read(reads[0].0, &mut list).expect("read the model file");
                        assert!(n == list.len() * PAGE, "short read at {at}");
                        for (from, to) in shared {
                            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, PAGE) };
                        }
                    } else {
                        let len = (skew + run * matrix).div_ceil(PAGE) * PAGE;
                        let n = file.seek_read(&mut buf[..len], at - skew as u64).expect("read the model file");
                        assert!(n >= skew + run * matrix, "short read at {at}");
                    }
                    bytes.fetch_add((run * matrix) as u64, Relaxed);
                }
            });
        }
        while t0.elapsed().as_secs_f64() < secs {
            std::thread::sleep(std::time::Duration::from_millis(100));
            samples.push((t0.elapsed().as_secs_f64(), bytes.load(Relaxed) as f64));
        }
    });
    (bytes.into_inner() as f64 / t0.elapsed().as_secs_f64() / 1e9, per_second(&samples))
}

/// Zero-crate io_uring sliding-window benchmark: keeps `qd` O_DIRECT reads in flight,
/// submits every refilled batch in a single `io_uring_enter` syscall.
#[cfg(target_os = "linux")]
fn raw_uring(path: &Path, places: &[u64], matrix: usize, secs: f64, qd: usize, run: usize) -> (f64, String, u64, String) {
    use std::os::unix::io::AsRawFd;
    let file = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path).expect("open the model file");
    let raw_fd = file.as_raw_fd();
    let mut ring = uring::Ring::new(qd.max(4) as u32, &[raw_fd]).expect("io_uring_setup");
    let fd_arg = if ring.fixed_files { 0 } else { raw_fd };
    let slot_pages = (run * matrix / PAGE) + 2;
    let mut bufs: Vec<Vec<Page>> = (0..qd).map(|_| vec![Page([0; PAGE]); slot_pages]).collect();
    let mut needs = vec![0usize; qd];
    let mut rng = mix(1);
    let mut done = vec![];
    let mut bytes = 0u64;
    let mut enters = 0u64;
    let mut samples = vec![];
    let mut inflight = 0usize;
    let t0 = Instant::now();
    let mut next_sample = 0.1f64;

    let stage = |slot: usize, ring: &mut uring::Ring, bufs: &mut [Vec<Page>], needs: &mut [usize], rng: &mut u64| {
        *rng = mix(*rng);
        let at = places[(*rng % places.len() as u64) as usize];
        let skew = (at % PAGE as u64) as usize;
        let len = (skew + run * matrix).div_ceil(PAGE) * PAGE;
        needs[slot] = skew + run * matrix;
        let ok = ring.push_read(fd_arg, at - skew as u64, bufs[slot].as_mut_ptr() as *mut u8, len as u32, slot as u64);
        assert!(ok, "io_uring SQ full");
    };

    for slot in 0..qd {
        stage(slot, &mut ring, &mut bufs, &mut needs, &mut rng);
        inflight += 1;
    }

    while inflight > 0 {
        ring.submit_and_wait(1).expect("io_uring_enter");
        enters += 1;
        done.clear();
        ring.pop_cqes(&mut done);
        let keep = t0.elapsed().as_secs_f64() < secs;
        for cqe in &done {
            let slot = cqe.user_data as usize;
            assert!(cqe.res >= needs[slot] as i32, "io_uring short/err read: {}", cqe.res);
            bytes += (run * matrix) as u64;
            inflight -= 1;
            if keep {
                stage(slot, &mut ring, &mut bufs, &mut needs, &mut rng);
                inflight += 1;
            }
        }
        let now = t0.elapsed().as_secs_f64();
        if now >= next_sample {
            samples.push((now, bytes as f64));
            next_sample = now + 0.1;
        }
    }
    let meta = format!(
        "flags=0x{:x} fixed_files={}",
        ring.setup_flags,
        ring.fixed_files
    );
    (bytes as f64 / t0.elapsed().as_secs_f64() / 1e9, per_second(&samples), enters, meta)
}

#[cfg(not(target_os = "linux"))]
fn raw_uring(_path: &Path, _places: &[u64], _matrix: usize, _secs: f64, _qd: usize, _run: usize) -> (f64, String, u64, String) {
    panic!("uring phases are Linux only")
}

/// The store at full depth; `kernel` CPU expert calls on each batch once in; `spin` threads spinning meanwhile.
fn line(store: &mut Store, rng: &mut u64, secs: f64, kernel: usize, spin: usize) {
    let (one, used) = (3.0 * store.matrix_bytes() as f64, store.per_token);
    let x: Vec<f32> = (0..store.cols).map(|i| (i as f32 * 0.1).sin()).collect();
    let mut work = cpu::Work::new(store.cols);
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..spin as u64 {
            let stop = &stop;
            s.spawn(move || {
                let mut v = t;
                while !stop.load(Relaxed) {
                    for _ in 0..1000 {
                        v = black_box(v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
                    }
                }
            });
        }
        let (t0, mut got, mut samples, mut cpu_s, mut calls) = (Instant::now(), 0usize, vec![], 0.0, 0usize);
        let mut ahead: VecDeque<Vec<u32>> = VecDeque::new();
        while t0.elapsed().as_secs_f64() < secs || !ahead.is_empty() {
            if t0.elapsed().as_secs_f64() < secs {
                let batch = missing(store, rng, used);
                store.prefetch(&batch).unwrap();
                ahead.push_back(batch);
                if ahead.len() <= 4 {
                    continue;
                }
            }
            let b = ahead.pop_front().unwrap();
            store.get(&b).unwrap();
            got += b.len();
            samples.push((t0.elapsed().as_secs_f64(), got as f64 * one));
            let c = Instant::now();
            for _ in 0..kernel {
                cpu::experts(store, &b, &x, &mut work);
                calls += 1;
            }
            cpu_s += c.elapsed().as_secs_f64();
        }
        stop.store(true, Relaxed);
        let s = t0.elapsed().as_secs_f64();
        print!("  {:.2} GB/s ({got} experts in {s:.1} s)", got as f64 * one / s / 1e9);
        if kernel > 0 {
            print!("; CPU experts {:.1} GB/s, busy {:.0}% of the time", calls as f64 * used as f64 * one / cpu_s / 1e9, 100.0 * cpu_s / s);
        }
        println!("\n  each second: {}", per_second(&samples));
    });
}

/// `n` experts at a time, each time waited for.
fn wait_each(store: &mut Store, rng: &mut u64, secs: f64, n: usize) {
    let one = 3.0 * store.matrix_bytes() as f64;
    let (t0, mut ms) = (Instant::now(), vec![]);
    while t0.elapsed().as_secs_f64() < secs {
        let b = missing(store, rng, n);
        let t = Instant::now();
        store.get(&b).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let total: f64 = ms.iter().sum();
    ms.sort_by(f64::total_cmp);
    println!(
        "  {:.2} GB/s; {:.2} ms each, median {:.2}, 90th percentile {:.2} ({} waits)",
        ms.len() as f64 * n as f64 * one / total / 1e6,
        total / ms.len() as f64,
        ms[ms.len() / 2],
        ms[ms.len() * 9 / 10],
        ms.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, default: f64| args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().expect(name));
    let (ram_gb, secs) = (flag("--ram-gb", 20.0), flag("--secs", 4.0));
    let mut words = args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--"))).map(|(_, a)| a.as_str());
    let path = Path::new(words.next().expect("usage: ssdprobe MODEL.gguf [--ram-gb G] [--secs S] [--span FROM:TO [--copy FILE]] PHASE..."));
    // --span FROM:TO, in GB: raw, scat and part read only the matrices wholly inside these bytes of the experts' file
    // (whole MiB); with --copy FILE they read FILE instead, a copy of those bytes, which the phase `write` makes.
    let span: Option<(u64, u64)> = args.iter().position(|a| a == "--span").map(|i| {
        let mib = |gb: &str| (gb.parse::<f64>().expect("--span FROM:TO, in GB") * 1e9) as u64 >> 20 << 20;
        let (from, to) = args[i + 1].split_once(':').expect("--span FROM:TO, in GB");
        (mib(from), mib(to))
    });
    let copy = args.iter().position(|a| a == "--copy").map(|i| Path::new(&args[i + 1]));
    let g = gguf::read(path).expect("read the model's header");
    // The expert tensors there are, by block and part. A block may have no experts, and experts no gate.
    let tensors: Vec<&gguf::Tensor> = (0..g.int(".block_count") as usize)
        .flat_map(|l| store::PARTS.map(|p| format!("blk.{l}.ffn_{p}_exps.weight")))
        .filter_map(|name| g.tensors.get(&name))
        .collect();
    let first = *tensors.first().expect("a model with experts");
    let experts = first.dims[2] as usize;
    let (matrix, path) = (first.bytes() / experts, first.file.as_path()); // the file of the experts
    // Every expert tensor of the first one's packing and bytes in its file: all of them in a file of IQ4_NL or Q8_0
    // experts; in one of K-quants the gates, the ups and the downs of the layers whose downs are Q4_K too.
    let places: Vec<u64> = tensors
        .iter()
        .filter(|t| t.typ == first.typ && t.bytes() == first.bytes() && t.file == first.file)
        .map(|t| t.offset)
        .flat_map(|at| (0..experts).map(move |e| at + (e * matrix) as u64))
        .collect();
    // Where each tensor's first matrix starts in its page: two neighbours read together share a page unless that is 0
    // and the matrix is whole pages.
    let skews: std::collections::BTreeSet<u64> = places.iter().step_by(experts).map(|at| at % PAGE as u64).collect();
    let name = |p: &Path| p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    println!("{} expert tensors of {experts} matrices of {matrix} bytes ({:.3} pages) in {}; where a tensor's first matrix starts in its page: {skews:?}", places.len() / experts, matrix as f64 / PAGE as f64, name(path));
    let inside = |at: u64, len: usize| span.is_none_or(|(from, to)| at >= from && at + len as u64 <= to);
    let (read, shift) = match copy {
        Some(copy) => (copy, span.expect("--copy FILE needs --span FROM:TO").0),
        None => (path, 0),
    };
    if let Some((from, to)) = span {
        let held = places.iter().filter(|&&at| inside(at, matrix)).count();
        println!("the span: bytes {from} to {to} of {} ({:.2} GB), {held} of the experts' matrices wholly inside ({:.2} GB){}", name(path), (to - from) as f64 / 1e9, (held * matrix) as f64 / 1e9, copy.map_or(String::new(), |c| format!("; read from its copy {}", name(c))));
    }
    let (mut store, mut rng, mut kept): (Option<Store>, u64, Option<File>) = (None, 1, None);
    for phase in words {
        println!("{phase} (free RAM {:.1} GB):", free_gb());
        if (matches!(phase, "line" | "kernel" | "spin" | "one" | "layer") || phase.starts_with("each")) && store.is_none() {
            let t = Instant::now();
            let s = Store::open(path, (ram_gb * 1e9) as usize, None).expect("open the store");
            println!("  store: {} experts in RAM{} in {:.1} s; free RAM {:.1} GB", s.slots, if s.locked { ", locked," } else { ", NOT locked," }, t.elapsed().as_secs_f64(), free_gb());
            store = Some(s);
        }
        match phase {
            "write" => {
                // The span's bytes into the copy, in order, 64 MiB at a time, read and written unbuffered.
                let ((from, to), copy) = (span.expect("write needs --span FROM:TO"), copy.expect("write needs --copy FILE"));
                let source = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path).expect("open the model file");
                let target = OpenOptions::new().write(true).create(true).truncate(true).custom_flags(UNBUFFERED).open(copy).expect("make the copy");
                let mut pages = vec![Page([0; PAGE]); (64 << 20) / PAGE];
                let buf = unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr() as *mut u8, pages.len() * PAGE) };
                let (t, mut at) = (Instant::now(), from);
                while at < to {
                    let n = ((to - at) as usize).min(buf.len()); // whole MiB, as `span` is
                    assert_eq!(source.seek_read(&mut buf[..n], at).expect("read the model file"), n, "a short read at {at}");
                    assert_eq!(target.seek_write(&buf[..n], at - from).expect("write the copy"), n, "a short write at {}", at - from);
                    at += n as u64;
                }
                target.sync_all().expect("flush the copy");
                println!("  {:.2} GB read and written in {:.1} s, in writes of 64 MiB", (to - from) as f64 / 1e9, t.elapsed().as_secs_f64());
            }
            _ if phase.starts_with("part") => {
                // partNxP: N threads, each read one of P pieces of a matrix's pages, at random.
                let mut numbers = phase[4..].split('x').map(|n| n.parse::<u64>().expect("partNxP"));
                let (threads, parts) = (numbers.next().unwrap_or(8), numbers.next().unwrap_or(2));
                let piece = (matrix.div_ceil(PAGE) as u64 / parts) * PAGE as u64;
                let pieces: Vec<u64> = places.iter().filter(|&&at| inside(at, matrix)).flat_map(|&at| (0..parts).map(move |p| (at - shift) / PAGE as u64 * PAGE as u64 + p * piece)).collect();
                let (rate, each) = raw(read, &pieces, piece as usize, secs, threads, false, 1, false);
                println!("  {threads} reads in flight of {:.2} MB, a {parts}th of a matrix: {rate:.2} GB/s; each second: {each}", piece as f64 / 1e6);
            }
            _ if phase.starts_with("uring") => {
                // uringN or uringNxK: single-thread io_uring keeping N reads in flight of K neighbouring matrices.
                let mut numbers = phase.trim_start_matches(char::is_alphabetic).split('x').map(|n| n.parse::<usize>().expect("uringN or uringNxK"));
                let (qd, run) = (numbers.next().unwrap_or(8), numbers.next().unwrap_or(1));
                let firsts: Vec<u64> = places.iter().enumerate().filter(|&(i, &at)| i % experts + run <= experts && inside(at, run * matrix)).map(|(_, &at)| at - shift).collect();
                let (rate, each, enters, meta) = raw_uring(read, &firsts, matrix, secs, qd, run);
                println!("  io_uring QD={qd} of {run} matrices, {:.2} MB each ({meta}, {enters} enter syscalls): {rate:.2} GB/s; each second: {each}", (run * matrix) as f64 / 1e6);
            }
            _ if phase.starts_with("raw") || phase.starts_with("grid") || phase.starts_with("scat") => {
                // rawN, rawNxK, scatNxK, gridN: N threads (8), K neighbouring matrices a read (1).
                let (grid, scatter) = (phase.starts_with("grid"), phase.starts_with("scat"));
                let mut numbers = phase.trim_start_matches(char::is_alphabetic).split('x').map(|n| n.parse::<usize>().expect("rawN, rawNxK, scatNxK or gridN"));
                let (threads, run) = (numbers.next().unwrap_or(8) as u64, numbers.next().unwrap_or(1));
                // A read's first matrix: one whose run of `run` stays inside its tensor (and the span).
                let firsts: Vec<u64> = places.iter().enumerate().filter(|&(i, &at)| i % experts + run <= experts && inside(at, run * matrix)).map(|(_, &at)| at - shift).collect();
                let (rate, each) = raw(read, &firsts, matrix, secs, threads, grid, run, scatter);
                println!("  {threads} reads in flight of {run} matrices, {:.2} MB each{}: {rate:.2} GB/s; each second: {each}", (run * matrix) as f64 / 1e6, if scatter { ", each matrix to its own place" } else { "" });
            }
            "warm" => {
                // As Model::open: VRAM's hot set (about 980 experts in exact mode), then RAM's first set.
                let warm = tiers::Trace::read(Path::new(&args[args.iter().position(|a| a == "--warm").expect("warm needs --warm FILE") + 1])).unwrap();
                let (hot, recent) = tiers::plan(&warm, 980);
                let slots = (ram_gb * 1e9) as usize / (3 * matrix.div_ceil(PAGE) * PAGE);
                let ram = &recent[recent.len().saturating_sub(slots)..];
                let at = |ids: Vec<usize>| -> Vec<u64> { ids.iter().flat_map(|&id| (0..3).map(move |p| (id / experts * 3 + p) * experts + id % experts)).map(|i| places[i]).collect() };
                let all = places.len() / 3;
                for (name, ids) in [
                    ("VRAM's hot set, read at every start", (0..all).filter(|&id| hot[id]).collect::<Vec<_>>()),
                    ("RAM's first set, read at every start", ram.iter().map(|&id| id as usize).collect()),
                    ("the rest, read only when missed", (0..all).filter(|&id| !hot[id] && !ram.contains(&(id as u32))).collect()),
                ] {
                    let n = ids.len();
                    let (rate, _) = raw(path, &at(ids), matrix, secs, 8, false, 1, false);
                    println!("  {name} ({n} experts): {rate:.2} GB/s");
                }
            }
            "lat" => {
                // One page at a time from random pages of the experts' matrices: how long the drive
                // takes to answer, over all of them and then within four windows of 0.5 GB.
                let file = OpenOptions::new().read(true).custom_flags(UNBUFFERED).open(path).unwrap();
                let mut page = [Page([0; PAGE])];
                let buf = unsafe { std::slice::from_raw_parts_mut(page.as_mut_ptr() as *mut u8, PAGE) };
                let mut sorted = places.clone();
                sorted.sort();
                let window = 500_000_000 / matrix;
                let mut spans = vec![("all of them".to_string(), &sorted[..])];
                for k in [1, 3, 5, 7] {
                    let from = sorted.len() * k / 8;
                    spans.push((format!("0.5 GB from {:.1} GB", sorted[from] as f64 / 1e9), &sorted[from..from + window]));
                }
                for (name, span) in spans {
                    let (t0, mut us) = (Instant::now(), vec![]);
                    while t0.elapsed().as_secs_f64() < secs {
                        rng = mix(rng);
                        let at = span[(rng % span.len() as u64) as usize] + (mix(rng) % matrix as u64);
                        let t = Instant::now();
                        file.seek_read(buf, at / PAGE as u64 * PAGE as u64).unwrap();
                        us.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                    us.sort_by(f64::total_cmp);
                    println!("  {name}: 4 KB reads one at a time, us: median {:.0}, 10th percentile {:.0}, 90th {:.0} ({} reads)", us[us.len() / 2], us[us.len() / 10], us[us.len() * 9 / 10], us.len());
                }
            }
            _ if phase.starts_with("win") => {
                // raw at 8 threads within a window of N GB of the matrices, a quarter into the file.
                let mut sorted = places.clone();
                sorted.sort();
                let (gb, from) = (phase[3..].parse::<f64>().expect("winN: N GB"), sorted.len() / 4);
                let span = &sorted[from..(from + (gb * 1e9) as usize / matrix).min(sorted.len())];
                let (rate, each) = raw(path, span, matrix, secs, 8, false, 1, false);
                println!("  {gb} GB from {:.1} GB: {rate:.2} GB/s; each second: {each}", span[0] as f64 / 1e9);
            }
            "slices" => {
                let mut sorted = places.clone();
                sorted.sort();
                for part in sorted.chunks(sorted.len().div_ceil(8)) {
                    let (rate, _) = raw(path, part, matrix, secs, 8, false, 1, false);
                    println!("  matrices from {:.1} to {:.1} GB into the file: {rate:.2} GB/s", part[0] as f64 / 1e9, (part[part.len() - 1] + matrix as u64) as f64 / 1e9);
                }
            }
            "faultcold" => faultcold(read, secs),
            "line" => line(store.as_mut().unwrap(), &mut rng, secs, 0, 0),
            "kernel" => line(store.as_mut().unwrap(), &mut rng, secs, 6, 0),
            "spin" => line(store.as_mut().unwrap(), &mut rng, secs, 0, 11),
            "one" => wait_each(store.as_mut().unwrap(), &mut rng, secs, 1),
            _ if phase.starts_with("each") => wait_each(store.as_mut().unwrap(), &mut rng, secs, phase[4..].parse().expect("eachN: N experts at a time")),
            "layer" => {
                let used = store.as_ref().unwrap().per_token;
                wait_each(store.as_mut().unwrap(), &mut rng, secs, used)
            }
            "load" => {
                let (t, mut file, mut bytes) = (Instant::now(), File::open(path).unwrap(), 0);
                for (name, tensor) in &g.tensors {
                    if name.contains("_exps.") || name == "token_embd.weight" || ![gguf::F32, gguf::Q8_0].contains(&tensor.typ) {
                        continue;
                    }
                    let mut v = vec![0u8; tensor.bytes()];
                    file.seek(SeekFrom::Start(tensor.offset)).unwrap();
                    file.read_exact(&mut v).unwrap();
                    bytes += v.len();
                }
                println!("  {:.2} GB through a buffered handle in {:.1} s, closed", bytes as f64 / 1e9, t.elapsed().as_secs_f64());
            }
            "open" => {
                let mut file = File::open(path).unwrap();
                let mut v = vec![0u8; 64 << 20];
                file.seek(SeekFrom::Start(g.tensor("output.weight", gguf::Q8_0).offset)).unwrap();
                file.read_exact(&mut v).unwrap();
                kept = Some(file);
                println!("  64 MB through a buffered handle, kept open");
            }
            _ => panic!("no phase {phase}"),
        }
    }
    drop(kept);
}
