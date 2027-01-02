//! kbench bar: a pass's moves into VRAM, packed by the CPU (`split`) into RAM for the copy engine
//! to copy from, as the engine packs them now, or straight into VRAM through the card's BAR
//! (`Gpu::vram_mapped`); each alone, and as a pass makes them, beside the copy engine's copies
//! out of VRAM; and the bytes so written, read back. Flash-Next's experts in IQ4_NL
//! (docs/qwen4exp.md section 3), from a pool larger than the processor's caches.

use keyhole_engine::gpu::{Copying, Dma, Gpu};
use keyhole_engine::mxfp4::{split, split_into};
use std::sync::Barrier;
use std::time::Instant;

const HEAD: usize = 2; // IQ4_NL: a block's scale, then its 32 weights in 16 bytes
const BODY: usize = 16;
const MATRIX: usize = 921_600;
const ONE: usize = 3 * MATRIX;
const POOL: usize = 160; // experts the moves come from: 442 MB
const CHUNK: usize = 7; // moves a chunk, as qwen4/moves.rs gives them

/// How a matrix is split into its place.
#[derive(Clone, Copy, PartialEq)]
enum How {
    Plain,    // `split`, as the engine packs now
    Streamed, // a piece split in a scratch, then stored past the caches 64 bytes a store
}

/// What a kernel reads of VRAM the CPU writes (`Gpu::vram_mapped`) against VRAM alone: the best
/// of `kbench mem`'s reads over 1 GB, and over 32 MB, which the card's cache holds.
fn reads(gpu: &Gpu) {
    let pool = gpu.stamps(2);
    let pipe = gpu.kernel(&crate::mem::SUM.replace("WG", "256u").replace("GRID", "1u").replace("LOADS", "4u"), &[]);
    let out = gpu.storage(64 << 20);
    for (name, buffer) in [("VRAM alone", gpu.vram_raw(1 << 30).expect("VRAM").0), ("VRAM by BAR", gpu.vram_mapped(1 << 30).expect("VRAM by BAR").0)] {
        let mut line = format!("  a kernel's read of {name}:");
        for size in [32u64 << 20, 1 << 30] {
            let entries = [wgpu::BindGroupEntry { binding: 0, resource: crate::mem::binding(&buffer, size) }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }];
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let (best, median) = crate::step::timed(gpu, pool, 9, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1280, 1, 1);
            });
            line += &format!(" {} MB at {:.0} GB/s (best {:.0}),", size >> 20, size as f64 / median / 1e9, size as f64 / best / 1e9);
        }
        println!("{}", line.trim_end_matches(','));
    }
}

pub fn bar(moves: usize, rounds: usize) {
    crate::cpu::needs_avx512("bar"); // `stream`
    let gpu = Gpu::new().expect("a GPU");
    reads(&gpu);
    let dma = gpu.dma.clone().expect("a copy engine (KEYHOLE_DMA unset)");
    let bytes = (moves * ONE) as u64;
    let mut source = vec![0u8; POOL * ONE];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for w in source.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w.copy_from_slice(&x.to_le_bytes());
    }
    let (_ram, ram_at, ram) = gpu.host_raw(bytes, false); // `moved_host`
    let (_back, back_at, back) = gpu.host_raw(bytes, true); // `back`
    let (_slots, slots, _) = gpu.vram_raw(bytes).expect("VRAM"); // slots of VRAM alone, as the engine's are now
    let (_bar, bar, _, bar_at) = gpu.vram_mapped(bytes).expect("VRAM the CPU writes (Resizable BAR on?)");
    let picks = |round: usize| -> Vec<usize> { (0..moves).map(|k| (round * moves + k) * 37 % POOL).collect() };
    let mb = bytes as f64 / 1e6;
    println!("kbench bar: {moves} moves a pass ({mb:.1} MB each way), {rounds} rounds a line, the median");

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    // Packing alone, into RAM and into VRAM.
    for (name, to, how) in [("into RAM (as now)", ram_at as usize, How::Plain), ("into VRAM by BAR, split", bar_at as usize, How::Plain), ("into VRAM by BAR, streamed", bar_at as usize, How::Streamed)] {
        let line: Vec<String> = [1, 2, 4, 8, 15]
            .iter()
            .map(|&threads| {
                let ms = median((0..rounds).map(|r| pack(&source, &picks(r), to, threads, how) * 1e3).collect());
                format!("{threads} threads {ms:.2} ms ({:.1} GB/s)", mb / ms)
            })
            .collect();
        println!("  packing {name}: {}", line.join(", "));
    }
    // The copy engine alone.
    let out: Regions = (0..moves).map(|k| (slots, (k * ONE) as u64, back, (k * ONE) as u64, ONE as u64)).collect();
    let into: Regions = (0..moves).map(|k| (ram, (k * ONE) as u64, slots, (k * ONE) as u64, ONE as u64)).collect();
    for (name, regions) in [("out of VRAM into RAM", &out), ("from RAM into VRAM", &into)] {
        let ms = median((0..rounds).map(|_| {
            let t0 = Instant::now();
            dma.wait(unsafe { dma.copy(regions, false) });
            t0.elapsed().as_secs_f64() * 1e3
        }).collect());
        println!("  the copy engine alone, {name}: {ms:.2} ms ({:.1} GB/s)", mb / ms);
    }
    // A pass's moves: the copies out given at once; then, as now, each chunk packed into RAM and its
    // copies into VRAM given; or each chunk packed into VRAM by BAR once its slots are copied out.
    // Idle, and with wgpu's queue copying VRAM into VRAM meanwhile, as the draft steps' kernels read
    // it (the copy engine copied at about 21 GB/s beside them, results/drafting.md).
    let load = [0, 1].map(|_| gpu.buffer(512 << 20, wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST));
    for loaded in [false, true] {
        for threads in [4, 8, 15] {
            for (name, bar_way) in [("as now", false), ("by BAR", true)] {
                let (mut packed, mut all) = (vec![], vec![]);
                for r in 0..rounds {
                    if loaded {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        (0..6).for_each(|i| enc.copy_buffer_to_buffer(&load[i % 2], 0, &load[1 - i % 2], 0, 512 << 20));
                        gpu.queue.submit([enc.finish()]);
                        std::thread::sleep(std::time::Duration::from_micros(300)); // the copies under way
                    }
                    let (p, a) = pass(&dma, &source, &picks(r), threads, bar_way, [slots, bar], back, ram, [ram_at as usize, bar_at as usize]);
                    (packed.push(p * 1e3), all.push(a * 1e3));
                    gpu.wait();
                }
                let beside = if loaded { ", beside VRAM's copies" } else { "" };
                println!("  a pass {name}, {threads} threads{beside}: packed {:.2} ms, every copy done {:.2} ms", median(packed), median(all));
            }
        }
    }
    // The bytes: what each way left in VRAM, copied back into RAM, against `split` on the CPU.
    let round = picks(0);
    let mut want = vec![0u8; moves * ONE];
    for (k, &e) in round.iter().enumerate() {
        for part in 0..3 {
            split(&source[e * ONE + part * MATRIX..][..MATRIX], &mut want[k * ONE + part * MATRIX..][..MATRIX], HEAD, BODY);
        }
    }
    for (name, how, vram) in [("as now", How::Plain, slots), ("by BAR, split", How::Plain, bar), ("by BAR, streamed", How::Streamed, bar)] {
        match vram == bar {
            true => {
                pack(&source, &round, bar_at as usize, 4, how);
            }
            false => {
                pack(&source, &round, ram_at as usize, 4, how);
                dma.wait(unsafe { dma.copy(&(0..moves).map(|k| (ram, (k * ONE) as u64, slots, (k * ONE) as u64, ONE as u64)).collect::<Regions>(), false) });
            }
        }
        unsafe { std::ptr::write_bytes(back_at, 0, moves * ONE) };
        dma.wait(unsafe { dma.copy(&(0..moves).map(|k| (vram, (k * ONE) as u64, back, (k * ONE) as u64, ONE as u64)).collect::<Regions>(), true) });
        let got = unsafe { std::slice::from_raw_parts(back_at, moves * ONE) };
        let same = (0..moves).filter(|&k| got[k * ONE..][..ONE] == want[k * ONE..][..ONE]).count();
        println!("  read back, {name}: {same} of {moves} experts the same bytes");
    }
}

type Regions = Vec<(ash::vk::Buffer, u64, ash::vk::Buffer, u64, u64)>;

/// Splits the experts `picks` of `source` into `to`, one after another, the matrices dealt over
/// `threads` threads; returns the seconds from their start to the last one's end.
fn pack(source: &[u8], picks: &[usize], to: usize, threads: usize, how: How) -> f64 {
    let start = Barrier::new(threads + 1);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    for i in (t..3 * picks.len()).step_by(threads) {
                        unsafe { matrix(source, picks, to, i, how) };
                    }
                })
            })
            .collect();
        start.wait();
        let t0 = Instant::now();
        handles.into_iter().for_each(|h| h.join().unwrap());
        t0.elapsed().as_secs_f64()
    })
}

/// Matrix `i` of the moves: matrix i % 3 of expert picks[i / 3], into its place at `to`.
unsafe fn matrix(source: &[u8], picks: &[usize], to: usize, i: usize, how: How) {
    let src = &source[picks[i / 3] * ONE + i % 3 * MATRIX..][..MATRIX];
    let dst = (to + i / 3 * ONE + i % 3 * MATRIX) as *mut u8;
    match how {
        How::Plain => split(src, std::slice::from_raw_parts_mut(dst, MATRIX), HEAD, BODY),
        How::Streamed => split_streamed(src, dst),
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// A pass's moves (module documentation): returns the seconds until the last chunk is packed, and
/// until every copy is done too. `vram`: the slots as now and the BAR's; `at`: RAM's and the BAR's
/// addresses.
#[allow(clippy::too_many_arguments)]
fn pass(dma: &Dma, source: &[u8], picks: &[usize], threads: usize, bar_way: bool, vram: [ash::vk::Buffer; 2], back: ash::vk::Buffer, ram: ash::vk::Buffer, at: [usize; 2]) -> (f64, f64) {
    let (moves, slots, to) = (picks.len(), vram[bar_way as usize], at[bar_way as usize]);
    let chunks: Vec<std::ops::Range<usize>> = (0..moves).step_by(CHUNK).map(|a| a..(a + CHUNK).min(moves)).collect();
    let region = |k: usize, from: ash::vk::Buffer, to: ash::vk::Buffer| (from, (k * ONE) as u64, to, (k * ONE) as u64, ONE as u64);
    let how = if bar_way { How::Streamed } else { How::Plain };
    let t0 = Instant::now();
    // Out first, as the engine gives them: at once as now, by chunk with the BAR (each chunk's
    // slots are written once its copies are done).
    let outs: Vec<Copying> = match bar_way {
        false => vec![unsafe { dma.copy(&(0..moves).map(|k| region(k, slots, back)).collect::<Regions>(), false) }],
        true => chunks.iter().map(|c| unsafe { dma.copy(&c.clone().map(|k| region(k, slots, back)).collect::<Regions>(), false) }).collect(),
    };
    let (sync, mut first) = (Barrier::new(threads), Some(outs));
    let (ins, packed) = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (sync, chunks, outs) = (&sync, &chunks, if t == 0 { first.take() } else { None });
                s.spawn(move || {
                    let mut outs = outs.map(|o| o.into_iter());
                    let mut ins = vec![];
                    for c in chunks {
                        if let (true, Some(outs)) = (bar_way, outs.as_mut()) {
                            dma.wait(outs.next().expect("a chunk's copies out"));
                        }
                        sync.wait();
                        for i in (3 * c.start + t..3 * c.end).step_by(threads) {
                            unsafe { matrix(source, picks, to, i, how) };
                        }
                        sync.wait();
                        if t == 0 && !bar_way {
                            ins.push(unsafe { dma.copy(&c.clone().map(|k| region(k, ram, slots)).collect::<Regions>(), false) });
                        }
                    }
                    (ins, outs.map(|o| o.collect::<Vec<Copying>>()).unwrap_or_default())
                })
            })
            .collect();
        let mut done = vec![];
        for h in handles {
            let (ins, left) = h.join().unwrap();
            done.extend(left);
            done.extend(ins);
        }
        (done, t0.elapsed().as_secs_f64())
    });
    ins.into_iter().for_each(|w| dma.wait(w));
    (packed, t0.elapsed().as_secs_f64())
}

#[repr(align(64))]
struct Lines<const N: usize>([u8; N]);

/// `split` of one matrix into write-combined memory at `to`: a piece of blocks at a time split
/// in a scratch the caches hold, then stored past them, 64 bytes a store, and a fence.
unsafe fn split_streamed(src: &[u8], to: *mut u8) {
    const PIECE: usize = 1024; // blocks: 16 KiB of bodies, 2 KiB of heads
    let blocks = src.len() / (HEAD + BODY);
    let (mut bodies, mut heads) = (Lines([0u8; PIECE * BODY]), Lines([0u8; PIECE * HEAD]));
    let mut first = 0;
    while first < blocks {
        let n = PIECE.min(blocks - first);
        split_into(&src[first * (HEAD + BODY)..(first + n) * (HEAD + BODY)], &mut bodies.0[..n * BODY], &mut heads.0[..n * HEAD], HEAD, BODY);
        stream(&bodies.0[..n * BODY], to.add(first * BODY));
        stream(&heads.0[..n * HEAD], to.add(blocks * BODY + first * HEAD));
        first += n;
    }
    std::arch::x86_64::_mm_sfence();
}

/// `bytes` to `to`: non-temporal stores of 64 bytes where `to` is on a line's boundary, the rest
/// ordinary ones.
#[target_feature(enable = "avx512f")]
unsafe fn stream(bytes: &[u8], to: *mut u8) {
    use std::arch::x86_64::*;
    let lead = ((to as usize).wrapping_neg() % 64).min(bytes.len());
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, lead);
    let lines = (bytes.len() - lead) / 64;
    for i in 0..lines {
        let at = lead + i * 64;
        _mm512_stream_si512(to.add(at) as *mut _, _mm512_loadu_si512(bytes.as_ptr().add(at) as *const _));
    }
    let done = lead + lines * 64;
    std::ptr::copy_nonoverlapping(bytes.as_ptr().add(done), to.add(done), bytes.len() - done);
}
