//! kbench nemo direct [ROUNDS]: experts of NemoChonk-Nano's size taken from RAM as the file stores them and laid out as the
//! kernels read them, into RAM or straight into VRAM that the CPU writes: by number of threads and by the way it is stored, on an
//! idle card and beside copies inside VRAM. The bytes are read back.
//!
//! On a Ryzen 7 7800X3D and an RX 7900 GRE, PCIe 4.0 x16, the link takes 22.5 GB/s of what the CPU writes, 148 us an expert, whatever
//! the way: one thread reaches 14.5, two 20.5, three 21.9 and four 22.2 to 22.4 with `pack_two` as the engine has it. Reading
//! the last word back costs nothing that shows, nor does work inside VRAM. Into RAM it is 31.5 GB/s from three threads on.

use keyhole_engine::gpu::{self, Gpu};
use keyhole_engine::kquant_kernels::pack_two;
use keyhole_engine::kquants::Kq;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

const FF: usize = 4096;
const LATENT: usize = 768;
const BLOCKS: usize = FF * LATENT / 32;
/// Bytes of a matrix in the file and in VRAM.
const FILE: usize = 17 * BLOCKS;
const ROOM: usize = 17 * BLOCKS;
/// Experts the packing comes from, more than any cache holds, and places it goes to.
const POOL: usize = 300;
const PLACES: usize = 48;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    /// `pack_two`, as the engine has it.
    Plain,
    /// Four blocks' codes a store of 64 bytes past the caches, the exponents gathered into lines of 64.
    Lines,
    /// The same with four stores of 16 bytes a line.
    Quarters,
}

#[target_feature(enable = "avx512f")]
unsafe fn matrix(src: &[u8], to: *mut u8, way: Way) {
    use std::arch::x86_64::*;
    #[repr(align(64))]
    struct Line([u8; 64]);
    let mut own = Line([0; 64]);
    for (n, some) in src.chunks_exact(17 * 64).enumerate() {
        let (from, codes) = (some.as_ptr(), to.add(1024 * n));
        for k in 0..64 {
            own.0[k] = *from.add(17 * k);
        }
        for k in 0..16 {
            let block = |j: usize| _mm_loadu_si128(from.add(17 * (4 * k + j) + 1) as *const _);
            if way == Way::Lines {
                let low = _mm256_inserti128_si256(_mm256_castsi128_si256(block(0)), block(1), 1);
                let high = _mm256_inserti128_si256(_mm256_castsi128_si256(block(2)), block(3), 1);
                _mm512_stream_si512(codes.add(64 * k) as *mut _, _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1));
            } else {
                (0..4).for_each(|j| _mm_stream_si128(codes.add(64 * k + 16 * j) as *mut _, block(j)));
            }
        }
        _mm512_stream_si512(to.add(16 * BLOCKS + 64 * n) as *mut _, _mm512_load_si512(own.0.as_ptr() as *const _));
    }
}

/// Lays `count` experts out on `threads` threads, each expert's last word read back where `back` says so: GB a second.
fn pack(source: &[u8], to: usize, count: usize, threads: usize, way: Way, back: bool) -> f64 {
    let next = AtomicUsize::new(0);
    let t = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= count {
                        break;
                    }
                    let expert = &source[k * 37 % POOL * 2 * FILE..][..2 * FILE];
                    let room = (to + k % PLACES * 2 * ROOM) as *mut u8;
                    // Safety: a place has one writer at a time as long as there are more places than threads.
                    unsafe {
                        match way {
                            Way::Plain => pack_two([(&expert[..FILE], Kq::Mxfp4), (&expert[FILE..], Kq::Mxfp4)], LATENT, FF, std::slice::from_raw_parts_mut(room, 2 * ROOM)).unwrap(),
                            way => {
                                matrix(&expert[..FILE], room, way);
                                matrix(&expert[FILE..], room.add(ROOM), way);
                            }
                        }
                        match back {
                            true => gpu::landed(room.add(2 * ROOM - 4)),
                            false => gpu::wrote_host(),
                        }
                    }
                }
            });
        }
    });
    (count * 2 * ROOM) as f64 / t.elapsed().as_secs_f64() / 1e9
}

pub fn direct(rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let mut source = vec![0u8; POOL * 2 * FILE];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for w in source.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w.copy_from_slice(&x.to_le_bytes());
    }
    source.iter_mut().step_by(17).for_each(|e| *e = 100 + *e % 50);
    let bytes = (PLACES * 2 * ROOM) as u64;
    let (_ram, ram) = gpu.host_storage(bytes, false);
    let (vram, _, _, bar) = gpu.vram_mapped(bytes).expect("VRAM the CPU writes (Resizable BAR on?)");
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("kbench nemo direct: experts of {:.2} MB, {rounds} rounds of 240 a number, GB/s of what is written, the median", 2.0 * ROOM as f64 / 1e6);
    let load = [0, 1].map(|_| gpu.buffer(512 << 20, wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST));
    for loaded in [false, true] {
        for (name, to, way, back) in [
            ("RAM, as it is", ram as usize, Way::Plain, false),
            ("VRAM, as it is", bar as usize, Way::Plain, true),
            ("VRAM, 64 bytes a store", bar as usize, Way::Lines, true),
            ("VRAM, no word read back", bar as usize, Way::Lines, false),
            ("VRAM, 16 bytes a store", bar as usize, Way::Quarters, true),
            ("RAM, 64 bytes a store", ram as usize, Way::Lines, false),
        ] {
            if way != Way::Plain && !crate::cpu::avx512() {
                continue; // `matrix` is of AVX-512
            }
            let line: Vec<String> = [1, 2, 3, 4, 6, 8, 12, 16]
                .iter()
                .map(|&threads| {
                    let one = |_| {
                        if loaded {
                            let mut enc = gpu.device.create_command_encoder(&Default::default());
                            (0..32).for_each(|i| enc.copy_buffer_to_buffer(&load[i % 2], 0, &load[1 - i % 2], 0, 512 << 20));
                            gpu.queue.submit([enc.finish()]);
                        }
                        let rate = pack(&source, to, 240, threads, way, back);
                        gpu.wait();
                        rate
                    };
                    format!("{threads}: {:.1}", median((0..rounds).map(one).collect()))
                })
                .collect();
            println!("  into {name}{}, by threads {}", if loaded { ", beside copies inside VRAM" } else { "" }, line.join(", "));
        }
    }
    // What lies in VRAM, copied back into RAM, against `pack_two` in ordinary memory.
    let (back, at) = gpu.host(bytes, true);
    for way in [Way::Plain, Way::Lines, Way::Quarters] {
        pack(&source, bar as usize, PLACES, 8, way, true);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&vram, 0, &back, 0, bytes);
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let mut want = vec![0u8; bytes as usize];
        pack(&source, want.as_mut_ptr() as usize, PLACES, 8, Way::Plain, false);
        // Safety: the copy is done.
        println!("  {way:?}: the bytes are {}", if unsafe { std::slice::from_raw_parts(at, bytes as usize) } == &want[..] { "the same" } else { "OTHERS" });
    }
}
