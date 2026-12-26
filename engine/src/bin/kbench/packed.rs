//! `kbench packed`: the CPU's experts of NemoChonk-Nano in ggml's packings (keyhole_engine::lanes), out of RAM, beside MXFP4's and beside
//! a plain read of the same bytes.
//!
//! No model file. For each packing a pool of experts with `up` (4,096 x 768) and `down` (768 x 4,096) in it, random codes, and of the hidden
//! values four of five are 0, a third of the groups of eight all of them. The calls go through the pool in a random order, so that no expert
//! is still in the processor's cache when its turn comes.
//!
//!   kbench packed [GB] [GAP_US] [PACKINGS] [POSITIONS]
//!       PACKINGS by commas (all: MXFP4 and the seven of the experts); POSITIONS by commas (1,2,4). us an expert at the median, `down` as the file
//!       has it and by its columns (lanes/lines.rs; MXFP4's lanes/columns.rs): of calls of three experts, of two and of one, and of three that the
//!       caches hold; and of a plain read

use crate::cpu::{median, sum};
use crate::model::Rng;
use keyhole_engine::cpu::{run, task_rows};
use keyhole_engine::kquants::Kq;
use keyhole_engine::lanes::{self, columns, columns::LINE, lines, Down, Job, Kind, Matrix, Work};
use std::hint::{black_box, spin_loop};
use std::time::Instant;

const N: usize = 768;
const FF: usize = 4096;

fn random(r: &mut Rng, to: &mut [u8]) {
    for eight in to.chunks_mut(8) {
        eight.copy_from_slice(&r.next().to_le_bytes()[..eight.len()]);
    }
}

/// Whether the hidden value of a row of expert `e`'s `up` is to be above 0. Other rows for each expert, as in a model: one list
/// for all of them is one that a processor could learn, and foresee every jump that hangs on it.
fn lives(e: usize, row: usize) -> bool {
    let of = |v: usize| (((e as u64) << 32 | v as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    of(row / 8) % 3 > 0 && of(row + 7777) % 10 < 3
}

/// Makes the weights of a row of random blocks all of one sign, or for IQ1 most of them.
fn sign(kq: Kq, row: &mut [u8], above: bool) {
    let d: u16 = if above { 0x1400 } else { 0x9400 };
    for b in row.chunks_exact_mut(kq.block_bytes()) {
        match kq {
            Kq::Mxfp4 => {
                b.chunks_exact_mut(17).for_each(|u| u[1..].iter_mut().for_each(|c| *c = *c & 0x77 | if above { 0 } else { 0x88 }));
                continue;
            }
            Kq::Iq3s => b[74..106].fill(0),
            Kq::Iq3xxs => (0..8).for_each(|u| (b[66 + 4 * u..][..3].fill(0), b[69 + 4 * u] &= 0xf0).0),
            Kq::Iq2s => b[34..66].fill(0),
            Kq::Iq2xs => (0..32).for_each(|k| b[3 + 2 * k] &= 1),
            Kq::Iq2xxs => (0..8).for_each(|u| (b[6 + 8 * u..][..3].fill(0), b[9 + 8 * u] &= 0xf0).0),
            Kq::Iq1s => (0..8).for_each(|u| b[35 + 2 * u] &= 0x7f),
            Kq::Iq1m => b[32..48].iter_mut().for_each(|c| *c &= 0x77),
            other => panic!("no expert is in {}", other.name()),
        }
        set_d(kq, b, d);
    }
}

fn set_d(kq: Kq, b: &mut [u8], d: u16) {
    match kq {
        Kq::Mxfp4 => b.iter_mut().step_by(17).for_each(|e| *e = 119 + *e % 7),
        Kq::Iq1m => (0..4).for_each(|i| b[49 + 2 * i] = b[49 + 2 * i] & 0x0f | ((d >> (4 * i) & 15) as u8) << 4),
        _ => b[..2].copy_from_slice(&d.to_le_bytes()),
    }
}

fn us(f: impl FnOnce()) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1e6
}

pub fn packed(gb: f64, gap_us: f64, names: Option<&str>, positions: Option<&str>) {
    let all = [Kq::Mxfp4, Kq::Iq3s, Kq::Iq3xxs, Kq::Iq2s, Kq::Iq2xs, Kq::Iq2xxs, Kq::Iq1m, Kq::Iq1s];
    let kinds: Vec<Kq> = all.into_iter().filter(|kq| names.map_or(true, |n| n == "all" || n.split(',').any(|n| n.eq_ignore_ascii_case(kq.name())))).collect();
    let positions: Vec<usize> = positions.unwrap_or("1,2,4").split(',').map(|n| n.parse().expect("POSITIONS: numbers by commas")).collect();
    println!("by {}, us an expert at the median, {gap_us} us between two calls", keyhole_engine::simd::simd().word());
    println!("{:>8} {:>5} {:>9} | {:^32} | {:^32} | {:^16}", "", "", "", "`down` by rows", "`down` by columns", "a plain read");
    println!("{:>8} {:>5} {:>9} | {:>7} {:>7} {:>7} {:>8} | {:>7} {:>7} {:>7} {:>8} | {:>8} {:>7}", "packing", "MB", "positions", "three", "two", "one", "cached", "three", "two", "one", "cached", "three", "one");
    for kq in kinds {
        let half = FF * N / 256 * kq.block_bytes();
        let count = ((gb * 1e9) as usize / (2 * half)).max(64);
        let kind = if kq == Kq::Mxfp4 { Kind::Mxfp4 } else { Kind::Kq(kq) };
        let turned = if kq == Kq::Mxfp4 { columns::takes(N) } else { lines::takes(kind, N) };
        // From a line's beginning on, as columns want it.
        let mut bytes = vec![0u8; count * 2 * half + 64];
        let skip = bytes.as_ptr().align_offset(64);
        let place = bytes[skip..].as_mut_ptr() as usize;
        run(count, &|e| {
            // Safety: each task has an expert of its own.
            let own = unsafe { std::slice::from_raw_parts_mut((place + 2 * e * half) as *mut u8, 2 * half) };
            random(&mut Rng::new(1 + e as u64), own);
            own.chunks_exact_mut(kq.block_bytes()).for_each(|b| set_d(kq, b, 0x1555));
            own[..half].chunks_exact_mut(half / FF).enumerate().for_each(|(row, w)| sign(kq, w, lives(e, row)));
            // Those of odd numbers by columns.
            if e % 2 == 1 && turned {
                let mut turned = vec![0; half];
                let part = half / if kq == Kq::Mxfp4 { N / LINE } else { N / lines::ROWS };
                own[half..].chunks_exact(part).zip(turned.chunks_exact_mut(part)).for_each(|(from, to)| if kq == Kq::Mxfp4 { assert!(columns::turn(from, to)) } else { lines::turn(from, to) });
                own[half..].copy_from_slice(&turned);
            }
        });
        let of = |e: usize| &bytes[skip + 2 * e * half..][..2 * half];
        let (mut r, mut order) = (Rng::new(5), (0..count).collect::<Vec<usize>>());
        (1..count).rev().for_each(|i| order.swap(i, (r.next() % (i as u64 + 1)) as usize));
        let mut turn = 0;
        let mut next = |odd: usize| loop {
            turn = (turn + 1) % count;
            if order[turn] % 2 == odd {
                return order[turn];
            }
        };
        let most = *positions.iter().max().unwrap();
        let z: Vec<f32> = (0..most * N).map(|_| r.unit() as f32).collect();
        let (mut work, mut out) = (Work::default(), vec![0f32; 3 * most * N]);
        for &m in &positions {
            let (from, to): (Vec<u32>, Vec<u32>) = ((0..m as u32).collect(), (0..3 * m as u32).collect());
            let mut call = |picks: &[usize]| {
                let jobs: Vec<Job> = picks
                    .iter()
                    .enumerate()
                    .map(|(j, &e)| {
                        let down = &of(e)[half..];
                        let down = match kq {
                            _ if e % 2 == 0 => Down::ByRows(Matrix::stored(kind, N, FF, down)),
                            Kq::Mxfp4 => Down::ByColumns(N, FF, down),
                            _ => Down::ByLines(kq, N, FF, down),
                        };
                        Job { up: Matrix::stored(kind, FF, N, &of(e)[..half]), down, from: &from, to: &to[j * m..][..m] }
                    })
                    .collect();
                gap(gap_us);
                us(|| lanes::experts(&jobs, &z, &mut out, &mut work).expect("sound experts")) / picks.len() as f64
            };
            let mut times = vec![vec![]; 10];
            for turn in 0..if m == 1 { 160 } else { 80 } {
                let mut row = vec![];
                for odd in 0..2 {
                    if odd == 1 && !turned {
                        row.extend([f64::NAN; 4]);
                        continue;
                    }
                    let picks = [0; 3].map(|_| next(odd));
                    let three = call(&picks);
                    let again = call(&picks);
                    row.extend([three, call(&[next(odd), next(odd)]), call(&[next(odd)]), again]);
                }
                for n in [3, 1] {
                    let some: Vec<&[u8]> = (0..n).map(|_| of(next(0))).collect();
                    gap(gap_us);
                    row.push(us(|| read(&some)) / n as f64);
                }
                if turn >= 10 {
                    times.iter_mut().zip(row).for_each(|(t, v)| t.push(v));
                }
            }
            let t: Vec<String> = times.iter().map(|t| Some(median(t)).filter(|t| !t.is_nan()).map_or("-".into(), |t| format!("{t:.1}"))).collect();
            println!("{:>8} {:>5.2} {m:>9} | {:>7} {:>7} {:>7} {:>8} | {:>7} {:>7} {:>7} {:>8} | {:>8} {:>7}", kq.name(), 2.0 * half as f64 / 1e6, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9]);
        }
        core(kind, of(0), &z[..N], &work.hidden[..FF]);
        let zeros = work.hidden[..FF].iter().filter(|v| **v == 0.0).count();
        assert!((FF * 7 / 10..FF * 9 / 10).contains(&zeros), "{zeros} of {FF} hidden values are 0");
        black_box(&out);
    }
}

/// A task of `up` and one of `down` on this thread alone, out of its cache: ns for 16 weights at the fastest tenth; and what it takes to turn a
/// `down` to stand by its columns, and back.
fn core(kind: Kind, expert: &[u8], z: &[f32], hidden: &[f32]) {
    if !lines::takes(kind, N) {
        return;
    }
    let by_rows = lanes::packed::takes(keyhole_engine::simd::simd(), kind);
    let half = expert.len() / 2;
    let fastest = |f: &mut dyn FnMut()| {
        let mut times: Vec<f64> = (0..400).map(|_| us(&mut *f)).collect();
        times.sort_by(f64::total_cmp);
        times[40] * 1e3
    };
    let mut line = String::new();
    for m in [1, 2, 4] {
        let up = Matrix::stored(kind, 128, N, &expert[..half / FF * 128]);
        let mut ys = vec![vec![0f32; 128]; m];
        let a = fastest(&mut || lanes::product(&up, &vec![z; m], &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>()));
        let down = Matrix::stored(kind, 64, FF, &expert[half..][..half / N * 64]);
        let mut seen = vec![0u32; FF / 32 + 1];
        columns::look(hidden, &mut seen);
        let mut ys = vec![vec![0f32; 64]; m];
        let b = if !by_rows { f64::NAN } else { fastest(&mut || lanes::packed::sparse(&down, 0..64, &vec![hidden; m], &vec![&seen[..]; m], &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>())) };
        line += &format!("   {m}: up {:.3}, down {:.3}", a / (128 * N / 16) as f64, b / (64 * FF / 16) as f64);
    }
    println!("{:>24} one thread, ns for 16 weights, `down` by rows{line}", "");
    if let Kind::Kq(kq) = kind {
        let part = half / (N / lines::ROWS);
        let mut lined = vec![vec![0u8; half + 64]; 2];
        let mut two: Vec<&mut [u8]> = lined.iter_mut().map(|v| { let skip = v.as_ptr().align_offset(64); &mut v[skip..][..half] }).collect();
        let (first, second) = two.split_at_mut(1);
        let turn = fastest(&mut || expert[half..].chunks_exact(part).zip(first[0].chunks_exact_mut(part)).for_each(|(from, to)| lines::turn(from, to)));
        let back = fastest(&mut || first[0].chunks_exact(part).zip(second[0].chunks_exact_mut(part)).for_each(|(from, to)| lines::back(from, to)));
        assert!(second[0][..] == expert[half..]);
        let mut seen = vec![0u32; FF / 32 + 1];
        columns::look(hidden, &mut seen);
        let mut line = String::new();
        for m in [1, 2, 4] {
            let mut ys = vec![vec![0f32; lines::ROWS]; m];
            let a = fastest(&mut || lines::product(kq, &first[0][..part], &vec![hidden; m], &vec![&seen[..]; m], &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>()));
            line += &format!("   {m}: {:.3}", a / (lines::ROWS * FF / 16) as f64);
        }
        println!("{:>24} by columns{line}; turned in {:.0} us, and back in {:.0}", "", turn / 1e3, back / 1e3);
    }
}

/// A plain read of some experts' bytes on all threads, in as many pieces for each matrix as a call of the experts has tasks.
fn read(experts: &[&[u8]]) {
    let parts = 2 * FF.div_ceil(task_rows(FF));
    run(experts.len() * parts, &|task| {
        let (e, part) = (experts[task / parts], task % parts);
        let mine = &e[e.len() * part / parts..e.len() * (part + 1) / parts];
        // Safety: inside the slice.
        black_box(unsafe { sum(mine.as_ptr(), mine.len(), 0) });
    });
}

/// Waits as the caller of a written token does while the card computes.
fn gap(us: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        spin_loop();
    }
}
