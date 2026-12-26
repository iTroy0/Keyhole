//! `kbench lanes`: the CPU's experts in order U (keyhole_engine::lanes), read cold from RAM, beside today's kernel for an
//! expert of the same bytes and a plain read of them.
//!
//! No model file. An expert is NemoChonk-Nano's, 4,096 x 768 and 768 x 4,096 in MXFP4, 3,342,336 bytes; the one beside it is
//! Qwen4-35B-A3B's in Q8_0, three matrices of 512 x 2,048, by the tasks of `cpu::experts_many` and mxfp4.rs's kernel: the
//! same bytes for half the weights. Each lies in a pool of its own and the calls go through it in a random order, so that no
//! expert is still in the processor's cache when its turn comes. KEYHOLE_SIMD chooses the path of both.
//!
//!   kbench lanes [GB] [GAP_US]   a call's time per expert, for a written token's shape (1 to 5 experts, a position each) and
//!                                a prompt's (experts of 4, 16 and 40 positions); the kernels alone on one core; and
//!                                experts whose `down` stands by its columns, a zero's never read

use crate::cpu::{floats, median, sum};
use crate::model::Rng;
use keyhole_engine::cpu::{run, task_rows};
use keyhole_engine::lanes::{self, columns::LINE, Down, Job, Kind, Matrix, Work};
use keyhole_engine::mxfp4::Format;
use std::hint::{black_box, spin_loop};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

const N: usize = 768;
const FF: usize = 4096;
const HALF: usize = FF * N / 32 * 17; // bytes of up, and of down
const EXPERT: usize = 2 * HALF;
const OLD: (usize, usize) = (2048, 512); // Qwen4-35B-A3B's width and an expert's rows
const OLD_PART: usize = OLD.0 * OLD.1 / 32 * 34;

/// Experts one behind another, `room` bytes each, and an order to go through them.
struct Pool {
    bytes: Vec<u8>,
    room: usize,
    order: Vec<usize>,
    next: usize,
}

impl Pool {
    fn new(gb: f64, room: usize, seed: u64, fill: impl Fn(&mut Rng, &mut [u8]) + Sync) -> Pool {
        let count = ((gb * 1e9) as usize / room).max(64);
        let mut bytes = vec![0u8; count * room];
        let at = bytes.as_mut_ptr() as usize;
        run(count, &|e| {
            // Safety: each task has an expert of its own.
            fill(&mut Rng::new(seed + e as u64), unsafe { std::slice::from_raw_parts_mut((at + e * room) as *mut u8, room) })
        });
        let mut r = Rng::new(seed);
        let mut order: Vec<usize> = (0..count).collect();
        for i in (1..count).rev() {
            order.swap(i, (r.next() % (i as u64 + 1)) as usize);
        }
        Pool { bytes, room, order, next: 0 }
    }

    /// The next `count` experts of the order.
    fn take(&mut self, count: usize) -> Vec<usize> {
        (0..count)
            .map(|_| {
                self.next = (self.next + 1) % self.order.len();
                self.order[self.next]
            })
            .collect()
    }

    fn of(&self, e: usize) -> &[u8] {
        &self.bytes[e * self.room..][..self.room]
    }
}

fn random(r: &mut Rng, to: &mut [u8]) {
    for eight in to.chunks_mut(8) {
        eight.copy_from_slice(&r.next().to_le_bytes()[..eight.len()]);
    }
}

/// `experts_many`'s tasks for Q8_0 experts, each on the same `m` positions.
fn old_experts(experts: &[&[u8]], m: usize, x: &[f32], act: &mut [f32], out: &mut [f32]) {
    let (d, ff) = OLD;
    let (row_in, row_out) = (Format::Q8.row_bytes(d), Format::Q8.row_bytes(ff));
    let (rows_in, rows_out) = (task_rows(ff), task_rows(d));
    let (tasks_in, tasks_out) = (ff.div_ceil(rows_in), d.div_ceil(rows_out));
    let half = experts.len() * tasks_in;
    let ready: Vec<AtomicUsize> = experts.iter().map(|_| AtomicUsize::new(0)).collect();
    let (act, out) = (act.as_mut_ptr() as usize, out.as_mut_ptr() as usize);
    // Safety: the tasks write rows of their own, and `down` reads what the tasks it waits for have written.
    let part = |at: usize, len: usize, e: usize, i: usize, rows: &std::ops::Range<usize>| unsafe { std::slice::from_raw_parts_mut((at as *mut f32).add((e * m + i) * len + rows.start), rows.len()) };
    run(half + experts.len() * tasks_out, &|task| {
        if task < half {
            let (e, c) = (task / tasks_in, task % tasks_in);
            let rows = c * rows_in..((c + 1) * rows_in).min(ff);
            let xs: Vec<&[f32]> = (0..m).map(|i| &x[i * d..][..d]).collect();
            let mut gates: Vec<&mut [f32]> = (0..m).map(|i| part(act, ff, e, i, &rows)).collect();
            let mut ups = vec![vec![0f32; rows.len()]; m];
            let w = |part: usize| &experts[e][part * OLD_PART..][rows.start * row_in..rows.end * row_in];
            Format::Q8.gemv_many(w(0), &xs, &mut gates);
            Format::Q8.gemv_many(w(1), &xs, &mut ups.iter_mut().map(|u| &mut u[..]).collect::<Vec<_>>());
            for (gate, up) in gates.iter_mut().zip(&ups) {
                gate.iter_mut().zip(up).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            }
            ready[e].fetch_add(1, Release);
        } else {
            let (e, c) = ((task - half) / tasks_out, (task - half) % tasks_out);
            let rows = c * rows_out..((c + 1) * rows_out).min(d);
            while ready[e].load(Acquire) < tasks_in {
                spin_loop();
            }
            let xs: Vec<&[f32]> = (0..m).map(|i| &*part(act, ff, e, i, &(0..ff))).collect();
            let mut ys: Vec<&mut [f32]> = (0..m).map(|i| part(out, d, e, i, &rows)).collect();
            Format::Q8.gemv_many(&experts[e][2 * OLD_PART..][rows.start * row_out..rows.end * row_out], &xs, &mut ys);
        }
    });
}

/// A plain read of the experts' bytes, shared out as `lanes::experts` shares out their rows.
fn read(experts: &[&[u8]]) {
    let parts = [(task_rows(FF), FF), (task_rows(N), N)].map(|(rows, all)| (rows * (HALF / all), all.div_ceil(rows)));
    let ups = experts.len() * parts[0].1;
    run(ups + experts.len() * parts[1].1, &|task| {
        let (down, task) = (task >= ups, if task >= ups { task - ups } else { task });
        let (bytes, tasks) = parts[down as usize];
        let half = &experts[task / tasks][down as usize * HALF..][..HALF];
        let mine = &half[task % tasks * bytes..((task % tasks + 1) * bytes).min(HALF)];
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

fn us(f: impl FnOnce()) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1e6
}

pub fn lanes(gb: f64, gap_us: f64) {
    let path = keyhole_engine::simd::simd();
    let mut new = Pool::new(gb, EXPERT, 1, |r, to| {
        random(r, to);
        to.iter_mut().step_by(17).for_each(|e| *e = 119 + *e % 7);
    });
    let mut old = Pool::new(gb, EXPERT, 2, |r, to| {
        random(r, to);
        to.chunks_exact_mut(34).for_each(|b| b[1] = 0x20 | b[1] & 0x83); // scales of 2^-7 to 2^-6
    });
    println!("by {}, {} experts of {EXPERT} bytes in each pool, taken in a random order, {gap_us} us between two calls; us of a call at the median and at the fastest tenth, the kinds in turn; each: of an expert and a position (the read: of an expert)", path.word(), new.order.len());
    println!("{:>17} | {:>28} | {:>28} | {:>28}", "", "lanes", "Q8_0", "a plain read");
    println!("{:>7} {:>9} | {:>8} {:>8} {:>10} | {:>8} {:>8} {:>10} | {:>8} {:>8} {:>10}", "experts", "positions", "median", "fast", "each", "median", "fast", "each", "median", "fast", "each");
    let most = 40;
    let (z, x) = (floats(most * N, 3), floats(most * OLD.0, 4));
    let (mut work, mut out) = (Work::default(), vec![0f32; 5 * most * N.max(OLD.0)]);
    let mut act = vec![0f32; 5 * most * OLD.1];
    for (n, m) in [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (1, 4), (4, 4), (1, 16), (4, 16), (1, 40), (4, 40)] {
        let mut times = [vec![], vec![], vec![]];
        let calls = if m == 1 { 120 } else { 40 };
        for call in 0..calls + 5 {
            let (from, to): (Vec<u32>, Vec<u32>) = ((0..m as u32).collect(), (0..(n * m) as u32).collect());
            let picks = new.take(n);
            let jobs: Vec<Job> = picks
                .iter()
                .enumerate()
                .map(|(j, &e)| Job { up: Matrix::stored(Kind::Mxfp4, FF, N, &new.of(e)[..HALF]), down: Down::ByRows(Matrix::stored(Kind::Mxfp4, N, FF, &new.of(e)[HALF..])), from: &from, to: &to[j * m..][..m] })
                .collect();
            gap(gap_us);
            let a = us(|| lanes::experts(&jobs, &z, &mut out, &mut work).expect("sound experts"));
            let others: Vec<usize> = old.take(n);
            let others: Vec<&[u8]> = others.iter().map(|&e| old.of(e)).collect();
            gap(gap_us);
            let b = us(|| old_experts(&others, m, &x, &mut act, &mut out));
            let read_ones = new.take(n);
            let read_ones: Vec<&[u8]> = read_ones.iter().map(|&e| new.of(e)).collect();
            gap(gap_us);
            let c = us(|| read(&read_ones));
            if call >= 5 {
                times.iter_mut().zip([a, b, c]).for_each(|(t, v)| t.push(v));
            }
        }
        let line: Vec<String> = times
            .iter()
            .zip([n * m, n * m, n])
            .map(|(t, parts)| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                format!("{:>8.1} {:>8.1} {:>10.1}", t[t.len() / 2], t[t.len() / 10], t[t.len() / 2] / parts as f64)
            })
            .collect();
        println!("{n:>7} {m:>9} | {}", line.join(" | "));
    }
    black_box(&out);
    core(new.of(0));
    if path == keyhole_engine::simd::Simd::Avx512 {
        columns(gap_us, new);
    }
}

/// The product alone on one core, 64 rows of `up` and 16 of `down` again and again from its cache.
fn core(expert: &[u8]) {
    println!("on one core, from its cache: ns a block of 32 weights and vector at the fastest tenth, the vectors' turning included");
    for (name, m) in [
        ("64 rows of up, 768 columns", Matrix::stored(Kind::Mxfp4, 64, N, &expert[..64 * N / 32 * 17])),
        ("16 rows of down, 4,096 columns", Matrix::stored(Kind::Mxfp4, 16, FF, &expert[HALF..][..16 * FF / 32 * 17])),
    ] {
        let x = floats(16 * FF, 7);
        let line: Vec<String> = [1, 2, 4, 8, 16]
            .iter()
            .map(|&count| {
                let xs: Vec<&[f32]> = (0..count).map(|v| &x[v * m.cols..][..m.cols]).collect();
                let mut ys = vec![vec![0f32; m.rows]; count];
                let mut ys: Vec<&mut [f32]> = ys.iter_mut().map(|y| &mut y[..]).collect();
                let mut times: Vec<f64> = (0..4000 / count).map(|_| us(|| lanes::product(&m, &xs, &mut ys))).collect();
                times.sort_by(f64::total_cmp);
                format!("{count}: {:.2}", times[times.len() / 10] * 1e3 / (m.rows * m.cols / 32 * count) as f64)
            })
            .collect();
        println!("  {name:<32} {}", line.join("  "));
    }
}

/// What `down` by its columns (lanes/columns.rs) brings: the same experts so and by rows, in turn, with 83 of 100
/// hidden values 0; and what turning one takes.
fn columns(gap_us: f64, mut pool: Pool) {
    let lines = N / LINE;
    let half: Vec<usize> = (0..pool.order.len()).collect();
    let (at, spent) = (pool.bytes.as_mut_ptr() as usize, std::sync::Mutex::new(vec![]));
    let mut turned: Vec<Vec<u8>> = half.iter().map(|_| vec![]).collect();
    let to = turned.as_mut_ptr() as usize;
    run(half.len(), &|e| {
        // Safety: each task has an expert and a place of its own.
        let (from, to) = unsafe { (std::slice::from_raw_parts((at + e * EXPERT + HALF) as *const u8, HALF), &mut *(to as *mut Vec<u8>).add(e)) };
        *to = vec![0; HALF + 64];
        let skip = to.as_ptr().align_offset(64);
        spent.lock().unwrap().push(us(|| from.chunks_exact(HALF / lines).zip(to[skip..].chunks_exact_mut(HALF / lines)).for_each(|(from, to)| assert!(lanes::columns::turn(from, to)))));
    });
    println!("`down` turned in {:.0} us, twelve threads each their own", median(&spent.into_inner().unwrap()));
    // Four positions, each with inputs above 0 in a quarter of its own and 0 elsewhere, and in each quarter 83 of 100 rows of every
    // `up` with weights below 0, other ones in each.
    let mut z = floats(4 * N, 3);
    z.iter_mut().enumerate().for_each(|(i, z)| *z = if i % N / (N / 4) == i / N { z.abs() } else { 0.0 });
    run(half.len(), &|e| {
        // Safety: each task has an expert of its own.
        let up = unsafe { std::slice::from_raw_parts_mut((at + e * EXPERT) as *mut u8, HALF) };
        up.chunks_exact_mut(N / 32 * 17).enumerate().for_each(|(row, w)| {
            w.chunks_exact_mut(17).enumerate().for_each(|(u, unit)| {
                let sign = if (row * 37 + u / (N / 128) * 7919 * (row / 100 + 1)) % 100 < 83 { 0x88 } else { 0 };
                unit[1..].iter_mut().for_each(|codes| *codes = *codes & 0x77 | sign)
            });
        });
    });
    let (mut work, mut out) = (Work::default(), vec![0f32; 20 * N]);
    println!("us of a call at the median of 200, by rows and by columns, and of an expert and a position");
    for (n, m) in [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (8, 1), (1, 2), (4, 2), (1, 3), (4, 3), (1, 4), (4, 4)] {
        let mut times = [vec![], vec![]];
        for call in 0..410 {
            let picks = pool.take(n);
            let (from, to): (Vec<u32>, Vec<u32>) = ((0..m as u32).collect(), (0..(n * m) as u32).collect());
            let way = call % 2;
            let jobs: Vec<Job> = picks
                .iter()
                .enumerate()
                .map(|(j, &e)| {
                    let by = &turned[e][turned[e].as_ptr().align_offset(64)..][..HALF];
                    let down = if way == 1 { Down::ByColumns(N, FF, by) } else { Down::ByRows(Matrix::stored(Kind::Mxfp4, N, FF, &pool.of(e)[HALF..])) };
                    Job { up: Matrix::stored(Kind::Mxfp4, FF, N, &pool.of(e)[..HALF]), down, from: &from, to: &to[j * m..][..m] }
                })
                .collect();
            gap(gap_us);
            let t = us(|| lanes::experts(&jobs, &z, &mut out, &mut work).expect("sound experts"));
            if call >= 10 {
                times[way].push(t);
            }
        }
        let [a, b] = times.map(|t| median(&t));
        let zeros = work.hidden[..n * m * FF].iter().filter(|v| **v == 0.0).count() as f64 / (n * m * FF) as f64;
        println!("{n:>3} experts, {m} positions: {a:>7.1} {b:>7.1}   {:>6.1} {:>6.1}   ({:.0}% of the hidden values are 0)", a / (n * m) as f64, b / (n * m) as f64, 100.0 * zeros);
    }
    black_box(&out);
}
