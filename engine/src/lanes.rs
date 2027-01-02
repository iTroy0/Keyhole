//! Products and experts on the CPU in the order of sums that the GPU's kernels take (order U, `crate::nemo_kernels`): a
//! row's elements in units of 32 weights, 32 sums, a lane of a vector a unit. So an expert computed in RAM gives the bits
//! of one computed in VRAM, and the twins of the GPU's products run fast enough to compute a whole model.
//!
//! `plain` is the definition and what a processor without AVX2 runs; `wide` gives its bits by AVX-512 or AVX2, as
//! `crate::simd` says. ggml's packings of a grid are `packed`'s where the processor has AVX-512 VBMI, else `narrow`'s; others `loose`
//! writes as units that `wide` reads, and Q5_K and Q6_K, which no expert is in and the GPU alone computes but in a check, are `plain`'s.

pub mod columns;
pub mod lines;
mod loose;
mod narrow;
mod narrow_columns;
pub mod packed;
pub mod plain;
mod wide;

use crate::cpu::{on_rows, run, task_rows};
use crate::functions::phi_by;
use crate::kquant_kernels as kk;
use crate::kquants::Kq;
use crate::simd::{simd, Simd};
use std::hint::spin_loop;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

/// How a matrix's weights are packed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// A unit is an exponent byte e and 16 bytes of codes: a weight is one of 0, 1, 2, 3, 4, 6, 8, 12 and their negatives,
    /// times 2^(e - 128). Byte j has weight j in its low half and weight j + 16 in its high half. e is 2 to 254.
    Mxfp4,
    /// A half float and 32 signed bytes.
    Q8,
    /// The upper halves of 32 floats.
    Bf16,
    F32,
    /// One of ggml's packings of blocks of 256 weights (`crate::kquants`), eight units a block; MXFP4 has its own kind above.
    Kq(Kq),
}

impl Kind {
    /// Bytes of a unit's codes, and of what stands beside them; not of `Kq`, whose units share a block's.
    pub fn unit(self) -> (usize, usize) {
        match self {
            Kind::Mxfp4 => (16, 1),
            Kind::Q8 => (32, 2),
            Kind::Bf16 => (64, 0),
            Kind::F32 => (128, 0),
            Kind::Kq(kq) => panic!("a unit of {} is no bytes of its own", kq.name()),
        }
    }
}

/// `rows` rows of `cols` weights, `cols` a multiple of 32. A file and VRAM lay the same units out differently, so a matrix
/// is two areas and the bytes from a unit to the next in each.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub codes: &'a [u8],
    pub heads: &'a [u8],
    pub code_step: usize,
    pub head_step: usize,
    /// Of `Kind::Kq`, whose bytes are all in `codes`: the blocks of the whole matrix where they lie as VRAM has them
    /// (`kquant_kernels::pack`), None where they lie as a file has them.
    pub apart: Option<usize>,
}

impl<'a> Matrix<'a> {
    /// As a file has it: each unit's head before its codes.
    pub fn stored(kind: Kind, rows: usize, cols: usize, bytes: &'a [u8]) -> Matrix<'a> {
        if let Kind::Kq(kq) = kind {
            assert!(cols % 256 == 0 && bytes.len() == rows * kq.row_bytes(cols), "{kind:?} {rows}x{cols} in {} bytes", bytes.len());
            return Matrix { kind, rows, cols, codes: bytes, heads: &[], code_step: kq.block_bytes(), head_step: 0, apart: None };
        }
        let (code, head) = kind.unit();
        assert!(cols % 32 == 0 && bytes.len() == rows * cols / 32 * (code + head), "{kind:?} {rows}x{cols} in {} bytes", bytes.len());
        Matrix { kind, rows, cols, codes: &bytes[head.min(bytes.len())..], heads: bytes, code_step: code + head, head_step: code + head, apart: None }
    }

    /// As VRAM has it: all units' codes, then all heads; of `Kind::Kq` what `kquant_kernels::pack` makes.
    pub fn split(kind: Kind, rows: usize, cols: usize, bytes: &'a [u8]) -> Matrix<'a> {
        if let Kind::Kq(kq) = kind {
            let all = kk::vram_bytes(kq, rows, cols);
            assert!(cols % 256 == 0 && bytes.len() >= all, "{kind:?} {rows}x{cols} in {} bytes", bytes.len());
            return Matrix { kind, rows, cols, codes: &bytes[..all], heads: &[], code_step: 0, head_step: 0, apart: Some(rows * cols / 256) };
        }
        let (code, head) = kind.unit();
        let units = rows * cols / 32;
        assert!(cols % 32 == 0 && bytes.len() >= units * (code + head), "{kind:?} {rows}x{cols} in {} bytes", bytes.len());
        Matrix { kind, rows, cols, codes: &bytes[..units * code], heads: &bytes[units * code..], code_step: code, head_step: head, apart: None }
    }

    /// Block `b` of a matrix of `Kind::Kq` as a file has it, in the first bytes of `to`.
    pub fn block<'t>(&self, b: usize, to: &'t mut [u8; 256]) -> &'t [u8] {
        let Kind::Kq(kq) = self.kind else { panic!("{:?} has no blocks", self.kind) };
        let to = &mut to[..kq.block_bytes()];
        match self.apart {
            None => to.copy_from_slice(&self.codes[b * self.code_step..][..self.code_step]),
            Some(blocks) => kk::block_of(kq, self.codes, blocks, b, to),
        }
        to
    }

    /// Of `Kind::Kq` as VRAM has it, its rows as a file has them: what the fast paths read.
    fn together(&self) -> Option<Vec<u8>> {
        let (Kind::Kq(kq), Some(blocks)) = (self.kind, self.apart) else { return None };
        let (n, mut all) = (kq.block_bytes(), vec![0; self.rows * kq.row_bytes(self.cols)]);
        all.chunks_exact_mut(n).enumerate().for_each(|(b, to)| kk::block_of(kq, self.codes, blocks, b, to));
        Some(all)
    }
}

/// Room for vectors as a path reads them, from a cache line's beginning on: a kernel of 16 lanes reads a line at a time, and
/// a line in two halves of two lines takes it twice as long.
#[derive(Default)]
struct Lines(Vec<Line>);

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line {
    _numbers: [f32; 16],
}

impl Lines {
    /// Its first `numbers` numbers, whole lines of them; those that were there stay.
    fn room(&mut self, numbers: usize) -> &mut [f32] {
        assert!(numbers % 16 == 0);
        if self.0.len() < numbers / 16 {
            self.0.resize(numbers / 16, Line { _numbers: [0.0; 16] });
        }
        // Safety: a line is 16 numbers and nothing else.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), numbers) }
    }
}

/// A vector as a path reads it: turned for the wide ones, as it is for the plain one; `wide::turned(x.len())` numbers.
fn laid(path: Simd, x: &[f32], out: &mut [f32]) {
    match path {
        Simd::Scalar => out[..x.len()].copy_from_slice(x),
        // Safety: both other paths have AVX2, FMA and F16C.
        _ => unsafe { wide::turn(x, out) },
    }
}

/// The path that computes a matrix of this kind: `path`, or the plain one where that has nothing for it.
fn path_of(path: Simd, kind: Kind) -> Simd {
    match kind {
        Kind::Kq(kq) if !packed::takes(path, kind) && !narrow::takes(path, kind) && !loose::takes(kq) => Simd::Scalar,
        _ => path,
    }
}

/// Whether the exponents of these rows are all ones that a block of MXFP4 may have: 0 and 1 stand for factors too small to be
/// ordinary numbers, 255 for none. What a product makes of others means nothing.
fn sound(m: &Matrix, rows: Range<usize>) -> bool {
    let units = m.cols / 32;
    m.kind != Kind::Mxfp4 || (rows.start * units..rows.end * units).all(|u| (2..=254).contains(&m.heads[u * m.head_step]))
}

/// ys[v] = the rows `rows` of the matrix times xs[v], each `laid`, by one path, which the processor has. Whether those rows are
/// `sound`.
fn rows_by(path: Simd, m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) -> bool {
    match path {
        Simd::Scalar => {
            xs.iter().zip(ys).for_each(|(x, y)| plain::product(m, rows.clone(), &x[..m.cols], y));
            sound(m, rows)
        }
        _ if packed::takes(path, m.kind) => {
            packed::product(m, rows, xs, ys);
            true
        }
        // Safety: the processor has AVX2, FMA and F16C on every path but the plain one.
        _ if narrow::takes(path, m.kind) => unsafe {
            narrow::product(m, rows, xs, ys);
            true
        },
        // Safety: the processor has what the path is named for.
        _ if matches!(m.kind, Kind::Kq(_)) => unsafe {
            loose::product(path == Simd::Avx512, m, rows, xs, ys);
            true
        },
        // Safety: the processor has what the path is named for.
        _ => unsafe { wide::product(path == Simd::Avx512, m, rows, xs, ys) },
    }
}

/// y = W x for each vector, on this thread.
pub fn product(m: &Matrix, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    product_by(simd(), m, xs, ys)
}

fn product_by(path: Simd, m: &Matrix, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    if let Some(stored) = m.together() {
        return product_by(path, &Matrix::stored(m.kind, m.rows, m.cols, &stored), xs, ys);
    }
    assert!(xs.len() == ys.len() && xs.iter().all(|x| x.len() == m.cols));
    let (path, one) = (path_of(path, m.kind), wide::turned(m.cols));
    let mut ready = Lines::default();
    let ready = ready.room(xs.len() * one);
    for (v, x) in xs.iter().enumerate() {
        laid(path, x, &mut ready[v * one..][..one]);
    }
    on_rows(xs.len(), |v| &ready[v * one..][..one], |xs| _ = rows_by(path, m, 0..m.rows, xs, ys));
}

/// y = W x for `count` vectors, x [vector][cols] and y [vector][rows], on the pool's threads; with `bend` the activation
/// (`functions::phi`) of every output. Whether the matrix is `sound`.
pub fn product_all(m: &Matrix, count: usize, x: &[f32], y: &mut [f32], bend: bool) -> bool {
    product_all_by(simd(), m, count, x, y, bend)
}

/// Rows and vectors of a task of `product_all`.
const PART: usize = 64;

fn product_all_by(path: Simd, m: &Matrix, count: usize, x: &[f32], y: &mut [f32], bend: bool) -> bool {
    if let Some(stored) = m.together() {
        return product_all_by(path, &Matrix::stored(m.kind, m.rows, m.cols, &stored), count, x, y, bend);
    }
    let (path, rows, cols) = (path_of(path, m.kind), m.rows, m.cols);
    assert!(x.len() >= count * cols && y.len() >= count * rows);
    if count == 0 || rows == 0 || cols == 0 {
        y[..count * rows].fill(0.0);
        return true;
    }
    let one = wide::turned(cols);
    let mut ready = Lines::default();
    let ready = ready.room(count * one);
    for (x, out) in x.chunks_exact(cols).zip(ready.chunks_exact_mut(one)) {
        laid(path, x, out);
    }
    let (tasks, out, unsound) = (rows.div_ceil(PART), Shared(y.as_mut_ptr()), AtomicBool::new(false));
    run(count.div_ceil(PART) * tasks, &|task| {
        let (vectors, part) = (task / tasks * PART, task % tasks * PART);
        let (n, range) = (PART.min(count - vectors), part..(part + PART).min(rows));
        // Safety: each task writes rows of its own of its vectors' outputs.
        let mine = |v: usize| unsafe { std::slice::from_raw_parts_mut(out.at((vectors + v) * rows + range.start), range.len()) };
        on_rows(n, |v| &ready[(vectors + v) * one..][..one], |xs| {
            on_rows(n, mine, |ys| {
                if !rows_by(path, m, range.clone(), xs, ys) {
                    unsound.store(true, Relaxed);
                }
                if bend {
                    ys.iter_mut().for_each(|y| phi_by(path, y));
                }
            })
        });
    });
    !unsound.into_inner()
}

/// A place that a call's threads write, each elements of its own.
pub(crate) struct Shared<T = f32>(pub(crate) *mut T);
// Safety: a call's threads write elements of their own, so a T goes from one thread to another, and none is read by two.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    pub(crate) fn at(&self, i: usize) -> *mut T {
        // Safety: the callers stay inside what they were given.
        unsafe { self.0.add(i) }
    }
}

/// An expert's last matrix.
#[derive(Clone, Copy)]
pub enum Down<'a> {
    ByRows(Matrix<'a>),
    /// Of so many rows and columns, by its columns (`columns`), where the processor takes that.
    ByColumns(usize, usize, &'a [u8]),
    /// The same in one of ggml's packings (`lines`).
    ByLines(Kq, usize, usize, &'a [u8]),
}

impl Down<'_> {
    fn size(&self) -> (usize, usize) {
        match self {
            Down::ByRows(m) => (m.rows, m.cols),
            Down::ByColumns(rows, cols, _) | Down::ByLines(_, rows, cols, _) => (*rows, *cols),
        }
    }
}

/// One expert and the positions that picked it.
pub struct Job<'a> {
    pub up: Matrix<'a>,
    pub down: Down<'a>,
    /// Rows of `z`, the experts' inputs.
    pub from: &'a [u32],
    /// For each the row of `out` that takes the expert's output, no row twice in a call.
    pub to: &'a [u32],
}

/// Memory for the hidden values of a call of `experts`, kept from call to call.
#[derive(Default)]
pub struct Work {
    pub hidden: Vec<f32>, // [pair][up.rows], a pair being a job and one of its positions
    laid: Lines,          // [pair]: the hidden values as the products read them
    z: Lines,             // the rows of `z` that a job takes, so too
    place: Vec<u32>,      // [row of z]: its place there, or NONE
    taken: Vec<bool>,     // [row of out]: whether a job writes it
    jobs: Vec<Progress>,
}

const NONE: u32 = u32::MAX;

/// How far a job of a call is.
#[derive(Default)]
struct Progress {
    first: usize,      // its first pair
    down: usize,       // the first task of its `down`, and of so many
    downs: usize,
    up: AtomicUsize,   // tasks of its `up` that are done
    next: AtomicUsize, // pairs whose hidden values a thread has begun to lay
    laid: AtomicUsize, // and those that lie
    unsound: AtomicBool,
}

/// down phi(up z) for every job and position: z [row][up.cols], out [row][down.rows], on the pool's threads. All jobs are of
/// one shape. An error is the first job with a block that no expert may have (`sound`), whose outputs mean nothing.
pub fn experts(jobs: &[Job], z: &[f32], out: &mut [f32], work: &mut Work) -> Result<(), usize> {
    experts_by(simd(), jobs, z, out, work, run)
}

/// `experts`, whose tasks the caller runs, beside others of its own: all of them, each taken after those before it. There is a job at least.
pub(crate) fn experts_beside(jobs: &[Job], z: &[f32], out: &mut [f32], work: &mut Work, runs: impl FnOnce(usize, &(dyn Fn(usize) + Sync))) -> Result<(), usize> {
    assert!(!jobs.is_empty(), "the caller's tasks would not be run");
    experts_by(simd(), jobs, z, out, work, runs)
}

/// One list of tasks: every job's `up` in parts of its rows, each with `phi`, then every job's `down` so, all of a job's
/// positions together, so that its bytes are read from RAM once. The tasks are taken in that order, so a `down` waits, if at
/// all, only for tasks that are under way.
fn experts_by(path: Simd, jobs: &[Job], z: &[f32], out: &mut [f32], work: &mut Work, runs: impl FnOnce(usize, &(dyn Fn(usize) + Sync))) -> Result<(), usize> {
    let Some(shape) = jobs.first() else { return Ok(()) };
    let (wide_in, hidden, wide_out) = (shape.up.cols, shape.up.rows, shape.down.size().0);
    assert!(wide_in > 0 && hidden > 0 && wide_out > 0);
    let (one_in, one) = (wide::turned(wide_in), wide::turned(hidden));
    work.place.clear();
    work.place.resize(z.len() / wide_in, NONE);
    work.taken.clear();
    work.taken.resize(out.len() / wide_out, false);
    work.jobs.resize_with(jobs.len().max(work.jobs.len()), Progress::default);
    let parts = [hidden, wide_out].map(|rows| (task_rows(rows), rows.div_ceil(task_rows(rows))));
    let ups = jobs.len() * parts[0].1;
    let (mut pairs, mut rows, mut tasks) = (0, 0, ups);
    for (job, progress) in jobs.iter().zip(&mut work.jobs) {
        assert!(job.up.rows == hidden && job.up.cols == wide_in && job.down.size() == (wide_out, hidden), "experts of two shapes in a call");
        assert_eq!(job.from.len(), job.to.len());
        // By columns a task is `LINE` rows for some of the positions.
        let downs = match job.down {
            Down::ByRows(_) => parts[1].1,
            Down::ByColumns(..) => wide_out / columns::LINE * job.from.len().div_ceil(columns::MOST),
            Down::ByLines(..) => wide_out / lines::ROWS,
        };
        *progress = Progress { first: pairs, down: tasks, downs, ..Default::default() };
        pairs += job.from.len();
        tasks += downs;
        for &to in job.to {
            // Two threads would write that row.
            assert!(!std::mem::replace(&mut work.taken[to as usize], true), "row {to} of the output is written twice");
        }
        for &from in job.from {
            if work.place[from as usize] == NONE {
                work.place[from as usize] = rows as u32;
                rows += 1;
                laid(path, &z[from as usize * wide_in..][..wide_in], &mut work.z.room(rows * one_in)[(rows - 1) * one_in..]);
            }
        }
    }
    if work.hidden.len() < pairs * hidden {
        work.hidden.resize(pairs * hidden, 0.0);
    }
    let (acts, laid_acts, out) = (Shared(work.hidden.as_mut_ptr()), Shared(work.laid.room(pairs * one).as_mut_ptr()), Shared(out.as_mut_ptr()));
    let (z, place, progress) = (&*work.z.room(rows * one_in), &work.place, &work.jobs);
    let part = |task: usize, (rows, tasks): (usize, usize), all: usize| task % tasks * rows..((task % tasks + 1) * rows).min(all);
    runs(tasks, &|task| {
        let one_of = if task < ups { task / parts[0].1 } else { progress[..jobs.len()].partition_point(|p| p.down + p.downs <= task) };
        let (job, state) = (&jobs[one_of], &progress[one_of]);
        let n = job.from.len();
        if task < ups {
            let range = part(task, parts[0], hidden);
            // Safety: these rows of these pairs are this task's alone.
            let mine = |i: usize| unsafe { std::slice::from_raw_parts_mut(acts.at((state.first + i) * hidden + range.start), range.len()) };
            on_rows(n, |i| &z[place[job.from[i] as usize] as usize * one_in..][..one_in], |xs| {
                on_rows(n, mine, |ys| {
                    if !rows_by(path, &job.up, range.clone(), xs, ys) {
                        state.unsound.store(true, Relaxed);
                    }
                    ys.iter_mut().for_each(|y| phi_by(path, y));
                })
            });
            state.up.fetch_add(1, Release);
            return;
        }
        let task = task - state.down;
        if state.up.load(Acquire) < parts[0].1 {
            match job.down {
                Down::ByRows(_) => {}
                Down::ByColumns(_, _, bytes) => columns::ask(&bytes[task % (wide_out / columns::LINE) * (bytes.len() / (wide_out / columns::LINE))..][..bytes.len() / (wide_out / columns::LINE)]),
                Down::ByLines(kq, _, _, bytes) => lines::ask(kq, &bytes[task * (bytes.len() / state.downs)..][..bytes.len() / state.downs]),
            }
        }
        while state.up.load(Acquire) < parts[0].1 {
            spin_loop();
        }
        // The threads that come for the job's `down` lay its hidden values together, a pair each.
        loop {
            let i = state.next.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            // Safety: every task that writes the pair's hidden values is done, and no other thread was given pair i to lay.
            let (from, to) = unsafe { (std::slice::from_raw_parts(acts.at((state.first + i) * hidden), hidden), std::slice::from_raw_parts_mut(laid_acts.at((state.first + i) * one), one)) };
            match job.down {
                Down::ByRows(m) if !packed::takes(path, m.kind) => laid(path, from, to),
                // Safety: a word is as long as a float.
                _ => columns::look(from, unsafe { std::slice::from_raw_parts_mut(to.as_mut_ptr().cast(), one) }),
            }
            state.laid.fetch_add(1, Release);
        }
        while state.laid.load(Acquire) < n {
            spin_loop();
        }
        // Safety: these rows of these outputs are this task's alone, for no output has two jobs.
        let own = |i: usize, range: &Range<usize>| unsafe { std::slice::from_raw_parts_mut(out.at(job.to[i] as usize * wide_out + range.start), range.len()) };
        // Safety: the hidden values are there, and what was seen of them.
        let x = |i: usize| unsafe { std::slice::from_raw_parts(acts.at((state.first + i) * hidden), hidden) };
        let seen = |i: usize| unsafe { std::slice::from_raw_parts(laid_acts.at((state.first + i) * one).cast::<u32>(), one) };
        let down = match &job.down {
            Down::ByRows(down) if packed::takes(path, down.kind) => {
                let range = part(task, parts[1], wide_out);
                return on_rows(n, x, |xs| on_rows(n, seen, |seen| on_rows(n, |i| own(i, &range), |ys| packed::sparse(down, range.clone(), xs, seen, ys))));
            }
            Down::ByRows(down) => down,
            Down::ByLines(kq, _, _, bytes) => {
                let (range, bytes) = (task * lines::ROWS..(task + 1) * lines::ROWS, &bytes[task * (bytes.len() / state.downs)..][..bytes.len() / state.downs]);
                return on_rows(n, x, |xs| on_rows(n, seen, |seen| on_rows(n, |i| own(i, &range), |ys| lines::product(*kq, bytes, xs, seen, ys))));
            }
            Down::ByColumns(_, _, bytes) => {
                let lines = wide_out / columns::LINE;
                let (line, first) = (task % lines, task / lines * columns::MOST);
                let (range, some) = (line * columns::LINE..(line + 1) * columns::LINE, columns::MOST.min(n - first));
                let bytes = &bytes[line * (bytes.len() / lines)..][..bytes.len() / lines];
                return on_rows(some, |i| x(first + i), |xs| on_rows(some, |i| seen(first + i), |seen| on_rows(some, |i| own(first + i, &range), |ys| columns::product(bytes, xs, seen, ys))));
            }
        };
        let range = part(task, parts[1], wide_out);
        // Safety: the hidden values lie.
        let read = |i: usize| unsafe { std::slice::from_raw_parts(laid_acts.at((state.first + i) * one), one) };
        if !on_rows(n, read, |xs| on_rows(n, |i| own(i, &range), |ys| rows_by(path, down, range.clone(), xs, ys))) {
            state.unsound.store(true, Relaxed);
        }
    });
    work.jobs[..jobs.len()].iter().position(|p| p.unsound.load(Relaxed)).map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::{halve, testing::numbers};

    const KINDS: [Kind; 4] = [Kind::Mxfp4, Kind::Q8, Kind::Bf16, Kind::F32];

    /// The paths this processor has, up to the one KEYHOLE_SIMD names.
    fn paths() -> impl Iterator<Item = Simd> {
        [Simd::Scalar, Simd::Avx2, Simd::Avx512].into_iter().filter(|p| *p <= simd())
    }

    /// The bytes of a random matrix as a file has them; `corners`: heads at the edges of what a head can be.
    pub(super) fn matrix(kind: Kind, rows: usize, cols: usize, corners: bool, seed: u64) -> Vec<u8> {
        let mut word = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            word >> 32
        };
        let units = rows * cols / 32;
        match kind {
            Kind::Mxfp4 => (0..units)
                .flat_map(|_| {
                    let e = if corners { [2, 61, 126, 254][next() as usize % 4] } else { 61 + next() as u8 % 66 };
                    // At exponent 254 the levels of 4 and more are beyond 32 bits: the codes of 0 to 3 are taken there.
                    let mask = if e == 254 { 0xBB } else { 0xFF };
                    std::iter::once(e).chain(std::array::from_fn::<u8, 16, _>(|_| next() as u8 & mask)).collect::<Vec<_>>()
                })
                .collect(),
            Kind::Q8 => (0..units)
                .flat_map(|_| {
                    let ordinary = 0x1400 + (next() % 0x1400) as u16 | ((next() & 1) << 15) as u16;
                    let h = if corners { [0, 0x8000, 0x0001, 0x83FF, 0x0400, 0x7BFF, 0xFBFF, ordinary][next() as usize % 8] } else { ordinary };
                    h.to_le_bytes().into_iter().chain(std::array::from_fn::<u8, 32, _>(|_| next() as u8)).collect::<Vec<_>>()
                })
                .collect(),
            Kind::Bf16 => numbers(seed, rows * cols, 0.1).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
            Kind::F32 => numbers(seed, rows * cols, 0.1).iter().flat_map(|v| v.to_le_bytes()).collect(),
            Kind::Kq(kq) => {
                let scales: &[u16] = if corners { &[0, 0x8000, 1, 0x83ff, 0x0400, 0x5bff, 0xdbff] } else { &[0x1400, 0x1555, 0x0c01, 0x9321] };
                crate::nemo_kernels::products::made::blocks(kq, rows * cols / 256, seed, scales)
            }
        }
    }

    /// The same units as VRAM has them.
    pub(super) fn split(kind: Kind, stored: &[u8]) -> Vec<u8> {
        if let Kind::Kq(kq) = kind {
            let mut vram = vec![0; kk::vram_bytes(kq, stored.len() / kq.block_bytes(), 256)];
            kk::pack(kq, stored, &mut vram);
            return vram;
        }
        let (code, head) = kind.unit();
        let units = stored.chunks_exact(code + head);
        units.clone().flat_map(|u| &u[head..]).chain(units.flat_map(|u| &u[..head])).copied().collect()
    }

    pub(super) fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    /// Every path, kind, layout, row length and number of vectors against `plain`, bit for bit.
    #[test]
    fn every_path_gives_the_bits_of_the_definition() {
        let rows = 23; // a block of 16, one of 4, and 3
        for (k, kind) in KINDS.into_iter().enumerate() {
            for units in [1, 2, 4, 7, 8, 9, 16, 24, 31, 48, 96, 128, 384] {
                for corners in [false, true] {
                    let cols = 32 * units;
                    let bytes = matrix(kind, rows, cols, corners, (units * 10 + k) as u64);
                    let other = split(kind, &bytes);
                    // Small enough that no sum with an exponent of 254 is too great; and some are 0, of either sign.
                    let mut x = numbers(units as u64, 40 * cols, if corners { 1e-6 } else { 1.0 });
                    x.iter_mut().enumerate().for_each(|(i, x)| *x = [*x, *x, 0.0, -0.0][(i * i / 7) % 4]);
                    let m = Matrix::stored(kind, rows, cols, &bytes);
                    let want: Vec<Vec<f32>> = x
                        .chunks_exact(cols)
                        .map(|x| {
                            let mut y = vec![0f32; rows];
                            crate::nemo_kernels::fast(|| plain::product(&m, 0..rows, x, &mut y));
                            y
                        })
                        .collect();
                    assert!(want.iter().flatten().all(|v| v.is_finite()) && want.iter().flatten().any(|v| *v != 0.0));
                    for path in paths().filter(|p| *p > Simd::Scalar) {
                        for m in [m, Matrix::split(kind, rows, cols, &other)] {
                            for count in [1, 2, 7, 40] {
                                let xs: Vec<&[f32]> = x.chunks_exact(cols).take(count).collect();
                                let mut y = vec![vec![1f32; rows]; count];
                                product_by(path, &m, &xs, &mut y.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                                for v in 0..count {
                                    assert_eq!(bits(&y[v]), bits(&want[v]), "{path:?} {kind:?} {units} units, vector {v} of {count}, corners {corners}, a unit every {} bytes", m.code_step);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const PACKED: [Kq; 13] = [Kq::Iq3s, Kq::Iq3xxs, Kq::Iq2s, Kq::Iq2xs, Kq::Iq2xxs, Kq::Iq1m, Kq::Iq1s, Kq::Iq4xs, Kq::Q4k, Kq::Q3k, Kq::Q2k, Kq::Q5k, Kq::Q6k];

    /// The same for ggml's packings, where a processor with AVX-512 VBMI has a way more than its path says: `narrow`'s, or `loose`'s.
    #[test]
    fn every_path_gives_the_bits_of_the_definition_in_ggmls_packings() {
        let rows = 19;
        for (k, kq) in PACKED.into_iter().enumerate() {
            let kind = Kind::Kq(kq);
            for blocks in [1, 2, 3, 4, 5, 6, 12, 16] {
                for corners in [false, true] {
                    let cols = 256 * blocks;
                    let bytes = matrix(kind, rows, cols, corners, (blocks * 10 + k) as u64);
                    let other = split(kind, &bytes);
                    let mut x = numbers(blocks as u64, 9 * cols, if corners { 1e-6 } else { 1.0 });
                    x.iter_mut().enumerate().for_each(|(i, x)| *x = [*x, *x, 0.0, -0.0][(i * i / 7) % 4]);
                    let m = Matrix::stored(kind, rows, cols, &bytes);
                    let want: Vec<Vec<f32>> = x.chunks_exact(cols).map(|x| { let mut y = vec![0f32; rows]; plain::product(&m, 0..rows, x, &mut y); y }).collect();
                    assert!(want.iter().flatten().all(|v| v.is_finite()) && want.iter().flatten().any(|v| *v != 0.0));
                    for count in [1, 2, 3, 9] {
                        let xs: Vec<&[f32]> = x.chunks_exact(cols).take(count).collect();
                        let check = |y: &[Vec<f32>], what: &str| (0..count).for_each(|v| assert_eq!(bits(&y[v]), bits(&want[v]), "{what} {} {blocks} blocks, vector {v} of {count}, corners {corners}", kq.name()));
                        for path in paths().filter(|p| *p > Simd::Scalar) {
                            for m in [m, Matrix::split(kind, rows, cols, &other)] {
                                let mut y = vec![vec![1f32; rows]; count];
                                product_by(path, &m, &xs, &mut y.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                                check(&y, path.word());
                            }
                            if !narrow::takes(Simd::Avx2, kind) && !loose::takes(kq) {
                                continue;
                            }
                            let turned: Vec<Vec<f32>> = xs.iter().map(|x| { let mut out = vec![0f32; wide::turned(cols)]; laid(path, x, &mut out); out }).collect();
                            let mut y = vec![vec![1f32; rows - 2]; count];
                            let (turned, mut to) = (turned.iter().map(|x| &x[..]).collect::<Vec<_>>(), y.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                            // Safety: the processor has the path.
                            unsafe {
                                if narrow::takes(Simd::Avx2, kind) {
                                    narrow::product(&m, 1..rows - 1, &turned, &mut to);
                                } else {
                                    loose::product(path == Simd::Avx512, &m, 1..rows - 1, &turned, &mut to);
                                }
                            }
                            y.iter_mut().zip(&want).for_each(|(y, w)| { y.insert(0, w[0]); y.push(w[rows - 1]) });
                            check(&y, "narrow or loose");
                        }
                    }
                }
            }
        }
    }

    /// Rows side by side without the columns whose input is 0: the definition's bits for few zeros and many, inputs of every size, any number of
    /// rows and of inputs, and blocks whose half float is no number, where 0 is not nothing.
    #[test]
    fn a_packed_row_without_its_zeros_is_the_row() {
        for kq in PACKED.into_iter().filter(|kq| packed::takes(simd(), Kind::Kq(*kq))) {
            let kind = Kind::Kq(kq);
            for (case, (rows, blocks, size, corners)) in [(64, 16, 1.0f32, false), (70, 3, 1.0, true), (17, 5, 1e-30, true), (100, 4, 1e13, false), (3, 1, 1.0, false)].into_iter().enumerate() {
                let cols = 256 * blocks;
                let mut bytes = matrix(kind, rows, cols, corners, case as u64 + 7);
                if case == 4 && kq != Kq::Iq1m {
                    bytes[..2].copy_from_slice(&0x7c00u16.to_le_bytes()); // infinity, and with a 0 no number
                }
                let m = Matrix::stored(kind, rows, cols, &bytes);
                let mut x = numbers(case as u64, 9 * cols, size);
                x.iter_mut().enumerate().for_each(|(i, x)| *x = if (i * 7 + i / cols * 3) % 8 < i / cols { 0f32.copysign(*x) } else { *x });
                x[..cols].iter_mut().enumerate().for_each(|(i, x)| *x = if i / 8 % 3 == 0 || i % 5 > 0 { 0.0 } else { *x });
                let xs: Vec<&[f32]> = x.chunks_exact(cols).collect();
                let seen: Vec<Vec<u32>> = xs.iter().map(|x| { let mut s = vec![7; cols / 32 + 3]; columns::look(x, &mut s); s }).collect();
                let want: Vec<Vec<f32>> = xs.iter().map(|x| { let mut y = vec![0f32; rows]; plain::product(&m, 0..rows, x, &mut y); y }).collect();
                for count in [1, 2, 7, 9] {
                    let mut ys = vec![vec![7f32; rows]; count];
                    packed::sparse(&m, 0..rows, &xs[..count], &seen[..count].iter().map(|s| &s[..]).collect::<Vec<_>>(), &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                    for (v, y) in ys.iter().enumerate() {
                        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                        assert!(y.iter().zip(&want[v]).all(|(a, b)| same(*a, *b)), "{} {rows}x{cols}, inputs of {size:e}, vector {v} of {count}", kq.name());
                    }
                }
            }
        }
    }

    /// Rows by their columns: the matrix goes back to what it was, and the products are the definition's, as `packed::sparse`'s; by AVX2 too, where
    /// the processor has more.
    #[test]
    fn lines_of_columns_are_the_matrix() {
        for kq in PACKED.into_iter().filter(|kq| lines::takes(Kind::Kq(*kq), lines::ROWS)) {
            let (kind, rows) = (Kind::Kq(kq), lines::ROWS);
            for (case, (blocks, size, corners)) in [(16, 1.0f32, false), (3, 1.0, true), (5, 1e-30, true), (1, 1.0, false)].into_iter().enumerate() {
                let cols = 256 * blocks;
                let mut bytes = matrix(kind, rows, cols, corners, case as u64 + 9);
                if case == 3 && kq != Kq::Iq1m {
                    bytes[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
                }
                let (mut turned, mut again) = (vec![0xAA; bytes.len()], vec![0xAA; bytes.len()]);
                lines::turn(&bytes, &mut turned);
                lines::back(&turned, &mut again);
                assert!(again == bytes && turned[64 * 5 + 7] == bytes[7 * (bytes.len() / rows) + 5], "{}", kq.name());
                let (mut narrow_turned, mut narrow_again) = (vec![0xAA; bytes.len()], vec![0xAA; bytes.len()]);
                // Safety: a processor for which `lines` takes anything has AVX2.
                unsafe {
                    narrow::across(bytes.as_ptr(), rows, bytes.len() / rows, narrow_turned.as_mut_ptr());
                    narrow::across(turned.as_ptr(), bytes.len() / rows, rows, narrow_again.as_mut_ptr());
                }
                assert!(narrow_turned == turned && narrow_again == bytes);
                let m = Matrix::stored(kind, rows, cols, &bytes);
                let mut x = numbers(case as u64, 9 * cols, size);
                x.iter_mut().enumerate().for_each(|(i, x)| *x = if (i * 7 + i / cols * 3) % 8 < i / cols { 0f32.copysign(*x) } else { *x });
                x[..cols].iter_mut().enumerate().for_each(|(i, x)| *x = if i / 8 % 3 == 0 || i % 5 > 0 { 0.0 } else { *x });
                let xs: Vec<&[f32]> = x.chunks_exact(cols).collect();
                let seen: Vec<Vec<u32>> = xs.iter().map(|x| { let mut s = vec![7; cols / 32 + 3]; columns::look(x, &mut s); s }).collect();
                // Safety: as above.
                let narrow_seen: Vec<Vec<u32>> = xs.iter().map(|x| { let mut s = vec![7; cols / 32 + 3]; unsafe { narrow::look_at(x, &mut s) }; s }).collect();
                assert_eq!(seen, narrow_seen);
                let want: Vec<Vec<f32>> = xs.iter().map(|x| { let mut y = vec![0f32; rows]; plain::product(&m, 0..rows, x, &mut y); y }).collect();
                for (count, narrow) in [1, 2, 7, 9].into_iter().flat_map(|count| [(count, false), (count, true)]) {
                    let mut ys = vec![vec![7f32; rows]; count];
                    let (seen, mut to) = (seen[..count].iter().map(|s| &s[..]).collect::<Vec<_>>(), ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                    if narrow {
                        // Safety: as above, and the sizes are right.
                        unsafe { narrow::lines(kq, &turned, &xs[..count], &seen, &mut to) };
                    } else {
                        lines::product(kq, &turned, &xs[..count], &seen, &mut to);
                    }
                    for (v, y) in ys.iter().enumerate() {
                        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                        assert!(y.iter().zip(&want[v]).all(|(a, b)| same(*a, *b)), "{} {blocks} blocks, inputs of {size:e}, vector {v} of {count}, by AVX2 {narrow}", kq.name());
                    }
                }
            }
        }
    }

    /// `experts_together_are_each_alone` for experts whose two matrices are in packings of ggml's.
    #[test]
    fn experts_in_ggmls_packings_are_each_alone() {
        let (n, ff, all) = (768, 4096, 12);
        for (k, two) in [[Kq::Iq3s, Kq::Iq3xxs], [Kq::Iq2s, Kq::Iq2xs], [Kq::Iq1m, Kq::Iq2xxs], [Kq::Iq3xxs, Kq::Iq1s]].into_iter().enumerate() {
            let kinds = two.map(Kind::Kq);
            let bytes = [matrix(kinds[0], ff, n, false, k as u64), matrix(kinds[1], n, ff, false, k as u64 + 50)];
            let (up, down) = (Matrix::stored(kinds[0], ff, n, &bytes[0]), Matrix::stored(kinds[1], n, ff, &bytes[1]));
            let z = numbers(8, all * n, 30.0);
            let mut work = Work::default();
            let mut turned = vec![0; bytes[1].len()];
            let piece = turned.len() / (n / lines::ROWS);
            if lines::takes(kinds[1], n) {
                bytes[1].chunks_exact(piece).zip(turned.chunks_exact_mut(piece)).for_each(|(from, to)| lines::turn(from, to));
            }
            for (path, by_lines) in paths().filter(|p| *p > Simd::Scalar).map(|p| (p, false)).chain([(simd(), true)]).filter(|(_, by)| !by || lines::takes(kinds[1], n)) {
                for count in [1, 2, 11] {
                    let (from, to): (Vec<u32>, Vec<u32>) = ((0..count).collect(), (0..count).map(|i| all as u32 - 1 - i).collect());
                    let mut out = vec![7f32; all * n];
                    experts_by(path, &[Job { up, down: if by_lines { Down::ByLines(two[1], n, ff, &turned) } else { Down::ByRows(down) }, from: &from, to: &to }], &z, &mut out, &mut work, run).unwrap();
                    for i in [0, count - 1] {
                        let (mut hidden, mut y) = (vec![0f32; ff], vec![0f32; n]);
                        plain::product(&up, 0..ff, &z[i as usize * n..][..n], &mut hidden);
                        hidden.iter_mut().for_each(|v| *v = crate::functions::phi(*v));
                        assert!(hidden.iter().any(|v| *v == 0.0) && hidden.iter().any(|v| *v > 0.0));
                        plain::product(&down, 0..n, &hidden, &mut y);
                        assert_eq!(bits(&out[(all - 1 - i as usize) * n..][..n]), bits(&y), "{path:?}, {two:?}, position {i} of {count}");
                    }
                }
            }
        }
    }

    /// MXFP4's sums are kept in the units of its blocks where exponents and inputs allow it: at the edges of what is allowed,
    /// one step beyond them, and far beyond, the bits are the definition's.
    #[test]
    fn sums_in_the_units_of_a_block_are_the_sums() {
        let (rows, cols) = (24, 1536);
        let bytes = matrix(Kind::Mxfp4, rows, cols, false, 11);
        let two = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
        for exponents in [[61u8, 126], [61, 61], [126, 126], [60, 126], [61, 127], [2, 3], [1, 126]] {
            let mut bytes = bytes.clone();
            bytes.iter_mut().step_by(17).enumerate().for_each(|(u, e)| *e = exponents[(u * u / 3 + u) % 2]);
            for sizes in [[-59, -59], [-59, 39], [39, 39], [-59, 40], [-60, -59], [-59, 41], [-126, -60], [-75, -70], [-20, -12], [-1, 0]] {
                // Many of the smallest numbers with every bit of theirs in use, so that sums that cancel leave their last bits.
                let mut x = numbers(exponents[0] as u64 + (sizes[1] + 200) as u64, 3 * cols, 1.0);
                x.iter_mut().enumerate().for_each(|(i, x)| {
                    let one = f32::from_bits(x.to_bits() & 0x807f_ffff | 0x3f80_0000);
                    *x = if i % 7 == 0 { 0.0 } else { one * two(sizes[(i / 5 + i) % 2]) };
                });
                let m = Matrix::stored(Kind::Mxfp4, rows, cols, &bytes);
                for path in paths() {
                    for count in [1, 3] {
                        let xs: Vec<&[f32]> = x.chunks_exact(cols).take(count).collect();
                        let mut y = vec![vec![0f32; rows]; count];
                        product_by(path, &m, &xs, &mut y.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                        for (x, y) in xs.iter().zip(&y) {
                            let mut want = vec![0f32; rows];
                            plain::product(&m, 0..rows, x, &mut want);
                            assert_eq!(bits(y), bits(&want), "{path:?}, exponents {exponents:?}, inputs of 2^{sizes:?}");
                        }
                    }
                }
            }
        }
    }

    /// A product too small for 32 bits rounds to a zero with its sign, so a sum of such products is -0 and stays it, whatever
    /// units that are not there stand beside the last ones in a vector.
    #[test]
    fn sums_that_vanish_keep_their_sign() {
        for units in [32, 33, 40, 47, 48, 57, 64] {
            for kind in KINDS {
                let unit: Vec<u8> = match kind {
                    Kind::Mxfp4 => [2].into_iter().chain([0x11; 16]).collect(),
                    Kind::Q8 => [1, 0].into_iter().chain([1; 32]).collect(), // the smallest half float
                    Kind::Bf16 => 1e-30f32.to_bits().to_le_bytes()[2..].repeat(32),
                    Kind::F32 => 1e-30f32.to_le_bytes().repeat(32),
                    Kind::Kq(_) => unreachable!("not among `KINDS`"),
                };
                let bytes = unit.repeat(units);
                let x = vec![-f32::from_bits(1); 32 * units];
                let m = Matrix::stored(kind, 1, 32 * units, &bytes);
                let mut want = [1f32];
                plain::product(&m, 0..1, &x, &mut want);
                assert_eq!(want[0].to_bits(), (-0f32).to_bits());
                for path in paths() {
                    for count in [1, 2, 4, 8] {
                        let mut y = vec![[1f32]; count];
                        product_by(path, &m, &vec![&x[..]; count], &mut y.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                        assert!(y.iter().all(|y| bits(y) == bits(&want)), "{path:?} {kind:?} {units} units: {y:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_matrix_on_every_thread_is_the_matrix_on_one() {
        let (rows, cols, count) = (333, 768, 70);
        for path in paths() {
            for kind in KINDS {
                let bytes = matrix(kind, rows, cols, false, 5);
                let m = Matrix::stored(kind, rows, cols, &bytes);
                let count = if path == Simd::Scalar { 3 } else { count };
                let x = numbers(3, count * cols, 1.0);
                for bend in [false, true] {
                    let mut y = vec![1f32; count * rows];
                    product_all_by(path, &m, count, &x, &mut y, bend);
                    for (x, y) in x.chunks_exact(cols).zip(y.chunks_exact(rows)) {
                        let mut want = vec![0f32; rows];
                        product(&m, &[x], &mut [&mut want]);
                        if bend {
                            want.iter_mut().for_each(|v| *v = crate::functions::phi(*v));
                        }
                        assert_eq!(bits(y), bits(&want), "{path:?} {kind:?}");
                    }
                }
            }
        }
    }

    /// Experts together, several positions each, against the definition one product at a time; the same memory for call
    /// after call. Some by the columns of their `down`, all of them or none.
    #[test]
    fn experts_together_are_each_alone() {
        let (n, ff, all) = (768, 4096, 60);
        let bytes: Vec<[Vec<u8>; 2]> = (0..4).map(|e| [matrix(Kind::Mxfp4, ff, n, false, 70 + e), matrix(Kind::Mxfp4, n, ff, false, 90 + e)]).collect();
        let bytes: Vec<[Vec<u8>; 2]> = bytes
            .into_iter()
            .map(|two| {
                two.map(|mut m| {
                    m.iter_mut().step_by(17).for_each(|e| *e = 119 + *e % 7); // a block's usual exponents, for hidden values of every size
                    m
                })
            })
            .collect();
        let z = numbers(8, all * n, 1.0);
        let up = |e: usize| Matrix::stored(Kind::Mxfp4, ff, n, &bytes[e][0]);
        let down = |e: usize| Matrix::stored(Kind::Mxfp4, n, ff, &bytes[e][1]);
        let alone = |e: usize, from: usize| {
            let (mut hidden, mut y) = (vec![0f32; ff], vec![0f32; n]);
            crate::nemo_kernels::fast(|| {
                plain::product(&up(e), 0..ff, &z[from * n..][..n], &mut hidden);
                hidden.iter_mut().for_each(|v| *v = crate::functions::phi(*v));
                plain::product(&down(e), 0..n, &hidden, &mut y);
            });
            assert!(hidden.iter().any(|v| *v == 0.0) && hidden.iter().any(|v| *v > 0.0));
            y
        };
        let columns: Vec<Vec<u8>> = bytes
            .iter()
            .map(|two| {
                let mut out = vec![0; two[1].len()];
                if columns::takes(n) {
                    two[1].chunks_exact(out.len() / (n / columns::LINE)).zip(out.chunks_exact_mut(two[1].len() / (n / columns::LINE))).for_each(|(from, to)| assert!(columns::turn(from, to)));
                }
                out
            })
            .collect();
        let mut work = Work::default();
        for (path, turned) in paths().map(|p| (p, 0)).chain([(simd(), 0b0101), (simd(), 0b1111)]).filter(|(_, turned)| *turned == 0 || columns::takes(n)) {
            for counts in [&[1usize][..], &[1, 1, 1], &[7, 2, 0, 40], &[2, 1]] {
                if path == Simd::Scalar && counts.contains(&40) {
                    continue; // it is `alone` itself, and slow
                }
                let mut row = 0;
                let lists: Vec<[Vec<u32>; 2]> = counts
                    .iter()
                    .map(|&count| {
                        let list = (row..row + count).map(|i| ((i * 7 % all) as u32, (all - 1 - i) as u32));
                        row += count;
                        [list.clone().map(|l| l.0).collect(), list.map(|l| l.1).collect()]
                    })
                    .collect();
                let jobs: Vec<Job> = lists.iter().enumerate().map(|(e, [from, to])| Job { up: up(e), down: if turned >> e & 1 == 1 { Down::ByColumns(n, ff, &columns[e]) } else { Down::ByRows(down(e)) }, from, to }).collect();
                let mut out = vec![7f32; all * n];
                experts_by(path, &jobs, &z, &mut out, &mut work, run).unwrap();
                let mut written = vec![false; all];
                for (e, job) in jobs.iter().enumerate() {
                    for (&from, &to) in job.from.iter().zip(job.to) {
                        assert_eq!(bits(&out[to as usize * n..][..n]), bits(&alone(e, from as usize)), "{path:?}, expert {e}, position {from}");
                        written[to as usize] = true;
                    }
                }
                assert!((0..all).all(|r| written[r] || out[r * n..][..n].iter().all(|v| *v == 7.0)), "a row that nothing gave is left as it was");
            }
        }
    }

    #[test]
    #[should_panic(expected = "written twice")]
    fn an_output_for_two_jobs_is_refused() {
        let bytes = matrix(Kind::Bf16, 32, 32, false, 1);
        let m = Matrix::stored(Kind::Bf16, 32, 32, &bytes);
        let job = || Job { up: m, down: Down::ByRows(m), from: &[0], to: &[1] };
        let _ = experts(&[job(), job()], &[0.0; 32], &mut [0.0; 64], &mut Work::default());
    }

    /// A block's exponent that no block may have is found wherever it stands, for one position and for many, and for inputs whose
    /// sums are not kept in the units of the blocks; and one that is only unusual is not.
    #[test]
    fn an_expert_with_a_block_that_none_may_have_is_named() {
        let (n, ff) = (256, 288);
        let good: Vec<[Vec<u8>; 2]> = (0..3).map(|e| [matrix(Kind::Mxfp4, ff, n, false, 30 + e), matrix(Kind::Mxfp4, n, ff, false, 40 + e)]).collect();
        let mut work = Work::default();
        for path in paths() {
            for (count, size) in [(1, 1.0), (9, 1.0), (1, 1e-25)] {
                let z = numbers(5, count * n, size);
                for (at, byte) in [(0, 0), (17 * (ff * n / 32 - 1), 1), (17 * 100, 255), (17 * 77, 2), (17 * 33, 254)] {
                    for bad in 0..2 {
                        let mut bytes = good.clone();
                        bytes[1][bad][at] = byte;
                        let (from, to): (Vec<u32>, Vec<Vec<u32>>) = ((0..count as u32).collect(), (0..3).map(|e| (0..count).map(|i| (e * count + i) as u32).collect()).collect());
                        let jobs: Vec<Job> = (0..3).map(|e| Job { up: Matrix::stored(Kind::Mxfp4, ff, n, &bytes[e][0]), down: Down::ByRows(Matrix::stored(Kind::Mxfp4, n, ff, &bytes[e][1])), from: &from, to: &to[e] }).collect();
                        let done = experts_by(path, &jobs, &z, &mut vec![0f32; 3 * count * n], &mut work, run);
                        assert_eq!(done, if (2..=254).contains(&byte) { Ok(()) } else { Err(1) }, "{path:?}, {count} positions, {byte} at {at} of matrix {bad}");
                    }
                }
            }
        }
    }

    /// Two things that hold for a product in order U and that a faster `down` may use: an input that is exactly 0 may be left
    /// out of the sums, and the columns may be taken one after another for all rows, a zero's not at all. A fused multiply-add
    /// of 0 leaves a sum as it is unless the sum is -0, and a sum, which begins at +0, becomes that only by a product too small
    /// for 32 bits: none is where weights are the file's (2^-67 and more) and inputs are `phi`'s (2^-58 and more).
    #[test]
    fn a_zero_may_be_left_out_and_columns_taken_in_turn() {
        let (rows, cols) = (64, 4096);
        for (seed, corners) in [(1, false), (2, true)] {
            let bytes = matrix(Kind::Mxfp4, rows, cols, corners, seed);
            let m = Matrix::stored(Kind::Mxfp4, rows, cols, &bytes);
            let mut x = numbers(seed, cols, 4.0);
            x.iter_mut().for_each(|v| *v = crate::functions::phi(*v - 5.0) * if corners { 1e-9 } else { 1.0 });
            let zeros = x.iter().filter(|v| **v == 0.0).count();
            assert!(zeros > cols * 7 / 10 && zeros < cols * 95 / 100, "{zeros} of {cols}");
            let mut want = vec![0f32; rows];
            product(&m, &[&x], &mut [&mut want]);
            let mut sums = vec![[0f32; 32]; rows];
            for (c, x) in x.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                for (row, sums) in sums.iter_mut().enumerate() {
                    let s = &mut sums[c / 32 % 32];
                    *s = plain::unit(&m, row, c / 32)[c % 32].mul_add(*x, *s);
                }
            }
            assert_eq!(bits(&sums.iter_mut().map(|s| halve(s)).collect::<Vec<_>>()), bits(&want));
        }
    }
}
