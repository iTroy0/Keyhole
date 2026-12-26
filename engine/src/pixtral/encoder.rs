//! The encoder's work as a list of steps, each a kernel with its slices of memory, and its running: by the card, or by the
//! kernels' twins on the CPU with the same bits.
//!
//! ```text
//! begin       the patches' matrix, the norm
//! a block     q, k, v of all patches, a slice at a time; every picture's q and k turned
//!             then for each slice of queries, a round at a time: scores, soft, values, join; the slice's output, added
//!             then for each slice: gate and up, gated, down, added
//! end         the merger's norm; four patches gathered to a row; the merger's matrix, the projection's two with GELU between
//! ```
//!
//! **Several pictures** go through one pass over the file: they stand one behind another in the memory, the products take them
//! together, and turning, attention and gathering take each by itself. A slice or a round changes no bit: a row's numbers depend on
//! nothing but its own picture's.
//!
//! **Memory that is used twice.** Gate and up stand where q and k do, which no query reads any more by then; the patches' pixels where q
//! will be; behind the last block the normed patches where k was, the gathered rows where q was, and the rows that are given back
//! where v was. No step reads and writes one buffer but in place.

use super::file::{ALIGN, In, Layout, Sizes, Span, Weights};
use super::{kernels, size};
use crate::gpu::{self, Gpu};
use crate::nemo::shape::Attention;
use crate::nemo_kernels::products::{self, End, Shape, Weights as Packed};
use crate::nemo_kernels::{Access, Bound, Kernel, Pos, attention};
use std::io;
use std::num::NonZeroU64;
use std::ops::Range;
use std::time::{Duration, Instant};
use wgpu::BufferUsages as U;

/// Rows a product takes at a time, and queries the attention does.
const SLICE: usize = 1024;
const ROUND: usize = 64;
/// Multiply-adds of a submission: under 0.1 s on an RX 7900 GRE. Windows resets a card whose work runs for 2 s.
const MOST: u64 = 200_000_000_000;
/// The shape of every product.
const SHAPE: Shape = Shape::Many { positions: 16, ahead: true };
/// How long the encoder waits for its VRAM before the picture is refused: a program that has just ended gives its VRAM back within
/// some seconds.
const VRAM_WAIT: Duration = Duration::from_secs(3);

/// The memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Room {
    /// The weights that are in use: a block's, or behind the last block the merger's and the projection's.
    Weights,
    /// The patches' matrix, the two norms outside the blocks, the table that turns.
    Fixed,
    /// The rows that every part adds to, [patch][width].
    Stream,
    Q,
    K,
    V,
    /// A slice's rows, normed; the attention's output.
    Y,
    /// What a part leaves.
    U,
    Scores,
    Total,
    Classes,
}

const ROOMS: usize = Room::Classes as usize + 1;

/// Bytes of a room.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Slice {
    room: Room,
    at: usize,
    bytes: usize,
}

/// Rows `rows` of `cols` numbers.
fn rows(room: Room, rows: Range<usize>, cols: usize) -> Slice {
    Slice { room, at: 4 * rows.start * cols, bytes: 4 * rows.len() * cols }
}

/// The kernels, by their place in `kernels_of`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Run {
    Patch,
    Norm,
    /// A matrix of width by width: q, k, v and the attention's output.
    Square,
    Turn,
    Scores,
    Soft,
    Values,
    Join,
    Added,
    Wide,
    Gated,
    Down,
    Gathered,
    Merger,
    First,
    Gelu,
    Second,
}

pub(crate) fn kernels_of(s: &Sizes) -> Vec<Kernel> {
    let product = |weights: Packed, rows: usize, cols: usize| products::product(weights, rows, cols, End::Plain, SHAPE);
    let (w, heads, head) = (s.width, s.heads, s.head());
    let join = attention::join(Attention { queries: heads, head, idx_heads: 0, idx_key: 0, top: 0 });
    vec![
        product(Packed::F32, w, size::ROW),
        kernels::norm(w, s.eps),
        product(Packed::Bf16, w, w),
        kernels::turn(heads, head),
        kernels::scores(heads, head),
        kernels::soft(heads),
        kernels::values(heads, head),
        join,
        kernels::added(w),
        product(Packed::Bf16, s.hidden, w),
        kernels::gated(s.hidden),
        product(Packed::Bf16, w, s.hidden),
        kernels::gathered(w),
        product(Packed::F32, w, 4 * w),
        product(Packed::Bf16, s.out, w),
        kernels::bent(s.out),
        product(Packed::Bf16, s.out, s.out),
    ]
}

struct Step {
    run: Run,
    /// What it makes: the name of its time, and of the numbers that are held against a reference's.
    what: &'static str,
    slices: Vec<Slice>,
    pos: Pos,
    groups: [u32; 3],
    /// Multiply-adds, near enough.
    work: u64,
}

/// A picture of a pass: its patches across and down, and where its patches begin among all.
#[derive(Clone, Copy)]
struct Laid {
    across: usize,
    patches: usize,
    first: usize,
}

/// Where the fixed tensors stand in their room, and its bytes.
struct Fixed {
    patch: Slice,
    pre_norm: Slice,
    merger_norm: Slice,
    table: Slice,
    bytes: usize,
}

impl Fixed {
    fn of(s: &Sizes) -> Fixed {
        let mut end = 0;
        let mut next = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(ALIGN);
            Slice { room: Room::Fixed, at, bytes }
        };
        let (patch, pre_norm, merger_norm) = (next(4 * s.width * size::ROW), next(4 * s.width), next(4 * s.width));
        let table = next(4 * s.longest / size::PATCH * s.head());
        Fixed { patch, pre_norm, merger_norm, table, bytes: end }
    }
}

/// The steps of a pass for some pictures, made once: every block has the same.
struct List<'a> {
    s: &'a Sizes,
    layout: &'a Layout,
    fixed: &'a Fixed,
    pictures: Vec<Laid>,
    /// All patches.
    n: usize,
    slice: usize,
    round: usize,
    steps: Vec<Step>,
}

impl List<'_> {
    fn step(&mut self, run: Run, what: &'static str, slices: Vec<Slice>, pos: Pos, groups: [u32; 3], work: usize) {
        self.steps.push(Step { run, what, slices, pos, groups, work: work as u64 });
    }

    /// y = W x for `count` rows; W of so many rows and columns.
    fn product(&mut self, run: Run, what: &'static str, w: Slice, x: Slice, y: Slice, [to, from]: [usize; 2], count: usize) {
        let pos = Pos { count: count as u32, ..Pos::default() };
        self.step(run, what, vec![w, x, y], pos, products::groups(to, count, SHAPE), count * to * from);
    }

    fn norm(&mut self, what: &'static str, x: Slice, w: Slice, y: Slice, count: usize) {
        self.step(Run::Norm, what, vec![x, w, y], Pos { count: count as u32, ..Pos::default() }, [count as u32, 1, 1], 4 * count * self.s.width);
    }

    /// A kernel that takes rows of `cols` numbers one by one.
    fn each(&mut self, run: Run, what: &'static str, slices: Vec<Slice>, cols: usize, count: usize) {
        self.step(run, what, slices, Pos { count: count as u32, ..Pos::default() }, kernels::groups_by_element(cols, count), 32 * count * cols);
    }

    fn weight(&self, of: In) -> Slice {
        let (w, h) = (self.s.width, self.s.hidden);
        let bytes = match of {
            In::Ln1 | In::Ln2 => 4 * w,
            In::Q | In::K | In::V | In::Out => 2 * w * w,
            In::Gate | In::Up | In::Down => 2 * w * h,
        };
        Slice { room: Room::Weights, at: self.layout.block[of as usize], bytes }
    }

    fn slices(&self, n: usize) -> impl Iterator<Item = Range<usize>> {
        let slice = self.slice;
        (0..n).step_by(slice).map(move |from| from..n.min(from + slice))
    }

    fn begin(&mut self) {
        let w = self.s.width;
        for part in self.slices(self.n) {
            let count = part.len();
            self.product(Run::Patch, "patch", self.fixed.patch.clone(), rows(Room::Q, part.clone(), size::ROW), rows(Room::Y, 0..count, w), [w, size::ROW], count);
            self.norm("pre", rows(Room::Y, 0..count, w), self.fixed.pre_norm.clone(), rows(Room::Stream, part, w), count);
        }
    }

    fn block(&mut self) {
        let (w, heads, head, hidden) = (self.s.width, self.s.heads, self.s.head(), self.s.hidden);
        for part in self.slices(self.n) {
            let count = part.len();
            self.norm("ln1", rows(Room::Stream, part.clone(), w), self.weight(In::Ln1), rows(Room::Y, 0..count, w), count);
            for (what, of, room) in [("q", In::Q, Room::Q), ("k", In::K, Room::K), ("v", In::V, Room::V)] {
                self.product(Run::Square, what, self.weight(of), rows(Room::Y, 0..count, w), rows(room, part.clone(), w), [w, w], count);
            }
        }
        for p in self.pictures.clone() {
            let (all, pos) = (p.first..p.first + p.patches, Pos { pos: 0, count: p.patches as u32, copy: p.patches as u32, to: p.across as u32 });
            self.step(Run::Turn, "turn", vec![self.fixed.table.clone(), rows(Room::Q, all.clone(), w), rows(Room::K, all, w)], pos, kernels::groups_by_element(w, p.patches), 4 * p.patches * w);
        }
        for part in self.slices(self.n) {
            for p in self.pictures.clone() {
                let (n, all) = (p.patches, p.first..p.first + p.patches);
                for from in (part.start.max(all.start)..part.end.min(all.end)).step_by(self.round) {
                    let round = from..(from + self.round).min(part.end).min(all.end);
                    let (count, own) = (round.len(), round.start - part.start..round.end - part.start);
                    let pos = Pos { pos: (round.start - p.first) as u32, count: count as u32, copy: n as u32, to: p.across as u32 };
                    let (z, t, c) = (rows(Room::Scores, 0..count, heads * n), rows(Room::Total, 0..count, heads), rows(Room::Classes, 0..count, 4 * w));
                    self.step(Run::Scores, "scores", vec![rows(Room::Q, round, w), rows(Room::K, all.clone(), w), z.clone()], pos, kernels::scores_groups(heads, count, n), count * n * w);
                    self.step(Run::Soft, "soft", vec![z.clone(), t.clone()], pos, [heads as u32, count as u32, 1], 32 * count * heads * n);
                    self.step(Run::Values, "values", vec![z, rows(Room::V, all.clone(), w), c.clone()], pos, kernels::values_groups(heads, head, count), count * n * w);
                    self.step(Run::Join, "join", vec![c, t, rows(Room::Y, own, w)], pos, [count as u32, 1, 1], 4 * count * w);
                }
            }
            let count = part.len();
            self.product(Run::Square, "attention", self.weight(In::Out), rows(Room::Y, 0..count, w), rows(Room::U, 0..count, w), [w, w], count);
            self.each(Run::Added, "middle", vec![rows(Room::U, 0..count, w), rows(Room::Stream, part, w)], w, count);
        }
        for part in self.slices(self.n) {
            let count = part.len();
            self.norm("ln2", rows(Room::Stream, part.clone(), w), self.weight(In::Ln2), rows(Room::Y, 0..count, w), count);
            let (gate, up) = (rows(Room::Q, 0..count, hidden), rows(Room::K, 0..count, hidden));
            self.product(Run::Wide, "gate", self.weight(In::Gate), rows(Room::Y, 0..count, w), gate.clone(), [hidden, w], count);
            self.product(Run::Wide, "up", self.weight(In::Up), rows(Room::Y, 0..count, w), up.clone(), [hidden, w], count);
            self.each(Run::Gated, "gated", vec![up, gate.clone()], hidden, count);
            self.product(Run::Down, "feed-forward", self.weight(In::Down), gate, rows(Room::U, 0..count, w), [w, hidden], count);
            self.each(Run::Added, "block", vec![rows(Room::U, 0..count, w), rows(Room::Stream, part, w)], w, count);
        }
    }

    fn end(&mut self) {
        let (w, out) = (self.s.width, self.s.out);
        for part in self.slices(self.n) {
            self.norm("normed", rows(Room::Stream, part.clone(), w), self.fixed.merger_norm.clone(), rows(Room::K, part.clone(), w), part.len());
        }
        for p in self.pictures.clone() {
            let (first, tokens) = (p.first / 4, p.patches / 4);
            let pos = Pos { pos: 0, count: tokens as u32, copy: p.patches as u32, to: p.across as u32 };
            self.step(Run::Gathered, "merged", vec![rows(Room::K, p.first..p.first + p.patches, w), rows(Room::Q, first..first + tokens, 4 * w)], pos, kernels::groups_by_element(w, tokens), 4 * p.patches * w);
        }
        let last = |i: usize| Slice { room: Room::Weights, at: self.layout.last[i].to, bytes: self.layout.last[i].bytes };
        let [merger, first, second] = [last(0), last(1), last(2)];
        // The gathered rows are read whole before what stands in their other rooms is written over.
        for (run, what, matrix, from, to, sizes) in [
            (Run::Merger, "folded", merger, (Room::Q, 4 * w), (Room::V, w), [w, 4 * w]),
            (Run::First, "fc1", first, (Room::V, w), (Room::K, out), [out, w]),
            (Run::Second, "rows", second, (Room::K, out), (Room::V, out), [out, out]),
        ] {
            if run == Run::Second {
                for part in self.slices(self.n / 4) {
                    let count = part.len();
                    self.each(Run::Gelu, "act", vec![rows(Room::K, part, out)], out, count);
                }
            }
            for part in self.slices(self.n / 4) {
                let count = part.len();
                self.product(run, what, matrix.clone(), rows(from.0, part.clone(), from.1), rows(to.0, part, to.1), sizes, count);
            }
        }
    }
}

/// Bytes of each room for passes of up to `cap` tokens.
fn bytes(s: &Sizes, layout: &Layout, fixed: &Fixed, cap: usize) -> [usize; ROOMS] {
    let (n, w) = (4 * cap, s.width);
    let slice = n.min(SLICE);
    let hidden = slice * s.hidden;
    let numbers = |most: &[usize]| 4 * most.iter().max().expect("some");
    let mut b = [0; ROOMS];
    for (room, bytes) in [
        (Room::Weights, layout.room()),
        (Room::Fixed, fixed.bytes),
        (Room::Stream, 4 * n * w),
        (Room::Q, numbers(&[n * w, hidden, n * size::ROW])),
        (Room::K, numbers(&[n * w, hidden, cap * s.out])),
        (Room::V, numbers(&[n * w, cap * s.out])),
        (Room::Y, 4 * slice * w),
        (Room::U, 4 * slice * w),
        (Room::Scores, 4 * ROUND * s.heads * n),
        (Room::Total, 4 * ROUND * s.heads),
        (Room::Classes, 4 * ROUND * 4 * w),
    ] {
        b[room as usize] = bytes;
    }
    b
}

/// Who computes: the card, or the twins on memory of their own.
enum Hand {
    Card { rooms: Vec<wgpu::Buffer>, pipelines: Vec<wgpu::ComputePipeline> },
    Twin { rooms: Vec<Vec<u32>> },
}

/// Receives what a step has written: its name and the binding's numbers.
pub type Watch<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);

pub struct Encoder {
    pub sizes: Sizes,
    layout: Layout,
    fixed: Fixed,
    weights: Weights,
    kernels: Vec<Kernel>,
    hand: Hand,
    cap: usize,
    /// Bytes of its buffers.
    pub memory: usize,
    slice: usize,
    round: usize,
    /// The row of a break.
    pub row_break: Vec<f32>,
}

/// What a pass took: seconds from its beginning to the rows, and with KEYHOLE_VISION_PROFILE each kind of kernel's seconds
/// by the card's clock ("between": from a submission's end to the next one's begin).
pub struct Took {
    pub seconds: f64,
    pub profile: Vec<(&'static str, f64)>,
}

fn no_ram(bytes: usize) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, format!("the PC has no RAM for the {:.0} MB that the picture encoder needs for its next step", bytes as f64 / 1e6))
}

/// Memory of `bytes` bytes that the queue copies to the beginning of `buffer` in front of its next submission. Where the system has none,
/// an error: wgpu's own answer to that would end the program. It says so as an error of memory or as one of validation.
fn upload<'a>(gpu: &'a Gpu, buffer: &'a wgpu::Buffer, bytes: usize) -> io::Result<wgpu::QueueWriteBufferView<'a>> {
    gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let view = gpu.queue.write_buffer_with(buffer, 0, NonZeroU64::new(bytes as u64).expect("some bytes"));
    let (invalid, short) = (pollster::block_on(gpu.device.pop_error_scope()), pollster::block_on(gpu.device.pop_error_scope()));
    match (view, invalid, short) {
        (Some(view), None, None) => Ok(view),
        (_, Some(e), _) if !e.to_string().to_lowercase().contains("memory") => panic!("wgpu error: {e}"),
        _ => Err(no_ram(bytes)),
    }
}

/// The commands under way of a pass on the card.
struct Card<'a> {
    gpu: &'a Gpu,
    rooms: &'a [wgpu::Buffer],
    pipelines: &'a [wgpu::ComputePipeline],
    pos: wgpu::Buffer,
    /// The clock's places, with what each ends.
    clock: Option<(ash::vk::QueryPool, Vec<&'static str>)>,
}

impl Card<'_> {
    /// Each step's bindings; `first` is the place of the first one's `Pos`.
    fn bound(&self, steps: &[Step], first: usize) -> Vec<wgpu::BindGroup> {
        let part = |buffer, at: usize, bytes: usize| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: at as u64, size: NonZeroU64::new(bytes as u64) });
        let of = |(i, step): (usize, &Step)| {
            let pos = part(&self.pos, (first + i) * ALIGN, 16);
            let slices = step.slices.iter().map(|s| part(&self.rooms[s.room as usize], s.at, s.bytes));
            let entries: Vec<_> = std::iter::once(pos).chain(slices).enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipelines[step.run as usize].get_bind_group_layout(0), entries: &entries })
        };
        steps.iter().enumerate().map(of).collect()
    }

    /// Submits the steps, `MOST` of work at a time.
    fn submit(&mut self, steps: &[Step], bound: &[wgpu::BindGroup]) {
        let mut from = 0;
        while from < steps.len() {
            let mut work = 0;
            let fits = steps[from..].iter().take_while(|s| {
                work += s.work;
                work <= MOST
            });
            let to = from + fits.count().max(1);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            if let Some((pool, ends)) = &mut self.clock {
                self.gpu.stamp(&mut encoder, *pool, ends.len() as u32, None);
                ends.push("between");
            }
            // One pass for all, or where the clock is read behind every kernel one for each.
            let each = if self.clock.is_some() { 1 } else { to - from };
            for at in (from..to).step_by(each) {
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for (step, bind) in steps[at..at + each].iter().zip(&bound[at..]) {
                        pass.set_pipeline(&self.pipelines[step.run as usize]);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(step.groups[0], step.groups[1], step.groups[2]);
                    }
                }
                if let Some((pool, ends)) = &mut self.clock {
                    self.gpu.stamp(&mut encoder, *pool, ends.len() as u32, None);
                    ends.push(steps[at].what);
                }
            }
            self.gpu.submit([encoder.finish()]);
            from = to;
        }
    }

    /// Reads `spans` into the weights' room, while the card computes what was submitted, and waits for that.
    fn weights(&self, from: &Weights, spans: &[Span]) -> io::Result<()> {
        let bytes = spans.iter().map(|s| s.to + s.bytes).max().expect("some");
        from.read(spans, &mut upload(self.gpu, &self.rooms[Room::Weights as usize], bytes)?)?;
        self.gpu.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }
}

/// The twins, one step behind another.
fn by_twins(kernels: &[Kernel], rooms: &mut [Vec<u32>], steps: &[Step], watch: Watch) {
    let at: Vec<(*mut u8, usize)> = rooms.iter_mut().map(|r| (r.as_mut_ptr() as *mut u8, 4 * r.len())).collect();
    for step in steps {
        let Pos { pos, count, copy, to } = step.pos;
        let mut pos = [pos, count, copy, to];
        let mut bindings = vec![(pos.as_mut_ptr() as *mut u8, 16)];
        for s in &step.slices {
            let (room, bytes) = at[s.room as usize];
            assert!(s.at + s.bytes <= bytes, "{}: {s:?} of {bytes}", step.what);
            // Safety: inside the room.
            bindings.push((unsafe { room.add(s.at) }, s.bytes));
        }
        let kernel = &kernels[step.run as usize];
        // Safety: this thread alone uses the rooms, and the rooms that a kernel writes are bound once.
        let bound = unsafe { Bound::new(bindings) };
        (kernel.twin)(&bound, step.groups);
        for (i, _) in kernel.access.iter().enumerate().filter(|(_, a)| **a == Access::Write) {
            watch(step.what, i, bound.f32s(i));
        }
    }
}

impl Encoder {
    /// Reads the header and the small tensors, makes the kernels and all memory for passes of up to `cap` tokens; without a card for
    /// the twins. Where VRAM has no room, an error that says so, and nothing of it is kept.
    pub fn open(path: &std::path::Path, gpu: Option<&Gpu>, cap: usize) -> io::Result<Encoder> {
        let (sizes, layout) = super::file::header(path)?;
        let weights = Weights::open(path)?;
        let side = sizes.longest / size::UNIT;
        let cap = cap.clamp(1, side * side);
        let fixed = Fixed::of(&sizes);
        let mut small = vec![0f32; fixed.bytes / 4];
        for (row, to) in weights.floats(layout.patch)?.chunks_exact(size::NUMBERS).zip(small.chunks_exact_mut(size::ROW)) {
            to[..size::NUMBERS].copy_from_slice(row);
        }
        for (at, v) in [(&fixed.pre_norm, weights.floats(layout.pre_norm)?), (&fixed.merger_norm, weights.floats(layout.merger_norm)?), (&fixed.table, size::turns(sizes.longest / size::PATCH, sizes.head(), sizes.base))] {
            small[at.at / 4..][..v.len()].copy_from_slice(&v);
        }
        let row_break = weights.floats(layout.row_break)?;
        let kernels = kernels_of(&sizes);
        let bytes = bytes(&sizes, &layout, &fixed, cap);
        let memory = bytes.iter().sum();
        let hand = match gpu {
            None => {
                let mut rooms: Vec<Vec<u32>> = bytes.iter().map(|b| vec![0; b.div_ceil(4)]).collect();
                rooms[Room::Fixed as usize].iter_mut().zip(&small).for_each(|(to, v)| *to = v.to_bits());
                Hand::Twin { rooms }
            }
            Some(gpu) => {
                let rooms = bytes.iter().map(|&b| gpu.try_storage(b as u64, VRAM_WAIT)).collect::<Option<Vec<_>>>().ok_or_else(|| {
                    let of = gpu.vram().map_or(String::new(), |(budget, used)| format!(" (in use {:.2} GB of a budget of {:.2})", used as f64 / 1e9, budget as f64 / 1e9));
                    io::Error::new(io::ErrorKind::OutOfMemory, format!("VRAM has no room for the picture encoder's {:.0} MB{of}", memory as f64 / 1e6))
                })?;
                upload(gpu, &rooms[Room::Fixed as usize], fixed.bytes)?.copy_from_slice(gpu::bytes(&small));
                gpu.submit([]);
                let pipelines = std::thread::scope(|scope| {
                    let made: Vec<_> = kernels.iter().map(|k| scope.spawn(move || crate::precise::kernel(gpu, &k.text, &k.constants, &k.access))).collect();
                    made.into_iter().map(|k| k.join().expect("a kernel of this engine")).collect()
                });
                Hand::Card { rooms, pipelines }
            }
        };
        Ok(Encoder { sizes, layout, fixed, weights, kernels, hand, cap, memory, slice: SLICE, round: ROUND, row_break })
    }

    /// The most tokens of a pass.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Slices and rounds of other sizes, which change no bit.
    #[cfg(test)]
    pub fn cut(&mut self, slice: usize, round: usize) {
        assert!(slice <= SLICE && round <= ROUND);
        (self.slice, self.round) = (slice, round);
    }

    /// The rows of the tokens of all pictures, one picture behind another: [token][out]. `pictures` has the patches across and down of each,
    /// `patches` their pixels, [patch][`size::ROW`]. An error leaves the encoder as it was: the next pass writes all that it reads.
    pub fn pass(&mut self, gpu: Option<&Gpu>, pictures: &[[usize; 2]], patches: &[f32], watch: Watch) -> io::Result<(Vec<f32>, Took)> {
        let start = Instant::now();
        let mut n = 0;
        let laid = pictures.iter().map(|&[across, down]| {
            n += across * down;
            Laid { across, patches: across * down, first: n - across * down }
        }).collect();
        assert!(n > 0 && n <= 4 * self.cap && patches.len() == n * size::ROW, "a pass of {n} patches, and the memory is for {}", 4 * self.cap);
        assert!(pictures.iter().all(|p| p.iter().all(|&side| side % 2 == 0 && side <= self.sizes.longest / size::PATCH)));
        let mut list = List { s: &self.sizes, layout: &self.layout, fixed: &self.fixed, pictures: laid, n, slice: self.slice, round: self.round, steps: vec![] };
        list.begin();
        let begin = std::mem::take(&mut list.steps);
        list.block();
        let block = std::mem::take(&mut list.steps);
        list.end();
        let end = list.steps;
        let whole = |b: usize| [Span { at: self.layout.blocks[b], to: 0, bytes: self.layout.block_bytes }];
        let mut out = vec![0f32; n / 4 * self.sizes.out];
        let mut profile: Vec<(&'static str, f64)> = vec![];
        match (&mut self.hand, gpu) {
            (Hand::Twin { rooms }, _) => {
                rooms[Room::Q as usize].iter_mut().zip(patches).for_each(|(to, v)| *to = v.to_bits());
                by_twins(&self.kernels, rooms, &begin, watch);
                for b in 0..self.sizes.blocks {
                    self.weights.read(&whole(b), words(&mut rooms[Room::Weights as usize]))?;
                    by_twins(&self.kernels, rooms, &block, watch);
                }
                self.weights.read(&self.layout.last, words(&mut rooms[Room::Weights as usize]))?;
                by_twins(&self.kernels, rooms, &end, watch);
                out.iter_mut().zip(&rooms[Room::V as usize]).for_each(|(to, v)| *to = f32::from_bits(*v));
            }
            (Hand::Card { .. }, None) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "the picture encoder was opened on a card and is asked to run without it")),
            (Hand::Card { rooms, pipelines }, Some(gpu)) => {
                let steps = [&begin, &block, &end].map(|list| list.len());
                let uniform = (steps.iter().sum::<usize>() * ALIGN) as u64;
                let pos = gpu.try_buffer(uniform, U::UNIFORM | U::COPY_DST, VRAM_WAIT).ok_or_else(|| no_ram(uniform as usize))?;
                let back = gpu.try_buffer(4 * out.len() as u64, U::MAP_READ | U::COPY_DST, VRAM_WAIT).ok_or_else(|| no_ram(4 * out.len()))?;
                {
                    let mut view = upload(gpu, &pos, uniform as usize)?;
                    for (step, to) in begin.iter().chain(&block).chain(&end).zip(view.chunks_exact_mut(ALIGN)) {
                        to[..16].copy_from_slice(&step.pos.bytes());
                    }
                }
                let clock = std::env::var_os("KEYHOLE_VISION_PROFILE").map(|_| {
                    let most = (2 * (steps[0] + self.sizes.blocks * steps[1] + steps[2])) as u32;
                    let pool = gpu.stamps(most);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    gpu.stamp(&mut encoder, pool, 0, Some(most));
                    gpu.submit([encoder.finish()]);
                    (pool, vec!["between"])
                });
                let mut card = Card { gpu, rooms, pipelines, pos, clock };
                upload(gpu, &rooms[Room::Q as usize], 4 * patches.len())?.copy_from_slice(gpu::bytes(patches));
                let of_begin = card.bound(&begin, 0);
                let of_block = card.bound(&block, steps[0]);
                let of_end = card.bound(&end, steps[0] + steps[1]);
                card.submit(&begin, &of_begin);
                for b in 0..self.sizes.blocks {
                    card.weights(&self.weights, &whole(b))?;
                    card.submit(&block, &of_block);
                }
                card.weights(&self.weights, &self.layout.last)?;
                card.submit(&end, &of_end);
                gpu.finish(gpu.device.create_command_encoder(&Default::default()), &rooms[Room::V as usize], &back, &mut out);
                if let Some((pool, ends)) = card.clock {
                    let at = gpu.stamped(pool, ends.len() as u32);
                    for (i, what) in ends.iter().enumerate().skip(1) {
                        let took = at[i].saturating_sub(at[i - 1]) as f64 / 1e9;
                        match profile.iter_mut().find(|(name, _)| name == what) {
                            Some(kind) => kind.1 += took,
                            None => profile.push((what, took)),
                        }
                    }
                }
            }
        }
        Ok((out, Took { seconds: start.elapsed().as_secs_f64(), profile }))
    }
}

/// Words as the bytes they are.
fn words(v: &mut [u32]) -> &mut [u8] {
    // Safety: any bytes are words, and the slice is borrowed alone.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, 4 * v.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The memory of an upload that the system does not have, here 2^40 bytes, is an error in words, and the device goes on. The buffer
    /// it is for only says that it is so large, and nothing is written to it.
    #[test]
    fn an_upload_without_ram_is_an_error() {
        use wgpu::hal::{api::Vulkan, vulkan::Device};
        let Some(gpu) = Gpu::of_a_test() else { return };
        let bytes = 1usize << 40;
        let info = ash::vk::BufferCreateInfo::default().size(256).usage(ash::vk::BufferUsageFlags::TRANSFER_DST);
        // Safety: a new buffer that wgpu destroys with its own.
        let buffer = unsafe {
            let raw = gpu.raw().create_buffer(&info, None).unwrap();
            gpu.device.create_buffer_from_hal::<Vulkan>(Device::buffer_from_raw(raw), &wgpu::BufferDescriptor { label: None, size: bytes as u64, usage: U::COPY_DST, mapped_at_creation: false })
        };
        let e = upload(&gpu, &buffer, bytes).map(|_| ()).unwrap_err();
        assert!(e.kind() == io::ErrorKind::OutOfMemory && e.to_string().contains("no RAM for the 1099512 MB"), "{e}");
        let small = gpu.storage(256);
        upload(&gpu, &small, 256).unwrap().fill(3);
        let mut back = [0f32; 64];
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), &small, &gpu.staging(256), &mut back);
        assert!(back.iter().all(|v| v.to_bits() == 0x0303_0303));
    }
}
