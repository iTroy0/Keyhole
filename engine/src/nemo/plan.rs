//! A pass as plain data: which kernel runs when, on which buffers. `plan` makes it from the model's shape, the sizes the
//! load settled and the run, and from nothing else; the card and the twin (`super::exec`) carry it out. So the wiring of
//! the whole model can be looked at, checked (`check`) and run without a card.
//!
//! The list of steps depends on how many positions the run has, on whether its last one sees more than the attention reads
//! (`Attention::top`) and on which logits are asked for, on nothing else: what changes from run to run stands in `Pos`. A
//! group of a kernel that has nothing to do for the run's positions returns at once.
//!
//! **A long run** (`goes_long`) computes its picks on the GPU, by expert: those of VRAM in their slots, others in
//! `Buf::Scratch`, which the CPU writes over the link. Some the CPU computes, and copies bring their outputs to the others'. Its plan is as fixed as any other: it has for each stage the kernels
//! of `2 * PLACES` helpings, and the CPU says which helping is carried out when, and how often (`Step::Help`). It has up to
//! `Sizes::long` positions and goes through each stage in **turns** of `Sizes::rows`: first the picks of all turns, then what is free of
//! the experts, turn after turn, beside one set of helpings for all of them, then their sums. So an expert travels once for the whole
//! run, and most buffers have rows for a turn alone (`Buf::of_the_run`). The state goes from turn to turn in the two copies behind the one
//! that the run reads (`Run::copies`).
//!
//! **With the drafting head** (`super::head`) every such plan ends in the head's entries of the run's positions, behind the logits, and
//! `draft` is a plan of its own: a step of the head.
//!
//! `plan` is written in parts: `ends` the streams and the logits, `block` a block from its mixer to its last write,
//! `attention` and `experts` theirs, `long` a long run's turns, `head` the drafting head's. What is served in rounds or chunks binds the
//! buffers from its first row on.

use super::ledger;
use super::shape::Shape;
use crate::nemo_kernels::experts::Two;
use crate::nemo_kernels::products::{self, End, Part, Weights};
use crate::nemo_kernels::streams::{self, Written as Write};
use crate::nemo_kernels::{attention as attend, by_expert, carry, choice, delta, experts as routed_experts, fetch, indexer, routed, router};
use crate::nemo_kernels::{Access, Kernel, Pos};
use std::collections::HashMap;
use std::ops::Range;

mod attention;
mod block;
mod ends;
mod experts;
mod head;
mod long;
#[cfg(test)]
mod walk;

/// The most positions of a run that leaves the state behind each of them, in a copy of its own (`delta::copy_behind`): a written
/// token and the drafts it is run with. The GPU has all of such a run in one submission (`super::card`).
pub const SHORT: usize = delta::COPIES - 1;

/// What goes through the model at once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Run {
    /// The position of its first token.
    pub pos: usize,
    pub count: usize,
    /// The copy of the state it starts from; it writes others (`delta::copy_behind`).
    pub copy: usize,
    pub logits: Rows,
}

impl Run {
    /// Whether the last of its first `end` positions sees more than the attention reads: the indexer then chooses for the turn that
    /// ends there.
    fn chooses(&self, shape: &Shape, end: usize) -> bool {
        self.pos + end > shape.attention.top
    }

    /// The copies of the state that a turn, one of `turns`, reads and writes (`Pos::copy`, `Pos::to`): it goes on from what the turn before
    /// it left and never writes what it reads, for a head's two workgroups (`delta::long`) read the same part of the window, one
    /// perhaps when the other is done. The last turn leaves the state where the next run looks for it (`delta::copy_behind`).
    fn copies(&self, turn: usize, turns: usize) -> (u32, u32) {
        let last = delta::to(self.copy, self.count);
        if last == delta::EACH {
            return (self.copy as u32, last);
        }
        let left = |turn: usize| (last + ((turns - 1 - turn) % 2) as u32) % delta::COPIES as u32;
        (if turn == 0 { self.copy as u32 } else { left(turn - 1) }, left(turn))
    }
}

/// The rows of a run whose logits are asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rows {
    None,
    Last,
    All,
}

/// What the load settled.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Sizes {
    /// Positions the context has room for.
    pub ctx: usize,
    /// The most positions of a short run, and of a long one's turn.
    pub rows: usize,
    /// The most positions of a long run, and the fewest. Where there is no long run, `rows`.
    pub long: usize,
    pub long_from: usize,
    /// Experts that `Buf::Scratch` has room for; 0: no run goes long. Whether the CPU writes them there itself, in VRAM that it
    /// sees; else they go through `Buf::Passing`.
    pub scratch: usize,
    pub direct: bool,
    /// Positions the attention serves at a time, positions the experts in VRAM serve at a time, rows of logits at a time.
    pub round: usize,
    pub chunk: usize,
    pub logits: usize,
    /// Bytes of each stage's buffer of experts, in which others may lie too (`super::room`).
    pub experts: Vec<u64>,
    /// How the matrices that the file has in F32 are held, the routers and those of the indexer's heads' weights: BF16
    /// where the lower halves of all their numbers are zero, which gives the same numbers in half the room, else F32.
    pub floats: Weights,
    /// The shapes of the products (`products::Shapes`).
    pub shapes: products::Shapes,
    /// With a drafting head: it drafts among so many tokens, the first of the vocabulary, and among so many others at most, which the text
    /// held last (`head::Seen`).
    pub list: usize,
    pub seen: usize,
    /// Whether what every mixer, router and latent read and the picks are kept for a check (`Buf::Record`,
    /// `ledger::Kept`), and the logits of every position of a run rather than of `logits` (`Buf::HostLogits`).
    pub record: bool,
}

/// Whether a run of so many positions has its experts computed on the GPU, by expert, but for some that few positions picked.
pub fn goes_long(sizes: &Sizes, count: usize) -> bool {
    sizes.scratch > 0 && count >= sizes.long_from && !sizes.record
}

/// The buffers of a pass. The numbers are blocks, or stages for `Experts`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Buf {
    /// The plan's uniforms, `UNIFORM` bytes apart.
    Pos,

    // A row for each position of the run, or of its turn (`of_the_run`).
    /// The token's embedding [width], written by the CPU into RAM that the GPU reads.
    Embed,
    /// The three residual streams [3][width].
    Streams,
    /// What a mixer reads, and at the end the output matrix [width]; what router and latent read [width].
    X,
    R,
    /// The input of the indexer's queries, then of the feed-forward part [width].
    Y,
    /// A mixer's projections, or a dense part's hidden values.
    Wide,
    /// A mixer's outputs before its last product, or the shared expert's hidden values.
    Mid,
    /// What a mixer, a dense part or the shared expert leaves [width]; what the routed experts leave [width].
    U,
    V,
    /// The indexer's queries and its heads' weights.
    IdxQuery,
    IdxWeight,
    /// The positions the attention reads [top].
    Chosen,
    /// The router's outputs [experts], the experts' input [latent], the picks (`nemo_kernels::picked_words`).
    Logit,
    Z,
    Picked,
    /// Each pick's output [used][latent]: of the picks in VRAM, in a long run of all.
    Outs,
    /// The routed sum, normed [latent].
    Sum,

    // A row for each position of a round.
    /// Sort keys of the indexer's scores [ctx].
    Keys,
    Soft,
    Total,
    Classes,
    // A row for each position of a chunk: hidden values of the experts in VRAM [used][ff]; for a helping as many pairs' [ff].
    Hidden,

    // RAM that both processors see.
    /// What the CPU's part of a stage reads (`nemo_kernels::host_words`).
    HostIn,
    /// The outputs of the CPU's picks, a row for each position [used][latent]; in a long run one behind another, as it computes them.
    Back,
    /// The rows of logits asked for, the first asked for in row 0.
    HostLogits,
    /// With `Sizes::record`, where `ledger::kept` says.
    Record,
    /// Experts on their way out of VRAM, and into it (`Coming`: VRAM that the CPU writes, where the card has such).
    Leaving,
    Coming,
    /// In a long run, experts on their way into `Scratch` where the CPU cannot write it (`Sizes::direct`), a place for each slot there.
    Passing,
    /// Which experts and pairs a helping of a long run computes (`nemo_kernels::by_expert::fill`), where `ledger::helping` says.
    Lists,

    // What a conversation is, by block: the copies of the state and of the window (`delta::COPIES`), one behind another; keys,
    // values and the indexer's keys by position.
    State(u8),
    Window(u8),
    K(u8),
    Values(u8),
    I(u8),
    /// For the drafting head: what the output matrix read behind the position before the next, for each copy of the state, and in one
    /// row more what the head's own last step gave it (`nemo_kernels::carry`).
    Before,

    // The model.
    Weight(u8, Tensor),
    /// The numbers of every write and read of the streams, `JOINT_BYTES` apart, in the order of the pass.
    Joints,
    /// The last norm's weights, and the output matrix.
    EndNorm,
    Output,
    /// The output matrix's rows of the text's tokens that the drafting head's list has not, a matrix of `Sizes::seen` rows (`head::Seen`).
    Seen,
    /// A stage's experts in VRAM, where `super::room` says.
    Experts(u8),
    /// Experts of any stage that VRAM has no slot for, there for that stage of a long run.
    Scratch,
    /// Where each expert begins in its stage's buffer, in vec4s, or `nemo_kernels::NONE`: a stage's [experts] where `ledger::slots_of` says.
    Slots,
    /// What `nemo_kernels::fetch` could write into; nothing reads it.
    Sink,
}

/// The weights of a block.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Tensor {
    /// The mixer's one input product: its projections joined by rows (`Delta::rows`, `Attention::rows`).
    Input,
    /// The convolution's taps; the decay's `a` and `dt` and the heads' norm, one behind another.
    Conv,
    Heads,
    /// The mixer's last product.
    Out,
    /// The indexer's norms, weight then bias; its queries' matrix; its heads' weights' matrix.
    KeyNorm,
    QueryNorm,
    IdxQuery,
    IdxWeight,
    /// The norms of what the mixer reads, of what router and latent read, and of what the feed-forward part reads.
    MixerNorm,
    MoeNorm,
    FfnNorm,
    Router,
    Bias,
    LatentDown,
    LatentUp,
    RoutedNorm,
    SharedUp,
    SharedDown,
    DenseUp,
    DenseDown,
    /// Of the drafting head's block: the norms of the token's embedding and of what the model held before it, the halves by columns of
    /// the matrix that joins the two, and the last norm.
    EmbedNorm,
    StateNorm,
    EmbedIn,
    StateIn,
    HeadNorm,
}

/// Bytes from a uniform to the next, and from a joint's numbers to the next.
pub const UNIFORM: u64 = 256;
pub const JOINT_BYTES: u64 = 256;
/// What a slice's first byte is a multiple of, on every card.
pub const ALIGN: u64 = 32;
/// Experts that `Buf::Leaving` and `Buf::Coming` have room for: the most that trade places behind a pass, those of a written
/// position at least. A test's small
/// stages, of twelve experts, take several turns too.
pub const MOVING: usize = if cfg!(test) { 4 } else { 8 };
/// Helpings of a stage that the CPU can have given and not yet seen done, of either kind: places 0 to 7 of `Buf::Lists` are for
/// experts in their stage's slots, 8 to 15 for those of `Buf::Scratch`.
pub const PLACES: usize = 8;

/// How long a buffer's contents hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Holds {
    /// From run to run: weights, the state, keys and values.
    Always,
    /// From where this plan writes it.
    FromThisRun,
    /// The CPU fills it before the run.
    FromTheCpu,
}

impl Buf {
    /// Whether it has a row for each position of a run: what a stage leaves for the CPU and the experts, and what waits meanwhile. The
    /// others with rows have them for a turn, one turn's written over by the next one's.
    pub fn of_the_run(self) -> bool {
        use Buf::*;
        matches!(self, Embed | Streams | X | U | Z | Picked | Outs | HostIn)
    }

    pub fn holds(self) -> Holds {
        use Buf::*;
        match self {
            Pos | Embed | Lists => Holds::FromTheCpu,
            State(_) | Window(_) | K(_) | Values(_) | I(_) | Before | Weight(..) | Joints | EndNorm | Output | Seen | Experts(_) | Scratch | Slots | Sink | Leaving | Coming | Passing => Holds::Always,
            _ => Holds::FromThisRun,
        }
    }
}

/// Part of a buffer: `at` is a multiple of `ALIGN`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Slice {
    pub buf: Buf,
    pub at: u64,
    pub bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Step {
    /// A kernel (its place in `Kernels::list`) on its bindings, for a block. What waits for what follows from the buffers.
    Run { kernel: usize, bind: Vec<Slice>, groups: [u32; 3], block: u8 },
    Copy { from: Slice, to: Slice },
    /// The stage's rows of `Buf::HostIn` are written: the CPU's part may begin.
    Signal(u8),
    /// Nothing behind this runs before the CPU's part of the stage has filled `Buf::Back`.
    Wait(u8),
    /// All that the run leaves for the CPU is there: it need not wait for what is behind this.
    Given,

    // Of a long run, each up to the next of these three, for this stage:
    /// The steps need nothing of the CPU and give it nothing: carried out once, in their order among themselves, at any time before
    /// `Helped`, between any two helpings.
    Free(u8),
    /// The steps compute the helping that the CPU has put into this place of `Buf::Lists`: carried out each time it says so, in the
    /// order in which it does, or never.
    Help(u8, u8),
    /// The CPU has no more helpings and copies: every pick's row of `Buf::Outs` is written.
    Helped(u8),
}

/// The steps of a stage of a long run, by their places in the plan.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Helpings {
    pub stage: usize,
    pub signal: usize,
    /// Each `Free`'s.
    pub free: Vec<Range<usize>>,
    /// By place of `Buf::Lists`.
    pub help: Vec<Range<usize>>,
    pub helped: usize,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Plan {
    pub run: Run,
    /// What `Buf::Pos` holds, one every `UNIFORM` bytes.
    pub uniforms: Vec<Pos>,
    pub steps: Vec<Step>,
}

impl Plan {
    /// Whether the plan of `run`, made with the same shape and sizes, has these very steps.
    pub fn has_steps_of(&self, shape: &Shape, sizes: &Sizes, run: Run) -> bool {
        let choosing = |run: Run| (0..run.count).step_by(sizes.rows).filter(|first| run.chooses(shape, (first + sizes.rows).min(run.count))).count();
        let of = |run: Run| (run.count, run.logits, choosing(run), run.copy == carry::OWN[0]); // a step of the head writes the other row of `OWN`
        of(run) == of(self.run)
    }

    /// Makes it the plan of `run`, whose steps it has.
    pub fn goes_to(&mut self, run: Run) {
        let all = delta::COPIES as u32;
        for of in &mut self.uniforms {
            of.pos = of.pos - self.run.pos as u32 + run.pos as u32;
            (of.copy, of.to) = match of.to {
                delta::EACH => (run.copy as u32, delta::EACH),
                // Each turn's lie as far behind the run's (`Run::copies`).
                _ => [of.copy, of.to].map(|copy| (copy + all - self.run.copy as u32 + run.copy as u32) % all).into(),
            };
        }
        self.run = run;
    }

    /// Whether the step is one of a helping's kernels, which run when the CPU says so and not in their turn.
    pub fn of_a_helping(&self, step: usize) -> bool {
        let mark = self.steps[..step].iter().rev().find(|s| !matches!(s, Step::Run { .. } | Step::Copy { .. }));
        !matches!(self.steps[step], Step::Free(_) | Step::Help(..) | Step::Helped(_)) && matches!(mark, Some(Step::Help(..)))
    }

    /// The stages of a long run; none of a short one.
    pub fn helpings(&self) -> Vec<Helpings> {
        let (mut all, mut signal) = (vec![], 0);
        for (at, step) in self.steps.iter().enumerate() {
            match step {
                Step::Signal(_) => signal = at,
                Step::Helped(s) => {
                    let marks: Vec<usize> = (signal + 1..=at).filter(|&i| matches!(self.steps[i], Step::Free(_) | Step::Help(..) | Step::Helped(_))).collect();
                    let of = |free: bool| marks.windows(2).filter(|w| matches!(self.steps[w[0]], Step::Free(_)) == free).map(|w| w[0] + 1..w[1]).collect();
                    all.push(Helpings { stage: *s as usize, signal, free: of(true), help: of(false), helped: at });
                }
                _ => {}
            }
        }
        all
    }

    /// The stages whose parts it asks for, one behind another.
    pub fn stages(&self) -> Range<usize> {
        let mut all = self.steps.iter().filter_map(|step| if let Step::Signal(s) = step { Some(*s as usize) } else { None });
        let first = all.next();
        first.map_or(0..0, |first| first..first + 1 + all.count())
    }
}

/// Every kernel that the plans of a load take, made once.
#[derive(Default)]
pub struct Kernels {
    pub list: Vec<Kernel>,
    by_name: HashMap<String, usize>,
    uses: Vec<(Use, usize)>,
}

/// What a step runs: a kernel's maker with the arguments that differ within a load.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Use {
    Streams(Write, usize),
    /// Of `rows` rows of a matrix that has `all`, the first of them its row `first`.
    Product { weights: Weights, rows: usize, cols: usize, end: End, shape: products::Shape, first: usize, all: usize },
    /// Of all of a matrix whose rows are in several packings.
    Joint { parts: Vec<Part>, rows: usize, cols: usize, shape: products::Shape },
    Delta,
    /// Of a turn longer than `SHORT`: the walk, and the norms behind it.
    DeltaLong,
    Norms,
    LayerNorm,
    File,
    /// The rows a workgroup takes.
    Scores(usize),
    Choose,
    /// Whether the turn's last position sees more than the attention reads, and which way the round goes.
    Attend(bool, attend::Way),
    Soft(attend::Way),
    Values(bool, attend::Way),
    Join,
    Pick,
    Fetch,
    /// The experts of a stage, by their packings.
    Up(Two),
    Down(Two),
    HelpingUp(Two),
    HelpingDown(Two),
    Routed,
    Before,
    Behind,
}

impl Use {
    fn kernel(self, shape: &Shape, sizes: &Sizes) -> Kernel {
        match self {
            Use::Streams(write, reads) => streams::streams(shape.width, shape.eps_rms, write, reads),
            Use::Product { weights, rows, cols, end, shape, first, all } => products::part(weights, rows, cols, end, shape, first, all),
            Use::Joint { parts, rows, cols, shape } => products::joint(&parts, cols, rows, shape),
            Use::Delta => delta::delta(shape.delta, shape.eps_rms),
            Use::DeltaLong => delta::long::long(shape.delta),
            Use::Norms => delta::long::norms(shape.delta, shape.eps_rms),
            Use::LayerNorm => indexer::layer_norm(shape.width, shape.eps_ln),
            Use::File => indexer::file(shape.attention, shape.eps_ln),
            Use::Scores(t) => indexer::scores(shape.attention, sizes.ctx, t),
            Use::Choose => choice::choose(sizes.ctx, shape.attention.top),
            Use::Attend(chosen, way) => attend::scores(shape.attention, chosen, way),
            Use::Soft(way) => attend::soft(shape.attention, way),
            Use::Values(chosen, way) => attend::values(shape.attention, chosen, way),
            Use::Join => attend::join(shape.attention),
            Use::Pick => router::pick(shape.moe),
            Use::Fetch => fetch::fetch(),
            Use::Up(of) => routed_experts::up(shape.moe, of),
            Use::Down(of) => routed_experts::down(shape.moe, of),
            Use::HelpingUp(of) => by_expert::up(shape.moe, of, by_expert::shape(of[0])),
            Use::HelpingDown(of) => by_expert::down(shape.moe, of, by_expert::shape(of[1])),
            Use::Routed => routed::routed(shape.moe, shape.eps_rms),
            Use::Before => carry::before(shape.width),
            Use::Behind => carry::behind(shape.width),
        }
    }
}

impl Kernels {
    /// Every kernel that a plan of these sizes takes: those of the plans of the shortest run of each kind, for a longer one
    /// takes no other, nor does one of several turns.
    pub fn of(shape: &Shape, sizes: &Sizes) -> Kernels {
        let mut kernels = Kernels::default();
        kernels.more(shape, sizes);
        kernels
    }

    /// Those that plans of other `Sizes::shapes` take beside them.
    pub fn more(&mut self, shape: &Shape, sizes: &Sizes) {
        let mut kinds = vec![];
        let mut matrices: Vec<(Weights, usize, usize)> = vec![(shape.output(), shape.vocab, shape.width)];
        for (b, t) in shape.all_blocks().flat_map(|b| shape.weights(b).into_iter().map(move |t| (b, t))) {
            for part in ledger::parts(shape, sizes, b, t) {
                let matrix = (part.weights, part.rows, shape.size(b, t).1);
                if !matrices.contains(&matrix) {
                    matrices.push(matrix);
                }
            }
        }
        for count in 1..=sizes.rows.min(sizes.ctx) {
            let shapes = matrices.iter().map(|&(weights, rows, cols)| sizes.shapes.of(weights, rows, cols, count)).chain((count <= SHORT).then(|| products::joint_shape(count)));
            let kind = (shapes.collect::<Vec<_>>(), indexer::score_rows(count.min(sizes.round)), attend::way(count.min(sizes.round)), goes_long(sizes, count));
            if kinds.contains(&kind) {
                continue;
            }
            kinds.push(kind);
            // From the text's first position, and at the end of the context, where the attention chooses if it ever does.
            for pos in [0, sizes.ctx - count] {
                let run = Run { pos, count, copy: 0, logits: if count <= ledger::logit_rows(sizes) { Rows::All } else { Rows::Last } };
                make(shape, sizes, run, &mut |what| self.made(what, shape, sizes));
            }
        }
        for pos in if shape.head { vec![0, sizes.ctx - 1] } else { vec![] } {
            make_draft(shape, sizes, pos, 0, &mut |what| self.made(what, shape, sizes));
        }
    }

    /// The kernel's place, which is made now if it was not before.
    fn made(&mut self, what: Use, shape: &Shape, sizes: &Sizes) -> usize {
        self.uses.iter().find(|(u, _)| *u == what).map(|u| u.1).unwrap_or_else(|| {
            let place = self.add(what.clone().kernel(shape, sizes));
            self.uses.push((what, place));
            place
        })
    }

    fn place(&self, what: Use) -> usize {
        self.uses.iter().find(|(u, _)| *u == what).unwrap_or_else(|| panic!("no kernel was made for {what:?}")).1
    }

    /// The kernel's place in the list; one of the same name is there already.
    pub fn add(&mut self, kernel: Kernel) -> usize {
        let next = self.list.len();
        let place = *self.by_name.entry(kernel.name.clone()).or_insert(next);
        if place == next {
            self.list.push(kernel);
        }
        place
    }
}

/// The pass of a run, from the embedding's rows in `Buf::Embed` to the logits in `Buf::HostLogits`: the same arguments
/// give the same plan. `kernels` are those of the same shape and sizes.
pub fn plan(shape: &Shape, sizes: &Sizes, kernels: &Kernels, run: Run) -> Plan {
    make(shape, sizes, run, &mut |what| kernels.place(what))
}

/// A step of the drafting head for the token at `pos`, whose embedding is row 0 of `Buf::Embed`: the logits behind it into
/// `Buf::HostLogits`, of the vocabulary's first `Sizes::list` tokens and then of `Buf::Seen`'s, its own stage's part between. `copy` is the row of `Buf::Before` that holds what
/// stands before the token: the state's copy where the text ends, or the one of `carry::OWN` that the
/// step before it wrote; it writes the other, the first where it begins from the text's. The text stays where it is.
pub fn draft(shape: &Shape, sizes: &Sizes, kernels: &Kernels, pos: usize, copy: usize) -> Plan {
    make_draft(shape, sizes, pos, copy, &mut |what| kernels.place(what))
}

fn make_draft(shape: &Shape, sizes: &Sizes, pos: usize, copy: usize, place: &mut dyn FnMut(Use) -> usize) -> Plan {
    assert!(shape.head && pos < sizes.ctx && copy < carry::BEFORE, "a draft at {pos} of {} from {copy}", sizes.ctx);
    let mut m = Making::of(shape, sizes, Run { pos, count: 1, copy, logits: Rows::None }, place);
    m.at_once();
    m.draft();
    m.plan()
}

fn make(shape: &Shape, sizes: &Sizes, run: Run, place: &mut dyn FnMut(Use) -> usize) -> Plan {
    let Run { pos, count, copy, logits } = run;
    let (long, most) = (goes_long(sizes, count), if goes_long(sizes, count) { sizes.long } else { sizes.rows });
    assert!((1..=most).contains(&count) && pos + count <= sizes.ctx && copy < delta::COPIES, "{run:?} in a context of {} and rows for {most}", sizes.ctx);
    assert!(logits != Rows::All || count <= ledger::logit_rows(sizes), "{run:?} with room for the logits of {} positions", ledger::logit_rows(sizes));
    let mut m = Making::of(shape, sizes, run, place);
    let turns = if long {
        m.long_run()
    } else {
        m.at_once();
        m.start();
        (0..shape.blocks.len()).for_each(|b| m.block(b));
        vec![m.turn.clone()]
    };
    m.logits();
    if shape.head {
        m.entries(&turns);
    }
    m.plan()
}

/// Rows of the run that a kernel serves at once: from `first` on, which is row `within` of its turn, `count` of them, and the uniform
/// that says so.
#[derive(Clone, Copy, Default)]
struct Served {
    first: usize,
    within: usize,
    count: usize,
    uniform: usize,
}

/// The rows of a run that go through its blocks together: all of a short one's, up to `Sizes::rows` of a long one's. The attention
/// serves them in rounds, and in a short run the experts in VRAM in chunks.
#[derive(Clone, Default)]
struct Turn {
    all: Served,
    rounds: Vec<Served>,
    chunks: Vec<Served>,
}

/// A plan in the making.
struct Making<'a> {
    shape: &'a Shape,
    sizes: &'a Sizes,
    run: Run,
    place: &'a mut dyn FnMut(Use) -> usize,
    uniforms: Vec<Pos>,
    steps: Vec<Step>,
    /// The block whose steps are being written, and the joints written so far.
    block: usize,
    joint: u64,
    /// What the steps being written serve.
    turn: Turn,
}

impl<'a> Making<'a> {
    fn of(shape: &'a Shape, sizes: &'a Sizes, run: Run, place: &'a mut dyn FnMut(Use) -> usize) -> Making<'a> {
        Making { shape, sizes, run, place, uniforms: vec![], steps: vec![], block: 0, joint: 0, turn: Turn::default() }
    }

    /// All of a short run's rows are one turn.
    fn at_once(&mut self) {
        self.turn = self.turn(0, self.run.count);
        self.turn.chunks = self.cut(self.turn.all, self.sizes.chunk);
    }

    fn plan(self) -> Plan {
        Plan { run: self.run, uniforms: self.uniforms, steps: self.steps }
    }

    /// Rows of the run with a uniform of their own.
    fn serve(&mut self, first: usize, count: usize) -> Served {
        let (copy, to) = self.run.copies(first / self.sizes.rows, self.run.count.div_ceil(self.sizes.rows));
        self.uniforms.push(Pos { pos: (self.run.pos + first) as u32, count: count as u32, copy, to });
        Served { first, within: first % self.sizes.rows, count, uniform: self.uniforms.len() - 1 }
    }

    /// These rows in pieces of `most`.
    fn cut(&mut self, of: Served, most: usize) -> Vec<Served> {
        (0..of.count).step_by(most).map(|first| self.serve(of.first + first, most.min(of.count - first))).collect()
    }

    /// A turn of the run.
    fn turn(&mut self, first: usize, count: usize) -> Turn {
        let all = self.serve(first, count);
        Turn { all, rounds: self.cut(all, self.sizes.round), chunks: vec![] }
    }

    /// All rows of the turn.
    fn all(&self) -> Served {
        self.turn.all
    }

    /// Whether the turn's last position sees more than the attention reads: the indexer then chooses.
    fn choosing(&self) -> bool {
        self.run.chooses(self.shape, self.all().first + self.all().count)
    }

    fn weight(&self, t: Tensor) -> Slice {
        self.whole(Buf::Weight(self.block as u8, t))
    }

    fn whole(&self, buf: Buf) -> Slice {
        Slice { buf, at: 0, bytes: ledger::bytes(self.shape, self.sizes, buf) }
    }

    fn run(&mut self, what: Use, of: Served, bind: impl IntoIterator<Item = Slice>, groups: [u32; 3]) {
        let pos = Slice { buf: Buf::Pos, at: of.uniform as u64 * UNIFORM, bytes: 16 };
        let kernel = (self.place)(what);
        self.steps.push(Step::Run { kernel, bind: [pos].into_iter().chain(bind).collect(), groups, block: self.block as u8 });
    }

    /// A weight of the block times each row's numbers in `from`, into `to`.
    fn product(&mut self, t: Tensor, end: End, from: Buf, to: Buf) {
        let (of, (rows, cols), parts) = (self.all(), self.shape.size(self.block, t), ledger::parts(self.shape, self.sizes, self.block, t));
        self.multiply(self.whole(Buf::Weight(self.block as u8, t)), parts, (rows, cols, end), of, row(from, cols, of), row(to, rows, of));
    }

    /// The first `bytes` of a matrix read ahead beside the kernel before. A longer run's kernels read enough by themselves.
    fn fetch(&mut self, matrix: Buf, bytes: u64) {
        if self.run.count == 1 {
            let whole = self.whole(matrix);
            self.run(Use::Fetch, self.all(), [Slice { bytes: whole.bytes.min(bytes), ..whole }, self.whole(Buf::Sink)], fetch::GROUPS);
        }
    }

    /// A matrix of so many rows and columns, held in these parts, times each row of `x`, into `y`. For as few positions as a pass writes all parts
    /// go in one dispatch (`products::joint`). More of them are prompt enough without, and take the parts one after another: the kernels are then
    /// the parts' and not the blocks', of which each has another list of packings, and the driver takes seconds for one that has several in it.
    fn multiply(&mut self, matrix: Slice, parts: Vec<Part>, (all, cols, end): (usize, usize, End), of: Served, x: Slice, y: Slice) {
        if parts.len() > 1 && of.count <= SHORT {
            assert_eq!(end, End::Plain, "a matrix in several packings has no activation behind it");
            let shape = products::joint_shape(of.count);
            let groups = products::joint_groups(&parts, of.count, shape);
            return self.run(Use::Joint { parts, rows: all, cols, shape }, of, [matrix, x, y], groups);
        }
        for (i, &Part { weights, rows, at, first }) in parts.iter().enumerate() {
            let bytes = parts.get(i + 1).map_or(matrix.bytes, |next| next.at as u64) - at as u64;
            let shape = self.sizes.shapes.of(weights, rows, cols, of.count);
            self.run(Use::Product { weights, rows, cols, end, shape, first, all }, of, [Slice { buf: matrix.buf, at: at as u64, bytes }, x, y], products::groups(rows, of.count, shape));
        }
    }

    /// The rows of `from`, of so many words each, kept for a check; of the model's own blocks alone.
    fn keep(&mut self, from: Buf, words: usize, what: ledger::Kept) {
        if self.sizes.record && self.block < self.shape.blocks.len() {
            let from = row(from, words, self.all());
            self.steps.push(Step::Copy { from, to: Slice { bytes: from.bytes, ..ledger::kept(self.shape, self.sizes, what) } });
        }
    }
}

/// The served rows of a buffer that has a row of so many words for each position of the run, or of the turn.
fn row(buf: Buf, words: usize, of: Served) -> Slice {
    let (bytes, first) = (4 * words as u64, if buf.of_the_run() { of.first } else { of.within });
    Slice { buf, at: first as u64 * bytes, bytes: of.count as u64 * bytes }
}

/// The same of a buffer that has rows for one round, one chunk or one batch of logits: they begin at its first.
fn fresh(buf: Buf, words: usize, of: Served) -> Slice {
    row(buf, words, Served { within: 0, ..of })
}

/// The parts of a buffer that a plan has written so far, in order and apart from each other.
#[derive(Default)]
struct Written(Vec<(u64, u64)>);

impl Written {
    fn add(&mut self, from: u64, to: u64) {
        self.0.push((from, to));
        self.0.sort_unstable();
        let mut whole: Vec<(u64, u64)> = vec![];
        for &(from, to) in &self.0 {
            match whole.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => whole.push((from, to)),
            }
        }
        self.0 = whole;
    }

    fn covers(&self, from: u64, to: u64) -> bool {
        self.0.iter().any(|&(a, b)| a <= from && to <= b)
    }
}

/// Whether the plan can run: every slice inside its buffer (`bytes_of`) and aligned; a buffer for each of a kernel's
/// bindings; no buffer bound twice in a step that writes it, whatever the slices (a card's driver layer counts uses by
/// buffer); nothing read of a run's rows that this plan has not written; every stage from the first on signalled, then waited for, one
/// at a time and in order, and between the two nothing, kernel or copy, that writes `Buf::HostIn` or `Buf::Back` or reads `Buf::Back`,
/// which are then the CPU's; groups within Vulkan's limit. Of a stage of a long run: helpings and what is free of them in between,
/// places in their order, and neither writes what the other reads or writes, so that any order of the two gives the same numbers.
pub fn check(plan: &Plan, kernels: &Kernels, bytes_of: &dyn Fn(Buf) -> u64) -> Result<(), String> {
    let mut written: HashMap<Buf, Written> = HashMap::new();
    let (mut signalled, mut stages) = (None, plan.stages().start as u8);
    // Of a stage of a long run: whether the steps are free of its helpings, its helpings so far, and what they write of `Outs`.
    let (mut side, mut helps, mut outs) = (None, 0u8, vec![]);
    let apart = |free: bool, reads: &[&Slice], writes: &[&Slice]| -> Result<(), String> {
        use Buf::*;
        let theirs = |b: Buf| matches!(b, Hidden | Outs | Lists | Scratch | Experts(_));
        match free {
            true if reads.iter().chain(writes).any(|s| theirs(s.buf)) || writes.iter().any(|s| matches!(s.buf, Z | Picked | HostIn)) => Err("a step free of the helpings touches what is theirs".into()),
            false if reads.iter().any(|s| s.buf != Z && s.buf != Hidden && !matches!(s.buf, Lists | Scratch | Experts(_))) || writes.iter().any(|s| s.buf != Hidden && s.buf != Outs) => Err("a helping touches what is not its own".into()),
            _ => Ok(()),
        }
    };
    let inside = |s: &Slice| -> Result<(), String> {
        if s.at % ALIGN != 0 || s.bytes == 0 || s.at + s.bytes > bytes_of(s.buf) {
            return Err(format!("bytes {} to {} of {:?}, which has {}", s.at, s.at + s.bytes, s.buf, bytes_of(s.buf)));
        }
        Ok(())
    };
    let known = |written: &HashMap<Buf, Written>, s: &Slice| -> Result<(), String> {
        if s.buf.holds() == Holds::FromThisRun && !written.get(&s.buf).is_some_and(|w| w.covers(s.at, s.at + s.bytes)) {
            return Err(format!("reads bytes {} to {} of {:?}, not all written by this plan", s.at, s.at + s.bytes, s.buf));
        }
        Ok(())
    };
    let free = |signalled: Option<u8>, s: &Slice| match (signalled, s.buf) {
        (Some(_), Buf::HostIn) => Err("writes HostIn while the CPU reads it".to_string()),
        (Some(_), Buf::Back) => Err("writes Back while the CPU writes it".to_string()),
        _ => Ok(()),
    };
    for (i, step) in plan.steps.iter().enumerate() {
        let mut one = || -> Result<(), String> {
            match step {
                Step::Run { kernel, bind, groups, .. } => {
                    let k = kernels.list.get(*kernel).ok_or("no such kernel")?;
                    let failed = |e: String| format!("{}: {e}", k.name);
                    if bind.len() != k.access.len() {
                        return Err(failed(format!("{} buffers for {} bindings", bind.len(), k.access.len())));
                    }
                    if groups.iter().any(|g| !(1..=65_535).contains(g)) {
                        return Err(failed(format!("{groups:?} workgroups")));
                    }
                    if bind[0].buf != Buf::Pos || bind[0].bytes != 16 || bind[0].at % UNIFORM != 0 || bind[0].at / UNIFORM >= plan.uniforms.len() as u64 {
                        return Err(failed(format!("binding 0 is {:?}", bind[0])));
                    }
                    for (at, (s, access)) in bind.iter().zip(&k.access).enumerate().skip(1) {
                        inside(s).map_err(failed)?;
                        if *access == Access::Read {
                            known(&written, s).map_err(failed)?;
                        }
                        let twice = bind.iter().zip(&k.access).enumerate().any(|(b, (other, a))| b != at && other.buf == s.buf && *a == Access::Write);
                        if twice {
                            return Err(failed(format!("{:?} is bound twice, once to be written", s.buf)));
                        }
                    }
                    if let Some(side) = side {
                        let of = |write: bool| bind[1..].iter().zip(&k.access[1..]).filter(|(_, a)| (**a == Access::Write) == write).map(|(s, _)| s).collect::<Vec<_>>();
                        apart(side, &of(false), &of(true)).map_err(failed)?;
                        outs.extend(of(true).into_iter().filter(|s| !side && s.buf == Buf::Outs));
                    }
                    for (s, _) in bind.iter().zip(&k.access).filter(|(_, a)| **a == Access::Write) {
                        free(signalled, s).map_err(failed)?;
                        written.entry(s.buf).or_default().add(s.at, s.at + s.bytes);
                    }
                }
                Step::Copy { from, to } => {
                    inside(from)?;
                    inside(to)?;
                    free(signalled, to)?;
                    known(&written, from)?;
                    if let Some(side) = side {
                        apart(side, &[from], &[to])?;
                    }
                    if from.bytes != to.bytes || from.buf == to.buf {
                        return Err(format!("a copy from {from:?} to {to:?}"));
                    }
                    written.entry(to.buf).or_default().add(to.at, to.at + to.bytes);
                }
                Step::Signal(s) => {
                    if signalled.is_some() || *s != stages || !written.contains_key(&Buf::HostIn) {
                        return Err(format!("stage {s} is signalled out of its turn"));
                    }
                    signalled = Some(*s);
                    written.remove(&Buf::Back); // the CPU writes it from here on, whatever still reads it
                }
                Step::Wait(s) => {
                    if signalled.take() != Some(*s) || side.is_some() {
                        return Err(format!("stage {s} is waited for and was not signalled"));
                    }
                    stages += 1;
                    written.remove(&Buf::HostIn); // the next stage's rows are the next `pick`'s
                    written.entry(Buf::Back).or_default().add(0, bytes_of(Buf::Back));
                }
                Step::Given => {}
                Step::Free(s) | Step::Help(s, _) if signalled != Some(*s) || side.is_none() && !matches!(plan.steps[i - 1], Step::Signal(_)) => {
                    return Err(format!("{step:?} that does not follow its stage's signal"));
                }
                Step::Free(_) | Step::Help(..) => {
                    if side.is_none() {
                        written.remove(&Buf::Outs); // the helpings write all of the stage's
                    }
                    side = Some(matches!(step, Step::Free(_)));
                    if let Step::Help(_, place) = step {
                        if *place != helps {
                            return Err(format!("{step:?} behind {helps} others"));
                        }
                        helps += 1;
                        written.remove(&Buf::Hidden); // each has its own hidden values
                    }
                }
                Step::Helped(s) => {
                    if signalled.take() != Some(*s) || helps as usize != 2 * PLACES {
                        return Err(format!("stage {s} is helped by {helps} places, or was not signalled"));
                    }
                    (side, helps) = (None, 0);
                    stages += 1;
                    written.remove(&Buf::HostIn);
                    outs.drain(..).for_each(|s: &Slice| written.entry(Buf::Outs).or_default().add(s.at, s.at + s.bytes));
                }
            }
            Ok(())
        };
        one().map_err(|e| format!("step {i}: {e}"))?;
    }
    match signalled {
        Some(s) => Err(format!("stage {s} is signalled and never waited for")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn toy(access: Vec<Access>) -> Kernel {
        Kernel { name: format!("{access:?}"), text: String::new(), constants: vec![], access, twin: Arc::new(|_, _| ()) }
    }

    fn slice(buf: Buf, at: u64, bytes: u64) -> Slice {
        Slice { buf, at, bytes }
    }

    /// What `check` says of these steps, on buffers of 1,024 bytes.
    fn said(kernels: &Kernels, steps: Vec<Step>) -> Result<(), String> {
        let plan = Plan { run: Run { pos: 0, count: 1, copy: 0, logits: Rows::None }, uniforms: vec![Pos::default()], steps };
        check(&plan, kernels, &|_| 1024)
    }

    #[test]
    fn a_plan_that_can_run_and_those_that_cannot() {
        let mut kernels = Kernels::default();
        let copies = kernels.add(toy(vec![Access::Uniform, Access::Read, Access::Write]));
        assert_eq!(kernels.add(toy(vec![Access::Uniform, Access::Read, Access::Write])), copies, "one of a name");
        let run = |from: Slice, to: Slice| Step::Run { kernel: copies, bind: vec![slice(Buf::Pos, 0, 16), from, to], groups: [1, 1, 1], block: 0 };
        let start = || run(slice(Buf::Embed, 0, 512), slice(Buf::X, 0, 512));
        assert_eq!(said(&kernels, vec![start(), run(slice(Buf::X, 256, 256), slice(Buf::U, 0, 256))]), Ok(()));
        let says = |steps: Vec<Step>, words: &str| {
            let e = said(&kernels, steps).unwrap_err();
            assert!(e.contains(words), "{e}");
        };
        says(vec![start(), run(slice(Buf::X, 256, 512), slice(Buf::U, 0, 256))], "not all written");
        says(vec![start(), run(slice(Buf::X, 0, 256), slice(Buf::X, 256, 256))], "bound twice");
        says(vec![run(slice(Buf::State(1), 0, 256), slice(Buf::State(1), 512, 256))], "bound twice");
        says(vec![run(slice(Buf::Embed, 768, 512), slice(Buf::X, 0, 512))], "which has 1024");
        says(vec![run(slice(Buf::Embed, 16, 512), slice(Buf::X, 0, 512))], "bytes 16");
        says(vec![Step::Signal(0)], "out of its turn");
        let pick = || run(slice(Buf::Embed, 0, 512), slice(Buf::HostIn, 0, 512));
        says(vec![pick(), Step::Signal(0)], "never waited for");
        says(vec![pick(), Step::Signal(0), Step::Wait(0), Step::Signal(1)], "out of its turn");
        let sum = || run(slice(Buf::Back, 0, 1024), slice(Buf::Sum, 0, 64));
        let two = vec![pick(), Step::Signal(0), Step::Wait(0), sum(), pick(), Step::Signal(1), Step::Wait(1)];
        assert_eq!(said(&kernels, two), Ok(()));
        // What the CPU's part reads and writes is its own between the signal and the wait.
        says(vec![pick(), Step::Signal(0), Step::Wait(0), pick(), Step::Signal(1), sum(), Step::Wait(1)], "Back, not all written");
        says(vec![pick(), Step::Signal(0), pick(), Step::Wait(0)], "while the CPU reads it");
        let copy = |to: Buf| Step::Copy { from: slice(Buf::Embed, 0, 512), to: slice(to, 0, 512) };
        says(vec![pick(), Step::Signal(0), copy(Buf::HostIn), Step::Wait(0)], "HostIn while the CPU reads it");
        says(vec![pick(), Step::Signal(0), run(slice(Buf::Embed, 0, 512), slice(Buf::Back, 0, 512)), Step::Wait(0)], "Back while the CPU writes it");
        says(vec![pick(), Step::Signal(0), copy(Buf::Back), Step::Wait(0)], "Back while the CPU writes it");
    }

    /// Between a long run's signal and its last helping the two sides keep apart.
    #[test]
    fn helpings_and_what_is_free_of_them() {
        let mut kernels = Kernels::default();
        let one = kernels.add(toy(vec![Access::Uniform, Access::Read, Access::Write]));
        let run = |from: Buf, to: Buf| Step::Run { kernel: one, bind: vec![slice(Buf::Pos, 0, 16), slice(from, 0, 512), slice(to, 0, 512)], groups: [1, 1, 1], block: 0 };
        let stage = |free: Step, help: Step, places: u8| {
            let mut steps = vec![run(Buf::Embed, Buf::X), run(Buf::Embed, Buf::Z), run(Buf::Embed, Buf::HostIn), Step::Signal(0), Step::Free(0), free];
            steps.extend((0..places).flat_map(|p| [Step::Help(0, p), run(Buf::Lists, Buf::Hidden), help.clone()]));
            steps.extend([Step::Helped(0), run(Buf::Outs, Buf::Sum)]);
            said(&kernels, steps)
        };
        let (mixer, down) = (|| run(Buf::X, Buf::U), || run(Buf::Hidden, Buf::Outs));
        assert_eq!(stage(mixer(), down(), 16), Ok(()));
        for (free, help, places, words) in [
            (mixer(), down(), 15, "helped by 15 places"),
            (run(Buf::X, Buf::Outs), down(), 16, "touches what is theirs"),
            (run(Buf::X, Buf::Z), down(), 16, "touches what is theirs"),
            (run(Buf::Scratch, Buf::U), down(), 16, "touches what is theirs"),
            (mixer(), run(Buf::Hidden, Buf::U), 16, "not its own"),
            (mixer(), run(Buf::X, Buf::Outs), 16, "not its own"),
            (mixer(), run(Buf::Z, Buf::Hidden), 16, "reads bytes 0 to 512 of Outs, not all written"),
        ] {
            let e = stage(free, help, places).unwrap_err();
            assert!(e.contains(words), "{e}, not {words}");
        }
        let start = || vec![run(Buf::Embed, Buf::HostIn), Step::Signal(0)];
        for (more, words) in [(vec![run(Buf::Embed, Buf::X), Step::Free(0)], "does not follow"), (vec![Step::Free(0), Step::Wait(0)], "waited for"), (vec![Step::Help(0, 1)], "behind 0 others"), (vec![Step::Free(0)], "never waited for")] {
            let e = said(&kernels, start().into_iter().chain(more).collect()).unwrap_err();
            assert!(e.contains(words), "{e}, not {words}");
        }
    }

    /// The sizes of a load: the real ones, or pieces so small that a run of a few positions has several.
    pub(super) fn sizes(shape: &Shape, round: usize, chunk: usize, record: bool) -> Sizes {
        let floats = if shape.width == 256 { Weights::F32 } else { Weights::Bf16 };
        // Long runs from 128 positions on as a load has them, or from two on.
        let (long, long_from) = (if record { 1024 } else { 4096 }, if round == 64 { 128 } else { 2 });
        Sizes { ctx: 32_768, rows: 1024, long, long_from, scratch: 48, direct: true, round, chunk, logits: 16, experts: ledger::apart(shape, shape.moe.used), floats, shapes: Default::default(), list: shape.vocab / 4, seen: if shape.head { 8 } else { 0 }, record }
    }

    /// Runs of every kind: one position, a few, across a round's and a chunk's edge, across the edge where the attention
    /// begins to choose, a whole turn; and long ones of several turns.
    pub(super) fn runs(sizes: &Sizes) -> Vec<Run> {
        let mut all = vec![];
        for (i, pos) in [0, 2040, 2047, 2048, 30_000].into_iter().enumerate() {
            for (j, count) in [1, 2, 16, 17, 64, 65, 175, 176, 1024, 1025, 2500, 4096].into_iter().enumerate() {
                if pos + count > sizes.ctx || count > if goes_long(sizes, count) { sizes.long } else { sizes.rows } {
                    continue;
                }
                let logits = match (i + j) % 3 {
                    0 if count <= ledger::logit_rows(sizes) => Rows::All,
                    1 => Rows::None,
                    _ => Rows::Last,
                };
                all.push(Run { pos, count, copy: (i + j) % delta::COPIES, logits });
            }
        }
        all
    }

    /// Every plan can run, holds in each buffer what each kernel reads (`walk`), and is the same when made again.
    #[test]
    fn every_run_of_every_shape_has_a_sound_plan() {
        let with_a_head = |shape: Shape| Shape { head: true, ..shape };
        use crate::nemo::tiny::mixed;
        for shape in [Shape::nano(), Shape::small(6), Shape::small(100), with_a_head(Shape::nano()), with_a_head(Shape::small(6)), mixed(with_a_head(Shape::nano())), mixed(Shape::small(6))] {
            for (round, chunk, record, rows) in [(64, 128, false, 1024), (4, 4, true, 1024), (4, 4, false, 1024), (4, 4, false, 8)] {
                if shape.width == 3072 && shape.packings != Default::default() && round == 4 {
                    continue; // the same matrices in smaller rounds, as the small model has them
                }
                let sizes = Sizes { rows, ..sizes(&shape, round, chunk, record) };
                let kernels = Kernels::of(&shape, &sizes);
                let mut before: Vec<Plan> = vec![];
                // And the longest short run and the shortest long one.
                let edge = [sizes.long_from - 1, sizes.long_from].map(|count| Run { pos: 2040, count, copy: 1, logits: Rows::Last });
                for run in runs(&sizes).into_iter().chain(edge).filter(|run| run.count <= 128 * rows) {
                    let plan = plan(&shape, &sizes, &kernels, run);
                    // One of an earlier run with the same steps, brought to this one.
                    match before.iter_mut().find(|p| p.has_steps_of(&shape, &sizes, run)) {
                        Some(p) => {
                            p.goes_to(run);
                            assert_eq!(*p, plan);
                        }
                        None => before.push(plan.clone()),
                    }
                    let of = |e: String| format!("width {}, top {}, rounds of {round}, turns of {rows}, {run:?}: {e}", shape.width, shape.attention.top);
                    check(&plan, &kernels, &|buf| ledger::bytes(&shape, &sizes, buf)).map_err(of).unwrap();
                    walk::walk(&shape, &sizes, &kernels, &plan).map_err(of).unwrap();
                    assert_eq!(plan, super::plan(&shape, &sizes, &kernels, run));
                    assert!(plan.uniforms.len() as u64 * UNIFORM <= ledger::bytes(&shape, &sizes, Buf::Pos));
                    if shape.width == 3072 && round == 64 {
                        for step in &plan.steps {
                            let slices = match step {
                                Step::Run { bind, .. } => bind.clone(),
                                Step::Copy { from, to } => vec![*from, *to],
                                _ => vec![],
                            };
                            assert!(slices.iter().all(|s| s.at % 256 == 0), "{step:?}");
                        }
                    }
                }
                // The head's own steps: the same list whichever row they begin from, and one more where the attention chooses.
                if shape.head {
                    let drafts = [(0, 0), (9, carry::OWN[1]), (30_000, 2), (30_000, carry::OWN[1]), (30_000, carry::OWN[0])].map(|(pos, copy)| draft(&shape, &sizes, &kernels, pos, copy));
                    for plan in &drafts {
                        check(plan, &kernels, &|buf| ledger::bytes(&shape, &sizes, buf)).unwrap();
                        assert_eq!(plan.stages(), shape.stages.len()..shape.stages.len() + 1);
                    }
                    assert_eq!(drafts[2].steps, drafts[3].steps);
                    assert!(drafts[2].steps != drafts[4].steps && !drafts[2].has_steps_of(&shape, &sizes, drafts[4].run) && drafts[2].has_steps_of(&shape, &sizes, drafts[3].run));
                    let mut moved = drafts[0].clone();
                    moved.goes_to(drafts[1].run);
                    assert_eq!(moved == drafts[1], shape.attention.top >= 10);
                }
            }
        }
    }

    /// A run's last turn may have any length: every kernel it takes is there, and it does what a turn of that length has to.
    #[test]
    fn a_last_turn_of_every_length() {
        let shape = Shape::nano();
        let sizes = sizes(&shape, 64, 128, false);
        let kernels = Kernels::of(&shape, &sizes);
        for (i, last) in (1..=200).chain([255, 256, 257, 511, 513, 1023, 1024]).enumerate() {
            let run = Run { pos: [0, 1023, 5000][i % 3], count: 1024 * (1 + i % 3) + last, copy: i % delta::COPIES, logits: [Rows::Last, Rows::None][i / 3 % 2] };
            let plan = plan(&shape, &sizes, &kernels, run);
            check(&plan, &kernels, &|buf| ledger::bytes(&shape, &sizes, buf)).and_then(|()| walk::walk(&shape, &sizes, &kernels, &plan)).unwrap_or_else(|e| panic!("{run:?}: {e}"));
        }
    }

    /// The plans of short runs are those that the hashes of the picks and logits were made with: every step, slice and dispatch. (These
    /// numbers were made anew when a run of more than `SHORT` positions got its DeltaProduct in two kernels, a round of `attention::MANY` rows
    /// its attention in others, and runs went long from 128 positions on: with each put back alone, every plan had the hashes from before.)
    #[test]
    fn short_runs_have_the_plans_they_had() {
        let hash = |shape: Shape, round: usize, chunk: usize, record: bool, scratch: usize| {
            let sizes = Sizes { scratch, ..sizes(&shape, round, chunk, record) };
            let kernels = Kernels::of(&shape, &sizes);
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for run in runs(&sizes).into_iter().filter(|run| !goes_long(&sizes, run.count)) {
                let plan = plan(&shape, &sizes, &kernels, run);
                let uniforms: Vec<[u32; 3]> = plan.uniforms.iter().map(|of| [of.pos, of.count, of.copy]).collect();
                format!("{:?} {uniforms:?}", plan.steps).bytes().for_each(|b| hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3));
            }
            hash
        };
        let all = [hash(Shape::nano(), 64, 128, false, 48), hash(Shape::nano(), 64, 128, false, 0), hash(Shape::small(6), 4, 4, true, 0), hash(Shape::small(6), 4, 8, false, 0), hash(Shape::small(100), 4, 4, false, 0)];
        assert_eq!(all, [0x9ce08f1198bebdb0, 0x4722433f3cebeabc, 0xa3b8513ec978f4e2, 0xa0595e2453cb80a6, 0xa53b0b54b4a7312f], "{all:x?}");
    }

    /// The kernels a written token takes, and what the list of steps depends on: the run's length, whether its last position
    /// sees more than the attention reads, and the logits asked for.
    #[test]
    fn the_steps_of_a_run() {
        let shape = Shape::nano();
        let sizes = sizes(&shape, 64, 128, false);
        let kernels = Kernels::of(&shape, &sizes);
        let at = |pos: usize, count: usize, copy: usize| plan(&shape, &sizes, &kernels, Run { pos, count, copy, logits: Rows::Last });
        let dispatches = |plan: &Plan| plan.steps.iter().filter(|s| matches!(s, Step::Run { .. })).count();
        let named = |plan: &Plan, name: &str| plan.steps.iter().filter(|s| matches!(s, Step::Run { kernel, .. } if kernels.list[*kernel].name.starts_with(name))).count();
        let (early, late) = (at(0, 1, 0), at(2048, 1, 0));
        assert_eq!((dispatches(&early), dispatches(&late), named(&early, "streams")), (587, 627, 73));
        // Behind every joint and every stage's picks a matrix is read ahead, by a run of one position alone.
        assert_eq!((named(&early, "fetch"), named(&at(0, 2, 0), "fetch")), (73 + 28, 0));
        assert_eq!(early.steps.iter().filter(|s| matches!(s, Step::Signal(_))).count(), 28);
        for count in [1, 16, 65] {
            let edge = 2048 - count;
            assert_eq!(at(0, count, 0).steps, at(edge, count, 1).steps);
            assert_eq!(at(edge + 1, count, 0).steps, at(30_000, count, 1).steps);
            assert_ne!(at(edge, count, 0).steps.len(), at(edge + 1, count, 0).steps.len());
        }
        // With the head the same steps, and its own behind them: the CPU waits for none of those.
        let short = at(0, 3, 0);
        let shape = Shape { head: true, ..Shape::nano() };
        let sizes = super::tests::sizes(&shape, 64, 128, false);
        let kernels = Kernels::of(&shape, &sizes);
        for (alone, count) in [(&early, 1), (&short, 3)] {
            let both = plan(&shape, &sizes, &kernels, Run { count, ..alone.run });
            assert_eq!(both.steps[alone.steps.len()], Step::Given);
            assert_eq!((both.uniforms, both.steps[alone.steps.len() + 1..].len()), (alone.uniforms.clone(), if count == 1 { 9 + 3 } else { 9 + 1 }));
            assert_eq!(both.steps.iter().filter(|s| matches!(s, Step::Signal(_))).count(), 28);
            // Whichever copy of the state it begins from: a list of commands is kept for all of them.
            for copy in 1..delta::COPIES {
                assert_eq!(plan(&shape, &sizes, &kernels, Run { count, copy, ..alone.run }).steps, both.steps);
            }
        }
        assert_eq!(late.uniforms[0], Pos { pos: 2048, count: 1, copy: 0, to: delta::EACH });
    }

    /// Every kernel once, by the texts of any count of positions: a plan finds each of its kernels among those made before.
    #[test]
    fn the_kernels_of_a_load() {
        for shape in [Shape::nano(), Shape::small(6)] {
            let sizes = sizes(&shape, 4, 8, false);
            let kernels = Kernels::of(&shape, &sizes);
            let names: std::collections::HashSet<&str> = kernels.list.iter().map(|k| k.name.as_str()).collect();
            assert_eq!(names.len(), kernels.list.len());
            kernels.list.iter().for_each(crate::nemo_kernels::testing::text_is_sound);
            for count in 1..=130 {
                for logits in [Rows::Last, if count <= 16 { Rows::All } else { Rows::None }] {
                    for pos in [0, 2048] {
                        plan(&shape, &sizes, &kernels, Run { pos, count, copy: 0, logits });
                    }
                }
            }
            // Where the context is no longer than what the attention reads, nothing is ever chosen.
            let short = Kernels::of(&shape, &Sizes { ctx: shape.attention.top, ..sizes.clone() });
            assert!(!short.list.iter().any(|k| k.name.starts_with("choose") || k.name.starts_with("scores")));
        }
    }

    /// The greatest numbers that `Shape::of` lets a file have: every kernel can be made for them and every dispatch is within
    /// the limit of groups.
    #[test]
    fn the_greatest_sizes_of_a_file_have_kernels() {
        let mut shape = Shape::small(65_535);
        (shape.delta.heads, shape.attention.head, shape.attention.idx_key) = (256, 256, 256);
        (shape.moe.experts, shape.moe.used, shape.moe.latent, shape.moe.ff, shape.dense) = (1024, 1024, 65_504, 65_504, 65_504);
        for queries in [1, 2, 3, 4, 65_532] {
            shape.attention.queries = queries;
            let sizes = Sizes { ctx: 1 << 20, rows: 2, long: 2, ..sizes(&shape, 64, 128, false) };
            let kernels = Kernels::of(&shape, &sizes);
            for (pos, count) in [(0, 1), (0, 2), ((1 << 20) - 1, 1), ((1 << 20) - 2, 2)] {
                let plan = plan(&shape, &sizes, &kernels, Run { pos, count, copy: 0, logits: Rows::Last });
                check(&plan, &kernels, &|buf| ledger::bytes(&shape, &sizes, buf)).map_err(|e| format!("{queries} queries: {e}")).unwrap();
            }
        }
    }

    #[test]
    fn what_is_written_in_pieces_is_whole() {
        let mut w = Written::default();
        w.add(64, 128);
        w.add(0, 32);
        assert!(!w.covers(0, 128));
        w.add(32, 64);
        assert!(w.covers(0, 128) && !w.covers(0, 129));
    }
}
