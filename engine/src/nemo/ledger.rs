//! Every buffer's bytes, what they come to in VRAM, and how many experts there is room for beside them.

use super::plan::{Buf, Slice, goes_long, Sizes, Tensor, JOINT_BYTES, MOVING, PLACES, UNIFORM};
use super::shape::{Ffn, Mixer, Shape};
use crate::nemo_kernels::carry::BEFORE;
use crate::nemo_kernels::delta::COPIES;
use crate::nemo_kernels::products::{self, Part, Weights};
use crate::nemo_kernels::{attention, by_expert, experts, host_words, picked_words};

/// VRAM beside the buffers: tables, command memory, what the driver keeps of its own. Not measured.
pub const COMMANDS: u64 = 150_000_000;

/// What `Buf::Record` keeps of a run: three areas one behind another, each a stretch for each block or stage in order, each
/// stretch room for `Sizes::rows` rows and rounded up to 256 bytes. A run of n positions leaves its n rows at a stretch's
/// beginning; what is behind them is an earlier run's.
///
/// | stretch | a row |
/// |---|---|
/// | X, by block: what its mixer read | [width] f32 |
/// | R, by stage: what its router and latent read | [width] f32 |
/// | Picks, by stage: `Buf::Picked` | [`picked_words`] u32: the experts, their weights' bits, their slots |
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kept {
    X(usize),
    R(usize),
    Picks(usize),
}

/// A stretch of `Buf::Record`, whole.
pub fn kept(shape: &Shape, sizes: &Sizes, what: Kept) -> Slice {
    let stretch = |words: usize| (4 * words * sizes.rows).next_multiple_of(256) as u64;
    let (x, picks) = (stretch(shape.width), stretch(picked_words(shape.moe.used)));
    let (blocks, stages) = (shape.blocks.len() as u64, shape.stages.len() as u64);
    let (at, bytes) = match what {
        Kept::X(b) => (b as u64 * x, x),
        Kept::R(s) => ((blocks + s as u64) * x, x),
        Kept::Picks(s) => ((blocks + stages) * x + s as u64 * picks, picks),
    };
    Slice { buf: Buf::Record, at, bytes }
}

/// A stage's words of `Buf::Slots`; the next stage's begin at the next multiple of 256 bytes.
pub fn slots_of(shape: &Shape, stage: usize) -> Slice {
    let bytes = 4 * shape.moe.experts as u64;
    Slice { buf: Buf::Slots, at: stage as u64 * bytes.next_multiple_of(256), bytes }
}

/// Pairs of a helping of a long run at most: as many as `Buf::Hidden` has rows for.
pub fn pairs(shape: &Shape, sizes: &Sizes) -> usize {
    sizes.chunk * shape.moe.used
}

/// A place of `Buf::Lists`, one behind another.
pub fn helping(shape: &Shape, sizes: &Sizes, place: usize) -> Slice {
    let bytes = (4 * by_expert::words(pairs(shape, sizes)) as u64).next_multiple_of(256);
    Slice { buf: Buf::Lists, at: place as u64 * bytes, bytes }
}

/// Rows of `Buf::Back` at least, for the outputs that the CPU computes in a long run: the short runs of a small model may have one alone.
const OWN: usize = 16;

/// The most positions of a run whose experts that VRAM lacks the CPU all computes.
fn short_rows(sizes: &Sizes) -> usize {
    if goes_long(sizes, sizes.rows) { sizes.long_from.saturating_sub(1).max(1) } else { sizes.rows }
}

/// Rows of `Buf::HostLogits`: the most positions whose logits a run may be asked for.
pub fn logit_rows(sizes: &Sizes) -> usize {
    if sizes.record { sizes.rows } else { sizes.logits }
}

/// How a weight of a block is held in VRAM: the rows of its tensors in the order of `Shape::stored`, those that lie side by side in one
/// packing as one matrix. The parts begin at multiples of 256 bytes.
pub fn parts(shape: &Shape, sizes: &Sizes, block: usize, t: Tensor) -> Vec<Part> {
    let (cols, mut first, mut at) = (shape.size(block, t).1, 0, 0);
    let place = |(weights, rows)| {
        let part = Part { weights, rows, at, first };
        (first, at) = (first + rows, at + products::bytes(weights, rows, cols).next_multiple_of(256));
        part
    };
    packed_rows(shape, sizes.floats, block, t).into_iter().map(place).collect()
}

/// The packings of a weight's rows, each with how many are in it, one behind another; `floats` as in `Sizes`.
pub fn packed_rows(shape: &Shape, floats: Weights, block: usize, t: Tensor) -> Vec<(Weights, usize)> {
    use Tensor::*;
    let whole = |weights: Weights| vec![(weights, shape.size(block, t).0)];
    match t {
        Conv | Heads | KeyNorm | QueryNorm | MixerNorm | MoeNorm | FfnNorm | Bias | RoutedNorm | EmbedNorm | StateNorm | HeadNorm => whole(Weights::F32),
        Router | IdxWeight => whole(floats),
        Input | Out | IdxQuery | LatentDown | LatentUp | SharedUp | SharedDown | DenseUp | DenseDown | EmbedIn | StateIn => shape.rows_in(block, t),
    }
}

/// Bytes of an expert of a stage in VRAM.
pub fn expert_bytes(shape: &Shape, stage: usize) -> u64 {
    experts::bytes(shape.moe, shape.two(stage)) as u64
}

/// Those of the largest there is: a place in `Buf::Leaving`, `Coming`, `Passing` and `Scratch`.
pub fn largest_expert(shape: &Shape) -> u64 {
    shape.all_stages().map(|s| expert_bytes(shape, s)).max().expect("a stage")
}

/// Those of one expert of each stage together.
pub fn expert_of_each(shape: &Shape) -> u64 {
    shape.all_stages().map(|s| expert_bytes(shape, s)).sum()
}

/// `Sizes::experts` where each stage has `n` experts in a buffer of its own. A stage that has none keeps the room of one: a kernel cannot
/// bind nothing.
pub fn apart(shape: &Shape, n: usize) -> Vec<u64> {
    shape.all_stages().map(|s| n.max(1) as u64 * expert_bytes(shape, s)).collect()
}

/// A buffer's bytes; 0 for one that this shape does not have.
pub fn bytes(shape: &Shape, sizes: &Sizes, buf: Buf) -> u64 {
    use Buf::*;
    let (d, a, m, width) = (&shape.delta, &shape.attention, &shape.moe, shape.width);
    let mixer = |b: u8, of: Mixer| (shape.all_blocks().contains(&(b as usize)) && shape.block(b as usize).mixer == of) as usize;
    let rows = if buf.of_the_run() { sizes.long } else { sizes.rows };
    let words = match buf {
        // The run's uniform, one a turn, one a round, one a chunk, one for each batch of logits.
        Sink => return 256,
        Pos => return UNIFORM * (1 + sizes.long.div_ceil(sizes.rows) * (1 + sizes.rows.div_ceil(sizes.round)) + sizes.rows.div_ceil(sizes.chunk) + logit_rows(sizes).div_ceil(sizes.logits.min(sizes.rows))) as u64,
        Embed | X | R | Y | U | V => rows * width,
        Streams => rows * 3 * width,
        Wide => rows * d.rows().max(a.rows()).max(shape.dense),
        Mid => rows * d.inner().max(a.inner()).max(m.ff),
        IdxQuery => rows * a.idx_heads * a.idx_key,
        IdxWeight => rows * a.idx_heads,
        Chosen => rows * a.top,
        Logit => rows * m.experts,
        Z | Sum => rows * m.latent,
        Picked => rows * picked_words(m.used),
        Outs => rows * m.used * m.latent,
        Back => short_rows(sizes).max(OWN) * m.used * m.latent,
        Keys => sizes.round * sizes.ctx,
        Soft => sizes.round * attention::Way::Many.words(*a),
        Total => sizes.round * a.queries,
        Classes => sizes.round * a.queries * attention::CLASSES * a.head,
        Hidden => sizes.chunk * m.used * m.ff,
        HostIn => rows * host_words(m.latent, m.used),
        HostLogits => logit_rows(sizes) * shape.vocab,
        Record if !sizes.record => 0,
        Record => {
            let last = kept(shape, sizes, Kept::Picks(shape.stages.len() - 1));
            return last.at + last.bytes;
        }
        Leaving | Coming => return MOVING as u64 * largest_expert(shape),
        Passing if sizes.direct => 0,
        // An expert sent keeps its slot of the scratch longer than its place here.
        Passing | Scratch => return sizes.scratch as u64 * largest_expert(shape),
        Lists if sizes.scratch == 0 => 0,
        Lists => {
            let last = helping(shape, sizes, 2 * PLACES - 1);
            return last.at + last.bytes;
        }
        State(b) => mixer(b, Mixer::Delta) * COPIES * d.state(),
        Window(b) => mixer(b, Mixer::Delta) * COPIES * d.window(),
        Before => shape.head as usize * BEFORE * width,
        K(b) | Values(b) => mixer(b, Mixer::Attention) * sizes.ctx * a.head,
        I(b) => mixer(b, Mixer::Attention) * sizes.ctx * a.idx_key,
        Weight(b, t) => {
            if !shape.all_blocks().contains(&(b as usize)) || !shape.weights(b as usize).contains(&t) {
                return 0;
            }
            let (cols, last) = (shape.size(b as usize, t).1, *parts(shape, sizes, b as usize, t).last().expect("a part"));
            return (last.at + if last.weights == Weights::F32 { 4 * last.rows * cols } else { products::bytes(last.weights, last.rows, cols) }) as u64;
        }
        Joints => return (shape.joints().len() + if shape.head { shape.head_joints().len() } else { 0 }) as u64 * JOINT_BYTES,
        EndNorm => width,
        Output => return products::bytes(shape.output(), shape.vocab, width) as u64,
        Seen => return if shape.head { products::bytes(shape.output(), sizes.seen, width) as u64 } else { 0 },
        Experts(s) => return sizes.experts.get(s as usize).copied().unwrap_or(0),
        Slots => {
            let last = slots_of(shape, shape.all_stages().end - 1);
            return last.at + last.bytes;
        }
    };
    4 * words as u64
}

/// Every buffer that a load makes.
pub fn buffers(shape: &Shape, sizes: &Sizes) -> Vec<Buf> {
    use Buf::*;
    let mut all = vec![Pos, Embed, Streams, X, R, Y, Wide, Mid, U, V, IdxQuery, IdxWeight, Chosen, Logit, Z, Picked, Outs, Sum];
    all.extend([Keys, Soft, Total, Classes, Hidden, HostIn, Back, HostLogits, Record, Leaving, Coming, Passing, Lists, Scratch, Joints, EndNorm, Output, Seen, Slots, Sink]);
    for b in shape.all_blocks() {
        let n = b as u8;
        all.extend([State(n), Window(n), K(n), Values(n), I(n)]);
        all.extend(shape.weights(b).into_iter().map(|t| Weight(n, t)));
        if let Ffn::Experts(s) = shape.block(b).ffn {
            all.push(Experts(s));
        }
    }
    all.push(Before);
    all.retain(|&buf| bytes(shape, sizes, buf) > 0);
    all
}

/// Whether a buffer lies in VRAM, which the CPU writes too where the card lets it (`Coming`); the others are RAM that both
/// processors see.
pub fn in_vram(buf: Buf) -> bool {
    !matches!(buf, Buf::Embed | Buf::HostIn | Buf::Back | Buf::HostLogits | Buf::Record | Buf::Leaving | Buf::Passing | Buf::Lists)
}

/// VRAM that everything but the experts takes.
pub fn beside(shape: &Shape, sizes: &Sizes) -> u64 {
    let fixed = buffers(shape, sizes).into_iter().filter(|buf| in_vram(*buf) && !matches!(buf, Buf::Experts(_)));
    COMMANDS + fixed.map(|buf| bytes(shape, sizes, buf)).sum::<u64>()
}

/// Experts that each stage has in VRAM where all of them may take so many bytes: the same number for every stage, whatever an expert's
/// size there, since experts trade places inside their stage only and an even dealing serves as many picks as any other.
pub fn slots(shape: &Shape, bytes: u64) -> usize {
    ((bytes / expert_of_each(shape)) as usize).min(shape.moe.experts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf;

    fn sizes(ctx: usize) -> Sizes {
        Sizes { ctx, rows: 1024, long: 4096, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: apart(&Shape::nano(), 97), floats: Weights::Bf16, shapes: Default::default(), list: 1 << 16, seen: 2048, record: false }
    }

    /// The sizes worked out apart from this file, by tensor and by row, for the real model.
    #[test]
    fn the_real_models_bytes() {
        let shape = Shape::nano();
        let s = sizes(32_768);
        let of = |buf: Buf| bytes(&shape, &s, buf);
        use Buf::*;
        // A row of a run, and one of its turn.
        assert_eq!([Streams, X, U, Z, Picked, Outs].map(of).iter().sum::<u64>(), 4096 * 95_352);
        assert_eq!([R, Y, Wide, Mid, V, IdxQuery, IdxWeight, Chosen, Logit, Sum].map(of).iter().sum::<u64>(), 1024 * (268_808 - 95_352 - 30_720));
        // The CPU's outputs have rows for the longest run whose experts it all computes.
        assert_eq!((of(HostIn), of(Back)), (4096 * 3192, 127 * 30_720));
        assert_eq!((of(Scratch), of(Lists)), (48 * 3_342_336, 16 * (128 * 16 + 1280 * 8)));
        assert_eq!((of(Coming), of(Passing), bytes(&shape, &Sizes { direct: false, ..s.clone() }, Passing)), (MOVING as u64 * 3_342_336, 0, of(Scratch)));
        assert_eq!((of(Hidden), of(Keys), of(Soft) + of(Total) + of(Classes)), (20_971_520, 8_388_608, 64 * (16 * 2048 + 16 * 4 * 256 + 16) * 4));
        assert_eq!(of(HostLogits), 16 * 1_048_576);
        // The state and the windows of the 32 DeltaProduct blocks, five copies; a checkpoint is one.
        let blocks = || 0..40u8;
        assert_eq!(blocks().map(|b| of(State(b)) + of(Window(b))).sum::<u64>(), 5 * 31_653_888);
        assert_eq!(blocks().map(|b| of(K(b)) + of(Values(b)) + of(I(b))).sum::<u64>(), 32_768 * 20_480);
        assert_eq!((of(Experts(0)), of(Slots), of(Output), of(Joints)), (97 * 3_342_336, 28 * 2048, 855_638_016, 73 * 256));
        assert_eq!((of(State(3)), of(K(4)), of(Record), of(Weight(2, Tensor::FfnNorm)), of(Experts(28))), (0, 0, 0, 0, 0));
        // The fixed weights: what the file has but for the experts, the embedding and the joints' numbers, with the routers
        // and the indexer's heads' weights in half their bytes.
        let in_file: usize = shape.tensors().iter().filter(|t| !t.name.contains("_exps.") && !t.name.contains("hc_") && t.name != "token_embd.weight").map(|t| gguf::Tensor { dims: t.dims.clone(), typ: t.typ, offset: 0, file: Default::default() }.bytes()).sum();
        let halved = 28 * 512 * 3072 * 2 + 8 * 4 * 3072 * 2;
        let weights: u64 = buffers(&shape, &s).into_iter().filter(|b| matches!(b, Weight(..) | EndNorm | Output)).map(of).sum();
        assert_eq!(weights, in_file as u64 - halved);
        assert_eq!(weights, 4_503_918_592);
    }

    /// 15.42 GB of VRAM with 0.6 GB left to other programs. What stands beside the experts was reckoned apart from this file
    /// from the same sizes, with the fixed weights as 4,504.1 MB and without the tables of a few KB.
    #[test]
    fn experts_beside_everything() {
        let shape = Shape::nano();
        for (ctx, reckoned, a_stage) in [(32_768, 5_551_472_160u64, 91), (65_536, 5_559_860_768u64, 84), (131_072, 5_576_637_984u64, 69), (262_144, 5_610_192_416u64, 40)] {
            let s = sizes(ctx);
            // Outside the tests twice as many are on their way in.
            assert_eq!(slots(&shape, 14_820_000_000 - (8 - MOVING as u64) * 3_342_336 - beside(&shape, &s)), a_stage, "{ctx}");
            let keys = ctx as u64 * 20_480 + MOVING as u64 * 3_342_336; // and the experts on their way in
            assert!((beside(&shape, &s) - keys).abs_diff(reckoned) < 200_000, "{ctx}: {}", beside(&shape, &s) - keys);
        }
        assert_eq!(slots(&shape, 1 << 20), 0);
        // Beside the drafting head: a stage more, its fixed weights, rows of `Before` and of the output matrix, and 2,560 bytes a position.
        let both = Shape { head: true, ..Shape::nano() };
        for (ctx, a_stage) in [(32_768, 86), (65_536, 78), (131_072, 62), (262_144, 31)] {
            let s = sizes(ctx);
            let weights: u64 = both.weights(40).into_iter().map(|t| bytes(&both, &s, Buf::Weight(40, t))).sum();
            assert_eq!(weights, 88_750_080 - (512 + 4) * 3072 * 2); // as the file has them, the router and the indexer's weights in half
            assert_eq!(beside(&both, &s) - beside(&shape, &s), weights + 7 * 12_288 + 5 * 256 + 2048 + 2048 * 3264 + ctx as u64 * 2560);
            let vram = 14_820_000_000 - (8 - MOVING as u64) * 3_342_336;
            assert_eq!(slots(&both, vram - beside(&both, &s)), a_stage, "{ctx}");
        }
        assert_eq!(slots(&Shape::small(6), 14_820_000_000), 12, "no more than there are");
    }

    #[test]
    fn the_records_stretches_lie_one_behind_another() {
        let s = Sizes { rows: 46, long: 46, record: true, ..sizes(4096) };
        for shape in [Shape::nano(), Shape::small(6)] {
            let whats = (0..shape.blocks.len()).map(Kept::X).chain((0..shape.stages.len()).map(Kept::R)).chain((0..shape.stages.len()).map(Kept::Picks));
            let mut end = 0;
            for what in whats {
                let at = kept(&shape, &s, what);
                assert_eq!((at.at, at.at % 256), (end, 0));
                end += at.bytes;
            }
            assert_eq!(end, bytes(&shape, &s, Buf::Record));
        }
    }
}
