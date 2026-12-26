//! What the lab's reference computed for a text (lab/nemochonk.py, lab/nemocheck.py), read from its files, and how far a run of
//! the engine lies from it: a pass with the input of every part, the picks and the likelihoods (`Check`), and the numbers
//! inside some blocks by name (`Parts`), each held against the buffer that has it after the step that makes it (`inner`).

use super::plan::{Buf, JOINT_BYTES, Plan, Slice, Step, Tensor, UNIFORM};
use super::shape::{Ffn, Mixer, Shape};
use crate::gguf::f32s;
use crate::nemo_kernels::{NONE, delta, picked_words};
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// The most that a number inside the model may lie from the reference, as the root of the mean square difference over that
/// of the numbers; the most the likelihoods may, in nats, in a text of words and in one with a picture; how many picks of a long text may
/// differ, a share of them all.
/// The reference in 32 bits lies within 1.7e-6 and 4e-12 of itself in 64, with the same picks.
pub const INSIDE: f64 = 2e-5;
pub const KL: f64 = 1e-9;
pub const KL_PICTURE: f64 = 1e-8;
pub const PICKS: (usize, usize) = (20, 114_688);

/// The bytes of a file as what it holds, one thing after another.
struct Bytes<'a> {
    path: &'a Path,
    left: &'a [u8],
}

impl<'a> Bytes<'a> {
    fn not(&self, why: String) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("{}: {why}", self.path.display()))
    }

    /// The next `sizes` multiplied, times `each` bytes.
    fn take(&mut self, sizes: &[usize], each: usize) -> io::Result<&'a [u8]> {
        let bytes = sizes.iter().try_fold(each, |n, &size| n.checked_mul(size));
        match bytes.filter(|&n| n <= self.left.len()) {
            Some(n) => {
                let (taken, left) = self.left.split_at(n);
                self.left = left;
                Ok(taken)
            }
            None => Err(self.not(format!("it ends inside its next {sizes:?} numbers"))),
        }
    }

    fn words(&mut self, sizes: &[usize]) -> io::Result<Vec<u32>> {
        Ok(self.take(sizes, 4)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn floats(&mut self, sizes: &[usize]) -> io::Result<Vec<f32>> {
        self.take(sizes, 4).map(f32s)
    }

    fn end(&self) -> io::Result<()> {
        if self.left.is_empty() { Ok(()) } else { Err(self.not(format!("{} bytes behind what it says it holds", self.left.len()))) }
    }
}

/// A prompt's file: its tokens, u32 each.
pub fn tokens(path: &Path) -> io::Result<Vec<u32>> {
    let file = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let mut b = Bytes { path, left: &file };
    if file.is_empty() || file.len() % 4 != 0 {
        return Err(b.not(format!("{} bytes are no list of tokens", file.len())));
    }
    b.words(&[file.len() / 4])
}

/// How far `got` lies from `want`: sums over as many numbers as are added.
#[derive(Clone, Copy, Default, Debug)]
pub struct Off {
    difference: f64,
    size: f64,
}

impl Off {
    pub fn add(&mut self, want: &[f32], got: &[f32]) {
        assert_eq!(want.len(), got.len());
        for (&w, &g) in want.iter().zip(got) {
            self.difference += (w as f64 - g as f64).powi(2);
            self.size += (w as f64).powi(2);
        }
    }

    /// The root of the mean square difference over that of the numbers; a number that is none is infinitely far.
    pub fn share(&self) -> f64 {
        match (self.difference / self.size).sqrt() {
            _ if self.difference == 0.0 => 0.0,
            share if share.is_nan() => f64::INFINITY,
            share => share,
        }
    }
}

/// What a run of the engine left of a whole text, for `Check::hold`.
#[derive(Default)]
pub struct Ran {
    /// [token][vocabulary]
    pub logits: Vec<f32>,
    /// What the mixers read, [token][block][width]; what router and latent read, [token][stage][width]; the experts' input,
    /// [token][stage][latent].
    pub x: Vec<f32>,
    pub r: Vec<f32>,
    pub z: Vec<f32>,
    /// [token][stage][used], the best first.
    pub picks: Vec<u32>,
}

/// A pass of the reference (lab/nemochonk.py `check` says how the file is laid out).
pub struct Check {
    pub tokens: Vec<u32>,
    pub used: usize,
    width: usize,
    latent: usize,
    vocab: usize,
    blocks: usize,
    stages: Vec<u32>,
    x: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    picks: Vec<u32>,
    /// The natural logarithm of each token's likelihood, [token][vocabulary].
    likely: Vec<f32>,
}

/// What `Check::hold` found.
#[derive(Debug)]
pub struct Verdict {
    /// The largest share of a block (or stage) over all tokens, and which.
    pub x: (f64, usize),
    pub r: (f64, usize),
    pub z: (f64, usize),
    /// The largest share of one token in one block of any of the three.
    pub one: f64,
    /// Choices whose experts are others, whatever their order, and the first: its token, its stage, the reference's experts that the
    /// run has not and the run's that the reference has not.
    pub parted: usize,
    pub first: Option<(usize, usize, Vec<u32>, Vec<u32>)>,
    /// Choices of the same experts in another order.
    pub turned: usize,
    /// Nats, on average and at most, and where; the positions whose likeliest token is the same.
    pub kl: (f64, f64),
    pub kl_at: usize,
    pub same_top: usize,
}

impl Verdict {
    /// `kl`: the most nats, KL or KL_PICTURE.
    pub fn good(&self, kl: f64) -> bool {
        self.parted == 0 && self.x.0.max(self.r.0).max(self.z.0) <= INSIDE && self.kl.1 <= kl
    }
}

impl Check {
    pub fn read(path: &Path) -> io::Result<Check> {
        let file = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut b = Bytes { path, left: &file };
        let sizes: Vec<usize> = b.words(&[8])?.into_iter().map(|w| w as usize).collect();
        let [blocks, stages, count, width, latent, vocab, used, _] = sizes[..] else { unreachable!() };
        let (stages, tokens) = (b.words(&[stages])?, b.words(&[count])?);
        let (x, r, z) = (b.floats(&[count, blocks, width])?, b.floats(&[count, stages.len(), width])?, b.floats(&[count, stages.len(), latent])?);
        let picks = b.take(&[count, stages.len(), used], 2)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
        let likely = b.floats(&[count, vocab])?;
        b.end()?;
        Ok(Check { tokens, used, width, latent, vocab, blocks, stages, x, r, z, picks, likely })
    }

    /// Whether it is of a model of this shape.
    pub fn is_of(&self, shape: &Shape) -> Result<(), String> {
        let (mine, own) = (
            (self.blocks, self.width, self.latent, self.vocab, self.used, self.stages.clone()),
            (shape.blocks.len(), shape.width, shape.moe.latent, shape.vocab, shape.moe.used, shape.stages.iter().map(|&b| b as u32).collect()),
        );
        if mine == own { Ok(()) } else { Err(format!("the check file is of another model: blocks, width, latent, vocabulary, picks and stages {mine:?}, the model's {own:?}")) }
    }

    pub fn hold(&self, ran: &Ran) -> Verdict {
        let count = self.tokens.len();
        let mut one = 0f64;
        // By block over all tokens, and the largest of a token alone.
        let mut far = |want: &[f32], got: &[f32], each: usize, len: usize| {
            assert_eq!(want.len(), got.len(), "the run is of another length than the check file");
            let mut worst = (0f64, 0);
            for b in 0..each {
                let mut all = Off::default();
                for t in 0..count {
                    let at = (t * each + b) * len;
                    let mut own = Off::default();
                    own.add(&want[at..][..len], &got[at..][..len]);
                    one = one.max(own.share());
                    all.difference += own.difference;
                    all.size += own.size;
                }
                if all.share() > worst.0 {
                    worst = (all.share(), b);
                }
            }
            worst
        };
        let stages = self.stages.len();
        let (x, r, z) = (far(&self.x, &ran.x, self.blocks, self.width), far(&self.r, &ran.r, stages, self.width), far(&self.z, &ran.z, stages, self.latent));
        let (parted, turned, first) = picks_apart(&self.picks, &ran.picks, stages, self.used);
        assert_eq!(self.likely.len(), ran.logits.len(), "the run is of another length than the check file");
        let (mut kl, mut kl_at, mut same_top) = ((0f64, 0f64), 0, 0);
        for (at, (want, got)) in self.likely.chunks_exact(self.vocab).zip(ran.logits.chunks_exact(self.vocab)).enumerate() {
            let own = apart(want, got);
            let own = if own.is_nan() { f64::INFINITY } else { own };
            if own > kl.1 {
                (kl.1, kl_at) = (own, at);
            }
            kl.0 += own / count as f64;
            same_top += (crate::sampling::most_likely(want).0 == crate::sampling::most_likely(got).0) as usize;
        }
        Verdict { x, r, z, one, parted, first, turned, kl, kl_at, same_top }
    }
}

/// Drafts of the reference from some places of a text, for the drafting head (its file: 2, then the tokens, the places, the drafts a place, the
/// picks, the width and the list's length; the tokens; the places; `before`; then each draft's `Drafted`).
pub struct Drafts {
    pub tokens: Vec<u32>,
    /// Positions of the text, rising: the drafts are those behind the token there.
    pub places: Vec<usize>,
    pub depth: usize,
    pub list: usize,
    /// What the output matrix read behind the position before each place, [place][width].
    pub before: Vec<f32>,
    /// [place][depth]
    pub made: Vec<Drafted>,
}

/// One of them, made from the true text up to its place and the drafts before it.
pub struct Drafted {
    /// The best first.
    pub picks: Vec<u32>,
    pub token: u32,
    /// Its share of the ten likeliest tokens' probability, and how far the second's logit lies below its own.
    pub share: f32,
    pub ahead: f32,
    /// What the output matrix read.
    pub o: Vec<f32>,
}

impl Drafts {
    pub fn read(path: &Path) -> io::Result<Drafts> {
        let file = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut b = Bytes { path, left: &file };
        let head: Vec<usize> = b.words(&[7])?.into_iter().map(|w| w as usize).collect();
        let [kind, count, places, depth, used, width, list] = head[..] else { unreachable!() };
        if kind != 2 {
            return Err(b.not(format!("its first number is {kind}, not a file of drafts")));
        }
        let (tokens, places) = (b.words(&[count])?, b.words(&[places])?.into_iter().map(|p| p as usize).collect::<Vec<_>>());
        if !places.is_sorted() || places.last().is_none_or(|&last| last >= count) {
            return Err(b.not("its places are not rising ones of its text".into()));
        }
        let before = b.floats(&[places.len(), width])?;
        let one = |b: &mut Bytes| -> io::Result<Drafted> {
            let picks = b.words(&[used])?;
            let (token, numbers) = (b.words(&[1])?[0], b.floats(&[2])?);
            Ok(Drafted { picks, token, share: numbers[0], ahead: numbers[1], o: b.floats(&[width])? })
        };
        let made = (0..places.len() * depth).map(|_| one(&mut b)).collect::<io::Result<_>>()?;
        b.end()?;
        Ok(Drafts { tokens, places, depth, list, before, made })
    }
}

/// The first choice of another set of experts: its token, its stage, the experts that only `want` has and those only `got` has.
pub type Parted = Option<(usize, usize, Vec<u32>, Vec<u32>)>;

/// Of picks [token][stage][used]: the choices whose experts are others, those of the same experts in another order, and the first
/// of the others.
pub fn picks_apart(want: &[u32], got: &[u32], stages: usize, used: usize) -> (usize, usize, Parted) {
    assert_eq!(want.len(), got.len(), "the run is of another length than the reference's picks");
    let (mut parted, mut turned, mut first) = (0, 0, None);
    for (at, (w, g)) in want.chunks_exact(used).zip(got.chunks_exact(used)).enumerate() {
        let only = |a: &[u32], b: &[u32]| a.iter().filter(|e| !b.contains(e)).copied().collect::<Vec<u32>>();
        let (left, right) = (only(w, g), only(g, w));
        if left.is_empty() && right.is_empty() {
            turned += (w != g) as usize;
        } else {
            parted += 1;
            first.get_or_insert((at / stages, at % stages, left, right));
        }
    }
    (parted, turned, first)
}

/// KL(want || got) in nats, of two rows of logits or of logarithms of likelihoods.
fn apart(want: &[f32], got: &[f32]) -> f64 {
    let logs = |v: &[f32]| {
        let most = v.iter().copied().fold(f32::MIN, f32::max) as f64;
        let total = v.iter().map(|&v| (v as f64 - most).exp()).sum::<f64>().ln() + most;
        v.iter().map(move |&v| v as f64 - total).collect::<Vec<f64>>()
    };
    logs(want).iter().zip(logs(got)).map(|(w, g)| w.exp() * (w - g)).sum()
}

/// FNV-1a over the bits of all logits, then of every row of `z`: one number for a run, the same for the same bits.
pub fn hash(logits: &[f32], z: &[f32]) -> u64 {
    logits.iter().chain(z).fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// The numbers of an inner tensor.
#[derive(Clone, PartialEq, Debug)]
pub enum Numbers {
    Floats(Vec<f32>),
    Words(Vec<u32>),
}

/// Inner tensors of some blocks by name, `blk.4.weights`, in the reference's names (lab/nemocheck.py `parts`; its beginning says
/// how the file is laid out).
pub struct Parts {
    /// The positions that the reference's indexer kept.
    pub top: usize,
    pub tokens: Vec<u32>,
    pub tensors: HashMap<String, (Vec<usize>, Numbers)>,
}

impl Parts {
    pub fn read(path: &Path) -> io::Result<Parts> {
        let file = std::fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut b = Bytes { path, left: &file };
        let head = b.words(&[4])?;
        if head[0] != 1 {
            return Err(b.not(format!("its first number is {}, not a file of inner tensors", head[0])));
        }
        let (tokens, mut tensors) = (b.words(&[head[2] as usize])?, HashMap::new());
        for _ in 0..head[3] {
            let of = b.words(&[3])?;
            let dims: Vec<usize> = b.words(&[of[2] as usize])?.into_iter().map(|d| d as usize).collect();
            let name = b.take(&[(of[0] as usize).next_multiple_of(4)], 1)?;
            let name = String::from_utf8_lossy(&name[..of[0] as usize]).into_owned();
            let numbers = match of[1] {
                0 => Numbers::Floats(b.floats(&dims)?),
                1 => Numbers::Words(b.words(&dims)?),
                kind => return Err(b.not(format!("{name} is of kind {kind}, neither 0 for floats nor 1 for words"))),
            };
            if dims.is_empty() || tensors.insert(name.clone(), (dims, numbers)).is_some() {
                return Err(b.not(format!("{name} has no dimensions, or is there twice")));
            }
        }
        b.end()?;
        Ok(Parts { top: head[1] as usize, tokens, tensors })
    }

    /// How many numbers of a tensor a pass over all tokens makes: all of them, but for the indexer's, which works for the positions
    /// that see more than it keeps.
    fn made(&self, name: &str) -> usize {
        let (count, dims) = (self.tokens.len(), &self.tensors[name].0);
        match name.rsplit('.').next().unwrap_or(name) {
            "scores" => (self.top + 1..=count).sum(),
            "chosen" => count.saturating_sub(self.top) * self.top,
            "indexer_q" | "indexer_w" if count <= self.top => 0,
            _ => dims.iter().product(),
        }
    }
}

/// An inner tensor of a block that stands in the pass's buffers once a step is done.
#[derive(Clone, PartialEq, Debug)]
pub struct Inner {
    /// `blk.4.weights`: the reference's name.
    pub name: String,
    pub from: Vec<Slice>,
    form: Form,
}

/// How the slices hold the tensor. The rows are those of the positions served from `first` on, counted from the text's
/// beginning.
#[derive(Clone, PartialEq, Debug)]
enum Form {
    /// Of each row of so many numbers the first few, times a number.
    Rows { first: usize, row: usize, take: usize, by: f32 },
    /// Two slices added.
    Sum { first: usize, row: usize },
    /// The state [head][key][value], which the reference has as [head][value][key].
    Turned { key: usize, value: usize },
    /// Sort keys [row][context] of the positions that each row sees, in rows that see more than `top`; the reference has a
    /// column for each position of the text.
    Scores { first: usize, ctx: usize, top: usize },
    /// The positions chosen [row][top], in the same rows.
    Chosen { first: usize, top: usize },
    /// Rows of `Buf::Picked`: the experts, the weights; with the two areas of outputs behind them, each pick's output.
    Picks { first: usize, used: usize },
    Weights { first: usize, used: usize },
    Outputs { first: usize, used: usize, latent: usize },
}

/// A sort key's score (`indexer::sort_key`, which makes one of both zeros).
fn score(key: u32) -> f32 {
    f32::from_bits(if key >> 31 == 1 { key ^ 0x8000_0000 } else { !key })
}

impl Inner {
    /// What the slices' bytes hold, in pieces: where each begins in the reference's tensor of these dimensions, and its numbers.
    pub fn pieces(&self, dims: &[usize], bytes: &[u8]) -> Vec<(usize, Numbers)> {
        use Numbers::*;
        let floats = || f32s(bytes);
        let words = || bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<u32>>();
        let own: usize = dims[1..].iter().product();
        match self.form {
            Form::Rows { first, row, take, by } => vec![(first * own, Floats(floats().chunks_exact(row).flat_map(|r| r[..take].iter().map(|v| v * by)).collect()))],
            Form::Sum { first, .. } => {
                let v = floats();
                let (a, b) = v.split_at(v.len() / 2);
                vec![(first * own, Floats(a.iter().zip(b).map(|(a, b)| a + b).collect()))]
            }
            Form::Turned { key, value } => {
                vec![(0, Floats(floats().chunks_exact(key * value).flat_map(|head| (0..value).flat_map(move |j| (0..key).map(move |i| head[i * value + j]))).collect()))]
            }
            Form::Scores { first, ctx, top } => {
                let rows = words();
                let seen = |row: usize| first + row + 1;
                (0..rows.len() / ctx).filter(|&row| seen(row) > top).map(|row| ((first + row) * own, Floats(rows[row * ctx..][..seen(row)].iter().map(|&k| score(k)).collect()))).collect()
            }
            Form::Chosen { first, top } => {
                let rows = words();
                (0..rows.len() / top).filter(|row| first + row + 1 > top).map(|row| ((first + row) * own, Words(rows[row * top..][..top].to_vec()))).collect()
            }
            Form::Picks { first, used } => vec![(first * own, Words(words().chunks_exact(picked_words(used)).flat_map(|r| r[..used].to_vec()).collect()))],
            Form::Weights { first, used } => vec![(first * own, Floats(words().chunks_exact(picked_words(used)).flat_map(|r| r[used..2 * used].iter().map(|&w| f32::from_bits(w)).collect::<Vec<_>>()).collect()))],
            Form::Outputs { first, used, latent } => {
                let (all, row) = (words(), picked_words(used));
                let count = all.len() / (row + 2 * used * latent);
                let (picked, outputs) = all.split_at(count * row);
                let (vram, cpu) = outputs.split_at(count * used * latent);
                let of = |k: usize| if picked[k / used * row + 2 * used + k % used] == NONE { &cpu[k * latent..][..latent] } else { &vram[k * latent..][..latent] };
                vec![(first * own, Floats((0..count * used).flat_map(|k| of(k).iter().map(|&w| f32::from_bits(w))).collect()))]
            }
        }
    }
}

/// The inner tensors that stand in the buffers once step `at` of a plan is done.
pub fn inner(shape: &Shape, ctx: usize, plan: &Plan, at: usize) -> Vec<Inner> {
    let Step::Run { bind, block, .. } = &plan.steps[at] else { return vec![] };
    let (b, a, d, m) = (*block as usize, &shape.attention, &shape.delta, &shape.moe);
    if b >= shape.blocks.len() {
        return vec![]; // the drafting head's, which the reference's pass has not
    }
    let served = plan.uniforms[(bind[0].at / UNIFORM) as usize];
    let (first, count, width) = (served.pos as usize, served.count as usize, shape.width);
    let bound = |buf: Buf| bind.iter().copied().find(|s| s.buf == buf);
    let (weight, whole) = (|t: Tensor| bound(Buf::Weight(b as u8, t)).is_some(), |buf: Buf| bound(buf).unwrap_or_else(|| panic!("step {at} does not bind {buf:?}")));
    let named = |b: usize, name: &str, from: Vec<Slice>, form: Form| Inner { name: format!("blk.{b}.{name}"), from, form };
    let part = |b: usize, name: &str, buf: Buf, row: usize, take: usize, by: f32| named(b, name, vec![whole(buf)], Form::Rows { first, row, take, by });
    let rows = |b: usize, name: &str, buf: Buf, row: usize| part(b, name, buf, row, row, 1.0);
    let mut out = vec![];

    if let Some(numbers) = bound(Buf::Joints) {
        // Which part was written says the joint; what was read says whose input it is.
        let joint = &shape.joints()[(numbers.at / JOINT_BYTES) as usize];
        let ends = bound(Buf::Y).is_none();
        if joint.write.is_some() {
            if !ends || shape.blocks[b].ffn == Ffn::None {
                out.push(rows(b, "streams_mid", Buf::Streams, 3 * width));
            }
            if ends {
                out.push(rows(b, "streams_out", Buf::Streams, 3 * width));
            }
            if bound(Buf::V).is_some() {
                out.push(named(b, "ffn_out", vec![whole(Buf::U), whole(Buf::V)], Form::Sum { first, row: width }));
            }
        }
        let next = if joint.write.is_some() { b + 1 } else { 0 };
        for (buf, b, name) in [(Buf::X, next, "mixer_in"), (Buf::R, next, "router_in"), (Buf::Y, b, "ffn_in")] {
            if bound(buf).is_some() && b < shape.blocks.len() {
                out.push(rows(b, name, buf, width));
            }
        }
    } else if weight(Tensor::Input) {
        match shape.blocks[b].mixer {
            Mixer::Delta => out.push(part(b, "projected", Buf::Wide, d.rows(), d.channels(), 1.0)),
            Mixer::Attention => {}
        }
    } else if weight(Tensor::Conv) {
        out.push(rows(b, "normed", Buf::Mid, d.inner()));
        // The state behind the run.
        let copy = delta::copy_behind(plan.run.copy, plan.run.count, plan.run.count).expect("the state behind a run's last position") as u64;
        for (name, buf, form) in [("S", Buf::State(b as u8), Form::Turned { key: d.key, value: d.value }), ("window", Buf::Window(b as u8), Form::Rows { first: 0, row: d.channels(), take: d.channels(), by: 1.0 })] {
            let all = whole(buf);
            let one = all.bytes / delta::COPIES as u64;
            out.push(named(b, name, vec![Slice { at: copy * one, bytes: one, ..all }], form));
        }
    } else if weight(Tensor::KeyNorm) {
        for (name, buf, row) in [("K", Buf::K(b as u8), a.head), ("V", Buf::Values(b as u8), a.head), ("I", Buf::I(b as u8), a.idx_key)] {
            let from = Slice { buf, at: 4 * (first * row) as u64, bytes: 4 * (count * row) as u64 };
            out.push(named(b, name, vec![from], Form::Rows { first, row, take: row, by: 1.0 }));
        }
    } else if weight(Tensor::IdxQuery) {
        out.push(rows(b, "indexer_q", Buf::IdxQuery, a.idx_heads * a.idx_key));
    } else if weight(Tensor::IdxWeight) {
        // The kernel of the scores multiplies by this: a mistake in it shows in `scores`.
        out.push(part(b, "indexer_w", Buf::IdxWeight, a.idx_heads, a.idx_heads, (1.0 / ((a.idx_heads * a.idx_key) as f64).sqrt()) as f32));
    } else if bound(Buf::IdxQuery).is_some() {
        out.push(named(b, "scores", vec![whole(Buf::Keys)], Form::Scores { first, ctx, top: a.top }));
    } else if bound(Buf::Keys).is_some() {
        out.push(named(b, "chosen", vec![whole(Buf::Chosen)], Form::Chosen { first, top: a.top }));
    } else if bound(Buf::Classes).is_some() && bound(Buf::Mid).is_some() {
        out.push(rows(b, "attended", Buf::Mid, a.inner()));
    } else if weight(Tensor::Out) {
        out.push(rows(b, "mixer_out", Buf::U, width));
    } else if weight(Tensor::Router) {
        out.push(rows(b, "router", Buf::Logit, m.experts));
    } else if weight(Tensor::LatentDown) {
        out.push(rows(b, "latent", Buf::Z, m.latent));
    } else if weight(Tensor::Bias) {
        out.push(named(b, "picks", vec![whole(Buf::Picked)], Form::Picks { first, used: m.used }));
        out.push(named(b, "weights", vec![whole(Buf::Picked)], Form::Weights { first, used: m.used }));
    } else if weight(Tensor::RoutedNorm) {
        out.push(named(b, "expert_out", vec![whole(Buf::Picked), whole(Buf::Outs), whole(Buf::Back)], Form::Outputs { first, used: m.used, latent: m.latent }));
        out.push(rows(b, "routed_normed", Buf::Sum, m.latent));
    } else if weight(Tensor::LatentUp) {
        out.push(rows(b, "routed_out", Buf::V, width));
    } else if weight(Tensor::SharedUp) {
        out.push(rows(b, "shared_hidden", Buf::Mid, m.ff));
    } else if weight(Tensor::SharedDown) {
        out.push(rows(b, "shared_out", Buf::U, width));
    } else if weight(Tensor::DenseUp) {
        out.push(rows(b, "dense_hidden", Buf::Wide, shape.dense));
    } else if weight(Tensor::DenseDown) {
        out.push(rows(b, "ffn_out", Buf::U, width));
    }
    out
}

/// Each inner tensor that the reference's file has, as far as a pass has come.
pub struct Held<'a> {
    parts: &'a Parts,
    /// In the order in which the pass made them: the name, how far its floats are, how many of its words are others, of how many.
    offs: Vec<(String, Off, usize, usize)>,
}

impl Held<'_> {
    pub fn against(parts: &Parts) -> Held<'_> {
        Held { parts, offs: vec![] }
    }

    /// Whether the file has the tensor.
    pub fn asks(&self, name: &str) -> bool {
        self.parts.tensors.contains_key(name)
    }

    /// Holds what the slices of `inner` hold, `bytes`, against the file. What has no place in the file's tensor is not held, and
    /// `lines` finds it missing.
    pub fn hold(&mut self, inner: &Inner, bytes: &[u8]) {
        let Some((dims, want)) = self.parts.tensors.get(&inner.name) else { return };
        let place = self.offs.iter().position(|o| o.0 == inner.name).unwrap_or_else(|| {
            self.offs.push((inner.name.clone(), Off::default(), 0, 0));
            self.offs.len() - 1
        });
        let (_, off, others, of) = &mut self.offs[place];
        for (at, got) in inner.pieces(dims, bytes) {
            match (want, &got) {
                (Numbers::Floats(want), Numbers::Floats(got)) => {
                    let Some(want) = want.get(at..at + got.len()) else { continue };
                    off.add(want, got);
                    *of += got.len();
                }
                (Numbers::Words(want), Numbers::Words(got)) => {
                    let Some(want) = want.get(at..at + got.len()) else { continue };
                    *others += want.iter().zip(got).filter(|(w, g)| w != g).count();
                    *of += got.len();
                }
                _ => {}
            }
        }
    }

    /// A line for each kind of tensor with its worst block, in the pass's order, then the first tensor outside its limit, where a
    /// mistake most likely is, and the tensors of the file that the pass did not make. Whether every number that it had to make was
    /// held and is inside the limits.
    pub fn lines(&self) -> (Vec<String>, bool) {
        let kind = |name: &str| name.splitn(3, '.').nth(2).unwrap_or(name).to_string();
        let block = |name: &str| name.split('.').nth(1).unwrap_or("?").to_string();
        let (mut lines, mut good, mut kinds) = (vec![], true, vec![]);
        let out = |o: &(String, Off, usize, usize)| o.1.share() > INSIDE || o.2 > 0;
        for (name, ..) in &self.offs {
            if !kinds.contains(&kind(name)) {
                kinds.push(kind(name));
            }
        }
        for of in kinds {
            let some: Vec<_> = self.offs.iter().filter(|o| kind(&o.0) == of).collect();
            let numbers: usize = some.iter().map(|o| o.3).sum();
            let outside: Vec<String> = some.iter().filter(|o| out(o)).map(|o| block(&o.0)).collect();
            let what = if matches!(self.parts.tensors[&some[0].0].1, Numbers::Words(_)) {
                format!("{} of {numbers} are others", some.iter().map(|o| o.2).sum::<usize>())
            } else if numbers == 0 {
                "nothing held: no position sees more than the attention reads".into()
            } else {
                let worst = some.iter().max_by(|a, b| a.1.share().total_cmp(&b.1.share())).unwrap();
                format!("off by at most {:.1e} (block {})", worst.1.share(), block(&worst.0))
            };
            good &= outside.is_empty();
            lines.push(format!("{of}: {what}{}", if outside.is_empty() { String::new() } else { format!(": OUTSIDE THE LIMIT in blocks {}", outside.join(", ")) }));
        }
        if let Some(first) = self.offs.iter().find(|o| out(o)) {
            lines.push(format!("the first outside, as the pass goes: {}", first.0));
        }
        let mut names: Vec<&String> = self.parts.tensors.keys().collect();
        names.sort();
        let held = |name: &str| self.offs.iter().find(|o| o.0 == name).map(|o| o.3);
        let idle: Vec<&str> = names.iter().filter(|name| self.parts.made(name) == 0 && held(name).is_none()).map(|name| name.as_str()).collect();
        if !idle.is_empty() {
            lines.push(format!("in the file and not made by this pass, where no position sees more than the attention reads: {}", idle.join(", ")));
        }
        let short: Vec<String> = names.iter().map(|name| (name, held(name).unwrap_or(0), self.parts.made(name))).filter(|(_, held, made)| held != made).map(|(name, held, made)| format!("{name} ({held} of {made} numbers)")).collect();
        if !short.is_empty() {
            lines.push(format!("NOT HELD, or not whole: {}", short.join(", ")));
        }
        (lines, good && short.is_empty() && !self.offs.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::super::ledger;
    use super::super::plan::{self, Kernels, Rows, Run, Sizes};
    use super::*;
    use crate::nemo_kernels::indexer::sort_key;
    use crate::nemo_kernels::products::Weights;

    fn sizes(shape: &Shape, slots: usize) -> Sizes {
        Sizes { ctx: 64, rows: 20, long: 20, long_from: 176, scratch: 0, direct: true, round: 8, chunk: 8, logits: 4, experts: ledger::apart(shape, slots), floats: Weights::F32, shapes: Default::default(), list: 0, seen: 0, record: true }
    }

    #[test]
    fn a_pass_leaves_each_tensor_of_each_block() {
        let shape = Shape::small(6);
        let sizes = sizes(&shape, 3);
        let kernels = Kernels::of(&shape, &sizes);
        let run = Run { pos: 0, count: 20, copy: 1, logits: Rows::All };
        let plan = plan::plan(&shape, &sizes, &kernels, run);
        let mut rows: HashMap<String, usize> = HashMap::new();
        for at in 0..plan.steps.len() {
            for i in inner(&shape, sizes.ctx, &plan, at) {
                assert!(i.from.iter().all(|s| s.at + s.bytes <= ledger::bytes(&shape, &sizes, s.buf)), "{}", i.name);
                let bytes = vec![0u8; i.from.iter().map(|s| s.bytes as usize).sum()];
                // As many columns as the widest has: only the rows are counted here.
                for (_, piece) in i.pieces(&[20, 1], &bytes) {
                    *rows.entry(i.name.clone()).or_default() += match piece {
                        Numbers::Floats(v) => v.len(),
                        Numbers::Words(v) => v.len(),
                    };
                }
            }
        }
        let (d, a, m, w) = (&shape.delta, &shape.attention, &shape.moe, shape.width);
        for (b, block) in shape.blocks.iter().enumerate() {
            let mut want = vec![("mixer_in", 20 * w), ("mixer_out", 20 * w), ("streams_mid", 60 * w), ("streams_out", 60 * w)];
            want.extend(match block.mixer {
                Mixer::Delta => vec![("projected", 20 * d.channels()), ("normed", 20 * d.inner()), ("S", d.state()), ("window", d.window())],
                // Positions 6 to 19 see 7 to 20.
                Mixer::Attention => vec![
                    ("K", 20 * a.head),
                    ("V", 20 * a.head),
                    ("I", 20 * a.idx_key),
                    ("indexer_q", 20 * a.idx_heads * a.idx_key),
                    ("indexer_w", 20 * a.idx_heads),
                    ("scores", (7..=20).sum()),
                    ("chosen", 14 * 6),
                    ("attended", 20 * a.inner()),
                ],
            });
            want.extend(match block.ffn {
                Ffn::None => vec![],
                Ffn::Dense => vec![("ffn_in", 20 * w), ("dense_hidden", 20 * shape.dense), ("ffn_out", 20 * w)],
                Ffn::Experts(_) => vec![
                    ("router_in", 20 * w),
                    ("router", 20 * m.experts),
                    ("latent", 20 * m.latent),
                    ("picks", 20 * m.used),
                    ("weights", 20 * m.used),
                    ("expert_out", 20 * m.used * m.latent),
                    ("routed_normed", 20 * m.latent),
                    ("routed_out", 20 * w),
                    ("ffn_in", 20 * w),
                    ("shared_hidden", 20 * m.ff),
                    ("shared_out", 20 * w),
                    ("ffn_out", 20 * w),
                ],
            });
            for (name, numbers) in want {
                assert_eq!(rows.remove(&format!("blk.{b}.{name}")), Some(numbers), "blk.{b}.{name}");
            }
        }
        assert!(rows.is_empty(), "made and not expected: {rows:?}");
    }

    #[test]
    fn what_the_slices_hold() {
        let le = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let bits = |v: &[f32]| le(&v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let of = |form: Form| Inner { name: "blk.0.x".into(), from: vec![], form };
        assert!([0.0, 1.5, -2.25, 1e-20, -7e9].iter().all(|&v| score(sort_key(v)) == v));
        let rows = of(Form::Rows { first: 2, row: 3, take: 2, by: 0.5 });
        assert_eq!(rows.pieces(&[4, 2], &bits(&[1., 2., 3., 4., 5., 6.])), [(4, Numbers::Floats(vec![0.5, 1., 2., 2.5]))]);
        let turned = of(Form::Turned { key: 3, value: 2 });
        assert_eq!(turned.pieces(&[1, 2, 3], &bits(&[1., 2., 3., 4., 5., 6.])), [(0, Numbers::Floats(vec![1., 3., 5., 2., 4., 6.]))]);
        // Rows at positions 1 and 2 of a text of 5: the first sees two positions and reads both.
        let keys: Vec<u32> = [9., 9., 9., 9., 0., 2., -1., 9.].iter().map(|&v| sort_key(v)).collect();
        assert_eq!(of(Form::Scores { first: 1, ctx: 4, top: 2 }).pieces(&[5, 5], &le(&keys)), [(10, Numbers::Floats(vec![0., 2., -1.]))]);
        assert_eq!(of(Form::Chosen { first: 1, top: 2 }).pieces(&[5, 2], &le(&[7, 7, 0, 1])), [(4, Numbers::Words(vec![0, 1]))]);
        let picked = [4, 5, 1f32.to_bits(), 2f32.to_bits(), NONE, 0];
        assert_eq!(of(Form::Picks { first: 0, used: 2 }).pieces(&[1, 2], &le(&picked)), [(0, Numbers::Words(vec![4, 5]))]);
        assert_eq!(of(Form::Weights { first: 0, used: 2 }).pieces(&[1, 2], &le(&picked)), [(0, Numbers::Floats(vec![1., 2.]))]);
        let outputs = [le(&picked), bits(&[1., 2., 3., 4.]), bits(&[5., 6., 7., 8.])].concat();
        assert_eq!(of(Form::Outputs { first: 0, used: 2, latent: 2 }).pieces(&[1, 2, 2], &outputs), [(0, Numbers::Floats(vec![5., 6., 3., 4.]))]);
    }

    #[test]
    fn a_number_that_is_none_is_outside() {
        let mut off = Off::default();
        off.add(&[1.0, 2.0], &[1.0, f32::NAN]);
        assert_eq!(off.share(), f64::INFINITY);
        let mut off = Off::default();
        off.add(&[0.0], &[1e-30]);
        assert_eq!(off.share(), f64::INFINITY);
        assert_eq!(Off::default().share(), 0.0);
    }

    #[test]
    fn what_a_pass_did_not_make_is_a_fault() {
        // Three positions, of which the last alone sees more than the two that the indexer keeps.
        let floats = |dims: &[usize]| (dims.to_vec(), Numbers::Floats(vec![1.0; dims.iter().product()]));
        let of = |top: usize, tensors: &[(&str, (Vec<usize>, Numbers))]| Parts { top, tokens: vec![5, 6, 7], tensors: tensors.iter().map(|(name, t)| (name.to_string(), t.clone())).collect() };
        let ones = |n: usize| vec![1f32; n].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let rows = |name: &str, first: usize, row: usize| Inner { name: name.into(), from: vec![], form: Form::Rows { first, row, take: row, by: 1.0 } };
        let two = [("blk.0.K", floats(&[3, 2])), ("blk.0.scores", floats(&[3, 3]))];
        let parts = of(2, &two);
        let mut held = Held::against(&parts);
        held.hold(&rows("blk.0.K", 0, 2), &ones(6));
        let (lines, good) = held.lines();
        assert!(!good && lines[1] == "NOT HELD, or not whole: blk.0.scores (0 of 3 numbers)", "{lines:?}");
        held.hold(&rows("blk.0.scores", 2, 3), &ones(3));
        assert!(held.lines().1, "{:?}", held.lines());
        // Where every position reads all it sees, the indexer has nothing to do.
        let parts = of(3, &two);
        let mut held = Held::against(&parts);
        held.hold(&rows("blk.0.K", 0, 2), &ones(4));
        let (lines, good) = held.lines();
        assert!(!good && lines[1].ends_with("reads: blk.0.scores") && lines[2].ends_with("blk.0.K (4 of 6 numbers)"), "{lines:?}");
        held.hold(&rows("blk.0.K", 2, 2), &ones(2));
        assert!(held.lines().1);
        // More than the file has room for, numbers of the other kind, and a file with nothing in it.
        let mut held = Held::against(&parts);
        held.hold(&rows("blk.0.K", 1, 2), &ones(6));
        assert!(!held.lines().1);
        held.hold(&Inner { name: "blk.0.K".into(), from: vec![], form: Form::Picks { first: 0, used: 2 } }, &ones(18));
        assert!(!held.lines().1);
        assert!(!Held::against(&of(3, &[])).lines().1);
        // The first that is outside is the one to look at.
        let parts = of(2, &[("blk.0.V", floats(&[3, 1])), ("blk.0.K", floats(&[3, 1])), ("blk.1.K", floats(&[3, 1]))]);
        let mut held = Held::against(&parts);
        held.hold(&rows("blk.0.V", 0, 1), &ones(3));
        for name in ["blk.0.K", "blk.1.K"] {
            held.hold(&rows(name, 0, 1), &[ones(2), vec![0; 4]].concat());
        }
        assert_eq!(held.lines().0[2], "the first outside, as the pass goes: blk.0.K");
    }

    #[test]
    fn a_file_of_parts_cut_anywhere_or_foreign_is_refused() {
        let le = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let one = |kind: u32, dims: &[u32]| [le(&[7, kind, dims.len() as u32]), le(dims), b"blk.0.K\0".to_vec(), le(&vec![1f32.to_bits(); dims.iter().product::<u32>() as usize])].concat();
        let head = |tensors: u32| le(&[1, 2048, 2, tensors, 7, 8]);
        let path = std::env::temp_dir().join(format!("keyhole-nemo-parts-{}.bin", std::process::id()));
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Parts::read(&path).map_err(|e| e.to_string())
        };
        let whole = [head(1), one(0, &[2, 3])].concat();
        let parts = read(&whole).ok().unwrap();
        assert_eq!((parts.top, parts.tokens.as_slice(), &parts.tensors["blk.0.K"]), (2048, &[7, 8][..], &(vec![2, 3], Numbers::Floats(vec![1.0; 6]))));
        assert!((0..whole.len()).all(|n| read(&whole[..n]).is_err()));
        for (bytes, why) in [
            ([head(2), one(0, &[2, 3]), one(0, &[2, 3])].concat(), "is there twice"),
            ([head(1), one(0, &[])].concat(), "has no dimensions"),
            ([head(1), one(2, &[2, 3])].concat(), "of kind 2"),
            ([head(1), one(0, &[2, 3]), vec![0; 4]].concat(), "4 bytes behind"),
            (le(&[40, 28, 46, 3072]), "not a file of inner tensors"),
            ([le(&[1, 2048, 2, 1, 7, 8, 7, 0, 3, u32::MAX, u32::MAX, u32::MAX]), b"blk.0.K\0".to_vec()].concat(), "it ends inside"),
        ] {
            let said = read(&bytes).err().unwrap();
            assert!(said.contains(why), "{said}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_check_file_read_and_held() {
        // Two tokens, two blocks, the second with experts, width 2, latent 1, 3 tokens in the vocabulary, 2 of 4 experts.
        let mut file: Vec<u8> = [2u32, 1, 2, 2, 1, 3, 2, 4, 1, 7, 8].iter().flat_map(|w| w.to_le_bytes()).collect();
        let (x, r, z) = ([1f32, 2., 3., 4., 5., 6., 7., 8.], [1f32, 1., 2., 2.], [3f32, 4.]);
        let likely = [0.5f32, 0.25, 0.25, 0.1, 0.8, 0.1].map(f32::ln);
        for v in x.iter().chain(&r).chain(&z) {
            file.extend(v.to_le_bytes());
        }
        file.extend([3u16, 1, 0, 2].iter().flat_map(|e| e.to_le_bytes()));
        file.extend(likely.iter().flat_map(|v| v.to_le_bytes()));
        let path = std::env::temp_dir().join(format!("keyhole-nemo-check-{}.bin", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let check = Check::read(&path).unwrap();
        for n in 0..file.len() {
            std::fs::write(&path, &file[..n]).unwrap();
            assert!(Check::read(&path).is_err(), "{n} bytes of it");
        }
        std::fs::write(&path, &file[..file.len() - 4]).unwrap();
        assert!(Check::read(&path).err().unwrap().to_string().contains("it ends inside its next [2, 3] numbers"));
        std::fs::write(&path, [&file[..], &[0; 4]].concat()).unwrap();
        assert!(Check::read(&path).err().unwrap().to_string().contains("4 bytes behind"));
        std::fs::remove_file(&path).unwrap();
        // Logits are likelihoods up to a number a row.
        let mut ran = Ran { logits: likely.iter().map(|v| v + 3.0).collect(), x: x.to_vec(), r: r.to_vec(), z: z.to_vec(), picks: vec![3, 1, 2, 0] };
        let v = check.hold(&ran);
        assert!(v.good(KL) && v.kl.1 < 1e-12 && (v.parted, v.turned, v.same_top) == (0, 1, 2), "{v:?}");
        ran.x[3] = 4.5; // token 0, block 1
        ran.picks[1] = 0;
        ran.logits[3] += 1.0;
        let v = check.hold(&ran);
        // Block 1 holds 3, 4 and 7, 8.
        assert!((v.x.0 - (0.25f64 / 138.0).sqrt()).abs() < 1e-12 && v.x.1 == 1 && (v.one - 0.1).abs() < 1e-12, "{v:?}");
        assert_eq!((v.parted, v.first.clone()), (1, Some((0, 0, vec![1], vec![0]))));
        let share = 0.1 * 1f64.exp();
        assert!((v.kl.1 - (0.9 + share).ln() + 0.1).abs() < 1e-7 && v.kl_at == 1 && !v.good(KL), "{v:?}");
    }

    #[test]
    fn every_bit_of_a_run_is_in_its_hash() {
        let (logits, z) = ([0f32, 1.0, -2.0], [3f32, 4.0]);
        let own = hash(&logits, &z);
        for at in 0..5 * 32 {
            let mut all = [&logits[..], &z[..]].concat();
            all[at / 32] = f32::from_bits(all[at / 32].to_bits() ^ 1 << (at % 32));
            assert_ne!(hash(&all[..3], &all[3..]), own, "bit {at}");
        }
        assert!(hash(&logits, &[4.0, 3.0]) != own && hash(&[1.0, 0.0, -2.0], &z) != own);
    }
}
