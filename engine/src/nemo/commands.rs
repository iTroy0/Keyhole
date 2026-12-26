//! The engine's commands for this model: the whole of it against the lab's reference (`verify`, `against`, `trace`, and `check` for
//! one expert), against itself (`back`, `again`, `lockstep`), its drafting head (`drafting`), and writing (`run`).
//!
//! ```text
//! verify   MODEL WARM CHECK.bin [--ways 1,16,46]     a text's picks, inputs and likelihoods, the text run in pieces of each length; one hash a way
//! against  MODEL WARM PARTS.bin                      the numbers inside some blocks, by name, a step of the pass at a time
//! trace    MODEL WARM TOKENS.bin TRACE.bin [--batch 16384] [--tokens N]    a long text's picks, and one hash of all it leaves
//! back     MODEL WARM TOKENS.bin --at N [--tokens N] [--batch 16384]       the text gone on with, gone back in, and read again
//! again    MODEL WARM TOKENS.bin [--ways 300,1100,2500] [--times 8] [--write 16] [--ctx N]    a text's beginnings read again and again in one load
//! lockstep MODEL WARM TOKENS.bin [--batch 16] [--tokens N]                the card and its twin, a step at a time: the first that parts
//! drafting MODEL WARM DRAFTS.bin --head HEAD [--ways 1,1024]     the drafting head's picks, output vectors and drafts, the text run in pieces of each length
//! run      MODEL WARM TOKENS.bin --tokens N [--temperature T] [--top-p P] [--top-k K] [--min-p P] [--seed S] [--batch 16384] [--ctx N] [--hash]
//! passes   MODEL WARM TOKENS.bin --at N [--ways 1,2,3,4] [--batch 16384] [--ctx N]    what a pass costs that writes so many tokens
//! check    MODEL EXPERT.bin                          one expert, off the drive, on the CPU
//! ```
//!
//! All that load the model take --vram-gb G, at most so many GB of experts in VRAM (with --twin 4 unless given), --ram-gb G (20, with
//! --twin 4), --still (experts stay where the load put them) and --twin (the pass on the CPU, by the kernels' twins). --top-k N, in all but
//! `run`, has the attention read N positions at most, so that a short text has the indexer choose. --head HEAD.gguf loads the model's drafting
//! head beside it, which changes no number of the model's. --picture ROWS.bin --at N, in
//! `verify` and `run`, puts a picture into the text from position N on, by the rows that `engine vision --out` wrote. `run` takes drafts from the context, unless KEYHOLE_LOOKUP=0, and from the head
//! where there is one; with --hash it says one hash of the logits behind every token written. A check that finds something outside
//! its limits ends with an error.

use super::exec::Exec;
use super::hand::{DOWN, UP};
use super::pass::Kind;
use super::ledger::{self, Kept};
use super::plan::{self, Buf, Plan, Rows, Run, SHORT, Slice};
use super::record::{self, Check, Drafts, Held, INSIDE, Off, PICKS, Parts, Ran};
use super::shape::Shape;
use super::{Nemo, Opening, RUN, lockstep::lockstep};
use crate::gguf::{self, f32s};
use crate::lanes::{self, Down, Job};
use crate::mistral::PICTURE;
use crate::model::{Picture, Stay};
use crate::nemo_kernels::carry::OWN;
use crate::nemo_kernels::delta::COPIES;
use crate::report::{Stats, report};
use crate::store::Store;
use crate::tiers::Trace;
use std::io;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

pub const COMMANDS: [&str; 10] = ["verify", "against", "trace", "back", "again", "lockstep", "drafting", "run", "passes", "check"];

fn wrong(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

/// The words of a command: MODEL and what follows it up to the first flag, and the flags.
struct Words<'a>(&'a [String]);

impl Words<'_> {
    fn path(&self, at: usize, what: &str) -> io::Result<&Path> {
        self.0.get(at).filter(|w| !w.starts_with("--")).map(Path::new).ok_or_else(|| wrong(format!("{} needs {what}", self.0[0])))
    }

    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }

    fn word(&self, name: &str) -> io::Result<Option<&str>> {
        match self.0.iter().position(|a| a == name) {
            None => Ok(None),
            Some(i) => self.0.get(i + 1).filter(|v| !v.starts_with("--")).map(|v| Some(v.as_str())).ok_or_else(|| wrong(format!("{name} needs a value after it"))),
        }
    }

    fn number(&self, name: &str) -> io::Result<Option<f64>> {
        let number = |v: &str| v.parse::<f64>().ok().filter(|v| !v.is_nan()).ok_or_else(|| wrong(format!("{name} is {v}: it takes a number")));
        self.word(name)?.map(number).transpose()
    }

    fn count(&self, name: &str) -> io::Result<Option<usize>> {
        let count = |v: &str| v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| wrong(format!("{name} is {v}: it takes a whole number of 1 or more")));
        self.word(name)?.map(count).transpose()
    }

    /// The lengths behind --ways, `else_` where it is not given.
    fn ways(&self, else_: &str) -> io::Result<Vec<usize>> {
        let way = |w: &str| w.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| wrong(format!("--ways has {w}: it takes whole numbers of 1 or more")));
        self.word("--ways")?.unwrap_or(else_).split(',').map(way).collect()
    }

    /// The tokens of the file at this place, the first --tokens of them.
    fn tokens(&self, at: usize) -> io::Result<Vec<u32>> {
        let mut tokens = record::tokens(self.path(at, "a file of tokens")?)?;
        tokens.truncate(self.count("--tokens")?.unwrap_or(usize::MAX));
        Ok(tokens)
    }

    /// The model, with room for `ctx` positions, in runs of `rows` at most.
    fn open(&self, ctx: usize, rows: usize, record: bool, top: Option<usize>, twin: bool) -> io::Result<Nemo> {
        let (model, warm) = (self.path(1, "a model")?, Trace::read(self.path(2, "a warm-up file")?)?);
        let g = crate::sources::read_model(model)?;
        let how = Opening {
            vram: self.number("--vram-gb")?.unwrap_or(if twin { 4.0 } else { f64::INFINITY }),
            ram: (self.number("--ram-gb")?.unwrap_or(if twin { 4.0 } else { 20.0 }) * 1e9) as usize,
            ctx,
            rows,
            logits: rows.min(16),
            twin,
            // A step at a time nothing makes room for the text's rows.
            still: self.has("--still") || ["against", "lockstep"].contains(&self.0[0].as_str()),
            record,
            top,
            head: self.word("--head")?.map(Into::into),
            // The reference drafts among the vocabulary's first alone.
            list: (self.0[0] == "drafting").then_some([super::head::LIST, 0]),
            shapes: None,
        };
        super::open(model, &g, &warm, how)
    }
}

/// Runs the command that `args` begins with, one of `COMMANDS`.
pub fn command(args: &[String]) -> io::Result<()> {
    let words = Words(args);
    match args[0].as_str() {
        "verify" => verify(&words),
        "against" => against(&words),
        "trace" => trace(&words),
        "back" => back(&words),
        "again" => again(&words),
        "lockstep" => in_lockstep(&words),
        "drafting" => drafting(&words),
        "run" => run(&words),
        "passes" => passes(&words),
        "check" => check(&words),
        other => Err(wrong(format!("{other} is no command of this model: {}", COMMANDS.join(", ")))),
    }
}

/// What the limits say in the end.
fn ends(good: bool) -> io::Result<()> {
    if good { Ok(()) } else { Err(io::Error::other("outside the limits")) }
}

// ---- against the reference
/// The last run's rows of what a pass keeps for a check, behind those of the runs before it.
pub(super) fn kept(m: &mut Nemo, count: usize, ran: &mut Ran) {
    let stretch = |m: &mut Nemo, what: Kept| f32s(m.exec.host(Slice { bytes: 4 * (count * m.shape.width) as u64, ..ledger::kept(&m.shape, &m.sizes, what) }));
    let (blocks, stages, width) = (m.shape.blocks.len(), m.shape.stages.len(), m.shape.width);
    let x: Vec<Vec<f32>> = (0..blocks).map(|b| stretch(m, Kept::X(b))).collect();
    let r: Vec<Vec<f32>> = (0..stages).map(|s| stretch(m, Kept::R(s))).collect();
    for row in 0..count {
        x.iter().for_each(|x| ran.x.extend_from_slice(&x[row * width..][..width]));
        r.iter().for_each(|r| ran.r.extend_from_slice(&r[row * width..][..width]));
    }
    ran.z.extend_from_slice(&m.z);
    ran.picks.extend_from_slice(&m.routed);
}

/// Whether every way of running the text left the same bits; if not, a line says which are others than the first's.
fn one_hash(of: &[(usize, u64)]) -> bool {
    let others: Vec<String> = of.iter().filter(|(_, hash)| *hash != of[0].1).map(|(way, _)| way.to_string()).collect();
    if !others.is_empty() {
        println!("NOT ONE HASH: runs of up to {} have other bits than runs of up to {}", others.join(", "), of[0].0);
    }
    others.is_empty()
}

/// The picture behind --picture stands in the text from --at on, where `text` has its marks. The file: u32 columns and rows of tokens, then a row
/// of f32 for each place of the picture that has one, those of its breaks among them.
fn pictured(words: &Words, m: &mut Nemo, text: &[u32]) -> io::Result<()> {
    if let Some(path) = words.word("--picture")? {
        let (bytes, at) = (std::fs::read(path)?, words.count("--at")?.ok_or_else(|| wrong("--picture needs --at N, the position of its first token"))?);
        let grid = bytes.first_chunk::<8>().map_or([0; 2], |head| [0, 4].map(|i| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]) as usize));
        let rows = f32s(bytes.get(8..).unwrap_or_default());
        if grid.contains(&0) || rows.len() != PICTURE.rows(grid) * m.shape.width {
            return Err(wrong(format!("{path} is not a picture's rows for this model: {} x {} tokens, and {} numbers", grid[0], grid[1], rows.len())));
        }
        m.see(vec![Picture { at, nx: grid[0], ny: grid[1], rows: Rc::new(rows) }]);
        m.shown(text)?;
    }
    Ok(())
}

fn verify(words: &Words) -> io::Result<()> {
    let check = Check::read(words.path(3, "the reference's check file")?)?;
    let count = check.tokens.len();
    let ways = words.ways("1")?;
    let mut m = words.open(count, ways.iter().copied().max().unwrap_or(1).min(count), true, words.count("--top-k")?, words.has("--twin"))?;
    check.is_of(&m.shape).map_err(wrong)?;
    pictured(words, &mut m, &check.tokens)?;
    let (mut good, mut hashes) = (true, vec![]);
    for way in ways {
        m.rewind(0);
        m.stats = Stats::default();
        let (t0, mut ran) = (Instant::now(), Ran::default());
        for piece in check.tokens.chunks(way) {
            ran.logits.extend(m.batch(piece, Rows::All)?);
            kept(&mut m, piece.len(), &mut ran);
        }
        let seconds = t0.elapsed().as_secs_f64();
        let v = check.hold(&ran);
        println!("{count} tokens against the lab's reference, {}, in {seconds:.1} s:", if way == 1 { "one token at a time".into() } else { format!("in runs of up to {way}") });
        let (x, r, z) = (v.x, v.r, v.z);
        println!("  what the mixers read off by at most {:.1e} (block {}), the routers {:.1e} (stage {}), the experts {:.1e} (stage {}); one token alone {:.1e}", x.0, x.1, r.0, r.1, z.0, z.1, v.one);
        let all = count * m.shape.stages.len();
        match &v.first {
            None => println!("  routing: all {all} picks of {} experts are the same", check.used),
            Some((t, s, lab, own)) => println!("  routing: {} of {all} picks differ, the first at token {t}, stage {s}: the reference's {lab:?}, the engine's {own:?}", v.parted),
        }
        if v.turned > 0 {
            println!("  {} picks of the same experts in another order", v.turned);
        }
        println!("  next token: KL from the reference {:.1e} on average, {:.1e} at most (position {}), the same likeliest token at {} of {count} positions", v.kl.0, v.kl.1, v.kl_at, v.same_top);
        hashes.push((way, record::hash(&ran.logits, &ran.z)));
        println!("  logits and z hash to {:016x}", hashes[hashes.len() - 1].1);
        report("  the run", &m.stats, seconds);
        good &= v.good(if words.has("--picture") { record::KL_PICTURE } else { record::KL });
    }
    ends(one_hash(&hashes) && good)
}

/// Runs `tokens` a step of the plan at a time, `look` behind each.
fn stepped(m: &mut Nemo, tokens: &[u32], look: &mut dyn FnMut(&Shape, &Plan, usize, &mut dyn Exec)) -> io::Result<()> {
    let plan = prepared(m, tokens)?;
    for at in 0..plan.steps.len() {
        let (exec, mut side) = m.sides(Kind::Piece);
        exec.step(&plan, at, &mut side)?;
        look(&m.shape, &plan, at, &mut *m.exec);
    }
    m.stands(tokens.len(), tokens.len());
    Ok(())
}

/// The plan of a run of `tokens` from the text's end on, whose logits nobody reads, its embedding in place.
fn prepared(m: &mut Nemo, tokens: &[u32]) -> io::Result<Plan> {
    let count = tokens.len();
    m.takes(tokens)?;
    m.embedded(tokens)?;
    m.routed.clear();
    m.routed.resize(count * m.shape.stages.len() * m.shape.moe.used, 0);
    m.z.clear();
    Ok(plan::plan(&m.shape, &m.sizes, &m.kernels, Run { pos: m.pos, count, copy: m.copy, logits: Rows::None }))
}

fn against(words: &Words) -> io::Result<()> {
    let parts = Parts::read(words.path(3, "the reference's file of inner tensors")?)?;
    let count = parts.tokens.len();
    let mut m = words.open(count, count, false, words.count("--top-k")?, words.has("--twin"))?;
    if m.shape.attention.top.min(count) != parts.top.min(count) {
        return Err(wrong(format!("the reference's indexer kept {} positions, the engine's {}: --top-k {}", parts.top, m.shape.attention.top, parts.top)));
    }
    let (ctx, mut held, mut bytes) = (m.sizes.ctx, Held::against(&parts), vec![]);
    let t0 = Instant::now();
    stepped(&mut m, &parts.tokens, &mut |shape, plan, at, exec| {
        for inner in record::inner(shape, ctx, plan, at) {
            if held.asks(&inner.name) {
                exec.read(&inner.from, &mut bytes);
                held.hold(&inner, &bytes);
            }
        }
    })?;
    println!("{count} tokens, a step at a time in {:.1} s, against the numbers inside the reference; the limit is {INSIDE:.0e}:", t0.elapsed().as_secs_f64());
    let (lines, good) = held.lines();
    lines.iter().for_each(|line| println!("  {line}"));
    ends(good)
}

/// One number for all that a text of `m` leaves behind it: these logits, the state and windows it ends in, and its keys, values
/// and the indexer's keys. A drafting head's own are left out: the number is that of a load without one.
fn text_hash(m: &mut Nemo, logits: &[f32]) -> u64 {
    let (mut state, mut keys) = (vec![], vec![]);
    let blocks = m.shape.blocks.len() as u8;
    let own = |of: Vec<Slice>| of.into_iter().filter(|s| !matches!(s.buf, Buf::Before) && !matches!(s.buf, Buf::K(b) | Buf::Values(b) | Buf::I(b) if b >= blocks)).collect::<Vec<_>>();
    m.exec.read(&own(m.carried(m.copy)), &mut state);
    m.exec.read(&own(m.filed(0..m.pos)), &mut keys);
    record::hash(logits, &[f32s(&state), f32s(&keys)].concat())
}

fn trace(words: &Words) -> io::Result<()> {
    let (tokens, want) = (words.tokens(3)?, Trace::read(words.path(4, "the reference's picks")?)?);
    let batch = words.count("--batch")?.unwrap_or(RUN);
    if want.tokens < tokens.len() {
        return Err(wrong(format!("{} tokens, and the picks of {}", tokens.len(), want.tokens)));
    }
    let mut m = words.open(tokens.len(), batch.min(tokens.len()), false, words.count("--top-k")?, words.has("--twin"))?;
    let batch = batch.min(m.sizes.long); // the picks of a run at a time
    let (stages, used, experts) = (m.shape.stages.len(), m.shape.moe.used, m.shape.moe.experts as u32);
    if (want.layers, want.used, want.experts) != (stages, used, experts as usize) {
        return Err(wrong("the picks are of a model of another shape"));
    }
    let (t0, mut parted, mut turned, mut logits) = (Instant::now(), 0, 0, vec![]);
    for (i, piece) in tokens.chunks(batch).enumerate() {
        logits = m.batch(piece, if i * batch + piece.len() == tokens.len() { Rows::Last } else { Rows::None })?;
        let theirs: Vec<u32> = (0..piece.len() * stages).flat_map(|at| want.ids(i * batch + at / stages, at % stages)).map(|id| id % experts).collect();
        // Every choice that differs is told: each has to be explained.
        for at in 0..piece.len() * stages {
            let (p, more, first) = record::picks_apart(&theirs[at * used..][..used], &m.routed[at * used..][..used], 1, used);
            (parted, turned) = (parted + p, turned + more);
            if let Some((_, _, lab, own)) = first {
                println!("  token {}, stage {} (block {}): the reference's {lab:?}, the engine's {own:?}", i * batch + at / stages, at % stages, m.shape.stages[at % stages]);
            }
        }
    }
    let (seconds, all) = (t0.elapsed().as_secs_f64(), tokens.len() * stages);
    println!("{} tokens in runs of up to {batch} in {seconds:.1} s", tokens.len());
    println!("routing: {} of {all} choices are the same, {turned} of them in another order", all - parted);
    println!("the text behind {} positions hashes to {:016x}", tokens.len(), text_hash(&mut m, &logits));
    report("the run", &m.stats, seconds);
    ends(parted * PICKS.1 <= PICKS.0 * all)
}

fn check(words: &Words) -> io::Result<()> {
    let (model, path) = (words.path(1, "a model")?, words.path(2, "one expert's input and output")?);
    let g = crate::sources::read_model(model)?;
    let shape = Shape::of(&g).map_err(wrong)?;
    let (m, file) = (shape.moe, std::fs::read(path)?);
    if file.len() != 8 + 8 * m.latent {
        return Err(wrong(format!("{} does not hold one input and one output of {} numbers", path.display(), m.latent)));
    }
    let [block, expert] = [0, 4].map(|at| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()));
    let stage = shape.stages.iter().position(|&b| b as u32 == block).filter(|_| (expert as usize) < m.experts).ok_or_else(|| wrong(format!("block {block} has no expert {expert}")))?;
    let (z, want) = (f32s(&file[8..][..4 * m.latent]), f32s(&file[8 + 4 * m.latent..]));
    let t0 = Instant::now();
    let mut store = Store::open_as(shape.experts(&g), 256 << 20, None)?;
    let id = (stage * m.experts) as u32 + expert;
    store.get(&[id])?;
    let part = |part: usize| super::hand::matrix(&store, &m, id, part, store.matrix(id, part));
    let job = Job { up: part(UP), down: Down::ByRows(part(DOWN)), from: &[0], to: &[0] };
    let mut got = vec![0f32; m.latent];
    lanes::experts(&[job], &z, &mut got, &mut Default::default()).map_err(|_| wrong("the expert has a block that none may have"))?;
    let mut off = Off::default();
    off.add(&want, &got);
    println!("block {block}, expert {expert}: off by {:.1e} from the reference; off the drive and computed in {:.2} s", off.share(), t0.elapsed().as_secs_f64());
    ends(off.share() <= INSIDE)
}

/// The lengths of runs that a text is cut into, each in turn.
fn ways(words: &Words) -> io::Result<Vec<usize>> {
    let way = |w: &str| w.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| wrong(format!("--ways has {w}: it takes whole numbers of 1 or more")));
    words.word("--ways")?.unwrap_or("1").split(',').map(way).collect()
}

/// The text read up to each place of the reference's, and there its drafts made once more, each behind the reference's own one before.
fn drafting(words: &Words) -> io::Result<()> {
    let want = Drafts::read(words.path(3, "the reference's file of drafts")?)?;
    let ways = ways(words)?;
    let last = want.places[want.places.len() - 1];
    let mut m = words.open(last + want.depth, ways.iter().copied().max().unwrap_or(1).min(last.max(1)), false, words.count("--top-k")?, words.has("--twin"))?;
    let width = m.shape.width;
    if want.list != m.sizes.list || want.made[0].o.len() != width {
        return Err(wrong(format!("the reference drafted among {} tokens from {} numbers", want.list, want.made[0].o.len())));
    }
    let (mut good, mut hashes, mut bytes) = (true, vec![], vec![]);
    for way in ways {
        m.rewind(0);
        let (mut stood, mut all, mut one, mut os) = (Off::default(), Off::default(), (0f64, 0, 0), vec![]);
        let (mut parted, mut turned, mut same, mut share) = (0, 0, vec![0; want.depth], 0f64);
        for (i, &place) in want.places.iter().enumerate() {
            for piece in want.tokens[m.pos()..place].chunks(way) {
                m.batch(piece, Rows::None)?;
            }
            let row = |m: &mut Nemo, row: usize, bytes: &mut Vec<u8>| {
                m.exec.read(&[Slice { buf: Buf::Before, at: (4 * row * width) as u64, bytes: 4 * width as u64 }], bytes);
                f32s(bytes)
            };
            let copy = m.copy;
            stood.add(&want.before[i * width..][..width], &row(&mut m, copy, &mut bytes));
            let mut token = want.tokens[place];
            for (nth, want) in want.made[i * want.depth..][..want.depth].iter().enumerate() {
                let draft = m.draft(token, nth)?;
                let (o, mut own) = (row(&mut m, OWN[nth % 2], &mut bytes), Off::default());
                own.add(&want.o, &o);
                all.add(&want.o, &o);
                if own.share() > one.0 {
                    one = (own.share(), place, nth);
                }
                os.extend(o);
                let picked = &m.head.as_ref().expect("it drafts").picked;
                let picks: Vec<u32> = picked[picked.len() - want.picks.len()..].iter().map(|id| id % m.shape.moe.experts as u32).collect();
                let (p, t, first) = record::picks_apart(&want.picks, &picks, 1, picks.len());
                (parted, turned) = (parted + p, turned + t);
                if let Some((_, _, lab, own)) = first {
                    println!("  position {place}, draft {nth}: the reference's experts {lab:?}, the engine's {own:?}");
                }
                if draft.token == want.token {
                    same[nth] += 1;
                    share = share.max((draft.share / want.share as f64).ln().abs());
                } else {
                    println!("  position {place}, draft {nth}: the reference's {}, {:.1e} ahead of its second, the engine's {}", want.token, want.ahead, draft.token);
                }
                token = want.token;
            }
        }
        let (steps, kept) = (want.made.len(), same.iter().sum::<usize>());
        println!("{} places of a text of {} tokens, runs of up to {way}, {} drafts at each:", want.places.len(), last + 1, want.depth);
        println!("  picks: {} of {steps} are the same, {turned} of them in another order", steps - parted);
        println!("  what the model left before them: off by {:.1e}", stood.share());
        println!("  what the output matrix read of the head: off by {:.1e}, one draft by at most {:.1e} (position {}, draft {})", all.share(), one.0, one.1, one.2);
        println!("  drafts: {kept} of {steps} are the same, by depth {same:?} of {}; their shares within {share:.1e} of the reference's", want.places.len());
        hashes.push((way, record::hash(&os, &[])));
        println!("  they hash to {:016x}", hashes[hashes.len() - 1].1);
        let s = std::mem::take(&mut m.head.as_mut().expect("it drafts").stats);
        println!("  a step took {:.2} ms, of which the CPU's experts {:.2} and the drive {:.2}; VRAM {}, RAM {}, SSD {} of its picks", 1e3 * (s.gpu + s.ssd + s.cpu_experts) / s.tokens as f64, 1e3 * s.cpu_experts / s.tokens as f64, 1e3 * s.ssd / s.tokens as f64, s.from_vram, s.from_ram, s.from_ssd);
        good &= parted == 0 && all.share() <= INSIDE && 100 * kept >= 99 * steps;
    }
    ends(one_hash(&hashes) && good)
}

// ---- against itself
/// `--at N` tokens read and kept to go back to, the rest written one by one; then back and the rest once more; then on from
/// every place inside a short run; then the whole from the text's beginning in pieces: the logits behind every token of the rest have
/// the same bits.
fn back(words: &Words) -> io::Result<()> {
    let (tokens, batch) = (words.tokens(3)?, words.count("--batch")?.unwrap_or(RUN));
    let at = words.count("--at")?.filter(|&at| at < tokens.len()).ok_or_else(|| wrong(format!("--at needs a position before the text's end, {}", tokens.len())))?;
    let mut m = words.open(tokens.len(), batch.min(tokens.len()), false, words.count("--top-k")?, words.has("--twin"))?;
    let (rest, vocab, t0) = (&tokens[at..], m.shape.vocab, Instant::now());
    m.batch(&tokens[..at], Rows::None)?;
    m.pin(Stay::Start);
    let written = |m: &mut Nemo, tokens: &[u32]| -> io::Result<Vec<f32>> { Ok(tokens.iter().map(|&t| m.step(t).map(<[f32]>::to_vec)).collect::<io::Result<Vec<_>>>()?.concat()) };
    let first = written(&mut m, rest)?;
    let same = |other: &[f32]| first.chunks_exact(vocab).zip(other.chunks_exact(vocab)).filter(|(a, b)| a.iter().zip(*b).all(|(a, b)| a.to_bits() == b.to_bits())).count();
    let mut good = true;
    let mut say = |what: String, other: &[f32]| {
        println!("{what}: the same bits at {} of {} rows", same(other), rest.len());
        good &= same(other) == rest.len();
    };

    let to = m.rewind(at);
    m.batch(&tokens[to..at], Rows::None)?;
    let again = written(&mut m, rest)?;
    say(format!("back to position {to}, and {} tokens written once more", rest.len()), &again);

    // One token back is another copy of the state.
    let to = m.rewind(tokens.len() - 1);
    let last = written(&mut m, &tokens[to..])?;
    let mut end = first.clone();
    end[(to - at) * vocab..].copy_from_slice(&last);
    say(format!("back from the end to position {to}"), &end);

    // A run so short leaves the state behind each of its positions.
    let begins = tokens.len() - rest.len().min(COPIES - 1);
    m.rewind(begins);
    m.batch(&tokens[m.pos()..begins], Rows::None)?;
    m.pin(Stay::Start);
    let mut end = first.clone();
    for place in begins + 1..tokens.len() {
        m.rewind(begins);
        m.batch(&tokens[begins..], Rows::None)?;
        if m.rewind(place) != place {
            return Err(io::Error::other(format!("no way back to position {place}, inside the last run")));
        }
        end[(place - at) * vocab..].copy_from_slice(&written(&mut m, &tokens[place..])?);
        if same(&end) < rest.len() {
            break;
        }
    }
    say(format!("back to every place inside a run of {}", tokens.len() - begins), &end);

    m.rewind(0);
    m.batch(&tokens[..at], Rows::None)?;
    let whole = m.batch(rest, Rows::All)?;
    say(format!("from the beginning, in pieces of up to {batch}"), &whole);
    println!("{} tokens, {} of them in each way, in {:.1} s", tokens.len(), rest.len(), t0.elapsed().as_secs_f64());
    ends(good)
}

/// The first tokens of a text, so many for each of `--ways`, read from their beginning again and again, `--times` rounds in one load, and
/// `--write` tokens written behind each, the most likely ones. Between two readings of one the experts have come and gone and the memory held
/// other texts, and every other time it is cut in two, at another place each time: its logits, its state and keys, and the logits behind
/// what is written have the same bits.
fn again(words: &Words) -> io::Result<()> {
    let (tokens, ways) = (words.tokens(3)?, words.ways("300,1100,2500")?);
    let (times, write) = (words.count("--times")?.unwrap_or(8), words.count("--write")?.unwrap_or(16));
    let prompts: Vec<&[u32]> = ways.iter().map(|&way| &tokens[..way.min(tokens.len())]).collect();
    let ctx = prompts.iter().map(|p| p.len() + write).max().unwrap_or(0).max(words.count("--ctx")?.unwrap_or(0));
    let mut m = words.open(ctx, words.count("--batch")?.unwrap_or(RUN), false, None, words.has("--twin"))?;
    let (mut found, t0) = (vec![vec![]; prompts.len()], Instant::now());
    for time in 0..times {
        for (prompt, found) in prompts.iter().zip(&mut found) {
            m.rewind(0);
            let (begins, rest) = prompt.split_at(if time % 2 == 1 { time * 1_103 % prompt.len() } else { 0 });
            if !begins.is_empty() {
                m.batch(begins, Rows::None)?;
            }
            let logits = m.batch(rest, Rows::Last)?;
            let read = text_hash(&mut m, &logits);
            let mut sampler = crate::sampling::Sampler::new(None, None, None, 1);
            let (mut token, mut written, mut behind) = (sampler.pick(&logits), 0, 0u64);
            while written < write {
                m.write(token, &mut |row| {
                    written += 1;
                    behind = (behind ^ record::hash(row.logits, &[])).wrapping_mul(0x100_0000_01b3);
                    token = sampler.pick_row(row).0;
                    (token, written < write)
                })?;
            }
            found.push([read, behind]);
        }
    }
    let (mut good, mut all) = (true, 0u64);
    for (prompt, found) in prompts.iter().zip(&found) {
        all = found[0].iter().fold(all, |all, hash| (all ^ hash).wrapping_mul(0x100_0000_01b3));
        let same = |i: usize| found.iter().filter(|f| f[i] == found[0][i]).count();
        println!("{} tokens read {times} times: {} with the first one's bits, {:016x}, and {} with the bits of its {write} written behind it", prompt.len(), same(0), found[0][0], same(1));
        good &= same(0) == times && same(1) == times;
        if same(0) < times || same(1) < times {
            println!("  NOT ONE HASH: {}", found.iter().map(|f| format!("{:08x} {:08x}", f[0] >> 32, f[1] >> 32)).collect::<Vec<_>>().join(", "));
        }
    }
    println!("{} readings in {:.1} s, {}; the first ones together hash to {all:016x}", times * prompts.len(), t0.elapsed().as_secs_f64(), if good { "each with its first one's bits" } else { "NOT ALL with the same bits" });
    ends(good)
}

fn in_lockstep(words: &Words) -> io::Result<()> {
    let (tokens, batch) = (words.tokens(3)?, words.count("--batch")?.unwrap_or(16));
    let rows = batch.min(tokens.len());
    let top = words.count("--top-k")?;
    let mut card = words.open(tokens.len(), rows, false, top, false)?;
    let mut twin = words.open(tokens.len(), rows, false, top, true)?;
    if card.sizes != twin.sizes || card.slot != twin.slot {
        return Err(wrong(format!("the card holds {} experts and the twin {}: --vram-gb has to be what both have room for", card.in_vram(), twin.in_vram())));
    }
    let t0 = Instant::now();
    for piece in tokens.chunks(batch) {
        let at = card.pos;
        let plan = prepared(&mut card, piece)?;
        prepared(&mut twin, piece)?;
        let kernels = std::mem::take(&mut card.kernels);
        let (exec, mut side) = card.sides(Kind::Piece);
        let parted = lockstep(&plan, &kernels, [exec, &mut *twin.exec], &mut side)?;
        card.kernels = kernels;
        if let Some(parted) = parted {
            println!("positions {at} to {}: the card, then its twin: {parted}", at + piece.len() - 1);
            return ends(false);
        }
        card.stands(piece.len(), piece.len());
        twin.stands(piece.len(), piece.len());
    }
    println!("{} tokens in runs of up to {batch}: the card has its twin's bits behind every step, in {:.1} s", tokens.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

// ---- writing
fn run(words: &Words) -> io::Result<()> {
    let prompt = record::tokens(words.path(3, "a file of tokens")?)?;
    let (count, batch) = (words.count("--tokens")?.unwrap_or(100), words.count("--batch")?.unwrap_or(RUN));
    let ctx = (prompt.len() + count).max(words.count("--ctx")?.unwrap_or(0));
    let mut sampler = crate::sampling::Sampler::new(words.number("--temperature")?, words.number("--top-p")?, words.count("--top-k")?, words.count("--seed")?.map_or(1, |s| s as u64))
        .with_min_p(words.number("--min-p")?.unwrap_or(0.0));
    let mut m = words.open(ctx, batch, false, None, words.has("--twin"))?;
    pictured(words, &mut m, &prompt)?;
    let t0 = Instant::now();
    let logits = m.batch(&prompt, Rows::Last)?;
    let (read_s, read) = (t0.elapsed().as_secs_f64(), std::mem::take(&mut m.stats));
    let (t0, mut written) = (Instant::now(), vec![]);
    let (mut token, mut hash) = (sampler.pick(&logits), words.has("--hash").then_some(0u64));
    while written.len() < count {
        m.write(token, &mut |row| {
            written.push(token);
            hash = hash.map(|h| (h ^ record::hash(row.logits, &[])).wrapping_mul(0x100_0000_01b3));
            token = sampler.pick_row(row).0;
            (token, written.len() < count)
        })?;
    }
    let seconds = t0.elapsed().as_secs_f64();
    let vocab = gguf::read(words.path(1, "a model")?)?.tokens;
    if !vocab.is_empty() {
        println!("--- prompt\n{}\n--- written\n{}\n---", gguf::text(&vocab, &prompt), gguf::text(&vocab, &written));
    }
    println!("written: {written:?}");
    // The app's benchmark reads these two and the lines under them (app/bench/lines.mjs).
    report(&format!("prompt, in batches of up to {}", m.sizes.long), &read, read_s);
    report("written", &m.stats, seconds);
    let d = m.drafted;
    if m.lookup.is_some() || m.has_head() {
        let [copied, stood] = m.lookup.as_ref().map_or([0; 2], |lookup| [lookup.counts[2], lookup.counts[3]]);
        println!("  {} passes, {:.2} tokens a pass; {} drafts made, {} kept; of these {copied} copied from the context, {stood} kept", d.passes, count as f64 / d.passes.max(1) as f64, d.made, d.kept);
    }
    if let Some(s) = m.head.as_ref().map(|head| &head.stats).filter(|s| s.tokens > 0) {
        let each = |seconds: f64| 1e3 * seconds / s.tokens as f64;
        println!("  {} steps of the drafting head, {:.2} ms each: GPU and hand-offs {:.2}, SSD {:.2}, CPU experts {:.2}; VRAM {}, RAM {}, SSD {} of its picks", s.tokens, each(s.gpu + s.ssd + s.cpu_experts), each(s.gpu), each(s.ssd), each(s.cpu_experts), s.from_vram, s.from_ram, s.from_ssd);
    }
    if let Some(hash) = hash {
        println!("  the logits behind the {count} tokens hash to {hash:016x}");
    }
    Ok(())
}

/// The tokens from `--at` on written in passes of each length, the text's own next tokens as their drafts, so that all of them stand:
/// a pass's time and whose it is. Each length after the first finds in RAM what the ones before it read.
fn passes(words: &Words) -> io::Result<()> {
    let tokens = words.tokens(3)?;
    let at = words.count("--at")?.filter(|&at| at > 0 && at + SHORT <= tokens.len()).ok_or_else(|| wrong(format!("--at needs a position with {SHORT} tokens behind it in a text of {}", tokens.len())))?;
    let ways = words.ways("1,2,3,4")?;
    if let Some(way) = ways.iter().find(|&&way| way > SHORT) {
        return Err(wrong(format!("--ways has {way}: a pass that writes has {SHORT} positions at most")));
    }
    let mut m = words.open(tokens.len().max(words.count("--ctx")?.unwrap_or(0)), words.count("--batch")?.unwrap_or(RUN), false, None, words.has("--twin"))?;
    m.batch(&tokens[..at], Rows::Last)?;
    println!("passes that write tokens {at} to {} of a text, ms each: whole (the median), the GPU and hand-offs, the drive, the CPU's experts; the picks from each", tokens.len() - 1);
    for way in ways {
        let to = m.rewind(at);
        if to < at {
            m.batch(&tokens[to..at], Rows::Last)?;
        }
        (m.stats, m.drafted) = Default::default();
        let mut each = vec![];
        for run in tokens[at..].chunks_exact(way) {
            let (began, mut next) = (Instant::now(), run[1..].iter());
            m.check(run, &mut |row| {
                std::hint::black_box(row.most_likely());
                next.next().map_or((0, false), |&token| (token, true))
            })?;
            each.push(1e3 * began.elapsed().as_secs_f64());
        }
        let (n, s) = (each.len() as f64, &m.stats);
        let (whole, of) = (each.iter().sum::<f64>() / n, |seconds: f64| 1e3 * seconds / n);
        each.sort_by(f64::total_cmp);
        let share = |picks: usize| 100.0 * picks as f64 / (s.from_vram + s.from_ram + s.from_ssd).max(1) as f64;
        println!("  {way} positions, {n} passes: {whole:.2} ({:.2}), {:.2}, {:.2}, {:.2}; {:.1}% VRAM, {:.1}% RAM, {:.1}% drive; {} experts moved; {:.1} tok/s", each[each.len() / 2], of(s.gpu), of(s.ssd), of(s.cpu_experts), share(s.from_vram), share(s.from_ram), share(s.from_ssd), s.moves, 1e3 * way as f64 / whole);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tiny;
    use super::*;
    use crate::sources::testfile::dir;

    fn words(line: &str) -> Vec<String> {
        line.split(' ').map(String::from).collect()
    }

    #[test]
    fn on_a_small_model() {
        let dir = dir("nemo-commands");
        let (model, warm, text, picks) = (dir.join("small.gguf"), dir.join("warm.bin"), dir.join("text.bin"), dir.join("picks.bin"));
        tiny::write(&model, 6, 5);
        Trace::write(&warm, 3, 3, 12, &(0..36).map(|i| (i * 4 % 12 + i / 9) as u8).collect::<Vec<_>>()).unwrap();
        let tokens: Vec<u32> = (0..70u32).map(|i| i * i * 7 % 61).collect();
        std::fs::write(&text, tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let line = |word: &str, rest: &str| words(&format!("{word}|{}|{}|{}|{rest}|--twin|--vram-gb|0.001|--ram-gb|0.004", model.display(), warm.display(), text.display()).replace('|', " "));
        // Paths of a test's folder have no spaces.
        assert!(!model.display().to_string().contains(' '), "{}", model.display());

        // A run a step at a time leaves what a run at once leaves: the picks, and the logits of the token behind it.
        let own = line("verify", "--still");
        let open = || Words(&own).open(80, 70, true, None, true).unwrap();
        let (mut once, mut steps, mut seen) = (open(), open(), 0);
        once.batch(&tokens, Rows::None).unwrap();
        stepped(&mut steps, &tokens, &mut |_, _, _, _| seen += 1).unwrap();
        assert!(seen > 100 && once.routed == steps.routed);
        let mut ran = Ran::default();
        kept(&mut once, 70, &mut ran);
        assert_eq!((ran.x.len(), ran.r.len(), ran.z.len(), ran.picks.len()), (70 * 7 * 256, 70 * 3 * 256, 70 * 3 * 256, 70 * 9));
        let (a, b) = (once.step(3).unwrap(), steps.step(3).unwrap());
        assert!(a.iter().any(|v| *v != 0.0) && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        // The same numbers kept for a check, however the text is cut.
        once.rewind(0);
        let mut cut = Ran::default();
        for piece in tokens.chunks(9) {
            once.batch(piece, Rows::All).unwrap();
            kept(&mut once, piece.len(), &mut cut);
        }
        assert!(cut.x == ran.x && cut.r == ran.r && cut.z == ran.z && cut.picks == ran.picks && ran.z.iter().any(|v| *v != 0.0));

        command(&line("back", "--at 40 --batch 33")).unwrap();
        command(&line("again", "--ways 9,70,33 --times 3 --write 5")).unwrap();
        command(&line("run", "--tokens 3 --hash")).unwrap();
        command(&line("run", "--tokens 3 --temperature 1 --min-p 0.005 --seed 2")).unwrap();
        command(&line("passes", "--at 40 --ways 4,1")).unwrap();
        assert!(command(&line("passes", "--at 40 --ways 5")).unwrap_err().to_string().contains("4 positions at most"));
        assert!(command(&line("passes", "--at 67 --ways 4")).unwrap_err().to_string().contains("with 4 tokens behind it"));
        let mut routing: Vec<u8> = ran.picks.iter().map(|&e| e as u8).collect();
        let trace = |rest: &str| command(&line("trace", &format!("{} {rest}", picks.display())));
        Trace::write(&picks, 3, 3, 12, &routing).unwrap();
        trace("--batch 32").unwrap();
        let of = 9 * 50 + 3; // a token's second stage
        routing[of] = (0..12).find(|e| !routing[of..of + 3].contains(e)).unwrap();
        Trace::write(&picks, 3, 3, 12, &routing).unwrap();
        assert_eq!(trace("--batch 32").unwrap_err().to_string(), "outside the limits");
        trace("--tokens 50").unwrap();
    }

    /// A long run a step at a time leaves what one at once leaves, on the twin and, where there is one, on the card beside it.
    #[test]
    fn a_long_run_in_steps() {
        let dir = dir("nemo-commands-long");
        let (model, warm, text) = (dir.join("small.gguf"), dir.join("warm.bin"), dir.join("text.bin"));
        tiny::write(&model, 6, 5);
        Trace::write(&warm, 3, 3, 12, &(0..36).map(|i| (i * 4 % 12 + i / 9) as u8).collect::<Vec<_>>()).unwrap();
        let tokens: Vec<u32> = (0..240u32).map(|i| i * i * 7 % 61).collect();
        std::fs::write(&text, tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let own = words(&format!("lockstep|{}|{}|{}|--batch|200|--vram-gb|0.001|--ram-gb|0.004", model.display(), warm.display(), text.display()).replace('|', " "));
        let open = || Words(&own).open(280, 240, false, None, true).unwrap();
        let (mut once, mut steps, mut helped) = (open(), open(), 0);
        once.batch(&tokens, Rows::None).unwrap();
        stepped(&mut steps, &tokens, &mut |_, plan, at, _| helped += matches!(plan.steps[at], plan::Step::Helped(_)) as usize).unwrap();
        assert!(helped == 3 && once.routed == steps.routed);
        let (a, b) = (once.step(3).unwrap(), steps.step(3).unwrap());
        assert!(a.iter().any(|v| *v != 0.0) && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        if crate::gpu::Gpu::of_a_test().is_some() {
            command(&own).unwrap();
        }
    }

    #[test]
    fn ways_with_other_bits_are_no_pass() {
        assert!(one_hash(&[(1, 7), (16, 7), (46, 7)]) && one_hash(&[(1, 7)]));
        assert!(!one_hash(&[(1, 7), (16, 7), (46, 8)]) && !one_hash(&[(1, 8), (16, 7), (46, 7)]));
    }

    #[test]
    fn a_wrong_word_is_named() {
        for (line, said) in [
            ("back m w t --at", "--at needs a value after it"),
            ("back m w t --at 0", "--at is 0: it takes a whole number of 1 or more"),
            ("back m w t --at x", "--at is x"),
        ] {
            assert!(Words(&words(line)).count("--at").unwrap_err().to_string().starts_with(said), "{line}");
        }
        assert!(command(&words("verify m w --twin")).unwrap_err().to_string().contains("verify needs the reference's check file"));
        assert!(command(&words("check m")).unwrap_err().to_string().contains("check needs one expert's input and output"));
    }
}
