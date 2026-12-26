//! The drafting head beside a small model: its drafts are the formulas', it leaves the model's text as it is, and what it files does not
//! depend on the runs, on going back, or on where an expert lies.

use super::*;
use crate::nemo::draft::{FURTHER, SURE};
use crate::nemo::head::Draft;
use crate::nemo::lockstep::lockstep;
use crate::nemo::plan::{self, Run};
use crate::nemo_kernels::carry::OWN;

/// The head's stage and block of a small model.
const STAGE: usize = 3;
const BLOCK: u8 = 7;

pub(super) struct Pair {
    pub(super) small: Small,
    pub(super) head: PathBuf,
}

impl Pair {
    pub(super) fn new(name: &str, top: usize) -> Pair {
        let small = Small::new(name, top);
        let head = small.path.with_file_name("head.gguf");
        tiny::write_head(&head, VOCAB as u64, top, 5);
        Pair { small, head }
    }

    /// `how`, with so many slots a stage of four.
    pub(super) fn how(&self, slots: usize, places: usize) -> Opening {
        Opening { vram: (4 * slots * EXPERT) as f64 / 1e9 + 1e-9, head: Some(self.head.clone()), ..how(slots, places) }
    }
}

fn floats(nemo: &mut Nemo, slice: Slice) -> Vec<f32> {
    let mut bytes = vec![];
    nemo.exec.read(&[slice], &mut bytes);
    gguf::f32s(&bytes)
}

/// A row of `Buf::Before`.
fn before(nemo: &mut Nemo, copy: usize) -> Vec<f32> {
    floats(nemo, Slice { buf: Buf::Before, at: 1024 * copy as u64, bytes: 1024 })
}

/// What the head has filed of the text's positions, and what stands before the next.
pub(super) fn filed(nemo: &mut Nemo) -> Vec<u32> {
    let (pos, copy) = (nemo.pos() as u64, nemo.copy);
    let mut all = vec![];
    if pos > 0 {
        for buf in [Buf::K(BLOCK), Buf::Values(BLOCK), Buf::I(BLOCK)] {
            all.extend(bits(&floats(nemo, Slice { buf, at: 0, bytes: 4 * 32 * pos })));
        }
    }
    all.extend(bits(&before(nemo, copy)));
    all
}

/// Four drafts behind the text, whose next token is `token`, and the vectors that they came of.
pub(super) fn drafts(nemo: &mut Nemo, token: u32) -> (Vec<Draft>, Vec<u32>) {
    let (mut token, mut made, mut os) = (token, vec![], vec![]);
    for nth in 0..4.min(nemo.sizes.ctx - nemo.pos()) {
        let draft = nemo.draft(token, nth).unwrap();
        os.extend(bits(&before(nemo, OWN[nth % 2])));
        made.push(draft);
        token = draft.token;
    }
    (made, os)
}

/// The head's formulas in 64 bits on its file's weights, written from the model's description.
struct Formulas {
    file: Vec<u8>,
    g: gguf::Gguf,
    top: usize,
    /// Keys, values and indexer keys by position.
    filed: Vec<[Vec<f64>; 3]>,
}

impl Formulas {
    fn new(pair: &Pair, top: usize) -> Formulas {
        Formulas { file: std::fs::read(&pair.head).unwrap(), g: gguf::read(&pair.head).unwrap(), top, filed: vec![] }
    }

    fn tensor(&self, name: &str) -> Vec<f64> {
        let t = &self.g.tensors[&if name.contains("embd") || name.starts_with("output.") { name.to_string() } else { format!("blk.7.{name}") }];
        let bytes = &self.file[t.offset as usize..][..t.bytes()];
        match t.typ {
            gguf::F32 => gguf::f32s(bytes).into_iter().map(f64::from).collect(),
            gguf::Q8_0 => crate::cpu::q8_row(bytes).into_iter().map(f64::from).collect(),
            _ => {
                let level = |code: u8| [0., 1., 2., 3., 4., 6., 8., 12.][code as usize & 7] * if code & 8 == 0 { 1. } else { -1. };
                let block = |b: &[u8]| (0..32).map(|i| level(b[1 + i % 16] >> (4 * (i / 16)) & 15) * 2f64.powi(b[0] as i32 - 128)).collect::<Vec<f64>>();
                bytes.chunks(17).flat_map(block).collect()
            }
        }
    }

    /// The matrix times x, its rows as long as x is.
    fn times(&self, name: &str, x: &[f64]) -> Vec<f64> {
        self.tensor(name).chunks(x.len()).map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum()).collect()
    }

    fn rms(&self, x: &[f64], norm: &str) -> Vec<f64> {
        let scale = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
        x.iter().zip(self.tensor(norm)).map(|(v, w)| v / scale * w).collect()
    }

    fn layer_norm(&self, x: &[f64], name: &str) -> Vec<f64> {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let scale = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
        x.iter().zip(self.tensor(&format!("{name}.weight"))).zip(self.tensor(&format!("{name}.bias"))).map(|((v, w), b)| (v - mean) / scale * w + b).collect()
    }

    /// o for a token at the position behind those filed, whose own entry it files; and the experts picked.
    fn step(&mut self, token: u32, before: &[f64]) -> (Vec<f64>, Vec<u32>) {
        let phi = |v: Vec<f64>| v.into_iter().map(|v| (16.0 * (v / 16.0).tanh()).max(0.0).powi(2)).collect::<Vec<f64>>();
        let embedding = self.tensor("token_embd.weight")[256 * token as usize..][..256].to_vec();
        let joined = [self.rms(&embedding, "nextn.enorm.weight"), self.rms(before, "nextn.hnorm.weight")].concat();
        let x = self.times("nextn.eh_proj.weight", &joined);
        let n = self.rms(&x, "attn_norm.weight");
        let i = self.layer_norm(&self.times("indexer.attn_k.weight", &n), "indexer.k_norm");
        self.filed.push([self.times("attn_k.weight", &n), self.times("attn_v.weight", &n), i]);
        // The positions read: those of the greatest scores, of equal ones the earlier.
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut seen: Vec<usize> = (0..self.filed.len()).collect();
        if seen.len() > self.top {
            let queries = self.times("indexer.attn_q_b.weight", &self.layer_norm(&n, "indexer.q_norm"));
            let weights = self.times("indexer.proj.weight", &n);
            // Both zeros are one score.
            let score = |f: &[Vec<f64>; 3]| queries.chunks(32).zip(&weights).map(|(q, w)| dot(q, &f[2]).max(0.0) * w / 8.0).sum::<f64>() + 0.0;
            let scores: Vec<f64> = self.filed.iter().map(score).collect();
            seen.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            seen.truncate(self.top);
        }
        let queries = self.times("attn_q.weight", &n);
        let read = |q: &[f64]| {
            let z: Vec<f64> = seen.iter().map(|&p| dot(q, &self.filed[p][0]) / 32f64.sqrt()).collect();
            let most = z.iter().copied().fold(f64::MIN, f64::max);
            let e: Vec<f64> = z.iter().map(|z| (z - most).exp()).collect();
            let all: f64 = e.iter().sum();
            (0..32).map(|k| seen.iter().zip(&e).map(|(&p, e)| e / all * self.filed[p][1][k]).sum::<f64>()).collect::<Vec<f64>>()
        };
        let attended: Vec<f64> = queries.chunks(32).flat_map(read).collect();
        let r: Vec<f64> = x.iter().zip(self.times("attn_output.weight", &attended)).map(|(x, u)| x + u).collect();
        let (y, z) = (self.rms(&r, "ffn_norm.weight"), self.rms(&x, "ffn_pre_exp_norm.weight"));
        let p: Vec<f64> = self.times("ffn_gate_inp.weight", &z).into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        let bias = self.tensor("exp_probs_b.bias");
        let mut picks: Vec<usize> = (0..12).collect();
        picks.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
        picks.truncate(3);
        let (all, latent) = (picks.iter().map(|&e| p[e]).sum::<f64>(), self.times("ffn_latent_down.weight", &z));
        let (up, down) = (self.tensor("ffn_up_exps.weight"), self.tensor("ffn_down_exps.weight"));
        let through = |m: &[f64], x: &[f64]| m.chunks(256).map(|row| dot(row, x)).collect::<Vec<f64>>();
        let mut sum = vec![0.0; 256];
        for &e in &picks {
            let out = through(&down[e * 65_536..][..65_536], &phi(through(&up[e * 65_536..][..65_536], &latent)));
            sum.iter_mut().zip(out).for_each(|(s, o)| *s += p[e] / all * 3.16f32 as f64 * o);
        }
        let routed = self.times("ffn_latent_up.weight", &self.rms(&sum, "ffn_routed_norm.weight"));
        let shared = self.times("ffn_down_shexp.weight", &phi(self.times("ffn_up_shexp.weight", &y)));
        let o: Vec<f64> = (0..256).map(|i| r[i] + shared[i] + routed[i]).collect();
        (self.rms(&o, "nextn.shared_head_norm.weight"), picks.into_iter().map(|e| e as u32).collect())
    }
}

fn off(want: &[f64], got: &[f32]) -> f64 {
    let (d, s) = want.iter().zip(got).fold((0.0, 0.0), |(d, s), (w, &g)| (d + (w - g as f64).powi(2), s + w * w));
    (d / s).sqrt()
}

/// A text a token at a time, two drafts behind each: what stands before a position is what the model's logits came of, and with it the
/// drafts and their experts are the formulas'.
#[test]
fn drafts_by_the_formulas() {
    for top in [6, 100] {
        let pair = Pair::new(&format!("head-formulas-{top}"), top);
        let mut nemo = pair.small.open(pair.how(4, 20), (4, 8, 0));
        let mut lab = Formulas::new(&pair, top);
        let mut stands = vec![0.0; 256];
        for (at, &token) in tokens(31, 24).iter().enumerate() {
            let (o, picks) = lab.step(token, &stands);
            let draft = nemo.draft(token, 0).unwrap();
            let got = before(&mut nemo, OWN[0]);
            assert!(off(&o, &got) < 2e-5, "top {top}, position {at}: off by {:e}", off(&o, &got));
            let own = |nemo: &Nemo| nemo.head.as_ref().unwrap().picked.iter().rev().take(3).rev().map(|id| id - 36).collect::<Vec<_>>();
            assert_eq!(own(&nemo), picks, "top {top}, position {at}");
            let logits = lab.times("output.weight", &o);
            let most = (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
            assert_eq!(draft.token, most as u32);
            let mut ten: Vec<f64> = logits.iter().map(|l| (l - logits[most]).exp()).collect();
            ten.sort_by(|a, b| b.total_cmp(a));
            assert!((draft.share * ten[..10].iter().sum::<f64>() - 1.0).abs() < 1e-3);
            // The head's own o stands before a second one, whose entry the next token's takes the place of.
            let (o, picks) = lab.step(draft.token, &o);
            nemo.draft(draft.token, 1).unwrap();
            let far = off(&o, &before(&mut nemo, OWN[1]));
            assert!(far < 2e-5, "top {top}, the second behind {at}: off by {far:e}");
            assert_eq!(own(&nemo), picks);
            lab.filed.pop();
            let logits = nemo.step(token).unwrap().to_vec();
            let copy = nemo.copy;
            stands = before(&mut nemo, copy).into_iter().map(f64::from).collect();
            assert!(off(&lab.times("output.weight", &stands), &logits) < 1e-5, "what stands before position {}", at + 1);
        }
    }
}

/// Beside the first eight tokens of the vocabulary the head drafts among the twelve others that the text held last, once their rows are there,
/// three before each draft: the drafts and their shares are those of a head with every token's logits, read among these alone. The text is
/// the same.
fn among_the_texts_own(name: &str, twin: bool) {
    let pair = Pair::new(name, 6);
    let mut whole = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(Opening { list: Some([8, 12]), twin, ..pair.how(3, 9) }, (4, 8, 3));
    let (text, mut at, mut others, mut chosen) = (tokens(39, 150), 0, vec![], 0);
    for cut in [1, 2, 3, 1, 20, 1, 1, 9, 3, 30, 2].into_iter().cycle() {
        if at + cut + 4 > text.len() {
            break;
        }
        let mut token = text[at];
        for nth in 0..3 {
            let (draft, all) = (nemo.draft(token, nth).unwrap(), whole.draft(token, nth).unwrap());
            let (o, right) = (before(&mut nemo, OWN[nth % 2]), before(&mut whole, OWN[nth % 2]));
            assert_eq!(bits(&o), bits(&right), "draft {nth} at {at}");
            let logits = whole.logits(0..1).to_vec();
            let there: Vec<u32> = nemo.head.as_ref().unwrap().seen.tokens().flatten().collect();
            assert!(there.iter().all(|t| others.contains(t)) && there.len() >= others.len().min(3 * nth + 3), "{there:?} of {others:?}");
            let mut among: Vec<(f32, u32)> = (0..8).chain(there).map(|t| (logits[t as usize], t)).collect();
            among.sort_by(|a, b| b.0.total_cmp(&a.0));
            let share = 1.0 / among.iter().take(10).map(|a| (a.0 as f64 - among[0].0 as f64).exp()).sum::<f64>();
            assert!(draft.token == among[0].1 && (draft.share / share - 1.0).abs() < 1e-9, "draft {nth} at {at}: {draft:?}, not {:?}", among[0]);
            chosen += (draft.token >= 8) as usize;
            // Both go on from one token, whichever the whole vocabulary has.
            token = all.token;
        }
        let piece = &text[at..at + cut];
        assert!(read(&mut nemo, piece, cut) == read(&mut whole, piece, cut), "the text from {at}");
        for &t in piece.iter().filter(|&&t| t >= 8) {
            others.retain(|&other| other != t);
            others.push(t);
        }
        others.drain(..others.len().saturating_sub(12));
        at += cut;
    }
    assert!(chosen > 10, "{chosen}");
    // A text that stands in this one's place brings its own.
    nemo.head.as_mut().unwrap().seen.takes(&(3..64).rev().chain([30, 40]).collect::<Vec<u32>>(), &nemo.sizes);
    (0..4).for_each(|nth| _ = nemo.draft(1, nth).unwrap());
    let mut held: Vec<u32> = nemo.head.as_ref().unwrap().seen.tokens().flatten().collect();
    held.sort_unstable();
    assert_eq!(held, (8..18).chain([30, 40]).collect::<Vec<u32>>());
}

#[test]
fn drafts_among_the_texts_own_tokens() {
    among_the_texts_own("head-seen", true);
}

#[test]
fn drafts_among_the_texts_own_tokens_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        among_the_texts_own("card-head-seen", false);
    }
}

/// The model's rows of a text are those without a head, whatever is drafted between its runs; and what the head files and drafts is the
/// same for runs of every length, with experts anywhere, on the twin and on the card.
fn one_text(pair: &Pair, how: impl Fn(usize, usize) -> Opening) {
    let text = tokens(32, 92);
    let want = read(&mut pair.small.open(super::how(12, 40), (64, 64, 0)), &text, 92);
    let mut first: Option<(Vec<u32>, (Vec<Draft>, Vec<u32>))> = None;
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut kept = vec![];
    for (slots, places) in [(3, 6), (12, 60), (0, 60)] {
        // With room beside VRAM's experts every run of two positions or more is a long one.
        let mut nemo = pair.small.open(how(slots, places), (4, 8, if slots == 3 { 3 } else { 0 }));
        assert_eq!((nemo.in_vram(), (0..4).map(|s| nemo.room.all(s)).collect::<Vec<_>>()), (3 * slots, vec![(slots, true); 4]));
        for cut in [1, 2, 3, 4, 5, 6, 46] {
            nemo.rewind(0);
            let what = format!("{slots} slots, {places} places, runs of {cut}");
            for (i, piece) in text.chunks(cut).enumerate() {
                if i % 7 == 3 {
                    drafts(&mut nemo, piece[0]);
                }
                let at = nemo.pos();
                assert!(read(&mut nemo, piece, cut) == want[at * VOCAB..][..piece.len() * VOCAB], "{what}: the model's rows from {at}");
            }
            let got = (filed(&mut nemo), drafts(&mut nemo, 9));
            match &first {
                None => first = Some(got),
                Some(first) => assert!(*first == got, "{what}"),
            }
        }
        counted(&nemo);
        kept.push(nemo.stats.moves);
        placed(&mut nemo, &pair.small.path);
        in_vram(&mut nemo, &pair.head);
    }
    assert!(kept[0] > 0);
    right.batch(&text, Rows::None).unwrap();
    assert!((filed(&mut right), drafts(&mut right, 9)) == first.unwrap(), "read at once");
}

/// The head's experts in VRAM are those that the table names, and the card's table is the CPU's.
fn in_vram(nemo: &mut Nemo, path: &Path) {
    let (file, g, shape) = (std::fs::read(path).unwrap(), gguf::read(path).unwrap(), nemo.shape.clone());
    let own = nemo.slot[STAGE * 12..].to_vec();
    let mut got = vec![];
    nemo.exec.read(&[ledger::slots_of(&shape, STAGE)], &mut got);
    assert!(got == table(nemo, STAGE));
    let free = nemo.room.free(STAGE);
    let held = own.iter().filter(|&&s| s != NONE).inspect(|s| assert!(free.contains(s))).count();
    assert!(!nemo.room.all(STAGE).1 || held == free.len());
    for (e, &slot) in own.iter().enumerate().filter(|(_, slot)| **slot != NONE) {
        let want = packed(stored(&file, &g, &shape, STAGE, e));
        nemo.exec.read(&[Slice { buf: Buf::Experts(STAGE as u8), at: nemo.room.at(STAGE, slot), bytes: want.len() as u64 }], &mut got);
        assert!(got == want, "the head's expert {e}");
    }
}

#[test]
fn one_text_beside_the_head() {
    let pair = Pair::new("head-text", 6);
    one_text(&pair, |slots, places| pair.how(slots, places));
}

#[test]
fn one_text_beside_the_head_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let pair = Pair::new("card-head-text", 6);
    one_text(&pair, |slots, places| Opening { twin: false, ..pair.how(slots, places) });
}

/// Back inside the last run, to a checkpoint, to the beginning, and on with other tokens: the head has what a text has that never went
/// there. A run that fails leaves what it had.
pub(super) fn going_back(pair: &Pair, how: Opening, scratch: usize) {
    let (text, other) = (tokens(33, 80), tokens(34, 80));
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(how, (4, 8, scratch));
    let mut held = |nemo: &mut Nemo, text: &[u32], what: &str| {
        right.rewind(0);
        right.batch(text, Rows::None).unwrap();
        assert!(filed(nemo) == filed(&mut right), "{what}: what is filed");
        assert!(drafts(nemo, 5) == drafts(&mut right, 5), "{what}: the drafts");
    };
    for count in 1..=6 {
        for stand in 0..=count {
            nemo.rewind(0);
            nemo.batch(&text[..20], Rows::Last).unwrap(); // and a checkpoint
            nemo.batch(&text[20..30], Rows::None).unwrap();
            drafts(&mut nemo, 3); // what they file is nobody's
            nemo.batch(&text[30..30 + count], Rows::None).unwrap();
            let to = nemo.rewind(30 + stand);
            assert_eq!(to, if count < COPIES || stand == count { 30 + stand } else { 30 });
            let what = format!("{stand} of {count}");
            held(&mut nemo, &text[..to], &what);
            nemo.batch(&other[..3], Rows::None).unwrap();
            held(&mut nemo, &[&text[..to], &other[..3]].concat(), &what);
            assert_eq!(nemo.rewind(25), 20);
            held(&mut nemo, &text[..20], "at a checkpoint");
            read(&mut nemo, &other[..5], 1);
            held(&mut nemo, &[&text[..20], &other[..5]].concat(), "from a checkpoint");
        }
    }
    nemo.rewind(0);
    held(&mut nemo, &[], "at the beginning");
}

#[test]
fn going_back_with_the_head() {
    let pair = Pair::new("head-back", 6);
    [0, 3].into_iter().for_each(|scratch| going_back(&pair, pair.how(3, 9), scratch));
}

#[test]
fn going_back_with_the_head_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let pair = Pair::new("card-head-back", 6);
    [0, 3].into_iter().for_each(|scratch| going_back(&pair, Opening { twin: false, ..pair.how(3, 9) }, scratch));
}

/// The drive loses the head's experts for a while: a draft that needs one fails, and nothing else does.
fn a_draft_that_fails(pair: &Pair, how: Opening) {
    let text = tokens(35, 90);
    let want = read(&mut pair.small.open(super::how(12, 40), (64, 64, 0)), &text, 90);
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(how, (4, 8, 0));
    let whole = std::fs::read(&pair.head).unwrap();
    let short = gguf::read(&pair.head).unwrap().tensors["blk.7.ffn_down_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&pair.head).unwrap();
    let mut failed = 0;
    for (at, &token) in text.iter().enumerate() {
        file.set_len(short).unwrap();
        let done = nemo.draft(token, 0);
        file.seek(io::SeekFrom::Start(short)).unwrap();
        file.write_all(&whole[short as usize..]).unwrap();
        if let Err(e) = &done {
            assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{e}");
            failed += 1;
        }
        if at % 4 == 0 {
            assert!(drafts(&mut nemo, token) == drafts(&mut right, token), "position {at}, behind {done:?}");
        }
        right.step(token).unwrap();
        assert!(bits(nemo.step(token).unwrap()) == want[at * VOCAB..][..VOCAB], "position {at}");
    }
    assert!(failed > 3, "{failed}");
    counted(&nemo);
    placed(&mut nemo, &pair.small.path);
    in_vram(&mut nemo, &pair.head);
}

#[test]
fn a_draft_whose_read_fails() {
    let pair = Pair::new("head-fails", 6);
    a_draft_that_fails(&pair, pair.how(2, 6));
    if crate::gpu::Gpu::of_a_test().is_some() {
        a_draft_that_fails(&pair, Opening { twin: false, ..pair.how(2, 6) });
    }
}

/// A reply written in passes whose drafts are the head's, or the context's where it has a copy: as many as its rule allows, and the bits of
/// a token at a time. Each pass says the head's own likeliest tokens up to the first, second or third of them, or none.
pub(super) fn the_heads_drafts_are_written(pair: &Pair, how: Opening, copies: bool) {
    let how = Opening { ctx: 200, rows: 64, logits: 4, ..how };
    let prompt = tokens(41, 50);
    let [mut nemo, mut one] = [(); 2].map(|_| pair.small.open(how.clone(), (4, 8, 0)));
    nemo.lookup = nemo.lookup.filter(|_| copies);
    for m in [&mut nemo, &mut one] {
        m.batch(&prompt, Rows::Last).unwrap();
        (m.stats, m.drafted) = Default::default();
    }
    let (mut said, mut rows, mut next, mut random) = (vec![], vec![], 3, any(42, 4));
    let (mut ruled, mut seen) = (0, [0; 4]);
    while said.len() < 140 {
        // What the head will draft, by its own steps: the pass makes them again.
        let (mut own, mut sure, mut made, mut token) = (vec![], 1.0, 0, next);
        for nth in 0..3.min(200 - nemo.pos() - 1) {
            let goes_on = nth == 0 || sure >= FURTHER[nth - 1];
            let draft = nemo.draft(token, nth).unwrap();
            sure *= draft.share;
            made += (sure >= SURE && made == nth && goes_on) as usize;
            token = draft.token;
            own.push(token);
        }
        let (right, before, mut asked) = (random() as usize, nemo.drafted.made, 0);
        nemo.write(next, &mut |row| {
            said.push(next);
            rows.extend(bits(row.logits));
            next = own.get(asked).map_or(1, |own| (own + (asked >= right) as u32) % VOCAB as u32);
            asked += 1;
            (next, said.len() < 140)
        })
        .unwrap();
        if !copies {
            assert_eq!(nemo.drafted.made - before, made, "at {} tokens", said.len());
            ruled += made;
        }
        seen[asked - 1] += 1;
    }
    let want: Vec<u32> = said.iter().flat_map(|&token| bits(one.step(token).unwrap())).collect();
    assert!(rows == want && carried(&mut nemo) == carried(&mut one), "copies {copies}");
    assert_eq!(nemo.stats.tokens, 140);
    assert!(seen.iter().all(|&n| n > 0) && (copies || ruled == nemo.drafted.made), "{seen:?}");
    assert!(filed(&mut nemo) == filed(&mut one), "the head holds what a token at a time leaves");
    placed(&mut nemo, &pair.small.path);
    in_vram(&mut nemo, &pair.head);
}

#[test]
fn passes_with_the_heads_drafts() {
    let pair = Pair::new("head-passes", 6);
    [false, true].into_iter().for_each(|copies| the_heads_drafts_are_written(&pair, pair.how(3, 9), copies));
    if crate::gpu::Gpu::of_a_test().is_some() {
        [false, true].into_iter().for_each(|copies| the_heads_drafts_are_written(&pair, Opening { twin: false, ..pair.how(3, 9) }, copies));
    }
}

/// The drive loses the head's experts for good: the reply goes on without what they would have drafted.
#[test]
fn a_reply_whose_head_fails() {
    let pair = Pair::new("head-lost", 6);
    let text = tokens(43, 90);
    let want = read(&mut pair.small.open(super::how(12, 40), (64, 64, 0)), &text, 90);
    let mut nemo = pair.small.open(pair.how(1, 5), (4, 8, 0));
    nemo.lookup = None;
    let short = gguf::read(&pair.head).unwrap().tensors["blk.7.ffn_down_exps.weight"].offset;
    std::fs::OpenOptions::new().write(true).open(&pair.head).unwrap().set_len(short).unwrap();
    let mut asked = 0;
    while asked < 89 {
        nemo.write(text[asked], &mut |row| {
            assert!(bits(row.logits) == want[asked * VOCAB..][..VOCAB], "position {asked}");
            asked += 1;
            (text[asked], asked < 89)
        })
        .unwrap();
    }
    assert!(nemo.head.as_ref().unwrap().failed);
}

/// The experts that drafts pick come into VRAM, one a written token at most, and then stay there.
#[test]
fn the_heads_experts_trade_places() {
    let pair = Pair::new("head-trades", 6);
    let mut nemo = pair.small.open(pair.how(3, 60), (64, 64, 0));
    let own = |nemo: &Nemo| (0..12u32).filter(|&e| nemo.slot[STAGE * 12 + e as usize] != NONE).collect::<Vec<_>>();
    let mut uses = [0; 12];
    let (mut before, mut came) = (own(&nemo), 0);
    assert_eq!(before, [0, 1, 2]);
    for i in 0..80 {
        let token = [7, 11][i / 4 % 2];
        drafts(&mut nemo, token);
        if i >= 40 {
            nemo.head.as_ref().unwrap().picked.iter().for_each(|id| uses[*id as usize - 36] += 1);
        }
        nemo.step(token).unwrap();
        let now = own(&nemo);
        let new = now.iter().filter(|e| !before.contains(e)).count();
        assert!(new <= 1, "{before:?}, then {now:?}");
        (before, came) = (now, came + new);
    }
    assert!(came > 0, "none came");
    let (inside, all) = (before.iter().map(|&e| uses[e as usize]).sum::<usize>(), uses.iter().sum::<usize>());
    assert!(4 * inside > all, "the three in VRAM have {inside} of {all} picks: {before:?} of {uses:?}");
    placed(&mut nemo, &pair.small.path);
    in_vram(&mut nemo, &pair.head);
}

/// The card and its twin a step at a time, through runs with entries and through the head's own steps.
#[test]
fn the_heads_steps_side_by_side() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let pair = Pair::new("card-head-steps", 6);
    let how = Opening { still: true, ..pair.how(5, 60) };
    let mut twin = pair.small.open(how.clone(), (4, 8, 0));
    let mut card = pair.small.open(Opening { twin: false, ..how }, (4, 8, 0));
    let text = tokens(36, 40);
    let (mut pos, mut copy, mut cuts) = (0, 0, [1, 2, 9, 1, 4, 5].into_iter().cycle());
    while pos < 30 {
        let count = cuts.next().unwrap();
        let mut plans = vec![(pos, &text[pos..pos + 1], plan::draft(&card.shape, &card.sizes, &card.kernels, pos, copy))];
        plans.push((pos + 1, &text[pos + 1..pos + 2], plan::draft(&card.shape, &card.sizes, &card.kernels, pos + 1, OWN[0])));
        plans.push((pos, &text[pos..pos + count], plan::plan(&card.shape, &card.sizes, &card.kernels, Run { pos, count, copy, logits: Rows::All })));
        for (at, tokens, plan) in plans {
            plan::check(&plan, &card.kernels, &|buf| ledger::bytes(&card.shape, &card.sizes, buf)).unwrap();
            let embed = Slice { buf: Buf::Embed, at: 0, bytes: 1024 * tokens.len() as u64 };
            for m in [&mut card, &mut twin] {
                m.embed.rows(tokens, m.exec.host(embed)).unwrap();
            }
            let stages = plan.stages().len();
            assert_eq!(plan.stages(), if at == pos && stages == 3 { 0..3 } else { 3..4 });
            let (m, cpu, store, stats, mut routed) = (card.shape.moe, &mut card.cpu, &mut card.store, &mut card.stats, vec![0; tokens.len() * stages * 3]);
            let parted = lockstep(&plan, &card.kernels, [&mut *card.exec, &mut *twin.exec], &mut |s: usize, rows: &[u32], back: &mut [f32]| cpu.stage(&m, store, stats, Kind::Piece, s, rows, back, &mut routed, &mut |_, _| false)).unwrap();
            assert_eq!(parted, None, "{} tokens at {at}", tokens.len());
        }
        (pos, copy) = (pos + count, copy_behind(copy, count, count).unwrap());
    }
}

/// Files that are no head of this model, in words that name what is wrong with them.
#[test]
fn heads_that_are_refused() {
    let pair = Pair::new("head-refused", 6);
    let says = |words: &str| {
        let e = pair.small.try_open(pair.how(3, 20), (64, 64, 0)).err().unwrap_or_else(|| panic!("not refused: {words}")).to_string();
        assert!(e.starts_with("the drafting head") && e.contains(words), "{e}, not {words}");
    };
    let (whole, g) = (std::fs::read(&pair.head).unwrap(), gguf::read(&pair.head).unwrap());
    // A number of a table's first and last bytes, and one between them, which is not looked at.
    for (name, at, wrong) in [("output.weight", 40, true), ("output.weight", 17_400, true), ("token_embd.weight", 3, true), ("token_embd.weight", 9_000, false)] {
        let mut file = whole.clone();
        file[g.tensors[name].offset as usize + at] ^= 1;
        std::fs::write(&pair.head, file).unwrap();
        if wrong {
            says(&format!("its tensor {name} is not the model's"));
        } else {
            pair.small.open(pair.how(3, 20), (64, 64, 0));
        }
    }
    tiny::write_head(&pair.head, 64, 7, 5);
    says("setting nemochonk.attention.indexer.top_k is not as the model has it");
    tiny::write_head(&pair.head, 96, 6, 5);
    says("tensor token_embd.weight is [256, 96], where the file's settings make it [256, 64]");
    tiny::write(&pair.head, 6, 5);
    says("setting nemochonk.block_count is 7, and a head of this model has 8");
    std::fs::remove_file(&pair.head).unwrap();
    assert_eq!(pair.small.try_open(pair.how(3, 20), (64, 64, 0)).err().unwrap().kind(), io::ErrorKind::NotFound);
    // And the settings one by one.
    let model = gguf::read(&pair.small.path).unwrap();
    type Change = fn(&mut gguf::Gguf);
    let cases: [(Change, &str); 6] = [
        (|g| drop(g.strings.insert("general.architecture".into(), "qwen4exp".into())), "architecture is not nemochonk"),
        (|g| _ = g.ints.remove("nemochonk.nextn_predict_layers"), "nextn_predict_layers is missing"),
        (|g| g.arrays.get_mut("nemochonk.attention.head_count_kv").unwrap()[7] = 0, "attention.head_count_kv is not the model's with 1"),
        (|g| g.arrays.get_mut("nemochonk.expert_feed_forward_length").unwrap()[2] = 0, "expert_feed_forward_length is not the model's with 256"),
        (|g| _ = g.floats.insert("nemochonk.expert_weights_scale".into(), 3.0), "setting nemochonk.expert_weights_scale is not as"),
        (|g| _ = g.ints.remove("nemochonk.expert_used_count"), "setting nemochonk.expert_used_count is not as"),
    ];
    for (change, words) in cases {
        tiny::write_head(&pair.head, 64, 6, 5);
        let mut head = gguf::read(&pair.head).unwrap();
        change(&mut head);
        let e = crate::nemo::head::of_the_model(&model, &shape::Shape::small(6), &head).unwrap_err();
        assert!(e.contains(words), "{e}, not {words}");
    }
}

/// No draft without a head, past the context, or for no token of the vocabulary; and at the context's end one that has a place.
#[test]
fn drafts_that_cannot_be() {
    let pair = Pair::new("head-ends", 6);
    assert_eq!(pair.small.open(how(3, 20), (64, 64, 0)).draft(1, 0).unwrap_err().kind(), io::ErrorKind::Unsupported);
    let mut nemo = pair.small.open(Opening { ctx: 12, ..pair.how(3, 20) }, (64, 64, 0));
    nemo.batch(&[1; 10], Rows::None).unwrap();
    nemo.draft(4, 0).unwrap();
    nemo.draft(4, 1).unwrap();
    assert!(nemo.draft(4, 2).unwrap_err().to_string().contains("3 tokens behind 10 in a context of 12"));
    assert!(nemo.draft(64, 0).unwrap_err().to_string().contains("token 64 of a vocabulary of 64"));
    nemo.batch(&[1, 2], Rows::Last).unwrap();
}

/// Drafts that pick the very expert that leaves VRAM behind them, until it is wanted there more than any other: it is not chosen to come
/// back before what left has landed.
#[test]
fn the_heads_expert_that_has_just_left() {
    let pair = Pair::new("head-left", 6);
    let mut nemo = pair.small.open(pair.how(3, 60), (64, 64, 0));
    let mut probe = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let (mut next, mut left) = (any(41, 64), 0);
    for i in 0..400 {
        if i % 150 == 0 {
            nemo.rewind(0);
            probe.rewind(0);
        }
        let goes = nemo.chosen.pairs.iter().map(|p| p.1).find(|&id| id >= 36);
        // Six drafts, of tokens for which the head picks that expert.
        for nth in 0..6.min(nemo.sizes.ctx - nemo.pos()) {
            let mut picks = |token: u32| {
                probe.draft(token, nth).unwrap();
                goes.is_none_or(|id| probe.head.as_ref().unwrap().picked.iter().rev().take(3).any(|&p| p == id))
            };
            let token = if goes.is_some() { (0..64).find(|&t| picks(t)).unwrap_or(0) } else { next() };
            nemo.draft(token, nth).unwrap();
        }
        let token = next();
        nemo.step(token).unwrap();
        probe.step(token).unwrap();
        left += goes.is_some_and(|id| nemo.slot[id as usize] == NONE && nemo.head.as_ref().unwrap().picked.contains(&id)) as usize;
    }
    assert!(left > 5, "{left}");
    placed(&mut nemo, &pair.small.path);
    in_vram(&mut nemo, &pair.head);
}

/// A run of which only the first tokens stand, and a run that the model's own experts are missing for: behind either the head has what it
/// has behind the text that stands.
pub(super) fn parts_of_runs(pair: &Pair, how: Opening) {
    let (text, other) = (tokens(37, 80), tokens(38, 80));
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(how, (4, 8, 0));
    let whole = std::fs::read(&pair.small.path).unwrap();
    let short = gguf::read(&pair.small.path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&pair.small.path).unwrap();
    let (mut stands, mut failed): (Vec<u32>, usize) = (vec![], 0);
    for (i, at) in (0..60).enumerate() {
        let (count, count_failing) = (1 + i % 4, 1 + i % 7);
        let stand = 1 + i / 4 % count;
        if i % 3 == 0 {
            drafts(&mut nemo, text[at]);
        }
        file.set_len(short).unwrap();
        let done = nemo.run(&other[..count_failing], Rows::All, Kind::Written, &mut |_| true);
        file.seek(io::SeekFrom::Start(short)).unwrap();
        file.write_all(&whole[short as usize..]).unwrap();
        failed += done.is_err() as usize;
        // What stands is the text's, what is behind it other tokens.
        let run = [&text[at..at + stand], &other[..count - stand]].concat();
        nemo.run(&run, Rows::All, Kind::Written, &mut |_| true).unwrap();
        nemo.ends(count, stand, Kind::Written).unwrap();
        stands.extend(&run[..stand]);
        right.rewind(0);
        right.batch(&stands, Rows::None).unwrap();
        assert!(filed(&mut nemo) == filed(&mut right), "{stand} of {count} behind {}", stands.len() - stand);
        assert!(drafts(&mut nemo, 5) == drafts(&mut right, 5), "{stand} of {count}: the drafts");
        let stood = stands.len();
        assert_eq!(nemo.rewind(stood - 1), stood - 1);
        nemo.step(stands[stood - 1]).unwrap();
        assert!(filed(&mut nemo) == filed(&mut right), "{stand} of {count}, its last once more");
        if stands.len() > 70 {
            nemo.rewind(0);
            stands.clear();
        }
    }
    assert!(failed > 3, "{failed}");
}

#[test]
fn parts_of_runs_beside_the_head() {
    let pair = Pair::new("head-parts", 6);
    parts_of_runs(&pair, pair.how(3, 7));
    if crate::gpu::Gpu::of_a_test().is_some() {
        parts_of_runs(&pair, Opening { twin: false, ..pair.how(3, 7) });
    }
}

/// A head's file cut short anywhere, in its experts too: the load says so, and which file it is.
#[test]
fn a_head_cut_short() {
    let pair = Pair::new("head-short", 6);
    let (whole, g) = (std::fs::read(&pair.head).unwrap(), gguf::read(&pair.head).unwrap());
    let at = |name: &str| g.tensors[name].offset as usize;
    for (cut, says) in [(40, "drafting head"), (at("token_embd.weight") + 9, "drafting head"), (at("blk.7.attn_k.weight") + 100, "blk.7.attn_k.weight"), (at("blk.7.ffn_down_exps.weight") + 5 * 34_816, "blk.7.ffn_down_exps.weight")] {
        std::fs::write(&pair.head, &whole[..cut]).unwrap();
        let e = pair.small.try_open(pair.how(3, 60), (64, 64, 0)).err().unwrap_or_else(|| panic!("cut at {cut} and not refused"));
        assert!(e.to_string().contains(says) && e.to_string().contains("head.gguf"), "cut at {cut}: {e}");
    }
}
