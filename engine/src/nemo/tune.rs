//! Tune for this card, for this model: which shapes the kernels of its products have (`products::Shapes`), and the search for a card's
//! own.
//!
//! A pass spends most of the GPU's time in the products of its fixed weights, and which shape of a product's kernel is fastest differs
//! by card. The order of every sum follows from the matrix's rows alone, so the bits are the same in every shape, and a set of shapes is
//! one table: a shape for a matrix and the lengths of run that have one in common (`products::LENGTHS`). The defaults,
//! `products::shape`, were raced on an RX 7900 GRE.
//!
//! `keyhole-engine tune` (cli/tune.rs) does for this model what it does for Qwen4's: `race` times the shapes there are on made-up
//! weights, by the card's clock, and proposes those that clearly beat the default; `verdict` has a load of the real model run both sets
//! in turn; and what gains there is kept in the tune file (crate::tune::file), as this card's, its driver's and this model's kernels'.
//! Its entries stand there under `step`, for runs of up to `SHORT` positions, which a verdict judges as writing, and under `read`, for
//! longer ones. A load takes them by the rule and in the words of every model (`crate::tune::rule`).
//!
//! KEYHOLE_PRODUCT_SHAPES=NAMED,... gives the shapes itself, whatever the tune says (`products::Named`; empty or 0: the defaults).
//! There is no crash marker: a load's kernels all ran in the verdict before the tune was written.

pub mod race;
pub mod verdict;

use super::ledger;
use super::plan::{SHORT, Tensor};
use super::shape::{ARCH, Shape};
use crate::gguf::Gguf;
use crate::gpu::Gpu;
use crate::nemo_kernels::products::{self, End, LENGTHS, Named, Shapes, Weights};
use crate::tune::file::{self, Entry, Part};
use crate::tune::{Card, Chosen, Stands, State, entries_of, family_of, fnv, limits, rule, signature};
use std::io;

pub const SWITCH: &str = "KEYHOLE_PRODUCT_SHAPES";

/// The card that the defaults were raced on, as `crate::tune::FAMILIES` has it: a load there says nothing of a tune it has not got.
const RACED: &str = "RX 7900 GRE";

/// Whether a tune covers the file of this header: every one of this model.
pub fn covers(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == ARCH)
}

/// A matrix that passes multiply by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Matrix {
    pub weights: Weights,
    pub rows: usize,
    pub cols: usize,
    /// How many of the packing and the size a pass goes through.
    pub times: usize,
    /// Whether each is part of a matrix whose rows are in several packings: a pass that writes has all of those in one kernel, of the shape of
    /// `products::joint_shape` whatever the card, and only a longer run has one for the part.
    pub part: bool,
}

/// The matrices of a model of this shape, by packing and size: those that take most of a pass's time first.
pub fn matrices(shape: &Shape) -> Vec<Matrix> {
    let mut all: Vec<Matrix> = vec![Matrix { weights: shape.output(), rows: shape.vocab, cols: shape.width, times: 1, part: false }];
    for b in 0..shape.blocks.len() {
        for t in shape.weights(b) {
            let (rows, cols) = shape.size(b, t);
            // The rest are lists of numbers.
            if rows == 1 || t == Tensor::Conv {
                continue;
            }
            let parts = ledger::packed_rows(shape, Weights::Bf16, b, t);
            let part = parts.len() > 1;
            for (weights, rows) in parts {
                match all.iter_mut().find(|m| (m.weights, m.rows, m.cols) == (weights, rows, cols)) {
                    Some(m) => (m.times, m.part) = (m.times + 1, m.part && part),
                    None => all.push(Matrix { weights, rows, cols, times: 1, part }),
                }
            }
        }
    }
    all.sort_by_key(|m| std::cmp::Reverse(m.times * m.rows * m.cols));
    all
}

/// The part of the tune file that a named shape is an entry of.
pub fn part(named: &Named) -> Part {
    if LENGTHS[named.lengths].1 <= SHORT { Part::Step } else { Part::Read }
}

/// The defaults for the model of this header as an entry's verdict names what it judged against: one hash of them all.
pub fn defaults(g: &Gguf) -> [String; 5] {
    let all = Shape::of(g).map_or(vec![], |shape| matrices(&shape));
    let names: Vec<String> = all.iter().flat_map(|m| (0..LENGTHS.len()).map(|lengths| Named { weights: m.weights, rows: m.rows, cols: m.cols, lengths, shape: products::shape(m.weights, m.rows, m.cols, LENGTHS[lengths].1) }.to_string())).collect();
    [format!("{:016x}", fnv(names.join(",").as_bytes())), String::new(), String::new(), String::new(), String::new()]
}

/// The longest row whose kernels are written for a hash, several times the model's longest: a damaged tune file may name any.
const LONGEST: usize = 1 << 16;

/// The hash of the texts of the kernels that an entry names, as this engine writes them; None where it does not read.
pub fn hash(entry: &str) -> Option<String> {
    let Shapes(named) = entry.parse().ok()?;
    let texts: Vec<String> = named
        .iter()
        .filter(|n| n.rows > 0 && (32..=LONGEST).contains(&n.cols) && n.cols % 32 == 0)
        .flat_map(|n| [End::Plain, End::Phi].map(|end| products::product(n.weights, n.rows, n.cols, end, n.shape).text))
        .collect();
    (!texts.is_empty()).then(|| format!("{:016x}", fnv(texts.concat().as_bytes())))
}

/// The shapes that the switch gives, where it is set.
fn switched(env: &dyn Fn(&str) -> Option<String>) -> Result<Option<Shapes>, String> {
    let read = |text: String| if text == "0" { Ok(Shapes::default()) } else { text.parse().map_err(|e| format!("{SWITCH}: {e}")) };
    env(SWITCH).map(read).transpose()
}

/// What a load of the model of header `g` takes on `card`, and says, from the tune file and the switch.
pub fn chosen(card: &Card, g: &Gguf, limits: &wgpu::Limits) -> Result<Chosen<Shapes>, String> {
    let env = |name: &str| std::env::var(name).ok();
    let (entries, unread) = entries_of(&env);
    let mut chosen = ruled(card, &signature(g), &defaults(g), limits, &entries, &env)?;
    chosen.note = unread.or(chosen.note);
    Ok(chosen)
}

fn ruled(card: &Card, model: &str, defaults: &[String; 5], limits: &wgpu::Limits, entries: &[Entry], env: &dyn Fn(&str) -> Option<String>) -> Result<Chosen<Shapes>, String> {
    let own = switched(env)?;
    let too_large = |shapes: &Shapes| shapes.too_large(limits).map(|n| format!("{n} takes more threads or memory in a workgroup than this card has"));
    if let Some(why) = own.as_ref().and_then(too_large) {
        return Err(format!("{SWITCH}: {why}"));
    }
    let off = env("KEYHOLE_TUNED").is_some_and(|v| v == "0");
    let stands = |_: &Shapes, e: &Entry| {
        let (kept, left): (Vec<_>, Vec<_>) = e.entries.iter().partition(|(_, entry, was)| hash(entry).as_ref() == Some(was));
        let shapes: Shapes = kept.iter().map(|e| e.1.as_str()).collect::<Vec<_>>().join(",").parse().expect("entries that have a hash");
        Stands {
            set: (!shapes.0.is_empty()).then(|| too_large(&shapes).map_or(Ok(shapes), Err)),
            left: left.iter().map(|e| e.1.clone()).collect(),
            switched: if own.is_some() { format!("; {SWITCH} gives shapes in its place: none of the tune runs") } else { String::new() },
            taken: own.is_none(),
        }
    };
    let untuned = if family_of(card.vendor, card.device).is_some_and(|f| f.name == RACED) { State::BuiltIn } else { State::None };
    let entry = file::find(entries, card, model).filter(|_| !off);
    let mut chosen = rule(card, entry, &file::stopped, untuned, Shapes::default(), defaults, &stands);
    if off || own.is_some() {
        chosen.note = None; // the person chose
    }
    chosen.set = own.unwrap_or(chosen.set);
    Ok(chosen)
}

/// What a load of the model of header `g` takes on this card, said in its account; without a card, on the kernels' twins, the
/// switch's or the defaults.
pub(super) fn for_load(gpu: Option<&Gpu>, g: &Gguf) -> io::Result<(Shapes, State)> {
    let Some(gpu) = gpu else {
        let own = switched(&|name| std::env::var(name).ok()).map_err(io::Error::other)?;
        return Ok((own.unwrap_or_default(), State::BuiltIn));
    };
    let chosen = chosen(&Card::of(gpu), g, &limits(gpu)).map_err(io::Error::other)?;
    if let Some(note) = &chosen.note {
        eprintln!("{note}");
    }
    if let Some(said) = &chosen.said {
        eprintln!("  {said}");
    }
    Ok((chosen.set, chosen.state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::file::Verdict;

    fn card(device: u32, driver: &str) -> Card {
        Card { name: "a card".into(), vendor: 0x1002, device, driver: driver.into(), subgroups: 64 }
    }

    #[test]
    fn the_matrices_of_the_model() {
        let all = matrices(&Shape::nano());
        let of = |weights: Weights, rows: usize, cols: usize| all.iter().find(|m| (m.weights, m.rows, m.cols) == (weights, rows, cols)).map(|m| m.times);
        let q8 = Weights::Q8;
        // The routers and what the indexer asks with are of one size and in two packings.
        assert_eq!((of(q8, 262_144, 3072), of(q8, 18_528, 3072), of(Weights::Bf16, 512, 3072), of(q8, 512, 3072), of(q8, 3072, 4096)), (Some(1), Some(32), Some(28), Some(8), Some(28 + 8)), "{all:?}");
        assert!(all.iter().all(|m| m.cols % 32 == 0) && all[0].rows == 18_528);
        // A size of each length of run has one name, and an entry of its own part.
        let of = |lengths: usize| part(&Named { weights: Weights::Q8, rows: 64, cols: 64, lengths, shape: products::Shape::Row });
        assert_eq!((0..LENGTHS.len()).map(of).collect::<Vec<_>>(), [vec![Part::Step; 4], vec![Part::Read; 4]].concat());
    }

    /// What a load takes from an entry of the tune file, and what of others.
    #[test]
    fn a_load_takes_its_cards_tune() {
        let limits = wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_size_x: 1024, max_compute_workgroup_storage_size: 65_536, ..Default::default() };
        let (gre, other) = (card(0x744C, "1.0"), card(0x7550, "1.0"));
        let defaults = ["d".to_string(), String::new(), String::new(), String::new(), String::new()];
        let named = |part: Part, entry: &str| (part, entry.to_string(), hash(entry).unwrap());
        let mine = Entry {
            card: other.clone(), driver: "1.0".into(), model: "m".into(), file: String::new(), state: State::Tuned,
            entries: vec![named(Part::Step, "18528x3072@1=8x1"), named(Part::Read, "18528x3072@64+=m8a"), (Part::Read, "768x3072@64+=m8".into(), "was".into())],
            defaults: defaults.clone(), verdict: Verdict::default(), date: "2026-12-26".into(), engine: String::new(), fresh: false,
        };
        let take = |card: &Card, entries: &[Entry], env: &dyn Fn(&str) -> Option<String>| ruled(card, "m", &defaults, &limits, entries, env).unwrap();
        let none = |_: &str| None;
        let tuned = take(&other, std::slice::from_ref(&mine), &none);
        assert_eq!((tuned.state, tuned.set), (State::Tuned, "18528x3072@1=8x1,18528x3072@64+=m8a".parse().unwrap()));
        assert!(tuned.said.as_deref().is_some_and(|s| s.starts_with("tune: this card's own kernel shapes, tuned 2026-12-26 (") && s.ends_with("; left out, their kernels changed since: 768x3072@64+=m8")), "{:?}", tuned.said);
        // No tune: told so, but on the card that the defaults are of.
        for (card, state) in [(&other, State::None), (&gre, State::BuiltIn)] {
            let untuned = take(card, &[], &none);
            assert_eq!((untuned.state, untuned.set, untuned.note.is_some()), (state, Shapes::default(), state == State::None));
        }
        // Another card's, another model's, another driver's, one judged against other defaults, one of which nothing stands.
        assert_eq!(take(&gre, std::slice::from_ref(&mine), &none).state, State::BuiltIn);
        assert_eq!(ruled(&other, "n", &defaults, &limits, std::slice::from_ref(&mine), &none).unwrap().state, State::None);
        let then = Entry { defaults: Default::default(), ..mine.clone() };
        for chosen in [take(&card(0x7550, "2.0"), std::slice::from_ref(&mine), &none), take(&other, &[then], &none)] {
            assert_eq!((chosen.state, chosen.set, chosen.note.is_some()), (State::Unverified, Shapes::default(), true));
        }
        let gone = Entry { entries: mine.entries[2..].to_vec(), ..mine.clone() };
        assert_eq!(take(&other, &[gone], &none).state, State::None);
        let checked = take(&other, &[Entry { state: State::Checked, entries: vec![], ..mine.clone() }], &none);
        assert_eq!((checked.state, checked.set, checked.note), (State::Checked, Shapes::default(), None));
        // A card whose workgroups hold less than the tune's.
        let small = wgpu::Limits { max_compute_invocations_per_workgroup: 256, ..limits.clone() };
        assert_eq!(ruled(&other, "m", &defaults, &small, std::slice::from_ref(&mine), &none).unwrap().state, State::Unverified);
        // The file left out, and the switch.
        let off = take(&other, std::slice::from_ref(&mine), &|name| (name == "KEYHOLE_TUNED").then(|| "0".into()));
        assert_eq!((off.state, off.set, off.note), (State::None, Shapes::default(), None));
        let by = |value: &str| { let value = value.to_string(); ruled(&other, "m", &defaults, &small, std::slice::from_ref(&mine), &move |name| (name == SWITCH).then(|| value.clone())) };
        assert_eq!((by("64x64@1=row").unwrap().set, by("0").unwrap().set), ("64x64@1=row".parse().unwrap(), Shapes::default()));
        assert!(by("64x64@1=m8").is_err() && by("64x64=row").is_err());
    }

    #[test]
    fn an_entrys_hash_is_of_its_kernels() {
        let one = hash("3072x4096@1=row").unwrap();
        assert_eq!(hash("3072x4096@2=row"), Some(one.clone()), "the same kernel");
        assert_ne!(hash("3072x4096@1=8x1"), Some(one));
        assert_eq!([hash("3072x4097@1=row"), hash("nothing"), hash("")], [None, None, None]);
        // Of a damaged file: a row longer than any model's, whose text would fill the memory.
        assert_eq!([hash("1x3200000@1=row"), hash("1x9223372036854775776@64+=m16a")], [None, None]);
    }
}
