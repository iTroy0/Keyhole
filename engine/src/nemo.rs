//! NemoChonk-Nano (`nemochonk`): 40 blocks of three residual streams, a Gated DeltaProduct or an attention over the 2,048
//! positions an indexer chooses, and behind 28 of them ten of 512 experts, which lie in VRAM, in RAM and on the drive.
//! Every token waits for the experts it picked: the text is the one the file's weights give.
//!
//! - `shape`: what the file's header says, and what is refused
//! - `plan`: a pass as plain data: which kernel runs when, on which buffers
//! - `ledger`: every buffer's bytes, and how many experts VRAM has room for; `room`: those that lie where late keys will go
//! - `exec`: what carries a plan out: `card` on the GPU, `twin` on the CPU with the same bits; `lockstep` both, side by side
//! - `open`, `embed`: the load, and the embedding's rows, read as tokens need them
//! - `hand`: the CPU's part of a stage: in a short run it computes the experts that VRAM lacks, in a long one it sends them
//! - `pass`: a run from tokens to logits; `picture`: the rows of pictures in it; `draft`: a token and the drafts it is run with; `state`:
//!   going back; `park`, `saved`: the text parked in RAM, or in a kept chat's files; `moves`: experts that trade places
//! - `tiny`: small made-up model files, for the tests
//! - `head`: the model's drafting head, a file of its own
//! - `tune`: which shapes the products' kernels have on this card, and the search for its own
//! - `served`, `commands`, `record`: the model behind the server, the checks and what they print
//!
//! A **block** is one of the 40, a **stage** one of the 28 blocks with experts, numbered from 0, a **run** what goes through
//! the model at once, 1 to 16,384 positions, a **pick** one of a position's ten experts in a stage. A **long run**, of 128
//! positions or more, has its experts computed on the GPU, but for those that few positions picked (`plan::goes_long`, `hand::long`), and
//! goes through each stage in **turns** of 1,024.

pub mod card;
mod commands;
mod draft;
pub(crate) mod embed;
pub mod exec;
mod guard;
mod hand;
pub mod head;
pub mod ledger;
pub mod lockstep;
mod moves;
mod open;
mod park;
mod pass;
mod picture;
pub mod plan;
pub mod record;
mod room;
mod saved;
mod served;
pub mod shape;
mod state;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub mod tiny;
pub mod tune;
#[cfg(test)]
mod toy;
pub mod twin;
#[cfg(test)]
mod whole;

pub use commands::{COMMANDS, command};
pub use open::{CTX, RUN, holds};
pub use plan::SHORT;

use crate::gguf::Gguf;
use crate::nemo_kernels::NONE;
use crate::nemo_kernels::products::Shapes;
use crate::report::Stats;
use crate::store::Store;
use crate::tiers::{Homes, Recent, Trace};
use crate::tune::State;
use std::cell::Cell;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// What a load is asked for.
#[derive(Clone, Debug)]
pub struct Opening {
    /// GB (of 1e9 bytes) of VRAM for experts at most, as --vram-gb means everywhere in this engine. The card holds no more
    /// than its budget leaves room for; the twin, whose VRAM is RAM, holds what is asked for. Those that lie where late keys will go
    /// (`room`) take none and are not counted.
    pub vram: f64,
    /// Bytes of RAM for experts.
    pub ram: usize,
    /// Positions the context has room for.
    pub ctx: usize,
    /// The most positions of a run (fewer where VRAM would hold too few experts beside it), and of those whose logits one run may give.
    pub rows: usize,
    pub logits: usize,
    /// On the CPU, by the kernels' twins, instead of the card.
    pub twin: bool,
    /// Experts stay where the load put them.
    pub still: bool,
    /// Keeps what the checks compare (`plan::Sizes::record`).
    pub record: bool,
    /// The attention reads so many positions at most, for a check; None: the file's number.
    pub top: Option<usize>,
    /// The file of the model's drafting head, where one is to be loaded beside it.
    pub head: Option<PathBuf>,
    /// The head drafts among so many first tokens of the vocabulary, and among so many others that the text held last, for a check; None:
    /// `head::LIST` and `head::SEEN`.
    pub list: Option<[usize; 2]>,
    /// The shapes of the products, and others whose kernels are made beside theirs (`Nemo::other_shapes`); None: what `tune` says for
    /// the card.
    pub shapes: Option<[Shapes; 2]>,
}

/// The model with the one text it holds.
pub struct Nemo {
    pub shape: shape::Shape,
    pub sizes: plan::Sizes,
    kernels: plan::Kernels,
    /// The plans of short runs, one for each list of steps.
    plans: Vec<plan::Plan>,
    exec: Box<dyn exec::Exec>,
    embed: embed::Embedding,
    /// The text's pictures (`picture.rs`).
    pictures: Vec<crate::model::Picture>,
    cpu: hand::Cpu,

    /// Experts in RAM and on the drive. An expert's number is `stage * experts + expert`.
    store: Store,
    /// Each expert's slot in its stage's buffer in VRAM, or `nemo_kernels::NONE`; `Buf::Slots` says the same.
    slot: Vec<u32>,
    /// Which slots may hold an expert now.
    room: room::Room,
    /// How much each was used lately, and that they trade places inside their stage alone.
    recent: Recent,
    homes: Homes,
    /// Trades on their way to the card.
    chosen: moves::Chosen,
    /// Whether `Buf::Leaving` holds what the last copies were to bring there, which the store reads it from.
    landed: Rc<Cell<bool>>,
    head: Option<head::Head>,
    /// The shapes that the load made kernels for beside those that run, and the plans of short runs with them.
    beside: Option<(Shapes, Vec<plan::Plan>)>,
    /// Where the shapes came from.
    tune: State,
    /// Whether runs are held to the card's clock, and the seconds that the card was at work in the last one (`Exec::clocked`).
    clock: bool,
    worked: Option<f64>,
    /// Experts stay where they are.
    pub still: bool,

    /// Positions the text has, and the copy of the state it ends in.
    pos: usize,
    copy: usize,
    places: state::Places,
    /// The text's tokens and the copies out of them, where KEYHOLE_LOOKUP leaves them on; what passes made of their drafts.
    lookup: Option<crate::lookup::Lookup>,
    drafted: draft::Drafted,

    /// The experts that the last run's tokens picked, those that stand in the text, [row][stage][pick], the best first.
    pub routed: Vec<u32>,
    /// With `Opening::record` the experts' input in that run, [row][stage][latent].
    pub z: Vec<f32>,
    pub stats: Stats,
    /// The card's budget of VRAM and what of it was used once the model was loaded, in bytes.
    pub vram: Option<(u64, u64)>,
}

impl Nemo {
    /// Positions the text has: the next token is at this one.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The model's own experts that VRAM holds; its drafting head's are not among them.
    pub fn in_vram(&self) -> usize {
        self.held(0..self.shape.stages.len())
    }

    /// Experts of these stages that VRAM holds.
    fn held(&self, stages: Range<usize>) -> usize {
        let experts = self.shape.moe.experts;
        self.slot[stages.start * experts..stages.end * experts].iter().filter(|&&slot| slot != NONE).count()
    }

    /// Experts that RAM has room for, and whether the system keeps them from being paged out.
    pub fn ram(&self) -> (usize, bool) {
        (self.store.holds_about(), self.store.locked)
    }
}

/// Whether the file is a model of this architecture.
pub fn runs(model: &Path) -> io::Result<bool> {
    Ok(crate::sources::read_model(model)?.strings.get("general.architecture").is_some_and(|a| a == shape::ARCH))
}

/// Loads the model whose header is `g`, with the experts that the warm-up's routing used most in VRAM.
pub fn open(model: &Path, g: &Gguf, warm: &Trace, how: Opening) -> io::Result<Nemo> {
    open::load(model, g, warm, how, open::PIECES)
}
