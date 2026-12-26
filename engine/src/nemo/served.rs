//! What the server and `chat` ask of this model (`Model`). A pass writes one token, or several where the context or the drafting head
//! gives drafts (`draft.rs`); going back is `state.rs`'s, a conversation parked in RAM `park.rs`'s, one kept on the drive `saved.rs`'s,
//! and pictures `picture.rs`'s.

use super::Nemo;
use super::draft::Drafted;
use super::plan::Rows;
use crate::gpu::Gpu;
use crate::mistral::IMG;
use crate::model::{Model, Parked, Picture, Piece, Plan, Saved, Stay};
use crate::report::Stats;
use crate::sampling::Row;
use crate::tune::State;
use std::io;
use std::ops::Range;

/// Where the written tokens' time went, as the commands' report says it, and the drafting head's steps, which are not in it.
fn times(s: &Stats, head: Option<&Stats>) -> String {
    let each = |seconds: f64, of: usize| 1e3 * seconds / of.max(1) as f64;
    let steps = head.map_or(String::new(), |h| format!("; {} steps of the drafting head, {:.2} ms each", h.tokens, each(h.gpu + h.ssd + h.cpu_experts, h.tokens)));
    format!("  ms a written token: GPU and hand-offs {:.1}, SSD {:.1}, CPU experts {:.1}{steps}", each(s.gpu, s.tokens), each(s.ssd, s.tokens), each(s.cpu_experts, s.tokens))
}

/// Where the experts lay that the passes of these tokens picked, a refused draft's too; and where drafts are made, the
/// passes that wrote the tokens and what became of the drafts. The app reads both (app/host/status.mjs).
fn picks(s: &Stats, drafted: Option<Drafted>) -> String {
    let share = |n: usize| 100.0 * n as f64 / (s.from_vram + s.from_ram + s.from_ssd).max(1) as f64;
    let drafts = drafted.map_or(String::new(), |d| format!("; {} passes, {} drafts made, {} kept", d.passes, d.made, d.kept));
    format!("  the {} tokens written before this prompt: VRAM {:.1}%, RAM {:.1}%, SSD {:.1}% of their picks{drafts}", s.tokens, share(s.from_vram), share(s.from_ram), share(s.from_ssd))
}

impl Nemo {
    /// A piece of a prompt. `stats` counts written tokens alone: a prompt's first piece says those since the prompt before, their
    /// picks with KEYHOLE_TURNS and their time with KEYHOLE_TIMES.
    fn read(&mut self, tokens: &[u32], logits: Rows, on: &mut dyn FnMut(f64) -> bool) -> io::Result<Vec<f32>> {
        self.shown(tokens)?;
        let head = self.head.as_mut().map(|head| std::mem::take(&mut head.stats));
        if self.stats.tokens > 0 {
            let drafts = self.lookup.is_some() || head.is_some();
            for (switch, line) in [("KEYHOLE_TURNS", picks(&self.stats, drafts.then_some(self.drafted))), ("KEYHOLE_TIMES", times(&self.stats, head.as_ref()))] {
                if std::env::var_os(switch).is_some() {
                    eprintln!("{line}");
                }
            }
        }
        let read = Nemo::batch_while(self, tokens, logits, on);
        (self.stats, self.drafted) = (Stats::default(), Drafted::default());
        read
    }
}

impl Model for Nemo {
    fn ctx(&self) -> usize {
        self.sizes.ctx
    }

    fn vocab(&self) -> usize {
        self.shape.vocab
    }

    fn pos(&self) -> usize {
        Nemo::pos(self)
    }

    fn tune(&self) -> State {
        self.tune
    }

    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.read(tokens, Rows::Last, &mut |_| true)
    }

    fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.read(tokens, Rows::None, &mut |_| true).map(drop)
    }

    /// A long run takes seconds, and is asked for before each of its stages.
    fn batch_while(&mut self, tokens: &[u32], logits: bool, on: &mut dyn FnMut(f64) -> bool) -> io::Result<Option<Vec<f32>>> {
        let mut goes_on = true;
        let read = self.read(tokens, if logits { Rows::Last } else { Rows::None }, &mut |share| {
            goes_on = on(share);
            goes_on
        });
        if goes_on { read.map(Some) } else { Ok(None) }
    }

    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
        Nemo::write(self, token, &mut |row| pick(row, None))
    }

    fn has_head(&self) -> bool {
        Nemo::has_head(self)
    }

    fn rewind(&mut self, pos: usize) -> usize {
        Nemo::rewind(self, pos)
    }

    fn goes_on_from(&self, shared: usize) -> usize {
        Nemo::goes_on_from(self, shared)
    }

    /// One run a call, and none so long that it would go in a pair.
    fn call_pieces(&self) -> (usize, usize, usize) {
        (1, self.sizes.long, self.sizes.long + 1)
    }

    fn pin(&mut self, stay: Stay) {
        Nemo::pin(self, stay)
    }

    fn checkpoints_ahead(&mut self) -> u64 {
        self.places_ahead()
    }

    fn pictures(&self) -> Option<(usize, u32)> {
        Some((self.shape.width, IMG))
    }

    fn see(&mut self, pictures: Vec<Picture>) {
        Nemo::see(self, pictures)
    }

    fn lend(&mut self, bytes: u64) -> io::Result<u64> {
        self.all_landed(); // one that has just left VRAM may be among those that go
        self.store.lend(bytes as usize).map(|lent| lent as u64)
    }

    fn take_back(&mut self) {
        self.store.take_back();
    }

    fn gpu(&self) -> Option<&Gpu> {
        self.exec.gpu()
    }

    fn pictures_held(&self) -> Vec<[usize; 3]> {
        Nemo::pictures_held(self)
    }

    /// Nothing that a reply depends on is left out of a parked text.
    fn park_refused(&self) -> Option<&'static str> {
        None
    }

    /// The same whatever the next prompt shares: every checkpoint goes with the text.
    fn park_bytes(&self, _shared: usize) -> u64 {
        Nemo::park_bytes(self)
    }

    fn park(&mut self, _shared: usize) -> Option<Parked> {
        Nemo::park(self)
    }

    fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        Nemo::unpark(self, parked.context(), tokens)
    }

    fn plan(&self) -> Result<Plan, &'static str> {
        Ok(self.layout())
    }

    fn went_back(&mut self) -> Option<usize> {
        self.places.back.take()
    }

    fn states(&self) -> Vec<Saved> {
        Nemo::states(self)
    }

    fn end(&self) -> Saved {
        Nemo::end(self)
    }

    /// Every row is where its position says.
    fn rows_whole(&self) -> io::Result<()> {
        Ok(())
    }

    fn rows_out(&mut self, plan: &Plan, blocks: Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        Nemo::rows_out(self, plan, blocks, put)
    }

    fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        Nemo::state_out(self, serial, put)
    }

    /// A kept text's pictures are in its rows and states; those that a prompt goes on with are given to `see`.
    fn take_saved(&mut self, plan: &Plan, states: &[Saved], _pictures: &[[usize; 3]], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        Nemo::take_saved(self, plan, states, tokens, fill)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lines_before_a_prompt() {
        let s = Stats { tokens: 12, from_vram: 600, from_ram: 300, from_ssd: 100, gpu: 0.12, ssd: 0.06, cpu_experts: 0.24, ..Stats::default() };
        assert_eq!(picks(&s, None), "  the 12 tokens written before this prompt: VRAM 60.0%, RAM 30.0%, SSD 10.0% of their picks");
        assert!(picks(&s, Some(Drafted { passes: 7, made: 9, kept: 5 })).ends_with("% of their picks; 7 passes, 9 drafts made, 5 kept"));
        assert_eq!(times(&s, None), "  ms a written token: GPU and hand-offs 10.0, SSD 5.0, CPU experts 20.0");
        let head = Stats { tokens: 8, gpu: 0.004, ssd: 0.001, cpu_experts: 0.003, ..Stats::default() };
        assert!(times(&s, Some(&head)).ends_with("CPU experts 20.0; 8 steps of the drafting head, 1.00 ms each"));
    }
}
