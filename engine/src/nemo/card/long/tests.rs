//! Experts that the CPU writes into VRAM, one after another into the same few places, each as soon as the helping that read the one
//! before is done and while helpings on the others are under way: every helping computes with the expert written for it. What
//! could go wrong is in no twin: a kernel that finds a place's old bytes in the card's caches, or begins before the last of the new
//! ones have come over the link.

use super::*;
use crate::gpu::Gpu;
use crate::nemo::exec::Exec;
use crate::nemo::plan::{Kernels, PLACES, Rows, Run};
use crate::nemo::shape::{Moe, Shape};
use crate::nemo::twin::Twin;
use crate::nemo_kernels::by_expert::{self, Pair, SHAPE};
use crate::nemo_kernels::products::{Weights::Mxfp4, made::{matrix, vectors}};
use crate::nemo_kernels::{Pos, experts};

/// Places for experts, and different experts.
const SLOTS: usize = 3;
const EXPERTS: usize = 16;

/// Writes an expert and gives a helping on it, so many times; the pairs of each write rows of `Buf::Outs` of their own.
struct Writes<'a> {
    experts: &'a [Vec<u8>],
    turns: usize,
    pairs: usize,
    turn: usize,
    slots: [usize; SLOTS],
    lists: [usize; PLACES],
    /// Times that an expert was written while a helping was under way.
    beside: usize,
}

impl Hand for Writes<'_> {
    fn stage(&mut self, _: usize, _: &[u32], _: &mut [f32]) -> io::Result<()> {
        unreachable!("a long run")
    }

    fn next(&mut self, _: usize, seen: &mut Seen, done: Finished) -> io::Result<Next> {
        if self.turn == self.turns {
            return Ok(Next::Done);
        }
        let free = |of: &[usize]| of.iter().position(|&until| until <= done.helps);
        let (Some(slot), Some(list)) = (free(&self.slots), free(&self.lists)) else { return Ok(Next::Wait) };
        let one = self.experts[0].len();
        // From several threads, as the engine's experts come, and any other than the one that lay there.
        let expert = &self.experts[(self.turn * 7 + self.turn / EXPERTS) % EXPERTS];
        let to = seen.scratch[slot * one..][..one].as_mut_ptr() as usize;
        let part = one / 8;
        crate::cpu::run(8, &|k| {
            // Safety: an eighth of the place, which no helping reads now.
            unsafe {
                std::ptr::copy_nonoverlapping(expert[k * part..].as_ptr(), (to + k * part) as *mut u8, part);
                gpu::landed((to + (k + 1) * part - 4) as *const u8);
            }
        });
        let pairs: Vec<Pair> = (0..self.pairs).map(|k| [((self.turn + k) % ROWS) as u32, (self.turn * self.pairs + k) as u32]).collect();
        let place = PLACES + list;
        let each = seen.lists.len() / (2 * PLACES);
        by_expert::fill(&mut seen.lists[place * each..][..by_expert::words(self.pairs)], [((slot * one / 16) as u32, &pairs[..])]);
        self.turn += 1;
        self.beside += (done.helps + 1 < self.turn) as usize;
        (self.slots[slot], self.lists[list]) = (self.turn, self.turn);
        Ok(Next::Help(place as u8))
    }
}

/// Rows of the experts' input.
const ROWS: usize = 64;

#[test]
fn a_place_written_again_beside_helpings() {
    // Small experts, of which the card's caches hold every place whole, and those of the model.
    for (m, turns, pairs) in [(Shape::small(6).moe, 3000usize, 2usize), (Shape::nano().moe, 400, 3)] {
        let Some(gpu) = Gpu::of_a_test().filter(Gpu::has_mapped_vram) else { return };
        let count = (turns * pairs).div_ceil(m.used).max(ROWS);
        let mut kernels = Kernels::default();
        let (up, down) = (kernels.add(by_expert::up(m, [Mxfp4; 2], SHAPE)), kernels.add(by_expert::down(m, [Mxfp4; 2], SHAPE)));
        let (one, list) = (experts::bytes(m, [Mxfp4; 2]) as u64, (4 * by_expert::words(pairs) as u64).next_multiple_of(256));
        let Moe { latent, ff, used, .. } = m;
        let bytes = |buf: Buf| match buf {
            Buf::Pos => 256,
            Buf::HostIn => 4 * (count * host_words(latent, used)) as u64,
            Buf::Lists => 2 * PLACES as u64 * list,
            Buf::Scratch => SLOTS as u64 * one,
            Buf::Embed | Buf::Z => 4 * (ROWS * latent) as u64,
            Buf::Hidden => 4 * (pairs * ff) as u64,
            _ => 4 * (count * used * latent) as u64,
        };
        let buffers: Vec<(Buf, u64)> = [Buf::Pos, Buf::Embed, Buf::HostIn, Buf::Lists, Buf::Scratch, Buf::Z, Buf::Hidden, Buf::Outs].map(|buf| (buf, bytes(buf))).into();
        let whole = |buf| Slice { buf, at: 0, bytes: bytes(buf) };
        let mut steps = vec![Step::Copy { from: whole(Buf::Embed), to: whole(Buf::Z) }, Step::Signal(0)];
        for place in 0..2 * PLACES {
            let (pos, own) = (Slice { buf: Buf::Pos, at: 0, bytes: 16 }, Slice { buf: Buf::Lists, at: place as u64 * list, bytes: list });
            steps.push(Step::Help(0, place as u8));
            steps.push(Step::Run { kernel: up, bind: vec![pos, whole(Buf::Scratch), own, whole(Buf::Z), whole(Buf::Hidden)], groups: by_expert::groups(ff, SHAPE), block: 0 });
            steps.push(Step::Run { kernel: down, bind: vec![pos, whole(Buf::Scratch), own, whole(Buf::Hidden), whole(Buf::Outs)], groups: by_expert::groups(latent, SHAPE), block: 0 });
        }
        steps.push(Step::Helped(0));
        let plan = Plan { run: Run { pos: 0, count, copy: 0, logits: Rows::None }, uniforms: vec![Pos::default()], steps };
        let made: Vec<Vec<u8>> = (0..EXPERTS as u64).map(|e| [matrix(Mxfp4, ff, latent, 2 * e + 1), matrix(Mxfp4, latent, ff, 2 * e + 2)].concat().iter().flat_map(|w| w.to_le_bytes()).collect()).collect();
        assert_eq!(made[0].len() as u64, one);
        let z = vectors(9, ROWS * latent);
        let (mut card, mut twin) = (Card::new(gpu, &kernels, &buffers, m), Twin::new(&kernels, &buffers, m));
        let outs = Slice { bytes: 4 * (turns * pairs * latent) as u64, ..whole(Buf::Outs) };
        let run = |exec: &mut dyn Exec| {
            exec.host(whole(Buf::Embed)).copy_from_slice(gpu::bytes(&z));
            exec.write(&[outs], &vec![0xFF; outs.bytes as usize]);
            let (mut hand, mut got) = (Writes { experts: &made, turns, pairs, turn: 0, slots: [0; SLOTS], lists: [0; PLACES], beside: 0 }, vec![]);
            exec.run(&plan, &mut hand).unwrap();
            exec.read(&[outs], &mut got);
            (got, hand.beside)
        };
        let want = run(&mut twin).0;
        assert!(want.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).all(|v| v.is_finite() && v != 0.0));
        for again in 0..3 {
            let (got, beside) = run(&mut card);
            let wrong = (0..turns).filter(|t| got[t * pairs * latent * 4..][..pairs * latent * 4] != want[t * pairs * latent * 4..][..pairs * latent * 4]).count();
            println!("{ff} x {latent}, run {again}: {turns} experts into {SLOTS} places, {beside} of them beside a helping, {wrong} helpings with other bits");
            assert!(wrong == 0 && beside > turns / 2);
        }
    }
}
