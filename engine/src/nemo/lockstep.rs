//! A plan on two executors side by side, a step at a time: the first step after which they hold different numbers. With the
//! card and its twin this names the kernel that parts from its statements.

use super::exec::{Exec, Hand};
use super::plan::{Buf, Holds, Kernels, Plan, Slice, Step, UNIFORM};
use crate::nemo_kernels::Access;
use std::collections::HashSet;
use std::fmt;
use std::io;

/// Where the two parted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Parted {
    /// The step's place in the plan.
    pub step: usize,
    /// The kernel's name, or "copy".
    pub kernel: String,
    /// None behind a copy.
    pub block: Option<u8>,
    pub buf: Buf,
    /// The first word that differs: its row, where a kernel wrote a row for each position, and its place in the row; else its
    /// place in the buffer.
    pub row: Option<usize>,
    pub word: usize,
    /// It as each of the two has it.
    pub bits: [u32; 2],
    /// How many words of the slice differ, of how many.
    pub differ: usize,
    pub of: usize,
}

impl fmt::Display for Parted {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "step {}, {}", self.step, self.kernel)?;
        if let Some(b) = self.block {
            write!(f, " of block {b}")?;
        }
        write!(f, ": {} of {} words of {:?} differ, the first ", self.differ, self.of, self.buf)?;
        if let Some(row) = self.row {
            write!(f, "in row {row} ")?;
        }
        let [a, b] = self.bits;
        write!(f, "at word {}: {a:08x} ({:e}) and {b:08x} ({:e})", self.word, f32::from_bits(a), f32::from_bits(b))
    }
}

/// What a step writes. (`Wait` stands for the CPU's part, which is the same code for both, and `Helped` for a long run's helpings: what
/// they gave is looked at in the sum that is made of it.)
fn written<'a>(step: &'a Step, kernels: &'a Kernels) -> Vec<&'a Slice> {
    match step {
        Step::Run { kernel, bind, .. } => bind.iter().zip(&kernels.list[*kernel].access).filter(|(_, a)| **a == Access::Write).map(|(s, _)| s).collect(),
        Step::Copy { to, .. } => vec![to],
        _ => vec![],
    }
}

/// Carries the plan out on both, comparing after each step what it wrote. None: every word of every step is the same. Both
/// must hold the same weights, state and embeddings; what earlier runs left in the run's rows is wiped first. `hand` is called for
/// each of the two in turn.
pub fn lockstep(plan: &Plan, kernels: &Kernels, both: [&mut dyn Exec; 2], hand: &mut dyn Hand) -> io::Result<Option<Parted>> {
    let [one, other] = both;
    let rows: HashSet<Slice> = plan.steps.iter().flat_map(|s| written(s, kernels)).filter(|s| s.buf.holds() == Holds::FromThisRun).copied().collect();
    for s in rows {
        let wiped = vec![0xFF; s.bytes as usize];
        one.write(&[s], &wiped);
        other.write(&[s], &wiped);
    }
    let (mut a, mut b) = (vec![], vec![]);
    for (i, step) in plan.steps.iter().enumerate() {
        one.step(plan, i, hand)?;
        other.step(plan, i, hand)?;
        if plan.of_a_helping(i) {
            continue;
        }
        for s in written(step, kernels) {
            one.read(&[*s], &mut a);
            other.read(&[*s], &mut b);
            if a == b {
                continue;
            }
            let words = |v: &[u8]| v.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<u32>>();
            let (a, b) = (words(&a), words(&b));
            let differ: Vec<usize> = (0..a.len()).filter(|&k| a[k] != b[k]).collect();
            let (kernel, block, count) = match step {
                Step::Run { kernel, bind, block, .. } => (kernels.list[*kernel].name.clone(), Some(*block), plan.uniforms[(bind[0].at / UNIFORM) as usize].count as usize),
                _ => ("copy".to_string(), None, 0),
            };
            let (first, at) = (differ[0], s.at as usize / 4);
            let by_rows = s.buf.holds() == Holds::FromThisRun && count > 0 && a.len() % count == 0;
            let (row, word) = if by_rows { (Some((at + first) / (a.len() / count)), (at + first) % (a.len() / count)) } else { (None, at + first) };
            return Ok(Some(Parted { step: i, kernel, block, buf: s.buf, row, word, bits: [a[first], b[first]], differ: differ.len(), of: a.len() }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::super::shape::Shape;
    use super::super::toy::Toy;
    use super::*;

    #[test]
    fn the_first_step_that_differs_is_named() {
        let toy = Toy::new(Shape::small(6).moe, 4, 2);
        let (mut a, mut b) = (toy.twin(), toy.twin());
        toy.embed(&mut a, 1, 4);
        toy.embed(&mut b, 1, 4);
        let plan = toy.plan(4, 0);
        assert_eq!(lockstep(&plan, &toy.kernels, [&mut a, &mut b], &mut toy.part()).unwrap(), None);
        // One number of the second stage's norm of the routed sum: the kernel that reads it is named, at the first row.
        let norm = Slice { buf: Buf::Weight(1, super::super::plan::Tensor::RoutedNorm), at: 32, bytes: 4 };
        b.write(&[norm], &7f32.to_le_bytes());
        let p = lockstep(&plan, &toy.kernels, [&mut a, &mut b], &mut toy.part()).unwrap().unwrap();
        assert_eq!((p.kernel.as_str(), p.block, p.buf, p.row, p.word, p.differ, p.of), ("routed 3 of 256", Some(1), Buf::Sum, Some(0), 8, 4, 1024));
        assert!(p.to_string().contains("routed 3 of 256 of block 1: 4 of 1024 words of Sum differ, the first in row 0 at word 8: "), "{p}");
        // And one number of the last row's embedding.
        let mut right = vec![];
        a.read(&[norm], &mut right);
        b.write(&[norm], &right);
        b.host(Slice { buf: Buf::Embed, at: 4 * 4 * 256 - 32, bytes: 4 }).copy_from_slice(&7f32.to_le_bytes());
        let p = lockstep(&plan, &toy.kernels, [&mut a, &mut b], &mut toy.part()).unwrap().unwrap();
        assert_eq!((p.step, p.buf, p.row, p.word), (0, Buf::Streams, Some(3), 248));
    }
}
