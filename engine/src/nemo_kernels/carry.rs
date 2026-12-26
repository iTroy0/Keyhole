//! What the drafting head takes over from a run to the next: what the output matrix read behind the last position, `Buf::Before`, a row for
//! each copy of the state (`delta::COPIES`) and two more, `OWN`, for the head's own. The rows go by `Pos::copy`, as the state's copies do, so
//! that the bindings are the same whichever copy a run begins from. Words are copied and nothing is computed.

use super::delta::{COPIES, EACH, written};
use super::{Access, Bound, Kernel, POS};
use std::sync::Arc;

/// The rows that hold what the head's steps of a pass gave its output matrix, in turns: no step writes the row it begins from, so one
/// that has to go once more (`nemo::guard`) finds it whole.
pub const OWN: [usize; 2] = [COPIES, COPIES + 1];
/// Rows of `Buf::Before`.
pub const BEFORE: usize = COPIES + 2;

/// Threads of a workgroup, a vec4 each.
const THREADS: usize = 64;

/// What stood before the run: the row of `Pos::copy`.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | `Buf::Before`, [`BEFORE`][width] | read |
/// | 2 | [width] | write |
///
/// Dispatch `before_groups`.
pub fn before(width: usize) -> Kernel {
    use Access::*;
    assert!(width % 4 == 0);
    let text = format!(
        "{POS}
const ROW = {row}u; // vec4 of a row
@group(0) @binding(1) var<storage, read> before: array<vec4<u32>>; // [copy][ROW]
@group(0) @binding(2) var<storage, read_write> out: array<vec4<u32>>;

@compute @workgroup_size({THREADS})
fn main(@builtin(global_invocation_id) at: vec3<u32>) {{
    if (at.x < ROW) {{
        out[at.x] = before[pp.copy * ROW + at.x];
    }}
}}
",
        row = width / 4
    );
    let twin = move |b: &Bound, groups: [u32; 3]| {
        assert_eq!(groups, before_groups(width));
        let from = &b.u32s(1)[b.pos().copy as usize * width..][..width];
        // Safety: one thread.
        unsafe { b.u32s_mut(2, 0..width) }.copy_from_slice(from);
    };
    Kernel { name: format!("before {width}"), text, constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

pub fn before_groups(width: usize) -> [u32; 3] {
    [width.div_ceil(4 * THREADS) as u32, 1, 1]
}

/// What stands behind the positions into the rows of the copies that hold the state there (`Pos::to`): behind each of a short run's, behind
/// the last of a longer one or of its turn.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | what the output matrix read, [row][width] | read |
/// | 2 | `Buf::Before`, [`BEFORE`][width] | write |
///
/// Dispatch `behind_groups`.
pub fn behind(width: usize) -> Kernel {
    use Access::*;
    assert!(width % 4 == 0);
    let text = format!(
        "{POS}
const ROW = {row}u; // vec4 of a row
const COPIES = {COPIES}u;
const EACH = {EACH}u;
@group(0) @binding(1) var<storage, read> x: array<vec4<u32>>; // [row][ROW]
@group(0) @binding(2) var<storage, read_write> before: array<vec4<u32>>; // [copy][ROW]

@compute @workgroup_size({THREADS})
fn main(@builtin(global_invocation_id) at: vec3<u32>) {{
    let each = pp.to == EACH;
    if (at.x >= ROW || at.y >= select(1u, pp.count, each)) {{
        return;
    }}
    let row = select(pp.count - 1u, at.y, each);
    let copy = select(pp.to, (pp.copy + 1u + at.y) % COPIES, each);
    before[copy * ROW + at.x] = x[row * ROW + at.x];
}}
",
        row = width / 4
    );
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let (pos, count) = (b.pos(), b.pos().count as usize);
        assert_eq!(groups, behind_groups(width, count));
        for (row, copy) in (0..count).filter_map(|row| written(&pos, row + 1).map(|copy| (row, copy))) {
            // Safety: one thread.
            unsafe { b.u32s_mut(2, copy * width..(copy + 1) * width) }.copy_from_slice(&b.u32s(1)[row * width..][..width]);
        }
    };
    Kernel { name: format!("behind {width}"), text, constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

pub fn behind_groups(width: usize, count: usize) -> [u32; 3] {
    [width.div_ceil(4 * THREADS) as u32, if count < COPIES { count as u32 } else { 1 }, 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::delta::{copy_behind, to};
    use crate::nemo_kernels::testing::{Room, same_on_the_card, text_is_sound};

    /// Rows of words that say which row and which number they are.
    fn words(rows: usize, width: usize, of: u32) -> Vec<u32> {
        (0..(rows * width) as u32).map(|i| of | i).collect()
    }

    #[test]
    fn rows_by_the_copy() {
        for width in [256, 3072, 260] {
            let kernel = before(width);
            text_is_sound(&kernel);
            for copy in 0..BEFORE {
                let mut room = Room::new(Pos { pos: 9, count: 3, copy: copy as u32, to: EACH }, [words(BEFORE, width, 0x7000_0000), vec![7; width]]);
                same_on_the_card(&kernel, &room, before_groups(width));
                room.twin(&kernel, before_groups(width));
                assert_eq!(room.0[2], words(BEFORE, width, 0x7000_0000)[copy * width..][..width]);
            }
            let kernel = behind(width);
            text_is_sound(&kernel);
            for (count, copy) in (1..8).flat_map(|count| (0..COPIES).map(move |copy| (count, copy))) {
                let room = Room::new(Pos { pos: 9, count: count as u32, copy: copy as u32, to: to(copy, count) }, [words(count, width, 0x7000_0000), words(BEFORE, width, 0x1000_0000)]);
                if copy == count % COPIES {
                    same_on_the_card(&kernel, &room, behind_groups(width, count));
                }
                let mut after = room.clone();
                after.twin(&kernel, behind_groups(width, count));
                // A row that no position's state is behind stays, the run's own and the head's above all.
                for of in 0..BEFORE {
                    let from = match (1..=count).find(|&stand| copy_behind(copy, count, stand) == Some(of)) {
                        Some(stand) => &room.0[1][(stand - 1) * width..][..width],
                        None => &room.0[2][of * width..][..width],
                    };
                    assert_eq!(after.0[2][of * width..][..width], *from, "row {of} behind {count} from {copy}");
                }
                assert!(copy_behind(copy, count, 0) == Some(copy) && after.0[2][copy * width..][..width] == room.0[2][copy * width..][..width]);
            }
            // A later turn of a long run, of whatever length, goes on from the copy that it writes, and leaves there what stands behind its last.
            for (count, copy) in [(1, 0), (3, 4), (4, 2), (9, 1)] {
                let room = Room::new(Pos { pos: 9, count, copy, to: copy }, [words(count as usize, width, 0x7000_0000), words(BEFORE, width, 0x1000_0000)]);
                same_on_the_card(&kernel, &room, behind_groups(width, count as usize));
                let mut after = room.clone();
                after.twin(&kernel, behind_groups(width, count as usize));
                for of in 0..BEFORE {
                    let from = if of == copy as usize { &room.0[1][(count as usize - 1) * width..][..width] } else { &room.0[2][of * width..][..width] };
                    assert_eq!(after.0[2][of * width..][..width], *from, "row {of} behind a turn of {count} into {copy}");
                }
            }
        }
    }
}
